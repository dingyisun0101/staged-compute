//! A resident implementation of a paired transition and its associated scalar reduction.
use crate::{
    Element, Error, Result, Transition,
    field::{Buffer, Id},
    observe::Snapshot,
    read::slice,
};
use std::{marker::PhantomData, sync::Arc};

/// One run's device buffers. Calls must complete synchronously. A failed advance
/// invalidates the entire block until the run is restored from a checkpoint.
pub trait DevicePair<T: Element> {
    /// Advance both fields, preserving all intermediate dependencies.
    fn advance(&mut self, steps: u64) -> Result<()>;
    /// Return one complete field in logical order.
    fn read(&self, field: PairField) -> Result<Vec<T>>;
    /// Reduce the current fields to the promised scalar, including readback.
    fn reduce(&self) -> Result<T>;
}

/// Select a typed output without exposing device addresses.
#[derive(Clone, Copy)]
pub enum PairField {
    /// First output of the paired transition.
    First,
    /// Second output of the paired transition.
    Second,
}

/// Prepared code shared by runs. The inputs are two equal-length fields and a scalar.
pub type PairFactory<T> =
    Arc<dyn Fn(&[T], &[T], T) -> Result<Box<dyn DevicePair<T>>> + Send + Sync>;

/// Capability shared by an operation owner and its equivalent reduction.
/// Identity, ordered inputs and element type must all agree before fusion.
#[derive(Clone)]
pub struct PairCapability<T: Element> {
    pub(crate) id: Id,
    invariant: PhantomData<fn(T) -> T>,
}
impl<T: Element> Default for PairCapability<T> {
    fn default() -> Self {
        Self {
            id: Id::new(),
            invariant: PhantomData,
        }
    }
}

/// Type erasure happens once at a device operation boundary.
pub(crate) trait Resident {
    fn advance(&mut self, n: u64) -> Result<()>;
    fn read(&self, field: PairField) -> Result<Buffer>;
    fn reduce(&self) -> Result<Snapshot>;
}
struct Typed<T: Element>(Box<dyn DevicePair<T>>, usize);
impl<T: Element> Resident for Typed<T> {
    fn advance(&mut self, n: u64) -> Result<()> {
        self.0.advance(n)
    }
    fn read(&self, field: PairField) -> Result<Buffer> {
        let values = self.0.read(field)?;
        if values.len() != self.1 {
            return Err(Error::LengthMismatch);
        }
        Ok(Box::new(values))
    }
    fn reduce(&self) -> Result<Snapshot> {
        Ok(Arc::new(self.0.reduce()?))
    }
}

pub(crate) type Factory = dyn Fn(&[Buffer]) -> Result<Box<dyn Resident>> + Send + Sync;
pub(crate) struct Candidate {
    pub(crate) id: Id,
    pub(crate) name: &'static str,
    pub(crate) len: usize,
    pub(crate) bytes: usize,
    pub(crate) prepare: Box<dyn Fn() -> Result<Arc<Factory>> + Send + Sync>,
}

impl Transition {
    /// Offer an equivalent GPU implementation of one paired write. Validate the
    /// ordered fields and scalar before accepting any provider-supplied code.
    /// Device bytes must include every private buffer and reduction workspace.
    pub fn with_device_pair<T: Element>(
        mut self,
        capability: &PairCapability<T>,
        fields: (&crate::Field<T>, &crate::Field<T>, &crate::Field<T>),
        name: &'static str,
        bytes: usize,
        prepare: impl Fn() -> Result<PairFactory<T>> + Send + Sync + 'static,
    ) -> Result<Self> {
        let [op] = self.updates.as_slice() else {
            return Err(Error::IncompatibleProvider);
        };
        let (x, y, p) = fields;
        if self.candidate.is_some()
            || op.outputs != 2
            || op.inputs.len() != 3
            || op
                .inputs
                .iter()
                .zip([x, y, p])
                .any(|(a, b)| a.id != b.desc.id)
            || x.shape().len() != 1
            || x.shape() != y.shape()
            || !p.shape().is_empty()
            || x.desc.id == y.desc.id
            || x.shape()[0] == 0
        {
            return Err(Error::IncompatibleProvider);
        }
        let len = x.shape()[0];
        let build = move || {
            let create = prepare()?;
            let instantiate: Arc<Factory> = Arc::new(move |inputs| {
                let pair = create(
                    slice(&inputs[0]),
                    slice(&inputs[1]),
                    slice::<T>(&inputs[2])[0],
                )?;
                Ok(Box::new(Typed(pair, len)))
            });
            Ok(instantiate)
        };
        self.candidate = Some(Candidate {
            id: capability.id.clone(),
            name,
            len,
            bytes,
            prepare: Box::new(build),
        });
        Ok(self)
    }
}
