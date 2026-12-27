use crate::{
    Element, Error, Field, ReadSet, Result, Run,
    field::{Descriptor, Id},
    provider::ReductionTarget,
    read::{Frame, slice},
};
use std::{any::Any, sync::Arc};

/// An immutable value captured at the run's initial boundary.
pub(crate) type Snapshot = Arc<dyn Any + Send + Sync>;
pub(crate) type Initializer = dyn Fn(Frame<'_>) -> Result<Snapshot> + Send + Sync;
type Evaluate<R> = dyn Fn(Frame<'_>) -> Result<R> + Send + Sync;

/// A retained observation has an independent declaration identity and explicit dependencies.
pub(crate) struct Retention {
    pub(crate) manifest: crate::Manifest,
    pub(crate) id: Id,
    pub(crate) name: &'static str,
    pub(crate) inputs: Arc<[Arc<Descriptor>]>,
    pub(crate) initial: Option<Arc<Initializer>>,
    pub(crate) capability: Option<Id>,
    pub(crate) bytes: usize,
    pub(crate) operations: Arc<[&'static str]>,
}

/// Read-only result over declared fields. A live measurement reads the current completed state.
/// Keep kernels pure so extra observations cannot affect a later execution.
#[derive(Clone)]
pub struct Measurement<R: Clone + Send + Sync + 'static> {
    manifest: crate::Manifest,
    id: Id,
    name: &'static str,
    inputs: Arc<[Arc<Descriptor>]>,
    evaluate: Arc<Evaluate<R>>,
    invariant: std::marker::PhantomData<fn(R) -> R>,
    capability: Option<Id>,
    initial: bool,
    bytes: usize,
    operations: Arc<[&'static str]>,
}

impl<R: Copy + Send + Sync + 'static> Measurement<R> {
    /// Declare a typed host measurement over one field or a tuple of fields.
    pub(crate) fn new<S: ReadSet>(
        manifest: crate::Manifest,
        name: &'static str,
        reads: S,
        measure: impl for<'a> Fn(S::Slices<'a>) -> Result<R> + Send + Sync + 'static,
    ) -> Self {
        Self {
            manifest,
            id: Id::new(),
            name,
            inputs: reads.dependencies().0.into(),
            evaluate: Arc::new(move |frame| measure(S::decode(frame))),
            invariant: std::marker::PhantomData,
            capability: None,
            initial: false,
            operations: Arc::from([name]),
            bytes: size_of::<R>(),
        }
    }
}

impl<T: Element> Measurement<Vec<T>> {
    /// Declare an owned result of fixed length. The run provides a fresh output
    /// slice and charges its full payload when an initial snapshot is retained.
    pub(crate) fn array<S: ReadSet>(
        manifest: crate::Manifest,
        name: &'static str,
        reads: S,
        len: usize,
        fill: impl for<'a> Fn(S::Slices<'a>, &mut [T]) -> Result<()> + Send + Sync + 'static,
    ) -> Result<Self> {
        let bytes = std::alloc::Layout::array::<T>(len)
            .map_err(|_| Error::SizeOverflow)?
            .size();
        Ok(Self {
            manifest,
            id: Id::new(),
            name,
            inputs: reads.dependencies().0.into(),
            evaluate: Arc::new(move |frame| {
                let mut out = Vec::new();
                out.try_reserve_exact(len)
                    .map_err(|_| Error::AllocationFailed)?;
                out.resize(len, T::default());
                fill(S::decode(frame), &mut out)?;
                Ok(out)
            }),
            invariant: std::marker::PhantomData,
            capability: None,
            initial: false,
            bytes,
            operations: Arc::from([name]),
        })
    }
}

impl<R: Clone + Send + Sync + 'static> Measurement<R> {
    /// Record logical operations in evaluation order even when one kernel executes them.
    #[must_use]
    pub fn with_operations(mut self, operations: impl Into<Arc<[&'static str]>>) -> Self {
        self.operations = operations.into();
        self
    }

    /// Create a separate measurement evaluated once per instance, before its first step.
    /// Pass this handle to Program::retain before preparation.
    #[must_use]
    pub fn at_initialization(&self) -> Self {
        Self {
            id: Id::new(),
            initial: true,
            ..self.clone()
        }
    }

    pub(crate) fn id(&self) -> &Id {
        &self.id
    }

    /// The declaration fixes the full payload size of a scalar or array snapshot.
    pub(crate) fn payload_bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn retention(&self) -> Retention {
        let initial = self.initial.then(|| {
            let evaluate = self.evaluate.clone();
            let init: Arc<Initializer> = Arc::new(move |frame| Ok(Arc::new(evaluate(frame)?)));
            init
        });
        Retention {
            manifest: self.manifest,
            id: self.id.clone(),
            name: self.name,
            inputs: self.inputs.clone(),
            initial,
            capability: self.capability.clone(),
            operations: self.operations.clone(),
            bytes: if self.initial { self.bytes } else { 0 },
        }
    }
}

impl<T: Element> Measurement<T> {
    /// Identify a scalar reduction whose operation owner also supplies device code.
    #[must_use]
    pub fn with_device_reduction(mut self, key: &crate::ReductionKey<T>) -> Self {
        self.capability = Some(key.id.clone());
        self
    }
}

mod private {
    pub trait Sealed {}
}

/// A field or measurement that can return a host value without changing the run.
pub trait Observable: private::Sealed {
    /// Owned host representation.
    type Output;
    #[doc(hidden)]
    fn observe_from(&self, run: &Run) -> Result<Self::Output>;
}

impl<T: Clone + Send + Sync + 'static, V> private::Sealed for crate::Readout<T, V> {}
impl<T: Clone + Send + Sync + 'static, V> Observable for crate::Readout<T, V> {
    type Output = V;
    fn observe_from(&self, run: &Run) -> Result<V> {
        self.read(run)
    }
}
impl<T: Element> private::Sealed for Field<T> {}
impl<T: Element> Observable for Field<T> {
    type Output = Vec<T>;
    fn observe_from(&self, run: &Run) -> Result<Vec<T>> {
        let slot = run.plan.slot(self).ok_or(Error::UnknownField)?;
        run.check_valid()?;
        if let Some(value) = run.device_field(slot)? {
            let data: Box<dyn Any> = value;
            return data
                .downcast::<Vec<T>>()
                .map(|x| *x)
                .map_err(|_| Error::IncompatibleProvider);
        }
        Ok(slice::<T>(&run.buffers[slot]).to_vec())
    }
}

impl<R: Clone + Send + Sync + 'static> private::Sealed for Measurement<R> {}
impl<R: Clone + Send + Sync + 'static> Observable for Measurement<R> {
    type Output = R;
    fn observe_from(&self, run: &Run) -> Result<R> {
        if !self.manifest.compatible(run.plan.manifest()) {
            return Err(Error::UnknownField);
        }
        run.check_valid()?;
        let prepared = run.plan.inner.retained.get(&self.id);
        if self.initial {
            let index = prepared
                .and_then(|r| r.snapshot)
                .ok_or(Error::NotRetained)?;
            return Ok(run.initial[index]
                .downcast_ref::<R>()
                .expect("measurement identity preserves output type")
                .clone());
        }
        if let Some(block) = &run.resident {
            let index = prepared
                .and_then(|r| r.reduction)
                .ok_or(Error::NotRetained)?;
            let mut value = None::<R>;
            block.reduce(index, ReductionTarget::Live(&mut value))?;
            return value.ok_or(Error::IncompatibleProvider);
        }
        // A new live observation may be bound at the boundary if all inputs survived.
        let late;
        let slots = match prepared {
            Some(retained) => &retained.slots,
            None => {
                late = run.plan.inner.resolve_reads(&self.inputs)?;
                &late
            }
        };
        (self.evaluate)(Frame {
            buffers: &run.buffers,
            slots,
        })
    }
}
