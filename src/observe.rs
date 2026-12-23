use crate::{
    Element, Error, Field, ReadSet, Result, Run,
    field::{Descriptor, Id},
    read::{Frame, slice},
};
use std::{any::Any, sync::Arc};

/// An immutable value captured at the run's initial boundary.
pub(crate) type Snapshot = Arc<dyn Any + Send + Sync>;
pub(crate) type Initializer = dyn Fn(Frame<'_>) -> Result<Snapshot> + Send + Sync;
type Evaluate<R> = dyn Fn(Frame<'_>) -> Result<R> + Send + Sync;

/// A retained observation has an independent declaration identity and explicit dependencies.
pub(crate) struct Retention {
    pub(crate) id: Id,
    pub(crate) name: &'static str,
    pub(crate) inputs: Arc<[Arc<Descriptor>]>,
    pub(crate) initial: Option<Arc<Initializer>>,
    pub(crate) bytes: usize,
}

/// Read-only result over declared fields. A live measurement reads the current completed state.
/// Keep kernels pure so extra observations cannot affect a later execution.
#[derive(Clone)]
pub struct Measurement<R: Copy + Send + Sync + 'static> {
    id: Id,
    name: &'static str,
    inputs: Arc<[Arc<Descriptor>]>,
    evaluate: Arc<Evaluate<R>>,
    invariant: std::marker::PhantomData<fn(R) -> R>,
    initial: bool,
}

impl<R: Copy + Send + Sync + 'static> Measurement<R> {
    /// Declare a typed host measurement over one field or a tuple of fields.
    pub fn new<S: ReadSet>(
        name: &'static str,
        reads: S,
        measure: impl for<'a> Fn(S::Slices<'a>) -> Result<R> + Send + Sync + 'static,
    ) -> Self {
        Self {
            id: Id::new(),
            name,
            inputs: reads.dependencies().0.into(),
            evaluate: Arc::new(move |frame| measure(S::decode(frame))),
            invariant: std::marker::PhantomData,
            initial: false,
        }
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

    pub(crate) fn retention(&self) -> Retention {
        let initial = self.initial.then(|| {
            let evaluate = self.evaluate.clone();
            let init: Arc<Initializer> = Arc::new(move |frame| Ok(Arc::new(evaluate(frame)?)));
            init
        });
        Retention {
            id: self.id.clone(),
            name: self.name,
            inputs: self.inputs.clone(),
            initial,
            bytes: if self.initial { size_of::<R>() } else { 0 },
        }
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

impl<T: Element> private::Sealed for Field<T> {}
impl<T: Element> Observable for Field<T> {
    type Output = Vec<T>;
    fn observe_from(&self, run: &Run) -> Result<Vec<T>> {
        let slot = run.plan.slot(self).ok_or(Error::UnknownField)?;
        Ok(slice::<T>(&run.buffers[slot]).to_vec())
    }
}

impl<R: Copy + Send + Sync + 'static> private::Sealed for Measurement<R> {}
impl<R: Copy + Send + Sync + 'static> Observable for Measurement<R> {
    type Output = R;
    fn observe_from(&self, run: &Run) -> Result<R> {
        let prepared = run.plan.inner.retained.get(&self.id);
        if self.initial {
            let index = prepared
                .and_then(|r| r.snapshot)
                .ok_or(Error::NotRetained)?;
            return Ok(*run.initial[index]
                .downcast_ref::<R>()
                .expect("measurement identity preserves output type"));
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
