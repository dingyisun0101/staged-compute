//! Host scratch belongs to one instruction in one run. Initializers are
//! shareable plan metadata. A bound call owns the actual typed value.

use crate::{Error, Result, ScratchPool, field::Buffer, scratch::SharedCache};
use std::sync::Arc;

/// Only managed table factories can join the run's shared cache. Opaque
/// initializers always own their full reservation, even in a composition.
type Factory<W> = dyn Fn(Option<&SharedCache>) -> Result<W> + Send + Sync;

/// A fixed logical storage budget and fallible initializer for one host operation.
///
/// Include every numerical buffer the workspace may hold concurrently. As with
/// device providers, the operation owner must honor that bound. Compute charges
/// it before placement and creates the value once per host run, including when
/// resuming a checkpoint into a new run. An in-place restore reuses it.
///
/// Scratch contents are unspecified on every entry, including after failure.
/// Reinitialize any contents before reading them. Keep all evolving state in
/// fields so that saving or discarding the workspace cannot change the result.
pub struct Workspace<W> {
    bytes: usize,
    pooled: usize,
    create: Box<Factory<W>>,
}

impl Workspace<ScratchPool> {
    /// Preserve the managed portion separately through arbitrary nested zips.
    pub(crate) fn tables(bytes: usize) -> Self {
        Self {
            bytes,
            pooled: bytes,
            create: Box::new(move |cache| Ok(ScratchPool::new(bytes, cache))),
        }
    }
}

impl<W: Send + 'static> Workspace<W> {
    /// Declare the maximum numerical bytes and how to allocate fresh scratch.
    /// This does not invoke the initializer.
    pub fn new(bytes: usize, create: impl Fn() -> Result<W> + Send + Sync + 'static) -> Self {
        Self {
            bytes,
            pooled: 0,
            create: Box::new(move |_| create()),
        }
    }
    /// Compose independently sized scratch for one host operation. The
    /// budgets add because the two values live together. Neither factory
    /// runs until instantiation. Failure drops any already created value.
    pub fn zip<U: Send + 'static>(self, other: Workspace<U>) -> Result<Workspace<(W, U)>> {
        let bytes = self
            .bytes
            .checked_add(other.bytes)
            .ok_or(Error::SizeOverflow)?;
        Ok(Workspace {
            bytes,
            // Each pooled portion is bounded by its checked total.
            pooled: self.pooled + other.pooled,
            create: Box::new(move |cache| Ok(((self.create)(cache)?, (other.create)(cache)?))),
        })
    }
}

type Shared = dyn Fn(&[Buffer], &[usize], &mut [Buffer], bool, u8) -> Result<()> + Send + Sync;
pub(crate) type Local =
    Box<dyn FnMut(&[Buffer], &[usize], &mut [Buffer], bool, u8) -> Result<()> + Send>;

/// Only workspace users need a run-local closure. The existing path shares
/// the kernel across runs without allocating or erasing a dummy workspace.
#[derive(Clone)]
pub(crate) enum Kernel {
    Shared(Arc<Shared>),
    Local {
        bytes: usize,
        pooled: usize,
        create: Arc<Factory<Local>>,
    },
}

/// Reuse identical typed input decoding and output rules for both paths.
pub(crate) trait Bind {
    type Scratch;
    fn bind(
        self,
        call: impl Fn(&[Buffer], &[usize], &mut [Buffer], bool, u8, &mut Self::Scratch) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Kernel;
}

impl Bind for () {
    type Scratch = ();
    fn bind(
        self,
        call: impl Fn(&[Buffer], &[usize], &mut [Buffer], bool, u8, &mut ()) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Kernel {
        Kernel::Shared(Arc::new(move |inputs, slots, outputs, pool, steps| {
            call(inputs, slots, outputs, pool, steps, &mut ())
        }))
    }
}

impl<W: Send + 'static> Bind for Workspace<W> {
    type Scratch = W;
    fn bind(
        self,
        call: impl Fn(&[Buffer], &[usize], &mut [Buffer], bool, u8, &mut W) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Kernel {
        let call = Arc::new(call);
        Kernel::Local {
            bytes: self.bytes,
            pooled: self.pooled,
            create: Arc::new(move |cache| {
                let mut scratch = (self.create)(cache)?;
                let call = call.clone();
                Ok(Box::new(move |inputs, slots, outputs, pool, steps| {
                    call(inputs, slots, outputs, pool, steps, &mut scratch)
                }))
            }),
        }
    }
}
