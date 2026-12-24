//! Host scratch belongs to one instruction in one run. Initializers are
//! shareable plan metadata. A bound call owns the actual typed value.

use crate::{
    Error, FixedTable, Partitions, Result, ScratchPool,
    field::Buffer,
    fixed::{Setup, Spec, Storage},
};
use std::sync::Arc;

/// Factories consume the slot assignments at instantiation, never at declaration.
type Factory<W> = dyn Fn(&mut Setup<'_>) -> Result<W> + Send + Sync;
type Exchange<W> = dyn Fn(&mut W, &mut [Storage]) + Send + Sync;

/// Return reusable allocations on success, a checked error or unwinding.
struct Lease<'a, W> {
    scratch: &'a mut W,
    tables: &'a mut [Storage],
    exchange: &'a Exchange<W>,
}

impl<W> Drop for Lease<'_, W> {
    fn drop(&mut self) {
        (self.exchange)(self.scratch, self.tables);
    }
}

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
    fixed: Vec<Spec>,
    exchange: Option<Arc<Exchange<W>>>,
    create: Box<Factory<W>>,
}

impl<T: Copy + Send + 'static> Workspace<FixedTable<T>> {
    /// A typed table remains visible to the planner inside zipped workspaces.
    pub(crate) fn fixed(spec: Spec) -> Self {
        Self {
            bytes: spec.bytes,
            pooled: 0,
            fixed: vec![spec],
            exchange: Some(Arc::new(FixedTable::exchange)),
            create: Box::new(move |setup| FixedTable::bind(spec.entries, setup)),
        }
    }
}

impl Workspace<ScratchPool> {
    /// Preserve the managed portion separately through arbitrary nested zips.
    pub(crate) fn tables(bytes: usize) -> Self {
        Self {
            bytes,
            pooled: bytes,
            fixed: Vec::new(),
            exchange: None,
            create: Box::new(move |setup| Ok(ScratchPool::new(bytes, setup.cache))),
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
            fixed: Vec::new(),
            exchange: None,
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
        let mut fixed = self.fixed;
        fixed.extend(other.fixed);
        let exchange: Option<Arc<Exchange<(W, U)>>> = match (self.exchange, other.exchange) {
            (None, None) => None,
            (a, b) => Some(Arc::new(move |(left, right), tables| {
                if let Some(exchange) = &a {
                    exchange(left, tables);
                }
                if let Some(exchange) = &b {
                    exchange(right, tables);
                }
            })),
        };
        Ok(Workspace {
            bytes,
            // Each pooled portion is bounded by its checked total.
            pooled: self.pooled + other.pooled,
            fixed,
            exchange,
            create: Box::new(move |setup| Ok(((self.create)(setup)?, (other.create)(setup)?))),
        })
    }
}

type Shared =
    dyn Fn(&[Buffer], &[usize], &mut [Buffer], &Partitions, u8) -> Result<()> + Send + Sync;
pub(crate) type Local = Box<
    dyn FnMut(&[Buffer], &[usize], &mut [Buffer], &Partitions, u8, &mut [Storage]) -> Result<()>
        + Send,
>;

/// Only workspace users need a run-local closure. The existing path shares
/// the kernel across runs without allocating or erasing a dummy workspace.
#[derive(Clone)]
pub(crate) enum Kernel {
    Shared(Arc<Shared>),
    Local {
        bytes: usize,
        pooled: usize,
        fixed: Arc<[Spec]>,
        create: Arc<Factory<Local>>,
    },
}

/// Reuse identical typed input decoding and output rules for both paths.
pub(crate) trait Bind {
    type Scratch;
    fn bind(
        self,
        call: impl Fn(
            &[Buffer],
            &[usize],
            &mut [Buffer],
            &Partitions,
            u8,
            &mut Self::Scratch,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Kernel;
}

impl Bind for () {
    type Scratch = ();
    fn bind(
        self,
        call: impl Fn(&[Buffer], &[usize], &mut [Buffer], &Partitions, u8, &mut ()) -> Result<()>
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
        call: impl Fn(&[Buffer], &[usize], &mut [Buffer], &Partitions, u8, &mut W) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Kernel {
        let call = Arc::new(call);
        Kernel::Local {
            bytes: self.bytes,
            pooled: self.pooled,
            fixed: self.fixed.into(),
            create: Arc::new(move |setup| {
                let mut scratch = (self.create)(setup)?;
                let call = call.clone();
                if let Some(exchange) = self.exchange.clone() {
                    return Ok(Box::new(
                        move |inputs, slots, outputs, pool, steps, tables| {
                            exchange(&mut scratch, tables);
                            let lease = Lease {
                                scratch: &mut scratch,
                                tables,
                                exchange: &*exchange,
                            };
                            call(inputs, slots, outputs, pool, steps, lease.scratch)
                        },
                    ));
                }
                Ok(Box::new(move |inputs, slots, outputs, pool, steps, _| {
                    call(inputs, slots, outputs, pool, steps, &mut scratch)
                }))
            }),
        }
    }
}
