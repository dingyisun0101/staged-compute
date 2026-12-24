//! Variable host storage. A run holds a private cache of empty, typed tables.
//! Only the table lease exposes the numerical data to a kernel.

use crate::{Error, Result, Workspace};
use std::{
    alloc::Layout,
    any::Any,
    cell::{Cell, RefCell},
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex},
};

/// A snapshot of one scratch pool. These values describe storage only.
/// A numerical result must never depend on the cache history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolUsage {
    /// Local reservation for this pool, including when the backing cache is shared.
    pub reserved_bytes: usize,
    /// Bytes backing live and idle tables across the backing cache. Under
    /// memory pressure this can include other pools in the same run.
    pub allocated_bytes: usize,
    /// Numerical capacity currently held by live tables.
    pub leased_bytes: usize,
    /// Successful nonempty numerical buffer allocations in this cache since
    /// instantiation, including those made by other pools sharing it.
    /// This saturates and excludes bookkeeping and allocator overhead.
    pub allocations: u64,
}

struct Cached {
    entries: usize,
    bytes: usize,
    rows: Box<dyn Any + Send>,
}

struct Storage {
    usage: PoolUsage,
    live: usize,
    idle: Vec<Cached>,
}

impl Storage {
    fn new(bytes: usize) -> Self {
        Self {
            usage: PoolUsage {
                reserved_bytes: bytes,
                allocated_bytes: 0,
                leased_bytes: 0,
                allocations: 0,
            },
            live: 0,
            idle: Vec::new(),
        }
    }

    /// Admit all simultaneous leases before moving or discarding idle tables.
    #[expect(
        clippy::box_collection,
        reason = "keep the type-erasure box on cache hits"
    )]
    fn take<T: Copy + Send + 'static>(
        &mut self,
        entries: usize,
        bytes: usize,
    ) -> Result<Box<Vec<T>>> {
        let usage = self.usage;
        let required = usage
            .leased_bytes
            .checked_add(bytes)
            .ok_or(Error::SizeOverflow)?;
        if required > usage.reserved_bytes {
            return Err(Error::ScratchLimit {
                required,
                limit: usage.reserved_bytes,
            });
        }
        let live = self.live.checked_add(1).ok_or(Error::SizeOverflow)?;
        let rows =
            if let Some(i) = self.idle.iter().rposition(|v| {
                (v.entries == entries || size_of::<T>() == 0) && v.rows.is::<Vec<T>>()
            }) {
                self.idle
                    .swap_remove(i)
                    .rows
                    .downcast::<Vec<T>>()
                    .expect("matching cached type")
            } else {
                // Reserve the return slot now. Releasing a lease must be infallible.
                self.idle
                    .try_reserve(live)
                    .map_err(|_| Error::AllocationFailed)?;
                // Exact layout matches prevent a large old buffer from denying
                // another table that fits alongside the current request.
                while self.usage.allocated_bytes > usage.reserved_bytes - bytes {
                    let (index, _) = self
                        .idle
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, entry)| entry.bytes)
                        .expect("live tables fit");
                    self.usage.allocated_bytes -= self.idle.swap_remove(index).bytes;
                }
                let mut rows = Vec::<T>::new();
                rows.try_reserve_exact(entries)
                    .map_err(|_| Error::AllocationFailed)?;
                self.usage.allocated_bytes += bytes;
                if bytes != 0 {
                    self.usage.allocations = usage.allocations.saturating_add(1);
                }
                Box::new(rows)
            };
        self.live = live;
        self.usage.leased_bytes = required;
        Ok(rows)
    }
}

/// A constrained host run creates one cache. Operations join before the next
/// dispatch. The mutex allows independent Send workspaces to own handles and
/// is held only for bookkeeping, never for user code or a table's lifetime.
pub(crate) struct SharedCache(Arc<Mutex<Storage>>);

impl SharedCache {
    pub(crate) fn new(bytes: usize) -> Self {
        Self(Arc::new(Mutex::new(Storage::new(bytes))))
    }
}

enum Backing {
    Private(RefCell<Storage>),
    Shared {
        cache: Arc<Mutex<Storage>>,
        // Zipped pools can hold leases simultaneously. Enforce each one's
        // original budget even when the run has surplus cache capacity.
        limit: usize,
        leased: Cell<usize>,
    },
}

/// A bounded pool of typed host tables private to one operation in one run.
///
/// Simultaneous tables share the reservation. Dropping a table immediately
/// releases its whole capacity for reuse. Under memory pressure sequential
/// operations can reuse idle buffers from the same run. Only matching types
/// and extents can reuse backing storage. Never choose a different numerical
/// law based on available scratch.
pub struct ScratchPool(Backing);

impl ScratchPool {
    /// Declare a local maximum. The planner keeps independent caches whenever
    /// they fit. Allocations are deferred until a kernel requests a table.
    pub fn workspace(bytes: usize) -> Workspace<Self> {
        Workspace::tables(bytes)
    }

    pub(crate) fn new(bytes: usize, shared: Option<&SharedCache>) -> Self {
        Self(match shared {
            None => Backing::Private(RefCell::new(Storage::new(bytes))),
            Some(cache) => Backing::Shared {
                cache: cache.0.clone(),
                limit: bytes,
                leased: Cell::new(0),
            },
        })
    }

    /// Report local reservation and leases alongside cache-wide allocation counts.
    pub fn usage(&self) -> PoolUsage {
        match &self.0 {
            Backing::Private(storage) => storage.borrow().usage,
            Backing::Shared {
                cache,
                limit,
                leased,
            } => PoolUsage {
                reserved_bytes: *limit,
                leased_bytes: leased.get(),
                ..cache.lock().expect("scratch cache").usage
            },
        }
    }

    /// Obtain an empty table with space for exactly `entries` values.
    /// The grant check includes all other live tables. A short grant leaves
    /// the cache intact. An allocation failure can evict idle tables.
    pub fn table<T: Copy + Send + 'static>(&self, entries: usize) -> Result<ScratchTable<'_, T>> {
        let bytes = Layout::array::<T>(entries)
            .map_err(|_| Error::SizeOverflow)?
            .size();
        let rows = match &self.0 {
            Backing::Private(storage) => storage.borrow_mut().take(entries, bytes)?,
            Backing::Shared {
                cache,
                limit,
                leased,
            } => {
                let required = leased.get().checked_add(bytes).ok_or(Error::SizeOverflow)?;
                if required > *limit {
                    return Err(Error::ScratchLimit {
                        required,
                        limit: *limit,
                    });
                }
                let rows = cache.lock().expect("scratch cache").take(entries, bytes)?;
                leased.set(required);
                rows
            }
        };
        Ok(ScratchTable {
            pool: self,
            rows: Some(rows),
            entries,
            bytes,
        })
    }

    /// Request storage for an optional strategy. A short grant or failed
    /// reservation yields `None`. An invalid layout remains an error.
    pub fn optional_table<T: Copy + Send + 'static>(
        &self,
        entries: usize,
    ) -> Result<Option<ScratchTable<'_, T>>> {
        match self.table(entries) {
            Ok(table) => Ok(Some(table)),
            Err(Error::ScratchLimit { .. } | Error::AllocationFailed) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

/// A checked, initially empty table. Borrow the occupied rows as a slice.
/// Releasing the table clears all entries, including on early return.
///
/// ```compile_fail
/// use staged_compute::{ScratchPool, ScratchTable};
/// fn escape(pool: &ScratchPool) -> ScratchTable<'static, u32> {
///     pool.table(3).unwrap()
/// }
/// ```
pub struct ScratchTable<'a, T: Copy + Send + 'static> {
    pool: &'a ScratchPool,
    #[expect(
        clippy::box_collection,
        reason = "reuse the same type-erasure box on checkout and return to the heterogeneous cache"
    )]
    rows: Option<Box<Vec<T>>>,
    entries: usize,
    bytes: usize,
}

impl<T: Copy + Send + 'static> ScratchTable<'_, T> {
    /// Maximum number of rows admitted for this lease. Use `len()` for occupancy.
    pub fn capacity(&self) -> usize {
        self.entries
    }

    /// Append one value without growing the allocation.
    pub fn push(&mut self, value: T) -> Result<()> {
        let rows = self.rows.as_mut().expect("live table");
        if rows.len() == self.entries {
            return Err(Error::LengthMismatch);
        }
        rows.push(value);
        Ok(())
    }

    /// Initialize any unoccupied rows up to the admitted length.
    pub fn fill_remaining(&mut self, value: T) {
        self.rows
            .as_mut()
            .expect("live table")
            .resize(self.entries, value);
    }
}

impl<T: Copy + Send + 'static> Deref for ScratchTable<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.rows.as_ref().expect("live table")
    }
}

impl<T: Copy + Send + 'static> DerefMut for ScratchTable<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.rows.as_mut().expect("live table")
    }
}

impl<T: Copy + Send + 'static> Drop for ScratchTable<'_, T> {
    fn drop(&mut self) {
        let mut rows = self.rows.take().expect("live table");
        rows.clear();
        let returned = Cached {
            entries: self.entries,
            bytes: self.bytes,
            rows,
        };
        let release = |storage: &mut Storage| {
            storage.live -= 1;
            storage.usage.leased_bytes -= self.bytes;
            storage.idle.push(returned);
        };
        match &self.pool.0 {
            Backing::Private(storage) => release(&mut storage.borrow_mut()),
            Backing::Shared { cache, leased, .. } => {
                leased.set(leased.get() - self.bytes);
                release(&mut cache.lock().expect("scratch cache"));
            }
        }
    }
}
