//! Variable host storage. A run holds a private cache of empty, typed tables.
//! Only the table lease exposes the numerical data to a kernel.

use crate::{Error, Result, Workspace};
use std::{
    alloc::Layout,
    any::Any,
    cell::RefCell,
    ops::{Deref, DerefMut},
};

/// A snapshot of one scratch pool. These values describe storage only.
/// A numerical result must never depend on the cache history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolUsage {
    /// Bytes charged to the host operation at preparation.
    pub reserved_bytes: usize,
    /// Numerical bytes backing both live and cached tables.
    pub allocated_bytes: usize,
    /// Numerical capacity currently held by live tables.
    pub leased_bytes: usize,
    /// Successful allocations of nonempty numerical buffers since instantiation.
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

/// A bounded pool of typed host tables private to one operation in one run.
///
/// Simultaneous tables share the reservation. Dropping a table immediately
/// releases its whole capacity for reuse. Matching types and extents can reuse
/// backing storage. Unused buffers can be discarded to admit a different layout.
/// Never choose a different numerical law based on available scratch.
pub struct ScratchPool(RefCell<Storage>);

impl ScratchPool {
    /// Charge the maximum simultaneous numerical bytes once. Allocations
    /// are deferred until a kernel requests a table.
    pub fn workspace(bytes: usize) -> Workspace<Self> {
        Workspace::new(bytes, move || {
            Ok(Self(RefCell::new(Storage {
                usage: PoolUsage {
                    reserved_bytes: bytes,
                    allocated_bytes: 0,
                    leased_bytes: 0,
                    allocations: 0,
                },
                live: 0,
                idle: Vec::new(),
            })))
        })
    }

    /// Inspect the reservation, leases, backing storage and allocation count.
    pub fn usage(&self) -> PoolUsage {
        self.0.borrow().usage
    }

    /// Obtain an empty table with space for exactly `entries` values.
    /// The grant check includes all other live tables. A short grant leaves
    /// the cache intact. An allocation failure can evict idle tables.
    pub fn table<T: Copy + Send + 'static>(&self, entries: usize) -> Result<ScratchTable<'_, T>> {
        let bytes = Layout::array::<T>(entries)
            .map_err(|_| Error::SizeOverflow)?
            .size();
        let mut storage = self.0.borrow_mut();
        let usage = storage.usage;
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
        let live = storage.live.checked_add(1).ok_or(Error::SizeOverflow)?;
        let rows =
            if let Some(i) = storage.idle.iter().rposition(|v| {
                (v.entries == entries || size_of::<T>() == 0) && v.rows.is::<Vec<T>>()
            }) {
                storage
                    .idle
                    .swap_remove(i)
                    .rows
                    .downcast::<Vec<T>>()
                    .expect("matching cached type")
            } else {
                // Reserve the return slot now. Releasing a lease must be infallible.
                storage
                    .idle
                    .try_reserve(live)
                    .map_err(|_| Error::AllocationFailed)?;
                // Exact layout matches prevent a large old buffer from denying
                // another table that fits alongside the current request.
                while storage.usage.allocated_bytes > usage.reserved_bytes - bytes {
                    let (index, _) = storage
                        .idle
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, entry)| entry.bytes)
                        .expect("live tables fit");
                    storage.usage.allocated_bytes -= storage.idle.swap_remove(index).bytes;
                }
                let mut rows = Vec::<T>::new();
                rows.try_reserve_exact(entries)
                    .map_err(|_| Error::AllocationFailed)?;
                storage.usage.allocated_bytes += bytes;
                if bytes != 0 {
                    storage.usage.allocations = usage.allocations.saturating_add(1);
                }
                Box::new(rows)
            };
        storage.live = live;
        storage.usage.leased_bytes = required;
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
        let mut storage = self.pool.0.borrow_mut();
        storage.live -= 1;
        storage.usage.leased_bytes -= self.bytes;
        storage.idle.push(Cached {
            entries: self.entries,
            bytes: self.bytes,
            rows,
        });
    }
}
