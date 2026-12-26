//! Typed, preallocated host rows. The lifetime of a lease is exactly one
//! synchronous instruction, including any parallel partitions it joins.
use crate::{Error, Result, Workspace, scratch::SharedCache};
use std::{
    alloc::Layout,
    any::{Any, TypeId},
    ops::{Deref, DerefMut},
};

/// A fixed-capacity table of initialized rows. Declare it with [Self::workspace].
/// Each kernel starts with an empty table, even after an error or restore.
/// Use [Self::push] or [Self::fill_remaining] before borrowing the occupied
/// slice. The table never grows past its declared capacity.
///
/// ```
/// use staged_compute::{ExecutionContext, Field, FixedTable, Inputs, Program, Transition};
/// let manifest = staged_compute::Precision::Double.prepare(|m|m);
/// let mut x = manifest.field(staged_compute::Counter, [2])?;
/// let rows = FixedTable::<u64>::workspace(2)?;
/// let step = manifest.ordered(&mut x, |mut x| {
///     x.update_with_workspace("reverse", (), rows, |old, (), out, rows| {
///         for &value in old.iter().rev() {
///             rows.push(value)?;
///         }
///         out.copy_from_slice(rows);
///         Ok(())
///     })
/// })?;
/// let plan = manifest.program().transition(step).prepare(&ExecutionContext::declare())?;
/// let mut input = Inputs::new();
/// input.bind(&x, [2, 3])?;
/// let mut run = plan.instantiate(input)?;
/// run.execute()?;
/// assert_eq!(run.observe(&x)?, [3, 2]);
/// # Ok::<(), staged_compute::Error>(())
/// ```
pub struct FixedTable<T: Copy + Send + 'static> {
    rows: Vec<T>,
    entries: usize,
    slot: Option<usize>,
}

impl<T: Copy + Send + 'static> FixedTable<T> {
    /// Check the row layout now. A selected host plan allocates its buffers
    /// at instantiation. Equal types and capacities in sequential instructions
    /// may share one allocation under a tight memory limit.
    pub fn workspace(entries: usize) -> Result<Workspace<Self>> {
        let bytes = Layout::array::<T>(entries)
            .map_err(|_| Error::SizeOverflow)?
            .size();
        Ok(Workspace::fixed(Spec {
            element: TypeId::of::<T>(),
            entries,
            bytes,
        }))
    }

    /// Admitted row count, including for zero-sized elements.
    pub fn capacity(&self) -> usize {
        self.entries
    }

    /// Append one initialized row, returning [Error::LengthMismatch] at capacity.
    pub fn push(&mut self, value: T) -> Result<()> {
        if self.rows.len() == self.entries {
            return Err(Error::LengthMismatch);
        }
        self.rows.push(value);
        Ok(())
    }

    /// Initialize all remaining rows, preserving the existing prefix.
    pub fn fill_remaining(&mut self, value: T) {
        self.rows.resize(self.entries, value);
    }

    /// Allocate once for the first declaration of a slot. Later occurrences
    /// receive an empty Vec header until the instruction takes ownership.
    pub(crate) fn bind(entries: usize, setup: &mut Setup<'_>) -> Result<Self> {
        let slot = setup.slots.next().copied();
        let mut rows = Vec::new();
        if slot.is_none() || slot == Some(setup.tables.len()) {
            rows.try_reserve_exact(entries)
                .map_err(|_| Error::AllocationFailed)?;
            if slot.is_some() {
                setup
                    .tables
                    .try_reserve(1)
                    .map_err(|_| Error::AllocationFailed)?;
                setup.tables.push(Box::new(std::mem::take(&mut rows)));
            }
        }
        Ok(Self {
            rows,
            entries,
            slot,
        })
    }

    /// Swap only Vec headers. The plan guarantees an exact layout match.
    /// Clearing Copy rows releases no storage and exposes no stale entries.
    pub(crate) fn exchange(&mut self, tables: &mut [Storage]) {
        self.rows.clear();
        if let Some(slot) = self.slot {
            let backing = tables[slot]
                .downcast_mut::<Vec<T>>()
                .expect("prepared table type");
            std::mem::swap(&mut self.rows, backing);
        }
    }
}

impl<T: Copy + Send + 'static> Deref for FixedTable<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.rows
    }
}

impl<T: Copy + Send + 'static> DerefMut for FixedTable<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.rows
    }
}

/// A table can contain Copy rows without a Default implementation.
pub(crate) type Storage = Box<dyn Any + Send>;

/// Only identical layouts can share a slot. Equal byte sizes alone are insufficient.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) struct Spec {
    element: TypeId,
    pub(crate) entries: usize,
    pub(crate) bytes: usize,
}

/// Traverse host declarations in the same left-to-right order as admission.
/// Private plans have no slot assignments. Each run owns all backing storage.
pub(crate) struct Setup<'a> {
    pub(crate) cache: Option<&'a SharedCache>,
    pub(crate) slots: std::slice::Iter<'a, usize>,
    pub(crate) tables: &'a mut Vec<Storage>,
}
