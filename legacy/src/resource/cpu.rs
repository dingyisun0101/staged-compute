use crate::{Error, Phase, Result};
use std::sync::{Arc, Mutex, MutexGuard};

/// Lifetime owner of a caller's granted execution resources.
///
/// Implementors keep admission active until their final owner is dropped.
/// This is a lifetime contract, not a scheduler or an assertion of OS isolation.
pub trait ResourceLease: Send + Sync + 'static {}

/// A caller-owned CPU allocation, shared by every clone of this grant.
///
/// Full-capability allocations admit CubeCL JIT and reserve the whole visible
/// CPU set. Bounded allocations admit precompiled native Rust work only.
/// Capacity includes the calling thread; the caller still owns study admission.
#[derive(Clone, Debug)]
pub struct CpuResources {
    /// Capacity reserved by the external resource authority.
    capacity: usize,
    /// Optional maximum accounted payload bytes in live staged buffers.
    memory_bytes: Option<usize>,
    /// Identity and outer-entry exclusion survive resource/context cloning.
    grant: Arc<Grant>,
}

#[derive(Debug)]
struct Grant {
    /// Restricts every context sharing this identity to scoped native work.
    native_only: bool,
    /// Held by a bounded outer checked execution through completion.
    entry: Mutex<()>,
}

impl CpuResources {
    fn visible_capacity() -> Result<usize> {
        std::thread::available_parallelism()
            .map(usize::from)
            .map_err(|error| Error::caused_by(Phase::Resource, error))
    }

    /// Declares ownership of the process-visible CPU set for standalone execution.
    pub fn process() -> Result<Self> {
        let capacity = Self::visible_capacity()?;
        Ok(Self {
            capacity,
            memory_bytes: None,
            grant: Arc::new(Grant {
                native_only: false,
                entry: Mutex::new(()),
            }),
        })
    }

    /// Accepts a caller-granted exclusive capacity and rejects a partial CPU set.
    ///
    /// This does not establish exclusivity: the caller's lease owns that policy.
    pub fn exclusive(capacity: usize) -> Result<Self> {
        let available = Self::process()?;
        if capacity != available.capacity {
            return Err(Error::new(
                Phase::Resource,
                format!(
                    "CubeCL CPU requires the whole visible CPU set ({}); allocation {capacity} cannot be enforced",
                    available.capacity
                ),
            ));
        }
        Ok(available)
    }

    /// Accepts a fixed native-only allocation of `1..=available_parallelism()`.
    ///
    /// Clones share admission identity: their outer executions serialize instead
    /// of multiplying the allocation. Independent grants may execute concurrently
    /// in the same CPU worker pool. JIT/raw buffers and GPU execution are rejected
    /// before runtime initialization. This does not acquire an external lease.
    pub fn bounded(capacity: usize) -> Result<Self> {
        let available = Self::visible_capacity()?;
        if capacity == 0 || capacity > available {
            return Err(Error::new(
                Phase::Resource,
                format!(
                    "native CPU allocation must be between 1 and {available}; requested {capacity}"
                ),
            ));
        }
        Ok(Self {
            capacity,
            memory_bytes: None,
            grant: Arc::new(Grant {
                native_only: true,
                entry: Mutex::new(()),
            }),
        })
    }

    /// Whether this grant admits only precompiled CPU work, excluding JIT/GPU.
    pub fn is_bounded(&self) -> bool {
        self.grant.native_only
    }

    /// Rechecks process capacity without replacing the caller's shared grant.
    pub(crate) fn validate(&self) -> Result<()> {
        let available = Self::visible_capacity()?;
        if self.capacity == 0
            || self.capacity > available
            || (!self.is_bounded() && self.capacity != available)
        {
            return Err(Error::new(
                Phase::Resource,
                "CPU allocation no longer fits the process-visible CPU set",
            ));
        }
        Ok(())
    }

    #[cfg(feature = "cpu")]
    pub(crate) fn identity(&self) -> usize {
        Arc::as_ptr(&self.grant) as usize
    }

    pub(crate) fn enter(&self) -> MutexGuard<'_, ()> {
        self.grant
            .entry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Limits accounted payload bytes of live staged buffer allocations.
    ///
    /// Empty raw buffers are charged one byte. Upstream allocation alignment,
    /// cached capacity, host snapshots, compiler memory and worker stacks are
    /// outside this budget; it is not a bound on process memory usage.
    pub fn with_memory_limit(mut self, bytes: usize) -> Self {
        self.memory_bytes = Some(bytes);
        self
    }

    /// Returns reserved CPU capacity, independently of backend worker count.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the optional staged resident-buffer limit.
    pub fn memory_limit(&self) -> Option<usize> {
        self.memory_bytes
    }
}
