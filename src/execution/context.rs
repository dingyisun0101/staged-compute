use crate::backend::Memory;
use crate::{Buffer, CpuResources, Error, KernelContext, Phase, ResourceLease, Result};
use std::cell::Cell;
#[cfg(feature = "cpu")]
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, atomic::Ordering};

/// Bounded native scopes share the pool; full JIT/GPU contexts own it exclusively.
/// Hold through checked completion so asynchronous JIT work cannot outlive admission.
static BACKEND_ADMISSION: std::sync::RwLock<()> = std::sync::RwLock::new(());

thread_local! {
    /// Prevents same-thread recursion from deadlocking the non-reentrant CPU arena.
    static IN_SCOPE: Cell<bool> = const { Cell::new(false) };
}

/// Restores scope-entry state on every return and unwind path.
struct ScopeEntry {
    previous: bool,
    nested: bool,
}
impl ScopeEntry {
    /// A bounded grant may reenter from its native envelope, at effective width one.
    fn enter(context: &ExecutionContext) -> Result<Self> {
        #[cfg(not(feature = "cpu"))]
        let _ = context;
        #[cfg(feature = "cpu")]
        if let Some(grant) = cubecl_cpu::native::active_grant() {
            if context.resources().is_bounded() && grant == context.resources().identity() {
                return Ok(Self {
                    previous: IN_SCOPE.with(|active| active.replace(true)),
                    nested: true,
                });
            }
            return Err(Error::new(
                Phase::Execution,
                "native CPU jobs may enter only their own bounded grant; cross-grant and full-backend recursion are unavailable",
            ));
        }
        let previous = IN_SCOPE.with(Cell::get);
        if previous {
            return Err(Error::new(
                Phase::Execution,
                "nested execution scope; compose definitions instead",
            ));
        }
        IN_SCOPE.with(|active| active.set(true));
        Ok(Self {
            previous,
            nested: false,
        })
    }
}
impl Drop for ScopeEntry {
    fn drop(&mut self) {
        IN_SCOPE.with(|active| active.set(self.previous));
    }
}

/// Execution environment selected once and retained by prepared/live objects.
#[derive(Clone)]
pub struct ExecutionContext {
    /// Shared runtime, immutable resource grant and accounting owner.
    pub(crate) inner: Arc<Inner>,
}

/// Shared lifetime of one backend context, including external admission ownership.
pub(crate) struct Inner {
    /// Serializes coherent accesses within a mixed context, independently of CPU pools.
    #[cfg(feature = "cuda")]
    pub(crate) execution: std::sync::Mutex<()>,
    /// Transfer telemetry only exists in GPU-enabled builds.
    #[cfg(feature = "cuda")]
    pub(crate) metrics: super::configuration::TransferMetrics,
    /// Immutable execution policy; CPU-only contexts never probe CUDA.
    pub(crate) mode: crate::ExecutionMode,
    /// Preserved optional-backend fallback diagnostic.
    pub(crate) gpu_diagnostic: Option<crate::BackendDiagnostic>,
    /// At most one admitted CUDA device in this implementation generation.
    #[cfg(feature = "cuda")]
    pub(crate) gpu: Option<Arc<crate::backend::Cuda>>,
    /// Granted capacity and optional buffer-byte limit.
    pub(crate) resources: CpuResources,
    /// Immutable CPU-controller diagnostics, allocated only when explicitly queried.
    cpu_placement: std::sync::OnceLock<crate::PlacementReport>,
    /// Shared accounting retained independently by every allocated buffer.
    pub(crate) memory: Arc<Memory>,
    /// External admission guard retained until every context owner drops.
    pub(crate) _lease: Option<Arc<dyn ResourceLease>>,
    /// Optional real CPU implementation, absent in definition-only builds.
    #[cfg(feature = "cpu")]
    pub(crate) cpu: crate::backend::Cpu,
}

impl ExecutionContext {
    /// Creates a standalone CPU context using the entire process-visible CPU set.
    ///
    /// The caller owns admission policy. No numerical operation runs here.
    /// Definition-only builds return an explicit feature-disabled error.
    pub fn cpu() -> Result<Self> {
        Self::cpu_with_resources(CpuResources::process()?, None)
    }

    /// Creates a context from a caller's CPU allocation and lifetime guard.
    ///
    /// Bounded grants support native CPU work; full grants also support CubeCL JIT.
    /// The optional lease is retained by plans, live instances and allocations.
    pub fn cpu_with_resources(
        resources: CpuResources,
        lease: Option<Arc<dyn ResourceLease>>,
    ) -> Result<Self> {
        resources.validate()?;
        #[cfg(feature = "cpu")]
        {
            let memory = Arc::new(Memory {
                used: AtomicUsize::new(0),
                limit: resources.memory_limit(),
            });
            let cpu = crate::backend::Cpu::new()?;
            Ok(Self {
                inner: Arc::new(Inner {
                    #[cfg(feature = "cuda")]
                    execution: std::sync::Mutex::new(()),
                    #[cfg(feature = "cuda")]
                    metrics: Default::default(),
                    mode: crate::ExecutionMode::Cpu,
                    gpu_diagnostic: None,
                    #[cfg(feature = "cuda")]
                    gpu: None,
                    resources,
                    cpu_placement: std::sync::OnceLock::new(),
                    memory,
                    _lease: lease,
                    cpu,
                }),
            })
        }
        #[cfg(not(feature = "cpu"))]
        {
            let _ = (resources, lease);
            Err(Error::new(
                Phase::Backend,
                "CPU execution requires the cpu feature",
            ))
        }
    }

    /// Returns the actual accepted CPU allocation, not a worker-thread count.
    pub fn resources(&self) -> &CpuResources {
        &self.inner.resources
    }

    /// Runs an admitted native CPU envelope using the existing shared worker pool.
    ///
    /// Jobs may borrow their inputs and all jobs drain before return or failure.
    /// A one-thread grant runs entirely on the caller without starting workers.
    /// Within a bounded envelope, numerical execution using this same grant is
    /// allowed and its nested native scopes run inline at width one. Entering a
    /// different grant or a full JIT/GPU context from a job is rejected.
    ///
    /// ```
    /// use staged_compute::{CpuResources, ExecutionContext};
    /// let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(1)?, None)?;
    /// let mut results = [0_u32; 4];
    /// context.cpu_scope(|jobs| {
    ///     for result in &mut results {
    ///         jobs.spawn(|| *result = 4);
    ///     }
    /// })?;
    /// assert_eq!(results, [4; 4]);
    /// # Ok::<(), staged_compute::Error>(())
    /// ```
    #[cfg(feature = "cpu")]
    pub fn cpu_scope<'env, F, R>(&self, operation: F) -> Result<R>
    where
        F: for<'scope> FnOnce(&'scope crate::CpuScope<'scope, 'env>) -> R,
    {
        self.scope_on(
            crate::ExecutionTarget::Cpu,
            Phase::Execution,
            Vec::new(),
            |kernel| kernel.cpu_scope(operation),
        )
    }

    /// CPU controller choice depends only on this immutable environment. Derived
    /// values borrow this report instead of allocating the same diagnostic string.
    pub(super) fn cpu_placement_report(&self) -> &crate::PlacementReport {
        self.inner
            .cpu_placement
            .get_or_init(|| self.placement_for(crate::ExecutionProfile::Cpu))
    }

    /// Returns charged payload bytes of live buffers and typed CPU allocations.
    ///
    /// This excludes upstream allocation overhead, caches and host observations.
    pub fn resident_bytes(&self) -> usize {
        let bytes = self.inner.memory.used.load(Ordering::Acquire);
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.inner.gpu {
            return bytes.saturating_add(gpu.memory.used.load(Ordering::Acquire));
        }
        bytes
    }

    /// Returns a process-local identity used only for buffer ownership validation.
    pub(crate) fn identity(&self) -> usize {
        // Every buffer retains this accounting allocation. Its address cannot
        // be reused while a buffer survives the context that created it.
        Arc::as_ptr(&self.inner.memory) as usize
    }

    /// Full backends acquire exclusivity lazily; independent host-only scopes
    /// retain their existing ability to overlap without touching the pool.
    #[cfg(feature = "cpu")]
    pub(crate) fn exclusive_backend() -> std::sync::RwLockWriteGuard<'static, ()> {
        BACKEND_ADMISSION
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Runs one bounded backend scope and drains pending work even after failure.
    ///
    /// All incoming and newly allocated buffers remain alive through checked
    /// completion. Panics become failures; cleanup never fabricates success.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn scope<T>(
        &self,
        phase: Phase,
        incoming: Vec<Buffer>,
        operation: impl FnOnce(&KernelContext<'_>) -> Result<T>,
    ) -> Result<T> {
        self.scope_on(crate::ExecutionTarget::Cpu, phase, incoming, operation)
    }

    /// Enters a bound target while preserving stable stream identity and completion.
    pub(crate) fn scope_on<T>(
        &self,
        target: crate::ExecutionTarget,
        phase: Phase,
        incoming: Vec<Buffer>,
        operation: impl FnOnce(&KernelContext<'_>) -> Result<T>,
    ) -> Result<T> {
        let entry = ScopeEntry::enter(self)?;
        if self.resources().is_bounded()
            && (target != crate::ExecutionTarget::Cpu || !incoming.is_empty())
        {
            return Err(Error::new(
                Phase::Resource,
                "bounded CPU grants admit native CPU values only",
            ));
        }
        let _grant =
            (!entry.nested && self.resources().is_bounded()).then(|| self.resources().enter());
        // Never upgrade or reacquire admission in a nested native job. Its outer
        // scope owns the grant and cannot release it until every job has drained.
        let _native = (!entry.nested && self.resources().is_bounded()).then(|| {
            BACKEND_ADMISSION
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        #[cfg(feature = "cuda")]
        let _execution = self.inner.gpu.as_ref().map(|_| {
            self.inner
                .execution
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        });
        let run = || {
            let context = KernelContext::new(self, incoming, target)?;
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| operation(&context)))
                    .unwrap_or_else(|payload| {
                        let message = payload
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| payload.downcast_ref::<&str>().copied())
                            .unwrap_or("operation panicked");
                        Err(Error::new(phase, message))
                    });
            if result.is_err() {
                context.fail_writes();
            }
            let completion = context.finish();
            match (result, completion) {
                (Ok(value), Ok(())) => Ok(value),
                (Err(error), Ok(())) => Err(error),
                (Ok(_), Err(error)) => Err(error),
                (Err(error), Err(cleanup)) => Err(Error::caused_by(phase, error)
                    .in_operation(format!("completion also failed: {cleanup}"))),
            }
        };
        #[cfg(feature = "cpu")]
        {
            if self.resources().is_bounded() {
                run()
            } else {
                self.inner.cpu.stream.enter(run)
            }
        }
        #[cfg(not(feature = "cpu"))]
        {
            run()
        }
    }
}
