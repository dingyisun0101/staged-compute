use crate::{CostProfile, Error, Result};
use Device::*;
use Selection::*;

/// A device class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// Synchronous host kernel.
    Cpu,
    /// A GPU provider is required to honor this choice.
    Gpu,
    /// A single prepared block with recurring numerical work on both CPU and GPU.
    Mixed,
}

/// A placement request. Automatic selection preserves inherited requirements and preferences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection<Choice = Device> {
    /// Choose among eligible implementations.
    #[default]
    Automatic,
    /// Honor this choice whenever possible and record any fallback.
    Preferred(Choice),
    /// Reject preparation when this choice is unavailable.
    Required(Choice),
}

/// Keep every distinct request until all three scopes can be checked jointly.
/// Only declaration and preparation use this list.
#[derive(Clone, Debug, Default)]
pub(crate) struct Policies(Vec<Selection>);

impl Policies {
    pub(crate) fn add(&mut self, choice: Selection) {
        if choice != Automatic && !self.0.contains(&choice) {
            self.0.push(choice);
        }
    }

    /// A coupled kernel must honor both outputs' placement policies.
    pub(crate) fn combined(&self, other: &Self) -> Self {
        let mut policies = self.clone();
        for &choice in &other.0 {
            policies.add(choice);
        }
        policies
    }

    fn scoped(&self, scope: Scope) -> impl Iterator<Item = (Scope, Selection)> + Clone {
        self.0.iter().copied().map(move |request| (scope, request))
    }
}

/// Origin of a device request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// Execution context.
    Context,
    /// Complete program.
    Program,
    /// Consumer-defined operation.
    Operation(&'static str),
}

/// Why a preferred device was unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// A closer preference wins an incompatible request.
    PreferredBy(Scope),
    /// The device provider failed to prepare.
    PreparationFailed,
    /// Device buffers do not fit the grant.
    MemoryLimit,
    /// A mandatory policy requires a different device.
    RequiredBy(Scope),
    /// The grant or program lacks a compatible GPU implementation.
    NoGpuProvider,
    /// A mixed provider needs explicit transfer and synchronization estimates.
    MissingTransferCost,
    /// The available implementation uses another placement class.
    IncompatiblePlacement,
}

/// A preference the plan could not honor for one instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fallback {
    /// Operation with an unmet preference.
    pub operation: &'static str,
    /// Origin of the unmet preference.
    pub scope: Scope,
    /// Preferred device.
    pub requested: Device,
    /// Cause of the fallback.
    pub reason: Reason,
}

/// Cost estimates for the connected block, amortized over one step. Include
/// observations and recurring transfers at the expected cadence in the fixed costs.
/// Rates are picoseconds per element for the complete granted CPU or GPU resources.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    /// CPU cost for each element.
    pub cpu_ps: u64,
    /// Resident block cost per element, including any CPU work in a mixed block.
    pub gpu_ps: u64,
    /// CPU fixed dispatch and observation cost per step.
    pub cpu_fixed_ns: u64,
    /// Fixed resident costs per step. Exclude traffic priced by [TransferCost].
    pub gpu_fixed_ns: u64,
}

impl Projection {
    fn costs(self, len: usize) -> Result<[u128; 2]> {
        let n = u128::try_from(len).map_err(|_| Error::SizeOverflow)?;
        let cost = |rate: u64, fixed: u64| {
            n.checked_mul(u128::from(rate))
                .and_then(|v| v.checked_add(1000 * u128::from(fixed)))
                .ok_or(Error::SizeOverflow)
        };
        Ok([
            cost(self.cpu_ps, self.cpu_fixed_ns)?,
            cost(self.gpu_ps, self.gpu_fixed_ns)?,
        ])
    }
}

/// Recurring traffic of a mixed block, per completed logical step.
/// Use upper bounds when occupancy determines the actual transfer length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostExchange {
    /// Bytes copied from the device to host.
    pub download_bytes: usize,
    /// Bytes copied from host to the device.
    pub upload_bytes: usize,
    /// Host waits for device work, including transfer completion.
    pub synchronizations: usize,
}

/// Charge a mixed provider for each direction and every synchronization.
/// Include host solver work in the provider's ordinary [Projection] terms.
#[derive(Clone, Copy, Debug)]
pub struct TransferCost {
    /// Picoseconds per device-to-host byte.
    pub download_ps: u64,
    /// Picoseconds per host-to-device byte.
    pub upload_ps: u64,
    /// Nanoseconds per synchronization.
    pub sync_ns: u64,
}

impl TransferCost {
    fn charge(self, exchange: HostExchange, base: u128) -> Result<u128> {
        let parts = [
            (exchange.download_bytes, u128::from(self.download_ps)),
            (exchange.upload_bytes, u128::from(self.upload_ps)),
            (exchange.synchronizations, u128::from(self.sync_ns) * 1000),
        ];
        parts.into_iter().try_fold(base, |total, (count, rate)| {
            u128::try_from(count)
                .ok()
                .and_then(|n| n.checked_mul(rate))
                .and_then(|cost| total.checked_add(cost))
                .ok_or(Error::SizeOverflow)
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) enum GpuCost {
    Unpriced,
    Linear(Projection),
    Profile(CostProfile),
}

/// An external reservation. Do not expose the owner's contents in debug dumps.
#[derive(Clone)]
pub(crate) struct ResourceGuard(std::sync::Arc<dyn Send + Sync>);

impl std::fmt::Debug for ResourceGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResourceGuard")
            .field("owners", &std::sync::Arc::strong_count(&self.0))
            .finish()
    }
}

/// Grants host execution and optional device and memory resources.
#[derive(Clone, Debug, Default)]
pub struct ExecutionContext {
    pub(crate) precision: Option<crate::Precision>,
    policies: Policies,
    pub(crate) gpu: Option<GpuCost>,
    transfer: Option<TransferCost>,
    pub(crate) calibration: Option<crate::Calibration>,
    #[cfg(feature = "parallel")]
    pub(crate) pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    #[cfg(feature = "parallel")]
    pub(crate) cpu_profiles: Option<crate::profile::CpuProfiles>,
    pub(crate) limit: Option<usize>,
    // Drop guards after the context's resource owners, including its pool.
    pub(crate) guards: Vec<ResourceGuard>,
}

impl ExecutionContext {
    /// Start with automatic placement.
    pub fn declare() -> Self {
        Self::default()
    }

    /// Require a single precision across this context and every program it runs.
    #[must_use]
    pub fn with_precision(mut self, precision: crate::Precision) -> Self {
        self.changed_grant();
        self.precision = Some(precision);
        self
    }
    /// Retain a host reservation across this context and every derived plan.
    ///
    /// Guards accumulate. Cloning a context or plan shares the reservation.
    /// This does not configure limits, start workers or acquire new capacity.
    #[must_use]
    pub fn with_resource_guard(mut self, guard: std::sync::Arc<dyn Send + Sync>) -> Self {
        self.guards.push(ResourceGuard(guard));
        self
    }

    /// Enable bounded setup trials when comparable estimates are missing.
    /// Reuse this context or its clones only within one execution environment.
    #[must_use]
    pub fn with_calibration(mut self, mut calibration: crate::Calibration) -> Self {
        calibration.invalidate();
        self.calibration = Some(calibration);
        self
    }

    /// A new grant must not reuse measurements made with the previous resources.
    fn changed_grant(&mut self) {
        if let Some(config) = &mut self.calibration {
            config.invalidate();
        }
    }

    /// Add a context policy without changing which devices are available.
    #[must_use]
    pub fn select_device(mut self, selection: Selection) -> Self {
        self.policies.add(selection);
        self
    }

    /// Limit managed numerical bytes per run. Repeated limits keep the tightest bound.
    #[must_use]
    pub fn memory_limit(mut self, bytes: usize) -> Self {
        self.changed_grant();
        self.limit = Some(self.limit.map_or(bytes, |limit| limit.min(bytes)));
        self
    }

    /// Admit a device without inventing performance measurements. Use an
    /// explicit placement, a bounded calibration or a memory constraint to
    /// decide between two viable implementations.
    #[must_use]
    pub fn grant_unpriced_gpu(mut self) -> Self {
        self.changed_grant();
        self.gpu = Some(GpuCost::Unpriced);
        self
    }

    /// Prefer registered GPU implementations. Missing or incompatible
    /// providers can fall back to CPU. Does not initialize a driver itself.
    #[must_use]
    pub fn prefer_gpu(self) -> Self {
        self.grant_unpriced_gpu().select_device(Preferred(Gpu))
    }

    /// Require a resident GPU plan. Preparation fails if none is available.
    #[must_use]
    pub fn require_gpu(self) -> Self {
        self.grant_unpriced_gpu().select_device(Required(Gpu))
    }

    /// Admit registered GPU implementations. No GPU is granted by default.
    #[must_use]
    pub fn grant_gpu(mut self, projection: Projection) -> Self {
        self.changed_grant();
        self.gpu = Some(GpuCost::Linear(projection));
        self
    }

    /// Admit GPU implementations with a measured [CostProfile] in place of
    /// a linear projection. Ranking outside the profile requires new evidence.
    #[must_use]
    pub fn grant_gpu_profile(mut self, profile: CostProfile) -> Self {
        self.changed_grant();
        self.gpu = Some(GpuCost::Profile(profile));
        self
    }

    /// Price recurring exchanges for mixed providers. A GPU grant is also
    /// necessary. Pure GPU implementations do not incur this additional charge.
    #[must_use]
    pub fn with_transfer_cost(mut self, cost: TransferCost) -> Self {
        self.changed_grant();
        self.transfer = Some(cost);
        self
    }

    /// Grant a fixed worker pool. This replaces any profiled CPU grant.
    #[cfg(feature = "parallel")]
    pub fn cpu_workers(mut self, count: std::num::NonZeroUsize) -> Result<Self> {
        self.changed_grant();
        self.cpu_profiles = None;
        self.pool = if count.get() == 1 {
            None
        } else {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(count.get())
                .build()
                .map_err(|e| Error::Provider(e.to_string()))?;
            Some(std::sync::Arc::new(pool))
        };
        Ok(self)
    }

    /// Rank the caller and one measured worker count.
    #[cfg(feature = "parallel")]
    pub fn grant_cpu_profile(self, profile: crate::CpuProfile) -> Result<Self> {
        self.grant_cpu_profiles(profile.workers, [profile])
    }

    /// Rank the serial caller and measured worker counts up to `ceiling`.
    /// Supply at least one profile, with distinct worker counts and identical
    /// workload, item counts and serial measurements. Input order is immaterial.
    /// A ceiling below all measured counts admits only the serial CPU path.
    ///
    /// The context and its clones share a single pool sized to the largest
    /// eligible count. Each plan bounds concurrency within that pool.
    ///
    /// ```
    /// use staged_compute::{CpuCostPoint, CpuProfile, ExecutionContext};
    /// let points = |small, large| [
    ///     CpuCostPoint { items: 100, serial_step_ps: 100, parallel_step_ps: small },
    ///     CpuCostPoint { items: 900, serial_step_ps: 900, parallel_step_ps: large },
    /// ];
    /// let two = CpuProfile::new("solver", 2.try_into()?, points(80, 500))?;
    /// let four = CpuProfile::new("solver", 4.try_into()?, points(130, 300))?;
    /// let ctx = ExecutionContext::declare().grant_cpu_profiles(4.try_into()?, [two, four])?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[cfg(feature = "parallel")]
    pub fn grant_cpu_profiles(
        self,
        ceiling: std::num::NonZeroUsize,
        profiles: impl IntoIterator<Item = crate::CpuProfile>,
    ) -> Result<Self> {
        let profiles = crate::profile::CpuProfiles::new(ceiling, profiles)?;
        if profiles.capacity.get() > rayon::max_num_threads() {
            return Err(Error::InvalidCostProfile);
        }
        let mut context = self.cpu_workers(profiles.capacity)?;
        context.cpu_profiles = Some(profiles);
        Ok(context)
    }

    /// Compare a whole resident block against host execution only after checking
    /// all requirements. The closest feasible preference wins before cost.
    pub(crate) fn resolve(
        &self,
        program: &Policies,
        operations: &[(&'static str, &Policies)],
        candidate: Option<&crate::provider::Candidate>,
        data: &mut crate::plan::Prepared,
    ) -> Result<Device> {
        let policies = self
            .policies
            .scoped(Scope::Context)
            .chain(program.scoped(Scope::Program))
            .chain(
                operations
                    .iter()
                    .flat_map(|(name, local)| local.scoped(Scope::Operation(name))),
            );
        let placement = if candidate.is_some_and(|c| c.exchange.is_some()) {
            Mixed
        } else {
            Gpu
        };
        let mut required = None;
        let mut preferred = None;
        for (scope, selection) in policies.clone() {
            match selection {
                Required(device) => match required {
                    Some((first, previous)) if previous != device => {
                        return Err(Error::ConflictingRequirements {
                            first,
                            second: scope,
                        });
                    }
                    None => required = Some((scope, device)),
                    _ => {}
                },
                Preferred(device) if device == Cpu || device == placement => {
                    preferred = Some((scope, device));
                }
                Preferred(_) => {}
                Automatic => {}
            }
        }
        let mut chosen = Cpu;
        let mut reason = Reason::NoGpuProvider;
        let priced = placement != Mixed || self.transfer.is_some();
        if let Some((scope, device)) = required
            && device != Cpu
            && (device != placement || !priced || self.gpu.is_none() || candidate.is_none())
        {
            return Err(Error::DeviceUnavailable { scope, device });
        }
        if let Some((scope, Cpu)) = required {
            reason = Reason::RequiredBy(scope);
        } else if !priced {
            reason = Reason::MissingTransferCost;
        } else if let (Some(cost), Some(gpu)) = (&self.gpu, candidate) {
            data.projection = match cost {
                GpuCost::Unpriced => None,
                GpuCost::Linear(linear) => Some(linear.costs(gpu.len)?),
                GpuCost::Profile(profile) => profile.costs(placement, gpu.name, gpu.len)?,
            };
            // Use the best eligible host cost. A device-only profile
            // supplies the host estimate only when no CPU comparison is requested.
            if data.missing_cpu_costs {
                data.projection = None;
            } else if let (Some(cpu), Some([host, _])) =
                (data.cpu_estimates.first(), &mut data.projection)
            {
                *host = cpu.step_ps;
            }
            if let (Some([_, gpu_ps]), Some(exchange)) = (&mut data.projection, gpu.exchange) {
                *gpu_ps = self
                    .transfer
                    .expect("priced provider")
                    .charge(exchange, *gpu_ps)?;
            }
            // Inputs and retained snapshots are common. Each provider pays
            // only for its own workspaces, before comparing preferences and costs.
            let gpu_bytes = data.bytes.checked_add(gpu.bytes);
            let host_bytes = data.host.as_ref().map(|b| b.bytes);
            let fits = |bytes: Option<usize>| {
                bytes.is_some_and(|n| self.limit.is_none_or(|limit| n <= limit))
            };
            if !fits(gpu_bytes) {
                if required.is_some() {
                    return Err(Error::MemoryLimit {
                        required: gpu_bytes.ok_or(Error::SizeOverflow)?,
                        limit: self.limit.ok_or(Error::SizeOverflow)?,
                    });
                }
                reason = Reason::MemoryLimit;
            } else if !fits(host_bytes)
                || match required.or(preferred) {
                    Some((_, device)) => device == placement,
                    None => {
                        let [cpu_ps, gpu_ps] = data.projection.ok_or(Error::MissingCostEvidence)?;
                        gpu_ps < cpu_ps
                    }
                }
            {
                if !fits(host_bytes) {
                    reason = Reason::MemoryLimit;
                }
                match (gpu.prepare)(data) {
                    Ok(factory) => {
                        data.factory = Some(factory);
                        data.provider = Some(gpu.name);
                        data.bytes = gpu_bytes.ok_or(Error::SizeOverflow)?;
                        data.exchange = gpu.exchange;
                        chosen = placement;
                    }
                    Err(e) if required.is_some() || !fits(host_bytes) => return Err(e),
                    Err(_) => reason = Reason::PreparationFailed,
                }
            } else if let Some((s, _)) = preferred {
                reason = Reason::PreferredBy(s);
            }
        }
        if chosen != Cpu && (required.is_some() || reason != Reason::MemoryLimit) {
            reason = if let Some((s, _)) = required {
                Reason::RequiredBy(s)
            } else {
                Reason::PreferredBy(preferred.map_or(Scope::Context, |x| x.0))
            };
        }
        for (scope, selection) in policies {
            if let Preferred(requested) = selection
                && requested != chosen
            {
                data.fallbacks.push(Fallback {
                    operation: match scope {
                        Scope::Operation(name) => name,
                        _ => operations[0].0,
                    },
                    scope,
                    requested,
                    reason: if requested != Cpu
                        && requested != placement
                        && candidate.is_some()
                        && required.is_none()
                    {
                        Reason::IncompatiblePlacement
                    } else {
                        reason
                    },
                });
            }
        }
        Ok(chosen)
    }
}
