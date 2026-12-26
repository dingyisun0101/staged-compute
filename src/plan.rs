use crate::{
    Device, Element, Error, ExecutionContext, Fallback, Field, Measurement, Result, Selection,
    Transition,
    device::Policies,
    field::{Descriptor, Id},
    observe::Retention,
    workspace::Kernel,
};
use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

/// Independent descriptions composed in program order.
pub struct Program {
    manifest: crate::Manifest,
    groups: Vec<Transition>,
    candidate: Option<crate::provider::Candidate>,
    retained: Vec<Retention>,
    policies: Policies,
    pub(crate) fixture: Option<crate::Fixture>,
}

impl Program {
    /// Begin a program without a plan or any bound data.
    pub(crate) fn new(manifest: crate::Manifest) -> Self {
        Self {
            manifest,
            groups: vec![],
            candidate: None,
            retained: vec![],
            policies: Policies::default(),
            fixture: None,
        }
    }

    /// Precision chosen before materialization.
    pub fn manifest(&self) -> crate::Manifest {
        self.manifest
    }

    /// Attach a lazy, isolated workload for setup calibration. Ordinary runs
    /// never evaluate it. Rebuilding the program invalidates old timings.
    #[must_use]
    pub fn with_fixture(mut self, fixture: crate::Fixture) -> Self {
        self.fixture = Some(fixture);
        self
    }

    fn changed(&mut self) {
        if let Some(fixture) = &mut self.fixture {
            fixture.invalidate();
        }
    }

    /// Append an effect. Its writes are discovered even if no caller observes them.
    #[must_use]
    pub fn transition(mut self, transition: Transition) -> Self {
        self.changed();
        // A whole-program implementation cannot cover a later appended effect.
        self.candidate = None;
        self.groups.push(transition);
        self
    }

    /// Offer a resident implementation for all transitions currently declared,
    /// including their ordering and validation rules. Adding another transition
    /// discards the offer. Retained measurements must also be supported.
    pub fn with_device_block<B: crate::DeviceBlock, P: Send + Sync + 'static>(
        mut self,
        fields: crate::DeviceBindings<B>,
        prepare: impl Fn() -> Result<P> + Send + Sync + 'static,
        instantiate: impl Fn(&P, crate::DeviceInputs<'_>) -> Result<B> + Send + Sync + 'static,
    ) -> Result<Self> {
        if self.candidate.is_some() {
            return Err(Error::IncompatibleProvider);
        }
        self.candidate = Some(fields.candidate(
            self.groups.iter().flat_map(|g| &g.updates),
            prepare,
            instantiate,
        )?);
        self.changed();
        Ok(self)
    }

    /// Plan a live observation or capture a historical value during instantiation.
    #[must_use]
    pub fn retain<R: Clone + Send + Sync + 'static>(
        mut self,
        measurement: &Measurement<R>,
    ) -> Self {
        if !self.retained.iter().any(|r| &r.id == measurement.id()) {
            self.changed();
            self.retained.push(measurement.retention());
        }
        self
    }

    /// Add a placement policy for all operations in this program.
    #[must_use]
    pub fn select_device(mut self, selection: Selection) -> Self {
        self.changed();
        self.policies.add(selection);
        self
    }

    /// Resolve identities, logical versions, resource admission and placement once.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<Plan> {
        if context
            .precision
            .is_some_and(|p| p.prepare(|m| m) != self.manifest)
        {
            return Err(Error::Kernel("program conflicts with execution precision"));
        }
        let mut data = Prepared {
            manifest: Some(self.manifest),
            ..Prepared::default()
        };
        if self
            .retained
            .iter()
            .any(|x| !x.manifest.compatible(self.manifest))
        {
            return Err(Error::Kernel(
                "measurement conflicts with the precision manifest",
            ));
        }
        if self.groups.is_empty() && self.retained.is_empty() {
            return Err(Error::EmptyTransition);
        }
        for group in &self.groups {
            for update in &group.updates {
                for desc in &update.inputs {
                    data.register(desc)?;
                }
            }
        }
        for item in &self.retained {
            for desc in item.inputs.iter() {
                data.register(desc)?;
            }
            let slots = data.resolve_reads(&item.inputs)?;
            let snapshot = if let Some(init) = &item.initial {
                data.account(item.bytes)?;
                let index = data.initializers.len();
                data.initializers.push((item.id.clone(), init.clone()));
                Some(index)
            } else {
                None
            };
            data.retained.insert(
                item.id.clone(),
                Retained {
                    slots,
                    snapshot,
                    reduction: None,
                    operations: item.operations.clone(),
                },
            );
        }
        if data
            .fields
            .iter()
            .any(|d| !d.manifest.compatible(self.manifest))
        {
            return Err(Error::Kernel("program mixes precision manifests"));
        }
        data.lower(&self.groups)?;
        data.assign_workspaces()?;
        // Compute admission once. A host-only overflow can still admit a resident block.
        data.host = data.host_budget(context.limit);
        #[cfg(feature = "parallel")]
        if let Some(profiles) = &context.cpu_profiles
            && self.groups.iter().any(|g| g.cpu_workload.is_some())
        {
            // Do not apply one transition's measurements to a longer program.
            if let [group] = self.groups.as_slice()
                && let Some((name, items)) = group.cpu_workload
            {
                data.cpu_estimates = profiles.estimates(name, items)?;
            }
            data.missing_cpu_costs = data.cpu_estimates.is_empty();
        }
        // A candidate owns the whole ordered schedule. Admit every retained
        // measurement, resolve one placement and charge the block exactly once.
        let composed = if self.candidate.is_none() && context.gpu.is_some() {
            crate::schedule::compose(&self.groups)?
        } else {
            None
        };
        let candidate = self
            .candidate
            .as_ref()
            .or(composed.as_ref())
            .or(match self.groups.as_slice() {
                [group] => group.candidate.as_ref(),
                _ => None,
            })
            .filter(|gpu| self.retained.iter().all(|m| gpu.reduction(m).is_some()));
        let operations = self.groups.iter().flat_map(|g| &g.updates);
        if let Some(gpu) = candidate {
            for item in &self.retained {
                data.retained
                    .get_mut(&item.id)
                    .expect("registered measurement")
                    .reduction = gpu.reduction(item);
            }
            let local = operations
                .map(|op| (op.name, &op.policies))
                .collect::<Vec<_>>();
            let device = context.resolve(&self.policies, &local, Some(gpu), &mut data)?;
            for instruction in &mut data.instructions {
                instruction.device = device;
            }
        } else {
            for (index, op) in operations.enumerate() {
                data.instructions[index].device =
                    context.resolve(&self.policies, &[(op.name, &op.policies)], None, &mut data)?;
            }
            for item in &self.retained {
                context.resolve(
                    &self.policies,
                    &[(item.name, &Policies::default())],
                    None,
                    &mut data,
                )?;
            }
        }
        if data.factory.is_some() {
            data.host = None;
        } else {
            data.bytes = data.host.as_ref().ok_or(Error::SizeOverflow)?.bytes;
            if let Some(limit) = context.limit
                && data.bytes > limit
            {
                return Err(Error::MemoryLimit {
                    required: data.bytes,
                    limit,
                });
            }
            if data.missing_cpu_costs {
                return Err(Error::MissingCostEvidence);
            }
            #[cfg(feature = "parallel")]
            if context.cpu_profiles.is_none()
                || data
                    .cpu_estimates
                    .first()
                    .is_some_and(|best| best.workers > 1)
            {
                data.pool = context.pool.clone();
            }
        }
        data.guards.clone_from(&context.guards);
        Ok(Plan {
            inner: Arc::new(data),
        })
    }
}

/// One logical operation in a host or resident plan. Read slots begin with the preceding versions of all targets.
pub struct Instruction {
    device: Device,
    pub(crate) name: &'static str,
    pub(crate) reads: Box<[usize]>,
    targets: Box<[usize]>,
    pub(crate) batch: [u8; 2],
    operations: Arc<[&'static str]>,
    pub(crate) first_output: usize,
    /// Prefix of the plan's buffer moves completed on entering this instruction.
    pub(crate) moves_end: usize,
    pub(crate) invoke: Kernel,
}

impl Instruction {
    /// Make all private outputs visible to subsequent reads at the same logical instant.
    fn advance(&self, current: &mut [usize]) {
        for (&target, version) in self.targets.iter().zip(self.outputs()) {
            current[target] = version;
        }
    }

    /// Local host reservation, including any managed pools. Sequential pools
    /// can share backing storage, so use [Plan::storage_bytes] for the total.
    pub fn host_workspace_bytes(&self) -> usize {
        match &self.invoke {
            Kernel::Shared(_) => 0,
            Kernel::Local { bytes, .. } => *bytes,
        }
    }

    /// Consumer-supplied label.
    pub fn name(&self) -> &'static str {
        self.name
    }
    /// Operations in the declared chain, before any fusion.
    pub fn operations(&self) -> &[&'static str] {
        &self.operations
    }
    /// Physical device chosen in preparation.
    pub fn device(&self) -> Device {
        self.device
    }
    /// Input slots including any earlier versions needed by this instruction.
    pub fn reads(&self) -> &[usize] {
        &self.reads
    }
    /// Authoritative field slots in kernel output order.
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }
    /// Consecutive private versions produced by this dispatch.
    pub fn outputs(&self) -> std::ops::Range<usize> {
        self.first_output..self.first_output + self.targets.len()
    }
}

/// A prepared observation uses published slots, independent of intermediate version numbers.
pub(crate) struct Retained {
    pub(crate) slots: Box<[usize]>,
    pub(crate) snapshot: Option<usize>,
    pub(crate) reduction: Option<usize>,
    pub(crate) operations: Arc<[&'static str]>,
}

/// Fields occupy the first slots. Each output gets a distinct logical version.
/// Publication swaps the final versions into the first slots only after checked completion.
#[derive(Default)]
pub(crate) struct Prepared {
    manifest: Option<crate::Manifest>,
    slots: HashMap<Id, usize>,
    pub(crate) fields: Vec<Arc<Descriptor>>,
    pub(crate) instructions: Vec<Instruction>,
    pub(crate) publications: Vec<(usize, usize)>,
    pub(crate) retained: HashMap<Id, Retained>,
    pub(crate) initializers: Vec<(Id, Arc<crate::observe::Initializer>)>,
    pub(crate) fallbacks: Vec<Fallback>,
    pub(crate) bytes: usize,
    /// Peak private host output storage after buffer reuse.
    private_bytes: usize,
    /// Prepared scratch layout for the host path only.
    pub(crate) host: Option<HostBudget>,
    /// Ordered transfers of expired private buffers into later logical slots.
    pub(crate) moves: Vec<(usize, usize)>,
    pub(crate) factory: Option<Arc<crate::provider::Factory>>,
    pub(crate) provider: Option<&'static str>,
    pub(crate) projection: Option<[u128; 2]>,
    /// Ranked once before device placement. The first entry is the CPU winner.
    pub(crate) cpu_estimates: Vec<crate::CpuEstimate>,
    pub(crate) missing_cpu_costs: bool,
    pub(crate) exchange: Option<crate::HostExchange>,
    #[cfg(feature = "parallel")]
    pub(crate) pool: Option<Arc<rayon::ThreadPool>>,
    // Last so pool and provider resources are dropped before admission.
    guards: Vec<crate::device::ResourceGuard>,
}

/// Storage required by a host candidate before device selection. An
/// infeasible limit reports the smallest legal footprint for diagnostics.
pub(crate) struct HostBudget {
    pub(crate) bytes: usize,
    pub(crate) shared_scratch: Option<usize>,
    /// Empty for private tables. Otherwise one slot per fixed declaration.
    pub(crate) slots: Vec<usize>,
}

impl Prepared {
    /// Try private workspaces first. Under pressure share compatible fixed
    /// tables before shrinking variable caches, which can cause allocation churn.
    fn host_budget(&self, limit: Option<usize>) -> Option<HostBudget> {
        let base = self.bytes.checked_add(self.private_bytes)?;
        let private = self.instructions.iter().try_fold(base, |bytes, op| {
            bytes.checked_add(op.host_workspace_bytes())
        });
        if let Some(bytes) = private
            && limit.is_none_or(|limit| bytes <= limit)
        {
            return Some(HostBudget {
                bytes,
                shared_scratch: None,
                slots: Vec::new(),
            });
        }
        let limit = limit?;
        let mut fixed = base;
        let mut separate = Some(0_usize);
        let mut peak = 0;
        let mut slots = Vec::new();
        let mut assigned = HashMap::new();
        let mut next = 0;
        for (index, op) in self.instructions.iter().enumerate() {
            let Kernel::Local {
                bytes,
                pooled,
                fixed: tables,
                ..
            } = &op.invoke
            else {
                continue;
            };
            let mut opaque = bytes - pooled;
            for &spec in tables.iter() {
                opaque -= spec.bytes;
                // The nth simultaneous occurrence of a layout needs its own
                // slot. Its next instruction can reuse that slot only after
                // all partitions of this instruction have joined.
                let (last, used, group) = assigned.entry(spec).or_insert((index, 0, Vec::new()));
                if *last != index {
                    *last = index;
                    *used = 0;
                }
                if *used == group.len() {
                    fixed = fixed.checked_add(spec.bytes)?;
                    group.push(next);
                    next += 1;
                }
                slots.push(group[*used]);
                *used += 1;
            }
            fixed = fixed.checked_add(opaque)?;
            separate = separate.and_then(|n| n.checked_add(*pooled));
            peak = peak.max(*pooled);
        }
        if let Some(bytes) = separate.and_then(|n| fixed.checked_add(n))
            && bytes <= limit
        {
            return Some(HostBudget {
                bytes,
                shared_scratch: None,
                slots,
            });
        }
        // The largest sum of zipped pool limits bounds simultaneous leases.
        // Use any extra capacity to keep different idle layouts available.
        let minimum = fixed.checked_add(peak)?;
        Some(HostBudget {
            bytes: minimum.max(limit),
            shared_scratch: limit.checked_sub(fixed),
            slots,
        })
    }

    fn account(&mut self, bytes: usize) -> Result<()> {
        self.bytes = self.bytes.checked_add(bytes).ok_or(Error::SizeOverflow)?;
        Ok(())
    }

    fn register(&mut self, desc: &Arc<Descriptor>) -> Result<()> {
        if let Entry::Vacant(slot) = self.slots.entry(desc.id.clone()) {
            slot.insert(self.fields.len());
            self.fields.push(desc.clone());
            self.account(desc.bytes)?;
        }
        Ok(())
    }

    pub(crate) fn resolve_reads(&self, inputs: &[Arc<Descriptor>]) -> Result<Box<[usize]>> {
        inputs
            .iter()
            .map(|d| self.slots.get(&d.id).copied().ok_or(Error::UnknownField))
            .collect()
    }

    /// Compute live intervals only after all aliases and logical versions are resolved.
    /// Every dispatch can read its inputs until it returns. Final outputs stay live
    /// through publication, and original fields stay untouched for rollback.
    fn assign_workspaces(&mut self) -> Result<()> {
        let base = self.fields.len();
        let count = self
            .instructions
            .last()
            .map_or(0, |op| op.outputs().end - base);
        let mut last = vec![0; count];
        let mut owners = Vec::with_capacity(count);
        for (i, op) in self.instructions.iter().enumerate() {
            owners.extend_from_slice(op.targets());
            for &slot in op.reads() {
                if slot >= base {
                    last[slot - base] = i;
                }
            }
        }
        for &(_, slot) in &self.publications {
            last[slot - base] = self.instructions.len();
        }
        let mut release = vec![Vec::new(); self.instructions.len()];
        for (offset, at) in last.into_iter().enumerate() {
            if let Some(expired) = release.get_mut(at) {
                expired.push(offset + base);
            }
        }
        let mut free = HashMap::<_, Vec<usize>>::new();
        for (op, expired) in self.instructions.iter_mut().zip(release) {
            for (slot, &target) in op.outputs().zip(op.targets()) {
                let desc = &self.fields[target];
                if let Some(old) = free.get_mut(&desc.layout()).and_then(Vec::pop) {
                    self.moves.push((old, slot));
                } else {
                    self.private_bytes = self
                        .private_bytes
                        .checked_add(desc.bytes)
                        .ok_or(Error::SizeOverflow)?;
                }
            }
            op.moves_end = self.moves.len();
            for slot in expired {
                let layout = self.fields[owners[slot - base]].layout();
                free.entry(layout).or_default().push(slot);
            }
        }
        Ok(())
    }

    /// Ordered writes become visible immediately in the private version table.
    /// Simultaneous writes become visible together at the end of the group.
    fn lower(&mut self, groups: &[Transition]) -> Result<()> {
        let count = self.fields.len();
        let mut current: Vec<_> = (0..count).collect();
        let mut next = count;
        for group in groups {
            let start = self.instructions.len();
            for op in &group.updates {
                let reads = op
                    .inputs
                    .iter()
                    .map(|d| current[self.slots[&d.id]])
                    .collect();
                let targets = self.resolve_reads(&op.inputs[..op.outputs])?;
                let instruction = Instruction {
                    device: Device::Cpu,
                    name: op.name,
                    reads,
                    targets,
                    first_output: next,
                    moves_end: 0,
                    batch: op.batch,
                    operations: op.operations.clone(),
                    invoke: op.invoke.clone(),
                };
                next += op.outputs;
                if group.ordered {
                    instruction.advance(&mut current);
                }
                self.instructions.push(instruction);
            }
            if !group.ordered {
                for op in &self.instructions[start..] {
                    op.advance(&mut current);
                }
            }
        }
        self.publications = current
            .into_iter()
            .enumerate()
            .filter(|(target, last)| target != last)
            .collect();
        Ok(())
    }
}

/// Immutable plan. Clones share the resolved program, never the run's writable storage.
#[derive(Clone)]
pub struct Plan {
    pub(crate) inner: Arc<Prepared>,
}

impl Plan {
    /// Manifest verified over every read, write and retained dependency.
    pub fn manifest(&self) -> crate::Manifest {
        self.inner.manifest.expect("prepared program")
    }
    /// Resolve a declaration by identity, independent of its shape.
    pub fn slot<T: Element>(&self, field: &Field<T>) -> Option<usize> {
        self.inner.slots.get(&field.desc.id).copied()
    }
    /// Number of fields that must be bound, including read-only dependencies.
    pub fn input_count(&self) -> usize {
        self.inner.fields.len()
    }
    /// Distinct fields advanced by one complete step.
    pub fn state_count(&self) -> usize {
        self.inner.publications.len()
    }
    /// Whether this plan writes the given identity.
    pub fn is_state<T: Element>(&self, field: &Field<T>) -> bool {
        self.slot(field)
            .is_some_and(|slot| self.inner.publications.iter().any(|&(i, _)| i == slot))
    }
    /// Count of explicitly retained observations, counted once per identity.
    pub fn retained_count(&self) -> usize {
        self.inner.retained.len()
    }
    /// Resolve a retained measurement to the published slots it reads.
    pub fn retained_reads<R: Clone + Send + Sync + 'static>(
        &self,
        measurement: &Measurement<R>,
    ) -> Option<&[usize]> {
        self.inner
            .retained
            .get(measurement.id())
            .map(|r| r.slots.as_ref())
    }
    /// Inspect the logical operations for one retained expression.
    pub fn retained_operations<R: Clone + Send + Sync + 'static>(
        &self,
        measurement: &Measurement<R>,
    ) -> Option<&[&'static str]> {
        self.inner
            .retained
            .get(measurement.id())
            .map(|r| r.operations.as_ref())
    }
    /// Selected resident implementation or host executor.
    pub fn provider(&self) -> &'static str {
        #[cfg(feature = "parallel")]
        if self.inner.pool.is_some() {
            return "rayon";
        }
        self.inner.provider.unwrap_or("host")
    }
    /// Per-step exchange budget of the selected mixed block.
    pub fn host_exchange(&self) -> Option<crate::HostExchange> {
        self.inner.exchange
    }
    /// Eligible CPU strategies in increasing (time, worker count) order.
    /// An empty slice means no matching CPU profile was evaluated. The first
    /// estimate remains the best CPU option even when a resident path wins.
    pub fn cpu_estimates(&self) -> &[crate::CpuEstimate] {
        &self.inner.cpu_estimates
    }
    /// Serial and fastest eligible pooled CPU picoseconds per step.
    /// Returns no pair when the ceiling permits only the serial estimate.
    pub fn projected_cpu_costs(&self) -> Option<[u128; 2]> {
        let costs = self.cpu_estimates();
        let serial = costs.iter().find(|cost| cost.workers == 1)?;
        let pooled = costs.iter().find(|cost| cost.workers > 1)?;
        Some([serial.step_ps, pooled.step_ps])
    }
    /// Selected CPU concurrency, including one for a serial caller. Resident
    /// blocks report no host pool, including mixed blocks with host orchestration.
    pub fn cpu_workers(&self) -> Option<usize> {
        if self.inner.factory.is_some() {
            return None;
        }
        #[cfg(feature = "parallel")]
        if let Some(pool) = &self.inner.pool {
            return Some(
                self.cpu_estimates()
                    .first()
                    .map_or_else(|| pool.current_num_threads(), |cost| cost.workers),
            );
        }
        Some(1)
    }
    /// Best eligible CPU and resident picoseconds per step, including any mixed traffic.
    pub fn projected_costs(&self) -> Option<[u128; 2]> {
        self.inner.projection
    }
    /// Prepared instructions in execution order.
    pub fn instructions(&self) -> &[Instruction] {
        &self.inner.instructions
    }
    /// Unmet preferences and the applicable reason for each dispatch.
    pub fn fallbacks(&self) -> &[Fallback] {
        &self.inner.fallbacks
    }
    /// Private version slots sharing storage, in execution order. Each pair
    /// identifies the prior last owner and its next use. Resident blocks manage
    /// their own workspaces and have no host moves.
    pub fn workspace_reuse(&self) -> &[(usize, usize)] {
        &self.inner.moves
    }
    /// Managed numerical storage per run, charging reused allocations once.
    pub fn storage_bytes(&self) -> usize {
        self.inner.bytes
    }
}
