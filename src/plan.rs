use crate::{
    Device, Element, Error, ExecutionContext, Fallback, Field, Measurement, Result, Selection,
    Transition,
    device::Policies,
    field::{Descriptor, Id},
    observe::Retention,
    transition::Kernel,
};
use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

/// Independent descriptions composed in program order.
#[derive(Default)]
pub struct Program {
    groups: Vec<Transition>,
    retained: Vec<Retention>,
    policies: Policies,
}

impl Program {
    /// Begin a program without a plan or any bound data.
    pub fn declare() -> Self {
        Self::default()
    }

    /// Append an effect. Its writes are discovered even if no caller observes them.
    #[must_use]
    pub fn transition(mut self, transition: Transition) -> Self {
        self.groups.push(transition);
        self
    }

    /// Plan a live observation or capture a historical value during instantiation.
    #[must_use]
    pub fn retain<R: Clone + Send + Sync + 'static>(
        mut self,
        measurement: &Measurement<R>,
    ) -> Self {
        if !self.retained.iter().any(|r| &r.id == measurement.id()) {
            self.retained.push(measurement.retention());
        }
        self
    }

    /// Add a placement policy for all operations in this program.
    #[must_use]
    pub fn select_device(mut self, selection: Selection) -> Self {
        self.policies.add(selection);
        self
    }

    /// Resolve identities, logical versions, resource admission and placement once.
    pub fn prepare(&self, context: &ExecutionContext) -> Result<Plan> {
        let mut data = Prepared::default();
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
                    operations: item.operations.clone(),
                },
            );
        }
        data.lower(&self.groups)?;
        if let Some(limit) = context.limit
            && data.bytes > limit
        {
            return Err(Error::MemoryLimit {
                required: data.bytes,
                limit,
            });
        }
        // The current resident ABI covers exactly one pair and its own reductions.
        // Multiple host instructions remain fully general.
        let candidate = match self.groups.as_slice() {
            [group] => group.candidate.as_ref().filter(|gpu| {
                let op = &group.updates[0];
                self.retained.iter().all(|m| {
                    m.capability.as_ref() == Some(&gpu.id)
                        && m.inputs
                            .iter()
                            .map(|f| &f.id)
                            .eq(op.inputs.iter().map(|f| &f.id))
                })
            }),
            _ => None,
        };
        for (index, op) in self.groups.iter().flat_map(|g| &g.updates).enumerate() {
            let device =
                context.resolve(&self.policies, op.name, &op.policies, candidate, &mut data)?;
            data.instructions[index].device = device;
        }
        if candidate.is_none() {
            for item in &self.retained {
                context.resolve(
                    &self.policies,
                    item.name,
                    &Policies::default(),
                    None,
                    &mut data,
                )?;
            }
        }
        #[cfg(feature = "parallel")]
        if data.factory.is_none() {
            data.pool = context.pool.clone();
        }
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
    pub(crate) batch: u8,
    operations: Arc<[&'static str]>,
    pub(crate) first_output: usize,
    pub(crate) invoke: Arc<Kernel>,
}

impl Instruction {
    /// Make all private outputs visible to subsequent reads at the same logical instant.
    fn advance(&self, current: &mut [usize]) {
        for (&target, version) in self.targets.iter().zip(self.outputs()) {
            current[target] = version;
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
    operations: Arc<[&'static str]>,
}

/// Fields occupy the first slots. Each output gets a distinct private version.
/// Publication swaps the final versions into the first slots only after checked completion.
#[derive(Default)]
pub(crate) struct Prepared {
    slots: HashMap<Id, usize>,
    pub(crate) fields: Vec<Arc<Descriptor>>,
    pub(crate) instructions: Vec<Instruction>,
    pub(crate) publications: Vec<(usize, usize)>,
    pub(crate) retained: HashMap<Id, Retained>,
    pub(crate) initializers: Vec<(Id, Arc<crate::observe::Initializer>)>,
    pub(crate) fallbacks: Vec<Fallback>,
    pub(crate) bytes: usize,
    pub(crate) factory: Option<Arc<crate::provider::Factory>>,
    pub(crate) provider: Option<&'static str>,
    pub(crate) projection: Option<[u128; 2]>,
    #[cfg(feature = "parallel")]
    pub(crate) pool: Option<Arc<rayon::ThreadPool>>,
}

impl Prepared {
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
                for target in &op.inputs[..op.outputs] {
                    self.account(target.bytes)?;
                }
                let instruction = Instruction {
                    device: Device::Cpu,
                    name: op.name,
                    reads,
                    targets,
                    first_output: next,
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
    /// Projected [CPU, GPU] picoseconds per step when compared.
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
    /// Logical numerical storage per run, including all private outputs.
    pub fn storage_bytes(&self) -> usize {
        self.inner.bytes
    }
}
