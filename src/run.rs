use crate::{
    Error, Inputs, Observable, Partitions, Plan, Result,
    field::Buffer,
    observe::Snapshot,
    provider::ReductionTarget,
    read::Frame,
    workspace::{Kernel, Local},
};
use std::sync::Arc;

/// Conversion target for Plan::instantiate. Callers pass Inputs or &Inputs directly.
pub enum Bindings<'a> {
    /// Copy only the fields this plan reads.
    Borrowed(&'a Inputs),
    /// Transfer the original allocations.
    Owned(Inputs),
}
impl<'a> From<&'a Inputs> for Bindings<'a> {
    fn from(value: &'a Inputs) -> Self {
        Self::Borrowed(value)
    }
}
impl From<Inputs> for Bindings<'_> {
    fn from(value: Inputs) -> Self {
        Self::Owned(value)
    }
}

impl Plan {
    /// Instantiate independent writable state. A borrowed collection can be reused,
    /// and an owned collection transfers compatible buffers directly into this run.
    pub fn instantiate<'a>(&self, inputs: impl Into<Bindings<'a>>) -> Result<Run> {
        let p = &self.inner;
        let mut inputs = inputs.into();
        let mut buffers = Vec::with_capacity(self.run_slots());
        for (slot, desc) in p.fields.iter().enumerate() {
            let data = match &mut inputs {
                Bindings::Borrowed(source) => {
                    source.values.get(&desc.id).map(|data| data.duplicate())
                }
                Bindings::Owned(source) => source.values.remove(&desc.id),
            };
            buffers.push(data.ok_or(Error::MissingBinding { slot })?);
        }
        self.build_run(buffers, None)
    }

    /// Reserve the same slot table for new and resumed runs.
    fn run_slots(&self) -> usize {
        let p = &self.inner;
        if p.factory.is_some() {
            p.fields.len()
        } else {
            p.instructions
                .last()
                .map_or(p.fields.len(), |op| op.outputs().end)
        }
    }

    /// Only fresh runs evaluate initial measurements. Resumption recovers
    /// the saved values even if evaluating them on the current state fails.
    fn build_run(
        &self,
        mut buffers: Vec<Buffer>,
        saved: Option<(u64, Vec<Snapshot>)>,
    ) -> Result<Run> {
        let p = &self.inner;
        let mut local = Vec::new();
        let mut tables = Vec::new();
        if let Some(host) = &p.host {
            let cache = host.shared_scratch.map(crate::scratch::SharedCache::new);
            let mut setup = crate::fixed::Setup {
                cache: cache.as_ref(),
                slots: host.slots.iter(),
                tables: &mut tables,
            };
            let mut moves = p.moves.iter().peekable();
            for op in &p.instructions {
                if let Kernel::Local { create, .. } = &op.invoke {
                    local.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
                    local.push(create(&mut setup)?);
                }
                for &target in op.targets() {
                    let reused = moves.next_if(|&&(_, slot)| slot == buffers.len()).is_some();
                    buffers.push(p.fields[target].workspace(reused)?);
                }
            }
            debug_assert_eq!(setup.slots.len(), 0);
        }
        let resident = p
            .factory
            .as_ref()
            .map(|create| create(&buffers))
            .transpose()?;
        let (completed, initial) = if let Some(saved) = saved {
            saved
        } else {
            let mut initial = Vec::with_capacity(p.initializers.len());
            for (id, init) in &p.initializers {
                if let Some(block) = &resident {
                    let index = p.retained[id]
                        .reduction
                        .ok_or(Error::IncompatibleProvider)?;
                    block.reduce(index, ReductionTarget::Initial(&mut initial))?;
                    continue;
                }
                initial.push(init(Frame {
                    buffers: &buffers,
                    slots: &p.retained[id].slots,
                })?);
            }
            (0, initial)
        };
        Ok(Run {
            plan: self.clone(),
            buffers,
            initial,
            completed,
            resident,
            local,
            tables,
            invalid: false,
        })
    }
}

/// One independent execution. Published fields and private output buffers never alias.
pub struct Run {
    pub(crate) resident: Option<Box<dyn crate::provider::Resident>>,
    // In instruction order, skipping stateless kernels. Not checkpoint state.
    local: Vec<Local>,
    /// Preallocated typed buffers used by sequential host instructions.
    tables: Vec<crate::fixed::Storage>,
    invalid: bool,
    pub(crate) buffers: Vec<Buffer>,
    pub(crate) initial: Vec<Snapshot>,
    completed: u64,
    // The plan retains admission through resident and buffer destruction.
    pub(crate) plan: Plan,
}

impl Run {
    /// Execute one complete step synchronously.
    pub fn execute(&mut self) -> Result<()> {
        self.execute_steps(1)
    }

    /// Advance to a checked boundary. Failed host steps preserve the previous state.
    /// A failed device block invalidates the run and reports the last confirmed count.
    /// A zero-length batch performs no work.
    pub fn execute_steps(&mut self, count: u64) -> Result<()> {
        let end = self
            .completed
            .checked_add(count)
            .ok_or(Error::StepOverflow)?;
        self.check_valid()?;
        if count == 0 {
            return Ok(());
        }
        let p = &self.plan.inner;
        if let Some(block) = &mut self.resident {
            if let Err(cause) = block.advance(count) {
                self.invalid = true;
                return Err(Error::Execution {
                    operation: match p.instructions.as_slice() {
                        [op] => op.name,
                        _ => self.plan.provider(),
                    },
                    completed_steps: self.completed,
                    cause: Box::new(cause),
                });
            }
            self.completed = end;
            return Ok(());
        }
        let local = &mut self.local;
        let tables = &mut self.tables;
        let buffers = &mut self.buffers;
        let completed = &mut self.completed;
        let mut execute = |partitions: &Partitions| {
            let mut batch = match p.instructions.as_slice() {
                [single] => single.batch[usize::from(partitions.is_parallel())],
                _ => 1,
            };
            'next: while *completed < end {
                let steps = u8::try_from((end - *completed).min(u64::from(batch))).unwrap();
                let mut moved = 0;
                let mut calls = local.iter_mut();
                for op in &p.instructions {
                    for &(old, new) in &p.moves[moved..op.moves_end] {
                        buffers.swap(old, new);
                    }
                    moved = op.moves_end;
                    let (inputs, outputs) = buffers.split_at_mut(op.first_output);
                    let outputs = &mut outputs[..op.targets().len()];
                    let result = match &op.invoke {
                        Kernel::Shared(call) => call(inputs, &op.reads, outputs, partitions, steps),
                        Kernel::Local { .. } => {
                            let call = calls.next().expect("bound host workspace");
                            call(inputs, &op.reads, outputs, partitions, steps, tables)
                        }
                    };
                    if let Err(cause) = result {
                        // Return only storage moved before this failure. Numerical
                        // contents of the private workspace are no longer needed.
                        for &(old, new) in p.moves[..moved].iter().rev() {
                            buffers.swap(old, new);
                        }
                        // Inputs have not been published. Retry a pure total-write block
                        // as single steps to report the exact first failure boundary.
                        if steps > 1 {
                            batch = 1;
                            continue 'next;
                        }
                        return Err(Error::Execution {
                            operation: op.name,
                            completed_steps: *completed,
                            cause: Box::new(cause),
                        });
                    }
                }
                for &(field, version) in &p.publications {
                    buffers.swap(field, version);
                }
                // After publication the old field allocations can serve as
                // scratch again. Restore the prepared layout for the next step.
                for &(old, new) in p.moves.iter().rev() {
                    buffers.swap(old, new);
                }
                *completed += u64::from(steps);
            }
            Ok(())
        };
        #[cfg(feature = "parallel")]
        if let Some(pool) = &p.pool {
            let workers = self.plan.cpu_workers().expect("host plan");
            return pool
                .install(|| execute(&Partitions::pooled(workers, pool.current_num_threads())));
        }
        execute(&Partitions::serial())
    }

    /// The last confirmed count can be inspected even when device contents are uncertain.
    pub fn is_valid(&self) -> bool {
        !self.invalid
    }
    pub(crate) fn check_valid(&self) -> Result<()> {
        if self.invalid {
            Err(Error::InvalidRun)
        } else {
            Ok(())
        }
    }
    pub(crate) fn device_field(&self, slot: usize) -> Result<Option<Buffer>> {
        let Some(block) = &self.resident else {
            return Ok(None);
        };
        block.read(slot)
    }

    /// Return an owned result at the current completed boundary.
    pub fn observe<O: Observable>(&self, source: &O) -> Result<O::Output> {
        source.observe_from(self)
    }

    /// Count successfully published steps since instantiation or the restored starting point.
    pub fn completed_steps(&self) -> u64 {
        self.completed
    }

    /// Capture authoritative fields, read-only bindings and initial observations explicitly.
    /// Private work buffers can be discarded between completed steps.
    pub fn checkpoint(&self) -> Result<Checkpoint> {
        self.check_valid()?;
        let fields = self.buffers[..self.plan.input_count()]
            .iter()
            .enumerate()
            .map(|(i, b)| Ok(self.device_field(i)?.unwrap_or_else(|| b.duplicate())))
            .collect::<Result<_>>()?;
        Ok(Checkpoint {
            plan: self.plan.clone(),
            completed: self.completed,
            fields,
            initial: self.initial.clone(),
        })
    }

    /// Restore from a checkpoint of the same immutable plan. A mismatch changes nothing.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        if !Arc::ptr_eq(&self.plan.inner, &checkpoint.plan.inner) {
            return Err(Error::IncompatibleCheckpoint);
        }
        if let Some(create) = &self.plan.inner.factory {
            // Drop old device storage before rebuilding within the same memory grant.
            self.invalid = true;
            self.resident = None;
            self.resident = Some(create(&checkpoint.fields)?);
            self.invalid = false;
        }
        // Plan identity proves all slot types and lengths before the first write.
        // Restoring requires no second working copy of the checkpoint.
        for (slot, value) in self.buffers.iter_mut().zip(&checkpoint.fields) {
            slot.restore_from(value.as_ref());
        }
        self.initial.clone_from(&checkpoint.initial);
        self.completed = checkpoint.completed;
        Ok(())
    }
}

/// An independent in-memory snapshot tied to one preparation and its clones.
pub struct Checkpoint {
    pub(crate) fields: Vec<Buffer>,
    pub(crate) initial: Vec<Snapshot>,
    pub(crate) completed: u64,
    pub(crate) plan: Plan,
}

impl Checkpoint {
    /// Move the saved fields into a new run of this checkpoint's plan.
    /// Rebuild private workspace and device storage without rerunning initializers.
    pub fn into_run(self) -> Result<Run> {
        let mut fields = self.fields;
        fields
            .try_reserve_exact(self.plan.run_slots() - fields.len())
            .map_err(|_| Error::AllocationFailed)?;
        self.plan
            .build_run(fields, Some((self.completed, self.initial)))
    }

    /// Completed boundary this snapshot will restore.
    pub fn completed_steps(&self) -> u64 {
        self.completed
    }
}
