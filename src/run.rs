use crate::{
    Error, Inputs, Observable, Plan, Result, field::Buffer, observe::Snapshot, read::Frame,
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
        let slots = p
            .instructions
            .last()
            .map_or(p.fields.len(), |op| op.outputs().end);
        let mut buffers = Vec::with_capacity(slots);
        for (slot, desc) in p.fields.iter().enumerate() {
            let data = match &mut inputs {
                Bindings::Borrowed(source) => {
                    source.values.get(&desc.id).map(|data| data.duplicate())
                }
                Bindings::Owned(source) => source.values.remove(&desc.id),
            };
            buffers.push(data.ok_or(Error::MissingBinding { slot })?);
        }
        for op in &p.instructions {
            for &target in op.targets() {
                buffers.push(p.fields[target].workspace()?);
            }
        }
        let mut initial = Vec::with_capacity(p.initializers.len());
        for (id, init) in &p.initializers {
            initial.push(init(Frame {
                buffers: &buffers,
                slots: &p.retained[id].slots,
            })?);
        }
        Ok(Run {
            plan: self.clone(),
            buffers,
            initial,
            completed: 0,
        })
    }
}

/// One independent execution. Published fields and private output buffers never alias.
pub struct Run {
    pub(crate) plan: Plan,
    pub(crate) buffers: Vec<Buffer>,
    pub(crate) initial: Vec<Snapshot>,
    completed: u64,
}

impl Run {
    /// Execute one complete step synchronously.
    pub fn execute(&mut self) -> Result<()> {
        self.execute_steps(1)
    }

    /// Commit each step independently. Failure leaves the prior boundary intact.
    /// A zero-length batch performs no work.
    pub fn execute_steps(&mut self, count: u64) -> Result<()> {
        let end = self
            .completed
            .checked_add(count)
            .ok_or(Error::StepOverflow)?;
        let p = &self.plan.inner;
        while self.completed < end {
            for op in &p.instructions {
                // The instruction can only read fields or earlier results. Splitting here
                // rules out an output alias even when a kernel reads its own old target.
                let (inputs, outputs) = self.buffers.split_at_mut(op.first_output);
                (op.invoke)(inputs, &op.reads, &mut outputs[..op.targets().len()]).map_err(
                    |cause| Error::Execution {
                        operation: op.name,
                        completed_steps: self.completed,
                        cause: Box::new(cause),
                    },
                )?;
            }
            for &(field, version) in &p.publications {
                self.buffers.swap(field, version);
            }
            self.completed += 1;
        }
        Ok(())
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
    pub fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            plan: self.plan.clone(),
            completed: self.completed,
            fields: self.buffers[..self.plan.input_count()]
                .iter()
                .map(|b| b.duplicate())
                .collect(),
            initial: self.initial.clone(),
        }
    }

    /// Restore from a checkpoint of the same immutable plan. A mismatch changes nothing.
    pub fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        if !Arc::ptr_eq(&self.plan.inner, &checkpoint.plan.inner) {
            return Err(Error::IncompatibleCheckpoint);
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
    plan: Plan,
    fields: Vec<Buffer>,
    initial: Vec<Snapshot>,
    completed: u64,
}

impl Checkpoint {
    /// Completed boundary this snapshot will restore.
    pub fn completed_steps(&self) -> u64 {
        self.completed
    }
}
