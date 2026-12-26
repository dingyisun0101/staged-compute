//! The model-facing interface shared by local and resource-managed execution.
use crate::{Device, ExecutionContext, Fallback, Inputs, Plan, Program, Result, Run};

/// A host adapter may also report admission and cancellation errors.
pub type ExecutionResult<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Start an independent evolution on the caller's resources. No scheduling
/// or storage APIs enter the numerical model.
pub trait Executor {
    /// Selection at the model boundary, before any numerical allocation.
    fn manifest(&self) -> crate::Manifest;
    /// Prepare once and bind the supplied initial values.
    fn start(&self, program: &Program, inputs: &Inputs) -> ExecutionResult<Box<dyn Evolution>>;
}

/// A possibly thread-local evolution with immutable observation access.
pub trait Evolution {
    /// Advance by whole recurring steps. Adapters retain control of accounting.
    fn advance(&mut self, steps: u64) -> ExecutionResult<()>;
    /// Inspect observations or capture a checkpoint without bypassing the adapter.
    fn state(&self) -> &Run;
}

impl Executor for ExecutionContext {
    fn manifest(&self) -> crate::Manifest {
        self.precision.unwrap_or_default().prepare(|m| m)
    }
    fn start(&self, program: &Program, inputs: &Inputs) -> ExecutionResult<Box<dyn Evolution>> {
        Ok(Box::new(program.start(self, inputs)?))
    }
}
impl Evolution for Run {
    fn advance(&mut self, steps: u64) -> ExecutionResult<()> {
        Ok(self.execute_steps(steps)?)
    }
    fn state(&self) -> &Run {
        self
    }
}

impl Program {
    /// Prepare and instantiate one standalone run. For a sweep reuse [Self::prepare].
    pub fn start<'a>(
        &self,
        context: &ExecutionContext,
        inputs: impl Into<crate::Bindings<'a>>,
    ) -> Result<Run> {
        self.prepare(context)?.instantiate(inputs)
    }
}

/// A snapshot of the current numerical state. Step counts are absolute and
/// include any restored prefix. They never represent kernel launch counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionReport {
    /// The selected implementation.
    pub provider: &'static str,
    /// Devices carrying out the recurring numerical work.
    pub placement: Device,
    /// Selected host workers, when applicable.
    pub workers: Option<usize>,
    /// Unmet preferences in instruction order.
    pub fallbacks: Vec<Fallback>,
    /// Last fully confirmed absolute step.
    pub completed_steps: u64,
    /// False after a failed resident update invalidates the state.
    pub valid: bool,
}
impl Plan {
    /// Derive placement from all recurring instructions, independent of
    /// granted resources and initialization. A plan with no work is idle.
    pub fn placement(&self) -> Option<Device> {
        self.instructions()
            .iter()
            .map(|op| op.device())
            .reduce(|a, b| if a == b { a } else { Device::Mixed })
    }
}
impl Run {
    /// Inspect provider and confirmed work without accessing resident fields.
    pub fn execution_report(&self) -> ExecutionReport {
        ExecutionReport {
            provider: self.plan.provider(),
            placement: self.plan.placement().unwrap_or(Device::Cpu),
            workers: self.plan.cpu_workers(),
            fallbacks: self.plan.fallbacks().to_vec(),
            completed_steps: self.completed_steps(),
            valid: self.is_valid(),
        }
    }
}
