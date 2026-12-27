//! Typed declarations and checked execution for consumer-defined operations.
//!
//! The numerical and physical meaning of each operation belongs to its author.
//! See [Program] for preparation and [Plan::instantiate] for data ownership.
//!
//! ```
//! use staged_compute::{ExecutionContext, Inputs};
//!
//! let manifest = staged_compute::Precision::Double.prepare(|m|m);
//! let mut x = manifest.field(staged_compute::Counter, [3])?;
//! let mut inputs = Inputs::new();
//! inputs.bind(&x, [1, 2, 3])?;
//!
//! let sum = manifest.measure("sum", &x, |values| Ok(values.iter().sum::<u64>()));
//! let initial = sum.at_initialization();
//! let increment = manifest.ordered(&mut x, |mut state| {
//!     state.update("increment", |old, next| {
//!         for (source, target) in old.iter().zip(next) {
//!             *target = source.checked_add(1).ok_or(staged_compute::Error::Kernel("overflow"))?;
//!         }
//!         Ok(())
//!     })
//! })?;
//!
//! let plan = manifest.program()
//!     .transition(increment)
//!     .retain(&initial)
//!     .prepare(&ExecutionContext::declare())?;
//! let mut run = plan.instantiate(inputs)?;
//! run.execute_steps(5)?;
//! assert_eq!(run.observe(&x)?, [6, 7, 8]);
//! assert_eq!(run.observe(&sum)?, 21);
//! assert_eq!(run.observe(&initial)?, 6);
//! # Ok::<(), staged_compute::Error>(())
//! ```

mod values;
pub use values::{EvolutionState, Readout};
mod alternatives;
mod calibration;
mod device;
mod error;
mod execution;
mod field;
mod fixed;
mod manifest;
pub use manifest::{
    Binding, Counter, Flag, Label, Manifest, Precision, Specialization, StorageDomain,
};
/// Version of the implementation linked into the running application.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
mod parameters;
pub use parameters::{ParameterError, ParameterReal, parameter};
mod named;
pub use named::{Dynamics, Initial, NamedState, Simulation};
mod observe;
mod plan;
mod portable;
mod profile;
mod provider;
mod read;
mod run;
mod schedule;
mod scratch;
mod sweep;
mod transition;
mod workspace;

#[cfg(test)]
mod tests;

pub use alternatives::{Assessment, Resolution};
pub use calibration::{Calibration, CalibrationReport, CostSource, Fixture};
pub use device::{
    Device,
    Device::{Cpu, Gpu, Mixed},
    ExecutionContext, Fallback, HostExchange, Projection, Reason, Scope, Selection,
    Selection::{Automatic, Preferred, Required},
    TransferCost,
};
pub use error::{Error, Result};
pub use execution::{Evolution, ExecutionReport, ExecutionResult, Executor};
pub use field::{Element, Field, Inputs, Source};
pub use fixed::FixedTable;
pub use observe::{Measurement, Observable};
pub use plan::{Instruction, Plan, Program};
pub use portable::{CheckpointSchema, MigrationSampling, MigrationSchema, VerifiedMigration};
pub use profile::{CostPoint, CostProfile, CpuEstimate};
#[cfg(feature = "parallel")]
pub use profile::{CpuCostPoint, CpuProfile};
pub use provider::{DeviceBindings, DeviceBlock, DeviceField, DeviceInputs, ReductionKey};
pub use read::{ReadSet, Reader};
pub use run::{Bindings, Checkpoint, Run};
pub use schedule::{DeviceSchedule, DeviceStage};
pub use scratch::{PoolUsage, ScratchPool, ScratchTable};
pub use sweep::{SweepCase, SweepResolution, prepare_sweep};
pub use transition::{Partitions, State, Target, TargetScope, Targets, Tile, Transition};
pub use workspace::Workspace;
