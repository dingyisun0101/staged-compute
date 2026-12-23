//! Typed declarations and checked execution for consumer-defined host operations.
//!
//! The numerical and physical meaning of each operation belongs to its author.
//! See [Program] for preparation and [Plan::instantiate] for data ownership.

mod device;
mod error;
mod field;
mod observe;
mod plan;
mod read;
mod run;
mod transition;

#[cfg(test)]
mod tests;

pub use device::{
    Device,
    Device::{Cpu, Gpu},
    ExecutionContext, Fallback, Reason, Scope, Selection,
    Selection::{Automatic, Preferred, Required},
};
pub use error::{Error, Result};
pub use field::{Element, Field, Inputs, Source};
pub use observe::{Measurement, Observable};
pub use plan::{Instruction, Plan, Program};
pub use read::ReadSet;
pub use run::{Bindings, Checkpoint, Run};
pub use transition::{State, Targets, Transition};
