//! Typed declarations and checked execution for consumer-defined host operations.
//!
//! The numerical and physical meaning of each operation belongs to its author.

mod device;
mod error;
mod field;

pub use device::{
    Device,
    Device::{Cpu, Gpu},
    ExecutionContext, Fallback, Reason, Scope, Selection,
    Selection::{Automatic, Preferred, Required},
};
pub use error::{Error, Result};
pub use field::{Element, Field, Inputs};
