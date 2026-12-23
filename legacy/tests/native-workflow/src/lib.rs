//! Native numerical models registered with Workflow, without any staged dependency.
//!
//! These arithmetic fixtures test orchestration rather than a physical model.
//! They remain the same linked implementations in native-only and combined runs.

mod activity;
mod analysis;
mod recording;
mod source;

pub use activity::{Activity, NumericalOwner};
pub use recording::read_final_values;
