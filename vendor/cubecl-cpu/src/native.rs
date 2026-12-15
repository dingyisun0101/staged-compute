//! Scoped precompiled Rust jobs in the existing CubeCL CPU pool.
//!
//! No job may escape its scope. Panics drain submitted work before propagation.
//! Nested scopes execute inline. Callers own admission and must not concurrently
//! submit unrelated JIT work when reserving the entire CPU allocation.

mod scope;
mod state;
mod task;

pub use scope::{Scope, active_grant, is_active, scope, scope_with_capacity};

/// Number of existing shared workers, or `None` before pool initialization.
/// Useful for validating caller-only admission and startup behavior.
pub fn worker_count() -> Option<usize> {
    crate::compute::threadpool::Threadpool::worker_count()
}
pub(crate) use task::NativeTask;
