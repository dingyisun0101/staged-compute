//! Process-local assertions of Workflow's mutually exclusive resource ownership.

use scientific_workflow::UnitResult;
use std::sync::Mutex;

/// Active numerical owners in this fixture process, independent of task order.
static ACTIVE: Mutex<(usize, bool)> = Mutex::new((0, false));

/// The two worker-ownership contracts exercised by the fixture.
#[derive(Clone, Copy)]
pub enum NumericalOwner {
    /// Workflow's admitted private-pool execution, possibly shared with other native tasks.
    Workflow,
    /// A backend retaining exclusive admission through its numerical state lifetime.
    Backend,
}

/// Test-only guard that rejects overlapping native and exclusive backend lifetimes.
pub struct Activity(NumericalOwner);

impl Activity {
    /// Registers a live owner, failing immediately if resource admission overlapped.
    pub fn enter(owner: NumericalOwner) -> UnitResult<Self> {
        let mut active = ACTIVE.lock().map_err(|_| "activity probe was poisoned")?;
        match owner {
            NumericalOwner::Workflow if !active.1 => active.0 += 1,
            NumericalOwner::Backend if active.0 == 0 && !active.1 => active.1 = true,
            _ => return Err("Workflow overlapped exclusive backend and numerical owners".into()),
        }
        Ok(Self(owner))
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        let mut active = ACTIVE.lock().expect("activity probe remains usable");
        match self.0 {
            NumericalOwner::Workflow => active.0 -= 1,
            NumericalOwner::Backend => active.1 = false,
        }
    }
}
