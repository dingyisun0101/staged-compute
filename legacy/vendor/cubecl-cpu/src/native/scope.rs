//! Scoped-thread lifetime grammar and bounded dispatch to the shared worker pool.
use super::{NativeTask, state::State};
use crate::compute::threadpool::Threadpool;
use std::{
    cell::Cell,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Protects capacity reservations, never the bodies of independent native jobs.
static PARTICIPANTS: Mutex<usize> = Mutex::new(0);
static AVAILABLE: Condvar = Condvar::new();
static VISIBLE_CAPACITY: OnceLock<usize> = OnceLock::new();
thread_local! { static ACTIVE: Cell<Option<usize>> = const { Cell::new(None) }; }

/// Detect once on an outer caller, before pool workers acquire their own affinity.
fn visible_capacity() -> usize {
    *VISIBLE_CAPACITY.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// Whether the current thread is executing a native scope body or job.
pub fn is_active() -> bool {
    active_grant().is_some()
}

/// Identity inherited by borrowed jobs, used by the checked compute boundary.
/// Zero identifies callers of the untagged standalone `scope` entry.
pub fn active_grant() -> Option<usize> {
    ACTIVE.with(Cell::get)
}

/// Restores recursion state on every return and panic.
pub(super) struct Active(Option<usize>);
impl Active {
    pub(super) fn enter(grant: usize) -> Self {
        Self(ACTIVE.with(|active| active.replace(Some(grant))))
    }
}

/// Lane and capacity ownership outlives every submitted borrowed job.
struct Lanes {
    workers: Vec<usize>,
    participants: usize,
}
impl Lanes {
    fn reserve(capacity: usize) -> Self {
        let visible = visible_capacity();
        assert!(
            (1..=visible).contains(&capacity),
            "native capacity exceeds visible CPUs"
        );
        let mut used = PARTICIPANTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while *used > visible - capacity {
            used = AVAILABLE
                .wait(used)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        *used += capacity;
        drop(used);
        // Establish the rollback guard before worker startup, which may panic.
        let mut lanes = Self {
            workers: Vec::new(),
            participants: capacity,
        };
        if capacity > 1 {
            lanes.workers = Threadpool::get().lock().reserve_native(capacity - 1);
        }
        lanes
    }
}
impl Drop for Lanes {
    fn drop(&mut self) {
        if self.participants == 0 {
            return;
        }
        if !self.workers.is_empty() {
            Threadpool::get().lock().release_native(&self.workers);
        }
        let mut used = PARTICIPANTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *used -= self.participants;
        AVAILABLE.notify_all();
    }
}
impl Drop for Active {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(self.0));
    }
}

/// Jobs may borrow for `'scope`, but cannot escape or shorten that lifetime.
pub struct Scope<'scope, 'env: 'scope> {
    state: Arc<State>,
    next: AtomicUsize,
    capacity: usize,
    lanes: Lanes,
    grant: usize,
    _scope: PhantomData<&'scope mut &'scope ()>,
    _env: PhantomData<&'env mut &'env ()>,
}
impl<'scope, 'env> Scope<'scope, 'env> {
    /// Maximum simultaneous native participants, including the caller.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Submits a borrowed job; every capacity-th job runs on the caller.
    /// Nested scopes and single-CPU scopes run all jobs inline.
    pub fn spawn<F>(&'scope self, job: F)
    where
        F: FnOnce() + Send + 'scope,
    {
        let ticket = self.state.ticket();
        // SAFETY: the enclosing scope drains all tickets before leaving 'env.
        let mut task = unsafe { NativeTask::new(job, ticket, self.grant) };
        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.capacity;
        if index + 1 == self.capacity {
            task.compute();
        } else {
            Threadpool::get()
                .lock()
                .send_native(self.lanes.workers[index], task);
        }
    }
}

/// Runs precompiled Rust work without another executor or JIT compilation.
///
/// All jobs complete before return, including when the body or a worker panics.
/// The first worker panic is propagated after draining; a body panic takes
/// precedence. Recursive scopes execute inline to avoid worker starvation.
pub fn scope<'env, F, R>(body: F) -> R
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
{
    let capacity = visible_capacity();
    scope_with_capacity(capacity, active_grant().unwrap_or(0), body)
}

/// Runs one fixed native allocation in the shared pool, including its caller.
///
/// Independent allocations reserve disjoint worker lanes. Capacity reservations
/// queue if their sum exceeds the visible CPU set. Nested scopes of the same
/// identity execute inline; crossing identities is rejected before dispatch.
pub fn scope_with_capacity<'env, F, R>(capacity: usize, grant: usize, body: F) -> R
where
    F: for<'scope> FnOnce(&'scope Scope<'scope, 'env>) -> R,
{
    let lanes = if let Some(active) = active_grant() {
        assert_eq!(
            active, grant,
            "nested native scope crosses grant identities"
        );
        Lanes {
            workers: Vec::new(),
            participants: 0,
        }
    } else {
        Lanes::reserve(capacity)
    };
    let capacity = lanes.workers.len() + 1;
    let state = State::new();
    let scope = Scope {
        state: Arc::clone(&state),
        next: AtomicUsize::new(0),
        capacity,
        lanes,
        grant,
        _scope: PhantomData,
        _env: PhantomData,
    };
    // Declared after Scope: drain before its fields or borrowed identity leave.
    let _drain = state.drain_guard();
    let result = {
        let _active = Active::enter(grant);
        catch_unwind(AssertUnwindSafe(|| {
            // This guard leaves before scope cleanup on both return and unwind.
            let _body_ticket = state.ticket();
            body(&scope)
        }))
    };
    state.wait();
    let mut panics = std::mem::take(
        &mut *state
            .panics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    );
    match result {
        Err(payload) => {
            drop(panics);
            resume_unwind(payload)
        }
        Ok(value) => {
            if !panics.is_empty() {
                let payload = panics.remove(0);
                drop(panics);
                resume_unwind(payload);
            }
            value
        }
    }
}
