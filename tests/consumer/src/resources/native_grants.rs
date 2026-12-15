//! Fixed native grants, inherited execution envelopes and retained admission.
use staged_compute::{CpuResources, Definition, ExecutionContext, Host, Input, Phase};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

fn bounded(capacity: usize) -> ExecutionContext {
    ExecutionContext::cpu_with_resources(CpuResources::bounded(capacity).unwrap(), None).unwrap()
}

fn wait_for_release(release: &(Mutex<bool>, Condvar)) {
    let (lock, ready) = release;
    let mut released = lock.lock().unwrap();
    while !*released {
        released = ready.wait(released).unwrap();
    }
}

fn release_all(release: &(Mutex<bool>, Condvar)) {
    *release.0.lock().unwrap() = true;
    release.1.notify_all();
}

/// Two admitted grants use disjoint lanes concurrently, including both callers.
#[test]
fn bounded_native_independent_two_and_three_grants_overlap() {
    if std::thread::available_parallelism().unwrap().get() < 5 {
        return;
    }
    let contexts = [bounded(2), bounded(3)];
    let release = (Mutex::new(false), Condvar::new());
    let (tx, rx) = mpsc::channel();
    std::thread::scope(|threads| {
        let mut handles = Vec::new();
        for context in &contexts {
            let tx = &tx;
            let release = &release;
            handles.push(threads.spawn(move || {
                context
                    .cpu_scope(|jobs| {
                        assert_eq!(jobs.capacity(), context.resources().capacity());
                        for _ in 0..jobs.capacity() {
                            jobs.spawn(|| {
                                tx.send(std::thread::current().id()).unwrap();
                                wait_for_release(release);
                            });
                        }
                    })
                    .unwrap();
            }));
        }
        let mut participants = std::collections::HashSet::new();
        for _ in 0..5 {
            if let Ok(thread) = rx.recv_timeout(Duration::from_secs(2)) {
                participants.insert(thread);
            } else {
                break;
            }
        }
        release_all(&release);
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(
            participants.len(),
            5,
            "independent grants serialized or shared a busy lane"
        );
    });
}

/// Resource clones share identity even when used to construct distinct contexts.
#[test]
fn bounded_native_cloned_grant_cannot_double_its_capacity() {
    let resources = CpuResources::bounded(1).unwrap();
    let first = ExecutionContext::cpu_with_resources(resources.clone(), None).unwrap();
    let second = ExecutionContext::cpu_with_resources(resources, None).unwrap();
    let release = (Mutex::new(false), Condvar::new());
    let (entered_tx, entered_rx) = mpsc::channel();
    let (attempt_tx, attempt_rx) = mpsc::channel();
    std::thread::scope(|threads| {
        let release = &release;
        let first_tx = entered_tx.clone();
        let first = threads.spawn(move || {
            first
                .cpu_scope(|_| {
                    first_tx.send(()).unwrap();
                    wait_for_release(release);
                })
                .unwrap()
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let second = threads.spawn(move || {
            attempt_tx.send(()).unwrap();
            second.cpu_scope(|_| entered_tx.send(()).unwrap()).unwrap();
        });
        attempt_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let blocked = entered_rx.recv_timeout(Duration::from_millis(100)).is_err();
        release_all(release);
        first.join().unwrap();
        second.join().unwrap();
        assert!(blocked, "a cloned grant admitted a second outer caller");
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    });
}

/// Full native/JIT admission and bounded native admission cannot overlap either way.
#[test]
fn bounded_native_and_full_backend_entries_exclude_each_other() {
    for full_first in [false, true] {
        let native = bounded(1);
        let full = ExecutionContext::cpu().unwrap();
        let (first, second) = if full_first {
            (full, native)
        } else {
            (native, full)
        };
        let release = (Mutex::new(false), Condvar::new());
        let (entered_tx, entered_rx) = mpsc::channel();
        let (attempt_tx, attempt_rx) = mpsc::channel();
        std::thread::scope(|threads| {
            let release = &release;
            let first_tx = entered_tx.clone();
            let first = threads.spawn(move || {
                first
                    .cpu_scope(|_| {
                        first_tx.send(()).unwrap();
                        wait_for_release(release);
                    })
                    .unwrap()
            });
            entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let second = threads.spawn(move || {
                attempt_tx.send(()).unwrap();
                second.cpu_scope(|_| entered_tx.send(()).unwrap()).unwrap();
            });
            attempt_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let blocked = entered_rx.recv_timeout(Duration::from_millis(100)).is_err();
            release_all(release);
            first.join().unwrap();
            second.join().unwrap();
            assert!(blocked, "bounded and exclusive pool owners overlapped");
            entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        });
    }
}

/// A fresh one-thread process starts neither the shared pool nor any worker.
#[test]
fn bounded_native_one_thread_never_starts_workers() {
    const CHILD: &str = "STAGED_NATIVE_ONE_THREAD_CHILD";
    if std::env::var_os(CHILD).is_some() {
        assert_eq!(cubecl_cpu::native::worker_count(), None);
        let context = bounded(1);
        let caller = std::thread::current().id();
        context
            .cpu_scope(|jobs| {
                assert_eq!(jobs.capacity(), 1);
                jobs.spawn(|| assert_eq!(std::thread::current().id(), caller));
            })
            .unwrap();
        assert_eq!(cubecl_cpu::native::worker_count(), None);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "resources::native_grants::bounded_native_one_thread_never_starts_workers",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Envelope jobs may execute their own numerical plans; all child jobs stay inline.
#[test]
fn bounded_native_nested_numerics_stay_on_the_same_participant() {
    let context = bounded(std::thread::available_parallelism().unwrap().get().min(3));
    let different = bounded(1);
    let full = ExecutionContext::cpu().unwrap();
    let shared = ExecutionContext::cpu_with_resources(context.resources().clone(), None).unwrap();
    context
        .cpu_scope(|jobs| {
            for _ in 0..jobs.capacity() + 1 {
                jobs.spawn(|| {
                    let caller = std::thread::current().id();
                    let child = Definition::input(Input::deferred((), move |kernel| {
                        kernel.cpu_scope(|nested| {
                            assert_eq!(nested.capacity(), 1);
                            nested.spawn(|| assert_eq!(std::thread::current().id(), caller));
                        })?;
                        Ok(Host::new(7_u8))
                    }));
                    assert_eq!(child.initialize(&context).unwrap().observe().unwrap(), 7);
                    assert_eq!(child.initialize(&shared).unwrap().observe().unwrap(), 7);
                    for foreign in [&different, &full] {
                        let error = child.initialize(foreign).err().unwrap();
                        assert_eq!(error.phase(), Phase::Execution);
                    }
                    assert!(ExecutionContext::mixed().is_err());
                });
            }
        })
        .unwrap();
}

/// Panics drain siblings and the last exported allocation retains admission.
#[test]
fn bounded_native_panic_drains_and_exported_allocation_retains_lease() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let admission = Arc::new(super::Admission);
    let weak = Arc::downgrade(&admission);
    let resources =
        CpuResources::bounded(std::thread::available_parallelism().unwrap().get().min(2)).unwrap();
    let context = ExecutionContext::cpu_with_resources(resources, Some(admission)).unwrap();
    let done = AtomicUsize::new(0);
    let failed = context.cpu_scope(|jobs| {
        jobs.spawn(|| panic!("deliberate bounded native job failure"));
        for _ in 0..7 {
            jobs.spawn(|| {
                done.fetch_add(1, Ordering::SeqCst);
            });
        }
    });
    assert!(failed.is_err());
    assert_eq!(done.load(Ordering::SeqCst), 7);
    context.cpu_scope(|_| ()).unwrap();
    let exported = Arc::new(Mutex::new(None));
    let output = Arc::clone(&exported);
    let definition = Definition::input(Input::deferred((), move |kernel| {
        *output.lock().unwrap() = Some(kernel.allocate_host(8, || Ok(17_u64))?);
        Ok(Host::new(()))
    }));
    let prepared = definition.prepare(&context).unwrap();
    let instance = prepared.initialize().unwrap();
    drop((instance, prepared, definition, context));
    assert!(weak.upgrade().is_some());
    drop(exported.lock().unwrap().take());
    assert!(weak.upgrade().is_none());
}
