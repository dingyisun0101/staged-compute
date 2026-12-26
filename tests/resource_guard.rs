//! Admission belongs to every resource-bearing descendant, independent of Workflow.
use staged_compute::{ExecutionContext, Inputs, Result};
use std::sync::Arc;

#[test]
fn plans_and_local_snapshots_retain_guards_but_bytes_do_not() -> Result<()> {
    let cpu = Arc::new(());
    let gpu = Arc::new(());
    let refs = [Arc::downgrade(&cpu), Arc::downgrade(&gpu)];
    let context = ExecutionContext::declare()
        .with_resource_guard(cpu)
        .with_resource_guard(gpu);
    #[cfg(feature = "parallel")]
    let context = context.cpu_workers(2.try_into().unwrap())?;
    let mut value = support::manifest().field(support::record::<u64>(), [1])?;
    let step = support::manifest().ordered(&mut value, |mut state| {
        state.update("increment", |old, next| {
            next[0] = old[0] + 1;
            Ok(())
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&context.clone())?;
    drop(context);
    let mut inputs = Inputs::new();
    inputs.bind(&value, [42])?;
    let mut run = plan.instantiate(inputs)?;
    let mut schema = plan.checkpoint_schema("test", 1)?;
    schema.field("value", &value)?;
    drop(plan);
    run.execute()?;
    let checkpoint = run.checkpoint()?;
    drop(run);
    let bytes = schema.export(&checkpoint)?;
    assert!(refs.iter().all(|r| r.upgrade().is_some()));
    drop(schema);
    let resumed = checkpoint.into_run()?;
    assert!(refs.iter().all(|r| r.upgrade().is_some()));
    drop(resumed);
    assert!(refs.iter().all(|r| r.upgrade().is_none()));
    assert!(!bytes.is_empty());
    Ok(())
}

#[test]
fn preparation_failure_does_not_leak_reservation() {
    let guard = Arc::new(());
    let weak = Arc::downgrade(&guard);
    let context = ExecutionContext::declare().with_resource_guard(guard);
    assert!(support::manifest().program().prepare(&context).is_err());
    drop(context);
    assert!(weak.upgrade().is_none());
}

mod support;
