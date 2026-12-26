//! The same solver can use a caller-provided executor or a local declaration.
use staged_compute::*;
#[test]
fn placement_is_independent_from_completed_steps() -> ExecutionResult<()> {
    let mut x = support::manifest().field(support::record::<u64>(), [1])?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1])?;
    let p = support::manifest()
        .program()
        .transition(support::manifest().ordered(&mut x, |mut dst| {
            dst.update("increment", |v, out| {
                out[0] = v[0] + 1;
                Ok(())
            })
        })?);
    assert!(
        p.start(&ExecutionContext::declare().require_gpu(), &inputs)
            .is_err()
    );
    let ctx = ExecutionContext::declare().prefer_gpu();
    let mut evolution = Executor::start(&ctx, &p, &inputs)?;
    let first = evolution.state().execution_report();
    assert_eq!(first.placement, Cpu);
    assert!(!first.fallbacks.is_empty());
    assert_eq!(first.completed_steps, 0);
    evolution.advance(4)?;
    assert_eq!(evolution.state().execution_report().completed_steps, 4);
    assert_eq!(evolution.state().observe(&x)?, [5]);
    Ok(())
}

mod support;
