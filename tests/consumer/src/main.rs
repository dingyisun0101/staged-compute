//! A standalone consumer that owns all arithmetic and depends only on staged-compute.

use staged_compute::{
    Automatic, Cpu, Error, ExecutionContext, Gpu, Inputs, Preferred, Reason, Result, Selection,
};

#[cfg(test)]
mod tests;

/// Scalar semantics live here in the consumer. Overflow is a checked failure in every profile.
fn increment(old: &[i32], output: &mut [i32]) -> Result<()> {
    for (value, destination) in old.iter().zip(output) {
        *destination = value
            .checked_add(1)
            .ok_or(Error::Kernel("increment overflow"))?;
    }
    Ok(())
}

fn exercise(policy: Selection) -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [3])?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1, 2, 3])?;

    let sum = support::manifest().measure("sum", &x, |values| {
        values.iter().try_fold(0_i32, |a, &b| {
            a.checked_add(b).ok_or(Error::Kernel("sum overflow"))
        })
    });
    let baseline = sum.at_initialization();
    let evolution =
        support::manifest().ordered(&mut x, |mut state| state.update("increment", increment))?;
    let program = support::manifest()
        .program()
        .transition(evolution)
        .retain(&sum)
        .retain(&baseline)
        .select_device(policy);
    let plan = program.prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.input_count(), 1);
    assert_eq!(plan.state_count(), 1);
    assert!(plan.is_state(&x));
    assert_eq!(plan.instructions()[0].device(), Cpu);
    if policy == Preferred(Gpu) {
        assert!(plan.fallbacks().iter().any(|f| f.operation == "increment"
            && f.requested == Gpu
            && f.reason == Reason::NoGpuProvider));
    } else {
        assert!(plan.fallbacks().is_empty());
    }

    let mut first = plan.instantiate(&inputs)?;
    let second = plan.instantiate(&inputs)?;
    let third = plan.instantiate(inputs)?;
    let original = first.observe(&x)?;
    first.execute_steps(5)?;
    let updated = first.observe(&x)?;
    let total = first.observe(&sum)?;
    assert_eq!(updated, [6, 7, 8]);
    assert_eq!(total, 21);
    assert_eq!(first.observe(&baseline)?, 6);
    assert_eq!(first.completed_steps(), 5);
    drop(first);
    assert_eq!(original, [1, 2, 3]);
    assert_eq!(second.observe(&x)?, original);
    assert_eq!(third.observe(&x)?, original);
    println!("{policy:?} on CPU: {updated:?}, sum {total}, original {original:?}");
    Ok(())
}

fn main() -> Result<()> {
    exercise(Automatic)?;
    exercise(Preferred(Gpu))
}

#[path = "../../support/mod.rs"]
mod support;
