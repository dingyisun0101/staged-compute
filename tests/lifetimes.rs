//! Logical version lifetimes, buffer ownership and failure boundaries.
use staged_compute::*;

#[test]
fn a_long_ordered_chain_uses_two_private_buffers() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i64>(), [2])?;
    let step = support::manifest().ordered(&mut x, |mut x| {
        for _ in 0..9 {
            x.update("increment", |old, out| {
                assert_eq!(out, [0, 0]);
                out[0] = old[0] + 1;
                if old[1] != 0 && out[0] == 15 {
                    return Err(Error::Kernel("trial failure"));
                }
                out[1] = old[1];
                Ok(())
            })?;
        }
        Ok(())
    })?;
    let program = support::manifest().program().transition(step);
    let context = ExecutionContext::declare();
    let plan = program.prepare(&context.clone().memory_limit(48))?;
    assert_eq!(plan.storage_bytes(), 48);
    assert_eq!(
        plan.workspace_reuse(),
        [(1, 3), (2, 4), (3, 5), (4, 6), (5, 7), (6, 8), (7, 9)]
    );
    assert!(matches!(
        program.prepare(&context.memory_limit(47)),
        Err(Error::MemoryLimit { required: 48, .. })
    ));
    let make = |flag| {
        let mut inputs = Inputs::new();
        inputs.bind(&x, [0, flag])?;
        plan.instantiate(inputs)
    };
    let mut run = make(1)?;
    let clean = make(0)?.checkpoint()?;
    assert!(matches!(
        run.execute_steps(3),
        Err(Error::Execution {
            completed_steps: 1,
            ..
        })
    ));
    assert_eq!(run.observe(&x)?, [9, 1]);
    assert!(run.execute().is_err());
    assert_eq!(run.observe(&x)?, [9, 1]);
    run.restore(&clean)?;
    run.execute_steps(4)?;
    assert_eq!(run.observe(&x)?, [36, 0]);
    Ok(())
}

#[test]
fn simultaneous_reader_keeps_prior_versions_through_paired_writes() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let mut y = support::manifest().field(support::record::<u32>(), [1])?;
    let mut z = support::manifest().field(support::record::<u32>(), [1])?;
    let first = support::manifest().ordered((&mut x, &mut y), |(mut a, mut b)| {
        a.update_pair_with(&mut b, "initialize", (), |(x, y), (), (a, b)| {
            a[0] = x[0] + 1;
            b[0] = y[0] + 2;
            Ok(())
        })
    })?;
    let second =
        support::manifest().simultaneous((&mut x, &mut y, &mut z), |(mut a, mut b, mut c)| {
            a.update("x", |x, o| {
                o[0] = x[0] * 2;
                Ok(())
            })?;
            b.update("y", |y, o| {
                o[0] = y[0] * 3;
                Ok(())
            })?;
            c.update_with("late alias", (a.read(), b.read()), |_, (x, y), o| {
                o[0] = x[0] * 10 + y[0];
                Ok(())
            })
        })?;
    let third = support::manifest().ordered((&mut x, &mut y), |(mut a, mut b)| {
        a.update_pair_with(&mut b, "consume", (), |(x, y), (), (a, b)| {
            a[0] = x[0] + y[0];
            b[0] = x[0];
            Ok(())
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(first)
        .transition(second)
        .transition(third)
        .prepare(&ExecutionContext::declare().memory_limit(32))?;
    assert_eq!(plan.instructions()[3].reads(), [2, 3, 4]);
    assert_eq!(plan.workspace_reuse(), [(4, 8), (3, 9)]);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1])?;
    inputs.bind(&y, [2])?;
    inputs.bind(&z, [0])?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    assert_eq!(run.observe(&z)?, [24]);
    assert_eq!(run.observe(&x)?, [16]);
    assert_eq!(run.observe(&y)?, [4]);
    run.execute()?;
    assert_eq!(run.observe(&z)?, [176]);
    assert_eq!(run.observe(&x)?, [52]);
    assert_eq!(run.observe(&y)?, [34]);
    Ok(())
}

#[test]
fn equal_byte_counts_are_insufficient_for_reuse() -> Result<()> {
    let selected = staged_compute::Precision::Single.prepare(|m| m);
    let mut a = selected.field(support::record::<u32>(), [2])?;
    let mut b = selected.field(support::record::<f32>(), [2])?;
    let mut c = selected.field(support::record::<u64>(), [1])?;
    let step = selected.ordered((&mut a, &mut b, &mut c), |(mut a, mut b, mut c)| {
        a.update("a1", |_, _| Ok(()))?;
        a.update("a2", |_, _| Ok(()))?;
        b.update("b", |_, _| Ok(()))?;
        c.update("c", |_, _| Ok(()))
    })?;
    let plan = selected
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    assert!(plan.workspace_reuse().is_empty());
    assert_eq!(plan.storage_bytes(), 56);
    Ok(())
}

mod support;
