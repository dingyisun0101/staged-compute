//! Joined writes, deterministic failure and atomic publication across grant sizes.
use staged_compute::*;

fn run(ctx: ExecutionContext) -> Result<()> {
    let mut x = support::manifest().field(support::record::<u64>(), [11])?;
    let mut y = support::manifest().field(support::record::<u32>(), [11])?;
    let step = support::manifest().simultaneous((&mut x, &mut y), |(mut a, mut b)| {
        a.overwrite_pair_with(&mut b, "passes", (), |(x, y), (), (a, b), pool| {
            let n = 4.try_into().unwrap();
            assert_eq!(
                pool.for_each_pair(a, &mut b[..10], n, |_, _, _| unreachable!()),
                Err(Error::ShapeMismatch)
            );
            pool.for_each_pair(a, b, n, |start, a, b| {
                for (i, (p, q)) in a.iter_mut().zip(b).enumerate() {
                    *p = x[start + i] + u64::try_from(start + i).unwrap();
                    *q = y[start + i] + 1;
                }
                Ok(())
            })?;
            pool.for_each(b, n, |start, b| {
                for (j, v) in b.iter_mut().enumerate() {
                    let i = start + j;
                    *v += u32::try_from(a[(i + 1) % 11]).unwrap();
                    if a[1] == 2 && i == 6 {
                        return Err(Error::Kernel("first"));
                    }
                    if a[1] == 2 && i == 9 {
                        return Err(Error::Kernel("later"));
                    }
                }
                Ok(())
            })
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ctx)?;
    let mut data = Inputs::new();
    data.bind(&x, [0; 11])?;
    data.bind(&y, [0; 11])?;
    let mut run = plan.instantiate(data)?;
    for _ in 0..2 {
        assert!(
            matches!(run.execute_steps(2),Err(Error::Execution{completed_steps:1,cause,..}) if *cause==Error::Kernel("first"))
        );
        assert_eq!(run.observe(&x)?, (0..11).collect::<Vec<_>>());
        assert_eq!(run.observe(&y)?, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1]);
    }
    Ok(())
}
#[test]
fn serial_passes() -> Result<()> {
    run(ExecutionContext::declare())
}
#[test]
#[cfg(feature = "parallel")]
fn parallel_passes() -> Result<()> {
    run(ExecutionContext::declare().cpu_workers(3.try_into().unwrap())?)
}

#[test]
fn single_operation_replays_a_failed_batch_before_publication() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u64>(), [3])?;
    let mut t = support::manifest().field(support::record::<u64>(), [])?;
    let step = support::manifest().simultaneous((&mut x, &mut t), |(mut a, mut b)| {
        a.overwrite_pair_steps_with(
            &mut b,
            "local",
            (),
            8.try_into().unwrap(),
            |(x, t), (), (y, next), _, count| {
                next[0] = t[0] + u64::from(count);
                for (x, y) in x.iter().zip(y) {
                    *y = *x + u64::from(count);
                }
                if next[0] > 11 {
                    return Err(Error::StepOverflow);
                }
                Ok(())
            },
        )
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut data = Inputs::new();
    data.bind(&x, [0; 3])?;
    data.bind_shaped(&t, [], [0])?;
    let mut run = plan.instantiate(data)?;
    assert!(
        matches!(run.execute_steps(19),Err(Error::Execution{completed_steps:11,cause,..}) if *cause==Error::StepOverflow)
    );
    assert_eq!(run.observe(&x)?, [11; 3]);
    assert_eq!(run.observe(&t)?, [11]);
    Ok(())
}

mod support;
