//! Observe the pool's own bookkeeping without instrumenting the process allocator.
use staged_compute::*;

#[test]
fn the_grant_covers_live_tables_and_idle_storage_can_be_repurposed() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let operation = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace(
            "variable rows",
            (),
            ScratchPool::workspace(16),
            |old, (), new, pool| {
                assert_eq!(pool.usage().leased_bytes, 0);
                if old[0] == 0 {
                    assert_eq!(pool.usage().allocated_bytes, 0);
                    let mut all = pool.table::<u64>(2)?;
                    all.fill_remaining(u64::MAX);
                    assert_eq!(pool.usage().allocations, 1);
                    drop(all);
                }
                // A cached 16-byte table must not crowd out two smaller tables.
                let mut a = pool.table::<u64>(1)?;
                assert!(a.is_empty());
                a.push(9)?;
                assert_eq!(a.push(10), Err(Error::LengthMismatch));
                let mut b = pool.table::<i32>(2)?;
                b.push(-1)?;
                b.fill_remaining(3);
                b.reverse();
                assert_eq!(&*b, &[3, -1]);
                assert_eq!(&*a, &[9]);
                let expected = PoolUsage {
                    reserved_bytes: 16,
                    allocated_bytes: 16,
                    leased_bytes: 16,
                    allocations: 3,
                };
                assert_eq!(pool.usage(), expected);
                assert!(pool.optional_table::<u8>(1)?.is_none());
                assert!(matches!(
                    pool.table::<u8>(1),
                    Err(Error::ScratchLimit {
                        required: 17,
                        limit: 16
                    })
                ));
                assert_eq!(pool.usage(), expected);
                drop(a);
                assert_eq!(pool.usage().leased_bytes, 8);
                assert!(pool.optional_table::<u64>(1)?.unwrap().is_empty());
                assert_eq!(pool.usage().allocations, 3);
                drop(b);
                assert_eq!(pool.usage().leased_bytes, 0);
                assert_eq!(pool.usage().allocated_bytes, 16);
                new[0] = old[0] + 1;
                Ok(())
            },
        )
    })?;
    let program = support::manifest().program().transition(operation);
    assert!(matches!(
        program.prepare(&ExecutionContext::declare().memory_limit(23)),
        Err(Error::MemoryLimit {
            required: 24,
            limit: 23
        })
    ));
    let plan = program.prepare(&ExecutionContext::declare().memory_limit(24))?;
    assert_eq!(plan.storage_bytes(), 24);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [0])?;
    let mut run = plan.instantiate(&inputs)?;
    let mut other = plan.instantiate(inputs)?;
    run.execute_steps(6)?;
    other.execute_steps(2)?;
    assert_eq!(run.observe(&x)?, [6]);
    assert_eq!(other.observe(&x)?, [2]);
    Ok(())
}

#[test]
fn optional_storage_preserves_the_result_and_mandatory_failure_rolls_back() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u64>(), [1])?;
    let mut y = support::manifest().field(support::record::<u64>(), [1])?;
    let step = support::manifest().ordered((&mut x, &mut y), |(mut x, mut y)| {
        x.update("first", |old, next| {
            next[0] = old[0] + 1;
            Ok(())
        })?;
        let fixed = Workspace::new(8, || Ok(0_u64));
        x.overwrite_pair_with_workspace(
            &mut y,
            "rows",
            (),
            fixed.zip(ScratchPool::workspace(16))?,
            |(x, y), (), (next, total), _, (value, pool)| {
                assert_eq!(pool.usage().leased_bytes, 0);
                let entries = usize::try_from(x[0]).map_err(|_| Error::SizeOverflow)?;
                let mut rows = pool.table::<u64>(entries)?;
                rows.fill_remaining(2);
                *value = if let Some(mut copy) = pool.optional_table::<u64>(entries)? {
                    assert_eq!(entries, 1);
                    copy.fill_remaining(0);
                    copy.copy_from_slice(&rows);
                    copy.iter().sum()
                } else {
                    assert_eq!(entries, 2);
                    rows.iter().sum()
                };
                total[0] = y[0] + *value;
                next.copy_from_slice(x);
                Ok(())
            },
        )
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [0])?;
    inputs.bind(&y, [0])?;
    let mut run = plan.instantiate(inputs)?;
    run.execute()?;
    let saved = run.checkpoint()?;
    for _ in 0..2 {
        assert!(matches!(
            run.execute_steps(2),
            Err(Error::Execution { operation:"rows", completed_steps:2, cause, .. })
                if *cause == Error::ScratchLimit {required:24, limit:16}
        ));
        assert_eq!(run.completed_steps(), 2);
        assert_eq!(run.observe(&x)?, [2]);
        assert_eq!(run.observe(&y)?, [6]);
        run.restore(&saved)?;
    }
    let mut resumed = saved.into_run()?;
    resumed.execute()?;
    run.execute()?;
    assert_eq!(run.observe(&y)?, resumed.observe(&y)?);
    assert_eq!(resumed.observe(&y)?, [6]);
    Ok(())
}

#[test]
fn invalid_layout_is_distinct_from_a_zero_reservation() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u8>(), [1])?;
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace(
            "empty",
            (),
            ScratchPool::workspace(0),
            |_, (), out, pool| {
                assert!(matches!(
                    pool.optional_table::<u64>(usize::MAX),
                    Err(Error::SizeOverflow)
                ));
                assert!(pool.optional_table::<u8>(1)?.is_none());
                let mut empty = pool.table::<u64>(0)?;
                assert_eq!(empty.push(1), Err(Error::LengthMismatch));
                let mut units = pool.table::<()>(2)?;
                units.fill_remaining(());
                assert_eq!(units.len(), 2);
                assert_eq!(units.capacity(), 2);
                assert_eq!(pool.usage().allocated_bytes, 0);
                assert_eq!(pool.usage().allocations, 0);
                out[0] = 1;
                Ok(())
            },
        )
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare().memory_limit(2))?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [0])?;
    plan.instantiate(inputs)?.execute()
}

mod support;
