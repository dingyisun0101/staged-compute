//! Managed host tables share a run-local cache only under a tight grant.
use staged_compute::*;
use std::sync::{Arc, Mutex};

fn inputs(x: &Field<u32>, start: u32) -> Result<Inputs> {
    let mut values = Inputs::new();
    values.bind_shaped(x, [], [start])?;
    Ok(values)
}

#[test]
fn only_tight_grants_share_idle_storage_and_each_run_starts_empty() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [])?;
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut program = support::manifest().program();
    for operation in ["first", "second"] {
        let readings = log.clone();
        program = program.transition(support::manifest().ordered(&mut x, |mut x| {
            x.update_with_workspace(
                operation,
                (),
                ScratchPool::workspace(16),
                move |old, (), next, pool| {
                    readings.lock().unwrap().push(pool.usage());
                    let mut rows = pool.table::<u32>(4)?;
                    assert!(rows.is_empty());
                    rows.push(old[0] + 1)?;
                    next[0] = rows[0];
                    Ok(())
                },
            )
        })?);
    }
    // One field and two private outputs. Each call needs 16 bytes.
    let context = ExecutionContext::declare();
    let prepare = |bytes| program.prepare(&context.clone().memory_limit(bytes));
    assert!(matches!(
        prepare(27),
        Err(Error::MemoryLimit {
            required: 28,
            limit: 27
        })
    ));
    assert_eq!(program.prepare(&context)?.storage_bytes(), 44);
    let mut reference = None;
    for limit in [44, 43, 28] {
        let plan = prepare(limit)?;
        assert_eq!(plan.storage_bytes(), limit);
        assert!(
            plan.instructions()
                .iter()
                .all(|i| i.host_workspace_bytes() == 16)
        );
        let mut run = plan.instantiate(inputs(&x, 1)?)?;
        run.execute()?;
        let checkpoint = run.checkpoint()?;
        run.execute()?;
        run.restore(&checkpoint)?;
        run.execute()?;
        let mut resumed = checkpoint.into_run()?;
        resumed.execute()?;
        let mut other = plan.instantiate(inputs(&x, 3)?)?;
        other.execute()?;
        let mut schema = plan.checkpoint_schema("shared", 1)?;
        schema.field("x", &x)?;
        for state in [&run, &resumed] {
            assert_eq!(state.observe(&x)?, [5]);
            let bytes = schema.export(&state.checkpoint()?)?;
            assert_eq!(reference.get_or_insert_with(|| bytes.clone()), &bytes);
        }
        assert_eq!(other.observe(&x)?, [5]);
        let second = u64::from(limit < 44);
        let expected = [0, second, 1, 1, 1, 1, 0, second, 0, second];
        let samples = std::mem::take(&mut *log.lock().unwrap());
        assert_eq!(samples.len(), expected.len());
        for (usage, count) in samples.into_iter().zip(expected) {
            assert_eq!(usage.allocations, count);
            assert_eq!(usage.allocated_bytes, if count == 0 { 0 } else { 16 });
            assert_eq!(usage.leased_bytes, 0);
            assert_eq!(usage.reserved_bytes, 16);
        }
    }
    Ok(())
}

fn composed(context: ExecutionContext) -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [])?;
    let first = Workspace::new(4, || Ok(0_u32))
        .zip(ScratchPool::workspace(8).zip(ScratchPool::workspace(8))?)?;
    let last = ScratchPool::workspace(12).zip(Workspace::new(8, || Ok([0_u32; 2])))?;
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace("pair", (), first, |old, (), out, (sum, (a, b))| {
            let mut lhs = a.table::<u32>(2)?;
            assert!(a.optional_table::<u8>(1)?.is_none());
            assert_eq!(b.usage().leased_bytes, 0);
            let mut rhs = b.table::<u32>(2)?;
            lhs.push(old[0])?;
            rhs.push(1)?;
            assert_eq!(a.usage().leased_bytes, 8);
            assert_eq!(a.usage().allocated_bytes, 16);
            *sum = lhs[0] + rhs[0];
            out[0] = *sum;
            Ok(())
        })?;
        x.update_with_workspace("finish", (), last, |old, (), out, (pool, saved)| {
            // A different layout may evict the pair. Its own smaller cap
            // still applies, including on retry with a warm cache.
            assert_eq!(pool.usage().leased_bytes, 0);
            let mut rows = pool.table::<u8>(12)?;
            rows.fill_remaining(1);
            saved[0] = old[0];
            out[0] = saved[0] + u32::from(rows[0]);
            if old[0] == 3 {
                pool.table::<u8>(1)?;
            }
            Ok(())
        })
    })?;
    // 12 bytes of fields and private outputs, 12 fixed, max(8 + 8, 12) managed.
    let program = support::manifest().program().transition(step);
    assert!(matches!(
        program.prepare(&context.clone().memory_limit(39)),
        Err(Error::MemoryLimit { required: 40, .. })
    ));
    let plan = program.prepare(&context.memory_limit(40))?;
    assert_eq!(plan.storage_bytes(), 40);
    let mut run = plan.instantiate(inputs(&x, 0)?)?;
    for _ in 0..2 {
        assert!(matches!(run.execute_steps(2),
            Err(Error::Execution { operation: "finish", completed_steps: 1, cause })
                if *cause == Error::ScratchLimit { required: 13, limit: 12 }));
        assert_eq!(run.observe(&x)?, [2]);
    }
    run.restore(&plan.instantiate(inputs(&x, 4)?)?.checkpoint()?)?;
    run.execute_steps(2)?;
    assert_eq!(run.observe(&x)?, [8]);
    Ok(())
}

#[test]
fn zipped_limits_rollback_and_recovery() -> Result<()> {
    composed(ExecutionContext::declare())?;
    #[cfg(feature = "parallel")]
    composed(ExecutionContext::declare().cpu_workers(2.try_into().unwrap())?)?;
    Ok(())
}

#[test]
fn surplus_space_retains_distinct_types_without_relaxing_local_caps() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [])?;
    let counts = Arc::new(Mutex::new(Vec::new()));
    let observed = counts.clone();
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace(
            "integer",
            (),
            ScratchPool::workspace(12),
            |old, (), out, pool| {
                let mut table = pool.table::<u64>(1)?;
                table.push(u64::from(old[0]))?;
                out.copy_from_slice(old);
                Ok(())
            },
        )?;
        x.update_with_workspace(
            "real",
            (),
            ScratchPool::workspace(12),
            move |old, (), out, pool| {
                let mut table = pool.table::<f64>(1)?;
                table.push(f64::from(old[0]))?;
                assert!(pool.optional_table::<u8>(5)?.is_none());
                let usage = pool.usage();
                assert_eq!((usage.reserved_bytes, usage.leased_bytes), (12, 8));
                observed
                    .lock()
                    .unwrap()
                    .push((usage.allocated_bytes, usage.allocations));
                out[0] = old[0] + 1;
                Ok(())
            },
        )
    })?;
    let program = support::manifest().program().transition(step);
    // Both types fit together with 16 bytes left for the cache. With 15,
    // every switch must evict the incompatible idle buffer.
    for (limit, expected) in [
        (28, [(16, 2), (16, 2), (16, 2)]),
        (27, [(8, 2), (8, 4), (8, 6)]),
    ] {
        let plan = program.prepare(&ExecutionContext::declare().memory_limit(limit))?;
        let mut run = plan.instantiate(inputs(&x, 1)?)?;
        run.execute_steps(3)?;
        assert_eq!(run.observe(&x)?, [4]);
        assert_eq!(std::mem::take(&mut *counts.lock().unwrap()), expected);
    }
    Ok(())
}

#[test]
fn overflowing_private_sum_does_not_hide_a_representable_peak() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [])?;
    let large = usize::MAX / 2 + 1;
    let step = support::manifest().ordered(&mut x, |mut x| {
        for name in ["one", "two"] {
            x.update_with_workspace(
                name,
                (),
                ScratchPool::workspace(large),
                |old, (), out, pool| {
                    let mut rows = pool.table::<u32>(1)?;
                    rows.push(old[0] + 1)?;
                    out[0] = rows[0];
                    Ok(())
                },
            )?;
        }
        Ok(())
    })?;
    let program = support::manifest().program().transition(step);
    let ctx = ExecutionContext::declare();
    assert!(matches!(program.prepare(&ctx), Err(Error::SizeOverflow)));
    let plan = program.prepare(&ctx.memory_limit(large + 12))?;
    assert_eq!(plan.storage_bytes(), large + 12);
    let mut run = plan.instantiate(inputs(&x, 0)?)?;
    run.execute()?;
    assert_eq!(run.observe(&x)?, [2]);
    Ok(())
}

struct Counter(u32);
impl DeviceBlock for Counter {
    fn advance(&mut self, steps: u64) -> Result<()> {
        self.0 += 2 * u32::try_from(steps).unwrap();
        Ok(())
    }
}

#[test]
fn placement_compares_the_fitting_host_and_resident_candidates() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [])?;
    let step = support::manifest().ordered(&mut x, |mut x| {
        for name in ["alpha", "beta"] {
            x.update_with_workspace(
                name,
                (),
                ScratchPool::workspace(16),
                |old, (), out, pool| {
                    pool.table::<u32>(4)?;
                    out[0] = old[0] + 1;
                    Ok(())
                },
            )?;
        }
        Ok(())
    })?;
    let mut device = support::manifest().device::<Counter>("counter", 1, 8);
    let key = device.state(&x, [], |state| Ok(vec![state.0]))?;
    let program = support::manifest()
        .program()
        .transition(step)
        .with_device_block(
            device,
            || Ok(()),
            move |_, data| Ok(Counter(data.get(&key)?[0])),
        )?;
    let ctx = ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 10,
        gpu_ps: 20,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 0,
    });
    for (limit, expected, bytes) in [(44, Cpu, 44), (28, Cpu, 28), (27, Gpu, 12)] {
        let plan = program.prepare(&ctx.clone().memory_limit(limit))?;
        assert_eq!(plan.instructions()[0].device(), expected);
        assert_eq!(plan.storage_bytes(), bytes);
        let mut run = plan.instantiate(inputs(&x, 0)?)?;
        run.execute_steps(2)?;
        assert_eq!(run.observe(&x)?, [4]);
    }
    let tight = ctx.memory_limit(28);
    let forced = program.prepare(&tight.clone().select_device(Required(Gpu)))?;
    assert_eq!(forced.storage_bytes(), 12);
    let host = program.prepare(&tight.select_device(Required(Cpu)))?;
    assert_eq!(host.storage_bytes(), 28);
    Ok(())
}

mod support;
