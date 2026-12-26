//! Check typed host storage using live buffers and actual public kernels.
use staged_compute::*;
use std::sync::{Arc, Mutex};

fn inputs(x: &Field<u32>, value: u32) -> Result<Inputs> {
    let mut input = Inputs::new();
    input.bind(x, [value])?;
    Ok(input)
}

// Neither Default nor a numerical conversion is required to store a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row(u32);

#[test]
fn only_matching_sequential_tables_share_and_runs_are_independent() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let log = Arc::new(Mutex::new(Vec::new()));
    let mut program = support::manifest().program();
    for name in ["first", "second"] {
        let log = log.clone();
        let rows = FixedTable::<Row>::workspace(4)?;
        let step = support::manifest().ordered(&mut x, |mut x| {
            x.update_with_workspace(name, (), rows, move |old, (), out, rows| {
                assert!(rows.is_empty());
                assert_eq!(rows.capacity(), 4);
                rows.push(Row(old[0]))?;
                rows.fill_remaining(Row(1));
                assert_eq!(rows.push(Row(0)), Err(Error::LengthMismatch));
                rows.reverse();
                out[0] = rows[3].0 + rows[0].0;
                log.lock().unwrap().push(rows.as_ptr().addr());
                Ok(())
            })
        })?;
        program = program.transition(step);
    }
    let context = ExecutionContext::declare();
    assert_eq!(program.prepare(&context)?.storage_bytes(), 44);
    assert!(matches!(
        program.prepare(&context.clone().memory_limit(27)),
        Err(Error::MemoryLimit {
            required: 28,
            limit: 27
        })
    ));
    let mut reference = None;
    for limit in [44, 43, 28] {
        let plan = program.prepare(&context.clone().memory_limit(limit))?;
        let shared = limit < 44;
        assert_eq!(plan.storage_bytes(), if shared { 28 } else { 44 });
        assert!(
            plan.instructions()
                .iter()
                .all(|op| op.host_workspace_bytes() == 16)
        );
        let mut run = plan.instantiate(inputs(&x, 0)?)?;
        let mut other = plan.instantiate(inputs(&x, 2)?)?;
        run.execute()?;
        let save = run.checkpoint()?;
        run.execute()?;
        other.execute()?;
        run.restore(&save)?;
        run.execute()?;
        let mut resumed = save.into_run()?;
        resumed.execute()?;
        let mut schema = plan.checkpoint_schema("fixed", 1)?;
        schema.field("x", &x)?;
        for state in [&run, &resumed] {
            assert_eq!(state.observe(&x)?, [4]);
            let bytes = schema.export(&state.checkpoint()?)?;
            assert_eq!(reference.get_or_insert_with(|| bytes.clone()), &bytes);
        }
        let pointers = std::mem::take(&mut *log.lock().unwrap());
        assert_eq!(pointers.len(), 10);
        for step in pointers.as_chunks::<2>().0 {
            assert_eq!(step[0] == step[1], shared);
        }
        assert_eq!(&pointers[..2], &pointers[2..4]);
        assert_eq!(&pointers[..2], &pointers[6..8]);
        assert_ne!(pointers[0], pointers[4]);
        assert_ne!(pointers[0], pointers[8]);
    }
    Ok(())
}

fn zipped(context: ExecutionContext) -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let mut y = support::manifest().field(support::record::<u32>(), [1])?;
    let step = support::manifest().ordered((&mut x, &mut y), |(mut x, mut y)| {
        let tables = FixedTable::<u32>::workspace(2)?
            .zip(Workspace::new(4, || Ok(0_u32)).zip(FixedTable::<u32>::workspace(2)?)?)?;
        x.update_with_workspace("both", (), tables, |old, (), out, (a, (sum, b))| {
            assert!(a.is_empty() && b.is_empty());
            a.push(old[0])?;
            b.push(1)?;
            assert_ne!(a.as_ptr(), b.as_ptr());
            *sum = a[0] + b[0];
            out[0] = *sum;
            Ok(())
        })?;
        let next = FixedTable::<u32>::workspace(2)?
            .zip(FixedTable::<u64>::workspace(1)?)?
            .zip(FixedTable::<u32>::workspace(1)?)?;
        x.overwrite_pair_with_workspace(
            &mut y,
            "finish",
            (),
            next,
            |(x, y), (), (out, other), _, ((a, wide), short)| {
                assert!(a.is_empty() && wide.is_empty() && short.is_empty());
                a.fill_remaining(x[0]);
                wide.push(u64::from(y[0]))?;
                short.push(a[0])?;
                out[0] = short[0];
                other[0] = u32::try_from(wide[0]).unwrap() + 1;
                if x[0] == 2 {
                    return Err(Error::Kernel("discard"));
                }
                Ok(())
            },
        )
    })?;
    let program = support::manifest().program().transition(step);
    // 20 field and output bytes + 4 opaque + 2*8 zipped + 8 wide + 4 short.
    assert_eq!(program.prepare(&context)?.storage_bytes(), 60);
    assert!(matches!(
        program.prepare(&context.clone().memory_limit(51)),
        Err(Error::MemoryLimit { required: 52, .. })
    ));
    let plan = program.prepare(&context.memory_limit(52))?;
    let start = |value| {
        let mut input = inputs(&x, value)?;
        input.bind(&y, [0])?;
        plan.instantiate(input)
    };
    let mut run = start(0)?;
    for _ in 0..2 {
        assert!(matches!(run.execute_steps(2), Err(Error::Execution {
            operation: "finish", completed_steps: 1, cause
        }) if *cause == Error::Kernel("discard")));
        assert_eq!(run.observe(&x)?, [1]);
        assert_eq!(run.observe(&y)?, [1]);
    }
    run.restore(&start(3)?.checkpoint()?)?;
    run.execute_steps(2)?;
    assert_eq!(run.observe(&x)?, [5]);
    Ok(())
}

#[test]
fn nested_zips_type_and_extent_checks_retry_and_restore() -> Result<()> {
    zipped(ExecutionContext::declare())?;
    #[cfg(feature = "parallel")]
    zipped(ExecutionContext::declare().cpu_workers(2.try_into().unwrap())?)?;
    Ok(())
}

#[test]
fn fixed_reuse_precedes_variable_cache_sharing() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let samples = Arc::new(Mutex::new(Vec::new()));
    let step = support::manifest().ordered(&mut x, |mut x| {
        for name in ["a", "b"] {
            let samples = samples.clone();
            let work = ScratchPool::workspace(8).zip(FixedTable::<u32>::workspace(2)?)?;
            x.update_with_workspace(name, (), work, move |old, (), next, (pool, fixed)| {
                samples.lock().unwrap().push(pool.usage().allocations);
                let mut variable = pool.table::<u32>(2)?;
                fixed.push(old[0])?;
                variable.push(fixed[0] + 1)?;
                next[0] = variable[0];
                Ok(())
            })?;
        }
        Ok(())
    })?;
    let p = support::manifest().program().transition(step);
    // 12 field/output bytes and two operations declaring 8 fixed + 8 variable.
    for (limit, reserved, prior) in [
        (44, 44, 0),
        (43, 36, 0),
        (36, 36, 0),
        (35, 35, 1),
        (28, 28, 1),
    ] {
        let plan = p.prepare(&ExecutionContext::declare().memory_limit(limit))?;
        assert_eq!(plan.storage_bytes(), reserved);
        let mut run = plan.instantiate(inputs(&x, 0)?)?;
        run.execute()?;
        assert_eq!(run.observe(&x)?, [2]);
        assert_eq!(std::mem::take(&mut *samples.lock().unwrap()), [0, prior]);
    }
    Ok(())
}

#[test]
fn invalid_layout_and_zero_capacity_are_distinct() -> Result<()> {
    assert!(matches!(
        FixedTable::<u64>::workspace(usize::MAX),
        Err(Error::SizeOverflow)
    ));
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let step = support::manifest().ordered(&mut x, |mut x| {
        let tables = FixedTable::<Row>::workspace(0)?.zip(FixedTable::<()>::workspace(3)?)?;
        x.update_with_workspace("zero", (), tables, |_, (), out, (empty, units)| {
            assert_eq!(empty.push(Row(1)), Err(Error::LengthMismatch));
            assert!(units.is_empty());
            units.fill_remaining(());
            assert_eq!(units.len(), 3);
            out[0] = 3;
            Ok(())
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare().memory_limit(8))?;
    plan.instantiate(inputs(&x, 0)?)?.execute_steps(2)
}

/// A resident alternative performs both additions without host scratch.
struct Resident(u32);

impl DeviceBlock for Resident {
    fn advance(&mut self, steps: u64) -> Result<()> {
        self.0 += 2 * u32::try_from(steps).unwrap();
        Ok(())
    }
}

#[test]
fn compatible_tables_keep_the_host_eligible_before_placement() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let mut program = support::manifest().program();
    for name in ["a", "b"] {
        let step = support::manifest().ordered(&mut x, |mut x| {
            x.update_with_workspace(
                name,
                (),
                FixedTable::<u32>::workspace(4)?,
                |old, (), out, rows| {
                    rows.push(old[0] + 1)?;
                    out[0] = rows[0];
                    Ok(())
                },
            )
        })?;
        program = program.transition(step);
    }
    let mut bindings = support::manifest().device::<Resident>("counter", 1, 8);
    let key = bindings.state(&x, [1], |r| Ok(vec![r.0]))?;
    let program = program.with_device_block(
        bindings,
        || Ok(()),
        move |_, input| Ok(Resident(input.get(&key)?[0])),
    )?;
    let ctx = ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 1,
        gpu_ps: 2,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 0,
    });
    for (limit, device, bytes) in [(44, Cpu, 44), (28, Cpu, 28), (27, Gpu, 12)] {
        let plan = program.prepare(&ctx.clone().memory_limit(limit))?;
        assert_eq!(plan.storage_bytes(), bytes);
        assert!(plan.instructions().iter().all(|op| op.device() == device));
        let mut run = plan.instantiate(inputs(&x, 1)?)?;
        run.execute_steps(2)?;
        assert_eq!(run.observe(&x)?, [5]);
    }
    Ok(())
}

mod support;
