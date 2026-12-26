//! Run-private storage accounting, lifetime, recovery and provider selection.
use staged_compute::*;
use std::{
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
    },
};

#[test]
fn exact_budget_reuse_and_checkpoint_isolation() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u64>(), [2])?;
    let increment = support::manifest().field(support::record::<u64>(), [1])?;
    let starts = Arc::new(AtomicUsize::new(0));
    let track = starts.clone();
    let work = Workspace::new(16, move || {
        track.fetch_add(1, SeqCst);
        // A workspace can be Send without being Sync.
        Ok([Cell::new(0_u64), Cell::new(0)])
    });
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace("add", &increment, work, |x, delta, next, w| {
            assert_eq!(next, [0; 2]);
            for i in 0..2 {
                w[i].set(x[i] + delta[0]);
                next[i] = w[i].get();
            }
            Ok(())
        })
    })?;
    let program = support::manifest().program().transition(step);
    // 24 input bytes, 16 private output bytes, 16 persistent scratch bytes.
    let context = ExecutionContext::declare();
    assert!(matches!(
        program.prepare(&context.clone().memory_limit(55)),
        Err(Error::MemoryLimit {
            required: 56,
            limit: 55
        })
    ));
    let plan = program.prepare(&context.memory_limit(56))?;
    assert_eq!(plan.storage_bytes(), 56);
    assert_eq!(plan.instructions()[0].host_workspace_bytes(), 16);
    let mut schema = plan.checkpoint_schema("two-values", 1)?;
    schema.field("x", &x)?;
    schema.field("increment", &increment)?;
    let input = |n| {
        let mut input = Inputs::new();
        input.bind(&x, [1, 2])?;
        input.bind(&increment, [n])?;
        Ok(input)
    };
    assert!(matches!(
        plan.instantiate(Inputs::new()),
        Err(Error::MissingBinding { .. })
    ));
    assert_eq!(starts.load(SeqCst), 0);
    let mut a = plan.instantiate(input(2)?)?;
    let mut b = plan.clone().instantiate(input(3)?)?;
    a.execute_steps(4)?;
    b.execute_steps(2)?;
    assert_eq!(a.observe(&x)?, [9, 10]);
    assert_eq!(b.observe(&x)?, [7, 8]);
    let saved = a.checkpoint()?;
    let bytes = schema.export(&saved)?;
    b.restore(&saved)?;
    assert_eq!(starts.load(SeqCst), 2);
    let mut c = schema.import(&bytes)?.into_run()?;
    assert_eq!(starts.load(SeqCst), 3);
    for run in [&mut a, &mut b, &mut c] {
        run.execute_steps(7)?;
        assert_eq!(run.observe(&x)?, [23, 24]);
    }
    assert_eq!(
        schema.export(&a.checkpoint()?)?,
        schema.export(&c.checkpoint()?)?
    );
    assert_eq!(starts.load(SeqCst), 3);
    Ok(())
}

fn retry(context: ExecutionContext) -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [2])?;
    let mut y = support::manifest().field(support::record::<u64>(), [2])?;
    let bound = support::manifest().field(support::record::<i32>(), [1])?;
    let step = support::manifest().ordered((&mut x, &mut y), |(mut x, mut y)| {
        x.update_with_workspace(
            "first",
            (),
            Workspace::new(4, || Ok(0_i32)),
            |old, (), out, work| {
                *work = old[0] + 1;
                out.fill(*work);
                Ok(())
            },
        )?;
        x.update("plain", |old, out| {
            out.copy_from_slice(old);
            Ok(())
        })?;
        x.overwrite_pair_with_workspace(
            &mut y,
            "last",
            &bound,
            Workspace::new(16, || Ok([0_u64; 2])),
            |(x, y), threshold, (a, b), pool, work| {
                work.copy_from_slice(y);
                pool.for_each_pair(a, b, 1.try_into().unwrap(), |offset, a, b| {
                    for (i, (p, q)) in a.iter_mut().zip(b).enumerate() {
                        *p = x[i + offset];
                        *q = work[i + offset] + 1;
                    }
                    Ok(())
                })?;
                if x[0] == threshold[0] {
                    work.fill(u64::MAX);
                    return Err(Error::Kernel("failed"));
                }
                Ok(())
            },
        )
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&context)?;
    // 28 authoritative, 32 private (one move), 20 in two workspaces.
    assert_eq!(plan.storage_bytes(), 80);
    assert_eq!(plan.workspace_reuse().len(), 1);
    let make = |stop| {
        let mut inputs = Inputs::new();
        inputs.bind(&x, [0; 2])?;
        inputs.bind(&y, [0; 2])?;
        inputs.bind(&bound, [stop])?;
        plan.instantiate(inputs)
    };
    let mut run = make(2)?;
    for _ in 0..2 {
        assert!(matches!(run.execute_steps(4),Err(Error::Execution{
            operation:"last",completed_steps:1,cause,..}) if *cause == Error::Kernel("failed")));
        assert_eq!(run.observe(&x)?, [1; 2]);
        assert_eq!(run.observe(&y)?, [1; 2]);
    }
    run.restore(&make(0)?.checkpoint()?)?;
    run.execute_steps(4)?;
    assert_eq!(run.observe(&x)?, [4; 2]);
    assert_eq!(run.observe(&y)?, [4; 2]);
    Ok(())
}

#[test]
fn mixed_kernels_restart_from_the_first_workspace_after_failure() -> Result<()> {
    retry(ExecutionContext::declare())?;
    #[cfg(feature = "parallel")]
    retry(ExecutionContext::declare().cpu_workers(2.try_into().unwrap())?)?;
    Ok(())
}

#[test]
fn partial_initialization_drops_prior_scratch_and_the_plan_stays_usable() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u8>(), [1])?;
    let marker = Arc::new(());
    let first = marker.clone();
    let attempts = AtomicUsize::new(0);
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace(
            "first",
            (),
            Workspace::new(0, move || Ok(first.clone())),
            |old, (), out, _| {
                out.copy_from_slice(old);
                Ok(())
            },
        )?;
        x.update_with_workspace(
            "second",
            (),
            Workspace::new(0, move || {
                if attempts.fetch_add(1, SeqCst) == 0 {
                    Err(Error::AllocationFailed)
                } else {
                    Ok(())
                }
            }),
            |old, (), out, _| {
                out[0] = old[0] + 1;
                Ok(())
            },
        )
    })?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [4])?;
    assert!(matches!(
        plan.instantiate(&inputs),
        Err(Error::AllocationFailed)
    ));
    assert_eq!(Arc::strong_count(&marker), 2);
    let mut run = plan.instantiate(inputs)?;
    assert_eq!(Arc::strong_count(&marker), 3);
    run.execute()?;
    assert_eq!(run.observe(&x)?, [5]);
    drop(run);
    assert_eq!(Arc::strong_count(&marker), 2);
    Ok(())
}

struct Resident(u64);
impl DeviceBlock for Resident {
    fn advance(&mut self, steps: u64) -> Result<()> {
        self.0 += steps;
        Ok(())
    }
}

#[test]
fn host_cost_and_initializer_are_exclusive_to_host_placement() -> Result<()> {
    for bytes in [32, usize::MAX] {
        let mut x = support::manifest().field(support::record::<u64>(), [1])?;
        let mut device = support::manifest().device::<Resident>("test", 1, 8);
        let key = device.state(&x, [1], |r| Ok(vec![r.0]))?;
        let transition = support::manifest()
            .ordered(&mut x, |mut x| {
                x.update_with_workspace(
                    "step",
                    (),
                    Workspace::new(bytes, || -> Result<()> { panic!("unused host allocation") }),
                    |_, (), _, _| unreachable!(),
                )
            })?
            .with_device_block(
                device,
                || Ok(()),
                move |_, input| Ok(Resident(input.get(&key)?[0])),
            )?;
        let program = support::manifest().program().transition(transition);
        let host = program.prepare(&ExecutionContext::declare());
        if bytes == usize::MAX {
            assert!(matches!(host, Err(Error::SizeOverflow)));
        } else {
            assert_eq!(host?.storage_bytes(), 48);
        }
        let ctx = ExecutionContext::declare()
            .grant_gpu(Projection {
                cpu_ps: 1,
                gpu_ps: 2,
                cpu_fixed_ns: 0,
                gpu_fixed_ns: 0,
            })
            .memory_limit(16);
        let plan = program.prepare(&ctx)?;
        assert_eq!(plan.provider(), "test");
        assert_eq!(plan.storage_bytes(), 16);
        let mut inputs = Inputs::new();
        inputs.bind(&x, [3])?;
        let mut run = plan.instantiate(inputs)?;
        run.execute_steps(2)?;
        assert_eq!(run.observe(&x)?, [5]);
    }
    Ok(())
}

#[test]
fn composed_scratch_is_admitted_together_and_initializes_only_on_use() -> Result<()> {
    let never = || -> Result<()> { panic!("factory ran before admission") };
    assert!(matches!(
        Workspace::new(usize::MAX, never).zip(Workspace::new(1, never)),
        Err(Error::SizeOverflow)
    ));
    let token = Arc::new(());
    let held = token.clone();
    let first = Workspace::new(8, move || Ok((held.clone(), [0_u32; 2])));
    let calls = AtomicUsize::new(0);
    let second = Workspace::new(4, move || {
        if calls.fetch_add(1, SeqCst) == 0 {
            Err(Error::AllocationFailed)
        } else {
            Ok(0_u32)
        }
    });
    let mut x = support::manifest().field(support::record::<u32>(), [2])?;
    let work = first.zip(second)?;
    let step = support::manifest().ordered(&mut x, |mut x| {
        x.update_with_workspace("composed", (), work, |old, (), out, ((_, tmp), sum)| {
            tmp.copy_from_slice(old);
            *sum = tmp.iter().sum();
            out.fill(*sum);
            Ok(())
        })
    })?;
    let program = support::manifest().program().transition(step);
    assert!(matches!(
        program.prepare(&ExecutionContext::declare().memory_limit(27)),
        Err(Error::MemoryLimit { required: 28, .. })
    ));
    let plan = program.prepare(&ExecutionContext::declare().memory_limit(28))?;
    assert_eq!(plan.instructions()[0].host_workspace_bytes(), 12);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1, 2])?;
    assert!(matches!(
        plan.instantiate(&inputs),
        Err(Error::AllocationFailed)
    ));
    assert_eq!(Arc::strong_count(&token), 2);
    let mut run = plan.instantiate(inputs)?;
    run.execute_steps(2)?;
    assert_eq!(run.observe(&x)?, [6, 6]);
    Ok(())
}

mod support;
