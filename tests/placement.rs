//! Exercise the provider protocol with a deliberately failing device test double.
use staged_compute::*;

struct Broken(Vec<u32>, Vec<u32>);
impl DeviceBlock for Broken {
    fn advance(&mut self, _: u64) -> Result<()> {
        self.0.fill(99);
        Err(Error::Kernel("partial device write"))
    }
}

#[test]
fn grant_projection_and_failed_batch_recovery() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [2])?;
    let mut y = support::manifest().field(support::record::<u32>(), [2])?;
    let p = support::manifest().field(support::record::<u32>(), [])?;
    let key = ReductionKey::default();
    let sum = support::manifest()
        .measure("sum", (&x, &y, &p), |(x, _, _)| Ok(x.iter().sum::<u32>()))
        .with_device_reduction(&key);
    let mut fields = support::manifest().device::<Broken>("mock", 2, 64);
    let a = fields.state(&x, [2], |g| Ok(g.0.clone()))?;
    let b = fields.state(&y, [2], |g| Ok(g.1.clone()))?;
    fields.input(&p, [])?;
    fields.reduction(&key, (&x, &y, &p), |g| Ok(g.0.iter().sum()))?;
    let step = support::manifest()
        .simultaneous((&mut x, &mut y), |(mut a, mut b)| {
            a.overwrite_pair(
                &mut b,
                "pair",
                &p,
                Tile {
                    sites: 2.try_into().unwrap(),
                    steps: 1.try_into().unwrap(),
                },
                |_, _, _, _, _| Err(Error::Kernel("host")),
            )
        })?
        .with_device_block(
            fields,
            || Ok(()),
            move |_, inputs| Ok(Broken(inputs.get(&a)?.to_vec(), inputs.get(&b)?.to_vec())),
        )?;
    let program = support::manifest().program().transition(step).retain(&sum);
    let explicit = program.prepare(&ExecutionContext::declare().prefer_gpu())?;
    assert_eq!(explicit.placement(), Some(Gpu));
    assert_eq!(explicit.projected_costs(), None);
    assert!(matches!(
        program.prepare(&ExecutionContext::declare().grant_unpriced_gpu()),
        Err(Error::MissingCostEvidence)
    ));
    let cost = Projection {
        cpu_ps: 1000,
        gpu_ps: 100,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 0,
    };
    let context = ExecutionContext::declare().grant_gpu(cost);
    let plan = program.prepare(&context)?;
    assert_eq!(plan.provider(), "mock");
    // The resident kernel never needs the two private host outputs.
    assert_eq!(plan.storage_bytes(), 84);
    let tight = context
        .clone()
        .memory_limit(84)
        .select_device(Required(Gpu));
    assert_eq!(program.prepare(&tight)?.provider(), "mock");
    let limited = context
        .clone()
        .memory_limit(83)
        .select_device(Preferred(Gpu));
    let fallback = program.prepare(&limited)?;
    assert_eq!(fallback.storage_bytes(), 36);
    assert_eq!(fallback.fallbacks()[0].reason, Reason::MemoryLimit);

    assert_eq!(plan.projected_costs(), Some([2000, 200]));
    assert_eq!(
        program
            .prepare(&context.clone().select_device(Automatic))?
            .provider(),
        "mock"
    );
    let transfers = ExecutionContext::declare().grant_gpu(Projection {
        gpu_fixed_ns: 5,
        ..cost
    });
    assert_eq!(program.prepare(&transfers)?.provider(), "host");
    assert_eq!(
        program
            .prepare(&transfers.select_device(Preferred(Gpu)))?
            .provider(),
        "mock"
    );
    let small = context.clone().memory_limit(36);
    assert_eq!(program.prepare(&small)?.provider(), "host");
    assert!(matches!(
        program.prepare(&small.select_device(Required(Gpu))),
        Err(Error::MemoryLimit { .. })
    ));
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1, 2])?;
    inputs.bind(&y, [1, 2])?;
    inputs.bind_shaped(&p, [], [0])?;
    let mut run = plan.instantiate(inputs)?;
    let saved = run.checkpoint()?;
    let schema = |plan: &Plan| -> Result<_> {
        let mut schema = plan.checkpoint_schema("mock-pair", 1)?;
        schema.field("left", &x)?;
        schema.field("right", &y)?;
        schema.field("parameter", &p)?;
        Ok(schema)
    };
    let archive = schema(&plan)?.export(&saved)?;
    assert!(matches!(
        schema(&fallback)?.import(&archive),
        Err(Error::IncompatibleCheckpoint)
    ));
    let rebuilt = program.prepare(&context)?;
    let resumed = schema(&rebuilt)?.import(&archive)?.into_run()?;
    assert_eq!(resumed.observe(&sum)?, 3);
    assert_eq!(run.observe(&sum)?, 3);
    assert!(matches!(
        run.execute_steps(64),
        Err(Error::Execution {
            completed_steps: 0,
            ..
        })
    ));
    assert!(!run.is_valid());
    assert_eq!(run.observe(&x), Err(Error::InvalidRun));
    assert_eq!(run.execute(), Err(Error::InvalidRun));
    assert!(matches!(run.checkpoint(), Err(Error::InvalidRun)));
    run.restore(&saved)?;
    assert_eq!(run.observe(&x)?, [1, 2]);

    let other = support::manifest()
        .measure("sum", (&x, &y, &p), |_| Ok(42_u32))
        .with_device_reduction(&ReductionKey::default());
    let incompatible = support::manifest().program().retain(&other);
    let prefer_gpu = context.clone().select_device(Preferred(Gpu));
    let choices = [("host only", &incompatible), ("resident", &program)];
    let automatic = prefer_gpu.prepare_alternatives(Automatic, choices, |k, _| {
        if k == "resident" { 100 } else { 1 }
    })?;
    assert_eq!(automatic.choice, "resident");
    assert!(!automatic.assessments[0].fallbacks.is_empty());
    assert!(matches!(
        prefer_gpu.prepare_alternatives(Preferred("host only"), choices, |_, _| 10),
        Err(Error::ConflictingPreferences)
    ));
    // The preference applies per case. Honoring it in one workload cannot
    // offset missing it in another workload with a different implementation.
    let sweep = [
        SweepCase::new([(1, Ok(&program)), (2, Ok(&incompatible))], &prefer_gpu, 1),
        SweepCase::new([(1, Ok(&incompatible)), (2, Ok(&program))], &prefer_gpu, 99),
    ];
    assert!(matches!(
        prepare_sweep(Automatic, sweep, |_, _, _| -> u128 { panic!() }),
        Err(Error::ConflictingPreferences)
    ));
    let incompatible = program.retain(&other);
    assert!(matches!(
        incompatible.prepare(&context.select_device(Required(Gpu))),
        Err(Error::DeviceUnavailable { .. })
    ));
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn failed_tile_replays_only_before_the_first_bad_step() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [7])?;
    let mut y = support::manifest().field(support::record::<u32>(), [7])?;
    let p = support::manifest().field(support::record::<u32>(), [])?;
    let tile = Tile {
        sites: 3.try_into().unwrap(),
        steps: 8.try_into().unwrap(),
    };
    let step = support::manifest().simultaneous((&mut x, &mut y), |(mut a, mut b)| {
        a.overwrite_pair(
            &mut b,
            "both",
            &p,
            tile,
            |(x, y), limit, start, count, (a, b)| {
                for j in 0..a.len() {
                    a[j] = x[start + j] + u32::from(count);
                    b[j] = y[start + j] + u32::from(count);
                    if start + j == 6 && a[j] > limit {
                        return Err(Error::Kernel("limit"));
                    }
                }
                Ok(())
            },
        )
    })?;
    let ctx = ExecutionContext::declare().cpu_workers(2.try_into().unwrap())?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ctx)?;
    let mut data = Inputs::new();
    data.bind(&x, [0; 7])?;
    data.bind(&y, [1; 7])?;
    data.bind_shaped(&p, [], [11])?;
    let mut run = plan.instantiate(data)?;
    assert!(matches!(
        run.execute_steps(16),
        Err(Error::Execution {
            completed_steps: 11,
            ..
        })
    ));
    assert_eq!(run.observe(&x)?, [11; 7]);
    assert_eq!(run.observe(&y)?, [12; 7]);
    assert!(run.is_valid());
    Ok(())
}

mod support;
