//! Directional qualification through the public API, using a device test
//! double. The physics crate exercises the same path with real CUDA kernels.
use staged_compute::*;

struct Pair {
    x: u64,
    tick: u64,
    delta: u64,
    diverge: bool,
}

impl DeviceBlock for Pair {
    fn advance(&mut self, n: u64) -> Result<()> {
        for _ in 0..n {
            self.tick += 1;
            self.x += self.delta + u64::from(self.diverge && self.tick == 2);
        }
        Ok(())
    }
}

struct Fixture {
    plan: Plan,
    schema: CheckpointSchema,
    x: Field<u64>,
    tick: Field<u64>,
    delta: Field<u64>,
    origin: Measurement<u64>,
}

impl Fixture {
    fn new(device: Device, diverge: bool) -> Result<Self> {
        let mut x = support::manifest().field(support::record::<u64>(), [1])?;
        let mut tick = support::manifest().field(support::record::<u64>(), [1])?;
        let delta = support::manifest().field(support::record::<u64>(), [])?;
        let key = ReductionKey::default();
        let origin = support::manifest()
            .measure("first", (&x, &tick, &delta), |(a, _, _)| Ok(a[0]))
            .with_device_reduction(&key)
            .at_initialization();
        let mut fields = support::manifest().device::<Pair>("test-device", 1, 24);
        let a = fields.state(&x, [1], |g| Ok(vec![g.x]))?;
        let b = fields.state(&tick, [1], |g| Ok(vec![g.tick]))?;
        let c = fields.input(&delta, [])?;
        fields.reduction(&key, (&x, &tick, &delta), |g| Ok(g.x))?;
        let step = support::manifest()
            .simultaneous((&mut x, &mut tick), |(mut a, mut b)| {
                a.update_pair_with(&mut b, "advance", &delta, |(x, t), d, (out, next)| {
                    out[0] = x[0] + d[0];
                    next[0] = t[0] + 1;
                    Ok(())
                })
            })?
            .with_device_block(
                fields,
                || Ok(()),
                move |_, inputs| {
                    Ok(Pair {
                        x: inputs.get(&a)?[0],
                        tick: inputs.get(&b)?[0],
                        delta: inputs.get(&c)?[0],
                        diverge,
                    })
                },
            )?;
        let context = ExecutionContext::declare()
            .grant_gpu(Projection {
                cpu_ps: 10,
                gpu_ps: 1,
                cpu_fixed_ns: 0,
                gpu_fixed_ns: 0,
            })
            .select_device(Required(device));
        let plan = support::manifest()
            .program()
            .transition(step)
            .retain(&origin)
            .prepare(&context)?;
        let mut schema = plan.checkpoint_schema("counter", 3)?;
        schema.field("x", &x)?;
        schema.field("step", &tick)?;
        schema.field("increment", &delta)?;
        schema.initial("initial", &origin)?;
        Ok(Self {
            plan,
            schema,
            x,
            tick,
            delta,
            origin,
        })
    }

    fn run(&self, start: u64, delta: u64) -> Result<Run> {
        let mut data = Inputs::new();
        data.bind(&self.x, [start])?;
        data.bind(&self.tick, [0])?;
        data.bind_shaped(&self.delta, [], [delta])?;
        self.plan.instantiate(data)
    }

    fn migration(&self) -> Result<MigrationSchema<'_>> {
        self.schema
            .bitwise_migration("u64-add-v1", MigrationSampling::Deterministic)
    }
}

#[test]
fn reference_runs_are_disposable_and_directional() -> Result<()> {
    for (from, to) in [(Cpu, Gpu), (Gpu, Cpu)] {
        let a = Fixture::new(from, false)?;
        let b = Fixture::new(to, false)?;
        let source = a.migration()?;
        let target = b.migration()?;
        let mut trial = a.run(2, 3)?;
        let first = source.export(&trial.checkpoint()?)?;
        trial.execute()?;
        let second = source.export(&trial.checkpoint()?)?;
        trial.execute_steps(4)?;
        let last = source.export(&trial.checkpoint()?)?;
        let provider = source.provider();
        assert_eq!(provider, (from, a.plan.provider()));
        let checks: [(u64, &[u8]); 2] = [(1, &second), (4, &last)];
        let verified = target.qualify_from(provider, &first, &checks)?;
        let mut production = a.run(91, 3)?;
        production.execute_steps(17)?;
        let saved = production.checkpoint()?;
        let bytes = source.export(&saved)?;
        assert!(target.import(&bytes).is_err());
        assert!(a.schema.import(&bytes).is_err());
        assert!(verified.import(&a.schema.export(&saved)?).is_err());
        assert_eq!(source.import(&bytes)?.completed_steps(), 17);
        let mut changed = bytes.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert!(matches!(
            verified.import(&changed),
            Err(Error::InvalidCheckpoint)
        ));
        let wrong = source.export(&a.run(91, 4)?.checkpoint()?)?;
        assert!(matches!(
            verified.import(&wrong),
            Err(Error::IncompatibleCheckpoint)
        ));
        let mut run = verified.import(&bytes)?.into_run()?;
        assert_eq!(run.completed_steps(), 17);
        assert_eq!(run.observe(&b.origin)?, 91);
        assert_eq!(run.observe(&b.x)?, [142]);
        run.execute_steps(9)?;
        assert_eq!(run.observe(&b.tick)?, [26]);
        assert_eq!(run.observe(&b.x)?, [169]);
        let reverse = target.export(&run.checkpoint()?)?;
        assert!(verified.import(&reverse).is_err());
        assert!(source.import(&reverse).is_err());
        assert_eq!(production.completed_steps(), 17);
    }
    Ok(())
}

#[test]
fn a_late_bit_difference_invalidates_the_route() -> Result<()> {
    let a = Fixture::new(Cpu, false)?;
    let b = Fixture::new(Gpu, true)?;
    let source = a.migration()?;
    let dest = b.migration()?;
    let mut trial = a.run(1, 7)?;
    let start = source.export(&trial.checkpoint()?)?;
    trial.execute()?;
    let one = source.export(&trial.checkpoint()?)?;
    trial.execute()?;
    let two = source.export(&trial.checkpoint()?)?;
    let before = b.run(10, 7)?;
    let from = (Cpu, "host");
    assert!(matches!(
        dest.qualify_from(from, &start, &[(1, &one), (1, &two)]),
        Err(Error::MigrationMismatch { completed_steps: 2 })
    ));
    assert_eq!(before.observe(&b.x)?, [10]);
    assert_eq!(before.completed_steps(), 0);
    assert!(dest.qualify_from(from, &start, &[]).is_err());
    assert!(dest.qualify_from(from, &start, &[(0, &start)]).is_err());
    assert!(dest.qualify_from(from, &start, &[(1, &two)]).is_err());
    assert!(
        dest.qualify_from((Cpu, "unknown"), &start, &[(1, &one)])
            .is_err()
    );
    assert!(
        dest.qualify_from((Gpu, "host"), &start, &[(1, &one)])
            .is_err()
    );
    assert!(
        dest.qualify_from(from, &start, &[(1, &one[..one.len() - 1])])
            .is_err()
    );
    Ok(())
}

#[test]
fn matching_code_does_not_override_a_contract_mismatch() -> Result<()> {
    let a = Fixture::new(Cpu, false)?;
    let b = Fixture::new(Gpu, false)?;
    let contract = MigrationSampling::Indexed("fixture:word-v1/seed-17");
    let source = a.schema.bitwise_migration("u64-add-v1", contract)?;
    let mut trial = a.run(2, 3)?;
    let start = source.export(&trial.checkpoint()?)?;
    trial.execute()?;
    let end = source.export(&trial.checkpoint()?)?;
    let from = (Cpu, "host");
    let checks: [(u64, &[u8]); 1] = [(1, &end)];
    assert!(b.schema.bitwise_migration("", contract).is_err());
    assert!(
        b.schema
            .bitwise_migration("u64-add-v1", MigrationSampling::Indexed(""))
            .is_err()
    );
    for wrong in [
        b.migration()?,
        b.schema.bitwise_migration("u64-add-v2", contract)?,
        b.schema.bitwise_migration(
            "u64-add-v1",
            MigrationSampling::Indexed("fixture:word-v1/seed-18"),
        )?,
    ] {
        assert!(matches!(
            wrong.qualify_from(from, &start, &checks),
            Err(Error::IncompatibleCheckpoint)
        ));
    }
    Ok(())
}

mod support;
