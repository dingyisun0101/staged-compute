//! Resident bindings over an ordered schedule with independent element types.
use staged_compute::*;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

const START: u64 = (1 << 55) + 3;
struct Block {
    x: Vec<f64>,
    delta: f64,
    tick: u64,
    seed: u64,
    batches: Arc<AtomicUsize>,
}
impl DeviceBlock for Block {
    fn advance(&mut self, n: u64) -> Result<()> {
        self.batches.fetch_add(1, Relaxed);
        for _ in 0..n {
            self.tick += 1;
            for v in &mut self.x {
                *v += self.delta;
                if self.tick == self.seed {
                    *v *= 2.;
                }
            }
        }
        Ok(())
    }
}
fn context() -> ExecutionContext {
    ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 20,
        gpu_ps: 5,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 0,
    })
}
fn increment(tick: &mut Field<u64>, selection: Selection) -> Result<Transition> {
    support::manifest().ordered(tick, |mut t| {
        t.select_device(selection).update("tick", |x, y| {
            y[0] = x[0] + 1;
            Ok(())
        })
    })
}

#[test]
fn resolve_once_and_rebuild_from_authoritative_fields() -> Result<()> {
    let mut x = support::manifest().field(support::record::<f64>(), [1, 2])?;
    let mut tick = support::manifest().field(support::record::<u64>(), [])?;
    let seed = support::manifest().field(support::record::<u64>(), [])?;
    let delta = support::manifest().field(support::record::<f64>(), [])?;
    let count = ReductionKey::default();
    let total = ReductionKey::default();
    let clock = support::manifest()
        .measure("clock", &tick, |t| Ok(t[0]))
        .with_device_reduction(&count);
    let sum = support::manifest()
        .measure("sum", (&x, &delta), |(x, d)| {
            Ok(x.iter().sum::<f64>() + d[0])
        })
        .with_device_reduction(&total);
    let initial = sum.at_initialization();
    let a = increment(&mut tick, Automatic)?;
    let b = support::manifest().ordered(&mut x, |mut x| {
        x.update_with("offset", &delta, |x, d, y| {
            for (x, y) in x.iter().zip(y) {
                *y = *x + d[0];
            }
            Ok(())
        })?;
        x.update_with("pulse", (&tick, &seed), |x, (t, s), y| {
            for (x, y) in x.iter().zip(y) {
                *y = if t == s { 2. * x } else { *x };
            }
            Ok(())
        })
    })?;
    let mut fields = support::manifest().device::<Block>("mixed", 2, 40);
    let d = fields.input(&delta, [])?;
    let s = fields.input(&seed, [])?;
    let q = fields.state(&x, [1, 2], |b| Ok(b.x.clone()))?;
    let t = fields.state(&tick, [], |b| Ok(vec![b.tick]))?;
    fields.reduction(&total, (&x, &delta), |b| {
        Ok(b.x.iter().sum::<f64>() + b.delta)
    })?;
    fields.reduction(&count, &tick, |b| Ok(b.tick))?;
    let builds = Arc::new(AtomicUsize::new(0));
    let batches = Arc::new(AtomicUsize::new(0));
    let (compiled, calls) = (builds.clone(), batches.clone());
    let program = support::manifest()
        .program()
        .transition(a)
        .transition(b)
        .with_device_block(
            fields,
            move || {
                compiled.fetch_add(1, Relaxed);
                Ok(())
            },
            move |_, data| {
                Ok(Block {
                    x: data.get(&q)?.to_vec(),
                    delta: data.get(&d)?[0],
                    seed: data.get(&s)?[0],
                    tick: data.get(&t)?[0],
                    batches: calls.clone(),
                })
            },
        )?
        .retain(&clock)
        .retain(&initial)
        .retain(&sum);
    let host = program.prepare(&context().select_device(Required(Cpu)))?;
    assert_eq!(builds.load(Relaxed), 0);
    let plan = program.prepare(&context().memory_limit(88))?;
    assert_eq!(plan.storage_bytes(), 88);
    assert_eq!(plan.projected_costs(), Some([40, 10]));
    assert_eq!(plan.instructions().len(), 3);
    assert!(plan.instructions().iter().all(|op| op.device() == Gpu));
    let mut data = Inputs::new();
    data.bind_shaped(&tick, [], [START])?;
    data.bind_shaped(&seed, [], [START + 2])?;
    data.bind_shaped(&x, [1, 2], [1., 2.])?;
    data.bind_shaped(&delta, [], [0.5])?;
    let mut cpu = host.instantiate(&data)?;
    let mut run = plan.instantiate(data)?;
    run.execute()?;
    let saved = run.checkpoint()?;
    run.execute_steps(5)?;
    let expected = run.observe(&x)?;
    run.restore(&saved)?;
    run.execute_steps(5)?;
    cpu.execute_steps(6)?;
    assert_eq!(run.observe(&x)?, expected);
    assert_eq!(expected, cpu.observe(&x)?);
    assert_eq!(run.observe(&tick)?, [START + 6]);
    assert_eq!(run.observe(&seed)?, [START + 2]);
    assert_eq!(run.observe(&clock)?, START + 6);
    assert_eq!(run.observe(&initial)?, 3.5);
    assert_eq!(run.observe(&sum)?, cpu.observe(&sum)?);
    assert_eq!(builds.load(Relaxed), 1);
    assert_eq!(batches.load(Relaxed), 3);
    let extended = program.transition(increment(&mut tick, Automatic)?);
    assert_eq!(extended.prepare(&context())?.provider(), "host");
    Ok(())
}

/// A valid live result can itself be None. A failed observation must not
/// publish a stale value or change the initial snapshot on resumption.
#[test]
fn resident_results_distinguish_absence_and_failure() -> Result<()> {
    struct Clock(u64);
    impl DeviceBlock for Clock {
        fn advance(&mut self, count: u64) -> Result<()> {
            self.0 += count;
            Ok(())
        }
    }
    fn sample(tick: u64) -> Result<Option<u64>> {
        match tick {
            0 => Ok(None),
            2 => Err(Error::Kernel("observation failed")),
            _ => Ok(Some(tick)),
        }
    }
    let mut tick = support::manifest().field(support::record::<u64>(), [])?;
    let key = ReductionKey::default();
    let live = support::manifest()
        .measure("sample", &tick, |t| sample(t[0]))
        .with_device_reduction(&key);
    let start = live.at_initialization();
    let mut fields = support::manifest().device::<Clock>("clock", 1, 8);
    let t = fields.state(&tick, [], |b| Ok(vec![b.0]))?;
    fields.reduction(&key, &tick, |b| sample(b.0))?;
    let step = increment(&mut tick, Required(Gpu))?.with_device_block(
        fields,
        || Ok(()),
        move |_, data| Ok(Clock(data.get(&t)?[0])),
    )?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .retain(&start)
        .retain(&live)
        .prepare(&context())?;
    let mut input = Inputs::new();
    input.bind_shaped(&tick, [], [0])?;
    let mut run = plan.instantiate(input)?;
    assert_eq!(run.observe(&live)?, None);
    run.execute()?;
    assert_eq!(run.observe(&live)?, Some(1));
    run.execute()?;
    let mut resumed = run.checkpoint()?.into_run()?;
    assert_eq!(
        resumed.observe(&live),
        Err(Error::Kernel("observation failed"))
    );
    assert_eq!(resumed.observe(&start)?, None);
    resumed.execute()?;
    assert_eq!(resumed.observe(&live)?, Some(3));
    Ok(())
}

struct Empty;
impl DeviceBlock for Empty {
    fn advance(&mut self, _: u64) -> Result<()> {
        Ok(())
    }
}
fn bindings() -> DeviceBindings<Empty> {
    support::manifest().device("test", 1, 8)
}
#[test]
fn reject_incomplete_duplicate_and_wrong_role_bindings() -> Result<()> {
    let mut tick = support::manifest().field(support::record::<u64>(), [])?;
    let extra = support::manifest().field(support::record::<u64>(), [])?;
    let mut wrong = bindings();
    assert!(matches!(wrong.input(&tick, [1]), Err(Error::ShapeMismatch)));
    wrong.input(&tick, [])?;
    assert!(matches!(
        wrong.state(&tick, [], |_| Ok(vec![1])),
        Err(Error::DuplicateBinding)
    ));
    let mut surplus = bindings();
    surplus.state(&tick, [], |_| Ok(vec![0]))?;
    surplus.input(&extra, [])?;
    for fields in [bindings(), wrong, surplus] {
        assert!(matches!(
            increment(&mut tick, Automatic)?.with_device_block(fields, || Ok(()), |_, _| Ok(Empty)),
            Err(Error::IncompatibleProvider)
        ));
    }
    Ok(())
}
#[test]
fn reject_foreign_handles_and_short_readbacks() -> Result<()> {
    let mut tick = support::manifest().field(support::record::<u64>(), [])?;
    let foreign = bindings().input(&tick, [])?;
    let mut data = Inputs::new();
    data.bind_shaped(&tick, [], [1])?;
    for misuse in [true, false] {
        let mut fields = bindings();
        let t = fields.state(&tick, [], |_| Ok(Vec::new()))?;
        let id = if misuse { foreign.clone() } else { t };
        let step = increment(&mut tick, Required(Gpu))?.with_device_block(
            fields,
            || Ok(()),
            move |_, data| {
                data.get(&id)?;
                Ok(Empty)
            },
        )?;
        let run = support::manifest()
            .program()
            .transition(step)
            .prepare(&context())?
            .instantiate(&data);
        if misuse {
            assert!(matches!(run, Err(Error::IncompatibleProvider)));
        } else {
            let run = run?;
            assert_eq!(run.observe(&tick), Err(Error::LengthMismatch));
            assert!(matches!(run.checkpoint(), Err(Error::LengthMismatch)));
        }
    }
    Ok(())
}
#[test]
fn every_policy_and_reduction_dependency_must_match() -> Result<()> {
    let mut a = support::manifest().field(support::record::<u64>(), [])?;
    let mut b = support::manifest().field(support::record::<u64>(), [])?;
    let key = ReductionKey::default();
    let m = support::manifest()
        .measure("diff", (&a, &b), |(x, y)| Ok(x[0] - y[0]))
        .with_device_reduction(&key);
    for policy in [Required(Cpu), Automatic] {
        let mut fields = bindings();
        fields.state(&a, [], |_| Ok(vec![0]))?;
        fields.state(&b, [], |_| Ok(vec![0]))?;
        fields.reduction(&key, (&b, &a), |_| Ok(0))?;
        assert_eq!(
            fields.reduction(&key, (&a, &b), |_| Ok(0)),
            Err(Error::DuplicateBinding)
        );
        let p = support::manifest()
            .program()
            .transition(increment(&mut a, Required(Gpu))?)
            .transition(increment(&mut b, policy)?)
            .with_device_block(
                fields,
                || -> Result<()> { panic!("ineligible") },
                |_, _| Ok(Empty),
            )?;
        if policy == Automatic {
            assert!(matches!(
                p.retain(&m).prepare(&context()),
                Err(Error::DeviceUnavailable { .. })
            ));
        } else {
            assert!(matches!(
                p.prepare(&context()),
                Err(Error::ConflictingRequirements { .. })
            ));
        }
    }
    Ok(())
}

struct Count(Reader<u64>);
struct Twice(u64);
impl DeviceBlock for Twice {
    fn advance(&mut self, n: u64) -> Result<()> {
        self.0 += n * 2;
        Ok(())
    }
}
impl DeviceStage for Count {
    fn compose(stages: &[&Self], schedule: &mut DeviceSchedule<'_>) -> Result<()> {
        let [a, b] = stages else { return Ok(()) };
        if !a.0.same_field(&b.0) {
            return Ok(());
        }
        let mut bindings = support::manifest().device::<Twice>("double", 1, 8);
        let key = bindings.state(a.0.field(), [], |g| Ok(vec![g.0]))?;
        schedule.offer(
            bindings,
            || Ok(()),
            move |_, data| Ok(Twice(data.get(&key)?[0])),
        )
    }
}

#[test]
fn compose_only_the_complete_supported_sequence() -> Result<()> {
    let mut t = support::manifest().field(support::record::<u64>(), [])?;
    let mut other = support::manifest().field(support::record::<u64>(), [])?;
    let stage = |field: &mut Field<u64>| {
        increment(field, Automatic)?.with_device_stage(Count(field.reader()))
    };
    let one = support::manifest().program().transition(stage(&mut t)?);
    assert_eq!(one.prepare(&context())?.provider(), "host");
    let both = one.transition(stage(&mut t)?);
    let plan = both.prepare(&context())?;
    assert_eq!(plan.provider(), "double");
    let mut data = Inputs::new();
    data.bind_shaped(&t, [], [START])?;
    let mut run = plan.instantiate(data)?;
    run.execute_steps(3)?;
    assert_eq!(run.observe(&t)?, [START + 6]);
    let required = context().select_device(Required(Gpu));
    let different = support::manifest()
        .program()
        .transition(stage(&mut t)?)
        .transition(stage(&mut other)?);
    assert!(matches!(
        different.prepare(&required),
        Err(Error::DeviceUnavailable { .. })
    ));
    let extra = both.transition(increment(&mut t, Automatic)?);
    assert!(matches!(
        extra.prepare(&required),
        Err(Error::DeviceUnavailable { .. })
    ));
    Ok(())
}

mod support;
