//! Functional checks for setup-only calibration. No performance ranking is assumed.
use staged_compute::*;
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::Duration,
};

fn context(batch: u64, steps: u64) -> Result<ExecutionContext> {
    Ok(
        ExecutionContext::declare().with_calibration(Calibration::new(
            "test-host-v1",
            batch,
            steps,
            Duration::from_secs(5),
        )?),
    )
}

struct Sample {
    field: Field<u32>,
    program: Program,
    generated: Arc<AtomicUsize>,
    observations: Arc<Mutex<Vec<u32>>>,
}

fn sample(workload: &str) -> Result<Sample> {
    let mut field = support::manifest().field(support::record::<u32>(), [1])?;
    let step = support::manifest().ordered(&mut field, |mut x| {
        x.update("increment", |old, new| {
            new[0] = old[0] + 1;
            Ok(())
        })
    })?;
    let observations = Arc::new(Mutex::new(Vec::new()));
    let seen = observations.clone();
    let value = support::manifest().measure("sample", &field, move |x| {
        seen.lock().unwrap().push(x[0]);
        Ok(x[0])
    });
    let generated = Arc::new(AtomicUsize::new(0));
    let generated_count = generated.clone();
    let fixture = Fixture::new(workload)
        .input(&field, move || {
            generated_count.fetch_add(1, Relaxed);
            Ok([10])
        })
        .observe(&value)
        .observe_field(&field);
    let program = support::manifest()
        .program()
        .transition(step)
        .retain(&value)
        .with_fixture(fixture);
    Ok(Sample {
        field,
        program,
        generated,
        observations,
    })
}

#[test]
fn incomplete_estimates_measure_all_contenders_once_with_recurring_observations() -> Result<()> {
    let a = sample("increments-v1")?;
    let b = sample("increments-v1")?;
    let ctx = context(4, 32)?;
    let choices = [(1, &a.program), (2, &b.program)];
    let mut data = Inputs::new();
    data.bind(&a.field, [100])?;
    data.bind(&b.field, [200])?;
    let mut existing = a.program.prepare(&ctx)?.instantiate(&data)?;
    existing.execute()?;
    let saved = existing.checkpoint()?;

    let resolution =
        ctx.prepare_alternatives(Automatic, choices, |key, _| (key == 1).then_some(0))?;
    let report = resolution.calibration.as_ref().unwrap();
    assert_eq!(report.executed_steps, 32);
    assert_eq!(report.batch_steps, 4);
    assert_eq!(report.workload, "increments-v1");
    assert_eq!(report.environment, "test-host-v1");
    for entry in &resolution.assessments {
        let Some(CostSource::Measured(mut samples)) = entry.source else {
            panic!()
        };
        samples.sort_unstable();
        assert_eq!(
            entry.recurring_ps,
            Ok(Some(samples[1].as_nanos() * 1000 / 4))
        );
    }
    let fastest = resolution
        .assessments
        .iter()
        .min_by_key(|a| a.recurring_ps.as_ref().unwrap().unwrap())
        .unwrap()
        .choice;
    assert_eq!(resolution.choice, fastest);
    assert_eq!(existing.observe(&a.field)?, [101]);
    existing.execute()?;
    existing.restore(&saved)?;
    assert_eq!(existing.observe(&a.field)?, [101]);
    let mut run = resolution.plan.instantiate(&data)?;
    assert_eq!(run.completed_steps(), 0);
    run.execute_steps(23)?;
    let (field, expected) = if fastest == 1 {
        (&a.field, 123)
    } else {
        (&b.field, 223)
    };
    assert_eq!(run.observe(field)?, [expected]);

    let reused = ctx
        .clone()
        .prepare_alternatives(Automatic, choices, |_, _| None)?;
    assert_eq!(reused.calibration.unwrap().executed_steps, 0);
    assert_eq!(reused.choice, fastest);
    for (old, new) in resolution.assessments.iter().zip(reused.assessments) {
        assert!(matches!(new.source, Some(CostSource::Cached(_))));
        assert_eq!(old.recurring_ps, new.recurring_ps);
    }
    for s in [&a, &b] {
        assert_eq!(s.generated.load(Relaxed), 1);
        assert_eq!(*s.observations.lock().unwrap(), [14, 18, 22, 26]);
    }
    Ok(())
}

#[test]
fn required_preferred_singleton_and_projected_choices_need_no_trial() -> Result<()> {
    let a = sample("a")?;
    let b = sample("b")?;
    let ctx = context(8, 1)?;
    let choices = [(1, &a.program), (2, &b.program)];
    for policy in [Required(2), Preferred(2)] {
        let r = ctx.prepare_alternatives(policy, choices, |_, _| None)?;
        assert_eq!(r.choice, 2);
        assert!(r.calibration.is_none());
        assert!(
            r.assessments
                .iter()
                .all(|e| e.recurring_ps == Ok(None) && e.source.is_none())
        );
    }
    let projected =
        ctx.prepare_alternatives(Automatic, choices, |key, _| if key == 2 { 0 } else { 2 })?;
    assert_eq!(projected.choice, 2);
    assert!(projected.calibration.is_none());
    assert!(
        projected
            .assessments
            .iter()
            .all(|a| a.source == Some(CostSource::Projected))
    );
    let one = ctx.try_prepare_alternatives(
        Preferred(1),
        [(1, Err(Error::SizeOverflow)), (2, Ok(&b.program))],
        |_, _| None,
    )?;
    assert_eq!(one.choice, 2);
    assert_eq!(one.unmet_preference, Some(1));
    assert_eq!(one.assessments[0].recurring_ps, Err(Error::SizeOverflow));
    assert!(one.calibration.is_none());
    assert_eq!(a.generated.load(Relaxed) + b.generated.load(Relaxed), 0);
    Ok(())
}

#[test]
fn preflight_rejects_missing_incompatible_and_over_budget_fixtures() -> Result<()> {
    let a = sample("a")?;
    let b = sample("a")?;
    let different = sample("b")?;
    let bare = sample("a")?.program.with_fixture(Fixture::new("a"));
    let empty = support::manifest().program();
    let ctx = context(4, 31)?;
    let choices = [(1, &a.program), (2, &b.program)];
    assert!(matches!(
        ctx.prepare_alternatives(Automatic, choices, |_, _| None),
        Err(Error::CalibrationBudgetExceeded)
    ));
    assert!(matches!(
        context(u64::MAX, u64::MAX)?.prepare_alternatives(Automatic, choices, |_, _| None),
        Err(Error::CalibrationBudgetExceeded)
    ));
    assert!(matches!(
        ExecutionContext::declare().prepare_alternatives(Automatic, choices, |_, _| None),
        Err(Error::MissingCostEvidence)
    ));
    assert!(matches!(
        ctx.prepare_alternatives(
            Automatic,
            [(1, &a.program), (2, &different.program)],
            |_, _| None
        ),
        Err(Error::IncompatibleFixtures)
    ));
    let mut x = support::manifest().field(support::record::<u32>(), [1])?;
    let bare_program = empty.transition(
        support::manifest().ordered(&mut x, |mut x| x.update("sample", |_, _| Ok(())))?,
    );
    assert!(matches!(
        ctx.prepare_alternatives(Automatic, [(1, &a.program), (2, &bare_program)], |_, _| {
            None
        }),
        Err(Error::MissingCostEvidence)
    ));
    assert_eq!(a.generated.load(Relaxed) + b.generated.load(Relaxed), 0);
    assert!(matches!(
        context(1, 8)?.prepare_alternatives(Automatic, [(1, &bare), (2, &bare)], |_, _| None),
        Err(Error::MissingBinding { .. })
    ));
    for (label, n, limit, time) in [
        ("", 1, 8, 1),
        ("host", 0, 8, 1),
        ("host", 1, 0, 1),
        ("host", 1, 8, 0),
    ] {
        assert!(matches!(
            Calibration::new(label, n, limit, Duration::from_secs(time)),
            Err(Error::InvalidCalibration)
        ));
    }
    Ok(())
}

#[test]
fn cache_tracks_the_program_and_grant_and_never_publishes_failed_trials() -> Result<()> {
    let a = sample("a")?;
    let mut b = sample("a")?;
    let ctx = context(2, 16)?;
    let prepare = |ctx: &ExecutionContext, other: &Program| {
        ctx.prepare_alternatives(Automatic, [(1, &a.program), (2, other)], |_, _| None)
    };
    let failing = sample("a")?;
    let bad = Fixture::new("a").bind(|_| Err(Error::Kernel("fixture")));
    let broken = failing.program.with_fixture(
        bad.observe_field(&failing.field)
            .observe_field(&failing.field),
    );
    assert!(matches!(
        prepare(&ctx, &broken),
        Err(Error::Kernel("fixture"))
    ));
    assert_eq!(
        prepare(&ctx, &b.program)?
            .calibration
            .unwrap()
            .executed_steps,
        16
    );
    assert_eq!(a.generated.load(Relaxed), 2);
    let new_grant = ctx.clone().memory_limit(8);
    assert_eq!(
        prepare(&new_grant, &b.program)?
            .calibration
            .unwrap()
            .executed_steps,
        16
    );
    assert_eq!(
        prepare(&ctx, &b.program)?
            .calibration
            .unwrap()
            .executed_steps,
        0
    );
    b.program = b.program.select_device(Required(Cpu));
    assert_eq!(
        prepare(&ctx, &b.program)?
            .calibration
            .unwrap()
            .executed_steps,
        8
    );
    let replacement = sample("a")?;
    assert_eq!(
        prepare(&ctx, &replacement.program)?
            .calibration
            .unwrap()
            .executed_steps,
        8
    );
    Ok(())
}

#[test]
fn calibration_observations_and_deadlines_cannot_be_skipped() -> Result<()> {
    let a = sample("a")?;
    let b = sample("a")?;
    let without_observations = b
        .program
        .with_fixture(Fixture::new("a").input(&b.field, || Ok([1])));
    let ctx = context(1, 8)?;
    assert!(matches!(
        ctx.prepare_alternatives(
            Automatic,
            [(1, &a.program), (2, &without_observations)],
            |_, _| None
        ),
        Err(Error::IncompatibleFixtures)
    ));
    assert_eq!(a.generated.load(Relaxed), 0);

    let bad = sample("a")?;
    let failed = support::manifest().measure("failed", &bad.field, |_| -> Result<u32> {
        Err(Error::Kernel("readback"))
    });
    let fixture = Fixture::new("a")
        .input(&bad.field, || Ok([10]))
        .observe(&failed)
        .observe_field(&bad.field);
    let program = bad.program.with_fixture(fixture);
    assert!(matches!(
        ctx.prepare_alternatives(Automatic, [(1, &program), (2, &a.program)], |_, _| None),
        Err(Error::Kernel("readback"))
    ));
    let fixture = Fixture::new("a")
        .input(&bad.field, || {
            std::thread::sleep(Duration::from_millis(3));
            Ok([10])
        })
        .observe_field(&bad.field)
        .observe_field(&bad.field);
    let slow = program.with_fixture(fixture);
    let deadline = ctx.with_calibration(Calibration::new("host", 1, 8, Duration::from_millis(1))?);
    assert!(matches!(
        deadline.prepare_alternatives(Automatic, [(1, &slow), (2, &a.program)], |_, _| None),
        Err(Error::CalibrationBudgetExceeded)
    ));
    assert_eq!(a.generated.load(Relaxed), 0);
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn different_worker_grants_do_not_share_setup_measurements() -> Result<()> {
    let a = sample("work")?;
    let b = sample("work")?;
    let profile = CpuProfile::new(
        "work",
        2.try_into().unwrap(),
        [1, 2].map(|items| CpuCostPoint {
            items,
            serial_step_ps: 10,
            parallel_step_ps: 8,
        }),
    )?;
    let ctx = context(2, 16)?.grant_cpu_profile(profile.clone())?;
    let steps = |ctx: &ExecutionContext| -> Result<u64> {
        let r =
            ctx.prepare_alternatives(Automatic, [(1, &a.program), (2, &b.program)], |_, _| None)?;
        Ok(r.calibration.unwrap().executed_steps)
    };
    assert_eq!(steps(&ctx)?, 16);
    assert_eq!(steps(&ctx.clone())?, 0);
    let smaller = ctx
        .clone()
        .grant_cpu_profiles(1.try_into().unwrap(), [profile])?;
    assert_eq!(steps(&smaller)?, 16);
    assert_eq!(steps(&ctx)?, 0);
    Ok(())
}

mod support;
