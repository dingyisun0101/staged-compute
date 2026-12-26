//! Setup decisions for a shared key across independent production workloads.
use staged_compute::*;
use std::time::Duration;

fn copy(len: usize) -> Result<Program> {
    let mut x = support::manifest().field(support::record::<u32>(), [len])?;
    let transition = support::manifest().ordered(&mut x, |mut x| {
        x.update("copy", |a, b| {
            b.copy_from_slice(a);
            Ok(())
        })
    })?;
    let fixture = Fixture::new(format!("copy-{len}"))
        .input(&x, move || Ok(vec![0; len]))
        .observe_field(&x);
    Ok(support::manifest()
        .program()
        .transition(transition)
        .with_fixture(fixture))
}

#[test]
fn weighted_total_uses_real_case_plans_and_stable_ties() -> Result<()> {
    let ctx = ExecutionContext::declare();
    let (a, b) = (copy(1)?, copy(2)?);
    let small = SweepCase::new([(1, Ok(&a)), (2, Ok(&a))], &ctx, 1);
    let large = SweepCase::new([(1, Ok(&b)), (2, Ok(&b))], &ctx, 100);
    let estimate = |_, key, plan: &Plan| match (key, plan.storage_bytes()) {
        (1, 8) => 1,
        (2, 8) => 10,
        (1, 16) => 2,
        (2, 16) => 1,
        _ => panic!(),
    };
    // Unweighted scores 3 and 11 would choose the wrong key.
    for cases in [
        [small.clone(), large.clone()],
        [large.clone(), small.clone()],
    ] {
        let expected = cases.each_ref().map(|c| if c.steps == 1 { 8 } else { 16 });
        let r = prepare_sweep(Automatic, cases, estimate)?;
        assert_eq!((r.choice, r.total_ps), (2, Some(110)));
        for (case, bytes) in r.cases.iter().zip(expected) {
            assert_eq!(case.choice, 2);
            assert_eq!(case.plan.storage_bytes(), bytes);
            assert!(case.calibration.is_none());
        }
    }
    let forced = prepare_sweep(Preferred(1), [small.clone(), large.clone()], estimate)?;
    assert_eq!((forced.choice, forced.total_ps), (1, Some(201)));
    let tied = prepare_sweep(Automatic, [small, large], |_, _, _| 1)?;
    assert_eq!((tied.choice, tied.total_ps), (1, Some(101)));
    Ok(())
}

#[test]
fn constraints_apply_before_any_projection_or_trial() -> Result<()> {
    let (large, small) = (copy(2)?, copy(1)?);
    let roomy = ExecutionContext::declare();
    let tight = roomy.clone().memory_limit(8);
    let choices = || [(1, Ok(&large)), (2, Ok(&small))];
    let cases = || {
        [
            SweepCase::new(choices(), &roomy, 1),
            SweepCase::new(choices(), &tight, 1),
        ]
    };
    let selected = prepare_sweep(Preferred(1), cases(), |_, key, _| {
        assert_eq!(key, 2);
        None
    })?;
    assert_eq!((selected.choice, selected.total_ps), (2, None));
    assert!(selected.cases.iter().all(|r| r.unmet_preference == Some(1)));
    assert!(matches!(
        selected.cases[1].assessments[0].recurring_ps,
        Err(Error::MemoryLimit { .. })
    ));
    assert!(
        matches!(prepare_sweep(Required(1),cases(),|_,_,_| -> u128 {panic!()}),
        Err(Error::SweepCase {index:1,cause}) if *cause == Error::MemoryLimit{required:16,limit:8})
    );
    let disjoint = [
        SweepCase::new(
            [(1, Ok(&large)), (2, Err(Error::Kernel("no second")))],
            &roomy,
            1,
        ),
        SweepCase::new(choices(), &tight, 1),
    ];
    assert!(
        matches!(prepare_sweep(Automatic,disjoint,|_,_,_| -> u128 {panic!()}),
        Err(Error::RejectedAlternatives(errors)) if matches!(errors.as_slice(),[
            Error::SweepCase{index:1,..},Error::SweepCase{index:0,..}
        ]))
    );
    Ok(())
}

#[test]
fn mixed_evidence_is_comparable_within_each_case() -> Result<()> {
    let host = ExecutionContext::declare();
    let measured = ExecutionContext::declare().with_calibration(Calibration::new(
        "host-v1",
        2,
        16,
        Duration::from_secs(3),
    )?);
    let (a, b) = (copy(4)?, copy(4)?);
    let cases = |ctx| {
        [
            SweepCase::new([(1, Ok(&a)), (2, Ok(&b))], &host, 7),
            SweepCase::new([(1, Ok(&a)), (2, Ok(&b))], ctx, 3),
        ]
    };
    let costs = |i, key, _: &Plan| {
        if i == 0 {
            Some(5)
        } else {
            (key == 2).then_some(0)
        }
    };
    assert!(matches!(prepare_sweep(Automatic,cases(&host),costs),
        Err(Error::SweepCase{index:1,cause}) if *cause == Error::MissingCostEvidence));
    for steps in [16, 0] {
        let result = prepare_sweep(Automatic, cases(&measured), costs)?;
        let first = &result.cases[0];
        assert!(first.calibration.is_none());
        assert!(
            first
                .assessments
                .iter()
                .all(|a| a.source == Some(CostSource::Projected))
        );
        let second = &result.cases[1];
        assert_eq!(second.calibration.as_ref().unwrap().executed_steps, steps);
        let totals = second.assessments.iter().map(|a| {
            assert!(matches!(
                a.source,
                Some(CostSource::Measured(_) | CostSource::Cached(_))
            ));
            (35 + 3 * a.recurring_ps.as_ref().unwrap().unwrap(), a.choice)
        });
        let (cost, key) = totals.min().unwrap();
        assert_eq!((result.choice, result.total_ps), (key, Some(cost)));
    }
    Ok(())
}

#[test]
fn invalid_cases_and_unrepresentable_totals_fail_explicitly() -> Result<()> {
    let p = copy(1)?;
    let ctx = ExecutionContext::declare();
    let case = |steps| SweepCase::new([(1, Ok(&p)), (2, Ok(&p))], &ctx, steps);
    let empty = std::iter::once(case(1)).take(0);
    assert!(matches!(
        prepare_sweep(Automatic, empty, |_, _, _| 1),
        Err(Error::EmptySweep)
    ));
    assert!(matches!(
        prepare_sweep(Automatic, [case(0)], |_, _, _| 1),
        Err(Error::ZeroSweepSteps)
    ));
    let mut reordered = case(1);
    reordered.workload.reverse();
    assert!(
        matches!(prepare_sweep(Automatic,[case(1),reordered],|_,_,_| 1),
        Err(Error::SweepCase{index:1,cause}) if *cause == Error::InconsistentAlternatives)
    );
    let max = |_, key, _: &Plan| if key == 1 { u128::MAX } else { 1 };
    assert!(matches!(
        prepare_sweep(Automatic, [case(2)], max),
        Err(Error::SizeOverflow)
    ));
    assert!(matches!(
        prepare_sweep(Automatic, [case(1), case(1)], max),
        Err(Error::SizeOverflow)
    ));
    Ok(())
}

mod support;
