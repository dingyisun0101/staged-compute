//! Only preparation selects between owner-supplied contracts.
use staged_compute::*;
use std::cell::Cell;

fn copy_program<T: Element>(x: &mut Field<T>) -> Result<Program> {
    let manifest = x.manifest();
    let step = manifest.ordered(x, |mut s| {
        s.update("copy", |a, b| {
            b.copy_from_slice(a);
            Ok(())
        })
    })?;
    Ok(manifest.program().transition(step))
}

#[test]
fn choice_precedes_binding_and_remains_fixed() -> Result<()> {
    let mut single = Precision::Single.prepare(|m| m.field(support::record::<f32>(), [5]))?;
    let mut double = support::manifest().field(support::record::<f64>(), [5])?;
    let a = copy_program(&mut single)?;
    let b = copy_program(&mut double)?;
    let variants = [(64, &b), (32, &a)];
    let ctx = ExecutionContext::declare();
    let calls = Cell::new(0);
    // Fixture costs deliberately favor single precision. They are not measurements.
    let estimate = |bits, _: &Plan| {
        calls.set(calls.get() + 1);
        if bits == 32 { 10 } else { 22 }
    };
    let auto = ctx.prepare_alternatives(Automatic, variants, estimate)?;
    assert_eq!(auto.choice, 32);
    assert_eq!(auto.plan.storage_bytes(), 40);
    assert_eq!(auto.assessments.len(), 2);
    let mut wrong = Inputs::new();
    wrong.bind(&double, [1.; 5])?;
    assert!(matches!(
        auto.plan.instantiate(&wrong),
        Err(Error::MissingBinding { .. })
    ));
    let mut inputs = Inputs::new();
    inputs.bind(&single, [2.; 5])?;
    let mut run = auto.plan.instantiate(&inputs)?;
    run.execute_steps(32)?;
    assert_eq!(run.observe(&single)?, [2.; 5]);
    assert_eq!(calls.get(), 2);
    let preference = ctx.prepare_alternatives(Preferred(64), variants, estimate)?;
    assert_eq!(preference.choice, 64);
    assert_eq!(preference.unmet_preference, None);
    assert_eq!(
        ctx.prepare_alternatives(Automatic, variants, |_, _| 5)?
            .choice,
        64
    );
    let limited = ctx.memory_limit(40);
    let resolved = limited.prepare_alternatives(Preferred(64), variants, estimate)?;
    assert_eq!(resolved.choice, 32);
    assert_eq!(resolved.unmet_preference, Some(64));
    assert_eq!(
        resolved.assessments[0].recurring_ps,
        Err(Error::MemoryLimit {
            required: 80,
            limit: 40
        })
    );
    assert!(matches!(
        limited.prepare_alternatives(Required(64), variants, estimate),
        Err(Error::MemoryLimit {
            required: 80,
            limit: 40
        })
    ));
    assert!(matches!(
        limited.prepare_alternatives(Required(16), variants, estimate),
        Err(Error::NoAlternative)
    ));
    assert!(matches!(
        limited.prepare_alternatives(Automatic, [(1, &a), (1, &b)], estimate),
        Err(Error::DuplicateAlternative)
    ));
    assert!(
        matches!(limited.memory_limit(1).prepare_alternatives(Automatic,variants,estimate),Err(Error::RejectedAlternatives(reasons)) if reasons.len()==2)
    );
    Ok(())
}

#[test]
fn infeasible_device_cannot_win_on_cost() -> Result<()> {
    let mut x = support::manifest().field(support::record::<u32>(), [3])?;
    let a = copy_program(&mut x)?.select_device(Required(Gpu));
    let b = copy_program(&mut x)?;
    let ctx = ExecutionContext::declare();
    let choice = ctx.prepare_alternatives(
        Preferred("device"),
        [("device", &a), ("host", &b)],
        |k, _| {
            assert_eq!(k, "host");
            123
        },
    )?;
    assert_eq!(choice.choice, "host");
    assert_eq!(choice.unmet_preference, Some("device"));
    assert!(matches!(
        choice.assessments[0].recurring_ps,
        Err(Error::DeviceUnavailable { device: Gpu, .. })
    ));
    Ok(())
}

#[test]
fn declaration_failures_are_reported_without_costing_or_relaxing_requirements() -> Result<()> {
    let mut x = support::manifest().field(support::record::<f64>(), [1])?;
    let program = copy_program(&mut x)?;
    let rejected = Error::Kernel("unsupported literal");
    let choices = || [(32, Err(rejected.clone())), (64, Ok(&program))];
    let ctx = ExecutionContext::declare();
    let winner = ctx.try_prepare_alternatives(Preferred(32), choices(), |key, _| {
        assert_eq!(key, 64);
        10
    })?;
    assert_eq!(winner.choice, 64);
    assert_eq!(winner.unmet_preference, Some(32));
    assert_eq!(winner.assessments[0].recurring_ps, Err(rejected.clone()));
    assert!(matches!(
        ctx.try_prepare_alternatives(Required(32), choices(), |_, _| -> u128 { unreachable!() }),
        Err(e) if e == rejected
    ));
    let limited = ctx.memory_limit(1);
    assert!(matches!(
        limited.try_prepare_alternatives(Automatic, choices(), |_, _| -> u128 { unreachable!() }),
        Err(Error::RejectedAlternatives(reasons)) if reasons ==
            [rejected, Error::MemoryLimit { required: 16, limit: 1 }]
    ));
    Ok(())
}

mod support;
