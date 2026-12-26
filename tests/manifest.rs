//! Deferral covers every operation in the model, including cross-field reads.
use staged_compute::*;
#[allow(clippy::unnecessary_cast)]
fn simulate(precision: Precision) -> Result<(usize, f64)> {
    let ctx = ExecutionContext::declare().with_precision(precision);
    specialize!(ctx.manifest(), |fields, Real| {
        let mut x = fields.real([1])?;
        let mut inputs = Inputs::new();
        inputs.bind(&x, [16777216. as Real])?;
        let step = fields.ordered(&mut x, |mut dst| {
            dst.update("add", |x, y| {
                y[0] = x[0] + 1.;
                Ok(())
            })
        })?;
        let plan = fields.program().transition(step).prepare(&ctx)?;
        let mut run = plan.instantiate(inputs)?;
        run.execute()?;
        Ok((plan.storage_bytes(), run.observe(&x)?[0] as f64))
    })
}
#[test]
fn width_changes_storage_and_arithmetic() -> Result<()> {
    let (s, x) = simulate(Precision::Single)?;
    let (d, y) = simulate(Precision::Double)?;
    assert_eq!(d, 2 * s);
    assert_eq!((x, y), (16777216., 16777217.));
    Ok(())
}
#[test]
fn mixed_inputs_and_wrong_grant_are_errors() -> Result<()> {
    let one = Precision::Single.prepare(|m| m);
    let two = Precision::Double.prepare(|m| m);
    let mut x = one.field(Counter, [])?;
    let y = two.field(Counter, [])?;
    assert!(
        one.ordered(&mut x, |mut dst| dst
            .update_with("copy", &y, |_, _, _| Ok(())))
            .is_err()
    );
    let step = one.ordered(&mut x, |mut dst| dst.update("copy", |_, _| Ok(())))?;
    assert!(
        one.program()
            .transition(step)
            .prepare(&ExecutionContext::declare().with_precision(Precision::Double))
            .is_err()
    );
    let pair = Precision::prepare_groups([Precision::Single, Precision::Double], |m| m)?;
    assert!(pair[0].compatible(pair[1]));
    assert!(!pair[0].compatible(one));
    Ok(())
}
