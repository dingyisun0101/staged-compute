//! Dynamic output lengths fixed by declaration, static recursive operands.
use staged_compute::*;

#[test]
fn array_results_are_independent_and_accounted_for() -> Result<()> {
    let mut x = Field::<i32>::new([2])?;
    let y = Field::<u32>::new([2])?;
    let data = (x.reader(), (y.reader(), (x.reader(), ())));
    let value = Measurement::array(
        "difference",
        data,
        2,
        |(x, (y, (again, ()))), out: &mut [i64]| {
            for i in 0..out.len() {
                out[i] = i64::from(x[i]) + i64::from(again[i]) - i64::from(y[i]);
            }
            Ok(())
        },
    )?
    .with_operations(vec!["widen", "add", "subtract"]);
    let initial = value.at_initialization();
    let step = Transition::ordered(&mut x, |mut x| {
        x.update_chain(vec!["add", "multiply"], (), |a, (), out| {
            for (result, v) in out.iter_mut().zip(a) {
                *result = (*v + 1) * 2;
            }
            Ok(())
        })
    })?;
    let program = Program::declare()
        .transition(step)
        .retain(&value)
        .retain(&initial);
    let ctx = ExecutionContext::declare();
    assert!(matches!(
        program.prepare(&ctx.clone().memory_limit(39)),
        Err(Error::MemoryLimit { required: 40, .. })
    ));
    let plan = program.prepare(&ctx.memory_limit(40))?;
    assert_eq!(plan.input_count(), 2);
    assert_eq!(plan.retained_reads(&value), Some([0, 1, 0].as_slice()));
    assert_eq!(
        plan.retained_operations(&value),
        Some(["widen", "add", "subtract"].as_slice())
    );
    assert_eq!(plan.instructions()[0].operations(), ["add", "multiply"]);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [2, 3])?;
    inputs.bind(&y, [1, 2])?;
    let mut run = plan.instantiate(inputs)?;
    let mut copy = run.observe(&initial)?;
    copy.fill(99);
    run.execute()?;
    assert_eq!(run.observe(&initial)?, [3, 4]);
    assert_eq!(run.observe(&value)?, [11, 14]);
    let saved = run.checkpoint()?;
    run.execute()?;
    run.restore(&saved)?;
    assert_eq!(run.observe(&initial)?, [3, 4]);
    assert_eq!(run.observe(&value)?, [11, 14]);
    Ok(())
}

#[test]
fn reject_overflowing_results_before_evaluation() {
    assert!(matches!(
        Measurement::<Vec<u64>>::array("large", (), usize::MAX, |(), _| unreachable!()),
        Err(Error::SizeOverflow)
    ));
}
