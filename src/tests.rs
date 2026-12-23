//! Inspect allocation identity internally without exposing mutable buffers to users.

use crate::{
    ExecutionContext, Field, Inputs, Measurement, Program, Result, Transition, read::slice,
};

#[test]
fn move_transfers_the_binding_and_steps_recycle_storage() -> Result<()> {
    let mut field = Field::<i32>::new([3])?;
    let original = vec![1, 2, 3];
    let address = original.as_ptr();
    let mut inputs = Inputs::new();
    inputs.bind(&field, original)?;
    let update = Transition::ordered(&mut field, |mut state| {
        state.update("copy", |x, out| {
            out.copy_from_slice(x);
            Ok(())
        })
    })?;
    let plan = Program::declare()
        .transition(update)
        .prepare(&ExecutionContext::declare())?;
    let borrowed = plan.instantiate(&inputs)?;
    let mut owned = plan.instantiate(inputs)?;
    assert_ne!(address, slice::<i32>(&borrowed.buffers[0]).as_ptr());
    assert_eq!(address, slice::<i32>(&owned.buffers[0]).as_ptr());
    let other = slice::<i32>(&owned.buffers[1]).as_ptr();
    let checkpoint = owned.checkpoint()?;
    owned.execute()?;
    assert_eq!(other, slice::<i32>(&owned.buffers[0]).as_ptr());
    owned.restore(&checkpoint)?;
    assert_eq!(other, slice::<i32>(&owned.buffers[0]).as_ptr());
    owned.execute_steps(99)?;
    assert_eq!(address, slice::<i32>(&owned.buffers[0]).as_ptr());
    assert_eq!(other, slice::<i32>(&owned.buffers[1]).as_ptr());
    Ok(())
}

#[test]
fn retention_only_registers_its_inputs_and_cannot_create_writes() -> Result<()> {
    let x = Field::<i64>::new([1])?;
    let initial = Measurement::new("snapshot", &x, |v| Ok(v[0])).at_initialization();
    let plan = Program::declare()
        .retain(&initial)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.state_count(), 0);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [42])?;
    let run = plan.instantiate(inputs)?;
    assert_eq!(run.observe(&initial)?, 42);
    Ok(())
}
