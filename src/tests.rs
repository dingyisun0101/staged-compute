//! Inspect allocation identity internally without exposing mutable buffers to users.

use crate::{ExecutionContext, Inputs, Result, read::slice};

#[test]
fn move_transfers_the_binding_and_steps_recycle_storage() -> Result<()> {
    let mut field = crate::Precision::Double.prepare(|m| m).field(Signed, [3])?;
    let original = vec![1, 2, 3];
    let address = original.as_ptr();
    let mut inputs = Inputs::new();
    inputs.bind(&field, original)?;
    let update = crate::Precision::Double
        .prepare(|m| m)
        .ordered(&mut field, |mut state| {
            state.update("copy", |x, out| {
                out.copy_from_slice(x);
                Ok(())
            })
        })?;
    let plan = crate::Precision::Double
        .prepare(|m| m)
        .program()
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
    let x = crate::Precision::Double.prepare(|m| m).field(Wide, [1])?;
    let initial = crate::Precision::Double
        .prepare(|m| m)
        .measure("snapshot", &x, |v| Ok(v[0]))
        .at_initialization();
    let plan = crate::Precision::Double
        .prepare(|m| m)
        .program()
        .retain(&initial)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.state_count(), 0);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [42])?;
    let run = plan.instantiate(inputs)?;
    assert_eq!(run.observe(&initial)?, 42);
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn ceiling_provisions_only_the_largest_eligible_pool_and_shares_it() -> Result<()> {
    use crate::{CpuCostPoint, CpuProfile};
    use std::sync::Arc;
    let profile = |workers: usize, cost: [u64; 2]| {
        CpuProfile::new(
            "work",
            workers.try_into().unwrap(),
            [4, 16]
                .into_iter()
                .zip(cost)
                .map(|(items, parallel_step_ps)| CpuCostPoint {
                    items,
                    serial_step_ps: 100,
                    parallel_step_ps,
                }),
        )
    };
    let ctx = ExecutionContext::declare().grant_cpu_profiles(
        5.try_into().unwrap(),
        [
            profile(2, [20, 80])?,
            profile(4, [80, 20])?,
            profile(8, [1, 1])?,
        ],
    )?;
    let pool = ctx.pool.as_ref().unwrap();
    assert_eq!(pool.current_num_threads(), 4);
    for (items, workers) in [(4, 2), (16, 4)] {
        let mut field = crate::Precision::Double
            .prepare(|m| m)
            .field(Signed, [items])?;
        let step = crate::Precision::Double
            .prepare(|m| m)
            .ordered(&mut field, |mut x| {
                x.update("copy", |a, b| {
                    b.copy_from_slice(a);
                    Ok(())
                })
            })?
            .with_cpu_workload("work", items)?;
        let plan = crate::Precision::Double
            .prepare(|m| m)
            .program()
            .transition(step)
            .prepare(&ctx.clone())?;
        assert_eq!(plan.cpu_workers(), Some(workers));
        assert!(Arc::ptr_eq(pool, plan.inner.pool.as_ref().unwrap()));
    }
    let caller = ctx.grant_cpu_profiles(1.try_into().unwrap(), [profile(2, [1, 1])?])?;
    assert!(caller.pool.is_none());
    Ok(())
}

struct Signed;
struct Wide;
impl StorageDomain for Signed {
    type Value = i32;
    fn precision(&self) -> Option<Precision> {
        None
    }
}
impl StorageDomain for Wide {
    type Value = i64;
    fn precision(&self) -> Option<Precision> {
        None
    }
}
use crate::{Precision, StorageDomain};
