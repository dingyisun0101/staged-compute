//! Independent checks using only the staged-compute public interface.

use super::{exercise, increment};
use staged_compute::{
    Automatic, Cpu, Error, ExecutionContext, Gpu, Inputs, Plan, Preferred, Reason, Required,
    Result, Scope,
};

#[test]
fn exact_shape_and_binding_identity() -> Result<()> {
    let matrix = support::manifest().field(support::record::<i32>(), [2, 3])?;
    let mut inputs = Inputs::new();
    assert_eq!(
        inputs.bind_shaped(&matrix, [3, 2], [0; 6]),
        Err(Error::ShapeMismatch)
    );
    assert_eq!(
        inputs.bind_shaped(&matrix, [2, 3], [0; 5]),
        Err(Error::LengthMismatch)
    );
    inputs.bind_shaped(&matrix, [2, 3], [0; 6])?;
    assert_eq!(
        inputs.bind_shaped(&matrix, [2, 3], [9; 6]),
        Err(Error::DuplicateBinding)
    );
    assert!(matches!(
        support::manifest().field(support::record::<u64>(), [usize::MAX, 2]),
        Err(Error::SizeOverflow)
    ));
    Ok(())
}

#[test]
fn standalone_consumer() -> Result<()> {
    exercise(Automatic)?;
    exercise(Preferred(Gpu))
}

#[test]
fn inputs_follow_identities_across_slot_orders() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let mut y = support::manifest().field(support::record::<i32>(), [1])?;
    let z = support::manifest().field(support::record::<i32>(), [1])?;
    let mut inputs = Inputs::new();
    inputs.bind(&y, [100])?;
    inputs.bind(&x, [5])?;
    let left = support::manifest().ordered((&mut x, &mut y), |(mut a, mut b)| {
        a.update("x", increment)?;
        b.update("y", increment)
    })?;
    let right = support::manifest().ordered((&mut y, &mut x), |(mut b, mut a)| {
        b.update("y", increment)?;
        a.update("x", increment)
    })?;
    let ctx = ExecutionContext::declare();
    let first = support::manifest()
        .program()
        .transition(left)
        .prepare(&ctx)?;
    let second = support::manifest()
        .program()
        .transition(right)
        .prepare(&ctx)?;
    assert_ne!(first.slot(&x), second.slot(&x));
    assert_eq!(first.slot(&z), None);
    let mut a = first.instantiate(&inputs)?;
    let mut b = second.instantiate(inputs)?;
    assert_eq!(a.observe(&z), Err(Error::UnknownField));
    assert!(matches!(
        first.instantiate(Inputs::new()),
        Err(Error::MissingBinding { slot: 0 })
    ));
    a.execute_steps(2)?;
    b.execute()?;
    assert_eq!(a.observe(&x)?, [7]);
    assert_eq!(b.observe(&x)?, [6]);
    assert_eq!(a.observe(&y)?, [102]);
    assert_eq!(b.observe(&y)?, [101]);
    Ok(())
}

#[test]
fn ordered_and_simultaneous_read_different_versions() -> Result<()> {
    for ordered in [true, false] {
        let mut x = support::manifest().field(support::record::<i32>(), [1])?;
        let mut y = support::manifest().field(support::record::<i32>(), [1])?;
        let mut input = Inputs::new();
        input.bind(&x, [2])?;
        input.bind(&y, [5])?;
        let build = |(mut a, mut b): (
            staged_compute::State<'_, i32>,
            staged_compute::State<'_, i32>,
        )| {
            a.update("increment", increment)?;
            b.update_with("multiply", a.read(), |y, x, out| {
                out[0] = x[0] * y[0];
                Ok(())
            })
        };
        let group = if ordered {
            support::manifest().ordered((&mut x, &mut y), build)?
        } else {
            support::manifest().simultaneous((&mut x, &mut y), build)?
        };
        let plan = support::manifest()
            .program()
            .transition(group)
            .prepare(&ExecutionContext::declare())?;
        assert_eq!(plan.state_count(), 2);
        assert_eq!(
            plan.instructions()[1].reads(),
            if ordered { &[1, 2] } else { &[1, 0] }
        );
        let mut run = plan.instantiate(input)?;
        run.execute()?;
        assert_eq!(run.observe(&x)?, [3]);
        assert_eq!(run.observe(&y)?, [if ordered { 15 } else { 10 }]);
    }
    Ok(())
}

#[test]
fn group_boundaries_and_multiple_versions_publish_only_final_values() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let mut y = support::manifest().field(support::record::<i32>(), [1])?;
    let mut input = Inputs::new();
    input.bind(&x, [2])?;
    input.bind(&y, [7])?;
    let swap = support::manifest().simultaneous((&mut x, &mut y), |(mut a, mut b)| {
        a.update_with("copy y", b.read(), |_, y, out| {
            out.copy_from_slice(y);
            Ok(())
        })?;
        b.update_with("copy x", a.read(), |_, x, out| {
            out.copy_from_slice(x);
            Ok(())
        })
    })?;
    let twice = support::manifest().ordered(&mut x, |mut a| {
        a.update("first", increment)?;
        a.update("second", increment)
    })?;
    let plan = support::manifest()
        .program()
        .transition(swap)
        .transition(twice)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.state_count(), 2);
    let mut run = plan.instantiate(input)?;
    run.execute()?;
    assert_eq!((run.observe(&x)?, run.observe(&y)?), (vec![9], vec![2]));
    run.execute()?;
    assert_eq!((run.observe(&x)?, run.observe(&y)?), (vec![4], vec![9]));
    Ok(())
}

#[test]
fn conflicting_writes_and_failed_declarations_leave_no_effects() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let conflict = support::manifest().simultaneous(&mut x, |mut a| {
        a.update("first", increment)?;
        a.update("second", increment)
    });
    assert!(matches!(conflict, Err(Error::ConflictingWrites)));
    let failure = support::manifest().ordered(&mut x, |mut a| {
        a.update("first", increment)?;
        Err(Error::Kernel("could not build"))
    });
    assert!(matches!(failure, Err(Error::Kernel("could not build"))));
    let valid = support::manifest().ordered(&mut x, |mut a| a.update("only", increment))?;
    let plan = support::manifest()
        .program()
        .transition(valid)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.instructions().len(), 1);
    Ok(())
}

#[test]
fn shared_read_only_inputs_and_retained_history() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let mut y = support::manifest().field(support::record::<i32>(), [1])?;
    let scale = support::manifest().field(support::record::<i32>(), [])?;
    let flag = support::manifest().field(support::record::<bool>(), [])?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1])?;
    inputs.bind(&y, [5])?;
    inputs.bind_shaped(&scale, [], [2])?;
    inputs.bind_shaped(&flag, [], [true])?;
    let total = support::manifest().measure("total", (&x, &y), |(x, y)| Ok(x[0] + y[0]));
    let initial = total.at_initialization();
    let group = support::manifest().simultaneous((&mut x, &mut y), |(mut a, mut b)| {
        a.update_with("scale", (&scale, &flag), |x, (k, flag), out| {
            out[0] = if flag[0] { k[0] * x[0] } else { x[0] };
            Ok(())
        })?;
        b.update_with("add", &scale, |y, k, out| {
            out[0] = y[0] + k[0];
            Ok(())
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(group)
        .retain(&initial)
        .retain(&initial)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(
        (
            plan.input_count(),
            plan.state_count(),
            plan.retained_count()
        ),
        (4, 2, 1)
    );
    assert!(!plan.is_state(&scale));
    assert_eq!(plan.retained_reads(&initial), Some([0, 3].as_slice()));
    let mut run = plan.instantiate(inputs)?;
    run.execute_steps(2)?;
    assert_eq!(run.observe(&initial)?, 6);
    assert_eq!(run.observe(&total)?, 13);
    assert_eq!(
        run.observe(&total.at_initialization()),
        Err(Error::NotRetained)
    );
    let extra = support::manifest().field(support::record::<u16>(), [1])?;
    let late = support::manifest().measure("not in plan", &extra, |data| Ok(data[0]));
    assert_eq!(run.observe(&late), Err(Error::UnknownField));
    assert_eq!(run.completed_steps(), 2);
    Ok(())
}

#[test]
fn placement_resolves_requirements_before_preferences() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let transition = support::manifest().ordered(&mut x, |mut a| {
        a.select_device(Required(Cpu)).update("cpu", increment)
    })?;
    let program = support::manifest()
        .program()
        .transition(transition)
        .select_device(Preferred(Gpu));
    let cpu = ExecutionContext::declare();
    let plan = program.prepare(&cpu)?;
    let fallback = plan.fallbacks()[0];
    assert_eq!(fallback.scope, Scope::Program);
    assert_eq!(fallback.reason, Reason::RequiredBy(Scope::Operation("cpu")));
    assert!(matches!(
        program.prepare(&cpu.clone().select_device(Required(Gpu))),
        Err(Error::ConflictingRequirements {
            first: Scope::Context,
            second: Scope::Operation("cpu")
        })
    ));
    let mandatory = program.select_device(Required(Gpu));
    assert!(matches!(
        mandatory.prepare(&cpu),
        Err(Error::ConflictingRequirements {
            first: Scope::Program,
            ..
        })
    ));

    let automatic = support::manifest().ordered(&mut x, |mut a| {
        a.select_device(Automatic).update("auto", increment)
    })?;
    let program = support::manifest().program().transition(automatic);
    let inherited = cpu.clone().select_device(Preferred(Gpu));
    assert_eq!(
        program.prepare(&inherited)?.fallbacks()[0].scope,
        Scope::Context
    );
    let explicit = program.select_device(Automatic);
    assert_eq!(
        explicit.prepare(&inherited)?.fallbacks()[0].scope,
        Scope::Context
    );
    assert!(matches!(
        explicit.select_device(Required(Gpu)).prepare(&cpu),
        Err(Error::DeviceUnavailable {
            scope: Scope::Program,
            device: Gpu
        })
    ));
    Ok(())
}

#[test]
fn memory_admission_includes_private_and_retained_values() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [3])?;
    let init = support::manifest()
        .measure("start", &x, |v| Ok(v[0]))
        .at_initialization();
    let transition = support::manifest().ordered(&mut x, |mut a| a.update("add", increment))?;
    let program = support::manifest()
        .program()
        .transition(transition)
        .retain(&init);
    let fits = program.prepare(&ExecutionContext::declare().memory_limit(28))?;
    assert_eq!(fits.storage_bytes(), 28);
    assert!(matches!(
        program.prepare(&ExecutionContext::declare().memory_limit(27)),
        Err(Error::MemoryLimit {
            required: 28,
            limit: 27
        })
    ));
    Ok(())
}

#[test]
fn failing_batch_preserves_all_fields_at_last_completed_step() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let mut y = support::manifest().field(support::record::<i32>(), [2])?;
    let transition = support::manifest().ordered((&mut x, &mut y), |(mut a, mut b)| {
        a.update("advance", increment)?;
        b.update("validate", increment)
    })?;
    let plan = support::manifest()
        .program()
        .transition(transition)
        .prepare(&ExecutionContext::declare())?;
    let mut input = Inputs::new();
    input.bind(&x, [0])?;
    input.bind(&y, [0, i32::MAX - 2])?;
    let mut run = plan.instantiate(input)?;
    let start = run.checkpoint()?;
    run.execute_steps(0)?;
    let err = run.execute_steps(7).unwrap_err();
    assert_eq!(
        err,
        Error::Execution {
            operation: "validate",
            completed_steps: 2,
            cause: Box::new(Error::Kernel("increment overflow"))
        }
    );
    assert_eq!(run.observe(&x)?, [2]);
    assert_eq!(run.observe(&y)?, [2, i32::MAX]);
    assert_eq!(run.completed_steps(), 2);
    assert_eq!(run.execute_steps(u64::MAX), Err(Error::StepOverflow));
    assert_eq!(run.execute(), Err(err));
    run.restore(&start)?;
    run.execute_steps(2)?;
    assert_eq!(run.observe(&y)?, [2, i32::MAX]);
    Ok(())
}

#[test]
fn checkpoint_replays_input_history_and_exact_float_bits() -> Result<()> {
    let mut x = support::manifest().field(support::record::<f64>(), [2])?;
    let init = support::manifest()
        .measure("initial", &x, |v| Ok(v[0].to_bits()))
        .at_initialization();
    let step = support::manifest().ordered(&mut x, |mut state| {
        state.update("scale", |x, out| {
            for (a, b) in x.iter().zip(out) {
                *b = *a * 1.0001;
            }
            Ok(())
        })
    })?;
    let program = support::manifest().program().transition(step).retain(&init);
    let ctx = ExecutionContext::declare();
    let plan = program.prepare(&ctx)?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [-0.0, 0.3])?;
    let mut uninterrupted = plan.instantiate(&inputs)?;
    let mut split = plan.instantiate(&inputs)?;
    let mut incompatible = program.prepare(&ctx)?.instantiate(inputs)?;
    uninterrupted.execute_steps(10_000)?;
    split.execute_steps(6_000)?;
    let saved = split.checkpoint()?;
    assert_eq!(saved.completed_steps(), 6_000);
    split.execute()?;
    assert_eq!(
        incompatible.restore(&saved),
        Err(Error::IncompatibleCheckpoint)
    );
    assert_eq!(incompatible.completed_steps(), 0);
    let mut other = Inputs::new();
    other.bind(&x, [2.0, 9.0])?;
    let mut resumed = plan.clone().instantiate(other)?;
    resumed.restore(&saved)?;
    assert_eq!(resumed.observe(&init)?, (-0.0_f64).to_bits());
    for _ in 0..4_000 {
        resumed.execute()?;
    }
    assert_eq!(resumed.completed_steps(), 10_000);
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(resumed.observe(&x)?), bits(uninterrupted.observe(&x)?));
    Ok(())
}

#[test]
fn safe_independent_runs_share_one_plan_across_threads() -> Result<()> {
    fn shareable<T: Send + Sync>() {}
    shareable::<Plan>();
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let step = support::manifest().ordered(&mut x, |mut state| state.update("inc", increment))?;
    let plan = support::manifest()
        .program()
        .transition(step)
        .prepare(&ExecutionContext::declare())?;
    let mut inputs = Inputs::new();
    inputs.bind(&x, [1])?;
    std::thread::scope(|scope| -> Result<()> {
        let execute = |steps| -> Result<_> {
            let mut run = plan.instantiate(&inputs)?;
            run.execute_steps(steps)?;
            run.observe(&x)
        };
        let first = scope.spawn(move || execute(10));
        let second = scope.spawn(move || execute(1));
        assert_eq!(first.join().unwrap()?, [11]);
        assert_eq!(second.join().unwrap()?, [2]);
        Ok(())
    })
}

#[test]
fn later_requests_cannot_erase_requirements_or_relax_limits() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let step = support::manifest().ordered(&mut x, |mut a| {
        a.select_device(Required(Gpu))
            .select_device(Automatic)
            .update("gpu", increment)
    })?;
    let ctx = ExecutionContext::declare();
    assert!(matches!(
        support::manifest().program().transition(step).prepare(&ctx),
        Err(Error::DeviceUnavailable {
            scope: Scope::Operation("gpu"),
            device: Gpu
        })
    ));
    let step = support::manifest().ordered(&mut x, |mut a| a.update("add", increment))?;
    let program = support::manifest().program().transition(step);
    let limited = ctx.clone().memory_limit(7).memory_limit(20);
    assert!(matches!(
        program.prepare(&limited),
        Err(Error::MemoryLimit {
            required: 8,
            limit: 7
        })
    ));
    let gpu = ctx
        .clone()
        .select_device(Required(Gpu))
        .select_device(Automatic);
    assert!(matches!(
        program.prepare(&gpu),
        Err(Error::DeviceUnavailable {
            scope: Scope::Context,
            ..
        })
    ));
    let both = program
        .select_device(Required(Gpu))
        .select_device(Required(Cpu));
    assert!(matches!(
        both.prepare(&ctx),
        Err(Error::ConflictingRequirements {
            first: Scope::Program,
            second: Scope::Program
        })
    ));
    Ok(())
}

#[test]
fn paired_dispatch_advances_both_versions_and_rolls_back_failure() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let mut y = support::manifest().field(support::record::<f64>(), [2])?;
    let factor = support::manifest().field(support::record::<f64>(), [])?;
    let transition = support::manifest().ordered((&mut x, &mut y), |(mut a, mut b)| {
        a.update_pair_with(&mut b, "pair", &factor, |(x, y), k, (nx, ny)| {
            nx[0] = x[0] + 1;
            ny[0] = y[0] * k[0];
            ny[1] = y[1] + 1.0;
            if x[0] == 2 {
                return Err(Error::Kernel("second step"));
            }
            Ok(())
        })?;
        a.update_with("use pair", b.read(), |x, y, out| {
            assert_eq!((x[0], y[0]), (1, 6.0));
            out[0] = x[0] + 1;
            Ok(())
        })
    })?;
    let plan = support::manifest()
        .program()
        .transition(transition)
        .prepare(&ExecutionContext::declare())?;
    assert_eq!(plan.storage_bytes(), 52);
    assert_eq!(plan.instructions()[0].targets(), [0, 1]);
    assert_eq!(plan.instructions()[0].outputs(), 3..5);
    assert_eq!(plan.instructions()[1].reads(), [3, 4]);
    let mut inputs = Inputs::new();
    inputs.bind(&x, [0])?;
    inputs.bind(&y, [3.0, 1.0])?;
    inputs.bind_shaped(&factor, [], [2.0])?;
    let mut run = plan.instantiate(inputs)?;
    assert!(matches!(
        run.execute_steps(2),
        Err(Error::Execution {
            completed_steps: 1,
            operation: "pair",
            ..
        })
    ));
    assert_eq!(run.observe(&x)?, [2]);
    assert_eq!(run.observe(&y)?, [6.0, 2.0]);
    Ok(())
}

#[test]
fn paired_outputs_obey_scope_conflicts_and_placement() -> Result<()> {
    let mut x = support::manifest().field(support::record::<i32>(), [1])?;
    let mut y = support::manifest().field(support::record::<i32>(), [1])?;
    let mixed = support::manifest().ordered(&mut x, |mut a| {
        support::manifest().ordered(&mut y, |mut b| {
            a.update_pair_with(&mut b, "cross", (), |_, _, _| Ok(()))
        })?;
        Ok(())
    });
    assert!(matches!(mixed, Err(Error::DifferentTransitions)));
    let conflict = support::manifest().simultaneous((&mut x, &mut y), |(mut a, mut b)| {
        a.update_pair_with(&mut b, "pair", (), |_, _, _| Ok(()))?;
        b.update("duplicate", increment)
    });
    assert!(matches!(conflict, Err(Error::ConflictingWrites)));
    let pair = support::manifest().simultaneous((&mut x, &mut y), |(mut a, mut b)| {
        a.select_device(Required(Cpu));
        b.select_device(Required(Gpu));
        a.update_pair_with(&mut b, "pair", (), |_, _, _| Ok(()))
    })?;
    assert!(matches!(
        support::manifest()
            .program()
            .transition(pair)
            .prepare(&ExecutionContext::declare()),
        Err(Error::ConflictingRequirements { .. })
    ));
    Ok(())
}

use super::support;
