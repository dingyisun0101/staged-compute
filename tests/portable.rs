//! Public checkpoint API across independently declared programs.
use staged_compute::{
    CheckpointSchema, Element, Error, ExecutionContext, Field, Inputs, Measurement, Plan, Result,
};

struct Counter {
    plan: Plan,
    value: Field<u64>,
    delta: Field<u64>,
    baseline: Measurement<u64>,
    flags: Field<bool>,
    samples: Field<f64>,
    history: Measurement<Vec<f64>>,
}

impl Counter {
    // Reversing retained declarations changes both the plan's field slots
    // and snapshot positions. The logical data and operations stay the same.
    fn new(reverse: bool) -> Result<Self> {
        let mut value = support::manifest().field(support::record::<u64>(), [])?;
        let delta = support::manifest().field(support::record::<u64>(), [])?;
        let flags = support::manifest().field(support::record::<bool>(), [2])?;
        let samples = support::manifest().field(support::record::<f64>(), [3])?;
        let baseline = support::manifest()
            .measure("first", (&value, &flags), |(x, f)| {
                if x[0] != 7 || !f[0] {
                    return Err(Error::Kernel("initializer rerun"));
                }
                Ok(x[0])
            })
            .at_initialization();
        let history = support::manifest()
            .array("history", &samples, 3, |x, out| {
                out.copy_from_slice(x);
                Ok(())
            })?
            .at_initialization();
        let step = support::manifest().ordered(&mut value, |mut x| {
            x.update_with("advance", &delta, |old, d, out| {
                out[0] = old[0] + d[0];
                Ok(())
            })
        })?;
        let program = support::manifest().program().transition(step);
        let program = if reverse {
            program.retain(&history).retain(&baseline)
        } else {
            program.retain(&baseline).retain(&history)
        };
        let plan = program.prepare(&ExecutionContext::declare())?;
        Ok(Self {
            plan,
            value,
            delta,
            baseline,
            flags,
            samples,
            history,
        })
    }

    fn schema(&self, reverse: bool) -> Result<CheckpointSchema> {
        let mut schema = self.plan.checkpoint_schema("counter", 3)?;
        if reverse {
            schema.field("delta", &self.delta)?;
        }
        schema.field("position", &self.value)?;
        schema.field("flags", &self.flags)?;
        schema.field("samples", &self.samples)?;
        schema.initial("x0", &self.baseline)?;
        schema.initial("samples0", &self.history)?;
        if !reverse {
            schema.field("delta", &self.delta)?;
        }
        Ok(schema)
    }

    fn run(&self) -> Result<staged_compute::Run> {
        let mut inputs = Inputs::new();
        inputs.bind_shaped(&self.value, [], [7])?;
        inputs.bind_shaped(&self.delta, [], [3])?;
        inputs.bind(&self.flags, [true, false])?;
        inputs.bind(
            &self.samples,
            [
                -0.0,
                f64::from_bits(0x7ff8_0000_0000_1234),
                f64::from_bits(1),
            ],
        )?;
        self.plan.instantiate(inputs)
    }
}

#[test]
fn import_rebinds_logical_keys_without_recomputing_initial_observations() -> Result<()> {
    let source = Counter::new(false)?;
    let mut run = source.run()?;
    run.execute_steps(6_000)?;
    let local = run.checkpoint()?;
    let bytes = source.schema(false)?.export(&local)?;
    run.execute_steps(4_000)?;
    let dest = Counter::new(true)?;
    assert_ne!(
        source.plan.slot(&source.samples),
        dest.plan.slot(&dest.samples)
    );
    let mut other = dest.run()?;
    assert_eq!(other.restore(&local), Err(Error::IncompatibleCheckpoint));
    let schema = dest.schema(true)?;
    assert_eq!(schema.export(&local), Err(Error::IncompatibleCheckpoint));
    let rebound = schema.import(&bytes)?;
    assert_eq!(rebound.completed_steps(), 6_000);
    assert_eq!(schema.export(&rebound)?, bytes);
    other.restore(&rebound)?;
    let mut fresh = rebound.into_run()?;
    for resumed in [&mut other, &mut fresh] {
        assert_eq!(resumed.completed_steps(), 6_000);
        assert_eq!(resumed.observe(&dest.value)?, [18_007]);
        assert_eq!(resumed.observe(&dest.delta)?, [3]);
        assert_eq!(resumed.observe(&dest.flags)?, [true, false]);
        assert_eq!(resumed.observe(&dest.baseline)?, 7);
        let expected = [(-0.0_f64).to_bits(), 0x7ff8_0000_0000_1234, 1];
        for values in [
            resumed.observe(&dest.samples)?,
            resumed.observe(&dest.history)?,
        ] {
            assert_eq!(
                values.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
                expected
            );
        }
        resumed.execute_steps(4_000)?;
        assert_eq!(resumed.completed_steps(), 10_000);
        assert_eq!(resumed.observe(&dest.value)?, run.observe(&source.value)?);
        assert_eq!(
            schema.export(&resumed.checkpoint()?)?,
            source.schema(false)?.export(&run.checkpoint()?)?
        );
    }
    Ok(())
}

#[test]
fn incomplete_schema_damage_and_unknown_data_never_publish() -> Result<()> {
    let c = Counter::new(false)?;
    let other = Counter::new(false)?;
    let run = c.run()?;
    let saved = run.checkpoint()?;
    let schema = c.schema(false)?;
    let bytes = schema.export(&saved)?;
    for i in 0..bytes.len() {
        assert!(schema.import(&bytes[..i]).is_err());
        let mut damaged = bytes.clone();
        damaged[i] ^= 0x80;
        assert!(schema.import(&damaged).is_err());
    }
    let mut larger = bytes.clone();
    larger.push(0);
    assert!(schema.import(&larger).is_err());
    assert!(c.plan.checkpoint_schema(" ", 3).is_err());
    let mut missing = c.plan.checkpoint_schema("counter", 3)?;
    assert_eq!(
        missing.field("foreign", &other.value),
        Err(Error::UnknownField)
    );
    assert_eq!(
        missing.initial("x0", &other.baseline),
        Err(Error::NotRetained)
    );
    assert!(missing.field("bad\nkey", &c.value).is_err());
    missing.field("position", &c.value)?;
    assert!(missing.field("position", &c.delta).is_err());
    assert!(missing.field("duplicate", &c.value).is_err());
    assert!(missing.export(&saved).is_err());
    assert!(missing.import(&bytes).is_err());
    assert_eq!(schema.export(&run.checkpoint()?)?, bytes);
    Ok(())
}

fn identity<T: Element>(shape: [usize; 2], operation: &'static str) -> Result<(Field<T>, Plan)> {
    let selected = staged_compute::Precision::Single.prepare(|m| m);
    let mut field = selected.field(support::record::<T>(), shape)?;
    let update = selected.ordered(&mut field, |mut s| {
        s.update(operation, |x, out| {
            out.copy_from_slice(x);
            Ok(())
        })
    })?;
    let plan = selected
        .program()
        .transition(update)
        .prepare(&ExecutionContext::declare())?;
    Ok((field, plan))
}

#[test]
fn matching_byte_lengths_cannot_override_scientific_identity() -> Result<()> {
    let (x, plan) = identity::<f32>([2, 3], "copy")?;
    let mut inputs = Inputs::new();
    let values = [-0.0, f32::from_bits(0x7fc0_1234), 2.0, 3.0, 4.0, 5.0];
    inputs.bind_shaped(&x, [2, 3], values)?;
    let mut schema = plan.checkpoint_schema("model", 1)?;
    schema.field("field", &x)?;
    let bytes = schema.export(&plan.instantiate(inputs)?.checkpoint()?)?;
    let saved = schema.import(&bytes)?.into_run()?;
    assert_eq!(
        saved
            .observe(&x)?
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        values.map(f32::to_bits)
    );
    for (model, rev, key) in [
        ("other", 1, "field"),
        ("model", 2, "field"),
        ("model", 1, "other"),
    ] {
        let mut wrong = plan.checkpoint_schema(model, rev)?;
        wrong.field(key, &x)?;
        assert!(matches!(
            wrong.import(&bytes),
            Err(Error::IncompatibleCheckpoint)
        ));
    }
    for (shape, op) in [([3, 2], "copy"), ([2, 3], "scale")] {
        let (field, p) = identity::<f32>(shape, op)?;
        let mut wrong = p.checkpoint_schema("model", 1)?;
        wrong.field("field", &field)?;
        assert!(matches!(
            wrong.import(&bytes),
            Err(Error::IncompatibleCheckpoint)
        ));
    }
    let (integer, p) = identity::<i32>([2, 3], "copy")?;
    let mut wrong = p.checkpoint_schema("model", 1)?;
    wrong.field("field", &integer)?;
    assert!(matches!(
        wrong.import(&bytes),
        Err(Error::IncompatibleCheckpoint)
    ));
    let (custom, p) = identity::<[u8; 4]>([2, 3], "copy")?;
    assert!(matches!(
        p.checkpoint_schema("model", 1)?.field("field", &custom),
        Err(Error::CheckpointSchema(_))
    ));
    Ok(())
}

#[test]
fn changing_a_read_version_or_exchanging_equal_fields_is_incompatible() -> Result<()> {
    let mut left = support::manifest().field(support::record::<i32>(), [1])?;
    let mut right = support::manifest().field(support::record::<i32>(), [1])?;
    let declare = |(mut a, mut b): (
        staged_compute::State<'_, i32>,
        staged_compute::State<'_, i32>,
    )| {
        a.update("increment", |old, out| {
            out[0] = old[0] + 1;
            Ok(())
        })?;
        b.update_with("sum", a.read(), |old, x, out| {
            out[0] = old[0] + x[0];
            Ok(())
        })
    };
    let ordered = support::manifest().ordered((&mut left, &mut right), declare)?;
    let simultaneous = support::manifest().simultaneous((&mut left, &mut right), declare)?;
    let build = |t| {
        support::manifest()
            .program()
            .transition(t)
            .prepare(&ExecutionContext::declare())
    };
    let plan = build(ordered)?;
    let schema = |p: &Plan, a, b| -> Result<_> {
        let mut keys = p.checkpoint_schema("pair", 1)?;
        keys.field(a, &left)?;
        keys.field(b, &right)?;
        Ok(keys)
    };
    let mut data = Inputs::new();
    data.bind(&left, [1])?;
    data.bind(&right, [2])?;
    let bytes = schema(&plan, "x", "y")?.export(&plan.instantiate(data)?.checkpoint()?)?;
    for wrong in [
        schema(&plan, "y", "x")?,
        schema(&build(simultaneous)?, "x", "y")?,
    ] {
        assert!(matches!(
            wrong.import(&bytes),
            Err(Error::IncompatibleCheckpoint)
        ));
    }
    Ok(())
}

#[test]
fn comparison_is_checked_and_cannot_be_imported() -> Result<()> {
    let a = Counter::new(false)?;
    let b = Counter::new(true)?;
    let schema = a.schema(false)?;
    let mut run = a.run()?;
    let mut wire = schema.export(&run.checkpoint()?)?;
    let key = schema.comparison_key(&wire)?;
    assert!(schema.import(&key).is_err());
    let other = b.schema(true)?;
    assert_eq!(
        key,
        other.comparison_key(&other.export(&b.run()?.checkpoint()?)?)?
    );
    run.execute_steps(3)?;
    assert_ne!(
        key,
        schema.comparison_key(&schema.export(&run.checkpoint()?)?)?
    );
    *wire.last_mut().unwrap() ^= 1;
    assert_eq!(schema.comparison_key(&wire), Err(Error::InvalidCheckpoint));
    Ok(())
}

mod support;
