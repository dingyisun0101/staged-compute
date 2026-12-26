//! Integration tests for the public record syntax and the portable wire layout.
use staged_compute::{
    ExecutionContext, Executor, Precision, Result, Simulation, real_module, specialize,
};

type Sample = (f64, f64, u64);

real_module! { mod motion {
    use super::super::{Result, Sample, Simulation};
    #[allow(clippy::useless_conversion)]
    fn report(v: Real) -> f64 { v.into() }
    staged_compute::model! {
        parameters Parameters { dt: Real }
        state Phase { position: Real, velocity: Real }
    }

    fn drift(s: Phase, p: &Parameters) -> Phase {
        Phase { position: s.position + p.dt * s.velocity, ..s }
    }

    pub(crate) fn build(fields: Fields) -> Result<Simulation<Sample>> {
        let initial = Phase { position: 16_777_216., velocity: 2. };
        Parameters { dt: 0.5 }.initialize(initial).evolve("drift", drift)
            .manifest(fields, |s,t| (report(s.position),report(s.velocity),t))
    }

    pub(crate) fn rejected(fields: Fields) -> Result<Simulation<Sample>> {
        use staged_compute::{Error, Initial, NamedState};
        staged_compute::state! { struct Reversed { velocity: Real, position: Real } }
        assert!(Reversed::unpack(&[0.]).is_err());
        let mut short = [7.];
        let initial = Reversed { velocity: 2., position: 0. };
        assert!(initial.pack(&mut short).is_err());
        assert_eq!(short, [7.]);
        Initial::new((), initial)
            .try_evolve("reject", |_,_| Err(Error::Kernel("reject this step")))
            .manifest(fields, |s,t| (report(s.position), report(s.velocity), t))
    }
}}

#[test]
fn named_coordinates_preserve_registration_and_restore_order() -> Result<()> {
    for width in [Precision::Single, Precision::Double] {
        let context = ExecutionContext::declare().with_precision(width);
        let build = || {
            specialize!(context.manifest(), motion, |fields, model| {
                model::build(fields)
            })
        };
        let sim = build()?;
        let plan = sim.program.prepare(&context)?;
        let mut run = plan.instantiate(&sim.inputs)?;
        run.execute()?;
        let position = if width == Precision::Single {
            16_777_216.
        } else {
            16_777_217.
        };
        assert_eq!(sim.sample(&run)?, (position, 2., 1));
        let mut schema = plan.checkpoint_schema("test", 1)?;
        sim.register(&mut schema)?;
        let data = schema.export(&run.checkpoint()?)?;

        let same = build()?;
        let same_plan = same.program.prepare(&context)?;
        let mut same_schema = same_plan.checkpoint_schema("test", 1)?;
        same.register(&mut same_schema)?;
        let mut restored = same_plan.instantiate(&same.inputs)?;
        restored.restore(&same_schema.import(&data)?)?;
        assert_eq!(same.sample(&restored)?, sim.sample(&run)?);
        assert!(same.sample(&run).is_err());

        let reversed = specialize!(context.manifest(), motion, |fields, model| {
            model::rejected(fields)?
        });
        let other = reversed.program.prepare(&context)?;
        let mut wrong = other.checkpoint_schema("test", 1)?;
        reversed.register(&mut wrong)?;
        assert!(wrong.import(&data).is_err());
        let mut failed = other.instantiate(&reversed.inputs)?;
        assert!(failed.execute().is_err());
        assert_eq!(reversed.sample(&failed)?, (0., 2., 0));
    }
    Ok(())
}
