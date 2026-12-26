//! Derived proximity and persistent state for one fixed pair, using only compute.
use staged_compute::{
    CheckpointSchema, ExecutionContext, Field, Inputs, Measurement, Plan, Result, Run,
};

struct Pair {
    plan: Plan,
    schema: CheckpointSchema,
    positions: Field<u64>,
    near: Measurement<bool>,
    linked: Field<bool>,
    age: Field<u64>,
}

fn near(positions: &[u64]) -> bool {
    positions[0].abs_diff(positions[1]) <= 1
}

impl Pair {
    fn new() -> Result<Self> {
        let mut positions = support::manifest().field(support::record::<u64>(), [2])?;
        let mut linked = support::manifest().field(support::record::<bool>(), [])?;
        let mut age = support::manifest().field(support::record::<u64>(), [])?;
        let proximity = support::manifest().measure("near", &positions, |x| Ok(near(x)));
        let step = support::manifest().simultaneous(
            (&mut positions, &mut linked, &mut age),
            |(mut x, mut link, mut age)| {
                // Both histories reach the same positions after one step.
                x.update("separate", |_, next| {
                    next.copy_from_slice(&[0, 3]);
                    Ok(())
                })?;
                // Script a two-step lifetime. Formation reads the starting positions.
                link.update_pair_with(
                    &mut age,
                    "advance link",
                    x.read(),
                    |(active, age), positions, (linked, next_age)| {
                        linked[0] = if active[0] {
                            age[0] < 2
                        } else {
                            near(positions)
                        };
                        next_age[0] = if linked[0] { age[0] + 1 } else { 0 };
                        Ok(())
                    },
                )
            },
        )?;
        let plan = support::manifest()
            .program()
            .transition(step)
            .retain(&proximity)
            .prepare(&ExecutionContext::declare())?;
        let mut schema = plan.checkpoint_schema("pair", 1)?;
        schema.field("positions", &positions)?;
        schema.field("linked", &linked)?;
        schema.field("age", &age)?;
        Ok(Self {
            plan,
            schema,
            positions,
            near: proximity,
            linked,
            age,
        })
    }

    fn start(&self, positions: [u64; 2]) -> Result<Run> {
        let mut inputs = Inputs::new();
        inputs.bind(&self.positions, positions)?;
        inputs.bind_shaped(&self.linked, [], [false])?;
        inputs.bind_shaped(&self.age, [], [0])?;
        self.plan.instantiate(inputs)
    }

    fn check_separated(&self, run: &Run, age: u64) -> Result<()> {
        assert_eq!(run.observe(&self.positions)?, [0, 3]);
        assert!(!run.observe(&self.near)?);
        assert_eq!(run.observe(&self.linked)?, [age != 0]);
        assert_eq!(run.observe(&self.age)?, [age]);
        Ok(())
    }
}

#[test]
fn identical_positions_preserve_distinct_histories_across_restart() -> Result<()> {
    let source = Pair::new()?;
    let destination = Pair::new()?;
    for (positions, ages) in [([0, 1], [1, 2, 0]), ([0, 3], [0, 0, 0])] {
        let mut continuous = source.start(positions)?;
        assert_eq!(continuous.observe(&source.near)?, ages[0] == 1);
        continuous.execute()?;
        let bytes = source.schema.export(&continuous.checkpoint()?)?;
        let mut resumed = destination.schema.import(&bytes)?.into_run()?;
        for (i, age) in ages.into_iter().enumerate() {
            if i > 0 {
                continuous.execute()?;
                resumed.execute()?;
            }
            source.check_separated(&continuous, age)?;
            destination.check_separated(&resumed, age)?;
            assert_eq!(
                source.schema.export(&continuous.checkpoint()?)?,
                destination.schema.export(&resumed.checkpoint()?)?
            );
        }
    }
    Ok(())
}

mod support;
