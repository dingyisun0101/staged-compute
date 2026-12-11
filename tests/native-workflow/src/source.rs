//! Native vector evolution: each complete iteration adds one to every element.

use crate::{Activity, NumericalOwner};
use scientific_workflow::{
    ComputeRequirement, InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;

/// Scientific initial values; run length and observation cadence belong to the study.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    initial_conditions: Vec<f64>,
}

/// Parameter-only definition; preflight neither fills state nor opens files.
struct Source(Parameters);

#[scientific_workflow::simulation("native-source")]
impl Simulation for Source {
    type Parameters = Parameters;
    type Running = RunningSource;
    const COMPUTE: ComputeRequirement = ComputeRequirement::WorkflowPool;
    const THREAD_COUNT_INVARIANT: bool = true;

    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new("native-source.v1", br#"{"fields":[{"name":"values"}]}"#)
    }

    fn define(parameters: Parameters) -> UnitResult<Self> {
        if parameters
            .initial_conditions
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err("native source requires finite initial values".into());
        }
        Ok(Self(parameters))
    }

    fn start(self, initialization: &InitializationContext) -> UnitResult<RunningSource> {
        if initialization.cpu_allocation().is_some() || initialization.gpu_allocation().is_some() {
            return Err("native source unexpectedly received backend admission".into());
        }
        Ok(RunningSource {
            values: self.0.initial_conditions,
            iteration: 0,
            _activity: Activity::enter(NumericalOwner::Workflow)?,
        })
    }
}

/// Authoritative native vector, with no Workflow host mirror or staged object.
struct RunningSource {
    values: Vec<f64>,
    iteration: u64,
    _activity: Activity,
}

impl RunningSimulation for RunningSource {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.iteration)
    }

    fn advance(&mut self) -> UnitResult {
        let next_iteration = self
            .iteration
            .checked_add(1)
            .ok_or("native iteration overflow")?;
        for value in &mut self.values {
            *value += 1.0;
        }
        self.iteration = next_iteration;
        Ok(())
    }

    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        match observable {
            "values" => Ok(Measurement::new(self.values.clone())),
            _ => Err(format!("unknown native source observable `{observable}`").into()),
        }
    }
}
