//! Native reduction of a verified upstream vector, independent of its backend.

use crate::{Activity, NumericalOwner, read_final_values};
use scientific_workflow::{
    ComputeRequirement, InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;

/// Selects one declared producer phase; no workspace paths enter scientific parameters.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    source_phase: String,
    source_model: String,
}

/// Retains a dependency selection without reading it during definition.
struct Analysis(Parameters);

#[scientific_workflow::simulation("native-analysis")]
impl Simulation for Analysis {
    type Parameters = Parameters;
    type Running = RunningAnalysis;
    const COMPUTE: ComputeRequirement = ComputeRequirement::WorkflowPool;
    const THREAD_COUNT_INVARIANT: bool = true;

    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new("native-analysis.v1", br#"{"fields":[{"name":"total"}]}"#)
    }

    fn define(parameters: Parameters) -> UnitResult<Self> {
        if parameters.source_phase.trim().is_empty() || parameters.source_model.trim().is_empty() {
            return Err("analysis requires a producer phase and model".into());
        }
        Ok(Self(parameters))
    }

    fn start(self, initialization: &InitializationContext) -> UnitResult<RunningAnalysis> {
        if initialization.cpu_allocation().is_some() || initialization.gpu_allocation().is_some() {
            return Err("native analysis unexpectedly received backend admission".into());
        }
        let activity = Activity::enter(NumericalOwner::Workflow)?;
        Ok(RunningAnalysis {
            values: read_final_values(initialization, &self.0.source_phase, &self.0.source_model)?,
            total: 0.0,
            iteration: 0,
            _activity: activity,
        })
    }
}

/// Native-owned input and scalar reduction; the input is loaded exactly once.
struct RunningAnalysis {
    values: Vec<f64>,
    total: f64,
    iteration: u64,
    _activity: Activity,
}

impl RunningSimulation for RunningAnalysis {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.iteration)
    }

    fn advance(&mut self) -> UnitResult {
        let next_iteration = self
            .iteration
            .checked_add(1)
            .ok_or("analysis iteration overflow")?;
        self.total = self.values.iter().sum();
        self.iteration = next_iteration;
        Ok(())
    }

    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        match observable {
            "total" => Ok(Measurement::new(self.total)),
            _ => Err(format!("unknown native analysis observable `{observable}`").into()),
        }
    }
}
