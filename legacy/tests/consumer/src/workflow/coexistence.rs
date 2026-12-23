//! Application integration of a staged model with native upstream/downstream tasks.

use super::unit::execution_context;
use crate::{Precision, RunningSeriesSimulation, SeriesSimulation, SeriesValues};
use native_workflow_fixture::{Activity, NumericalOwner, read_final_values};
use scientific_workflow::{
    ComputeRequirement, InitializationContext, UnitResult,
    simulation::{Measurement, RunningSimulation, Simulation},
    state::{StateSchemaProvider, StateTime},
};
use serde::Deserialize;

/// Dependency selection and one fixed precision, resolved before numerical execution.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    source_phase: String,
    source_model: String,
    #[serde(default)]
    precision: Precision,
}

/// Effect-free model definition; upstream values are unavailable until start.
struct DependentSeries(Parameters);

#[scientific_workflow::simulation("staged-dependent-series")]
impl Simulation for DependentSeries {
    type Parameters = Parameters;
    type Running = RunningDependentSeries;
    const COMPUTE: ComputeRequirement = ComputeRequirement::BackendManaged;

    fn observation_schema() -> StateSchemaProvider {
        StateSchemaProvider::new("dependent-series.v1", br#"{"fields":[{"name":"values"}]}"#)
    }

    fn define(parameters: Parameters) -> UnitResult<Self> {
        if parameters.source_phase.trim().is_empty() || parameters.source_model.trim().is_empty() {
            return Err("staged model requires a producer phase and model".into());
        }
        Ok(Self(parameters))
    }

    fn start(self, initialization: &InitializationContext) -> UnitResult<RunningDependentSeries> {
        let activity = Activity::enter(NumericalOwner::Backend)?;
        let context = execution_context(initialization)?;
        let initial_values =
            read_final_values(initialization, &self.0.source_phase, &self.0.source_model)?;
        Ok(RunningDependentSeries {
            running: SeriesSimulation::define(initial_values)?
                .start_with_precision(&context, self.0.precision)?,
            _activity: activity,
        })
    }
}

/// Backend state drops before the activity guard, matching retained resource admission.
struct RunningDependentSeries {
    running: RunningSeriesSimulation,
    _activity: Activity,
}

impl RunningSimulation for RunningDependentSeries {
    fn time(&self) -> StateTime {
        StateTime::from_iteration(self.running.iteration())
    }

    fn advance(&mut self) -> UnitResult {
        Ok(self.running.advance()?)
    }

    fn observe(&self, observable: &str) -> UnitResult<Measurement> {
        match observable {
            "values" => Ok(Measurement::new(self.running.observe(SeriesValues)?)),
            _ => Err(format!("unknown staged observable `{observable}`").into()),
        }
    }
}
