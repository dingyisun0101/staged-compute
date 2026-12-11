//! Portable, integrity-checked numerical input exchange through Workflow artifacts.

use scientific_workflow::{
    InitializationContext, UnitResult,
    persistence::{JsonPayloadDecoderRegistry, StoredStateSeriesReader},
};

/// Loads a completed producer's final vector using the application's agreed schema.
///
/// Native and staged producers expose the same `values: Vec<f64>` observation.
/// This is an artifact boundary, not a staged serialization format or checkpoint.
/// Producer selection and file reads happen only at admitted initialization.
pub fn read_final_values(
    initialization: &InitializationContext,
    phase: &str,
    model: &str,
) -> UnitResult<Vec<f64>> {
    let recording = initialization
        .dependencies()
        .recordings()
        .in_phase(phase)
        .execution_unit(model)
        .one()?;
    let decoders = JsonPayloadDecoderRegistry::new().with_json_field::<Vec<f64>>("values")?;
    let mut state = StoredStateSeriesReader::from_artifacts(recording.artifacts()?, decoders)?
        .read_latest_state_from_stream("values")?;
    if state.time().iteration() != recording.final_iteration() {
        return Err("producer did not record its completed numerical value".into());
    }
    Ok(state.take_payload::<Vec<f64>>("values")?)
}
