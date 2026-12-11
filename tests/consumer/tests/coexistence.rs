//! Native and staged numerical owners share one real Workflow graph and artifact protocol.

#[path = "../../support/workflow.rs"]
mod support;

use scientific_workflow::{
    artifact::ArtifactSet,
    client::Outcome,
    persistence::{JsonPayloadDecoderRegistry, PersistenceError, StoredStateSeriesReader},
};
use serde_json::{Value, json};
use std::{
    io::Read,
    time::{Duration, Instant},
};
use support::{Project, metadata, recordings, total, values, wait};

/// An independent native task competes with the backend in the evolve phase.
/// The shared Activity guards reject any overlap of their admitted lifetimes.
fn project(precision: &str, mode: &str, target: u64) -> Project {
    Project::new(
        env!("CARGO_BIN_EXE_staged-workflow"),
        json!({
            "prepare":{"tasks":[{"simulation":"native-source","run_until":{"iteration":2},
                "record":{"values":{"at":["initial","final"]}},"timeout_ms":15000}]},
            "evolve":{"after":["prepare"],"max_concurrency":2,"tasks":[
                {"simulation":"staged-dependent-series","run_until":{"iteration":target},
                 "record":{"values":{"every_iterations":2}},"timeout_ms":15000},
                {"simulation":"native-source","run_until":{"iteration":2},
                 "record":{"values":{"at":["initial","final"]}},"timeout_ms":15000}
            ]},
            "analyze":{"after":["evolve"],"tasks":[{"simulation":"native-analysis",
                "run_until":{"iteration":1},"record":{"total":{"at":["initial","final"]}},
                "timeout_ms":15000}]}
        }),
        json!({
            "native-source":{"initial_conditions":[0.0,-2.0,7.0]},
            "staged-dependent-series":{"source_phase":"prepare","source_model":"native-source","precision":precision},
            "native-analysis":{"source_phase":"evolve","source_model":"staged-dependent-series"}
        }),
        mode,
    )
}

#[test]
fn native_staged_native_pipeline_preserves_results_and_releases_exclusive_admission() {
    for (precision, mode) in [("f32", "auto"), ("f64", "isolated")] {
        let project = project(precision, mode, 3);
        project.check();
        let handle = project.start();
        let status = wait(&handle);
        assert_eq!(
            status.outcome,
            Outcome::Completed,
            "{precision}/{mode}: {status:?}"
        );
        let results = recordings(&handle);
        assert_eq!(results.len(), 4);
        let mut native_sources = 0;
        for result in results {
            let metadata = metadata(&result);
            assert_eq!(metadata["status"]["state"], "complete");
            let workflow = &metadata["user_metadata"]["workflow"];
            let compute = &workflow["compute"];
            match workflow["execution_unit"].as_str().unwrap() {
                "native-source" => {
                    native_sources += 1;
                    assert_eq!(
                        values(&result),
                        vec![(0, vec![0.0, -2.0, 7.0]), (2, vec![2.0, 0.0, 9.0])]
                    );
                    assert_native_allocation(&metadata);
                }
                "staged-dependent-series" => {
                    assert_eq!(compute["resource"], "backend_managed");
                    assert_eq!(
                        compute["environment"]["implementation"],
                        format!("staged-compute {}", staged_compute::VERSION)
                    );
                    assert_eq!(
                        values(&result),
                        vec![
                            (0, vec![2.0, 0.0, 9.0]),
                            (2, vec![4.0, 2.0, 11.0]),
                            (3, vec![5.0, 3.0, 12.0])
                        ]
                    );
                }
                "native-analysis" => {
                    assert_eq!(total(&result), 20.0);
                    assert_native_allocation(&metadata);
                }
                model => panic!("unexpected numerical model: {model}"),
            }
        }
        assert_eq!(native_sources, 2);
        project.assert_input_unchanged();
    }
}

/// Successful downstream allocation proves the backend token did not leak its full grant.
fn assert_native_allocation(metadata: &Value) {
    let compute = &metadata["terminal_metadata"]["compute"];
    assert!(!compute["allocations"].as_array().unwrap().is_empty());
    assert!(metadata["user_metadata"]["workflow"]["compute"]["environment"].is_null());
}

#[test]
fn cancellation_preserves_native_prefix_and_staged_partial_recording_without_running_analysis() {
    let project = project("f32", "auto", 10_000_000);
    project.check();
    let handle = project.start();
    let client = handle.client().unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let status = client.status().unwrap();
        assert!(
            !status.outcome.terminal(),
            "ended before cancellation: {status:?}"
        );
        if status.tasks.values().any(|task| {
            task["target_iteration"] == 10_000_000
                && task["iteration"]
                    .as_u64()
                    .is_some_and(|iteration| iteration >= 2)
        }) {
            break;
        }
        if Instant::now() >= deadline {
            let _ = client.cancel();
            panic!("staged task failed to reach a completed transition: {status:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    client.cancel().unwrap();
    assert_eq!(wait(&handle).outcome, Outcome::Cancelled);
    let mut staged_partial = false;
    let mut completed_native = 0;
    for recording in recordings(&handle) {
        let metadata = metadata(&recording);
        match metadata["user_metadata"]["workflow"]["execution_unit"]
            .as_str()
            .unwrap()
        {
            "native-source" => {
                assert_eq!(metadata["status"]["state"], "complete");
                assert_eq!(values(&recording).last().unwrap().1, vec![2.0, 0.0, 9.0]);
                completed_native += 1;
            }
            "staged-dependent-series" => {
                assert_eq!(metadata["status"]["state"], "failed");
                assert_cancelled_chunks(&recording, &metadata);
                staged_partial = true;
            }
            "native-analysis" => {
                panic!("cancelled producer must not initialize downstream analysis")
            }
            model => panic!("unexpected numerical model: {model}"),
        }
    }
    assert!(completed_native > 0 && staged_partial);
    let archive = scientific_workflow::open_run(&handle.storage, &handle.run_id).unwrap();
    assert_eq!(
        archive
            .manifest()
            .artifacts
            .keys()
            .filter(|key| key.ends_with("workflow-result.json"))
            .count(),
        completed_native,
        "only completed native tasks may publish success receipts after cancellation"
    );
    project.assert_input_unchanged();
}

/// Cancelled chunks are diagnostic evidence, never successful analysis input.
/// Read each immutable artifact through EOF for integrity verification, then
/// inspect this fixture's JSONL values without introducing a partial-series API.
fn assert_cancelled_chunks(recording: &ArtifactSet, metadata: &Value) {
    let decoders = JsonPayloadDecoderRegistry::new()
        .with_json_field::<Vec<f64>>("values")
        .unwrap();
    assert!(matches!(
        StoredStateSeriesReader::from_artifacts(recording.clone(), decoders),
        Err(PersistenceError::RecordingNotComplete { .. })
    ));
    let stream = metadata["streams"]
        .as_array()
        .unwrap()
        .iter()
        .find(|stream| stream["name"] == "values")
        .unwrap();
    let mut records = 0;
    for chunk in stream["chunks"].as_array().unwrap() {
        let relative = format!(
            "{}/{}",
            stream["directory"].as_str().unwrap(),
            chunk["file"].as_str().unwrap()
        );
        let mut contents = String::new();
        recording
            .reader(&relative)
            .unwrap()
            .read_to_string(&mut contents)
            .unwrap();
        assert_eq!(contents.len() as u64, chunk["bytes"].as_u64().unwrap());
        let entries: Vec<Value> = contents
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(entries.len() as u64, chunk["records"].as_u64().unwrap());
        assert_eq!(
            entries.first().unwrap()["iteration"],
            chunk["first_iteration"]
        );
        assert_eq!(
            entries.last().unwrap()["iteration"],
            chunk["last_iteration"]
        );
        for entry in entries {
            let iteration = entry["iteration"].as_u64().unwrap();
            assert!(iteration < 10_000_000);
            let increment = iteration as f64;
            assert_eq!(
                entry["values"],
                json!([[2.0 + increment, increment, 9.0 + increment]])
            );
            records += 1;
        }
    }
    assert!(
        records >= 2,
        "must preserve an observed completed backend transition"
    );
}
