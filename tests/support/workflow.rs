//! Bounded disposable engine fixtures shared by native-only and combined consumers.

use scientific_workflow::{
    RunHandle,
    artifact::ArtifactSet,
    client::Status,
    persistence::{JsonPayloadDecoderRegistry, StoredStateSeriesReader},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{Duration, Instant},
};

/// Input-only authored project with disjoint temporary outputs and workspace.
pub(crate) struct Project {
    root: tempfile::TempDir,
    input: PathBuf,
    executable: &'static str,
    authored: Vec<(PathBuf, Vec<u8>)>,
}

impl Project {
    /// Builds a small graph using the same operational policy for either numerical engine.
    pub(crate) fn new(
        executable: &'static str,
        phases: Value,
        parameters: Value,
        mode: &str,
    ) -> Self {
        let root = tempfile::tempdir().unwrap();
        let input = root.path().join("input");
        fs::create_dir_all(input.join("wf_configs")).unwrap();
        let capacity = std::thread::available_parallelism().unwrap().get();
        let mut study = json!({"workflow_schema":2,"phases":phases});
        if mode == "isolated" {
            for phase in study["phases"].as_object_mut().unwrap().values_mut() {
                for task in phase["tasks"].as_array_mut().unwrap() {
                    task["resources"] = json!({"threads":capacity});
                }
            }
        }
        let runtime = json!({
            "threads":capacity,"compute":{"mode":mode},"interface":"headless",
            "persistence":{"chunk_target_mb":1,"queue_capacity_mb":2},
            "storage":{"backend":"filesystem","root":root.path().join("results")},
            "workspace":{"root":root.path().join("work"),"max_bytes":2_000_000_000_u64}
        });
        let authored = [
            ("study", study),
            ("runtime", runtime),
            ("parameters", parameters),
        ]
        .into_iter()
        .map(|(name, value)| {
            let path = input.join(format!("wf_configs/{name}.json"));
            let bytes = serde_json::to_vec(&value).unwrap();
            fs::write(&path, &bytes).unwrap();
            (path, bytes)
        })
        .collect();
        Self {
            root,
            input,
            executable,
            authored,
        }
    }

    /// Effect-free validation must succeed without creating runtime output directories.
    pub(crate) fn check(&self) {
        let output = Command::new(self.executable)
            .arg("--workflow-check")
            .arg(&self.input)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!self.root.path().join("results").exists());
        assert!(!self.root.path().join("work").exists());
        self.assert_input_unchanged();
    }

    /// Starts the captured model-linked engine and returns its socket/storage handle.
    pub(crate) fn start(&self) -> RunHandle {
        let output = Command::new(self.executable)
            .arg("--workflow-start")
            .arg(&self.input)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "startup failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap()
    }

    /// No numerical implementation may rewrite the scientific inputs or graph.
    pub(crate) fn assert_input_unchanged(&self) {
        for (path, bytes) in &self.authored {
            assert_eq!(
                &fs::read(path).unwrap(),
                bytes,
                "changed authored input: {path:?}"
            );
        }
    }
}

/// Waits for a bounded terminal outcome; durable status is read only after socket loss.
pub(crate) fn wait(handle: &RunHandle) -> Status {
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        let status = handle
            .client()
            .and_then(|client| client.status())
            .unwrap_or_else(|_| {
                serde_json::from_slice(
                    &fs::read(handle.workspace.join("records/status.json")).unwrap(),
                )
                .unwrap()
            });
        if status.outcome.terminal() {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = handle.client().and_then(|client| client.cancel());
            panic!("coexistence fixture exceeded its bounded completion deadline: {status:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Lists only integrity-checked recording selections from the committed run manifest.
pub(crate) fn recordings(handle: &RunHandle) -> Vec<ArtifactSet> {
    let archive = scientific_workflow::open_run(&handle.storage, &handle.run_id).unwrap();
    archive
        .manifest()
        .artifacts
        .keys()
        .filter_map(|key| key.strip_suffix("/metadata.json"))
        .map(|prefix| ArtifactSet::new(archive.clone(), prefix).unwrap())
        .collect()
}

/// Decodes verified recording metadata without assuming local storage paths.
pub(crate) fn metadata(recording: &ArtifactSet) -> Value {
    serde_json::from_reader(recording.reader("metadata.json").unwrap()).unwrap()
}

/// Reads an entire vector stream, including chunk integrity checks and its scientific times.
pub(crate) fn values(recording: &ArtifactSet) -> Vec<(u64, Vec<f64>)> {
    let decoders = JsonPayloadDecoderRegistry::new()
        .with_json_field::<Vec<f64>>("values")
        .unwrap();
    let series = StoredStateSeriesReader::from_artifacts(recording.clone(), decoders)
        .unwrap()
        .read_stream_as_state_series("values")
        .unwrap();
    series
        .iter()
        .map(|state| {
            (
                state.time().iteration(),
                state.payload::<Vec<f64>>("values").unwrap().clone(),
            )
        })
        .collect()
}

/// Reads the final scalar reduction through the same codec for native or staged producers.
pub(crate) fn total(recording: &ArtifactSet) -> f64 {
    let decoders = JsonPayloadDecoderRegistry::new()
        .with_json_field::<f64>("total")
        .unwrap();
    let state = StoredStateSeriesReader::from_artifacts(recording.clone(), decoders)
        .unwrap()
        .read_latest_state_from_stream("total")
        .unwrap();
    *state.payload::<f64>("total").unwrap()
}
