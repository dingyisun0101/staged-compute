//! Real native-only execution, with no staged dependency or backend initialization.

#[path = "../../support/workflow.rs"]
mod support;

use scientific_workflow::client::Outcome;
use serde_json::json;
use support::{Project, metadata, recordings, total, values, wait};

#[test]
fn native_workflow_runs_and_exchanges_verified_results_without_staged() {
    let project = Project::new(
        env!("CARGO_BIN_EXE_native-workflow-fixture"),
        json!({
            "prepare":{"tasks":[{"simulation":"native-source","run_until":{"iteration":2},
                "record":{"values":{"at":["initial","final"]}},"timeout_ms":15000}]},
            "analyze":{"after":["prepare"],"tasks":[{"simulation":"native-analysis",
                "run_until":{"iteration":1},"record":{"total":{"at":["initial","final"]}},
                "timeout_ms":15000}]}
        }),
        json!({
            "native-source":{"initial_conditions":[0.0,-2.0,7.0]},
            "native-analysis":{"source_phase":"prepare","source_model":"native-source"}
        }),
        "auto",
    );
    project.check();
    let handle = project.start();
    let status = wait(&handle);
    assert_eq!(status.outcome, Outcome::Completed, "{status:?}");
    let results = recordings(&handle);
    assert_eq!(results.len(), 2);
    for result in results {
        let metadata = metadata(&result);
        assert_eq!(metadata["status"]["state"], "complete");
        let workflow = &metadata["user_metadata"]["workflow"];
        assert!(workflow["compute"]["environment"].is_null());
        assert!(
            !metadata["terminal_metadata"]["compute"]["allocations"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        match workflow["execution_unit"].as_str().unwrap() {
            "native-source" => assert_eq!(
                values(&result),
                vec![(0, vec![0.0, -2.0, 7.0]), (2, vec![2.0, 0.0, 9.0])]
            ),
            "native-analysis" => assert_eq!(total(&result), 11.0),
            model => panic!("unexpected numerical model: {model}"),
        }
    }
    project.assert_input_unchanged();
}
