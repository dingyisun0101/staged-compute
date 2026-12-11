//! Standalone Workflow executable containing only native numerical models.

use native_workflow_fixture as _;

fn main() {
    if let Err(error) = scientific_workflow::run(std::path::Path::new(".")) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
