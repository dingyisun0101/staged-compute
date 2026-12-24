use crate::{Device, Scope};
use std::{error, fmt};

/// A declaration, preparation or run result.
pub type Result<T> = std::result::Result<T, Error>;

/// Checked failures in planning and execution. Execution errors preserve their original cause.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The logical size or the required storage size is not representable.
    SizeOverflow,
    /// A binding has different ordered extents from its declaration.
    ShapeMismatch,
    /// The data length differs from the declared element count.
    LengthMismatch,
    /// The collection already supplies this identity.
    DuplicateBinding,
    /// The plan needs a declaration the collection did not supply.
    MissingBinding {
        /// Position of the missing field in the prepared input list.
        slot: usize,
    },
    /// An observation depends on an identity absent from this run.
    UnknownField,
    /// An initial measurement was not retained during preparation.
    NotRetained,
    /// A transition must declare at least one output.
    EmptyTransition,
    /// Two simultaneous updates publish to the same identity.
    ConflictingWrites,
    /// Coupled outputs require write handles from a single declaration.
    DifferentTransitions,
    /// Two different devices were required for the same operation.
    ConflictingRequirements {
        /// First source of a mandatory choice.
        first: Scope,
        /// Incompatible second source.
        second: Scope,
    },
    /// More than one alternative used the same selection key.
    DuplicateAlternative,
    /// A sweep must contain at least one workload.
    EmptySweep,
    /// The expected number of steps in a workload must be positive.
    ZeroSweepSteps,
    /// The case uses a different list or order of alternative keys.
    InconsistentAlternatives,
    /// One case in a multi-case preparation failed.
    SweepCase {
        /// Zero-based index in the declared sweep.
        index: usize,
        /// The original failure at this case.
        cause: Box<Error>,
    },
    /// No enabled candidate matches the requested key.
    NoAlternative,
    /// All offered alternatives failed, in declaration order.
    RejectedAlternatives(Vec<Error>),
    /// Individually feasible preferences cannot all hold in a single alternative.
    ConflictingPreferences,
    /// A comparison needs complete estimates or matching representative workloads.
    MissingCostEvidence,
    /// Invalid profile identity, size grid, worker counts or shared serial reference.
    InvalidCostProfile,
    /// Fixtures for competing plans describe different workloads.
    IncompatibleFixtures,
    /// The calibration budget or environment identifier is invalid.
    InvalidCalibration,
    /// Completing all trials would exceed the step or elapsed-time budget.
    CalibrationBudgetExceeded,
    /// Another comparison is already using the same calibration session.
    CalibrationBusy,
    /// The timer could not distinguish a batch from zero elapsed time.
    CalibrationResolution,
    /// The selected provider cannot satisfy a mandatory device request.
    DeviceUnavailable {
        /// Source of the requirement.
        scope: Scope,
        /// Requested device.
        device: Device,
    },
    /// The per-run numerical storage budget is insufficient.
    MemoryLimit {
        /// Bytes for all fields, private buffers, workspaces and retained initial values.
        required: usize,
        /// Maximum admitted bytes.
        limit: usize,
    },
    /// Concurrent tables exceed one host scratch pool's reservation.
    ScratchLimit {
        /// Bytes for live tables together with the requested table.
        required: usize,
        /// Bytes reserved for the pool during preparation.
        limit: usize,
    },
    /// Provider dependencies or types do not match the declared operation.
    IncompatibleProvider,
    /// Provider initialization, synchronization or readback failed.
    Provider(String),
    /// Device state can no longer be trusted. Restore or replace this run.
    InvalidRun,
    /// The host could not reserve the requested workspace.
    AllocationFailed,
    /// The requested batch would overflow the completed-step counter.
    StepOverflow,
    /// A local checkpoint belongs to a different preparation or the portable
    /// contract differs from the expected model, provider or declared data.
    IncompatibleCheckpoint,
    /// A portable checkpoint schema is incomplete or inconsistent.
    CheckpointSchema(&'static str),
    /// The checkpoint bytes are truncated, malformed or damaged.
    InvalidCheckpoint,
    /// The destination could not reproduce a migration reference boundary.
    MigrationMismatch {
        /// Reference boundary whose full payload did not match.
        completed_steps: u64,
    },
    /// Consumer-defined validation failure.
    Kernel(&'static str),
    /// A host step or device batch failed. Check Run::is_valid before using state.
    Execution {
        /// Consumer-supplied operation label.
        operation: &'static str,
        /// Total number of completed steps at failure.
        completed_steps: u64,
        /// The original kernel error.
        cause: Box<Error>,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Execution {
                operation,
                completed_steps,
                cause,
            } => write!(
                f,
                "{operation} failed after {completed_steps} completed steps: {cause}"
            ),
            Self::SweepCase { index, cause } => write!(f, "sweep case {index}: {cause}"),
            Self::Kernel(message) => f.write_str(message),
            other => write!(f, "{other:?}"),
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Execution { cause, .. } => Some(cause.as_ref()),
            _ => None,
        }
    }
}
