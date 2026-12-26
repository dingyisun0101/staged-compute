//! Opt-in identity mapping for one immutable preparation.
use super::codec::{self, Codec, Destination};
use crate::{Element, Error, Field, Measurement, Plan, Result};
use std::collections::BTreeMap;

/// One logical value. The index is private to the current preparation.
pub(super) struct Entry {
    pub(super) destination: Destination,
    pub(super) codec: Codec,
    pub(super) shape: Vec<usize>,
    pub(super) bytes: usize,
}

/// Associate every input field and retained initial value with a stable key.
/// Use the same keys in each process. Registration order has no significance.
/// The model owner must version captured constants, numerical rules, and other
/// semantics opaque to compute. See [Plan::checkpoint_schema].
///
/// ```
/// use staged_compute::{ExecutionContext, Field, Inputs, Program, Transition};
/// let manifest = staged_compute::Precision::Double.prepare(|m|m);
/// let mut x = manifest.field(staged_compute::Counter, [1])?;
/// let step = manifest.ordered(&mut x, |mut state| {
///     state.update("increment", |old, next| { next[0] = old[0] + 1; Ok(()) })
/// })?;
/// let program = manifest.program().transition(step);
/// let context = ExecutionContext::declare();
/// let plan = program.prepare(&context)?;
/// let mut inputs = Inputs::new();
/// inputs.bind(&x, [3])?;
/// let mut run = plan.instantiate(inputs)?;
/// run.execute_steps(5)?;
/// let mut schema = plan.checkpoint_schema("counter", 1)?;
/// schema.field("count", &x)?;
/// let bytes = schema.export(&run.checkpoint()?)?;
///
/// let prepared_again = program.prepare(&context)?;
/// let mut destination = prepared_again.checkpoint_schema("counter", 1)?;
/// destination.field("count", &x)?;
/// let mut resumed = destination.import(&bytes)?.into_run()?;
/// resumed.execute()?;
/// assert_eq!(resumed.observe(&x)?, [9]);
/// assert_eq!(resumed.completed_steps(), 6);
/// # Ok::<(), staged_compute::Error>(())
/// ```
pub struct CheckpointSchema {
    pub(super) plan: Plan,
    pub(super) model: String,
    pub(super) revision: u64,
    pub(super) entries: BTreeMap<String, Entry>,
}

/// Keys are exact UTF-8 names within one model revision.
pub(super) fn validate(name: &str) -> Result<()> {
    if name.is_empty() || name.trim() != name || name.chars().any(char::is_control) {
        return Err(Error::CheckpointSchema("invalid checkpoint name"));
    }
    Ok(())
}

impl Plan {
    /// Opt in to portable snapshots for one versioned model. Change the
    /// revision whenever a change to opaque parameters, kernels, sampling or
    /// numerical configuration would invalidate continued execution.
    pub fn checkpoint_schema(&self, model: &str, revision: u64) -> Result<CheckpointSchema> {
        validate(model)?;
        Ok(CheckpointSchema {
            plan: self.clone(),
            model: model.to_owned(),
            revision,
            entries: BTreeMap::new(),
        })
    }
}

impl CheckpointSchema {
    /// Register a state field or read-only binding. Its exact ordered extents,
    /// role and element type are checked again when importing an archive.
    pub fn field<T: Element>(&mut self, key: &str, field: &Field<T>) -> Result<()> {
        let destination = Destination::Field(self.plan.slot(field).ok_or(Error::UnknownField)?);
        self.insert(
            key,
            Entry {
                destination,
                codec: codec::select::<T>(destination)?,
                shape: field.shape().to_vec(),
                bytes: field.desc.bytes,
            },
        )
    }

    /// Register a retained initialization result. Live measurements have no
    /// historical payload and cannot be registered here.
    pub fn initial<R: Clone + Send + Sync + 'static>(
        &mut self,
        key: &str,
        measurement: &Measurement<R>,
    ) -> Result<()> {
        let index = self
            .plan
            .inner
            .retained
            .get(measurement.id())
            .and_then(|r| r.snapshot)
            .ok_or(Error::NotRetained)?;
        let destination = Destination::Initial(index);
        let codec = codec::select::<R>(destination)?;
        let bytes = measurement.payload_bytes();
        let shape = if codec.vector {
            vec![bytes / codec.width]
        } else {
            Vec::new()
        };
        self.insert(
            key,
            Entry {
                destination,
                codec,
                shape,
                bytes,
            },
        )
    }

    /// Reject duplicate keys and aliases without modifying prior registrations.
    fn insert(&mut self, key: &str, entry: Entry) -> Result<()> {
        validate(key)?;
        if self.entries.contains_key(key)
            || self
                .entries
                .values()
                .any(|e| e.destination == entry.destination)
        {
            return Err(Error::CheckpointSchema(
                "duplicate checkpoint key or declaration",
            ));
        }
        self.entries.insert(key.to_owned(), entry);
        Ok(())
    }
}
