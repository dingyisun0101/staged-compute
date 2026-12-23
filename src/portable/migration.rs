//! A migration is directional. The source supplies ordinary v2 checkpoints
//! from a trusted reference run. Only the destination executes during replay.
use super::{CheckpointSchema, codec::Destination, format::name, schema::validate};
use crate::{Checkpoint, Device, Error, Result, Run};
use std::ops::Range;

/// Sampling semantics declared by the operation owner. Compute compares the
/// full record exactly. The owner validates the sampling law and placement.
#[derive(Clone, Copy, Debug)]
pub enum MigrationSampling<'a> {
    /// No random draws occur during continuation.
    Deterministic,
    /// Canonical indexed mapping and transform record, including resolved seeds.
    Indexed(&'a str),
}

/// An opt-in portable schema with an explicit bitwise continuation contract.
/// Exports retain the actual provider and device. Ordinary imports still
/// require both to match. Use [Self::qualify_from] to verify another source.
pub struct MigrationSchema<'a> {
    schema: &'a CheckpointSchema,
    contract: Vec<u8>,
    device: Device,
    header: Vec<u8>,
}

/// A source and destination qualified for this model and these fixed inputs.
/// This capability is bound to the prepared destination. Requalify after
/// rebuilding the destination or changing its numerical environment.
pub struct VerifiedMigration<'a> {
    schema: &'a CheckpointSchema,
    source_header: Vec<u8>,
    fixed: Vec<(Range<usize>, Vec<u8>)>,
}

impl CheckpointSchema {
    /// Declare exact continuation semantics for this complete schema.
    /// The numerical identity must cover immutable model parameters,
    /// precision, arithmetic conventions and the supported environment.
    /// Current migrations require one device class for the entire plan.
    pub fn bitwise_migration(
        &self,
        numerical: &str,
        sampling: MigrationSampling<'_>,
    ) -> Result<MigrationSchema<'_>> {
        validate(numerical)?;
        let mut contract = Vec::new();
        name(&mut contract, numerical)?;
        match sampling {
            MigrationSampling::Deterministic => contract.push(b'D'),
            MigrationSampling::Indexed(record) => {
                if record.trim().is_empty() {
                    return Err(Error::CheckpointSchema("missing indexed sampling record"));
                }
                contract.push(b'I');
                name(&mut contract, record)?;
            }
        }
        let instructions = self.plan.instructions();
        let device = instructions
            .first()
            .ok_or(Error::CheckpointSchema("migration needs a transition"))?
            .device();
        if instructions.iter().any(|op| op.device() != device) {
            return Err(Error::CheckpointSchema("mixed device checkpoint"));
        }
        validate(self.plan.provider())?;
        let header = self.header(Some((&contract, device, self.plan.provider())))?;
        Ok(MigrationSchema {
            schema: self,
            contract,
            device,
            header,
        })
    }
}

impl<'a> MigrationSchema<'a> {
    /// Actual device class and provider selected for this preparation.
    /// Operation owners can check sampler restrictions against this identity.
    pub fn provider(&self) -> (Device, &'static str) {
        (self.device, self.schema.plan.provider())
    }

    /// Write a v2 archive with the actual source identity and declared contracts.
    pub fn export(&self, saved: &Checkpoint) -> Result<Vec<u8>> {
        self.schema.encode(saved, self.header.clone())
    }

    /// Import on the original provider and device without changing the contract.
    pub fn import(&self, bytes: &[u8]) -> Result<Checkpoint> {
        self.schema
            .decode(self.schema.checked_body(bytes, &self.header)?)
    }

    /// Replay a trusted source trajectory on a disposable destination run.
    /// Each check gives a positive step count since the previous boundary and
    /// the expected source archive there. The caller supplies the work budget.
    /// Use representative cases and batches that exercise the actual kernels.
    /// A match covers these comparisons, not every possible future trajectory.
    pub fn qualify_from(
        &self,
        source: (Device, &str),
        start: &[u8],
        checks: &[(u64, &[u8])],
    ) -> Result<VerifiedMigration<'a>> {
        validate(source.1)?;
        if source == self.provider() {
            return Err(Error::CheckpointSchema(
                "use ordinary import for the same provider",
            ));
        }
        if checks.is_empty() || checks.iter().any(|(n, _)| *n == 0) {
            return Err(Error::CheckpointSchema("missing positive migration trial"));
        }
        let header = self
            .schema
            .header(Some((&self.contract, source.0, source.1)))?;
        let body = self.schema.checked_body(start, &header)?;
        let initial = self.schema.decode(body)?;
        // Check every boundary before starting a private trial. No archive
        // count is ever used as an execution request.
        let mut step = initial.completed_steps();
        let mut boundaries = Vec::with_capacity(checks.len());
        for &(n, archive) in checks {
            step = step.checked_add(n).ok_or(Error::StepOverflow)?;
            let expected = self.schema.checked_body(archive, &header)?;
            if !expected.starts_with(&step.to_le_bytes()) {
                return Err(Error::IncompatibleCheckpoint);
            }
            boundaries.push((n, expected));
        }
        let mut trial = initial.into_run()?;
        self.compare(&trial, body)?;
        for (n, expected) in boundaries {
            trial.execute_steps(n)?;
            self.compare(&trial, expected)?;
        }

        // Pin each immutable input exactly. This includes a bound seed or
        // coupling even when its numeric type and shape would still match.
        let mut fixed = Vec::new();
        let mut offset = size_of::<u64>();
        for entry in self.schema.entries.values() {
            let range = offset..offset + entry.bytes;
            offset = range.end;
            if let Destination::Field(slot) = entry.destination
                && !self
                    .schema
                    .plan
                    .inner
                    .publications
                    .iter()
                    .any(|&(i, _)| i == slot)
            {
                fixed.push((range.clone(), body[range].to_vec()));
            }
        }
        Ok(VerifiedMigration {
            schema: self.schema,
            source_header: header,
            fixed,
        })
    }

    /// Compare all payload bits, including the counter, state, fixed inputs
    /// and retained initial measurements. Only placement metadata may differ.
    fn compare(&self, trial: &Run, expected: &[u8]) -> Result<()> {
        let actual = self.export(&trial.checkpoint()?)?;
        if self.schema.checked_body(&actual, &self.header)? != expected {
            return Err(Error::MigrationMismatch {
                completed_steps: trial.completed_steps(),
            });
        }
        Ok(())
    }
}

impl VerifiedMigration<'_> {
    /// Validate an archive from the qualified source and return a destination
    /// checkpoint at the original completed step. No trial state is published.
    pub fn import(&self, archive: &[u8]) -> Result<Checkpoint> {
        let body = self.schema.checked_body(archive, &self.source_header)?;
        if self
            .fixed
            .iter()
            .any(|(range, value)| &body[range.clone()] != value.as_slice())
        {
            return Err(Error::IncompatibleCheckpoint);
        }
        self.schema.decode(body)
    }
}
