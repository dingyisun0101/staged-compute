//! Canonical binary format. Build the expected header from the receiving
//! plan so no archive-supplied count or length can drive an allocation.
use super::{
    CheckpointSchema,
    codec::{Destination, Value},
};
use crate::{Checkpoint, Device, Error, Result};
use std::{any::Any, sync::Arc};

const MAGIC: &[u8] = b"staged-compute/checkpoint/v1\0";
const MIGRATION: &[u8] = b"staged-compute/checkpoint/v2\0";
const TRAILER: usize = size_of::<u32>();
const STEPS: usize = size_of::<u64>();

/// CRC-32/ISO-HDLC detects accidental transfer or storage damage.
fn checksum(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0_u32; 256];
        let mut i = 0_u32;
        while i < 256 {
            let mut x = i;
            let mut bit = 0;
            while bit < 8 {
                x = if x & 1 == 0 {
                    x >> 1
                } else {
                    (x >> 1) ^ 0xedb8_8320
                };
                bit += 1;
            }
            table[i as usize] = x;
            i += 1;
        }
        table
    };
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc = (crc >> 8) ^ TABLE[usize::from(crc.to_le_bytes()[0] ^ byte)];
    }
    !crc
}

/// Lengths and coordinates have a fixed width regardless of host layout.
fn number(out: &mut Vec<u8>, n: usize) -> Result<()> {
    out.extend_from_slice(
        &u64::try_from(n)
            .map_err(|_| Error::SizeOverflow)?
            .to_le_bytes(),
    );
    Ok(())
}

pub(super) fn name(out: &mut Vec<u8>, value: &str) -> Result<()> {
    number(out, value.len())?;
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

fn operations(out: &mut Vec<u8>, labels: &[&str]) -> Result<()> {
    number(out, labels.len())?;
    for label in labels {
        name(out, label)?;
    }
    Ok(())
}

impl CheckpointSchema {
    /// Express dependencies in terms of named fields and logical writes.
    /// Host addresses, preparation slots and workspace assignments never
    /// enter the record. A reversed input or a changed read version matters.
    pub(super) fn header(&self, migration: Option<(&[u8], Device, &str)>) -> Result<Vec<u8>> {
        self.describe(migration, self.plan.provider())
    }

    /// Use the same sorted field identities and logical instruction versions
    /// for both comparison and serialization.
    fn describe(
        &self,
        migration: Option<(&[u8], Device, &str)>,
        provider: &str,
    ) -> Result<Vec<u8>> {
        let p = &self.plan.inner;
        if self.entries.len() != p.fields.len() + p.initializers.len() {
            return Err(Error::CheckpointSchema(
                "missing field or initial observation",
            ));
        }
        let (mut out, provider) = match migration {
            None => (MAGIC.to_vec(), provider),
            Some((contract, _, provider)) => {
                let mut out = MIGRATION.to_vec();
                out.extend_from_slice(contract);
                (out, provider)
            }
        };
        name(&mut out, &self.model)?;
        out.extend_from_slice(&self.revision.to_le_bytes());
        name(&mut out, provider)?;
        number(&mut out, self.entries.len())?;
        // Stable ordinals come from keys sorted by UTF-8 bytes, independent
        // of field registration or lookup order within a plan.
        let mut versions = vec![(0, 0); p.fields.len()];
        for (ordinal, entry) in self.entries.values().enumerate() {
            if let Destination::Field(slot) = entry.destination {
                versions[slot] = (ordinal, 0);
            }
        }
        for (key, entry) in &self.entries {
            name(&mut out, key)?;
            name(&mut out, entry.codec.tag)?;
            number(&mut out, entry.shape.len())?;
            for &extent in &entry.shape {
                number(&mut out, extent)?;
            }
            match entry.destination {
                Destination::Field(slot) => {
                    let state = p.publications.iter().any(|&(i, _)| i == slot);
                    out.push(if state { b'S' } else { b'R' });
                }
                Destination::Initial(index) => {
                    out.push(b'I');
                    let retained = &p.retained[&p.initializers[index].0];
                    operations(&mut out, &retained.operations)?;
                    number(&mut out, retained.slots.len())?;
                    for &input in &retained.slots {
                        number(&mut out, versions[input].0)?;
                    }
                }
            }
        }
        number(&mut out, p.instructions.len())?;
        for (i, op) in p.instructions.iter().enumerate() {
            out.push(
                match migration.map_or(op.device(), |(_, device, _)| device) {
                    crate::Cpu => b'C',
                    crate::Gpu => b'G',
                    crate::Mixed => b'M',
                },
            );
            name(&mut out, op.name())?;
            operations(&mut out, op.operations())?;
            number(&mut out, op.reads().len())?;
            for &slot in op.reads() {
                let (key, write) = versions[slot];
                number(&mut out, key)?;
                number(&mut out, write)?;
            }
            number(&mut out, op.targets().len())?;
            for &slot in op.targets() {
                let key = versions[slot].0;
                number(&mut out, key)?;
                versions.push((key, i + 1));
            }
        }
        Ok(out)
    }

    /// Exact size of all values and the fixed-width counter and checksum.
    fn body_size(&self) -> Result<usize> {
        self.entries.values().try_fold(STEPS + TRAILER, |n, entry| {
            n.checked_add(entry.bytes).ok_or(Error::SizeOverflow)
        })
    }

    /// Encode a checkpoint of this preparation. The caller owns the returned
    /// bytes and decides when and where to persist them.
    pub fn export(&self, saved: &Checkpoint) -> Result<Vec<u8>> {
        self.encode(saved, self.header(None)?)
    }

    /// Only an internally constructed header may describe this payload.
    pub(super) fn encode(&self, saved: &Checkpoint, mut out: Vec<u8>) -> Result<Vec<u8>> {
        if !Arc::ptr_eq(&saved.plan.inner, &self.plan.inner) {
            return Err(Error::IncompatibleCheckpoint);
        }
        out.try_reserve_exact(self.body_size()?)
            .map_err(|_| Error::AllocationFailed)?;
        out.extend_from_slice(&saved.completed.to_le_bytes());
        for entry in self.entries.values() {
            let value: &dyn Any = match entry.destination {
                Destination::Field(index) => saved.fields[index].as_ref(),
                Destination::Initial(index) => saved.initial[index].as_ref(),
            };
            let start = out.len();
            (entry.codec.encode)(value, &mut out)?;
            if out.len() - start != entry.bytes {
                return Err(Error::IncompatibleCheckpoint);
            }
        }
        out.extend_from_slice(&checksum(&out).to_le_bytes());
        Ok(out)
    }

    /// Validate an entire record before publishing a local checkpoint of the
    /// destination plan. Consume it with [Checkpoint::into_run] or pass it to
    /// [crate::Run::restore]. The checksum detects accidents. Use trusted records.
    pub fn import(&self, bytes: &[u8]) -> Result<Checkpoint> {
        self.decode(self.checked_body(bytes, &self.header(None)?)?)
    }

    /// Validate a v1 checkpoint against its own plan, including provider and
    /// checksum. Return a comparison-only key for exact equality across
    /// providers on the same device class. The key includes the model, schema,
    /// operation order, step count, every field and initial observation.
    ///
    /// The key cannot be imported. Equality does not qualify continuation on
    /// another provider. Use [Self::bitwise_migration] for that purpose.
    pub fn comparison_key(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let body = self.checked_body(bytes, &self.header(None)?)?;
        self.decode(body)?;
        let mut key = self.describe(None, "")?;
        key.drain(..MAGIC.len());
        key.try_reserve_exact(body.len())
            .map_err(|_| Error::AllocationFailed)?;
        key.extend_from_slice(body);
        Ok(key)
    }

    /// Validate a record against a locally built header before any decoding.
    pub(super) fn checked_body<'b>(&self, bytes: &'b [u8], header: &[u8]) -> Result<&'b [u8]> {
        let body = bytes
            .strip_prefix(header)
            .ok_or(Error::IncompatibleCheckpoint)?;
        if body.len() != self.body_size()? {
            return Err(Error::InvalidCheckpoint);
        }
        let (data, crc) = bytes.split_at(bytes.len() - TRAILER);
        if crc != checksum(data).to_le_bytes() {
            return Err(Error::InvalidCheckpoint);
        }
        Ok(&body[..body.len() - TRAILER])
    }

    /// Split only a complete checked body, using widths from local declarations.
    pub(super) fn decode(&self, body: &[u8]) -> Result<Checkpoint> {
        let (steps, mut remaining) = body.split_at(STEPS);
        let completed = u64::from_le_bytes(steps.try_into().map_err(|_| Error::InvalidCheckpoint)?);
        let mut fields: Vec<_> = (0..self.plan.input_count()).map(|_| None).collect();
        let mut initial = vec![None; self.plan.inner.initializers.len()];
        for entry in self.entries.values() {
            let (payload, rest) = remaining.split_at(entry.bytes);
            remaining = rest;
            match (
                entry.destination,
                (entry.codec.decode)(payload, entry.destination)?,
            ) {
                (Destination::Field(i), Value::Field(v)) => fields[i] = Some(v),
                (Destination::Initial(i), Value::Initial(v)) => initial[i] = Some(v),
                _ => return Err(Error::InvalidCheckpoint),
            }
        }
        Ok(Checkpoint {
            plan: self.plan.clone(),
            fields: fields
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or(Error::InvalidCheckpoint)?,
            initial: initial
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or(Error::InvalidCheckpoint)?,
            completed,
        })
    }
}

#[cfg(test)]
#[test]
fn crc_check_value() {
    assert_eq!(checksum(b"123456789"), 0xcbf4_3926);
}
