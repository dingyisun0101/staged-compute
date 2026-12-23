//! Portable checkpoints use stable logical keys. Only export and import
//! need this mapping. Ordinary runs and local checkpoints do not consult it.
mod codec;
mod format;
mod migration;
mod schema;

pub use migration::{MigrationSampling, MigrationSchema, VerifiedMigration};
pub use schema::CheckpointSchema;
