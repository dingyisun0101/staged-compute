# staged-compute

This branch implements the [standalone compute foundation](docs/IMPLEMENTATION-PLAN.md#first-standalone-compute-consumer). The public crate and independent consumer use Rust 2024 and the standard library. The project pins Rust 1.100.1 for development.

- [Compute contract](docs/CONTRACT.md)
- [Suite architecture](docs/STAGED-SUITE-ARCHITECTURE.md)
- [Implementation and qualification plan](docs/IMPLEMENTATION-PLAN.md)
- [Original compute source and historical checks](legacy/README.md)

The legacy workspace is excluded from the active build. Consult it for individual routines and verification fixtures under the reuse rules in the architecture. Historical results apply only to their recorded revisions.
