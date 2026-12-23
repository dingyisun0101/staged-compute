# staged-physics design

This document describes the proposed physical interface for the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). P01–P03 cover physical quantities and dimensional conventions. The Rust sketches illustrate the contract. The checks are acceptance criteria for the future implementation.

## Declaring physical state

### P01 · Compose state from independent physical quantities

A physical quantity gives a [mathematical object](MATH-DESIGN.md) a physical role and admissibility rules. Declare only the quantities a calculation needs. Reuse axis declarations to identify corresponding entries across quantities.

```rust
let particles = Axis::with_length(100)?;
let components = Axis::with_length(3)?;

let positions = Position::declare(&particles, &components)?;
let velocities = Velocity::declare(&particles, &components)?;
let masses = Mass::declare(&particles)?;
```

Here positions and velocities each wrap a separate `Tensor<Real>` with the same two axes. Masses wrap a `Vector<Real>` on the particle axis. The shared axes establish correspondence. The physical roles determine which quantities a law can accept.

A law declares its required inputs and their relationships. An optional collection such as `Particles` can group quantities and enforce collective invariants while preserving their underlying identities. Grouping creates no duplicate numerical state. A standalone law remains usable without a particle collection, integrator or complete simulation.

**Check** · Evaluate a spring law from its parameters and a separation alone. Compare a calculation using independently declared quantities with the same calculation through a collection. Verify shared identities and reject an unrelated particle axis of equal length unless explicitly aligned.

### P02 · Check physical dimensions and support dimensionless models

In `Dimensional` mode, physics checks the dimensions of physical relationships. For example, velocity times elapsed time has dimension length. A proposed displacement with dimension length divided by time fails that check. Dimensionless quantities such as strain are valid within a dimensional model.

The application supplies consistent unit scales. Dimensional checks alone cannot detect a mixture of metres and centimetres. Physics performs no automatic unit conversion.

In `Dimensionless` mode, the application supplies values already expressed in its chosen dimensionless convention. Physics skips dimensional algebra and performs no automatic rescaling. The same laws and numerical implementations can serve both modes.

| Rule | `Dimensional` | `Dimensionless` |
| --- | --- | --- |
| Check physical dimensions | Yes | No |
| Enforce physical roles and admissibility | Yes | Yes |
| Enforce mathematical domains and axis identity | Yes | Yes |
| Require explicit type conversions | Yes | Yes |

**Check** · In dimensional mode, accept a displacement computed as velocity times elapsed time and reject a dimensionally inconsistent expression. In dimensionless mode, verify that a law receives the supplied scaled values unchanged. In both modes, reject a wrong physical role, an unaligned axis and an implicit cast.

### P03 · Select one dimensional mode per model

The application chooses the mode when declaring a model. Each model carries its own choice, so independent models can use different conventions in the same process.

```rust
let physical = Model::declare(Dimensional)?;
let reduced = Model::declare(Dimensionless)?;
```

All components of a model follow its convention. A subsystem cannot override it. A reusable law can describe its dimensional requirements independently of the model that later composes it. Resolve the model's mode before numerical execution so kernels need no per-element mode switch.

**Check** · Prepare two models using the same law definition and different modes. Verify that the validation result for each is independent of preparation order. Reject a conflicting subsystem override. Confirm that a dimensionless quantity inside a dimensional model leaves dimensional checks active for the rest of that model.
