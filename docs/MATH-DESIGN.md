# staged-math design

This document describes the proposed mathematical interface for the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). The Rust sketches illustrate the contract. The acceptance checks apply to the future implementation.

## Defining mathematical values

### M01 · Evaluate derived expressions against current state by default

A derived expression reads the input versions in effect at its point of use. A caller can instead retain the initial result by adding `.at_initialization()` before `.finish()?`. Each run then evaluates the definition against its own initial inputs and keeps that result as the run advances. Restoring a checkpoint preserves the original initial result.

```rust
let y = (&x)
    .result_in(NewObject)
    .scalar_addition(&real!(1))
    .finish()?;

let y_initial = (&x)
    .result_in(NewObject)
    .scalar_addition(&real!(1))
    .at_initialization()
    .finish()?;
```

Both results have independent identities. The evaluation rule determines which versions they read. A live definition permits caching while its dependencies remain unchanged. Declaring the expression performs no numerical work.

**Check** · Start with x = 2 and advance it to 10 before the first observation. Verify that y is 11 and y_initial is 3, including after checkpoint restoration. Instantiate the same plan with x = 5 and verify that the new run retains 6.

### M02 · Encode mathematical domains in public Rust types

`Scalar<Real>` and `Scalar<Integer>` are distinct Rust types. Apply the same domain parameter to mathematical collections. Operation signatures express admissible domains and result domains. Reject domain mismatches at compile time wherever the types establish them.

Preparation resolves the numerical representation of each unbound value under its declared constraints. For example, two declarations of type `Scalar<Real>` can bind to different floating-point widths. Math supplies the resolved structural and kernel requirements to [compute](COMPUTE-DESIGN.md). An operand's domain alone cannot establish numerical compatibility.

**Check** · Verify that an operation restricted to real operands rejects a complex argument at compile time. Prepare separate real declarations with different supported width requirements and verify that each retains its requested width.

### M03 · Require explicit conversions

The suite never inserts a type cast. This includes exact widening, signedness changes, narrowing and canonical mathematical inclusions.

| Method | Effect |
| --- | --- |
| `select_representation(...)` | Set the selection policy for the first binding of an unbound value. |
| `into_domain::<D>()` | Convert the expression's value to mathematical domain `D`. |
| `into_representation::<R>()` | Convert the expression's value to numerical representation `R` within its domain. |

To add an integer to a real, explicitly convert the integer to `Real` first. Both operations can share one chain.

```rust
let x = Scalar::<Real>::declare()?;
let n = Scalar::<Integer>::declare()?;

let y = (&n)
    .result_in(NewObject)
    .into_domain::<Real>()
    .scalar_addition(&x)
    .finish()?;
```

If `x` is bound to `f32`, creating an `f64` result requires a representation conversion. Both values still belong to `Real`.

```rust
let x_wide = (&x)
    .result_in(NewObject)
    .into_representation::<f64>()
    .finish()?;
```

Both `into_*` methods consume the expression builder. The borrowed sources `n` and `x` keep their original types and values. Any permitted information loss requires separate, explicit authorization.

| Situation | Required behavior |
| --- | --- |
| Unbound `real!(1)` | Bind directly to an eligible real representation during preparation. |
| Typed `f32` input for a bound `f64` slot | Reject the mismatch unless the caller explicitly converts the input. |
| Addition of bound `f32` and `f64` values | Require an explicit conversion even if every input value is exactly representable at the wider width. |
| A provider requires a different operand or accumulator type | Exclude that implementation unless the program explicitly specifies the conversion. |
| Device transfer, layout change or checkpoint restoration | Preserve the bound type. Reject incompatible bindings. |

Reject incompatible types at the earliest point where the mismatch is known. The compiler may fuse a declared conversion into a consumer when the conversion's checks, result and failure behavior are preserved. The logical conversion remains visible in the plan.

**Check** · Reject direct integer and real addition, implicit `f32` to `f64` widening and implicit narrowing under every selection policy. Verify that explicit widening preserves the value and leaves the source bound to `f32`. Verify that the explicit inclusion succeeds for 42 and rejects 16,777,217 when exact representation in `f32` is required. Compare fused and separate paths for both outcomes.
