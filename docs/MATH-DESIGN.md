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

The suite never inserts a type cast. This includes exact widening, signedness changes, narrowing and canonical mathematical inclusions. A caller adding an integer to a real must first request the inclusion.

```rust
let x = Scalar::<Real>::declare()?;
let n = Scalar::<Integer>::declare()?;

let n_real = (&n)
    .result_in(NewObject)
    .embed_into::<Real>()
    .finish()?;

let y = (&x)
    .result_in(NewObject)
    .scalar_addition(&n_real)
    .finish()?;
```

The inclusion declares a new result. It leaves n unchanged and grants no permission to round an unrepresentable integer or change the bound width of x. A conversion that can lose information must state the permitted loss explicitly.

| Situation | Required behavior |
| --- | --- |
| Unbound `real!(1)` | Bind directly to an eligible real representation during preparation. |
| Typed `f32` input for a bound `f64` slot | Reject the mismatch unless the caller explicitly converts the input. |
| Addition of bound `f32` and `f64` values | Require an explicit conversion even if every input value is exactly representable at the wider width. |
| A provider requires a different operand or accumulator type | Exclude that implementation unless the program explicitly specifies the conversion. |
| Device transfer, layout change or checkpoint restoration | Preserve the bound type. Reject incompatible bindings. |

Reject incompatible types at the earliest point where the mismatch is known. The compiler may fuse a declared conversion into a consumer when the conversion's checks, result and failure behavior are preserved. The logical conversion remains visible in the plan.

**Check** · Reject direct integer and real addition, implicit `f32` to `f64` widening and implicit narrowing under every selection policy. Verify that the explicit inclusion succeeds for 42 and rejects 16,777,217 when exact representation in `f32` is required. Compare fused and separate paths for both outcomes.
