# staged-math design

This document describes the proposed mathematical interface for the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). M01–M03 cover evaluation, domains and conversions. M04–M06 cover axes, mathematical roles and rank. The Rust sketches illustrate the contract. The acceptance checks apply to the future implementation.

## Implementation status

The [host math contract](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/docs/CONTRACT.md) covers live and initial expressions, exact conversions, independently typed declarations, axis permutations and checked roles. The [scalar checks](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/tests/scalars.rs) and [tensor checks](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/tests/tensors.rs) exercise the public API. The [example](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/examples/tensor.rs) aligns two instrument readings and updates one input.

The [first binding example](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/examples/representation.rs) offers a complete generic computation at two explicitly authorized widths. [Preparation](CONTRACT.md#choosing-among-explicit-alternatives) checks the memory grant, device requirements and preferences before choosing a typed specialization. The operation owner still supplies separate typed handles and recurring cost estimates for those specializations. The [precision checks](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/tests/representations.rs) verify that later inputs, conversions and checkpoints cannot change the choice.

The [real binding policy](https://github.com/dingyisun0101/staged-math/blob/992e56f3999632a5878d23edcee72b828093b391/src/binding.rs) separates scientific permission from available implementations. The current interface supports one policy for a group of real operands, with a typed program and handles for each available width.

**Open interface decision** · For one declaration with multiple admitted widths, Rust callers can branch once on the prepared width and use concrete inputs and outputs inside that branch, or keep one interface with width-tagged inputs and results at the host boundary. Both approaches preserve the original declaration identity, choose the width during preparation and keep width dispatch out of the numerical loop. Fixed-width callers retain their current types.

General scalar and tensor arithmetic currently runs on the host. The [paired workload qualification](IMPLEMENTATION-PLAN.md#backend-and-planner-qualification) covers the specified spring-chain operations and revisions only.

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

An unconstrained `Real` admits **f64 only**. Omitting selection and asking for `Automatic` give the same default. The caller must explicitly admit f32 before the planner may consider it, even when f64 exceeds the available memory. Naming f32 in a required or preferred request is explicit admission. A required width restricts the result to that width. A preference for f64 alone never grants permission to use f32.

The reason is numerical reproducibility. Adding 1 to 16,777,216 produces 16,777,217 at f64 and 16,777,216 at f32, even though both inputs are exact in each representation. Resource pressure must never introduce that change on its own. Scientific permission for both widths allows `Automatic` to optimize among them before the first binding. All subsequent changes require an explicit conversion.

**Check** · Verify that an operation restricted to real operands rejects a complex argument at compile time. Prepare separate real declarations with different supported width requirements and verify that each retains its requested width. Offer both widths under a grant that can hold only the f32 plan. Verify that default and automatic bindings fail and that explicit f32 permission admits the smaller plan.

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

## Organizing mathematical collections

### M04 · Match axes by declared identity

When an operation pairs entries along corresponding axes, the declarations must share those axes or the caller must supply an explicit alignment. Equal lengths, labels and names cannot establish shared identity. Reusing an axis declaration across modules preserves its identity.

```rust
let particles = Axis::with_length(100)?;
let timesteps = Axis::with_length(100)?;

let mass = Vector::<Real>::declare(&particles)?;
let charge = Vector::<Real>::declare(&particles)?;
let history = Vector::<Real>::declare(&timesteps)?;
```

`mass` and `charge` share the particle axis. Pairing either with `history` requires explicit alignment even though all three have the same ordered labels. Math validates the correspondence before execution. Any required reordering must be visible to the planner.

**Check** · Accept matching uses of the same axis declaration. Reject a separately declared axis with identical labels until a valid alignment is supplied. Use distinguishable entries to verify that an explicit permutation pairs the intended values.

### M05 · Share one tensor implementation across mathematical roles

`Tensor<D>` implements the ordered axes, indexing, selection and structural transformations common to mathematical collections. `Vector<D>` and `Matrix<D>` are distinct Rust wrappers that expose role-specific algebra.

```rust
pub struct Vector<D>(Tensor<D>);
pub struct Matrix<D>(Tensor<D>);
```

A tensor indexed by particle and time can have rank two without carrying the matrix role. To use a compatible tensor through another role, request a checked view explicitly. The view shares the underlying identity, numerical storage and access restrictions. Its creation requires no element copy and grants no additional write authority.

**Check** · Reject a general tensor passed directly to a matrix-only operation. Verify that a checked matrix view of a compatible rank-two tensor shares its source storage and that the planner recognizes aliases through either handle.

### M06 · Store rank in the ordered axis description

The public type `Tensor<D>` carries the mathematical domain. Its ordered list of axes determines the rank. General tensors of different ranks can therefore share one Rust type.

```rust
let components = Axis::with_length(3)?;
let samples = Tensor::<Real>::declare([&particles, &timesteps])?;
let positions = Tensor::<Real>::declare([&particles, &timesteps, &components])?;
```

Vector construction requires rank one. Matrix construction requires rank two. General tensor operations validate rank during construction or preparation, as soon as the required structure is available. Under [C03](COMPUTE-DESIGN.md), preparation fixes rank and extents for the plan. The planner can specialize kernels using those facts without repeating rank checks inside numerical loops.

**Check** · Declare rank-two and rank-three tensors with the same Rust type. Reject a matrix view of the rank-three tensor. Verify that a prepared plan rejects a rank change even when the element count stays constant.
