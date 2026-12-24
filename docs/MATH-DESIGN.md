# staged-math design

This document describes the proposed mathematical interface for the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). M01–M03 cover evaluation, domains and conversions. M04–M09 cover axes, mathematical roles, rank, spatial geometry, pair relationships and matching. The Rust sketches illustrate the contract. The acceptance checks apply to the future implementation.

## Implementation status

The [host math contract](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/docs/CONTRACT.md) covers live and initial expressions, exact conversions, independently typed declarations, axis permutations and checked roles. The [scalar checks](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/tests/scalars.rs) and [tensor checks](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/tests/tensors.rs) exercise the public API. The [example](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/examples/tensor.rs) aligns two instrument readings and updates one input.

The [first binding example](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/examples/representation.rs) describes one formula for a scalar and a tensor sharing a real representation. The [binding policy](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/src/binding/policy.rs) controls which widths can be declared. The owner supplies the formula and comparable recurring estimates or [representative fixtures](CONTRACT.md#bounded-calibration-at-setup). [Preparation](CONTRACT.md#choosing-among-explicit-alternatives) reports width-specific declaration errors, checks device requests and memory limits, then chooses among feasible plans.

**Resolve once** · A [prepared result](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/src/binding/program.rs) pairs the plan with its original typed handles. Match on `PreparedReal::F32` or `PreparedReal::F64` at setup. Each branch takes ordinary inputs and returns observations of its concrete type. Fixed-width declarations require no match.

```rust
let declaration = Real::unbound().allow_representation(F32).declare(&model)?;
match declaration.prepare(&context, estimate_recurring_ps)? {
    PreparedReal::F32(plan) => run_f32(plan)?,
    PreparedReal::F64(plan) => run_f64(plan)?,
}
```

The [precision checks](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/tests/representations.rs) cover input reuse, checkpoint compatibility, declaration failures and arithmetic errors. Preparing a declaration again at the same width preserves its field identities. Checkpoints require the same preparation. Execution never changes width to recover from failure.

General scalar and tensor arithmetic currently runs on the host. The [paired workload qualification](IMPLEMENTATION-PLAN.md#backend-and-planner-qualification) covers the specified spring-chain operations and revisions only.

## Experiment randomness

Simulation randomness is indexed only. A stream names addressable draws. Given the same method, seed and logical coordinates, any draw can be evaluated independently of the request history. A new generator would have to preserve this property and declare its own versioned mapping. Historical stateful replay belongs to the original library.

The standalone [indexed interface](https://github.com/dingyisun0101/staged-math/blob/91da7670ccb9f60c00e3865240876c839d9424c1/docs/RANDOM.md) resolves an explicit experiment seed with stable case and replicate identifiers. Each case declares independent randomness or an explicit paired comparison group. Seed derivation uses separate coordinates for independent case labels and paired group labels. A paired group shares bitwise-identical final samples at matching replicates and logical events within a fixed numerical environment. Each distinct replicate has its own seed. Input order and the presence of unrelated cases leave resolved seeds unchanged.

At setup, [`pairing_group(case, replicate)`](https://github.com/dingyisun0101/staged-math/blob/7437a1b8851db02ff5e09aafbf33656991d05d53/docs/RANDOM.md#declare-the-relationship-between-cases) reports the declared group or an independent assignment. Missing cases and replicates fail. This lookup preserves the seed mapping and experiment record. Physics uses it to select the [required breakage coordinate](PHYSICS-DESIGN.md#p11--pair-corresponding-lifetimes-across-cases).

Resolve purpose names and historical numbers before execution. Register reserved purposes as well as application purposes. Reject conflicting names, numeric identities, stream assignments and unintended seed collisions. The application saves a versioned canonical record before launching any case. Restoration rederives the seeds and rejects incomplete, unsupported or inconsistent records. The direct IndexedSplitMix64 v1 interface preserves a supplied seed verbatim.

Bind a [typed sampler](https://github.com/dingyisun0101/staged-math/blob/91da7670ccb9f60c00e3865240876c839d9424c1/src/random/sampling.rs) to each sampled purpose before placement. Paired cases cannot request an unrestricted stream. A v2 record includes the sampler version, output representation and its draw, bound or normal transform. A v1 record still resolves historical seeds but lacks the sampler identity required for pairing.

Math provides a placement constraint for the operation generating samples. Compatible CPU and CUDA providers may both generate indexed words, uniform values and bounded selections. A paired normal fixes one host or CUDA transform. The chosen provider must obtain the checked implementation and preserve the recorded numerical environment. The model can consume materialized inputs elsewhere. Independent cases retain their placement options.

The [CPU comparison](https://github.com/dingyisun0101/staged-math/blob/91da7670ccb9f60c00e3865240876c839d9424c1/docs/RANDOM.md#pinned-physics-in-parallel-comparison) checks indexed words against an independent scalar expression and samples against [Physics in Parallel](verification/pip-replay.md). The [deferred walk](https://github.com/dingyisun0101/staged-math/blob/91da7670ccb9f60c00e3865240876c839d9424c1/tests/indexed_run.rs) checks observation, failure and checkpoint continuation. The [device check](https://github.com/dingyisun0101/staged-physics/blob/5e4501d78a78906206a33913f3f973d016ba7e0d/docs/CONTRACT.md#indexed-replay-across-devices) compares both widths under different CUDA launch shapes. Raw words, uniform bits and discrete selections match on the tested CPU and GPU. Native normal transforms reproduce their own bits within each configuration. They sometimes round differently across devices. The paired check reproduces every final sample bit across two launch shapes, including both CUDA normal widths and host normals transferred to the GPU.

The [spring-chain sweep](https://github.com/dingyisun0101/staged-physics/blob/5e4501d78a78906206a33913f3f973d016ba7e0d/docs/CONTRACT.md#placement-within-a-sweep) reconstructs paired initial conditions in reverse order from a saved assignment. Host and CUDA plans agree bitwise on displacement, velocity and energy at initialization and after 1, 64 and 128 steps for the 513-site fixture.

Seven external consumers resolved the published Git revisions of [compute](https://github.com/dingyisun0101/staged-compute/tree/2ca340dcd10426c6116f96f73ee1b82dbba205d3), [math](https://github.com/dingyisun0101/staged-math/tree/91da7670ccb9f60c00e3865240876c839d9424c1) and [physics](https://github.com/dingyisun0101/staged-physics/tree/5e4501d78a78906206a33913f3f973d016ba7e0d) for their respective features. Standalone math replayed the same v2 record and sample bits across processes. Both deterministic W01 payloads retained their reference digests on serial CPU, four-worker CPU, CUDA and automatic placement.

The [replay checks](https://github.com/dingyisun0101/staged-math/blob/91da7670ccb9f60c00e3865240876c839d9424c1/tests/random.rs) reject all six historical stateful methods in both record formats. Statistical quality and sustained timing have separate evidence requirements under [V01–V03](IMPLEMENTATION-PLAN.md#verification-and-performance-baselines).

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

Preparation resolves the numerical representation of each unbound group under its declared constraints. Two real scalars in different groups can bind to different floating-point widths. The fixed Rust type `Scalar<Real>` uses f64, and `Scalar<Real, R>` follows the representation parameter `R`. Math supplies the resolved structural and kernel requirements to [compute](COMPUTE-DESIGN.md). An operand's domain alone cannot establish numerical compatibility.

For a single group, an unconstrained `Real` admits **f64 only**. Omitting selection and asking for `Automatic` give the same default. The caller must explicitly admit f32 before the planner may consider it, even when f64 exceeds the available memory. On `Real::unbound()`, naming f32 in a required or preferred request is explicit admission. A required width restricts the result to that width. A preference for f64 alone never grants permission to use f32.

The reason is numerical reproducibility. Adding 1 to 16,777,216 produces 16,777,217 at f64 and 16,777,216 at f32, even though both inputs are exact in each representation. Resource pressure must never introduce that change on its own. Scientific permission for both widths allows `Automatic` to optimize among them before the first binding. All subsequent changes require an explicit conversion.

#### Explicit combinations for a joint plan

When several groups can use different representations in one plan, the caller authorizes complete combinations. The [combination example](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/examples/combinations.rs) declares one formula over two group types. Every listed result variant determines one ordered tuple and carries the original handles after selection.

```rust
enum Precision {
    Full(RealPlan<Pair, (f64, f64)>),
    NarrowX(RealPlan<Pair, (f32, f64)>),
    NarrowY(RealPlan<Pair, (f64, f32)>),
}

let declaration = Real::combinations()
    .allow_combination(Precision::Full)
    .allow_combination(Precision::NarrowX)
    .allow_combination(Precision::NarrowY)
    .declare(&Pair)?;
```

The [permission list](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/docs/CONTRACT.md#combining-independent-real-groups) starts empty. A group may contain multiple operands at one common width. Only listed combinations can compete under the joint memory and device grant. A requirement for a missing combination fails before declaration. A preference for a missing combination appears in the resolution report. Neither permits mixing entries from different combinations. The planner evaluates eligible complete plans once at preparation and keeps list order on exact ties.

To see why joint permission matters, start two scalar fields at 16,777,216 and increment each by 1 in its own transition. After one step, read both fields, explicitly widen any f32 observations to f64 and sum them. The fixed-width programs give the following results with the current host planner.

| First field | Second field | Plan storage | Observed sum | Absolute error |
| --- | --- | ---: | ---: | ---: |
| f64 | f64 | 32 bytes | 33,554,434 | 0 |
| f32 | f64 | 24 bytes | 33,554,433 | 1 |
| f64 | f32 | 24 bytes | 33,554,433 | 1 |
| f32 | f32 | 16 bytes | 33,554,432 | 2 |

For an absolute error budget of 1, either field individually can use f32. Choosing f32 for both exceeds the budget. The planner receives these restrictions explicitly and performs no numerical error inference. The [combination tests](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/tests/combinations.rs) verify that a 16-byte grant fails for this list. Only an explicit fourth entry can permit the all-f32 result.

#### Calibration and replay

The [calibration example](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/examples/combinations.rs) prefers the all-f64 combination. At 24 bytes the two permitted mixed assignments compete. If projections are unavailable, each performs one warmup and three measured batches with both observations. At 32 bytes the preference resolves the choice directly. At 16 bytes every permitted candidate fails. The latter two cases require no trials.

A fresh timing comparison may select a different permitted assignment. In a local repeatability check of this small example, eight new execution contexts selected the two assignments three and five times respectively. Repreparing with the same context and declaration preserved all eight choices and required zero additional trial steps. This checks selection behavior only. It provides no evidence that either assignment runs faster under load.

The combined sum hides which field lost one unit. Use [`ExperimentPrecision`](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/docs/CONTRACT.md#freezing-precision-for-an-experiment) when one numerical assignment must survive new declarations and process launches. The first successful `prepare_for` fixes the complete assignment. Before execution the application saves its experiment ID, model revision and ordered group names with stable `f32` or `f64` tokens. The application supplies the revision and the meaning of each group. Rust type identifiers stay local to a process.

On replay, restore the record against the expected identifiers and pass it to `prepare_for`. Only the recorded assignment can be declared. Recheck permissions, requirements, provider availability and resource limits. A failed check stops preparation and leaves the record intact. Replay skips the recurring cost estimator and calibration. A fresh plan has its own handles and checkpoint identity. Full bitwise replay also requires the other [fixed configuration facts](IMPLEMENTATION-PLAN.md#verification-and-performance-baselines).

In a two-process check, the example performed eight setup steps under a 24-byte grant and recorded `x=f64`, `y=f32`. Replay under a 32-byte grant performed zero setup trials. Both launches produced `[16777217, 16777216]` even though the second could fit the preferred all-f64 assignment. A fresh experiment may choose the other mixed assignment.

#### Selecting across a declared sweep

A single initial grant can give a poor choice for later workloads. Preparing the 32-byte case alone freezes the preferred all-f64 assignment, which fails at 24 bytes. When the cases are known, call [`prepare_sweep_for`](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/docs/CONTRACT.md#selecting-precision-across-a-sweep) with the entire declared sweep before any execution. Each case supplies the model, grant and positive expected number of steps across its repeats. Use `prepare_for` for one workload or an open-ended experiment.

The [planner](CONTRACT.md#one-choice-for-a-declared-sweep) excludes any assignment that fails a single declaration, device requirement or memory limit. It resolves feasible preferences over the remaining choices. For each contender it sums the recurring picoseconds per step times the number of steps in each case. When a case lacks comparable projections, only that case needs bounded calibration of all remaining contenders. The first successful sweep freezes the selected widths. On replay, recheck every case without reranking or calibration.

The [combination tests](https://github.com/dingyisun0101/staged-math/blob/224c93c2dccc48682190d208430cc02f8c8ffb17/tests/combinations.rs) use synthetic projections and a one-step case plus a 100-step case. The two competing mixed assignments cost 1 and 10 picoseconds per step in the first case, then 2 and 1 in the second. Their totals are 201 and 110 picoseconds. Both orders select the second assignment. A separate two-process check of the example performed eight calibration steps per case initially and none on replay. Actual timing can vary between fresh experiments.

Each case keeps its original typed handles and prepared plan. A common width permits different placements. The [spring-chain check](https://github.com/dingyisun0101/staged-physics/blob/334ad888a7c75b57cccf0737d1875d2b8faf659c/tests/chain.rs) prepared 513-site binary64 cases on the host and CUDA and compared both fields and energy at steps 1, 64 and 128.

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

### M07 · Separate spatial geometry from pair search

Use the same geometry to compute pair displacements during candidate filtering and force evaluation. Open space uses the direct difference. For geometric neighborhoods in an axis-aligned periodic box, take the nearest image separately on each axis. This query preserves the underlying coordinates. The physical model owns its interaction range, selection rules and any persistent image history.

The [standalone binary64 operation](https://github.com/dingyisun0101/staged-math/blob/c44e24472444927dcf11ab0b7f44624041d58af8/docs/CONTRACT.md#open-and-periodic-space) takes a pair of points with one coordinate per spatial component. For positions on particle and component axes, the number of coordinates is the component extent. The position tensor can have rank two in any spatial dimension. At exactly half a period, retain the direction between representatives in $(-L/2,L/2]$ so reversing the endpoints reverses any nonzero displacement.

Math also exposes [displacement to an explicit image](https://github.com/dingyisun0101/staged-math/blob/c44e24472444927dcf11ab0b7f44624041d58af8/docs/CONTRACT.md#following-a-particular-image). For endpoints $a,b$ and signed image $n$, evaluate $b-a+nL$ componentwise. If the stored endpoints wrap by $c_a,c_b$ periods, the corresponding image becomes $n+c_b-c_a$. The operations are pure. The caller supplies the signed crossings, including crossings of multiple periods in one step. The [interaction law](PHYSICS-DESIGN.md#p07--give-each-persistent-connection-its-own-identity) determines which image to use and when to publish its state.

The [CUDA displacement implementation](https://github.com/dingyisun0101/staged-math/blob/c9111fd5914235939996c6c072002880093d0ec3/src/geometry.cu) accepts validated side lengths in component order or open space. It preserves the sign at half a period and checks the low part of a rounded subtraction before choosing an image. It handles nearest geometric neighbors only. Persistent image history remains model state.

**Check** · Compare open and periodic displacements for the same coordinates. Reverse the endpoints and translate them independently by whole periods. The [native checks](https://github.com/dingyisun0101/staged-math/blob/c44e24472444927dcf11ab0b7f44624041d58af8/tests/geometry.rs) include integer image enumeration, half-period ties, gaps near the precision limit and out-of-range data. For each candidate search, compare membership and forces with an independent all-pairs reference, including interactions across faces and corners.

### M08 · Declare unordered or directed pairs

A relationship declares its mode within one logical point set. An unordered key identifies a pair by its two indices in ascending order. A directed key retains the source and target in that order. Exchanging the endpoints of a directed pair produces another key. Distinct points may coincide. The W04 neighborhood excludes self-pairs. The mode and endpoints together describe the relationship. [Physics](PHYSICS-DESIGN.md#p07--give-each-persistent-connection-its-own-identity) assigns a separate identity to each connection lifetime.

The [standalone search](https://github.com/dingyisun0101/staged-math/blob/42e4d10ce85d46616add52091dd047fcda44d3bd/docs/CONTRACT.md#unordered-and-directed-neighbors) computes distance once for each candidate and checks an inclusive search radius. Unordered mode emits one matching record. Directed mode emits both orientations, each with the displacement from its source to its target. Apply model eligibility independently after discovery. Use a search radius covering every possible eligible orientation.

The direct scan and indexed search both visit increasing logical pairs with the lower index first. The reverse follows immediately in directed mode. The index sorts a copy of the first coordinate with each point's logical index and keeps one row of candidate indices. Rebuilding after motion reuses those two buffers. Crowding on the projection axis can still leave every pair to check.

**Inclusive cutoff** · With identical coordinates, geometry and radius, a change of provider must preserve the logical pair set. The [library comparison](https://github.com/dingyisun0101/staged-physics/blob/4af44a581225b49f86df98e9cee7f706051aa77a/verification/w04/README.md#cpu-and-cuda-cutoff-comparison) showed that using each platform’s binary64 `hypot` can change pair selection. A tolerance on distance cannot recover an omitted pair.

**Decision** · Use [Cartesian distance v1](https://github.com/dingyisun0101/staged-math/blob/1569f7ce3d0af0aac2dd67a02a847c8c76ec1c8f/docs/CONTRACT.md#cartesian-distance-v1) by default for standalone distances, both host searches and device arithmetic. Round each two-input Euclidean length to nearest binary64, ties to even, in component order. Keeping the old host fold as the default with a separate portable mode would make a provider change depend on the user's choice of numerical mode. The common rule keeps search interfaces uniform. It can change historical host results at the cutoff. Record the version in affected checkpoint identities. An optimized replacement must preserve the bits or introduce a new numerical version with independent evidence.

**Check** · Compare both modes and searches against an integer all-pairs reference after motion. Check a periodic corner, overlapping search intervals, coincident points, a half-period tie, and radii immediately above and below a distance. Verify that indices, iteration order and displacement direction survive the internal sort.

### M09 · Match ranked pairs under degree limits

The [standalone matcher](https://github.com/dingyisun0101/staged-math/blob/7382bdade8c8da084366832531f9e286f38ab932/docs/CONTRACT.md#ranked-pair-matching) takes an explicit objective, a degree bound per vertex and pair occurrences in preference order. It returns one decision per occurrence. Equal endpoint keys can occur several times. Incident bounds apply to both endpoints. Directed pairs also consume outgoing capacity at the source and incoming capacity at the target.

Priority selection accepts each occurrence that still fits. Maximum cardinality maximizes the number accepted. Among equally large solutions the first differing rank wins by inclusion. Both rules preserve the ranking that the [physical model](PHYSICS-DESIGN.md#p09--choose-how-new-connections-compete) supplies. The native implementation reuses linear scratch. Exact matching can require repeated searches, so a performance estimate must distinguish the two objectives.

**Check** · Compare the complete decision masks with [independent subset enumeration](https://github.com/dingyisun0101/staged-math/blob/7382bdade8c8da084366832531f9e286f38ab932/tests/matching.rs). Include odd cycles, combined directional limits, repeated keys and a case where two free sites on the same vertex allow one pair to be replaced by two.
