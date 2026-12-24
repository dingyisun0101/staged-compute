# Staged suite implementation plan

Phase 2 translates the [suite architecture](STAGED-SUITE-ARCHITECTURE.md) into implementation and verification work. The decisions below apply to the rewrite. They describe the target layout and the checks needed to qualify it.

## Refactor status

The three independent crates implement the data-facing path from typed declarations through preparation, repeated execution, observation and restart. The [compute contract](CONTRACT.md), [math contract](https://github.com/dingyisun0101/staged-math/blob/4ebcf8abeec0cd601b5ce8f8b25952c04c9c6faf/docs/CONTRACT.md) and [physics contract](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/CONTRACT.md) describe the implemented surface. The first registry versions of this implementation are `staged-compute 0.3.0`, `staged-math 0.4.0` and `staged-physics 0.2.0`.

| Workload | Recorded evidence | Scope |
| --- | --- | --- |
| [W01 · Coupled spring chain](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/W01-RESULTS.md) | 16/16 recurring comparisons passed | Original CPU, GPU and Automatic milestone |
| [W02 · Stochastic composition](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/W02-RESULTS.md) | 64/64 recurring comparisons passed | Tested chain and impulse schedules |
| [W03 · Fluctuations](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/W03-RESULTS.md) | 242/242 moment checks passed | Statistical validation on the measured cases |
| [W04 · Interacting particles](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/W04-ACTUAL-RESULTS.md) | CPU Automatic met every native bound in 43/54 cases | Performance remains open for the full worker panel |

These results apply to the revisions, grants and reference implementations in each report. The first three studies were not repeated during the latest CPU calibration. The next performance work is to distinguish unstable width choices from small-network costs shared by every available width. These results leave the [acceptance rule](#v02--qualify-sustained-runtime-with-a-one-sided-confidence-bound) intact.

## Repository and crate structure

The rewrite started in isolated worktrees at the revisions below. Each repository preserves that starting point under the tag `legacy/pre-refactor`. The release line is `main`.

| Repository | Branch point |
| --- | --- |
| staged-compute | `54b461f007e517c407771caa23cdada607ff9d21` |
| staged-math | `bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a` |
| staged-physics | `90703681de200e04fce7d039f77a79d0194b061f` |

### R01 · Keep three independent repositories

Each library owns its public API, Cargo manifest, documentation, examples, tests and release process. Users can build and consume each layer without checking out a higher layer or a shared parent workspace. Scientific Workflow remains a separate application integration.

| Repository | Public crate | Standalone requirement |
| --- | --- | --- |
| [staged-compute](https://github.com/dingyisun0101/staged-compute) | `staged-compute` | Define and execute a consumer-supplied operation without math, physics or Workflow. |
| [staged-math](https://github.com/dingyisun0101/staged-math) | `staged-math` | Use mathematical operations without physics or Workflow. Deferred execution can depend on compute. |
| [staged-physics](https://github.com/dingyisun0101/staged-physics) | `staged-physics` | Compose a physical law using the lower libraries without Workflow. |

**Check** · Build a fresh external consumer for each crate with only that library declared directly. Resolve lower dependencies from the library's own manifest. Verify that no sibling checkout, local override or higher-layer package is required. Inspect the resolved dependencies as well as the build result.

### R02 · Isolate the rewrite in each repository

The three `codex/refactor` histories fast-forwarded into their respective `main` branches. The original working directories retain their local edits at the same commits. The previous registry sources are tagged `v0.2.0` in compute, `v0.3.0` in math and `v0.1.0` in physics. These release tags differ from the starting points of the rewrite.

Build the new contracts first. Bring over optimized routines selectively under T10, retaining attribution, source revisions and independent checks. Preserve the legacy releases and their verification evidence. Before promoting a qualified rewrite to a default branch, preserve the legacy revision with a permanent tag.

The committed legacy [physics tree](https://github.com/dingyisun0101/staged-physics/tree/90703681de200e04fce7d039f77a79d0194b061f) pins [math](https://github.com/dingyisun0101/staged-math/tree/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a), which pins [compute](https://github.com/dingyisun0101/staged-compute/tree/90f6bb99d2b7d3a433ca5fc582f73a9fc490deba). This set of revisions provides a reproducible source reference for evaluating reuse candidates. The rewrite must establish its own correctness and performance evidence.

**Check** · Verify the release worktree, default branch, starting tag and upstream for each repository. Check that the original worktrees retain their commits and local changes. Confirm that each new build is independent of the legacy runtime.

### R03 · Expose one public crate per library

Use modules for internal ownership and Cargo features for independently selectable capabilities. Keep implementation details private. Introduce an internal crate only when a concrete technical dependency requires one. Test consumers and integration fixtures stay outside the public API.

Exercise minimal capabilities in isolation. For example, a native scalar math consumer should build without deferred execution, tensors or GPU providers. An application that requests deferred execution should be able to add that capability without taking on higher layers.

**Check** · Build minimal consumers separately from feature-rich consumers and inspect their active dependency graphs. Test supported feature combinations and enforce module dependency directions. Run Workflow integration separately so its dependencies cannot mask a missing standalone dependency or become a prerequisite for the minimal checks.

## Compute interface

The following Rust sketch illustrates the proposed [compute contract](COMPUTE-DESIGN.md). Here `evolution` declares writes to `x` and `y`. The model has already defined `initial_energy` with `.at_initialization()`.

```rust
let mut inputs = Inputs::new();
inputs.bind(&x, initial_x)?;
inputs.bind(&y, initial_y)?;

let program = Program::declare()
    .transition(evolution)
    .retain(&initial_energy);
let plan = program.prepare(&context)?;

let mut first = plan.instantiate(&inputs)?;
let second = plan.instantiate(&inputs)?;
let third = plan.instantiate(inputs)?;

first.execute()?;
let updated = first.observe(&x)?;
let original = second.observe(&x)?;
let baseline = third.observe(&initial_energy)?;
```

### I01 · Assemble inputs independently of preparation

`Inputs::new()` creates a collection keyed by declaration identity. Each `bind` associates a source with its original handle. Callers can assemble the collection before a plan exists. Instantiation resolves the bindings to the selected plan's slots and checks completeness, structure and numerical compatibility. Binding never inserts an implicit cast.

**Check** · Assemble inputs before preparation. Instantiate two compatible plans with different slot orders from the same collection. Verify that both read the intended values. Reject a missing required binding or a mismatched representation before exposing a run.

### I02 · Accept borrowed and owned collections through instantiate

| Call | Ownership and storage |
| --- | --- |
| `plan.instantiate(&inputs)?` | Preserve the collection for further use. Each run owns independent mutable state. |
| `plan.instantiate(inputs)?` | Consume the collection. The planner may reuse compatible storage when ownership, layout and resource constraints permit. |

Neither form leaves a run borrowing the collection. Moving the collection permits allocation reuse without guaranteeing it. Both forms apply the same validation rules.

**Check** · Borrow twice, then move the collection as in the sketch. Advance the first run after the move. Verify that the other runs still have their initial values and that the first run can continue independently.

### I03 · Discover program state from transition writes

During preparation, collect the authoritative targets declared by the attached transitions and follow their read dependencies. An update remains required even when nobody observes its result. Read access alone grants no write authority. Callers need no second registration of the write targets.

`retain` keeps an additional quantity available. The quantity's definition controls when it reads its dependencies. In the sketch, `.at_initialization()` fixes the evaluation time. The prepared plan exposes its resolved state, dependencies and explicit retentions for inspection. Repeated execution uses the resolved slots.

**Check** · Inspect a plan with two coupled write targets, a shared read-only input and a retained initial measurement. Verify that both targets appear as state, the input resolves once and retention grants no write access. Advance the run and check that the retained initial measurement remains unchanged.

### I04 · Return an independent host result from observe

At a completed boundary, `run.observe(&x)?` returns a value that ordinary Rust code can read immediately. Compute completes any necessary transfer before returning. The result remains valid after the run advances or is dropped. Observation preserves the run's authoritative state, step count and stochastic progression.

To process data on the device, declare a derived expression and observe its result. For example, a reduction on a GPU can return a scalar to the host while the input field stays on the device. Include recurring observation and transfer costs in sustained timings.

**Check** · Keep an observation across another step and the end of the run. Verify the original value remains accessible and unchanged. For a device-resident reduction, inspect transfers and verify that observing the scalar requires no readback of the input field.

### I05 · Combine context defaults with local selections

The execution context defines the available resources, mandatory limits and default preferences. A program can refine a default for its workload. An operation can further refine it for that operation. The planner resolves the applicable policies together.

```rust
let context = ExecutionContext::declare()
    .select_device(Automatic);

let program = Program::declare()
    .transition(evolution)
    .select_device(Preferred(Gpu));

let plan = program.prepare(&context)?;
```

Every applicable `Required` constraint and resource limit remains binding. Reject incompatible requirements. Honor a feasible `Preferred` choice before comparing projected cost and report any unmet preference with its reason. Omission and explicit `Automatic` add no local preference. Both preserve applicable defaults and requirements. With no applicable preference, optimize across the admissible choices.

| Available devices | Program policy | Operation policy | Expected outcome for the operation |
| --- | --- | --- | --- |
| CPU | `Preferred(Gpu)` | Omitted | Use CPU and report why GPU was unavailable. |
| CPU | `Required(Gpu)` | `Automatic` | Fail preparation because the grant excludes GPU. |
| CPU and GPU | `Preferred(Gpu)` | `Required(Cpu)` | Use CPU and report why the GPU preference could not be met. |
| CPU and GPU | `Required(Gpu)` | `Required(Cpu)` | Reject the conflicting requirements. |

**Check** · Exercise the cases above with implementations available on both devices. Verify that omission and explicit `Automatic` give the same choices at each scope. Confirm that `select_device(Required(Gpu))` never silently falls back to CPU.

## First standalone compute consumer

Use a separate consumer with only `staged-compute` as a direct dependency. The consumer supplies a transition that adds one to every element of a three-element integer array and a read-only sum. This small case checks the interface before performance qualification.

Bind `[1, 2, 3]` before preparation. Prepare once and create three runs using the two borrows and final move shown above. Observe the first array before advancing it, then execute five steps on that run alone. Verify that the new array is `[6, 7, 8]`, its sum is `21`, and the saved observation and the other two runs still contain `[1, 2, 3]`. Inspect the plan for one discovered write target. Repeat with a GPU preference and a CPU-only grant to check the reported fallback.

## Verification and performance baselines

### V01 · Require bitwise replay within a fixed configuration

Identical inputs and starting state must reproduce the same result bits for a fixed executable, hardware, numerical environment, execution plan, actual providers and resource configuration. Record those facts along with the stochastic specification. An unrecorded scheduling decision cannot change the result. A provider that cannot satisfy this rule is ineligible for that configuration.

For an experiment with selectable real representations, [freeze the ordered group widths](MATH-DESIGN.md#calibration-and-replay) before executing the first run. Repeat preparation in a fresh process with a grant that admits a different preferred choice. Verify zero precision trials and compare each field separately. Reject an incompatible model revision, changed group order, revoked permission or insufficient grant. Matching widths alone do not establish bitwise replay.

For [declared sweeps](CONTRACT.md#one-choice-for-a-declared-sweep), reverse the case order and check the same outcome with fixed projections. Test unequal step counts where averaging per-step costs would pick a different winner. Exclude an assignment if a single case rejects it. Verify that an empty intersection leaves precision unresolved and that a failed replay preserves the original record. Check per-case devices and compare each result using its own handles.

Across configurations, compare floating-point results against tolerances declared in advance for each algorithm and observable. Preserve exact integer, logical and indexing results wherever the inputs and mapping are identical. Neither tolerances nor performance targets permit an implicit cast, a change in declared arithmetic order or a different random stream.

#### Randomness and replay

Use the indexed cases of the [Physics in Parallel comparison](verification/pip-replay.md) as the minimum replay standard. The refactor supports only indexed simulation randomness. Treat the generator, the mapping from words to samples and the downstream simulation as separate contracts. A change that affects the sequence needs a new mapping version. A request for a historical version must reproduce its contract or fail explicitly.

| Layer | Replay responsibility |
| --- | --- |
| Application and Workflow | Supply the seed and method explicitly. Only an explicit entropy request may create a fresh seed. Save the resolved seed, its encoding and the complete run configuration before execution. |
| Math | Version the indexed generator, coordinate mapping and sampling algorithms. Record distribution parameters, bounds and precision. Reject unsupported methods and incompatible versions. |
| Physics | Assign stable purposes and logical event coordinates. Declare counters and other continuation state. Preserve the scientific meaning of each draw across steps and retries. |
| Compute | Preserve the mapping under scheduling, fusion, storage reuse and recomputation. Publish changes to logical event coordinates and pending noise with the associated accepted result. |

For stochastic parameter sweeps, the application supplies an explicit experiment seed, method, stable case and replicate identifiers, and the sharing policy for each case. [Math derives the resolved stream seeds](MATH-DESIGN.md#experiment-randomness) using a versioned mapping. Independent cases use their case labels. Paired cases use the same comparison group and replicate to share bitwise-identical final samples at corresponding logical events. Save the complete stream assignment, purposes and versioned sampler declarations before running. Retain direct resolved seeds for exact historical replay of a supported method. No part of stream assignment depends on precision selection, sweep list position or worker assignment.

For indexed draws, use the resolved seed and method together with the logical step or sweep, purpose domain, global item, component and draw index. Give independent streams distinct, stable domains. Check names and numeric identifiers for collisions with reserved and application domains. Never derive coordinates from worker identity, dispatch order, storage offsets or plan-local slots. A rejection inside a sampler consumes only that draw's reserved sequence. Detect coordinate exhaustion before wraparound.

The same versioned indexed mapping must yield identical raw words and exact discrete selections for identical coordinates and operands, including across worker counts, partition boundaries and compatible CPU and GPU providers. Compare uniform outputs bitwise for the same specified bit mapping and precision. Floating transforms such as a normal sampler require bitwise replay within the fixed configuration. Cross-platform bitwise claims for those transforms require separate evidence.

For paired samples, check each purpose's method, width, draw index or bound and any required transform before comparing eligible plans. A provider that can reproduce only the underlying words is ineligible for a shared normal sample. Fix a compatible implementation and numerical environment for each paired normal. A subsequent simulation can consume the resulting bits on a different device. Check the input samples separately from the trajectories. Different model parameters can produce different trajectories with identical noise.

Reject requests for stateful generators during setup, including during record restoration. Reproduce historical stateful runs with the original implementation, pinned dependencies, lane assignment and call sequence. Reusing a stateful seed in an indexed method starts a different experiment.

Observation, plan inspection and rejected integration trials leave committed stochastic progression unchanged. A retry follows the integrator's declared rule for reusing or subdividing noise. A checkpoint must preserve any pending noise needed to resume that rule. A failed execution follows [C08](COMPUTE-DESIGN.md) when state integrity is uncertain.

**Check** · Compare raw words with an independent reference, then compare distributions, event choices and complete trajectories separately. Vary worker counts, chunking and evaluation order. Start at a distant event, skip intervening coordinates and repeat reads. Reject stateful method identifiers in each supported record format. Compare uninterrupted execution with repeated calls, extra observations, rejected trials and checkpoint continuation. Test incompatible mappings, domain collisions and exhausted counters. Require distinct evidence for statistical quality and for exact replay.

#### Portable checkpoint replay

The [portable checkpoint checks](../tests/portable.rs) restore a run at step 6,000 into a new preparation whose input and snapshot slots differ. The final archive at step 10,000 matches uninterrupted execution byte for byte. The checks reject changes to logical reads, types, shapes and identities. Every strict prefix and every single-byte high-bit flip of the counter fixture fails to import.

The [indexed walk](https://github.com/dingyisun0101/staged-math/blob/e3080fda60742a09f7b01b883b6b575d855f7495/docs/CONTRACT.md#portable-checkpoints) uses separate host processes to save after step 19 and resume through step 64. Both the library example and a fresh external consumer produced identical final archives for resumed and uninterrupted execution. The observed SHA-256 was `3c519e43fe457316a7aae91248f3ecf81a04618af23ad28ecfb02c45dc8ef9ca` on this configuration.

The [spring-chain checks](https://github.com/dingyisun0101/staged-physics/blob/179379acc955198898e71a1dcbdd058f274b79f7/docs/CONTRACT.md#portable-restart) rebuild all declarations and restore the original coupling and retained initial energy. Serial CPU, four-worker CPU and CUDA each matched uninterrupted execution and the independent discrete solver through step 84. Seven fresh consumers resolved the pinned Git revisions. Both W01 outputs matched their previous reference digests for serial CPU, four-worker CPU, CUDA and automatic placement.

These tests use [compute revision eec32aa](https://github.com/dingyisun0101/staged-compute/tree/eec32aa460508eb4e89ac617ba206697a40fed0d). They cover continuation within each provider. Cross-provider restart and sustained timing of periodic saves require separate evidence.

#### Cross-provider checkpoint qualification

The [compute checks](https://github.com/dingyisun0101/staged-compute/blob/2b981852d7ee8101870cd062dd45189993c4f54d/tests/migration.rs) exercise opt-in v2 migration. Each destination replays a trusted source fixture on a private run before importing a separate production checkpoint. A test provider agreed on the first step and diverged on the second. The second comparison rejected the route. Changes to the source identity, numerical contract, sampling record or fixed inputs also prevented migration.

The [spring-chain checks](https://github.com/dingyisun0101/staged-physics/blob/41f07e5b49d9fa5a4922979717f9d9b2d902a6ac/tests/chain.rs) exercised serial CPU to CUDA and CUDA to serial CPU separately. Each destination replayed a 257-site fixture for one step and then 64 more. After migration at step 19, displacement, velocity and energy matched the independent discrete solver bitwise at steps 19, 20 and 84. Initial energy stayed fixed. The final state and energy also matched uninterrupted source execution.

A [separate indexed test](https://github.com/dingyisun0101/staged-physics/blob/41f07e5b49d9fa5a4922979717f9d9b2d902a6ac/tests/support/indexed_migration.rs) changed devices at step 19 in both directions. All 1,027 items reproduced all 64 binary decisions against uninterrupted execution and direct indexed evaluation. [Math admission](https://github.com/dingyisun0101/staged-math/blob/a7bb24215dca25ee3259e75aaf31acc4eb64f324/docs/RANDOM.md#verified-migration) rejected a host-only normal transform on CUDA.

Seven fresh consumers resolved the linked Git revisions. The v1 indexed walk retained the digest above. Both W01 workload sizes matched their full reference digests with serial CPU, four-worker CPU, CUDA and automatic placement. Automatic selected CUDA for both sizes.

Qualification covers the supplied boundaries and relies on the model owner to declare the numerical environment and active samplers accurately. Replay is setup work. These checks did not measure recurring checkpoint costs.

#### Discrete impulses and continuous Langevin dynamics

Support both forms of stochastic evolution. A discrete impulse changes momentum once at the declared boundary. A continuous bath contributes damping and diffusion over physical time. Keep their purposes, numerical parameters and schedules independent so a model can include both. The choice of integration method belongs to the physical declaration. Placement cannot change it.

The [indexed vector transition](https://github.com/dingyisun0101/staged-math/blob/78aa039a94ce7ef3c11c7b58e783a2f3df9060cd/docs/RANDOM.md#indexed-vector-transitions) publishes its next event number together with its output. The [physical checks](https://github.com/dingyisun0101/staged-physics/blob/65d7a43a31ccfd4f013c325c610b0ba35371305c/docs/STOCHASTIC.md) cover 64 steps of RK4 followed by signed impulses, and a separate isolated bath followed by impulses with a different purpose and starting counter. Both schedules matched uninterrupted final archive bytes after restart at step 19. A failed impulse preserved the preceding accepted state. A fresh consumer executed both linked examples.

#### Full Langevin integration

The first prescribed method is [BAOAB](https://github.com/dingyisun0101/staged-math/blob/f7bb198f4e7b090f42c2bb8e912942656da5d07a/docs/CONTRACT.md#baoab-splitting). It uses a single thermal sample per site and interval. At zero relaxation its equations reduce to velocity Verlet. There is no requirement to follow the RK4 trajectory. The [chain tests](https://github.com/dingyisun0101/staged-physics/blob/2c7af54f9c65aac6e18af0ceeed9ee44963e4f0b/tests/support/baoab.rs) matched an independent five-pass solver bitwise for both state fields and mechanical energy at all 64 boundaries. The checks include post-step impulses, counter exhaustion after thermal evolution, dimensional parameters and convergence of the undamped oscillator.

The [combined example](https://github.com/dingyisun0101/staged-physics/blob/2c7af54f9c65aac6e18af0ceeed9ee44963e4f0b/examples/langevin.rs) saved at step 19 and resumed in a new host process through step 64. The library example and a fresh consumer using the linked Git revisions produced the same final bytes as uninterrupted execution. On this configuration the SHA-256 digest was `1d72267dc2d3ada9a2b9a9b18ad26c50d81afa0d53b0c1252d3051a7a6b6ee75`.

#### Typed resident blocks and stochastic execution

The [resident block interface](../src/provider.rs) accepts arbitrary typed state and immutable inputs. The [mixed-field checks](../tests/bindings.rs) cover reordered registration, repeated writes, placement across transitions, multiple reductions and checkpoint recovery. Setup resolves field slots and reduction indices. A run supplies its own values. Each batch calls the selected implementation once.

The [event declaration](https://github.com/dingyisun0101/staged-math/blob/219878eb0d6d2851482c6c08a68ed00bddb25316/docs/RANDOM.md#indexed-vector-transitions) resolves sampler placement before preparation. The [thermal providers](https://github.com/dingyisun0101/staged-physics/blob/c8b6af90e0142a48dc1c2302bd4af378f6931dc4/docs/STOCHASTIC.md#resident-cuda-execution) register two u64 fields alongside the binary64 state. BAOAB advances the counter on the device once per step. The standalone bath advances independent site histories in chunks and publishes its counter at checked batch completion.

The [CUDA checks](https://github.com/dingyisun0101/staged-physics/blob/c8b6af90e0142a48dc1c2302bd4af378f6931dc4/tests/support/baoab_cuda.rs) compared displacement and velocity bits at 131 successive boundaries for 257 sites starting at event $2^{55}+3$. The native solver consumed normals generated separately on CUDA. The paired run, a single batch and continuation from step 3 all yielded identical final archive bytes. The isolated bath matched direct recurrence through a chunk boundary and checkpoint restore. These comparisons keep the native normal transform fixed.

A fresh Git consumer ran the documented host and CUDA examples. The host example with impulses retained the digest above. Both W01 sizes matched their full deterministic reference digests on serial CPU, four-worker CPU, CUDA and automatic placement. Automatic chose CUDA in both cases. Arbitrary impulse callbacks still run on the host. The later [W02 comparison](#w02--standalone-and-composed-stochastic-performance) covers sustained performance. [W03](#w03--equilibrium-and-driven-fluctuations) addresses long-time statistics separately.

#### Typed impulse laws and composed schedules

A [scalar law](https://github.com/dingyisun0101/staged-math/blob/91afd4b62a8a0ccf958b2f965b429d8e66a97514/docs/CONTRACT.md#typed-scalar-laws) compiles one declaration into native Rust arithmetic and a CUDA expression. The sample remains a u64 word or a binary64 real. A predicate can choose a real branch without a numerical cast. The physical declaration supplies an impulse scale in the selected convention. Arbitrary callbacks remain available through `host_impulses`.

At preparation, the [schedule interface](../src/schedule.rs) presents the complete ordered sequence to the operation owner. The [physics implementation](https://github.com/dingyisun0101/staged-physics/blob/0433853378630a7a908fea3087725cf34c21f084/src/cuda_stage.rs) accepts the impulse alone or after RK4, BAOAB or an isolated bath. It checks velocity identity and distinct event counters. Other sequences require a compatible host or an explicit implementation of the whole program. Device placement cannot drop an effect.

The [CUDA impulse checks](https://github.com/dingyisun0101/staged-physics/blob/0433853378630a7a908fea3087725cf34c21f084/tests/support/impulse_cuda.rs) exercised native word and uniform draws, conditional evaluation, failed arithmetic and independent thermal and impulse coordinates. The two thermal schedules matched the native recurrences using separately generated CUDA normal samples at each of 131 boundaries. Their final checkpoint bytes matched a single batch and continuation from step 19.

Three fresh Git consumers each used one direct dependency. The native math consumer ran without compute. The [combined example](https://github.com/dingyisun0101/staged-physics/blob/0433853378630a7a908fea3087725cf34c21f084/examples/langevin.rs) resumed at step 19 in a separate process on each provider and reproduced the uninterrupted step-64 archive exactly. The host retained the digest above. The CUDA archive had SHA-256 `3e728cf261dfec297367e9303eff2850f27aeed1745e8000746c8f7f577d0ac5`. Cross-provider restart with different native normal transforms failed in both directions. All eight deterministic W01 checks retained their reference digests. These checks establish correctness for the recorded cases. They do not measure sustained performance.

#### W02 · Standalone and composed stochastic performance

The [W02 results](https://github.com/dingyisun0101/staged-physics/blob/78f5984792889eb42358e6a73151ad117b3ea020/docs/W02-RESULTS.md) cover signed word impulses, real uniform impulses, an isolated bath, RK4 and BAOAB, including the three schedules with a following signed impulse. The measured [physics](https://github.com/dingyisun0101/staged-physics/tree/d8481d143796e311583136b9b9e1f3b20f1abe86) and [math](https://github.com/dingyisun0101/staged-math/tree/3cb112a8d66dfeb47b70d08988c329ddb9564097) revisions use compute `1ae2ead787db4bc28dc2aacd6d0c9ab509d57bcf`. A consumer of each public crate built independently from Git.

The host kernel can borrow a [partition grant](../src/transition.rs) for disjoint site ranges. Each pass joins before the next. A single local operation can group steps and reuse global site coordinates. Failed groups replay from the last published state one step at a time. In a composed program the host retains the declared per-step order. Local CUDA blocks share the prefix for each step, leaving global site, component and draw coordinates unchanged.

All 64 eligible comparisons passed V02 and V03 across eight schedules at 131,072 sites. The largest upper bounds were 1.0729 for serial CPU, 1.0885 for four CPU workers, 1.0744 for CUDA and 1.0782 for automatic placement. Each came from BAOAB with an impulse. Automatic selected CUDA throughout and competed with both native CPU modes, CUDA and a concurrent CPU/GPU split. Initialization and completion are separate in the [raw evidence](https://github.com/dingyisun0101/staged-physics/blob/78f5984792889eb42358e6a73151ad117b3ea020/docs/verification/w02-paired.json).

All 1,216 measured runs and 64 warm-ups matched their provider reference digests. The largest scaled difference from the host thermal reference was 3.48 × 10⁻¹⁵. Both providers retained their previous separate-process restart digests. These results cover the specified discrete workload and grants on the tested system. They establish no long-run thermal accuracy or performance guarantee for other sizes, machines or user callbacks.

#### W03 · Equilibrium and driven fluctuations

The [fixed protocol](https://github.com/dingyisun0101/staged-physics/blob/f36982945d1d57761c2e96e41874999ecb46c693/verification/w03/PROTOCOL.md) covers the isolated bath, the 256-site harmonic chain at three step sizes, two stationary driven cases and three finite-time controls. The [measured fixture](https://github.com/dingyisun0101/staged-physics/tree/796e8106c13f82f0e7849e8d34836d7a2ece4d71/verification/w03) used public transitions with the same math and compute revisions as W02. It made no changes to the runtime or the stochastic contracts.

All 242 [moment estimates](https://github.com/dingyisun0101/staged-physics/blob/d09bcc19de2de7b2313160c0cdbe1cf4d0d0d35a/docs/verification/w03-moments.csv) met their specified limits on host CPU and required CUDA. For the upper 128 modes, the measured velocity second moment relative to the thermal target fell from 0.99877 at h = 1/64 to 0.73591 at h = 1/2. The harmonic BAOAB predictions were 0.99974 and 0.73341. The experiment resolves the coarse-step effect. At the fine step the predicted deficit is smaller than the sampling uncertainty. Independent impulses add energy and require their own moment targets.

See the [W03 report and limits](https://github.com/dingyisun0101/staged-physics/blob/d09bcc19de2de7b2313160c0cdbe1cf4d0d0d35a/docs/W03-RESULTS.md) for uncertainty, provenance and the [offline checks](https://github.com/dingyisun0101/staged-physics/blob/d09bcc19de2de7b2313160c0cdbe1cf4d0d0d35a/verification/w03/README.md). Agreement of aggregate moments across providers does not imply bitwise thermal trajectories or accuracy for other force laws.

### V02 · Qualify sustained runtime with a one-sided confidence bound

For each matched comparison, measure the ratio of staged to native recurring time for the same completed work. Native parity is the optimization target. Formal acceptance requires the **one-sided 95% upper confidence bound** on that ratio to be **at most 1.10** before rounding. The equivalent upper bound on overhead is 10%. A median is useful during development and cannot establish qualification on its own.

Before timing, specify the workload, warm-up, pairing and run order, independent repetitions, statistic, confidence procedure and stopping rule. Use complete workload repetitions as the sampling units. Repeated steps within a single run share its execution conditions. Keep the raw timings and report setup, recurring work and completion separately under the [performance accounting rules](STAGED-SUITE-ARCHITECTURE.md#performance-acceptance).

**Check** · A median overhead of 8% with a 12% upper bound is inconclusive. Follow the predefined sampling plan for any additional measurements. An upper bound of exactly 10% meets the timing rule. A bound above 10% that rounds to 10% does not.

### V03 · Qualify the planner against the fastest eligible native strategy

Qualify each backend separately against its optimized native counterpart. Also qualify the planner on the complete workload under the requested policy. Record the effective constraints, available resources, eligible native strategies and actual dispatch. Eligibility follows the scientific and resource contracts, independently of which strategies the planner chose to explore.

| Policy | Native reference for the complete workload |
| --- | --- |
| `Required` | Fastest eligible strategy satisfying every mandatory constraint. |
| `Preferred` | Fastest eligible strategy honoring the feasible preferences after enforcing all requirements. |
| `Automatic` | Fastest eligible strategy across the granted resources, including any applicable inherited constraints and preferences. |

Declare the native candidates before measurement. Include applicable CPU, GPU and mixed strategies with the same starting data residency and required observations. Charge each strategy for its own recurring transfers and synchronization. Compare complete strategies using repeated measurements. A single fastest sample or a planner cost estimate cannot establish the reference. Apply V02 against each eligible reference so a slower comparison cannot hide a faster alternative. Leave missing comparisons unqualified.

**Check** · Consider illustrative recurring times of 80 seconds for native CPU, 100 seconds for native GPU and 105 seconds for staged GPU. The GPU comparison gives 5% overhead. If `Automatic` selects GPU while both devices are eligible, the planner comparison gives 31.25% overhead against CPU. With `Required(Gpu)` or a feasible `Preferred(Gpu)`, the CPU strategy is ineligible. These point estimates illustrate reference selection. Formal acceptance still requires V02.

## First cross-library workload

### W01 · Exercise a chain of coupled harmonic oscillators

Use an open chain of $N$ identical masses $m>0$ with displacements $q_i$ from equilibrium and velocities $v_i$. Each mass has its own restoring spring of stiffness $k>0$. A spring of stiffness $c\geq 0$ connects each adjacent pair once. The ends have no additional neighbors. This gives the planner genuine dependencies between sites. Setting $c=0$ recovers independent oscillators without changing the declarations.

Let $A_i$ contain the adjacent sites within the chain. Evaluate the local force first, then add the contributions from the left and right neighbors where present.

$$\dot q_i=v_i,\qquad m\dot v_i=-kq_i+c\sum_{j\in A_i}(q_j-q_i).$$

Retain the initial energy and observe the current energy at completed steps. Count each connecting spring once.

$$E=\frac{1}{2}\sum_{i=1}^{N}(mv_i^2+kq_i^2)+\frac{c}{2}\sum_{i=1}^{N-1}(q_{i+1}-q_i)^2.$$

| Library | What the workload exercises |
| --- | --- |
| [Math](MATH-DESIGN.md) | Share one site axis across displacement and velocity. Express neighbor reads explicitly and reduce the energy terms in a declared order. |
| [Physics](PHYSICS-DESIGN.md) | Compose the restoring and neighbor forces. Use `Dynamics` to generate a prescribed-step transition that evaluates all forces against the appropriate stage state. |
| [Compute](COMPUTE-DESIGN.md) | Prepare once for a fixed chain length. Bind the coupling at instantiation. Advance both state fields together, preserve outstanding neighbor reads and return independent observations. |

**Check** · In dimensionless units use $N=3$, $m=k=1$, $q(0)=(1,0,0)$ and zero initial velocities. Instantiate the same plan twice. With $c=1$, the initial acceleration is $(-2,1,0)$ and energy is $1$. With $c=0$, they are $(-1,0,0)$ and $1/2$. Advance the runs independently and verify that each retained energy stays fixed.

For an independent trajectory reference, decompose the initial displacement as $(1,1,1)/3+(1,0,-1)/2+(1,-2,1)/6$. The three terms have squared angular frequencies $1$, $1+c$ and $1+3c$ respectively. For each term, use its angular frequency $\omega$ and multiply the term by $\cos(\omega t)$ for displacement and by $-\omega\sin(\omega t)$ for velocity. Sum the three contributions to each field. At zero coupling only the first mass moves.

Compare individual steps with an independent implementation of the same discrete method. Check convergence to the continuous solution at fixed physical time as the step shrinks. Allow for integration error in live energy.

The small case checks correctness. Use representative chain lengths and observation schedules for V02 and V03. A later stochastic forcing case must satisfy V01 separately.

#### Native reference evidence

The [independent W01 fixture and protocol](https://github.com/dingyisun0101/staged-physics/tree/25126527e75ef0359e4750668ddaefe09910f75c/verification/w01) use classical RK4 with a fixed step of 1/64, binary64 arithmetic and a fixed energy reduction tree. The [native measurement record](https://github.com/dingyisun0101/staged-physics/blob/25126527e75ef0359e4750668ddaefe09910f75c/docs/verification/w01-native.json) covers one CPU thread, four CPU workers and an RTX 4090. All three ran the same initial data and returned an energy observation to the host every 64 steps.

For the first staged comparison, reproduce the inputs, arithmetic order, observed outputs and resource grants in that protocol. Verify the three-mass limit and complete reference outputs before timing. Rerun native candidates alongside the staged code under a predeclared paired sampling plan. The archived native timings establish historical baselines only. See the [paired results](#backend-and-planner-qualification) for the subsequent combined grant.

#### Staged CPU correctness

The [public spring-chain example](https://github.com/dingyisun0101/staged-physics/blob/68ff2c850ef945971c8e433fee64906a4846e2ee/examples/spring_chain.rs) composes [math](https://github.com/dingyisun0101/staged-math/tree/6b0b9e7e8c7111c495303bbb3cce32a20278c3a0) and [compute](https://github.com/dingyisun0101/staged-compute/tree/e3b0be26b6d0375f9cf4ab8f80b196b8d83853a9) on one CPU thread. The [comparison record](https://github.com/dingyisun0101/staged-physics/blob/f2b28543e4c6505748d213dcf2a3305657eef581/docs/verification/w01-staged.json) covers both full workloads, repeat runs and five independent Git consumers. All 42 initial and scheduled energy readings and both final fields for each workload matched the independent solver byte for byte. The [reproduction guide](https://github.com/dingyisun0101/staged-physics/blob/f2b28543e4c6505748d213dcf2a3305657eef581/docs/CONTRACT.md) describes the checks.

#### Backend and planner qualification

The [matched W01 results](https://github.com/dingyisun0101/staged-physics/blob/e4699596052a7540ff9286e1036720152db34a80/docs/W01-RESULTS.md) satisfy G01 for the two specified workloads and the recorded i9-13900KF and RTX 4090 configuration. The [fixed protocol](https://github.com/dingyisun0101/staged-physics/blob/e4699596052a7540ff9286e1036720152db34a80/verification/w01/QUALIFICATION.md) uses 19 complete randomized rounds per workload and the same deterministic input and output contract. Every output digest matched. All 16 one-sided bounds passed, including the comparison with a split-domain mixed native implementation. The maximum bound was 1.08834 on the large four-worker CPU case. The [raw timings](https://github.com/dingyisun0101/staged-physics/blob/e4699596052a7540ff9286e1036720152db34a80/docs/verification/w01-paired.json) preserve setup, recurring and completion times separately.

Automatic placement selected resident CUDA for both sustained workloads. The current planner chooses between a host implementation and one registered resident block. The mixed implementation is an independent comparator. The evidence covers this operation set and grant. New operations, grants, hardware and stochastic workloads need their own verification.

## Next cross-library workload

### W04 · Interacting particles with changing neighborhoods

The next workload exercises changing interaction partners and irregular access as particles move. The prepared program must keep working when the neighbors change. Per [C03](COMPUTE-DESIGN.md#c03--fix-logical-dimensions-during-preparation), the extents of the particle and component axes can stay fixed while the occupied pairs vary. Particle identity must survive any provider-specific reordering used to improve locality.

| Owner | Responsibility in this workload |
| --- | --- |
| Math | Express positions on shared particle and component axes. Supply independently usable operations for finding pairs. Preserve logical indices through any spatial reordering. |
| Physics | Define the interaction law, physical eligibility and which quantities evolve. Evaluate position-dependent interactions against the state required by the integration stage. |
| Compute | Prepare the dependencies and manage per-run storage within the grant. Keep unpublished work private and account for recurring search and transfer costs. |

**Space** · W04 supports [open and periodic geometry](MATH-DESIGN.md#m07--separate-spatial-geometry-from-pair-search). For geometric interactions use the direct displacement in open space and the nearest image in an axis-aligned periodic box. A wraparound neighbor may be across several faces at once. Search implementations must find these pairs without duplicating their contributions or changing authoritative positions.

The [legacy cell traversal](https://github.com/dingyisun0101/staged-math/blob/3cb112a8d66dfeb47b70d08988c329ddb9564097/legacy/src/structure/spatial/native.rs) supplies unordered candidates from nearby cells. It is a reuse candidate. Its cell boundaries, clipping and traversal order do not define the physical model.

**Direction** · W04 supports [unordered and directed pairs](MATH-DESIGN.md#m08--declare-unordered-or-directed-pairs). Discovery can share a distance calculation for the two orientations. The model decides which directions are eligible, how a connection evolves and what each endpoint receives.

W04 covers both kinds of interaction.

- **Geometric interactions** derive their current membership from positions at the required integration stage. Search structures can be rebuilt. A change in storage or traversal order must preserve physical membership.
- **Persistent connections** can form, evolve and break through explicit [transitions](PHYSICS-DESIGN.md#p04--combine-independent-interaction-contributions). A pair leaving the search neighborhood remains connected until the model breaks the connection. Force evaluations and observations only read connection state. A rejected trial cannot publish a change.

**Timing** · W04 checks formation and breakage only at declared step boundaries. In a post-integration update, advance the motion with the current connections, evaluate changes at the integrated endpoint, then publish motion and connection state together. Repeat the boundary rule for every applicable logical step inside a batch. A restart at a completed boundary continues from the published membership without repeating that boundary. W04 can miss a brief contact between checks.

Each new connection receives an [independent logical ID](PHYSICS-DESIGN.md#p07--give-each-persistent-connection-its-own-identity). Reconnecting the same endpoints starts a new lifetime. Checkpoint the IDs, logical endpoints, active membership, attributes and any state needed to assign future IDs and continue the evolution. Restoring a run must preserve differences between histories even when the current positions coincide. Rebuilding the spatial index must leave these differences intact.

**Check** · Compare geometric membership and forces with an independent all-pairs calculation as a pair enters and leaves range. Separately check formation, evolution and breakage against a known sequence of connection states. Compare uninterrupted and restarted trajectories, including a restart while a connected pair is outside the search radius. Repeat after a storage permutation. Apply the existing replay and sustained-cost criteria to both cases.

The [single-pair compute test](../tests/relation_state.rs) uses scripted motion and a two-step connection lifetime. Two runs reach the same positions with different connection states. After export and import into a separately declared host plan, each run reproduces its uninterrupted checkpoint bytes through the break step. This check covers publication and restart for fixed endpoints.

The [physics identity tests](https://github.com/dingyisun0101/staged-physics/blob/ff3104bb1e9b75bb745dc29be7560f4296eca3a4/tests/connection_identity.rs) start two connections on the same pair. ID 1 moves to another row and retains its indexed random mark. ID 2 retires. A restart followed by a new formation yields ID 3. Reversing input order preserves the marks and checkpoint bytes. Exhausting the ID space, including partway through a batch, leaves the previous host checkpoint unchanged.

This fixture uses a checked counter and orders accepted formations by explicit event keys. The numbering scheme belongs to the fixture. The identity test uses scripted events.

The [boundary checks](https://github.com/dingyisun0101/staged-physics/blob/c1e4bd3a96901eefa146dc9426ffd30471b85c20/verification/w04/README.md#connection-timing) exercise two springs in one relative coordinate. A brief encounter changes the motion at intermediate RK4 stages without issuing an ID. In the second case the final stage and the integrated endpoint give different formation and breakage decisions. Ordinary stepping, a batch and a restart agree on the endpoint decisions. A failed formation also discards the proposed motion.

The [three-particle geometry check](https://github.com/dingyisun0101/staged-physics/blob/b0fd8be564bde5a50e6592cc85e4e65b730bf9dd/verification/w04/README.md#open-and-periodic-geometry) uses one prepared host program. At the initial positions only the periodic measurement finds a neighboring pair across a corner. After the first step both measurements find a different partner. Membership and both force components agree with the expected values at four boundaries. A fresh consumer using only the [physics crate](https://github.com/dingyisun0101/staged-physics/tree/b0fd8be564bde5a50e6592cc85e4e65b730bf9dd) directly reproduced the corner displacement and force without a compute dependency.

For persistent connections, the law chooses the nearest or continuous image. The [image checks](https://github.com/dingyisun0101/staged-physics/blob/3e687d6fbdeff63f7f7f96899dcaa577df74343c/verification/w04/README.md#persistent-images) compare both rules at a half-box crossing and compare wrapped and unwrapped motion across multiple boxes. At restart in a box of length 10, the same positions yield displacements 4 and 14. Replaying through a further crossing preserves both values at each comparison and the complete checkpoint bytes. A rejected image update preserves the preceding archive. The documented examples ran in a fresh consumer of the default physics build.

The [native pair checks](https://github.com/dingyisun0101/staged-math/blob/42e4d10ce85d46616add52091dd047fcda44d3bd/tests/neighbors.rs) compare the direct scan and a reusable first-axis index with an independent integer reference. The [force check](https://github.com/dingyisun0101/staged-physics/blob/c2f9da17b7f6b6a0595da6468c0bb45c8348c235/tests/particle_geometry.rs) runs the native index on observed positions at four boundaries. Both geometries agree with the prepared all-pairs measurement on membership and every force component.

The [direction checks](https://github.com/dingyisun0101/staged-physics/blob/c2f9da17b7f6b6a0595da6468c0bb45c8348c235/verification/w04/README.md#independent-directions) track opposite signed images and independent connection lifetimes. At step 5 only the reverse link remains, outside the formation radius. A fresh plan resumes from that archive and reproduces the subsequent breakage, new IDs and final bytes of an uninterrupted eight-step batch. A separate consumer built the two search modes and a continuous connection using only the default physics dependency.

The [shared capacity checks](https://github.com/dingyisun0101/staged-physics/blob/235ea3cd03f301aeb65defda7ecc305832617391/verification/w04/README.md#shared-capacity) enumerate all 64 directed subsets on three particles under 27 assignments of limits. For all three counting rules, forward and reversed traversal agree with independent endpoint counts. A rejected proposal preserves the preceding archive. Separate runs demonstrate retention and replacement under a common plan. A standalone physics consumer ran the capacity example without compute.

[P08](PHYSICS-DESIGN.md#p08--allow-connections-to-compete-for-shared-capacity) validates a supplied set. [P09](PHYSICS-DESIGN.md#p09--choose-how-new-connections-compete) lets the model select new events by priority or maximum cardinality. The [native math checks](https://github.com/dingyisun0101/staged-math/blob/7382bdade8c8da084366832531f9e286f38ab932/tests/matching.rs) compare both masks against independent subset enumeration across all 1,024 undirected graphs on five vertices and all 19,683 assignments of incident, incoming and outgoing bounds from zero to two on a directed triangle.

The [physics selection checks](https://github.com/dingyisun0101/staged-physics/blob/eee9d61eea615e8f366f89e43967a0199547e94b/verification/w04/README.md#formation-selection) reproduce the same IDs and archive bytes after reversing discovery order at restart. With BC ranked first, priority selects BC and maximum cardinality selects AB and CD. Failure to issue a second ID leaves the preceding archive intact. A fresh consumer ran the documented example with physics and math alone, then repeated it offline with locked dependencies.

[P10](PHYSICS-DESIGN.md#p10--evaluate-deterministic-and-stochastic-connection-changes) permits deterministic and indexed stochastic connection changes. The [host checks](https://github.com/dingyisun0101/staged-physics/blob/65874fbf27a84c8839fcf05898e8f6a1e1fc9524/verification/w04/README.md#indexed-connection-trials) use formation probability 3/4 and breakage probability 1/4 per boundary. A [separate integer calculation](https://github.com/dingyisun0101/staged-physics/blob/65874fbf27a84c8839fcf05898e8f6a1e1fc9524/verification/w04/trial_reference.py) supplies binary64 sample bits for independent and paired cases and the full 16-boundary ID sequence for the independent case. The host transition matched every row. Restoring the experiment and checkpoint after three boundaries and reversing both row orders reproduced subsequent archive bytes. The last archive also matched one 16-step batch. A changed seed failed import. Retry after partial ID assignment and an exhausted boundary counter preserved the preceding archives. A fresh standalone consumer ran the documented example with locked physics and math revisions.

[P11](PHYSICS-DESIGN.md#p11--pair-corresponding-lifetimes-across-cases) separates a paired breakage draw from local ID assignment. The [host replay](https://github.com/dingyisun0101/staged-physics/blob/ae1f543ae21a450dbb4fb658453de25f0f00db3d/verification/w04/README.md#paired-lifetimes) gives AB local IDs 18 and 19 in different cases. Both retire at boundary 12 using pairing key 9. After reformation, key 10 retires both links at 14, where key 9 would have kept them. Each case reproduced its own checkpoint bytes after restart, reversed rows and an uninterrupted batch. A fresh consumer ran the independent and paired examples with just physics and math and repeated them offline with locked dependencies.

[P12](PHYSICS-DESIGN.md#p12--apply-optional-impulses-at-connection-changes) lets accepted events change velocity. The [impulse checks](https://github.com/dingyisun0101/staged-physics/blob/0eb90faa59bac6b8e5d6e4ebdee0d396a58aaa99/verification/w04/README.md#connection-impulses) cover unequal masses, a directed jump and rounding-sensitive sums. Two links on three particles formed together, persisted outside the search radius, broke and formed again with fresh IDs. Restart with reversed traversal and the five-step batch reproduced the reference archives. An exhausted ID counter discarded proposed velocities on both attempts. A fresh consumer ran the independent, paired and impulse examples with physics and math alone and repeated them offline with locked dependencies.

The [native particle model](https://github.com/dingyisun0101/staged-physics/blob/3efae982f2cbde78f6caa4ddc0009cfe9e1a3e64/docs/PARTICLES.md) combines geometric, persistent and single-particle forces in law order. One borrowed state supports instantaneous measurements and prescribed RK4 steps. The same spring law ran in a fresh physics consumer and again offline with locked dependencies. Its dependency graph contained physics and math alone.

The [coupled three-particle check](https://github.com/dingyisun0101/staged-physics/blob/3efae982f2cbde78f6caa4ddc0009cfe9e1a3e64/verification/w04/README.md#coupled-particle-motion) compares both search methods at every boundary with an [exact rational reference](https://github.com/dingyisun0101/staged-physics/blob/3efae982f2cbde78f6caa4ddc0009cfe9e1a3e64/verification/w04/particle_reference.py). Maximum cardinality accepted AB and BC over the higher-ranked AC. Both survived a step outside formation range and broke on the third boundary. Direct and indexed searches, reversed connection rows, restart from the second boundary and a three-step batch agreed on the final archive. Failure while issuing the second ID discarded the weighted motion and jumps.

**Setup and admission** · The [host workspace contract](CONTRACT.md#per-run-host-workspaces) implements the fixed-budget part of [C06](COMPUTE-DESIGN.md#c06--plan-predictable-storage-and-manage-variable-demand). Each host operation declares the maximum simultaneous numerical bytes of its scratch. Preparation includes opaque workspaces and managed tables alongside fields, private outputs and retained values before placement. Instantiation allocates the planned fixed storage independently for each host run. A resident plan charges its own provider storage and skips the host factories.

The [particle check](https://github.com/dingyisun0101/staged-physics/blob/d3316ef38ad4b4c83d950cec3571ec6ff3957f23/verification/w04/README.md#host-workspace-admission) admits the 184 bytes of fields and private outputs plus the motion and boundary budgets. The motion budget covers six particle tables, live rows, ordering and optional indexing. The boundary includes its own row and proposal tables, [bounded matching](https://github.com/dingyisun0101/staged-math/blob/413a403a05fb90517e36c47073b85aece2b7c781/docs/CONTRACT.md#fixed-matching-storage), ordering, selection and impulses. Both search modes passed at their exact grants and failed one byte below them. New consumers ran the compute example with a 24-byte budget and the [two-particle example](https://github.com/dingyisun0101/staged-physics/blob/d3316ef38ad4b4c83d950cec3571ec6ff3957f23/docs/PARTICLES.md#per-run-storage) with a 160-byte budget, then repeated both offline with locked dependencies.

**Recurring work** · Each step evaluates the force law four times. Each indexed term rebuilds its search at each stage. The four stages share the same connection order. The boundary resolves actual membership and selection within its declared bounds. Exceeding an active or candidate count fails before either predicate runs. A retry or in-place restore can reuse scratch. A new run from a checkpoint recreates it. Direct and indexed trajectories, reversed rows, restart, rollback and the complete batch still pass the coupled reference checks.

**Deferred fields** · The [particle declarations](https://github.com/dingyisun0101/staged-physics/blob/99ca57daf8034b64dce746c07f6bc41c0ea3d953/docs/PARTICLES.md#deferred-particle-fields) share ordered axes without duplicating the field data. [Checks](https://github.com/dingyisun0101/staged-physics/blob/99ca57daf8034b64dce746c07f6bc41c0ea3d953/verification/w04/README.md#deferred-particle-checks) reject equally sized unrelated axes, compare independent and grouped kinetic energy and reproduce a time-dependent drag trajectory after restart. Failure at the second boundary preserved the first clock, motion and event state on retry. Revision 2 of the coupled reference includes live mass and time fields. The two search modes passed with exactly 224 bytes plus the combined RK4, interaction and boundary budgets. Each rejected one byte less. A fresh consumer ran the example with only the `particles` feature and repeated it offline with locked dependencies.

**Variable storage** · A [host pool](CONTRACT.md#variable-host-tables) reserves a byte bound at preparation. Its tables share that reservation. The [checks](../tests/scratch.rs) filled a 16-byte pool, replaced the idle table with two smaller tables and observed no additional numerical buffer allocations under repeated identical demand. An optional table could fall back to the same computation. Mandatory failure rolled back the host step. A standalone consumer ran the documented compaction example and repeated it offline with a locked compute dependency alone.

**Sequential host operations** · The planner [shares managed caches](CONTRACT.md#sharing-host-tables-under-memory-pressure) only when separate reservations exceed the grant. The [checks](../tests/shared_scratch.rs) exercise local limits, simultaneous nested pools, partial grants, incompatible layouts, placement, rollback and resumption. Opaque values remain separate even when two factories return the same Rust type.

A standalone consumer of [the compute revision](https://github.com/dingyisun0101/staged-compute/tree/83c2a079c3fb00784e082eaaf659a6f140baad7d) built with no other dependencies. Two 16-byte pools ran under 44-byte and 28-byte grants. Both advanced the initial value from 4 to 14 in five steps and repeated offline with a locked dependency. The [coupled particle check](https://github.com/dingyisun0101/staged-physics/blob/8c2522b5b8d668336b664cce228f7f43c46e7e42/verification/w04/README.md#host-workspace-admission) reduced its indexed host reservation from 2,118 to 1,974 bytes by sharing motion and boundary rows. The same trajectory and checkpoint bytes survived import in both directions. This is a logical storage check. That check used variable pools in the coupled fixture.

**Fixed tables** · [Typed declarations](CONTRACT.md#fixed-host-tables) let compute preallocate matching tables once per host run under a tight grant. The [checks](../tests/fixed_tables.rs) verify exact type and capacity matching, simultaneous use inside nested workspaces, independent runs, recovery and placement. Sharing fixed tables first can preserve private variable caches.

A standalone consumer pinned [compute alone](https://github.com/dingyisun0101/staged-compute/tree/9c84529e126e56db254ecca113cd0aca0ba9c7e1) with default features disabled. Two operations each declared four fixed `u32` rows. Five steps advanced 4 to 14 with both a 44-byte private plan and a 28-byte shared plan. The locked offline repeat agreed.

The [built-in spring network](https://github.com/dingyisun0101/staged-physics/blob/a9c62406ccde50c5a6adbf2ab4a900b548a272b4/verification/w04/README.md#connection-order-and-host-storage) shared three 48-byte rows on the tested host. Four particles needed 1,443 bytes for priority or 2,342 bytes for maximum cardinality under the tight grants. With both layouts and rules, 32 steps and scalar observations made zero caller-thread Rust allocations from the first step. The three-particle reference reproduced its final archive after switching layouts in both directions. The mixed provider reused the host rows used to build adjacency and passed bitwise migration against the shared host plan. These checks cover storage and replay. The original timings predate this change. The later matched graph comparison includes it.

The [pooled particle boundary](https://github.com/dingyisun0101/staged-physics/blob/60f7916fe9a725112bb5616e19725d852a066d9d/verification/w04/README.md#host-workspace-admission) reserves three rows of the larger type because an active pair cannot propose formation in this fixture. The previous bound used three rows of each type. Reducing the reservation one byte below the first three proposals preserved the preceding checkpoint on both attempts. The two search strategies still matched the rational reference, including after restart. A fresh consumer ran both particle examples with the `particles` feature alone, then repeated them offline with locked dependencies.

**Device eligibility** · The [earlier cutoff comparison](https://github.com/dingyisun0101/staged-physics/blob/4af44a581225b49f86df98e9cee7f706051aa77a/verification/w04/README.md#cpu-and-cuda-cutoff-comparison) failed [V01](#v01--require-bitwise-replay-within-a-fixed-configuration) on equivalent inputs. The change to [Cartesian distance v1](MATH-DESIGN.md#m08--declare-unordered-or-directed-pairs) brought disagreements at the 4,096 independently rounded radii from 601 to zero. The expanded [CPU and CUDA checks](https://github.com/dingyisun0101/staged-physics/blob/ae5aefe566a58c734b9aef9209caf758d8d6c4b3/verification/w04/README.md#cpu-and-cuda-cutoff-comparison) matched all 14,349 lengths and 43,047 cutoff decisions, including three-component cases covering every finite exponent field. The math example ran independently and repeated offline with a locked dependency. The coupled particle fixture rejects the earlier checkpoint identity. This establishes the tested distance primitive on one device. Raw Rust particle callbacks still require host execution.

**Resident radial evolution** · The [typed radial law](https://github.com/dingyisun0101/staged-physics/blob/9c5b6621a19f668ea6e1fef4527ca56bf14c53c5/docs/PARTICLES.md#radial-interactions) uses the same distance-dependent coefficient for native evaluation, a host transition and a resident GPU implementation. The device gathers each particle's contributions in logical partner order, then integrates the motion and clock. The provider reuses RK4 scratch for the kinetic energy tree. A fresh consumer ran the native and deferred examples with only the `particles` feature, then repeated them offline with the locked dependencies.

The [device checks](https://github.com/dingyisun0101/staged-physics/blob/9c5b6621a19f668ea6e1fef4527ca56bf14c53c5/verification/w04/README.md#resident-radial-motion) matched 8,149 ordered geometry cases. For two open and 257 periodic particles the CPU and RTX 4090 agreed bitwise at every tested boundary on fields and energy, including restart, a four-step batch and verified migrations in both directions. The projected work is $n^2$ partner slots per step. Synthetic costs selected CPU and CUDA respectively. A required device plan cannot skip a host callback or connection boundary.

**Radial timing** · The [frozen comparison](https://github.com/dingyisun0101/staged-physics/blob/b4443747d790c07d771b1acec2cff9677628d562/verification/w04/RADIAL-PERFORMANCE.md) used one CPU caller and a resident CUDA provider. The first diagnostic motivated [reusing the first-axis index](https://github.com/dingyisun0101/staged-physics/blob/7b1b082293e583439931bccfde6e80896c7891b5/docs/PARTICLES.md#radial-interactions) for selective periodic cutoffs. The second supplied per-step cost estimates. Both diagnostics agreed on all sampled bits. Neither contributed a scored observation.

All 12 [paired comparisons](https://github.com/dingyisun0101/staged-physics/blob/6c0693cb7376555d822707f4902cdee187f0dbbd/docs/W04-RESULTS.md) passed V02. Automatic selected the indexed host at 64 particles and CUDA at 512. The upper bounds on recurring overhead relative to the fastest tested native strategy at each size were 0.33% and 0.93%. All 240 warm-up and timed invocations matched the diagnostic outputs bitwise. A separate [host allocation check](https://github.com/dingyisun0101/staged-physics/blob/6c0693cb7376555d822707f4902cdee187f0dbbd/tests/radial_allocations.rs) counted zero allocating calls on the caller across 64 steps and four energy observations after warm-up for each traversal.

**Mixed execution for persistent links** · Motion and exact capacity selection have different implementations. Keep motion resident on CUDA and run the existing exact selector on the CPU. This avoids requiring a second device implementation of ranked maximum-cardinality matching. It adds a synchronization boundary at every weighted endpoint. [Mixed placement](CONTRACT.md#mixed-placement) is explicit in the prepared plan and checkpoint. Automatic placement requires transfer prices for the mixed offer. A pure GPU requirement always excludes host selection. Reconsider a fully resident solver if repeated transfers dominate or strict device workloads need this law.

The [spring network](https://github.com/dingyisun0101/staged-physics/blob/15c154089faa32723209de45f0aa675d4750465b/docs/PARTICLES.md#persistent-spring-networks) uses ranked, fixed unordered slots and nearest images. Its [correctness tests](https://github.com/dingyisun0101/staged-physics/blob/9ddd52b6363bed993328d83a062820b24437bc98/verification/w04/README.md#mixed-spring-networks) reproduce the rational three-particle trajectory, both migration directions, exhausted-ID recovery and a 257-particle periodic case with repeated endpoint pairs. A fresh consumer ran both host and mixed paths with locked dependencies. Selection costs in these checks were synthetic.

**Persistent spring timing** · Three excluded diagnostics calibrated CPU and mixed work, both directions of transfer and synchronization. The [frozen comparison](https://github.com/dingyisun0101/staged-physics/blob/e6d89145b6f65378d44e5102695f430437410c3e/verification/w04/NETWORK-PERFORMANCE.md) included exact selection at every weighted endpoint and synchronized observations every 16 steps. The native references were direct CPU, indexed CPU and CUDA motion with host selection.

All 12 [paired comparisons](https://github.com/dingyisun0101/staged-physics/blob/c306d4d9b3687bfbc62a520af1453289cda66c0b/docs/W04-NETWORK-RESULTS.md) passed V02. Automatic chose indexed CPU at 64 particles and mixed execution at 512. Its upper bounds on median recurring overhead against the fastest measured native strategy were 0.65% and 0.04% respectively. The largest bound was 0.81% for required mixed execution at 512. Each size had bitwise agreement across diagnostics, warm-ups and scored runs for all sampled energies, connection IDs and issue counters, final fields, clock and completed step count.

**Connection storage** · After the timing campaign, the [lifetime index](https://github.com/dingyisun0101/staged-physics/blob/1a735c499b4879e614d760fd918734f3f65a9127/src/boundary.rs) began checking the prior permutation against current IDs before sorting. The [storage and recovery checks](https://github.com/dingyisun0101/staged-physics/blob/1a735c499b4879e614d760fd918734f3f65a9127/verification/w04/README.md#connection-order-and-host-storage) cover changed ordering on restore and repeated formation and retirement. With four particles and either selection rule, the caller made zero Rust allocation or reallocation calls during 32 host steps and their scalar energy observations. Owned field readbacks allocate separately. The measured timing bounds above apply to the frozen comparison.

**Particle CUDA storage** · [Live scalar reads](CONTRACT.md#execute-observe-and-restore) use a caller-owned result slot. Initial reductions still create owned snapshots. Each particle run now captures its fixed RK4 and kinetic reduction launches against its private buffers. The mixed provider also captures the velocity jump. A restore captures fresh graphs.

In the [257-particle allocation checks](https://github.com/dingyisun0101/staged-physics/blob/fc7f53518527c33de58d60c8eba3675ceb722687/verification/w04/README.md#cuda-launch-and-observation-storage), each provider made two Rust allocation calls on the caller during its first step in a fresh process. An independent run and its restored continuation made zero while stepping and reading energy. Before this change the same checks counted 12 recurring calls per resident step, 14 per mixed step with an impulse and five per energy read. The counts exclude CUDA driver and device allocations. The original radial and spring comparisons predate graph capture for particles.

**Matched graph performance** · Both [native and staged drivers](https://github.com/dingyisun0101/staged-physics/blob/68b11064c61154b5a982721a31ff7356700cb5c5/verification/w04/GRAPH-PERFORMANCE.md) captured their RK4 and energy schedules and the optional velocity update. Setup includes graph capture and upload. The [new timings](https://github.com/dingyisun0101/staged-physics/blob/4baf61329ecb958f7a19e13f0119b0f1ab2d72fb/docs/W04-GRAPH-RESULTS.md) passed all 24 recurring comparisons. The largest one-sided upper bound on median overhead was 1.38% for required CPU versus native indexed CPU in the 512-particle network. At 64 particles Automatic selected indexed CPU for both models. At 512 it selected resident CUDA for radial motion and mixed execution for the network. Its largest upper bound versus the fastest measured native path was 0.95%.

The [audit](https://github.com/dingyisun0101/staged-physics/blob/4baf61329ecb958f7a19e13f0119b0f1ab2d72fb/verification/w04/audit_graphs.py) verified 528 numerical payloads against the earlier archives, recomputed final energies and checked rank decisions from the paired times. Seven individual ratios exceeded 1.10. V02 concerns the median. The comparison leaves the speed effect of graph capture alone unresolved.

**Automatic at uncalibrated sizes** · The [fixed protocol](https://github.com/dingyisun0101/staged-physics/blob/29b17939567ab5da7891b41ca906d8a08ed931bf/verification/w04/HOLDOUT.md) reused both graph projections unchanged. Each model ran for 128 steps at 48, 68, 84, 88, 128, 320 and 544 particles. Of the [42 paired comparisons](https://github.com/dingyisun0101/staged-physics/blob/4dab208aa7ab4dd55a35d4ed027934bfc4f35ef8/docs/W04-HOLDOUT-RESULTS.md), 38 met V02. Automatic passed against every eligible native path in 10 of the 14 cases. It switched away from indexed CPU too early in four cases. The one-sided upper bounds on median overhead versus indexed CPU were 69.30%, 27.60% and 21.31% for radial motion at 68, 84 and 88 particles and 12.37% for the network at 88. These fits fail V03 across the tested range.

The upper bound against the native counterpart of the selected path was at most 1.53% in every case. The [replay](https://github.com/dingyisun0101/staged-physics/blob/4dab208aa7ab4dd55a35d4ed027934bfc4f35ef8/verification/w04/audit_holdout.py) verified all 1,204 invocations against each case's native direct CPU output. Raw timings include initialization and completion separately. At 128 particles CUDA saved 17.83 ms of recurring radial work against indexed CPU, while the total including setup and completion was 413.93 ms versus 176.40 ms.

**Multi-point device profiles** · A [profile](CONTRACT.md#device-cost-profiles) supplies measured CPU and resident costs at several item counts. The [implementation](../src/profile.rs) uses exact knots or integer interpolation between adjacent counts during preparation. A different placement or provider or a count outside the range supplies no cost. Required and feasible preferred choices still take precedence. The existing linear projection remains available.

The [validation protocol](https://github.com/dingyisun0101/staged-physics/blob/aab10d46e41c1145231cc6d468b1bae486c9f9f2/verification/w04/PROFILES.md) used the earlier seven sizes per model for training. At ten fresh sizes per model, [all 60 comparisons](https://github.com/dingyisun0101/staged-physics/blob/e7e83e22dcd3535cac9279f13bf433636525c952/docs/W04-PROFILE-RESULTS.md) met the recurring timing criterion. Automatic selected the path with the lowest native recurring median in 19 of 20 cases. At 112 radial particles it selected CUDA while indexed CPU was faster. The upper bound there was 3.71%, the largest measured. Four of 1,140 individual ratios exceeded 1.10, all in the network comparison.

The [audit](https://github.com/dingyisun0101/staged-physics/blob/e7e83e22dcd3535cac9279f13bf433636525c952/verification/w04/audit_profiles.py) reconstructed both profiles, checked the prepared costs with rational interpolation and verified all 1,720 numerical outputs against their respective native CPU references. V03 holds for this panel of sizes and eligible strategies. At 192 particles the profile underestimated native radial CUDA time by 11.76% while still ranking the paths correctly. The ranking evidence does not establish precise timing prediction or a paired speedup over the earlier study.

**Planner-managed CPU execution** · A [CPU profile](CONTRACT.md#planner-managed-cpu-execution) supplies measured serial and pooled costs for one tagged transition at a declared worker count. Preparation chooses the cheaper CPU path even under `Required(Cpu)`. For Automatic it compares that cost against any eligible resident path, including priced mixed transfers once. Pool provisioning and interpolation belong to setup. Dispatch and joins count toward every step.

For [typed radial and network RK4](https://github.com/dingyisun0101/staged-physics/blob/ef6eccc2796b01a5092d8e195cb57ac58606f4c0/docs/PARTICLES.md#serial-and-parallel-cpu-placement), each worker owns disjoint force rows. The [incident traversal](https://github.com/dingyisun0101/staged-math/blob/65c82f357545bfbc6176f28c2eb0b0e8bcea3326/src/neighbors.rs) gathers each endpoint in ascending partner order with canonical orientation. The parallel path evaluates each geometric pair twice. Ordered live springs, exact selection and impulses remain serial. Comparisons against the indexed serial path include both search and scheduling differences.

The [four-worker protocol](https://github.com/dingyisun0101/staged-physics/blob/9c55f721ba35caf2951b7ab81155abebf03943ae/verification/w04/PARALLEL.md) used five calibration sizes and five separate validation sizes per model. At 16, 60, 104, 176 and 336 particles both `Required(Cpu)` and Automatic chose four workers for both models. That strategy had the lowest native recurring median in all ten cases. The [80 paired comparisons](https://github.com/dingyisun0101/staged-physics/blob/c334248e75f6156692a3c297f063577297e61873/docs/W04-PARALLEL-RESULTS.md) met V02. The largest upper bounds on median overhead were 5.07% for the fixed pool, 5.03% for `Required(Cpu)` and 5.92% for Automatic.

The [audit](https://github.com/dingyisun0101/staged-physics/blob/c334248e75f6156692a3c297f063577297e61873/verification/w04/audit_parallel.py) verified all 1,560 outputs bitwise against their native references. Of 1,520 paired ratios, 22 exceeded 1.10. Separate dispatch checks with the measured profiles selected serial CPU for 8 radial particles and mixed execution for 544 network particles. These calibration endpoints carry no independent timing verdict.

**Worker ceiling** · The [CPU grant](CONTRACT.md#planner-managed-cpu-execution) now admits several measured counts under a ceiling. One pool shared across plans avoids allocating separate pools for each alternative. Narrower plans bound the concurrent region groups within that pool. This permits a smaller count to win for a smaller workload. Measurements must reflect that grouping and the available pool. [Functional checks](../tests/worker_ceiling.rs) cover ranking, eligibility, execution and failure order. The earlier four-worker results predate this change.

**Worker ceiling qualification** · With two, three and four workers eligible, the [frozen protocol](https://github.com/dingyisun0101/staged-physics/blob/b0e88d27a7f4470b4ac65a5aa563157b10b545ee/verification/w04/WORKER-CEILING.md) measured both models over 128 steps at each of six validation sizes. Of [168 paired comparisons](https://github.com/dingyisun0101/staged-physics/blob/036392e64b6ad9a52a0eef6f2e719e5290bbc35d/docs/W04-WORKER-CEILING-RESULTS.md), 160 met V02. All 140 comparisons at 60, 104, 176, 336 and 512 particles passed. Both policies selected their fastest eligible native strategy by recurring median in ten of twelve cases. The [audit](https://github.com/dingyisun0101/staged-physics/blob/036392e64b6ad9a52a0eef6f2e719e5290bbc35d/verification/w04/audit_ceiling.py) checked all 2,922 outputs against the native references and earlier archives. The [208 individual ratios above 1.10](https://github.com/dingyisun0101/staged-physics/blob/036392e64b6ad9a52a0eef6f2e719e5290bbc35d/docs/verification/w04-ceiling/outliers.csv) are included in the original samples.

All eight misses occurred at 16 particles. Native two-worker execution had the lowest median for both models. Against it, the one-sided upper bounds on median overhead for `Required(Cpu)` and Automatic were 11.003% and 10.404% for radial motion and 21.07% and 19.89% for the network. Both network policies also missed against three native workers. Individually selected network widths of two and three missed against their matching native pools. **V03 remains unqualified for the complete panel.**

At this size the [force pass](https://github.com/dingyisun0101/staged-physics/blob/b0e88d27a7f4470b4ac65a5aa563157b10b545ee/src/radial.rs#L61-L94) has two groups of eight rows. Each selected limit admits both groups to the same four-thread pool. The [dispatcher](../src/transition.rs) only groups them further if their count exceeds the selected limit. This makes changing the selected count alone an insufficient remedy. The comparison cannot attribute the gap to scheduling alone.

At 512 particles Automatic chose four workers for radial motion and mixed execution for persistent springs. For the network, mixed execution took 1,205.894 ms of recurring work against 1,235.533 ms for staged `Required(Cpu)`. Including one-time setup and completion, the respective median totals were 1,529.714 and 1,235.732 ms. The native recurring ranking changed between the 336- and 512-particle network cases.

**16-particle CPU diagnostic** · The [separate study](https://github.com/dingyisun0101/staged-physics/blob/d838a17d2891effc3c56ffdd35b896a7b284f7c2/docs/W04-SMALL-RESULTS.md) measured 41 paired rounds with forced worker selections. At the original eight rows per region, a two-worker plan in the four-thread pool added 227 µs for radial motion and 294 µs for the network over 128 steps compared with the same selection in a two-thread pool. These differences exclude setup and completion. In a separate instrumented build the largest network difference occurred in geometric force evaluation and its join. The [replay](https://github.com/dingyisun0101/staged-physics/blob/d838a17d2891effc3c56ffdd35b896a7b284f7c2/verification/w04/small/audit_small.py) checked all 2,408 outputs against the published numerical references.

With four workers selected, four rows per region reduced recurring time by 20.24% and 23.99% respectively. The independent native driver also improved. The [paired median overheads](https://github.com/dingyisun0101/staged-physics/blob/d838a17d2891effc3c56ffdd35b896a7b284f7c2/docs/verification/w04-small/tables.md) against native four with the same smaller regions were 4.88% and 7.40%. Under the two narrower limits the four regions still formed just two groups. Network overhead against matching native pools remained 18.74% and 12.74%. The diagnostic left the original eight-row kernel and V03 verdict unchanged.

**Adaptive force regions** · The [physics kernel](https://github.com/dingyisun0101/staged-physics/blob/87ee8c849717bf42c552427de9e4bff139ee19b9/src/radial.rs) sizes the force regions from the selected concurrency and field length. The pool and its grant remain unchanged. After a regression at twelve particles the corrected rule preserves eight-row regions below sixteen particles. The [CPU comparison](https://github.com/dingyisun0101/staged-physics/blob/87ee8c849717bf42c552427de9e4bff139ee19b9/docs/W04-ADAPTIVE-RESULTS.md) checked 22 model and size cases at widths two, three and four. All 5,566 outputs in the corrected collection matched the numerical references byte for byte. At 16 particles the paired recurring median with four workers fell 19.32% for radial motion and 23.00% for persistent springs. The upper bounds against matching adaptive native four were +5.34% and +8.30%. Each narrower plan missed at least one native reference at that size.

The [paired results](https://github.com/dingyisun0101/staged-physics/blob/87ee8c849717bf42c552427de9e4bff139ee19b9/docs/verification/w04-adaptive/corrected/comparisons.csv) met the 10% upper bound against the previous staged implementation for 62 of 66 combinations. Four missed, both models at 28 particles with four workers, radial at 60 with two and network at 60 with three. The latter two used eight rows in both builds. Only 41 of 66 combinations met the bound against both native controls. This CPU check forced individual counts. It leaves the worker ceiling panel and Automatic unqualified across the full range.

**CPU scheduling diagnostic** · The [dispatch study](https://github.com/dingyisun0101/staged-physics/blob/989a4c12d3e73d31d6afcecf8351174ba15b1045/docs/W04-DISPATCH-RESULTS.md) compared two- and three-worker plans in the shared four-thread pool with staged pools sized to the selected count. At 60 network particles, recurring time increased 44.37% and 53.67% respectively. With equal contiguous regions on both sides, differences remained 36.61% and 35.61%. The four-worker plan still had the lowest staged recurring median at that size. The [replay](https://github.com/dingyisun0101/staged-physics/blob/989a4c12d3e73d31d6afcecf8351174ba15b1045/verification/w04/dispatch/audit_dispatch.py) verified all 5,160 outputs against the corrected adaptive references.

At 16 network particles with two workers selected, the traced shared plan added 121 µs per 128 steps after the last callback. At 60, the largest time difference occurred between the first callback start and last end. The median fraction of that interval with two callbacks active fell from 88.28% to 45.70%. With three it fell from 66.33% to 21.24%. At 28, both native and shared four-worker timings varied with observed overlap. Callback intervals include preemption. The evidence does not distinguish executor decisions from host scheduling. The diagnostic changed no production code.

**Explicit CPU dispatch** · Keep the current dispatcher. The [isolated comparison](https://github.com/dingyisun0101/staged-physics/blob/9f1ac5e2d0fdf53f3db87d0824517b969d763be4/docs/W04-EXPLICIT-RESULTS.md) preserved the worker ceiling, region boundaries, deterministic error order and join before publication. At 60 network particles a tree of Rayon joins reduced recurring time by 3.95% with two workers. Assigning groups to specific threads through a pool broadcast saved 6.30% with three. Neither improved both widths under the [predeclared criteria](https://github.com/dingyisun0101/staged-physics/tree/b809d6161ef80639ae0dc0982ca963989abf6ba5/verification/w04/explicit). Both increased recurring time by 15–19% for the narrower radial plans at 60. The [audit](https://github.com/dingyisun0101/staged-physics/blob/9f1ac5e2d0fdf53f3db87d0824517b969d763be4/verification/w04/explicit/audit_explicit.py) verified all 5,160 outputs against the reference bytes.

In this collection the current shared and exact staged pools differed by +0.40% and +6.42% at 60 network particles with two and three workers. The much larger gap above did not recur. The build path and host conditions differed. At 16 network particles the current four-worker plan still had an upper endpoint of +10.79% against native four. Tracing altered the compiled radial loop and shifted recurring medians by up to +17.60%. Base performance decisions on uninstrumented pairs.

**Capacity-specific CPU calibration** · The [CPU-only panel](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/W04-ACTUAL-RESULTS.md) measured serial execution and each parallel width under grants of two, three and four. Six profiles were frozen before independent validation. All 7,434 outputs matched reference bytes. Automatic reproduced every ranking. It met all eligible staged bounds in 49/54 cases and all native bounds in 43/54. Of the 18 cases at sizes held out of calibration, 16 passed both panels. All six cases at 60 passed. The [decisions](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/verification/w04-actual/decisions.csv) record each pool capacity and worker count.

The five staged misses all selected three in a pool of four. [Forced-width comparisons](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/verification/w04-actual/widths.csv) found an alternative meeting the native bounds in four of the eleven native misses. No forced width met all native bounds for 8 or 12 network particles at any capacity or for 16 at capacity four. This diagnostic leaves the executor, public profile API and production choices unchanged.

**Remaining work** · Separate stability of the calibration across independent measurement windows from recurring costs in small networks. A fixed penalty inferred from a single shared-to-exact comparison lacks support. The earlier four-worker V03 result applies only to its original grant and references. Other machines, worker counts and exact accelerator crossover sizes remain open. Mixed network execution requires the CPU for exact selection. It cannot satisfy a pure GPU requirement. Additional mixed strategies, fully resident matching, indexed device search, pooling device replicas and allocation accounting across threads and devices remain open. The owner must enforce the declared maximum inside an opaque Rust workspace.

## Validation before expansion

### G01 · Qualify both CPU and GPU before adding operations

Start with only the operations needed by the standalone consumers and the [spring chain](#first-cross-library-workload). Resolve problems with data layout, scheduling and transfers while this set is small. The backends can progress at different rates. Expand the operation set only after both backends and the planner pass the following checks.

Verify the standalone builds under R01–R03. For each execution case below, record the actual providers, check the W01 results against the independent references and apply [V01–V03](#verification-and-performance-baselines). Require bitwise replay within each fixed configuration and use the declared tolerances for floating-point comparisons across configurations. Qualify sustained time separately for every representative workload after correctness and replay pass.

| Selection | Evidence required |
| --- | --- |
| `Required(Cpu)` | Verify CPU execution and qualify against the optimized native CPU implementation. |
| `Required(Gpu)` | Verify GPU execution and qualify against the optimized native GPU implementation. A CPU fallback cannot satisfy this case. |
| `Automatic` | Grant both devices with no device preference. Qualify the selected plan against the fastest eligible native strategy, including mixed execution where applicable. |

**Check** · If both backends pass but automatic placement misses the V02 ceiling, keep the operation set unchanged. The same applies when GPU evidence is missing or a timing bound is inconclusive. Continue correcting and verifying the initial workload until all cases pass.

## Implementation sequence

1. Exercise the [compute interface](#compute-interface) with the [standalone consumer](#first-standalone-compute-consumer).
2. Establish numerical references and matched native performance baselines under the [performance acceptance rule](STAGED-SUITE-ARCHITECTURE.md#performance-acceptance).
3. Exercise the [coupled spring chain](#first-cross-library-workload) through the public interfaces of all three libraries.
4. Complete [validation on both backends and the planner](#validation-before-expansion) before expanding the operation set.
