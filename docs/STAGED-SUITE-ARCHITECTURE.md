# Staged suite architecture

**Refactor specification** · Framework decisions F01–F12 · Technical decisions T01–T10

The staged suite lets scientists declare data, transformations, constraints and observations. The framework uses those declarations to prepare a reusable execution plan. The plan must preserve scientific meaning and achieve performance comparable to an optimized native implementation on **each representative workload under sustained load**.

This specification describes the target architecture. Each check is an acceptance criterion for future work. The [current compute contract](CONTRACT.md) describes the existing implementation.

[Ownership](#scope-and-ownership) · [Framework](#framework-decisions) · [Technical design](#technical-decisions) · [Reproducibility](#numerical-reproducibility) · [Performance](#performance-acceptance) · [Open details](#details-for-library-design)

## Scope and ownership

Scientific notation can hide the cost of intermediate values, memory traffic and synchronization. A reusable plan should expose dependencies, data lifetimes and opportunities for reuse across library boundaries. The library that owns a scientific rule defines which transformations preserve it. The planner chooses among the permitted implementations.

**No implicit casts anywhere in the suite.** Every domain inclusion or numerical type conversion requires an explicit operation, even when exact or widening. Preparation may select the first representation of an unbound value. A selection policy, device transfer, provider or optimization can never authorize a cast.

| Owner | Responsibility |
| --- | --- |
| Scientific application | Defines the model, parameters, required observations and scientific acceptance conditions. |
| `staged-physics` | Defines physical state, laws, admissibility, interactions, evolution and observables. Expresses them through mathematical objects and transformations. |
| `staged-math` | Owns mathematical domains, index meaning, numerical representations, precision rules, algorithms and mathematical encoding. Supplies structural facts and permitted implementations to compute. |
| `staged-compute` | Owns the common logical representation, dependency and lifetime analysis, execution plans, allocation, scheduling, transfers and checked completion. |
| Scientific Workflow | Owns experiment dispatch, resource grants, run organization, observation schedules and recording. Numerical scheduling stays within the granted resources. |

### Lifecycle

| Stage | What becomes available |
| --- | --- |
| Declare | Independent descriptions of quantities, expressions, state changes and measurements. A completed chain records one composite transformation. |
| Prepare | The reachable graph, resolved constraints, eligible implementations, lifetime analysis and a reusable execution plan. |
| Instantiate | Independent numerical state, initial values and run-specific workspaces. Runs may share the immutable plan. |
| Execute | One or more checked state transitions. The engine may overlap work internally and keep current values on a device. |
| Observe | An independent, host-accessible result at a completed boundary. Observation can recur between executions without advancing the state. |

## Framework decisions

### F01 · Describe the scientific computation

A program specifies the data, the transformations relating it, mandatory constraints, preferences and required outputs or effects. Ordinary scientific code need not manage buffers, device transfers or worker pools. A higher-level description should retain the same optimization opportunities as an equivalent lower-level description when both expose the same dependencies and constraints.

**Check** · Trace a composed operation through the layers. Identify any dependency or optimization opportunity lost solely because the operation crossed a library boundary.

### F02 · Separate identity, value and storage

A mathematical identity persists across updates. A logical version identifies which value a consumer reads. Physical storage may change or be reused while the identity persists. Retaining a historical value for later observation requires a separate storage decision.

`NewObject` creates an independent result identity. `ThisObject` advances the receiver's existing identity. These are the two destination modes. A chain has one destination policy and one composite result, which may contain several quantities. The interface excludes arbitrary writes into an unrelated third object.

**Check** · A new result leaves its source unchanged. An update preserves the receiver's identity. An old value remains usable until its last required read, even when storage is reused.

### F03 · Support coupled inputs and outputs

A transformation can read several values and produce several results. Receivers may be individual objects, tuples or structured scientific objects. The transformation exposes the constituent reads and writes. Coupled outputs are computed from the declared inputs and validated together before publication.

**Check** · A two-output transformation that needs both old inputs produces the same result regardless of physical write order. An invalid output prevents publication of the group during validation.

### F04 · Distinguish expressions from transitions

An expression describes a value for given inputs. It may depend on evolving state and has no authority to change that state. A transition describes which authoritative values advance. It may contain expressions. An expression cannot contain a state transition.

Ordinary deferred handles support expression construction. An explicit transition scope grants typed write access to selected state. Only those handles support `ThisObject` in a deferred computation. Preparation must also detect conflicting logical aliases that a borrow of separate Rust handles cannot reveal.

**Check** · A deferred write through an ordinary handle fails to type-check. A transition cannot acquire undeclared write authority through a view.

### F05 · Declare temporal semantics explicitly

`Transition::simultaneous` makes every chain read the same starting state. Overlapping writes are invalid. `Transition::ordered` makes later chains see earlier writes. Within either mode, operations in one chain compose in the written order. A coupled transformation always follows its own declared input dependencies.

**Check** · Start with x = 2 and y = 5. Declare x ← x + 1 followed by y ← y × x. Simultaneous execution yields (3, 10). Ordered execution yields (3, 15).

### F06 · Observe without advancing state

Authoritative state is observable at successful execution boundaries. A derived measurement can be requested later if its dependencies are available. Measurements declared before preparation can influence planning. Retain any transient value that must remain accessible and cannot be reconstructed. A live expression evaluated today cannot recover yesterday's value without the necessary historical data.

Derived expressions follow the current state by default. An explicit `.at_initialization()` retains the result for each run at its initial boundary. The choice is independent of destination identity.

Observation returns a host-accessible value after any necessary transfer. A derived expression can run on the device so that only its result needs to reach the host. Observation preserves authoritative values, step count and stochastic coordinates. It must not silently replay past transitions. Scientific Workflow determines when results are requested and recorded.

**Check** · Repeated read-only measurements leave the subsequent trajectory unchanged. A missing historical dependency produces an explicit failure.

### F07 · Declare selection policy

| Policy | Meaning |
| --- | --- |
| `Required` | Satisfy the constraint or return an error. |
| `Preferred` | Honor the choice whenever feasible under mandatory constraints, including when another choice is projected to be faster. Report an unmet preference and its reason. |
| `Automatic` | Seek the best projected performance among the admissible choices left by requirements and feasible preferences. Omission has this same meaning. |

The execution context supplies resources and defaults. Programs and operations can refine those defaults. Selection records constraints before joint resolution. Scientific semantics, explicit precision requirements, ordering and resource ceilings remain mandatory at every scope. Reject inadmissible policy combinations at compile time wherever the types establish the conflict.

**Check** · With an unavailable GPU, a GPU requirement fails and a GPU preference permits a reported fallback. With two eligible devices, a feasible GPU preference wins even when the CPU has the lower estimated cost.

### F08 · Prepare once and adapt within bounds

Resolve stable decisions in preparation. Preserve alternatives and selection rules when necessary facts become available only at runtime. The resulting plan is reusable across independent runs. Runtime selection must remain within the prepared alternatives and preserve all constraints. Autonomous replanning and continuous tuning are outside the initial design.

For operations that offer [serial and parallel CPU execution](CONTRACT.md#planner-managed-cpu-execution), rank complete steps on the caller and at each profiled worker count within the resource ceiling. Choose the least projected recurring time during preparation. Prefer fewer workers on ties. Never infer a cost for an unmeasured worker count. A CPU requirement admits all these strategies. Under Automatic, compare the best eligible CPU cost with eligible accelerator costs. Preserve the operation's declared order and failure boundaries across partitions. Count pool creation once and include dispatch and joins in recurring work.

A [device cost profile](CONTRACT.md#device-cost-profiles) can supply measured per-step costs at several work sizes for one provider and placement class. Interpolate between neighboring measurements once during preparation. Include observations at the intended cadence and price mixed transfers once. Missing coverage leaves the cost unknown. Validate a profile with fresh sizes before relying on its placement decisions.

When eligible alternatives lack comparable estimates, [bounded setup calibration](CONTRACT.md#bounded-calibration-at-setup) can rank them using isolated representative workloads. The measured batches include recurring observations and transfers. Report the cost of calibration separately as setup. Reuse readings only for compatible declarations, providers, workloads and grants.

Resolve the experiment's numerical representations once. For a [declared sweep](MATH-DESIGN.md#selecting-across-a-declared-sweep), check all workloads before choosing. Require one assignment that fits every case, honor feasible preferences and minimize total projected recurring cost over the expected work. Preserve each case's own placement and reusable plan.

The application or Workflow saves the [ordered assignment](MATH-DESIGN.md#calibration-and-replay) before execution and requires it on later launches. Resource changes can affect placement within the remaining constraints. If the recorded assignment is unavailable, fail preparation before executing the model. A new choice of widths requires a new experiment.

**Check** · Vary runtime residency. Confirm that all selected paths were admitted during preparation and that repeated steps do not rebuild the graph.

### F09 · Return after checked completion

The public execution interface is synchronous. Internal scheduling may be asynchronous. A successful single-step or multi-step call guarantees completion and validation of all requested transitions. Device-resident results may stay on the device. Multi-step execution must respect every required observation, dependency and failure boundary.

**Check** · Compare a block of steps against individual calls at the same observation boundaries. A failure during a block must never be reported as a successfully completed block.

### F10 · Allow independent specialized kernels

Prefer composition when existing operations express the algorithm adequately. A library or application may supply a specialized kernel directly through the common contract. An equivalent decomposition is optional. All implementations use the same admission, ownership, scheduling and completion rules.

**Check** · An independent provider can express a coupled operation without creating another data owner, scheduler or numerical worker pool.

### F11 · Complete a chain once

`result_in(...)` chooses the destination before arithmetic. Each operation extends the chain. A single `.finish()?` returns any recorded construction error with its operation context, or completes the description. Failed construction leaves no partially registered transformation. Joint constraints may remain unresolved until preparation. No numerical work runs at chain completion.

The following Rust sketch illustrates the agreed grammar. The surrounding type signatures are provisional.

```rust
let y = (&x)
    .result_in(NewObject)
    .scalar_addition(&a)
    .scalar_multiplication(&b)
    .finish()?;

let evolution = Transition::ordered(&mut x, |mut state| {
    (&mut state)
        .result_in(ThisObject)
        .scalar_addition(&a)
        .scalar_multiplication(&b)
        .finish()?;
    Ok(())
})?;
```

The first chain describes an independent result. The second declares an update of x without requiring an update variable. Only execution advances the state.

**Check** · A construction error identifies the failing operation and leaves the preceding valid program intact.

### F12 · Require native-comparable performance under load

Target native parity. Allow at most **10% additional sustained execution time** for each representative workload. Qualify CPU and GPU execution separately against their optimized native counterparts. Independently qualify the planner against the fastest eligible native strategy under the requested policy. Match the hardware, scientific semantics, precision, stochastic requirements, inputs, useful work, observation cadence and resource limits. A speedup on one workload or backend cannot compensate for a shortfall on another.

**Check** · Report startup, recurring cost and full workload cost separately. Apply the [performance acceptance rule](#performance-acceptance) to each matched pair. Leave unmeasured cases explicitly unqualified.

## Technical decisions

### T01 · Describe structure independently of scientific meaning

Compute uses shared descriptors for extents, element size and alignment, storage structure, access relationships and constraints. Math supplies those facts and owns their mathematical interpretation. Physical units, index labels, equations and domain admissibility stay with their scientific owners. An opaque format can participate with fewer structural guarantees and correspondingly conservative planning.

| Concept | Question answered |
| --- | --- |
| Identity | Which logical object does the program name? |
| Version | Which value of that object does a consumer read? |
| Structure | How are the constituent elements organized and related? |
| Representation | Which encodings and layouts can carry this value? |
| Allocation | Which storage holds a given representation during its lifetime? |

**Check** · Compile structural dependencies for an unfamiliar physical quantity without teaching compute the physical law or its units.

### T02 · Store operations in flat, indexed tables

Store values, operations, operand references, transformation membership and publication records in shared tables. Preserve the boundary of each composite transformation, including which completed results advance which identities. Logical operations describe meaning before a kernel is selected.

A chain that declares x ← √((x + a) × b) reads the current versions of x, a and b. The following is a logical trace. The names are local to this illustration.

| Operation | Reads | Produces | Publishes |
| --- | --- | --- | --- |
| Add | x₀, a₀ | t₁ | — |
| Multiply | t₁, b₀ | t₂ | — |
| Square root | t₂ | t₃ | The chain binds t₃ to x₁ after validation. |

The planner may fuse these operations or split them into kernels. It can also fuse across compatible chains when dependencies, failure behavior and publication rules are preserved. Temporary values need no user-visible identity or dedicated allocation.

**Check** · Inspect the three logical operations and one publication in the trace. Compare results and errors for separate and fused execution wherever both are eligible.

### T03 · Construct the graph during preparation

Declaration produces independently composable, immutable descriptions. During preparation, traverse the required results, explicit effects and retained state. Resolve shared identities once, establish the versions each consumer sees and assign compact indices. An unobserved update remains a required effect. Distinct declarations need evidence of safe equivalence before any sharing beyond identity.

One immutable plan can instantiate independent runs. A further transition reads the current run's value versions through the same prepared dependencies. The executor need not accumulate a history of graph nodes for earlier steps.

**Check** · Compose two independent branches with a shared input and an unobserved state update. Verify one binding for the shared identity, survival of the update and independent results across runs.

### T04 · Resolve constraints before comparing costs

First test mandatory requirements jointly. Reject contradictions with diagnostics identifying their sources. Honor jointly feasible preferences before minimizing cost. Report which preferences could not be met and why. Project connected workload cost, including reuse, memory pressure, transfers and synchronization. Report both planned alternatives and actual dispatch so that eligibility can be distinguished from execution.

The [compute interface](IMPLEMENTATION-PLAN.md#compute-interface) illustrates the device policy argument with `select_device(Required(Gpu))`, `select_device(Preferred(Gpu))` and `select_device(Automatic)`. Automatic selection requires no device argument.

**Check** · Exercise required, preferred, omitted and explicit automatic selection on the same input. The last two admit the same choices. A faster incompatible provider must never win.

### T05 · Plan lifetimes, storage and recomputation

For each required value, track its producer, consumers, aliases, last required read and any explicit retention. Select materialization, fusion or safe recomputation. Compare the full cost, including the lifetime of inputs needed to reconstruct a result. Release or reuse storage only when pending consumers and aliases permit it.

Recomputation requires the same source versions and the same result under the numerical contract. It cannot replace authoritative state or explicit retention. Replaying a stochastic expression requires proof of the same realization without advancing stochastic state. State changes, unrepeatable external reads and kernels with unknown replay behavior are ineligible.

**Check** · Under a tighter memory budget, verify that changing the strategy preserves values, ordering, stochastic coordinates and required observations. Reject a plan that would need to recreate an unavailable old input.

### T06 · Separate legality from cost

First simplify deterministically where semantics allow. Preserve required effects, errors, numerical ordering and independently observable identities. Then search a bounded set of alternatives for the decisions that interact, including layout, fusion, recomputation, algorithms, placement and scheduling. Evaluate the connected plan because locally cheap choices can introduce expensive crossings or excessive live storage.

Keep the best admissible plan found and the reasons for its choices. A bounded search does not establish global optimality. A search limit alone cannot prove the constraints inconsistent.

**Check** · Include a case where the fastest isolated kernel would make the complete plan slower through transfers. Inspect the selected plan and the costs included in the decision.

### T07 · Maintain coherent representations of a version

One logical value may have several physical encodings, layouts or device copies. Retain a copy only when the expected benefit justifies its storage within the resource grant. Every physical allocation participates in accounting. Derived copies carry no independent authority to mutate the value. Each copy preserves the bound numerical type. An explicit conversion produces a distinct logical result.

After a write, a copy of the older version may still serve a pending old read. It cannot supply the new version. Refresh, replace or discard stale copies according to the lifetime plan.

**Check** · Read through different representations on either side of an update. Verify correct versions, preservation of bound precision and accounting for all concurrent allocations.

### T08 · Schedule within a unified resource grant

The planner may parallelize across independent operations and within one operation. It considers dependencies, aliasing, resource contention, workspace, bandwidth and transfer costs. Independence permits overlap. The projected benefit determines whether to use it.

Compute coordinates the granted CPU capacity, devices and memory. Higher layers reuse that authority. Concurrent work must respect the total grant, including nested numerical work. Storage reuse must account for actual completion of asynchronous readers.

**Check** · Verify that independent operations can run serially or concurrently as planned, coupled writes remain ordered as required and execution never oversubscribes the grant.

### T09 · Admit explicitly enabled providers

The operation owner defines its meaning, decides whether external implementations are permitted and specifies compatibility requirements. A provider describes eligible inputs, outputs, access regions, effects, representations, hardware, workspace, numerical guarantees, ordering, replay properties and cost evidence. Unknown facts restrict the optimizations that can rely on them.

Use ordinary Rust dependencies and explicit registration for the initial design. The planner admits compatible providers and records which one executes. Enablement establishes availability. Numerical qualification requires separate evidence against the operation contract. Operations may remain closed to external implementations.

**Check** · A disabled or incompatible provider cannot be selected. For an enabled provider, record its identity and compare its results and failure behavior with the operation's independent reference.

### T10 · Implement afresh and reuse optimized code selectively

Design the new interfaces, abstractions and computational foundations from first principles. Use the previous codebase as a library of optimized routines and scientific references. For each reuse candidate, establish the new contract first, extract the smallest coherent implementation, preserve applicable attribution, adapt it and verify it independently. Avoid carrying the legacy runtime into the new dependency graph.

Preserve the approved models, historical source revisions, fixtures and qualification evidence. Prior results apply to their recorded implementations. The new suite must earn its own correctness and performance evidence.

**Check** · Reproduce the source and rationale for each reused component. Verify that the new build can run independently of the old implementation.

## Numerical reproducibility

Require bitwise replay within a fixed configuration. For stochastic work, the seed, method, mapping versions and logical draw coordinates are part of the scientific input. Changing worker scheduling must preserve indexed random words. Across configurations, use the [replay rules](IMPLEMENTATION-PLAN.md#verification-and-performance-baselines) to distinguish exact results from floating-point comparisons with predeclared tolerances. Verify correctness before qualifying performance.

Use indexed randomness exclusively. The resolved seed and logical event address each draw directly. Reading a draw never consumes or advances a stream. The scheduler may revisit a sample when its inputs and numerical contract are preserved. The model owns the accepted step, event identifiers and any data required by its retry rule. Stateful generator replay stays in the historical library.

Declare the [random stream relationships](MATH-DESIGN.md#experiment-randomness) independently of resource selection. Derive streams once from the experiment seed and stable case and replicate identities. An explicit comparison group pairs the final samples bit for bit at matching replicates and logical events. Constrain the generating operation to compatible implementations before placement. Preserve the resolved seeds, purposes, sampler parameters, mapping and algorithm versions and the numerical environment alongside the experiment. A shared precision or schedule creates no pairing.

For [cross-provider continuation](CONTRACT.md#verified-migration-between-providers), require the declared numerical and sampling contracts, compatible logical data, and successful bitwise replay of trusted reference boundaries on a disposable destination run. Verify each direction separately. The production checkpoint retains its own progress. No replay trial modifies an active run.

## Performance acceptance

For the same amount of completed work, divide staged recurring time by native recurring time. **The target ratio is 1.00. The one-sided 95% upper confidence bound must be at most 1.10.** Apply the ceiling before rounding. Median overhead can guide development. Formal acceptance requires the bound.

Use the [qualification rules for timing and native references](IMPLEMENTATION-PLAN.md#verification-and-performance-baselines) for each backend and execution policy. An `Automatic` run is compared against the fastest eligible native strategy, even when the staged planner selected a different device. A backend can meet its own target while automatic placement misses the target.

For a fixed number of equivalent steps, comparing recurring time per step gives the same ratio. If reporting throughput, divide native throughput by staged throughput to recover the time ratio. Wait for all work required for completion before stopping the timer.

For adaptive integration, compare recurring time over the same physical time interval with matched error criteria and required observations. The methods may take different numbers of steps. Include rejected trials in recurring cost and report accepted steps and rejected trials separately.

| Cost | Accounting rule |
| --- | --- |
| Setup | Report graph construction, planning, backend startup, first-use compilation, allocation and initial transfers separately when they occur once. The cost must be reasonable and amortizable. |
| Recurring work | Include all repeated dispatch, validation, allocation, synchronization, transfers, numerical work and required observations. A recurring cost counts here even when the implementation calls it initialization. |
| Completion | Report one-time final output and teardown separately. Include them in the complete workload measurement. Count any recurring portion in sustained cost. |

Report total time as setup plus recurring work plus one-time completion. Only recurring work enters the sustained time ratio.

A short, isolated job dominated by startup is diagnostic. A production workload that repeatedly creates short-lived instances must include those launches in its throughput measurement. A small numerical operation repeated in a hot loop likewise counts in full. The distinction follows the workload's repetition pattern.

Define representative workloads, numerical tolerances and a timing protocol that accounts for measurement uncertainty before qualification. Record inputs, versions, compiler settings, hardware, resource limits, actual providers, transfers and numerical checks. Historical timings help diagnose regressions. Qualification requires numerical agreement and a matched native comparison for each workload and backend. A CPU fallback provides no GPU qualification.

## Details for library design

The [staged-compute design](COMPUTE-DESIGN.md) covers plan reuse, declaration handles and fixed logical dimensions. It specifies how the compiler prepares instructions, plans storage reuse and manages memory within the grant. It also describes reusable backend blocks, failure reporting and recovery from explicit checkpoints.

The [staged-math design](MATH-DESIGN.md) specifies when derived expressions read their inputs, how Rust types encode mathematical domains and where explicit conversions are required. A joint plan may select only [complete combinations of real widths](MATH-DESIGN.md#explicit-combinations-for-a-joint-plan) authorized by the caller. Axis compatibility follows declaration identity or explicit alignment. Vectors and matrices wrap a shared tensor implementation whose ordered axes determine rank.

The [staged-physics design](PHYSICS-DESIGN.md) describes independent physical quantities and their composition into models. Each model selects `Dimensional` or `Dimensionless` once. Physical roles, admissibility, axis compatibility and explicit conversion rules apply in both modes. Interactions supply independent contributions. Prescribed and adaptive methods turn continuous dynamics into transitions that can compose with explicit discrete rules.

The following details remain open within the agreed architecture.

- **Compute** · Concrete table layouts and identifiers, alias-region precision, cost estimates, search limits and the resolution of mutually incompatible preferences.
- **Math and physics** · Exact Rust signatures, representation selection syntax and method-specific error and retry policies.
- **Execution and recovery** · Concrete backend interfaces, diagnostic fields, and recovery across mixed-device plans.
- **Verification** · Workload sizes, native implementations, numerical tolerances and the sampling and estimation procedure for the one-sided bound.

The [implementation plan](IMPLEMENTATION-PLAN.md) keeps three independent repositories with one public crate each. It starts with the compute interfaces and standalone consumers, then exercises a [coupled spring chain](IMPLEMENTATION-PLAN.md#first-cross-library-workload) through all three libraries. [Expansion requires qualification](IMPLEMENTATION-PLAN.md#validation-before-expansion) of CPU execution, GPU execution and automatic placement.
