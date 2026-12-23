# Staged suite architecture

**Refactor specification** · Framework decisions F01–F12

The staged suite lets scientists declare data, transformations, constraints and observations. The framework uses those declarations to prepare a reusable execution plan. The plan must preserve scientific meaning and achieve performance comparable to an optimized native implementation on **each representative workload under sustained load**.

This specification describes the target architecture. Each check is an acceptance criterion for future work. The [current compute contract](CONTRACT.md) describes the existing implementation.

## Scope and ownership

The central problem is that a convenient way to express a scientific model can hide how much work its execution requires. A reusable plan should expose dependencies, data lifetimes and opportunities for reuse across library boundaries. The library that owns a scientific rule decides which transformations preserve it. The planner chooses among the permitted implementations.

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
| Observe | An independent result at a completed boundary. Observation can recur between executions without advancing the state. |

## Framework decisions

### F01 · Describe the scientific computation

A program specifies the data, the transformations relating it, mandatory constraints, preferences and required outputs or effects. Ordinary scientific code need not manage buffers, device transfers or worker pools. A higher-level description should retain the same optimization opportunities as an equivalent lower-level description when both expose the same dependencies and constraints.

**Check** · Trace a composed operation through the layers. Identify any dependency or optimization opportunity lost solely because the operation crossed a library boundary.

### F02 · Separate identity, value and storage

A mathematical identity persists across updates. A logical version denotes the value read at a particular point. Physical storage may change or be reused while the identity persists. Versions alone create no entitlement to observe historical values.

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

Observation preserves authoritative values, step count and stochastic coordinates. It must not silently replay past transitions. Scientific Workflow determines when results are requested and recorded.

**Check** · Repeated read-only measurements leave the subsequent trajectory unchanged. A missing historical dependency produces an explicit failure.

### F07 · Declare selection policy

| Policy | Meaning |
| --- | --- |
| `Required` | Satisfy the constraint or return an error. |
| `Preferred` | Honor the choice whenever feasible under mandatory constraints, including when another choice is projected to be faster. Report an unmet preference and its reason. |
| `Automatic` | Seek the best projected performance among the admissible choices left by requirements and feasible preferences. Omission has this same meaning. |

Selection records constraints before joint resolution. Scientific semantics, explicit precision requirements, ordering and resource ceilings remain mandatory. Reject inadmissible policy combinations at compile time wherever the types establish the conflict.

**Check** · With an unavailable GPU, a GPU requirement fails and a GPU preference permits a reported fallback. With two eligible devices, a feasible GPU preference wins even when the CPU has the lower estimated cost.

### F08 · Prepare once and adapt within bounds

Resolve stable decisions in preparation. Preserve alternatives and selection rules when necessary facts become available only at runtime. The resulting plan is reusable across independent runs. Runtime selection must remain within the prepared alternatives and preserve all constraints. Autonomous replanning and continuous tuning are outside the initial design.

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

Assess every representative workload separately against an optimized implementation specialized for the same task. Match the scientific semantics, precision, stochastic requirements, inputs, work performed, observation cadence and resource limits. A speedup on one workload cannot compensate for a shortfall on another.

**Check** · Report startup, recurring cost and full workload cost separately. Apply the sustained performance criterion described below. Leave unmeasured cases explicitly unqualified.

## Performance acceptance

The unit of comparison is a **completed workload**. For sustained runs, compare the cost per completed step or the throughput of a fixed amount of useful work. Compare equal observation schedules and wait for any outstanding work required for completion before stopping the timer.

| Cost | Accounting rule |
| --- | --- |
| Setup | Report graph construction, planning, backend startup, first-use compilation, allocation and initial transfers separately when they occur once. The cost must be reasonable and amortizable. |
| Recurring work | Include all repeated dispatch, validation, allocation, synchronization, transfers, numerical work and required observations. A recurring cost counts here even when the implementation calls it initialization. |
| Completion | Report one-time final output and teardown separately. Include them in the complete workload measurement. Count any recurring portion in sustained cost. |

For a run of N steps, report total time as setup plus recurring work across N steps plus one-time completion. For the sustained comparison, divide the recurring cost by N and compare against the same measurement for the native implementation. A ratio of 1 means equal cost per step. A ratio below 1 favors the staged implementation.

A short, isolated job dominated by startup is diagnostic. A production workload that repeatedly creates short-lived instances must include those launches in its throughput measurement. A small numerical operation repeated in a hot loop likewise counts in full. The distinction follows the workload's repetition pattern.

Define representative workloads, comparison tolerances, a timing protocol and the quantitative parity threshold before qualification. Record inputs, versions, compiler settings, hardware, resource limits, actual providers, transfers and numerical checks. Historical timings help diagnose regressions. Qualification requires a matched native comparison for each workload.
