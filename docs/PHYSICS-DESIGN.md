# staged-physics design

This document describes the physical interface for the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). P01–P03 cover physical quantities and dimensional conventions. P04–P12 cover interactions, evolution, step acceptance, connection identity, shared limits, formation selection, stochastic changes, paired lifetimes and impulses. The Rust sketches illustrate the target contract. The [implementation plan](IMPLEMENTATION-PLAN.md#next-cross-library-workload) records which parts have been verified.

## Declaring physical state

### P01 · Compose state from independent physical quantities

A physical quantity gives a [mathematical object](MATH-DESIGN.md) a physical role and admissibility rules. Declare only the quantities a calculation needs. Reuse axis declarations to identify corresponding entries across quantities.

```rust
let model = Model::declare(Dimensionless);
let sites = Axis::with_length(100)?;
let components = Axis::with_length(3)?;

let mut positions = Positions::declare(&model, &sites, &components)?;
let mut velocities = Velocities::declare(&model, &sites, &components)?;
let masses = Masses::declare(&model, &sites)?;
let particles = ParticleFields::<_, 3>::new(&mut positions, &mut velocities, &masses)?;
let kinetic = particles.kinetic_energy();
```

Here positions and velocities each wrap a separate `Tensor<Real>` with the same two axes. Masses wrap a `Vector<Real>` on the particle axis. The shared axes establish correspondence. The physical roles determine which quantities a law can accept.

A law declares its required inputs and their relationships. An optional collection such as [`ParticleFields`](https://github.com/dingyisun0101/staged-physics/blob/99ca57daf8034b64dce746c07f6bc41c0ea3d953/docs/PARTICLES.md#deferred-particle-fields) can group quantities and enforce collective invariants while preserving their underlying identities. Grouping creates no duplicate numerical state. A standalone law remains usable without a particle collection, integrator or complete simulation.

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

## Composing physical evolution

### P04 · Combine independent interaction contributions

Each interaction can supply a live expression for its contribution to a physical quantity. The model declares how to combine contributions. For example, the following force sum adds gravity and elasticity first, then drag.

```rust
let total = (&gravitational)
    .result_in(NewObject)
    .addition(&elastic)
    .addition(&resistance)
    .finish()?;
```

The planner may fuse operations, evaluate independent contributions concurrently or reuse a single accumulator. It must preserve the declared arithmetic order, validation behavior and any requested observations. The caller need not allocate or clear a force buffer. Interactions that change state, such as breaking a bond, require an explicit transition. See [P07](#p07--give-each-persistent-connection-its-own-identity) for connection lifetimes.

**Check** · Compare fused and separate execution of the same ordered sum with inputs sensitive to rounding. Observe one contribution independently. Verify the total, the observation and the absence of accumulated values from a preceding step.

### P05 · Separate continuous equations from the integration method

`Dynamics` associates each evolving quantity with an expression for its time derivative. An integration method turns that description into a `Transition` during preparation. For a particle model, velocity is the derivative of position and acceleration is the derivative of velocity.

```rust
let dynamics = Dynamics::declare()
    .derivative(&positions, &velocities)
    .derivative(&velocities, &acceleration)
    .finish()?;

let evolution = dynamics.integrate(RungeKutta4, &dt)?;
```

The integrator evaluates live dependencies against each stage's state and time. For example, drag reads the stage velocity. Quantities retained at initialization keep their original values. Each step reuses the prepared stage instructions. Intermediate stages remain private to the integrator.

Discrete rules and custom methods can declare transitions directly. Compose them with generated transitions under the same ordered or simultaneous semantics. Evaluating a derivative cannot itself commit a discrete effect.

The [native particle implementation](https://github.com/dingyisun0101/staged-physics/blob/3efae982f2cbde78f6caa4ddc0009cfe9e1a3e64/docs/PARTICLES.md) borrows unwrapped positions, velocities and constant masses. The same law can measure the instantaneous force or supply it at each RK4 stage. The model chooses the order of body, geometric and persistent terms. Each geometric term uses that stage's positions and visits pairs in logical order. Each persistent term traverses a checked view of active lifetimes in ascending ID order, using their individual images. Resolve the [boundary](#p07--give-each-persistent-connection-its-own-identity) and [optional impulses](#p12--apply-optional-impulses-at-connection-changes) only on the weighted endpoint.

The deferred host API checks the ordered particle and component axes once when grouping the fields. `particles.dynamics(&mut time, law).integrate(RungeKutta4, step)?` proposes positions, velocities and physical time together. A subsequent boundary reads the advanced clock. If that boundary fails, the whole step rolls back. The callback form currently supports prescribed RK4 on the host.

A [typed radial interaction](https://github.com/dingyisun0101/staged-physics/blob/9c5b6621a19f668ea6e1fef4527ca56bf14c53c5/docs/PARTICLES.md#radial-interactions) declares a balanced pair force through a coefficient of distance and an inclusive radius. Use `particles.radial_dynamics(&mut time, law).integrate(RungeKutta4, step)?` to expose it to both host and device preparation. The zero-rest-length spring is the constant coefficient $-k$. This provider handles a single radial interaction and kinetic energy. Custom callbacks and connection events retain their existing host semantics.

**Check** · Prepare two integration methods for the same dynamics. Compare each with its own reference for a velocity-dependent force. Verify the intermediate stage inputs and that a discrete effect ordered after integration runs once per completed transition.

### P06 · Support prescribed and adaptive steps

A prescribed method uses the supplied time increment for each step. An adaptive method can estimate error, reject a trial and retry from the last accepted state with a revised increment. The method declares the acceptance and retry rules. [Compute](COMPUTE-DESIGN.md) prepares the control flow and accounts for trial workspace within the resource grant. Prescribed methods incur no mandatory adaptive workspace or retry checks.

| Event | Effect on the run |
| --- | --- |
| Trial | Evaluate candidate values in private storage. Keep the accepted state available. |
| Rejection | Discard the candidate. The controller may revise the next trial. Authoritative values, physical time, completed steps and stochastic progression remain unchanged. |
| Acceptance | Validate and publish the coupled result. Advance physical time by the accepted increment. |
| Failure | Report the error if the method cannot make progress within its retry policy. Execution failures follow the ordinary checked completion and recovery rules. |

`execute_steps(n)` counts completed outer transitions. When each transition consists of one adaptive step, `n` counts accepted steps. Rejected trials never count toward `n`. A checkpoint at a completed boundary includes the controller state needed to continue, such as the next proposed increment. Ordinary rejection requires no checkpoint restore.

**Check** · Start at time zero with one integration step per transition. For `execute_steps(2)`, reject a proposed increment of 0.5 and accept increments of 0.25 and 0.125. Verify three trials, two completed steps, final time 0.375 and unchanged stochastic progression on rejection. Repeat with two single-step calls, checkpoint and restore between calls, and compare the final state with the uninterrupted run. Exercise retry exhaustion separately and verify that it reports failure.

### P07 · Give each persistent connection its own identity

A persistent connection has a logical ID for its entire lifetime. The endpoints are data. A model may enforce at most one active connection per pair or allow several. Each accepted formation has its own ID, including a new formation between previously connected endpoints. Breaking a connection retires its ID. Storage can be reused immediately once prior reads finish.

[W04](IMPLEMENTATION-PLAN.md#w04--interacting-particles-with-changing-neighborhoods) evaluates formation and breakage only at declared step boundaries. Each integration stage reads the same active connection IDs. Geometric eligibility and continuous forces can change with the stage state. For a transition after integration, evaluate the connection rule on the combined endpoint value. Internal stage values, including a final derivative evaluation at the end time, cannot stand in for that endpoint.

A brief encounter entirely between boundaries can affect the geometric force without forming a persistent connection. W04 performs no within-step event search or subdivision to locate such an encounter. A future method that resolves crossings would have to specify timing, ordering and retry behavior explicitly.

The [endpoint mode](MATH-DESIGN.md#m08--declare-unordered-or-directed-pairs) determines whether reversing a pair describes the same relationship. For a directed pair the model evaluates eligibility, attributes and lifecycle transitions independently in each direction. A single search can discover both directions. Breaking one leaves the other intact unless the model couples them explicitly. The physical law specifies how each interaction contributes to the endpoints. Directionality alone implies no force balance.

Each physical law selects a [periodic image rule](https://github.com/dingyisun0101/staged-physics/blob/3e687d6fbdeff63f7f7f96899dcaa577df74343c/docs/CONNECTIONS.md). A nearest-image connection reads the shortest displacement on every evaluation. A continuous connection selects the nearest image at formation and follows that image through motion. With unwrapped positions, keep its initial offset. With wrapped positions, apply [relative crossings](MATH-DESIGN.md#m07--separate-spatial-geometry-from-pair-search) to that offset. Keep trial offsets private and publish accepted offsets with positions. Checkpoint each continuous connection's offset with its ID and ordered endpoints. Fix the image rule and box in the model revision.

A connection keeps its ID and attributes across reordering, compaction and restart. The model supplies enough information to distinguish simultaneous formations. Given the same accepted events and starting state, ID assignment must be independent of candidate traversal, worker scheduling and storage layout. A failed or rejected step cannot consume an ID. Report exhaustion before reuse or wraparound.

Publish the active IDs, endpoints, attributes and any state needed to assign future IDs together. Checkpoint that state even when no connections remain. For example, saving only the largest *active* ID loses information when the most recently formed connection breaks.

For [indexed draws](IMPLEMENTATION-PLAN.md#randomness-and-replay) specific to a live connection, use the lifetime's declared sampling identity with the purpose and event coordinates. A formation decision that precedes assignment needs its own candidate event coordinates. Across paired cases the model must establish event correspondence. Equal local serial numbers alone cannot establish it after their formation histories diverge.

**Check** · Give two connections the same endpoints. Break the newer one and move the survivor to a different row. Restart, then reconnect the same particles. Verify a fresh ID for the new connection, unchanged identity and indexed samples for the survivor, and agreement with uninterrupted execution. Reverse the discovery order and exercise failure after only part of a batch has been assigned.

### P08 · Allow connections to compete for shared capacity

A model can declare a [shared physical limit](https://github.com/dingyisun0101/staged-physics/blob/235ea3cd03f301aeb65defda7ecc305832617391/docs/CONNECTIONS.md#shared-capacity) on the number of active connections per particle. Incident limits count both endpoints. Outgoing and incoming limits count the corresponding endpoint of each directed link. A direction-specific limit requires directed pairs. Each lifetime consumes a site independently, even for repeated endpoint keys.

Check the proposed active set for each shared resource. Include every surviving link, even outside the search radius. Exclude retired links. If several constraints apply, the set must satisfy all of them. A limit of zero forbids use of that resource. Unconstrained interactions require no capacity counters.

Eligibility, feasibility and selection have different roles. The law identifies eligible candidates. The limits determine which subsets can coexist. When more than one subset is feasible, the rule selecting a subset is a physical choice. Candidate traversal, worker scheduling and available storage cannot silently make it. Assign new IDs only to accepted formations. Publish the selected set and resulting ID state together.

**Check** · With unit limits on A, B, C and D, the eligible connections AB, BC and CD cannot coexist. BC alone and the pair AB plus CD are both feasible. Verify the same feasibility under permutations. Reject an overfull proposal without consuming an ID, changing an existing connection or altering the checkpoint.

### P09 · Choose how new connections compete

The [model declares the rule](https://github.com/dingyisun0101/staged-physics/blob/eee9d61eea615e8f366f89e43967a0199547e94b/docs/CONNECTIONS.md#selecting-new-connections) for each set of competing formation events. Determine breakage, reserve the survivors' sites and rank eligible new events by decreasing priority, then increasing event key. Keys are unique within a selection and independent of discovery order. The key identifies a proposal before a connection ID exists. Separate proposals on the same pair need distinct keys.

- **Priority** accepts each event that fits at its turn. Higher priority can leave fewer connections.
- **Maximum cardinality** forms as many new connections as possible. Between equally large solutions, prefer the one containing the first event at which they differ.

[Matching](MATH-DESIGN.md#m09--match-ranked-pairs-under-degree-limits) uses the remaining limits. Neither rule can evict survivors. The execution planner must preserve the objective and tie order. Include both in the model revision for restart. Only accepted formations receive new IDs. Publish them together with retirements, survivors, the updated issue state and motion.

**Check** · Start with BC and one site per particle. Its survival blocks AB and CD. After BC retires, let AB, BC and CD compete with BC ranked first. Priority selects BC with a new ID. Maximum cardinality selects AB and CD. Restart before the competition, reverse proposal order and compare complete checkpoint bytes. Reject an attempt to restore under a different objective.

### P10 · Evaluate deterministic and stochastic connection changes

At each declared boundary the model decides whether each active connection breaks and whether each eligible proposal attempts formation. Either predicate can use deterministic conditions, a [registered indexed trial](https://github.com/dingyisun0101/staged-physics/blob/0eb90faa59bac6b8e5d6e4ebdee0d396a58aaa99/docs/CONNECTIONS.md#formation-and-breakage-at-a-boundary) or both. Evaluate the predicates on the boundary state. Reserve sites for survivors. Only successful attempts enter [P09 selection](#p09--choose-how-new-connections-compete), so an attempt probability alone does not determine the probability of obtaining a site.

For each stochastic check the model supplies a finite dimensionless probability $p$ in $[0,1]$. Test $U < p$ with the registered binary64 uniform. This is a probability per boundary. Any dependence on elapsed time belongs to the law. The model controls the check schedule and eligibility for immediate reformation. Deterministic predicates need no random stream.

The [experiment](IMPLEMENTATION-PLAN.md#randomness-and-replay) registers separate purposes for formation and breakage. Address formation by the logical proposal key. Address breakage by the local lifetime ID in an independent run or by the [pairing key](#p11--pair-corresponding-lifetimes-across-cases) in a paired run. Use the logical boundary number, component zero and draw zero. Repeated endpoint keys can have distinct trials. In paired cases the corresponding sample is the uniform. Preserve the correspondence of logical events explicitly when case histories diverge.

Checkpoint the next boundary with the accepted changes, ID assignment state and physical fields. Retain the experiment record, case, replicate, eligibility conditions, probability law and key conventions. Retries reuse the original boundary and event coordinates. A successful empty boundary advances the coordinate too. Reject exhaustion before wraparound.

**Check** · Test both extremes of probability and the strict comparison at an independently calculated sample. Resume from two active links with their rows and candidate order reversed. Verify the subsequent IDs and archive bytes against uninterrupted stepping and a batch. Check unchanged archives after partial assignment failure or boundary exhaustion.

### P11 · Pair corresponding lifetimes across cases

An extra formation can shift all subsequent local IDs in one run. Requiring the same ID across cases would couple local numbering to experimental design. Instead, the model gives corresponding lifetimes the same [pairing key](https://github.com/dingyisun0101/staged-physics/blob/0eb90faa59bac6b8e5d6e4ebdee0d396a58aaa99/docs/CONNECTIONS.md#pairing-lifetimes-across-cases) and gives unrelated lifetimes distinct keys. Only paired cases carry this additional data. Never infer correspondence from endpoints or storage positions. Breakage returns the local ID that retires in each run.

Check the [experiment policy](MATH-DESIGN.md#experiment-randomness) once at binding. The paired stream requires a pairing key for a breakage draw. Independent bindings require a local ID. Both use the same typed uniform recipe. Correspondence of formation attempts still uses the proposal key.

Assign and checkpoint the pairing key together with its local lifetime, including any state required to assign future keys. Retain the association during compaction and through restart. A reformation has a fresh key even if the model uses the same proposal key at another boundary. Reject duplicate active keys within a case before evaluating breakage. The model owns correspondence across runs.

**Check** · Let only B form an extra connection before both cases form AB. Verify the same breakage draw for AB and retirement of different IDs. Restart with the active rows reversed, reform AB and check a second draw where reusing the first key would change the outcome. Compare archives within each case.

### P12 · Apply optional impulses at connection changes

A model can declare an [impulse law](https://github.com/dingyisun0101/staged-physics/blob/0eb90faa59bac6b8e5d6e4ebdee0d396a58aaa99/docs/CONNECTIONS.md#impulses-on-accepted-connection-changes) for accepted breakages and formations. Resolve membership first. Each event reads the same integrated state before any jump. A retirement retains access to the lifetime, image and any pairing key. A formation uses the accepted proposal. A breakage followed by a new formation on the same pair supplies two events.

For each particle, sum signed momentum contributions in binary64, starting at zero. Visit breakages by increasing local ID and then formations in [selection order](#p09--choose-how-new-connections-compete). Divide the total by the particle's positive mass once and add it to the velocity. Keep positions fixed during the jump. The law can give equal and opposite impulses or specify each endpoint independently. A zero total preserves velocity bits. A model without an impulse law needs no velocity workspace for this operation.

Publish motion, connection changes, assigned identities and event progress together. Reject a non-finite contribution, partial sum or velocity. A failed law or ID assignment discards the proposal. Resume a completed boundary with the updated velocities.

**Check** · Combine simultaneous impulses with order-sensitive rounding. Reverse discovery and active storage order. Restart a three-particle system while two links persist outside formation range. Verify cancellation at their shared endpoint, retirement, fresh IDs on reformation and unchanged checkpoint bytes after a failed assignment.
