# staged-compute design

This document specifies the proposed implementation of the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). Decisions C01–C03 define the contract for plan reuse. The [current compute contract](CONTRACT.md) describes the existing library. The Rust sketch and acceptance checks below describe design targets.

## Reusing a prepared program

Prepare the program once for a fixed structure. Instantiate it with compatible numerical inputs for each run. Use the original declaration handle to address a quantity in any run of a program that includes it.

```rust
let plan = program.prepare(&context)?;
let mut first = plan.instantiate(inputs_a)?;
let second = plan.instantiate(inputs_b)?;

first.execute()?;
let updated = first.observe(&x)?;
let initial = second.observe(&x)?;
```

Here `x` names an authoritative quantity included in the program. Advancing the first run leaves the second at its own initial value.

### C01 · Bind numerical inputs at instantiation

Preparation resolves dependencies, structure, representation requirements and the permitted execution strategies. Constants embedded in an expression belong to the definition. The planner may use those constants but cannot assume the values that a later run will supply.

Instantiation validates the supplied inputs against the prepared requirements and creates independent mutable state. Callers do not need to classify inputs as fixed or variable. A new seed, initial condition or numerical parameter can reuse the plan when it satisfies those requirements.

**Check** · Prepare once and instantiate twice with distinct valid inputs. Verify each initial state and compare each trajectory with its independent reference. Reject an incompatible input without changing the plan or an existing run.

### C02 · Preserve declaration handles

The declaration handle identifies the logical quantity. The run identifies which instance of that quantity to read. Preparation resolves computational dependencies to plan-local indices. The same declaration can occupy different slots in different plans.

Numerical kernels use resolved indices. An explicit observation can look up a handle in the plan, and a prepared observation can reuse a resolved slot. Callers need no second set of handles. Matching dimensions alone cannot establish identity or membership.

**Check** · Use the same declaration in two plans with different slot layouts. Verify that each observation reads the intended quantity. Reject an unrelated handle with identical structure.

### C03 · Fix logical dimensions during preparation

Every logical axis has an exact extent when preparation completes. A change in rank or extent requires a compatible, separately prepared plan. This gives the planner concrete iteration bounds and opportunities for layout and kernel specialization. It also means that studies spanning several sizes can incur several preparation costs.

| Change to a prepared field of shape `[4096, 3]` | Can the plan be reused? |
| --- | --- |
| Different numerical values in the same representation | Yes, if they meet the declared constraints. |
| Different active rows within the declared capacity | Yes, if activity is represented as input or evolving state. |
| Different sparse occupancy | Yes, within the storage and resource contracts. |
| Logical shape `[8192, 3]` or `[3, 4096]` | No. Both change the ordered extents. |

Fixed logical dimensions do not fix the number of stored entries, require a particular device layout or guarantee a constant physical allocation size. All physical representations remain subject to the resource grant.

**Check** · Exercise the changes above. Reject a shape mismatch before numerical execution, even when the total element count matches.
