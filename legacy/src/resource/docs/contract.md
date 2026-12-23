# Caller-owned resource authority

Describes fixed native-only or whole-set full-backend CPU capacity and optional
staged buffer-byte limits. It does not select experiments or allocate competing
tasks. A caller-supplied ResourceLease retains admission ownership. Bounded grants
reject raw CubeCL/JIT and GPU services before runtime initialization. Full grants
still require the entire process-visible CPU set. Clones share grant identity
and bounded outer-entry exclusion; independently admitted grants may overlap.
Worker count, CPU capacity and upstream cache/stack memory are distinct quantities.

The [crate contract](../../../docs/CONTRACT.md) owns global invariants and supported scope.
Private implementation files carry construct-level documentation.

Mixed contexts accept caller-owned combined leases and optional GPU payload budgets.
Physical CPU/GPU replicas and cached host reads retain and charge their respective
allocations; no transfer changes representation or grants new resources.
