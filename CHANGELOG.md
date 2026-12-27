# Release notes

## 0.5.3

Retain mathematical roles through observation. A manifested native transition can now publish a complete named state with failure rollback.

## 0.5.2 · 2026-12-26

Resolve mixed inputs through `parameters!` and pack scalar or plane records
with `record!`. Named states use the same layout. Hosts can report the linked
implementation through `VERSION`.

## 0.5.1 · 2026-12-26

Use `model!` and `state!` for named real records. Attach a pure or fallible
step with `initialize` and `evolve` or `try_evolve`. Manifestation packs the
initial coordinates and binds one atomic transition. The observation and
checkpoint interfaces retain the original host grant and coordinate order.

## 0.5.0 · 2026-12-26

Breaking change. Resolve the model through `Executor::manifest` or `Precision::prepare`. Use `specialize!` for real arithmetic. Direct constructors for fields, transitions, measurements, programs and device bindings are private. Custom executors supply their manifest. See the README and contract for migration examples.

## 0.4.0 · 2026-12-26

Use `Executor` and `Evolution` in models shared between standalone and managed hosts. `Program::start` is the one-run path. Placement preferences and requirements support unpriced GPU admission. `Run::execution_report` distinguishes selected devices, provider and confirmed steps. `CheckpointSchema::comparison_key` validates exact state equality across providers without relaxing the restore contract.

## 0.3.1 · 2026-12-24

Hosts can attach a shared reservation with `ExecutionContext::with_resource_guard`.
The context, prepared plans, runs and local checkpoints retain it through the last
resource owner. Exported bytes remain independent. Existing programs require no
changes.

## 0.3.0 · 2026-12-24

This breaking release replaces the earlier execution interface with typed fields, scoped transitions and reusable plans. Declare operations on fields, prepare once, bind each run through `Inputs` and use `observe` for completed results.

- The default host build has no third-party dependencies. Enable `parallel` for Rayon workers and measured CPU profiles. The old `cpu` and `cuda` feature selections no longer apply. Operation owners register resident implementations.
- Plans keep placement, memory and worker limits separate from the model. A failed step preserves the previous published state.
- Portable checkpoints use explicit schemas. Revalidate historic state and performance profiles before reuse. No automatic checkpoint migration from the previous API is provided.
