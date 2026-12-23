# Staged suite implementation plan

Phase 2 translates the [suite architecture](STAGED-SUITE-ARCHITECTURE.md) into implementation and verification work. The decisions below apply to the rewrite. They describe the target layout and the checks needed to qualify it.

## Repository and crate structure

### R01 · Keep three independent repositories

Each library owns its public API, Cargo manifest, documentation, examples, tests and release process. Users can build and consume each layer without checking out a higher layer or a shared parent workspace. Scientific Workflow remains a separate application integration.

| Repository | Public crate | Standalone requirement |
| --- | --- | --- |
| [staged-compute](https://github.com/dingyisun0101/staged-compute) | `staged-compute` | Define and execute a consumer-supplied operation without math, physics or Workflow. |
| [staged-math](https://github.com/dingyisun0101/staged-math) | `staged-math` | Use mathematical operations without physics or Workflow. Deferred execution can depend on compute. |
| [staged-physics](https://github.com/dingyisun0101/staged-physics) | `staged-physics` | Compose a physical law using the lower libraries without Workflow. |

**Check** · Build a fresh external consumer for each crate with only that library declared directly. Resolve lower dependencies from the library's own manifest. Verify that no sibling checkout, local override or higher-layer package is required. Inspect the resolved dependencies as well as the build result.

### R02 · Isolate the rewrite in each repository

Use a separate Git worktree on `codex/refactor` in each existing repository. Each branch has its own history and upstream. Record the exact starting revisions so the three source trees and their historical fixtures can be recovered together. Leave existing working directories and their uncommitted changes in place.

Build the new contracts first. Bring over optimized routines selectively under T10, retaining attribution, source revisions and independent checks. Preserve the legacy releases and their verification evidence. Before promoting a qualified rewrite to a default branch, preserve the legacy revision with a permanent tag.

The committed legacy [physics tree](https://github.com/dingyisun0101/staged-physics/tree/90703681de200e04fce7d039f77a79d0194b061f) pins [math](https://github.com/dingyisun0101/staged-math/tree/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a), which pins [compute](https://github.com/dingyisun0101/staged-compute/tree/90f6bb99d2b7d3a433ca5fc582f73a9fc490deba). This set of revisions provides a reproducible source reference for evaluating reuse candidates. The rewrite must establish its own correctness and performance evidence.

**Check** · Verify the worktree path, branch, starting revision and upstream for each repository. Check that the original worktrees retain their branches and local changes. Confirm that each new build is independent of the legacy runtime.

### R03 · Expose one public crate per library

Use modules for internal ownership and Cargo features for independently selectable capabilities. Keep implementation details private. Introduce an internal crate only when a concrete technical dependency requires one. Test consumers and integration fixtures stay outside the public API.

Exercise minimal capabilities in isolation. For example, a native scalar math consumer should build without deferred execution, tensors or GPU providers. An application that requests deferred execution should be able to add that capability without taking on higher layers.

**Check** · Build minimal consumers separately from feature-rich consumers and inspect their active dependency graphs. Test supported feature combinations and enforce module dependency directions. Run Workflow integration separately so its dependencies cannot mask a missing standalone dependency or become a prerequisite for the minimal checks.

## Implementation sequence

1. Specify the concrete [compute interfaces](COMPUTE-DESIGN.md) and the smallest standalone consumer that exercises them.
2. Establish numerical references and matched native performance baselines under the [performance acceptance rule](STAGED-SUITE-ARCHITECTURE.md#performance-acceptance).
3. Exercise one path through [math](MATH-DESIGN.md) and [physics](PHYSICS-DESIGN.md) using the public interfaces of the lower libraries.
4. Verify standalone builds, numerical correctness and sustained cost before expanding coverage.
