# Registry releases

The public crate is `staged-compute`. Its optional CPU implementation is the
separate `staged-cubecl-cpu` support package maintained in `vendor/cubecl-cpu`.
Both declare MIT. The support package selects the upstream MIT option and
retains the original notices; it is not an official upstream CubeCL release.

Publish the support package before execution, then release staged-math from its
own repository. Repository builds use a versioned CPU path dependency; Cargo
normalizes that dependency to the registry package when publishing. Never switch
back to the unmodified upstream CPU runtime, because it lacks scoped native jobs.
Do not enable CubeCL's umbrella CPU feature, which would activate a second pool.

Before each release, run the focused qualification and inspect the archive with
`cargo publish --dry-run`. Verify CPU packaging with `--features cpu`, keeping
CUDA compilation separate from real-device numerical validation. Inspect the
normalized manifest for registry-only production dependencies, the exact support
package version and MIT metadata. Archive contents must retain license notices
and every source/document include. Root packaging excludes the nested support
package, which is distributed by its own registry release.

Use a clean committed tree for uploads and create version tags only after the
registry confirms publication. The root `v0.1.0` tag identifies execution;
`staged-cubecl-cpu-v0.1.0` identifies the support package in the same repository.
A release validation must also consume both libraries from crates.io in a fresh
application without path overrides, Git dependencies or workspace patches.

The initial publication qualification preserves all numerical source files and
algorithms. The `pin-project-lite` transitive lock entry moves from the registry's
yanked 0.2.18 to 0.2.19. This does not alter pinned numerical provider versions.
See [verification](VERIFICATION.md) for ordinary test scope and resource limits.
