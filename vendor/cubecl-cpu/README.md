# staged-cubecl-cpu

Internal CPU backend support for [staged-compute](https://crates.io/crates/staged-compute).
This maintained fork of CubeCL CPU 0.11.4 adds scoped borrowed native jobs to its
existing dispatcher. It creates no second worker pool. Ordinary applications use
the staged-compute API; this package is an implementation dependency.

The implementation and safety invariant are documented in [PATCH.md](PATCH.md).
This distribution selects upstream's MIT option and retains its copyright and
original license notices. It is maintained by the staged project and is not an
official upstream CubeCL release. Its 0.1.0 package version is independent of the
0.11.4 upstream base. Source algorithms and scheduling are unchanged by packaging.
