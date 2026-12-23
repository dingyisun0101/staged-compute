# Physics in Parallel replay reference

This CPU comparison supplies regression cases for [verification decision V01](../IMPLEMENTATION-PLAN.md#verification-and-performance-baselines). It compares two existing implementations. The rewrite, GPU providers, whole trajectories, checkpoint continuation and statistical quality require their own evidence.

## Scope

- [Physics in Parallel (PiP)](https://github.com/dingyisun0101/Physics-in-Parallel/tree/fae0eb8f5161e800924a5bd03590b85c18ebd2d4) at `fae0eb8`, including its [indexed mapping](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/rng.rs) and [independent scalar reference](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/correctness/random.rs).
- [staged-math](https://github.com/dingyisun0101/staged-math/tree/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a) at `bee204c` with the `random-streams` feature. Each source uses its own committed lockfile.
- Intel Core i9-13900KF, `x86_64-unknown-linux-gnu`, Rust 1.100.1, unoptimized development builds with debug info disabled. Each process requested one, two or four Rayon workers. The indexed probe evaluates scalar coordinates directly. PiP also tests parallel indexed filling and pairing in [caller-owned pools](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/execution.rs).

## Observed results

| Comparison per process | Cases | Result |
| --- | ---: | --- |
| Indexed uniform and standard normal in f32 and f64 | 46,260 | Identical floating-point bits |
| Bounded indices, including empty ranges and rejection cases | 27,756 | Identical optional integers |
| Stateful uniform, normal and Bernoulli in f32 and f64 | 603,252 | Identical floating-point bits |
| Total per process | 677,268 | All matched |

The three complete traces matched byte for byte. Each contained 4,119,120 bytes with SHA-256 `4f1035810892318bc80e3c92b43995dd9ef121fb8e6642d0dfa26e308bf7504b`. The digest identifies this specific build and probe. It includes floating transforms whose cross-platform bit patterns require separate validation.

PiP's indexed SplitMix64 version 1 takes the seed, step, domain, item, component and draw in that order. For `(17, 2, 3, 4, 5, 6)` the independent reference word is `0x995beef154ed1885`. The public uniform outputs in both libraries have f32 bits `0x3f195bee` and f64 bits `0x3fe32b7dde2a9da3`. The public probe compares samples. It has no access to private raw-word functions.

The six stateful methods use the same fixed lane mapping, seed and ordered sequence of call lengths in both implementations. The probe keeps each stream alive while changing distributions. Changing the partition or call shapes can change which values are consumed. Higher-level mappings also have their own versions. For example, PiP's [pairing contract](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/docs/PAIRING.md) specifies pairing version 2 over indexed words version 1.

## Reproduction

Run from the staged-compute root on Linux using Bash and Rust 1.100.1. Set `PIP` and `MATH` to the paths of local Git repositories containing the two revisions above. This optional comparison builds archived sources in a temporary directory. Neither reference library is a dependency of staged-compute.

```bash
set -euo pipefail
report="$PWD/docs/verification/pip-replay.md"
work=$(mktemp -d -t staged-replay.XXXXXXXX)
mkdir "$work/pip-src" "$work/math-src"
git -C "$PIP" archive fae0eb8f5161e800924a5bd03590b85c18ebd2d4 -- \
    Cargo.toml Cargo.lock README.md LICENSE src docs vendor tests benches examples \
    crates/staged-compute/Cargo.toml crates/staged-compute/src \
    crates/staged-math/Cargo.toml crates/staged-math/src | tar -x -C "$work/pip-src"
git -C "$MATH" archive bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a | tar -x -C "$work/math-src"
cd "$work"
sed -n '/^```rust$/,/^```$/p' "$report" | sed '1d;$d' > replay.rs
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
cargo build -j 2 --locked --manifest-path pip-src/Cargo.toml --lib \
    -p physics_in_parallel --target-dir pip
cargo build -j 2 --locked --manifest-path math-src/Cargo.toml --lib \
    -p staged-math --features random-streams --target-dir math
find pip/debug math/debug \( -name '*.rlib' -o -name '*.so' \) -printf '%h\n' \
    | sort -u | sed 's/^/-Ldependency=/' > paths
rustc --edition 2024 replay.rs @paths \
    --extern physics_in_parallel=pip/debug/libphysics_in_parallel.rlib \
    --extern staged_math=math/debug/libstaged_math.rlib -o replay
for n in 1 2 4; do
    RAYON_NUM_THREADS="$n" ./replay "workers$n.bin" > "workers$n.txt"
    cmp workers1.bin "workers$n.bin"
    cmp workers1.txt "workers$n.txt"
done
cat workers1.txt
sha256sum workers*.bin
echo "$work"
```

<details>
<summary>Rust comparison probe</summary>

```rust
use m::{
    NativeDistribution as D, NativeRandomStream, RandomStreamLayout::ContiguousLanesVersion1 as L,
};
use physics_in_parallel::{prelude::basic as p, rng as pi};
use staged_math::algorithm::random as m;
fn main() {
    let mut trace = Vec::new();
    let mut n_indexed = 0;
    let mut n_bounded = 0;
    let mut n_stateful = 0;
    for name in [
        "model::bath",
        "my_crate.module.purpose.v1",
        "physics_in_parallel.pairing.mixture.v1",
    ] {
        assert_eq!(pi::domain(name), m::domain(name));
    }
    let a = pi::RngMethod::IndexedSplitMix64;
    let b = m::RngMethod::IndexedSplitMix64;
    assert_eq!(
        (a.version(), a.name(), a.seed_encoding()),
        (b.version(), b.name(), b.seed_encoding())
    );
    for seed in [0, 17, u64::MAX] {
        let r = pi::IndexedRng::new(pi::ResolvedRng::new(seed, a)).unwrap();
        let q = m::IndexedRng::new(m::ResolvedRng::new(seed, b)).unwrap();
        for step in [0, 1, u64::MAX] {
            for domain in [71, pi::domains::LANGEVIN_NORMAL] {
                for item in 0..257 {
                    let c = item % 7;
                    for draw in [0, 1, 3, u64::MAX] {
                        assert_eq!(
                            r.unit_f32(step, domain, item, c, draw).to_bits(),
                            q.unit_as::<f32>(step, domain, item, c, draw).to_bits()
                        );
                        assert_eq!(
                            r.unit_f64(step, domain, item, c, draw).to_bits(),
                            q.unit_as::<f64>(step, domain, item, c, draw).to_bits()
                        );
                        trace.extend(
                            q.unit_as::<f32>(step, domain, item, c, draw)
                                .to_bits()
                                .to_le_bytes(),
                        );
                        trace.extend(
                            q.unit_as::<f64>(step, domain, item, c, draw)
                                .to_bits()
                                .to_le_bytes(),
                        );
                        n_indexed += 2;
                    }
                    assert_eq!(
                        r.standard_normal_f32(step, domain, item, c).to_bits(),
                        q.standard_normal_as::<f32>(step, domain, item, c).to_bits()
                    );
                    assert_eq!(
                        r.standard_normal(step, domain, item, c).to_bits(),
                        q.standard_normal_as::<f64>(step, domain, item, c).to_bits()
                    );
                    trace.extend(
                        q.standard_normal_as::<f32>(step, domain, item, c)
                            .to_bits()
                            .to_le_bytes(),
                    );
                    trace.extend(
                        q.standard_normal_as::<f64>(step, domain, item, c)
                            .to_bits()
                            .to_le_bytes(),
                    );
                    n_indexed += 2;
                    for bound in [0, 1, 3, 127, usize::MAX / 2 + 2, usize::MAX] {
                        assert_eq!(
                            r.uniform_index(step, domain, item, c, bound),
                            q.uniform_index(step, domain, item, c, bound)
                        );
                        trace.extend(
                            q.uniform_index(step, domain, item, c, bound)
                                .unwrap_or(usize::MAX)
                                .to_le_bytes(),
                        );
                        n_bounded += 1;
                    }
                }
            }
        }
        for (step, domain, item, c, draw) in [
            (0, 71, 0, 0, 0),
            (2, 3, 4, 5, 6),
            (1, pi::domains::LANGEVIN_NORMAL, 10, 3, 1),
        ] {
            let u = r.unit_f32(step, domain, item, c, draw).to_bits();
            let v = r.unit_f64(step, domain, item, c, draw).to_bits();
            assert_eq!(u, q.unit_as::<f32>(step, domain, item, c, draw).to_bits());
            assert_eq!(v, q.unit_as::<f64>(step, domain, item, c, draw).to_bits());
            println!("{seed} {step} {domain:x} {item} {c} {draw} {u:08x} {v:016x}");
        }
    }
    macro_rules! stateful {
        ($kind:ident,$ty:ty) => {{
            let a = pi::RngMethod::$kind;
            let b = m::RngMethod::$kind;
            assert_eq!((a.name(), a.version()), (b.name(), b.version()));
            let mut left = p::TensorRandFiller::new(
                p::RandType::Uniform { low: -2., high: 3. },
                p::ResolvedRng::new(71, a),
            )
            .unwrap();
            let mut right = NativeRandomStream::<$ty>::new(
                m::ResolvedRng::new(71, b),
                D::Uniform {
                    minimum: -2.,
                    maximum: 3.,
                },
                L,
            )
            .unwrap();
            for n in [1, 31, 32, 33, 257, 16403] {
                let mut out = p::Tensor::<$ty>::zeros(&[n], p::Backend::Dense).unwrap();
                let mut dst = vec![0.0; n];
                for (kind, dist) in [
                    (
                        p::RandType::Uniform { low: -2., high: 3. },
                        D::Uniform {
                            minimum: -2.,
                            maximum: 3.,
                        },
                    ),
                    (
                        p::RandType::Normal {
                            mean: 0.75,
                            std: 1.25,
                        },
                        D::Normal {
                            mean: 0.75,
                            standard_deviation: 1.25,
                        },
                    ),
                    (
                        p::RandType::Bernoulli { p: 0.37 },
                        D::Bernoulli { probability: 0.37 },
                    ),
                ] {
                    left.set_kind(kind);
                    right.set_distribution(dist).unwrap();
                    left.fill(&mut out).unwrap();
                    right.fill_slice(&mut dst).unwrap();
                    assert_eq!(out.values().count(), n);
                    for (i, (expected, actual)) in out.values().zip(dst.iter()).enumerate() {
                        trace.extend(actual.to_bits().to_le_bytes());
                        assert_eq!(
                            expected.to_bits(),
                            actual.to_bits(),
                            "{} {} n={n} i={i}",
                            a.name(),
                            stringify!($ty)
                        );
                    }
                    n_stateful += n;
                }
            }
        }};
    }
    macro_rules! both {
        ($kind:ident) => {
            stateful!($kind, f32);
            stateful!($kind, f64);
        };
    }
    both!(Pcg64);
    both!(Pcg64Mcg);
    both!(SmallRng);
    both!(ChaCha8);
    both!(ChaCha12);
    both!(ChaCha20);
    std::fs::write(std::env::args().nth(1).unwrap(), trace).unwrap();
    println!(
        "PASS indexed floats={n_indexed}; bounded indices={n_bounded}; stateful floats={n_stateful}"
    );
}
```

</details>
