//! Worker ceilings apply to the whole grant and to every joined pass.
#![cfg(feature = "parallel")]

use staged_compute::*;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn profile(workers: usize, pooled: [u64; 4]) -> Result<CpuProfile> {
    CpuProfile::new(
        "rows",
        count(workers),
        [(4, 20), (8, 90), (16, 500), (64, 2_000)]
            .into_iter()
            .zip(pooled)
            .map(|((items, serial_step_ps), parallel_step_ps)| CpuCostPoint {
                items,
                serial_step_ps,
                parallel_step_ps,
            }),
    )
}

fn grant(ceiling: usize) -> Result<ExecutionContext> {
    ExecutionContext::declare().grant_cpu_profiles(
        count(ceiling),
        [
            profile(4, [60, 70, 210, 650])?,
            profile(3, [50, 60, 200, 800])?,
            profile(2, [40, 60, 225, 1_000])?,
        ],
    )
}

fn rows(items: usize) -> Result<Program> {
    let mut x = support::manifest().field(support::record::<u32>(), [items])?;
    let step = support::manifest()
        .ordered(&mut x, |mut x| {
            x.update("copy", |a, b| {
                b.copy_from_slice(a);
                Ok(())
            })
        })?
        .with_cpu_workload("rows", items)?;
    Ok(support::manifest().program().transition(step))
}

#[test]
fn ranked_once_at_knots_and_intermediate_sizes() -> Result<()> {
    let ctx = grant(5)?;
    // No five-worker cost can be inferred. At eight items two and three tie.
    for (items, workers) in [(4, 1), (8, 2), (12, 3), (16, 3), (64, 4)] {
        let plan = rows(items)?.prepare(&ctx)?;
        assert_eq!(plan.cpu_workers(), Some(workers));
        assert_eq!(plan.cpu_estimates()[0].workers, workers);
        assert_eq!(plan.cpu_estimates().len(), 4);
    }
    let plan = rows(12)?.prepare(&ctx)?;
    assert_eq!(
        plan.cpu_estimates(),
        [
            CpuEstimate {
                workers: 3,
                step_ps: 130
            },
            CpuEstimate {
                workers: 4,
                step_ps: 140
            },
            CpuEstimate {
                workers: 2,
                step_ps: 143
            },
            CpuEstimate {
                workers: 1,
                step_ps: 295
            },
        ]
    );
    assert_eq!(plan.projected_cpu_costs(), Some([295, 130]));
    for items in [3, 65] {
        assert!(matches!(
            rows(items)?.prepare(&ctx),
            Err(Error::MissingCostEvidence)
        ));
    }
    let p = rows(64)?;
    for cap in 1..=4 {
        let plan = p.prepare(&grant(cap)?)?;
        assert_eq!(plan.cpu_workers(), Some(cap));
        assert_eq!(plan.cpu_estimates().len(), cap);
        assert!(plan.cpu_estimates().iter().all(|c| c.workers <= cap));
        assert_eq!(plan.projected_cpu_costs().is_some(), cap > 1);
    }
    let fixed = ctx.clone().cpu_workers(count(2))?;
    assert_eq!(p.prepare(&fixed)?.cpu_workers(), Some(2));
    assert!(p.prepare(&fixed)?.cpu_estimates().is_empty());
    assert_eq!(p.prepare(&ctx)?.cpu_workers(), Some(4));
    Ok(())
}

#[test]
fn inconsistent_profiles_cannot_supply_a_serial_reference() -> Result<()> {
    let ctx = ExecutionContext::declare();
    assert!(matches!(
        ctx.clone().grant_cpu_profiles(count(3), []),
        Err(Error::InvalidCostProfile)
    ));
    let make = |name, width, first, cost| {
        CpuProfile::new(
            name,
            count(width),
            [first, 9].map(|items| CpuCostPoint {
                items,
                serial_step_ps: cost,
                parallel_step_ps: 1,
            }),
        )
    };
    for invalid in [
        make("a", 2, 1, 7)?,
        make("b", 3, 1, 7)?,
        make("a", 3, 2, 7)?,
        make("a", 3, 1, 8)?,
    ] {
        assert!(matches!(
            ctx.clone()
                .grant_cpu_profiles(count(4), [make("a", 2, 1, 7)?, invalid]),
            Err(Error::InvalidCostProfile)
        ));
    }
    // A profile above the ceiling never provisions its workers.
    let huge = profile(usize::MAX, [1; 4])?;
    let serial = ctx.clone().grant_cpu_profiles(count(4), [huge.clone()])?;
    let plan = rows(8)?.prepare(&serial)?;
    assert_eq!(
        plan.cpu_estimates(),
        [CpuEstimate {
            workers: 1,
            step_ps: 90
        }]
    );
    assert_eq!(plan.provider(), "host");
    assert!(matches!(
        ctx.grant_cpu_profile(huge),
        Err(Error::InvalidCostProfile)
    ));
    Ok(())
}

#[test]
fn shared_pool_obeys_each_plan_and_keeps_the_first_failure() -> Result<()> {
    let ctx = grant(4)?;
    for (items, expected) in [(8, 2), (16, 3), (64, 4), (4, 1)] {
        let mut x = support::manifest().field(support::record::<usize>(), [37])?;
        let mut y = support::manifest().field(support::record::<usize>(), [37])?;
        let step = support::manifest()
            .simultaneous((&mut x, &mut y), |(mut a, mut b)| {
                a.overwrite_pair_with(
                    &mut b,
                    "two passes",
                    (),
                    move |(x, _), (), (a, b), parts| {
                        assert_eq!(parts.workers(), expected);
                        assert_eq!(parts.is_parallel(), expected > 1);
                        if parts.is_parallel() {
                            assert_eq!(rayon::current_num_threads(), 4);
                        }
                        let active = AtomicUsize::new(0);
                        parts.for_each_pair(a, b, count(2), |start, a, b| {
                            assert!(active.fetch_add(1, SeqCst) < expected);
                            for (i, (v, w)) in a.iter_mut().zip(b).enumerate() {
                                *v = x[start + i] + 1;
                                *w = start + i;
                            }
                            active.fetch_sub(1, SeqCst);
                            Ok(())
                        })?;
                        assert_eq!(active.load(SeqCst), 0);
                        parts.for_each(b, count(3), |start, values| {
                            for (i, v) in values.iter_mut().enumerate() {
                                let k = start + i;
                                if a[k] == 3 {
                                    match k {
                                        4 => return Err(Error::Kernel("first")),
                                        9 | 34 => return Err(Error::Kernel("later")),
                                        _ => {}
                                    }
                                }
                                *v += a[k];
                            }
                            Ok(())
                        })
                    },
                )
            })?
            .with_cpu_workload("rows", items)?;
        let plan = support::manifest()
            .program()
            .transition(step)
            .prepare(&ctx.clone())?;
        let mut data = Inputs::new();
        data.bind(&x, [0; 37])?;
        data.bind(&y, [0; 37])?;
        let mut run = plan.instantiate(data)?;
        assert!(
            matches!(run.execute_steps(4), Err(Error::Execution { completed_steps: 2, cause, .. })
            if *cause == Error::Kernel("first"))
        );
        assert_eq!(run.observe(&x)?, [2; 37]);
        assert_eq!(run.observe(&y)?, (2..39).collect::<Vec<_>>());
    }
    Ok(())
}

#[test]
fn bounded_tiling_retains_batch_boundaries_and_empty_outputs() -> Result<()> {
    for len in [0, 37] {
        let mut x = support::manifest().field(support::record::<u32>(), [len])?;
        let mut y = support::manifest().field(support::record::<u32>(), [len])?;
        let parameter = support::manifest().field(support::record(), [])?;
        let step = support::manifest()
            .simultaneous((&mut x, &mut y), |(mut a, mut b)| {
                a.overwrite_pair(
                    &mut b,
                    "tile",
                    &parameter,
                    Tile {
                        sites: count(3),
                        steps: 4.try_into().unwrap(),
                    },
                    |(x, y), scale, start, steps, (a, b)| {
                        assert!(!a.is_empty());
                        assert!(a.len() <= 3 && start.is_multiple_of(3));
                        assert_eq!(steps, 4);
                        for i in 0..a.len() {
                            a[i] = x[start + i] + u32::from(steps);
                            b[i] = y[start + i] + scale * u32::from(steps);
                        }
                        Ok(())
                    },
                )
            })?
            .with_cpu_workload("rows", 8)?;
        let plan = support::manifest()
            .program()
            .transition(step)
            .prepare(&grant(4)?)?;
        assert_eq!(plan.cpu_workers(), Some(2));
        let mut data = Inputs::new();
        data.bind(&x, vec![0; len])?;
        data.bind(&y, vec![0; len])?;
        data.bind_shaped(&parameter, [], [2])?;
        let mut run = plan.instantiate(data)?;
        run.execute_steps(8)?;
        assert_eq!(run.observe(&x)?, vec![8; len]);
        assert_eq!(run.observe(&y)?, vec![16; len]);
    }
    Ok(())
}

mod support;
