//! Mixed placement uses the ordinary block contract. A mock block makes
//! admission, byte accounting and checkpoint identity testable without CUDA.
use staged_compute::*;

struct Counter(u64);
impl DeviceBlock for Counter {
    fn advance(&mut self, steps: u64) -> Result<()> {
        self.0 += steps;
        Ok(())
    }
}

const EXCHANGE: HostExchange = HostExchange {
    download_bytes: 8,
    upload_bytes: 16,
    synchronizations: 2,
};

fn program(tick: &mut Field<u64>, mixed: bool, operation: Selection) -> Result<Program> {
    let step = support::manifest().ordered(&mut *tick, |mut t| {
        t.select_device(operation).update("tick", |old, new| {
            new[0] = old[0] + 1;
            Ok(())
        })
    })?;
    let mut fields = support::manifest().device::<Counter>("counter", 10, 64);
    if mixed {
        fields = fields.with_host_exchange(EXCHANGE);
    }
    let key = fields.state(tick, [], |c| Ok(vec![c.0]))?;
    let step = step.with_device_block(
        fields,
        || Ok(()),
        move |_, data| Ok(Counter(data.get(&key)?[0])),
    )?;
    #[cfg(feature = "parallel")]
    let step = step.with_cpu_workload("tick", 10)?;
    Ok(support::manifest().program().transition(step))
}

fn grant() -> ExecutionContext {
    ExecutionContext::declare().grant_gpu(Projection {
        cpu_ps: 1000,
        gpu_ps: 100,
        cpu_fixed_ns: 0,
        gpu_fixed_ns: 1,
    })
}

fn price(ns: u64) -> ExecutionContext {
    grant().with_transfer_cost(TransferCost {
        download_ps: 50,
        upload_ps: 100,
        sync_ns: ns,
    })
}

#[test]
fn all_traffic_and_synchronization_enter_the_prepared_choice() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, true, Automatic)?;
    assert_eq!(p.prepare(&grant())?.provider(), "host");
    let fast = p.prepare(&price(2))?;
    assert_eq!(fast.projected_costs(), Some([10000, 8000]));
    assert_eq!(fast.host_exchange(), Some(EXCHANGE));
    assert_eq!(fast.instructions()[0].device(), Mixed);
    assert_eq!(fast.storage_bytes(), 72);
    assert_eq!(p.prepare(&price(2).memory_limit(71))?.provider(), "host");
    let tie = p.prepare(&price(3))?;
    assert_eq!(tie.projected_costs(), Some([10000, 10000]));
    assert_eq!(tie.provider(), "host");
    assert_eq!(tie.host_exchange(), None);
    assert_eq!(
        p.prepare(&price(4).select_device(Preferred(Mixed)))?
            .provider(),
        "counter"
    );
    assert!(matches!(
        p.prepare(&price(2).memory_limit(71).select_device(Required(Mixed))),
        Err(Error::MemoryLimit { required: 72, .. })
    ));
    assert_eq!(p.prepare(&price(u64::MAX))?.provider(), "host");
    Ok(())
}

#[test]
fn mixed_cannot_satisfy_a_pure_requirement_or_hide_a_fallback() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, true, Automatic)?;
    assert!(matches!(
        p.prepare(&price(1).select_device(Required(Gpu))),
        Err(Error::DeviceUnavailable { device: Gpu, .. })
    ));
    assert_eq!(
        p.prepare(&price(1).select_device(Required(Cpu)))?
            .provider(),
        "host"
    );
    assert!(matches!(
        p.prepare(&grant().select_device(Required(Mixed))),
        Err(Error::DeviceUnavailable { device: Mixed, .. })
    ));
    let fallback = p.prepare(&grant().select_device(Preferred(Mixed)))?;
    assert_eq!(fallback.fallbacks()[0].reason, Reason::MissingTransferCost);
    let local = program(&mut tick, true, Preferred(Gpu))?;
    let cpu = local.prepare(&price(1).select_device(Preferred(Cpu)))?;
    assert_eq!(cpu.provider(), "host");
    assert_eq!(cpu.fallbacks()[0].reason, Reason::IncompatiblePlacement);
    assert!(matches!(
        program(&mut tick, true, Required(Gpu))?.prepare(&price(1)),
        Err(Error::DeviceUnavailable {
            scope: Scope::Operation("tick"),
            ..
        })
    ));
    let pure = program(&mut tick, false, Automatic)?;
    assert!(matches!(
        pure.prepare(&price(1).select_device(Required(Mixed))),
        Err(Error::DeviceUnavailable { device: Mixed, .. })
    ));
    assert_eq!(
        pure.prepare(&price(1))?.projected_costs(),
        Some([10000, 2000])
    );
    Ok(())
}

#[test]
fn placement_separates_archives_even_with_the_same_provider_name() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let mixed = program(&mut tick, true, Automatic)?.prepare(&price(1))?;
    let gpu = program(&mut tick, false, Automatic)?.prepare(&price(1))?;
    let schema = |p: &Plan| -> Result<CheckpointSchema> {
        let mut s = p.checkpoint_schema("timesteps", 1)?;
        s.field("tick", &tick)?;
        Ok(s)
    };
    let a = schema(&mixed)?;
    let b = schema(&gpu)?;
    let mut input = Inputs::new();
    input.bind_shaped(&tick, [], [7])?;
    let mut run = mixed.instantiate(input)?;
    run.execute_steps(3)?;
    let save = run.checkpoint()?;
    let bytes = a.export(&save)?;
    assert!(b.import(&bytes).is_err());
    run.execute()?;
    run.restore(&a.import(&bytes)?)?;
    assert_eq!(run.observe(&tick)?, [10]);
    let migratable = a.bitwise_migration("counter", MigrationSampling::Deterministic)?;
    assert_eq!(migratable.provider(), (Mixed, "counter"));
    Ok(())
}

fn point(items: usize, cpu_step_ps: u64, gpu_step_ps: u64) -> CostPoint {
    CostPoint {
        items,
        cpu_step_ps,
        gpu_step_ps,
    }
}

#[test]
fn profile_admission_and_missing_evidence() -> Result<()> {
    let a = point(8, 1, 3);
    let b = point(9, 1, 2);
    for invalid in [
        CostProfile::new(Cpu, "counter", [a, b]),
        CostProfile::new(Gpu, "", [a, b]),
        CostProfile::new(Gpu, "counter", []),
        CostProfile::new(Gpu, "counter", [a]),
        CostProfile::new(Gpu, "counter", [b, a]),
        CostProfile::new(Gpu, "counter", [b, b]),
    ] {
        assert!(matches!(invalid, Err(Error::InvalidCostProfile)));
    }
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, false, Automatic)?;
    for profile in [
        CostProfile::new(Gpu, "counter", [a, b])?,
        CostProfile::new(Gpu, "counter", [point(11, 3, 4), point(12, 4, 5)])?,
        CostProfile::new(Gpu, "other", [a, point(10, 1, 2)])?,
        CostProfile::new(Mixed, "counter", [a, point(10, 1, 2)])?,
    ] {
        let ctx = grant().grant_gpu_profile(profile);
        assert!(matches!(p.prepare(&ctx), Err(Error::MissingCostEvidence)));
        let required = p.prepare(&ctx.clone().select_device(Required(Gpu)))?;
        assert_eq!(required.provider(), "counter");
        assert_eq!(required.projected_costs(), None);
        let preferred = p.prepare(&ctx.clone().select_device(Preferred(Cpu)))?;
        assert_eq!(preferred.provider(), "host");
        assert_eq!(preferred.projected_costs(), None);
        assert_eq!(p.prepare(&ctx.clone().memory_limit(71))?.provider(), "host");
        let linear = ctx.grant_gpu(Projection {
            cpu_ps: 3,
            gpu_ps: 2,
            cpu_fixed_ns: 0,
            gpu_fixed_ns: 0,
        });
        assert_eq!(p.prepare(&linear)?.projected_costs(), Some([30, 20]));
    }
    Ok(())
}

#[test]
fn profile_interpolates_adjacent_points_then_charges_mixed_traffic_once() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, true, Automatic)?;
    let costs = CostProfile::new(
        Mixed,
        "counter",
        [
            point(1, 700, 800),
            point(8, 9_000, 2_501),
            point(12, 11_000, 1_500),
            point(100, 15_000, 13_000),
        ],
    )?;
    let unpriced = grant().grant_gpu_profile(costs.clone());
    assert_eq!(p.prepare(&unpriced)?.provider(), "host");
    let mixed = p.prepare(&price(2).grant_gpu_profile(costs.clone()))?;
    assert_eq!(mixed.projected_costs(), Some([10_000, 8_001]));
    assert_eq!(mixed.provider(), "counter");
    let host = p.prepare(&price(3).grant_gpu_profile(costs))?;
    assert_eq!(host.projected_costs(), Some([10_000, 10_001]));
    assert_eq!(host.provider(), "host");
    let mut inputs = Inputs::new();
    inputs.bind_shaped(&tick, [], [7])?;
    let mut run = mixed.instantiate(inputs)?;
    run.execute_steps(4)?;
    assert_eq!(run.observe(&tick)?, [11]);
    Ok(())
}

#[test]
fn profile_retains_exact_points_and_resolves_ties_on_cpu() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, false, Automatic)?;
    let lo = point(1, 100, 99);
    let hi = point(usize::MAX, u64::MAX, u64::MAX);
    let exact = point(10, 51, 50);
    for costs in [vec![exact, hi], vec![lo, exact], vec![lo, exact, hi]] {
        let ctx = grant().grant_gpu_profile(CostProfile::new(Gpu, "counter", costs)?);
        let plan = p.prepare(&ctx)?;
        assert_eq!(plan.provider(), "counter");
        assert_eq!(plan.projected_costs(), Some([51, 50]));
    }
    let large = [point(0, u64::MAX, u64::MAX), hi];
    let ctx = grant().grant_gpu_profile(CostProfile::new(Gpu, "counter", large)?);
    let plan = p.prepare(&ctx)?;
    assert_eq!(plan.projected_costs(), Some([u128::from(u64::MAX); 2]));
    assert_eq!(plan.provider(), "host");
    Ok(())
}

#[cfg(feature = "parallel")]
fn cpu_profile(name: &'static str, serial: u64, parallel: u64) -> Result<CpuProfile> {
    CpuProfile::new(
        name,
        2.try_into().unwrap(),
        [5, 15].map(|items| CpuCostPoint {
            items,
            serial_step_ps: serial,
            parallel_step_ps: parallel,
        }),
    )
}

#[cfg(feature = "parallel")]
#[test]
fn serial_pool_and_mixed_are_jointly_ranked() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, true, Automatic)?;
    for (serial, parallel, expected) in [
        (7_000, 9_000, "host"),
        (9_000, 7_000, "rayon"),
        (10_000, 9_000, "counter"),
        (8_000, 8_000, "host"),
        (9_000, 8_000, "rayon"),
    ] {
        let ctx = price(2).grant_cpu_profile(cpu_profile("tick", serial, parallel)?)?;
        let plan = p.prepare(&ctx)?;
        assert_eq!(plan.provider(), expected);
        assert_eq!(
            plan.cpu_workers(),
            match expected {
                "host" => Some(1),
                "rayon" => Some(2),
                _ => None,
            }
        );
        assert_eq!(
            plan.projected_cpu_costs(),
            Some([serial.into(), parallel.into()])
        );
        assert_eq!(
            plan.projected_costs(),
            Some([serial.min(parallel).into(), 8_000])
        );
        let cpu = if parallel < serial { "rayon" } else { "host" };
        for policy in [Preferred(Cpu), Required(Cpu)] {
            assert_eq!(
                p.prepare(&ctx.clone().select_device(policy))?.provider(),
                cpu
            );
        }
        assert_eq!(
            p.prepare(&ctx.clone().select_device(Preferred(Mixed)))?
                .provider(),
            "counter"
        );
        assert_eq!(p.prepare(&ctx.memory_limit(71))?.provider(), cpu);
    }
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn profile_must_cover_the_host_comparison_only_when_needed() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let p = program(&mut tick, false, Automatic)?;
    let wrong = grant().grant_cpu_profile(cpu_profile("other", 1, 2)?)?;
    assert!(matches!(p.prepare(&wrong), Err(Error::MissingCostEvidence)));
    assert_eq!(
        p.prepare(&wrong.clone().select_device(Required(Gpu)))?
            .provider(),
        "counter"
    );
    assert!(matches!(
        p.prepare(&wrong.clone().select_device(Required(Cpu))),
        Err(Error::MissingCostEvidence)
    ));
    assert_eq!(
        p.prepare(&wrong.cpu_workers(1.try_into().unwrap())?)?
            .provider(),
        "counter"
    );
    let ctx = ExecutionContext::declare().grant_cpu_profile(cpu_profile("tick", 10, 2)?)?;
    assert_eq!(p.prepare(&ctx)?.provider(), "rayon");
    let step = support::manifest().ordered(&mut tick, |mut t| t.update("extra", |_, _| Ok(())))?;
    let extra = p.transition(step);
    assert!(matches!(
        extra.prepare(&ctx),
        Err(Error::MissingCostEvidence)
    ));
    assert!(matches!(
        CpuProfile::new("tick", 1.try_into().unwrap(), []),
        Err(Error::InvalidCostProfile)
    ));
    Ok(())
}

#[cfg(feature = "parallel")]
#[test]
fn worker_ceiling_changes_mixed_placement_before_execution() -> Result<()> {
    let mut tick = support::manifest().field(support::record(), [])?;
    let program = program(&mut tick, true, Automatic)?;
    let two = cpu_profile("tick", 12_000, 9_000)?;
    let four = CpuProfile::new(
        "tick",
        4.try_into().unwrap(),
        [5, 15].map(|items| CpuCostPoint {
            items,
            serial_step_ps: 12_000,
            parallel_step_ps: 7_000,
        }),
    )?;
    for (cap, host_ps, threads, selected) in [
        (1, 12_000, 1, None),
        (3, 9_000, 2, None),
        (4, 7_000, 4, Some(4)),
    ] {
        let ctx =
            price(2).grant_cpu_profiles(cap.try_into().unwrap(), [four.clone(), two.clone()])?;
        let plan = program.prepare(&ctx)?;
        assert_eq!(
            plan.cpu_estimates()[0],
            CpuEstimate {
                workers: threads,
                step_ps: host_ps
            }
        );
        assert_eq!(plan.projected_costs(), Some([host_ps, 8_000]));
        assert_eq!(plan.cpu_workers(), selected);
        assert_eq!(
            plan.provider(),
            if selected.is_some() {
                "rayon"
            } else {
                "counter"
            }
        );
        for policy in [Required(Cpu), Preferred(Cpu)] {
            let host = program.prepare(&ctx.clone().select_device(policy))?;
            assert_eq!(host.cpu_workers(), Some(threads));
        }
        assert_eq!(
            program
                .prepare(&ctx.clone().memory_limit(71))?
                .cpu_workers(),
            Some(threads)
        );
        assert_eq!(
            program
                .prepare(&ctx.select_device(Required(Mixed)))?
                .cpu_workers(),
            None
        );
    }
    Ok(())
}

mod support;
