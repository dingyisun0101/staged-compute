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
    let step = Transition::ordered(&mut *tick, |mut t| {
        t.select_device(operation).update("tick", |old, new| {
            new[0] = old[0] + 1;
            Ok(())
        })
    })?;
    let mut fields = DeviceBindings::<Counter>::new("counter", 10, 64);
    if mixed {
        fields = fields.with_host_exchange(EXCHANGE);
    }
    let key = fields.state(tick, [], |c| Ok(vec![c.0]))?;
    let step = step.with_device_block(
        fields,
        || Ok(()),
        move |_, data| Ok(Counter(data.get(&key)?[0])),
    )?;
    Ok(Program::declare().transition(step))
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
    let mut tick = Field::new([])?;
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
    let mut tick = Field::new([])?;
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
    let mut tick = Field::new([])?;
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
