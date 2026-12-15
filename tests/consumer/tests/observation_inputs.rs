//! Selected observations enumerate their own inputs before checked execution.
use staged_compute::{
    Buffer, CpuResources, Definition, Error, ExecutionContext, HostAllocation, Input, Instance,
    KernelContext, Observation, Phase, Result, Value,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

/// Native state records complete-value enumeration separately from numerical reads.
struct CountedValue {
    selected: HostAllocation<u32>,
    unrelated: HostAllocation<u32>,
    enumerations: Arc<AtomicUsize>,
}
impl Value for CountedValue {
    type Metadata = ();
    type Snapshot = (u32, u32);
    fn metadata(&self) {}
    fn buffers(&self) -> Vec<Buffer> {
        self.enumerations.fetch_add(1, Ordering::SeqCst);
        Vec::new()
    }
    fn observe(&self, context: &KernelContext<'_>) -> Result<Self::Snapshot> {
        Ok((
            *context.host(&self.selected)?,
            *context.host(&self.unrelated)?,
        ))
    }
}

/// Initializes two admitted native owners and resets launch-only enumeration counts.
fn initialized() -> Result<(ExecutionContext, Instance<CountedValue>, Arc<AtomicUsize>)> {
    let context = ExecutionContext::cpu_with_resources(CpuResources::bounded(1)?, None)?;
    let enumerations = Arc::new(AtomicUsize::new(0));
    let calls = enumerations.clone();
    let input = Input::deferred((), move |context| {
        Ok(CountedValue {
            selected: context.allocate_host(size_of::<u32>(), || Ok(7))?,
            unrelated: context.allocate_host(size_of::<u32>(), || Ok(11))?,
            enumerations: calls.clone(),
        })
    });
    let instance = Definition::input(input).prepare(&context)?.initialize()?;
    enumerations.store(0, Ordering::SeqCst);
    Ok((context, instance, enumerations))
}

/// A selected native read lists no opaque buffers and bypasses whole-state enumeration.
struct Selected;
impl Observation<CountedValue> for Selected {
    type Output = u32;
    fn input_buffers(&self, _: &CountedValue) -> Result<Vec<Buffer>> {
        Ok(Vec::new())
    }
    fn observe(&self, context: &KernelContext<'_>, value: &CountedValue) -> Result<u32> {
        Ok(*context.host(&value.selected)?)
    }
}

/// An existing observation needs no new method to retain conservative enumeration.
struct DefaultInputs;
impl Observation<CountedValue> for DefaultInputs {
    type Output = u32;
    fn observe(&self, context: &KernelContext<'_>, value: &CountedValue) -> Result<u32> {
        Ok(*context.host(&value.selected)? + *context.host(&value.unrelated)?)
    }
}

#[test]
fn selected_inputs_bypass_whole_value_enumeration() -> Result<()> {
    let (context, instance, enumerations) = initialized()?;
    assert_eq!(instance.observe_with(Selected)?, 7);
    assert_eq!(instance.observe_with(Selected)?, 7);
    assert_eq!(enumerations.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 2 * size_of::<u32>());
    drop(instance);
    assert_eq!(context.resident_bytes(), 0);
    Ok(())
}

#[test]
fn default_inputs_preserve_complete_value_enumeration() -> Result<()> {
    let (_, instance, enumerations) = initialized()?;
    assert_eq!(instance.observe_with(DefaultInputs)?, 18);
    assert_eq!(enumerations.load(Ordering::SeqCst), 1);
    assert_eq!(instance.observe()?, (7, 11));
    assert_eq!(enumerations.load(Ordering::SeqCst), 2);
    Ok(())
}

/// A failed input lookup must not enter numerical execution or enumerate the value.
struct RejectedInputs<'a>(&'a AtomicUsize);
impl Observation<CountedValue> for RejectedInputs<'_> {
    type Output = u32;
    fn input_buffers(&self, _: &CountedValue) -> Result<Vec<Buffer>> {
        Err(Error::new(
            Phase::Observation,
            "selected input cache poisoned",
        ))
    }
    fn observe(&self, _: &KernelContext<'_>, _: &CountedValue) -> Result<u32> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(0)
    }
}

#[test]
fn input_enumeration_error_propagates_without_callback() -> Result<()> {
    let (context, instance, enumerations) = initialized()?;
    let callbacks = AtomicUsize::new(0);
    let error = instance
        .observe_with(RejectedInputs(&callbacks))
        .unwrap_err();
    assert_eq!(error.phase(), Phase::Observation);
    assert_eq!(
        error.to_string(),
        "Observation: selected input cache poisoned"
    );
    assert_eq!(callbacks.load(Ordering::SeqCst), 0);
    assert_eq!(enumerations.load(Ordering::SeqCst), 0);
    assert_eq!(context.resident_bytes(), 2 * size_of::<u32>());
    assert_eq!(instance.observe_with(Selected)?, 7);
    Ok(())
}
