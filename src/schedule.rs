//! Let an operation owner recognize a complete sequence at preparation.
//! Erased stage metadata never enters the numerical execution path.
use crate::{
    DeviceBindings, DeviceBlock, DeviceInputs, Error, Result, Transition, provider::Candidate,
};
use std::any::Any;

/// An operation owner's typed description of one transition. All stages
/// must belong to the same implementation family. A provider can use an
/// enum to distinguish the operations it knows how to combine.
pub trait DeviceStage: Send + Sync + Sized + 'static {
    /// Inspect the exact declaration order. Return Ok(()) without calling
    /// offer for an unsupported sequence. Keep compilation and allocation
    /// inside the callbacks so unselected providers consume no resources.
    fn compose(stages: &[&Self], schedule: &mut DeviceSchedule<'_>) -> Result<()>;
}

/// A preparation-time offer for the entire ordered program.
pub struct DeviceSchedule<'a> {
    groups: &'a [Transition],
    candidate: Option<Candidate>,
}
impl DeviceSchedule<'_> {
    /// Register a single equivalent implementation of every stage. Field
    /// roles, reductions, memory and placement use the ordinary block checks.
    pub fn offer<B: DeviceBlock, P: Send + Sync + 'static>(
        &mut self,
        fields: DeviceBindings<B>,
        prepare: impl Fn() -> Result<P> + Send + Sync + 'static,
        instantiate: impl Fn(&P, DeviceInputs<'_>) -> Result<B> + Send + Sync + 'static,
    ) -> Result<()> {
        if self.candidate.is_some() {
            return Err(Error::IncompatibleProvider);
        }
        self.candidate = Some(fields.candidate(
            self.groups.iter().flat_map(|g| &g.updates),
            prepare,
            instantiate,
        )?);
        Ok(())
    }
}

pub(crate) struct Stage {
    value: Box<dyn Any + Send + Sync>,
    compose: fn(&mut DeviceSchedule<'_>) -> Result<()>,
}

impl Transition {
    /// Supply a typed provider description for composition. A transition
    /// can have either this description or a fixed device block.
    pub fn with_device_stage<S: DeviceStage>(mut self, stage: S) -> Result<Self> {
        if self.candidate.is_some() || self.stage.is_some() {
            return Err(Error::IncompatibleProvider);
        }
        self.stage = Some(Stage {
            value: Box::new(stage),
            compose: |schedule| {
                let stages = schedule
                    .groups
                    .iter()
                    .map(|g| g.stage.as_ref()?.value.downcast_ref::<S>())
                    .collect::<Option<Vec<_>>>();
                if let Some(stages) = stages {
                    S::compose(&stages, schedule)?;
                }
                Ok(())
            },
        });
        Ok(self)
    }
}

pub(crate) fn compose(groups: &[Transition]) -> Result<Option<Candidate>> {
    let Some(first) = groups.first().and_then(|g| g.stage.as_ref()) else {
        return Ok(None);
    };
    let mut schedule = DeviceSchedule {
        groups,
        candidate: None,
    };
    (first.compose)(&mut schedule)?;
    Ok(schedule.candidate)
}
