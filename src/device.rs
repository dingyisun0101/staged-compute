use crate::{Error, Result};
use Device::*;
use Selection::*;

/// A device class. Only the CPU provider is available in this foundation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// Synchronous host kernel.
    Cpu,
    /// A GPU provider is required to honor this choice.
    Gpu,
}

/// A placement request. Automatic selection preserves inherited requirements and preferences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection {
    /// Choose among eligible implementations. The host is currently the only candidate.
    #[default]
    Automatic,
    /// Honor this device whenever possible and record any fallback.
    Preferred(Device),
    /// Reject preparation if this device cannot execute the operation.
    Required(Device),
}

/// Keep every distinct request until all three scopes can be checked jointly.
/// Only declaration and preparation use this list.
#[derive(Clone, Debug, Default)]
pub(crate) struct Policies(Vec<Selection>);

impl Policies {
    pub(crate) fn add(&mut self, choice: Selection) {
        if choice != Automatic && !self.0.contains(&choice) {
            self.0.push(choice);
        }
    }

    /// A coupled kernel must honor both outputs' placement policies.
    pub(crate) fn combined(&self, other: &Self) -> Self {
        let mut policies = self.clone();
        for &choice in &other.0 {
            policies.add(choice);
        }
        policies
    }

    fn scoped(&self, scope: Scope) -> impl Iterator<Item = (Scope, Selection)> + Clone {
        self.0.iter().copied().map(move |request| (scope, request))
    }
}

/// Origin of a device request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// Execution context.
    Context,
    /// Complete program.
    Program,
    /// Consumer-defined operation.
    Operation(&'static str),
}

/// Why a preferred device was unavailable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// A mandatory policy requires the CPU.
    RequiredBy(Scope),
    /// The context provides only a CPU executor.
    NoGpuProvider,
}

/// A preference the plan could not honor for one instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fallback {
    /// Operation dispatched on the CPU.
    pub operation: &'static str,
    /// Origin of the unmet preference.
    pub scope: Scope,
    /// Preferred device.
    pub requested: Device,
    /// Cause of the fallback.
    pub reason: Reason,
}

/// Grants one synchronous CPU executor and an optional limit on per-run numerical storage.
#[derive(Clone, Debug, Default)]
pub struct ExecutionContext {
    policies: Policies,
    pub(crate) limit: Option<usize>,
}

impl ExecutionContext {
    /// Start with automatic placement.
    pub fn declare() -> Self {
        Self::default()
    }

    /// Add a context policy without changing which devices are available.
    #[must_use]
    pub fn select_device(mut self, selection: Selection) -> Self {
        self.policies.add(selection);
        self
    }

    /// Limit managed numerical bytes per run. Repeated limits keep the tightest bound.
    #[must_use]
    pub fn memory_limit(mut self, bytes: usize) -> Self {
        self.limit = Some(self.limit.map_or(bytes, |limit| limit.min(bytes)));
        self
    }

    /// Resolve all requirements before evaluating preferences, independent of request order.
    pub(crate) fn resolve(
        &self,
        program: &Policies,
        operation: &'static str,
        local: &Policies,
        fallbacks: &mut Vec<Fallback>,
    ) -> Result<()> {
        let policies = self
            .policies
            .scoped(Scope::Context)
            .chain(program.scoped(Scope::Program))
            .chain(local.scoped(Scope::Operation(operation)));
        let mut required = None;
        for (scope, selection) in policies.clone() {
            if let Required(device) = selection {
                if let Some((first, previous)) = required {
                    if previous != device {
                        return Err(Error::ConflictingRequirements {
                            first,
                            second: scope,
                        });
                    }
                } else {
                    required = Some((scope, device));
                }
            }
        }
        if let Some((scope, Gpu)) = required {
            return Err(Error::DeviceUnavailable { scope, device: Gpu });
        }
        for (scope, selection) in policies {
            if let Preferred(Gpu) = selection {
                fallbacks.push(Fallback {
                    operation,
                    scope,
                    requested: Gpu,
                    reason: required.map_or(Reason::NoGpuProvider, |(s, _)| Reason::RequiredBy(s)),
                });
            }
        }
        Ok(())
    }
}
