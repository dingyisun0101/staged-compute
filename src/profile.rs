//! Interpolate the owner's measured per-step costs once at preparation.
use crate::{Device, Error, Result};
use std::sync::Arc;

/// A measurement at the item count declared by [crate::DeviceBindings::new].
/// Both costs cover one complete recurring step, including scheduled observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CostPoint {
    /// Work items in this block, using the same unit at every point.
    pub items: usize,
    /// Total host time in picoseconds per step.
    pub cpu_step_ps: u64,
    /// Total resident time in picoseconds per step, including host solver work.
    /// Exclude the mixed exchange priced separately by [crate::TransferCost].
    pub gpu_step_ps: u64,
}

/// Immutable, size-dependent costs for one provider and placement class.
/// The owner supplies measurements for the intended workload and environment.
/// Context clones share the points. Prepared runs retain only the decision.
///
/// ```
/// use staged_compute::{CostPoint, CostProfile, ExecutionContext, Gpu};
/// let costs = CostProfile::new(Gpu, "solver", [
///     CostPoint { items: 100, cpu_step_ps: 1_000, gpu_step_ps: 1_800 },
///     CostPoint { items: 400, cpu_step_ps: 4_000, gpu_step_ps: 2_100 },
/// ])?;
/// let context = ExecutionContext::declare().grant_gpu_profile(costs);
/// # Ok::<(), staged_compute::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct CostProfile {
    placement: Device,
    provider: &'static str,
    points: Arc<[CostPoint]>,
}

impl CostProfile {
    /// Require a named GPU or mixed provider and at least two points ordered
    /// by strictly increasing item count. Measured times may rise or fall.
    pub fn new(
        placement: Device,
        provider: &'static str,
        points: impl IntoIterator<Item = CostPoint>,
    ) -> Result<Self> {
        let points: Arc<[CostPoint]> = points.into_iter().collect();
        if placement == Device::Cpu
            || provider.is_empty()
            || points.len() < 2
            || points.windows(2).any(|p| p[0].items >= p[1].items)
        {
            return Err(Error::InvalidCostProfile);
        }
        Ok(Self {
            placement,
            provider,
            points,
        })
    }

    pub(crate) fn costs(
        &self,
        placement: Device,
        provider: &str,
        items: usize,
    ) -> Result<Option<[u128; 2]>> {
        if placement != self.placement || provider != self.provider {
            return Ok(None);
        }
        let points = &self.points;
        match points.binary_search_by_key(&items, |p| p.items) {
            Ok(i) => {
                let p = points[i];
                Ok(Some([u128::from(p.cpu_step_ps), u128::from(p.gpu_step_ps)]))
            }
            Err(i) if i == 0 || i == points.len() => Ok(None),
            Err(i) => {
                let (a, b) = (points[i - 1], points[i]);
                // The weights sum to a u64 span. Even with both times at
                // u64::MAX the weighted sum plus half the span fits in u128.
                let span = u64::try_from(b.items - a.items).map_err(|_| Error::SizeOverflow)?;
                let offset = u64::try_from(items - a.items).map_err(|_| Error::SizeOverflow)?;
                let interpolate = |left: u64, right: u64| {
                    let sum = u128::from(left) * u128::from(span - offset)
                        + u128::from(right) * u128::from(offset);
                    (sum + u128::from(span / 2)) / u128::from(span)
                };
                Ok(Some([
                    interpolate(a.cpu_step_ps, b.cpu_step_ps),
                    interpolate(a.gpu_step_ps, b.gpu_step_ps),
                ]))
            }
        }
    }
}
