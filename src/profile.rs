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
    curve: Curve,
}

impl CostProfile {
    /// Require a named GPU or mixed provider and at least two points ordered
    /// by strictly increasing item count. Measured times may rise or fall.
    pub fn new(
        placement: Device,
        provider: &'static str,
        points: impl IntoIterator<Item = CostPoint>,
    ) -> Result<Self> {
        if placement == Device::Cpu || provider.is_empty() {
            return Err(Error::InvalidCostProfile);
        }
        let curve = Curve::new(
            points
                .into_iter()
                .map(|p| (p.items, [p.cpu_step_ps, p.gpu_step_ps])),
        )?;
        Ok(Self {
            placement,
            provider,
            curve,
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
        self.curve.costs(items)
    }
}

/// A pair of competing step costs in the same work unit.
#[derive(Clone, Debug)]
struct Curve(Arc<[(usize, [u64; 2])]>);

impl Curve {
    fn new(points: impl Iterator<Item = (usize, [u64; 2])>) -> Result<Self> {
        let points: Arc<[_]> = points.collect();
        if points.len() < 2 || points.windows(2).any(|p| p[0].0 >= p[1].0) {
            return Err(Error::InvalidCostProfile);
        }
        Ok(Self(points))
    }

    fn costs(&self, items: usize) -> Result<Option<[u128; 2]>> {
        let points = &self.0;
        match points.binary_search_by_key(&items, |p| p.0) {
            Ok(i) => Ok(Some(points[i].1.map(u128::from))),
            Err(i) if i == 0 || i == points.len() => Ok(None),
            Err(i) => {
                let ((lo, a), (hi, b)) = (points[i - 1], points[i]);
                // The weights sum to a u64 span. Even with both times at
                // u64::MAX the weighted sum plus half the span fits in u128.
                let span = u64::try_from(hi - lo).map_err(|_| Error::SizeOverflow)?;
                let offset = u64::try_from(items - lo).map_err(|_| Error::SizeOverflow)?;
                let interpolate = |left: u64, right: u64| {
                    let sum = u128::from(left) * u128::from(span - offset)
                        + u128::from(right) * u128::from(offset);
                    (sum + u128::from(span / 2)) / u128::from(span)
                };
                Ok(Some([interpolate(a[0], b[0]), interpolate(a[1], b[1])]))
            }
        }
    }
}

/// Recurring costs for a complete serial step and a step on the declared worker pool.
#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuCostPoint {
    /// Work items for the whole transition.
    pub items: usize,
    /// Picoseconds per step without a worker pool.
    pub serial_step_ps: u64,
    /// Picoseconds per step with all granted workers, including synchronization.
    pub parallel_step_ps: u64,
}

/// A serial versus parallel comparison for one complete host workload.
/// Both paths must have identical publication and scratch requirements.
#[cfg(feature = "parallel")]
#[derive(Clone, Debug)]
pub struct CpuProfile {
    workload: &'static str,
    pub(crate) workers: std::num::NonZeroUsize,
    curve: Curve,
}

#[cfg(feature = "parallel")]
impl CpuProfile {
    /// Supply a workload declared by [crate::Transition::with_cpu_workload],
    /// at least two workers and at least two strictly increasing item counts.
    pub fn new(
        workload: &'static str,
        workers: std::num::NonZeroUsize,
        points: impl IntoIterator<Item = CpuCostPoint>,
    ) -> Result<Self> {
        if workload.is_empty() || workers.get() < 2 {
            return Err(Error::InvalidCostProfile);
        }
        let curve = Curve::new(
            points
                .into_iter()
                .map(|p| (p.items, [p.serial_step_ps, p.parallel_step_ps])),
        )?;
        Ok(Self {
            workload,
            workers,
            curve,
        })
    }

    pub(crate) fn costs(&self, workload: &str, items: usize) -> Result<Option<[u128; 2]>> {
        if workload != self.workload {
            return Ok(None);
        }
        self.curve.costs(items)
    }
}
