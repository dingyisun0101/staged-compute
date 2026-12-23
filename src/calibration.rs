//! Bounded setup trials on disposable runs. No timing or calibration state
//! enters the prepared plan or the execution loop.
use crate::{Element, Error, Field, Inputs, Measurement, Plan, Result, Run, Source, field::Id};
use std::{
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

type Bind = Box<dyn Fn(&mut Inputs) -> Result<()> + Send + Sync>;
type Observe = Box<dyn Fn(&Run) -> Result<()> + Send + Sync>;

/// A representative workload supplied by the operation owner. All competing
/// fixtures must describe the same work, seed policy and observation cadence.
/// Use pure generators and isolated state. Do not advance application streams.
#[must_use]
pub struct Fixture {
    id: Id,
    workload: String,
    bindings: Vec<Bind>,
    observations: Vec<Observe>,
}

impl Fixture {
    /// Version the representative workload, including its observation policy.
    pub fn new(workload: impl Into<String>) -> Self {
        Self {
            id: Id::new(),
            workload: workload.into(),
            bindings: Vec::new(),
            observations: Vec::new(),
        }
    }

    pub(crate) fn invalidate(&mut self) {
        self.id = Id::new();
    }

    /// Bind through the owner's checked interface when a quantity hides
    /// storage or enforces additional scientific constraints.
    pub fn bind(
        mut self,
        supply: impl Fn(&mut Inputs) -> Result<()> + Send + Sync + 'static,
    ) -> Self {
        self.bindings.push(Box::new(supply));
        self
    }

    /// Generate data in the field's exact representation at trial setup.
    /// Include every required input. Supply one element for a scalar.
    pub fn input<T: Element, S: Source<T>>(
        self,
        field: &Field<T>,
        generate: impl Fn() -> Result<S> + Send + Sync + 'static,
    ) -> Self {
        let field = field.read_handle();
        self.bind(move |inputs| inputs.bind_shaped(&field, field.shape(), generate()?))
    }

    /// Include this measurement and its required transfers after every batch.
    pub fn observe<T: Clone + Send + Sync + 'static>(mut self, value: &Measurement<T>) -> Self {
        let value = value.clone();
        self.observations.push(Box::new(move |run| {
            std::hint::black_box(run.observe(&value)?);
            Ok(())
        }));
        self
    }

    /// Include a full host readback after every batch.
    pub fn observe_field<T: Element>(mut self, field: &Field<T>) -> Self {
        let field = field.read_handle();
        self.observations.push(Box::new(move |run| {
            std::hint::black_box(run.observe(&field)?);
            Ok(())
        }));
        self
    }
}

/// Source of a reported recurring estimate. A measured sample covers a whole
/// batch, including the fixture's observations, before normalization per step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CostSource {
    /// The owner supplied a projection.
    Projected,
    /// Fresh batch durations in execution order.
    Measured([Duration; 3]),
    /// Reused batch durations for this program, provider and grant.
    Cached([Duration; 3]),
}

/// Setup work for the comparison. This time is separate from projected step cost.
#[derive(Debug, PartialEq, Eq)]
pub struct CalibrationReport {
    /// Owner-supplied version of the execution environment.
    pub environment: String,
    /// Common fixture identity.
    pub workload: String,
    /// Number of steps between observation boundaries.
    pub batch_steps: u64,
    /// Steps actually executed, including warmups. Zero on a full cache hit.
    pub executed_steps: u64,
    /// Elapsed setup time for this comparison, including fixture initialization.
    pub elapsed: Duration,
}

#[derive(Clone)]
struct Reading {
    program: Id,
    provider: &'static str,
    resident: bool,
    samples: [Duration; 3],
}

/// Per-context setup budget. Clones of the same configured execution context
/// reuse the last successful comparison in memory. Attach a new configuration
/// when hardware, affinity, driver or any other external condition changes.
#[derive(Clone)]
pub struct Calibration {
    environment: String,
    batch_steps: u64,
    max_steps: u64,
    max_time: Duration,
    cache: Arc<Mutex<Vec<Reading>>>,
}

impl fmt::Debug for Calibration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Calibration")
            .field("environment", &self.environment)
            .field("batch_steps", &self.batch_steps)
            .field("max_steps", &self.max_steps)
            .field("max_time", &self.max_time)
            .finish_non_exhaustive()
    }
}

impl Calibration {
    /// Each uncached plan runs one warmup and three measured batches.
    /// The total step ceiling includes warmups. Elapsed time is checked
    /// between synchronous operations, which cannot be preempted.
    pub fn new(
        environment: impl Into<String>,
        batch_steps: u64,
        max_steps: u64,
        max_time: Duration,
    ) -> Result<Self> {
        let environment = environment.into();
        if environment.trim().is_empty() || batch_steps == 0 || max_steps == 0 || max_time.is_zero()
        {
            return Err(Error::InvalidCalibration);
        }
        Ok(Self {
            environment,
            batch_steps,
            max_steps,
            max_time,
            cache: Arc::default(),
        })
    }

    /// Detach from other context clones when their grants cease to match.
    pub(crate) fn invalidate(&mut self) {
        self.cache = Arc::default();
    }

    fn check_time(&self, start: Instant) -> Result<()> {
        if start.elapsed() >= self.max_time {
            return Err(Error::CalibrationBudgetExceeded);
        }
        Ok(())
    }

    fn measure(&self, start: Instant, fixture: &Fixture, plan: &Plan) -> Result<[Duration; 3]> {
        let mut inputs = Inputs::new();
        for bind in &fixture.bindings {
            self.check_time(start)?;
            bind(&mut inputs)?;
        }
        self.check_time(start)?;
        let mut run = plan.instantiate(inputs)?;
        let mut batch = || -> Result<()> {
            run.execute_steps(self.batch_steps)?;
            for observe in &fixture.observations {
                self.check_time(start)?;
                observe(&run)?;
            }
            Ok(())
        };
        self.check_time(start)?;
        batch()?;
        let mut samples = [Duration::ZERO; 3];
        for sample in &mut samples {
            self.check_time(start)?;
            let clock = Instant::now();
            batch()?;
            *sample = clock.elapsed();
            self.check_time(start)?;
        }
        Ok(samples)
    }

    /// Compare on one measurement basis. Preflight all required work before
    /// generating any data and commit cache entries only after complete success.
    pub(crate) fn compare(
        &self,
        candidates: &[(&Fixture, &Plan)],
    ) -> Result<(CalibrationReport, Vec<(u128, CostSource)>)> {
        let start = Instant::now();
        let first = candidates.first().ok_or(Error::NoAlternative)?.0;
        let workload = &first.workload;
        if workload.trim().is_empty()
            || candidates.iter().any(|(f, _)| {
                f.workload != *workload || f.observations.len() != first.observations.len()
            })
        {
            return Err(Error::IncompatibleFixtures);
        }
        let mut cache = self.cache.try_lock().map_err(|_| Error::CalibrationBusy)?;
        let cached: Vec<_> = candidates
            .iter()
            .map(|(fixture, plan)| {
                cache
                    .iter()
                    .find(|r| {
                        r.program == fixture.id
                            && r.provider == plan.provider()
                            && r.resident == plan.inner.factory.is_some()
                    })
                    .cloned()
            })
            .collect();
        let missing = u64::try_from(cached.iter().filter(|c| c.is_none()).count())
            .map_err(|_| Error::SizeOverflow)?;
        let executed_steps = missing
            .checked_mul(4)
            .and_then(|n| n.checked_mul(self.batch_steps))
            .filter(|n| *n <= self.max_steps)
            .ok_or(Error::CalibrationBudgetExceeded)?;
        let mut readings = Vec::with_capacity(candidates.len());
        let mut costs = Vec::with_capacity(candidates.len());
        for (&(fixture, plan), previous) in candidates.iter().zip(cached) {
            let (reading, source) = if let Some(r) = previous {
                let source = CostSource::Cached(r.samples);
                (r, source)
            } else {
                let samples = self.measure(start, fixture, plan)?;
                let reading = Reading {
                    program: fixture.id.clone(),
                    provider: plan.provider(),
                    resident: plan.inner.factory.is_some(),
                    samples,
                };
                (reading, CostSource::Measured(samples))
            };
            let mut times = reading.samples;
            times.sort_unstable();
            let ps = times[1].as_nanos() * 1000 / u128::from(self.batch_steps);
            if ps == 0 {
                return Err(Error::CalibrationResolution);
            }
            costs.push((ps, source));
            readings.push(reading);
        }
        self.check_time(start)?;
        *cache = readings;
        let report = CalibrationReport {
            environment: self.environment.clone(),
            workload: workload.clone(),
            batch_steps: self.batch_steps,
            executed_steps,
            elapsed: start.elapsed(),
        };
        Ok((report, costs))
    }
}
