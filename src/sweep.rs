//! One numerical choice across a finite set of independent workloads.
use crate::{
    Assessment, CalibrationReport, CostSource, Error, ExecutionContext, Fallback, Fixture, Plan,
    Program, Resolution, Result, Selection,
};

/// One workload, its own resources, and its expected total number of steps.
/// Use the sum of step counts across repeats with the same recurring cost.
#[derive(Clone, Copy)]
pub struct SweepCase<'a, T> {
    /// Case-specific model or list of alternative declarations.
    pub workload: T,
    /// Resource grant, policies and optional calibration budget for this case.
    pub context: &'a ExecutionContext,
    /// Positive weight in steps. This does not cause any production execution.
    pub steps: u64,
}

impl<'a, T> SweepCase<'a, T> {
    /// Describe one case for [prepare_sweep].
    pub fn new(workload: T, context: &'a ExecutionContext, steps: u64) -> Self {
        Self {
            workload,
            context,
            steps,
        }
    }
}

/// One common decision and the reusable prepared result for each workload.
pub struct SweepResolution<K, P = Resolution<K>> {
    /// Owner-supplied key valid in every case.
    pub choice: K,
    /// Sum of per-step picoseconds times expected steps. Absent when a decision
    /// required no comparison and at least one estimate was unavailable.
    pub total_ps: Option<u128>,
    /// Per-case plans and diagnostics in the original case order.
    pub cases: Vec<P>,
}

/// Keep each plan aligned with its assessment until the sweep picks a
/// common column. A failed declaration or admission occupies an empty slot.
struct Admitted<'c, 'a, K> {
    context: &'c ExecutionContext,
    steps: u64,
    assessments: Vec<Assessment<K>>,
    plans: Vec<Option<(Plan, Option<&'a Fixture>)>>,
    calibration: Option<CalibrationReport>,
}

// Preference scope and requested device matter, independent of fallback reason.
fn includes(all: &[Fallback], subset: &[Fallback]) -> bool {
    subset.iter().all(|b| {
        all.iter()
            .any(|a| a.requested == b.requested && a.scope == b.scope)
    })
}

impl<'c, 'a, K: Copy + Eq> Admitted<'c, 'a, K> {
    /// Prepare each specialization at most once. Estimation waits for the
    /// intersection so a local success cannot rescue a rejected column.
    fn prepare(
        case: SweepCase<'c, impl IntoIterator<Item = (K, Result<&'a Program>)>>,
        policy: Selection<K>,
    ) -> Result<Self> {
        if case.steps == 0 {
            return Err(Error::ZeroSweepSteps);
        }
        let choices: Vec<_> = case.workload.into_iter().collect();
        if choices
            .iter()
            .enumerate()
            .any(|(i, (key, _))| choices[..i].iter().any(|(other, _)| key == other))
        {
            return Err(Error::DuplicateAlternative);
        }
        let mut assessments = Vec::new();
        let mut plans = Vec::new();
        for (choice, program) in choices {
            if matches!(policy, Selection::Required(k) if k != choice) {
                continue;
            }
            let prepared = program.and_then(|p| Ok((p.prepare(case.context)?, p.fixture.as_ref())));
            let (recurring_ps, fallbacks, plan) = match prepared {
                Ok((plan, fixture)) => (Ok(None), plan.fallbacks().to_vec(), Some((plan, fixture))),
                Err(reason) => (Err(reason), Vec::new(), None),
            };
            assessments.push(Assessment {
                choice,
                recurring_ps,
                source: None,
                fallbacks,
            });
            plans.push(plan);
        }
        Ok(Self {
            context: case.context,
            steps: case.steps,
            assessments,
            plans,
            calibration: None,
        })
    }

    /// Retain projections for all feasible choices in the report. Only the
    /// remaining contenders need comparable evidence after preferences.
    fn cost<C: Into<Option<u128>>>(
        &mut self,
        common: &[usize],
        contenders: &[usize],
        estimate: impl Fn(K, &Plan) -> C,
    ) -> Result<()> {
        for &i in common {
            let (plan, _) = self.plans[i].as_ref().ok_or(Error::NoAlternative)?;
            let entry = &mut self.assessments[i];
            let cost = estimate(entry.choice, plan).into();
            entry.recurring_ps = Ok(cost);
            entry.source = cost.map(|_| CostSource::Projected);
        }
        if contenders.len() > 1
            && contenders
                .iter()
                .any(|&i| self.assessments[i].source.is_none())
        {
            let config = self
                .context
                .calibration
                .as_ref()
                .ok_or(Error::MissingCostEvidence)?;
            let trials = contenders
                .iter()
                .map(|&i| {
                    let (plan, fixture) = self.plans[i].as_ref().ok_or(Error::NoAlternative)?;
                    Ok((fixture.ok_or(Error::MissingCostEvidence)?, plan))
                })
                .collect::<Result<Vec<_>>>()?;
            let (report, costs) = config.compare(&trials)?;
            self.calibration = Some(report);
            for (&i, (cost, source)) in contenders.iter().zip(costs) {
                self.assessments[i].recurring_ps = Ok(Some(cost));
                self.assessments[i].source = Some(source);
            }
        }
        Ok(())
    }

    /// Move out the original winning plan without preparing it a second time.
    fn finish(mut self, winner: usize, preferred: Option<K>) -> Result<Resolution<K>> {
        let choice = self.assessments[winner].choice;
        let (plan, _) = self.plans.swap_remove(winner).ok_or(Error::NoAlternative)?;
        Ok(Resolution {
            choice,
            plan,
            assessments: self.assessments,
            calibration: self.calibration,
            unmet_preference: preferred.filter(|key| *key != choice),
        })
    }
}

/// Omit an incomplete projection only for an uncontested winner. Check
/// multiplication and accumulation separately so no wrap can improve a rank.
fn total_ps<K>(rows: &[Admitted<'_, '_, K>], key: usize) -> Result<Option<u128>> {
    if rows.iter().any(|row| row.assessments[key].source.is_none()) {
        return Ok(None);
    }
    let mut total = 0_u128;
    for row in rows {
        let cost = row.assessments[key]
            .recurring_ps
            .clone()?
            .ok_or(Error::MissingCostEvidence)?;
        total = cost
            .checked_mul(u128::from(row.steps))
            .and_then(|part| total.checked_add(part))
            .ok_or(Error::SizeOverflow)?;
    }
    Ok(Some(total))
}

/// Choose a single authorized alternative for every case before any production run.
///
/// Each workload lists the same unique keys in tie-breaking order. Supply a
/// declaration error under a key when its specialization is unavailable.
/// The estimator receives the case index, key and actual prepared plan. Return
/// picoseconds per step including recurring observations, or `None` to allow
/// calibration within that case. A missing estimate in a contested case makes
/// all its contenders use the same measurement protocol.
///
/// Intersect feasibility across cases, then honor the preferred key and every
/// jointly feasible device preference. Rank remaining contenders by checked
/// total recurring cost. Each case keeps its own plan, handles and setup budget.
/// A single case preserves its original errors. For multiple cases, case-local
/// failures include the zero-based [Error::SweepCase] index.
pub fn prepare_sweep<'c, 'a, K: Copy + Eq, I, C: Into<Option<u128>>>(
    policy: Selection<K>,
    cases: impl IntoIterator<Item = SweepCase<'c, I>>,
    recurring_ps: impl Fn(usize, K, &Plan) -> C,
) -> Result<SweepResolution<K>>
where
    I: IntoIterator<Item = (K, Result<&'a Program>)>,
{
    let cases: Vec<_> = cases.into_iter().collect();
    let count = cases.len();
    let at = |index, cause| {
        if count == 1 {
            cause
        } else {
            Error::SweepCase {
                index,
                cause: Box::new(cause),
            }
        }
    };
    let mut admitted = Vec::with_capacity(count);
    for (index, case) in cases.into_iter().enumerate() {
        let row = Admitted::prepare(case, policy).map_err(|e| at(index, e))?;
        admitted.push(row);
    }
    let first = admitted.first().ok_or(Error::EmptySweep)?;
    for (index, row) in admitted.iter().enumerate().skip(1) {
        if row
            .assessments
            .iter()
            .map(|a| a.choice)
            .ne(first.assessments.iter().map(|a| a.choice))
        {
            return Err(at(index, Error::InconsistentAlternatives));
        }
    }

    // If the intersection is empty, report the first failing case per key
    // in the owner's declaration order. No estimates or trials have run yet.
    let mut common = Vec::new();
    let mut rejected = Vec::new();
    for i in 0..first.assessments.len() {
        let failure = admitted.iter().enumerate().find_map(|(index, row)| {
            row.assessments[i]
                .recurring_ps
                .as_ref()
                .err()
                .map(|e| at(index, e.clone()))
        });
        if let Some(reason) = failure {
            rejected.push(reason);
        } else {
            common.push(i);
        }
    }
    if common.is_empty() {
        return Err(match rejected.len() {
            0 => Error::NoAlternative,
            1 => rejected.remove(0),
            _ => Error::RejectedAlternatives(rejected),
        });
    }
    let preferred = match policy {
        Selection::Preferred(k) => Some(k),
        _ => None,
    };
    // Compare fallbacks within each case, never across different grants.
    // Every preference satisfied by any common candidate must be retained.
    let contenders: Vec<_> = common
        .iter()
        .copied()
        .filter(|&i| {
            common.iter().all(|&j| {
                (preferred != Some(first.assessments[j].choice) || i == j)
                    && admitted.iter().all(|row| {
                        includes(&row.assessments[j].fallbacks, &row.assessments[i].fallbacks)
                    })
            })
        })
        .collect();
    if contenders.is_empty() {
        return Err(Error::ConflictingPreferences);
    }
    for (index, row) in admitted.iter_mut().enumerate() {
        row.cost(&common, &contenders, |key, plan| {
            recurring_ps(index, key, plan)
        })
        .map_err(|e| at(index, e))?;
    }

    let mut best = None;
    for i in contenders {
        let total = total_ps(&admitted, i)?;
        if best.is_none_or(|(_, cost)| total < cost) {
            best = Some((i, total));
        }
    }
    let (winner, total_ps) = best.ok_or(Error::NoAlternative)?;
    let cases = admitted
        .into_iter()
        .map(|row| row.finish(winner, preferred))
        .collect::<Result<Vec<_>>>()?;
    Ok(SweepResolution {
        choice: cases[0].choice,
        total_ps,
        cases,
    })
}
