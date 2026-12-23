//! Preparation of a finite set of owner-authorized descriptions of the same
//! computation. Keys identify numerical contracts, never cast instructions.

use crate::{
    CalibrationReport, CostSource, Error, ExecutionContext, Fallback, Plan, Program, Result,
    Selection,
};

/// Preparation outcome for one explicitly admitted alternative.
#[derive(Debug, PartialEq, Eq)]
pub struct Assessment<K> {
    /// Owner-supplied identity, in declaration order.
    pub choice: K,
    /// Complete picoseconds per step, or the reason for exclusion. An admitted
    /// plan can have no estimate when preferences or constraints decide the outcome.
    pub recurring_ps: Result<Option<u128>>,
    /// Origin of the cost when available.
    pub source: Option<CostSource>,
    /// Device preferences this alternative could not honor.
    pub fallbacks: Vec<Fallback>,
}

/// Result of joint admission. The winner is already prepared and can be reused.
pub struct Resolution<K> {
    /// Identity of the selected alternative.
    pub choice: K,
    /// The only plan needed for instantiation and execution.
    pub plan: Plan,
    /// Diagnostics for all candidates considered under the mandatory policy.
    pub assessments: Vec<Assessment<K>>,
    /// Requested choice if unavailable, including a choice the owner did not offer.
    pub unmet_preference: Option<K>,
    /// Setup work performed when complete projections were unavailable.
    pub calibration: Option<CalibrationReport>,
}

/// Compare device requests by the request itself. The reason for missing it
/// and the selected alternative's implementation name do not affect priority.
fn includes(all: &[Fallback], subset: &[Fallback]) -> bool {
    subset.iter().all(|b| {
        all.iter()
            .any(|a| a.requested == b.requested && a.scope == b.scope)
    })
}

impl ExecutionContext {
    /// Prepare explicitly authorized alternatives for one complete workload.
    ///
    /// The operation owner supplies unique keys, equivalent declarations with
    /// corresponding device requests, and comparable estimates for the actual
    /// admitted plans. Include recurring transfers, synchronization and required
    /// observations. Exclude setup and final teardown. Return `None` for missing
    /// estimates. If a comparison is needed, every remaining contender then
    /// needs an isolated fixture and a configured calibration budget.
    ///
    /// Required keys exclude all others before preparation. A feasible preference
    /// precedes projected cost. Incomparable preferences have no implicit priority.
    /// Exact cost ties retain declaration order. Failures after instantiation
    /// never trigger a change of representation.
    pub fn prepare_alternatives<'a, K: Copy + Eq, C: Into<Option<u128>>>(
        &self,
        policy: Selection<K>,
        choices: impl IntoIterator<Item = (K, &'a Program)>,
        recurring_ps: impl Fn(K, &Plan) -> C,
    ) -> Result<Resolution<K>> {
        self.try_prepare_alternatives(
            policy,
            choices.into_iter().map(|(key, program)| (key, Ok(program))),
            recurring_ps,
        )
    }

    /// Like [Self::prepare_alternatives], including alternatives that failed
    /// during declaration. Their errors retain their place in the report and
    /// the estimator only sees successfully prepared plans. Supply failures
    /// specific to a candidate. Return shared model errors before selection.
    pub fn try_prepare_alternatives<'a, K: Copy + Eq, C: Into<Option<u128>>>(
        &self,
        policy: Selection<K>,
        choices: impl IntoIterator<Item = (K, Result<&'a Program>)>,
        recurring_ps: impl Fn(K, &Plan) -> C,
    ) -> Result<Resolution<K>> {
        let choices: Vec<_> = choices.into_iter().collect();
        if choices
            .iter()
            .enumerate()
            .any(|(i, (key, _))| choices[..i].iter().any(|(other, _)| key == other))
        {
            return Err(Error::DuplicateAlternative);
        }
        let preferred = match policy {
            Selection::Preferred(k) => Some(k),
            _ => None,
        };
        let mut assessments = Vec::new();
        let mut viable = Vec::new();
        for (key, program) in choices {
            if matches!(policy, Selection::Required(k) if k != key) {
                continue;
            }
            match program.and_then(|p| Ok((p.prepare(self)?, p.fixture.as_ref()))) {
                Ok((plan, fixture)) => {
                    let cost = recurring_ps(key, &plan).into();
                    let index = assessments.len();
                    assessments.push(Assessment {
                        choice: key,
                        recurring_ps: Ok(cost),
                        source: cost.map(|_| CostSource::Projected),
                        fallbacks: plan.fallbacks().to_vec(),
                    });
                    viable.push((index, plan, fixture));
                }
                Err(reason) => assessments.push(Assessment {
                    choice: key,
                    recurring_ps: Err(reason),
                    source: None,
                    fallbacks: Vec::new(),
                }),
            }
        }
        if viable.is_empty() {
            return match assessments.len() {
                0 => Err(Error::NoAlternative),
                1 => Err(assessments.remove(0).recurring_ps.unwrap_err()),
                _ => Err(Error::RejectedAlternatives(
                    assessments
                        .into_iter()
                        .map(|a| a.recurring_ps.unwrap_err())
                        .collect(),
                )),
            };
        }
        // A candidate must honor every preference that any admitted candidate
        // can satisfy. If none does, the owner must resolve the actual conflict.
        let eligible = |index: usize| {
            let a = &assessments[index];
            viable.iter().all(|(j, _, _)| {
                let b = &assessments[*j];
                (preferred != Some(b.choice) || preferred == Some(a.choice))
                    && includes(&b.fallbacks, &a.fallbacks)
            })
        };
        let contenders: Vec<usize> = viable
            .iter()
            .enumerate()
            .filter(|(_, (i, _, _))| eligible(*i))
            .map(|(index, _)| index)
            .collect();
        if contenders.is_empty() {
            return Err(Error::ConflictingPreferences);
        }
        let mut calibration = None;
        if contenders.len() > 1
            && contenders
                .iter()
                .any(|&i| matches!(assessments[viable[i].0].recurring_ps, Ok(None)))
        {
            let config = self
                .calibration
                .as_ref()
                .ok_or(Error::MissingCostEvidence)?;
            let trials = contenders
                .iter()
                .map(|&i| {
                    let (_, plan, fixture) = &viable[i];
                    Ok((fixture.ok_or(Error::MissingCostEvidence)?, plan))
                })
                .collect::<Result<Vec<_>>>()?;
            let (report, costs) = config.compare(&trials)?;
            calibration = Some(report);
            for (&i, (cost, source)) in contenders.iter().zip(costs) {
                let assessment = &mut assessments[viable[i].0];
                assessment.recurring_ps = Ok(Some(cost));
                assessment.source = Some(source);
            }
        }
        let index = contenders
            .into_iter()
            .min_by_key(|&i| {
                assessments[viable[i].0]
                    .recurring_ps
                    .as_ref()
                    .ok()
                    .copied()
                    .flatten()
            })
            .ok_or(Error::ConflictingPreferences)?;
        let (winner, plan, _) = viable.swap_remove(index);
        let choice = assessments[winner].choice;
        Ok(Resolution {
            choice,
            plan,
            assessments,
            calibration,
            unmet_preference: preferred.filter(|key| *key != choice),
        })
    }
}
