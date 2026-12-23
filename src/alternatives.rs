//! Preparation of a finite set of owner-authorized descriptions of the same
//! computation. Keys identify numerical contracts, never cast instructions.

use crate::{Error, ExecutionContext, Fallback, Plan, Program, Result, Selection};

/// Preparation outcome for one explicitly admitted alternative.
#[derive(Debug, PartialEq, Eq)]
pub struct Assessment<K> {
    /// Owner-supplied identity, in declaration order.
    pub choice: K,
    /// Complete recurring cost in picoseconds, or the reason for exclusion.
    pub recurring_ps: Result<u128>,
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
    /// observations. Exclude setup and final teardown. No numerical inputs are read.
    ///
    /// Required keys exclude all others before preparation. A feasible preference
    /// precedes projected cost. Incomparable preferences have no implicit priority.
    /// Exact cost ties retain declaration order. Failures after instantiation
    /// never trigger a change of representation.
    pub fn prepare_alternatives<'a, K: Copy + Eq>(
        &self,
        policy: Selection<K>,
        choices: impl IntoIterator<Item = (K, &'a Program)>,
        recurring_ps: impl Fn(K, &Plan) -> u128,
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
    pub fn try_prepare_alternatives<'a, K: Copy + Eq>(
        &self,
        policy: Selection<K>,
        choices: impl IntoIterator<Item = (K, Result<&'a Program>)>,
        recurring_ps: impl Fn(K, &Plan) -> u128,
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
            match program.and_then(|p| p.prepare(self)) {
                Ok(plan) => {
                    let cost = recurring_ps(key, &plan);
                    let index = assessments.len();
                    assessments.push(Assessment {
                        choice: key,
                        recurring_ps: Ok(cost),
                        fallbacks: plan.fallbacks().to_vec(),
                    });
                    viable.push((index, cost, plan));
                }
                Err(reason) => assessments.push(Assessment {
                    choice: key,
                    recurring_ps: Err(reason),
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
        let index = viable
            .iter()
            .enumerate()
            .filter(|(_, (i, _, _))| eligible(*i))
            .min_by_key(|(_, (_, cost, _))| *cost)
            .map(|(index, _)| index)
            .ok_or(Error::ConflictingPreferences)?;
        let (winner, _, plan) = viable.swap_remove(index);
        let choice = assessments[winner].choice;
        Ok(Resolution {
            choice,
            plan,
            assessments,
            unmet_preference: preferred.filter(|key| *key != choice),
        })
    }
}
