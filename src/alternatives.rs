//! Preparation of a finite set of owner-authorized descriptions of the same
//! computation. Keys identify numerical contracts, never cast instructions.

use crate::{
    CalibrationReport, CostSource, ExecutionContext, Fallback, Plan, Program, Result, Selection,
    SweepCase, prepare_sweep,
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
        let mut sweep = prepare_sweep(
            policy,
            [SweepCase::new(choices, self, 1)],
            |_, key, plan| recurring_ps(key, plan),
        )?;
        Ok(sweep.cases.remove(0))
    }
}
