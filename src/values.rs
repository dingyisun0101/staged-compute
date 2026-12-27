//! Host value publication and observation with domain-owned decoding.
use crate::{Binding, Measurement, Result, Run};
use std::sync::Arc;

/// Private working storage for an arbitrary named state. Only complete
/// successful values are published. Use owned values with independent clones.
/// The caller owns execution and scheduling of this native transition.
pub struct EvolutionState<S> {
    current: S,
    candidate: S,
}

impl<R> Binding<R> {
    /// Manifest a native state after resolving its numerical components.
    /// This keeps two host values and performs no device dispatch.
    pub fn state<S: Clone>(self, initial: S) -> EvolutionState<S> {
        EvolutionState {
            candidate: initial.clone(),
            current: initial,
        }
    }
}

impl<S: Clone> EvolutionState<S> {
    /// The last successful boundary.
    pub fn current(&self) -> &S {
        &self.current
    }

    /// Every read of the first argument sees the old boundary. The second
    /// starts with that same value and can be updated in the model's order.
    /// Clone implementations may reuse storage. External effects are outside
    /// this transaction, so use addressable randomness.
    pub fn advance<E>(
        &mut self,
        step: impl FnOnce(&S, &mut S) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        self.candidate.clone_from(&self.current);
        step(&self.current, &mut self.candidate)?;
        std::mem::swap(&mut self.current, &mut self.candidate);
        Ok(())
    }
}

/// A role-preserving observation. Decoding runs on the owned result after
/// observation, leaving the retained payload size and provider unchanged.
#[derive(Clone)]
pub struct Readout<T: Clone + Send + Sync + 'static, V> {
    source: Measurement<T>,
    decode: Arc<dyn Fn(T) -> Result<V> + Send + Sync>,
}
impl<T: Clone + Send + Sync + 'static> Measurement<T> {
    /// Attach the mathematical interpretation once at declaration.
    pub fn interpret<V>(
        self,
        decode: impl Fn(T) -> Result<V> + Send + Sync + 'static,
    ) -> Readout<T, V> {
        Readout {
            source: self,
            decode: Arc::new(decode),
        }
    }
}
impl<T: Clone + Send + Sync + 'static, V> Readout<T, V> {
    /// Preserve interpretation when retaining the initial observation.
    #[must_use]
    pub fn at_initialization(&self) -> Self {
        Self {
            source: self.source.at_initialization(),
            decode: self.decode.clone(),
        }
    }
    pub(crate) fn read(&self, run: &Run) -> Result<V> {
        (self.decode)(run.observe(&self.source)?)
    }
}
impl<T: Clone + Send + Sync + 'static, V> std::ops::Deref for Readout<T, V> {
    type Target = Measurement<T>;
    fn deref(&self) -> &Self::Target {
        &self.source
    }
}

#[cfg(test)]
mod tests {
    use crate::{ExecutionContext, Executor, Inputs, Result, specialize};
    #[test]
    fn partial_update_is_discarded() {
        let ctx = ExecutionContext::declare();
        specialize!(ctx.manifest(), |fields, Real| {
            let mut s = fields.state((vec![1.0 as Real], true));
            assert!(
                s.advance(|_, v| {
                    v.0[0] = 5.;
                    v.1 = false;
                    Err(())
                })
                .is_err()
            );
            assert!(s.current().1);
            s.advance(|old, v| {
                assert_eq!(old, v);
                v.0[0] += 1.;
                Ok::<_, ()>(())
            })
            .unwrap();
            assert_eq!(s.current().0, [2.]);
        });
    }
    #[test]
    fn decoded_initial_and_live() -> Result<()> {
        let ctx = ExecutionContext::declare();
        let m = ctx.manifest();
        let mut x = m.field(crate::Counter, [1])?;
        let mut inputs = Inputs::new();
        inputs.bind(&x, [4])?;
        let live = m
            .measure("read", &x, |v| Ok(v[0]))
            .interpret(|v| Ok(format!("t{v}")));
        let first = live.at_initialization();
        let step = m.ordered(&mut x, |mut s| {
            s.update("increment", |old, new| {
                new[0] = old[0] + 1;
                Ok(())
            })
        })?;
        let mut run = m
            .program()
            .transition(step)
            .retain(&first)
            .prepare(&ctx)?
            .instantiate(inputs)?;
        run.execute_steps(1)?;
        assert_eq!(run.observe(&first)?, "t4");
        assert_eq!(run.observe(&live)?, "t5");
        Ok(())
    }
}
