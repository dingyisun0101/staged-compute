use crate::{
    Element, Error, Field, ReadSet, Result, Selection, Workspace,
    device::Policies,
    field::{Buffer, Descriptor},
    read::{Frame, slice},
    workspace::{Bind, Kernel},
};
use std::{any::Any, cell::RefCell, sync::Arc};

/// A logical update before placement and version resolution.
pub(crate) struct Update {
    pub(crate) name: &'static str,
    /// Write targets occupy this prefix of the inputs.
    pub(crate) outputs: usize,
    pub(crate) batch: [u8; 2],
    pub(crate) operations: Arc<[&'static str]>,
    pub(crate) inputs: Vec<Arc<Descriptor>>,
    pub(crate) policies: Policies,
    pub(crate) invoke: Kernel,
}

/// Clear unpublished data left by a previous step, including any failed attempt.
fn output<T: Element>(buffer: &mut Buffer) -> &mut [T] {
    let out = workspace(buffer);
    out.fill(T::default());
    out
}

/// This path requires a total write on success. Contents are unspecified on entry.
fn workspace<T: Element>(buffer: &mut Buffer) -> &mut [T] {
    let data: &mut dyn Any = buffer.as_mut();
    data.downcast_mut::<Vec<T>>()
        .expect("prepared output matches target type")
}

/// Accumulates operations only while the declaration closure is running.
pub struct Draft(RefCell<Vec<Update>>);

/// Maximum independent spatial and temporal extents promised by a total-write kernel.
#[derive(Clone, Copy)]
pub struct Tile {
    /// Output elements per parallel task, excluding any overlapping reads.
    pub sites: std::num::NonZeroUsize,
    /// Maximum number of equivalent local steps without external observations.
    pub steps: std::num::NonZeroU8,
}

/// Work on disjoint regions of private scratch inside a running kernel.
/// A pass joins before returning. A serial grant receives one whole slice.
/// In a worker pool the first failing region in index order supplies the error.
pub struct Partitions {
    #[cfg(feature = "parallel")]
    workers: usize,
    #[cfg(feature = "parallel")]
    limited: bool,
    // Keep this grant inside the executor thread that invokes the kernel.
    _local: std::marker::PhantomData<*const ()>,
}

impl Partitions {
    pub(crate) fn serial() -> Self {
        Self {
            #[cfg(feature = "parallel")]
            workers: 1,
            #[cfg(feature = "parallel")]
            limited: false,
            _local: std::marker::PhantomData,
        }
    }

    /// A plan can use a smaller share of its context's pool.
    #[cfg(feature = "parallel")]
    pub(crate) fn pooled(workers: usize, capacity: usize) -> Self {
        debug_assert!((2..=capacity).contains(&workers));
        Self {
            workers,
            limited: workers < capacity,
            _local: std::marker::PhantomData,
        }
    }

    /// Upper bound on simultaneous region callbacks for one joined pass.
    /// A serial caller has one. Small inputs may expose fewer regions.
    pub fn workers(&self) -> usize {
        #[cfg(feature = "parallel")]
        return self.workers;
        #[cfg(not(feature = "parallel"))]
        1
    }

    /// Whether preparation assigned this kernel to a resident worker pool.
    pub fn is_parallel(&self) -> bool {
        self.workers() > 1
    }

    /// Keep each region and its error index intact. A narrower plan groups
    /// adjacent regions into at most `workers` sequential folds without a
    /// temporary table. All plans use the same pool and join before publication.
    #[cfg(feature = "parallel")]
    fn dispatch<I, E>(
        &self,
        regions: I,
        work: impl Fn(I::Item) -> std::result::Result<(), E> + Send + Sync,
    ) -> std::result::Result<(), E>
    where
        I: rayon::iter::IndexedParallelIterator,
        E: Send,
    {
        use rayon::prelude::*;
        if self.limited && regions.len() > self.workers {
            let group = regions.len().div_ceil(self.workers);
            return regions
                .fold_chunks(
                    group,
                    || None,
                    |error, region| error.or_else(|| work(region).err()),
                )
                .find_map_first(std::convert::identity)
                .map_or(Ok(()), Err);
        }
        regions
            .find_map_first(|region| work(region).err())
            .map_or(Ok(()), Err)
    }

    /// Split a buffer at multiples of the requested number of sites.
    /// The callback gets the global start index and the writable region.
    pub fn for_each<T: Send>(
        &self,
        out: &mut [T],
        sites: std::num::NonZeroUsize,
        work: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        self.try_for_each(out, sites, work)
    }

    /// Like [Self::for_each], preserving the operation owner's error type.
    pub fn try_for_each<T: Send, E: Send>(
        &self,
        out: &mut [T],
        sites: std::num::NonZeroUsize,
        work: impl Fn(usize, &mut [T]) -> std::result::Result<(), E> + Sync,
    ) -> std::result::Result<(), E> {
        let size = sites.get();
        #[cfg(feature = "parallel")]
        if self.is_parallel() && out.len() > size {
            use rayon::prelude::*;
            return self.dispatch(out.par_chunks_mut(size).enumerate(), |(k, chunk)| {
                work(k * size, chunk)
            });
        }
        let _ = size;
        work(0, out)
    }

    /// Split two equally sized buffers along the same boundaries.
    pub fn for_each_pair<T: Send, U: Send>(
        &self,
        a: &mut [T],
        b: &mut [U],
        sites: std::num::NonZeroUsize,
        work: impl Fn(usize, &mut [T], &mut [U]) -> Result<()> + Sync,
    ) -> Result<()> {
        if a.len() != b.len() {
            return Err(Error::ShapeMismatch);
        }
        let size = sites.get();
        #[cfg(feature = "parallel")]
        if self.is_parallel() && a.len() > size {
            use rayon::prelude::*;
            let regions = a
                .par_chunks_mut(size)
                .zip(b.par_chunks_mut(size))
                .enumerate();
            return self.dispatch(regions, |(k, (x, y))| work(k * size, x, y));
        }
        let _ = size;
        work(0, a, b)
    }
}

/// Scoped write authority for a single field. These handles cannot outlive the declaration.
pub struct State<'a, T: Element> {
    field: Field<T>,
    draft: &'a Draft,
    policies: Policies,
}

impl<T: Element> State<'_, T> {
    /// Read this identity from a sibling operation in the same declaration.
    pub fn read(&self) -> &Field<T> {
        &self.field
    }

    /// Add a placement request for subsequent operations on this scoped target.
    pub fn select_device(&mut self, selection: Selection) -> &mut Self {
        self.policies.add(selection);
        self
    }

    /// Declare a kernel over the previous field and a separate, default-filled output.
    /// A returned error discards all writes in this step.
    pub fn update(
        &mut self,
        name: &'static str,
        kernel: impl Fn(&[T], &mut [T]) -> Result<()> + Send + Sync + 'static,
    ) -> Result<()> {
        self.update_with(name, (), move |old, (), out| kernel(old, out))
    }

    /// Declare additional read dependencies. Kernels must be deterministic functions of their
    /// inputs and immutable parameters, with no externally visible side effects.
    pub fn update_with<R: ReadSet>(
        &mut self,
        name: &'static str,
        reads: R,
        kernel: impl for<'a> Fn(&[T], R::Slices<'a>, &mut [T]) -> Result<()> + Send + Sync + 'static,
    ) -> Result<()> {
        self.update_chain(vec![name], reads, kernel)
    }

    /// Register one total chain with the names of all operations in evaluation order.
    /// Only the final version publishes and intermediate results remain private.
    pub fn update_chain<R: ReadSet>(
        &mut self,
        operations: Vec<&'static str>,
        reads: R,
        kernel: impl for<'a> Fn(&[T], R::Slices<'a>, &mut [T]) -> Result<()> + Send + Sync + 'static,
    ) -> Result<()> {
        self.single(operations, reads, (), move |old, input, out, ()| {
            kernel(old, input, out)
        })
    }

    /// Like [Self::update_with], with private scratch allocated once per host
    /// run. The output starts at its default value. Scratch is unspecified.
    pub fn update_with_workspace<R: ReadSet, W: Send + 'static>(
        &mut self,
        name: &'static str,
        reads: R,
        workspace: Workspace<W>,
        kernel: impl for<'a> Fn(&[T], R::Slices<'a>, &mut [T], &mut W) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        self.single(vec![name], reads, workspace, kernel)
    }

    fn single<R: ReadSet, B: Bind>(
        &mut self,
        operations: Vec<&'static str>,
        reads: R,
        binding: B,
        kernel: impl for<'a> Fn(&[T], R::Slices<'a>, &mut [T], &mut B::Scratch) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        let name = *operations.last().ok_or(Error::EmptyTransition)?;
        let mut inputs = reads.dependencies().0;
        inputs.insert(0, self.field.desc.clone());
        let invoke = binding.bind(move |buffers, slots, outputs, _, _, scratch| {
            let old = slice(&buffers[slots[0]]);
            let out = output(&mut outputs[0]);
            kernel(
                old,
                R::decode(Frame {
                    buffers,
                    slots: &slots[1..],
                }),
                out,
                scratch,
            )
        });
        self.draft.0.borrow_mut().push(Update {
            name,
            outputs: 1,
            operations: operations.into(),
            batch: [1, 1],
            inputs,
            policies: self.policies.clone(),
            invoke,
        });
        Ok(())
    }

    /// Produce both complete arrays from the same two inputs and one scalar.
    /// Each call owns a disjoint tile starting at the supplied global offset.
    /// The fourth argument counts equivalent steps. For serial execution the whole
    /// output is supplied for one step. A failed block can be replayed one step at a time.
    /// The callback must overwrite every element on success, ignoring prior contents.
    pub fn overwrite_pair(
        &mut self,
        other: &mut State<'_, T>,
        name: &'static str,
        parameter: &Field<T>,
        tile: Tile,
        kernel: impl Fn((&[T], &[T]), T, usize, u8, (&mut [T], &mut [T])) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        if !std::ptr::eq(self.draft, other.draft) {
            return Err(Error::DifferentTransitions);
        }
        if self.field.shape() != other.field.shape() || !parameter.shape().is_empty() {
            return Err(Error::ShapeMismatch);
        }
        let invoke = move |buffers: &[Buffer],
                           slots: &[usize],
                           outputs: &mut [Buffer],
                           partitions: &Partitions,
                           steps: u8| {
            let [a, b] = outputs else {
                unreachable!("paired output")
            };
            let old = (slice(&buffers[slots[0]]), slice(&buffers[slots[1]]));
            let p = slice::<T>(&buffers[slots[2]])[0];
            let out = (workspace(a), workspace(b));
            // Parallel tiled writes have no callbacks when there are no tiles.
            if partitions.is_parallel() && out.0.is_empty() {
                return Ok(());
            }
            partitions.for_each_pair(out.0, out.1, tile.sites, |start, a, b| {
                kernel(old, p, start, steps, (a, b))
            })
        };
        self.draft.0.borrow_mut().push(Update {
            name,
            outputs: 2,
            operations: Arc::from([name]),
            batch: [1, tile.steps.get()],
            inputs: vec![
                self.field.desc.clone(),
                other.field.desc.clone(),
                parameter.desc.clone(),
            ],
            policies: self.policies.combined(&other.policies),
            invoke: Kernel::Shared(Arc::new(invoke)),
        });
        Ok(())
    }

    /// Declare a single kernel with two outputs under the same transition authority.
    /// Both inputs precede either output. A failure publishes neither result.
    pub fn update_pair_with<U: Element, R: ReadSet>(
        &mut self,
        other: &mut State<'_, U>,
        name: &'static str,
        reads: R,
        kernel: impl for<'a> Fn((&[T], &[U]), R::Slices<'a>, (&mut [T], &mut [U])) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        self.overwrite_pair_with(other, name, reads, move |old, inputs, (a, b), _| {
            a.fill(T::default());
            b.fill(U::default());
            kernel(old, inputs, (a, b))
        })
    }

    /// Write both private outputs in full. Their entry contents are unspecified.
    /// The kernel may partition independent writes into successive passes.
    /// On error the executor discards both candidates, including finished regions.
    pub fn overwrite_pair_with<U: Element, R: ReadSet>(
        &mut self,
        other: &mut State<'_, U>,
        name: &'static str,
        reads: R,
        kernel: impl for<'a> Fn(
            (&[T], &[U]),
            R::Slices<'a>,
            (&mut [T], &mut [U]),
            &Partitions,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        self.overwrite_pair_steps_with(
            other,
            name,
            reads,
            std::num::NonZeroU8::MIN,
            move |old, inputs, out, pool, _| kernel(old, inputs, out, pool),
        )
    }

    /// As in [Self::overwrite_pair_with], with an explicit promise that
    /// the pure kernel can perform between one and `limit` consecutive steps.
    /// Only a single-operation plan can receive multiple steps. The executor
    /// replays failed batches one step at a time to recover the exact boundary.
    /// Auxiliary reads must stay constant throughout a batch.
    pub fn overwrite_pair_steps_with<U: Element, R: ReadSet>(
        &mut self,
        other: &mut State<'_, U>,
        name: &'static str,
        reads: R,
        limit: std::num::NonZeroU8,
        kernel: impl for<'a> Fn(
            (&[T], &[U]),
            R::Slices<'a>,
            (&mut [T], &mut [U]),
            &Partitions,
            u8,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        self.pair(
            other,
            name,
            reads,
            limit,
            (),
            move |old, inputs, out, pool, steps, ()| kernel(old, inputs, out, pool, steps),
        )
    }

    /// Like [Self::overwrite_pair_with], with private scratch allocated once
    /// per host run. Overwrite both outputs completely on success. Initialize
    /// scratch before reading it, including after a retry or restore.
    pub fn overwrite_pair_with_workspace<U: Element, R: ReadSet, W: Send + 'static>(
        &mut self,
        other: &mut State<'_, U>,
        name: &'static str,
        reads: R,
        scratch: Workspace<W>,
        kernel: impl for<'a> Fn(
            (&[T], &[U]),
            R::Slices<'a>,
            (&mut [T], &mut [U]),
            &Partitions,
            &mut W,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        self.pair(
            other,
            name,
            reads,
            std::num::NonZeroU8::MIN,
            scratch,
            move |old, inputs, out, pool, _, work| kernel(old, inputs, out, pool, work),
        )
    }

    fn pair<U: Element, R: ReadSet, B: Bind>(
        &mut self,
        other: &mut State<'_, U>,
        name: &'static str,
        reads: R,
        limit: std::num::NonZeroU8,
        binding: B,
        kernel: impl for<'a> Fn(
            (&[T], &[U]),
            R::Slices<'a>,
            (&mut [T], &mut [U]),
            &Partitions,
            u8,
            &mut B::Scratch,
        ) -> Result<()>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        if !std::ptr::eq(self.draft, other.draft) {
            return Err(Error::DifferentTransitions);
        }
        let mut inputs = vec![self.field.desc.clone(), other.field.desc.clone()];
        inputs.extend(reads.dependencies().0);
        let invoke = binding.bind(move |buffers, slots, outputs, partitions, count, scratch| {
            let [first, second] = outputs else {
                unreachable!("two prepared outputs")
            };
            kernel(
                (slice(&buffers[slots[0]]), slice(&buffers[slots[1]])),
                R::decode(Frame {
                    buffers,
                    slots: &slots[2..],
                }),
                (workspace(first), workspace(second)),
                partitions,
                count,
                scratch,
            )
        });
        self.draft.0.borrow_mut().push(Update {
            name,
            outputs: 2,
            operations: Arc::from([name]),
            batch: [limit.get(); 2],
            inputs,
            policies: self.policies.combined(&other.policies),
            invoke,
        });
        Ok(())
    }
}

mod private {
    pub trait Sealed {}
}

/// Mutable declarations authorized for a transition. Tuples compose independent targets.
pub trait Targets: private::Sealed {
    /// Temporary state handles with the same structure as the supplied declarations.
    type Handles<'a>;

    #[doc(hidden)]
    fn open(self, draft: &Draft) -> Self::Handles<'_>;
}

/// Single-use authority to bind a field inside a transition. Only the
/// declaration machinery can create a scope.
pub struct TargetScope<'a>(&'a Draft);

impl<'a> TargetScope<'a> {
    /// Borrow one mutable field and open its temporary state.
    pub fn bind<T: Element>(self, field: &mut Field<T>) -> State<'a, T> {
        State {
            field: field.read_handle(),
            draft: self.0,
            policies: Policies::default(),
        }
    }
}

/// A consumer-owned declaration that opens one field for writing. Wrap the
/// state together with its own metadata without exposing the underlying
/// mutable field to callers.
pub trait Target {
    /// Write handle valid only within the transition.
    type Handle<'a>;
    /// Open a field under the supplied authority.
    fn open_target<'a>(&mut self, scope: TargetScope<'a>) -> Self::Handle<'a>;
}

impl<T: Element> Target for Field<T> {
    type Handle<'a> = State<'a, T>;
    fn open_target<'a>(&mut self, scope: TargetScope<'a>) -> State<'a, T> {
        scope.bind(self)
    }
}
impl<T: Target> private::Sealed for &mut T {}
impl<T: Target> Targets for &mut T {
    type Handles<'a> = T::Handle<'a>;
    fn open(self, draft: &Draft) -> Self::Handles<'_> {
        self.open_target(TargetScope(draft))
    }
}

macro_rules! targets {
    ($($index:tt : $t:ident),+) => {
        impl<$($t:Targets),+> private::Sealed for ($($t,)+) {}
        impl<$($t:Targets),+> Targets for ($($t,)+) {
            type Handles<'a> = ($($t::Handles<'a>,)+);
            fn open(self,draft:&Draft) -> Self::Handles<'_> {($(self.$index.open(draft),)+)}
        }
    };
}
targets!(0:A, 1:B);
targets!(0:A, 1:B, 2:C);
targets!(0:A, 1:B, 2:C, 3:D);

/// A complete group of writes. Declaration never invokes the numerical kernels.
///
/// ```compile_fail
/// use staged_compute::Executor;
/// let m = staged_compute::ExecutionContext::declare().manifest();
/// let x = m.field(staged_compute::Counter, [3]).unwrap();
/// m.ordered(&x, |mut state| state.update("write", |_,_| Ok(()))).unwrap();
/// ```
pub struct Transition {
    #[cfg(feature = "parallel")]
    pub(crate) cpu_workload: Option<(&'static str, usize)>,
    pub(crate) stage: Option<crate::schedule::Stage>,
    pub(crate) candidate: Option<crate::provider::Candidate>,
    pub(crate) ordered: bool,
    pub(crate) updates: Vec<Update>,
}

impl Transition {
    /// Offer equivalent serial and partitioned execution of this entire
    /// transition. The owner guarantees both paths use the declared storage.
    /// A profile covers this transition alone, never additional transitions.
    #[cfg(feature = "parallel")]
    pub fn with_cpu_workload(mut self, name: &'static str, items: usize) -> Result<Self> {
        if name.is_empty() || self.cpu_workload.is_some() {
            return Err(Error::IncompatibleProvider);
        }
        self.cpu_workload = Some((name, items));
        Ok(self)
    }

    /// Later operations read earlier outputs in declaration order.
    pub(crate) fn ordered<T: Targets>(
        targets: T,
        build: impl FnOnce(T::Handles<'_>) -> Result<()>,
    ) -> Result<Self> {
        Self::declare(true, targets, build)
    }

    /// Every operation reads the starting versions. Writing a field twice is invalid.
    pub(crate) fn simultaneous<T: Targets>(
        targets: T,
        build: impl FnOnce(T::Handles<'_>) -> Result<()>,
    ) -> Result<Self> {
        Self::declare(false, targets, build)
    }

    fn declare<T: Targets>(
        ordered: bool,
        targets: T,
        build: impl FnOnce(T::Handles<'_>) -> Result<()>,
    ) -> Result<Self> {
        let draft = Draft(RefCell::new(Vec::new()));
        build(targets.open(&draft))?;
        let updates = draft.0.into_inner();
        if updates.is_empty() {
            return Err(Error::EmptyTransition);
        }
        if !ordered {
            let mut seen = std::collections::HashSet::new();
            for op in &updates {
                if op.inputs[..op.outputs]
                    .iter()
                    .any(|target| !seen.insert(&target.id))
                {
                    return Err(Error::ConflictingWrites);
                }
            }
        }
        Ok(Self {
            #[cfg(feature = "parallel")]
            cpu_workload: None,
            ordered,
            updates,
            stage: None,
            candidate: None,
        })
    }
}
