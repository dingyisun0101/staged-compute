//! Typed declarations and preparation of a complete resident implementation.
//! Each field has its own representation, shape and access role. No field
//! discovery, name lookup or type dispatch occurs during advance.
use crate::{
    Element, Error, Field, ReadSet, Result, Transition,
    field::{Buffer, Descriptor, Id},
    observe::{Retention, Snapshot},
    plan::Prepared,
    read::slice,
    transition::Update,
};
use std::{any::Any, collections::HashMap, marker::PhantomData, sync::Arc};

/// One run's resident storage. Advance all logical updates synchronously.
/// Failure invalidates the block until a successful checkpoint restoration.
pub trait DeviceBlock: 'static {
    /// Finish the requested batch, preserving every logical step boundary.
    fn advance(&mut self, steps: u64) -> Result<()>;
}

/// An operation owner's promise that a specific reduction has equivalent
/// host and device implementations over the same ordered dependencies.
#[derive(Clone)]
pub struct ReductionKey<T: Element> {
    pub(crate) id: Id,
    invariant: PhantomData<fn(T) -> T>,
}
impl<T: Element> Default for ReductionKey<T> {
    fn default() -> Self {
        Self {
            id: Id::new(),
            invariant: PhantomData,
        }
    }
}

/// A typed entry in one block declaration. Even equal types and shapes from
/// another declaration cannot be substituted during instantiation.
#[derive(Clone)]
pub struct DeviceField<T: Element> {
    owner: Id,
    index: usize,
    invariant: PhantomData<fn(T) -> T>,
}

/// Borrowed numerical state at instantiation or restoration. A provider
/// copies the required values into its own storage before returning.
pub struct DeviceInputs<'a> {
    owner: &'a Id,
    slots: &'a [usize],
    buffers: &'a [Buffer],
}
impl<'a> DeviceInputs<'a> {
    /// Read the exact element type and count from a prepared binding.
    /// A rank-zero field has one element.
    pub fn get<T: Element>(&self, key: &DeviceField<T>) -> Result<&'a [T]> {
        if self.owner != &key.owner {
            return Err(Error::IncompatibleProvider);
        }
        Ok(slice(&self.buffers[self.slots[key.index]]))
    }
}

type Readback<B> = Arc<dyn Fn(&B) -> Result<Buffer> + Send + Sync>;
type Reduction<B> = Arc<dyn Fn(&B, ReductionTarget<'_>) -> Result<()> + Send + Sync>;

/// Initial values belong to the run and its checkpoints. A live result only
/// needs the caller's typed slot for the duration of this synchronous read.
pub(crate) enum ReductionTarget<'a> {
    Initial(&'a mut Vec<Snapshot>),
    Live(&'a mut dyn Any),
}

/// Declare all dependencies of a resident block, in any order. Readback
/// functions run only for a requested observation or checkpoint.
pub struct DeviceBindings<B: DeviceBlock> {
    manifest: crate::Manifest,
    owner: Id,
    name: &'static str,
    items: usize,
    bytes: usize,
    exchange: Option<crate::HostExchange>,
    fields: Vec<Arc<Descriptor>>,
    reads: Vec<Option<Readback<B>>>,
    contracts: Vec<(Id, Vec<Id>)>,
    reductions: Vec<Reduction<B>>,
}

impl<B: DeviceBlock> DeviceBindings<B> {
    /// Use a stable provider name, the number of work items for the whole
    /// block's cost projection and all per-run device and scratch bytes.
    pub(crate) fn new(
        manifest: crate::Manifest,
        name: &'static str,
        items: usize,
        bytes: usize,
    ) -> Self {
        Self {
            manifest,
            owner: Id::new(),
            name,
            items,
            bytes,
            exchange: None,
            fields: Vec::new(),
            reads: Vec::new(),
            contracts: Vec::new(),
            reductions: Vec::new(),
        }
    }

    /// Mark recurring host computation inside a resident implementation.
    /// Include host scratch and transfer buffers in the declared storage.
    /// Every operation in this block must allow mixed execution.
    #[must_use]
    pub fn with_host_exchange(mut self, exchange: crate::HostExchange) -> Self {
        self.exchange = Some(exchange);
        self
    }

    /// Register an immutable input. Its original binding remains authoritative.
    pub fn input<T: Element>(
        &mut self,
        field: &Field<T>,
        shape: impl AsRef<[usize]>,
    ) -> Result<DeviceField<T>> {
        self.add(field, shape.as_ref(), None)
    }

    /// Register a state field and its complete synchronous readback in logical
    /// order. Both the initial binding and every readback use the same T.
    pub fn state<T: Element>(
        &mut self,
        field: &Field<T>,
        shape: impl AsRef<[usize]>,
        read: impl Fn(&B) -> Result<Vec<T>> + Send + Sync + 'static,
    ) -> Result<DeviceField<T>> {
        let len = field.desc.layout().1;
        self.add(
            field,
            shape.as_ref(),
            Some(Arc::new(move |block| {
                let values = read(block)?;
                if values.len() != len {
                    return Err(Error::LengthMismatch);
                }
                Ok(Box::new(values))
            })),
        )
    }

    /// Check exact ordered extents, including rank, before accepting a handle.
    fn add<T: Element>(
        &mut self,
        field: &Field<T>,
        shape: &[usize],
        read: Option<Readback<B>>,
    ) -> Result<DeviceField<T>> {
        if !self.manifest.compatible(field.manifest()) {
            return Err(Error::IncompatibleProvider);
        }
        if field.shape() != shape {
            return Err(Error::ShapeMismatch);
        }
        if self.fields.iter().any(|d| d.id == field.desc.id) {
            return Err(Error::DuplicateBinding);
        }
        let index = self.fields.len();
        self.fields.push(field.desc.clone());
        self.reads.push(read);
        Ok(DeviceField {
            owner: self.owner.clone(),
            index,
            invariant: PhantomData,
        })
    }

    /// Offer a typed scalar measurement. Dependencies must match the retained
    /// measurement in identity and order. Different keys may return different types.
    pub fn reduction<T: Element>(
        &mut self,
        key: &ReductionKey<T>,
        fields: impl ReadSet,
        evaluate: impl Fn(&B) -> Result<T> + Send + Sync + 'static,
    ) -> Result<()> {
        if self.contracts.iter().any(|(id, _)| id == &key.id) {
            return Err(Error::DuplicateBinding);
        }
        let inputs = fields
            .dependencies()
            .0
            .iter()
            .map(|d| d.id.clone())
            .collect();
        self.contracts.push((key.id.clone(), inputs));
        self.reductions.push(Arc::new(move |block, target| {
            match target {
                ReductionTarget::Initial(values) => values.push(Arc::new(evaluate(block)?)),
                ReductionTarget::Live(slot) => {
                    let slot = slot
                        .downcast_mut::<Option<T>>()
                        .ok_or(Error::IncompatibleProvider)?;
                    *slot = Some(evaluate(block)?);
                }
            }
            Ok(())
        }));
        Ok(())
    }

    /// Bind exactly the declared logical reads and final writes. Repeated
    /// ordered writes still need only one authoritative device field.
    pub(crate) fn candidate<'a, P: Send + Sync + 'static>(
        self,
        updates: impl Iterator<Item = &'a Update>,
        prepare: impl Fn() -> Result<P> + Send + Sync + 'static,
        instantiate: impl Fn(&P, DeviceInputs<'_>) -> Result<B> + Send + Sync + 'static,
    ) -> Result<Candidate> {
        let mut roles = HashMap::new();
        for op in updates {
            for (i, field) in op.inputs.iter().enumerate() {
                *roles.entry(field.id.clone()).or_insert(false) |= i < op.outputs;
            }
        }
        if roles.is_empty()
            || self.items == 0
            || self.name.trim().is_empty()
            || roles.len() != self.fields.len()
            || self
                .fields
                .iter()
                .zip(&self.reads)
                .any(|(field, read)| roles.get(&field.id) != Some(&read.is_some()))
            || self
                .contracts
                .iter()
                .any(|(_, inputs)| inputs.iter().any(|id| !roles.contains_key(id)))
        {
            return Err(Error::IncompatibleProvider);
        }
        let instantiate = Arc::new(instantiate);
        let reductions: Arc<[Reduction<B>]> = self.reductions.into();
        let build = move |plan: &Prepared| -> Result<Arc<Factory>> {
            let slots = plan.resolve_reads(&self.fields)?;
            let mut outputs = vec![None; plan.fields.len()];
            for (&slot, read) in slots.iter().zip(&self.reads) {
                outputs[slot] = read.clone();
            }
            let outputs: Arc<[_]> = outputs.into();
            let code = prepare()?;
            let owner = self.owner.clone();
            let instantiate = instantiate.clone();
            let reductions = reductions.clone();
            Ok(Arc::new(move |buffers| {
                let block = instantiate(
                    &code,
                    DeviceInputs {
                        owner: &owner,
                        slots: &slots,
                        buffers,
                    },
                )?;
                Ok(Box::new(Bound {
                    block,
                    outputs: outputs.clone(),
                    reductions: reductions.clone(),
                }))
            }))
        };
        Ok(Candidate {
            name: self.name,
            len: self.items,
            exchange: self.exchange,
            bytes: self.bytes,
            contracts: self.contracts,
            prepare: Box::new(build),
        })
    }
}

/// Erasure is confined to one dispatch per batch and explicit readbacks.
pub(crate) trait Resident {
    fn advance(&mut self, n: u64) -> Result<()>;
    fn read(&self, slot: usize) -> Result<Option<Buffer>>;
    fn reduce(&self, index: usize, target: ReductionTarget<'_>) -> Result<()>;
}
struct Bound<B> {
    block: B,
    outputs: Arc<[Option<Readback<B>>]>,
    reductions: Arc<[Reduction<B>]>,
}
impl<B: DeviceBlock> Resident for Bound<B> {
    fn advance(&mut self, n: u64) -> Result<()> {
        self.block.advance(n)
    }
    fn read(&self, slot: usize) -> Result<Option<Buffer>> {
        self.outputs[slot]
            .as_ref()
            .map(|read| read(&self.block))
            .transpose()
    }
    fn reduce(&self, index: usize, target: ReductionTarget<'_>) -> Result<()> {
        self.reductions[index](&self.block, target)
    }
}

pub(crate) type Factory = dyn Fn(&[Buffer]) -> Result<Box<dyn Resident>> + Send + Sync;
type Prepare = dyn Fn(&Prepared) -> Result<Arc<Factory>> + Send + Sync;
pub(crate) struct Candidate {
    pub(crate) name: &'static str,
    pub(crate) len: usize,
    pub(crate) exchange: Option<crate::HostExchange>,
    pub(crate) bytes: usize,
    contracts: Vec<(Id, Vec<Id>)>,
    pub(crate) prepare: Box<Prepare>,
}
impl Candidate {
    /// Resolve live and initial measurements to immutable callback indices.
    pub(crate) fn reduction(&self, item: &Retention) -> Option<usize> {
        self.contracts.iter().position(|(key, ids)| {
            Some(key) == item.capability.as_ref()
                && ids.iter().eq(item.inputs.iter().map(|field| &field.id))
        })
    }
}

impl Transition {
    /// Offer a complete equivalent implementation of this transition. The
    /// prepare callback runs once if selected. Instantiation runs for each
    /// new or restored run. Only DeviceBlock::advance runs in the step loop.
    pub fn with_device_block<B: DeviceBlock, P: Send + Sync + 'static>(
        mut self,
        fields: DeviceBindings<B>,
        prepare: impl Fn() -> Result<P> + Send + Sync + 'static,
        instantiate: impl Fn(&P, DeviceInputs<'_>) -> Result<B> + Send + Sync + 'static,
    ) -> Result<Self> {
        if self.candidate.is_some() || self.stage.is_some() {
            return Err(Error::IncompatibleProvider);
        }
        self.candidate = Some(fields.candidate(self.updates.iter(), prepare, instantiate)?);
        Ok(self)
    }
}
