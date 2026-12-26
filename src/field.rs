use crate::{Error, Result};
use std::{
    alloc::Layout,
    any::{Any, TypeId},
    collections::HashMap,
    hash::{Hash, Hasher},
    marker::PhantomData,
    sync::Arc,
};

/// A host element whose bits can be copied independently. Consumers supply all arithmetic.
pub trait Element: Copy + Default + Send + Sync + 'static {}
impl<T: Copy + Default + Send + Sync + 'static> Element for T {}

/// Opaque identity kept alive by every binding, declaration and preparation that uses it.
#[derive(Clone, Debug)]
pub(crate) struct Id(Arc<()>);

impl Id {
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }
}
impl PartialEq for Id {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Id {}
impl Hash for Id {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::ptr::hash(Arc::as_ptr(&self.0), state);
    }
}

/// The only stored field representation is Vec<T>. Erasure happens at buffer granularity.
pub(crate) trait Storage: Any + Send + Sync {
    /// Capture a copy for a borrowed binding or a caller-owned checkpoint.
    fn duplicate(&self) -> Buffer;
    /// Restore a field from the same plan directly into its existing allocation.
    fn restore_from(&mut self, source: &dyn Storage);
}

pub(crate) type Buffer = Box<dyn Storage>;

impl<T: Element> Storage for Vec<T> {
    fn duplicate(&self) -> Buffer {
        Box::new(self.clone())
    }
    fn restore_from(&mut self, source: &dyn Storage) {
        let source: &dyn Any = source;
        let data = source
            .downcast_ref::<Vec<T>>()
            .expect("checkpoint shares plan and slot type");
        self.copy_from_slice(data);
    }
}

/// Id, layout and allocation are fixed before binding any numerical state.
pub(crate) struct Descriptor {
    pub(crate) manifest: crate::Manifest,
    pub(crate) id: Id,
    shape: Box<[usize]>,
    len: usize,
    element: TypeId,
    pub(crate) bytes: usize,
    allocate: fn(usize) -> Result<Buffer>,
}

impl Descriptor {
    /// Only flat buffers with exactly the same Rust element type and count can share storage.
    pub(super) fn layout(&self) -> (TypeId, usize) {
        (self.element, self.len)
    }

    /// Reused slots start empty. Their storage arrives after the previous last read.
    pub(crate) fn workspace(&self, reused: bool) -> Result<Buffer> {
        (self.allocate)(if reused { 0 } else { self.len })
    }
}

/// A typed declaration. Two fields of identical size still have distinct identities.
pub struct Field<T: Element> {
    pub(crate) desc: Arc<Descriptor>,
    invariant: PhantomData<fn(T) -> T>,
}

impl<T: Element> Field<T> {
    /// Resolution inherited by all operations derived from this field.
    pub fn manifest(&self) -> crate::Manifest {
        self.desc.manifest
    }

    /// Internal read handle for the lifetime of a transition declaration.
    pub(crate) fn read_handle(&self) -> Self {
        Self {
            desc: self.desc.clone(),
            invariant: PhantomData,
        }
    }
    /// Declare exact ordered extents. An empty shape represents a single scalar.
    pub(crate) fn new(manifest: crate::Manifest, shape: impl Into<Box<[usize]>>) -> Result<Self> {
        let shape = shape.into();
        let len = shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .ok_or(Error::SizeOverflow)?;
        let bytes = Layout::array::<T>(len)
            .map_err(|_| Error::SizeOverflow)?
            .size();
        let desc = Descriptor {
            manifest,
            id: Id::new(),
            shape,
            len,
            element: TypeId::of::<T>(),
            bytes,
            allocate: |len| {
                let mut data = Vec::new();
                data.try_reserve_exact(len)
                    .map_err(|_| Error::AllocationFailed)?;
                data.resize(len, T::default());
                Ok(Box::new(data))
            },
        };
        Ok(Self {
            desc: Arc::new(desc),
            invariant: PhantomData,
        })
    }

    /// Ordered extents used by every plan that references this field.
    pub fn shape(&self) -> &[usize] {
        &self.desc.shape
    }
}

mod private {
    pub trait Sealed {}
    impl<T> Sealed for Vec<T> {}
    impl<T, const N: usize> Sealed for [T; N] {}
    impl<T> Sealed for &[T] {}
    impl<T, const N: usize> Sealed for &[T; N] {}
}

/// Host storage with an exact element type. A generic conversion into a vector would
/// also admit unrelated representations such as text for a byte field.
pub trait Source<T: Element>: private::Sealed {
    /// Transfer owned storage or copy elements from borrowed storage.
    fn into_values(self) -> Vec<T>;
}

impl<T: Element> Source<T> for Vec<T> {
    fn into_values(self) -> Vec<T> {
        self
    }
}

impl<T: Element, const N: usize> Source<T> for [T; N] {
    fn into_values(self) -> Vec<T> {
        Vec::from(self)
    }
}

impl<T: Element> Source<T> for &[T] {
    fn into_values(self) -> Vec<T> {
        self.to_vec()
    }
}

impl<T: Element, const N: usize> Source<T> for &[T; N] {
    fn into_values(self) -> Vec<T> {
        self.to_vec()
    }
}

/// Data keyed by original declaration, independent of any plan's slot order.
#[derive(Default)]
pub struct Inputs {
    pub(crate) values: HashMap<Id, Buffer>,
}

impl Inputs {
    /// Start an empty collection, including before a program exists.
    pub fn new() -> Self {
        Self::default()
    }

    /// Bind a vector, array or slice to a rank-one field of exactly the same element type.
    ///
    /// ```compile_fail
    /// use staged_compute::{Field, Inputs};
    /// let x = staged_compute::Precision::Double.prepare(|m| m.field(staged_compute::Counter, [2])).unwrap();
    /// Inputs::new().bind(&x, [1_f32, 2_f32]).unwrap();
    /// ```
    ///
    /// ```compile_fail
    /// use staged_compute::{Field, Inputs};
    /// let bytes = staged_compute::Precision::Double.prepare(|m| m.field(staged_compute::Label, [2])).unwrap();
    /// Inputs::new().bind(&bytes, String::from("hi")).unwrap();
    /// ```
    pub fn bind<T: Element>(&mut self, field: &Field<T>, source: impl Source<T>) -> Result<()> {
        let data = source.into_values();
        self.bind_shaped(field, [data.len()], data)
    }

    /// Bind a flat buffer with explicit ordered extents. Invalid bindings preserve prior values.
    pub fn bind_shaped<T: Element>(
        &mut self,
        field: &Field<T>,
        shape: impl AsRef<[usize]>,
        source: impl Source<T>,
    ) -> Result<()> {
        if shape.as_ref() != field.shape() {
            return Err(Error::ShapeMismatch);
        }
        let data = source.into_values();
        if data.len() != field.desc.len {
            return Err(Error::LengthMismatch);
        }
        let entry = self.values.entry(field.desc.id.clone());
        match entry {
            std::collections::hash_map::Entry::Occupied(_) => Err(Error::DuplicateBinding),
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(Box::new(data));
                Ok(())
            }
        }
    }
}
