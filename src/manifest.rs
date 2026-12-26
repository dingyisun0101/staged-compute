//! Resolve a complete numerical declaration before materializing typed operations.
//! A manifest is issued only at the preparation boundary. The same immutable
//! capability follows every field, derived expression and kernel.
use crate::{
    DeviceBindings, DeviceBlock, Element, Error, Field, Measurement, Program, ReadSet, Result,
    Targets, Transition,
};
use std::{any::TypeId, marker::PhantomData};

/// The representation selected for a real group by the experiment.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Precision {
    /// IEEE binary32.
    Single,
    /// IEEE binary64. The default never narrows to fit a resource grant.
    #[default]
    Double,
}

impl Precision {
    /// Apply the experiment choice to the entire model. No field or kernel
    /// constructors are available on the unresolved choice.
    pub fn prepare<T>(self, model: impl FnOnce(Manifest) -> T) -> T {
        model(Manifest(self, self as u16))
    }
    /// Resolve an ordered combination of groups as a unit. Different widths can
    /// coexist only when every field belongs to this same declared combination.
    pub fn prepare_groups<const N: usize, T>(
        widths: [Self; N],
        model: impl FnOnce([Manifest; N]) -> T,
    ) -> Result<T> {
        if !(1..=12).contains(&N) {
            return Err(Error::ShapeMismatch);
        }
        let signature = if widths.iter().all(|&v| v == widths[0]) {
            widths[0] as u16
        } else {
            widths
                .iter()
                .fold(1u16, |key, &width| (key << 1) | (width as u16))
        };
        Ok(model(widths.map(|w| Manifest(w, signature))))
    }
    /// Canonical spelling used in scientific inputs and provenance.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Single => "f32",
            Self::Double => "f64",
        }
    }
}

/// Declaration capability issued by [Precision::prepare]. It carries no values,
/// allocations or device grant. Copying it preserves the selected representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Manifest(Precision, u16);

/// A domain owned by a library, for composite and exact storage. Primitive
/// types do not implement this trait. Report the real component width of
/// composite values. Exact indices and labels have no floating component.
pub trait StorageDomain {
    /// Concrete layout of this specialization, resolved by its owner.
    type Value: Element;
    /// Representation required by the storage, or None for exact data.
    fn precision(&self) -> Option<Precision>;
}

/// An exact logical counter independent of real precision.
pub struct Counter;
impl StorageDomain for Counter {
    type Value = u64;
    fn precision(&self) -> Option<Precision> {
        None
    }
}
/// A Boolean mask independent of real precision.
pub struct Flag;
impl StorageDomain for Flag {
    type Value = bool;
    fn precision(&self) -> Option<Precision> {
        None
    }
}

/// The two precompiled implementations of a resolved real model.
pub enum Specialization {
    /// All real slots have single precision.
    Single(Binding<f32>),
    /// All real slots have double precision.
    Double(Binding<f64>),
}
/// A typed witness, created only by [Manifest::specialize]. A model never
/// supplies a native type parameter to a field constructor.
#[derive(Clone, Copy, Debug)]
pub struct Binding<R>(Manifest, PhantomData<fn(R) -> R>);
impl<R> std::ops::Deref for Binding<R> {
    type Target = Manifest;
    fn deref(&self) -> &Manifest {
        &self.0
    }
}
impl<R: Element> Binding<R> {
    /// Allocate a real field identity with the selected element layout.
    pub fn real(&self, shape: impl Into<Box<[usize]>>) -> Result<Field<R>> {
        Field::new(self.0, shape)
    }
    /// Access the resolved group for domain-specific operations.
    pub fn manifest(&self) -> Manifest {
        self.0
    }
}
impl Manifest {
    /// Check whether two groups were authorized by the same ordered resolution.
    pub fn compatible(self, other: Self) -> bool {
        self.1 == other.1
    }

    /// The experiment's immutable choice.
    pub fn precision(self) -> Precision {
        self.0
    }
    /// Dispatch once before creating typed inputs or running the algorithm.
    pub fn specialize(self) -> Specialization {
        match self.0 {
            Precision::Single => Specialization::Single(Binding(self, PhantomData)),
            Precision::Double => Specialization::Double(Binding(self, PhantomData)),
        }
    }
    /// Materialize storage for a mathematical domain. Mismatches are rejected
    /// before an identity or buffer exists, even for a mislabelled primitive.
    pub fn field<D: StorageDomain>(
        self,
        domain: D,
        shape: impl Into<Box<[usize]>>,
    ) -> Result<Field<D::Value>> {
        let id = TypeId::of::<D::Value>();
        if domain.precision().is_some_and(|p| p != self.0)
            || (id == TypeId::of::<f32>() && self.0 != Precision::Single)
            || (id == TypeId::of::<f64>() && self.0 != Precision::Double)
        {
            return Err(Error::Kernel(
                "storage conflicts with the precision manifest",
            ));
        }
        Field::new(self, shape)
    }
    /// Start a program bound to this resolution.
    pub fn program(self) -> Program {
        Program::new(self)
    }
    /// Later operations can read earlier outputs.
    pub fn ordered<T: Targets>(
        self,
        targets: T,
        build: impl FnOnce(T::Handles<'_>) -> Result<()>,
    ) -> Result<Transition> {
        self.check(Transition::ordered(targets, build)?)
    }
    /// All operations read the starting versions.
    pub fn simultaneous<T: Targets>(
        self,
        targets: T,
        build: impl FnOnce(T::Handles<'_>) -> Result<()>,
    ) -> Result<Transition> {
        self.check(Transition::simultaneous(targets, build)?)
    }
    fn check(self, group: Transition) -> Result<Transition> {
        if group
            .updates
            .iter()
            .flat_map(|op| &op.inputs)
            .any(|d| !d.manifest.compatible(self))
        {
            return Err(Error::Kernel("kernel mixes precision manifests"));
        }
        Ok(group)
    }
    /// Create a device provider for a resolved program.
    pub fn device<B: DeviceBlock>(
        self,
        name: &'static str,
        items: usize,
        bytes: usize,
    ) -> DeviceBindings<B> {
        DeviceBindings::new(self, name, items, bytes)
    }
    /// Register a derived scalar over already manifested fields.
    pub fn measure<R: Copy + Send + Sync + 'static, S: ReadSet>(
        self,
        name: &'static str,
        reads: S,
        measure: impl for<'a> Fn(S::Slices<'a>) -> Result<R> + Send + Sync + 'static,
    ) -> Measurement<R> {
        Measurement::new(self, name, reads, measure)
    }
    /// Register a fixed-length derived array.
    pub fn array<T: Element, S: ReadSet>(
        self,
        name: &'static str,
        reads: S,
        len: usize,
        fill: impl for<'a> Fn(S::Slices<'a>, &mut [T]) -> Result<()> + Send + Sync + 'static,
    ) -> Result<Measurement<Vec<T>>> {
        Measurement::array(self, name, reads, len, fill)
    }
}

/// Specialize one body for a whole simulation. Rust type checks both variants.
/// Put the invocation outside the time loop. For async models the body may
/// await a bounded solve and return the same observation type in both branches.
///
/// ```
/// use staged_compute::{Precision, specialize};
/// let bytes = Precision::Single.prepare(|manifest| {
///     specialize!(manifest, |fields, Real| {
///         let x = fields.real([3]).unwrap();
///         x.shape()[0] * size_of::<Real>()
///     })
/// });
/// assert_eq!(bytes, 12);
/// ```
#[macro_export]
macro_rules! specialize {
    ($manifest:expr, $module:ident, |$fields:ident, $api:ident| $body:block) => {{
        match $manifest.specialize() {
            $crate::Specialization::Single($fields) => {
                use $module::single as $api;
                $body
            }
            $crate::Specialization::Double($fields) => {
                use $module::double as $api;
                $body
            }
        }
    }};
    ($manifest:expr, |$fields:ident, $real:ident| $body:block) => {{
        match $manifest.specialize() {
            $crate::Specialization::Single($fields) => {
                type $real = f32;
                $body
            }
            $crate::Specialization::Double($fields) => {
                type $real = f64;
                $body
            }
        }
    }};
}

/// A signed discrete label or spin, unaffected by real width.
///
/// Direct construction is unavailable, including with a matching manifest.
/// ```compile_fail
/// use staged_compute::{Field,Precision};
/// Precision::Double.prepare(|m| Field::<f64>::new(m, [1]));
/// ```
/// ```compile_fail
/// use staged_compute::{Measurement,Counter,Precision};
/// let m = Precision::Double.prepare(|m|m);
/// let x = m.field(Counter, []).unwrap();
/// let _ = Measurement::new(m, "sample", &x, |v| Ok(v[0]));
/// ```
/// ```compile_fail
/// let _ = staged_compute::Field::<f64>::new([2]);
/// ```
/// ```compile_fail
/// let _ = staged_compute::Program::declare();
/// ```
/// ```compile_fail
/// use staged_compute::{Transition,Precision,Counter};
/// let mut v=Precision::Double.prepare(|m|m.field(Counter,[])).unwrap();
/// let _=Transition::ordered(&mut v, |_| Ok(()));
/// ```
pub struct Label;
impl StorageDomain for Label {
    type Value = i32;
    fn precision(&self) -> Option<Precision> {
        None
    }
}

/// Compile a private family of model functions with one selected real layout.
/// Use [specialize!] to enter the family once at the simulation boundary.
/// Functions can also live in a separate file via `include!`.
///
/// ```
/// use staged_compute::{Precision, real_module, specialize};
/// real_module! { mod system {
///     pub(crate) fn run(fields: Fields, dt: Real) -> usize {
///         let state = fields.real([2]).unwrap();
///         state.shape()[0] * size_of_val(&dt)
///     }
/// }}
/// let bytes = Precision::Double.prepare(|m| {
///     specialize!(m, system, |fields, model| { model::run(fields, 0.01) })
/// });
/// assert_eq!(bytes, 16);
/// ```
#[macro_export]
macro_rules! real_module {
    (mod $name:ident { $($item:item)* }) => {
        mod $name {
            pub(crate) mod single {
                #[allow(dead_code)]
                pub(crate) type Real = f32;
                #[allow(dead_code)]
                pub(crate) type Fields = $crate::Binding<Real>;
                $($item)*
            }
            pub(crate) mod double {
                #[allow(dead_code)]
                pub(crate) type Real = f64;
                #[allow(dead_code)]
                pub(crate) type Fields = $crate::Binding<Real>;
                $($item)*
            }
        }
    };
}
