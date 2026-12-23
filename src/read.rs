use crate::{
    Element, Field,
    field::{Buffer, Descriptor},
};
use std::{any::Any, sync::Arc};

/// Declaration metadata shared by expressions and transition instructions.
pub struct Dependencies(pub(crate) Vec<Arc<Descriptor>>);

/// A typed read is resolved by slot, with one checked downcast per buffer.
pub(crate) fn slice<T: Element>(buffer: &Buffer) -> &[T] {
    let data: &dyn Any = buffer.as_ref();
    data.downcast_ref::<Vec<T>>()
        .expect("prepared slot matches field type")
}

/// A private view into the preceding versions of a step or the published fields of a run.
pub struct Frame<'a> {
    pub(crate) buffers: &'a [Buffer],
    pub(crate) slots: &'a [usize],
}

impl<'a> Frame<'a> {
    fn get<T: Element>(&self, index: usize) -> &'a [T] {
        slice(&self.buffers[self.slots[index]])
    }
}

mod private {
    pub trait Sealed {}
}

/// Read-only dependencies of a kernel or observation.
///
/// Supply a field reference or a tuple of two to four field references.
/// The kernel receives slices with the corresponding element types and order.
pub trait ReadSet: private::Sealed {
    /// Borrowed arguments available for the duration of one kernel call.
    type Slices<'a>;

    #[doc(hidden)]
    fn dependencies(self) -> Dependencies;

    #[doc(hidden)]
    fn decode(frame: Frame<'_>) -> Self::Slices<'_>;
}

impl private::Sealed for () {}
impl ReadSet for () {
    type Slices<'a> = ();
    fn dependencies(self) -> Dependencies {
        Dependencies(Vec::new())
    }
    fn decode(_: Frame<'_>) {}
}

impl<T: Element> private::Sealed for &Field<T> {}
impl<T: Element> ReadSet for &Field<T> {
    type Slices<'a> = &'a [T];
    fn dependencies(self) -> Dependencies {
        Dependencies(vec![self.desc.clone()])
    }
    fn decode(frame: Frame<'_>) -> Self::Slices<'_> {
        frame.get(0)
    }
}

/// Generate typed argument unpacking once for each supported tuple arity.
macro_rules! reads {
    ($($index:tt : $t:ident),+) => {
        impl<$($t:Element),+> private::Sealed for ($(&Field<$t>,)+) {}
        impl<$($t:Element),+> ReadSet for ($(&Field<$t>,)+) {
            type Slices<'a> = ($(&'a [$t],)+);
            fn dependencies(self) -> Dependencies {Dependencies(vec![$(self.$index.desc.clone()),+])}
            fn decode(frame: Frame<'_>) -> Self::Slices<'_> {($(frame.get::<$t>($index),)+)}
        }
    };
}
reads!(0:A, 1:B);
reads!(0:A, 1:B, 2:C);
reads!(0:A, 1:B, 2:C, 3:D);
