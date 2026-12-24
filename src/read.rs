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
    type Slices<'a>: Copy;
    /// Number of logical inputs, including repeated reads of one field.
    const WIDTH: usize;

    #[doc(hidden)]
    fn dependencies(self) -> Dependencies;

    #[doc(hidden)]
    fn decode(frame: Frame<'_>) -> Self::Slices<'_>;
}

impl private::Sealed for () {}
impl ReadSet for () {
    const WIDTH: usize = 0;
    type Slices<'a> = ();
    fn dependencies(self) -> Dependencies {
        Dependencies(Vec::new())
    }
    fn decode(_: Frame<'_>) {}
}

impl<T: Element> private::Sealed for &Field<T> {}
impl<T: Element> ReadSet for &Field<T> {
    const WIDTH: usize = 1;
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
            const WIDTH:usize=[$($index),+].len();
            type Slices<'a> = ($(&'a [$t],)+);
            fn dependencies(self) -> Dependencies {Dependencies(vec![$(self.$index.desc.clone()),+])}
            fn decode(frame: Frame<'_>) -> Self::Slices<'_> {($(frame.get::<$t>($index),)+)}
        }
    };
}

reads!(0:A, 1:B, 2:C);
reads!(0:A, 1:B, 2:C, 3:D);

/// An owned read dependency. Cloning a reader preserves identity and never
/// exposes the field as a mutable transition target.
pub struct Reader<T: Element>(Field<T>);
impl<T: Element> Reader<T> {
    /// A shared reference for typed provider registration. A reader cannot
    /// be turned back into a writable declaration.
    pub fn field(&self) -> &Field<T> {
        &self.0
    }
    /// Compare logical identity independently of element count or extents.
    pub fn same_field(&self, other: &Self) -> bool {
        self.0.desc.id == other.0.desc.id
    }
}
impl<T: Element> Clone for Reader<T> {
    fn clone(&self) -> Self {
        Self(self.0.read_handle())
    }
}
impl<T: Element> Field<T> {
    /// Capture read authority for a deferred description without borrowing the declaration.
    pub fn reader(&self) -> Reader<T> {
        Reader(self.read_handle())
    }
}
impl<T: Element> private::Sealed for Reader<T> {}
impl<T: Element> ReadSet for Reader<T> {
    type Slices<'a> = &'a [T];
    const WIDTH: usize = 1;
    fn dependencies(self) -> Dependencies {
        Dependencies(vec![self.0.desc])
    }
    fn decode(frame: Frame<'_>) -> Self::Slices<'_> {
        frame.get(0)
    }
}

// Two read sets compose recursively. Flatten their descriptors once at declaration,
// then split the prepared slots at a statically known boundary during dispatch.
impl<A: ReadSet, B: ReadSet> private::Sealed for (A, B) {}
impl<A: ReadSet, B: ReadSet> ReadSet for (A, B) {
    type Slices<'a> = (A::Slices<'a>, B::Slices<'a>);
    const WIDTH: usize = A::WIDTH + B::WIDTH;
    fn dependencies(self) -> Dependencies {
        let mut left = self.0.dependencies();
        left.0.extend(self.1.dependencies().0);
        left
    }
    fn decode(frame: Frame<'_>) -> Self::Slices<'_> {
        let (a, b) = frame.slots.split_at(A::WIDTH);
        (
            A::decode(Frame {
                buffers: frame.buffers,
                slots: a,
            }),
            B::decode(Frame {
                buffers: frame.buffers,
                slots: b,
            }),
        )
    }
}
