//! Safe, fixed-width little-endian values. Never copy Rust object memory.
use crate::{Element, Error, Result, field::Buffer, observe::Snapshot};
use std::{
    any::{Any, TypeId},
    sync::Arc,
};

/// The destination determines whether ownership is mutable or shared.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Destination {
    Field(usize),
    Initial(usize),
}

/// Decoded payloads keep fields separate from immutable observations.
pub(super) enum Value {
    Field(Buffer),
    Initial(Snapshot),
}

/// Only built-in types with a stable representation implement this trait.
trait Scalar: Element {
    const TAG: &'static str;
    fn write(self, out: &mut Vec<u8>);
    fn read(data: &[u8]) -> Result<Self>;
}

impl Scalar for bool {
    const TAG: &'static str = "bool";
    fn write(self, out: &mut Vec<u8>) {
        out.push(u8::from(self));
    }
    fn read(data: &[u8]) -> Result<Self> {
        match data {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => Err(Error::InvalidCheckpoint),
        }
    }
}

/// Dispatch once at schema registration. A field holds a Vec<T> in memory
/// even for a rank-zero declaration. A measurement can be T or Vec<T>.
macro_rules! fixed_width {
    ($($ty:ty),+) => {
        $(
            impl Scalar for $ty {
                const TAG: &'static str = stringify!($ty);
                fn write(self, out: &mut Vec<u8>) {
                    out.extend_from_slice(&self.to_le_bytes());
                }
                fn read(data: &[u8]) -> Result<Self> {
                    Ok(Self::from_le_bytes(data.try_into().map_err(|_|Error::InvalidCheckpoint)?))
                }
            }
        )+
        pub(super) fn select<R: 'static>(destination:Destination) -> Result<Codec> {
            let id = TypeId::of::<R>();
            let initial = matches!(destination,Destination::Initial(_));
            if let Some(codec) = Codec::select::<bool>(id,initial) {return Ok(codec);}
            $(if let Some(codec) = Codec::select::<$ty>(id,initial) {return Ok(codec);})+
            Err(Error::CheckpointSchema("unsupported portable value type"))
        }
    };
}
fixed_width!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, f32, f64);

/// Codecs are selected from the destination declaration, never from input bytes.
pub(super) struct Codec {
    pub(super) tag: &'static str,
    pub(super) width: usize,
    pub(super) vector: bool,
    pub(super) encode: fn(&dyn Any, &mut Vec<u8>) -> Result<()>,
    pub(super) decode: fn(&[u8], Destination) -> Result<Value>,
}

impl Codec {
    fn select<T: Scalar>(id: TypeId, initial: bool) -> Option<Self> {
        let scalar = id == TypeId::of::<T>();
        if !(scalar || initial && id == TypeId::of::<Vec<T>>()) {
            return None;
        }
        let vector = !initial || !scalar;
        Some(Self {
            tag: T::TAG,
            width: size_of::<T>(),
            vector,
            encode: if vector {
                write_vector::<T>
            } else {
                write_scalar::<T>
            },
            decode: if vector {
                read_vector::<T>
            } else {
                read_scalar::<T>
            },
        })
    }
}

fn write_scalar<T: Scalar>(value: &dyn Any, out: &mut Vec<u8>) -> Result<()> {
    value
        .downcast_ref::<T>()
        .ok_or(Error::IncompatibleCheckpoint)?
        .write(out);
    Ok(())
}

fn write_vector<T: Scalar>(value: &dyn Any, out: &mut Vec<u8>) -> Result<()> {
    for item in value
        .downcast_ref::<Vec<T>>()
        .ok_or(Error::IncompatibleCheckpoint)?
    {
        item.write(out);
    }
    Ok(())
}

fn read_scalar<T: Scalar>(bytes: &[u8], _: Destination) -> Result<Value> {
    Ok(Value::Initial(Arc::new(T::read(bytes)?)))
}

fn read_vector<T: Scalar>(bytes: &[u8], destination: Destination) -> Result<Value> {
    let mut items = Vec::new();
    let chunks = bytes.chunks_exact(size_of::<T>());
    if !chunks.remainder().is_empty() {
        return Err(Error::InvalidCheckpoint);
    }
    items
        .try_reserve_exact(chunks.len())
        .map_err(|_| Error::AllocationFailed)?;
    for part in chunks {
        items.push(T::read(part)?);
    }
    Ok(match destination {
        Destination::Field(_) => Value::Field(Box::new(items)),
        Destination::Initial(_) => Value::Initial(Arc::new(items)),
    })
}
