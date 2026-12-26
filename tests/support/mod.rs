//! Layout probes for the backend tests, including nonnumeric user records.
use staged_compute::{Element, Manifest, Precision, StorageDomain};
use std::marker::PhantomData;
pub(crate) struct Record<T>(PhantomData<T>);
impl<T: Element> StorageDomain for Record<T> {
    type Value = T;
    fn precision(&self) -> Option<Precision> {
        None
    }
}
pub(crate) fn record<T: Element>() -> Record<T> {
    Record(PhantomData)
}
pub(crate) fn manifest() -> Manifest {
    Precision::Double.prepare(|m| m)
}
