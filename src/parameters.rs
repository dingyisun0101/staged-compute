use crate::Binding;
use std::fmt;

/// A real component selected for a model by its manifest.
pub trait ParameterReal: crate::Element {
    /// Check that rounding preserves finiteness and nonzero magnitude.
    fn checked(value: f64) -> Option<Self>;
}
impl ParameterReal for f32 {
    fn checked(value: f64) -> Option<Self> {
        let rounded = value as f32;
        (rounded.is_finite() && (value == 0. || rounded != 0.)).then_some(rounded)
    }
}
impl ParameterReal for f64 {
    fn checked(value: f64) -> Option<Self> {
        value.is_finite().then_some(value)
    }
}

/// An input was nonfinite, overflowed, or underflowed to zero.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterError {
    /// Name of the input in the declaration.
    pub name: &'static str,
    /// Original value before rounding.
    pub value: f64,
}

impl fmt::Display for ParameterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} = {} is outside the selected precision",
            self.name, self.value
        )
    }
}
impl std::error::Error for ParameterError {}

/// Round a decimal input once at the boundary of a resolved group.
/// Nonzero subnormal results are allowed.
pub fn parameter<R: ParameterReal>(
    _: Binding<R>,
    name: &'static str,
    value: f64,
) -> Result<R, ParameterError> {
    R::checked(value).ok_or(ParameterError { name, value })
}

/// Declare model inputs with one deferred real representation. Use `Real` for
/// continuous inputs and a simple type name for each exact or categorical input.
/// A default record holds interchange values. Validate its physical constraints
/// before calling `resolve(fields)` inside the selected simulation.
///
/// ```
/// use staged_compute::{parameters, ExecutionContext, Executor, specialize};
/// parameters! {
///     #[derive(Clone)]
///     struct Settings { step: Real, steps: usize, method: String }
/// }
/// let input = Settings { step: 0.01, steps: 500, method: "drift".into() };
/// let ctx = ExecutionContext::declare();
/// specialize!(ctx.manifest(), |fields, Real| {
///     let p = input.resolve(fields)?;
///     assert_eq!(p.step, 0.01 as Real);
///     assert_eq!(p.steps, 500);
///     assert_eq!(p.method, "drift");
/// });
/// # Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
/// ```
///
/// ```compile_fail
/// staged_compute::parameters! { struct Fixed { dt: Real, scale: f32 } }
/// ```
#[macro_export]
macro_rules! parameters {
    ($(#[$attr:meta])* $vis:vis struct $name:ident {
        $($(#[$field:meta])* $access:vis $key:ident: $ty:ident),+ $(,)?
    }) => {
        $(#[$attr])*
        $vis struct $name<Real = f64> {
            $($(#[$field])* $access $key: $ty,)+
        }
        impl $name {
            /// Resolve all real inputs together, preserving the other fields.
            $vis fn resolve<R: $crate::ParameterReal>(
                &self, fields: $crate::Binding<R>,
            ) -> ::std::result::Result<$name<R>, $crate::ParameterError> {
                Ok($name {
                    $($key: $crate::parameters!(@value fields, self, $key, $ty),)+
                })
            }
        }
    };
    (@value $fields:ident, $this:ident, $key:ident, Real) => {
        $crate::parameter($fields, stringify!($key), $this.$key)?
    };
    (@value $fields:ident, $this:ident, $key:ident, f32) => { compile_error!("use Real for continuous inputs") };
    (@value $fields:ident, $this:ident, $key:ident, f64) => { compile_error!("use Real for continuous inputs") };
    (@value $fields:ident, $this:ident, $key:ident, $ty:ident) => {
        ::std::clone::Clone::clone(&$this.$key)
    };
}
