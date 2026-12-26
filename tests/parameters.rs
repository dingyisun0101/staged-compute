//! Check the configuration boundary at both real widths.
use staged_compute::{ExecutionContext, Executor, Precision, parameters, specialize};
parameters! {
    #[derive(Debug)]
    /// Mixed model inputs.
    pub struct Settings {
        /// Signed input.
        pub scale: Real,
        step: Real,
        count: usize,
        label: String,
        enabled: bool,
    }
}

#[test]
fn one_resolution_preserves_labels_and_checks_every_real() {
    for precision in [Precision::Single, Precision::Double] {
        let ctx = ExecutionContext::declare().with_precision(precision);
        let mut input = Settings {
            scale: -0.,
            step: 0.1,
            count: usize::MAX,
            label: "Euler".into(),
            enabled: true,
        };
        specialize!(ctx.manifest(), |fields, Real| {
            let p = input.resolve(fields).unwrap();
            assert!(p.scale.is_sign_negative());
            assert_eq!(p.step, 0.1 as Real);
            assert_eq!(
                (p.count, p.label.as_str(), p.enabled),
                (usize::MAX, "Euler", true)
            );
            for bad in [f64::NAN, f64::INFINITY] {
                input.step = bad;
                assert_eq!(input.resolve(fields).unwrap_err().name, "step");
            }
            for wide in [f64::MAX, f64::MIN_POSITIVE] {
                input.step = wide;
                assert_eq!(
                    input.resolve(fields).is_err(),
                    precision == Precision::Single
                );
            }
        });
    }
}

#[test]
fn records_keep_the_same_order_for_coordinates_and_planes() {
    type Real = f32;
    staged_compute::record! { struct Phase { position: Real, speed: Real } }
    let start = Phase::from_components([vec![1, 2], vec![3, 4]]);
    assert_eq!(Phase::<usize>::COMPONENTS, 2);
    assert_eq!(start.speed, [3, 4]);
    assert_eq!(start.into_components(), [vec![1, 2], vec![3, 4]]);
}
