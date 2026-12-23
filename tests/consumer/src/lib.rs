//! Independent checks using only the staged-compute public interface.

#[cfg(test)]
mod tests {
    use staged_compute::{Error, Field, Inputs, Result};

    #[test]
    fn exact_shape_and_binding_identity() -> Result<()> {
        let matrix = Field::<i32>::new([2, 3])?;
        let mut inputs = Inputs::new();
        assert_eq!(
            inputs.bind_shaped(&matrix, [3, 2], [0; 6]),
            Err(Error::ShapeMismatch)
        );
        assert_eq!(
            inputs.bind_shaped(&matrix, [2, 3], [0; 5]),
            Err(Error::LengthMismatch)
        );
        inputs.bind_shaped(&matrix, [2, 3], [0; 6])?;
        assert_eq!(
            inputs.bind_shaped(&matrix, [2, 3], [9; 6]),
            Err(Error::DuplicateBinding)
        );
        assert!(matches!(
            Field::<u64>::new([usize::MAX, 2]),
            Err(Error::SizeOverflow)
        ));
        Ok(())
    }
}
