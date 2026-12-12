use super::super::*;

#[cfg(test)]
use backend_ops::direct_plan_bound;

#[cfg(test)]
#[test]
fn direct_plan_bound_leaves_the_rows_of_a_formats_own_kernels_unplanned() -> Result<()> {
    let bf16 = LinearWeightRef::Bf16(unsafe { Tensor::new(4096, [8, 16], [16, 1], 256)? });
    let fp8 = LinearWeightRef::Fp8 {
        codes: unsafe { Tensor::new(8192, [8, 16], [16, 1], 128)? },
        scale: Fp8ScaleRef::F32(unsafe { Tensor::new(16_384, [8, 1], [1, 1], 32)? }),
        layout: crate::numerics::fp8::Fp8ScaleLayout::Block(
            crate::numerics::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::F32)?,
        ),
    };
    assert_eq!(direct_plan_bound(bf16, 0, 5, 384), 0);
    assert_eq!(direct_plan_bound(bf16, 16, 5, 384), 16);
    assert_eq!(
        direct_plan_bound(fp8, 0, 5, 384),
        5,
        "the FP8 rows below the direct bound"
    );
    assert_eq!(direct_plan_bound(fp8, 16, 16, 384), 16);
    Ok(())
}

#[cfg(test)]
#[test]
fn lower_wave_keeps_index_zero_on_a_tie() -> Result<()> {
    let partial = 189.0 / 128.0;
    assert_eq!(wave_multiplier(partial)?, 256.0 / 189.0);
    assert_eq!(wave_multiplier(1.0)?, 1.0);
    assert!(wave_multiplier(1.0)? < wave_multiplier(partial)?);
    assert_eq!(lower_wave_index(&[partial, 1.0])?, 1);
    assert_eq!(lower_wave_index(&[1.0, partial])?, 0);
    assert_eq!(lower_wave_index(&[partial, partial])?, 0);
    assert!(wave_multiplier(0.0).is_err());
    assert!(wave_multiplier(f64::NAN).is_err());
    Ok(())
}

#[cfg(all(test, feature = "rocm"))]
#[test]
fn hip_projection_closure_excludes_native_and_invariant_calls() -> Result<()> {
    use crate::backend::setup::LinearShape;
    let weights = [
        (
            LinearWeightRef::Bf16(unsafe {
                Tensor::new(0x1000, [512, 2048], [2048, 1], 512 * 2048 * 2)?
            }),
            0,
        ),
        (
            LinearWeightRef::Bf16(unsafe {
                Tensor::new(0x1000, [32, 2048], [2048, 1], 32 * 2048 * 2)?
            }),
            8,
        ),
        (
            LinearWeightRef::Fp8 {
                codes: unsafe { Tensor::new(0x1000, [512, 2048], [2048, 1], 512 * 2048)? },
                scale: Fp8ScaleRef::Bf16(unsafe {
                    Tensor::new(0x2000, [512, 1], [1, 1], 512 * 2)?
                }),
                layout: Fp8ScaleLayout::PerChannel,
            },
            0,
        ),
    ];
    let plan = LayerLinearPlan {
        projections: weights
            .into_iter()
            .enumerate()
            .map(|(i, (resident, invariant_rows))| {
                (
                    i.to_string(),
                    BoundProjection {
                        resident,
                        invariant_rows,
                        family_rows: 0,
                        native: Default::default(),
                        calls: Default::default(),
                    },
                )
            })
            .collect(),
    };
    for rows in [1, 3, 8, 9, 17, 32] {
        let mut expected = vec![LinearShape {
            rows: rows as usize,
            output: 512,
            input: 2048,
        }];
        if rows > 8 {
            expected.push(LinearShape {
                rows: rows as usize,
                output: 32,
                input: 2048,
            });
        }
        assert_eq!(plan.library_shapes(rows).collect::<Vec<_>>(), expected);
    }
    Ok(())
}
