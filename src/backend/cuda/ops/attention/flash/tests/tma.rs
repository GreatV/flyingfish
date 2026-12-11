#[cfg(feature = "cuda")]
use super::*;

#[cfg(feature = "cuda")]
#[test]
fn sm90_tma_tensor_map_layout_and_alignment() -> Result<()> {
    use crate::backend::cuda::tma::TensorMapArg;
    assert_eq!(std::mem::size_of::<TensorMapArg>(), 128);
    assert!(std::mem::align_of::<TensorMapArg>() >= 64);
    assert_eq!(
        Bf16.geometry_3d(0x1000, [128, 30, 4437], [128, 3840], [64, 1, 64])?,
        ([128, 30, 4437], [256, 7680], [64, 1, 64])
    );
    assert_eq!(
        Bf16.geometry_3d(0x2000, [64, 1797, 32], [64, 1797 * 64], [64, 128, 1])?,
        ([64, 1797, 32], [128, 1797 * 128], [64, 128, 1])
    );
    assert_eq!(
        Bf16.geometry_3d(0x4000, [256, 24, 1536], [256, 24 * 256 + 128], [64, 1, 64])?,
        ([256, 24, 1536], [512, 12_544], [64, 1, 64])
    );
    assert_eq!(
        Bf16.geometry_3d(0x8000, [512, 4096, 2], [512, 4096 * 512], [64, 64, 1])?,
        ([512, 4096, 2], [1024, 4_194_304], [64, 64, 1])
    );
    assert!(
        Bf16.geometry_3d(0, [128, 30, 64], [128, 3840], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x1008, [128, 30, 64], [128, 3840], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x1000, [128, 30, 64], [128, 3844], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x1000, [128, 30, 64], [128, 3840], [32, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [256, 0, 64], [256, 6144], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [256, 4096, 4], [256, 4096 * 256], [64, 512, 1])
            .is_err()
    );
    assert_eq!(
        U8.geometry_3d(0x1000, [128, 56, 128], [128, 128 * 56], [128, 1, 64])?,
        ([128, 56, 128], [128, 7168], [128, 1, 64])
    );
    assert_eq!(
        U8.geometry_3d(0x2000, [128, 128, 56], [128, 128 * 128], [128, 64, 1])?,
        ([128, 128, 56], [128, 16384], [128, 64, 1])
    );
    assert!(
        U8.geometry_3d(0x1000, [128, 56, 128], [128, 7168], [64, 1, 64])
            .is_err()
    );
    assert!(
        U8.geometry_3d(0x1000, [128, 56, 128], [128, 7169], [128, 1, 64])
            .is_err()
    );
    if super::super::super::super::super::engine::cubin::arches().contains(&90) {
        let bytes = super::super::super::super::super::engine::cubin::bytes("attention_sm90", 90)
            .context("attention_sm90 sm_90 cubin missing")?;
        assert_eq!(&bytes[..4], b"\x7fELF");
    }
    if super::super::super::super::super::engine::cubin::arches().contains(&89) {
        assert!(
            super::super::super::super::super::engine::cubin::bytes("attention_sm90", 89).is_none()
        );
    }
    Ok(())
}
