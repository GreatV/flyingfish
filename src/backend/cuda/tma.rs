use anyhow::{Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys::{CUtensorMapDataType, CUtensorMapSwizzle};

#[cfg(feature = "cuda")]
#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub(crate) struct TensorMapArg(cudarc::driver::sys::CUtensorMap);

#[cfg(feature = "cuda")]
unsafe impl crate::backend::gpu::DeviceRepr for TensorMapArg {}

pub(crate) fn u8_matrix_geometry(
    base: u64,
    cols: usize,
    rows: usize,
    box_rows: u32,
) -> Result<([u64; 2], [u64; 1], [u32; 2])> {
    ensure!(
        base != 0 && base.is_multiple_of(16),
        "unaligned TMA base {base:#x}"
    );
    ensure!(
        cols > 0 && cols <= u32::MAX as usize && cols.is_multiple_of(16),
        "invalid TMA matrix columns {cols}"
    );
    ensure!(
        rows > 0 && rows <= u32::MAX as usize,
        "invalid TMA matrix rows {rows}"
    );
    ensure!(
        matches!(box_rows, 128 | 256),
        "invalid TMA matrix box rows {box_rows}"
    );
    Ok(([cols as u64, rows as u64], [cols as u64], [128, box_rows]))
}

#[cfg(any(feature = "cuda", all(test, feature = "rocm")))]
#[derive(Clone, Copy)]
pub(crate) enum TensorMapElement {
    U8,
    #[cfg(feature = "cuda")]
    U16,
    #[cfg(feature = "cuda")]
    Bf16,
}

#[cfg(any(feature = "cuda", all(test, feature = "rocm")))]
impl TensorMapElement {
    pub(crate) fn geometry_3d(
        self,
        base: u64,
        dims: [usize; 3],
        strides_elems: [usize; 2],
        tile: [u32; 3],
    ) -> Result<([u64; 3], [u64; 2], [u32; 3])> {
        use anyhow::Context;
        let width = match self {
            Self::U8 => 1,
            #[cfg(feature = "cuda")]
            Self::U16 | Self::Bf16 => 2,
        };
        ensure!(
            base != 0 && base.is_multiple_of(16),
            "unaligned TMA base {base:#x}"
        );
        ensure!(
            dims.iter().all(|&d| d > 0 && d <= u32::MAX as usize),
            "TMA dimensions {dims:?} out of range"
        );
        ensure!(
            u64::from(tile[0]) * width == 128 && tile.iter().all(|&b| (1..=256).contains(&b)),
            "invalid 128B-swizzle TMA box {tile:?}"
        );
        let mut strides = [0; 2];
        for (dst, elems) in strides.iter_mut().zip(strides_elems) {
            let bytes = u64::try_from(elems)?
                .checked_mul(width)
                .context("TMA byte stride overflow")?;
            ensure!(
                bytes > 0 && bytes.is_multiple_of(16) && bytes < (1u64 << 40),
                "invalid TMA byte stride {bytes}"
            );
            *dst = bytes;
        }
        Ok((dims.map(|d| d as u64), strides, tile))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn encode_3d(
        self,
        base: u64,
        dims: [usize; 3],
        strides: [usize; 2],
        tile: [u32; 3],
    ) -> Result<TensorMapArg> {
        let (dims, strides, tile) = self.geometry_3d(base, dims, strides, tile)?;
        self.encode(
            base,
            dims,
            &strides,
            tile,
            CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn encode<const R: usize>(
        self,
        base: u64,
        dims: [u64; R],
        strides: &[u64],
        tile: [u32; R],
        swizzle: CUtensorMapSwizzle,
    ) -> Result<TensorMapArg> {
        use cudarc::driver::sys::{
            CUresult, CUtensorMap, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
            CUtensorMapL2promotion, cuTensorMapEncodeTiled,
        };
        ensure!(
            matches!(R, 2 | 3) && strides.len() + 1 == R,
            "invalid TMA rank or stride count"
        );
        let element = match self {
            Self::U8 => CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            Self::U16 => CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT16,
            Self::Bf16 => CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        };
        let mut map = CUtensorMap { opaque: [0; 16] };
        let status = unsafe {
            cuTensorMapEncodeTiled(
                &mut map,
                element,
                R as u32,
                base as *mut std::ffi::c_void,
                dims.as_ptr(),
                strides.as_ptr(),
                tile.as_ptr(),
                [1u32; R].as_ptr(),
                CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
                swizzle,
                CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            )
        };
        ensure!(
            status == CUresult::CUDA_SUCCESS,
            "cuTensorMapEncodeTiled failed: {status:?}"
        );
        Ok(TensorMapArg(map))
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn encode_u8_matrix(
    base: u64,
    cols: usize,
    rows: usize,
    box_rows: u32,
) -> Result<TensorMapArg> {
    let (dims, strides, tile) = u8_matrix_geometry(base, cols, rows, box_rows)?;
    TensorMapElement::U8.encode(
        base,
        dims,
        &strides,
        tile,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    )
}
