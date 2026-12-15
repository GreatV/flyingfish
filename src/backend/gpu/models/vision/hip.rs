use super::{
    Arc, BiasedWeight, Blas, CudaSlice, CudaStream, DinoEncoder, DinoV3Output, DinoWorkspace,
    LinearWeightRef, Result, Tensor, TensorMut, bf16, dense, ensure,
};

pub(super) const PREFIX_PROJECTION_BYTES_PER_HIDDEN: usize = 4;

pub(super) fn prepare_prefix_patch(
    s: &Arc<CudaStream>,
    blas: &mut Blas,
    patch: &BiasedWeight,
    row_count: u32,
    shape: [u32; 2],
    has_bilinear: bool,
) -> Result<()> {
    if has_bilinear {
        blas.prepare_request_invariant(
            (usize::try_from(row_count)?, super::CANONICAL_VISION_ROWS),
            shape,
        )
    } else {
        patch.prepare_invariant(
            s,
            blas,
            row_count,
            u32::try_from(super::CANONICAL_VISION_ROWS)?,
        )
    }
}

pub(super) fn project_patch_embedding(
    stream: &Arc<CudaStream>,
    blas: &Blas,
    patch: &BiasedWeight,
    input: Tensor<bf16, 2>,
    output: &mut TensorMut<bf16, 2>,
    bias: Tensor<bf16, 1>,
    bilinear_trace: Option<bool>,
) -> Result<(Option<Tensor<bf16, 1>>, bool)> {
    if let Some(trace_patches) = bilinear_trace {
        blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(dense(&patch.weight, stream, patch.shape)?),
            input,
            output,
        )?;
        Ok((Some(bias), trace_patches))
    } else {
        patch.run(stream, blas, input, output)?;
        Ok((None, false))
    }
}

pub(super) fn validate_axial_head_dim(head_dim: u32) -> Result<()> {
    ensure!(
        head_dim != 72,
        "ROCm AxialTower head_dim=72 attention is not bound"
    );
    Ok(())
}

pub(super) enum DinoEncoderStorage {
    Bf16(Box<DinoEncoder<bf16>>),
}

pub(super) enum DinoWorkspaceStorage {
    Bf16(Box<DinoWorkspace<bf16>>),
}

impl DinoEncoderStorage {
    pub(super) fn encode(
        &self,
        workspace: &mut DinoWorkspaceStorage,
        s: &Arc<CudaStream>,
        blas: &Blas,
        chw_f32: &[f32],
        rope_override: Option<&CudaSlice<bf16>>,
        capture_layers: bool,
    ) -> Result<DinoV3Output> {
        let (Self::Bf16(encoder), DinoWorkspaceStorage::Bf16(workspace)) = (self, workspace);
        encoder.encode(s, blas, workspace, chw_f32, rope_override, capture_layers)
    }
}
