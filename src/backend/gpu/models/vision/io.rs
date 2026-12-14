use super::{
    Arc, Architecture, BiasedWeight, BilinearTables, Blas, Context, CudaFunction, CudaModule,
    CudaSlice, CudaStream, Device, DevicePtr, ModelSpec, PositionPlan, PushKernelArg, Result,
    SpliceRange, Tensor, TensorMut, VisionSpec, bail, bf16, cubin, dense_layout, disjoint, ensure,
    grid, size_of,
};
use crate::backend::gpu::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};

/// Tower geometry resolved from the validated model spec.
#[derive(Clone, Copy)]
pub(super) struct VisionGeometry {
    pub(super) spec: VisionSpec,
    pub(super) patch: u32,
    pub(super) mlp: u32,
    /// Patch rows per row after the insert merger: 1 without an insert, `vision.merge² / 4` with one.
    pub(super) insert_scale: u32,
    /// Encoder layer after which the window-attention merger runs, if the model has one.
    pub(super) insert_layer: Option<u32>,
    /// Encoder blocks whose outputs feed the deepstack mergers, if the model has them.
    pub(super) deepstack: Option<[u32; 3]>,
}

impl VisionGeometry {
    pub(super) fn from_model(model: &ModelSpec) -> Result<Self> {
        let vision = model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        vision.validate(model.architecture)?;
        let spec = match model.architecture {
            crate::model_spec::Architecture::Qwen35Text
            | crate::model_spec::Architecture::Qwen3Vl => VisionSpec {
                merger_fc2: vision.output,
                ..VisionSpec::q38()
            },
            crate::model_spec::Architecture::MiniCpmV47 => {
                ensure!(
                    vision.heads > 0 && vision.hidden.is_multiple_of(vision.heads),
                    "vision heads do not divide the hidden width"
                );
                let merge = vision.merge.isqrt();
                ensure!(
                    merge * merge == vision.merge,
                    "vision merge {} is not a square",
                    vision.merge
                );
                VisionSpec {
                    hq: vision.heads,
                    d: vision.hidden / vision.heads,
                    hidden: vision.hidden,
                    merger_fc1: vision
                        .hidden
                        .checked_mul(merge)
                        .and_then(|width| width.checked_mul(merge))
                        .context("vision merger width overflow")?,
                    merger_fc2: vision.output,
                    merge,
                    merger_norm: crate::backend::gpu::models::vision::binder::MergerNorm::Grouped,
                    rope: false,
                    ln_eps: crate::backend::gpu::models::vision::binder::LN_EPS,
                }
            }
            crate::model_spec::Architecture::Llama
            | Architecture::Qwen3
            | crate::model_spec::Architecture::Flint
            | crate::model_spec::Architecture::Glm5Next
            | crate::model_spec::Architecture::LoopVl
            | crate::model_spec::Architecture::DeepseekV41
            | crate::model_spec::Architecture::Gemma4
            | crate::model_spec::Architecture::EmbeddingGemma2
            | crate::model_spec::Architecture::Clover
            | crate::model_spec::Architecture::DiffusionGemma => {
                bail!("vision configuration requires a multimodal architecture")
            }
        };
        spec.validate()?;
        let total = vision
            .merge
            .checked_mul(vision.merge)
            .context("merge overflow")?;
        let final_merge = spec.merge * spec.merge;
        ensure!(
            total.is_multiple_of(final_merge),
            "total downsample does not cover the final merge"
        );
        Ok(Self {
            spec,
            patch: u32::try_from(vision.patch_elements(model.architecture)?)?,
            mlp: vision.intermediate,
            insert_scale: total / final_merge,
            insert_layer: vision.minicpm.as_ref().map(|m| m.insert_layer),
            deepstack: match *vision.deepstack.as_slice() {
                [] => None,
                [a, b, c] => Some([a, b, c]),
                ref taps => bail!("unsupported deepstack taps: {taps:?}"),
            },
        })
    }

    pub(super) fn projection_words(self, rows: usize) -> Result<usize> {
        ensure!(
            rows > 0
                && self.hidden() != 0
                && self.mlp != 0
                && self.hidden().is_multiple_of(8)
                && self.mlp.is_multiple_of(8),
            "vision projections require nonempty, 16-byte aligned rows"
        );
        let qkv = self
            .hidden()
            .checked_mul(3)
            .context("vision QKV width overflow")?;
        rows.checked_mul(qkv.max(self.mlp) as usize)
            .context("vision projection extent overflow")
    }

    pub(super) fn hidden(self) -> u32 {
        self.spec.hidden
    }

    pub(super) fn output(self) -> u32 {
        self.spec.merger_fc2
    }
}

pub(in crate::backend::gpu) fn dense<T: crate::backend::gpu::DeviceRepr + Copy, const R: usize>(
    buffer: &CudaSlice<T>,
    stream: &Arc<CudaStream>,
    shape: [u32; R],
) -> Result<Tensor<T, R>> {
    let (stride, count) = dense_layout(shape)?;
    ensure!(
        count == buffer.len() as u64,
        "vision view/allocation size mismatch: view={count} allocated={}",
        buffer.len()
    );
    let (ptr, _read) = buffer.device_ptr(stream);
    unsafe {
        Tensor::new(
            ptr,
            shape,
            stride,
            count
                .checked_mul(size_of::<T>() as u64)
                .context("vision view byte overflow")?,
        )
    }
}

pub(in crate::backend::gpu) fn dense_at<
    T: crate::backend::gpu::DeviceRepr + Copy,
    const R: usize,
>(
    buffer: &CudaSlice<T>,
    stream: &Arc<CudaStream>,
    shape: [u32; R],
    offset: usize,
) -> Result<Tensor<T, R>> {
    let (stride, count) = dense_layout(shape)?;
    let end = (offset as u64)
        .checked_add(count)
        .context("vision view offset overflow")?;
    ensure!(
        end <= buffer.len() as u64,
        "vision view/allocation size mismatch: end={end} allocated={}",
        buffer.len()
    );
    let (ptr, _read) = buffer.device_ptr(stream);
    let bytes = count
        .checked_mul(size_of::<T>() as u64)
        .context("vision view byte overflow")?;
    let offset_bytes = u64::try_from(offset)?
        .checked_mul(size_of::<T>() as u64)
        .context("vision view offset overflow")?;
    let start = ptr
        .checked_add(offset_bytes)
        .context("vision view address overflow")?;
    unsafe { Tensor::new(start, shape, stride, bytes) }
}

pub(super) fn split_projection_views(
    buffer: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: u32,
    width: u32,
) -> Result<[Tensor<bf16, 2>; 3]> {
    ensure!(
        width.is_multiple_of(8),
        "split projection row is not 16-byte aligned"
    );
    let shape = [rows, width];
    let (_, words) = dense_layout(shape)?;
    let plane = usize::try_from(words)?;
    let third = plane.checked_mul(2).context("split V offset overflow")?;
    Ok([
        dense_at(buffer, stream, shape, 0)?,
        dense_at(buffer, stream, shape, plane)?,
        dense_at(buffer, stream, shape, third)?,
    ])
}

/// Stage view: exact-length `dense` when the extent covers the whole allocation, otherwise the
/// offset-0 prefix `dense_at`.
pub(in crate::backend::gpu) fn stage_view<
    T: crate::backend::gpu::DeviceRepr + Copy,
    const R: usize,
>(
    buffer: &CudaSlice<T>,
    stream: &Arc<CudaStream>,
    shape: [u32; R],
) -> Result<Tensor<T, R>> {
    let (_, count) = dense_layout(shape)?;
    if count == buffer.len() as u64 {
        dense(buffer, stream, shape)
    } else {
        dense_at(buffer, stream, shape, 0)
    }
}

fn matrix<T: Copy>(view: &Tensor<T, 2>, width: u32) -> Result<()> {
    view.validate()?;
    ensure!(
        view.shape[1] == width && view.stride == [u64::from(width), 1],
        "vision IO requires dense rows of width {width}, got shape {:?} stride {:?}",
        view.shape,
        view.stride
    );
    Ok(())
}

pub(super) fn splice_bounds(
    features: &Tensor<bf16, 2>,
    output: &Tensor<bf16, 2>,
    range: &SpliceRange,
    width: u32,
) -> Result<u32> {
    matrix(features, width)?;
    matrix(output, width)?;
    disjoint(features, output)?;
    ensure!(
        range.feature_rows.start < range.feature_rows.end
            && range.chunk_rows.start < range.chunk_rows.end,
        "empty/reversed image splice"
    );
    ensure!(
        range.feature_rows.len() == range.chunk_rows.len(),
        "image splice row count mismatch"
    );
    ensure!(
        range.feature_rows.end <= features.shape[0] as usize
            && range.chunk_rows.end <= output.shape[0] as usize,
        "image splice outside allocation"
    );
    u32::try_from(range.feature_rows.len()).context("image splice exceeds device range")
}

/// One image segment of the split-QKV pack: three token-major projections into head-major Q,
/// padded head-major K and V.
pub(super) struct SegmentPack<'a> {
    pub(super) q_in: &'a Tensor<bf16, 2>,
    pub(super) k_in: &'a Tensor<bf16, 2>,
    pub(super) v_in: &'a Tensor<bf16, 2>,
    pub(super) q: &'a Tensor<bf16, 3>,
    /// Destination of the padded K rows.
    pub(super) k: u64,
    pub(super) v: &'a Tensor<bf16, 3>,
    pub(super) rows: u32,
    pub(super) padded: u32,
    pub(super) first: u32,
    pub(super) key_first: u32,
    pub(super) n: u32,
}

pub(in crate::backend::gpu) struct VisionIo {
    cast: CudaFunction,
    position_add: CudaFunction,
    splice: CudaFunction,
    width: u32,
    pack: CudaFunction,
    pub(super) residual: CudaFunction,
    pub(super) fault: Fp16Fault,
    wide: WideVisionOps,
}

/// Model-independent versions of the vision IO ops (`kernels/vision/vision_ops.cu`).
struct WideVisionOps {
    pack_split: CudaFunction,
    bucket_add: CudaFunction,
    gather: CudaFunction,
    mean: CudaFunction,
    patch_rows: CudaFunction,
    fault: Fp16Fault,
}

pub(in crate::backend::gpu) struct PositionInputs {
    pub table: Tensor<bf16, 2>,
    pub indices: Tensor<i32, 2>,
    pub weights: Tensor<f32, 2>,
    pub patches: Tensor<bf16, 2>,
    pub bias: Option<Tensor<bf16, 1>>,
    pub trace_patches: bool,
}

pub(super) struct PatchPositionBindings<'a> {
    pub(super) patch: &'a BiasedWeight,
    pub(super) position: &'a CudaSlice<bf16>,
    pub(super) indices: &'a CudaSlice<i32>,
    pub(super) bilinear: Option<&'a BilinearTables>,
    pub(super) packed: &'a CudaSlice<bf16>,
    pub(super) patch_output: &'a CudaSlice<bf16>,
    pub(super) hidden: &'a CudaSlice<bf16>,
    pub(super) trace_patches: bool,
}

pub(super) struct VisionEmbedOps {
    pub(super) affine: CudaFunction,
    pub(super) position: CudaFunction,
}

impl VisionEmbedOps {
    pub(super) fn bind(vision_ops: &Arc<CudaModule>) -> Result<Self> {
        Ok(Self {
            affine: cubin::bind(vision_ops, "vision_ops", "vision_affine_cast_bf16")?,
            position: cubin::bind(vision_ops, "vision_ops", "vision_axis_position_add_bf16")?,
        })
    }
}

impl VisionIo {
    pub(in crate::backend::gpu) fn new(device: &Device, width: u32) -> Result<Self> {
        ensure!(width > 0, "vision splice output width is zero");
        let wide = cubin::module(&device.ctx, "vision_ops")?;
        Self::from_vision_ops(device, &wide, width)
    }

    pub(super) fn from_vision_ops(
        device: &Device,
        wide: &Arc<CudaModule>,
        width: u32,
    ) -> Result<Self> {
        let splice = match width {
            2048 => "vision_splice_2048",
            5120 => "q38_vision_splice",
            _ => "vision_splice_rows",
        };
        ensure!(width > 0, "vision splice output width is zero");
        let module = cubin::module(&device.ctx, "q38_vision_io")?;
        Ok(Self {
            cast: cubin::bind(&module, "q38_vision_io", "q38_vision_cast_patches")?,
            position_add: cubin::bind(&module, "q38_vision_io", "q38_vision_position_add")?,
            splice: cubin::bind(&module, "q38_vision_io", splice)?,
            width,
            pack: cubin::bind(&module, "q38_vision_io", "q38_vision_pack")?,
            residual: cubin::bind(&module, "q38_vision_io", "q38_vision_residual")?,
            fault: fp16_fault(&device.ctx, &module, "vision IO")?,
            wide: WideVisionOps {
                pack_split: cubin::bind(wide, "vision_ops", "vision_pack_split")?,
                bucket_add: cubin::bind(wide, "vision_ops", "vision_bucket_position_add")?,
                gather: cubin::bind(wide, "vision_ops", "vision_row_gather")?,
                mean: cubin::bind(wide, "vision_ops", "vision_mean_rows")?,
                patch_rows: cubin::bind(wide, "vision_ops", "vision_patch_rows")?,
                fault: fp16_fault(&device.ctx, wide, "vision ops")?,
            },
        })
    }

    pub(super) fn pack_fused(
        &self,
        stream: &Arc<CudaStream>,
        input: &Tensor<bf16, 2>,
        [q, k, v]: [&Tensor<bf16, 3>; 3],
        images: impl IntoIterator<Item = [u32; 3]>,
    ) -> Result<()> {
        matrix(input, 3456)?;
        let rows = input.shape[0];
        let padded = v.shape[1];
        for (output, extent) in [(q, rows), (k, rows), (v, padded)] {
            output.validate()?;
            ensure!(
                output.shape == [16, extent, 72]
                    && output.stride == [u64::from(extent) * 72, 72, 1],
                "fused vision QKV requires aligned dense 72-word head rows"
            );
        }
        for [first, key_first, n] in images {
            ensure!(
                n > 0
                    && first.checked_add(n).is_some_and(|end| end <= rows)
                    && key_first.checked_add(n).is_some_and(|end| end <= padded),
                "fused vision QKV image range"
            );
            unsafe {
                stream
                    .launch_builder(&self.pack)
                    .arg(&input.ptr)
                    .arg(&q.ptr)
                    .arg(&k.ptr)
                    .arg(&v.ptr)
                    .arg(&rows)
                    .arg(&padded)
                    .arg(&first)
                    .arg(&key_first)
                    .arg(&n)
                    .launch(grid(
                        (u64::from(n) * 144).div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
        }
        Ok(())
    }

    pub(super) fn cast_patches(
        &self,
        stream: &Arc<CudaStream>,
        input: Tensor<f32, 2>,
        output: &mut TensorMut<bf16, 2>,
        patch: u32,
    ) -> Result<()> {
        matrix(&input, patch)?;
        matrix(&output.0, patch)?;
        ensure!(input.shape == output.0.shape, "patch cast shape mismatch");
        disjoint(&input, &output.0)?;
        ensure!(patch == 1536, "Q38 patch cast width mismatch");
        let count = u64::from(input.shape[0]) * u64::from(patch);
        run_fp16_fault(&self.fault, stream, || unsafe {
            stream
                .launch_builder(&self.cast)
                .arg(&input.ptr)
                .arg(&output.0.ptr)
                .arg(&count)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            Ok(())
        })
    }

    pub(super) fn position_add(
        &self,
        stream: &Arc<CudaStream>,
        input: PositionInputs,
        output: &mut TensorMut<bf16, 2>,
        interpolated: Option<TensorMut<f32, 2>>,
        hidden: u32,
    ) -> Result<()> {
        let PositionInputs {
            table,
            indices,
            weights,
            patches,
            bias,
            trace_patches,
        } = input;
        ensure!(
            hidden == 1152,
            "bilinear position interpolation requires hidden=1152, got {hidden}"
        );
        matrix(&table, hidden)?;
        ensure!(
            table.shape[0] == 2304,
            "vision position table must be 48x48"
        );
        matrix(&patches, hidden)?;
        let rows = patches.shape[0];
        matrix(&indices, rows)?;
        matrix(&weights, rows)?;
        ensure!(
            indices.shape[0] == 4 && weights.shape[0] == 4,
            "bilinear tables need four corners"
        );
        matrix(&output.0, hidden)?;
        ensure!(
            patches.shape == output.0.shape,
            "vision position output shape mismatch"
        );
        disjoint(&patches, &output.0)?;
        disjoint(&table, &output.0)?;
        disjoint(&indices, &output.0)?;
        disjoint(&weights, &output.0)?;
        let pos_ptr = if let Some(pos) = interpolated {
            matrix(&pos.0, hidden)?;
            ensure!(
                pos.0.shape == patches.shape,
                "position trace shape mismatch"
            );
            disjoint(&patches, &pos.0)?;
            disjoint(&output.0, &pos.0)?;
            disjoint(&table, &pos.0)?;
            disjoint(&indices, &pos.0)?;
            disjoint(&weights, &pos.0)?;
            if let Some(b) = bias {
                disjoint(&b, &pos.0)?;
            }
            pos.0.ptr
        } else {
            0
        };
        let bias_ptr = if let Some(bias) = bias {
            bias.validate()?;
            ensure!(
                bias.shape == [hidden] && bias.stride == [1],
                "position bias shape mismatch"
            );
            disjoint(&bias, &patches)?;
            disjoint(&bias, &output.0)?;
            bias.ptr
        } else {
            ensure!(!trace_patches, "position patch trace requires bias");
            0
        };
        if trace_patches {
            disjoint(&table, &patches)?;
            disjoint(&indices, &patches)?;
            disjoint(&weights, &patches)?;
        }
        let trace_ptr = if trace_patches { patches.ptr } else { 0 };
        let count = u64::from(rows) * u64::from(hidden);
        run_fp16_fault(&self.fault, stream, || unsafe {
            stream
                .launch_builder(&self.position_add)
                .arg(&table.ptr)
                .arg(&indices.ptr)
                .arg(&weights.ptr)
                .arg(&patches.ptr)
                .arg(&bias_ptr)
                .arg(&trace_ptr)
                .arg(&output.0.ptr)
                .arg(&pos_ptr)
                .arg(&rows)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            Ok(())
        })
    }

    pub(super) fn project_position(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        bindings: PatchPositionBindings<'_>,
    ) -> Result<()> {
        let PatchPositionBindings {
            patch,
            position,
            indices,
            bilinear,
            packed,
            patch_output,
            hidden,
            trace_patches,
        } = bindings;
        let pos_out = if trace_patches {
            bilinear.map(BilinearTables::trace_values).transpose()?
        } else {
            None
        };
        let width = patch.shape[0];
        let rows = u32::try_from(packed.len() / patch.shape[1] as usize)?;
        let output = dense(patch_output, stream, [rows, width])?;
        let table = dense(
            position,
            stream,
            [u32::try_from(position.len() / width as usize)?, width],
        )?;
        disjoint(&table, &output)?;
        let input = dense(packed, stream, [rows, patch.shape[1]])?;
        let bias = dense(&patch.bias, stream, [width])?;
        disjoint(&bias, &output)?;
        let (pos_bias, pos_trace) = super::backend::project_patch_embedding(
            stream,
            blas,
            patch,
            input,
            &mut TensorMut(output),
            bias,
            bilinear.map(|_| trace_patches),
        )?;
        let mut hidden = TensorMut(dense(hidden, stream, [rows, width])?);
        match bilinear {
            Some(bilinear) => self.position_add(
                stream,
                PositionInputs {
                    table,
                    indices: dense(indices, stream, [4, rows])?,
                    weights: dense(&bilinear.coefficients, stream, [4, rows])?,
                    patches: output,
                    bias: pos_bias,
                    trace_patches: pos_trace,
                },
                &mut hidden,
                pos_out
                    .map(|v| dense(v, stream, [rows, width]).map(TensorMut))
                    .transpose()?,
                width,
            ),
            None => self.bucket_position_add(
                stream,
                table,
                dense(indices, stream, [rows])?,
                output,
                &mut hidden,
                width,
            ),
        }
    }

    pub(in crate::backend::gpu) fn splice(
        &self,
        stream: &Arc<CudaStream>,
        features: Tensor<bf16, 2>,
        output: &mut TensorMut<bf16, 2>,
        range: &SpliceRange,
    ) -> Result<()> {
        let width = self.width;
        let rows = splice_bounds(&features, &output.0, range, width)?;
        let source = u32::try_from(range.feature_rows.start)?;
        let destination = u32::try_from(range.chunk_rows.start)?;
        let count = u64::from(rows) * u64::from(width);
        unsafe {
            let mut launch = stream.launch_builder(&self.splice);
            launch
                .arg(&features.ptr)
                .arg(&output.0.ptr)
                .arg(&features.shape[0])
                .arg(&output.0.shape[0])
                .arg(&source)
                .arg(&destination)
                .arg(&rows);
            if !matches!(width, 2048 | 5120) {
                launch.arg(&width);
            }
            launch.launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    /// MiniCPM learned nearest-bucket position add: `table[indices[row]] + patch`.
    fn bucket_position_add(
        &self,
        stream: &Arc<CudaStream>,
        table: Tensor<bf16, 2>,
        indices: Tensor<i32, 1>,
        patches: Tensor<bf16, 2>,
        output: &mut TensorMut<bf16, 2>,
        hidden: u32,
    ) -> Result<()> {
        matrix(&table, hidden)?;
        matrix(&patches, hidden)?;
        matrix(&output.0, hidden)?;
        ensure!(
            indices.shape == [patches.shape[0]]
                && indices.stride == [1]
                && patches.shape == output.0.shape,
            "bucket position shape mismatch"
        );
        disjoint(&table, &output.0)?;
        disjoint(&patches, &output.0)?;
        disjoint(&indices, &output.0)?;
        let rows = patches.shape[0];
        let table_rows = table.shape[0];
        let count = u64::from(rows) * u64::from(hidden);
        run_fp16_fault(&self.wide.fault, stream, || unsafe {
            stream
                .launch_builder(&self.wide.bucket_add)
                .arg(&table.ptr)
                .arg(&indices.ptr)
                .arg(&patches.ptr)
                .arg(&output.0.ptr)
                .arg(&rows)
                .arg(&table_rows)
                .arg(&hidden)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            Ok(())
        })
    }

    /// Three token-major projections -> head-major Q, padded K and V over one image segment.
    pub(super) fn pack_split(
        &self,
        stream: &Arc<CudaStream>,
        pack: SegmentPack<'_>,
        spec: &VisionSpec,
    ) -> Result<()> {
        ensure!(
            pack.q_in.shape[0] == pack.k_in.shape[0]
                && pack.q_in.shape[0] == pack.v_in.shape[0]
                && pack.q_in.shape[1] == spec.hidden,
            "split projection shapes disagree"
        );
        let count = u64::from(pack.n) * u64::from(spec.hidden);
        unsafe {
            stream
                .launch_builder(&self.wide.pack_split)
                .arg(&pack.q_in.ptr)
                .arg(&pack.k_in.ptr)
                .arg(&pack.v_in.ptr)
                .arg(&pack.q.ptr)
                .arg(&pack.k)
                .arg(&pack.v.ptr)
                .arg(&pack.rows)
                .arg(&pack.padded)
                .arg(&pack.first)
                .arg(&pack.key_first)
                .arg(&pack.n)
                .arg(&spec.hidden)
                .arg(&spec.hq)
                .arg(&spec.d)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    /// NaViT pack -> per-patch rows with a BF16 cast: rows `[patch, channels*side*side]`.
    pub(super) fn patch_rows(
        &self,
        stream: &Arc<CudaStream>,
        input: Tensor<f32, 2>,
        output: &mut TensorMut<bf16, 2>,
        rows: u32,
        channels: u32,
        side: u32,
    ) -> Result<()> {
        ensure!(
            channels > 0 && side > 0,
            "patch row pack needs positive channels/side: channels={channels} side={side}"
        );
        let width = channels
            .checked_mul(side)
            .and_then(|n| n.checked_mul(side))
            .context("patch row width overflow")?;
        matrix(&input, width)?;
        matrix(&output.0, width)?;
        ensure!(
            input.shape[0] == rows && output.0.shape[0] == rows && input.shape == output.0.shape,
            "patch row pack shape mismatch: rows={rows} input={:?} output={:?}",
            input.shape,
            output.0.shape
        );
        disjoint(&input, &output.0)?;
        let count = u64::from(rows) * u64::from(width);
        run_fp16_fault(&self.wide.fault, stream, || unsafe {
            stream
                .launch_builder(&self.wide.patch_rows)
                .arg(&input.ptr)
                .arg(&output.0.ptr)
                .arg(&rows)
                .arg(&channels)
                .arg(&side)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            Ok(())
        })
    }

    /// Row gather over `width`-wide BF16 rows: `gathered[r] = input[indices[r]]`.
    pub(super) fn row_gather(
        &self,
        stream: &Arc<CudaStream>,
        input: Tensor<bf16, 2>,
        indices: Tensor<i32, 1>,
        gathered: &mut TensorMut<bf16, 2>,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        matrix(&input, width)?;
        matrix(&gathered.0, width)?;
        ensure!(
            input.shape[0] == rows
                && gathered.0.shape[0] == rows
                && input.shape[0] > 0
                && indices.shape == [rows]
                && indices.stride == [1],
            "window gather shape mismatch: rows={rows} input={:?} gathered={:?} indices={:?}",
            input.shape,
            gathered.0.shape,
            indices.shape
        );
        disjoint(&input, &gathered.0)?;
        disjoint(&indices, &gathered.0)?;
        let count = u64::from(rows) * u64::from(width);
        unsafe {
            stream
                .launch_builder(&self.wide.gather)
                .arg(&input.ptr)
                .arg(&indices.ptr)
                .arg(&gathered.0.ptr)
                .arg(&rows)
                .arg(&input.shape[0])
                .arg(&width)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    /// Mean of every consecutive `k`-row group over `width` BF16 columns.
    pub(super) fn row_mean(
        &self,
        stream: &Arc<CudaStream>,
        input: Tensor<bf16, 2>,
        out: &mut TensorMut<bf16, 2>,
        rows: u32,
        width: u32,
        k: u32,
    ) -> Result<()> {
        ensure!(k > 0, "row mean needs a positive group size");
        matrix(&input, width)?;
        matrix(&out.0, width)?;
        ensure!(
            input.shape[0] == rows && out.0.shape[0] == rows / k && rows.is_multiple_of(k),
            "row mean shape mismatch: rows={rows} k={k} input={:?} output={:?}",
            input.shape,
            out.0.shape
        );
        disjoint(&input, &out.0)?;
        let count = u64::from(rows / k) * u64::from(width);
        run_fp16_fault(&self.wide.fault, stream, || unsafe {
            stream
                .launch_builder(&self.wide.mean)
                .arg(&input.ptr)
                .arg(&out.0.ptr)
                .arg(&rows)
                .arg(&width)
                .arg(&k)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            Ok(())
        })
    }
}

/// Owns merger output until all prompt chunks have consumed their image rows.
pub(in crate::backend::gpu) struct EncodedImages {
    pub(in crate::backend::gpu) positions: PositionPlan,
    pub(in crate::backend::gpu) features: CudaSlice<bf16>,
    /// Deepstack merger outputs in tap order, each shaped like `features`; empty without deepstack.
    pub(in crate::backend::gpu) deepstack: Vec<CudaSlice<bf16>>,
    io: Arc<VisionIo>,
}
impl EncodedImages {
    /// The caller must supply the completed merger output of this request.
    pub(in crate::backend::gpu) fn new(
        positions: PositionPlan,
        features: CudaSlice<bf16>,
        io: Arc<VisionIo>,
    ) -> Result<Self> {
        let width = io.width;
        let elements = positions
            .feature_rows()
            .checked_mul(width as usize)
            .context("image feature size overflow")?;
        ensure!(
            width > 0 && features.len() == elements,
            "merger feature/slot count mismatch"
        );
        Ok(Self {
            positions,
            features,
            deepstack: Vec::new(),
            io,
        })
    }
    /// Attaches the completed deepstack merger outputs of this request, each shaped like `features`.
    pub(in crate::backend::gpu) fn with_deepstack(
        mut self,
        deepstack: Vec<CudaSlice<bf16>>,
    ) -> Result<Self> {
        ensure!(
            deepstack.iter().all(|f| f.len() == self.features.len()),
            "deepstack feature count mismatch"
        );
        self.deepstack = deepstack;
        Ok(self)
    }
    pub(in crate::backend::gpu) fn splice(
        &self,
        stream: &Arc<CudaStream>,
        first: usize,
        output: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        matrix(&output.0, self.io.width)?;
        let end = first
            .checked_add(output.0.shape[0] as usize)
            .context("splice prompt extent overflow")?
            .min(self.positions.prompt_rows());
        if first >= end {
            return Ok(());
        }
        let features = dense(
            &self.features,
            stream,
            [u32::try_from(self.positions.feature_rows())?, self.io.width],
        )?;
        let splices = self.positions.splices(first..end)?;
        for range in &splices {
            self.io.splice(stream, features, output, range)?;
        }
        if !splices.is_empty()
            && std::env::var("FLYINGFISH_SERVE_TRACE_IDS").is_ok_and(|value| value == "1")
        {
            eprintln!(
                "{}",
                serde_json::json!({"image_splice_hook": {
                    "images": self.positions.slots().len(), "splice_calls": splices.len(),
                    "feature_rows": self.positions.feature_rows(), "first": first, "end": end,
                }})
            );
        }
        Ok(())
    }
}
