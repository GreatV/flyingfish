//! Vision weights, patch/position preparation, and image-feature splice for Engine.
#[path = "flux2_vae.rs"]
pub(crate) mod flux2_vae;
#[cfg(feature = "cuda")]
#[path = "hi3d.rs"]
pub(crate) mod hi3d;
#[cfg(feature = "cuda")]
#[path = "idol.rs"]
pub(crate) mod idol;
#[cfg(feature = "cuda")]
#[path = "pixal3d_conditioning.rs"]
pub(crate) mod pixal3d_conditioning;

use self::flux2_vae::Flux2VaeConfig;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use crate::{
    backend::cuda::{
        Device,
        blas::Blas,
        contracts::{Scratch, Tensor, TensorMut, dense_layout},
        cubin,
        flash::{Flash, Query, Score, Shape},
        linear::{ClippedLinear, LinearBiasMode, LinearWeightRef, disjoint},
        ops::{CommonOpsRef, GeluMode, RmsMode, RmsOptions, flat, grid},
        vision::{
            PatchGrid, PatchPacking, VisionAttnBindings, VisionAttnOps, VisionAttnPlan,
            VisionMergerBindings, VisionMergerOps, VisionMergerPlan, VisionSpec,
        },
        weights::WeightCatalog,
    },
    model_spec::{Architecture, ModelSpec},
    vision_input::{ImageGrid, MultimodalInput, PositionPlan, SpliceRange, VisionPositions},
};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::{mem::size_of, sync::Arc};

#[cfg(test)]
const HIDDEN: u32 = 1152;
#[cfg(test)]
const PATCH: u32 = 1536;
#[cfg(test)]
const OUTPUT: u32 = 5120;

/// Tower geometry resolved from the validated model spec.
#[derive(Clone, Copy)]
struct VisionGeometry {
    spec: VisionSpec,
    patch: u32,
    mlp: u32,
    /// Patch rows per row after the insert merger: 1 without an insert, `vision.merge² / 4` with one.
    insert_scale: u32,
    /// Encoder layer after which the window-attention merger runs, if the model has one.
    insert_layer: Option<u32>,
    /// Encoder blocks whose outputs feed the deepstack mergers, if the model has them.
    deepstack: Option<[u32; 3]>,
}

impl VisionGeometry {
    fn from_model(model: &ModelSpec) -> Result<Self> {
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
                    merger_norm: crate::backend::cuda::vision::MergerNorm::Grouped,
                    rope: false,
                    ln_eps: crate::backend::cuda::vision::LN_EPS,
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

    fn projection_words(self, rows: usize) -> Result<usize> {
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

    fn hidden(self) -> u32 {
        self.spec.hidden
    }

    fn output(self) -> u32 {
        self.spec.merger_fc2
    }
}

pub(super) fn dense<T: crate::backend::gpu::DeviceRepr + Copy, const R: usize>(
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

pub(super) fn dense_at<T: crate::backend::gpu::DeviceRepr + Copy, const R: usize>(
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

fn split_projection_views(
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
pub(super) fn stage_view<T: crate::backend::gpu::DeviceRepr + Copy, const R: usize>(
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

fn splice_bounds(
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
struct SegmentPack<'a> {
    q_in: &'a Tensor<bf16, 2>,
    k_in: &'a Tensor<bf16, 2>,
    v_in: &'a Tensor<bf16, 2>,
    q: &'a Tensor<bf16, 3>,
    /// Destination of the padded K rows.
    k: u64,
    v: &'a Tensor<bf16, 3>,
    rows: u32,
    padded: u32,
    first: u32,
    key_first: u32,
    n: u32,
}

pub(super) struct VisionIo {
    cast: CudaFunction,
    position_add: CudaFunction,
    splice: CudaFunction,
    width: u32,
    pack: CudaFunction,
    residual: CudaFunction,
    wide: WideVisionOps,
}

/// Model-independent versions of the vision IO ops (`kernels/vision_ops.cu`).
struct WideVisionOps {
    pack_split: CudaFunction,
    bucket_add: CudaFunction,
    gather: CudaFunction,
    mean: CudaFunction,
    patch_rows: CudaFunction,
}

pub(super) struct PositionInputs {
    pub table: Tensor<bf16, 2>,
    pub indices: Tensor<i32, 2>,
    pub weights: Tensor<f32, 2>,
    pub patches: Tensor<bf16, 2>,
    pub bias: Option<Tensor<bf16, 1>>,
    pub trace_patches: bool,
}

struct PatchPositionBindings<'a> {
    patch: &'a BiasedWeight,
    position: &'a CudaSlice<bf16>,
    indices: &'a CudaSlice<i32>,
    bilinear: Option<&'a BilinearTables>,
    packed: &'a CudaSlice<bf16>,
    patch_output: &'a CudaSlice<bf16>,
    hidden: &'a CudaSlice<bf16>,
    trace_patches: bool,
}

impl VisionIo {
    pub(super) fn new(device: &Device, width: u32) -> Result<Self> {
        let splice = match width {
            2048 => "vision_splice_2048",
            5120 => "q38_vision_splice",
            _ => "vision_splice_rows",
        };
        ensure!(width > 0, "vision splice output width is zero");
        let module = cubin::module(&device.ctx, "q38_vision_io")?;
        let wide = cubin::module(&device.ctx, "vision_ops")?;
        Ok(Self {
            cast: module.load_function("q38_vision_cast_patches")?,
            position_add: module.load_function("q38_vision_position_add")?,
            splice: module.load_function(splice)?,
            width,
            pack: module.load_function("q38_vision_pack")?,
            residual: module.load_function("q38_vision_residual")?,
            wide: WideVisionOps {
                pack_split: wide.load_function("vision_pack_split")?,
                bucket_add: wide.load_function("vision_bucket_position_add")?,
                gather: wide.load_function("vision_row_gather")?,
                mean: wide.load_function("vision_mean_rows")?,
                patch_rows: wide.load_function("vision_patch_rows")?,
            },
        })
    }

    fn pack_fused(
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

    fn cast_patches(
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
        unsafe {
            stream
                .launch_builder(&self.cast)
                .arg(&input.ptr)
                .arg(&output.0.ptr)
                .arg(&count)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    fn position_add(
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
        unsafe {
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
        }
        Ok(())
    }

    fn project_position(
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
        if cfg!(feature = "cuda") && bilinear.is_some() {
            blas.linear_typed(
                crate::op_contract::ExecutionPhase::Prefill,
                LinearWeightRef::Bf16(dense(&patch.weight, stream, patch.shape)?),
                input,
                &mut TensorMut(output),
            )?;
        } else {
            patch.run(stream, blas, input, &mut TensorMut(output))?;
        }
        let mut hidden = TensorMut(dense(hidden, stream, [rows, width])?);
        match bilinear {
            Some(bilinear) => self.position_add(
                stream,
                PositionInputs {
                    table,
                    indices: dense(indices, stream, [4, rows])?,
                    weights: dense(&bilinear.coefficients, stream, [4, rows])?,
                    patches: output,
                    bias: cfg!(feature = "cuda").then_some(bias),
                    trace_patches: cfg!(feature = "cuda") && trace_patches,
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

    pub(super) fn splice(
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
        unsafe {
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
        }
        Ok(())
    }

    /// Three token-major projections -> head-major Q, padded K and V over one image segment.
    fn pack_split(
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
    fn patch_rows(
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
        unsafe {
            stream
                .launch_builder(&self.wide.patch_rows)
                .arg(&input.ptr)
                .arg(&output.0.ptr)
                .arg(&rows)
                .arg(&channels)
                .arg(&side)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    /// Row gather over `width`-wide BF16 rows: `gathered[r] = input[indices[r]]`.
    fn row_gather(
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
    fn row_mean(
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
        unsafe {
            stream
                .launch_builder(&self.wide.mean)
                .arg(&input.ptr)
                .arg(&out.0.ptr)
                .arg(&rows)
                .arg(&width)
                .arg(&k)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }
}

struct AffineWeights<T = bf16> {
    weight: CudaSlice<T>,
    bias: CudaSlice<T>,
}
impl AffineWeights {
    fn take(catalog: &mut WeightCatalog, name: &str, width: u32) -> Result<Self> {
        Ok(Self {
            weight: catalog.take_bf16(&format!("{name}.weight"), &[width as usize])?,
            bias: catalog.take_bf16(&format!("{name}.bias"), &[width as usize])?,
        })
    }
}

struct BiasedWeight<T = bf16> {
    weight: CudaSlice<T>,
    bias: CudaSlice<T>,
    f32_bias: Option<CudaFunction>,
    shape: [u32; 2],
    bias_mode: LinearBiasMode,
}
impl BiasedWeight {
    fn take(
        catalog: &mut WeightCatalog,
        name: &str,
        shape: [u32; 2],
        stored_shape: &[usize],
        bias_mode: LinearBiasMode,
    ) -> Result<Self> {
        Ok(Self {
            weight: catalog.take_bf16(&format!("{name}.weight"), stored_shape)?,
            bias: catalog.take_bf16(&format!("{name}.bias"), &[shape[0] as usize])?,
            shape,
            bias_mode,
            f32_bias: None,
        })
    }
    fn patch(
        catalog: &mut WeightCatalog,
        name: &str,
        shape: [u32; 2],
        stored_shape: &[usize],
    ) -> Result<Self> {
        Self::take(
            catalog,
            name,
            shape,
            stored_shape,
            LinearBiasMode::AfterOutputRound,
        )
    }
}
impl<T: DinoScalar> BiasedWeight<T> {
    fn prepare(&self, stream: &Arc<CudaStream>, blas: &mut Blas, rows: u32) -> Result<()> {
        if T::F32 {
            return Ok(());
        }
        blas.prepare_biased(
            rows,
            self.shape[0],
            self.shape[1],
            dino_tensor_cast(dense(&self.bias, stream, [self.shape[0]])?)?,
            self.bias_mode,
        )
    }
    fn run(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        input: Tensor<T, 2>,
        output: &mut TensorMut<T, 2>,
    ) -> Result<()> {
        if T::F32 {
            blas.linear_f32(
                dino_tensor_cast(dense(&self.weight, stream, self.shape)?)?,
                dino_tensor_cast(input)?,
                &mut TensorMut(dino_tensor_cast(output.0)?),
            )?;
            let rows = input.shape[0];
            let width = self.shape[0];
            unsafe {
                stream
                    .launch_builder(self.f32_bias.as_ref().context("F32 bias binding missing")?)
                    .arg(&output.0.ptr)
                    .arg(&self.bias)
                    .arg(&output.0.ptr)
                    .arg(&rows)
                    .arg(&width)
                    .launch(grid(
                        (u64::from(rows) * u64::from(width))
                            .div_ceil(256)
                            .min(65535) as usize,
                        256,
                    ))?;
            }
            return Ok(());
        }
        blas.linear_biased(
            dino_tensor_cast(dense(&self.weight, stream, self.shape)?)?,
            dino_tensor_cast(dense(&self.bias, stream, [self.shape[0]])?)?,
            dino_tensor_cast(input)?,
            &mut TensorMut(dino_tensor_cast(output.0)?),
            self.bias_mode,
        )
    }
}

enum QkvWeights {
    /// Fused `[3 * hidden, hidden]` projection of the shared Q38 block.
    Fused(BiasedWeight),
    /// Separate `[hidden, hidden]` Q, K and V projections.
    Split(Box<QkvSplit>),
}

struct QkvSplit {
    q: BiasedWeight,
    k: BiasedWeight,
    v: BiasedWeight,
}

struct BlockWeights {
    norm1: AffineWeights,
    qkv: QkvWeights,
    projection: BiasedWeight,
    norm2: AffineWeights,
    fc1: BiasedWeight,
    fc2: BiasedWeight,
}

struct MergerWeights {
    norm: AffineWeights,
    fc1: BiasedWeight,
    fc2: BiasedWeight,
}

/// MiniCPM's window-attention merger inserted after encoder layer `insert_layer`.
struct WindowMergerWeights {
    q: BiasedWeight,
    k: BiasedWeight,
    v: BiasedWeight,
    projection: BiasedWeight,
    norm1: AffineWeights,
    pre_norm: AffineWeights,
    fc1: BiasedWeight,
    fc2: BiasedWeight,
}

struct VisionWeights {
    patch: BiasedWeight,
    position: CudaSlice<bf16>,
    post_norm: Option<AffineWeights>,
    blocks: Vec<BlockWeights>,
    window: Option<WindowMergerWeights>,
    merger: MergerWeights,
    /// One merger per deepstack tap, LayerNorm over the merged `merger_fc1` row.
    deepstack: Vec<MergerWeights>,
}

impl VisionWeights {
    fn take(
        catalog: &mut WeightCatalog,
        geometry: VisionGeometry,
        vision: &crate::model_spec::VisionConfig,
        architecture: crate::model_spec::Architecture,
    ) -> Result<Self> {
        let before = catalog.tensors.len();
        let hidden = geometry.hidden();
        let mlp = geometry.mlp;
        let depth = vision.depth;
        let merge = geometry.spec.merge;
        let hidden_usize = hidden as usize;
        let mlp_usize = mlp as usize;
        let fc1_usize = geometry.spec.merger_fc1 as usize;
        let output_usize = geometry.output() as usize;
        let position_rows = (vision.position_side as usize)
            .checked_mul(vision.position_side as usize)
            .context("vision position table rows overflow")?;
        let patch_shape: Vec<usize> = if vision.temporal_patch > 1 {
            vec![
                hidden_usize,
                vision.channels as usize,
                vision.temporal_patch as usize,
                vision.patch as usize,
                vision.patch as usize,
            ]
        } else {
            vec![
                hidden_usize,
                vision.channels as usize,
                vision.patch as usize,
                vision.patch as usize,
            ]
        };
        let window_width = (merge * merge) as usize * mlp_usize;
        let (patch, position, post_norm, blocks, window, merger, deepstack, expected) =
            match architecture {
                Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                    let patch = BiasedWeight::patch(
                        catalog,
                        "model.visual.patch_embed.proj",
                        [hidden, geometry.patch],
                        &patch_shape,
                    )?;
                    let position = catalog.take_bf16(
                        "model.visual.pos_embed.weight",
                        &[position_rows, hidden_usize],
                    )?;
                    let mut blocks = Vec::with_capacity(depth as usize);
                    for i in 0..depth {
                        let p = format!("model.visual.blocks.{i}");
                        blocks.push(BlockWeights {
                            norm1: AffineWeights::take(catalog, &format!("{p}.norm1"), hidden)?,
                            qkv: QkvWeights::Fused(BiasedWeight::take(
                                catalog,
                                &format!("{p}.attn.qkv"),
                                [3 * hidden, hidden],
                                &[3 * hidden_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?),
                            projection: BiasedWeight::take(
                                catalog,
                                &format!("{p}.attn.proj"),
                                [hidden, hidden],
                                &[hidden_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                            norm2: AffineWeights::take(catalog, &format!("{p}.norm2"), hidden)?,
                            fc1: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.linear_fc1"),
                                [mlp, hidden],
                                &[mlp_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                            fc2: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.linear_fc2"),
                                [hidden, mlp],
                                &[hidden_usize, mlp_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                        });
                    }
                    let merger = MergerWeights {
                        norm: AffineWeights::take(catalog, "model.visual.merger.norm", hidden)?,
                        fc1: BiasedWeight::take(
                            catalog,
                            "model.visual.merger.linear_fc1",
                            [geometry.spec.merger_fc1, geometry.spec.merger_fc1],
                            &[fc1_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                        fc2: BiasedWeight::take(
                            catalog,
                            "model.visual.merger.linear_fc2",
                            [geometry.output(), geometry.spec.merger_fc1],
                            &[output_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                    };
                    let deepstack = (0..vision.deepstack.len())
                        .map(|k| {
                            let p = format!("model.visual.deepstack_merger_list.{k}");
                            Ok(MergerWeights {
                                norm: AffineWeights::take(
                                    catalog,
                                    &format!("{p}.norm"),
                                    geometry.spec.merger_fc1,
                                )?,
                                fc1: BiasedWeight::take(
                                    catalog,
                                    &format!("{p}.linear_fc1"),
                                    [geometry.spec.merger_fc1, geometry.spec.merger_fc1],
                                    &[fc1_usize, fc1_usize],
                                    LinearBiasMode::BeforeOutputRound,
                                )?,
                                fc2: BiasedWeight::take(
                                    catalog,
                                    &format!("{p}.linear_fc2"),
                                    [geometry.output(), geometry.spec.merger_fc1],
                                    &[output_usize, fc1_usize],
                                    LinearBiasMode::BeforeOutputRound,
                                )?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let expected = 2 + 1 + 6 + depth as usize * 12 + 6 * deepstack.len();
                    (
                        patch, position, None, blocks, None, merger, deepstack, expected,
                    )
                }
                Architecture::MiniCpmV47 => {
                    let patch = BiasedWeight::patch(
                        catalog,
                        "model.vision_tower.embeddings.patch_embedding",
                        [hidden, geometry.patch],
                        &patch_shape,
                    )?;
                    let position = catalog.take_bf16(
                        "model.vision_tower.embeddings.position_embedding.weight",
                        &[position_rows, hidden_usize],
                    )?;
                    let post_norm = Some(AffineWeights::take(
                        catalog,
                        "model.vision_tower.post_layernorm",
                        hidden,
                    )?);
                    let projection = |catalog: &mut WeightCatalog,
                                      prefix: &str,
                                      name: &str|
                     -> Result<BiasedWeight> {
                        BiasedWeight::take(
                            catalog,
                            &format!("{prefix}.self_attn.{name}_proj"),
                            [hidden, hidden],
                            &[hidden_usize, hidden_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )
                    };
                    let mut blocks = Vec::with_capacity(depth as usize);
                    for i in 0..depth {
                        let p = format!("model.vision_tower.encoder.layers.{i}");
                        blocks.push(BlockWeights {
                            norm1: AffineWeights::take(
                                catalog,
                                &format!("{p}.layer_norm1"),
                                hidden,
                            )?,
                            qkv: QkvWeights::Split(Box::new(QkvSplit {
                                q: projection(catalog, &p, "q")?,
                                k: projection(catalog, &p, "k")?,
                                v: projection(catalog, &p, "v")?,
                            })),
                            projection: projection(catalog, &p, "out")?,
                            norm2: AffineWeights::take(
                                catalog,
                                &format!("{p}.layer_norm2"),
                                hidden,
                            )?,
                            fc1: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.fc1"),
                                [mlp, hidden],
                                &[mlp_usize, hidden_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                            fc2: BiasedWeight::take(
                                catalog,
                                &format!("{p}.mlp.fc2"),
                                [hidden, mlp],
                                &[hidden_usize, mlp_usize],
                                LinearBiasMode::BeforeOutputRound,
                            )?,
                        });
                    }
                    let p = "model.vision_tower.vit_merger";
                    let window = WindowMergerWeights {
                        q: projection(catalog, p, "q")?,
                        k: projection(catalog, p, "k")?,
                        v: projection(catalog, p, "v")?,
                        projection: projection(catalog, p, "out")?,
                        norm1: AffineWeights::take(catalog, &format!("{p}.layer_norm1"), hidden)?,
                        pre_norm: AffineWeights::take(
                            catalog,
                            &format!("{p}.pre_norm"),
                            geometry.spec.merger_fc1,
                        )?,
                        fc1: BiasedWeight::take(
                            catalog,
                            &format!("{p}.linear_1"),
                            [merge * merge * mlp, geometry.spec.merger_fc1],
                            &[window_width, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                        fc2: BiasedWeight::take(
                            catalog,
                            &format!("{p}.linear_2"),
                            [hidden, merge * merge * mlp],
                            &[hidden_usize, window_width],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                    };
                    let m = "model.merger.mlp.0";
                    let merger = MergerWeights {
                        norm: AffineWeights::take(
                            catalog,
                            &format!("{m}.pre_norm"),
                            geometry.spec.merger_fc1,
                        )?,
                        fc1: BiasedWeight::take(
                            catalog,
                            &format!("{m}.linear_1"),
                            [geometry.spec.merger_fc1, geometry.spec.merger_fc1],
                            &[fc1_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                        fc2: BiasedWeight::take(
                            catalog,
                            &format!("{m}.linear_2"),
                            [geometry.output(), geometry.spec.merger_fc1],
                            &[output_usize, fc1_usize],
                            LinearBiasMode::BeforeOutputRound,
                        )?,
                    };
                    let expected = 2 + 1 + 2 + depth as usize * 16 + 16 + 6;
                    (
                        patch,
                        position,
                        post_norm,
                        blocks,
                        Some(window),
                        merger,
                        Vec::new(),
                        expected,
                    )
                }
                Architecture::Llama
                | Architecture::Qwen3
                | Architecture::Flint
                | Architecture::Glm5Next
                | Architecture::LoopVl
                | Architecture::Gemma4
                | Architecture::EmbeddingGemma2
                | Architecture::Clover
                | Architecture::DiffusionGemma => {
                    bail!("vision configuration requires a multimodal architecture")
                }
                Architecture::DeepseekV41 => {
                    bail!("DeepSeek-V4.1 vision execution is not bound yet")
                }
            };
        ensure!(
            before.checked_sub(catalog.tensors.len()) == Some(expected),
            "incomplete vision weight binding"
        );
        Ok(Self {
            patch,
            position,
            post_norm,
            blocks,
            window,
            merger,
            deepstack,
        })
    }
}

pub(super) enum VisionRuntime {
    LayerNorm(Box<LayerNormTower>),
    Axial(Box<AxialTower>),
    Unified(Box<UnifiedTower>),
}

pub(super) enum VisionRequest {
    LayerNorm(Box<LayerNormRequest>),
    Axial(Box<AxialRequest>),
    Unified(Box<UnifiedRequest>),
}

impl VisionRuntime {
    pub(super) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        capacity: usize,
        trace: bool,
    ) -> Result<usize> {
        if model.vision.as_ref().is_some_and(|v| v.unified.is_some()) {
            let plan = input.validate(model, capacity)?;
            let v = model
                .vision
                .as_ref()
                .context("vision configuration missing")?;
            return UnifiedTower::request_bytes(v, &plan);
        }
        if model.vision.as_ref().is_some_and(|v| v.axial.is_some()) {
            AxialTower::request_bytes(
                model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?,
                input,
                &input.validate(model, capacity)?,
            )
        } else {
            LayerNormTower::request_bytes(model, input, capacity, trace)
        }
    }

    pub(super) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        if model.vision.as_ref().is_some_and(|v| v.unified.is_some()) {
            return Ok(Self::Unified(Box::new(UnifiedTower::from_catalog(
                model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?,
                catalog,
                device,
                common,
            )?)));
        }
        if model.vision.as_ref().is_some_and(|v| v.axial.is_some()) {
            let (tower, projection) =
                if model.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                    ("vision_tower", "embed_vision.embedding_projection.weight")
                } else {
                    (
                        "model.vision_tower",
                        "model.embed_vision.embedding_projection.weight",
                    )
                };
            Ok(Self::Axial(Box::new(AxialTower::from_catalog(
                model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?,
                catalog,
                device,
                common,
                tower,
                projection,
            )?)))
        } else {
            Ok(Self::LayerNorm(Box::new(LayerNormTower::from_catalog(
                model, catalog, device, common,
            )?)))
        }
    }

    pub(super) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
        trace: bool,
    ) -> Result<VisionRequest> {
        match self {
            Self::LayerNorm(tower) => Ok(VisionRequest::LayerNorm(Box::new(
                tower.prepare(device, blas, input, positions, reserve, trace)?,
            ))),
            Self::Axial(tower) => Ok(VisionRequest::Axial(Box::new(
                tower.prepare(device, blas, input, positions, reserve)?,
            ))),
            Self::Unified(tower) => Ok(VisionRequest::Unified(Box::new(
                tower.prepare(device, blas, input, positions)?,
            ))),
        }
    }

    pub(super) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: VisionRequest,
        trace: Option<&mut crate::trace::Trace>,
    ) -> Result<EncodedImages> {
        match (self, request) {
            (Self::LayerNorm(tower), VisionRequest::LayerNorm(request)) => {
                tower.encode(stream, blas, *request, trace)
            }
            (Self::Axial(tower), VisionRequest::Axial(request)) => {
                tower.encode(stream, blas, *request, trace)
            }
            (Self::Unified(tower), VisionRequest::Unified(request)) => {
                tower.encode(stream, blas, *request, trace)
            }
            _ => bail!("vision request belongs to a different tower"),
        }
    }
}

pub(super) struct UnifiedTower {
    vision: crate::model_spec::VisionConfig,
    norms: [AffineWeights; 3],
    patch: BiasedWeight,
    position: CudaSlice<bf16>,
    projection: CudaSlice<bf16>,
    ones: CudaSlice<bf16>,
    cast: CudaFunction,
    axis: CudaFunction,
    common: CommonOpsRef,
    io: Arc<VisionIo>,
}

pub(super) struct UnifiedRequest {
    positions: PositionPlan,
    pixels: CudaSlice<f32>,
    patches: CudaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    norm: CudaSlice<bf16>,
    projected: Option<CudaSlice<bf16>>,
    features: CudaSlice<bf16>,
    meta: CudaSlice<i32>,
}

impl UnifiedTower {
    fn from_catalog(
        vision: &crate::model_spec::VisionConfig,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        vision.validate(Architecture::Gemma4)?;
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "UnifiedTower requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        ensure!(
            vision.unified.is_some(),
            "unified vision configuration missing"
        );
        let h = vision.hidden;
        let patch = u32::try_from(vision.patch_elements(Architecture::Gemma4)?)?;
        let module = cubin::module(&device.ctx, "vision_ops")?;
        Ok(Self {
            vision: vision.clone(),
            norms: [
                AffineWeights::take(catalog, "model.vision_embedder.patch_ln1", patch)?,
                AffineWeights::take(catalog, "model.vision_embedder.patch_ln2", h)?,
                AffineWeights::take(catalog, "model.vision_embedder.pos_norm", h)?,
            ],
            patch: BiasedWeight::take(
                catalog,
                "model.vision_embedder.patch_dense",
                [h, patch],
                &[h as usize, patch as usize],
                LinearBiasMode::BeforeOutputRound,
            )?,
            position: catalog.take_bf16(
                "model.vision_embedder.pos_embedding",
                &[vision.position_side as usize, 2, h as usize],
            )?,
            projection: catalog.take_bf16(
                "model.embed_vision.embedding_projection.weight",
                &[vision.output as usize, h as usize],
            )?,
            ones: device.stream.clone_htod(&vec![bf16::ONE; h as usize])?,
            cast: module.load_function("vision_affine_cast_bf16")?,
            axis: module.load_function("vision_axis_position_add_bf16")?,
            common,
            io: Arc::new(VisionIo::new(device, vision.output)?),
        })
    }

    fn request_bytes(
        vision: &crate::model_spec::VisionConfig,
        plan: &PositionPlan,
    ) -> Result<usize> {
        let rows = plan.patch_rows() as u128;
        let patch = vision.patch_elements(Architecture::Gemma4)? as u128;
        let h = u128::from(vision.hidden);
        let projected = if plan.audio_slots().is_empty() {
            0
        } else {
            2 * rows * u128::from(vision.output)
        };
        usize::try_from(
            rows * (6 * patch + 4 * h)
                + projected
                + 2 * plan.feature_rows() as u128 * u128::from(vision.output)
                + 32,
        )
        .context("unified vision workspace exceeds host indexing")
    }

    fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
    ) -> Result<UnifiedRequest> {
        let rows = u32::try_from(positions.patch_rows())?;
        let h = self.vision.hidden;
        let patch = self.vision.patch_elements(Architecture::Gemma4)?;
        self.patch.prepare(&device.stream, blas, rows)?;
        blas.prepare_request_fixed(rows, self.vision.output, h)?;
        let s = &device.stream;
        Ok(UnifiedRequest {
            projected: if positions.audio_slots().is_empty() {
                None
            } else {
                Some(s.alloc_zeros(rows as usize * self.vision.output as usize)?)
            },
            features: s.alloc_zeros(positions.feature_rows() * self.vision.output as usize)?,
            positions,
            pixels: s.clone_htod(input.pixel_values)?,
            patches: s.alloc_zeros(rows as usize * patch)?,
            hidden: s.alloc_zeros(rows as usize * h as usize)?,
            norm: s.alloc_zeros(rows as usize * h as usize)?,
            meta: s.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 0, 0, 0, 0])?,
        })
    }

    fn layer_norm(
        &self,
        stream: &Arc<CudaStream>,
        data: &CudaSlice<bf16>,
        rows: u32,
        index: usize,
    ) -> Result<()> {
        let width = u32::try_from(self.norms[index].weight.len())?;
        self.common.norm.layer_norm(
            stream,
            dense(data, stream, [rows, 1, width])?,
            dense(&self.norms[index].weight, stream, [width])?,
            dense(&self.norms[index].bias, stream, [width])?,
            &mut TensorMut(dense(data, stream, [rows, 1, width])?),
            1e-5,
        )
    }

    fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: UnifiedRequest,
        mut trace: Option<&mut crate::trace::Trace>,
    ) -> Result<EncodedImages> {
        use crate::backend::cuda::contracts::{RowDomain, SeqRef};
        let launched = (|| -> Result<()> {
            let rows = u32::try_from(request.positions.patch_rows())?;
            let h = self.vision.hidden;
            let patch = self.patch.shape[1];
            let count = u64::from(rows) * u64::from(patch);
            unsafe {
                stream
                    .launch_builder(&self.cast)
                    .arg(&request.pixels)
                    .arg(&request.patches)
                    .arg(&count)
                    .arg(&0.0f32)
                    .arg(&1.0f32)
                    .launch(flat(count as usize))?;
            }
            self.layer_norm(stream, &request.patches, rows, 0)?;
            record(
                &mut trace,
                stream,
                "vision.patch_ln1",
                &request.patches,
                patch,
                rows,
            )?;
            self.patch.run(
                stream,
                blas,
                dense(&request.patches, stream, [rows, patch])?,
                &mut TensorMut(dense(&request.hidden, stream, [rows, h])?),
            )?;
            record(
                &mut trace,
                stream,
                "vision.patch_dense",
                &request.hidden,
                h,
                rows,
            )?;
            self.layer_norm(stream, &request.hidden, rows, 1)?;
            record(
                &mut trace,
                stream,
                "vision.patch_ln2",
                &request.hidden,
                h,
                rows,
            )?;
            for slot in request.positions.slots() {
                let offset = slot.patches.start * h as usize;
                let end = slot.patches.end * h as usize;
                unsafe {
                    stream
                        .launch_builder(&self.axis)
                        .arg(&request.hidden.slice(offset..end))
                        .arg(&self.position)
                        .arg(&request.hidden.slice(offset..end))
                        .arg(&slot.grid.h)
                        .arg(&slot.grid.w)
                        .arg(&h)
                        .arg(&self.vision.position_side)
                        .arg(&u64::from(h))
                        .arg(&(2 * u64::from(h)))
                        .launch(flat(slot.patches.len() * h as usize))?;
                }
            }
            record(
                &mut trace,
                stream,
                "vision.position",
                &request.hidden,
                h,
                rows,
            )?;
            self.layer_norm(stream, &request.hidden, rows, 2)?;
            record(
                &mut trace,
                stream,
                "vision.pos_norm",
                &request.hidden,
                h,
                rows,
            )?;
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: request.meta.device_ptr(stream).0,
                },
                row_base: 0,
                row_capacity: rows,
            };
            self.common.norm.rms_with(
                stream,
                domain,
                dense(&request.hidden, stream, [rows, 1, h])?,
                dense(&self.ones, stream, [h])?,
                &mut TensorMut(dense(&request.norm, stream, [rows, 1, h])?),
                RmsOptions {
                    mode: RmsMode::Unrounded,
                    eps: self
                        .vision
                        .unified
                        .as_ref()
                        .context("unified config missing")?
                        .rms_eps,
                },
            )?;
            record(&mut trace, stream, "vision.rms", &request.norm, h, rows)?;
            let output = request.projected.as_ref().unwrap_or(&request.features);
            blas.linear_typed(
                crate::op_contract::ExecutionPhase::Prefill,
                LinearWeightRef::Bf16(dense(&self.projection, stream, [self.vision.output, h])?),
                dense(&request.norm, stream, [rows, h])?,
                &mut TensorMut(dense_at(output, stream, [rows, self.vision.output], 0)?),
            )?;
            record(
                &mut trace,
                stream,
                "vision.features",
                output,
                self.vision.output,
                rows,
            )?;
            if request.projected.is_some() {
                for slot in request.positions.slots() {
                    self.io.splice(
                        stream,
                        dense(output, stream, [rows, self.vision.output])?,
                        &mut TensorMut(dense(
                            &request.features,
                            stream,
                            [
                                u32::try_from(request.positions.feature_rows())?,
                                self.vision.output,
                            ],
                        )?),
                        &SpliceRange {
                            chunk_rows: slot.features.clone(),
                            feature_rows: slot.patches.clone(),
                        },
                    )?;
                }
            }
            Ok(())
        })();
        // All request allocations outlive asynchronous work, including the error path.
        let synchronized = stream.synchronize();
        launched?;
        synchronized?;
        EncodedImages::new(request.positions, request.features, self.io.clone())
    }
}

pub(super) struct LayerNormTower {
    model: ModelSpec,
    geometry: VisionGeometry,
    weights: VisionWeights,
    io: Arc<VisionIo>,
    common: CommonOpsRef,
}

pub(super) struct VisionPrefix {
    positions: PositionPlan,
    pixels: CudaSlice<f32>,
    packed: CudaSlice<bf16>,
    patch_output: CudaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    /// Q38: four corner indices `[4, rows]`; MiniCPM: one learned-table id per row.
    indices: CudaSlice<i32>,
    bilinear: Option<BilinearTables>,
}

/// Q38 bilinear position tables and their interpolation trace buffer.
struct BilinearTables {
    coefficients: CudaSlice<f32>,
    values: Option<CudaSlice<f32>>,
}

impl BilinearTables {
    fn new(
        stream: &Arc<CudaStream>,
        coefficients: &[f32],
        elements: usize,
        trace: bool,
    ) -> Result<Self> {
        Ok(Self {
            coefficients: stream.clone_htod(coefficients)?,
            values: trace.then(|| stream.alloc_zeros(elements)).transpose()?,
        })
    }

    fn trace_values(&self) -> Result<&CudaSlice<f32>> {
        self.values
            .as_ref()
            .context("pos_embeds trace buffer missing")
    }
}

pub(super) struct LayerNormRequest {
    prefix: VisionPrefix,
    packing: PatchPacking,
    norm: CudaSlice<bf16>,
    projections: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    core: CudaSlice<bf16>,
    delta: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
    scratch: CudaSlice<u8>,
    attention: VisionAttnPlan,
    down: Option<DownTower>,
    merger: VisionMergerPlan,
    /// One plan and `[features, output]` buffer per deepstack tap.
    deepstack: Vec<(VisionMergerPlan, CudaSlice<bf16>)>,
}

/// Stages that exist only when an insert merger divides the tower in two row extents.
pub(super) struct DownTower {
    packing: PatchPacking,
    window_packing: PatchPacking,
    attention: VisionAttnPlan,
    window: VisionAttnPlan,
    /// `[tower_rows, hidden]` tower output after the insert.
    hidden: CudaSlice<bf16>,
    /// `[rows, hidden]` patch rows in window order, carrying the window-attention residual.
    gathered: CudaSlice<bf16>,
    /// `[tower_rows, hidden]` mean of each window's four rows.
    mean: CudaSlice<bf16>,
    /// `[rows]` source patch row of each window-ordered row.
    window_indices: CudaSlice<i32>,
    /// `[tower_rows]` source tower row of each merger-group row (4 per output row).
    merge_indices: CudaSlice<i32>,
    /// `[tower_rows, hidden]` post-layernorm rows gathered into merger groups.
    grouped: CudaSlice<bf16>,
}

/// Attention packings of one request: the patch tower, and the post-insert and window stages when
/// the model has an insert merger.
struct VisionPackings {
    tower: PatchPacking,
    down: Option<PatchPacking>,
    window: Option<PatchPacking>,
}

impl VisionPackings {
    fn new(geometry: &VisionGeometry, grids: &[ImageGrid]) -> Result<Self> {
        let tower = PatchPacking::build(
            &grids
                .iter()
                .map(|g| PatchGrid { h: g.h, w: g.w })
                .collect::<Vec<_>>(),
        )?;
        if geometry.insert_layer.is_none() {
            return Ok(Self {
                tower,
                down: None,
                window: None,
            });
        }
        let merge = geometry.spec.merge;
        ensure!(
            geometry.insert_scale == merge * merge,
            "unsupported insert downsample: {}",
            geometry.insert_scale
        );
        let down = PatchPacking::build(
            &grids
                .iter()
                .map(|g| PatchGrid {
                    h: g.h / merge,
                    w: g.w / merge,
                })
                .collect::<Vec<_>>(),
        )?;
        ensure!(
            down.real_rows() * merge * merge == tower.real_rows(),
            "insert merger row count mismatch"
        );
        let mut windows = 0usize;
        for g in grids {
            ensure!(
                g.h.is_multiple_of(merge * merge) && g.w.is_multiple_of(merge * merge),
                "vision patch grid {}x{} is not divisible by {}",
                g.h,
                g.w,
                merge * merge
            );
            windows += (g.h / merge) as usize * (g.w / merge) as usize;
        }
        let window = PatchPacking::windows(windows)?;
        ensure!(
            window.real_rows() == tower.real_rows(),
            "window packing row count mismatch"
        );
        Ok(Self {
            tower,
            down: Some(down),
            window: Some(window),
        })
    }

    fn v_rows(&self) -> u32 {
        let mut rows = self.tower.padded_rows();
        for packing in [self.down.as_ref(), self.window.as_ref()]
            .into_iter()
            .flatten()
        {
            rows = rows.max(packing.padded_rows());
        }
        rows
    }
}

fn tower_bytes(
    geometry: &VisionGeometry,
    packings: &VisionPackings,
    trace: bool,
) -> Result<(usize, usize)> {
    let packing = &packings.tower;
    let rows = packing.real_rows() as usize;
    let spec = geometry.spec;
    let hidden = geometry.hidden() as usize;
    let output = geometry.output() as usize;
    let merge = spec.merge as usize;
    let mut attention = 0u64;
    for candidate in [
        Some(packing),
        packings.down.as_ref(),
        packings.window.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        let workspace = VisionAttnOps::workspace(&spec, candidate)?;
        ensure!(
            workspace.alignment == 256,
            "vision attention scratch alignment mismatch"
        );
        attention = attention.max(workspace.bytes);
    }
    let tower_rows = rows / geometry.insert_scale as usize;
    let merger = VisionMergerOps::workspace(&spec, u32::try_from(tower_rows)?)?;
    ensure!(
        merger.alignment == 256,
        "vision merger scratch alignment mismatch"
    );
    let scratch = usize::try_from(attention.max(merger.bytes))?;
    let output_rows = tower_rows / (merge * merge);
    let extra_rows = if packings.down.is_some() {
        3 * tower_rows
    } else {
        0
    };
    let gathered = usize::from(packings.down.is_some());
    let work_slots = 4 + usize::from(geometry.spec.rope) + gathered;
    let payload = [
        prefix_bytes(rows, geometry, trace)?,
        geometry
            .projection_words(rows)?
            .checked_mul(size_of::<bf16>())
            .context("vision projection byte overflow")?,
        rows.checked_mul(work_slots * hidden * 2)
            .context("tower work overflow")?,
        (packings.v_rows() as usize)
            .checked_mul(hidden * 2)
            .context("padded V overflow")?,
        extra_rows
            .checked_mul(hidden * 2)
            .context("insert buffer overflow")?,
        output_rows
            .checked_mul(output * 2 * (1 + geometry.deepstack.map_or(0, |taps| taps.len())))
            .context("merger output overflow")?,
        packing
            .images()
            .checked_mul(16)
            .and_then(|n| n.checked_add(8))
            .context("packing tables overflow")?,
        scratch,
    ]
    .into_iter()
    .try_fold(0usize, |sum, n| {
        sum.checked_add(n).context("vision allocation overflow")
    })?;
    Ok((payload, scratch))
}

pub(super) fn record(
    trace: &mut Option<&mut crate::trace::Trace>,
    stream: &Arc<CudaStream>,
    name: &str,
    buffer: &CudaSlice<bf16>,
    width: u32,
    rows: u32,
) -> Result<()> {
    if let Some(t) = trace.as_deref_mut() {
        let mut values = stream.clone_dtoh(buffer)?;
        let count = rows as usize * width as usize;
        ensure!(
            count <= values.len() && buffer.len().is_multiple_of(width as usize),
            "trace extent exceeds its buffer"
        );
        values.truncate(count);
        t.add(
            name.into(),
            vec![rows as usize, width as usize],
            values.into_iter().map(bf16::to_f32).collect(),
        )?;
    }
    Ok(())
}

fn check_vision_budget(bytes: usize, free: usize, reserve: usize) -> Result<()> {
    ensure!(
        free.checked_sub(reserve).is_some_and(|n| bytes <= n),
        "vision request exceeds memory budget: required={bytes} free={free} reserve={reserve}"
    );
    Ok(())
}

fn prefix_bytes(rows: usize, geometry: &VisionGeometry, trace: bool) -> Result<usize> {
    ensure!(rows > 0, "empty vision prefix");
    let hidden_bytes = if geometry.insert_layer.is_none() && !trace {
        4
    } else {
        8
    };
    let projection_bytes = if cfg!(feature = "rocm") { 4 } else { 0 };
    rows.checked_mul(
        geometry.patch as usize * 6
            + geometry.hidden() as usize * (hidden_bytes + projection_bytes)
            + 4 * 8,
    )
    .context("vision prefix byte overflow")
}

/// One stage's split-QKV pack: the projection planes, the head-major destinations and the packing.
struct SplitStage<'a> {
    inputs: [Tensor<bf16, 2>; 3],
    packing: &'a PatchPacking,
    rows: u32,
    padded: u32,
    q: &'a Tensor<bf16, 3>,
    k_out: u64,
    v: &'a Tensor<bf16, 3>,
}

/// One tower pass over a fixed row extent: the patch rows before an insert merger, the merged rows after.
struct BlockStage<'a> {
    rows: u32,
    padded: u32,
    packing: &'a PatchPacking,
    attention: &'a VisionAttnPlan,
    /// Residual stream the blocks read and write.
    hidden: &'a CudaSlice<bf16>,
}

struct BlockBuffers<'a> {
    norm: &'a CudaSlice<bf16>,
    qkv: &'a CudaSlice<bf16>,
    mlp: &'a CudaSlice<bf16>,
    q: &'a CudaSlice<bf16>,
    k: &'a CudaSlice<bf16>,
    v: &'a CudaSlice<bf16>,
    core: &'a CudaSlice<bf16>,
    delta: &'a CudaSlice<bf16>,
}

impl LayerNormRequest {
    fn block_buffers(&self) -> BlockBuffers<'_> {
        BlockBuffers {
            norm: &self.norm,
            qkv: &self.projections,
            mlp: &self.projections,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            core: &self.core,
            delta: &self.delta,
        }
    }
}

struct BlockRun<'a> {
    stage: &'a BlockStage<'a>,
    buffers: &'a BlockBuffers<'a>,
    scratch: Scratch,
    block: &'a BlockWeights,
    index: usize,
}

impl LayerNormTower {
    /// Moves every deepstack tap one encoder block later.
    #[cfg(test)]
    pub(super) fn shift_deepstack_taps(&mut self) -> Result<()> {
        let taps = self
            .geometry
            .deepstack
            .as_mut()
            .context("tower has no deepstack taps")?;
        for tap in taps {
            *tap += 1;
        }
        Ok(())
    }
    pub(super) fn request_bytes(
        model: &ModelSpec,
        input: &MultimodalInput<'_>,
        capacity: usize,
        trace: bool,
    ) -> Result<usize> {
        input.validate(model, capacity)?;
        let geometry = VisionGeometry::from_model(model)?;
        let packings = VisionPackings::new(&geometry, input.grids)?;
        Ok(tower_bytes(&geometry, &packings, trace)?.0)
    }
    pub(super) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
        trace: bool,
    ) -> Result<LayerNormRequest> {
        let packings = VisionPackings::new(&self.geometry, input.grids)?;
        let packing = packings.tower.clone();
        ensure!(
            packing.real_rows() as usize == positions.patch_rows(),
            "patch packing/input mismatch"
        );
        let (bytes, scratch_bytes) = tower_bytes(&self.geometry, &packings, trace)?;
        let (free, _) = device.ctx.mem_get_info()?;
        check_vision_budget(bytes, free, reserve)?;
        let rows = packing.real_rows();
        let padded = packing.padded_rows();
        let geometry = self.geometry;
        let spec = geometry.spec;
        let hidden = geometry.hidden();
        let output = geometry.output();
        let merge = spec.merge;
        let tower_rows = rows / geometry.insert_scale;
        let s = &device.stream;
        let prefix = self.prepare_prefix(device, blas, input, positions, reserve, trace)?;
        let vrows = packings.v_rows();
        let norm = s.alloc_zeros(rows as usize * hidden as usize)?;
        let projections = s.alloc_zeros(geometry.projection_words(rows as usize)?)?;
        let q = s.alloc_zeros(rows as usize * hidden as usize)?;
        let k = s.alloc_zeros(if spec.rope {
            rows as usize * hidden as usize
        } else {
            0
        })?;
        let k_buf = if spec.rope { &k } else { &q };
        let v = s.alloc_zeros(vrows as usize * hidden as usize)?;
        let core = s.alloc_zeros(rows as usize * hidden as usize)?;
        let delta = s.alloc_zeros(rows as usize * hidden as usize)?;
        let features =
            s.alloc_zeros(tower_rows as usize / (merge * merge) as usize * output as usize)?;
        let scratch = s.alloc_zeros(scratch_bytes)?;
        for (index, block) in self.weights.blocks.iter().enumerate() {
            let stage_rows = match self.geometry.insert_layer {
                Some(insert) if index as u32 > insert => tower_rows,
                _ => rows,
            };
            match &block.qkv {
                QkvWeights::Fused(weight) => weight.prepare(s, blas, stage_rows)?,
                QkvWeights::Split(split) => {
                    for weight in [&split.q, &split.k, &split.v] {
                        weight.prepare(s, blas, stage_rows)?;
                    }
                }
            }
            for weight in [&block.projection, &block.fc1, &block.fc2] {
                weight.prepare(s, blas, stage_rows)?;
            }
        }
        let attention = VisionAttnOps::prepare(
            device,
            &spec,
            &packings.tower,
            VisionAttnBindings {
                q_in: dense(&q, s, [spec.hq, rows, spec.d])?,
                k_in: dense(k_buf, s, [spec.hq, rows, spec.d])?,
                v: stage_view(&v, s, [spec.hq, packing.padded_rows(), spec.d])?,
                o: TensorMut(dense(&core, s, [rows, spec.hq, spec.d])?),
            },
        )?;
        let down = match (
            packings.down.as_ref(),
            packings.window.as_ref(),
            self.weights.window.as_ref(),
        ) {
            (Some(down_packing), Some(window_packing), Some(window_weights)) => {
                let gathered = s.alloc_zeros(rows as usize * hidden as usize)?;
                let down_hidden = s.alloc_zeros(tower_rows as usize * hidden as usize)?;
                let mean = s.alloc_zeros(tower_rows as usize * hidden as usize)?;
                let down_attention = VisionAttnOps::prepare(
                    device,
                    &spec,
                    down_packing,
                    VisionAttnBindings {
                        q_in: stage_view(&q, s, [spec.hq, tower_rows, spec.d])?,
                        k_in: stage_view(k_buf, s, [spec.hq, tower_rows, spec.d])?,
                        v: stage_view(&v, s, [spec.hq, down_packing.padded_rows(), spec.d])?,
                        o: TensorMut(stage_view(&core, s, [tower_rows, spec.hq, spec.d])?),
                    },
                )?;
                let window_attention = VisionAttnOps::prepare(
                    device,
                    &spec,
                    window_packing,
                    VisionAttnBindings {
                        q_in: dense(&q, s, [spec.hq, rows, spec.d])?,
                        k_in: dense(k_buf, s, [spec.hq, rows, spec.d])?,
                        v: stage_view(&v, s, [spec.hq, window_packing.padded_rows(), spec.d])?,
                        o: TensorMut(dense(&core, s, [rows, spec.hq, spec.d])?),
                    },
                )?;
                for weight in [
                    &window_weights.q,
                    &window_weights.k,
                    &window_weights.v,
                    &window_weights.projection,
                ] {
                    weight.prepare(s, blas, rows)?;
                }
                for weight in [&window_weights.fc1, &window_weights.fc2] {
                    weight.prepare(s, blas, tower_rows)?;
                }
                let gather = crate::vision_input::window_gather(input.grids, merge)?;
                ensure!(
                    gather.indices.len() == rows as usize
                        && gather.cu_seqlens == window_packing.cu_seqlens().to_vec(),
                    "window gather and packing disagree"
                );
                let window_indices: Vec<i32> = gather
                    .indices
                    .iter()
                    .map(|&row| i32::try_from(row).context("window index exceeds i32"))
                    .collect::<Result<_>>()?;
                let window_indices = s.clone_htod(&window_indices)?;
                let row_grids: Vec<(u32, u32)> = input
                    .grids
                    .iter()
                    .map(|g| (g.h / merge, g.w / merge))
                    .collect();
                let groups = crate::vision_input::merge_groups(&row_grids, merge)?;
                ensure!(
                    groups.len() == tower_rows as usize,
                    "merger group map extent mismatch"
                );
                let merge_indices: Vec<i32> = groups
                    .iter()
                    .map(|&row| i32::try_from(row).context("merger group row exceeds i32"))
                    .collect::<Result<_>>()?;
                let merge_indices = s.clone_htod(&merge_indices)?;
                let grouped = s.alloc_zeros(tower_rows as usize * hidden as usize)?;
                Some(DownTower {
                    packing: down_packing.clone(),
                    window_packing: window_packing.clone(),
                    attention: down_attention,
                    window: window_attention,
                    hidden: down_hidden,
                    gathered,
                    mean,
                    window_indices,
                    merge_indices,
                    grouped,
                })
            }
            (None, None, None) => None,
            _ => bail!("insert merger packings and weights disagree"),
        };
        let m = &self.weights.merger;
        let merger_input = match down.as_ref() {
            Some(tower) => &tower.grouped,
            None => &prefix.hidden,
        };
        let norm_width = match spec.merger_norm {
            crate::backend::cuda::vision::MergerNorm::PerPatch => hidden,
            crate::backend::cuda::vision::MergerNorm::Grouped => spec.merger_fc1,
        };
        let merger = VisionMergerOps::prepare(
            &spec,
            VisionMergerBindings {
                x: stage_view(merger_input, s, [tower_rows, hidden])?,
                norm_w: dense(&m.norm.weight, s, [norm_width])?,
                norm_b: dense(&m.norm.bias, s, [norm_width])?,
                fc1_w: dense(&m.fc1.weight, s, m.fc1.shape)?,
                fc1_b: dense(&m.fc1.bias, s, [spec.merger_fc1])?,
                fc2_w: dense(&m.fc2.weight, s, m.fc2.shape)?,
                fc2_b: dense(&m.fc2.bias, s, [output])?,
                out: TensorMut(dense(&features, s, [tower_rows / (merge * merge), output])?),
            },
            self.common.clone(),
            blas,
        )?;
        ensure!(
            down.is_none() || self.weights.deepstack.is_empty(),
            "deepstack taps with an insert merger are not bound"
        );
        let grouped = crate::backend::cuda::vision::VisionSpec {
            merger_norm: crate::backend::cuda::vision::MergerNorm::Grouped,
            ..spec
        };
        let deepstack = self
            .weights
            .deepstack
            .iter()
            .map(|m| {
                let out = s.alloc_zeros(
                    tower_rows as usize / (merge * merge) as usize * output as usize,
                )?;
                let plan = VisionMergerOps::prepare(
                    &grouped,
                    VisionMergerBindings {
                        x: stage_view(&prefix.hidden, s, [tower_rows, hidden])?,
                        norm_w: dense(&m.norm.weight, s, [spec.merger_fc1])?,
                        norm_b: dense(&m.norm.bias, s, [spec.merger_fc1])?,
                        fc1_w: dense(&m.fc1.weight, s, m.fc1.shape)?,
                        fc1_b: dense(&m.fc1.bias, s, [spec.merger_fc1])?,
                        fc2_w: dense(&m.fc2.weight, s, m.fc2.shape)?,
                        fc2_b: dense(&m.fc2.bias, s, [output])?,
                        out: TensorMut(dense(&out, s, [tower_rows / (merge * merge), output])?),
                    },
                    self.common.clone(),
                    blas,
                )?;
                Ok((plan, out))
            })
            .collect::<Result<Vec<_>>>()?;
        s.synchronize()?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"vision_memory_plan": {
                    "rows":rows,"padded_rows":padded,"images":packing.images(),
                    "payload_bytes":bytes,"operator_scratch_bytes":scratch_bytes,"free_bytes":free,"reserve_bytes":reserve
                }})
            );
        }
        Ok(LayerNormRequest {
            prefix,
            packing,
            norm,
            projections,
            q,
            k,
            v,
            core,
            delta,
            features,
            scratch,
            attention,
            down,
            merger,
            deepstack,
        })
    }

    pub(super) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        mut request: LayerNormRequest,
        mut trace: Option<&mut crate::trace::Trace>,
    ) -> Result<EncodedImages> {
        let launched = (|| -> Result<()> {
            self.run_prefix(stream, blas, &mut request.prefix, trace.is_some())?;
            let geometry = self.geometry;
            let spec = geometry.spec;
            let width = geometry.hidden();
            let rows = request.packing.real_rows();
            let tower_rows = rows / geometry.insert_scale;
            for (name, buffer, record_width, record_rows) in [
                (
                    "pixel_values_bf16",
                    &request.prefix.packed,
                    geometry.patch,
                    rows,
                ),
                (
                    "after_patch_embed",
                    &request.prefix.patch_output,
                    width,
                    rows,
                ),
                ("after_pos_add", &request.prefix.hidden, width, rows),
            ] {
                record(&mut trace, stream, name, buffer, record_width, record_rows)?;
            }
            if let (Some(t), Some(bilinear)) =
                (trace.as_deref_mut(), request.prefix.bilinear.as_ref())
            {
                t.add(
                    "pos_embeds".into(),
                    vec![rows as usize, width as usize],
                    stream.clone_dtoh(bilinear.trace_values()?)?,
                )?;
            }
            let (scratch_ptr, _hold) = request.scratch.device_ptr(stream);
            let scratch = || Scratch {
                ptr: scratch_ptr,
                bytes: request.scratch.len() as u64,
            };
            let buffers = request.block_buffers();
            let mut stage = BlockStage {
                rows,
                padded: request.packing.padded_rows(),
                packing: &request.packing,
                attention: &request.attention,
                hidden: &request.prefix.hidden,
            };
            for (index, block) in self.weights.blocks.iter().enumerate() {
                if let (Some(tower), Some(insert)) = (request.down.as_ref(), geometry.insert_layer)
                    && index == insert as usize + 1
                {
                    stage = BlockStage {
                        rows: tower_rows,
                        padded: tower.packing.padded_rows(),
                        packing: &tower.packing,
                        attention: &tower.attention,
                        hidden: &tower.hidden,
                    };
                }
                self.run_block(
                    stream,
                    blas,
                    BlockRun {
                        stage: &stage,
                        buffers: &buffers,
                        scratch: scratch(),
                        block,
                        index,
                    },
                    &mut trace,
                )?;
                if let Some(k) = geometry
                    .deepstack
                    .and_then(|taps| taps.iter().position(|&tap| tap as usize == index))
                {
                    let (plan, out) = request
                        .deepstack
                        .get(k)
                        .context("deepstack merger missing")?;
                    VisionMergerOps::run(plan, stream, blas, scratch())?;
                    record(
                        &mut trace,
                        stream,
                        &format!("deepstack_{k}_out"),
                        out,
                        geometry.output(),
                        rows / (spec.merge * spec.merge),
                    )?;
                }
                if Some(index as u32) == geometry.insert_layer {
                    let insert = u32::try_from(index)?;
                    record(
                        &mut trace,
                        stream,
                        &format!("vision_layer_{insert:02}_out"),
                        stage.hidden,
                        width,
                        rows,
                    )?;
                    self.run_insert(stream, blas, &request, &buffers, scratch())?;
                    record(
                        &mut trace,
                        stream,
                        "vit_merger_out",
                        &request
                            .down
                            .as_ref()
                            .context("insert stage missing")?
                            .hidden,
                        width,
                        tower_rows,
                    )?;
                }
            }
            if request.down.is_some() {
                let post_norm = self
                    .weights
                    .post_norm
                    .as_ref()
                    .context("post tower norm missing")?;
                let tower = request.down.as_ref().context("insert stage missing")?;
                self.common.norm.layer_norm(
                    stream,
                    dense(&tower.hidden, stream, [tower_rows, 1, width])?,
                    dense(&post_norm.weight, stream, [width])?,
                    dense(&post_norm.bias, stream, [width])?,
                    &mut TensorMut(dense_at(&request.norm, stream, [tower_rows, 1, width], 0)?),
                    spec.ln_eps,
                )?;
                record(
                    &mut trace,
                    stream,
                    "vision_tower_out",
                    &request.norm,
                    width,
                    tower_rows,
                )?;
                self.io.row_gather(
                    stream,
                    dense_at(&request.norm, stream, [tower_rows, width], 0)?,
                    dense(&tower.merge_indices, stream, [tower_rows])?,
                    &mut TensorMut(dense(&tower.grouped, stream, [tower_rows, width])?),
                    tower_rows,
                    width,
                )?;
            }
            VisionMergerOps::run(&request.merger, stream, blas, scratch())?;
            record(
                &mut trace,
                stream,
                "merger_out",
                &request.features,
                geometry.output(),
                tower_rows / (spec.merge * spec.merge),
            )?;
            Ok(())
        })();
        // All request allocations outlive asynchronous work, including the error path.
        let synchronized = stream.synchronize();
        launched?;
        synchronized?;
        let encoded =
            EncodedImages::new(request.prefix.positions, request.features, self.io.clone())?;
        let encoded =
            encoded.with_deepstack(request.deepstack.into_iter().map(|(_, out)| out).collect())?;
        Ok(encoded)
    }

    fn run_block(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        run: BlockRun<'_>,
        trace: &mut Option<&mut crate::trace::Trace>,
    ) -> Result<()> {
        let stage = run.stage;
        let buffers = run.buffers;
        let block = run.block;
        let index = run.index;
        let geometry = self.geometry;
        let spec = geometry.spec;
        let width = geometry.hidden();
        let rows = stage.rows;
        let last = self.weights.blocks.len().saturating_sub(1);
        if index == last {
            record(trace, stream, "b25_out", stage.hidden, width, rows)?;
        }
        self.common.norm.layer_norm(
            stream,
            dense(stage.hidden, stream, [rows, 1, width])?,
            dense(&block.norm1.weight, stream, [width])?,
            dense(&block.norm1.bias, stream, [width])?,
            &mut TensorMut(stage_view(buffers.norm, stream, [rows, 1, width])?),
            spec.ln_eps,
        )?;
        if index == 0 || index == last {
            record(
                trace,
                stream,
                &format!("b{index}.norm1"),
                buffers.norm,
                width,
                rows,
            )?;
        }
        {
            let normed = stage_view(buffers.norm, stream, [rows, width])?;
            let q = stage_view(buffers.q, stream, [spec.hq, rows, spec.d])?;
            let v = stage_view(buffers.v, stream, [spec.hq, stage.padded, spec.d])?;
            match &block.qkv {
                QkvWeights::Fused(weight) => {
                    let k = stage_view(buffers.k, stream, [spec.hq, rows, spec.d])?;
                    weight.run(
                        stream,
                        blas,
                        normed,
                        &mut TensorMut(stage_view(buffers.qkv, stream, [rows, weight.shape[0]])?),
                    )?;
                    let input = stage_view(buffers.qkv, stream, [rows, weight.shape[0]])?;
                    let images = (0..stage.packing.images()).map(|image| {
                        let first = stage.packing.cu_seqlens()[image] as u32;
                        let n = stage.packing.cu_seqlens()[image + 1] as u32 - first;
                        [first, stage.packing.k_bases()[image] as u32, n]
                    });
                    self.io.pack_fused(stream, &input, [&q, &k, &v], images)?;
                }
                QkvWeights::Split(split) => {
                    let [q_out, k_out, v_out] =
                        split_projection_views(buffers.qkv, stream, rows, width)?;
                    split.q.run(stream, blas, normed, &mut TensorMut(q_out))?;
                    split.k.run(stream, blas, normed, &mut TensorMut(k_out))?;
                    split.v.run(stream, blas, normed, &mut TensorMut(v_out))?;
                    self.pack_split_stage(
                        stream,
                        SplitStage {
                            inputs: [q_out, k_out, v_out],
                            packing: stage.packing,
                            rows,
                            padded: stage.padded,
                            q: &q,
                            k_out: stage.attention.padded_key_ptr(&run.scratch),
                            v: &v,
                        },
                        &spec,
                    )?;
                }
            }
        }
        VisionAttnOps::run(stage.attention, stream, run.scratch)?;
        block.projection.run(
            stream,
            blas,
            stage_view(buffers.core, stream, [rows, width])?,
            &mut TensorMut(stage_view(buffers.delta, stream, [rows, width])?),
        )?;
        self.add_residual(
            stream,
            stage.hidden,
            buffers.delta,
            u64::from(rows) * u64::from(width),
        )?;
        self.common.norm.layer_norm(
            stream,
            dense(stage.hidden, stream, [rows, 1, width])?,
            dense(&block.norm2.weight, stream, [width])?,
            dense(&block.norm2.bias, stream, [width])?,
            &mut TensorMut(stage_view(buffers.norm, stream, [rows, 1, width])?),
            spec.ln_eps,
        )?;
        if index == 0 || index == last {
            record(
                trace,
                stream,
                &format!("b{index}.norm2"),
                buffers.norm,
                width,
                rows,
            )?;
        }
        block.fc1.run(
            stream,
            blas,
            stage_view(buffers.norm, stream, [rows, width])?,
            &mut TensorMut(stage_view(buffers.mlp, stream, [rows, geometry.mlp])?),
        )?;
        let mlp = stage_view(buffers.mlp, stream, [rows, 1, geometry.mlp])?;
        self.common
            .gate
            .gelu(stream, mlp, &mut TensorMut(mlp), GeluMode::Tanh)?;
        block.fc2.run(
            stream,
            blas,
            stage_view(buffers.mlp, stream, [rows, geometry.mlp])?,
            &mut TensorMut(stage_view(buffers.delta, stream, [rows, width])?),
        )?;
        self.add_residual(
            stream,
            stage.hidden,
            buffers.delta,
            u64::from(rows) * u64::from(width),
        )?;
        if index == 0 || index == last {
            record(
                trace,
                stream,
                &format!("block{index}_out"),
                stage.hidden,
                width,
                rows,
            )?;
        }
        Ok(())
    }

    /// Packs every image segment of one stage: three token-major planes into head-major Q,
    /// padded K and V.
    fn pack_split_stage(
        &self,
        stream: &Arc<CudaStream>,
        stage: SplitStage<'_>,
        spec: &VisionSpec,
    ) -> Result<()> {
        let [q_in, k_in, v_in] = &stage.inputs;
        for segment in 0..stage.packing.images() {
            let first = stage.packing.cu_seqlens()[segment] as u32;
            let n = stage.packing.cu_seqlens()[segment + 1] as u32 - first;
            let key_first = stage.packing.k_bases()[segment] as u32;
            self.io.pack_split(
                stream,
                SegmentPack {
                    q_in,
                    k_in,
                    v_in,
                    q: stage.q,
                    k: stage.k_out,
                    v: stage.v,
                    rows: stage.rows,
                    padded: stage.padded,
                    first,
                    key_first,
                    n,
                },
                spec,
            )?;
        }
        Ok(())
    }

    /// Window-attention merger: gather patch rows into 2×2 windows, attend inside each window,
    /// flatten each window to one `4 · hidden` row, and add the window mean back.
    fn run_insert(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: &LayerNormRequest,
        buffers: &BlockBuffers<'_>,
        scratch: Scratch,
    ) -> Result<()> {
        let tower = request.down.as_ref().context("insert stage missing")?;
        let window = self
            .weights
            .window
            .as_ref()
            .context("insert weights missing")?;
        let geometry = self.geometry;
        let spec = geometry.spec;
        let merge = spec.merge;
        let width = geometry.hidden();
        let rows = request.packing.real_rows();
        let tower_rows = rows / geometry.insert_scale;
        self.io.row_gather(
            stream,
            dense(&request.prefix.hidden, stream, [rows, width])?,
            dense(&tower.window_indices, stream, [rows])?,
            &mut TensorMut(dense(&tower.gathered, stream, [rows, width])?),
            rows,
            width,
        )?;
        self.common.norm.layer_norm(
            stream,
            dense(&tower.gathered, stream, [rows, 1, width])?,
            dense(&window.norm1.weight, stream, [width])?,
            dense(&window.norm1.bias, stream, [width])?,
            &mut TensorMut(dense(buffers.norm, stream, [rows, 1, width])?),
            spec.ln_eps,
        )?;
        let normed = dense(buffers.norm, stream, [rows, width])?;
        let [q_out, k_out, v_out] = split_projection_views(buffers.qkv, stream, rows, width)?;
        window.q.run(stream, blas, normed, &mut TensorMut(q_out))?;
        window.k.run(stream, blas, normed, &mut TensorMut(k_out))?;
        window.v.run(stream, blas, normed, &mut TensorMut(v_out))?;
        let q = dense(buffers.q, stream, [spec.hq, rows, spec.d])?;
        let v = stage_view(
            buffers.v,
            stream,
            [spec.hq, tower.window_packing.padded_rows(), spec.d],
        )?;
        self.pack_split_stage(
            stream,
            SplitStage {
                inputs: [q_out, k_out, v_out],
                packing: &tower.window_packing,
                rows,
                padded: tower.window_packing.padded_rows(),
                q: &q,
                k_out: tower.window.padded_key_ptr(&scratch),
                v: &v,
            },
            &spec,
        )?;
        VisionAttnOps::run(&tower.window, stream, scratch)?;
        window.projection.run(
            stream,
            blas,
            dense(buffers.core, stream, [rows, width])?,
            &mut TensorMut(dense(buffers.delta, stream, [rows, width])?),
        )?;
        self.add_residual(
            stream,
            &tower.gathered,
            buffers.delta,
            u64::from(rows) * u64::from(width),
        )?;
        self.io.row_mean(
            stream,
            dense(&tower.gathered, stream, [rows, width])?,
            &mut TensorMut(dense(&tower.mean, stream, [tower_rows, width])?),
            rows,
            width,
            merge * merge,
        )?;
        self.common.norm.layer_norm(
            stream,
            dense(
                &tower.gathered,
                stream,
                [tower_rows, 1, merge * merge * width],
            )?,
            dense(&window.pre_norm.weight, stream, [merge * merge * width])?,
            dense(&window.pre_norm.bias, stream, [merge * merge * width])?,
            &mut TensorMut(dense(
                buffers.norm,
                stream,
                [tower_rows, 1, merge * merge * width],
            )?),
            spec.ln_eps,
        )?;
        let grouped_mlp = geometry
            .mlp
            .checked_mul(geometry.insert_scale)
            .context("grouped vision MLP width overflow")?;
        let mlp = stage_view(buffers.mlp, stream, [tower_rows, grouped_mlp])?;
        window.fc1.run(
            stream,
            blas,
            dense(buffers.norm, stream, [tower_rows, merge * merge * width])?,
            &mut TensorMut(mlp),
        )?;
        let activations = stage_view(buffers.mlp, stream, [tower_rows, 1, grouped_mlp])?;
        self.common.gate.gelu(
            stream,
            activations,
            &mut TensorMut(activations),
            GeluMode::Tanh,
        )?;
        window.fc2.run(
            stream,
            blas,
            mlp,
            &mut TensorMut(dense(&tower.hidden, stream, [tower_rows, width])?),
        )?;
        self.add_residual(
            stream,
            &tower.hidden,
            &tower.mean,
            u64::from(tower_rows) * u64::from(width),
        )?;
        Ok(())
    }

    fn add_residual(
        &self,
        stream: &Arc<CudaStream>,
        hidden: &CudaSlice<bf16>,
        delta: &CudaSlice<bf16>,
        count: u64,
    ) -> Result<()> {
        ensure!(
            count > 0 && count <= hidden.len() as u64 && count <= delta.len() as u64,
            "vision residual shape mismatch"
        );
        let (h, _h) = hidden.device_ptr(stream);
        let (d, _d) = delta.device_ptr(stream);
        unsafe {
            stream
                .launch_builder(&self.io.residual)
                .arg(&h)
                .arg(&d)
                .arg(&count)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    pub(super) fn from_catalog(
        model: &ModelSpec,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
    ) -> Result<Self> {
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "LayerNormTower requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let geometry = VisionGeometry::from_model(model)?;
        let vision = model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let io = Arc::new(VisionIo::new(device, geometry.output())?);
        let weights = VisionWeights::take(catalog, geometry, vision, model.architecture)?;
        Ok(Self {
            model: model.clone(),
            geometry,
            weights,
            io,
            common,
        })
    }

    pub(super) fn prepare_prefix(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
        trace: bool,
    ) -> Result<VisionPrefix> {
        let rows = positions.patch_rows();
        let geometry = self.geometry;
        let bytes = prefix_bytes(rows, &geometry, trace)?;
        let (free, _) = device.ctx.mem_get_info()?;
        check_vision_budget(bytes, free, reserve)?;
        let row_count = u32::try_from(rows)?;
        let vision = self
            .model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let s = &device.stream;
        let (indices, bilinear) = match self.model.architecture {
            Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                let tables =
                    VisionPositions::new(vision, self.model.architecture, input.grids, rows)?;
                let indices: Vec<_> = tables.bilinear_indices.into_iter().flatten().collect();
                let coefficients: Vec<_> = tables.bilinear_weights.into_iter().flatten().collect();
                (
                    s.clone_htod(&indices)?,
                    Some(BilinearTables::new(
                        s,
                        &coefficients,
                        rows * geometry.hidden() as usize,
                        trace,
                    )?),
                )
            }
            Architecture::MiniCpmV47 => {
                let ids =
                    crate::vision_input::nearest_position_ids(input.grids, vision.position_side)?;
                (s.clone_htod(&ids)?, None)
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Clover
            | Architecture::DiffusionGemma => {
                bail!("vision configuration requires a multimodal architecture")
            }
            Architecture::DeepseekV41 => {
                bail!("DeepSeek-V4.1 vision execution is not bound yet")
            }
        };
        let hidden = geometry.hidden() as usize;
        if cfg!(feature = "cuda") && bilinear.is_some() {
            blas.prepare_request_fixed(row_count, geometry.hidden(), geometry.patch)?;
        } else {
            self.weights.patch.prepare(s, blas, row_count)?;
        }
        Ok(VisionPrefix {
            positions,
            pixels: s.clone_htod(input.pixel_values)?,
            packed: s.alloc_zeros(rows * geometry.patch as usize)?,
            patch_output: s.alloc_zeros(rows * hidden)?,
            hidden: s.alloc_zeros(rows * hidden)?,
            indices,
            bilinear,
        })
    }

    /// Computes only patch embedding and learned-position addition, not a full tower.
    pub(super) fn run_prefix(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        request: &mut VisionPrefix,
        trace_patches: bool,
    ) -> Result<()> {
        let rows = u32::try_from(request.positions.patch_rows())?;
        let geometry = self.geometry;
        let packed = dense(&request.packed, stream, [rows, geometry.patch])?;
        match self.model.architecture {
            Architecture::Qwen35Text | Architecture::Qwen3Vl => {
                self.io.cast_patches(
                    stream,
                    dense(&request.pixels, stream, [rows, geometry.patch])?,
                    &mut TensorMut(packed),
                    geometry.patch,
                )?;
            }
            Architecture::MiniCpmV47 => {
                let vision = self
                    .model
                    .vision
                    .as_ref()
                    .context("vision configuration missing")?;
                self.io.patch_rows(
                    stream,
                    dense(&request.pixels, stream, [rows, geometry.patch])?,
                    &mut TensorMut(packed),
                    rows,
                    vision.channels,
                    vision.patch,
                )?;
            }
            Architecture::Llama
            | Architecture::Qwen3
            | Architecture::Flint
            | Architecture::Glm5Next
            | Architecture::LoopVl
            | Architecture::Gemma4
            | Architecture::EmbeddingGemma2
            | Architecture::Clover
            | Architecture::DiffusionGemma => {
                bail!("vision configuration requires a multimodal architecture")
            }
            Architecture::DeepseekV41 => {
                bail!("DeepSeek-V4.1 vision execution is not bound yet")
            }
        }
        self.io.project_position(
            stream,
            blas,
            PatchPositionBindings {
                patch: &self.weights.patch,
                position: &self.weights.position,
                indices: &request.indices,
                bilinear: request.bilinear.as_ref(),
                packed: &request.packed,
                patch_output: &request.patch_output,
                hidden: &request.hidden,
                trace_patches,
            },
        )?;
        Ok(())
    }
}

struct AxialBlock {
    input_norm: CudaSlice<bf16>,
    post_attention_norm: CudaSlice<bf16>,
    pre_ffn_norm: CudaSlice<bf16>,
    post_ffn_norm: CudaSlice<bf16>,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    q: ClippedLinear,
    k: ClippedLinear,
    v: ClippedLinear,
    output: ClippedLinear,
    gate: ClippedLinear,
    up: ClippedLinear,
    down: ClippedLinear,
}

struct AxialOps {
    affine: CudaFunction,
    position: CudaFunction,
    clamp: CudaFunction,
    pool: CudaFunction,
    rope: CudaFunction,
    branch: CudaFunction,
    activation: CudaFunction,
}

pub(super) struct AxialTower {
    vision: crate::model_spec::VisionConfig,
    patch: ClippedLinear,
    position: CudaSlice<bf16>,
    projection: ClippedLinear,
    standardization: Option<[CudaSlice<bf16>; 2]>,
    blocks: Vec<AxialBlock>,
    ones: CudaSlice<bf16>,
    common: CommonOpsRef,
    ops: AxialOps,
    io: Arc<VisionIo>,
}

struct AxialImage {
    grid: ImageGrid,
    pixels: CudaSlice<f32>,
    angles: CudaSlice<bf16>,
    meta: CudaSlice<i32>,
    pool_meta: CudaSlice<i32>,
    feature_first: usize,
}

pub(super) struct AxialRequest {
    positions: PositionPlan,
    images: Vec<AxialImage>,
    patches: CudaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    norm: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    q_norm: CudaSlice<bf16>,
    k_norm: CudaSlice<bf16>,
    v_norm: CudaSlice<bf16>,
    core: CudaSlice<bf16>,
    delta: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    up: CudaSlice<bf16>,
    activation: CudaSlice<bf16>,
    clipped: CudaSlice<bf16>,
    pooled: CudaSlice<bf16>,
    pool_norm: CudaSlice<bf16>,
    features: CudaSlice<bf16>,
    attention: Flash,
}

impl AxialTower {
    pub(super) fn from_catalog(
        vision: &crate::model_spec::VisionConfig,
        catalog: &mut WeightCatalog,
        device: &Device,
        common: CommonOpsRef,
        tower_prefix: &str,
        projection_name: &str,
    ) -> Result<Self> {
        vision.validate(crate::model_spec::Architecture::Gemma4)?;
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "AxialTower requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let axial = vision
            .axial
            .as_ref()
            .context("axial configuration missing")?;
        let h = vision.hidden;
        let i = vision.intermediate;
        let d = axial.head_dim;
        #[cfg(feature = "rocm")]
        ensure!(
            d != 72,
            "ROCm AxialTower head_dim=72 attention is not bound"
        );
        let patch = ClippedLinear::take(
            catalog,
            &format!("{tower_prefix}.patch_embedder.input_proj.weight"),
            [
                h,
                u32::try_from(vision.patch_elements(crate::model_spec::Architecture::Gemma4)?)?,
            ],
            None,
        )?;
        let position = catalog.take_bf16(
            &format!("{tower_prefix}.patch_embedder.position_embedding_table"),
            &[2, vision.position_side as usize, h as usize],
        )?;
        let projection = ClippedLinear::take(catalog, projection_name, [vision.output, h], None)?;
        let standardization = if axial.standardize {
            Some([
                catalog.take_bf16(&format!("{tower_prefix}.std_bias"), &[h as usize])?,
                catalog.take_bf16(&format!("{tower_prefix}.std_scale"), &[h as usize])?,
            ])
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(vision.depth as usize);
        for layer in 0..vision.depth {
            let prefix = format!("{tower_prefix}.encoder.layers.{layer}");
            let mut norm = |name: &str, width: u32| {
                catalog.take_bf16(&format!("{prefix}.{name}.weight"), &[width as usize])
            };
            let input_norm = norm("input_layernorm", h)?;
            let post_attention_norm = norm("post_attention_layernorm", h)?;
            let pre_ffn_norm = norm("pre_feedforward_layernorm", h)?;
            let post_ffn_norm = norm("post_feedforward_layernorm", h)?;
            let q_norm = norm("self_attn.q_norm", d)?;
            let k_norm = norm("self_attn.k_norm", d)?;
            let mut linear = |name: &str, shape: [u32; 2]| {
                let name = format!("{prefix}.{name}");
                ClippedLinear::take(
                    catalog,
                    &format!("{name}.linear.weight"),
                    shape,
                    axial.clipped_linears.then_some(name.as_str()),
                )
            };
            blocks.push(AxialBlock {
                input_norm,
                post_attention_norm,
                pre_ffn_norm,
                post_ffn_norm,
                q_norm,
                k_norm,
                q: linear("self_attn.q_proj", [h, h])?,
                k: linear("self_attn.k_proj", [h, h])?,
                v: linear("self_attn.v_proj", [h, h])?,
                output: linear("self_attn.o_proj", [h, h])?,
                gate: linear("mlp.gate_proj", [i, h])?,
                up: linear("mlp.up_proj", [i, h])?,
                down: linear("mlp.down_proj", [h, i])?,
            });
        }
        let module = cubin::module(&device.ctx, "vision_ops")?;
        let ops = AxialOps {
            affine: module.load_function("vision_affine_cast_bf16")?,
            position: module.load_function("vision_axis_position_add_bf16")?,
            clamp: module.load_function("vision_clamp_bf16")?,
            pool: module.load_function("vision_spatial_mean_scale_bf16")?,
            rope: cubin::module(&device.ctx, "vision_rope")?
                .load_function("vision_axial_rope_prepare_bf16")?,
            branch: cubin::module(&device.ctx, "q38_common")?.load_function("rms_branch_add")?,
            activation: cubin::module(&device.ctx, "act")?.load_function("silu_mul_split")?,
        };
        Ok(Self {
            vision: vision.clone(),
            patch,
            position,
            projection,
            standardization,
            blocks,
            ones: device.stream.clone_htod(&vec![bf16::ONE; h as usize])?,
            common,
            ops,
            io: Arc::new(VisionIo::new(device, vision.output)?),
        })
    }

    fn request_bytes(
        vision: &crate::model_spec::VisionConfig,
        input: &MultimodalInput<'_>,
        plan: &PositionPlan,
    ) -> Result<usize> {
        let axial = vision
            .axial
            .as_ref()
            .context("axial configuration missing")?;
        let max_rows = input
            .grids
            .iter()
            .map(|g| u128::from(g.h) * u128::from(g.w))
            .max()
            .context("empty image request")?;
        let patch = vision.patch_elements(crate::model_spec::Architecture::Gemma4)? as u128;
        let h = u128::from(vision.hidden);
        let i = u128::from(vision.intermediate);
        let soft = max_rows / u128::from(vision.merge).pow(2);
        let clipped = if axial.clipped_linears {
            i.max(h).max(patch)
        } else {
            0
        };
        let workspace = 2 * max_rows * (patch + 10 * h + 3 * i + clipped)
            + 4 * soft * h
            + 4 * max_rows * u128::from(vision.heads);
        let inputs = plan.patch_rows() as u128 * (4 * patch + 2 * u128::from(axial.head_dim))
            + plan.slots().len() as u128 * 64;
        let features = 2 * plan.feature_rows() as u128 * u128::from(vision.output);
        usize::try_from(
            workspace
                .checked_add(inputs)
                .and_then(|n| n.checked_add(features))
                .context("axial workspace overflow")?,
        )
        .context("axial workspace exceeds host indexing")
    }

    pub(super) fn prepare(
        &self,
        device: &Device,
        blas: &mut Blas,
        input: &MultimodalInput<'_>,
        positions: PositionPlan,
        reserve: usize,
    ) -> Result<AxialRequest> {
        let vision = &self.vision;
        let axial = vision
            .axial
            .as_ref()
            .context("axial configuration missing")?;
        let bytes = Self::request_bytes(vision, input, &positions)?;
        let (free, _) = device.ctx.mem_get_info()?;
        ensure!(
            free.checked_sub(reserve).is_some_and(|n| bytes <= n),
            "axial vision workspace exceeds memory budget: required={bytes} free={free}"
        );
        let rows = positions
            .slots()
            .iter()
            .map(|s| s.patches.len())
            .max()
            .context("empty image request")?;
        let h = vision.hidden as usize;
        let i = vision.intermediate as usize;
        let patch = self.patch.shape[1] as usize;
        let soft = rows / (vision.merge * vision.merge) as usize;
        let s = &device.stream;
        let attention = Flash::new_with_score(
            s.clone(),
            rows,
            vision.heads as usize,
            vision.heads as usize,
            axial.head_dim as usize,
            Score {
                scale: 1.0,
                window_left: None,
                window_right: None,
            },
            rows,
        )?;
        let frequencies = (0..axial.head_dim / 4)
            .map(|j| {
                1.0 / axial
                    .rope_theta
                    .powf(j as f32 / (axial.head_dim / 4) as f32)
            })
            .collect::<Vec<_>>();
        let mut images = Vec::with_capacity(input.grids.len());
        for slot in positions.slots() {
            let n = u32::try_from(slot.patches.len())?;
            let pooled = u32::try_from(slot.features.len())?;
            self.patch.prepare(blas, n)?;
            self.projection.prepare(blas, pooled)?;
            for block in &self.blocks {
                for projection in [
                    &block.q,
                    &block.k,
                    &block.v,
                    &block.output,
                    &block.gate,
                    &block.up,
                    &block.down,
                ] {
                    projection.prepare(blas, n)?;
                }
            }
            let mut angles = Vec::with_capacity(n as usize * axial.head_dim as usize);
            for y in 0..slot.grid.h {
                for x in 0..slot.grid.w {
                    for position in [x, y] {
                        for frequency in &frequencies {
                            let angle = position as f32 * frequency;
                            angles.push(bf16::from_f32(angle.cos()));
                            angles.push(bf16::from_f32(angle.sin()));
                        }
                    }
                }
            }
            images.push(AxialImage {
                grid: slot.grid,
                pixels: s.clone_htod(
                    &input.pixel_values[slot.patches.start * patch..slot.patches.end * patch],
                )?,
                angles: s.clone_htod(&angles)?,
                meta: s.clone_htod(&[0, n as i32, n as i32, n as i32, 0, 0, 0, 0])?,
                pool_meta: s.clone_htod(&[
                    0,
                    pooled as i32,
                    pooled as i32,
                    pooled as i32,
                    0,
                    0,
                    0,
                    0,
                ])?,
                feature_first: slot.features.start,
            });
        }
        let features = s.alloc_zeros(positions.feature_rows() * vision.output as usize)?;
        Ok(AxialRequest {
            positions,
            images,
            patches: s.alloc_zeros(rows * patch)?,
            hidden: s.alloc_zeros(rows * h)?,
            norm: s.alloc_zeros(rows * h)?,
            q: s.alloc_zeros(rows * h)?,
            k: s.alloc_zeros(rows * h)?,
            v: s.alloc_zeros(rows * h)?,
            q_norm: s.alloc_zeros(rows * h)?,
            k_norm: s.alloc_zeros(rows * h)?,
            v_norm: s.alloc_zeros(rows * h)?,
            core: s.alloc_zeros(rows * h)?,
            delta: s.alloc_zeros(rows * h)?,
            gate: s.alloc_zeros(rows * i)?,
            up: s.alloc_zeros(rows * i)?,
            activation: s.alloc_zeros(rows * i)?,
            clipped: s.alloc_zeros(if axial.clipped_linears {
                rows * i.max(h).max(patch)
            } else {
                0
            })?,
            pooled: s.alloc_zeros(soft * h)?,
            pool_norm: s.alloc_zeros(soft * h)?,
            features,
            attention,
        })
    }

    fn norm(
        &self,
        stream: &Arc<CudaStream>,
        domain: crate::backend::cuda::contracts::RowDomain,
        input: Tensor<bf16, 3>,
        weight: &CudaSlice<bf16>,
        output: Tensor<bf16, 3>,
        eps: f32,
    ) -> Result<()> {
        self.common.norm.rms_with(
            stream,
            domain,
            input,
            dense_at(weight, stream, [input.shape[2]], 0)?,
            &mut TensorMut(output),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps,
            },
        )
    }

    pub(super) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        mut request: AxialRequest,
        mut trace: Option<&mut crate::trace::Trace>,
    ) -> Result<EncodedImages> {
        use crate::backend::cuda::contracts::{RowDomain, SeqRef};
        let vision = &self.vision;
        let axial = vision
            .axial
            .as_ref()
            .context("axial configuration missing")?;
        let h = vision.hidden;
        let d = axial.head_dim;
        let heads = vision.heads;
        let run = (|| -> Result<()> {
            for (image_index, image) in request.images.iter().enumerate() {
                let rows = image.grid.h * image.grid.w;
                let soft = rows / (vision.merge * vision.merge);
                let domain = RowDomain {
                    meta: SeqRef {
                        ptr: image.meta.device_ptr(stream).0,
                    },
                    row_base: 0,
                    row_capacity: rows,
                };
                let linear =
                    |weight: &ClippedLinear, input: &CudaSlice<bf16>, output: &CudaSlice<bf16>| {
                        let scratch = if weight.bounds.is_some() {
                            &request.clipped
                        } else {
                            input
                        };
                        weight.run(
                            stream,
                            blas,
                            &self.ops.clamp,
                            stage_view(input, stream, [rows, weight.shape[1]])?,
                            TensorMut(stage_view(scratch, stream, [rows, weight.shape[1]])?),
                            &mut TensorMut(stage_view(output, stream, [rows, weight.shape[0]])?),
                        )
                    };
                let count = u64::from(rows) * u64::from(self.patch.shape[1]);
                unsafe {
                    stream
                        .launch_builder(&self.ops.affine)
                        .arg(&image.pixels)
                        .arg(&request.patches)
                        .arg(&count)
                        .arg(&-0.5f32)
                        .arg(&2.0f32)
                        .launch(flat(count as usize))?;
                }
                linear(&self.patch, &request.patches, &request.delta)?;
                record(
                    &mut trace,
                    stream,
                    &format!("image.{image_index}.patch"),
                    &request.delta,
                    h,
                    rows,
                )?;
                unsafe {
                    stream
                        .launch_builder(&self.ops.position)
                        .arg(&request.delta)
                        .arg(&self.position)
                        .arg(&request.hidden)
                        .arg(&image.grid.h)
                        .arg(&image.grid.w)
                        .arg(&h)
                        .arg(&vision.position_side)
                        .arg(&(u64::from(vision.position_side) * u64::from(h)))
                        .arg(&u64::from(h))
                        .launch(flat(rows as usize * h as usize))?;
                }
                record(
                    &mut trace,
                    stream,
                    &format!("image.{image_index}.position"),
                    &request.hidden,
                    h,
                    rows,
                )?;
                self.norm(
                    stream,
                    domain,
                    stage_view(&request.hidden, stream, [rows, 1, h])?,
                    &self.blocks[0].input_norm,
                    stage_view(&request.norm, stream, [rows, 1, h])?,
                    axial.rms_eps,
                )?;
                for (layer, block) in self.blocks.iter().enumerate() {
                    linear(&block.q, &request.norm, &request.q)?;
                    linear(&block.k, &request.norm, &request.k)?;
                    linear(&block.v, &request.norm, &request.v)?;
                    for (input, weight, output) in [
                        (&request.q, &block.q_norm, &request.q_norm),
                        (&request.k, &block.k_norm, &request.k_norm),
                        (&request.v, &self.ones, &request.v_norm),
                    ] {
                        self.norm(
                            stream,
                            domain,
                            stage_view(input, stream, [rows, heads, d])?,
                            weight,
                            stage_view(output, stream, [rows, heads, d])?,
                            axial.rms_eps,
                        )?;
                    }
                    unsafe {
                        stream
                            .launch_builder(&self.ops.rope)
                            .arg(&request.q_norm)
                            .arg(&request.k_norm)
                            .arg(&request.v_norm)
                            .arg(&image.angles)
                            .arg(&request.q)
                            .arg(&request.k)
                            .arg(&request.v)
                            .arg(&rows)
                            .arg(&heads)
                            .arg(&d)
                            .launch(flat(rows as usize * h as usize))?;
                    }
                    request.attention.run_masked(Query {
                        q: &request.q,
                        q_row_stride: h as usize,
                        k: &request.k,
                        v: &request.v,
                        out: &mut request.core,
                        shape: Shape {
                            rows: rows as usize,
                            start: 0,
                            capacity: rows as usize,
                            q_heads: heads as usize,
                            kv_heads: heads as usize,
                            head_dim: d as usize,
                            causal: false,
                            window_left: None,
                        },
                        keys: rows as usize,
                        prefix: None,
                        image_blocks: None,
                    })?;
                    linear(&block.output, &request.core, &request.delta)?;
                    unsafe {
                        stream
                            .launch_builder(&self.ops.branch)
                            .arg(&request.hidden)
                            .arg(&request.delta)
                            .arg(&block.post_attention_norm)
                            .arg(&0u64)
                            .arg(&block.pre_ffn_norm)
                            .arg(&request.norm)
                            .arg(&h)
                            .arg(&axial.rms_eps)
                            .launch(grid(rows as usize, 256))?;
                    }
                    linear(&block.gate, &request.norm, &request.gate)?;
                    linear(&block.up, &request.norm, &request.up)?;
                    let count = i32::try_from(u64::from(rows) * u64::from(vision.intermediate))?;
                    let cfg = crate::backend::cuda::ops::silu_mul_split_grid(
                        usize::try_from(count)?,
                        request.gate.device_ptr(stream).0,
                        request.up.device_ptr(stream).0,
                        request.activation.device_ptr(stream).0,
                    )?;
                    unsafe {
                        stream
                            .launch_builder(&self.ops.activation)
                            .arg(&request.gate)
                            .arg(&request.up)
                            .arg(&request.activation)
                            .arg(&count)
                            .arg(&2i32)
                            .launch(cfg)?;
                    }
                    linear(&block.down, &request.activation, &request.delta)?;
                    let next = self
                        .blocks
                        .get(layer + 1)
                        .map_or(0, |b| b.input_norm.device_ptr(stream).0);
                    unsafe {
                        stream
                            .launch_builder(&self.ops.branch)
                            .arg(&request.hidden)
                            .arg(&request.delta)
                            .arg(&block.post_ffn_norm)
                            .arg(&0u64)
                            .arg(&next)
                            .arg(&request.norm)
                            .arg(&h)
                            .arg(&axial.rms_eps)
                            .launch(grid(rows as usize, 256))?;
                    }
                    record(
                        &mut trace,
                        stream,
                        &format!("image.{image_index}.layer.{layer}"),
                        &request.hidden,
                        h,
                        rows,
                    )?;
                }
                let (bias, scale) = self.standardization.as_ref().map_or((0, 0), |values| {
                    (
                        values[0].device_ptr(stream).0,
                        values[1].device_ptr(stream).0,
                    )
                });
                let multiplier = f64::from(h).sqrt() as f32;
                unsafe {
                    stream
                        .launch_builder(&self.ops.pool)
                        .arg(&request.hidden)
                        .arg(&request.pooled)
                        .arg(&bias)
                        .arg(&scale)
                        .arg(&image.grid.h)
                        .arg(&image.grid.w)
                        .arg(&h)
                        .arg(&vision.merge)
                        .arg(&multiplier)
                        .launch(flat(soft as usize * h as usize))?;
                }
                record(
                    &mut trace,
                    stream,
                    &format!("image.{image_index}.pool"),
                    &request.pooled,
                    h,
                    soft,
                )?;
                let domain = RowDomain {
                    meta: SeqRef {
                        ptr: image.pool_meta.device_ptr(stream).0,
                    },
                    row_base: 0,
                    row_capacity: soft,
                };
                self.norm(
                    stream,
                    domain,
                    stage_view(&request.pooled, stream, [soft, 1, h])?,
                    &self.ones,
                    stage_view(&request.pool_norm, stream, [soft, 1, h])?,
                    axial.rms_eps,
                )?;
                let proj_scratch = if self.projection.bounds.is_some() {
                    &request.clipped
                } else {
                    &request.pool_norm
                };
                self.projection.run(
                    stream,
                    blas,
                    &self.ops.clamp,
                    stage_view(&request.pool_norm, stream, [soft, h])?,
                    TensorMut(stage_view(proj_scratch, stream, [soft, h])?),
                    &mut TensorMut(dense_at(
                        &request.features,
                        stream,
                        [soft, vision.output],
                        image.feature_first * vision.output as usize,
                    )?),
                )?;
            }
            record(
                &mut trace,
                stream,
                "image_features",
                &request.features,
                vision.output,
                u32::try_from(request.positions.feature_rows())?,
            )?;
            Ok(())
        })();
        let synchronized = stream.synchronize();
        run?;
        synchronized?;
        EncodedImages::new(request.positions, request.features, self.io.clone())
    }
}

/// Owns merger output until all prompt chunks have consumed their image rows.
pub(super) struct EncodedImages {
    pub(super) positions: PositionPlan,
    pub(super) features: CudaSlice<bf16>,
    /// Deepstack merger outputs in tap order, each shaped like `features`; empty without deepstack.
    pub(super) deepstack: Vec<CudaSlice<bf16>>,
    io: Arc<VisionIo>,
}
impl EncodedImages {
    /// The caller must supply the completed merger output of this request.
    pub(super) fn new(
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
    pub(super) fn with_deepstack(mut self, deepstack: Vec<CudaSlice<bf16>>) -> Result<Self> {
        ensure!(
            deepstack.iter().all(|f| f.len() == self.features.len()),
            "deepstack feature count mismatch"
        );
        self.deepstack = deepstack;
        Ok(self)
    }
    pub(super) fn splice(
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

#[derive(Clone, Debug, serde::Deserialize)]
pub struct VisionEncoderConfig {
    pub hidden_act: String,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub key_bias: bool,
    pub layer_norm_eps: f32,
    pub mlp_bias: bool,
    pub model_type: String,
    pub num_attention_heads: u32,
    pub num_channels: u32,
    pub num_hidden_layers: usize,
    pub num_register_tokens: usize,
    pub patch_size: u32,
    pub proj_bias: bool,
    pub query_bias: bool,
    pub rope_theta: f32,
    pub use_gated_mlp: bool,
    pub value_bias: bool,
    #[serde(skip)]
    pub position_size: u32,
}

impl VisionEncoderConfig {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let definition: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        if definition["model_type"] != "dinov3_vit" {
            return Self::from_absolute_definition(&definition);
        }
        let cfg: Self = serde_json::from_value(definition)?;
        ensure!(
            cfg.model_type == "dinov3_vit"
                && ((cfg.hidden_act == "silu" && cfg.use_gated_mlp)
                    || (cfg.hidden_act == "gelu" && !cfg.use_gated_mlp))
                && cfg.query_bias
                && !cfg.key_bias
                && cfg.value_bias
                && cfg.proj_bias
                && cfg.mlp_bias
                && cfg.hidden_size > 0
                && cfg.intermediate_size >= cfg.hidden_size
                && cfg.num_attention_heads > 0
                && cfg.hidden_size.is_multiple_of(cfg.num_attention_heads)
                && (cfg.hidden_size / cfg.num_attention_heads).is_multiple_of(4)
                && cfg.patch_size > 0
                && cfg.num_channels == 3
                && cfg.num_hidden_layers > 0
                && cfg.layer_norm_eps.is_finite()
                && cfg.layer_norm_eps > 0.0
                && cfg.rope_theta.is_finite()
                && cfg.rope_theta > 0.0,
            "unsupported DINOv3 configuration"
        );
        Ok(cfg)
    }

    fn from_absolute_definition(d: &serde_json::Value) -> Result<Self> {
        let clip = d["model_type"] == "clip";
        ensure!(
            (clip && d["architectures"] == serde_json::json!(["CLIPModel"]))
                || (d["model_type"] == "dinov2"
                    && d["architectures"] == serde_json::json!(["Dinov2Model"])),
            "unsupported absolute-position vision definition"
        );
        let c = if clip { &d["vision_config"] } else { d };
        let integer = |key: &str| -> Result<u32> {
            u32::try_from(
                c[key]
                    .as_u64()
                    .with_context(|| format!("missing vision {key}"))?,
            )
            .context("vision integer extent overflow")
        };
        let cfg = Self {
            hidden_act: c["hidden_act"]
                .as_str()
                .context("vision activation missing")?
                .into(),
            hidden_size: integer("hidden_size")?,
            intermediate_size: if clip {
                integer("intermediate_size")?
            } else {
                ensure!(
                    c["mlp_ratio"].as_f64() == Some(4.0),
                    "unsupported vision MLP ratio"
                );
                integer("hidden_size")?
                    .checked_mul(4)
                    .context("vision MLP overflow")?
            },
            key_bias: true,
            layer_norm_eps: c["layer_norm_eps"]
                .as_f64()
                .context("vision norm epsilon missing")? as f32,
            mlp_bias: true,
            model_type: d["model_type"]
                .as_str()
                .context("vision model_type missing")?
                .into(),
            num_attention_heads: integer("num_attention_heads")?,
            num_channels: 3,
            num_hidden_layers: integer("num_hidden_layers")? as usize,
            num_register_tokens: 0,
            patch_size: integer("patch_size")?,
            proj_bias: true,
            query_bias: true,
            rope_theta: 0.0,
            use_gated_mlp: false,
            value_bias: true,
            position_size: integer("image_size")?,
        };
        ensure!(
            cfg.hidden_size == 1024
                && cfg.intermediate_size == 4096
                && cfg.num_attention_heads == 16
                && cfg.num_hidden_layers == 24
                && cfg.patch_size == 14
                && cfg.position_size == if clip { 224 } else { 518 }
                && cfg.hidden_act == if clip { "quick_gelu" } else { "gelu" }
                && cfg.layer_norm_eps == if clip { 1e-5 } else { 1e-6 },
            "unsupported absolute-position vision geometry"
        );
        if clip {
            let t = &d["text_config"];
            ensure!(
                d["projection_dim"] == 768
                    && t["hidden_size"] == 768
                    && t["intermediate_size"] == 3072
                    && t["num_hidden_layers"] == 12
                    && t["num_attention_heads"] == 12
                    && t["max_position_embeddings"] == 77
                    && t["vocab_size"] == 49408,
                "unsupported full CLIP catalogue geometry"
            );
        } else {
            ensure!(
                c["qkv_bias"] == true && c["use_swiglu_ffn"] == false && c["num_channels"] == 3,
                "unsupported DINOv2 projection/activation contract"
            );
        }
        Ok(cfg)
    }

    pub fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_dim(&self) -> u32 {
        self.num_channels * self.patch_size * self.patch_size
    }

    pub fn prefix_rows(&self) -> usize {
        1 + self.num_register_tokens
    }

    pub fn patch_rows(&self, image_side: u32) -> Result<u32> {
        ensure!(
            image_side > 0 && image_side.is_multiple_of(self.patch_size),
            "image_side {image_side} not divisible by patch_size {}",
            self.patch_size
        );
        let grid = image_side / self.patch_size;
        grid.checked_mul(grid).context("DINOv3 patch_rows overflow")
    }

    pub fn total_rows(&self, image_side: u32) -> Result<u32> {
        u32::try_from(self.prefix_rows())?
            .checked_add(self.patch_rows(image_side)?)
            .context("DINOv3 total_rows overflow")
    }

    pub fn expected_loaded_elements(&self) -> usize {
        let h = self.hidden_size as usize;
        let inter = self.intermediate_size as usize;
        let patch_dim = self.patch_dim() as usize;
        let prefix = self.prefix_rows() * h;
        let clip = self.model_type == "clip";
        let patch_embed = h * patch_dim + if clip { 0 } else { h };
        let mlp_projections = if self.use_gated_mlp { 3 } else { 2 };
        let per_layer = 2 * (2 * h)
            + 4 * (h * h)
            + (3 + usize::from(self.key_bias)) * h
            + if clip { 0 } else { 2 * h }
            + mlp_projections * (inter * h)
            + (mlp_projections - 1) * inter
            + h;
        let final_norm = 2 * h;
        let positions = if self.position_size > 0 {
            ((self.position_size / self.patch_size).pow(2) as usize + 1) * h
        } else {
            0
        };
        prefix
            + patch_embed
            + self.num_hidden_layers * per_layer
            + final_norm
            + positions
            + if clip { 2 * h } else { 0 }
    }

    pub fn workspace_bytes(&self, image_side: u32) -> Result<usize> {
        let rows = self.total_rows(image_side)? as usize;
        let hu = self.hidden_size as usize;
        let patch_elems = self.patch_rows(image_side)? as usize * self.patch_dim() as usize;
        let scalar_bytes = if self.use_gated_mlp { 2 } else { 4 };
        let mlp_buffers = if self.use_gated_mlp { 3 } else { 2 };
        Ok(patch_elems * size_of::<f32>()
            + patch_elems * scalar_bytes
            + (if self.position_size > 0 { 3 } else { 5 }) * rows * hu * scalar_bytes
            + mlp_buffers * rows * self.intermediate_size as usize * scalar_bytes
            + usize::from(self.position_size == 0) * rows * self.head_dim() as usize * scalar_bytes
            + (if self.model_type == "clip" { 1 } else { rows }) * hu * size_of::<f32>())
    }
}

struct SafetensorsLoader<'a> {
    st: safetensors::SafeTensors<'a>,
    remaining: std::collections::BTreeSet<String>,
    loaded_tensors: usize,
    loaded_elements: usize,
    runtime_bytes: usize,
    #[cfg(feature = "cuda")]
    f16_tensors: usize,
    #[cfg(feature = "cuda")]
    f16_bytes: usize,
    f32_tensors: usize,
    f32_bytes: usize,
}

impl<'a> SafetensorsLoader<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self> {
        let st = safetensors::SafeTensors::deserialize(bytes)?;
        let remaining = st.names().into_iter().map(str::to_owned).collect();
        Ok(Self {
            st,
            remaining,
            loaded_tensors: 0,
            loaded_elements: 0,
            runtime_bytes: 0,
            #[cfg(feature = "cuda")]
            f16_tensors: 0,
            #[cfg(feature = "cuda")]
            f16_bytes: 0,
            f32_tensors: 0,
            f32_bytes: 0,
        })
    }

    fn validate_absolute_vision(&mut self, cfg: &VisionEncoderConfig) -> Result<()> {
        let clip = cfg.model_type == "clip";
        let h = cfg.hidden_size as usize;
        let inter = cfg.intermediate_size as usize;
        let mut shapes = std::collections::BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>| {
            shapes.insert(name, shape);
        };
        if clip {
            let p = "vision_model.embeddings";
            add(format!("{p}.class_embedding"), vec![h]);
            add(format!("{p}.patch_embedding.weight"), vec![h, 3, 14, 14]);
            add(format!("{p}.position_embedding.weight"), vec![257, h]);
            add(format!("{p}.position_ids"), vec![1, 257]);
            for norm in ["pre_layrnorm", "post_layernorm"] {
                for suffix in ["weight", "bias"] {
                    add(format!("vision_model.{norm}.{suffix}"), vec![h]);
                }
            }
        } else {
            add("embeddings.cls_token".into(), vec![1, 1, h]);
            add("embeddings.mask_token".into(), vec![1, h]);
            add(
                "embeddings.patch_embeddings.projection.weight".into(),
                vec![h, 3, 14, 14],
            );
            add(
                "embeddings.patch_embeddings.projection.bias".into(),
                vec![h],
            );
            add("embeddings.position_embeddings".into(), vec![1, 1370, h]);
            for suffix in ["weight", "bias"] {
                add(format!("layernorm.{suffix}"), vec![h]);
            }
        }
        for (prefix, width, mlp, layers, is_clip) in if clip {
            vec![
                ("vision_model.encoder.layers", h, inter, 24, true),
                ("text_model.encoder.layers", 768, 3072, 12, true),
            ]
        } else {
            vec![("encoder.layer", h, inter, 24, false)]
        } {
            for i in 0..layers {
                let p = format!("{prefix}.{i}");
                for projection in if is_clip {
                    [
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.out_proj",
                    ]
                } else {
                    [
                        "attention.attention.query",
                        "attention.attention.key",
                        "attention.attention.value",
                        "attention.output.dense",
                    ]
                } {
                    add(format!("{p}.{projection}.weight"), vec![width, width]);
                    add(format!("{p}.{projection}.bias"), vec![width]);
                }
                for norm in if is_clip {
                    ["layer_norm1", "layer_norm2"]
                } else {
                    ["norm1", "norm2"]
                } {
                    for suffix in ["weight", "bias"] {
                        add(format!("{p}.{norm}.{suffix}"), vec![width]);
                    }
                }
                for (name, out, input) in [("fc1", mlp, width), ("fc2", width, mlp)] {
                    add(format!("{p}.mlp.{name}.weight"), vec![out, input]);
                    add(format!("{p}.mlp.{name}.bias"), vec![out]);
                }
                if !is_clip {
                    for scale in ["layer_scale1", "layer_scale2"] {
                        add(format!("{p}.{scale}.lambda1"), vec![width]);
                    }
                }
            }
        }
        if clip {
            add(
                "text_model.embeddings.token_embedding.weight".into(),
                vec![49408, 768],
            );
            add(
                "text_model.embeddings.position_embedding.weight".into(),
                vec![77, 768],
            );
            add("text_model.embeddings.position_ids".into(), vec![1, 77]);
            for suffix in ["weight", "bias"] {
                add(format!("text_model.final_layer_norm.{suffix}"), vec![768]);
            }
            add("text_projection.weight".into(), vec![768, 768]);
            add("visual_projection.weight".into(), vec![768, h]);
            add("logit_scale".into(), vec![]);
        }
        ensure!(
            self.remaining.len() == shapes.len(),
            "vision catalogue key count mismatch"
        );
        for (name, shape) in shapes {
            let tensor = self.st.tensor(&name)?;
            ensure!(
                tensor.shape() == shape,
                "vision catalogue shape mismatch for {name}"
            );
            if name.ends_with(".position_ids") {
                ensure!(
                    tensor.dtype() == safetensors::Dtype::I64,
                    "integer positions dtype mismatch"
                );
                ensure!(
                    tensor
                        .data()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .enumerate()
                        .all(|(i, v)| i64::from_le_bytes(*v) == i as i64),
                    "integer positions value mismatch"
                );
            } else {
                ensure!(
                    tensor.dtype() == safetensors::Dtype::F32,
                    "vision catalogue requires F32 for {name}"
                );
            }
            if clip && (!name.starts_with("vision_model.") || name.ends_with(".position_ids")) {
                ensure!(
                    self.remaining.remove(&name),
                    "vision catalogue duplicate {name}"
                );
            }
        }
        Ok(())
    }

    fn take_bf16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<bf16>> {
        self.take_scalar(s, name, expected_shape)
    }
    fn take_scalar<T: DinoScalar>(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<T>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        let host: Vec<T> = match view.dtype() {
            safetensors::Dtype::BF16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| {
                    let f = bf16::from_le_bytes(*b).to_f32();
                    let v = T::from_float(f);
                    ensure!(
                        f.is_finite() && T::into_float(v).is_finite(),
                        "non-finite weight in tensor {name}"
                    );
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            safetensors::Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let f = f32::from_le_bytes(*b);
                    let v = T::from_float(f);
                    ensure!(
                        f.is_finite() && T::into_float(v).is_finite(),
                        "non-finite weight in tensor {name}"
                    );
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            dt => bail!("unsupported dtype {dt:?} for {name}"),
        };
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += host.len() * size_of::<T>();
        let dev = s.clone_htod(&host)?;
        Ok(dev)
    }

    #[cfg(feature = "cuda")]
    fn take_f16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<half::f16>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        let host: Vec<half::f16> = match view.dtype() {
            safetensors::Dtype::F16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| {
                    let v = half::f16::from_le_bytes(*b);
                    ensure!(v.is_finite(), "non-finite F16 weight in tensor {name}");
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            safetensors::Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    let f = f32::from_le_bytes(*b);
                    let v = half::f16::from_f32(f);
                    ensure!(
                        f.is_finite() && v.is_finite(),
                        "weight {name} overflows F16 or is non-finite"
                    );
                    Ok(v)
                })
                .collect::<Result<Vec<_>>>()?,
            dt => bail!("unsupported dtype {dt:?} for {name}"),
        };
        let bytes = host.len() * size_of::<half::f16>();
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        self.f16_tensors += 1;
        self.f16_bytes += bytes;
        let dev = s.clone_htod(&host)?;
        Ok(dev)
    }

    fn take_f32_host(&mut self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        ensure!(
            self.remaining.remove(name),
            "tensor {name} missing or loaded twice"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "expected F32 for {name}, got {:?}",
            view.dtype()
        );
        let host: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                let v = f32::from_le_bytes(*b);
                ensure!(v.is_finite(), "non-finite F32 weight in tensor {name}");
                Ok(v)
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = host.len() * size_of::<f32>();
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        self.f32_tensors += 1;
        self.f32_bytes += bytes;
        Ok(host)
    }

    #[cfg(feature = "cuda")]
    fn take_f32(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<f32>> {
        let host = self.take_f32_host(name, expected_shape)?;
        let dev = s.clone_htod(&host)?;
        Ok(dev)
    }

    #[cfg(feature = "cuda")]
    fn take_f32_as_f16(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<CudaSlice<half::f16>> {
        ensure!(
            self.remaining.remove(name),
            "missing or duplicate tensor {name}"
        );
        let view = self
            .st
            .tensor(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            view.shape() == expected_shape,
            "tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        ensure!(
            view.dtype() == safetensors::Dtype::F32,
            "expected F32 for {name}, got {:?}",
            view.dtype()
        );
        let host = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| {
                let v = f32::from_le_bytes(*b);
                ensure!(v.is_finite(), "non-finite F32 weight in tensor {name}");
                let h = half::f16::from_f32(v);
                ensure!(h.is_finite(), "F16 overflow in tensor {name}");
                Ok(h)
            })
            .collect::<Result<Vec<_>>>()?;
        let bytes = host.len() * size_of::<half::f16>();
        let dev = s.clone_htod(&host)?;
        self.loaded_tensors += 1;
        self.loaded_elements += host.len();
        self.runtime_bytes += bytes;
        self.f16_tensors += 1;
        self.f16_bytes += bytes;
        Ok(dev)
    }

    fn remove_unused(&mut self, name: &str, expected_shape: &[usize]) -> Result<()> {
        ensure!(
            self.remaining.remove(name),
            "expected unused tensor {name} missing"
        );
        let view = self.st.tensor(name)?;
        ensure!(
            view.shape() == expected_shape,
            "unused tensor {name} shape {:?} != expected {expected_shape:?}",
            view.shape()
        );
        Ok(())
    }
}

struct UnbiasedWeight<T = bf16> {
    weight: CudaSlice<T>,
    shape: [u32; 2],
}

impl<T: DinoScalar> UnbiasedWeight<T> {
    fn load(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_scalar(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            shape,
        })
    }

    fn prepare(&self, blas: &Blas, rows: u32) -> Result<()> {
        if T::F32 {
            return Ok(());
        }
        blas.prepare_request_fixed(rows, self.shape[0], self.shape[1])
    }

    fn run(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        input: Tensor<T, 2>,
        output: &mut TensorMut<T, 2>,
    ) -> Result<()> {
        if T::F32 {
            return blas.linear_f32(
                dino_tensor_cast(dense(&self.weight, s, self.shape)?)?,
                dino_tensor_cast(input)?,
                &mut TensorMut(dino_tensor_cast(output.0)?),
            );
        }
        blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(dino_tensor_cast(dense(&self.weight, s, self.shape)?)?),
            dino_tensor_cast(input)?,
            &mut TensorMut(dino_tensor_cast(output.0)?),
        )
    }
}

#[cfg(feature = "cuda")]
impl UnbiasedWeight<f32> {
    fn load_f32(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f32(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            shape,
        })
    }
}

#[cfg(feature = "cuda")]
impl BiasedWeight<half::f16> {
    fn load_f16(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f16(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            bias: loader.take_f16(s, &format!("{name}.bias"), &[shape[0] as usize])?,
            f32_bias: None,
            shape,
            bias_mode: LinearBiasMode::AfterOutputRound,
        })
    }

    fn run_f16(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        bias_fn: &CudaFunction,
        input: Tensor<half::f16, 2>,
        output: &mut TensorMut<half::f16, 2>,
    ) -> Result<()> {
        blas.linear_f16(dense(&self.weight, s, self.shape)?, input, output, false)?;
        let rows = output.0.shape[0];
        let cols = self.shape[0];
        let count = u64::from(rows) * u64::from(cols);
        unsafe {
            s.launch_builder(bias_fn)
                .arg(&output.0.ptr)
                .arg(&self.bias)
                .arg(&count)
                .arg(&cols)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl BiasedWeight<f32> {
    fn load_f32(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        shape: [u32; 2],
        f32_bias: &CudaFunction,
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f32(
                s,
                &format!("{name}.weight"),
                &[shape[0] as usize, shape[1] as usize],
            )?,
            bias: loader.take_f32(s, &format!("{name}.bias"), &[shape[0] as usize])?,
            f32_bias: Some(f32_bias.clone()),
            shape,
            bias_mode: LinearBiasMode::AfterOutputRound,
        })
    }
}

#[cfg(feature = "cuda")]
impl AffineWeights<f32> {
    fn load_f32(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        name: &str,
        width: u32,
    ) -> Result<Self> {
        Ok(Self {
            weight: loader.take_f32(s, &format!("{name}.weight"), &[width as usize])?,
            bias: loader.take_f32(s, &format!("{name}.bias"), &[width as usize])?,
        })
    }
}

fn load_biased_weight<T: DinoScalar>(
    loader: &mut SafetensorsLoader<'_>,
    s: &Arc<CudaStream>,
    name: &str,
    shape: [u32; 2],
    stored_shape: &[usize],
    bias_mode: LinearBiasMode,
    f32_bias: Option<&CudaFunction>,
) -> Result<BiasedWeight<T>> {
    let f32_bias = if T::F32 {
        Some(f32_bias.context("F32 bias kernel handle missing")?.clone())
    } else {
        None
    };
    Ok(BiasedWeight {
        weight: loader.take_scalar(s, &format!("{name}.weight"), stored_shape)?,
        bias: loader.take_scalar(s, &format!("{name}.bias"), &[shape[0] as usize])?,
        shape,
        bias_mode,
        f32_bias,
    })
}

fn load_affine_weights<T: DinoScalar>(
    loader: &mut SafetensorsLoader<'_>,
    s: &Arc<CudaStream>,
    name: &str,
    width: u32,
) -> Result<AffineWeights<T>> {
    Ok(AffineWeights {
        weight: loader.take_scalar(s, &format!("{name}.weight"), &[width as usize])?,
        bias: loader.take_scalar(s, &format!("{name}.bias"), &[width as usize])?,
    })
}

type VisionLayerTap<'a, T> = dyn FnMut(usize, &CudaSlice<T>) -> Result<()> + 'a;
#[cfg(feature = "cuda")]
type VisionEncoderTap<'a> = dyn FnMut(usize, usize, &CudaSlice<f32>) -> Result<()> + 'a;

struct VisionEncoderLayer<T: DinoScalar> {
    norm1: AffineWeights<T>,
    q: BiasedWeight<T>,
    k: UnbiasedWeight<T>,
    k_bias: Option<CudaSlice<T>>,
    v: BiasedWeight<T>,
    o: BiasedWeight<T>,
    scale1: CudaSlice<T>,
    norm2: AffineWeights<T>,
    gate: Option<BiasedWeight<T>>,
    up: BiasedWeight<T>,
    down: BiasedWeight<T>,
    scale2: CudaSlice<T>,
}

struct DinoWorkspace<T: DinoScalar> {
    pixel_packed: CudaSlice<f32>,
    patches: CudaSlice<T>,
    x_a: CudaSlice<T>,
    x_b: CudaSlice<T>,
    x_c: CudaSlice<T>,
    k_cache: CudaSlice<T>,
    v_cache: CudaSlice<T>,
    mlp_a: CudaSlice<T>,
    mlp_b: CudaSlice<T>,
    mlp_c: CudaSlice<T>,
    rope_table: CudaSlice<T>,
    feature1: CudaSlice<f32>,
    flash_d64: T::Attention,
    completed_encodes: u64,
}

struct DinoEncoder<T: DinoScalar> {
    cfg: VisionEncoderConfig,
    image_side: u32,
    prefix_tokens: CudaSlice<T>,
    positions: CudaSlice<T>,
    pre_norm: Option<AffineWeights<T>>,
    unit_gamma: CudaSlice<f32>,
    add: CudaFunction,
    unit_norm: CudaFunction,
    patch_embed: BiasedWeight<T>,
    ordered_linear: CudaFunction,
    layers: Vec<VisionEncoderLayer<T>>,
    final_norm: AffineWeights<T>,
    common: CommonOpsRef,
    rotary_prefix: CudaFunction,
    patch_rows: CudaFunction,
    gelu: CudaFunction,
    final_affine: bool,
    channel_scale_residual: CudaFunction,
    layer_norm_f32: CudaFunction,
    upcast_f32: CudaFunction,
    silu_mul_split: CudaFunction,
}

pub struct DinoV3Output {
    pub layer0: Option<Vec<f32>>,
    pub layer15: Option<Vec<f32>>,
    pub feature1: Vec<f32>,
}

impl<T: DinoScalar> DinoEncoder<T> {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        cfg: VisionEncoderConfig,
        image_side: u32,
        safetensors_bytes: &[u8],
        final_affine: bool,
    ) -> Result<(Self, DinoWorkspace<T>)> {
        ensure!(
            T::F32 != cfg.use_gated_mlp,
            "DINO scalar/MLP contract requires F32 GELU or BF16 gated SiLU"
        );
        ensure!(
            T::F32 || !device.info.arch.fp16_stored_half(),
            "BF16 DinoEncoder requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let vis_mod = cubin::module(&device.ctx, "vision_ops")?;
        let f32_bias = if T::F32 {
            Some(vis_mod.load_function("vision_bias_f32")?)
        } else {
            None
        };
        let s = &device.stream;
        let h = cfg.hidden_size;
        let hu = h as usize;
        let inter = cfg.intermediate_size;
        let inter_u = inter as usize;
        let patch = cfg.patch_size;
        let patch_u = patch as usize;
        let patch_dim = cfg.patch_dim();
        let patch_rows = cfg.patch_rows(image_side)?;
        let rows = cfg.total_rows(image_side)?;
        let rows_u = rows as usize;
        let heads = cfg.num_attention_heads;
        let head_dim = cfg.head_dim();
        let patches_side = image_side / patch;

        let absolute = cfg.position_size > 0;
        let clip = cfg.model_type == "clip";
        ensure!(
            !absolute || (T::F32 && final_affine),
            "absolute positions require F32 and learned output norm"
        );
        ensure!(
            !absolute || image_side == if clip { 224 } else { 756 },
            "unsupported absolute vision input size"
        );
        let mut loader = SafetensorsLoader::new(safetensors_bytes)?;
        if absolute {
            loader.validate_absolute_vision(&cfg)?;
        }
        let prefix_tokens = if clip {
            loader.take_scalar::<T>(s, "vision_model.embeddings.class_embedding", &[hu])?
        } else if absolute {
            loader.remove_unused("embeddings.mask_token", &[1, hu])?;
            loader.take_scalar::<T>(s, "embeddings.cls_token", &[1, 1, hu])?
        } else {
            let cls = loader.take_scalar::<T>(s, "embeddings.cls_token", &[1, 1, hu])?;
            let reg = loader.take_scalar::<T>(
                s,
                "embeddings.register_tokens",
                &[1, cfg.num_register_tokens, hu],
            )?;
            loader.remove_unused("embeddings.mask_token", &[1, 1, hu])?;
            let mut host = s.clone_dtoh(&cls)?;
            host.extend(s.clone_dtoh(&reg)?);
            s.clone_htod(&host)?
        };
        let positions = if absolute {
            let source_side = (cfg.position_size / patch) as usize;
            let name = if clip {
                "vision_model.embeddings.position_embedding.weight"
            } else {
                "embeddings.position_embeddings"
            };
            let shape = if clip {
                vec![257, hu]
            } else {
                vec![1, 1370, hu]
            };
            let source = loader.take_f32_host(name, &shape)?;
            let source_bytes = source.len() * size_of::<f32>();
            let host = if cfg.position_size == image_side {
                source
            } else {
                let mut host = source[..hu].to_vec();
                host.extend(crate::vision_input::resize_bicubic_hwc_f32(
                    &source[hu..],
                    [source_side, source_side, hu],
                    [patches_side as usize, patches_side as usize],
                )?);
                host
            };
            loader.runtime_bytes =
                loader.runtime_bytes - source_bytes + host.len() * size_of::<T>();
            s.clone_htod(&host.into_iter().map(T::from_float).collect::<Vec<_>>())?
        } else {
            s.alloc_zeros(0)?
        };
        let pre_norm = if clip {
            Some(load_affine_weights(
                &mut loader,
                s,
                "vision_model.pre_layrnorm",
                h,
            )?)
        } else {
            None
        };
        let patch_name = if clip {
            "vision_model.embeddings.patch_embedding"
        } else if absolute {
            "embeddings.patch_embeddings.projection"
        } else {
            "embeddings.patch_embeddings"
        };
        let patch_embed = if clip {
            BiasedWeight {
                weight: loader.take_scalar(
                    s,
                    &format!("{patch_name}.weight"),
                    &[hu, 3, patch_u, patch_u],
                )?,
                bias: s.alloc_zeros(0)?,
                f32_bias: None,
                shape: [h, patch_dim],
                bias_mode: LinearBiasMode::AfterOutputRound,
            }
        } else {
            load_biased_weight(
                &mut loader,
                s,
                patch_name,
                [h, patch_dim],
                &[hu, cfg.num_channels as usize, patch_u, patch_u],
                LinearBiasMode::AfterOutputRound,
                f32_bias.as_ref(),
            )?
        };
        patch_embed.prepare(s, blas, patch_rows)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = if clip {
                format!("vision_model.encoder.layers.{i}")
            } else if absolute {
                format!("encoder.layer.{i}")
            } else {
                format!("layer.{i}")
            };
            let attention = |name: &str| -> String {
                if clip {
                    format!(
                        "{p}.self_attn.{}_proj",
                        if name == "o" { "out" } else { name }
                    )
                } else if absolute {
                    format!(
                        "{p}.attention.{}",
                        match name {
                            "q" => "attention.query",
                            "k" => "attention.key",
                            "v" => "attention.value",
                            _ => "output.dense",
                        }
                    )
                } else {
                    format!("{p}.attention.{name}_proj")
                }
            };
            let norm1 = load_affine_weights(
                &mut loader,
                s,
                &format!("{p}.{}", if clip { "layer_norm1" } else { "norm1" }),
                h,
            )?;
            let q = load_biased_weight(
                &mut loader,
                s,
                &attention("q"),
                [h, h],
                &[hu, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let k = UnbiasedWeight::load(&mut loader, s, &attention("k"), [h, h])?;
            let k_bias = if cfg.key_bias {
                Some(loader.take_scalar(s, &format!("{}.bias", attention("k")), &[hu])?)
            } else {
                None
            };
            let v = load_biased_weight(
                &mut loader,
                s,
                &attention("v"),
                [h, h],
                &[hu, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let o = load_biased_weight(
                &mut loader,
                s,
                &attention("o"),
                [h, h],
                &[hu, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let scale1 = if clip {
                s.alloc_zeros(0)?
            } else {
                loader.take_scalar::<T>(s, &format!("{p}.layer_scale1.lambda1"), &[hu])?
            };
            let norm2 = load_affine_weights(
                &mut loader,
                s,
                &format!("{p}.{}", if clip { "layer_norm2" } else { "norm2" }),
                h,
            )?;
            let gate = if cfg.use_gated_mlp {
                Some(load_biased_weight(
                    &mut loader,
                    s,
                    &format!("{p}.mlp.gate_proj"),
                    [inter, h],
                    &[inter_u, hu],
                    LinearBiasMode::BeforeOutputRound,
                    f32_bias.as_ref(),
                )?)
            } else {
                None
            };
            let up = load_biased_weight(
                &mut loader,
                s,
                &format!("{p}.mlp.{}", if absolute { "fc1" } else { "up_proj" }),
                [inter, h],
                &[inter_u, hu],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let down = load_biased_weight(
                &mut loader,
                s,
                &format!("{p}.mlp.{}", if absolute { "fc2" } else { "down_proj" }),
                [h, inter],
                &[hu, inter_u],
                LinearBiasMode::BeforeOutputRound,
                f32_bias.as_ref(),
            )?;
            let scale2 = if clip {
                s.alloc_zeros(0)?
            } else {
                loader.take_scalar::<T>(s, &format!("{p}.layer_scale2.lambda1"), &[hu])?
            };
            for w in [&q, &v, &o, &up, &down] {
                w.prepare(s, blas, rows)?;
            }
            if let Some(gate) = &gate {
                gate.prepare(s, blas, rows)?;
            }
            k.prepare(blas, rows)?;
            layers.push(VisionEncoderLayer {
                norm1,
                q,
                k,
                k_bias,
                v,
                o,
                scale1,
                norm2,
                gate,
                up,
                down,
                scale2,
            });
        }
        let final_norm = load_affine_weights(
            &mut loader,
            s,
            if clip {
                "vision_model.post_layernorm"
            } else if absolute {
                "layernorm"
            } else {
                "norm"
            },
            h,
        )?;
        ensure!(
            loader.remaining.is_empty(),
            "unconsumed DINOv3 safetensors keys: {:?}",
            loader.remaining
        );
        let expected_elems = cfg.expected_loaded_elements();
        ensure!(
            loader.loaded_elements == expected_elems,
            "DINOv3 loaded element count {} != {expected_elems}",
            loader.loaded_elements
        );
        let rope_host = if absolute {
            Vec::new()
        } else {
            crate::vision_input::dinov3_rope_table_f32(
                cfg.prefix_rows(),
                patches_side,
                patches_side,
                head_dim,
                cfg.rope_theta,
            )?
            .into_iter()
            .map(T::from_float)
            .collect::<Vec<_>>()
        };
        let patch_elems = (patch_rows as usize) * (patch_dim as usize);
        let ws = DinoWorkspace {
            pixel_packed: s.alloc_zeros(patch_elems)?,
            patches: s.alloc_zeros(patch_elems)?,
            x_a: s.alloc_zeros(rows_u * hu)?,
            x_b: s.alloc_zeros(rows_u * hu)?,
            x_c: s.alloc_zeros(rows_u * hu)?,
            k_cache: s.alloc_zeros(if absolute { 0 } else { rows_u * hu })?,
            v_cache: s.alloc_zeros(if absolute { 0 } else { rows_u * hu })?,
            mlp_a: s.alloc_zeros(rows_u * inter_u)?,
            mlp_b: s.alloc_zeros(rows_u * inter_u)?,
            mlp_c: s.alloc_zeros(if cfg.use_gated_mlp {
                rows_u * inter_u
            } else {
                0
            })?,
            rope_table: s.clone_htod(&rope_host)?,
            feature1: s.alloc_zeros(if clip { hu } else { rows_u * hu })?,
            flash_d64: {
                let (free, total) = device.ctx.mem_get_info()?;
                let budget = device.workspace_budget(free, total, total / 16)?;
                T::attention_setup(s, [rows, heads, head_dim], budget)?
            },
            completed_encodes: 0,
        };
        let q38_mod = cubin::module(&device.ctx, "q38_common")?;
        let act_mod = cubin::module(&device.ctx, "act")?;
        ensure!(
            absolute || rope_host.len() == rows_u * (head_dim as usize),
            "DINOv3 RoPE table length {} != rows x head_dim",
            rope_host.len()
        );
        let ws_bytes = cfg.workspace_bytes(image_side)?;
        let component = if absolute {
            cfg.model_type.as_str()
        } else {
            "dinov3"
        };
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "I1_LOAD component={component} tensors={} elems={} weight_bytes={} ws_bytes={}",
                loader.loaded_tensors, loader.loaded_elements, loader.runtime_bytes, ws_bytes
            );
        }
        Ok((
            Self {
                cfg,
                image_side,
                prefix_tokens,
                positions,
                pre_norm,
                unit_gamma: s.clone_htod(&if absolute {
                    vec![1.0f32; hu]
                } else {
                    Vec::new()
                })?,
                add: q38_mod.load_function("add_scale_f32")?,
                unit_norm: cubin::module(&device.ctx, "norm")?
                    .load_function("l2_norm_scale_f32")?,
                patch_embed,
                ordered_linear: vis_mod.load_function("linear_ordered_f32")?,
                layers,
                final_norm,
                common,
                rotary_prefix: cubin::module(&device.ctx, "rope")?.load_function(if T::F32 {
                    "rotary_prefix_kv_f32"
                } else {
                    "rotary_prefix_kv"
                })?,
                patch_rows: vis_mod.load_function(if T::F32 {
                    "vision_patch_rows_f32"
                } else {
                    "vision_patch_rows"
                })?,
                gelu: vis_mod.load_function(if clip {
                    "vision_bias_quick_gelu_f32"
                } else {
                    "vision_bias_gelu_f32"
                })?,
                final_affine,
                channel_scale_residual: q38_mod.load_function(if T::F32 {
                    "channel_scale_residual_f32"
                } else {
                    "channel_scale_residual_bf16"
                })?,
                layer_norm_f32: q38_mod.load_function("q38_layer_norm_f32")?,
                upcast_f32: vis_mod.load_function("vision_upcast_f32")?,
                silu_mul_split: act_mod.load_function("silu_mul_split")?,
            },
            ws,
        ))
    }

    fn layer_norm(
        &self,
        s: &Arc<CudaStream>,
        norm: &AffineWeights<T>,
        input: &CudaSlice<T>,
        output: &CudaSlice<T>,
        rows: u32,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        if T::F32 {
            unsafe {
                s.launch_builder(&self.layer_norm_f32)
                    .arg(input)
                    .arg(&norm.weight)
                    .arg(&norm.bias)
                    .arg(output)
                    .arg(&rows)
                    .arg(&1u32)
                    .arg(&h)
                    .arg(&u64::from(h))
                    .arg(&u64::from(h))
                    .arg(&1u64)
                    .arg(&u64::from(h))
                    .arg(&u64::from(h))
                    .arg(&1u64)
                    .arg(&self.cfg.layer_norm_eps)
                    .launch(grid(rows as usize, 256))?;
            }
            return Ok(());
        }
        self.common.norm.layer_norm(
            s,
            dino_tensor_cast(dense(input, s, [rows, 1, h])?)?,
            dino_tensor_cast(dense(&norm.weight, s, [h])?)?,
            dino_tensor_cast(dense(&norm.bias, s, [h])?)?,
            &mut TensorMut(dino_tensor_cast(dense(output, s, [rows, 1, h])?)?),
            self.cfg.layer_norm_eps,
        )
    }

    fn scale_residual(
        &self,
        s: &Arc<CudaStream>,
        residual: &CudaSlice<T>,
        branch: &CudaSlice<T>,
        scale: &CudaSlice<T>,
        rows: u32,
    ) -> Result<()> {
        let h = self.cfg.hidden_size;
        let count = u64::from(rows) * u64::from(h);
        if scale.is_empty() {
            ensure!(T::F32, "unscaled residual requires F32");
            unsafe {
                s.launch_builder(&self.add)
                    .arg(residual)
                    .arg(branch)
                    .arg(&i64::try_from(count)?)
                    .arg(&1.0f32)
                    .launch(grid(count.div_ceil(256) as usize, 256))?;
            }
            return Ok(());
        }
        unsafe {
            s.launch_builder(&self.channel_scale_residual)
                .arg(residual)
                .arg(branch)
                .arg(scale)
                .arg(residual)
                .arg(&rows)
                .arg(&h)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    fn stage_input(
        &self,
        s: &Arc<CudaStream>,
        ws: &mut DinoWorkspace<T>,
        chw_f32: &[f32],
    ) -> Result<()> {
        let side = self.image_side as usize;
        let patch = self.cfg.patch_size;
        let (mean, std) = if self.cfg.model_type == "clip" {
            (
                [0.48145466, 0.4578275, 0.40821073],
                [0.26862954, 0.261_302_6, 0.275_777_1],
            )
        } else {
            ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        };
        let packed_host = crate::vision_input::dinov3_pack_normalized_chw(
            chw_f32,
            side,
            side,
            patch as usize,
            mean,
            std,
        )?;
        s.memcpy_htod(&packed_host, &mut ws.pixel_packed)?;
        Ok(())
    }

    fn embed(&self, s: &Arc<CudaStream>, blas: &Blas, ws: &mut DinoWorkspace<T>) -> Result<()> {
        let patch = self.cfg.patch_size;
        let patch_dim = self.cfg.patch_dim();
        let patch_rows = self.cfg.patch_rows(self.image_side)?;
        let prefix_rows = self.cfg.prefix_rows();
        let h = self.cfg.hidden_size;
        unsafe {
            s.launch_builder(&self.patch_rows)
                .arg(&ws.pixel_packed)
                .arg(&ws.patches)
                .arg(&patch_rows)
                .arg(&self.cfg.num_channels)
                .arg(&patch)
                .launch(grid(
                    (u64::from(patch_rows) * u64::from(patch_dim))
                        .div_ceil(256)
                        .min(65535) as usize,
                    256,
                ))?;
        }
        s.memcpy_dtod(
            &self.prefix_tokens,
            &mut ws.x_a.slice_mut(0..prefix_rows * h as usize),
        )?;
        if T::F32 {
            let output = dense_at(&ws.x_a, s, [patch_rows, h], prefix_rows * h as usize)?;
            let bias = if self.patch_embed.bias.is_empty() {
                0
            } else {
                self.patch_embed.bias.device_ptr(s).0
            };
            unsafe {
                s.launch_builder(&self.ordered_linear)
                    .arg(&ws.patches)
                    .arg(&self.patch_embed.weight)
                    .arg(&bias)
                    .arg(&output.ptr)
                    .arg(&patch_rows)
                    .arg(&h)
                    .arg(&patch_dim)
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (h.div_ceil(64), patch_rows.div_ceil(16), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        } else {
            self.patch_embed.run(
                s,
                blas,
                dense(&ws.patches, s, [patch_rows, patch_dim])?,
                &mut TensorMut(dense_at(
                    &ws.x_a,
                    s,
                    [patch_rows, h],
                    prefix_rows * h as usize,
                )?),
            )?;
        }
        if !self.positions.is_empty() {
            let count = i64::from(self.cfg.total_rows(self.image_side)?) * i64::from(h);
            unsafe {
                s.launch_builder(&self.add)
                    .arg(&ws.x_a)
                    .arg(&self.positions)
                    .arg(&count)
                    .arg(&1.0f32)
                    .launch(grid((count as usize).div_ceil(256), 256))?;
            }
        }
        if let Some(norm) = &self.pre_norm {
            self.layer_norm(
                s,
                norm,
                &ws.x_a,
                &ws.x_b,
                self.cfg.total_rows(self.image_side)?,
            )?;
            std::mem::swap(&mut ws.x_a, &mut ws.x_b);
        }
        Ok(())
    }

    fn transform(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoWorkspace<T>,
        rope_override: Option<&CudaSlice<T>>,
        capture_layers: bool,
        mut tap: Option<&mut VisionLayerTap<'_, T>>,
    ) -> Result<[Option<Vec<f32>>; 2]> {
        let rows = self.cfg.total_rows(self.image_side)?;
        let h = self.cfg.hidden_size;
        let heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim();
        let inter = self.cfg.intermediate_size;
        let absolute = self.cfg.position_size > 0;
        let _ = i32::try_from(u64::from(rows) * u64::from(h))
            .context("DINO activation element count exceeds i32")?;
        if let Some(rope) = rope_override {
            let expected = (rows as usize)
                .checked_mul(head_dim as usize)
                .context("DINO RoPE override length overflow")?;
            ensure!(
                !absolute && rope.len() == expected,
                "DINO RoPE override length {} != expected {expected}",
                rope.len()
            );
        }
        let rope_slice = rope_override.unwrap_or(&ws.rope_table);
        let mut layer0 = None;
        let mut layer15 = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            self.layer_norm(s, &layer.norm1, &ws.x_a, &ws.x_b, rows)?;
            layer.q.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(dense(&ws.x_c, s, [rows, h])?),
            )?;
            layer.k.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(stage_view(&ws.mlp_a, s, [rows, h])?),
            )?;
            if let Some(bias) = &layer.k_bias {
                unsafe {
                    s.launch_builder(
                        layer
                            .q
                            .f32_bias
                            .as_ref()
                            .context("F32 key bias binding missing")?,
                    )
                    .arg(&ws.mlp_a)
                    .arg(bias)
                    .arg(&ws.mlp_a)
                    .arg(&rows)
                    .arg(&h)
                    .launch(grid(
                        (rows as usize * h as usize).div_ceil(256).min(65535),
                        256,
                    ))?;
                }
            }
            layer.v.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(stage_view(&ws.mlp_b, s, [rows, h])?),
            )?;
            if !absolute {
                unsafe {
                    s.launch_builder(&self.rotary_prefix)
                        .arg(&ws.x_c)
                        .arg(&ws.mlp_a)
                        .arg(&ws.mlp_b)
                        .arg(&ws.k_cache)
                        .arg(&ws.v_cache)
                        .arg(rope_slice)
                        .arg(&0i32)
                        .arg(&i32::try_from(rows)?)
                        .arg(&i32::try_from(heads)?)
                        .arg(&i32::try_from(heads)?)
                        .arg(&i32::try_from(head_dim)?)
                        .arg(&i32::try_from(head_dim)?)
                        .arg(&i32::try_from(rows)?)
                        .launch(grid(
                            (u64::from(rows) * u64::from(2 * heads) * u64::from(head_dim))
                                .div_ceil(256) as usize,
                            256,
                        ))?;
                }
            }
            T::attention_run(
                &mut ws.flash_d64,
                s,
                blas,
                DinoAttentionBuffers {
                    q: &ws.x_c,
                    k: if absolute { &ws.mlp_a } else { &ws.k_cache },
                    v: if absolute { &ws.mlp_b } else { &ws.v_cache },
                    output: &mut ws.x_b,
                    token_major_kv: absolute,
                },
                [rows, heads, head_dim],
            )?;
            layer.o.run(
                s,
                blas,
                dense(&ws.x_b, s, [rows, h])?,
                &mut TensorMut(dense(&ws.x_c, s, [rows, h])?),
            )?;
            self.scale_residual(s, &ws.x_a, &ws.x_c, &layer.scale1, rows)?;
            self.layer_norm(s, &layer.norm2, &ws.x_a, &ws.x_b, rows)?;
            if let Some(gate) = &layer.gate {
                gate.run(
                    s,
                    blas,
                    dense(&ws.x_b, s, [rows, h])?,
                    &mut TensorMut(dense(&ws.mlp_a, s, [rows, inter])?),
                )?;
                layer.up.run(
                    s,
                    blas,
                    dense(&ws.x_b, s, [rows, h])?,
                    &mut TensorMut(dense(&ws.mlp_b, s, [rows, inter])?),
                )?;
                let mlp_elems = (rows * inter) as usize;
                let cfg = crate::backend::cuda::ops::silu_mul_split_grid(
                    mlp_elems,
                    ws.mlp_a.device_ptr(s).0,
                    ws.mlp_b.device_ptr(s).0,
                    ws.mlp_c.device_ptr(s).0,
                )?;
                let mlp_count = i32::try_from(mlp_elems)?;
                unsafe {
                    s.launch_builder(&self.silu_mul_split)
                        .arg(&ws.mlp_a)
                        .arg(&ws.mlp_b)
                        .arg(&ws.mlp_c)
                        .arg(&mlp_count)
                        .arg(&0i32)
                        .launch(cfg)?;
                }
            } else {
                ensure!(T::F32, "un-gated GELU MLP requires F32");
                blas.linear_f32(
                    dino_tensor_cast(dense(&layer.up.weight, s, layer.up.shape)?)?,
                    dino_tensor_cast(dense(&ws.x_b, s, [rows, h])?)?,
                    &mut TensorMut(dino_tensor_cast(dense(&ws.mlp_b, s, [rows, inter])?)?),
                )?;
                let gelu_elems = u32::try_from(u64::from(rows) * u64::from(inter))
                    .context("DINO GELU element count exceeds u32")?;
                unsafe {
                    s.launch_builder(&self.gelu)
                        .arg(&ws.mlp_b)
                        .arg(&layer.up.bias)
                        .arg(&ws.mlp_b)
                        .arg(&rows)
                        .arg(&inter)
                        .launch(grid((gelu_elems as usize).div_ceil(256).min(65535), 256))?;
                }
            }
            let mlp_out = if layer.gate.is_some() {
                &ws.mlp_c
            } else {
                &ws.mlp_b
            };
            layer.down.run(
                s,
                blas,
                dense(mlp_out, s, [rows, inter])?,
                &mut TensorMut(dense(&ws.x_c, s, [rows, h])?),
            )?;
            self.scale_residual(s, &ws.x_a, &ws.x_c, &layer.scale2, rows)?;
            if let Some(tap) = &mut tap {
                tap(idx, &ws.x_a)?;
            }
            if capture_layers && idx == 0 {
                layer0 = Some(
                    s.clone_dtoh(&ws.x_a)?
                        .into_iter()
                        .map(T::into_float)
                        .collect(),
                );
            } else if capture_layers && idx == 15 {
                layer15 = Some(
                    s.clone_dtoh(&ws.x_a)?
                        .into_iter()
                        .map(T::into_float)
                        .collect(),
                );
            }
        }
        let output_rows = if self.cfg.model_type == "clip" {
            1
        } else {
            rows
        };
        if self.final_affine {
            self.layer_norm(s, &self.final_norm, &ws.x_a, &ws.x_b, output_rows)?;
        }
        if self.cfg.position_size > 0 {
            unsafe {
                s.launch_builder(&self.unit_norm)
                    .arg(&ws.x_b)
                    .arg(&self.unit_gamma)
                    .arg(&ws.feature1)
                    .arg(&i32::try_from(output_rows)?)
                    .arg(&1i32)
                    .arg(&i32::try_from(h)?)
                    .arg(&1.0f32)
                    .arg(&1e-12f32)
                    .arg(&0i32)
                    .launch(grid(output_rows as usize, 256))?;
            }
            ws.completed_encodes += 1;
            return Ok([layer0, layer15]);
        }
        let total_elems = rows * h;
        let last = if self.final_affine { &ws.x_b } else { &ws.x_a };
        let source_ptr = if T::F32 {
            last.device_ptr(s).0
        } else {
            unsafe {
                s.launch_builder(&self.upcast_f32)
                    .arg(last)
                    .arg(&ws.feature1)
                    .arg(&total_elems)
                    .launch(grid((total_elems as usize).div_ceil(256).min(65535), 256))?;
            }
            ws.feature1.device_ptr(s).0
        };
        unsafe {
            s.launch_builder(&self.layer_norm_f32)
                .arg(&source_ptr)
                .arg(&0u64)
                .arg(&0u64)
                .arg(&ws.feature1)
                .arg(&rows)
                .arg(&1u32)
                .arg(&h)
                .arg(&u64::from(h))
                .arg(&u64::from(h))
                .arg(&1u64)
                .arg(&u64::from(h))
                .arg(&u64::from(h))
                .arg(&1u64)
                .arg(&self.cfg.layer_norm_eps)
                .launch(grid(rows as usize, 256))?;
        }
        ws.completed_encodes += 1;
        Ok([layer0, layer15])
    }

    pub fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoWorkspace<T>,
        chw_f32: &[f32],
        rope_override: Option<&CudaSlice<T>>,
        capture_layers: bool,
    ) -> Result<DinoV3Output> {
        self.stage_input(s, ws, chw_f32)?;
        self.embed(s, blas, ws)?;
        let [layer0, layer15] = self.transform(s, blas, ws, rope_override, capture_layers, None)?;
        Ok(DinoV3Output {
            layer0,
            layer15,
            feature1: s.clone_dtoh(&ws.feature1)?,
        })
    }
}

#[derive(Clone, Copy)]
struct Conv2dGeom {
    h: u32,
    w: u32,
    c_in: u32,
    c_out: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    pad: [u32; 4],
}

impl Conv2dGeom {
    fn out_hw(self) -> (u32, u32) {
        (
            (self.h + self.pad[0] + self.pad[1] - self.kh) / self.sh + 1,
            (self.w + self.pad[2] + self.pad[3] - self.kw) / self.sw + 1,
        )
    }

    fn strip_h(self, strip_pixels: u32) -> u32 {
        let (out_h, out_w) = self.out_hw();
        (strip_pixels / out_w).min(out_h)
    }
}

struct VaeResnetBlock {
    norm1: AffineWeights,
    conv1: BiasedWeight,
    norm2: AffineWeights,
    conv2: BiasedWeight,
    shortcut: Option<BiasedWeight>,
    h: u32,
    w: u32,
    c_in: u32,
    c_out: u32,
}

struct VaeDownBlock {
    resnets: [VaeResnetBlock; 2],
    downsampler: Option<(BiasedWeight, u32, u32, u32)>,
}

struct VaeMidAttn {
    group_norm: AffineWeights,
    to_q: BiasedWeight,
    to_k: BiasedWeight,
    to_v: BiasedWeight,
    to_out: BiasedWeight,
}

pub struct Flux2VaeWorkspace {
    pub strip_pixels: u32,
    input_chw: CudaSlice<f32>,
    buf_0: CudaSlice<bf16>,
    buf_1: CudaSlice<bf16>,
    buf_2: CudaSlice<bf16>,
    im2col: CudaSlice<bf16>,
    mid_v: CudaSlice<bf16>,
    noise_nchw: CudaSlice<bf16>,
    moments_nchw: CudaSlice<bf16>,
    feature2: CudaSlice<f32>,
    flash_d512: Flash,
}

pub struct Flux2VaeEncoder {
    cfg: Flux2VaeConfig,
    prefix_rows: usize,
    conv_in: BiasedWeight,
    down_blocks: Vec<VaeDownBlock>,
    mid_resnet0: VaeResnetBlock,
    mid_attn: VaeMidAttn,
    mid_resnet1: VaeResnetBlock,
    conv_norm_out: AffineWeights,
    conv_out: BiasedWeight,
    quant_conv: BiasedWeight,
    bn_mean: CudaSlice<bf16>,
    bn_var: CudaSlice<bf16>,
    residual_fn: CudaFunction,
    chw_scale_shift: CudaFunction,
    im2col_fn: CudaFunction,
    group_norm_fn: CudaFunction,
    act_fn: CudaFunction,
    diag_gauss_bn_fn: CudaFunction,
}

pub struct Flux2VaeOutput {
    pub moments_f32: Vec<f32>,
    pub feature2_f32: Vec<f32>,
}

impl Flux2VaeEncoder {
    fn prepare_conv_strips(
        s: &Arc<CudaStream>,
        blas: &mut Blas,
        conv: &BiasedWeight,
        out_h: u32,
        out_w: u32,
        strip_pixels: u32,
    ) -> Result<()> {
        let strip_h = (strip_pixels / out_w).min(out_h);
        ensure!(
            strip_h > 0,
            "FLUX.2 VAE strip_pixels={strip_pixels} cannot cover row width {out_w}"
        );
        conv.prepare(s, blas, strip_h * out_w)?;
        let rem_h = out_h % strip_h;
        if rem_h > 0 {
            conv.prepare(s, blas, rem_h * out_w)?;
        }
        Ok(())
    }

    fn load_resnet(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        blas: &mut Blas,
        prefix: &str,
        hw_c: (u32, u32, u32, u32),
        strip_pixels: u32,
    ) -> Result<VaeResnetBlock> {
        let (h, w, c_in, c_out) = hw_c;
        let norm1 = load_affine_weights(loader, s, &format!("{prefix}.norm1"), c_in)?;
        let conv1 = load_biased_weight(
            loader,
            s,
            &format!("{prefix}.conv1"),
            [c_out, c_in * 9],
            &[c_out as usize, c_in as usize, 3, 3],
            LinearBiasMode::AfterOutputRound,
            None,
        )?;
        let norm2 = load_affine_weights(loader, s, &format!("{prefix}.norm2"), c_out)?;
        let conv2 = load_biased_weight(
            loader,
            s,
            &format!("{prefix}.conv2"),
            [c_out, c_out * 9],
            &[c_out as usize, c_out as usize, 3, 3],
            LinearBiasMode::AfterOutputRound,
            None,
        )?;
        Self::prepare_conv_strips(s, blas, &conv1, h, w, strip_pixels)?;
        Self::prepare_conv_strips(s, blas, &conv2, h, w, strip_pixels)?;
        let shortcut = if c_in != c_out {
            let sc = load_biased_weight(
                loader,
                s,
                &format!("{prefix}.conv_shortcut"),
                [c_out, c_in],
                &[c_out as usize, c_in as usize, 1, 1],
                LinearBiasMode::AfterOutputRound,
                None,
            )?;
            sc.prepare(s, blas, h * w)?;
            Some(sc)
        } else {
            None
        };
        Ok(VaeResnetBlock {
            norm1,
            conv1,
            norm2,
            conv2,
            shortcut,
            h,
            w,
            c_in,
            c_out,
        })
    }

    pub fn load(
        device: &Device,
        blas: &mut Blas,
        cfg: Flux2VaeConfig,
        prefix_rows: usize,
        safetensors_bytes: &[u8],
        reserve_bytes: usize,
    ) -> Result<(Self, Flux2VaeWorkspace)> {
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "Flux2VaeEncoder requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        let s = &device.stream;
        let mut loader = SafetensorsLoader::new(safetensors_bytes)?;
        let names: Vec<String> = loader.remaining.iter().cloned().collect();
        let mut removed_decoder = 0usize;
        for name in names {
            if name.starts_with("decoder.") || name.starts_with("post_quant_conv.") {
                let shape = loader.st.tensor(&name)?.shape().to_vec();
                loader.remove_unused(&name, &shape)?;
                removed_decoder += 1;
            }
        }
        ensure!(
            removed_decoder == 140,
            "unexpected FLUX.2 VAE decoder key count {removed_decoder}"
        );
        let sample_size = cfg.sample_size;
        let in_ch = cfg.in_channels;
        let latent_side = cfg.latent_side();
        let latent_spatial = cfg.latent_spatial();
        let mid_ch = cfg.mid_channels();
        let quant_ch = cfg.quant_channels();
        let bn_ch = cfg.bn_channels();
        let feature2_rows = prefix_rows
            .checked_add(cfg.patch_rows() as usize)
            .context("feature2 row count overflow")?;
        let input_chw_elems = (in_ch as usize) * (sample_size as usize) * (sample_size as usize);
        let max_map = cfg.max_feature_elements();
        let mid_v_elems = (latent_spatial as usize) * (mid_ch as usize);
        let noise_elems = (cfg.latent_channels as usize) * (latent_spatial as usize);
        let moments_elems = (quant_ch as usize) * (latent_spatial as usize);
        let feature2_elems = feature2_rows * (bn_ch as usize);
        let base_ws = cfg.base_workspace_bytes(prefix_rows)?;
        let weight_bytes = cfg
            .expected_loaded_elements()
            .checked_mul(size_of::<bf16>())
            .context("FLUX.2 VAE weight bytes overflow")?;
        let flash_lse_bytes = (latent_spatial as usize) * size_of::<f32>();
        let fixed_bytes = base_ws
            .checked_add(weight_bytes)
            .and_then(|n| n.checked_add(flash_lse_bytes))
            .context("FLUX.2 VAE fixed bytes overflow")?;
        let (free, _) = device.ctx.mem_get_info()?;
        let avail = free.saturating_sub(reserve_bytes);
        let avail_im2col = avail
            .checked_sub(fixed_bytes)
            .context("FLUX.2 VAE weights and fixed workspace exceed available device memory")?;
        let max_c_stage = cfg
            .block_out_channels
            .iter()
            .position(|&c| c == mid_ch)
            .context("mid_channels missing from block_out_channels")?;
        let peak_max_c_side = (sample_size >> max_c_stage) as usize;
        let peak_max_c_pixels = peak_max_c_side
            .checked_mul(peak_max_c_side)
            .context("FLUX.2 VAE peak spatial pixels overflow")?;
        let col_bytes = (mid_ch as usize) * 9 * size_of::<bf16>();
        let min_strip_pixels = (sample_size as usize).max((latent_spatial as usize).div_ceil(9));
        let max_fit_pixels =
            (avail_im2col / col_bytes).min(peak_max_c_pixels.max(min_strip_pixels));
        ensure!(
            max_fit_pixels >= min_strip_pixels,
            "FLUX.2 VAE im2col workspace does not fit required {min_strip_pixels} strip pixels ({avail_im2col} B available)"
        );
        let max_fit_u32 = u32::try_from(max_fit_pixels).unwrap_or(u32::MAX);
        let strip_pixels = (1u32 << max_fit_u32.ilog2()).max(u32::try_from(min_strip_pixels)?);

        let c0_init = cfg.block_out_channels[0];
        let conv_in = load_biased_weight(
            &mut loader,
            s,
            "encoder.conv_in",
            [c0_init, in_ch * 9],
            &[c0_init as usize, in_ch as usize, 3, 3],
            LinearBiasMode::AfterOutputRound,
            None,
        )?;
        Self::prepare_conv_strips(s, blas, &conv_in, sample_size, sample_size, strip_pixels)?;
        let num_stages = cfg.block_out_channels.len();
        let mut down_blocks = Vec::with_capacity(num_stages);
        for (idx, &c1) in cfg.block_out_channels.iter().enumerate() {
            let hw = sample_size >> idx;
            let c0 = if idx == 0 {
                c0_init
            } else {
                cfg.block_out_channels[idx - 1]
            };
            let has_down = idx + 1 < num_stages;
            let p = format!("encoder.down_blocks.{idx}");
            let r0 = Self::load_resnet(
                &mut loader,
                s,
                blas,
                &format!("{p}.resnets.0"),
                (hw, hw, c0, c1),
                strip_pixels,
            )?;
            let r1 = Self::load_resnet(
                &mut loader,
                s,
                blas,
                &format!("{p}.resnets.1"),
                (hw, hw, c1, c1),
                strip_pixels,
            )?;
            let downsampler = if has_down {
                let conv = load_biased_weight(
                    &mut loader,
                    s,
                    &format!("{p}.downsamplers.0.conv"),
                    [c1, c1 * 9],
                    &[c1 as usize, c1 as usize, 3, 3],
                    LinearBiasMode::AfterOutputRound,
                    None,
                )?;
                let out_hw = hw / 2;
                Self::prepare_conv_strips(s, blas, &conv, out_hw, out_hw, strip_pixels)?;
                Some((conv, hw, hw, c1))
            } else {
                None
            };
            down_blocks.push(VaeDownBlock {
                resnets: [r0, r1],
                downsampler,
            });
        }
        let mid_resnet0 = Self::load_resnet(
            &mut loader,
            s,
            blas,
            "encoder.mid_block.resnets.0",
            (latent_side, latent_side, mid_ch, mid_ch),
            strip_pixels,
        )?;
        let mcu = mid_ch as usize;
        let mid_attn = VaeMidAttn {
            group_norm: load_affine_weights(
                &mut loader,
                s,
                "encoder.mid_block.attentions.0.group_norm",
                mid_ch,
            )?,
            to_q: load_biased_weight(
                &mut loader,
                s,
                "encoder.mid_block.attentions.0.to_q",
                [mid_ch, mid_ch],
                &[mcu, mcu],
                LinearBiasMode::BeforeOutputRound,
                None,
            )?,
            to_k: load_biased_weight(
                &mut loader,
                s,
                "encoder.mid_block.attentions.0.to_k",
                [mid_ch, mid_ch],
                &[mcu, mcu],
                LinearBiasMode::BeforeOutputRound,
                None,
            )?,
            to_v: load_biased_weight(
                &mut loader,
                s,
                "encoder.mid_block.attentions.0.to_v",
                [mid_ch, mid_ch],
                &[mcu, mcu],
                LinearBiasMode::BeforeOutputRound,
                None,
            )?,
            to_out: load_biased_weight(
                &mut loader,
                s,
                "encoder.mid_block.attentions.0.to_out.0",
                [mid_ch, mid_ch],
                &[mcu, mcu],
                LinearBiasMode::BeforeOutputRound,
                None,
            )?,
        };
        for w in [
            &mid_attn.to_q,
            &mid_attn.to_k,
            &mid_attn.to_v,
            &mid_attn.to_out,
        ] {
            w.prepare(s, blas, latent_spatial)?;
        }
        let mid_resnet1 = Self::load_resnet(
            &mut loader,
            s,
            blas,
            "encoder.mid_block.resnets.1",
            (latent_side, latent_side, mid_ch, mid_ch),
            strip_pixels,
        )?;
        let conv_norm_out = load_affine_weights(&mut loader, s, "encoder.conv_norm_out", mid_ch)?;
        let qcu = quant_ch as usize;
        let conv_out = load_biased_weight(
            &mut loader,
            s,
            "encoder.conv_out",
            [quant_ch, mid_ch * 9],
            &[qcu, mcu, 3, 3],
            LinearBiasMode::AfterOutputRound,
            None,
        )?;
        Self::prepare_conv_strips(s, blas, &conv_out, latent_side, latent_side, strip_pixels)?;
        let quant_conv = load_biased_weight(
            &mut loader,
            s,
            "quant_conv",
            [quant_ch, quant_ch],
            &[qcu, qcu, 1, 1],
            LinearBiasMode::AfterOutputRound,
            None,
        )?;
        quant_conv.prepare(s, blas, latent_spatial)?;
        let bn_mean = loader.take_bf16(s, "bn.running_mean", &[bn_ch as usize])?;
        let bn_var = loader.take_bf16(s, "bn.running_var", &[bn_ch as usize])?;
        loader.remove_unused("bn.num_batches_tracked", &[])?;
        ensure!(
            loader.remaining.is_empty(),
            "unconsumed FLUX.2 VAE encoder keys: {:?}",
            loader.remaining
        );
        let expected_elems = cfg.expected_loaded_elements();
        ensure!(
            loader.loaded_elements == expected_elems,
            "FLUX.2 VAE loaded element count {} != {expected_elems}",
            loader.loaded_elements
        );
        let ws = Flux2VaeWorkspace {
            strip_pixels,
            input_chw: s.alloc_zeros(input_chw_elems)?,
            buf_0: s.alloc_zeros(max_map)?,
            buf_1: s.alloc_zeros(max_map)?,
            buf_2: s.alloc_zeros(max_map)?,
            im2col: s.alloc_zeros((strip_pixels as usize) * mcu * 9)?,
            mid_v: s.alloc_zeros(mid_v_elems)?,
            noise_nchw: s.alloc_zeros(noise_elems)?,
            moments_nchw: s.alloc_zeros(moments_elems)?,
            feature2: s.alloc_zeros(feature2_elems)?,
            flash_d512: Flash::new_with_score(
                s.clone(),
                latent_spatial as usize,
                1,
                1,
                mcu,
                Score::from_tokens((mid_ch as f32).sqrt().recip(), None)?,
                latent_spatial as usize,
            )?,
        };
        let vis_mod = cubin::module(&device.ctx, "vision_ops")?;
        let q38_mod = cubin::module(&device.ctx, "q38_common")?;
        let norm_mod = cubin::module(&device.ctx, "norm")?;
        let im2col_bytes = (strip_pixels as usize) * mcu * 9 * size_of::<bf16>();
        let ws_bytes = base_ws + im2col_bytes;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "I1_LOAD component=flux2_vae tensors={} elems={} weight_bytes={} base_ws={} im2col_bytes={} ws_bytes={} strip_pixels={}",
                loader.loaded_tensors,
                loader.loaded_elements,
                loader.runtime_bytes,
                base_ws,
                im2col_bytes,
                ws_bytes,
                strip_pixels
            );
        }
        Ok((
            Self {
                cfg,
                prefix_rows,
                conv_in,
                down_blocks,
                mid_resnet0,
                mid_attn,
                mid_resnet1,
                conv_norm_out,
                conv_out,
                quant_conv,
                bn_mean,
                bn_var,
                residual_fn: norm_mod.load_function("residual")?,
                chw_scale_shift: vis_mod.load_function("chw_to_nhwc_scale_shift_bf16")?,
                im2col_fn: vis_mod.load_function("masked_strided_patch_bf16")?,
                group_norm_fn: q38_mod.load_function("group_norm_nhwc_bf16")?,
                act_fn: vis_mod.load_function("activation_bf16")?,
                diag_gauss_bn_fn: vis_mod.load_function("diagonal_gaussian_patch_bn_f32")?,
            },
            ws,
        ))
    }

    fn group_norm(
        &self,
        s: &Arc<CudaStream>,
        norm: &AffineWeights,
        input: &CudaSlice<bf16>,
        output: &CudaSlice<bf16>,
        hw_c: (u32, u32, u32),
    ) -> Result<()> {
        let (h, w, c) = hw_c;
        let spatial = h * w;
        let groups = self.cfg.norm_num_groups;
        unsafe {
            s.launch_builder(&self.group_norm_fn)
                .arg(input)
                .arg(&norm.weight)
                .arg(&norm.bias)
                .arg(output)
                .arg(&1u32)
                .arg(&spatial)
                .arg(&c)
                .arg(&groups)
                .arg(&1e-6f32)
                .launch(grid(groups as usize, 256))?;
        }
        Ok(())
    }

    fn silu_in_place(
        &self,
        s: &Arc<CudaStream>,
        buf: &CudaSlice<bf16>,
        rows: u32,
        width: u32,
    ) -> Result<()> {
        let count = u64::from(rows) * u64::from(width);
        unsafe {
            s.launch_builder(&self.act_fn)
                .arg(buf)
                .arg(buf)
                .arg(&rows)
                .arg(&width)
                .arg(&1i32)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        Ok(())
    }

    fn add_in_place(
        &self,
        s: &Arc<CudaStream>,
        dst: &CudaSlice<bf16>,
        src: &CudaSlice<bf16>,
        count: u32,
    ) -> Result<()> {
        let n = i32::try_from(count)?;
        unsafe {
            s.launch_builder(&self.residual_fn)
                .arg(dst)
                .arg(src)
                .arg(&n)
                .launch(flat((count as usize).div_ceil(8)))?;
        }
        Ok(())
    }

    fn conv2d(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        conv: &BiasedWeight,
        buffers: (&CudaSlice<bf16>, &CudaSlice<bf16>, &CudaSlice<bf16>),
        geom: Conv2dGeom,
        strip_pixels: u32,
    ) -> Result<()> {
        let (input, im2col, output) = buffers;
        if geom.kh == 1 && geom.kw == 1 && geom.sh == 1 && geom.sw == 1 && geom.pad == [0; 4] {
            let rows = geom.h * geom.w;
            return conv.run(
                s,
                blas,
                stage_view(input, s, [rows, geom.c_in])?,
                &mut TensorMut(stage_view(output, s, [rows, geom.c_out])?),
            );
        }
        let (out_h, out_w) = geom.out_hw();
        let strip_h = geom.strip_h(strip_pixels);
        ensure!(
            strip_h > 0,
            "FLUX.2 VAE im2col strip_h is zero for width {out_w} and strip_pixels={strip_pixels}"
        );
        let col_width = geom.c_in * geom.kh * geom.kw;
        let mut y0 = 0u32;
        while y0 < out_h {
            let yc = strip_h.min(out_h - y0);
            let strip_rows = yc * out_w;
            let count = u64::from(strip_rows) * u64::from(col_width);
            unsafe {
                s.launch_builder(&self.im2col_fn)
                    .arg(input)
                    .arg(&0u64)
                    .arg(im2col)
                    .arg(&geom.h)
                    .arg(&geom.w)
                    .arg(&geom.c_in)
                    .arg(&geom.kh)
                    .arg(&geom.kw)
                    .arg(&geom.sh)
                    .arg(&geom.sw)
                    .arg(&geom.pad[0])
                    .arg(&geom.pad[1])
                    .arg(&geom.pad[2])
                    .arg(&geom.pad[3])
                    .arg(&y0)
                    .arg(&yc)
                    .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
            }
            let out_offset =
                usize::try_from(u64::from(y0) * u64::from(out_w) * u64::from(geom.c_out))?;
            conv.run(
                s,
                blas,
                stage_view(im2col, s, [strip_rows, col_width])?,
                &mut TensorMut(dense_at(output, s, [strip_rows, geom.c_out], out_offset)?),
            )?;
            y0 += yc;
        }
        Ok(())
    }

    fn run_resnet(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        block: &VaeResnetBlock,
        ws: &mut Flux2VaeWorkspace,
    ) -> Result<()> {
        let rows = block.h * block.w;
        let sp = ws.strip_pixels;
        self.group_norm(
            s,
            &block.norm1,
            &ws.buf_0,
            &ws.buf_1,
            (block.h, block.w, block.c_in),
        )?;
        self.silu_in_place(s, &ws.buf_1, rows, block.c_in)?;
        self.conv2d(
            s,
            blas,
            &block.conv1,
            (&ws.buf_1, &ws.im2col, &ws.buf_2),
            Conv2dGeom {
                h: block.h,
                w: block.w,
                c_in: block.c_in,
                c_out: block.c_out,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                pad: [1, 1, 1, 1],
            },
            sp,
        )?;
        self.group_norm(
            s,
            &block.norm2,
            &ws.buf_2,
            &ws.buf_1,
            (block.h, block.w, block.c_out),
        )?;
        self.silu_in_place(s, &ws.buf_1, rows, block.c_out)?;
        self.conv2d(
            s,
            blas,
            &block.conv2,
            (&ws.buf_1, &ws.im2col, &ws.buf_2),
            Conv2dGeom {
                h: block.h,
                w: block.w,
                c_in: block.c_out,
                c_out: block.c_out,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                pad: [1, 1, 1, 1],
            },
            sp,
        )?;
        if let Some(sc) = &block.shortcut {
            self.conv2d(
                s,
                blas,
                sc,
                (&ws.buf_0, &ws.im2col, &ws.buf_1),
                Conv2dGeom {
                    h: block.h,
                    w: block.w,
                    c_in: block.c_in,
                    c_out: block.c_out,
                    kh: 1,
                    kw: 1,
                    sh: 1,
                    sw: 1,
                    pad: [0, 0, 0, 0],
                },
                sp,
            )?;
            self.add_in_place(s, &ws.buf_1, &ws.buf_2, rows * block.c_out)?;
            std::mem::swap(&mut ws.buf_0, &mut ws.buf_1);
        } else {
            self.add_in_place(s, &ws.buf_0, &ws.buf_2, rows * block.c_out)?;
        }
        Ok(())
    }

    pub fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut Flux2VaeWorkspace,
        chw_f32: &[f32],
        noise_bf16: &[bf16],
        downsample_pad: [u32; 4],
    ) -> Result<Flux2VaeOutput> {
        let sample_size = self.cfg.sample_size;
        let in_ch = self.cfg.in_channels;
        let c0_init = self.cfg.block_out_channels[0];
        let latent_side = self.cfg.latent_side();
        let latent_spatial = self.cfg.latent_spatial();
        let mid_ch = self.cfg.mid_channels();
        let quant_ch = self.cfg.quant_channels();
        let latent_ch = self.cfg.latent_channels;
        let bn_ch = self.cfg.bn_channels() as usize;
        ensure!(
            chw_f32.len() == ws.input_chw.len(),
            "FLUX.2 VAE input_chw length {} != expected {}",
            chw_f32.len(),
            ws.input_chw.len()
        );
        ensure!(
            noise_bf16.len() == ws.noise_nchw.len(),
            "FLUX.2 VAE noise_bf16 length {} != expected {}",
            noise_bf16.len(),
            ws.noise_nchw.len()
        );
        ensure!(
            downsample_pad[0] + downsample_pad[1] == 1
                && downsample_pad[2] + downsample_pad[3] == 1,
            "FLUX.2 VAE downsample_pad {downsample_pad:?} must sum to 1 per spatial axis"
        );

        s.memcpy_htod(chw_f32, &mut ws.input_chw)?;
        s.memcpy_htod(noise_bf16, &mut ws.noise_nchw)?;
        let in_elems = u64::from(in_ch) * u64::from(sample_size) * u64::from(sample_size);
        unsafe {
            s.launch_builder(&self.chw_scale_shift)
                .arg(&ws.input_chw)
                .arg(&ws.buf_1)
                .arg(&in_ch)
                .arg(&sample_size)
                .arg(&sample_size)
                .arg(&2.0f32)
                .arg(&-1.0f32)
                .launch(grid(in_elems.div_ceil(256).min(65535) as usize, 256))?;
        }
        let sp = ws.strip_pixels;
        self.conv2d(
            s,
            blas,
            &self.conv_in,
            (&ws.buf_1, &ws.im2col, &ws.buf_0),
            Conv2dGeom {
                h: sample_size,
                w: sample_size,
                c_in: in_ch,
                c_out: c0_init,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                pad: [1, 1, 1, 1],
            },
            sp,
        )?;
        for stage in &self.down_blocks {
            for r in &stage.resnets {
                self.run_resnet(s, blas, r, ws)?;
            }
            if let Some((conv, h, w, c)) = &stage.downsampler {
                self.conv2d(
                    s,
                    blas,
                    conv,
                    (&ws.buf_0, &ws.im2col, &ws.buf_1),
                    Conv2dGeom {
                        h: *h,
                        w: *w,
                        c_in: *c,
                        c_out: *c,
                        kh: 3,
                        kw: 3,
                        sh: 2,
                        sw: 2,
                        pad: downsample_pad,
                    },
                    sp,
                )?;
                std::mem::swap(&mut ws.buf_0, &mut ws.buf_1);
            }
        }
        self.run_resnet(s, blas, &self.mid_resnet0, ws)?;
        self.group_norm(
            s,
            &self.mid_attn.group_norm,
            &ws.buf_0,
            &ws.buf_1,
            (latent_side, latent_side, mid_ch),
        )?;
        self.mid_attn.to_q.run(
            s,
            blas,
            stage_view(&ws.buf_1, s, [latent_spatial, mid_ch])?,
            &mut TensorMut(stage_view(&ws.buf_2, s, [latent_spatial, mid_ch])?),
        )?;
        self.mid_attn.to_k.run(
            s,
            blas,
            stage_view(&ws.buf_1, s, [latent_spatial, mid_ch])?,
            &mut TensorMut(stage_view(&ws.im2col, s, [latent_spatial, mid_ch])?),
        )?;
        self.mid_attn.to_v.run(
            s,
            blas,
            stage_view(&ws.buf_1, s, [latent_spatial, mid_ch])?,
            &mut TensorMut(dense(&ws.mid_v, s, [latent_spatial, mid_ch])?),
        )?;
        ws.flash_d512.run(
            &ws.buf_2,
            mid_ch as usize,
            &ws.im2col,
            &ws.mid_v,
            &mut ws.buf_1,
            Shape {
                rows: latent_spatial as usize,
                start: 0,
                capacity: latent_spatial as usize,
                q_heads: 1,
                kv_heads: 1,
                head_dim: mid_ch as usize,
                causal: false,
                window_left: None,
            },
        )?;
        self.mid_attn.to_out.run(
            s,
            blas,
            stage_view(&ws.buf_1, s, [latent_spatial, mid_ch])?,
            &mut TensorMut(stage_view(&ws.buf_2, s, [latent_spatial, mid_ch])?),
        )?;
        self.add_in_place(s, &ws.buf_0, &ws.buf_2, latent_spatial * mid_ch)?;
        self.run_resnet(s, blas, &self.mid_resnet1, ws)?;
        self.group_norm(
            s,
            &self.conv_norm_out,
            &ws.buf_0,
            &ws.buf_1,
            (latent_side, latent_side, mid_ch),
        )?;
        self.silu_in_place(s, &ws.buf_1, latent_spatial, mid_ch)?;
        self.conv2d(
            s,
            blas,
            &self.conv_out,
            (&ws.buf_1, &ws.im2col, &ws.buf_0),
            Conv2dGeom {
                h: latent_side,
                w: latent_side,
                c_in: mid_ch,
                c_out: quant_ch,
                kh: 3,
                kw: 3,
                sh: 1,
                sw: 1,
                pad: [1, 1, 1, 1],
            },
            sp,
        )?;
        self.conv2d(
            s,
            blas,
            &self.quant_conv,
            (&ws.buf_0, &ws.im2col, &ws.buf_1),
            Conv2dGeom {
                h: latent_side,
                w: latent_side,
                c_in: quant_ch,
                c_out: quant_ch,
                kh: 1,
                kw: 1,
                sh: 1,
                sw: 1,
                pad: [0, 0, 0, 0],
            },
            sp,
        )?;
        let prefix_elems = self.prefix_rows * bn_ch;
        if prefix_elems > 0 {
            s.memset_zeros(&mut ws.feature2.slice_mut(0..prefix_elems))?;
        }
        let (feat2_ptr, _feat2_guard) = ws.feature2.device_ptr(s);
        let feat2_patch_ptr = feat2_ptr + (prefix_elems * size_of::<f32>()) as u64;
        let count = u64::from(latent_ch) * u64::from(latent_spatial);
        unsafe {
            s.launch_builder(&self.diag_gauss_bn_fn)
                .arg(&ws.buf_1)
                .arg(&ws.noise_nchw)
                .arg(&self.bn_mean)
                .arg(&self.bn_var)
                .arg(&ws.moments_nchw)
                .arg(&feat2_patch_ptr)
                .arg(&latent_ch)
                .arg(&latent_side)
                .arg(&latent_side)
                .arg(&self.cfg.batch_norm_eps)
                .launch(grid(count.div_ceil(256).min(65535) as usize, 256))?;
        }
        let moments_f32 = s
            .clone_dtoh(&ws.moments_nchw)?
            .into_iter()
            .map(bf16::to_f32)
            .collect();
        let feature2_f32 = s.clone_dtoh(&ws.feature2)?;
        Ok(Flux2VaeOutput {
            moments_f32,
            feature2_f32,
        })
    }
}

trait DinoScalar:
    crate::backend::gpu::DeviceRepr + crate::backend::gpu::ValidAsZeroBits + Copy
{
    const F32: bool;
    type Attention;
    fn from_float(value: f32) -> Self;
    fn into_float(self) -> f32;
    fn attention_setup(
        stream: &Arc<CudaStream>,
        shape: [u32; 3],
        workspace_bytes: usize,
    ) -> Result<Self::Attention>;
    fn attention_run(
        attention: &mut Self::Attention,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        buffers: DinoAttentionBuffers<'_, Self>,
        shape: [u32; 3],
    ) -> Result<()>;
}

struct DinoAttentionBuffers<'a, T> {
    q: &'a CudaSlice<T>,
    k: &'a CudaSlice<T>,
    v: &'a CudaSlice<T>,
    output: &'a mut CudaSlice<T>,
    token_major_kv: bool,
}

impl DinoScalar for bf16 {
    const F32: bool = false;
    type Attention = Flash;
    fn from_float(value: f32) -> Self {
        Self::from_f32(value)
    }
    fn into_float(self) -> f32 {
        self.to_f32()
    }
    fn attention_setup(
        stream: &Arc<CudaStream>,
        [rows, heads, dim]: [u32; 3],
        _: usize,
    ) -> Result<Flash> {
        Flash::new_with_score(
            stream.clone(),
            rows as usize,
            heads as usize,
            heads as usize,
            dim as usize,
            Score::from_tokens((dim as f32).sqrt().recip(), None)?,
            rows as usize,
        )
    }
    fn attention_run(
        attention: &mut Flash,
        _: &Arc<CudaStream>,
        _: &Blas,
        b: DinoAttentionBuffers<'_, Self>,
        [rows, heads, dim]: [u32; 3],
    ) -> Result<()> {
        ensure!(!b.token_major_kv, "BF16 attention requires head-major KV");
        attention.run(
            b.q,
            (heads * dim) as usize,
            b.k,
            b.v,
            b.output,
            Shape {
                rows: rows as usize,
                start: 0,
                capacity: rows as usize,
                q_heads: heads as usize,
                kv_heads: heads as usize,
                head_dim: dim as usize,
                causal: false,
                window_left: None,
            },
        )
    }
}

#[cfg(feature = "cuda")]
impl DinoScalar for f32 {
    const F32: bool = true;
    type Attention = crate::backend::cuda::flash::F32Attention;
    fn from_float(value: f32) -> Self {
        value
    }
    fn into_float(self) -> f32 {
        self
    }
    fn attention_setup(
        stream: &Arc<CudaStream>,
        [rows, heads, dim]: [u32; 3],
        workspace_bytes: usize,
    ) -> Result<Self::Attention> {
        crate::backend::cuda::flash::F32Attention::new(
            stream.clone(),
            [heads, rows, rows, dim, dim],
            workspace_bytes,
        )
    }
    fn attention_run(
        attention: &mut Self::Attention,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        b: DinoAttentionBuffers<'_, Self>,
        [rows, heads, dim]: [u32; 3],
    ) -> Result<()> {
        let token_major = |buffer: &CudaSlice<f32>| -> Result<Tensor<f32, 3>> {
            unsafe {
                Tensor::new(
                    buffer.device_ptr(stream).0,
                    [heads, rows, dim],
                    [u64::from(dim), u64::from(heads) * u64::from(dim), 1],
                    buffer.len() as u64 * 4,
                )
            }
        };
        attention.run(
            blas,
            token_major(b.q)?,
            if b.token_major_kv {
                token_major(b.k)?
            } else {
                dense(b.k, stream, [heads, rows, dim])?
            },
            if b.token_major_kv {
                token_major(b.v)?
            } else {
                dense(b.v, stream, [heads, rows, dim])?
            },
            &mut TensorMut(token_major(b.output)?),
            crate::backend::cuda::flash::F32Mask {
                causal: false,
                valid_keys: rows,
                query_base: 0,
                window: 0,
            },
        )
    }
}

fn dino_tensor_cast<T: Copy, U: Copy, const R: usize>(
    tensor: Tensor<T, R>,
) -> Result<Tensor<U, R>> {
    ensure!(
        size_of::<T>() == size_of::<U>(),
        "DINO scalar binding mismatch"
    );
    unsafe { Tensor::new(tensor.ptr, tensor.shape, tensor.stride, tensor.span_bytes) }
}

pub struct DinoV3Encoder {
    inner: DinoEncoderStorage,
}

enum DinoEncoderStorage {
    Bf16(Box<DinoEncoder<bf16>>),
    #[cfg(feature = "cuda")]
    F32(Box<DinoEncoder<f32>>),
}

pub struct DinoV3Workspace {
    inner: DinoWorkspaceStorage,
}

enum DinoWorkspaceStorage {
    Bf16(Box<DinoWorkspace<bf16>>),
    #[cfg(feature = "cuda")]
    F32(Box<DinoWorkspace<f32>>),
}

#[derive(Clone, Copy)]
#[cfg(feature = "cuda")]
pub enum DinoV3OutputNormalization {
    LearnedThenUnit,
    UnitHidden,
}

impl DinoV3Encoder {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        cfg: VisionEncoderConfig,
        image_side: u32,
        bytes: &[u8],
    ) -> Result<(Self, DinoV3Workspace)> {
        let (encoder, workspace) =
            DinoEncoder::<bf16>::load(device, blas, common, cfg, image_side, bytes, true)?;
        Ok((
            Self {
                inner: DinoEncoderStorage::Bf16(Box::new(encoder)),
            },
            DinoV3Workspace {
                inner: DinoWorkspaceStorage::Bf16(Box::new(workspace)),
            },
        ))
    }
    #[cfg(feature = "cuda")]
    pub fn load_f32(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        cfg: VisionEncoderConfig,
        image_side: u32,
        bytes: &[u8],
        output: DinoV3OutputNormalization,
    ) -> Result<(Self, DinoV3Workspace)> {
        let (encoder, workspace) = DinoEncoder::<f32>::load(
            device,
            blas,
            common,
            cfg,
            image_side,
            bytes,
            matches!(output, DinoV3OutputNormalization::LearnedThenUnit),
        )?;
        Ok((
            Self {
                inner: DinoEncoderStorage::F32(Box::new(encoder)),
            },
            DinoV3Workspace {
                inner: DinoWorkspaceStorage::F32(Box::new(workspace)),
            },
        ))
    }
    pub fn encode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut DinoV3Workspace,
        chw_f32: &[f32],
        rope_override: Option<&CudaSlice<bf16>>,
        capture_layers: bool,
    ) -> Result<DinoV3Output> {
        match (&self.inner, &mut ws.inner) {
            (DinoEncoderStorage::Bf16(encoder), DinoWorkspaceStorage::Bf16(workspace)) => {
                encoder.encode(s, blas, workspace, chw_f32, rope_override, capture_layers)
            }
            #[cfg(feature = "cuda")]
            (DinoEncoderStorage::F32(encoder), DinoWorkspaceStorage::F32(workspace)) => {
                ensure!(
                    rope_override.is_none(),
                    "BF16 RoPE override for F32 encoder"
                );
                encoder.encode(s, blas, workspace, chw_f32, None, capture_layers)
            }
            #[cfg(feature = "cuda")]
            _ => bail!("DINO encoder/workspace precision mismatch"),
        }
    }
}

#[cfg(feature = "cuda")]
pub struct TrellisImageConditioner {
    stream: Arc<CudaStream>,
    encoder: DinoEncoder<f32>,
    workspace: DinoWorkspace<f32>,
    capture: Vec<CudaSlice<f32>>,
    captured_order: Vec<usize>,
    encoded: bool,
    pub allocated_bytes: usize,
}

#[cfg(feature = "cuda")]
pub struct TrellisConditioningStages {
    pub embedding: Vec<f32>,
    pub blocks: Vec<(usize, Vec<f32>)>,
    pub final_hidden: Vec<f32>,
    pub features: Vec<f32>,
}

#[cfg(feature = "cuda")]
impl TrellisImageConditioner {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        dino_dir: &std::path::Path,
        image_side: u32,
        captured_blocks: &[usize],
        limit: usize,
    ) -> Result<Self> {
        device.finish_upload()?;
        let (free_before, total) = device.ctx.mem_get_info()?;
        ensure!(
            limit > 0 && limit <= total,
            "invalid image conditioner device limit"
        );
        let cfg = VisionEncoderConfig::from_dir(dino_dir)?;
        ensure!(
            cfg.model_type == "dinov3_vit",
            "TRELLIS.2 image encoder family mismatch"
        );
        let last = cfg.num_hidden_layers - 1;
        for &block in captured_blocks {
            ensure!(
                block < cfg.num_hidden_layers,
                "captured block {block} out of range for {} layers",
                cfg.num_hidden_layers
            );
        }
        let non_last = captured_blocks
            .iter()
            .copied()
            .filter(|&block| block != last)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let rows = cfg.total_rows(image_side)? as usize * cfg.hidden_size as usize;
        let live = cfg.expected_loaded_elements() * 4
            + cfg.workspace_bytes(image_side)?
            + rows * 4
            + (1 + non_last) * rows * 4;
        device.workspace_budget(free_before, limit, live)?;
        let file = std::fs::File::open(dino_dir.join("model.safetensors"))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let (encoder, workspace) = DinoEncoder::<f32>::load(
            device,
            blas,
            CommonOpsRef::new(&device.ctx)?,
            cfg,
            image_side,
            &map,
            false,
        )?;
        let capture = (0..1 + non_last)
            .map(|_| device.stream.alloc_zeros::<f32>(rows))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (free_after, _) = device.ctx.mem_get_info()?;
        let allocated_bytes = free_before.saturating_sub(free_after);
        ensure!(
            allocated_bytes <= limit,
            "image conditioner exceeded whole-request device limit"
        );
        Ok(Self {
            stream: device.stream.clone(),
            encoder,
            workspace,
            capture,
            captured_order: Vec::new(),
            encoded: false,
            allocated_bytes,
        })
    }

    /// `embedding` is the embeddings module output, `blocks` holds the requested layer
    /// outputs, `final_hidden` the last layer output, `features` the per-token unit-norm
    /// output (definition image_feature_extractor.py:81-92,118).
    pub fn stage(&mut self, chw_f32: &[f32]) -> Result<()> {
        self.encoded = false;
        self.encoder
            .stage_input(&self.stream, &mut self.workspace, chw_f32)
    }

    pub fn compute(&mut self, blas: &Blas, captured_blocks: &[usize]) -> Result<()> {
        self.encoded = false;
        let last = self.encoder.layers.len() - 1;
        for &block in captured_blocks {
            ensure!(
                block < self.encoder.layers.len(),
                "captured block {block} out of range for {} layers",
                self.encoder.layers.len()
            );
        }
        let non_last = captured_blocks
            .iter()
            .copied()
            .filter(|&block| block != last)
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        ensure!(
            non_last <= self.capture.len().saturating_sub(1),
            "requested {non_last} captured blocks exceeds {} allocated capture slots",
            self.capture.len().saturating_sub(1)
        );
        self.encoder
            .embed(&self.stream, blas, &mut self.workspace)?;
        self.captured_order.clear();
        {
            let capture = &mut self.capture;
            let stream = &self.stream;
            let order = &mut self.captured_order;
            stream.memcpy_dtod(&self.workspace.x_a, &mut capture[0])?;
            let mut slot = 1usize;
            let mut tap = |index: usize, values: &CudaSlice<f32>| -> Result<()> {
                if index != last && captured_blocks.contains(&index) {
                    stream.memcpy_dtod(values, &mut capture[slot])?;
                    order.push(index);
                    slot += 1;
                }
                Ok(())
            };
            self.encoder.transform(
                &self.stream,
                blas,
                &mut self.workspace,
                None,
                false,
                Some(&mut tap),
            )?;
        }
        self.encoded = true;
        Ok(())
    }

    pub fn read_stages(&self, captured_blocks: &[usize]) -> Result<TrellisConditioningStages> {
        ensure!(
            self.encoded,
            "image conditioner stages requested before compute"
        );
        let final_hidden = self.stream.clone_dtoh(&self.workspace.x_a)?.to_vec();
        let features = self.stream.clone_dtoh(&self.workspace.feature1)?.to_vec();
        let last = self.encoder.layers.len() - 1;
        let embedding = self.stream.clone_dtoh(&self.capture[0])?.to_vec();
        let mut blocks: Vec<(usize, Vec<f32>)> = Vec::with_capacity(captured_blocks.len());
        for block in captured_blocks {
            let values = if *block == last {
                final_hidden.clone()
            } else {
                let slot = self
                    .captured_order
                    .iter()
                    .position(|index| index == block)
                    .with_context(|| format!("block {block} stage missing"))?;
                self.stream.clone_dtoh(&self.capture[1 + slot])?.to_vec()
            };
            blocks.push((*block, values));
        }
        Ok(TrellisConditioningStages {
            embedding,
            blocks,
            final_hidden,
            features,
        })
    }

    pub fn encode_stages(
        &mut self,
        blas: &Blas,
        chw_f32: &[f32],
        captured_blocks: &[usize],
    ) -> Result<TrellisConditioningStages> {
        self.stage(chw_f32)?;
        self.compute(blas, captured_blocks)?;
        self.read_stages(captured_blocks)
    }

    /// The definition preprocess chain (trellis2_image_to_3d.py:135-158): alpha>204
    /// bounding box, square side `int(size * factor)`, float center crop box with
    /// python `round` coordinates and zero padding outside the image, then F32
    /// alpha premultiplication with u8 truncation. `factor` is the audit control
    /// site (`size = int(size * 1)` in the definition).
    pub fn preprocess_rgba(
        rgba_hwc_u8: &[u8],
        shape: [usize; 3],
        factor: f64,
    ) -> Result<(Vec<u8>, [usize; 2])> {
        let [height, width, channels] = shape;
        ensure!(
            factor.is_finite() && factor > 0.0,
            "preprocess RGBA crop factor must be finite and positive, got {factor}"
        );
        let expected_len = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .context("preprocess RGBA dimensions overflow")?;
        ensure!(
            height > 0 && width > 0 && channels == 4 && rgba_hwc_u8.len() == expected_len,
            "preprocess RGBA extent mismatch"
        );
        let mut x_min = usize::MAX;
        let mut y_min = usize::MAX;
        let mut x_max = 0usize;
        let mut y_max = 0usize;
        for y in 0..height {
            for x in 0..width {
                if rgba_hwc_u8[(y * width + x) * 4 + 3] > 204 {
                    x_min = x_min.min(x);
                    y_min = y_min.min(y);
                    x_max = x.max(x_max);
                    y_max = y.max(y_max);
                }
            }
        }
        ensure!(x_min <= x_max && y_min <= y_max, "empty alpha mask");
        let span = (x_max - x_min).max(y_max - y_min);
        let size_f = (span as f64 * factor).trunc();
        ensure!(
            size_f.is_finite() && size_f > 0.0 && size_f <= (i64::MAX / 2) as f64,
            "degenerate crop side"
        );
        let size = size_f as i64;
        let half = (size / 2) as f64;
        let center_x = (x_min + x_max) as f64 / 2.0;
        let center_y = (y_min + y_max) as f64 / 2.0;
        let round = |value: f64| -> i64 {
            let floor = value.floor();
            match (value - floor, (floor as i64) % 2) {
                (fraction, _) if fraction != 0.5 => value.round() as i64,
                (_, 0) => floor as i64,
                _ => floor as i64 + 1,
            }
        };
        let left = round(center_x - half);
        let top = round(center_y - half);
        let right = round(center_x + half);
        let bottom = round(center_y + half);
        ensure!(right > left && bottom > top, "empty crop box");
        let crop_w = usize::try_from(right - left).context("crop width overflow")?;
        let crop_h = usize::try_from(bottom - top).context("crop height overflow")?;
        let out_bytes = crop_w
            .checked_mul(crop_h)
            .and_then(|n| n.checked_mul(3))
            .context("preprocess RGBA crop output overflow")?;
        let mut output = vec![0u8; out_bytes];
        for y in 0..crop_h {
            let source_y = top + y as i64;
            let inside_y = (0..height as i64).contains(&source_y);
            for x in 0..crop_w {
                let source_x = left + x as i64;
                let inside = inside_y && (0..width as i64).contains(&source_x);
                let dst = (y * crop_w + x) * 3;
                if inside {
                    let src = ((source_y as usize) * width + source_x as usize) * 4;
                    let rgb = [
                        f32::from(rgba_hwc_u8[src]) / 255.0,
                        f32::from(rgba_hwc_u8[src + 1]) / 255.0,
                        f32::from(rgba_hwc_u8[src + 2]) / 255.0,
                    ];
                    let alpha = f32::from(rgba_hwc_u8[src + 3]) / 255.0;
                    for (index, value) in rgb.iter().enumerate() {
                        output[dst + index] = (value * alpha * 255.0) as u8;
                    }
                }
            }
        }
        Ok((output, [crop_h, crop_w]))
    }

    /// PIL LANCZOS resize (Fixed22), /255, HWC RGB to CHW F32
    /// (definition image_feature_extractor.py:109-112). The ImageNet normalization is
    /// applied by `stage_input` (dinov3_pack_normalized_chw), not here.
    pub fn prepare_chw(rgb_hwc_u8: &[u8], shape: [usize; 3], side: u32) -> Result<Vec<f32>> {
        ensure!(
            shape[2] == 3,
            "prepare_chw requires 3-channel RGB input, got {}",
            shape[2]
        );
        let resized = crate::serve::image::resize_lanczos(
            rgb_hwc_u8,
            shape,
            [side as usize, side as usize],
            crate::serve::image::ResizeRounding::Fixed22,
        )?;
        Ok((0..3)
            .flat_map(|c| {
                resized
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(move |p| f32::from(p[c]) / 255.0)
            })
            .collect())
    }
}

#[cfg(test)]
#[path = "engine_vision_tests.rs"]
mod tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "engine_vision_workspace_tests.rs"]
mod workspace_tests;
