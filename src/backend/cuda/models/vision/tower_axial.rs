use super::{
    Arc, Blas, ClippedLinear, CommonOpsRef, Context, CudaContext, CudaFunction, CudaModule,
    CudaSlice, CudaStream, Device, DevicePtr, EncodedImages, Flash, ImageGrid, MultimodalInput,
    PositionPlan, PushKernelArg, Query, Result, RmsMode, RmsOptions, Score, Shape, Tensor,
    TensorMut, VisionEmbedOps, VisionIo, WeightCatalog, bf16, cubin, dense_at, ensure, flat, grid,
    record, stage_view,
};
use crate::backend::cuda::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};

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
    embed: VisionEmbedOps,
    clamp: CudaFunction,
    pool: CudaFunction,
    rope: CudaFunction,
    rope_fault: Fp16Fault,
    branch: CudaFunction,
    activation: CudaFunction,
}

impl AxialOps {
    fn bind(
        ctx: &Arc<CudaContext>,
        vision_ops: &Arc<CudaModule>,
        common: &CommonOpsRef,
    ) -> Result<Self> {
        let vision_rope = cubin::module(ctx, "vision_rope")?;
        Ok(Self {
            embed: VisionEmbedOps::bind(vision_ops)?,
            clamp: cubin::bind(vision_ops, "vision_ops", "vision_clamp_bf16")?,
            pool: cubin::bind(vision_ops, "vision_ops", "vision_spatial_mean_scale_bf16")?,
            rope: cubin::bind(
                &vision_rope,
                "vision_rope",
                "vision_axial_rope_prepare_bf16",
            )?,
            rope_fault: fp16_fault(ctx, &vision_rope, "vision axial RoPE")?,
            branch: cubin::bind(common.q38_common_module(), "q38_common", "rms_branch_add")?,
            activation: cubin::bind(common.act_module(), "act", "silu_mul_split")?,
        })
    }
}

pub(in crate::backend::cuda) struct AxialTower {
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

pub(in crate::backend::cuda) struct AxialRequest {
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
    pub(in crate::backend::cuda) fn from_catalog(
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
        super::backend::validate_axial_head_dim(d)?;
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
        let vision_ops = cubin::module(&device.ctx, "vision_ops")?;
        let ops = AxialOps::bind(&device.ctx, &vision_ops, &common)?;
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
            io: Arc::new(VisionIo::from_vision_ops(
                device,
                &vision_ops,
                vision.output,
            )?),
        })
    }

    pub(super) fn request_bytes(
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

    pub(in crate::backend::cuda) fn prepare(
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

    pub(in crate::backend::cuda) fn encode(
        &self,
        stream: &Arc<CudaStream>,
        blas: &Blas,
        mut request: AxialRequest,
        mut trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<EncodedImages> {
        use crate::backend::cuda::contracts::RowDomain;
        use crate::backend::cuda::contracts::SeqRef;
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
                        .launch_builder(&self.ops.embed.affine)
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
                        .launch_builder(&self.ops.embed.position)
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
                    run_fp16_fault(&self.ops.rope_fault, stream, || unsafe {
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
                        Ok(())
                    })?;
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
                    let cfg = crate::backend::cuda::ops::common::silu_mul_split_grid(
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

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::backend::cuda::testing::capture;
    use anyhow::ensure;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
    fn vision_axial_rope_fp16_fault_controls_gpu() -> Result<()> {
        crate::test_support::gpu_window("GPU window required")?;
        let device = Device::new(0)?;
        if !device.info.arch.fp16_stored_half() {
            return Ok(());
        }
        device.finish_upload()?;
        let s = &device.stream;
        let pack = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
        let vision_ops = cubin::module(&device.ctx, "vision_ops")?;
        let common = CommonOpsRef::new(&device.ctx)?;
        let ops = AxialOps::bind(&device.ctx, &vision_ops, &common)?;
        let (rows, heads, dim) = (1u32, 1u32, 16u32);
        let elems = (rows * heads * dim) as usize;
        let mut q_host = vec![pack(0.0); elems];
        q_host[0] = pack(65504.0);
        q_host[4] = pack(-65504.0);
        let k_dev = s.clone_htod(&vec![pack(0.0); elems])?;
        let v_dev = s.clone_htod(&vec![pack(0.0); elems])?;
        let q_out = s.alloc_zeros::<bf16>(elems)?;
        let k_out = s.alloc_zeros::<bf16>(elems)?;
        let v_out = s.alloc_zeros::<bf16>(elems)?;
        let run_case = |q_vals: &[bf16], cos: f32, sin: f32, graph: bool| -> Result<()> {
            let q_dev = s.clone_htod(q_vals)?;
            let mut tbl = Vec::with_capacity(dim as usize);
            for _ in 0..(dim / 2) {
                tbl.push(bf16::from_f32(cos));
                tbl.push(bf16::from_f32(sin));
            }
            let tbl_dev = s.clone_htod(&tbl)?;
            let launch = || {
                run_fp16_fault(&ops.rope_fault, s, || unsafe {
                    s.launch_builder(&ops.rope)
                        .arg(&q_dev)
                        .arg(&k_dev)
                        .arg(&v_dev)
                        .arg(&tbl_dev)
                        .arg(&q_out)
                        .arg(&k_out)
                        .arg(&v_out)
                        .arg(&rows)
                        .arg(&heads)
                        .arg(&dim)
                        .launch(flat(elems))?;
                    Ok(())
                })
            };
            if graph {
                capture(s, launch)?.launch()?;
            } else {
                launch()?;
            }
            Ok(())
        };
        run_case(&q_host, 1.0, 0.0, false)?;
        run_case(&q_host, 1.0, 0.0, true)?;
        let mut neg_host = q_host.clone();
        neg_host[0] = pack(-65504.0);
        neg_host[4] = pack(65504.0);
        let mut nan_host = q_host.clone();
        nan_host[0] = bf16::from_bits(0x7e00);
        let mut inf_host = q_host.clone();
        inf_host[0] = bf16::from_bits(0x7c00);
        for (label, vals, cos, sin) in [
            ("pos_overflow", &q_host, 1.0f32, 1.0f32),
            ("neg_overflow", &neg_host, 1.0, 1.0),
            ("nan", &nan_host, 1.0, 0.0),
            ("pos_inf", &inf_host, 1.0, 0.0),
        ] {
            for graph in [false, true] {
                let err = run_case(vals, cos, sin, graph)
                    .expect_err("vision axial RoPE overflow/nonfinite escaped");
                ensure!(
                    format!("{err:#}")
                        .contains("vision axial RoPE FP16 output is non-finite or above 65504"),
                    "unexpected vision axial RoPE fault {label} graph={graph}: {err:#}"
                );
                run_case(&q_host, 1.0, 0.0, graph)?;
            }
        }
        Ok(())
    }
}
