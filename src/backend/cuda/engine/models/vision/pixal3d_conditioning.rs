use super::{
    AffineWeights, BiasedWeight, Blas, CommonOpsRef, CudaFunction, CudaSlice, CudaStream, Device,
    DevicePtr, DinoEncoder, DinoWorkspace, LinearBiasMode, PushKernelArg, Tensor, TensorMut,
    VisionEncoderConfig, cubin, dense, dense_at, grid, stage_view,
};
use crate::backend::gpu::CudaModule;
use anyhow::{Context, Result, ensure};
use std::{mem::size_of, sync::Arc};

struct NafConv {
    weight: BiasedWeight<f32>,
    kernel: u32,
    input_channels: u32,
}

struct NafGuideBranch {
    initial: NafConv,
    blocks: Vec<(AffineWeights<f32>, NafConv)>,
}

pub(super) struct NafEncoder {
    im2col: CudaFunction,
    bias: CudaFunction,
    branches: [NafGuideBranch; 2],
    transpose: CudaFunction,
    group_norm: CudaFunction,
    pool: CudaFunction,
    rope: CudaFunction,
    pub(super) attention: CudaFunction,
    periods: Vec<f32>,
}

pub(super) struct NafWorkspace {
    image_side: u32,
    pub(super) output_side: u32,
    pub(super) source_side: u32,
    pub(super) dilation: u32,
    conv_rows: u32,
    columns: CudaSlice<f32>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    pub(super) guide: CudaSlice<f32>,
    pub(super) keys: CudaSlice<f32>,
    pub(super) output: CudaSlice<f32>,
    rope_table: CudaSlice<f32>,
}

impl NafWorkspace {
    fn plan(dimensions: [u32; 3], free_budget: usize) -> Result<(usize, u32)> {
        let [image_side, output_side, source_side] = dimensions;
        ensure!(
            image_side >= 2
                && output_side > 0
                && source_side >= 9
                && output_side.is_multiple_of(source_side)
                && image_side <= 4 * output_side,
            "NAF unsupported image/output/source geometry"
        );
        let pixels = image_side as usize * image_side as usize;
        let target = output_side as usize * output_side as usize;
        let source = source_side as usize * source_side as usize;
        let fixed = 4 * (pixels * 256 + target * (256 + 1024 + 64) + source * 256);
        let available = free_budget
            .checked_sub(fixed)
            .context("NAF fixed workspace exceeds remaining device budget")?;
        let conv_rows = ((available / (128 * 9 * 4)).min(pixels).min(32768) / 4 * 4) as u32;
        ensure!(
            conv_rows > 0,
            "NAF convolution workspace has no row capacity"
        );
        Ok((fixed + conv_rows as usize * 128 * 9 * 4, conv_rows))
    }
}

impl NafEncoder {
    fn load(device: &Device, dir: &std::path::Path, vision: &Arc<CudaModule>) -> Result<Self> {
        let checkpoint =
            crate::format::checkpoint::MappedCheckpoint::open_component(dir, "naf_release.pth")?;
        let mut remaining = checkpoint
            .index
            .weight_map
            .keys()
            .cloned()
            .collect::<std::collections::BTreeSet<_>>();
        let s = &device.stream;
        let mut read = |name: &str, shape: &[usize]| -> Result<Vec<f32>> {
            ensure!(
                remaining.remove(name),
                "NAF tensor {name} missing or loaded twice"
            );
            let data = checkpoint.f32_tensor(name, shape)?;
            ensure!(
                data.iter().all(|x| x.is_finite()),
                "NAF nonfinite tensor {name}"
            );
            Ok(data)
        };
        let mut branches = Vec::with_capacity(2);
        for (name, kernel) in [("encoder", 1u32), ("sem_encoder", 3u32)] {
            let mut conv = |suffix: &str, channels: u32| -> Result<NafConv> {
                let prefix = format!("image_encoder.{name}.{suffix}");
                let weight = read(
                    &format!("{prefix}.weight"),
                    &[128, channels as usize, kernel as usize, kernel as usize],
                )?;
                let bias = read(&format!("{prefix}.bias"), &[128])?;
                Ok(NafConv {
                    kernel,
                    input_channels: channels,
                    weight: BiasedWeight {
                        weight: s.clone_htod(&weight)?,
                        bias: s.clone_htod(&bias)?,
                        shape: [128, channels * kernel * kernel],
                        bias_mode: LinearBiasMode::AfterOutputRound,
                        f32_bias: None,
                    },
                })
            };
            let initial = conv("0", 3)?;
            let mut convolutions = Vec::with_capacity(4);
            for block in 1..=2 {
                for layer in 1..=2 {
                    convolutions.push(conv(&format!("{block}.conv{layer}"), 128)?);
                }
            }
            let mut blocks = Vec::with_capacity(4);
            for (i, conv) in convolutions.into_iter().enumerate() {
                let prefix = format!("image_encoder.{name}.{}.norm{}", i / 2 + 1, i % 2 + 1);
                blocks.push((
                    AffineWeights {
                        weight: s.clone_htod(&read(&format!("{prefix}.weight"), &[128])?)?,
                        bias: s.clone_htod(&read(&format!("{prefix}.bias"), &[128])?)?,
                    },
                    conv,
                ));
            }
            branches.push(NafGuideBranch { initial, blocks });
        }
        let periods = read("image_encoder.rope.periods", &[16])?;
        ensure!(
            periods.iter().all(|x| *x > 0.0),
            "NAF nonpositive RoPE periods"
        );
        ensure!(
            remaining.is_empty(),
            "unconsumed NAF tensors: {remaining:?}"
        );
        Ok(Self {
            branches: branches
                .try_into()
                .map_err(|_| anyhow::anyhow!("NAF guide branch count"))?,
            im2col: vision.load_function("causal_frame_im2col_f32")?,
            bias: vision.load_function("bias_residual_f32")?,
            transpose: cubin::module(&device.ctx, "q38_common")?.load_function("transpose_f32")?,
            group_norm: vision.load_function("group_norm_silu_f32")?,
            pool: vision.load_function("adaptive_avg_pool2d_f32")?,
            rope: vision.load_function("rotary_spatial_f32")?,
            attention: vision.load_function("neighborhood_attention_2d_f32")?,
            periods,
        })
    }

    fn workspace(
        &self,
        device: &Device,
        dimensions: [u32; 3],
        free_budget: usize,
    ) -> Result<NafWorkspace> {
        let [image_side, output_side, source_side] = dimensions;
        let pixels = image_side as usize * image_side as usize;
        let target = output_side as usize * output_side as usize;
        let source = source_side as usize * source_side as usize;
        let (planned, conv_rows) = NafWorkspace::plan(dimensions, free_budget)?;
        let mut table = Vec::with_capacity(target * 64);
        for y in 0..output_side {
            for x in 0..output_side {
                let coords = [
                    2.0 * ((y as f32 + 0.5) / output_side as f32) - 1.0,
                    2.0 * ((x as f32 + 0.5) / output_side as f32) - 1.0,
                ];
                for sine in [false, true] {
                    for coord in coords {
                        for period in &self.periods {
                            let angle = (2.0 * std::f32::consts::PI * coord) / period;
                            table.push(if sine { angle.sin() } else { angle.cos() });
                        }
                    }
                }
            }
        }
        let s = &device.stream;
        let workspace = NafWorkspace {
            image_side,
            output_side,
            source_side,
            dilation: output_side / source_side,
            conv_rows,
            columns: s.alloc_zeros(conv_rows as usize * 128 * 9)?,
            a: s.alloc_zeros(pixels * 128)?,
            b: s.alloc_zeros(pixels * 128)?,
            guide: s.alloc_zeros(target * 256)?,
            keys: s.alloc_zeros(source * 256)?,
            output: s.alloc_zeros(target * 1024)?,
            rope_table: s.clone_htod(&table)?,
        };
        let allocated = [
            workspace.columns.len(),
            workspace.a.len(),
            workspace.b.len(),
            workspace.guide.len(),
            workspace.keys.len(),
            workspace.output.len(),
            workspace.rope_table.len(),
        ]
        .into_iter()
        .sum::<usize>()
            * size_of::<f32>();
        ensure!(allocated == planned, "NAF workspace plan mismatch");
        Ok(workspace)
    }

    fn convolve(
        &self,
        context: (&Arc<CudaStream>, &Blas),
        conv: &NafConv,
        input: &CudaSlice<f32>,
        output: &CudaSlice<f32>,
        ws: &NafWorkspace,
        layout: (u32, bool),
    ) -> Result<()> {
        let (s, blas) = context;
        let (input_layout, output_nhwc) = layout;
        let pixels = ws.image_side * ws.image_side;
        let cols = conv.input_channels * conv.kernel * conv.kernel;
        ensure!(
            input.len() >= pixels as usize * conv.input_channels as usize
                && output.len() >= pixels as usize * 128,
            "NAF convolution tensor extent"
        );
        let weight = stage_view(&conv.weight.weight, s, [128, cols])?;
        if conv.kernel == 1 && input_layout == 0 && output_nhwc {
            blas.linear_f32(
                weight,
                stage_view(input, s, [pixels, cols])?,
                &mut TensorMut(stage_view(output, s, [pixels, 128])?),
            )?;
        } else {
            for first in (0..pixels).step_by(ws.conv_rows as usize) {
                let rows = ws.conv_rows.min(pixels - first);
                unsafe {
                    s.launch_builder(&self.im2col)
                        .arg(input)
                        .arg(&ws.columns)
                        .arg(&conv.input_channels)
                        .arg(&ws.image_side)
                        .arg(&ws.image_side)
                        .arg(&ws.image_side)
                        .arg(&1u32)
                        .arg(&conv.kernel)
                        .arg(&1u32)
                        .arg(&(conv.kernel / 2))
                        .arg(&u64::from(first))
                        .arg(&rows)
                        .arg(&input_layout)
                        .launch(grid((rows as usize).min(65535), 256))?;
                }
                let (ptr, _read) = output.device_ptr(s);
                let target = unsafe {
                    Tensor::new(
                        ptr + u64::from(first) * 4,
                        [rows, 128],
                        [1, u64::from(pixels)],
                        (output.len() as u64 - u64::from(first)) * 4,
                    )?
                };
                blas.linear_f32(
                    weight,
                    stage_view(&ws.columns, s, [rows, cols])?,
                    &mut TensorMut(target),
                )?;
            }
        }
        let bias_inner = if output_nhwc { 1u64 } else { u64::from(pixels) };
        unsafe {
            s.launch_builder(&self.bias)
                .arg(output)
                .arg(&conv.weight.bias)
                .arg(&0u64)
                .arg(&(u64::from(pixels) * 128))
                .arg(&128u32)
                .arg(&bias_inner)
                .launch(grid(
                    (u64::from(pixels) * 128).div_ceil(256).min(65535) as usize,
                    256,
                ))?;
        }
        Ok(())
    }

    fn transpose(
        &self,
        s: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        output: &CudaSlice<f32>,
        shape: [u32; 2],
    ) -> Result<()> {
        let count = u64::from(shape[0]) * u64::from(shape[1]);
        ensure!(
            input.len() as u64 >= count && output.len() as u64 >= count,
            "NAF activation transpose extent"
        );
        unsafe {
            s.launch_builder(&self.transpose)
                .arg(input)
                .arg(output)
                .arg(&i64::from(shape[0]))
                .arg(&i64::from(shape[1]))
                .launch(grid(count.div_ceil(256) as usize, 256))?;
        }
        Ok(())
    }

    fn pool(
        &self,
        s: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        output: &CudaSlice<f32>,
        sides: [u32; 2],
        channels: [u32; 3],
    ) -> Result<()> {
        let [ih, oh] = sides;
        let [count, stride, offset] = channels;
        unsafe {
            s.launch_builder(&self.pool)
                .arg(input)
                .arg(output)
                .arg(&ih)
                .arg(&ih)
                .arg(&oh)
                .arg(&oh)
                .arg(&count)
                .arg(&stride)
                .arg(&offset)
                .launch(grid(
                    (u64::from(oh) * u64::from(oh) * u64::from(count))
                        .div_ceil(256)
                        .min(65535) as usize,
                    256,
                ))?;
        }
        Ok(())
    }

    fn run(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        image: &CudaSlice<f32>,
        features: Tensor<f32, 2>,
        ws: &mut NafWorkspace,
    ) -> Result<()> {
        ensure!(
            features.shape == [ws.source_side * ws.source_side, 1024]
                && features.stride == [1024, 1],
            "NAF feature layout"
        );
        features.validate()?;
        let pixels = u64::from(ws.image_side) * u64::from(ws.image_side);
        for (branch_index, branch) in self.branches.iter().enumerate() {
            let nhwc = branch.initial.kernel == 1
                && branch.blocks.iter().all(|(_, conv)| conv.kernel == 1);
            let block_layout = if nhwc { 0u32 } else { 1u32 };
            self.convolve((s, blas), &branch.initial, image, &ws.a, ws, (0, nhwc))?;
            for (norm, conv) in &branch.blocks {
                unsafe {
                    s.launch_builder(&self.group_norm)
                        .arg(&ws.a)
                        .arg(&norm.weight)
                        .arg(&norm.bias)
                        .arg(&ws.b)
                        .arg(&pixels)
                        .arg(&128u32)
                        .arg(&8u32)
                        .arg(&1.0e-5f32)
                        .arg(&block_layout)
                        .arg(&1u32)
                        .launch(grid(8, 512))?;
                }
                self.convolve((s, blas), conv, &ws.b, &ws.a, ws, (block_layout, nhwc))?;
            }
            let pooled_src = if nhwc {
                &ws.a
            } else {
                self.transpose(s, &ws.a, &ws.b, [128, ws.image_side * ws.image_side])?;
                &ws.b
            };
            self.pool(
                s,
                pooled_src,
                &ws.guide,
                [ws.image_side, ws.output_side],
                [128, 256, branch_index as u32 * 128],
            )?;
        }
        unsafe {
            s.launch_builder(&self.rope)
                .arg(&ws.guide)
                .arg(&ws.rope_table)
                .arg(&(ws.output_side * ws.output_side))
                .arg(&4u32)
                .arg(&64u32)
                .launch(grid(
                    (u64::from(ws.output_side) * u64::from(ws.output_side) * 128)
                        .div_ceil(256)
                        .min(65535) as usize,
                    256,
                ))?;
        }
        self.pool(
            s,
            &ws.guide,
            &ws.keys,
            [ws.output_side, ws.source_side],
            [256, 256, 0],
        )?;
        unsafe {
            s.launch_builder(&self.attention)
                .arg(&ws.guide)
                .arg(&ws.keys)
                .arg(&features.ptr)
                .arg(&ws.output)
                .arg(&ws.output_side)
                .arg(&ws.output_side)
                .arg(&ws.source_side)
                .arg(&ws.source_side)
                .arg(&4u32)
                .arg(&ws.dilation)
                .arg(&ws.dilation)
                .launch(grid(ws.output_side as usize * ws.output_side as usize, 128))?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq)]
pub struct PixalConditioningShape {
    pub image_side: u32,
    pub grid_side: u32,
    pub naf_side: Option<u32>,
}

/// World-to-camera matrix on the rotated XYZ grid, horizontal FOV in radians, and mesh scale.
#[derive(Clone, Copy, PartialEq)]
pub struct ProjectionCamera {
    pub world_to_camera: [f32; 12],
    pub horizontal_fov: f32,
    pub mesh_scale: f32,
}

pub struct ProjectedConditioning {
    request: std::rc::Rc<()>,
    coordinates: Vec<[i32; 3]>,
    shape: PixalConditioningShape,
    views: Vec<ProjectionCamera>,
    global: CudaSlice<f32>,
    projection: CudaSlice<f32>,
}

impl ProjectedConditioning {
    pub(crate) fn binding(
        &self,
        coordinates: &[[i32; 3]],
        shape: PixalConditioningShape,
        request: &std::rc::Rc<()>,
        views: &[ProjectionCamera],
    ) -> Result<(&CudaSlice<f32>, &CudaSlice<f32>)> {
        crate::backend::cuda::engine::models::pixal3d::validate_projection_binding(
            [&self.request, request],
            [&self.coordinates, coordinates],
            [self.shape, shape],
            [&self.views, views],
        )?;
        Ok((&self.global, &self.projection))
    }
}

pub struct PixalConditioningRuntime {
    request: std::rc::Rc<()>,
    pub(super) dino: DinoEncoder<f32>,
    pub(super) dino_ws: DinoWorkspace<f32>,
    pub(super) naf: Option<(NafEncoder, NafWorkspace)>,
    shape: PixalConditioningShape,
    pub(super) image: CudaSlice<f32>,
    camera: CudaSlice<f32>,
    pub(super) global: CudaSlice<f32>,
    pub(super) projection: CudaSlice<f32>,
    pub(super) coordinates: Option<(Vec<[i32; 3]>, CudaSlice<i32>)>,
    project: CudaFunction,
    focal: CudaFunction,
    accumulate: CudaFunction,
    pub(super) projection_rows: u32,
    pub(super) channels: u32,
    staged: Option<ProjectionCamera>,
    views: Vec<ProjectionCamera>,
    views_accumulated: u32,
    view_count: u32,
    ready: bool,
    pub allocated_bytes: usize,
}

impl PixalConditioningRuntime {
    pub(crate) fn planned_bytes(
        dino_dir: &std::path::Path,
        naf_dir: Option<&std::path::Path>,
        shape: PixalConditioningShape,
        projection_rows: usize,
    ) -> Result<usize> {
        let cfg = VisionEncoderConfig::from_dir(dino_dir)?;
        let rows = cfg.total_rows(shape.image_side)?;
        let attention =
            crate::backend::cuda::ops::attention::flash::F32Attention::required_bytes([
                cfg.num_attention_heads,
                rows,
                rows,
                cfg.head_dim(),
                cfg.head_dim(),
            ])?;
        let naf = if let (Some(side), Some(dir)) = (shape.naf_side, naf_dir) {
            let mapped = crate::format::checkpoint::MappedCheckpoint::open_component(
                dir,
                "naf_release.pth",
            )?;
            let weights = mapped.index.weight_map.keys().try_fold(0usize, |n, name| {
                n.checked_add(mapped.tensor(name)?.data().len())
                    .context("NAF weight bytes overflow")
            })?;
            weights
                .checked_add(
                    NafWorkspace::plan(
                        [shape.image_side, side, shape.image_side / 16],
                        usize::MAX,
                    )?
                    .0,
                )
                .context("NAF planned bytes overflow")?
        } else {
            ensure!(
                shape.naf_side.is_none() && naf_dir.is_none(),
                "NAF plan geometry/checkpoint mismatch"
            );
            0
        };
        let channels = if shape.naf_side.is_some() { 2048 } else { 1024 };
        [
            cfg.expected_loaded_elements()
                .checked_mul(4)
                .context("encoder weight size overflow")?,
            cfg.workspace_bytes(shape.image_side)?,
            attention,
            naf,
            shape.image_side as usize * shape.image_side as usize * 3 * 4,
            15 * 4 + 5 * 1024 * 4,
            projection_rows
                .checked_mul(channels * 4 + 3 * 4)
                .context("projection plan overflow")?,
        ]
        .into_iter()
        .try_fold(0usize, |n, v| {
            n.checked_add(v).context("conditioning plan overflow")
        })
    }
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        dino_dir: &std::path::Path,
        naf_dir: Option<&std::path::Path>,
        shape: PixalConditioningShape,
        coordinates: Option<&[[i32; 3]]>,
        request: &std::rc::Rc<()>,
    ) -> Result<Self> {
        ensure!(
            matches!(shape.image_side, 512 | 1024)
                && matches!(shape.grid_side, 16 | 32 | 64 | 72 | 80 | 88 | 96),
            "unsupported Pixal conditioning shape"
        );
        ensure!(
            shape.naf_side.is_some() == naf_dir.is_some(),
            "NAF geometry/checkpoint mismatch"
        );
        ensure!(
            shape.naf_side.is_none_or(|n| matches!(n, 512 | 1024)),
            "unsupported NAF output size"
        );
        device.finish_upload()?;
        let cfg = VisionEncoderConfig::from_dir(dino_dir)?;
        ensure!(
            cfg.hidden_size == 1024
                && cfg.prefix_rows() == 5
                && cfg.patch_size == 16
                && !cfg.use_gated_mlp,
            "Pixal conditioning requires ViT-L/16 with four registers and GELU"
        );
        let (free_before, total) = device.ctx.mem_get_info()?;
        let used_before = device.memory_used()?;
        let capacity = device.workspace_budget(free_before, used_before, total, total / 16)?;
        let channels = if shape.naf_side.is_some() { 2048 } else { 1024 };
        let projection_rows = if let Some(coordinates) = coordinates {
            ensure!(
                !coordinates.is_empty()
                    && coordinates
                        .iter()
                        .flatten()
                        .all(|&v| v >= 0 && v < shape.grid_side as i32)
                    && coordinates
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        == coordinates.len(),
                "invalid indexed projection coordinates"
            );
            u32::try_from(coordinates.len())?
        } else {
            shape.grid_side.pow(3)
        };
        let side = shape.grid_side as usize;
        let indexed = coordinates.is_some_and(|rows| {
            rows.len() != side.pow(3)
                || rows.iter().enumerate().any(|(i, p)| {
                    *p != [
                        (i / (side * side)) as i32,
                        ((i / side) % side) as i32,
                        (i % side) as i32,
                    ]
                })
        });
        let projection_bytes = (projection_rows as usize)
            .checked_mul(channels as usize * size_of::<f32>())
            .context("projection size overflow")?;
        let reserve = shape.image_side as usize * shape.image_side as usize * 3 * 4
            + 15 * 4
            + 5 * 1024 * 4
            + if indexed {
                coordinates.map_or(0, std::mem::size_of_val)
            } else {
                0
            };
        let live = projection_bytes
            .checked_add(reserve)
            .context("conditioning workspace size overflow")?;
        let encoder = cfg
            .expected_loaded_elements()
            .checked_mul(4)
            .and_then(|v| v.checked_add(cfg.workspace_bytes(shape.image_side).ok()?))
            .context("conditioning encoder size overflow")?;
        device.workspace_budget(
            free_before,
            used_before,
            capacity,
            live.checked_add(encoder)
                .context("conditioning setup size overflow")?,
        )?;
        let file = std::fs::File::open(dino_dir.join("model.safetensors"))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let (dino, dino_ws) = DinoEncoder::<f32>::load(
            device,
            blas,
            CommonOpsRef::new(&device.ctx)?,
            cfg,
            shape.image_side,
            &map,
            false,
        )?;
        let s = &device.stream;
        device.workspace_budget(free_before, used_before, capacity, live)?;
        let projection = s.alloc_zeros(projection_rows as usize * channels as usize)?;
        let image = s.alloc_zeros(shape.image_side as usize * shape.image_side as usize * 3)?;
        let camera = s.alloc_zeros(15)?;
        let global = s.alloc_zeros(5 * 1024)?;
        let coordinates = coordinates
            .map(|rows| -> Result<_> {
                Ok((
                    rows.to_vec(),
                    if indexed {
                        s.clone_htod(rows.as_flattened())?
                    } else {
                        s.alloc_zeros(0)?
                    },
                ))
            })
            .transpose()?;
        let module = cubin::module(&device.ctx, "vision_ops")?;
        let naf = if let (Some(side), Some(dir)) = (shape.naf_side, naf_dir) {
            let encoder = NafEncoder::load(device, dir, &module)?;
            let ws = encoder.workspace(
                device,
                [shape.image_side, side, shape.image_side / 16],
                device.workspace_budget(free_before, used_before, capacity, 0)?,
            )?;
            Some((encoder, ws))
        } else {
            None
        };
        device.workspace_budget(free_before, used_before, capacity, 0)?;
        let (free_after, _) = device.ctx.mem_get_info()?;
        let project = module.load_function(if indexed {
            "project_bilinear_indexed_f32"
        } else {
            "project_bilinear_f32"
        })?;
        Ok(Self {
            request: request.clone(),
            dino,
            dino_ws,
            naf,
            shape,
            image,
            camera,
            global,
            projection,
            coordinates,
            project,
            focal: module.load_function("perspective_focal_f32")?,
            accumulate: module.load_function("accumulate_mean_f32")?,
            projection_rows,
            channels,
            staged: None,
            views: Vec::new(),
            views_accumulated: 0,
            view_count: 0,
            ready: false,
            allocated_bytes: free_before.saturating_sub(free_after),
        })
    }

    pub fn stage_rgba(
        &mut self,
        s: &Arc<CudaStream>,
        rgba: &[u8],
        dimensions: [usize; 2],
        camera: ProjectionCamera,
    ) -> Result<()> {
        let (rgb, shape) =
            crate::media::vision_input::rgba_foreground_crop(rgba, dimensions[1], dimensions[0])?;
        self.stage_rgb(s, &rgb, shape, camera)
    }

    /// Prepared foreground RGB bytes; dimensions are [height,width].
    pub fn stage_rgb(
        &mut self,
        s: &Arc<CudaStream>,
        rgb: &[u8],
        dimensions: [usize; 2],
        camera: ProjectionCamera,
    ) -> Result<()> {
        ensure!(
            camera.world_to_camera.iter().all(|x| x.is_finite())
                && camera.horizontal_fov.is_finite()
                && camera.horizontal_fov > 0.0
                && camera.horizontal_fov < std::f32::consts::PI
                && camera.mesh_scale.is_finite()
                && camera.mesh_scale > 0.0,
            "invalid projection camera"
        );
        let side = self.shape.image_side as usize;
        let resized = crate::media::image::resize_lanczos(
            rgb,
            [dimensions[0], dimensions[1], 3],
            [side, side],
            crate::media::image::ResizeRounding::Fixed22,
        )?;
        let image = resized
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect::<Vec<_>>();
        self.stage_image(s, &image, camera)
    }

    pub fn stage_view_rgba(
        &mut self,
        s: &Arc<CudaStream>,
        rgba: &[u8],
        dimensions: [usize; 2],
        camera: ProjectionCamera,
    ) -> Result<()> {
        ensure!(
            rgba.as_chunks::<4>().1.is_empty()
                && rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 255),
            "multi-view input requires supplied RGBA alpha"
        );
        let side = self.shape.image_side as usize;
        let pixels = crate::media::image::resize_lanczos(
            rgba,
            [dimensions[0], dimensions[1], 4],
            [side, side],
            crate::media::image::ResizeRounding::Fixed22,
        )?;
        let image = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|p| {
                let alpha = f32::from(p[3]) / 255.0;
                [
                    f32::from(p[0]) / 255.0 * alpha,
                    f32::from(p[1]) / 255.0 * alpha,
                    f32::from(p[2]) / 255.0 * alpha,
                ]
            })
            .collect::<Vec<_>>();
        self.stage_image(s, &image, camera)
    }

    fn stage_image(
        &mut self,
        s: &Arc<CudaStream>,
        image: &[f32],
        camera: ProjectionCamera,
    ) -> Result<()> {
        ensure!(
            s.as_ref() == self.image.stream().as_ref(),
            "conditioning staging stream differs from setup"
        );
        let side = self.shape.image_side as usize;
        ensure!(
            image.len() == side * side * 3
                && image.iter().all(|v| v.is_finite())
                && camera.world_to_camera.iter().all(|x| x.is_finite())
                && camera.horizontal_fov.is_finite()
                && camera.horizontal_fov > 0.0
                && camera.horizontal_fov < std::f32::consts::PI
                && camera.mesh_scale.is_finite()
                && camera.mesh_scale > 0.0,
            "invalid conditioning image/camera"
        );
        let mut chw = vec![0.0; image.len()];
        for (i, pixel) in image.as_chunks::<3>().0.iter().enumerate() {
            for c in 0..3 {
                chw[c * side * side + i] = pixel[c];
            }
        }
        self.dino.stage_input(s, &mut self.dino_ws, &chw)?;
        s.memcpy_htod(image, &mut self.image)?;
        let mut parameters = [0.0f32; 15];
        parameters[..12].copy_from_slice(&camera.world_to_camera);
        parameters[12] = camera.horizontal_fov;
        parameters[13] = camera.mesh_scale;
        parameters[14] = self.shape.image_side as f32;
        s.memcpy_htod(&parameters, &mut self.camera)?;
        unsafe {
            s.launch_builder(&self.focal)
                .arg(&self.camera)
                .launch(grid(1, 1))?;
        }
        self.staged = Some(camera);
        self.ready = false;
        Ok(())
    }

    fn project(
        &self,
        s: &Arc<CudaStream>,
        input: Tensor<f32, 2>,
        geometry: [u32; 3],
        add: bool,
        divisor: f32,
    ) -> Result<()> {
        let [side, offset, chunk] = geometry;
        ensure!(
            chunk > 0 && input.shape == [side * side, 1024] && input.stride == [1024, 1],
            "projection input shape/chunk"
        );
        input.validate()?;
        for first in (0..self.projection_rows).step_by(chunk as usize) {
            let rows = chunk.min(self.projection_rows - first);
            unsafe {
                let mut launch = s.launch_builder(&self.project);
                launch
                    .arg(&input.ptr)
                    .arg(&self.projection)
                    .arg(&self.camera);
                if let Some((_, coordinates)) = self
                    .coordinates
                    .as_ref()
                    .filter(|(_, data)| !data.is_empty())
                {
                    launch.arg(coordinates);
                }
                launch
                    .arg(&self.shape.grid_side)
                    .arg(&side)
                    .arg(&side)
                    .arg(&1024u32)
                    .arg(&self.channels)
                    .arg(&offset)
                    .arg(&u64::from(first))
                    .arg(&rows)
                    .arg(&u32::from(add))
                    .arg(&divisor)
                    .launch(grid(
                        (u64::from(rows) * 1024).div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
        }
        Ok(())
    }

    /// The first view resets outputs; subsequent views accumulate in order; the final view divides by count.
    pub fn run_view(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        view_index: u32,
        view_count: u32,
    ) -> Result<()> {
        ensure!(
            s.as_ref() == self.image.stream().as_ref()
                && self.staged.is_some()
                && view_count > 0
                && view_index < view_count
                && (view_index == 0
                    || (self.views_accumulated == view_index && self.view_count == view_count)),
            "conditioning view order/input staging"
        );
        #[cfg(test)]
        let previous_encodes = self.dino_ws.completed_encodes;
        self.run_device(s, blas, view_index, view_count, self.projection_rows)?;
        #[cfg(test)]
        {
            ensure!(
                self.dino_ws.completed_encodes == previous_encodes + 1,
                "media encoder call count"
            );
            println!(
                "P1_M4C_MEDIA PASS grid={} image_side={} view={view_index} views={view_count} encoder_calls=1 naf={}",
                self.shape.grid_side,
                self.shape.image_side,
                self.naf.is_some()
            );
        }
        if view_index == 0 {
            self.views.clear();
        }
        self.views
            .push(self.staged.take().context("conditioning camera missing")?);
        self.view_count = view_count;
        self.ready = view_index + 1 == view_count;
        self.views_accumulated = if view_index + 1 == view_count {
            0
        } else {
            view_index + 1
        };
        Ok(())
    }

    pub(super) fn run_device(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        view_index: u32,
        view_count: u32,
        chunk: u32,
    ) -> Result<()> {
        self.dino.embed(s, blas, &mut self.dino_ws)?;
        self.dino
            .transform(s, blas, &mut self.dino_ws, None, false, None)?;
        let side = self.shape.image_side / 16;
        let features = dense_at(&self.dino_ws.feature1, s, [side * side, 1024], 5 * 1024)?;
        let divisor = if view_index + 1 == view_count {
            view_count as f32
        } else {
            1.0
        };
        let add = view_index > 0;
        unsafe {
            s.launch_builder(&self.accumulate)
                .arg(&self.dino_ws.feature1)
                .arg(&self.global)
                .arg(&5120u64)
                .arg(&u32::from(add))
                .arg(&divisor)
                .launch(grid(20, 256))?;
        }
        self.project(s, features, [side, 0, chunk], add, divisor)?;
        let naf_features = if let Some((encoder, ws)) = &mut self.naf {
            encoder.run(s, blas, &self.image, features, ws)?;
            Some((
                dense_at(&ws.output, s, [ws.output_side * ws.output_side, 1024], 0)?,
                ws.output_side,
            ))
        } else {
            None
        };
        if let Some((features, side)) = naf_features {
            self.project(s, features, [side, 1024, chunk], add, divisor)?;
        }
        Ok(())
    }

    pub fn global(&self, s: &Arc<CudaStream>) -> Result<Tensor<f32, 2>> {
        dense_at(&self.global, s, [5, 1024], 0)
    }
    pub fn projection(&self, s: &Arc<CudaStream>) -> Result<Tensor<f32, 2>> {
        dense(&self.projection, s, [self.projection_rows, self.channels])
    }

    pub fn finish(self) -> Result<ProjectedConditioning> {
        ensure!(
            self.ready && self.staged.is_none() && self.views_accumulated == 0,
            "conditioning views are incomplete"
        );
        let (coordinates, _) = self.coordinates.context("indexed conditioning required")?;
        Ok(ProjectedConditioning {
            request: self.request,
            coordinates,
            shape: self.shape,
            views: self.views,
            global: self.global,
            projection: self.projection,
        })
    }
}
