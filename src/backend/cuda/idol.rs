#[path = "idol_decoders.rs"]
mod decoders;
#[path = "idol_denoiser.rs"]
mod denoiser;

pub use decoders::{
    IdolGaussianDecoder, IdolGaussianSplat, IdolGaussianWorkspace, IdolOctreeDecoder,
    IdolOctreeWorkspace,
};
pub use denoiser::{IdolDenoiser, IdolDenoiserWorkspace, IdolFlowTrajectory};

use super::{
    AffineWeights, BiasedWeight, Blas, CommonOpsRef, CudaFunction, CudaSlice, CudaStream, Device,
    DevicePtr, DinoV3Encoder, DinoV3Output, DinoV3Workspace, Flux2VaeConfig, Flux2VaeEncoder,
    Flux2VaeOutput, Flux2VaeWorkspace, PushKernelArg, SafetensorsLoader, UnbiasedWeight,
    VisionEncoderConfig, cubin, grid,
};
use crate::backend::gpu::LaunchConfig;
use crate::format::checkpoint::HeaderPolicy;
use crate::format::checkpoint::SafetensorsHeader;
use anyhow::{Result, bail, ensure};
use half::bf16;
use std::{mem::size_of, sync::Arc};

pub struct IdolVisionEncoderRuntime {
    pub dinov3: DinoV3Encoder,
    pub dinov3_ws: DinoV3Workspace,
    pub vae: Flux2VaeEncoder,
    pub vae_ws: Flux2VaeWorkspace,
}

impl IdolVisionEncoderRuntime {
    /// Device bytes `load` holds before the VAE im2col strip: BF16 weights (2 B per loaded element) and the
    /// DINOv3 and FLUX.2 VAE fixed workspaces.
    fn min_resident_bytes(
        dinov3_dir: &std::path::Path,
        vae_dir: &std::path::Path,
    ) -> Result<usize> {
        let dinov3_cfg = VisionEncoderConfig::from_dir(dinov3_dir)?;
        let vae_cfg = Flux2VaeConfig::from_dir(vae_dir)?;
        let min_strip_pixels =
            (vae_cfg.sample_size as usize).max((vae_cfg.latent_spatial() as usize).div_ceil(9));
        let min_im2col_bytes =
            min_strip_pixels * (vae_cfg.mid_channels() as usize) * 9 * size_of::<bf16>();
        let flash_lse_bytes = (vae_cfg.latent_spatial() as usize) * size_of::<f32>();
        Ok(
            (dinov3_cfg.expected_loaded_elements() + vae_cfg.expected_loaded_elements())
                * size_of::<bf16>()
                + dinov3_cfg.workspace_bytes(vae_cfg.sample_size)?
                + vae_cfg.base_workspace_bytes(dinov3_cfg.prefix_rows())?
                + min_im2col_bytes
                + flash_lse_bytes,
        )
    }

    pub fn load(
        device: &Device,
        blas: &mut Blas,
        common: CommonOpsRef,
        dinov3_dir: &std::path::Path,
        vae_dir: &std::path::Path,
        reserve_bytes: usize,
    ) -> Result<Self> {
        let dinov3_cfg = VisionEncoderConfig::from_dir(dinov3_dir)?;
        let vae_cfg = Flux2VaeConfig::from_dir(vae_dir)?;
        let prefix_rows = dinov3_cfg.prefix_rows();
        ensure!(
            dinov3_cfg.patch_rows(vae_cfg.sample_size)? == vae_cfg.patch_rows(),
            "DINOv3 patch_rows != FLUX.2 VAE patch_rows"
        );
        let dinov3_file = std::fs::File::open(dinov3_dir.join("model.safetensors"))?;
        let dinov3_mmap = unsafe { memmap2::MmapOptions::new().map(&dinov3_file)? };
        let (dinov3, dinov3_ws) = DinoV3Encoder::load(
            device,
            blas,
            common,
            dinov3_cfg,
            vae_cfg.sample_size,
            &dinov3_mmap,
        )?;
        let vae_file = std::fs::File::open(Flux2VaeConfig::safetensors_path(vae_dir))?;
        let vae_mmap = unsafe { memmap2::MmapOptions::new().map(&vae_file)? };
        let (vae, vae_ws) =
            Flux2VaeEncoder::load(device, blas, vae_cfg, prefix_rows, &vae_mmap, reserve_bytes)?;
        Ok(Self {
            dinov3,
            dinov3_ws,
            vae,
            vae_ws,
        })
    }

    pub fn encode_image(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        chw_f32: &[f32],
        vae_noise_bf16: &[bf16],
        capture_dinov3_layers: bool,
    ) -> Result<(DinoV3Output, Flux2VaeOutput)> {
        let d_out = self.dinov3.encode(
            s,
            blas,
            &mut self.dinov3_ws,
            chw_f32,
            None,
            capture_dinov3_layers,
        )?;
        let v_out = self.vae.encode(
            s,
            blas,
            &mut self.vae_ws,
            chw_f32,
            vae_noise_bf16,
            [0, 1, 0, 1],
        )?;
        Ok((d_out, v_out))
    }
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolDenoiserArgs {
    pub q_token_length: u32,
    pub in_channels: u32,
    pub cam_channels: u32,
    pub model_channels: u32,
    pub cond_channels: u32,
    pub cond2_channels: u32,
    pub num_blocks: usize,
    pub num_refiner_blocks: usize,
    pub num_heads: u32,
    pub mlp_ratio: u32,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolComponentSpec<T> {
    pub name: String,
    pub args: T,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolOctreeDecoderArgs {
    pub model_channels: u32,
    pub cond_channels: u32,
    pub num_blocks: usize,
    pub num_heads: u32,
    pub mlp_ratio: u32,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolGsLrConfig {
    #[serde(rename = "_xyz")]
    pub xyz: f32,
    #[serde(rename = "_features_dc")]
    pub features_dc: f32,
    #[serde(rename = "_opacity")]
    pub opacity: f32,
    #[serde(rename = "_scaling")]
    pub scaling: f32,
    #[serde(rename = "_rotation")]
    pub rotation: f32,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolGsRepConfig {
    pub num_gaussians: usize,
    pub lr: IdolGsLrConfig,
    pub perturbe_size: f32,
    #[serde(rename = "3d_filter_kernel_size")]
    pub filter_kernel_size: f32,
    pub scaling_bias: f32,
    pub opacity_bias: f32,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolGaussianDecoderArgs {
    pub in_channels: u32,
    pub model_channels: u32,
    pub cond_channels: u32,
    pub num_blocks: usize,
    pub num_heads: u32,
    pub mlp_ratio: u32,
    pub representation_config: IdolGsRepConfig,
}

#[derive(Clone, Debug, serde::Deserialize)]
pub struct IdolConfig {
    pub denoiser: IdolComponentSpec<IdolDenoiserArgs>,
    pub decoder: IdolComponentSpec<IdolOctreeDecoderArgs>,
    pub decoder_gs: IdolComponentSpec<IdolGaussianDecoderArgs>,
    pub image_size: u32,
    pub max_voxel_level: u32,
}

impl IdolConfig {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let cfg: Self = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let rep = &cfg.decoder_gs.args.representation_config;
        ensure!(
            cfg.denoiser.name == "LatentSeqMMFlowModel"
                && cfg.denoiser.args.q_token_length == 8192
                && cfg.denoiser.args.in_channels == 16
                && cfg.denoiser.args.cam_channels == 5
                && cfg.denoiser.args.model_channels == 1024
                && cfg.denoiser.args.cond_channels == 1280
                && cfg.denoiser.args.cond2_channels == 128
                && cfg.denoiser.args.num_blocks == 24
                && cfg.denoiser.args.num_refiner_blocks == 2
                && cfg.denoiser.args.num_heads == 16
                && cfg.denoiser.args.mlp_ratio == 4
                && cfg.decoder.name == "OctreeProbabilityFixedlenDecoder"
                && cfg.decoder.args.model_channels == 1024
                && cfg.decoder.args.cond_channels == 16
                && cfg.decoder.args.num_blocks == 4
                && cfg.decoder.args.num_heads == 16
                && cfg.decoder.args.mlp_ratio == 4
                && cfg.decoder_gs.name == "GaussianFixedlenDecoder"
                && cfg.decoder_gs.args.in_channels == 3
                && cfg.decoder_gs.args.model_channels == 1024
                && cfg.decoder_gs.args.cond_channels == 16
                && cfg.decoder_gs.args.num_blocks == 16
                && cfg.decoder_gs.args.num_heads == 16
                && cfg.decoder_gs.args.mlp_ratio == 4
                && rep.num_gaussians == 32
                && rep.scaling_bias.is_finite()
                && rep.scaling_bias > 0.0
                && rep.opacity_bias.is_finite()
                && rep.opacity_bias > 0.0
                && rep.opacity_bias < 1.0
                && rep.filter_kernel_size.is_finite()
                && rep.filter_kernel_size >= 0.0
                && rep.perturbe_size.is_finite()
                && [
                    rep.lr.xyz,
                    rep.lr.features_dc,
                    rep.lr.scaling,
                    rep.lr.rotation,
                    rep.lr.opacity,
                ]
                .iter()
                .all(|v| v.is_finite())
                && cfg.image_size == 1024
                && cfg.max_voxel_level == 8,
            "unsupported Idol configuration"
        );
        Ok(cfg)
    }
}

/// Grid of `row_modulate*` / `row_gated_add*`: one row per block row, `ceil(dim / 256)` column blocks of 256 threads.
fn row_grid(rows: u32, dim: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows, dim.div_ceil(256), 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

struct IdolRepoLayer {
    norm: AffineWeights<f32>,
    gate_map: UnbiasedWeight<f32>,
    content_map: UnbiasedWeight<f32>,
    final_map: UnbiasedWeight<f32>,
    /// RePo angle frequencies of the three position axes, `freqs_0 | freqs_1 | freqs_2` (10 | 10 | 12).
    freqs: CudaSlice<f32>,
}

impl IdolRepoLayer {
    fn load(loader: &mut SafetensorsLoader<'_>, s: &Arc<CudaStream>, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_map: UnbiasedWeight::<f32>::load_f32(
                loader,
                s,
                &format!("{prefix}.gate_map"),
                [128, 1024],
            )?,
            content_map: UnbiasedWeight::<f32>::load_f32(
                loader,
                s,
                &format!("{prefix}.content_map"),
                [128, 1024],
            )?,
            final_map: UnbiasedWeight::<f32>::load_f32(
                loader,
                s,
                &format!("{prefix}.final_map"),
                [48, 128],
            )?,
            norm: AffineWeights::<f32>::load_f32(loader, s, &format!("{prefix}.norm"), 1024)?,
            freqs: s.clone_htod(
                &[
                    loader.take_f32_host(&format!("{prefix}.freqs_0"), &[10])?,
                    loader.take_f32_host(&format!("{prefix}.freqs_1"), &[10])?,
                    loader.take_f32_host(&format!("{prefix}.freqs_2"), &[12])?,
                ]
                .concat(),
            )?,
        })
    }
}

struct IdolUnifiedBlock {
    shift_table: Option<CudaSlice<half::f16>>,
    norm1: Option<AffineWeights<f32>>,
    norm2: Option<AffineWeights<f32>>,
    qkv: BiasedWeight<half::f16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    out: BiasedWeight<half::f16>,
    mlp0: BiasedWeight<half::f16>,
    mlp2: BiasedWeight<half::f16>,
}

impl IdolUnifiedBlock {
    fn load(
        loader: &mut SafetensorsLoader<'_>,
        s: &Arc<CudaStream>,
        prefix: &str,
        modulation: bool,
    ) -> Result<Self> {
        let (shift_table, norm1, norm2) = if modulation {
            (
                Some(loader.take_f32_as_f16(s, &format!("{prefix}.shift_table"), &[1, 6144])?),
                None,
                None,
            )
        } else {
            (
                None,
                Some(AffineWeights::<f32>::load_f32(
                    loader,
                    s,
                    &format!("{prefix}.norm1"),
                    1024,
                )?),
                Some(AffineWeights::<f32>::load_f32(
                    loader,
                    s,
                    &format!("{prefix}.norm2"),
                    1024,
                )?),
            )
        };
        Ok(Self {
            shift_table,
            norm1,
            norm2,
            qkv: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.attn.qkv"),
                [3072, 1024],
            )?,
            q_norm: loader.take_f32(s, &format!("{prefix}.attn.q_norm.gamma"), &[16, 64])?,
            k_norm: loader.take_f32(s, &format!("{prefix}.attn.k_norm.gamma"), &[16, 64])?,
            out: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.attn.out"),
                [1024, 1024],
            )?,
            mlp0: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.mlp.mlp.0"),
                [4096, 1024],
            )?,
            mlp2: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.mlp.mlp.2"),
                [1024, 4096],
            )?,
        })
    }
}

struct IdolSharedKernels {
    bias_fill: CudaFunction,
    bias_f32: CudaFunction,
    bias_f16: CudaFunction,
    ln_f16: CudaFunction,
    ln_f16_to_f32: CudaFunction,
    gelu_f16: CudaFunction,
    gelu_f32: CudaFunction,
    silu_row_f32: CudaFunction,
    silu_mul_split_f32: CudaFunction,
    downcast_f32_to_f16: CudaFunction,
    sinusoidal_f32: CudaFunction,
    pcd_pos_f32: CudaFunction,
    qkv_unpack_hm_f16: CudaFunction,
    rope_pair_rows_3d: CudaFunction,
    rope_pair_tail_f16: CudaFunction,
    l2_norm_scale_f16: CudaFunction,
    row_modulate_f16: CudaFunction,
    row_gated_add_f16: CudaFunction,
    row_modulate_f32: CudaFunction,
    residual_f16: CudaFunction,
    add_scale_f32: CudaFunction,
    philox_uniform_f32: CudaFunction,
    philox_normal_f32: CudaFunction,
    philox_normal_bf16: CudaFunction,
}

impl IdolSharedKernels {
    fn new(device: &Device) -> Result<Self> {
        let vis = cubin::module(&device.ctx, "vision_ops")?;
        let q38 = cubin::module(&device.ctx, "q38_common")?;
        let act = cubin::module(&device.ctx, "act")?;
        let rope = cubin::module(&device.ctx, "rope")?;
        let norm = cubin::module(&device.ctx, "norm")?;
        let mod_m = cubin::module(&device.ctx, "modulate")?;
        let samp = cubin::module(&device.ctx, "sample")?;
        Ok(Self {
            bias_fill: cubin::bind(&q38, "q38_common", "q38_bias_fill_f16")?,
            bias_f32: cubin::bind(&vis, "vision_ops", "vision_bias_f32")?,
            bias_f16: cubin::bind(&q38, "q38_common", "q38_bias_add_f16")?,
            ln_f16: cubin::bind(&q38, "q38_common", "q38_layer_norm_f16")?,
            ln_f16_to_f32: cubin::bind(&q38, "q38_common", "q38_layer_norm_f16_to_f32")?,
            gelu_f16: cubin::bind(&q38, "q38_common", "q38_gelu_f16")?,
            gelu_f32: cubin::bind(&q38, "q38_common", "q38_gelu_f32")?,
            silu_row_f32: cubin::bind(&vis, "vision_ops", "vision_add_row_silu_f32")?,
            silu_mul_split_f32: cubin::bind(&act, "act", "silu_mul_split_f32")?,
            downcast_f32_to_f16: cubin::bind(
                &vis,
                "vision_ops",
                "vision_downcast_f32_to_f16_checked",
            )?,
            sinusoidal_f32: cubin::bind(&vis, "vision_ops", "sinusoidal_embed_f32")?,
            pcd_pos_f32: cubin::bind(&vis, "vision_ops", "pcd_pos_embed_f32")?,
            qkv_unpack_hm_f16: cubin::bind(&vis, "vision_ops", "qkv_unpack_hm_f16")?,
            rope_pair_rows_3d: cubin::bind(&rope, "rope", "rope_pair_rows_3d")?,
            rope_pair_tail_f16: cubin::bind(&rope, "rope", "rope_pair_tail_f16")?,
            l2_norm_scale_f16: cubin::bind(&norm, "norm", "l2_norm_scale_f16")?,
            row_modulate_f16: cubin::bind(&mod_m, "modulate", "row_modulate_f16")?,
            row_gated_add_f16: cubin::bind(&mod_m, "modulate", "row_gated_add_f16")?,
            row_modulate_f32: cubin::bind(&mod_m, "modulate", "row_modulate_f32")?,
            residual_f16: cubin::bind(&norm, "norm", "residual_f16")?,
            add_scale_f32: cubin::bind(&q38, "q38_common", "add_scale_f32")?,
            philox_uniform_f32: cubin::bind(&samp, "sample", "philox_uniform_f32")?,
            philox_normal_f32: cubin::bind(&samp, "sample", "philox_normal_f32")?,
            philox_normal_bf16: cubin::bind(&samp, "sample", "philox_normal_bf16")?,
        })
    }

    fn launch_ln_f16(
        &self,
        s: &Arc<CudaStream>,
        input_ptr: u64,
        norm: Option<&AffineWeights<f32>>,
        output_ptr: u64,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        let (w_ptr, b_ptr) = match norm {
            Some(n) => (n.weight.device_ptr(s).0, n.bias.device_ptr(s).0),
            None => (0u64, 0u64),
        };
        let h = 1024u32;
        let stride = 1024u64;
        unsafe {
            s.launch_builder(&self.ln_f16)
                .arg(&input_ptr)
                .arg(&w_ptr)
                .arg(&b_ptr)
                .arg(&output_ptr)
                .arg(&rows)
                .arg(&1u32)
                .arg(&h)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&eps)
                .launch(grid(rows as usize, 256))?;
        }
        Ok(())
    }

    fn launch_ln_f16_to_f32(
        &self,
        s: &Arc<CudaStream>,
        input_ptr: u64,
        norm: Option<&AffineWeights<f32>>,
        output_ptr: u64,
        rows: u32,
        eps: f32,
    ) -> Result<()> {
        let (w_ptr, b_ptr) = match norm {
            Some(n) => (n.weight.device_ptr(s).0, n.bias.device_ptr(s).0),
            None => (0u64, 0u64),
        };
        let h = 1024u32;
        let stride = 1024u64;
        unsafe {
            s.launch_builder(&self.ln_f16_to_f32)
                .arg(&input_ptr)
                .arg(&w_ptr)
                .arg(&b_ptr)
                .arg(&output_ptr)
                .arg(&rows)
                .arg(&1u32)
                .arg(&h)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&stride)
                .arg(&stride)
                .arg(&1u64)
                .arg(&eps)
                .launch(grid(rows as usize, 256))?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IdolCamera {
    pub yaw: f64,
    pub pitch: f64,
    pub radius: f64,
    pub fov: f64,
}

impl IdolCamera {
    pub fn from_raw(cam: &[f32]) -> Result<Self> {
        ensure!(
            cam.len() == 5,
            "expected 5 camera parameters, got {}",
            cam.len()
        );
        ensure!(
            cam.iter().all(|v| v.is_finite()),
            "non-finite camera parameters"
        );
        let norm = (cam[0] * cam[0] + cam[1] * cam[1] + cam[2] * cam[2]).sqrt() as f64;
        let (dx, dy, dz) = if norm > 1e-6 {
            (
                (cam[0] as f64) / norm,
                (cam[1] as f64) / norm,
                (cam[2] as f64) / norm,
            )
        } else {
            (0.0, 0.0, 1.0)
        };
        let inv_dist = cam[3] as f64;
        let half_w = cam[4] as f64;
        let (radius, fov) = if inv_dist < 1e-3 {
            let r = 1000.0;
            (r, (2.0 * (half_w / r).atan()).to_degrees())
        } else {
            let r = 1.0 / inv_dist;
            (r, (2.0 * (half_w * inv_dist).atan()).to_degrees())
        };
        Ok(Self {
            yaw: dx.atan2(dy),
            pitch: dz.clamp(-1.0, 1.0).asin(),
            radius,
            fov,
        })
    }
}

/// Device bytes the Idol denoiser, octree decoder and Gaussian decoder loaders hold for one F32 checkpoint: the
/// attention and MLP linears (weight and bias) of the block stacks (`blocks.N`, `context_refiner.N`,
/// `noise_refiner.N`) plus block shift tables (`blocks.N.shift_table`, `noise_refiner.N.shift_table`) are F16,
/// every other tensor stays F32.
fn idol_resident_bytes(header: &SafetensorsHeader) -> Result<usize> {
    let mut bytes = 0usize;
    for (name, dtype, shape, _) in header.entries() {
        let dtype = match dtype {
            Some(dtype) => dtype,
            None => bail!("Idol checkpoint tensor {name} is C64, not F32"),
        };
        ensure!(
            dtype == safetensors::Dtype::F32,
            "Idol checkpoint tensor {name} is {dtype:?}, not F32"
        );
        let parts: Vec<&str> = name.split('.').collect();
        let indexed_block = parts.len() >= 3
            && !parts[1].is_empty()
            && parts[1].bytes().all(|b| b.is_ascii_digit());
        let half = (parts.len() >= 4
            && indexed_block
            && matches!(parts[0], "blocks" | "context_refiner" | "noise_refiner")
            && matches!(parts[2], "attn" | "cross_attn" | "self_attn" | "mlp")
            && matches!(parts.last(), Some(&"weight") | Some(&"bias")))
            || (parts.len() == 3
                && indexed_block
                && matches!(parts[0], "blocks" | "noise_refiner")
                && parts[2] == "shift_table");
        bytes += shape.iter().product::<usize>() * if half { 2 } else { 4 };
    }
    Ok(bytes)
}

pub struct IdolPipelineRuntime {
    pub(super) blas: Blas,
    verbose: bool,
    #[cfg(test)]
    pub(super) closure: std::rc::Rc<crate::backend::cuda::engine::closure::Closure>,
    pub cfg: IdolConfig,
    pub vision: IdolVisionEncoderRuntime,
    pub denoiser: IdolDenoiser,
    pub denoiser_ws: IdolDenoiserWorkspace,
    pub octree: IdolOctreeDecoder,
    pub octree_ws: IdolOctreeWorkspace,
    pub gaussian: IdolGaussianDecoder,
    pub gaussian_ws: IdolGaussianWorkspace,
}

impl IdolPipelineRuntime {
    pub fn open(
        idol_dir: &std::path::Path,
        dinov3_dir: &std::path::Path,
        vae_dir: &std::path::Path,
        options: &crate::RunOptions,
    ) -> Result<Self> {
        crate::backend::with_verbose(options.verbose, || {
            use crate::backend::cuda::engine::closure::Closure;
            use crate::backend::cuda::engine::closure::runtime_dir;
            use crate::backend::cuda::ops::common::Ops;
            let started = std::time::Instant::now();
            let device = Device::new(options.device)?;
            ensure!(
                !device.info.arch.fp16_stored_half(),
                "IdolPipelineRuntime requires native BF16 support; device architecture {} uses FP16 stored half",
                device.info.arch
            );
            let common = CommonOpsRef::new(&device.ctx)?;
            let ops = Ops::new(&device.ctx)?;
            let closure = std::rc::Rc::new(Closure::new(false, "Idol".into()));
            for model in [dinov3_dir, vae_dir] {
                runtime_dir(&options.runtime_dir, model, false)?;
            }
            let runtime = runtime_dir(&options.runtime_dir, idol_dir, true)?;
            let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
            let cfg = IdolConfig::from_dir(idol_dir)?;
            let (free_vram, total_vram) = device.ctx.mem_get_info()?;
            let driver_headroom = total_vram / 16;
            let map = |file: &str| -> Result<memmap2::Mmap> {
                let file = std::fs::File::open(idol_dir.join(file))?;
                Ok(unsafe { memmap2::MmapOptions::new().map(&file)? })
            };
            let (den_mmap, oct_mmap, gs_mmap) = (
                map("denoiser.safetensors")?,
                map("decoder.safetensors")?,
                map("decoder_gs.safetensors")?,
            );
            let den_header = SafetensorsHeader::parse_map(&den_mmap, HeaderPolicy::Checkpoint)?;
            let oct_header = SafetensorsHeader::parse_map(&oct_mmap, HeaderPolicy::Checkpoint)?;
            let gs_header = SafetensorsHeader::parse_map(&gs_mmap, HeaderPolicy::Checkpoint)?;
            let m3_weight_bytes = idol_resident_bytes(&den_header)?
                + idol_resident_bytes(&oct_header)?
                + idol_resident_bytes(&gs_header)?;
            let den_pos_pe_bytes = 8192usize * 1024 * size_of::<half::f16>();
            let oct_ws_bytes = IdolOctreeWorkspace::byte_size();
            let gs_ws_bytes = IdolGaussianWorkspace::byte_size();
            let den_ws_b2 = IdolDenoiserWorkspace::byte_size(2);
            let den_ws_b1 = IdolDenoiserWorkspace::byte_size(1);
            let min_m2_bytes = IdolVisionEncoderRuntime::min_resident_bytes(dinov3_dir, vae_dir)?;
            let needed_b2 = driver_headroom
                + min_m2_bytes
                + m3_weight_bytes
                + den_pos_pe_bytes
                + den_ws_b2
                + oct_ws_bytes
                + gs_ws_bytes;
            let cfg_batch = if free_vram >= needed_b2 { 2 } else { 1 };
            let den_ws_bytes = if cfg_batch == 2 { den_ws_b2 } else { den_ws_b1 };
            let m3_ws_bytes = den_pos_pe_bytes + den_ws_bytes + oct_ws_bytes + gs_ws_bytes;
            let vae_reserve_bytes = driver_headroom + m3_weight_bytes + m3_ws_bytes;
            if crate::backend::diagnostics_enabled() {
                eprintln!(
                    "I1_LOAD component=pipeline total_vram={total_vram} driver_headroom={driver_headroom} m3_weight_bytes={m3_weight_bytes} m3_ws_bytes={m3_ws_bytes} vae_reserve_bytes={vae_reserve_bytes} min_m2_bytes={min_m2_bytes} cfg_batch={cfg_batch}"
                );
            }

            let vision = IdolVisionEncoderRuntime::load(
                &device,
                &mut blas,
                common,
                dinov3_dir,
                vae_dir,
                vae_reserve_bytes,
            )?;
            let kernels = Arc::new(IdolSharedKernels::new(&device)?);
            let (denoiser, denoiser_ws) = IdolDenoiser::load(
                &device,
                kernels.clone(),
                cfg.denoiser.args.clone(),
                den_header,
                &den_mmap,
                cfg_batch,
            )?;

            let (octree, octree_ws) = IdolOctreeDecoder::load(
                &device,
                kernels.clone(),
                cfg.decoder.args.clone(),
                oct_header,
                &oct_mmap,
            )?;

            let (gaussian, gaussian_ws) = IdolGaussianDecoder::load(
                &device,
                kernels,
                cfg.decoder_gs.args.clone(),
                gs_header,
                &gs_mmap,
            )?;
            ensure!(
                denoiser.weight_bytes + octree.weight_bytes + gaussian.weight_bytes
                    == m3_weight_bytes,
                "derived M3 weight bytes {m3_weight_bytes} differ from the loaded {}",
                denoiser.weight_bytes + octree.weight_bytes + gaussian.weight_bytes
            );

            device.finish_upload()?;
            closure.freeze_fixed()?;
            closure.ready(started)?;
            Ok(Self {
                blas,
                verbose: options.verbose,
                #[cfg(test)]
                closure,
                cfg,
                vision,
                denoiser,
                denoiser_ws,
                octree,
                octree_ws,
                gaussian,
                gaussian_ws,
            })
        })
    }

    pub fn generate_from_rgb(
        &mut self,
        chw_f32: &[f32],
        seed: u64,
    ) -> Result<(IdolGaussianSplat, IdolCamera)> {
        crate::backend::with_verbose(self.verbose, || {
            let side = self.vision.vae.cfg.sample_size as usize;
            ensure!(
                chw_f32.len() == 3 * side * side,
                "Idol expects three {side} x {side} RGB planes"
            );
            ensure!(
                chw_f32.iter().all(|v| (0.0..=1.0).contains(v)),
                "Idol RGB values must be finite and in [0, 1]"
            );
            let s = self.blas.stream();
            let vae_cnt = 32u32 * 128 * 128;
            let lat_cnt = 8192u32 * 16;
            let cam_cnt = 5u32;
            unsafe {
                s.launch_builder(&self.denoiser.kernels.philox_normal_bf16)
                    .arg(&seed)
                    .arg(&0u64)
                    .arg(&self.vision.vae_ws.noise_nchw)
                    .arg(&i64::from(vae_cnt))
                    .launch(grid((vae_cnt as usize).div_ceil(1024), 256))?;
                s.launch_builder(&self.denoiser.kernels.philox_normal_f32)
                    .arg(&seed)
                    .arg(&u64::from(vae_cnt.div_ceil(4)))
                    .arg(&self.denoiser_ws.latent_in_f32)
                    .arg(&i64::from(lat_cnt))
                    .launch(grid((lat_cnt as usize).div_ceil(1024), 256))?;
                s.launch_builder(&self.denoiser.kernels.philox_normal_f32)
                    .arg(&seed)
                    .arg(&u64::from(vae_cnt.div_ceil(4) + lat_cnt.div_ceil(4)))
                    .arg(&self.denoiser_ws.camera_in_f32)
                    .arg(&i64::from(cam_cnt))
                    .launch(grid(1, 256))?;
            }
            let vae_eps = s.clone_dtoh(&self.vision.vae_ws.noise_nchw)?;
            let init_lat = s.clone_dtoh(&self.denoiser_ws.latent_in_f32.slice(0..8192 * 16))?;
            let init_cam = s.clone_dtoh(&self.denoiser_ws.camera_in_f32.slice(0..5))?;
            self.generate_with_initial_draws(
                chw_f32,
                (&vae_eps, &init_lat, &init_cam),
                (seed, self.denoiser_ws.cfg_batch == 2),
            )
        })
    }

    pub(super) fn generate_with_initial_draws(
        &mut self,
        chw_f32: &[f32],
        (vae_eps_bf16, init_latent_f32, init_camera_f32): (&[bf16], &[f32], &[f32]),
        (octree_seed, batch_cfg): (u64, bool),
    ) -> Result<(IdolGaussianSplat, IdolCamera)> {
        let blas = &self.blas;
        let s = blas.stream();
        let (d_out, v_out) = self
            .vision
            .encode_image(s, blas, chw_f32, vae_eps_bf16, false)?;
        let traj = self.denoiser.sample_flow(
            s,
            blas,
            &mut self.denoiser_ws,
            (init_latent_f32, init_camera_f32),
            (&d_out.feature1, &v_out.feature2_f32),
            batch_cfg,
        )?;
        let anchors = self.octree.sample_octree(
            s,
            blas,
            &mut self.octree_ws,
            &traj.step49_latent,
            (8192, self.cfg.max_voxel_level, octree_seed),
        )?;
        let gs_features = self.gaussian.forward(
            s,
            blas,
            &mut self.gaussian_ws,
            &anchors,
            &traj.step49_latent,
        )?;
        let splat = self
            .gaussian
            .to_representation(&anchors, &gs_features, None)?;
        let cam = IdolCamera::from_raw(&traj.step49_camera)?;
        Ok((splat, cam))
    }
}
