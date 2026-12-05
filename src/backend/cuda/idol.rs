use super::{
    AffineWeights, BiasedWeight, Blas, CommonOpsRef, CudaFunction, CudaSlice, CudaStream, Device,
    DevicePtr, DinoV3Encoder, DinoV3Output, DinoV3Workspace, Flash, Flux2VaeConfig,
    Flux2VaeEncoder, Flux2VaeOutput, Flux2VaeWorkspace, PushKernelArg, SafetensorsLoader, Score,
    Tensor, TensorMut, UnbiasedWeight, VisionEncoderConfig, cubin, dense, grid, stage_view,
};
use crate::backend::gpu::LaunchConfig;
use crate::checkpoint::{HeaderPolicy, SafetensorsHeader};
use anyhow::{Context, Result, bail, ensure};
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

pub struct IdolDenoiserWorkspace {
    pub cfg_batch: usize,
    pub(super) latent_in_f32: CudaSlice<f32>,
    pub(super) camera_in_f32: CudaSlice<f32>,
    cond_f1_in_f32: CudaSlice<f32>,
    cond_f2_in_f32: CudaSlice<f32>,
    t_in_f32: CudaSlice<f32>,
    t_sin_f32: CudaSlice<f32>,
    t_mlp0_f32: CudaSlice<f32>,
    t_emb_f32: CudaSlice<f32>,
    t_mod_f32: CudaSlice<f32>,
    t_mod_f16: CudaSlice<half::f16>,
    block_mod_f16: CudaSlice<half::f16>,
    final_mod_f32: CudaSlice<f32>,
    h_f32_scratch: CudaSlice<f32>,
    h_f32_aux: CudaSlice<f32>,
    h_x_f16: CudaSlice<half::f16>,
    h_cond_f16: CudaSlice<half::f16>,
    h_cam_f16: CudaSlice<half::f16>,
    h_mm_f16: CudaSlice<half::f16>,
    norm_f32: CudaSlice<f32>,
    norm_f16: CudaSlice<half::f16>,
    repo_gate_f32: CudaSlice<f32>,
    repo_content_f32: CudaSlice<f32>,
    repo_delta_f32: CudaSlice<f32>,
    rotary_f32: CudaSlice<f32>,
    qkv_f16: CudaSlice<half::f16>,
    q_f16: CudaSlice<half::f16>,
    k_hm_f16: CudaSlice<half::f16>,
    v_hm_f16: CudaSlice<half::f16>,
    attn_out_f16: CudaSlice<half::f16>,
    proj_out_f16: CudaSlice<half::f16>,
    mlp_fc1_f16: CudaSlice<half::f16>,
    mlp_fc2_f16: CudaSlice<half::f16>,
    v_latent_out_f32: CudaSlice<f32>,
    v_camera_out_f32: CudaSlice<f32>,
    prefill_f16: Flash,
    cond_ready: Option<(usize, u32)>,
}

impl IdolDenoiserWorkspace {
    pub fn byte_size(b: usize) -> usize {
        let l_lat = 8192usize;
        let l_cam = 1usize;
        let l_cond = 4101usize;
        let l_mm = l_lat + l_cond + l_cam;
        let c = 1024usize;
        let h = 16usize;
        let d = 64usize;
        let m = 4096usize;
        let r = 128usize;
        (b * l_lat * 16
            + b * l_cam * 5
            + b * l_cond * 1280
            + b * l_cond * 128
            + b
            + b * 256
            + 2 * b * c
            + b * 6 * c
            + b * 2 * c
            + 2 * b * l_mm * c
            + b * l_mm * c
            + 2 * b * l_mm * r
            + b * l_mm * h * 3
            + b * l_mm * h * d
            + b * l_lat * 16
            + b * l_cam * 5
            + h * l_mm)
            * size_of::<f32>()
            + (2 * b * 6 * c
                + b * l_lat * c
                + b * l_cond * c
                + b * l_cam * c
                + 2 * b * l_mm * c
                + b * l_mm * 3 * c
                + b * l_mm * c
                + 2 * b * h * l_mm * d
                + 2 * b * l_mm * c
                + b * l_mm * m
                + b * l_mm * c)
                * size_of::<half::f16>()
    }
}

pub struct IdolDenoiser {
    pub args: IdolDenoiserArgs,
    pub weight_bytes: usize,
    t_mlp0: BiasedWeight<f32>,
    t_mlp2: BiasedWeight<f32>,
    t_freqs: CudaSlice<f32>,
    adaln_modulation: BiasedWeight<f32>,
    input_layer: BiasedWeight<f32>,
    cond_embedder: BiasedWeight<f32>,
    cond_embedder2: BiasedWeight<f32>,
    pos_pe_f16: CudaSlice<half::f16>,
    noise_repo_layers: Vec<IdolRepoLayer>,
    context_repo_layers: Vec<IdolRepoLayer>,
    repo_layers: Vec<IdolRepoLayer>,
    noise_refiner: Vec<IdolUnifiedBlock>,
    context_refiner: Vec<IdolUnifiedBlock>,
    cam_mlp0: BiasedWeight<f32>,
    cam_mlp2: BiasedWeight<f32>,
    blocks: Vec<IdolUnifiedBlock>,
    shift_table: CudaSlice<f32>,
    out_layer: BiasedWeight<f32>,
    cam_out_layer: BiasedWeight<f32>,
    kernels: Arc<IdolSharedKernels>,
}

impl IdolDenoiser {
    fn load(
        device: &Device,
        kernels: Arc<IdolSharedKernels>,
        args: IdolDenoiserArgs,
        header: SafetensorsHeader,
        safetensors_bytes: &[u8],
        cfg_batch: usize,
    ) -> Result<(Self, IdolDenoiserWorkspace)> {
        ensure!(
            cfg_batch == 1 || cfg_batch == 2,
            "unsupported cfg_batch {cfg_batch}"
        );
        let s = &device.stream;
        let mut loader = SafetensorsLoader::from_header(header, safetensors_bytes)?;
        let t_mlp0 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "t_embedder.mlp.0",
            [1024, 256],
            &kernels.bias_f32,
        )?;
        let t_mlp2 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "t_embedder.mlp.2",
            [1024, 1024],
            &kernels.bias_f32,
        )?;
        let adaln_modulation = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "adaLN_modulation.1",
            [6144, 1024],
            &kernels.bias_f32,
        )?;
        let input_layer = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "input_layer",
            [1024, 16],
            &kernels.bias_f32,
        )?;
        let cond_embedder = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "cond_embedder",
            [1024, 1280],
            &kernels.bias_f32,
        )?;
        let cond_embedder2 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "cond_embedder2",
            [1024, 128],
            &kernels.bias_f32,
        )?;
        let pos_pe = loader.take_f32(s, "pos_pe", &[1, 8192, 3])?;
        let mut noise_repo_layers = Vec::with_capacity(args.num_refiner_blocks);
        for i in 0..args.num_refiner_blocks {
            noise_repo_layers.push(IdolRepoLayer::load(
                &mut loader,
                s,
                &format!("noise_repo_layers.{i}"),
            )?);
        }
        let mut context_repo_layers = Vec::with_capacity(args.num_refiner_blocks);
        for i in 0..args.num_refiner_blocks {
            context_repo_layers.push(IdolRepoLayer::load(
                &mut loader,
                s,
                &format!("context_repo_layers.{i}"),
            )?);
        }
        let mut repo_layers = Vec::with_capacity(args.num_blocks);
        for i in 0..args.num_blocks {
            repo_layers.push(IdolRepoLayer::load(
                &mut loader,
                s,
                &format!("repo_layers.{i}"),
            )?);
        }
        let mut noise_refiner = Vec::with_capacity(args.num_refiner_blocks);
        for i in 0..args.num_refiner_blocks {
            noise_refiner.push(IdolUnifiedBlock::load(
                &mut loader,
                s,
                &format!("noise_refiner.{i}"),
                true,
            )?);
        }
        let mut context_refiner = Vec::with_capacity(args.num_refiner_blocks);
        for i in 0..args.num_refiner_blocks {
            context_refiner.push(IdolUnifiedBlock::load(
                &mut loader,
                s,
                &format!("context_refiner.{i}"),
                false,
            )?);
        }
        let cam_mlp0 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "cam_refiner.mlp.0",
            [1024, 5],
            &kernels.bias_f32,
        )?;
        let cam_mlp2 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "cam_refiner.mlp.2",
            [1024, 1024],
            &kernels.bias_f32,
        )?;
        let mut blocks = Vec::with_capacity(args.num_blocks);
        for i in 0..args.num_blocks {
            blocks.push(IdolUnifiedBlock::load(
                &mut loader,
                s,
                &format!("blocks.{i}"),
                true,
            )?);
        }
        let shift_table = loader.take_f32(s, "shift_table", &[1, 2, 1024])?;
        let out_layer = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "out_layer",
            [16, 1024],
            &kernels.bias_f32,
        )?;
        let cam_out_layer = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "cam_out_layer",
            [5, 1024],
            &kernels.bias_f32,
        )?;
        ensure!(
            loader.remaining.is_empty(),
            "unconsumed denoiser safetensors keys: {:?}",
            loader.remaining
        );
        ensure!(
            loader.loaded_tensors == 560
                && loader.loaded_elements == 370_550_677
                && loader.runtime_bytes == 776_724_052,
            "unexpected denoiser weight counts: tensors={} elems={} bytes={}",
            loader.loaded_tensors,
            loader.loaded_elements,
            loader.runtime_bytes
        );

        let t_freqs_host: Vec<f32> = (0..128)
            .map(|i| (-((10000.0f64.ln() as f32) * (i as f32) / 128.0f32)).exp())
            .collect();
        let t_freqs = s.clone_htod(&t_freqs_host)?;

        let pcd_freqs_host: Vec<f32> = (0..170)
            .map(|i| {
                let exp = if i < 16 {
                    i as f32
                } else {
                    ((i - 16) as f32) / 154.0f32 * 16.0f32
                };
                2.0f32.powf(exp)
            })
            .collect();
        let pcd_freqs = s.clone_htod(&pcd_freqs_host)?;
        let pos_pe_f32 = s.alloc_zeros::<f32>(8192 * 1024)?;
        let pos_pe_f16 = s.alloc_zeros::<half::f16>(8192 * 1024)?;
        let count_pe = 8192u32 * 1024u32;
        unsafe {
            s.launch_builder(&kernels.pcd_pos_f32)
                .arg(&pos_pe)
                .arg(&pcd_freqs)
                .arg(&pos_pe_f32)
                .arg(&8192u32)
                .arg(&1024u32)
                .arg(&170u32)
                .arg(&1i32)
                .arg(&0i32)
                .launch(grid((count_pe as usize).div_ceil(256).min(65535), 256))?;
            s.launch_builder(&kernels.downcast_f32_to_f16)
                .arg(&pos_pe_f32)
                .arg(&pos_pe_f16)
                .arg(&count_pe)
                .launch(grid((count_pe as usize).div_ceil(256).min(65535), 256))?;
        }
        s.synchronize()?;
        drop((pos_pe_f32, pos_pe, pcd_freqs));

        let b = cfg_batch;
        let ws_bytes = IdolDenoiserWorkspace::byte_size(b);
        let (free, _) = device.ctx.mem_get_info()?;
        ensure!(
            free >= ws_bytes,
            "denoiser workspace ({ws_bytes} B) exceeds free device memory ({free} B)"
        );
        let l_lat = 8192usize;
        let l_cam = 1usize;
        let l_cond = 4101usize;
        let l_mm = l_lat + l_cond + l_cam;
        let c = 1024usize;
        let h = 16usize;
        let d = 64usize;
        let m = 4096usize;
        let r = 128usize;
        let ws = IdolDenoiserWorkspace {
            cfg_batch: b,
            latent_in_f32: s.alloc_zeros(b * l_lat * 16)?,
            camera_in_f32: s.alloc_zeros(b * l_cam * 5)?,
            cond_f1_in_f32: s.alloc_zeros(b * l_cond * 1280)?,
            cond_f2_in_f32: s.alloc_zeros(b * l_cond * 128)?,
            t_in_f32: s.alloc_zeros(b)?,
            t_sin_f32: s.alloc_zeros(b * 256)?,
            t_mlp0_f32: s.alloc_zeros(b * c)?,
            t_emb_f32: s.alloc_zeros(b * c)?,
            t_mod_f32: s.alloc_zeros(b * 6 * c)?,
            t_mod_f16: s.alloc_zeros(b * 6 * c)?,
            block_mod_f16: s.alloc_zeros(b * 6 * c)?,
            final_mod_f32: s.alloc_zeros(b * 2 * c)?,
            h_f32_scratch: s.alloc_zeros(b * l_mm * c)?,
            h_f32_aux: s.alloc_zeros(b * l_mm * c)?,
            h_x_f16: s.alloc_zeros(b * l_lat * c)?,
            h_cond_f16: s.alloc_zeros(b * l_cond * c)?,
            h_cam_f16: s.alloc_zeros(b * l_cam * c)?,
            h_mm_f16: s.alloc_zeros(b * l_mm * c)?,
            norm_f32: s.alloc_zeros(b * l_mm * c)?,
            norm_f16: s.alloc_zeros(b * l_mm * c)?,
            repo_gate_f32: s.alloc_zeros(b * l_mm * r)?,
            repo_content_f32: s.alloc_zeros(b * l_mm * r)?,
            repo_delta_f32: s.alloc_zeros(b * l_mm * h * 3)?,
            rotary_f32: s.alloc_zeros(b * l_mm * h * d)?,
            qkv_f16: s.alloc_zeros(b * l_mm * 3 * c)?,
            q_f16: s.alloc_zeros(b * l_mm * c)?,
            k_hm_f16: s.alloc_zeros(b * h * l_mm * d)?,
            v_hm_f16: s.alloc_zeros(b * h * l_mm * d)?,
            attn_out_f16: s.alloc_zeros(b * l_mm * c)?,
            proj_out_f16: s.alloc_zeros(b * l_mm * c)?,
            mlp_fc1_f16: s.alloc_zeros(b * l_mm * m)?,
            mlp_fc2_f16: s.alloc_zeros(b * l_mm * c)?,
            v_latent_out_f32: s.alloc_zeros(b * l_lat * 16)?,
            v_camera_out_f32: s.alloc_zeros(b * l_cam * 5)?,
            prefill_f16: Flash::new_f16(
                s.clone(),
                l_mm,
                h,
                h,
                d,
                Score::from_tokens((d as f32).sqrt().recip(), None)?,
            )?,
            cond_ready: None,
        };
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "I1_LOAD component=denoiser tensors={} elems={} f16_tensors={} f16_bytes={} f32_tensors={} f32_bytes={} weight_bytes={} cfg_batch={} ws_bytes={}",
                loader.loaded_tensors,
                loader.loaded_elements,
                loader.f16_tensors,
                loader.f16_bytes,
                loader.f32_tensors,
                loader.f32_bytes,
                loader.runtime_bytes,
                cfg_batch,
                ws_bytes
            );
        }
        Ok((
            Self {
                args,
                weight_bytes: loader.runtime_bytes,
                t_mlp0,
                t_mlp2,
                t_freqs,
                adaln_modulation,
                input_layer,
                cond_embedder,
                cond_embedder2,
                pos_pe_f16,
                noise_repo_layers,
                context_repo_layers,
                repo_layers,
                noise_refiner,
                context_refiner,
                cam_mlp0,
                cam_mlp2,
                blocks,
                shift_table,
                out_layer,
                cam_out_layer,
                kernels,
            },
            ws,
        ))
    }

    fn run_repo_and_block(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolDenoiserWorkspace,
        repo: &IdolRepoLayer,
        block: &IdolUnifiedBlock,
        seq_info: (u32, u32, bool, f32),
    ) -> Result<()> {
        let (batch, seq_len, use_h_mm, qk_scale) = seq_info;
        let rows = batch * seq_len;
        let c = 1024u32;
        let h = 16u32;
        let d = 64u32;
        let r_dim = 128u32;
        let m_dim = 4096u32;
        let h_ptr = if use_h_mm {
            ws.h_mm_f16.device_ptr(s).0
        } else if seq_len == 8192 {
            ws.h_x_f16.device_ptr(s).0
        } else {
            ws.h_cond_f16.device_ptr(s).0
        };
        let norm_f32_ptr = ws.norm_f32.device_ptr(s).0;
        let norm_f16_ptr = ws.norm_f16.device_ptr(s).0;

        self.kernels.launch_ln_f16_to_f32(
            s,
            h_ptr,
            Some(&repo.norm),
            norm_f32_ptr,
            rows,
            1e-5f32,
        )?;
        repo.gate_map.run(
            s,
            blas,
            stage_view(&ws.norm_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.repo_gate_f32, s, [rows, r_dim])?),
        )?;
        repo.content_map.run(
            s,
            blas,
            stage_view(&ws.norm_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.repo_content_f32, s, [rows, r_dim])?),
        )?;
        let repo_elems = i32::try_from(rows * r_dim)?;
        unsafe {
            s.launch_builder(&self.kernels.silu_mul_split_f32)
                .arg(&ws.repo_gate_f32)
                .arg(&ws.repo_content_f32)
                .arg(&ws.repo_gate_f32)
                .arg(&repo_elems)
                .arg(&0i32)
                .launch(grid((repo_elems as usize).div_ceil(256).min(65535), 256))?;
        }
        repo.final_map.run(
            s,
            blas,
            stage_view(&ws.repo_gate_f32, s, [rows, r_dim])?,
            &mut TensorMut(stage_view(&ws.repo_delta_f32, s, [rows, 48])?),
        )?;
        let rope_rows = rows * h;
        unsafe {
            s.launch_builder(&self.kernels.rope_pair_rows_3d)
                .arg(&ws.repo_delta_f32)
                .arg(&repo.freqs)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(h)?)
                .arg(&i32::try_from(d)?)
                .arg(&ws.rotary_f32)
                .launch(grid(
                    (rope_rows as usize * d as usize / 2).div_ceil(256),
                    256,
                ))?;
        }

        if let Some(st) = &block.shift_table {
            let mod_elems = 6144usize;
            for b_idx in 0..batch as usize {
                s.memcpy_dtod(
                    st,
                    &mut ws
                        .block_mod_f16
                        .slice_mut(b_idx * mod_elems..(b_idx + 1) * mod_elems),
                )?;
            }
            let b_mod_ptr = ws.block_mod_f16.device_ptr(s).0;
            let total_mod = i32::try_from(batch * mod_elems as u32)?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&ws.block_mod_f16)
                    .arg(&ws.t_mod_f16)
                    .arg(&total_mod)
                    .launch(grid((total_mod as usize).div_ceil(256), 256))?;
            }
            self.kernels
                .launch_ln_f16(s, h_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            let scale_msa_ptr = b_mod_ptr + 1024 * 2;
            let shift_msa_ptr = b_mod_ptr;
            unsafe {
                s.launch_builder(&self.kernels.row_modulate_f16)
                    .arg(&norm_f16_ptr)
                    .arg(&shift_msa_ptr)
                    .arg(&scale_msa_ptr)
                    .arg(&0u64)
                    .arg(&norm_f16_ptr)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
        } else {
            self.kernels.launch_ln_f16(
                s,
                h_ptr,
                block.norm1.as_ref(),
                norm_f16_ptr,
                rows,
                1e-6f32,
            )?;
        }

        block.qkv.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.norm_f16, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.qkv_f16, s, [rows, 3 * c])?),
        )?;
        let unpack_total = u64::from(rows) * u64::from(c);
        unsafe {
            s.launch_builder(&self.kernels.qkv_unpack_hm_f16)
                .arg(&ws.qkv_f16)
                .arg(&ws.q_f16)
                .arg(&ws.attn_out_f16)
                .arg(&ws.v_hm_f16)
                .arg(&batch)
                .arg(&seq_len)
                .arg(&h)
                .arg(&d)
                .arg(&3i32)
                .launch(grid(unpack_total.div_ceil(256).min(65535) as usize, 256))?;
            s.launch_builder(&self.kernels.rope_pair_tail_f16)
                .arg(&ws.q_f16)
                .arg(&ws.rotary_f32)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(h)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(h)?)
                .launch(grid(
                    (rope_rows as usize * d as usize / 2).div_ceil(256),
                    256,
                ))?;
            s.launch_builder(&self.kernels.rope_pair_tail_f16)
                .arg(&ws.attn_out_f16)
                .arg(&ws.rotary_f32)
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(h)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(d)?)
                .arg(&i32::try_from(h)?)
                .launch(grid(
                    (rope_rows as usize * d as usize / 2).div_ceil(256),
                    256,
                ))?;
            s.launch_builder(&self.kernels.l2_norm_scale_f16)
                .arg(&ws.q_f16)
                .arg(&block.q_norm)
                .arg(&ws.q_f16)
                .arg(&rows)
                .arg(&h)
                .arg(&d)
                .arg(&qk_scale)
                .arg(&1e-12f32)
                .arg(&0u32)
                .launch(grid(rope_rows as usize, 64))?;
            s.launch_builder(&self.kernels.l2_norm_scale_f16)
                .arg(&ws.attn_out_f16)
                .arg(&block.k_norm)
                .arg(&ws.k_hm_f16)
                .arg(&rows)
                .arg(&h)
                .arg(&d)
                .arg(&qk_scale)
                .arg(&1e-12f32)
                .arg(&seq_len)
                .launch(grid(rope_rows as usize, 64))?;
        }

        let slice_elems = (seq_len as usize) * (c as usize);
        for b_idx in 0..batch {
            let start = (b_idx as usize) * slice_elems;
            let end = start + slice_elems;
            let q_view = ws.q_f16.slice(start..end);
            let k_view = ws.k_hm_f16.slice(start..end);
            let v_view = ws.v_hm_f16.slice(start..end);
            let mut o_view = ws.attn_out_f16.slice_mut(start..end);
            ws.prefill_f16.run_f16(
                &q_view,
                c as usize,
                &k_view,
                &v_view,
                &mut o_view,
                (seq_len as usize, seq_len as usize, seq_len as usize),
            )?;
        }

        block.out.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.attn_out_f16, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.proj_out_f16, s, [rows, c])?),
        )?;

        if block.shift_table.is_some() {
            let b_mod_ptr = ws.block_mod_f16.device_ptr(s).0;
            let gate_msa_ptr = b_mod_ptr + 2 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_gated_add_f16)
                    .arg(&h_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&gate_msa_ptr)
                    .arg(&0u64)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
            self.kernels
                .launch_ln_f16(s, h_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            let shift_mlp_ptr = b_mod_ptr + 3 * 1024 * 2;
            let scale_mlp_ptr = b_mod_ptr + 4 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_modulate_f16)
                    .arg(&norm_f16_ptr)
                    .arg(&shift_mlp_ptr)
                    .arg(&scale_mlp_ptr)
                    .arg(&0u64)
                    .arg(&norm_f16_ptr)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
        } else {
            let total_elems = i32::try_from(rows * c)?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&h_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&total_elems)
                    .launch(grid((total_elems as usize).div_ceil(256).min(65535), 256))?;
            }
            self.kernels.launch_ln_f16(
                s,
                h_ptr,
                block.norm2.as_ref(),
                norm_f16_ptr,
                rows,
                1e-6f32,
            )?;
        }

        block.mlp0.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.norm_f16, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?),
        )?;
        let mlp_elems = u64::from(rows) * u64::from(m_dim);
        unsafe {
            s.launch_builder(&self.kernels.gelu_f16)
                .arg(&ws.mlp_fc1_f16)
                .arg(&ws.mlp_fc1_f16)
                .arg(&u32::try_from(mlp_elems)?)
                .arg(&1u32)
                .arg(&1u32)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1i32)
                .launch(grid(mlp_elems.div_ceil(256).min(65535) as usize, 256))?;
        }
        block.mlp2.run_f16(
            s,
            blas,
            &self.kernels.bias_f16,
            stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?,
            &mut TensorMut(stage_view(&ws.mlp_fc2_f16, s, [rows, c])?),
        )?;
        if block.shift_table.is_some() {
            let b_mod_ptr = ws.block_mod_f16.device_ptr(s).0;
            let gate_mlp_ptr = b_mod_ptr + 5 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_gated_add_f16)
                    .arg(&h_ptr)
                    .arg(&ws.mlp_fc2_f16)
                    .arg(&gate_mlp_ptr)
                    .arg(&0u64)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&batch)
                    .launch(row_grid(rows, c))?;
            }
        } else {
            let total_elems = i32::try_from(rows * c)?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&h_ptr)
                    .arg(&ws.mlp_fc2_f16)
                    .arg(&total_elems)
                    .launch(grid((total_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }
        Ok(())
    }

    pub fn forward_batch(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolDenoiserWorkspace,
        batch: usize,
        t_val: f32,
        qk_scale: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(
            batch >= 1 && batch <= ws.cfg_batch,
            "invalid batch {batch} for ws.cfg_batch={}",
            ws.cfg_batch
        );
        ensure!(
            t_val.is_finite() && qk_scale.is_finite() && qk_scale > 0.0,
            "invalid denoiser scalar t_val={t_val} qk_scale={qk_scale}"
        );
        let b = batch as u32;
        let l_lat = 8192u32;
        let l_cond = 4101u32;
        let l_cam = 1u32;
        let l_mm = l_lat + l_cond + l_cam;
        let c = 1024u32;
        let cond_key = (batch, qk_scale.to_bits());
        let recompute_cond = ws.cond_ready != Some(cond_key);

        self.input_layer.run(
            s,
            blas,
            stage_view(&ws.latent_in_f32, s, [b * l_lat, 16])?,
            &mut TensorMut(stage_view(&ws.h_f32_scratch, s, [b * l_lat, c])?),
        )?;
        let lat_elems = b * l_lat * c;
        let pe_elems = i32::try_from(l_lat * c)?;
        let hx_ptr = ws.h_x_f16.device_ptr(s).0;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.h_f32_scratch)
                .arg(&ws.h_x_f16)
                .arg(&lat_elems)
                .launch(grid((lat_elems as usize).div_ceil(256).min(65535), 256))?;
            for b_idx in 0..b {
                let dst_ptr = hx_ptr + u64::from(b_idx * l_lat * c) * 2;
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&dst_ptr)
                    .arg(&self.pos_pe_f16)
                    .arg(&pe_elems)
                    .launch(grid((pe_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }

        if recompute_cond {
            ws.cond_ready = None;
            self.cond_embedder.run(
                s,
                blas,
                stage_view(&ws.cond_f1_in_f32, s, [b * l_cond, 1280])?,
                &mut TensorMut(stage_view(&ws.h_f32_scratch, s, [b * l_cond, c])?),
            )?;
            self.cond_embedder2.run(
                s,
                blas,
                stage_view(&ws.cond_f2_in_f32, s, [b * l_cond, 128])?,
                &mut TensorMut(stage_view(&ws.h_f32_aux, s, [b * l_cond, c])?),
            )?;
            let cond_elems = b * l_cond * c;
            unsafe {
                s.launch_builder(&self.kernels.add_scale_f32)
                    .arg(&ws.h_f32_scratch)
                    .arg(&ws.h_f32_aux)
                    .arg(&i64::from(cond_elems))
                    .arg(&1.0f32)
                    .launch(grid((cond_elems as usize).div_ceil(256), 256))?;
                s.launch_builder(&self.kernels.downcast_f32_to_f16)
                    .arg(&ws.h_f32_scratch)
                    .arg(&ws.h_cond_f16)
                    .arg(&cond_elems)
                    .launch(grid((cond_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }

        s.memcpy_htod(&vec![t_val; batch], &mut ws.t_in_f32.slice_mut(0..batch))?;
        unsafe {
            s.launch_builder(&self.kernels.sinusoidal_f32)
                .arg(&ws.t_in_f32)
                .arg(&self.t_freqs)
                .arg(&ws.t_sin_f32)
                .arg(&b)
                .arg(&128u32)
                .arg(&0i32)
                .launch(grid((b as usize * 128).div_ceil(256), 256))?;
        }
        self.t_mlp0.run(
            s,
            blas,
            stage_view(&ws.t_sin_f32, s, [b, 256])?,
            &mut TensorMut(stage_view(&ws.t_mlp0_f32, s, [b, c])?),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.silu_row_f32)
                .arg(&ws.t_mlp0_f32)
                .arg(&0u64)
                .arg(&ws.t_mlp0_f32)
                .arg(&(b * c))
                .arg(&c)
                .launch(grid((b * c).div_ceil(256) as usize, 256))?;
        }
        self.t_mlp2.run(
            s,
            blas,
            stage_view(&ws.t_mlp0_f32, s, [b, c])?,
            &mut TensorMut(stage_view(&ws.t_emb_f32, s, [b, c])?),
        )?;
        s.memcpy_dtod(
            &ws.t_emb_f32.slice(0..batch * c as usize),
            &mut ws.t_mlp0_f32.slice_mut(0..batch * c as usize),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.silu_row_f32)
                .arg(&ws.t_mlp0_f32)
                .arg(&0u64)
                .arg(&ws.t_mlp0_f32)
                .arg(&(b * c))
                .arg(&c)
                .launch(grid((b * c).div_ceil(256) as usize, 256))?;
        }
        self.adaln_modulation.run(
            s,
            blas,
            stage_view(&ws.t_mlp0_f32, s, [b, c])?,
            &mut TensorMut(stage_view(&ws.t_mod_f32, s, [b, 6144])?),
        )?;
        let mod_total = b * 6144;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.t_mod_f32)
                .arg(&ws.t_mod_f16)
                .arg(&mod_total)
                .launch(grid((mod_total as usize).div_ceil(256), 256))?;
        }

        for (repo, blk) in self.noise_repo_layers.iter().zip(&self.noise_refiner) {
            self.run_repo_and_block(s, blas, ws, repo, blk, (b, l_lat, false, qk_scale))?;
        }
        if recompute_cond {
            for (repo, blk) in self.context_repo_layers.iter().zip(&self.context_refiner) {
                self.run_repo_and_block(s, blas, ws, repo, blk, (b, l_cond, false, qk_scale))?;
            }
            ws.cond_ready = Some(cond_key);
        }

        self.cam_mlp0.run(
            s,
            blas,
            stage_view(&ws.camera_in_f32, s, [b * l_cam, 5])?,
            &mut TensorMut(stage_view(&ws.h_f32_scratch, s, [b * l_cam, c])?),
        )?;
        let cam_elems = u64::from(b * l_cam * c);
        let cam_elems_u32 = b * l_cam * c;
        unsafe {
            s.launch_builder(&self.kernels.gelu_f32)
                .arg(&ws.h_f32_scratch)
                .arg(&ws.h_f32_scratch)
                .arg(&u32::try_from(cam_elems)?)
                .arg(&1u32)
                .arg(&1u32)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1u64)
                .arg(&1i32)
                .launch(grid((cam_elems as usize).div_ceil(256), 256))?;
        }
        self.cam_mlp2.run(
            s,
            blas,
            stage_view(&ws.h_f32_scratch, s, [b * l_cam, c])?,
            &mut TensorMut(stage_view(&ws.h_f32_aux, s, [b * l_cam, c])?),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.h_f32_aux)
                .arg(&ws.h_cam_f16)
                .arg(&cam_elems_u32)
                .launch(grid((cam_elems_u32 as usize).div_ceil(256), 256))?;
        }

        for b_idx in 0..batch {
            let mm_base = b_idx * (l_mm as usize) * (c as usize);
            let x_len = (l_lat as usize) * (c as usize);
            let cond_len = (l_cond as usize) * (c as usize);
            let cam_len = (l_cam as usize) * (c as usize);
            s.memcpy_dtod(
                &ws.h_x_f16.slice(b_idx * x_len..(b_idx + 1) * x_len),
                &mut ws.h_mm_f16.slice_mut(mm_base..mm_base + x_len),
            )?;
            s.memcpy_dtod(
                &ws.h_cond_f16
                    .slice(b_idx * cond_len..(b_idx + 1) * cond_len),
                &mut ws
                    .h_mm_f16
                    .slice_mut(mm_base + x_len..mm_base + x_len + cond_len),
            )?;
            s.memcpy_dtod(
                &ws.h_cam_f16.slice(b_idx * cam_len..(b_idx + 1) * cam_len),
                &mut ws
                    .h_mm_f16
                    .slice_mut(mm_base + x_len + cond_len..mm_base + x_len + cond_len + cam_len),
            )?;
        }

        for (repo, blk) in self.repo_layers.iter().zip(&self.blocks) {
            self.run_repo_and_block(s, blas, ws, repo, blk, (b, l_mm, true, qk_scale))?;
        }

        for b_idx in 0..batch {
            let mm_base = b_idx * (l_mm as usize) * (c as usize);
            let x_len = (l_lat as usize) * (c as usize);
            let cond_len = (l_cond as usize) * (c as usize);
            let cam_len = (l_cam as usize) * (c as usize);
            s.memcpy_dtod(
                &ws.h_mm_f16.slice(mm_base..mm_base + x_len),
                &mut ws.h_x_f16.slice_mut(b_idx * x_len..(b_idx + 1) * x_len),
            )?;
            s.memcpy_dtod(
                &ws.h_mm_f16
                    .slice(mm_base + x_len + cond_len..mm_base + x_len + cond_len + cam_len),
                &mut ws
                    .h_cam_f16
                    .slice_mut(b_idx * cam_len..(b_idx + 1) * cam_len),
            )?;
        }

        let hx_f16_ptr = ws.h_x_f16.device_ptr(s).0;
        let hcam_f16_ptr = ws.h_cam_f16.device_ptr(s).0;
        let hx_f32_ptr = ws.h_f32_scratch.device_ptr(s).0;
        let hcam_f32_ptr = ws.h_f32_aux.device_ptr(s).0;
        self.kernels
            .launch_ln_f16_to_f32(s, hx_f16_ptr, None, hx_f32_ptr, b * l_lat, 1e-5f32)?;
        self.kernels.launch_ln_f16_to_f32(
            s,
            hcam_f16_ptr,
            None,
            hcam_f32_ptr,
            b * l_cam,
            1e-5f32,
        )?;

        for b_idx in 0..batch {
            let dst_base = b_idx * 2048;
            s.memcpy_dtod(
                &self.shift_table,
                &mut ws.final_mod_f32.slice_mut(dst_base..dst_base + 2048),
            )?;
            let temb_slice = ws.t_emb_f32.slice(b_idx * 1024..(b_idx + 1) * 1024);
            let temb_ptr = temb_slice.device_ptr(s).0;
            let fmod_ptr = ws.final_mod_f32.device_ptr(s).0 + (dst_base * 4) as u64;
            let fmod_ptr2 = fmod_ptr + 1024 * 4;
            let c_i32 = 1024i32;
            unsafe {
                s.launch_builder(&self.kernels.add_scale_f32)
                    .arg(&fmod_ptr)
                    .arg(&temb_ptr)
                    .arg(&i64::from(c_i32))
                    .arg(&1.0f32)
                    .launch(grid(4, 256))?;
                s.launch_builder(&self.kernels.add_scale_f32)
                    .arg(&fmod_ptr2)
                    .arg(&temb_ptr)
                    .arg(&i64::from(c_i32))
                    .arg(&1.0f32)
                    .launch(grid(4, 256))?;
            }
        }
        let fmod_base = ws.final_mod_f32.device_ptr(s).0;
        let shift_ptr = fmod_base;
        let scale_ptr = fmod_base + 1024 * 4;
        unsafe {
            s.launch_builder(&self.kernels.row_modulate_f32)
                .arg(&hx_f32_ptr)
                .arg(&shift_ptr)
                .arg(&scale_ptr)
                .arg(&0u64)
                .arg(&hx_f32_ptr)
                .arg(&(b * l_lat))
                .arg(&c)
                .arg(&2048u64)
                .arg(&b)
                .launch(row_grid(b * l_lat, c))?;
            s.launch_builder(&self.kernels.row_modulate_f32)
                .arg(&hcam_f32_ptr)
                .arg(&shift_ptr)
                .arg(&scale_ptr)
                .arg(&0u64)
                .arg(&hcam_f32_ptr)
                .arg(&(b * l_cam))
                .arg(&c)
                .arg(&2048u64)
                .arg(&b)
                .launch(row_grid(b * l_cam, c))?;
        }

        self.out_layer.run(
            s,
            blas,
            stage_view(&ws.h_f32_scratch, s, [b * l_lat, c])?,
            &mut TensorMut(stage_view(&ws.v_latent_out_f32, s, [b * l_lat, 16])?),
        )?;
        self.cam_out_layer.run(
            s,
            blas,
            stage_view(&ws.h_f32_aux, s, [b * l_cam, c])?,
            &mut TensorMut(stage_view(&ws.v_camera_out_f32, s, [b * l_cam, 5])?),
        )?;

        let v_lat = s.clone_dtoh(&ws.v_latent_out_f32.slice(0..batch * 8192 * 16))?;
        let v_cam = s.clone_dtoh(&ws.v_camera_out_f32.slice(0..batch * 5))?;
        Ok((v_lat, v_cam))
    }

    pub fn prepare_conditioning(
        &self,
        s: &Arc<CudaStream>,
        ws: &mut IdolDenoiserWorkspace,
        feature1: &[f32],
        feature2: &[f32],
    ) -> Result<()> {
        ws.cond_ready = None;
        let f1_len = 4101 * 1280;
        let f2_len = 4101 * 128;
        ensure!(
            feature1.len() == f1_len && feature2.len() == f2_len,
            "unexpected conditioning lengths: {} and {}",
            feature1.len(),
            feature2.len()
        );
        s.memcpy_htod(feature1, &mut ws.cond_f1_in_f32.slice_mut(0..f1_len))?;
        s.memcpy_htod(feature2, &mut ws.cond_f2_in_f32.slice_mut(0..f2_len))?;
        if ws.cfg_batch == 2 {
            s.memset_zeros(&mut ws.cond_f1_in_f32.slice_mut(f1_len..2 * f1_len))?;
            s.memset_zeros(&mut ws.cond_f2_in_f32.slice_mut(f2_len..2 * f2_len))?;
        }
        Ok(())
    }

    pub fn eval_single(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolDenoiserWorkspace,
        (latent_f32, camera_f32): (&[f32], &[f32]),
        cond: (&[f32], &[f32]),
        (t_val, qk_scale): (f32, f32),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(
            latent_f32.len() == 8192 * 16
                && camera_f32.len() == 5
                && cond.0.len() == 4101 * 1280
                && cond.1.len() == 4101 * 128,
            "unexpected denoiser eval_single lengths: lat={} cam={} f1={} f2={}",
            latent_f32.len(),
            camera_f32.len(),
            cond.0.len(),
            cond.1.len()
        );
        ws.cond_ready = None;
        s.memcpy_htod(latent_f32, &mut ws.latent_in_f32.slice_mut(0..8192 * 16))?;
        s.memcpy_htod(camera_f32, &mut ws.camera_in_f32.slice_mut(0..5))?;
        s.memcpy_htod(cond.0, &mut ws.cond_f1_in_f32.slice_mut(0..4101 * 1280))?;
        s.memcpy_htod(cond.1, &mut ws.cond_f2_in_f32.slice_mut(0..4101 * 128))?;
        self.forward_batch(s, blas, ws, 1, t_val, qk_scale)
    }

    pub(super) fn sample_flow(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolDenoiserWorkspace,
        (init_latent, init_camera): (&[f32], &[f32]),
        cond: (&[f32], &[f32]),
        batch_cfg: bool,
    ) -> Result<IdolFlowTrajectory> {
        ensure!(
            !batch_cfg || ws.cfg_batch == 2,
            "batch_cfg=true requires ws.cfg_batch=2"
        );
        ensure!(
            init_latent.len() == 8192 * 16
                && init_camera.len() == 5
                && cond.0.len() == 4101 * 1280
                && cond.1.len() == 4101 * 128,
            "unexpected denoiser sample_flow lengths: lat={} cam={} f1={} f2={}",
            init_latent.len(),
            init_camera.len(),
            cond.0.len(),
            cond.1.len()
        );
        let steps = 50usize;
        let rescale_t = 3.0f64;
        let cfg_strength = 3.0f32;
        let mut t_seq = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let u = 1.0f64 - (i as f64) / (steps as f64);
            let t = rescale_t * u / (1.0f64 + (rescale_t - 1.0f64) * u);
            t_seq.push(t);
        }
        let mut lat = init_latent.to_vec();
        let mut cam = init_camera.to_vec();
        let uncond = (!batch_cfg).then(|| (vec![0.0f32; 4101 * 1280], vec![0.0f32; 4101 * 128]));
        if batch_cfg {
            self.prepare_conditioning(s, ws, cond.0, cond.1)?;
        }
        let mut step0_lat = Vec::new();
        let mut step0_cam = Vec::new();
        let mut step9_lat = Vec::new();
        let mut step9_cam = Vec::new();
        let mut step24_lat = Vec::new();
        let mut step24_cam = Vec::new();

        for i in 0..steps {
            let t_model = (1000.0f64 * t_seq[i]) as f32;
            let dt = (t_seq[i] - t_seq[i + 1]) as f32;
            let (vc_lat, vc_cam, vu_lat, vu_cam) = if batch_cfg {
                let lat_len = 8192 * 16;
                s.memcpy_htod(&lat, &mut ws.latent_in_f32.slice_mut(0..lat_len))?;
                s.memcpy_htod(&lat, &mut ws.latent_in_f32.slice_mut(lat_len..2 * lat_len))?;
                s.memcpy_htod(&cam, &mut ws.camera_in_f32.slice_mut(0..5))?;
                s.memcpy_htod(&cam, &mut ws.camera_in_f32.slice_mut(5..10))?;
                let (both_lat, both_cam) = self.forward_batch(s, blas, ws, 2, t_model, 8.0f32)?;
                (
                    both_lat[..lat_len].to_vec(),
                    both_cam[..5].to_vec(),
                    both_lat[lat_len..].to_vec(),
                    both_cam[5..].to_vec(),
                )
            } else {
                let (zero_f1, zero_f2) = uncond
                    .as_ref()
                    .context("unconditional conditioning buffers missing")?;
                let (vcl, vcc) =
                    self.eval_single(s, blas, ws, (&lat, &cam), cond, (t_model, 8.0f32))?;
                let (vul, vuc) = self.eval_single(
                    s,
                    blas,
                    ws,
                    (&lat, &cam),
                    (zero_f1, zero_f2),
                    (t_model, 8.0f32),
                )?;
                (vcl, vcc, vul, vuc)
            };
            for ((x, vc), vu) in lat.iter_mut().zip(&vc_lat).zip(&vu_lat) {
                let v = (1.0f32 + cfg_strength) * (*vc) - cfg_strength * (*vu);
                *x -= v * dt;
            }
            for ((x, vc), vu) in cam.iter_mut().zip(&vc_cam).zip(&vu_cam) {
                let v = (1.0f32 + cfg_strength) * (*vc) - cfg_strength * (*vu);
                *x -= v * dt;
            }
            if i == 0 {
                step0_lat.clone_from(&lat);
                step0_cam.clone_from(&cam);
            } else if i == 9 {
                step9_lat.clone_from(&lat);
                step9_cam.clone_from(&cam);
            } else if i == 24 {
                step24_lat.clone_from(&lat);
                step24_cam.clone_from(&cam);
            }
        }
        Ok(IdolFlowTrajectory {
            step0_latent: step0_lat,
            step0_camera: step0_cam,
            step9_latent: step9_lat,
            step9_camera: step9_cam,
            step24_latent: step24_lat,
            step24_camera: step24_cam,
            step49_latent: lat,
            step49_camera: cam,
        })
    }
}

pub struct IdolFlowTrajectory {
    pub step0_latent: Vec<f32>,
    pub step0_camera: Vec<f32>,
    pub step9_latent: Vec<f32>,
    pub step9_camera: Vec<f32>,
    pub step24_latent: Vec<f32>,
    pub step24_camera: Vec<f32>,
    pub step49_latent: Vec<f32>,
    pub step49_camera: Vec<f32>,
}

struct IdolCrossOnlyBlock {
    to_q: BiasedWeight<half::f16>,
    to_kv: BiasedWeight<half::f16>,
    q_norm: CudaSlice<f32>,
    k_norm: CudaSlice<f32>,
    to_out: BiasedWeight<half::f16>,
    mlp0: BiasedWeight<half::f16>,
    mlp2: BiasedWeight<half::f16>,
}

impl IdolCrossOnlyBlock {
    fn load(loader: &mut SafetensorsLoader<'_>, s: &Arc<CudaStream>, prefix: &str) -> Result<Self> {
        Ok(Self {
            to_q: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.cross_attn.to_q"),
                [1024, 1024],
            )?,
            to_kv: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.cross_attn.to_kv"),
                [2048, 16],
            )?,
            q_norm: loader.take_f32(
                s,
                &format!("{prefix}.cross_attn.q_rms_norm.gamma"),
                &[16, 64],
            )?,
            k_norm: loader.take_f32(
                s,
                &format!("{prefix}.cross_attn.k_rms_norm.gamma"),
                &[16, 64],
            )?,
            to_out: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.cross_attn.to_out"),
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

pub struct IdolOctreeWorkspace {
    cond_in_f32: CudaSlice<f32>,
    context_f16: CudaSlice<half::f16>,
    pub(super) coords_f32: CudaSlice<f32>,
    h_f32: CudaSlice<f32>,
    pe_f32: CudaSlice<f32>,
    l_in_f32: CudaSlice<f32>,
    l_sin_f32: CudaSlice<f32>,
    l_mlp0_f32: CudaSlice<f32>,
    l_emb_f32: CudaSlice<f32>,
    level_mod_f32: CudaSlice<f32>,
    level_mod_f16: CudaSlice<half::f16>,
    out_f16: CudaSlice<half::f16>,
    norm_f32: CudaSlice<f32>,
    norm_f16: CudaSlice<half::f16>,
    q_f16: CudaSlice<half::f16>,
    kv_f16: CudaSlice<half::f16>,
    k_hm_f16: Vec<CudaSlice<half::f16>>,
    v_hm_f16: Vec<CudaSlice<half::f16>>,
    cached_cond_host: Vec<f32>,
    attn_out_f16: CudaSlice<half::f16>,
    proj_out_f16: CudaSlice<half::f16>,
    mlp_fc1_f16: CudaSlice<half::f16>,
    mlp_fc2_f16: CudaSlice<half::f16>,
    logits_f32: CudaSlice<f32>,
    prefill_f16: Flash,
}

impl IdolOctreeWorkspace {
    pub fn byte_size() -> usize {
        Self::byte_size_for_blocks(4)
    }

    pub fn byte_size_for_blocks(blocks: usize) -> usize {
        let n_max = 8192usize;
        let c = 1024usize;
        let h = 16usize;
        let d = 64usize;
        let m = 4096usize;
        (n_max * 16
            + n_max * 3
            + 2 * n_max * c
            + 1
            + 256
            + 2 * c
            + 6 * c
            + n_max * c
            + n_max * 8
            + h * n_max)
            * size_of::<f32>()
            + (n_max * 16
                + 6 * c
                + 3 * n_max * c
                + n_max * 2 * c
                + 2 * blocks * h * n_max * d
                + 2 * n_max * c
                + n_max * m
                + n_max * c)
                * size_of::<half::f16>()
    }
}

pub struct IdolOctreeDecoder {
    pub args: IdolOctreeDecoderArgs,
    pub weight_bytes: usize,
    in_proj: BiasedWeight<f32>,
    pcd_freqs: CudaSlice<f32>,
    input_layer: BiasedWeight<f32>,
    l_freqs: CudaSlice<f32>,
    l_mlp0: BiasedWeight<f32>,
    l_mlp2: BiasedWeight<f32>,
    adaln_modulation: BiasedWeight<f32>,
    blocks: Vec<IdolCrossOnlyBlock>,
    out_proj: BiasedWeight<f32>,
    kernels: Arc<IdolSharedKernels>,
}

impl IdolOctreeDecoder {
    fn load(
        device: &Device,
        kernels: Arc<IdolSharedKernels>,
        args: IdolOctreeDecoderArgs,
        header: SafetensorsHeader,
        safetensors_bytes: &[u8],
    ) -> Result<(Self, IdolOctreeWorkspace)> {
        let s = &device.stream;
        let mut loader = SafetensorsLoader::from_header(header, safetensors_bytes)?;
        let in_proj =
            BiasedWeight::<f32>::load_f32(&mut loader, s, "in_proj", [1024, 3], &kernels.bias_f32)?;
        let input_layer = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "input_layer",
            [1024, 1024],
            &kernels.bias_f32,
        )?;
        let l_mlp0 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "l_embedder.mlp.0",
            [1024, 256],
            &kernels.bias_f32,
        )?;
        let l_mlp2 = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "l_embedder.mlp.2",
            [1024, 1024],
            &kernels.bias_f32,
        )?;
        let adaln_modulation = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "adaLN_modulation.1",
            [6144, 1024],
            &kernels.bias_f32,
        )?;
        let mut blocks = Vec::with_capacity(args.num_blocks);
        for i in 0..args.num_blocks {
            blocks.push(IdolCrossOnlyBlock::load(
                &mut loader,
                s,
                &format!("blocks.{i}"),
            )?);
        }
        let out_proj = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "out_proj",
            [8, 1024],
            &kernels.bias_f32,
        )?;
        ensure!(
            loader.remaining.is_empty(),
            "unconsumed octree decoder keys: {:?}",
            loader.remaining
        );
        ensure!(
            loader.loaded_tensors == 60
                && loader.loaded_elements == 50_791_432
                && loader.runtime_bytes == 118_943_776,
            "unexpected octree decoder weight counts: tensors={} elems={} bytes={}",
            loader.loaded_tensors,
            loader.loaded_elements,
            loader.runtime_bytes
        );

        let l_freqs_host: Vec<f32> = (0..128)
            .map(|i| (-((1024.0f64.ln() as f32) * (i as f32) / 128.0f32)).exp())
            .collect();
        let l_freqs = s.clone_htod(&l_freqs_host)?;
        let pcd_freqs_host: Vec<f32> = (0..170)
            .map(|i| {
                let log_val = (i as f32) * 10.0f32 / 169.0f32;
                2.0f32.powf(log_val)
            })
            .collect();
        let pcd_freqs = s.clone_htod(&pcd_freqs_host)?;

        let ws_bytes = IdolOctreeWorkspace::byte_size_for_blocks(args.num_blocks);
        let (free, _) = device.ctx.mem_get_info()?;
        ensure!(
            free >= ws_bytes,
            "octree decoder workspace ({ws_bytes} B) exceeds free device memory ({free} B)"
        );
        let n_max = 8192usize;
        let c = 1024usize;
        let h = 16usize;
        let d = 64usize;
        let m = 4096usize;
        let ws = IdolOctreeWorkspace {
            cond_in_f32: s.alloc_zeros(n_max * 16)?,
            context_f16: s.alloc_zeros(n_max * 16)?,
            coords_f32: s.alloc_zeros(n_max * 3)?,
            h_f32: s.alloc_zeros(n_max * c)?,
            pe_f32: s.alloc_zeros(n_max * c)?,
            l_in_f32: s.alloc_zeros(1)?,
            l_sin_f32: s.alloc_zeros(256)?,
            l_mlp0_f32: s.alloc_zeros(c)?,
            l_emb_f32: s.alloc_zeros(c)?,
            level_mod_f32: s.alloc_zeros(6 * c)?,
            level_mod_f16: s.alloc_zeros(6 * c)?,
            out_f16: s.alloc_zeros(n_max * c)?,
            norm_f32: s.alloc_zeros(n_max * c)?,
            norm_f16: s.alloc_zeros(n_max * c)?,
            q_f16: s.alloc_zeros(n_max * c)?,
            kv_f16: s.alloc_zeros(n_max * 2 * c)?,
            k_hm_f16: (0..args.num_blocks)
                .map(|_| s.alloc_zeros(h * n_max * d))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            v_hm_f16: (0..args.num_blocks)
                .map(|_| s.alloc_zeros(h * n_max * d))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            cached_cond_host: Vec::new(),
            attn_out_f16: s.alloc_zeros(n_max * c)?,
            proj_out_f16: s.alloc_zeros(n_max * c)?,
            mlp_fc1_f16: s.alloc_zeros(n_max * m)?,
            mlp_fc2_f16: s.alloc_zeros(n_max * c)?,
            logits_f32: s.alloc_zeros(n_max * 8)?,
            prefill_f16: Flash::new_f16(
                s.clone(),
                n_max,
                h,
                h,
                d,
                Score::from_tokens((d as f32).sqrt().recip(), None)?,
            )?,
        };
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "I1_LOAD component=decoder tensors={} elems={} f16_tensors={} f16_bytes={} f32_tensors={} f32_bytes={} weight_bytes={} ws_bytes={}",
                loader.loaded_tensors,
                loader.loaded_elements,
                loader.f16_tensors,
                loader.f16_bytes,
                loader.f32_tensors,
                loader.f32_bytes,
                loader.runtime_bytes,
                ws_bytes
            );
        }
        Ok((
            Self {
                args,
                weight_bytes: loader.runtime_bytes,
                in_proj,
                pcd_freqs,
                input_layer,
                l_freqs,
                l_mlp0,
                l_mlp2,
                adaln_modulation,
                blocks,
                out_proj,
                kernels,
            },
            ws,
        ))
    }

    pub fn forward_level(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolOctreeWorkspace,
        coords_norm_f32: &[f32],
        cond_latent_f32: &[f32],
        (res_level, two_pi): (f32, bool),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let rows = u32::try_from(coords_norm_f32.len() / 3)?;
        ensure!(
            (1..=8192).contains(&rows) && coords_norm_f32.len() == (rows as usize) * 3,
            "invalid octree parent coordinate count {}",
            coords_norm_f32.len()
        );
        let c = 1024u32;
        let h = 16u32;
        let d = 64u32;
        let m_dim = 4096u32;
        let n_ctx = 8192u32;
        ensure!(
            cond_latent_f32.len() == (n_ctx as usize) * 16,
            "invalid octree conditioning latent length {} != {}",
            cond_latent_f32.len(),
            (n_ctx as usize) * 16
        );
        ensure!(
            res_level.is_finite(),
            "non-finite octree resolution level {res_level}"
        );
        let project = |weight: &BiasedWeight<half::f16>,
                       input: Tensor<half::f16, 2>,
                       output: &mut TensorMut<half::f16, 2>| {
            blas.linear_f16_biased_with_fill(
                &self.kernels.bias_fill,
                dense(&weight.weight, s, weight.shape)?,
                dense(&weight.bias, s, [weight.shape[0]])?,
                input,
                output,
            )
        };

        s.memcpy_htod(
            coords_norm_f32,
            &mut ws.coords_f32.slice_mut(0..coords_norm_f32.len()),
        )?;
        let cond_hit = ws.cached_cond_host.len() == cond_latent_f32.len()
            && ws
                .cached_cond_host
                .iter()
                .zip(cond_latent_f32)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if !cond_hit {
            ws.cached_cond_host.clear();
            s.memcpy_htod(cond_latent_f32, &mut ws.cond_in_f32)?;
            let ctx_elems = n_ctx * 16;
            unsafe {
                s.launch_builder(&self.kernels.downcast_f32_to_f16)
                    .arg(&ws.cond_in_f32)
                    .arg(&ws.context_f16)
                    .arg(&ctx_elems)
                    .launch(grid((ctx_elems as usize).div_ceil(256), 256))?;
            }
            let kv_total = u64::from(n_ctx) * u64::from(c);
            for (blk_idx, blk) in self.blocks.iter().enumerate() {
                project(
                    &blk.to_kv,
                    stage_view(&ws.context_f16, s, [n_ctx, 16])?,
                    &mut TensorMut(stage_view(&ws.kv_f16, s, [n_ctx, 2 * c])?),
                )?;
                unsafe {
                    s.launch_builder(&self.kernels.qkv_unpack_hm_f16)
                        .arg(&ws.kv_f16)
                        .arg(&0u64)
                        .arg(&ws.attn_out_f16)
                        .arg(&ws.v_hm_f16[blk_idx])
                        .arg(&1u32)
                        .arg(&n_ctx)
                        .arg(&h)
                        .arg(&d)
                        .arg(&2i32)
                        .launch(grid(kv_total.div_ceil(256).min(65535) as usize, 256))?;
                    s.launch_builder(&self.kernels.l2_norm_scale_f16)
                        .arg(&ws.attn_out_f16)
                        .arg(&blk.k_norm)
                        .arg(&ws.k_hm_f16[blk_idx])
                        .arg(&n_ctx)
                        .arg(&h)
                        .arg(&d)
                        .arg(&8.0f32)
                        .arg(&1e-12f32)
                        .arg(&n_ctx)
                        .launch(grid((n_ctx * h) as usize, 64))?;
                }
            }
            ws.cached_cond_host = cond_latent_f32.to_vec();
        }

        self.in_proj.run(
            s,
            blas,
            stage_view(&ws.coords_f32, s, [rows, 3])?,
            &mut TensorMut(stage_view(&ws.pe_f32, s, [rows, c])?),
        )?;
        let pe_total = u64::from(rows) * u64::from(c);
        unsafe {
            s.launch_builder(&self.kernels.pcd_pos_f32)
                .arg(&ws.coords_f32)
                .arg(&self.pcd_freqs)
                .arg(&ws.pe_f32)
                .arg(&rows)
                .arg(&c)
                .arg(&170u32)
                .arg(&2i32)
                .arg(&1i32)
                .launch(grid(pe_total.div_ceil(256).min(65535) as usize, 256))?;
        }
        self.input_layer.run(
            s,
            blas,
            stage_view(&ws.pe_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.h_f32, s, [rows, c])?),
        )?;
        let h_elems = rows * c;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.h_f32)
                .arg(&ws.out_f16)
                .arg(&h_elems)
                .launch(grid((h_elems as usize).div_ceil(256).min(65535), 256))?;
        }

        s.memcpy_htod(&[res_level], &mut ws.l_in_f32)?;
        let two_pi_i32 = i32::from(two_pi);
        unsafe {
            s.launch_builder(&self.kernels.sinusoidal_f32)
                .arg(&ws.l_in_f32)
                .arg(&self.l_freqs)
                .arg(&ws.l_sin_f32)
                .arg(&1u32)
                .arg(&128u32)
                .arg(&two_pi_i32)
                .launch(grid(1, 256))?;
        }
        self.l_mlp0.run(
            s,
            blas,
            stage_view(&ws.l_sin_f32, s, [1, 256])?,
            &mut TensorMut(stage_view(&ws.l_mlp0_f32, s, [1, c])?),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.silu_row_f32)
                .arg(&ws.l_mlp0_f32)
                .arg(&0u64)
                .arg(&ws.l_mlp0_f32)
                .arg(&c)
                .arg(&c)
                .launch(grid(4, 256))?;
        }
        self.l_mlp2.run(
            s,
            blas,
            stage_view(&ws.l_mlp0_f32, s, [1, c])?,
            &mut TensorMut(stage_view(&ws.l_emb_f32, s, [1, c])?),
        )?;
        unsafe {
            s.launch_builder(&self.kernels.silu_row_f32)
                .arg(&ws.l_emb_f32)
                .arg(&0u64)
                .arg(&ws.l_emb_f32)
                .arg(&c)
                .arg(&c)
                .launch(grid(4, 256))?;
        }
        self.adaln_modulation.run(
            s,
            blas,
            stage_view(&ws.l_emb_f32, s, [1, c])?,
            &mut TensorMut(stage_view(&ws.level_mod_f32, s, [1, 6144])?),
        )?;
        let mod_elems = 6144u32;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.level_mod_f32)
                .arg(&ws.level_mod_f16)
                .arg(&mod_elems)
                .launch(grid(24, 256))?;
        }

        let out_ptr = ws.out_f16.device_ptr(s).0;
        let norm_f16_ptr = ws.norm_f16.device_ptr(s).0;
        let mod_ptr = ws.level_mod_f16.device_ptr(s).0;
        for (blk_idx, blk) in self.blocks.iter().enumerate() {
            self.kernels
                .launch_ln_f16(s, out_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            let shift_msa_ptr = mod_ptr;
            let scale_msa_ptr = mod_ptr + 1024 * 2;
            let gate_msa_ptr = mod_ptr + 2 * 1024 * 2;
            let shift_mlp_ptr = mod_ptr + 3 * 1024 * 2;
            let scale_mlp_ptr = mod_ptr + 4 * 1024 * 2;
            let gate_mlp_ptr = mod_ptr + 5 * 1024 * 2;
            unsafe {
                s.launch_builder(&self.kernels.row_modulate_f16)
                    .arg(&norm_f16_ptr)
                    .arg(&shift_msa_ptr)
                    .arg(&scale_msa_ptr)
                    .arg(&0u64)
                    .arg(&norm_f16_ptr)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&1u32)
                    .launch(row_grid(rows, c))?;
            }
            project(
                &blk.to_q,
                stage_view(&ws.norm_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.q_f16, s, [rows, c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.l2_norm_scale_f16)
                    .arg(&ws.q_f16)
                    .arg(&blk.q_norm)
                    .arg(&ws.q_f16)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&8.0f32)
                    .arg(&1e-12f32)
                    .arg(&0u32)
                    .launch(grid((rows * h) as usize, 64))?;
            }
            let q_view = ws.q_f16.slice(0..(rows as usize) * (c as usize));
            let k_view = ws.k_hm_f16[blk_idx].slice(0..(n_ctx as usize) * (c as usize));
            let v_view = ws.v_hm_f16[blk_idx].slice(0..(n_ctx as usize) * (c as usize));
            let mut o_view = ws.attn_out_f16.slice_mut(0..(rows as usize) * (c as usize));
            ws.prefill_f16.run_f16(
                &q_view,
                c as usize,
                &k_view,
                &v_view,
                &mut o_view,
                (rows as usize, n_ctx as usize, n_ctx as usize),
            )?;
            project(
                &blk.to_out,
                stage_view(&ws.attn_out_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.proj_out_f16, s, [rows, c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.row_gated_add_f16)
                    .arg(&out_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&gate_msa_ptr)
                    .arg(&0u64)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&1u32)
                    .launch(row_grid(rows, c))?;
            }
            self.kernels
                .launch_ln_f16(s, out_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            unsafe {
                s.launch_builder(&self.kernels.row_modulate_f16)
                    .arg(&norm_f16_ptr)
                    .arg(&shift_mlp_ptr)
                    .arg(&scale_mlp_ptr)
                    .arg(&0u64)
                    .arg(&norm_f16_ptr)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&1u32)
                    .launch(row_grid(rows, c))?;
            }
            project(
                &blk.mlp0,
                stage_view(&ws.norm_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?),
            )?;
            let mlp_elems = u64::from(rows) * u64::from(m_dim);
            unsafe {
                s.launch_builder(&self.kernels.gelu_f16)
                    .arg(&ws.mlp_fc1_f16)
                    .arg(&ws.mlp_fc1_f16)
                    .arg(&u32::try_from(mlp_elems)?)
                    .arg(&1u32)
                    .arg(&1u32)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1i32)
                    .launch(grid(mlp_elems.div_ceil(256).min(65535) as usize, 256))?;
            }
            project(
                &blk.mlp2,
                stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?,
                &mut TensorMut(stage_view(&ws.mlp_fc2_f16, s, [rows, c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.row_gated_add_f16)
                    .arg(&out_ptr)
                    .arg(&ws.mlp_fc2_f16)
                    .arg(&gate_mlp_ptr)
                    .arg(&0u64)
                    .arg(&rows)
                    .arg(&c)
                    .arg(&6144u64)
                    .arg(&1u32)
                    .launch(row_grid(rows, c))?;
            }
        }

        let norm_f32_ptr = ws.norm_f32.device_ptr(s).0;
        self.kernels
            .launch_ln_f16_to_f32(s, out_ptr, None, norm_f32_ptr, rows, 1e-5f32)?;
        self.out_proj.run(
            s,
            blas,
            stage_view(&ws.norm_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.logits_f32, s, [rows, 8])?),
        )?;
        let logits = s.clone_dtoh(&ws.logits_f32.slice(0..(rows as usize) * 8))?;
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite octree logits"
        );
        let mut probs = vec![0.0f32; logits.len()];
        for (l_row, p_row) in logits
            .as_chunks::<8>()
            .0
            .iter()
            .zip(probs.as_chunks_mut::<8>().0)
        {
            let max_l = l_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for (p, &lv) in p_row.iter_mut().zip(l_row) {
                *p = (lv - max_l).exp();
                sum += *p;
            }
            for p in p_row.iter_mut() {
                *p /= sum;
            }
        }
        Ok((logits, probs))
    }

    pub fn systematic_sample_level(
        probs_flat: &[f32],
        counts: &[i64],
        u0_by_n: &std::collections::BTreeMap<i64, Vec<f32>>,
    ) -> Result<Vec<i64>> {
        let rows = counts.len();
        ensure!(probs_flat.len() == rows * 8, "probs/counts length mismatch");
        ensure!(
            probs_flat.iter().all(|p| p.is_finite()),
            "non-finite octree sampling probability"
        );
        ensure!(
            counts.iter().all(|&c| c >= 0),
            "negative octree parent sample count"
        );
        let mut cdf = vec![[0.0f32; 8]; rows];
        for r in 0..rows {
            let row = &probs_flat[r * 8..(r + 1) * 8];
            let mut clamped = [0.0f32; 8];
            let mut sum = 0.0f32;
            for (c, &p) in clamped.iter_mut().zip(row) {
                *c = p.max(0.0f32);
                sum += *c;
            }
            if sum == 0.0f32 {
                clamped = [0.125f32; 8];
            } else {
                let denom = sum.max(1.0f32);
                for c in &mut clamped {
                    *c /= denom;
                }
            }
            let mut acc = 0.0f32;
            for k in 0..8 {
                acc += clamped[k];
                cdf[r][k] = acc.min(1.0f32 - 1e-12f32);
            }
        }
        let mut unique_n = Vec::new();
        for &c in counts {
            if !unique_n.contains(&c) {
                unique_n.push(c);
            }
        }
        let mut out = vec![0i64; rows * 8];
        for n in unique_n {
            if n == 0 {
                continue;
            }
            let group_rows: Vec<usize> = counts
                .iter()
                .enumerate()
                .filter_map(|(idx, &c)| (c == n).then_some(idx))
                .collect();
            let u0_vec = u0_by_n
                .get(&n)
                .with_context(|| format!("missing u0_raw for n={n}"))?;
            ensure!(
                u0_vec.len() == group_rows.len(),
                "u0_raw length {} != group_rows {}",
                u0_vec.len(),
                group_rows.len()
            );
            ensure!(
                u0_vec
                    .iter()
                    .all(|&u| u.is_finite() && (0.0f32..=1.0f32).contains(&u)),
                "non-finite or out-of-range octree uniform draw"
            );
            let nf = n as f32;
            for (&r_idx, &u0_raw) in group_rows.iter().zip(u0_vec) {
                let u0 = u0_raw / nf;
                let row_cdf = &cdf[r_idx];
                let mut row_bins = [0.0f32; 8];
                for j in 0..n {
                    let grid_val = (j as f32) / nf;
                    let u = (u0 + grid_val).min(1.0f32 - 1e-12f32);
                    let mut bin = 7usize;
                    for (k, &c_val) in row_cdf.iter().enumerate() {
                        if u <= c_val {
                            bin = k;
                            break;
                        }
                    }
                    row_bins[bin] += 1.0f32;
                }
                for k in 0..8 {
                    out[r_idx * 8 + k] = row_bins[k] as i64;
                }
            }
        }
        Ok(out)
    }

    pub fn sample_octree(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolOctreeWorkspace,
        cond_latent_f32: &[f32],
        (num_points, max_level, seed): (i64, u32, u64),
    ) -> Result<Vec<f32>> {
        let total_pts = usize::try_from(num_points).context("num_points is negative")?;
        ensure!(
            (1..32).contains(&max_level),
            "invalid octree max_level {max_level}"
        );
        let jitter_len = total_pts
            .checked_mul(3)
            .context("num_points x 3 overflows")?;
        ensure!(
            total_pts >= 1 && jitter_len <= ws.coords_f32.len(),
            "num_points {total_pts} needs {jitter_len} jitter values; the workspace holds {}",
            ws.coords_f32.len()
        );
        let child_offsets: [[i64; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        let mut prev_coords: Vec<[i64; 3]> = vec![[0, 0, 0]];
        let mut prev_counts: Vec<i64> = vec![num_points];
        let mut philox_offset = 0u64;

        for l in 1..=max_level {
            let res_p = (1u32 << (l - 1)) as f32;
            let mut coords_norm = Vec::with_capacity(prev_coords.len() * 3);
            for &[cx, cy, cz] in &prev_coords {
                coords_norm.push(((cx as f32) + 0.5f32) / res_p);
                coords_norm.push(((cy as f32) + 0.5f32) / res_p);
                coords_norm.push(((cz as f32) + 0.5f32) / res_p);
            }
            let res_f32 = (1u32 << l) as f32;
            let (_logits, probs) =
                self.forward_level(s, blas, ws, &coords_norm, cond_latent_f32, (res_f32, true))?;
            let mut unique_n = Vec::new();
            for &c in &prev_counts {
                if !unique_n.contains(&c) {
                    unique_n.push(c);
                }
            }
            let mut u0_by_n = std::collections::BTreeMap::new();
            for &n in &unique_n {
                if n == 0 {
                    continue;
                }
                let r_cnt = prev_counts.iter().filter(|&&c| c == n).count();
                ensure!(
                    r_cnt <= ws.logits_f32.len(),
                    "level {l}: {r_cnt} uniform draws exceed the {} workspace values",
                    ws.logits_f32.len()
                );
                let u_cnt = r_cnt as u32;
                unsafe {
                    s.launch_builder(&self.kernels.philox_uniform_f32)
                        .arg(&seed)
                        .arg(&philox_offset)
                        .arg(&ws.logits_f32)
                        .arg(&i64::from(u_cnt))
                        .launch(grid(r_cnt.div_ceil(1024).max(1), 256))?;
                }
                philox_offset += u64::from(u_cnt.div_ceil(4));
                u0_by_n.insert(n, s.clone_dtoh(&ws.logits_f32.slice(0..r_cnt))?);
            }
            let sampled = Self::systematic_sample_level(&probs, &prev_counts, &u0_by_n)?;
            let mut next_coords = Vec::new();
            let mut next_counts = Vec::new();
            for (p_idx, &p_coord) in prev_coords.iter().enumerate() {
                for (c_idx, &off) in child_offsets.iter().enumerate() {
                    let cnt = sampled[p_idx * 8 + c_idx];
                    if cnt > 0 {
                        next_coords.push([
                            p_coord[0] * 2 + off[0],
                            p_coord[1] * 2 + off[1],
                            p_coord[2] * 2 + off[2],
                        ]);
                        next_counts.push(cnt);
                    }
                }
            }
            prev_coords = next_coords;
            prev_counts = next_counts;
        }

        let jitter_cnt = u32::try_from(jitter_len)?;
        unsafe {
            s.launch_builder(&self.kernels.philox_uniform_f32)
                .arg(&seed)
                .arg(&philox_offset)
                .arg(&ws.coords_f32)
                .arg(&i64::from(jitter_cnt))
                .launch(grid((jitter_cnt as usize).div_ceil(1024).max(1), 256))?;
        }
        let jitter = s.clone_dtoh(&ws.coords_f32.slice(0..total_pts * 3))?;
        let scale = (1u32 << max_level) as f32;
        let mut anchors = Vec::with_capacity(total_pts * 3);
        let mut pt_idx = 0usize;
        for (&coord, &cnt) in prev_coords.iter().zip(&prev_counts) {
            for _ in 0..cnt {
                anchors.push(((coord[0] as f32) + jitter[pt_idx * 3]) / scale);
                anchors.push(((coord[1] as f32) + jitter[pt_idx * 3 + 1]) / scale);
                anchors.push(((coord[2] as f32) + jitter[pt_idx * 3 + 2]) / scale);
                pt_idx += 1;
            }
        }
        ensure!(pt_idx == total_pts, "anchor point count mismatch");
        Ok(anchors)
    }
}

struct IdolCrossBlock {
    self_qkv: BiasedWeight<half::f16>,
    self_q_norm: CudaSlice<f32>,
    self_k_norm: CudaSlice<f32>,
    self_out: BiasedWeight<half::f16>,
    norm2: AffineWeights<f32>,
    cross_q: BiasedWeight<half::f16>,
    cross_kv: BiasedWeight<half::f16>,
    cross_q_norm: CudaSlice<f32>,
    cross_k_norm: CudaSlice<f32>,
    cross_out: BiasedWeight<half::f16>,
    mlp0: BiasedWeight<half::f16>,
    mlp2: BiasedWeight<half::f16>,
}

impl IdolCrossBlock {
    fn load(loader: &mut SafetensorsLoader<'_>, s: &Arc<CudaStream>, prefix: &str) -> Result<Self> {
        Ok(Self {
            self_qkv: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.self_attn.to_qkv"),
                [3072, 1024],
            )?,
            self_q_norm: loader.take_f32(
                s,
                &format!("{prefix}.self_attn.q_rms_norm.gamma"),
                &[16, 64],
            )?,
            self_k_norm: loader.take_f32(
                s,
                &format!("{prefix}.self_attn.k_rms_norm.gamma"),
                &[16, 64],
            )?,
            self_out: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.self_attn.to_out"),
                [1024, 1024],
            )?,
            norm2: AffineWeights::<f32>::load_f32(loader, s, &format!("{prefix}.norm2"), 1024)?,
            cross_q: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.cross_attn.to_q"),
                [1024, 1024],
            )?,
            cross_kv: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.cross_attn.to_kv"),
                [2048, 16],
            )?,
            cross_q_norm: loader.take_f32(
                s,
                &format!("{prefix}.cross_attn.q_rms_norm.gamma"),
                &[16, 64],
            )?,
            cross_k_norm: loader.take_f32(
                s,
                &format!("{prefix}.cross_attn.k_rms_norm.gamma"),
                &[16, 64],
            )?,
            cross_out: BiasedWeight::<half::f16>::load_f16(
                loader,
                s,
                &format!("{prefix}.cross_attn.to_out"),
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

pub struct IdolGaussianWorkspace {
    cond_in_f32: CudaSlice<f32>,
    context_f16: CudaSlice<half::f16>,
    points_f32: CudaSlice<f32>,
    h_f32: CudaSlice<f32>,
    pe_f32: CudaSlice<f32>,
    out_f16: CudaSlice<half::f16>,
    norm_f32: CudaSlice<f32>,
    norm_f16: CudaSlice<half::f16>,
    qkv_self_f16: CudaSlice<half::f16>,
    q_f16: CudaSlice<half::f16>,
    kv_cross_f16: CudaSlice<half::f16>,
    k_hm_f16: CudaSlice<half::f16>,
    v_hm_f16: CudaSlice<half::f16>,
    attn_out_f16: CudaSlice<half::f16>,
    proj_out_f16: CudaSlice<half::f16>,
    mlp_fc1_f16: CudaSlice<half::f16>,
    mlp_fc2_f16: CudaSlice<half::f16>,
    gs_features_f32: CudaSlice<f32>,
    prefill_f16: Flash,
}

impl IdolGaussianWorkspace {
    pub fn byte_size() -> usize {
        let n = 8192usize;
        let c = 1024usize;
        let h = 16usize;
        let d = 64usize;
        let m = 4096usize;
        (n * 16 + n * 3 + 3 * n * c + n * 480 + h * n) * size_of::<f32>()
            + (n * 16
                + 2 * n * c
                + n * 3 * c
                + n * c
                + n * 2 * c
                + 2 * h * n * d
                + 2 * n * c
                + n * m
                + n * c)
                * size_of::<half::f16>()
    }
}

pub struct IdolGaussianSplat {
    pub xyz: Vec<f32>,
    pub features_dc: Vec<f32>,
    pub scaling: Vec<f32>,
    pub rotation: Vec<f32>,
    pub opacity: Vec<f32>,
    pub ply_mat: Vec<f32>,
}

impl IdolGaussianSplat {
    pub fn save_ply(&self, path: &std::path::Path) -> Result<()> {
        let n_verts = self.xyz.len() / 3;
        ensure!(
            self.ply_mat.len() == n_verts * 17,
            "unexpected ply_mat length {}",
            self.ply_mat.len()
        );
        let header = format!(
            "ply\nformat binary_little_endian 1.0\nelement vertex {n_verts}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\nproperty float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\nproperty float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\nproperty float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n"
        );
        let mut bytes = Vec::with_capacity(header.len() + self.ply_mat.len() * 4);
        bytes.extend_from_slice(header.as_bytes());
        for &val in &self.ply_mat {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        std::fs::write(path, bytes)?;
        Ok(())
    }
}

pub struct IdolGaussianDecoder {
    pub args: IdolGaussianDecoderArgs,
    pub weight_bytes: usize,
    in_proj: BiasedWeight<f32>,
    pcd_freqs: CudaSlice<f32>,
    input_layer: BiasedWeight<f32>,
    blocks: Vec<IdolCrossBlock>,
    out_proj: BiasedWeight<f32>,
    pub points_offset_perturbation: Vec<f32>,
    pub base_offset_scale: f32,
    kernels: Arc<IdolSharedKernels>,
}

impl IdolGaussianDecoder {
    fn load(
        device: &Device,
        kernels: Arc<IdolSharedKernels>,
        args: IdolGaussianDecoderArgs,
        header: SafetensorsHeader,
        safetensors_bytes: &[u8],
    ) -> Result<(Self, IdolGaussianWorkspace)> {
        let s = &device.stream;
        let mut loader = SafetensorsLoader::from_header(header, safetensors_bytes)?;
        let in_proj =
            BiasedWeight::<f32>::load_f32(&mut loader, s, "in_proj", [1024, 3], &kernels.bias_f32)?;
        let input_layer = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "input_layer",
            [1024, 1024],
            &kernels.bias_f32,
        )?;
        let mut blocks = Vec::with_capacity(args.num_blocks);
        for i in 0..args.num_blocks {
            blocks.push(IdolCrossBlock::load(
                &mut loader,
                s,
                &format!("blocks.{i}"),
            )?);
        }
        let out_proj = BiasedWeight::<f32>::load_f32(
            &mut loader,
            s,
            "out_proj",
            [480, 1024],
            &kernels.bias_f32,
        )?;
        let points_offset_perturbation =
            loader.take_f32_host("points_offset_perturbation", &[32, 3])?;
        let base_offset_scale = loader.take_f32_host("base_offset_scale", &[])?[0];
        ensure!(
            loader.remaining.is_empty(),
            "unconsumed gaussian decoder keys: {:?}",
            loader.remaining
        );
        ensure!(
            loader.loaded_tensors == 328
                && loader.loaded_elements == 237_262_401
                && loader.runtime_bytes == 477_812_996,
            "unexpected gaussian decoder weight counts: tensors={} elems={} bytes={}",
            loader.loaded_tensors,
            loader.loaded_elements,
            loader.runtime_bytes
        );

        let pcd_freqs_host: Vec<f32> = (0..170)
            .map(|i| {
                let log_val = (i as f32) * 10.0f32 / 169.0f32;
                2.0f32.powf(log_val)
            })
            .collect();
        let pcd_freqs = s.clone_htod(&pcd_freqs_host)?;

        let ws_bytes = IdolGaussianWorkspace::byte_size();
        let (free, _) = device.ctx.mem_get_info()?;
        ensure!(
            free >= ws_bytes,
            "gaussian decoder workspace ({ws_bytes} B) exceeds free device memory ({free} B)"
        );
        let n = 8192usize;
        let c = 1024usize;
        let h = 16usize;
        let d = 64usize;
        let m = 4096usize;
        let ws = IdolGaussianWorkspace {
            cond_in_f32: s.alloc_zeros(n * 16)?,
            context_f16: s.alloc_zeros(n * 16)?,
            points_f32: s.alloc_zeros(n * 3)?,
            h_f32: s.alloc_zeros(n * c)?,
            pe_f32: s.alloc_zeros(n * c)?,
            out_f16: s.alloc_zeros(n * c)?,
            norm_f32: s.alloc_zeros(n * c)?,
            norm_f16: s.alloc_zeros(n * c)?,
            qkv_self_f16: s.alloc_zeros(n * 3 * c)?,
            q_f16: s.alloc_zeros(n * c)?,
            kv_cross_f16: s.alloc_zeros(n * 2 * c)?,
            k_hm_f16: s.alloc_zeros(h * n * d)?,
            v_hm_f16: s.alloc_zeros(h * n * d)?,
            attn_out_f16: s.alloc_zeros(n * c)?,
            proj_out_f16: s.alloc_zeros(n * c)?,
            mlp_fc1_f16: s.alloc_zeros(n * m)?,
            mlp_fc2_f16: s.alloc_zeros(n * c)?,
            gs_features_f32: s.alloc_zeros(n * 480)?,
            prefill_f16: Flash::new_f16(
                s.clone(),
                n,
                h,
                h,
                d,
                Score::from_tokens((d as f32).sqrt().recip(), None)?,
            )?,
        };
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "I1_LOAD component=decoder_gs tensors={} elems={} f16_tensors={} f16_bytes={} f32_tensors={} f32_bytes={} weight_bytes={} ws_bytes={}",
                loader.loaded_tensors,
                loader.loaded_elements,
                loader.f16_tensors,
                loader.f16_bytes,
                loader.f32_tensors,
                loader.f32_bytes,
                loader.runtime_bytes,
                ws_bytes
            );
        }
        Ok((
            Self {
                args,
                weight_bytes: loader.runtime_bytes,
                in_proj,
                pcd_freqs,
                input_layer,
                blocks,
                out_proj,
                points_offset_perturbation,
                base_offset_scale,
                kernels,
            },
            ws,
        ))
    }

    pub fn forward(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        ws: &mut IdolGaussianWorkspace,
        points_f32: &[f32],
        cond_latent_f32: &[f32],
    ) -> Result<Vec<f32>> {
        let rows = 8192u32;
        let c = 1024u32;
        let h = 16u32;
        let d = 64u32;
        let m_dim = 4096u32;
        ensure!(
            points_f32.len() == (rows as usize) * 3
                && cond_latent_f32.len() == (rows as usize) * 16,
            "invalid GaussianFixedlenDecoder input lengths"
        );
        s.memcpy_htod(points_f32, &mut ws.points_f32)?;
        s.memcpy_htod(cond_latent_f32, &mut ws.cond_in_f32)?;
        let ctx_elems = rows * 16;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.cond_in_f32)
                .arg(&ws.context_f16)
                .arg(&ctx_elems)
                .launch(grid((ctx_elems as usize).div_ceil(256), 256))?;
        }
        self.in_proj.run(
            s,
            blas,
            stage_view(&ws.points_f32, s, [rows, 3])?,
            &mut TensorMut(stage_view(&ws.pe_f32, s, [rows, c])?),
        )?;
        let pe_total = u64::from(rows) * u64::from(c);
        unsafe {
            s.launch_builder(&self.kernels.pcd_pos_f32)
                .arg(&ws.points_f32)
                .arg(&self.pcd_freqs)
                .arg(&ws.pe_f32)
                .arg(&rows)
                .arg(&c)
                .arg(&170u32)
                .arg(&2i32)
                .arg(&1i32)
                .launch(grid(pe_total.div_ceil(256).min(65535) as usize, 256))?;
        }
        self.input_layer.run(
            s,
            blas,
            stage_view(&ws.pe_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.h_f32, s, [rows, c])?),
        )?;
        let h_elems = rows * c;
        let h_elems_i32 = i32::try_from(h_elems)?;
        unsafe {
            s.launch_builder(&self.kernels.downcast_f32_to_f16)
                .arg(&ws.h_f32)
                .arg(&ws.out_f16)
                .arg(&h_elems)
                .launch(grid((h_elems as usize).div_ceil(256).min(65535), 256))?;
        }

        let out_ptr = ws.out_f16.device_ptr(s).0;
        let norm_f16_ptr = ws.norm_f16.device_ptr(s).0;
        for blk in &self.blocks {
            self.kernels
                .launch_ln_f16(s, out_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            blk.self_qkv.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.norm_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.qkv_self_f16, s, [rows, 3 * c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.qkv_unpack_hm_f16)
                    .arg(&ws.qkv_self_f16)
                    .arg(&ws.q_f16)
                    .arg(&ws.attn_out_f16)
                    .arg(&ws.v_hm_f16)
                    .arg(&1u32)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&3i32)
                    .launch(grid(pe_total.div_ceil(256).min(65535) as usize, 256))?;
                s.launch_builder(&self.kernels.l2_norm_scale_f16)
                    .arg(&ws.q_f16)
                    .arg(&blk.self_q_norm)
                    .arg(&ws.q_f16)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&8.0f32)
                    .arg(&1e-12f32)
                    .arg(&0u32)
                    .launch(grid((rows * h) as usize, 64))?;
                s.launch_builder(&self.kernels.l2_norm_scale_f16)
                    .arg(&ws.attn_out_f16)
                    .arg(&blk.self_k_norm)
                    .arg(&ws.k_hm_f16)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&8.0f32)
                    .arg(&1e-12f32)
                    .arg(&rows)
                    .launch(grid((rows * h) as usize, 64))?;
            }
            {
                let q_view = ws.q_f16.slice(0..(rows as usize) * (c as usize));
                let k_view = ws.k_hm_f16.slice(0..(rows as usize) * (c as usize));
                let v_view = ws.v_hm_f16.slice(0..(rows as usize) * (c as usize));
                let mut o_view = ws.attn_out_f16.slice_mut(0..(rows as usize) * (c as usize));
                ws.prefill_f16.run_f16(
                    &q_view,
                    c as usize,
                    &k_view,
                    &v_view,
                    &mut o_view,
                    (rows as usize, rows as usize, rows as usize),
                )?;
            }
            blk.self_out.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.attn_out_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.proj_out_f16, s, [rows, c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&out_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&h_elems_i32)
                    .launch(grid((h_elems as usize).div_ceil(256).min(65535), 256))?;
            }

            self.kernels.launch_ln_f16(
                s,
                out_ptr,
                Some(&blk.norm2),
                norm_f16_ptr,
                rows,
                1e-6f32,
            )?;
            blk.cross_q.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.norm_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.q_f16, s, [rows, c])?),
            )?;
            blk.cross_kv.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.context_f16, s, [rows, 16])?,
                &mut TensorMut(stage_view(&ws.kv_cross_f16, s, [rows, 2 * c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.qkv_unpack_hm_f16)
                    .arg(&ws.kv_cross_f16)
                    .arg(&0u64)
                    .arg(&ws.attn_out_f16)
                    .arg(&ws.v_hm_f16)
                    .arg(&1u32)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&2i32)
                    .launch(grid(pe_total.div_ceil(256).min(65535) as usize, 256))?;
                s.launch_builder(&self.kernels.l2_norm_scale_f16)
                    .arg(&ws.q_f16)
                    .arg(&blk.cross_q_norm)
                    .arg(&ws.q_f16)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&8.0f32)
                    .arg(&1e-12f32)
                    .arg(&0u32)
                    .launch(grid((rows * h) as usize, 64))?;
                s.launch_builder(&self.kernels.l2_norm_scale_f16)
                    .arg(&ws.attn_out_f16)
                    .arg(&blk.cross_k_norm)
                    .arg(&ws.k_hm_f16)
                    .arg(&rows)
                    .arg(&h)
                    .arg(&d)
                    .arg(&8.0f32)
                    .arg(&1e-12f32)
                    .arg(&rows)
                    .launch(grid((rows * h) as usize, 64))?;
            }
            {
                let q_view = ws.q_f16.slice(0..(rows as usize) * (c as usize));
                let k_view = ws.k_hm_f16.slice(0..(rows as usize) * (c as usize));
                let v_view = ws.v_hm_f16.slice(0..(rows as usize) * (c as usize));
                let mut o_view = ws.attn_out_f16.slice_mut(0..(rows as usize) * (c as usize));
                ws.prefill_f16.run_f16(
                    &q_view,
                    c as usize,
                    &k_view,
                    &v_view,
                    &mut o_view,
                    (rows as usize, rows as usize, rows as usize),
                )?;
            }
            blk.cross_out.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.attn_out_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.proj_out_f16, s, [rows, c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&out_ptr)
                    .arg(&ws.proj_out_f16)
                    .arg(&h_elems_i32)
                    .launch(grid((h_elems as usize).div_ceil(256).min(65535), 256))?;
            }

            self.kernels
                .launch_ln_f16(s, out_ptr, None, norm_f16_ptr, rows, 1e-6f32)?;
            blk.mlp0.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.norm_f16, s, [rows, c])?,
                &mut TensorMut(stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?),
            )?;
            let mlp_elems = u64::from(rows) * u64::from(m_dim);
            unsafe {
                s.launch_builder(&self.kernels.gelu_f16)
                    .arg(&ws.mlp_fc1_f16)
                    .arg(&ws.mlp_fc1_f16)
                    .arg(&u32::try_from(mlp_elems)?)
                    .arg(&1u32)
                    .arg(&1u32)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1u64)
                    .arg(&1i32)
                    .launch(grid(mlp_elems.div_ceil(256).min(65535) as usize, 256))?;
            }
            blk.mlp2.run_f16(
                s,
                blas,
                &self.kernels.bias_f16,
                stage_view(&ws.mlp_fc1_f16, s, [rows, m_dim])?,
                &mut TensorMut(stage_view(&ws.mlp_fc2_f16, s, [rows, c])?),
            )?;
            unsafe {
                s.launch_builder(&self.kernels.residual_f16)
                    .arg(&out_ptr)
                    .arg(&ws.mlp_fc2_f16)
                    .arg(&h_elems_i32)
                    .launch(grid((h_elems as usize).div_ceil(256).min(65535), 256))?;
            }
        }

        let norm_f32_ptr = ws.norm_f32.device_ptr(s).0;
        self.kernels
            .launch_ln_f16_to_f32(s, out_ptr, None, norm_f32_ptr, rows, 1e-5f32)?;
        self.out_proj.run(
            s,
            blas,
            stage_view(&ws.norm_f32, s, [rows, c])?,
            &mut TensorMut(stage_view(&ws.gs_features_f32, s, [rows, 480])?),
        )?;
        Ok(s.clone_dtoh(&ws.gs_features_f32)?)
    }

    pub fn to_representation(
        &self,
        points_f32: &[f32],
        features_f32: &[f32],
        base_offset_scale_override: Option<f32>,
    ) -> Result<IdolGaussianSplat> {
        let n_anchors = 8192usize;
        let per_anchor = 32usize;
        let n_gauss = n_anchors * per_anchor;
        ensure!(
            points_f32.len() == n_anchors * 3 && features_f32.len() == n_anchors * 480,
            "invalid to_representation shapes"
        );
        ensure!(
            points_f32.iter().all(|v| v.is_finite()) && features_f32.iter().all(|v| v.is_finite()),
            "non-finite Gaussian representation input"
        );
        let rep = &self.args.representation_config;
        let base_off = base_offset_scale_override.unwrap_or(self.base_offset_scale);
        ensure!(
            base_off.is_finite(),
            "non-finite Gaussian base_offset_scale {base_off}"
        );
        let softplus = |x: f32| -> f32 { if x > 20.0f32 { x } else { x.exp().ln_1p() } };
        let scaling_offset = rep.scaling_bias + (-(-rep.scaling_bias).exp_m1()).ln();
        let opacity_offset = (rep.opacity_bias / (1.0f32 - rep.opacity_bias)).ln();
        ensure!(
            scaling_offset.is_finite() && opacity_offset.is_finite(),
            "non-finite Gaussian representation bias offsets"
        );
        let min_k2 = rep.filter_kernel_size * rep.filter_kernel_size;
        let s_quat = 0.5f64.sqrt();

        let mut xyz = Vec::with_capacity(n_gauss * 3);
        let mut features_dc = Vec::with_capacity(n_gauss * 3);
        let mut scaling = Vec::with_capacity(n_gauss * 3);
        let mut rotation = Vec::with_capacity(n_gauss * 4);
        let mut opacity = Vec::with_capacity(n_gauss);
        let mut ply_mat = Vec::with_capacity(n_gauss * 17);

        for a in 0..n_anchors {
            let f_row = &features_f32[a * 480..(a + 1) * 480];
            let px = points_f32[a * 3];
            let py = points_f32[a * 3 + 1];
            let pz = points_f32[a * 3 + 2];
            for g in 0..per_anchor {
                let off_scale = softplus(f_row[448 + g] + base_off);
                let mut gx = [0.0f32; 3];
                for (d, p_coord) in [px, py, pz].into_iter().enumerate() {
                    let raw_o =
                        f_row[g * 3 + d] * rep.lr.xyz + self.points_offset_perturbation[g * 3 + d];
                    let off = raw_o.tanh() * 0.5f32 * rep.perturbe_size * off_scale;
                    gx[d] = (off + p_coord) - 0.5f32;
                }
                xyz.extend_from_slice(&gx);

                let fdc0 = f_row[96 + g * 3] * rep.lr.features_dc;
                let fdc1 = f_row[96 + g * 3 + 1] * rep.lr.features_dc;
                let fdc2 = f_row[96 + g * 3 + 2] * rep.lr.features_dc;
                features_dc.extend_from_slice(&[fdc0, fdc1, fdc2]);

                let mut gs = [0.0f32; 3];
                for d in 0..3 {
                    let raw_s = f_row[192 + g * 3 + d] * rep.lr.scaling;
                    let sp = softplus(raw_s + scaling_offset);
                    gs[d] = (sp * sp + min_k2).sqrt();
                }
                scaling.extend_from_slice(&gs);

                let mut gr = [
                    f_row[288 + g * 4] * rep.lr.rotation + 1.0f32,
                    f_row[288 + g * 4 + 1] * rep.lr.rotation,
                    f_row[288 + g * 4 + 2] * rep.lr.rotation,
                    f_row[288 + g * 4 + 3] * rep.lr.rotation,
                ];
                let r_norm = (gr[0] * gr[0] + gr[1] * gr[1] + gr[2] * gr[2] + gr[3] * gr[3])
                    .sqrt()
                    .max(1e-12f32);
                for r_val in &mut gr {
                    *r_val /= r_norm;
                }
                rotation.extend_from_slice(&gr);

                let raw_op = f_row[416 + g] * rep.lr.opacity;
                let op = 1.0f32 / (1.0f32 + (-(raw_op + opacity_offset)).exp());
                opacity.push(op);

                let op_clamped = op.clamp(1e-6f32, 1.0f32 - 1e-6f32);
                let ply_op = (op_clamped / (1.0f32 - op_clamped)).ln();
                let ply_s0 = gs[0].max(1e-6f32).ln();
                let ply_s1 = gs[1].max(1e-6f32).ln();
                let ply_s2 = gs[2].max(1e-6f32).ln();
                let bw = gr[0] as f64;
                let bx = gr[1] as f64;
                let by = gr[2] as f64;
                let bz = gr[3] as f64;
                let rot0 = (s_quat * bw - s_quat * bx) as f32;
                let rot1 = (s_quat * bx + s_quat * bw) as f32;
                let rot2 = (s_quat * by - s_quat * bz) as f32;
                let rot3 = (s_quat * bz + s_quat * by) as f32;
                ply_mat.extend_from_slice(&[
                    gx[0], -gx[2], gx[1], 0.0f32, 0.0f32, 0.0f32, fdc0, fdc1, fdc2, ply_op, ply_s0,
                    ply_s1, ply_s2, rot0, rot1, rot2, rot3,
                ]);
            }
        }

        Ok(IdolGaussianSplat {
            xyz,
            features_dc,
            scaling,
            rotation,
            opacity,
            ply_mat,
        })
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
    pub(super) closure: std::rc::Rc<crate::backend::cuda::closure::Closure>,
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
            use crate::backend::cuda::{
                closure::{Closure, runtime_dir},
                ops::Ops,
            };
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
