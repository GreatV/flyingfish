use super::super::{IdolGaussianDecoderArgs, IdolSharedKernels};
use crate::backend::gpu::models::vision::{
    AffineWeights, BiasedWeight, Blas, CudaSlice, CudaStream, Device, DevicePtr, Flash,
    PushKernelArg, SafetensorsLoader, Score, TensorMut, grid, stage_view,
};
use crate::format::checkpoint::SafetensorsHeader;
use anyhow::{Result, ensure};
use std::{mem::size_of, sync::Arc};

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
    pub(in crate::backend::gpu::models::vision::idol) fn load(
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
