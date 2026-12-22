mod forward;
mod load;

use super::{IdolDenoiserArgs, IdolRepoLayer, IdolSharedKernels, IdolUnifiedBlock, row_grid};
use crate::backend::gpu::models::vision::BiasedWeight;
use crate::backend::gpu::models::vision::Blas;
use crate::backend::gpu::models::vision::CudaSlice;
use crate::backend::gpu::models::vision::CudaStream;
use crate::backend::gpu::models::vision::Device;
use crate::backend::gpu::models::vision::DevicePtr;
use crate::backend::gpu::models::vision::Flash;
use crate::backend::gpu::models::vision::PushKernelArg;
use crate::backend::gpu::models::vision::SafetensorsLoader;
use crate::backend::gpu::models::vision::Score;
use crate::backend::gpu::models::vision::TensorMut;
use crate::backend::gpu::models::vision::grid;
use crate::backend::gpu::models::vision::stage_view;
use crate::format::checkpoint::SafetensorsHeader;
use anyhow::{Context, Result, ensure};
use std::{mem::size_of, sync::Arc};

pub struct IdolDenoiserWorkspace {
    pub cfg_batch: usize,
    pub(in crate::backend::gpu::models::vision) latent_in_f32: CudaSlice<f32>,
    pub(in crate::backend::gpu::models::vision) camera_in_f32: CudaSlice<f32>,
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
    pub(super) kernels: Arc<IdolSharedKernels>,
}

impl IdolDenoiser {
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

    pub(in crate::backend::gpu::models::vision) fn sample_flow(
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
