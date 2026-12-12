use super::{IdolDenoiserArgs, IdolRepoLayer, IdolSharedKernels, IdolUnifiedBlock, row_grid};
use crate::backend::cuda::engine::models::vision::BiasedWeight;
use crate::backend::cuda::engine::models::vision::Blas;
use crate::backend::cuda::engine::models::vision::CudaSlice;
use crate::backend::cuda::engine::models::vision::CudaStream;
use crate::backend::cuda::engine::models::vision::Device;
use crate::backend::cuda::engine::models::vision::DevicePtr;
use crate::backend::cuda::engine::models::vision::Flash;
use crate::backend::cuda::engine::models::vision::PushKernelArg;
use crate::backend::cuda::engine::models::vision::SafetensorsLoader;
use crate::backend::cuda::engine::models::vision::Score;
use crate::backend::cuda::engine::models::vision::TensorMut;
use crate::backend::cuda::engine::models::vision::grid;
use crate::backend::cuda::engine::models::vision::stage_view;
use crate::format::checkpoint::SafetensorsHeader;
use anyhow::{Context, Result, ensure};
use std::{mem::size_of, sync::Arc};

pub struct IdolDenoiserWorkspace {
    pub cfg_batch: usize,
    pub(in crate::backend::cuda::engine::models::vision) latent_in_f32: CudaSlice<f32>,
    pub(in crate::backend::cuda::engine::models::vision) camera_in_f32: CudaSlice<f32>,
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
    pub(super) fn load(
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

    pub(in crate::backend::cuda::engine::models::vision) fn sample_flow(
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
