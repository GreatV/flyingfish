use super::*;

impl IdolDenoiser {
    pub(in crate::backend::gpu::models::vision::idol) fn load(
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
}
