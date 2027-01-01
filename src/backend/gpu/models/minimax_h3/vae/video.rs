use super::hoist::video_weight_load;
use super::*;

impl VideoDecoder {
    pub(crate) fn new(
        d: &Device,
        spec: &VaeSpec,
        dir: &Path,
        manifest: &TensorManifest,
        placement: (usize, super::super::Placement),
        mut hoist: Option<&mut VaeHoist>,
        budget: &mut super::super::H3Budget,
    ) -> Result<Self> {
        Self::from_weights(
            d,
            spec,
            video_weight_load(d, spec, dir, manifest, placement, &mut hoist, budget)?,
        )
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(in crate::backend::gpu::models::minimax_h3) fn with_plan(
        device: &Device,
        (spec, dir, manifest): (&VaeSpec, &Path, &TensorManifest),
        plan: crate::generate::prefill::DensePlacement,
        budget: &super::super::H3Budget,
        runtime: &Path,
    ) -> Result<Self> {
        let weights = DecoderWeightLoad::with_plan(
            "video-vae",
            device,
            spec,
            dir,
            manifest,
            (plan, budget, Some(runtime)),
            &mut None,
        )?;
        Self::from_weights(device, spec, weights)
    }

    pub(super) fn from_weights(
        d: &Device,
        spec: &VaeSpec,
        mut load: DecoderWeightLoad<'_>,
    ) -> Result<Self> {
        let vision = cubin::module(&d.ctx, "vision_ops")?;
        let common = cubin::module(&d.ctx, "q38_common")?;
        let act = cubin::module(&d.ctx, "act")?;
        let vision_mod = Arc::clone(&vision);
        let common_mod = Arc::clone(&common);
        let act_mod = Arc::clone(&act);
        let s = &d.stream;
        let manifest = load.manifest;
        ensure!(
            spec.dim <= 2048,
            "VAE decoder dim {} exceeds residual RMSNorm limit",
            spec.dim
        );
        let (dim, latent, ffn) = (spec.dim, spec.latent_channels, spec.ffn);
        let post_quant = load.linear(s, "post_quant_conv", latent, latent)?;
        let proj_in = load.linear(s, "decoder.proj_in", dim, latent)?;
        let registers = load.tensor(s, "decoder.register_tokens", spec.registers * dim)?;
        let norm_out = (
            load.tensor(s, "decoder.norm_out.weight", dim)?,
            load.tensor(s, "decoder.norm_out.bias", dim)?,
        );
        let proj_out = load.linear(s, "decoder.proj_out", spec.patch_width(), dim)?;
        let mut blocks = Vec::with_capacity(spec.layers);
        for layer in 0..spec.layers {
            let b = format!("decoder.transformer_blocks.{layer}");
            blocks.push(DecoderBlock {
                q: load.linear(s, &format!("{b}.attn.to_q"), dim, dim)?,
                k: load.linear(s, &format!("{b}.attn.to_k"), dim, dim)?,
                v: load.linear(s, &format!("{b}.attn.to_v"), dim, dim)?,
                out: load.linear(s, &format!("{b}.attn.to_out.0"), dim, dim)?,
                ff_in: load.linear(s, &format!("{b}.ff.net.0.proj"), 2 * ffn, dim)?,
                ff_out: load.linear(s, &format!("{b}.ff.net.2"), dim, ffn)?,
                norm1: load.tensor(s, &format!("{b}.norm1.weight"), dim)?,
                norm2: load.tensor(s, &format!("{b}.norm2.weight"), dim)?,
                scale1: load.tensor(s, &format!("{b}.scale1"), dim)?,
                scale2: load.tensor(s, &format!("{b}.scale2"), dim)?,
            });
        }
        ensure!(
            load.consumed.len()
                == manifest
                    .entries
                    .keys()
                    .filter(|n| { n.starts_with("decoder.") || n.starts_with("post_quant_conv.") })
                    .count(),
            "VAE decoder tensor inventory mismatch"
        );
        ensure!(
            spec.head_dim <= 64
                && spec.head_dim.is_multiple_of(2)
                && spec.rope_dims.is_multiple_of(2),
            "rms_rotary_pack_qkv_lanes_bf16 takes an even head_dim of at most 64 and even rotary dims, not {} and {}",
            spec.head_dim,
            spec.rope_dims
        );
        Ok(Self {
            spec: spec.clone(),
            post_quant,
            proj_in,
            registers,
            norm_out,
            proj_out,
            blocks,
            tier: load.dense.map(std::cell::RefCell::new),
            _weights: load.storage,
            kernels: VaeKernels {
                video_stitch: vision.load_function("video_tile_stitch_bf16")?,
                latent_rows: vision.load_function("latent_rows_bf16")?,
                rgb: vision.load_function("planar_bf16_to_rgb_u8")?,
                stitch: vision.load_function("tile_stitch_bf16")?,
                append: vision.load_function("append_register_rows_bf16_to_f32")?,
                rms: vision.load_function("vision_rms_scale_f32")?,
                head_pack: vision.load_function("rms_rotary_pack_qkv_lanes_bf16")?,
                norm_out: common.load_function("layer_norm_f32_to_bf16")?,
                residual: vision.load_function("scaled_residual_f32")?,
                residual_rms: vision.load_function("scaled_residual_rms_f32")?,
                patches: vision.load_function("unpatchify_bf16")?,
                swiglu: act.load_function("silu_mul")?,
                #[cfg(feature = "rocm")]
                swiglu_padded: act.load_function("silu_mul_pad128")?,
                vision: vision_mod,
                common: common_mod,
                act: act_mod,
                fp16_store: d.info.arch.fp16_stored_half(),
            },
            #[cfg(test)]
            prefix_only: false,
        })
    }

    pub(crate) fn rgb(
        &self,
        d: &Device,
        decoded: &CudaSlice<bf16>,
        shape: (usize, usize, usize),
        budget: &super::super::H3Budget,
    ) -> Result<CudaSlice<u8>> {
        let count = shape
            .0
            .checked_mul(shape.2)
            .and_then(|n| n.checked_mul(3))
            .context("RGB output overflow")?;
        budget.require_device("video_rgb_output", count)?;
        let output = unsafe { d.stream.alloc::<u8>(count)? };
        self.rgb_into(d, decoded, &output, shape)?;
        Ok(output)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn rgb_into(
        &self,
        d: &Device,
        decoded: &CudaSlice<bf16>,
        output: &impl DevicePtr<u8>,
        shape: (usize, usize, usize),
    ) -> Result<()> {
        planar_f32_to_rgb_u8(
            d,
            &self.kernels.rgb,
            decoded,
            output,
            shape,
            (
                VAE_PIXEL_MEAN.map(|v| v as f32),
                VAE_PIXEL_STD.map(|v| v as f32),
            ),
        )
    }

    pub(crate) fn work(
        &self,
        d: &Device,
        blas: &Blas,
        tiles: &VaeTiles,
        shape: (usize, usize, usize),
        budget: &mut super::super::H3Budget,
    ) -> Result<TileWork> {
        let spec = &self.spec;
        let tile = (
            spec.chunk_latents() + spec.overlap_latents(),
            tiles.height / spec.spatial_ratio,
            tiles.width / spec.spatial_ratio,
        );
        let plan = DecodePlan::new(spec, shape.0)?;
        let total_frames = plan.chunks
            * (spec.chunk_latents() * spec.temporal_ratio - spec.frame_pre_padding())
            + tile.0 * spec.temporal_ratio
            - spec.chunk_latents() * spec.temporal_ratio
            - spec.frame_pre_padding();
        let canvas = (shape.1 * spec.spatial_ratio, shape.2 * spec.spatial_ratio);
        let mandatory = decode_bytes(spec, tiles)?
            + 2 * spec.out_channels * total_frames * canvas.0 * canvas.1
            + 2 * spec.latent_channels * shape.0 * shape.1 * shape.2;
        let work_budget = budget.device_available_after("video_vae_work", mandatory)?;
        let cap = Self::work_batch_cap(d, spec, tile, tiles.count())?;
        let (batch, base_bytes) = Self::work_batch(spec, tile, tiles.count(), cap, work_budget)?;
        let (pad, pad_reason) = TilePad::derive(
            spec,
            tile,
            (batch, tiles.count(), 1, 0),
            work_budget,
            (
                blas.pad_biased_input(spec.dim),
                blas.pad_biased_input(spec.ffn),
            ),
        )?;
        let bytes = TileWork::charged_bytes(spec, tile, batch, tiles.count(), 1, 0, pad)?;
        budget.charge_device("video_vae_work", bytes)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"video_vae_bf16_plan":{
                    "linear_batch":batch,"attention_batch":batch,"work_bytes":bytes,"future_bytes":mandatory,"budget":work_budget,
                    "pad_ffn_down":pad.ffn_down,"pad_norm_2d":pad.norm_2d,"pad_reason":pad_reason,
                    "pad_delta_bytes":bytes.saturating_sub(base_bytes)}})
            );
        }
        TileWork::with_output(&d.stream, spec, tile, (batch, tiles.count()), (3, 0), pad)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn work_batch(
        spec: &VaeSpec,
        tile: (usize, usize, usize),
        slots: usize,
        cap: usize,
        budget: usize,
    ) -> Result<(usize, usize)> {
        ensure!(cap > 0, "video BF16 decoder launch limits exclude one tile");
        for batch in (1..=cap).rev() {
            let bytes = TileWork::batch_bytes(spec, tile, batch, slots)?;
            if bytes <= budget {
                return Ok((batch, bytes));
            }
        }
        anyhow::bail!(
            "video BF16 decoder needs {} bytes for one tile; budget {budget}",
            TileWork::batch_bytes(spec, tile, 1, slots)?
        )
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn work_batch_cap(
        d: &Device,
        spec: &VaeSpec,
        tile: (usize, usize, usize),
        slots: usize,
    ) -> Result<usize> {
        let tokens = tile.0 * tile.1 * tile.2 + spec.registers + 1;
        let [grid_x, _, grid_z] = crate::backend::gpu::max_grid_dim(&d.ctx)?;
        let (grid_x, grid_z) = (grid_x as usize, grid_z as usize);
        Ok(slots
            .min(grid_z)
            .min(grid_x / (2 * tokens * spec.heads))
            .min(i32::MAX as usize / (tokens * spec.ffn)))
    }

    pub(crate) fn bind(&self, blas: &mut Blas, work: &TileWork) -> Result<()> {
        self.bind_groups(blas, work, work.batch)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn bind_groups(
        &self,
        blas: &mut Blas,
        work: &TileWork,
        cap: usize,
    ) -> Result<()> {
        debug_assert!(work.batch <= cap);
        for &(active, _) in &work.attention {
            let mut bind = |linear: &Linear<bf16>, stride| {
                if let Some(result) = super::super::platform::bind_vae_group(
                    blas,
                    (work.batch, cap),
                    (active, stride),
                    linear.weight.shape,
                    linear.bias,
                ) {
                    return result;
                }
                linear.bind(blas, active * stride)
            };
            bind(&self.post_quant, work.patches)?;
            bind(&self.proj_in, work.patches)?;
            bind(&self.proj_out, work.tokens)?;
            for b in &self.blocks {
                for linear in [&b.q, &b.k, &b.v, &b.out, &b.ff_in, &b.ff_out] {
                    bind(linear, work.tokens)?;
                }
            }
        }
        Ok(())
    }

    fn block(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut TileWork,
        (layer, active): (usize, usize),
        swiglu: &CudaFunction,
        #[cfg(test)] observe: &mut impl FnMut(&str, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let b = &self.blocks[layer];
        let spec = &self.spec;
        let rows = active * w.tokens;
        let dim = spec.dim;
        let n = rows * dim;
        let mat = |buffer| rows_view(buffer, s, 0, rows, dim, dim);
        let stage_norm = |w: &TileWork| -> Result<Tensor<bf16, 2>> {
            if w.pad.norm_2d {
                #[cfg(feature = "rocm")]
                {
                    let stride = dim + 128;
                    unsafe {
                        s.copy_2d(
                            pointer(&w.gated, s),
                            pointer(&w.norm, s),
                            (stride * 2, dim * 2),
                            (dim * 2, rows),
                        )?;
                    }
                    return rows_view(&w.gated, s, 0, rows, dim, stride);
                }
                #[cfg(not(feature = "rocm"))]
                anyhow::bail!("padded video norm requires ROCm");
            }
            rows_view(&w.norm, s, 0, rows, dim, dim)
        };
        let fp16 = self.kernels.fp16_store;
        let vision = Arc::clone(&self.kernels.vision);
        let act = Arc::clone(&self.kernels.act);
        let norm = |weight: Tensor<f32, 1>| -> Result<()> {
            fp16_store(fp16, s, &vision, "rms", || {
                unsafe {
                    s.launch_builder(&self.kernels.rms)
                        .arg(&pointer(&w.x, s))
                        .arg(&weight.ptr)
                        .arg(&1u32)
                        .arg(&0u64)
                        .arg(&pointer(&w.norm, s))
                        .arg(&(dim as u32))
                        .arg(&spec.norm_eps)
                        .launch(ops::grid(rows, 256))?;
                }
                Ok(())
            })
        };
        let residual = |scale: Tensor<f32, 1>| -> Result<()> {
            unsafe {
                s.launch_builder(&self.kernels.residual)
                    .arg(&pointer(&w.x, s))
                    .arg(&pointer(&w.o, s))
                    .arg(&scale.ptr)
                    .arg(&(n as u64))
                    .arg(&(dim as u32))
                    .launch(flat(n))?;
            }
            Ok(())
        };
        let residual_norm = |res_scale: Tensor<f32, 1>, norm_scale: Tensor<f32, 1>| -> Result<()> {
            fp16_store(fp16, s, &vision, "residual_rms", || {
                unsafe {
                    s.launch_builder(&self.kernels.residual_rms)
                        .arg(&pointer(&w.x, s))
                        .arg(&pointer(&w.o, s))
                        .arg(&res_scale.ptr)
                        .arg(&norm_scale.ptr)
                        .arg(&0u64)
                        .arg(&pointer(&w.norm, s))
                        .arg(&(dim as u32))
                        .arg(&spec.norm_eps)
                        .launch(ops::grid(rows, 256))?;
                }
                Ok(())
            })
        };
        if layer == 0 {
            norm(b.norm1)?;
        }
        let norm_in = stage_norm(w)?;
        for (j, linear) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
            linear.apply(blas, norm_in, rows_view(&w.ff, s, j * n, rows, dim, dim)?)?;
        }
        #[cfg(test)]
        if layer == 0 {
            observe("q0", (DecoderRows::Bf16(&w.ff), 0, w.tokens, dim))?;
            observe("k0", (DecoderRows::Bf16(&w.ff), n, w.tokens, dim))?;
        }
        fp16_store(fp16, s, &vision, "head_pack", || {
            unsafe {
                s.launch_builder(&self.kernels.head_pack)
                    .arg(&pointer(&w.ff, s))
                    .arg(&pointer(&w.rope, s))
                    .arg(&pointer(&w.q, s))
                    .arg(&pointer(&w.k, s))
                    .arg(&pointer(&w.v, s))
                    .arg(&(rows as u32))
                    .arg(&(w.tokens as u32))
                    .arg(&(spec.heads as u32))
                    .arg(&(spec.head_dim as u32))
                    .arg(&(spec.rope_dims as u32))
                    .arg(&spec.norm_eps)
                    .launch(ops::grid((rows * spec.heads).div_ceil(32), 256))?;
            }
            Ok(())
        })?;
        let (_, flash) = w
            .attention
            .iter_mut()
            .find(|(tiles, _)| *tiles == active)
            .context("video attention batch is outside setup")?;
        flash.run(
            &w.q,
            dim,
            &w.k,
            &w.v,
            &mut w.attn,
            Shape {
                rows,
                start: 0,
                q_heads: spec.heads,
                kv_heads: spec.heads,
                head_dim: spec.head_dim,
                capacity: rows,
                causal: false,
                window_left: None,
            },
        )?;
        b.out.apply(blas, mat(&w.attn)?, mat(&w.o)?)?;
        residual_norm(b.scale1, b.norm2)?;
        let f = spec.ffn;
        let ff_norm_in = stage_norm(w)?;
        b.ff_in.apply(
            blas,
            ff_norm_in,
            rows_view(&w.ff, s, 0, rows, 2 * f, 2 * f)?,
        )?;
        let (gu, y) = (pointer(&w.ff, s), pointer(&w.gated, s));
        fp16_store(fp16, s, &act, "swiglu", || {
            unsafe {
                s.launch_builder(swiglu)
                    .arg(&gu)
                    .arg(&y)
                    .arg(&(rows as i32))
                    .arg(&(f as i32))
                    .arg(&3i32)
                    .launch(ops::silu_mul_grid(rows, f, gu, y)?)?;
            }
            Ok(())
        })?;
        b.ff_out.apply(
            blas,
            rows_view(
                &w.gated,
                s,
                0,
                rows,
                f,
                f + 128 * usize::from(w.pad.ffn_down),
            )?,
            mat(&w.o)?,
        )?;
        if let Some(next) = self.blocks.get(layer + 1) {
            residual_norm(b.scale2, next.norm1)
        } else {
            residual(b.scale2)
        }
    }

    pub(super) fn tile(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        z: &LatentVideo<'_>,
        (origins, first_frame): (&[(usize, usize)], usize),
        (raw, slot): (&CudaSlice<bf16>, usize),
    ) -> Result<()> {
        let spec = &self.spec;
        let active = origins.len();
        ensure!(active > 0 && active <= w.batch, "video tile batch capacity");
        ensure!(
            (slot + active) * w.pixels() <= raw.len(),
            "video raw tile capacity"
        );
        let p = w.patches;
        for (tile, &(row, col)) in origins.iter().enumerate() {
            ensure!(
                first_frame + w.frames <= z.frames
                    && row + w.height <= z.height
                    && col + w.width <= z.width,
                "video tile input capacity"
            );
            let target = pointer(&w.latent, s) + (2 * tile * p * spec.latent_channels) as u64;
            unsafe {
                s.launch_builder(&self.kernels.latent_rows)
                    .arg(&pointer(z.data, s))
                    .arg(&target)
                    .arg(&(spec.latent_channels as u32))
                    .arg(&(z.frames as u32))
                    .arg(&(z.height as u32))
                    .arg(&(z.width as u32))
                    .arg(&(first_frame as u32))
                    .arg(&(row as u32))
                    .arg(&(col as u32))
                    .arg(&(w.frames as u32))
                    .arg(&(w.height as u32))
                    .arg(&(w.width as u32))
                    .launch(flat(p * spec.latent_channels))?;
            }
        }
        self.project_tiles(
            (s, blas),
            w,
            active,
            (raw, slot),
            #[cfg(test)]
            |_, _| Ok(()),
        )
    }

    pub(super) fn project_tiles(
        &self,
        (s, blas): (&Arc<CudaStream>, &Blas),
        w: &mut TileWork,
        active: usize,
        (raw, slot): (&CudaSlice<bf16>, usize),
        #[cfg(test)] mut observe: impl FnMut(&str, ImageRows<'_>) -> Result<()>,
    ) -> Result<()> {
        let spec = &self.spec;
        let p = w.patches;
        let latent = |data| {
            rows_view(
                data,
                s,
                0,
                active * p,
                spec.latent_channels,
                spec.latent_channels,
            )
        };
        self.post_quant
            .apply(blas, latent(&w.latent)?, latent(&w.latent_q)?)?;
        self.proj_in.apply(
            blas,
            latent(&w.latent_q)?,
            rows_view(&w.o, s, 0, active * p, spec.dim, spec.dim)?,
        )?;
        #[cfg(test)]
        observe("proj_in", (DecoderRows::Bf16(&w.o), 0, p, spec.dim))?;
        #[cfg(test)]
        if self.prefix_only {
            return Ok(());
        }
        let rows = active * w.tokens;
        unsafe {
            s.launch_builder(&self.kernels.append)
                .arg(&pointer(&w.o, s))
                .arg(&self.registers.ptr)
                .arg(&pointer(&w.x, s))
                .arg(&(active as u32))
                .arg(&(p as u32))
                .arg(&(spec.registers as u32))
                .arg(&(spec.dim as u32))
                .launch(flat(rows * spec.dim))?;
        }
        let swiglu = &self.kernels.swiglu;
        #[cfg(feature = "rocm")]
        let swiglu = if w.pad.ffn_down {
            &self.kernels.swiglu_padded
        } else {
            swiglu
        };
        for layer in 0..self.blocks.len() {
            if let Some(tier) = &self.tier {
                tier.borrow_mut().ready()?.begin(layer, s)?;
            }
            self.block(
                (s, blas),
                w,
                (layer, active),
                swiglu,
                #[cfg(test)]
                &mut observe,
            )?;
            #[cfg(test)]
            if layer == 0 || layer + 1 == spec.layers {
                let role = if layer == 0 { "block0" } else { "block_last" };
                observe(role, (DecoderRows::F32(&w.x), 0, w.tokens, spec.dim))?;
            }
            if let Some(tier) = &self.tier {
                tier.borrow_mut().ready()?.end(layer, s)?;
            }
        }
        let common = Arc::clone(&self.kernels.common);
        fp16_store(self.kernels.fp16_store, s, &common, "norm_out", || {
            unsafe {
                s.launch_builder(&self.kernels.norm_out)
                    .arg(&pointer(&w.x, s))
                    .arg(&self.norm_out.0.ptr)
                    .arg(&self.norm_out.1.ptr)
                    .arg(&pointer(&w.norm, s))
                    .arg(&(rows as u32))
                    .arg(&(spec.dim as u32))
                    .arg(&spec.norm_eps)
                    .launch(ops::grid(rows, 256))?;
            }
            Ok(())
        })?;
        let width = spec.patch_width();
        self.proj_out.apply(
            blas,
            rows_view(&w.norm, s, 0, rows, spec.dim, spec.dim)?,
            rows_view(&w.patch_rows, s, 0, rows, width, width)?,
        )?;
        for tile in 0..active {
            let source = pointer(&w.patch_rows, s) + (2 * tile * w.tokens * width) as u64;
            let target = pointer(raw, s) + (2 * (slot + tile) * w.pixels()) as u64;
            unsafe {
                s.launch_builder(&self.kernels.patches)
                    .arg(&source)
                    .arg(&target)
                    .arg(&(w.frames as u32))
                    .arg(&(w.height as u32))
                    .arg(&(w.width as u32))
                    .arg(&(spec.out_channels as u32))
                    .arg(&(spec.temporal_ratio as u32))
                    .arg(&(spec.spatial_ratio as u32))
                    .launch(flat(w.pixels()))?;
            }
        }
        Ok(())
    }

    pub(crate) fn decode(
        &self,
        s: &Arc<CudaStream>,
        blas: &Blas,
        w: &mut TileWork,
        tiles: &VaeTiles,
        z: LatentVideo<'_>,
        out: &mut CudaSlice<bf16>,
    ) -> Result<DecodePlan> {
        let spec = &self.spec;
        let r = spec.spatial_ratio;
        let plan = DecodePlan::new(spec, z.frames)?;
        ensure!(
            plan.pad == 0,
            "padded latent lengths ({} pad frames) are not bound",
            plan.pad
        );
        let (chunk, overlap) = (spec.chunk_latents(), spec.overlap_latents());
        ensure!(
            w.frames == chunk + overlap
                && w.height * r == tiles.height
                && w.width * r == tiles.width,
            "tile work {}x{}x{} does not match the tile grid {}x{} px",
            w.frames,
            w.height,
            w.width,
            tiles.height,
            tiles.width
        );
        let height = z
            .height
            .checked_mul(r)
            .context("video stitch height overflow")?;
        let width = z
            .width
            .checked_mul(r)
            .context("video stitch width overflow")?;
        let stitch = VideoStitch::new(spec, tiles, [height, width], plan)?;
        ensure!(
            out.len() == stitch.output_words,
            "video stitch output extent mismatch"
        );
        let (rows, cols) = (&tiles.rows, &tiles.cols);
        let grid: Vec<u32> = rows
            .0
            .iter()
            .chain(&rows.1)
            .chain(&cols.0)
            .chain(&cols.1)
            .map(|&v| u32::try_from(v))
            .collect::<Result<_, _>>()?;
        let grid = s.clone_htod(&grid)?;
        let raw = s.alloc_zeros::<bf16>(stitch.raw_words)?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_vae_decode": {"chunks": plan.chunks, "tiles": tiles.count(), "tokens_per_tile": w.tokens,
                "frames": plan.frames, "raw_tile_bytes": 2 * raw.len(), "canvas_bytes": 0,
                "output_bytes": 2 * out.len()}})
            );
        }
        let origins: Vec<_> = rows
            .0
            .iter()
            .flat_map(|&row| cols.0.iter().map(move |&col| (row / r, col / r)))
            .collect();
        for i in 0..plan.chunks {
            let fp16_batch = super::super::Fp16StoreBatch::begin(
                self.kernels.fp16_store,
                s,
                "video_vae_decode",
            )?;
            fp16_batch.arm(
                s,
                &[
                    (&self.kernels.vision, "vision"),
                    (&self.kernels.common, "common"),
                    (&self.kernels.act, "act"),
                ],
            )?;
            for (group, origins) in origins.chunks(w.batch).enumerate() {
                self.tile(
                    s,
                    blas,
                    w,
                    &z,
                    (origins, i * chunk),
                    (&raw, group * w.batch),
                )?;
            }
            fp16_store(
                self.kernels.fp16_store,
                s,
                &self.kernels.vision,
                "stitch",
                || stitch.launch(s, &self.kernels.video_stitch, &raw, &grid, out, i),
            )?;
            fp16_batch.finish(s)?;
        }
        Ok(plan)
    }
}
