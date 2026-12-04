use super::{
    AffineWeights, Arc, BiasedWeight, Blas, Context, CudaContext, CudaFunction, CudaSlice,
    CudaStream, Device, DevicePtr, Flash, Flux2VaeConfig, LinearBiasMode, PushKernelArg, Result,
    SafetensorsLoader, Score, Shape, TensorMut, bf16, cubin, dense, dense_at, ensure, flat, grid,
    load_affine_weights, load_biased_weight, size_of, stage_view,
};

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
    pub(super) noise_nchw: CudaSlice<bf16>,
    moments_nchw: CudaSlice<bf16>,
    feature2: CudaSlice<f32>,
    flash_d512: Flash,
}

struct Flux2VaeKernels {
    residual: CudaFunction,
    chw_scale_shift: CudaFunction,
    im2col: CudaFunction,
    group_norm: CudaFunction,
    act: CudaFunction,
    diag_gauss_bn: CudaFunction,
}

impl Flux2VaeKernels {
    fn bind(ctx: &Arc<CudaContext>) -> Result<Self> {
        let vis_mod = cubin::module(ctx, "vision_ops")?;
        let q38_mod = cubin::module(ctx, "q38_common")?;
        let norm_mod = cubin::module(ctx, "norm")?;
        Ok(Self {
            residual: cubin::bind(&norm_mod, "norm", "residual")?,
            chw_scale_shift: cubin::bind(&vis_mod, "vision_ops", "chw_to_nhwc_scale_shift_bf16")?,
            im2col: cubin::bind(&vis_mod, "vision_ops", "masked_strided_patch_bf16")?,
            group_norm: cubin::bind(&q38_mod, "q38_common", "group_norm_nhwc_bf16")?,
            act: cubin::bind(&vis_mod, "vision_ops", "activation_bf16")?,
            diag_gauss_bn: cubin::bind(&vis_mod, "vision_ops", "diagonal_gaussian_patch_bn_f32")?,
        })
    }
}

pub struct Flux2VaeEncoder {
    pub(super) cfg: Flux2VaeConfig,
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
    kernels: Flux2VaeKernels,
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
        let kernels = Flux2VaeKernels::bind(&device.ctx)?;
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
                kernels,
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
            s.launch_builder(&self.kernels.group_norm)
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
            s.launch_builder(&self.kernels.act)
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
            s.launch_builder(&self.kernels.residual)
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
                s.launch_builder(&self.kernels.im2col)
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
            s.launch_builder(&self.kernels.chw_scale_shift)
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
            s.launch_builder(&self.kernels.diag_gauss_bn)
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
