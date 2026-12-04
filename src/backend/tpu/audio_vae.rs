//! MiniMax-H3 BigVGAN F32 stereo audio VAE decoder on TPU.

#[cfg(not(test))]
use super::hlo::emit_h3_audio_vae_post;
#[cfg(test)]
use super::hlo::emit_h3_audio_vae_post_with_control;
use super::{
    TpuBuffer, TpuDevice, TpuExecutable,
    hlo::{AudioVaeLevelHloSpec, emit_h3_audio_vae_level, emit_h3_audio_vae_pre},
    pjrt::HostSemantics,
};
use crate::checkpoint::{MappedCheckpoint, PublishedTensor};
use crate::minimax_h3::{AUDIO_RESAMPLE_TAPS, AudioVaeSpec};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
    mem::size_of,
    path::Path,
    time::Instant,
};

const STEREO_BATCH: usize = 2;

/// Runtime options and gate control hooks for [`TpuAudioVae::decode_with_controls`].
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct AudioVaeDecodeOptions {
    /// Applies Kaiser-sinc 2x upsample/downsample around `SnakeBeta` when `true` (published path).
    pub alias_free: bool,
}

#[cfg(test)]
impl Default for AudioVaeDecodeOptions {
    fn default() -> Self {
        Self { alias_free: true }
    }
}

#[cfg(not(test))]
type AudioCacheKey = usize;
#[cfg(test)]
type AudioCacheKey = (usize, bool);

/// Per-decode execution telemetry and HBM residency accounting for [`TpuAudioVae`].
#[derive(Clone, Debug, Serialize)]
pub struct AudioVaeDecodeReport {
    pub latent_frames: usize,
    pub samples_per_channel: usize,
    #[cfg(test)]
    pub alias_free: bool,
    pub folded_weight_bytes: u64,
    pub load_weights_ms: f64,
    pub compile_ms: f64,
    pub exec_ms: f64,
    pub hbm_before_bytes: i64,
    pub hbm_after_drop_bytes: i64,
    pub elapsed_ms: f64,
}

struct ResBlockHbmWeights {
    conv_w_b: [TpuBuffer; 12],
    alpha: TpuBuffer,
    beta: TpuBuffer,
    up_f: TpuBuffer,
    dn_f: TpuBuffer,
}

struct LevelHbmWeights {
    up_w: TpuBuffer,
    up_b: TpuBuffer,
    resblocks: [ResBlockHbmWeights; 3],
}

impl LevelHbmWeights {
    fn as_args<'a>(&'a self, cur: &'a TpuBuffer) -> [&'a TpuBuffer; 51] {
        let mut args = [cur; 51];
        args[1] = &self.up_w;
        args[2] = &self.up_b;
        for (rb, slot) in self.resblocks.iter().zip(args[3..].as_chunks_mut::<16>().0) {
            for (dst, src) in slot[..12].iter_mut().zip(&rb.conv_w_b) {
                *dst = src;
            }
            slot[12] = &rb.alpha;
            slot[13] = &rb.beta;
            slot[14] = &rb.up_f;
            slot[15] = &rb.dn_f;
        }
        args
    }
}

struct AudioDecodeBytePlan {
    expected_in: usize,
    pre_out_bytes: usize,
    level_out_bytes: Vec<usize>,
    samples_per_channel: usize,
    expected_pcm: usize,
    pcm_bytes: usize,
}

struct AudioVaeHbmWeights {
    dec_in_w: TpuBuffer,
    dec_in_b: TpuBuffer,
    conv_pre_w: TpuBuffer,
    conv_pre_b: TpuBuffer,
    levels: Vec<LevelHbmWeights>,
    post_alpha: TpuBuffer,
    post_beta: TpuBuffer,
    post_up_f: TpuBuffer,
    post_dn_f: TpuBuffer,
    conv_post_w: TpuBuffer,
    folded_weight_bytes: u64,
}

struct CompiledAudioChain {
    pre: TpuExecutable,
    levels: Vec<TpuExecutable>,
    post: TpuExecutable,
}

/// Resident TPU BigVGAN F32 audio VAE decoder with compiled-shape executable cache.
pub struct TpuAudioVae {
    spec: AudioVaeSpec,
    weights: AudioVaeHbmWeights,
    load_weights_ms: f64,
    exec_cache: BTreeMap<AudioCacheKey, CompiledAudioChain>,
}

impl TpuAudioVae {
    /// Loads and host-folds all F32 BigVGAN decoder weights to TPU HBM once.
    pub fn load(dev: &TpuDevice, model: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let audio_dir = model.join("audio_vae");
        let cfg_path = audio_dir.join("config.json");
        let spec = AudioVaeSpec::parse(&serde_json::from_slice(
            &fs::read(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?,
        )?)?;
        validate_audio_vae_spec(&spec)?;
        let ckpt = MappedCheckpoint::open_component(&audio_dir, "diffusion_pytorch_model")?;
        let _manifest = ckpt.minimax_h3_audio_vae_manifest(&spec)?;
        let weights = AudioVaeHbmWeights::load(dev, &ckpt, &spec)?;
        let load_weights_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(Self {
            spec,
            weights,
            load_weights_ms,
            exec_cache: BTreeMap::new(),
        })
    }

    pub fn spec(&self) -> &AudioVaeSpec {
        &self.spec
    }

    pub fn folded_weight_bytes(&self) -> u64 {
        self.weights.folded_weight_bytes
    }

    /// Decodes denormalized F32 NCL stereo latents `[2, latent_channels, latent_frames]`
    /// to `[2, latent_frames * hop_length]` F32 PCM clamped to `[-1.0, 1.0]`.
    pub fn decode(
        &mut self,
        dev: &TpuDevice,
        denorm_ncl: &[f32],
        latent_frames: usize,
    ) -> Result<(Vec<f32>, AudioVaeDecodeReport)> {
        #[cfg(not(test))]
        {
            self.decode_keyed(dev, denorm_ncl, latent_frames, latent_frames)
        }
        #[cfg(test)]
        {
            self.decode_with_controls(
                dev,
                denorm_ncl,
                latent_frames,
                &AudioVaeDecodeOptions::default(),
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn decode_with_controls(
        &mut self,
        dev: &TpuDevice,
        denorm_ncl: &[f32],
        latent_frames: usize,
        opts: &AudioVaeDecodeOptions,
    ) -> Result<(Vec<f32>, AudioVaeDecodeReport)> {
        self.decode_keyed(
            dev,
            denorm_ncl,
            latent_frames,
            (latent_frames, opts.alias_free),
        )
    }

    fn decode_keyed(
        &mut self,
        dev: &TpuDevice,
        denorm_ncl: &[f32],
        latent_frames: usize,
        cache_key: AudioCacheKey,
    ) -> Result<(Vec<f32>, AudioVaeDecodeReport)> {
        let t0 = Instant::now();
        let plan = plan_decode_stage_bytes(&self.spec, latent_frames)?;
        ensure!(
            denorm_ncl.len() == plan.expected_in,
            "audio VAE input len {} != expected {}",
            denorm_ncl.len(),
            plan.expected_in
        );
        ensure!(
            denorm_ncl.iter().all(|v| v.is_finite()),
            "audio VAE input contains non-finite value"
        );

        let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
        let compile_ms = match self.exec_cache.entry(cache_key) {
            Entry::Occupied(_) => 0.0,
            Entry::Vacant(slot) => {
                let tc = Instant::now();
                #[cfg(not(test))]
                let chain = compile_audio_chain(dev, &self.spec, latent_frames)?;
                #[cfg(test)]
                let chain = compile_audio_chain(dev, &self.spec, latent_frames, cache_key.1)?;
                slot.insert(chain);
                tc.elapsed().as_secs_f64() * 1e3
            }
        };
        let chain = self
            .exec_cache
            .get(&cache_key)
            .context("audio VAE executable missing from cache")?;

        let t_exec = Instant::now();
        let sem = HostSemantics::ImmutableUntilTransferCompletes;
        let x_in = dev.upload_f32(
            denorm_ncl,
            &[
                STEREO_BATCH as i64,
                self.spec.latent_channels as i64,
                latent_frames as i64,
            ],
            sem,
        )?;
        let mut events = Vec::with_capacity(chain.levels.len() + 2);
        let (mut pre_outs, pre_ev) = chain.pre.execute_async(
            &[
                &x_in,
                &self.weights.dec_in_w,
                &self.weights.dec_in_b,
                &self.weights.conv_pre_w,
                &self.weights.conv_pre_b,
            ],
            &[plan.pre_out_bytes],
        )?;
        let mut cur = pre_outs
            .pop()
            .context("audio_vae_pre returned zero outputs")?;
        events.push(pre_ev);
        drop(x_in);

        for (i, (&out_bytes, (level_exec, level_w))) in plan
            .level_out_bytes
            .iter()
            .zip(chain.levels.iter().zip(&self.weights.levels))
            .enumerate()
        {
            let args = level_w.as_args(&cur);
            let (mut outs, ev) = level_exec
                .execute_async(&args, &[out_bytes])
                .with_context(|| format!("execute audio VAE level {i}"))?;
            let next = outs
                .pop()
                .context("audio_vae_level returned zero outputs")?;
            events.push(ev);
            cur = next;
        }

        let (mut post_outs, post_ev) = chain.post.execute_async(
            &[
                &cur,
                &self.weights.post_alpha,
                &self.weights.post_beta,
                &self.weights.post_up_f,
                &self.weights.post_dn_f,
                &self.weights.conv_post_w,
            ],
            &[plan.pcm_bytes],
        )?;
        let pcm_buf = post_outs
            .pop()
            .context("audio_vae_post returned zero outputs")?;
        events.push(post_ev);
        drop(cur);
        let pcm = pcm_buf.download_f32()?;
        drop(pcm_buf);
        for (stage, ev) in events.into_iter().enumerate() {
            ev.wait()
                .with_context(|| format!("audio VAE stage {stage} execute"))?;
        }
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;

        ensure!(
            pcm.len() == plan.expected_pcm,
            "audio VAE PCM length {} != {}",
            pcm.len(),
            plan.expected_pcm
        );
        ensure!(
            pcm.iter()
                .all(|v| v.is_finite() && (-1.0..=1.0).contains(v)),
            "audio VAE PCM contains non-finite or out-of-range value"
        );
        let hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
        Ok((
            pcm,
            AudioVaeDecodeReport {
                latent_frames,
                samples_per_channel: plan.samples_per_channel,
                #[cfg(test)]
                alias_free: cache_key.1,
                folded_weight_bytes: self.weights.folded_weight_bytes,
                load_weights_ms: self.load_weights_ms,
                compile_ms,
                exec_ms,
                hbm_before_bytes,
                hbm_after_drop_bytes,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            },
        ))
    }
}

fn validate_audio_vae_spec(spec: &AudioVaeSpec) -> Result<([usize; 3], [usize; 3])> {
    ensure!(
        spec.latent_dim > 0 && spec.latent_channels > 0 && spec.decoder_dim > 0,
        "audio VAE dimensions must be positive: latent_dim={} latent_channels={} decoder_dim={}",
        spec.latent_dim,
        spec.latent_channels,
        spec.decoder_dim
    );
    ensure!(
        !spec.decoder_rates.is_empty() && spec.decoder_rates.len() == spec.decoder_kernels.len(),
        "audio VAE decoder_rates/decoder_kernels length mismatch: {} vs {}",
        spec.decoder_rates.len(),
        spec.decoder_kernels.len()
    );
    ensure!(
        spec.decoder_rates.iter().all(|&r| r > 0),
        "audio VAE decoder_rates must be positive: {:?}",
        spec.decoder_rates
    );
    ensure!(
        spec.decoder_rates
            .iter()
            .zip(&spec.decoder_kernels)
            .all(|(&r, &k)| k > r && (k - r).is_multiple_of(2)),
        "audio VAE decoder_kernels {:?} must exceed decoder_rates {:?} by a positive even margin",
        spec.decoder_kernels,
        spec.decoder_rates
    );
    let levels = spec.decoder_rates.len();
    ensure!(
        levels < usize::BITS as usize && spec.decoder_dim.is_multiple_of(1usize << levels),
        "audio VAE decoder_dim {} is not divisible by 2^{levels}",
        spec.decoder_dim
    );
    ensure!(
        spec.resblock_kernels.len() == 3
            && spec.resblock_dilations.len() == 3
            && spec.resblock_dilations.iter().all(|d| d.len() == 3),
        "unexpected BigVGAN resblock layout: kernels={:?} dilations={:?}",
        spec.resblock_kernels,
        spec.resblock_dilations
    );
    ensure!(
        spec.resblock_kernels
            .iter()
            .all(|&k| k > 0 && !k.is_multiple_of(2)),
        "audio VAE resblock_kernels must be positive odd integers: {:?}",
        spec.resblock_kernels
    );
    let rk = [
        spec.resblock_kernels[0],
        spec.resblock_kernels[1],
        spec.resblock_kernels[2],
    ];
    let rd = [
        spec.resblock_dilations[0][0],
        spec.resblock_dilations[0][1],
        spec.resblock_dilations[0][2],
    ];
    ensure!(
        rd.iter().all(|&d| d > 0),
        "audio VAE resblock dilations must be positive: {rd:?}"
    );
    for dil in &spec.resblock_dilations {
        ensure!(
            dil.as_slice() == rd,
            "resblock dilation mismatch across branches: {dil:?} != {rd:?}"
        );
    }
    Ok((rk, rd))
}

fn checked_elem_count(dims: &[usize], context: &str) -> Result<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .with_context(|| format!("{context} element count overflow: {dims:?}"))
    })
}

fn checked_f32_bytes(dims: &[usize], context: &str) -> Result<usize> {
    checked_elem_count(dims, context)?
        .checked_mul(size_of::<f32>())
        .with_context(|| format!("{context} byte length overflow: {dims:?}"))
}

fn plan_decode_stage_bytes(
    spec: &AudioVaeSpec,
    latent_frames: usize,
) -> Result<AudioDecodeBytePlan> {
    ensure!(
        latent_frames > 0,
        "audio VAE latent_frames must be positive"
    );
    ensure!(
        !spec.decoder_rates.is_empty(),
        "audio VAE decoder_rates must be non-empty"
    );
    let expected_in = checked_elem_count(
        &[STEREO_BATCH, spec.latent_channels, latent_frames],
        "audio VAE input",
    )?;
    let pre_out_bytes = checked_f32_bytes(
        &[STEREO_BATCH, spec.decoder_dim, latent_frames],
        "audio VAE pre output",
    )?;
    let mut level_out_bytes = Vec::with_capacity(spec.decoder_rates.len());
    let mut cur_ch = spec.decoder_dim;
    let mut cur_len = latent_frames;
    for (i, &rate) in spec.decoder_rates.iter().enumerate() {
        ensure!(rate > 0, "audio VAE decoder_rates[{i}] must be positive");
        ensure!(
            cur_ch >= 2 && cur_ch.is_multiple_of(2),
            "audio VAE decoder channels {cur_ch} cannot halve at level {i}"
        );
        cur_ch /= 2;
        cur_len = cur_len
            .checked_mul(rate)
            .context("audio VAE upsampled length overflow")?;
        let out_bytes =
            checked_f32_bytes(&[STEREO_BATCH, cur_ch, cur_len], "audio VAE level output")?;
        level_out_bytes.push(out_bytes);
    }
    let samples_per_channel = cur_len;
    let expected_pcm = checked_elem_count(&[STEREO_BATCH, samples_per_channel], "audio VAE PCM")?;
    let pcm_bytes = expected_pcm
        .checked_mul(size_of::<f32>())
        .context("audio VAE PCM byte length overflow")?;
    Ok(AudioDecodeBytePlan {
        expected_in,
        pre_out_bytes,
        level_out_bytes,
        samples_per_channel,
        expected_pcm,
        pcm_bytes,
    })
}

fn compile_audio_chain(
    dev: &TpuDevice,
    spec: &AudioVaeSpec,
    latent_frames: usize,
    #[cfg(test)] alias_free: bool,
) -> Result<CompiledAudioChain> {
    let (rk, rd) = validate_audio_vae_spec(spec)?;
    let pre = dev.compile_mlir(&emit_h3_audio_vae_pre(
        STEREO_BATCH,
        spec.latent_channels,
        spec.latent_dim,
        spec.decoder_dim,
        latent_frames,
    )?)?;
    let mut levels = Vec::with_capacity(spec.decoder_rates.len());
    let mut in_ch = spec.decoder_dim;
    let mut in_len = latent_frames;
    for (i, (&rate, &kernel)) in spec
        .decoder_rates
        .iter()
        .zip(&spec.decoder_kernels)
        .enumerate()
    {
        let out_ch = in_ch / 2;
        let mlir = emit_h3_audio_vae_level(&AudioVaeLevelHloSpec {
            batch: STEREO_BATCH,
            in_ch,
            out_ch,
            in_len,
            up_kernel: kernel,
            up_stride: rate,
            resblock_kernels: rk,
            resblock_dilations: rd,
            #[cfg(test)]
            alias_free,
        })?;
        let exec = dev
            .compile_mlir(&mlir)
            .with_context(|| format!("compile audio VAE level {i}"))?;
        levels.push(exec);
        in_ch = out_ch;
        in_len = in_len
            .checked_mul(rate)
            .context("audio VAE level output length overflow")?;
    }
    #[cfg(not(test))]
    let post_mlir = emit_h3_audio_vae_post(STEREO_BATCH, in_ch, in_len)?;
    #[cfg(test)]
    let post_mlir = emit_h3_audio_vae_post_with_control(STEREO_BATCH, in_ch, in_len, alias_free)?;
    let post = dev.compile_mlir(&post_mlir)?;
    Ok(CompiledAudioChain { pre, levels, post })
}

impl AudioVaeHbmWeights {
    fn load(dev: &TpuDevice, ckpt: &MappedCheckpoint, spec: &AudioVaeSpec) -> Result<Self> {
        let tensors = ckpt.component_tensors()?;
        let mut bytes = 0u64;
        let sem = HostSemantics::ImmutableUntilTransferCompletes;

        let mut upload_f32_counted = |data: &[f32], dims: &[i64]| -> Result<TpuBuffer> {
            let tensor_bytes = data
                .len()
                .checked_mul(size_of::<f32>())
                .context("audio VAE weight byte size overflow")?;
            let tensor_bytes_u64 =
                u64::try_from(tensor_bytes).context("audio VAE weight byte size overflows u64")?;
            bytes = bytes
                .checked_add(tensor_bytes_u64)
                .context("audio VAE total weight byte size overflow")?;
            dev.upload_f32(data, dims, sem)
        };

        let mut scratch = Vec::new();
        read_f32_tensor_into(
            &tensors,
            "dec_in_proj.weight",
            &[spec.latent_dim, spec.latent_channels, 1],
            &mut scratch,
        )?;
        let dec_in_w = upload_f32_counted(
            &scratch,
            &[spec.latent_dim as i64, spec.latent_channels as i64, 1],
        )?;
        read_f32_tensor_into(
            &tensors,
            "dec_in_proj.bias",
            &[spec.latent_dim],
            &mut scratch,
        )?;
        let dec_in_b = upload_f32_counted(&scratch, &[spec.latent_dim as i64])?;

        read_folded_weight_norm_into(
            &tensors,
            "decoder.conv_pre",
            [spec.decoder_dim, spec.latent_dim, 7],
            &mut scratch,
        )?;
        let conv_pre_w = upload_f32_counted(
            &scratch,
            &[spec.decoder_dim as i64, spec.latent_dim as i64, 7],
        )?;
        read_f32_tensor_into(
            &tensors,
            "decoder.conv_pre.bias",
            &[spec.decoder_dim],
            &mut scratch,
        )?;
        let conv_pre_b = upload_f32_counted(&scratch, &[spec.decoder_dim as i64])?;

        let max_act_elems = 6usize
            .checked_mul(spec.decoder_dim / 2)
            .context("audio VAE activation stack length overflow")?;
        let filter_stack_elems = 6usize
            .checked_mul(AUDIO_RESAMPLE_TAPS)
            .context("audio VAE filter stack length overflow")?;
        let mut alpha_stack = Vec::with_capacity(max_act_elems);
        let mut beta_stack = Vec::with_capacity(max_act_elems);
        let mut up_f_stack = Vec::with_capacity(filter_stack_elems);
        let mut dn_f_stack = Vec::with_capacity(filter_stack_elems);

        let mut levels = Vec::with_capacity(spec.decoder_kernels.len());
        let mut channels = spec.decoder_dim;
        for (i, &up_kernel) in spec.decoder_kernels.iter().enumerate() {
            let half = channels / 2;
            let up_base = format!("decoder.ups.{i}.0");
            read_folded_weight_norm_into(
                &tensors,
                &up_base,
                [channels, half, up_kernel],
                &mut scratch,
            )?;
            let up_w =
                upload_f32_counted(&scratch, &[channels as i64, half as i64, up_kernel as i64])?;
            read_f32_tensor_into(&tensors, &format!("{up_base}.bias"), &[half], &mut scratch)?;
            let up_b = upload_f32_counted(&scratch, &[half as i64])?;
            channels = half;

            let mut rb_vec = Vec::with_capacity(3);
            for (r, &rk) in spec.resblock_kernels.iter().enumerate() {
                let block = format!("decoder.resblocks.{}", i * 3 + r);
                let mut conv_w_b_vec = Vec::with_capacity(12);
                for j in 0..3 {
                    for conv_kind in ["convs1", "convs2"] {
                        let base = format!("{block}.{conv_kind}.{j}");
                        read_folded_weight_norm_into(
                            &tensors,
                            &base,
                            [channels, channels, rk],
                            &mut scratch,
                        )?;
                        let w_buf = upload_f32_counted(
                            &scratch,
                            &[channels as i64, channels as i64, rk as i64],
                        )?;
                        read_f32_tensor_into(
                            &tensors,
                            &format!("{base}.bias"),
                            &[channels],
                            &mut scratch,
                        )?;
                        let b_buf = upload_f32_counted(&scratch, &[channels as i64])?;
                        conv_w_b_vec.push(w_buf);
                        conv_w_b_vec.push(b_buf);
                    }
                }
                let conv_w_b: [TpuBuffer; 12] = conv_w_b_vec.try_into().map_err(|_| {
                    anyhow::anyhow!("expected 12 conv buffers per BigVGAN resblock")
                })?;
                alpha_stack.clear();
                beta_stack.clear();
                up_f_stack.clear();
                dn_f_stack.clear();
                for m in 0..6 {
                    let act = format!("{block}.activations.{m}");
                    append_f32_tensor(
                        &tensors,
                        &format!("{act}.act.alpha"),
                        &[channels],
                        &mut alpha_stack,
                    )?;
                    append_f32_tensor(
                        &tensors,
                        &format!("{act}.act.beta"),
                        &[channels],
                        &mut beta_stack,
                    )?;
                    append_f32_tensor(
                        &tensors,
                        &format!("{act}.upsample.filter"),
                        &[1, 1, AUDIO_RESAMPLE_TAPS],
                        &mut up_f_stack,
                    )?;
                    append_f32_tensor(
                        &tensors,
                        &format!("{act}.downsample.lowpass.filter"),
                        &[1, 1, AUDIO_RESAMPLE_TAPS],
                        &mut dn_f_stack,
                    )?;
                }
                let alpha = upload_f32_counted(&alpha_stack, &[6, channels as i64])?;
                let beta = upload_f32_counted(&beta_stack, &[6, channels as i64])?;
                let up_f = upload_f32_counted(&up_f_stack, &[6, AUDIO_RESAMPLE_TAPS as i64])?;
                let dn_f = upload_f32_counted(&dn_f_stack, &[6, AUDIO_RESAMPLE_TAPS as i64])?;
                rb_vec.push(ResBlockHbmWeights {
                    conv_w_b,
                    alpha,
                    beta,
                    up_f,
                    dn_f,
                });
            }
            let resblocks: [ResBlockHbmWeights; 3] = rb_vec
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected 3 resblocks per BigVGAN level"))?;
            levels.push(LevelHbmWeights {
                up_w,
                up_b,
                resblocks,
            });
        }

        read_f32_tensor_into(
            &tensors,
            "decoder.activation_post.act.alpha",
            &[channels],
            &mut scratch,
        )?;
        let post_alpha = upload_f32_counted(&scratch, &[channels as i64])?;
        read_f32_tensor_into(
            &tensors,
            "decoder.activation_post.act.beta",
            &[channels],
            &mut scratch,
        )?;
        let post_beta = upload_f32_counted(&scratch, &[channels as i64])?;
        read_f32_tensor_into(
            &tensors,
            "decoder.activation_post.upsample.filter",
            &[1, 1, AUDIO_RESAMPLE_TAPS],
            &mut scratch,
        )?;
        let post_up_f = upload_f32_counted(&scratch, &[AUDIO_RESAMPLE_TAPS as i64])?;
        read_f32_tensor_into(
            &tensors,
            "decoder.activation_post.downsample.lowpass.filter",
            &[1, 1, AUDIO_RESAMPLE_TAPS],
            &mut scratch,
        )?;
        let post_dn_f = upload_f32_counted(&scratch, &[AUDIO_RESAMPLE_TAPS as i64])?;
        read_folded_weight_norm_into(
            &tensors,
            "decoder.conv_post",
            [1, channels, 7],
            &mut scratch,
        )?;
        let conv_post_w = upload_f32_counted(&scratch, &[1, channels as i64, 7])?;

        Ok(Self {
            dec_in_w,
            dec_in_b,
            conv_pre_w,
            conv_pre_b,
            levels,
            post_alpha,
            post_beta,
            post_up_f,
            post_dn_f,
            conv_post_w,
            folded_weight_bytes: bytes,
        })
    }
}

fn lookup_f32_bytes<'a>(
    tensors: &BTreeMap<String, PublishedTensor<'a>>,
    name: &str,
    expected_shape: &[usize],
) -> Result<(&'a [u8], usize)> {
    let tensor = tensors
        .get(name)
        .with_context(|| format!("checkpoint lacks {name}"))?;
    ensure!(
        tensor.dtype == "F32" && tensor.shape.as_slice() == expected_shape,
        "{name} dtype/shape mismatch: {} {:?} != F32 {:?}",
        tensor.dtype,
        tensor.shape,
        expected_shape
    );
    let expected_elems = checked_elem_count(expected_shape, name)?;
    let expected_bytes = expected_elems
        .checked_mul(size_of::<f32>())
        .with_context(|| format!("{name} byte len overflow"))?;
    ensure!(
        tensor.data.len() == expected_bytes,
        "{name} byte len {} != {expected_bytes}",
        tensor.data.len()
    );
    Ok((tensor.data, expected_elems))
}

fn append_f32_bytes(
    name: &str,
    data: &[u8],
    expected_elems: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    let expected_bytes = expected_elems
        .checked_mul(size_of::<f32>())
        .with_context(|| format!("{name} byte len overflow"))?;
    ensure!(
        data.len() == expected_bytes,
        "{name} byte len {} != {expected_bytes}",
        data.len()
    );
    out.reserve(expected_elems);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "{name} contains non-finite value");
        out.push(v);
    }
    Ok(())
}

fn read_f32_tensor_into(
    tensors: &BTreeMap<String, PublishedTensor<'_>>,
    name: &str,
    expected_shape: &[usize],
    out: &mut Vec<f32>,
) -> Result<()> {
    let (data, expected_elems) = lookup_f32_bytes(tensors, name, expected_shape)?;
    out.clear();
    out.reserve_exact(expected_elems);
    append_f32_bytes(name, data, expected_elems, out)
}

fn append_f32_tensor(
    tensors: &BTreeMap<String, PublishedTensor<'_>>,
    name: &str,
    expected_shape: &[usize],
    out: &mut Vec<f32>,
) -> Result<()> {
    let (data, expected_elems) = lookup_f32_bytes(tensors, name, expected_shape)?;
    append_f32_bytes(name, data, expected_elems, out)
}

fn read_folded_weight_norm_into(
    tensors: &BTreeMap<String, PublishedTensor<'_>>,
    base: &str,
    v_shape: [usize; 3],
    out: &mut Vec<f32>,
) -> Result<()> {
    let rest = v_shape[1]
        .checked_mul(v_shape[2])
        .with_context(|| format!("weight_norm {base} shape overflow: {v_shape:?}"))?;
    let (g_bytes, _) = lookup_f32_bytes(tensors, &format!("{base}.weight_g"), &[v_shape[0], 1, 1])?;
    let (v_bytes, _) = lookup_f32_bytes(tensors, &format!("{base}.weight_v"), &v_shape)?;
    fold_weight_norm_f32_bytes_into(base, g_bytes, v_bytes, v_shape[0], rest, out)
}

/// Folds PyTorch `weight_norm` along dim 0 directly from little-endian F32 slices into `out`:
/// `out[r, i] = g[r] * v[r, i] / ||v[r, :]||_2`.
fn fold_weight_norm_f32_bytes_into(
    name: &str,
    g_bytes: &[u8],
    v_bytes: &[u8],
    rows: usize,
    rest: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    let expected_v = rows.checked_mul(rest).with_context(|| {
        format!("weight_norm shape overflow for {name}: rows={rows} rest={rest}")
    })?;
    let expected_g_bytes = rows
        .checked_mul(size_of::<f32>())
        .with_context(|| format!("weight_norm g byte len overflow for {name}: rows={rows}"))?;
    let expected_v_bytes = expected_v.checked_mul(size_of::<f32>()).with_context(|| {
        format!("weight_norm v byte len overflow for {name}: elems={expected_v}")
    })?;
    ensure!(
        rows > 0
            && rest > 0
            && g_bytes.len() == expected_g_bytes
            && v_bytes.len() == expected_v_bytes,
        "weight_norm byte shape mismatch for {name}: g_bytes={} v_bytes={} rows={rows} rest={rest}",
        g_bytes.len(),
        v_bytes.len()
    );
    let row_bytes = rest
        .checked_mul(size_of::<f32>())
        .with_context(|| format!("weight_norm row byte len overflow for {name}: rest={rest}"))?;
    out.clear();
    out.reserve_exact(expected_v);
    for (r, (&g_chunk, row_v_bytes)) in g_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(v_bytes.chunks_exact(row_bytes))
        .enumerate()
    {
        let g_val = f32::from_le_bytes(g_chunk);
        ensure!(
            g_val.is_finite(),
            "weight_norm {name} row {r} has non-finite g"
        );
        let row_chunks = row_v_bytes.as_chunks::<4>().0;
        let mut norm_sq = 0.0_f64;
        for &chunk in row_chunks {
            let x = f32::from_le_bytes(chunk);
            ensure!(
                x.is_finite(),
                "weight_norm {name} row {r} contains non-finite v"
            );
            let xf = f64::from(x);
            norm_sq += xf * xf;
        }
        let norm = norm_sq.sqrt();
        ensure!(
            norm.is_finite() && norm > 0.0,
            "weight_norm {name} row {r} has invalid norm {norm}"
        );
        let scale = f64::from(g_val) / norm;
        for &chunk in row_chunks {
            let src = f32::from_le_bytes(chunk);
            let val = (f64::from(src) * scale) as f32;
            ensure!(val.is_finite(), "weight_norm {name} row {r} overflowed f32");
            out.push(val);
        }
    }
    Ok(())
}

/// Folds PyTorch `weight_norm` along dim 0: `out[r, i] = g[r] * v[r, i] / ||v[r, :]||_2`.
#[cfg(test)]
fn fold_weight_norm_f32(
    name: &str,
    g: &[f32],
    v: &[f32],
    rows: usize,
    rest: usize,
) -> Result<Vec<f32>> {
    let expected_v = rows.checked_mul(rest).with_context(|| {
        format!("weight_norm shape overflow for {name}: rows={rows} rest={rest}")
    })?;
    ensure!(
        rows > 0 && rest > 0 && g.len() == rows && v.len() == expected_v,
        "weight_norm shape mismatch for {name}: g={} v={} rows={rows} rest={rest}",
        g.len(),
        v.len()
    );
    let mut out = Vec::with_capacity(expected_v);
    for (r, (&g_val, row_v)) in g.iter().zip(v.chunks_exact(rest)).enumerate() {
        ensure!(
            g_val.is_finite(),
            "weight_norm {name} row {r} has non-finite g"
        );
        let mut norm_sq = 0.0_f64;
        for &x in row_v {
            ensure!(
                x.is_finite(),
                "weight_norm {name} row {r} contains non-finite v"
            );
            let xf = f64::from(x);
            norm_sq += xf * xf;
        }
        let norm = norm_sq.sqrt();
        ensure!(
            norm.is_finite() && norm > 0.0,
            "weight_norm {name} row {r} has invalid norm {norm}"
        );
        let scale = f64::from(g_val) / norm;
        for &src in row_v {
            let val = (f64::from(src) * scale) as f32;
            ensure!(val.is_finite(), "weight_norm {name} row {r} overflowed f32");
            out.push(val);
        }
    }
    Ok(out)
}

#[cfg(test)]
#[path = "audio_vae_tests.rs"]
mod tests;
