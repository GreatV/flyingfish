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
use crate::checkpoint::MappedCheckpoint;
use crate::minimax_h3::{AUDIO_RESAMPLE_TAPS, AudioVaeSpec};
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use serde::Serialize;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    fs,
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
    conv_w_b: Vec<TpuBuffer>,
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
        ensure!(
            spec.resblock_kernels.len() == 3
                && spec.resblock_dilations.len() == 3
                && spec.resblock_dilations.iter().all(|d| d.len() == 3),
            "unexpected BigVGAN resblock layout: kernels={:?} dilations={:?}",
            spec.resblock_kernels,
            spec.resblock_dilations
        );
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
        ensure!(
            latent_frames > 0,
            "audio VAE latent_frames must be positive"
        );
        let expected_in = STEREO_BATCH
            .checked_mul(self.spec.latent_channels)
            .and_then(|n| n.checked_mul(latent_frames))
            .context("audio VAE input length overflow")?;
        ensure!(
            denorm_ncl.len() == expected_in,
            "audio VAE input len {} != expected {expected_in}",
            denorm_ncl.len()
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
        let sem = HostSemantics::ImmutableOnlyDuringCall;
        let x_in = dev.upload_f32(
            denorm_ncl,
            &[
                STEREO_BATCH as i64,
                self.spec.latent_channels as i64,
                latent_frames as i64,
            ],
            sem,
        )?;
        let pre_out_bytes = STEREO_BATCH * self.spec.decoder_dim * latent_frames * 4;
        let mut cur = chain
            .pre
            .execute(
                &[
                    &x_in,
                    &self.weights.dec_in_w,
                    &self.weights.dec_in_b,
                    &self.weights.conv_pre_w,
                    &self.weights.conv_pre_b,
                ],
                &[pre_out_bytes],
            )?
            .pop()
            .context("audio_vae_pre returned zero outputs")?;
        drop(x_in);

        let mut cur_ch = self.spec.decoder_dim;
        let mut cur_len = latent_frames;
        for (i, (&rate, (level_exec, level_w))) in self
            .spec
            .decoder_rates
            .iter()
            .zip(chain.levels.iter().zip(&self.weights.levels))
            .enumerate()
        {
            cur_ch /= 2;
            cur_len = cur_len
                .checked_mul(rate)
                .context("audio VAE upsampled length overflow")?;
            let out_bytes = STEREO_BATCH * cur_ch * cur_len * 4;
            let mut args: Vec<&TpuBuffer> = Vec::with_capacity(51);
            args.push(&cur);
            args.push(&level_w.up_w);
            args.push(&level_w.up_b);
            for rb in &level_w.resblocks {
                for wb in &rb.conv_w_b {
                    args.push(wb);
                }
                args.push(&rb.alpha);
                args.push(&rb.beta);
                args.push(&rb.up_f);
                args.push(&rb.dn_f);
            }
            let next = level_exec
                .execute(&args, &[out_bytes])
                .with_context(|| format!("execute audio VAE level {i}"))?
                .pop()
                .context("audio_vae_level returned zero outputs")?;
            cur = next;
        }

        let samples_per_channel = cur_len;
        let pcm_bytes = STEREO_BATCH * samples_per_channel * 4;
        let pcm_buf = chain
            .post
            .execute(
                &[
                    &cur,
                    &self.weights.post_alpha,
                    &self.weights.post_beta,
                    &self.weights.post_up_f,
                    &self.weights.post_dn_f,
                    &self.weights.conv_post_w,
                ],
                &[pcm_bytes],
            )?
            .pop()
            .context("audio_vae_post returned zero outputs")?;
        drop(cur);
        let pcm = pcm_buf.download_f32()?;
        drop(pcm_buf);
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1e3;

        ensure!(
            pcm.len() == STEREO_BATCH * samples_per_channel,
            "audio VAE PCM length {} != {}",
            pcm.len(),
            STEREO_BATCH * samples_per_channel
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
                samples_per_channel,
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

/// One-shot stereo audio decode on an open [`TpuDevice`] with full HBM release accounting.
pub fn audio_decode_with_device(
    dev: &TpuDevice,
    model: &Path,
    denorm_ncl: &[f32],
    latent_frames: usize,
) -> Result<(Vec<f32>, AudioVaeDecodeReport)> {
    let t0 = Instant::now();
    let hbm_before_bytes = dev.memory_stats()?.bytes_in_use;
    let mut vae = TpuAudioVae::load(dev, model)?;
    let (pcm, mut report) = vae.decode(dev, denorm_ncl, latent_frames)?;
    drop(vae);
    report.hbm_before_bytes = hbm_before_bytes;
    report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    report.elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((pcm, report))
}

fn compile_audio_chain(
    dev: &TpuDevice,
    spec: &AudioVaeSpec,
    latent_frames: usize,
    #[cfg(test)] alias_free: bool,
) -> Result<CompiledAudioChain> {
    let pre = dev.compile_mlir(&emit_h3_audio_vae_pre(
        STEREO_BATCH,
        spec.latent_channels,
        spec.latent_dim,
        spec.decoder_dim,
        latent_frames,
    )?)?;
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
    for dil in &spec.resblock_dilations {
        ensure!(
            dil.as_slice() == rd,
            "resblock dilation mismatch across branches: {dil:?} != {rd:?}"
        );
    }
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
        let mut bytes = 0u64;
        let sem = HostSemantics::ImmutableOnlyDuringCall;

        let mut upload_f32_counted = |data: &[f32], dims: &[i64]| -> Result<TpuBuffer> {
            bytes += (data.len() * 4) as u64;
            dev.upload_f32(data, dims, sem)
        };

        let dec_in_w_data = read_f32_tensor(
            ckpt,
            "dec_in_proj.weight",
            &[spec.latent_dim, spec.latent_channels, 1],
        )?;
        let dec_in_w = upload_f32_counted(
            &dec_in_w_data,
            &[spec.latent_dim as i64, spec.latent_channels as i64, 1],
        )?;
        let dec_in_b_data = read_f32_tensor(ckpt, "dec_in_proj.bias", &[spec.latent_dim])?;
        let dec_in_b = upload_f32_counted(&dec_in_b_data, &[spec.latent_dim as i64])?;

        let conv_pre_w_data = read_folded_weight_norm(
            ckpt,
            "decoder.conv_pre",
            [spec.decoder_dim, spec.latent_dim, 7],
        )?;
        let conv_pre_w = upload_f32_counted(
            &conv_pre_w_data,
            &[spec.decoder_dim as i64, spec.latent_dim as i64, 7],
        )?;
        let conv_pre_b_data = read_f32_tensor(ckpt, "decoder.conv_pre.bias", &[spec.decoder_dim])?;
        let conv_pre_b = upload_f32_counted(&conv_pre_b_data, &[spec.decoder_dim as i64])?;

        let mut levels = Vec::with_capacity(spec.decoder_kernels.len());
        let mut channels = spec.decoder_dim;
        for (i, &up_kernel) in spec.decoder_kernels.iter().enumerate() {
            let half = channels / 2;
            let up_base = format!("decoder.ups.{i}.0");
            let up_w_data = read_folded_weight_norm(ckpt, &up_base, [channels, half, up_kernel])?;
            let up_w = upload_f32_counted(
                &up_w_data,
                &[channels as i64, half as i64, up_kernel as i64],
            )?;
            let up_b_data = read_f32_tensor(ckpt, &format!("{up_base}.bias"), &[half])?;
            let up_b = upload_f32_counted(&up_b_data, &[half as i64])?;
            channels = half;

            let mut rb_vec = Vec::with_capacity(3);
            for (r, &rk) in spec.resblock_kernels.iter().enumerate() {
                let block = format!("decoder.resblocks.{}", i * 3 + r);
                let mut conv_w_b = Vec::with_capacity(12);
                for j in 0..3 {
                    for conv_kind in ["convs1", "convs2"] {
                        let base = format!("{block}.{conv_kind}.{j}");
                        let w_data =
                            read_folded_weight_norm(ckpt, &base, [channels, channels, rk])?;
                        let w_buf = upload_f32_counted(
                            &w_data,
                            &[channels as i64, channels as i64, rk as i64],
                        )?;
                        let b_data = read_f32_tensor(ckpt, &format!("{base}.bias"), &[channels])?;
                        let b_buf = upload_f32_counted(&b_data, &[channels as i64])?;
                        conv_w_b.push(w_buf);
                        conv_w_b.push(b_buf);
                    }
                }
                let mut alpha_stack = Vec::with_capacity(6 * channels);
                let mut beta_stack = Vec::with_capacity(6 * channels);
                let mut up_f_stack = Vec::with_capacity(6 * AUDIO_RESAMPLE_TAPS);
                let mut dn_f_stack = Vec::with_capacity(6 * AUDIO_RESAMPLE_TAPS);
                for m in 0..6 {
                    let act = format!("{block}.activations.{m}");
                    alpha_stack.extend(read_f32_tensor(
                        ckpt,
                        &format!("{act}.act.alpha"),
                        &[channels],
                    )?);
                    beta_stack.extend(read_f32_tensor(
                        ckpt,
                        &format!("{act}.act.beta"),
                        &[channels],
                    )?);
                    up_f_stack.extend(read_f32_tensor(
                        ckpt,
                        &format!("{act}.upsample.filter"),
                        &[1, 1, AUDIO_RESAMPLE_TAPS],
                    )?);
                    dn_f_stack.extend(read_f32_tensor(
                        ckpt,
                        &format!("{act}.downsample.lowpass.filter"),
                        &[1, 1, AUDIO_RESAMPLE_TAPS],
                    )?);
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

        let post_alpha = upload_f32_counted(
            &read_f32_tensor(ckpt, "decoder.activation_post.act.alpha", &[channels])?,
            &[channels as i64],
        )?;
        let post_beta = upload_f32_counted(
            &read_f32_tensor(ckpt, "decoder.activation_post.act.beta", &[channels])?,
            &[channels as i64],
        )?;
        let post_up_f = upload_f32_counted(
            &read_f32_tensor(
                ckpt,
                "decoder.activation_post.upsample.filter",
                &[1, 1, AUDIO_RESAMPLE_TAPS],
            )?,
            &[AUDIO_RESAMPLE_TAPS as i64],
        )?;
        let post_dn_f = upload_f32_counted(
            &read_f32_tensor(
                ckpt,
                "decoder.activation_post.downsample.lowpass.filter",
                &[1, 1, AUDIO_RESAMPLE_TAPS],
            )?,
            &[AUDIO_RESAMPLE_TAPS as i64],
        )?;
        let conv_post_w_data =
            read_folded_weight_norm(ckpt, "decoder.conv_post", [1, channels, 7])?;
        let conv_post_w = upload_f32_counted(&conv_post_w_data, &[1, channels as i64, 7])?;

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

fn read_f32_tensor(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let view = ckpt.tensor(name)?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == expected_shape,
        "{name} dtype/shape mismatch: {:?} {:?} != F32 {:?}",
        view.dtype(),
        view.shape(),
        expected_shape
    );
    let data = view.data();
    let expected_elems: usize = expected_shape.iter().product();
    ensure!(
        data.len() == expected_elems * 4,
        "{name} byte len {} != {}",
        data.len(),
        expected_elems * 4
    );
    let mut out = Vec::with_capacity(expected_elems);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "{name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

fn read_folded_weight_norm(
    ckpt: &MappedCheckpoint,
    base: &str,
    v_shape: [usize; 3],
) -> Result<Vec<f32>> {
    let g = read_f32_tensor(ckpt, &format!("{base}.weight_g"), &[v_shape[0], 1, 1])?;
    let v = read_f32_tensor(ckpt, &format!("{base}.weight_v"), &v_shape)?;
    fold_weight_norm_f32(base, &g, &v, v_shape[0], v_shape[1] * v_shape[2])
}

/// Folds PyTorch `weight_norm` along dim 0: `out[r, i] = g[r] * v[r, i] / ||v[r, :]||_2`.
pub(crate) fn fold_weight_norm_f32(
    name: &str,
    g: &[f32],
    v: &[f32],
    rows: usize,
    rest: usize,
) -> Result<Vec<f32>> {
    ensure!(
        g.len() == rows && v.len() == rows * rest && rest > 0,
        "weight_norm shape mismatch for {name}: g={} v={} rows={rows} rest={rest}",
        g.len(),
        v.len()
    );
    let mut out = vec![0.0_f32; v.len()];
    for (r, ((&g_val, row_v), row_out)) in g
        .iter()
        .zip(v.chunks_exact(rest))
        .zip(out.chunks_exact_mut(rest))
        .enumerate()
    {
        let norm_sq: f64 = row_v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let norm = norm_sq.sqrt();
        ensure!(
            norm.is_finite() && norm > 0.0,
            "weight_norm {name} row {r} has invalid norm {norm}"
        );
        let scale = f64::from(g_val) / norm;
        for (dst, &src) in row_out.iter_mut().zip(row_v) {
            let val = (f64::from(src) * scale) as f32;
            ensure!(val.is_finite(), "weight_norm {name} row {r} overflowed f32");
            *dst = val;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_weight_norm_scales_dim0_rows_and_rejects_zero_norm() -> Result<()> {
        let g = [6.0_f32, 10.0];
        let v = [3.0_f32, 4.0, 0.0, 0.0, 0.0, 5.0];
        let folded = fold_weight_norm_f32("test", &g, &v, 2, 3)?;
        assert!((folded[0] - 3.6).abs() < 1e-6);
        assert!((folded[1] - 4.8).abs() < 1e-6);
        assert_eq!(folded[2], 0.0);
        assert_eq!(folded[3], 0.0);
        assert_eq!(folded[4], 0.0);
        assert!((folded[5] - 10.0).abs() < 1e-6);

        // Zero-norm row must fail rather than producing NaN/Inf.
        assert!(fold_weight_norm_f32("zero", &[1.0], &[0.0, 0.0], 1, 2).is_err());
        Ok(())
    }
}
