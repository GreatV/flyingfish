//! MiniMax-H3 image/video VAEs: tiled ViT decoders and the causal CNN keyframe encoder.
use super::{
    DenseTier, Element, EntryReader, FillCast, Fp16StoreBatch, H3Budget, OwnedRead,
    ResidentRingSpec, Source, pointer, resident_ring_floor_bytes, rows_view,
};
use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::spans_disjoint;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Score;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::weights::DenseStreaming;
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceRepr,
    LaunchConfig, PushKernelArg,
};
use crate::format::checkpoint::MappedCheckpoint;
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use crate::models::minimax_h3::DecodePlan;
use crate::models::minimax_h3::VAE_PIXEL_MEAN;
use crate::models::minimax_h3::VAE_PIXEL_STD;
use crate::models::minimax_h3::VAE_TILE;
use crate::models::minimax_h3::VaeSpec;
use crate::models::minimax_h3::VaeTiles;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{path::Path, sync::Arc};

mod encoder;
mod hoist;
mod image;
mod load;
mod video;

#[cfg(all(feature = "cuda", test))]
use encoder::publish_tap_buffers;
use encoder::rotary_table;
pub(crate) use encoder::{EncodeWork, KeyframeEncoder};
#[cfg(test)]
use encoder::{
    charge_keyframe_encoder, output_extent, pack_spatial_taps, single_frame_weight, spatial_taps,
    tap_chunk_rows, tap_pad_elements,
};
pub(super) use hoist::hoist_fits;
#[cfg(test)]
use hoist::video_weight_plan;
pub(super) use hoist::{VaeHoist, hoist_video_vae};
pub(crate) use image::planar_f32_to_rgb_u8;
use image::{DECODER_RESIDENT_BLOCK_WEIGHT, decoder_layer_names};
#[cfg(test)]
use image::{DecoderRows, ImageDecoder, ImageRows, image_encode_future, image_encode_shape};
pub(super) use image::{
    ImageDecodeStage, ImageEncodeSetup, ImageEncodeStage, decode_image_device, decoder_layer_sizes,
    decoder_preload_ring_bytes, encode_image_device, image_vae_manifest,
};
pub(super) use load::decoder_weight_bytes;
use load::{DecoderWeightLoad, decoder_cast, decoder_tensor_bytes, fp16_store};

impl<T: DeviceRepr + Copy> Linear<T> {
    fn load(
        load: &mut impl FnMut(&str, usize) -> Result<Tensor<T, 1>>,
        base: &str,
        out: usize,
        input: usize,
    ) -> Result<Self> {
        Ok(Self {
            weight: {
                let data = load(&format!("{base}.weight"), out * input)?;
                unsafe {
                    Tensor::new(
                        data.ptr,
                        [out as u32, input as u32],
                        [input as u64, 1],
                        data.span_bytes,
                    )?
                }
            },
            bias: load(&format!("{base}.bias"), out)?,
        })
    }
}

struct Linear<T> {
    weight: Tensor<T, 2>,
    bias: Tensor<T, 1>,
}

struct DecoderBlock<T> {
    q: Linear<T>,
    k: Linear<T>,
    v: Linear<T>,
    out: Linear<T>,
    ff_in: Linear<T>,
    ff_out: Linear<T>,
    norm1: Tensor<f32, 1>,
    norm2: Tensor<f32, 1>,
    scale1: Tensor<f32, 1>,
    scale2: Tensor<f32, 1>,
}

struct VaeKernels {
    video_stitch: CudaFunction,
    latent_rows: CudaFunction,
    rgb: CudaFunction,
    stitch: CudaFunction,
    append: CudaFunction,
    rms: CudaFunction,
    head_pack: CudaFunction,
    norm_out: CudaFunction,
    residual: CudaFunction,
    residual_rms: CudaFunction,
    patches: CudaFunction,
    swiglu: CudaFunction,
    #[cfg(feature = "rocm")]
    swiglu_padded: CudaFunction,
    vision: Arc<CudaModule>,
    common: Arc<CudaModule>,
    act: Arc<CudaModule>,
    fp16_store: bool,
}

pub(crate) struct VideoDecoder {
    spec: VaeSpec,
    post_quant: Linear<bf16>,
    proj_in: Linear<bf16>,
    registers: Tensor<bf16, 1>,
    norm_out: (Tensor<f32, 1>, Tensor<f32, 1>),
    proj_out: Linear<bf16>,
    blocks: Vec<DecoderBlock<bf16>>,
    tier: Option<std::cell::RefCell<DenseTier>>,
    _weights: Vec<CudaSlice<u8>>,
    kernels: VaeKernels,
    #[cfg(test)]
    prefix_only: bool,
}

impl Linear<bf16> {
    fn bind(&self, blas: &mut Blas, rows: usize) -> Result<()> {
        blas.prepare_biased(
            u32::try_from(rows)?,
            self.weight.shape[0],
            self.weight.shape[1],
            self.bias,
            LinearBiasMode::BeforeOutputRound,
        )
    }

    fn apply(&self, blas: &Blas, x: Tensor<bf16, 2>, y: Tensor<bf16, 2>) -> Result<()> {
        blas.linear_biased(
            self.weight,
            self.bias,
            x,
            &mut TensorMut(y),
            LinearBiasMode::BeforeOutputRound,
        )
    }
}

/// BF16 raw tile storage for one video clip.
pub(crate) fn decode_bytes(spec: &VaeSpec, tiles: &VaeTiles) -> Result<usize> {
    let latents = spec
        .chunk_latents()
        .checked_add(spec.overlap_latents())
        .context("video stitch latent extent overflow")?;
    [
        latents,
        spec.temporal_ratio,
        spec.out_channels,
        tiles.rows.0.len(),
        tiles.cols.0.len(),
        tiles.height,
        tiles.width,
        size_of::<bf16>(),
    ]
    .into_iter()
    .try_fold(1usize, |n, d| {
        n.checked_mul(d)
            .context("video stitch raw byte extent overflow")
    })
}

struct VideoStitch {
    grid: [u32; 2],
    tile: [u32; 2],
    canvas: [u32; 2],
    planes: u32,
    clip: u32,
    pre: u32,
    kept: u32,
    tail: u32,
    frames: u32,
    raw_words: usize,
    output_words: usize,
    clip_words: usize,
}

impl VideoStitch {
    fn new(spec: &VaeSpec, tiles: &VaeTiles, [h, w]: [usize; 2], plan: DecodePlan) -> Result<Self> {
        let raw_words = decode_bytes(spec, tiles)? / size_of::<bf16>();
        let pixels = h.checked_mul(w).context("video stitch canvas overflow")?;
        let clip = (spec.chunk_latents() + spec.overlap_latents()) * spec.temporal_ratio;
        let pre = spec.frame_pre_padding();
        let kept = (spec.chunk_latents() * spec.temporal_ratio)
            .checked_sub(pre)
            .context("video stitch pre-padding exceeds lead")?;
        let tail = if spec.token_drop == 0 {
            0
        } else {
            spec.frame_overlap()
        };
        ensure!(
            pixels > 0
                && raw_words > 0
                && kept > 0
                && tail <= kept
                && plan.pad == 0
                && plan
                    .chunks
                    .checked_mul(kept)
                    .and_then(|n| n.checked_add(tail))
                    == Some(plan.frames),
            "invalid video stitch frame layout"
        );
        let planes = spec.out_channels * clip;
        let clip_words = pixels
            .checked_mul(planes)
            .context("video stitch clip extent overflow")?;
        let output_words = pixels
            .checked_mul(spec.out_channels)
            .and_then(|n| n.checked_mul(plan.frames))
            .context("video stitch output extent overflow")?;
        Ok(Self {
            grid: [
                tiles.rows.0.len().try_into()?,
                tiles.cols.0.len().try_into()?,
            ],
            tile: [tiles.height.try_into()?, tiles.width.try_into()?],
            canvas: [h.try_into()?, w.try_into()?],
            planes: planes.try_into()?,
            clip: clip.try_into()?,
            pre: pre.try_into()?,
            kept: kept.try_into()?,
            tail: tail.try_into()?,
            frames: plan.frames.try_into()?,
            raw_words,
            output_words,
            clip_words,
        })
    }

    fn launch(
        &self,
        s: &Arc<CudaStream>,
        kernel: &CudaFunction,
        raw: &CudaSlice<bf16>,
        grid: &CudaSlice<u32>,
        out: &mut impl DevicePtrMut<bf16>,
        chunk: usize,
    ) -> Result<()> {
        let dst = u32::try_from(chunk)?
            .checked_mul(self.kept)
            .context("video stitch frame offset overflow")?;
        ensure!(
            u64::from(dst) + u64::from(self.kept) + u64::from(self.tail) <= u64::from(self.frames)
                && out.len() == self.output_words
                && raw.len() == self.raw_words
                && grid.len() == 2 * (self.grid[0] as usize + self.grid[1] as usize) - 2,
            "video stitch binding extent mismatch"
        );
        let (target, _hold) = out.device_ptr_mut(s);
        unsafe {
            s.launch_builder(kernel)
                .arg(raw)
                .arg(&target)
                .arg(grid)
                .arg(&self.grid[0])
                .arg(&self.grid[1])
                .arg(&self.planes)
                .arg(&self.tile[0])
                .arg(&self.tile[1])
                .arg(&self.canvas[0])
                .arg(&self.canvas[1])
                .arg(&self.clip)
                .arg(&self.pre)
                .arg(&self.kept)
                .arg(&self.tail)
                .arg(&dst)
                .arg(&self.frames)
                .launch(ops::grid(self.clip_words.div_ceil(256).min(65535), 256))?;
        }
        Ok(())
    }
}

/// A device latent video `[latent_channels, frames, height, width]` BF16.
pub(crate) struct LatentVideo<'a> {
    pub data: &'a CudaSlice<bf16>,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::backend::gpu::models::minimax_h3) struct TilePad {
    pub(in crate::backend::gpu::models::minimax_h3) ffn_down: bool,
    pub(in crate::backend::gpu::models::minimax_h3) norm_2d: bool,
}

impl TilePad {
    pub(in crate::backend::gpu::models::minimax_h3) const NONE: Self = Self {
        ffn_down: false,
        norm_2d: false,
    };

    pub(in crate::backend::gpu::models::minimax_h3) fn eligibility(
        blas: &Blas,
        spec: &VaeSpec,
        tile: (usize, usize, usize),
    ) -> Result<(bool, bool)> {
        let tokens = tile.0 * tile.1 * tile.2 + spec.registers + 1;
        let (dim, ffn) = (spec.dim, spec.ffn);
        for (output, input) in [(dim, dim), (2 * ffn, dim), (dim, ffn)] {
            blas.bind_biased_invariant_family(
                tokens,
                output,
                input,
                LinearBiasMode::BeforeOutputRound,
            )?;
        }
        Ok((
            blas.pad_biased_input(tokens, dim, dim) && blas.pad_biased_input(tokens, 2 * ffn, dim),
            blas.pad_biased_input(tokens, dim, ffn),
        ))
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn derive(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots, page, rgb_bytes): (usize, usize, usize, usize),
        budget: usize,
        (can_pad_dim, can_pad_ffn): (bool, bool),
    ) -> Result<(Self, &'static str)> {
        let norm_2d = can_pad_dim && spec.dim + 128 <= spec.ffn;
        let base = Self {
            ffn_down: false,
            norm_2d,
        };
        if !can_pad_ffn {
            return Ok((base, if norm_2d { "padded" } else { "ineligible" }));
        }
        let full = Self {
            ffn_down: true,
            norm_2d,
        };
        if TileWork::charged_bytes(spec, shape, batch, slots, page, rgb_bytes, full)? <= budget {
            Ok((full, "padded"))
        } else {
            Ok((base, "budget_insufficient"))
        }
    }
}

pub(crate) struct TileWork {
    rope: CudaSlice<f32>,
    x: CudaSlice<f32>,
    norm: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    ff: CudaSlice<bf16>,
    gated: CudaSlice<bf16>,
    latent: CudaSlice<bf16>,
    latent_q: CudaSlice<bf16>,
    patch_rows: CudaSlice<bf16>,
    attention: Vec<(usize, Flash)>,
    frames: usize,
    height: usize,
    width: usize,
    patches: usize,
    tokens: usize,
    batch: usize,
    pad: TilePad,
    spec: VaeSpec,
}

impl TileWork {
    pub(crate) fn batch_bytes(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        batch: usize,
        slots: usize,
    ) -> Result<usize> {
        Self::charged_bytes(spec, shape, batch, slots, 1, 0, TilePad::NONE)
    }

    pub(super) fn charged_bytes(
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        batch: usize,
        slots: usize,
        page: usize,
        rgb_bytes: usize,
        pad: TilePad,
    ) -> Result<usize> {
        ensure!(page > 0, "invalid video allocation page");
        ensure!(batch > 0 && batch <= slots, "invalid video tile batch");
        let (f, h, w) = shape;
        ensure!(f > 0 && h > 0 && w > 0, "empty video tile");
        let p = (f as u128)
            .checked_mul(h as u128)
            .and_then(|n| n.checked_mul(w as u128))
            .context("video tile overflow")?;
        ensure!(
            p <= u32::MAX as u128,
            "video patch count exceeds layout capacity"
        );
        let t = p + spec.registers as u128 + 1;
        let rows = batch as u128 * t;
        let dim = rows * spec.dim as u128;
        let ffn = rows * spec.ffn as u128;
        let gated = rows * (spec.ffn as u128 + 128 * u128::from(pad.ffn_down));
        let latent = 2 * batch as u128 * p * spec.latent_channels as u128;
        let charge = |n: u128| n.div_ceil(page as u128) * page as u128;
        let attention = [batch, slots % batch]
            .into_iter()
            .filter(|&n| n != 0)
            .map(|n| charge(4 * n as u128 * t * spec.heads as u128) + charge(4 * (n as u128 + 1)))
            .sum::<u128>();
        Ok(usize::try_from(
            charge(4 * t * spec.rope_dims as u128)
                + charge(4 * dim)
                + 6 * charge(2 * dim)
                + charge((4 * ffn).max(2 * rgb_bytes.div_ceil(2) as u128))
                + charge(2 * gated)
                + 2 * charge(latent)
                + charge(2 * rows * spec.patch_width() as u128)
                + attention,
        )?)
    }

    pub(crate) fn bytes(spec: &VaeSpec, shape: (usize, usize, usize)) -> usize {
        Self::batch_bytes(spec, shape, 1, 1).expect("validated video tile extent")
    }

    #[cfg(test)]
    pub(crate) fn new(
        s: &Arc<CudaStream>,
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots): (usize, usize),
    ) -> Result<Self> {
        Self::with_output(s, spec, shape, (batch, slots), (3, 0), TilePad::NONE)
    }

    pub(super) fn with_output(
        s: &Arc<CudaStream>,
        spec: &VaeSpec,
        shape: (usize, usize, usize),
        (batch, slots): (usize, usize),
        (axes, rgb_bytes): (usize, usize),
        pad: TilePad,
    ) -> Result<Self> {
        ensure!(
            !pad.norm_2d || spec.dim + 128 <= spec.ffn,
            "padded video norm exceeds gated scratch"
        );
        let bytes = Self::charged_bytes(spec, shape, batch, slots, 1, rgb_bytes, pad)?;
        let (frames, height, width) = shape;
        let patches = frames * height * width;
        let tokens = patches + spec.registers + 1;
        let rows = batch * tokens;
        let n = rows * spec.dim;
        let gated_stride = spec.ffn + 128 * usize::from(pad.ffn_down);
        let latent = batch * patches * spec.latent_channels;
        let alloc = |elements| unsafe { s.alloc::<bf16>(elements) };
        let mut attention = Vec::with_capacity(2);
        for active in [batch, slots % batch].into_iter().filter(|&n| n > 0) {
            let rows = active * tokens;
            let score = Score::from_tokens(1.0 / (spec.head_dim as f32).sqrt(), None)?;
            let mut flash = Flash::new_with_score(
                s.clone(),
                rows,
                spec.heads,
                spec.heads,
                spec.head_dim,
                score,
                rows,
            )?;
            let offsets = (0..=active)
                .map(|tile| u32::try_from(tile * tokens))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            flash.bind_bf16_windows(&offsets, axes == 3)?;
            attention.push((active, flash));
        }
        let work = Self {
            rope: s.clone_htod(&rotary_table(spec, shape, axes, |x| x))?,
            x: unsafe { s.alloc::<f32>(n)? },
            norm: alloc(n)?,
            o: alloc(n)?,
            q: alloc(n)?,
            k: alloc(n)?,
            v: alloc(n)?,
            attn: alloc(n)?,
            ff: alloc((rows * 2 * spec.ffn).max(rgb_bytes.div_ceil(2)))?,
            gated: alloc(rows * gated_stride)?,
            latent: alloc(latent)?,
            latent_q: alloc(latent)?,
            patch_rows: alloc(rows * spec.patch_width())?,
            attention,
            frames,
            height,
            width,
            patches,
            tokens,
            batch,
            pad,
            spec: spec.clone(),
        };
        ensure!(
            work.allocated_bytes() == bytes,
            "video work differs from counted plan"
        );
        Ok(work)
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) fn rgb_output(
        &mut self,
        bytes: usize,
    ) -> Result<crate::backend::gpu::CudaViewMut<'_, u8>> {
        // The final projection and all previous FFN reads precede RGB conversion on this stream.
        unsafe { self.ff.transmute_mut(bytes) }.context("decoder FFN storage is too small for RGB")
    }

    fn allocated_bytes(&self) -> usize {
        4 * (self.rope.len() + self.x.len())
            + 2 * [
                &self.norm,
                &self.o,
                &self.q,
                &self.k,
                &self.v,
                &self.attn,
                &self.ff,
                &self.gated,
                &self.latent,
                &self.latent_q,
                &self.patch_rows,
            ]
            .iter()
            .map(|v| v.len())
            .sum::<usize>()
            + self
                .attention
                .iter()
                .map(|(n, _)| 4 * (n * self.tokens * self.spec.heads + n + 1))
                .sum::<usize>()
    }

    fn pixels(&self) -> usize {
        self.spec.out_channels
            * self.frames
            * self.spec.temporal_ratio
            * self.height
            * self.spec.spatial_ratio
            * self.width
            * self.spec.spatial_ratio
    }
}
#[cfg(all(test, feature = "cuda"))]
use tests::*;

#[cfg(test)]
pub(in crate::backend::gpu) mod tests;
