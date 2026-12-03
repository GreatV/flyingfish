//! Model-independent mHC runtime: the stream and pre-mix row state, the
//! setup-bound execution semantics and the Hc stage execution of the frozen
//! nine-stage layer program (model.py Block; modeling_glm5_next.py; mHC
//! arXiv 2512.24880).
use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout, view};
use crate::backend::cuda::mhc::{
    HcCombOrientation, HcFnDtype, HcFnW, HcMixes, HcParams, HcRounding, HcUpdate, HcWeights,
    MhcOps, mix_rows, validate_params,
};
use crate::backend::cuda::ops::flat;
use crate::backend::cuda::{copy, cubin};
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg,
};
use crate::model::{HcPrePolicy, HcPreSource, HcSublayer};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{mem::size_of, sync::Arc};

/// Setup-bound mHC execution semantics, derived from the model spec once at
/// binding time and fixed for the runtime's lifetime.
#[derive(Clone, Copy, Debug)]
pub struct HcBinding {
    /// Mixer parameters: mult, hidden, iters, eps, norm_eps.
    pub params: HcParams,
    /// Pre-mix source of each HcPre stage.
    pub policy: HcPrePolicy,
    /// Update coefficient rounding.
    pub rounding: HcRounding,
    /// Update comb application orientation.
    pub orientation: HcCombOrientation,
    /// fn projection storage dtype.
    pub fn_dtype: HcFnDtype,
}

pub fn glm_binding(spec: &crate::model_spec::ModelSpec) -> Result<HcBinding> {
    let config = spec
        .glm5_next
        .as_ref()
        .context("GLM configuration missing")?;
    Ok(HcBinding {
        params: HcParams {
            mult: config.hc_mult,
            hidden: spec.hidden,
            iters: config.hc_sinkhorn_iters,
            eps: config.hc_eps,
            norm_eps: spec.rms_eps,
        },
        policy: crate::model::hc_pre_policy(spec.architecture)?,
        rounding: HcRounding::PostCombBf16,
        orientation: HcCombOrientation::Transposed,
        fn_dtype: HcFnDtype::Bf16,
    })
}

/// Owned device weight bytes of one mHC sublayer instance: fn in the bound
/// dtype, base and scale F32; the audited manifest F32/BF16 path
/// (`Loader::load_bytes`) uploads them byte-exact.
pub struct HcSublayerWeights {
    pub fn_w: CudaSlice<u8>,
    pub base: CudaSlice<u8>,
    pub scale: CudaSlice<u8>,
}

/// mHC weights of one backbone layer: the attention and FFN instances.
pub struct HcLayerWeights {
    pub attn: HcSublayerWeights,
    pub ffn: HcSublayerWeights,
}

pub struct HcRuntime {
    pair: StreamPair,
    ops: MhcOps,
    embed_streams: CudaFunction,
    pub(crate) binding: HcBinding,
    weights: Vec<Option<HcLayerWeights>>,
    rows: usize,
    /// `[rows, mult*hidden]` bf16, dense `[rows, mult, hidden]` per row.
    pub(crate) stream: CudaSlice<bf16>,
    stream_next: CudaSlice<bf16>,
    /// `[rows, mult]` f32 pre-mix carried across layers; bound when the
    /// attention HcPre collapses with `HcPreSource::Carried`.
    pub(crate) carry: Option<CudaSlice<f32>>,
    /// `[rows, mult]` f32 attention pre of the current layer; bound when the
    /// FFN HcPre collapses with `HcPreSource::AttentionOwn`.
    pub(crate) attn_pre: Option<CudaSlice<f32>>,
    /// `[rows, mult]` f32 pre mixer output of the in-flight sublayer.
    pub(crate) mix_pre: CudaSlice<f32>,
    /// `[rows, mult]` f32 uniform coefficients for the final stream mean.
    head_pre: CudaSlice<f32>,
    /// `[rows, mult]` f32 post mixer output of the in-flight sublayer.
    pub(crate) mix_post: CudaSlice<f32>,
    /// `[rows, mult*mult]` f32 combination matrix, rows indexed `[j=out, k=in]`.
    pub(crate) mix_comb: CudaSlice<f32>,
    mix_partials: Option<CudaSlice<f32>>,
    mix_f32: Option<CudaSlice<f32>>,
    /// `[rows, mult]` f32 constant one-hot on copy 0: the carried pre-mix of
    /// the first layer of a forward; bound with the carry.
    one_hot: Option<CudaSlice<f32>>,
}

#[derive(Clone, Copy)]
enum StreamPair {
    Standalone,
    Attention,
    Ffn(usize),
}

#[cfg(feature = "cuda")]
pub(crate) struct HcCheckpoint {
    stream: CudaSlice<bf16>,
    mixes: Vec<CudaSlice<f32>>,
    rows: usize,
}

#[cfg(feature = "cuda")]
impl HcCheckpoint {
    pub(crate) fn bytes(&self) -> usize {
        self.stream.len() * 2 + self.mixes.iter().map(|v| v.len() * 4).sum::<usize>()
    }
}

/// Dense view over one owned weight-byte allocation.
fn weights_view<T: Copy, const R: usize>(
    bytes: &CudaSlice<u8>,
    s: &Arc<CudaStream>,
    shape: [u32; R],
    name: &str,
) -> Result<Tensor<T, R>> {
    let (stride, count) = dense_layout(shape)?;
    let span = count
        .checked_mul(size_of::<T>() as u64)
        .context("mHC weight byte count overflow")?;
    ensure!(
        u64::try_from(bytes.len())? == span,
        "mHC {name} allocation holds {} bytes; shape {shape:?} needs {span}",
        bytes.len()
    );
    let (ptr, _) = bytes.device_ptr(s);
    unsafe { Tensor::new(ptr, shape, stride, span) }
}

/// Constant one-hot pre-mix device buffer: 1.0 on copy 0 of every row.
fn alloc_one_hot(s: &Arc<CudaStream>, rows: usize, mult: usize) -> Result<CudaSlice<f32>> {
    let mut one_hot = vec![0.0f32; rows * mult];
    for row in one_hot.chunks_mut(mult) {
        row[0] = 1.0;
    }
    let buffer = s.clone_htod(&one_hot)?;
    Ok(buffer)
}

struct HcCapacities {
    basis: u32,
    fn_cols: u32,
    stream: usize,
    mix: usize,
    comb: usize,
    partials: usize,
}

fn checked_byte_extent<T>(elements: usize, name: &str) -> Result<()> {
    ensure!(
        elements
            .checked_mul(size_of::<T>())
            .is_some_and(|bytes| bytes <= isize::MAX as usize),
        "mHC {name} byte capacity overflow for {elements} elements"
    );
    Ok(())
}

fn checked_capacity(params: &HcParams, rows: usize) -> Result<HcCapacities> {
    ensure!(
        rows > 0 && rows <= i32::MAX as usize,
        "mHC rows {rows} must be in 1..={}",
        i32::MAX
    );
    ensure!(
        params.mult >= 2 && params.mult <= i32::MAX as u32,
        "mHC mult {} must be in 2..={}",
        params.mult,
        i32::MAX
    );
    ensure!(
        params.hidden > 0 && params.hidden <= i32::MAX as u32,
        "mHC hidden {} must be in 1..={}",
        params.hidden,
        i32::MAX
    );
    let fn_cols = params
        .mult
        .checked_mul(params.hidden)
        .filter(|&n| n <= i32::MAX as u32)
        .context("mHC mult*hidden exceeds i32")?;
    let basis_u64 = mix_rows(params.mult);
    let partials_cols_u64 = basis_u64
        .checked_add(1)
        .filter(|&n| n <= i32::MAX as u64)
        .context("mHC basis rows exceed i32")?;
    let basis = u32::try_from(basis_u64).context("mHC basis rows exceed u32")?;
    let partials_cols =
        usize::try_from(partials_cols_u64).context("mHC partials width overflow")?;
    let mult = params.mult as usize;
    let stream = rows
        .checked_mul(fn_cols as usize)
        .context("mHC stream capacity overflow")?;
    let mix = rows
        .checked_mul(mult)
        .context("mHC mix capacity overflow")?;
    let comb = mix
        .checked_mul(mult)
        .context("mHC comb capacity overflow")?;
    let partials = rows
        .checked_mul(partials_cols)
        .context("mHC partials capacity overflow")?;
    checked_byte_extent::<bf16>(stream, "stream")?;
    checked_byte_extent::<f32>(mix, "mix")?;
    checked_byte_extent::<f32>(comb, "comb")?;
    checked_byte_extent::<f32>(partials, "partials")?;
    Ok(HcCapacities {
        basis,
        fn_cols,
        stream,
        mix,
        comb,
        partials,
    })
}

/// Split partial reduction in `MhcOps::mixes` supports BF16 fn weights only.
fn use_split_mixes(fn_dtype: HcFnDtype, has_partials: bool) -> bool {
    fn_dtype == HcFnDtype::Bf16 && has_partials
}

#[cfg(any(feature = "cuda", test))]
struct CheckpointShape<'a> {
    rows: usize,
    stream_len: usize,
    mix_lens: &'a [usize],
}

#[cfg(any(feature = "cuda", test))]
fn checkpoint_element_count(live_len: usize, live_rows: usize, rows: usize) -> Result<usize> {
    ensure!(
        live_rows > 0 && rows > 0 && rows <= live_rows,
        "mHC checkpoint rows {rows} outside live capacity {live_rows}"
    );
    ensure!(
        live_len > 0 && live_len.is_multiple_of(live_rows),
        "mHC live state length {live_len} is not divisible by {live_rows} rows"
    );
    let width = live_len / live_rows;
    width
        .checked_mul(rows)
        .context("mHC checkpoint element count overflow")
}

#[cfg(any(feature = "cuda", test))]
fn validate_checkpoint_layout(
    live: CheckpointShape<'_>,
    saved: CheckpointShape<'_>,
) -> Result<Vec<usize>> {
    let expected_stream = checkpoint_element_count(live.stream_len, live.rows, saved.rows)?;
    ensure!(
        saved.stream_len == expected_stream,
        "mHC checkpoint stream length {} != expected {expected_stream}",
        saved.stream_len
    );
    ensure!(
        saved.mix_lens.len() == live.mix_lens.len(),
        "mHC checkpoint mix count {} != live mix count {}",
        saved.mix_lens.len(),
        live.mix_lens.len()
    );
    let mut widths = Vec::with_capacity(live.mix_lens.len());
    for (index, (&live_len, &saved_len)) in live.mix_lens.iter().zip(saved.mix_lens).enumerate() {
        let expected = checkpoint_element_count(live_len, live.rows, saved.rows)?;
        ensure!(
            saved_len == expected,
            "mHC checkpoint mix[{index}] length {saved_len} != expected {expected}"
        );
        widths.push(live_len / live.rows);
    }
    Ok(widths)
}

/// Splits `(rows, mult, dim)` into `(row_start, chunk_rows)` spans whose
/// element counts fit signed 32-bit `embed_streams` indexing.
fn embed_stream_chunks(rows: usize, mult: usize, dim: usize) -> Result<Vec<(usize, usize)>> {
    ensure!(
        rows > 0 && mult > 0 && dim > 0,
        "mHC embed_streams requires positive dimensions: rows={rows} mult={mult} dim={dim}"
    );
    let limit = i32::MAX as usize;
    ensure!(
        mult <= limit && dim <= limit,
        "mHC embed_streams mult={mult} or dim={dim} exceeds i32"
    );
    let row_elems = mult
        .checked_mul(dim)
        .filter(|&n| n <= limit)
        .context("mHC embed_streams row stride exceeds i32")?;
    let total = rows
        .checked_mul(row_elems)
        .context("mHC embed_streams element count overflow")?;
    if total <= limit {
        return Ok(vec![(0, rows)]);
    }
    let max_rows = limit / row_elems;
    let mut chunks = Vec::with_capacity(rows.div_ceil(max_rows));
    let mut start = 0;
    while start < rows {
        let count = max_rows.min(rows - start);
        chunks.push((start, count));
        start += count;
    }
    Ok(chunks)
}

/// 1D doubling copy spans `(dst_offset, len)` copying `[0..len]` to
/// `[dst_offset..dst_offset + len]` after the initial `[0..dim]` copy,
/// covering `[0..mult * dim]` in `ceil(log2(mult))` steps.
fn doubling_copy_spans(mult: usize, dim: usize) -> Result<Vec<(usize, usize)>> {
    ensure!(
        mult > 0 && dim > 0,
        "mHC doubling copy requires positive mult={mult} and dim={dim}"
    );
    let total = mult
        .checked_mul(dim)
        .context("mHC doubling copy extent overflow")?;
    let mut spans = Vec::new();
    let mut copied = dim;
    while copied < total {
        let len = copied.min(total - copied);
        spans.push((copied, len));
        copied += len;
    }
    Ok(spans)
}

impl HcRuntime {
    #[cfg(feature = "cuda")]
    fn state_f32(&self) -> impl Iterator<Item = &CudaSlice<f32>> {
        self.carry.iter().chain(self.attn_pre.iter()).chain([
            &self.mix_pre,
            &self.mix_post,
            &self.mix_comb,
        ])
    }

    #[cfg(feature = "cuda")]
    fn state_f32_mut(&mut self) -> impl Iterator<Item = &mut CudaSlice<f32>> {
        self.carry
            .iter_mut()
            .chain(self.attn_pre.iter_mut())
            .chain([&mut self.mix_pre, &mut self.mix_post, &mut self.mix_comb])
    }

    #[cfg(feature = "cuda")]
    fn state_f32_lens(&self) -> Vec<usize> {
        self.state_f32().map(CudaSlice::len).collect()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn checkpoint(&self, rows: usize, s: &Arc<CudaStream>) -> Result<HcCheckpoint> {
        ensure!(
            Arc::ptr_eq(self.stream.context(), s.context()),
            "mHC checkpoint stream context differs from runtime context"
        );
        self.check_rows(rows)?;
        let stream_len = checkpoint_element_count(self.stream.len(), self.rows, rows)?;
        let mix_lens: Vec<usize> = self
            .state_f32()
            .map(|v| checkpoint_element_count(v.len(), self.rows, rows))
            .collect::<Result<_>>()?;
        let stream = s.alloc_zeros(stream_len)?;
        let mut mixes = Vec::with_capacity(mix_lens.len());
        for len in mix_lens {
            mixes.push(s.alloc_zeros(len)?);
        }
        Ok(HcCheckpoint {
            stream,
            mixes,
            rows,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn save_checkpoint(
        &self,
        saved: &mut HcCheckpoint,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(self.stream.context(), s.context())
                && Arc::ptr_eq(saved.stream.context(), s.context())
                && saved
                    .mixes
                    .iter()
                    .all(|v| Arc::ptr_eq(v.context(), s.context())),
            "mHC checkpoint stream context differs from runtime context"
        );
        self.check_rows(saved.rows)?;
        let live_mix_lens = self.state_f32_lens();
        let saved_mix_lens: Vec<usize> = saved.mixes.iter().map(CudaSlice::len).collect();
        validate_checkpoint_layout(
            CheckpointShape {
                rows: self.rows,
                stream_len: self.stream.len(),
                mix_lens: &live_mix_lens,
            },
            CheckpointShape {
                rows: saved.rows,
                stream_len: saved.stream.len(),
                mix_lens: &saved_mix_lens,
            },
        )?;
        s.memcpy_dtod(&self.stream.slice(..saved.stream.len()), &mut saved.stream)?;
        for (live, saved) in self.state_f32().zip(&mut saved.mixes) {
            s.memcpy_dtod(&live.slice(..saved.len()), saved)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn select_checkpoint(
        &mut self,
        saved: &HcCheckpoint,
        accepted: usize,
        s: &Arc<CudaStream>,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(self.stream.context(), s.context())
                && Arc::ptr_eq(saved.stream.context(), s.context())
                && saved
                    .mixes
                    .iter()
                    .all(|v| Arc::ptr_eq(v.context(), s.context())),
            "mHC checkpoint stream context differs from runtime context"
        );
        self.check_rows(saved.rows)?;
        ensure!(accepted <= saved.rows, "mHC prefix outside checkpoint");
        let live_mix_lens = self.state_f32_lens();
        let saved_mix_lens: Vec<usize> = saved.mixes.iter().map(CudaSlice::len).collect();
        let mix_widths = validate_checkpoint_layout(
            CheckpointShape {
                rows: self.rows,
                stream_len: self.stream.len(),
                mix_lens: &live_mix_lens,
            },
            CheckpointShape {
                rows: saved.rows,
                stream_len: saved.stream.len(),
                mix_lens: &saved_mix_lens,
            },
        )?;
        copy::select_prefix_row(
            s,
            &mut self.stream,
            &saved.stream,
            self.binding.params.mult as usize * self.binding.params.hidden as usize,
            accepted,
        )?;
        for ((live, saved_mix), width) in self.state_f32_mut().zip(&saved.mixes).zip(mix_widths) {
            copy::select_prefix_row(s, live, saved_mix, width, accepted)?;
        }
        Ok(())
    }

    /// Allocates the runtime state for `layers` layers and `rows` rows under
    /// one fixed binding; the per-layer weights are bound separately.
    pub fn new(
        ctx: &Arc<CudaContext>,
        s: &Arc<CudaStream>,
        binding: HcBinding,
        layers: usize,
        rows: usize,
    ) -> Result<Self> {
        ensure!(
            Arc::ptr_eq(ctx, s.context()),
            "mHC stream context differs from runtime context"
        );
        let mult = binding.params.mult;
        let cap = checked_capacity(&binding.params, rows)?;
        let basis = cap.basis;
        validate_params(&binding.params, basis, cap.fn_cols, basis, 3)?;
        ensure!(layers > 0, "mHC runtime needs at least one layer");
        ensure!(
            rows > 0,
            "mHC runtime needs at least one row (workspace capacity)"
        );
        let (mult, hidden) = (mult as usize, binding.params.hidden as usize);
        let carries = binding.policy.attention == HcPreSource::Carried;
        Ok(Self {
            pair: StreamPair::Standalone,
            ops: MhcOps::new(ctx)?,
            embed_streams: cubin::module(ctx, "embed")?.load_function("embed_streams")?,
            binding,
            weights: (0..layers).map(|_| None).collect(),
            rows,
            stream: s.alloc_zeros(rows * mult * hidden)?,
            stream_next: s.alloc_zeros(rows * mult * hidden)?,
            carry: if carries {
                Some(s.alloc_zeros(rows * mult)?)
            } else {
                None
            },
            attn_pre: if binding.policy.ffn == HcPreSource::AttentionOwn {
                Some(s.alloc_zeros(rows * mult)?)
            } else {
                None
            },
            mix_pre: s.alloc_zeros(rows * mult)?,
            head_pre: s.clone_htod(&vec![1.0 / mult as f32; rows * mult])?,
            mix_post: s.alloc_zeros(rows * mult)?,
            mix_comb: s.alloc_zeros(rows * mult * mult)?,
            mix_partials: if binding.fn_dtype == HcFnDtype::Bf16 {
                Some(s.alloc_zeros(rows * (basis as usize + 1))?)
            } else {
                None
            },
            mix_f32: None,
            one_hot: if carries {
                Some(alloc_one_hot(s, rows, mult)?)
            } else {
                None
            },
        })
    }

    pub(crate) fn prepare_f32_blas(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &super::blas::Blas,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(s, blas.stream()),
            "mHC F32 preparation stream differs from BLAS stream"
        );
        ensure!(
            Arc::ptr_eq(self.stream.context(), s.context()),
            "mHC F32 preparation stream context differs from runtime context"
        );
        ensure!(
            self.binding.fn_dtype == HcFnDtype::F32
                && self.binding.params.mult == 4
                && self.mix_f32.is_none()
                && self.mix_partials.is_none(),
            "mHC F32 preparation requires an unprepared four-stream F32 runtime"
        );
        let cap = checked_capacity(&self.binding.params, self.rows)?;
        checked_byte_extent::<f32>(cap.stream, "F32 input")?;
        let width = cap.fn_cols;
        let weights = self.hc_weights(s, 0, HcSublayer::Attention)?;
        let HcFnW::F32(weight) = weights.fn_w else {
            anyhow::bail!("mHC F32 weights missing")
        };
        let mix_f32 = s.alloc_zeros(cap.stream)?;
        let mix_partials = s.alloc_zeros(cap.partials)?;
        blas.linear_f32(
            weight,
            view(
                &mix_f32,
                s,
                0,
                [self.rows as u32, width],
                [u64::from(width), 1],
            )?,
            &mut TensorMut(view(&mix_partials, s, 0, [self.rows as u32, 24], [24, 1])?),
        )?;
        self.mix_f32 = Some(mix_f32);
        self.mix_partials = Some(mix_partials);
        Ok(())
    }

    /// Binds the weight bytes of one backbone layer.
    pub fn bind_layer(
        &mut self,
        layer: usize,
        attn: HcSublayerWeights,
        ffn: HcSublayerWeights,
    ) -> Result<()> {
        ensure!(
            layer < self.weights.len(),
            "mHC layer {layer} is outside the bound {} layers",
            self.weights.len()
        );
        self.weights[layer] = Some(HcLayerWeights { attn, ffn });
        Ok(())
    }

    fn check_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.rows,
            "mHC row count {rows} is outside the runtime capacity {}",
            self.rows
        );
        Ok(())
    }

    fn sublayer(&self, layer: usize, sublayer: HcSublayer) -> Result<&HcSublayerWeights> {
        let weights = self
            .weights
            .get(layer)
            .and_then(Option::as_ref)
            .with_context(|| format!("mHC layer {layer} has no bound weights"))?;
        Ok(match sublayer {
            HcSublayer::Attention => &weights.attn,
            HcSublayer::Ffn => &weights.ffn,
        })
    }

    fn hc_weights(
        &self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
    ) -> Result<HcWeights> {
        let sub = self.sublayer(layer, sublayer)?;
        let mult = self.binding.params.mult;
        let basis = u32::try_from(mix_rows(mult)).context("mHC basis rows exceed u32")?;
        let fn_w = match self.binding.fn_dtype {
            HcFnDtype::F32 => HcFnW::F32(weights_view(
                &sub.fn_w,
                s,
                [basis, mult * self.binding.params.hidden],
                "fn f32",
            )?),
            HcFnDtype::Bf16 => HcFnW::Bf16(weights_view(
                &sub.fn_w,
                s,
                [basis, mult * self.binding.params.hidden],
                "fn bf16",
            )?),
        };
        Ok(HcWeights {
            fn_w,
            base: weights_view(&sub.base, s, [basis], "base")?,
            scale: weights_view(&sub.scale, s, [3], "scale")?,
        })
    }

    /// Host copy of one sublayer's fn, base and scale bytes as uploaded.
    #[cfg(test)]
    pub(crate) fn sublayer_weight_host(
        &self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
    ) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let weights = self.sublayer(layer, sublayer)?;
        Ok((
            s.clone_dtoh(&weights.fn_w)?,
            s.clone_dtoh(&weights.base)?,
            s.clone_dtoh(&weights.scale)?,
        ))
    }

    fn stream_view(&self, s: &Arc<CudaStream>, rows: usize) -> Result<Tensor<bf16, 3>> {
        let (mult, hidden) = (self.binding.params.mult, self.binding.params.hidden);
        view(
            &self.stream,
            s,
            0,
            [rows as u32, mult, hidden],
            [u64::from(mult * hidden), u64::from(hidden), 1],
        )
    }

    fn mix_views(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
    ) -> Result<(Tensor<f32, 2>, Tensor<f32, 2>, Tensor<f32, 3>)> {
        let mult = self.binding.params.mult;
        Ok((
            view(
                &self.mix_pre,
                s,
                0,
                [rows as u32, mult],
                [u64::from(mult), 1],
            )?,
            view(
                &self.mix_post,
                s,
                0,
                [rows as u32, mult],
                [u64::from(mult), 1],
            )?,
            view(
                &self.mix_comb,
                s,
                0,
                [rows as u32, mult, mult],
                [u64::from(mult * mult), u64::from(mult), 1],
            )?,
        ))
    }

    /// HcPre: the sublayer's mixes from the pre-collapse stream, the collapse
    /// into the sublayer input, then the pre-mix carry update — under the
    /// Carried policy the FFN pre crosses to the next layer's attention
    /// collapse, under AttentionOwn the attention pre feeds this layer's FFN
    /// collapse, under Own the collapse consumes the just-computed pre itself
    /// and no pre crosses sublayers.
    pub fn hc_pre(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
        source: HcPreSource,
        rows: usize,
        x: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let weights = self.hc_weights(s, layer, sublayer)?;
        let (pre, post, comb) = self.mix_views(s, rows)?;
        let partials = if use_split_mixes(self.binding.fn_dtype, self.mix_partials.is_some()) {
            let buffer = self
                .mix_partials
                .as_ref()
                .context("mHC split partials missing")?;
            let width = mix_rows(self.binding.params.mult) as u32 + 1;
            Some(TensorMut(view(
                buffer,
                s,
                0,
                [rows as u32, width],
                [u64::from(width), 1],
            )?))
        } else {
            None
        };
        self.ops.mixes(
            s,
            self.stream_view(s, rows)?,
            &weights,
            &self.binding.params,
            HcMixes {
                partials,
                pre: &mut TensorMut(pre),
                post: &mut TensorMut(post),
                comb: &mut TensorMut(comb),
            },
        )?;
        self.collapse_pre(s, sublayer, source, rows, x)
    }

    pub(crate) fn hc_pre_blas(
        &mut self,
        s: &Arc<CudaStream>,
        blas: &super::blas::Blas,
        stage: (usize, HcSublayer, HcPreSource),
        rows: usize,
        x: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let (layer, sublayer, source) = stage;
        ensure!(
            Arc::ptr_eq(s, blas.stream()),
            "mHC F32 pre stream differs from BLAS stream"
        );
        self.check_rows(rows)?;
        let weights = self.hc_weights(s, layer, sublayer)?;
        let HcFnW::F32(weight) = weights.fn_w else {
            anyhow::bail!("mHC F32 weights missing")
        };
        let width = self.binding.params.mult * self.binding.params.hidden;
        let prepared = view(
            self.mix_f32.as_ref().context("mHC F32 input missing")?,
            s,
            0,
            [rows as u32, width],
            [u64::from(width), 1],
        )?;
        let partials = self
            .mix_partials
            .as_ref()
            .context("mHC F32 partials missing")?;
        self.ops.prepare_f32(
            s,
            self.stream_view(s, rows)?,
            &self.binding.params,
            (
                &mut TensorMut(prepared),
                &mut TensorMut(view(partials, s, rows * 24, [rows as u32], [1])?),
            ),
        )?;
        blas.linear_f32(
            weight,
            prepared,
            &mut TensorMut(view(partials, s, 0, [rows as u32, 24], [24, 1])?),
        )?;
        let (pre, post, comb) = self.mix_views(s, rows)?;
        self.ops.finish_f32(
            s,
            &weights,
            &self.binding.params,
            HcMixes {
                partials: Some(TensorMut(view(partials, s, 0, [rows as u32, 25], [25, 1])?)),
                pre: &mut TensorMut(pre),
                post: &mut TensorMut(post),
                comb: &mut TensorMut(comb),
            },
        )?;
        self.collapse_pre(s, sublayer, source, rows, x)
    }

    #[inline(always)]
    fn collapse_pre(
        &mut self,
        s: &Arc<CudaStream>,
        sublayer: HcSublayer,
        source: HcPreSource,
        rows: usize,
        x: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let mult = self.binding.params.mult;
        let pre_source = match source {
            HcPreSource::Carried => self
                .carry
                .as_ref()
                .context("mHC carried pre-mix is not bound: the policy allocates no carry")?,
            HcPreSource::AttentionOwn => self
                .attn_pre
                .as_ref()
                .context("mHC attention pre-mix is not bound: the policy allocates no attn_pre")?,
            HcPreSource::Own => &self.mix_pre,
        };
        let pre_view = view(pre_source, s, 0, [rows as u32, mult], [u64::from(mult), 1])?;
        self.ops.collapse(
            s,
            self.stream_view(s, rows)?,
            pre_view,
            &mut TensorMut(view(
                x,
                s,
                0,
                [rows as u32, self.binding.params.hidden],
                [u64::from(self.binding.params.hidden), 1],
            )?),
            self.binding.rounding == HcRounding::Fp32ResidualSum,
        )?;
        let count = rows * mult as usize;
        match sublayer {
            HcSublayer::Attention => {
                if let Some(attn_pre) = &mut self.attn_pre {
                    s.memcpy_dtod(
                        &self.mix_pre.slice(..count),
                        &mut attn_pre.slice_mut(..count),
                    )?;
                }
            }
            HcSublayer::Ffn => {
                if let Some(carry) = &mut self.carry {
                    s.memcpy_dtod(&self.mix_pre.slice(..count), &mut carry.slice_mut(..count))?;
                }
            }
        }
        Ok(())
    }

    /// Carried-policy final pre-mix; own-policy uniform residual-stream mean.
    pub fn collapse_final(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let mult = self.binding.params.mult;
        let pre_view = view(
            if self.binding.policy.attention == HcPreSource::Carried {
                &self.mix_pre
            } else {
                &self.head_pre
            },
            s,
            0,
            [rows as u32, mult],
            [u64::from(mult), 1],
        )?;
        self.ops.collapse(
            s,
            self.stream_view(s, rows)?,
            pre_view,
            &mut TensorMut(view(
                out,
                s,
                0,
                [rows as u32, self.binding.params.hidden],
                [u64::from(self.binding.params.hidden), 1],
            )?),
            self.binding.rounding == HcRounding::Fp32ResidualSum,
        )
    }

    pub(crate) fn mean(
        &self,
        s: &Arc<CudaStream>,
        rows: usize,
        out: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let (m, h) = (self.binding.params.mult, self.binding.params.hidden);
        self.ops.collapse(
            s,
            self.stream_view(s, rows)?,
            view(&self.head_pre, s, 0, [rows as u32, m], [u64::from(m), 1])?,
            &mut TensorMut(view(out, s, 0, [rows as u32, h], [u64::from(h), 1])?),
            self.binding.rounding == HcRounding::Fp32ResidualSum,
        )
    }

    pub(crate) fn begin_stream_pair(&mut self) -> Result<()> {
        ensure!(
            matches!(self.pair, StreamPair::Standalone),
            "mHC stream pair already open"
        );
        self.pair = StreamPair::Attention;
        Ok(())
    }

    pub(crate) fn finish_stream_pair(
        &mut self,
        s: &Arc<CudaStream>,
        completed: bool,
    ) -> Result<()> {
        let state = std::mem::replace(&mut self.pair, StreamPair::Standalone);
        if let StreamPair::Ffn(rows) = state {
            std::mem::swap(&mut self.stream, &mut self.stream_next);
            self.publish_next(s, rows)?;
        }
        ensure!(
            !completed || matches!(state, StreamPair::Standalone),
            "incomplete mHC stream pair"
        );
        Ok(())
    }

    fn publish_next(&mut self, s: &Arc<CudaStream>, rows: usize) -> Result<()> {
        let count = rows * self.binding.params.mult as usize * self.binding.params.hidden as usize;
        s.memcpy_dtod(
            &self.stream_next.slice(..count),
            &mut self.stream.slice_mut(..count),
        )?;
        Ok(())
    }

    /// HcPost: residual update of the sublayer output into a new stream.
    pub fn hc_post(
        &mut self,
        s: &Arc<CudaStream>,
        layer: usize,
        sublayer: HcSublayer,
        rows: usize,
        out: &CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        self.sublayer(layer, sublayer)?;
        match (self.pair, sublayer) {
            (StreamPair::Standalone, _) | (StreamPair::Attention, HcSublayer::Attention) => {}
            (StreamPair::Ffn(active), HcSublayer::Ffn) if active == rows => {}
            _ => anyhow::bail!("mHC stream pair stage or row count changed"),
        }
        let (_, post, comb) = self.mix_views(s, rows)?;
        let (mult, hidden) = (self.binding.params.mult, self.binding.params.hidden);
        self.ops.update(
            s,
            view(out, s, 0, [rows as u32, hidden], [u64::from(hidden), 1])?,
            self.stream_view(s, rows)?,
            HcUpdate {
                post,
                comb,
                rounding: self.binding.rounding,
                orientation: self.binding.orientation,
            },
            &mut TensorMut(view(
                &self.stream_next,
                s,
                0,
                [rows as u32, mult, hidden],
                [u64::from(mult * hidden), u64::from(hidden), 1],
            )?),
        )?;
        if matches!(self.pair, StreamPair::Standalone) {
            return self.publish_next(s, rows);
        }
        std::mem::swap(&mut self.stream, &mut self.stream_next);
        self.pair = match sublayer {
            HcSublayer::Attention => StreamPair::Ffn(rows),
            HcSublayer::Ffn => StreamPair::Standalone,
        };
        Ok(())
    }

    /// `mult` copies of each embedded row and the one-hot carried pre-mix on copy 0.
    pub fn begin_embedded(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        embedded: &CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        let mult = self.binding.params.mult as usize;
        let hidden = self.binding.params.hidden as usize;
        let needed = rows
            .checked_mul(hidden)
            .context("mHC embedded extent overflow")?;
        ensure!(
            embedded.len() >= needed,
            "mHC embedded buffer has {} elements for {rows}x{hidden}",
            embedded.len()
        );
        if rows == 1 {
            let spans = doubling_copy_spans(mult, hidden)?;
            s.memcpy_dtod(
                &embedded.slice(..hidden),
                &mut self.stream.slice_mut(..hidden),
            )?;
            for (dst_offset, len) in spans {
                let mut span = self.stream.slice_mut(..dst_offset + len);
                let (mut head, mut dst) = span.split_at_mut(dst_offset);
                let (src, _) = head.split_at_mut(len);
                s.memcpy_dtod(&src, &mut dst)?;
            }
        } else {
            for copy in 0..mult {
                copy::columns(
                    s,
                    embedded,
                    &mut self.stream.slice_mut(..rows * mult * hidden),
                    copy::Rect {
                        rows,
                        width: hidden,
                        src_pitch: hidden,
                        src_col: 0,
                        dst_pitch: mult * hidden,
                        dst_col: copy * hidden,
                    },
                )?;
            }
        }
        if let Some(carry) = &mut self.carry {
            let count = rows * mult;
            let one_hot = self
                .one_hot
                .as_ref()
                .context("mHC carry is bound without its one-hot pre-mix buffer")?;
            s.memcpy_dtod(&one_hot.slice(..count), &mut carry.slice_mut(..count))?;
        }
        Ok(())
    }

    /// Stream initialization of one forward: `mult` copies of each embedded
    /// token row and the one-hot carried pre-mix on copy 0. Device-only: no
    /// D2H, no host staging, graph-capturable.
    pub fn begin_forward(
        &mut self,
        s: &Arc<CudaStream>,
        rows: usize,
        ids: &CudaSlice<u32>,
        embed: &CudaSlice<bf16>,
    ) -> Result<()> {
        self.check_rows(rows)?;
        ensure!(
            ids.len() >= rows,
            "mHC gather has {} ids for {rows} rows",
            ids.len()
        );
        let mult = self.binding.params.mult as usize;
        let hidden = self.binding.params.hidden as usize;
        ensure!(
            embed.len() >= hidden && embed.len().is_multiple_of(hidden),
            "mHC gather embedding table length {} is invalid for hidden width {hidden}",
            embed.len()
        );
        let row_elems = mult
            .checked_mul(hidden)
            .context("mHC stream row stride overflow")?;
        let needed = rows
            .checked_mul(row_elems)
            .context("mHC stream extent overflow")?;
        ensure!(
            self.stream.len() >= needed,
            "mHC stream buffer has {} elements for {needed} needed",
            self.stream.len()
        );
        let chunks = embed_stream_chunks(rows, mult, hidden)?;
        for (row_start, chunk_rows) in chunks {
            let ids_rows = ids.slice(row_start..row_start + chunk_rows);
            let dst_start = row_start * row_elems;
            let dst_len = chunk_rows * row_elems;
            let mut dst = self.stream.slice_mut(dst_start..dst_start + dst_len);
            unsafe {
                s.launch_builder(&self.embed_streams)
                    .arg(embed)
                    .arg(&ids_rows)
                    .arg(&mut dst)
                    .arg(&(chunk_rows as i32))
                    .arg(&(mult as i32))
                    .arg(&(hidden as i32))
                    .launch(flat(dst_len))?;
            }
        }
        if let Some(carry) = &mut self.carry {
            let count = rows * mult;
            let one_hot = self
                .one_hot
                .as_ref()
                .context("mHC carry is bound without its one-hot pre-mix buffer")?;
            s.memcpy_dtod(&one_hot.slice(..count), &mut carry.slice_mut(..count))?;
        }
        Ok(())
    }

    /// Reallocates the per-row state for a larger workspace; the stream and
    /// carry are re-initialized at every forward. The bound weights are
    /// retained.
    pub fn grow(&mut self, s: &Arc<CudaStream>, rows: usize) -> Result<()> {
        ensure!(
            matches!(self.pair, StreamPair::Standalone),
            "mHC runtime cannot grow inside an open stream pair"
        );
        ensure!(
            Arc::ptr_eq(self.stream.context(), s.context()),
            "mHC grow stream context differs from runtime context"
        );
        ensure!(rows >= self.rows, "mHC runtime rows cannot shrink");
        if rows == self.rows {
            return Ok(());
        }
        let cap = checked_capacity(&self.binding.params, rows)?;
        if self.mix_f32.is_some() {
            checked_byte_extent::<f32>(cap.stream, "F32 input")?;
        }
        let mult = self.binding.params.mult as usize;
        let carries = self.binding.policy.attention == HcPreSource::Carried;
        let stream = s.alloc_zeros(cap.stream)?;
        let stream_next = s.alloc_zeros(cap.stream)?;
        let carry = if carries {
            Some(s.alloc_zeros(cap.mix)?)
        } else {
            None
        };
        let one_hot = if carries {
            Some(alloc_one_hot(s, rows, mult)?)
        } else {
            None
        };
        let attn_pre = if self.binding.policy.ffn == HcPreSource::AttentionOwn {
            Some(s.alloc_zeros(cap.mix)?)
        } else {
            None
        };
        let mix_pre = s.alloc_zeros(cap.mix)?;
        let head_pre = s.clone_htod(&vec![1.0 / mult as f32; cap.mix])?;
        let mix_post = s.alloc_zeros(cap.mix)?;
        let mix_comb = s.alloc_zeros(cap.comb)?;
        let mix_partials = if self.mix_partials.is_some() {
            Some(s.alloc_zeros(cap.partials)?)
        } else {
            None
        };
        let mix_f32 = if self.mix_f32.is_some() {
            Some(s.alloc_zeros(cap.stream)?)
        } else {
            None
        };
        self.stream = stream;
        self.stream_next = stream_next;
        self.carry = carry;
        self.one_hot = one_hot;
        self.attn_pre = attn_pre;
        self.mix_pre = mix_pre;
        self.head_pre = head_pre;
        self.mix_post = mix_post;
        self.mix_comb = mix_comb;
        self.mix_partials = mix_partials;
        self.mix_f32 = mix_f32;
        self.rows = rows;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_params(mult: u32, hidden: u32) -> HcParams {
        HcParams {
            mult,
            hidden,
            iters: 20,
            eps: 1e-6,
            norm_eps: 1e-6,
        }
    }

    #[test]
    fn embed_stream_chunks_fast_path_and_i32_splitting() -> Result<()> {
        assert_eq!(embed_stream_chunks(1, 4, 8192)?, [(0, 1)]);
        assert_eq!(embed_stream_chunks(65_535, 4, 8192)?, [(0, 65_535)]);

        assert_eq!(
            embed_stream_chunks(65_536, 4, 8192)?,
            [(0, 65_535), (65_535, 1)]
        );
        assert_eq!(
            embed_stream_chunks(74_899, 4, 7168)?,
            [(0, 74_898), (74_898, 1)]
        );
        assert_eq!(
            embed_stream_chunks(104_858, 4, 5120)?,
            [(0, 104_857), (104_857, 1)]
        );

        let multi = embed_stream_chunks(200_000, 4, 8192)?;
        assert_eq!(multi.len(), 4);
        let mut cursor = 0;
        for (start, count) in multi {
            assert_eq!(start, cursor);
            assert!(count > 0 && count <= i32::MAX as usize);
            assert!(count * 4 * 8192 <= i32::MAX as usize);
            cursor += count;
        }
        assert_eq!(cursor, 200_000);

        assert!(embed_stream_chunks(0, 4, 8192).is_err());
        assert!(embed_stream_chunks(1, 0, 8192).is_err());
        assert!(embed_stream_chunks(1, 4, 0).is_err());
        assert!(embed_stream_chunks(1, 4, i32::MAX as usize / 2).is_err());
        assert!(embed_stream_chunks(usize::MAX, 4, 8192).is_err());
        Ok(())
    }

    #[test]
    fn use_split_mixes_routes_f32_non_split_even_with_partials() {
        assert!(!use_split_mixes(HcFnDtype::F32, true));
        assert!(!use_split_mixes(HcFnDtype::F32, false));
        assert!(use_split_mixes(HcFnDtype::Bf16, true));
        assert!(!use_split_mixes(HcFnDtype::Bf16, false));
    }

    #[test]
    fn checked_capacity_rejects_zero_hidden_and_overflows() -> Result<()> {
        let cap = checked_capacity(&sample_params(4, 5120), 16)?;
        assert_eq!(cap.basis, 24);
        assert_eq!(cap.fn_cols, 20_480);
        assert_eq!(cap.stream, 327_680);
        assert_eq!(cap.mix, 64);
        assert_eq!(cap.comb, 256);
        assert_eq!(cap.partials, 400);

        assert!(checked_capacity(&sample_params(4, 0), 16).is_err());
        assert!(checked_capacity(&sample_params(4, 5120), 0).is_err());
        assert!(checked_capacity(&sample_params(1, 5120), 16).is_err());
        assert!(checked_capacity(&sample_params(4, u32::MAX / 2), 1).is_err());
        assert!(checked_capacity(&sample_params(4, 1 << 29), 1).is_err());
        assert!(checked_capacity(&sample_params(4, 5120), i32::MAX as usize + 1).is_err());
        assert!(checked_capacity(&sample_params(50_000, 1), 1).is_err());
        Ok(())
    }

    #[test]
    fn checkpoint_layout_rejects_mix_mismatch_and_avoids_mul_overflow() -> Result<()> {
        assert_eq!(
            checkpoint_element_count(1usize << 62, 1usize << 32, 1usize << 30)?,
            1usize << 60
        );
        assert!(checkpoint_element_count(0, 4, 2).is_err());
        assert!(checkpoint_element_count(16, 0, 1).is_err());
        assert!(checkpoint_element_count(16, 4, 0).is_err());
        assert!(checkpoint_element_count(16, 4, 5).is_err());
        assert!(checkpoint_element_count(15, 4, 2).is_err());

        let live_five = CheckpointShape {
            rows: 8,
            stream_len: 8 * 4 * 64,
            mix_lens: &[32, 32, 32, 32, 128],
        };
        let saved_five = CheckpointShape {
            rows: 4,
            stream_len: 4 * 4 * 64,
            mix_lens: &[16, 16, 16, 16, 64],
        };
        assert_eq!(
            validate_checkpoint_layout(live_five, saved_five)?,
            [4, 4, 4, 4, 16]
        );

        let saved_three = CheckpointShape {
            rows: 4,
            stream_len: 4 * 4 * 64,
            mix_lens: &[16, 16, 64],
        };
        assert!(
            validate_checkpoint_layout(
                CheckpointShape {
                    rows: 8,
                    stream_len: 8 * 4 * 64,
                    mix_lens: &[32, 32, 32, 32, 128],
                },
                saved_three,
            )
            .is_err()
        );
        assert!(
            validate_checkpoint_layout(
                CheckpointShape {
                    rows: 8,
                    stream_len: 8 * 4 * 64,
                    mix_lens: &[32, 32, 128],
                },
                CheckpointShape {
                    rows: 4,
                    stream_len: 4 * 4 * 64,
                    mix_lens: &[16, 16, 16, 16, 64],
                },
            )
            .is_err()
        );
        assert!(
            validate_checkpoint_layout(
                CheckpointShape {
                    rows: 8,
                    stream_len: 8 * 4 * 64,
                    mix_lens: &[32, 32, 32, 32, 128],
                },
                CheckpointShape {
                    rows: 4,
                    stream_len: 4 * 4 * 32,
                    mix_lens: &[16, 16, 16, 16, 64],
                },
            )
            .is_err()
        );
        assert!(
            validate_checkpoint_layout(
                CheckpointShape {
                    rows: 8,
                    stream_len: 8 * 4 * 64,
                    mix_lens: &[32, 32, 32, 32, 128],
                },
                CheckpointShape {
                    rows: 4,
                    stream_len: 4 * 4 * 64,
                    mix_lens: &[16, 16, 16, 16, 16],
                },
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn doubling_copy_spans_cover_stream_in_log2_steps() -> Result<()> {
        for dim in [96usize, 128] {
            let expected: Vec<usize> = (1..=dim).collect();
            for mult in [1usize, 2, 3, 4, 5, 8] {
                let spans = doubling_copy_spans(mult, dim)?;
                let expected_steps = mult.next_power_of_two().trailing_zeros() as usize;
                assert_eq!(spans.len(), expected_steps);

                let mut buf = vec![0usize; mult * dim];
                buf[..dim].copy_from_slice(&expected);
                let mut copied = dim;
                for (dst_offset, len) in spans {
                    assert_eq!(dst_offset, copied);
                    assert!(len > 0 && len <= copied);
                    assert!(dst_offset + len <= mult * dim);
                    buf.copy_within(0..len, dst_offset);
                    copied += len;
                }
                assert_eq!(copied, mult * dim);
                for chunk in buf.chunks_exact(dim) {
                    assert_eq!(chunk, expected.as_slice());
                }
            }
        }
        assert!(doubling_copy_spans(0, 128).is_err());
        assert!(doubling_copy_spans(4, 0).is_err());
        assert!(doubling_copy_spans(usize::MAX, 2).is_err());
        Ok(())
    }
}
