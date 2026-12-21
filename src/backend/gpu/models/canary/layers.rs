#[cfg(test)]
use super::Tally;
use super::{
    Canary, HEAD_DIM, HEADS, INTERMEDIATE, Layer, Linear, MAX_POSITIONS, Mark, Norm, Ops, Pass,
    RowScratch, require_prompt_length, require_token_ids,
};
use super::{attention, linear, norm, sinusoidal_rows, tensor};
use crate::backend::gpu::contracts::{TensorMut, view};
use crate::backend::gpu::cubin;
use crate::backend::gpu::models::parakeet::ParakeetEncoder;
use crate::backend::gpu::ops::attention::flash::{F32Attention, F32Mask};
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::{CudaSlice, CudaView, Device, DevicePtr, PushKernelArg};
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::canary::CanarySpec;
use anyhow::{Context, Result, ensure};
use cudarc::cublas::{CudaBlas, sys as cublas_sys};
#[cfg(test)]
use std::cell::RefCell;
#[cfg(test)]
use std::sync::atomic::AtomicU64;
use std::{cell::Cell, path::Path, sync::Arc};

impl Canary {
    pub(super) fn new_attention(&self, queries: u32, keys: u32) -> Result<F32Attention> {
        let geometry = [HEADS, queries, keys, HEAD_DIM, HEAD_DIM];
        F32Attention::new(
            Arc::clone(&self.stream),
            geometry,
            F32Attention::required_bytes(geometry)?,
        )
    }

    pub fn load(directory: &Path, device: &Device) -> Result<Self> {
        let spec = CanarySpec::read(directory)?;
        ensure!(
            spec.hidden == 1024
                && spec.heads == HEADS
                && spec.decoder_layers == 8
                && spec.vocab == 16384,
            "unsupported Canary decoder geometry"
        );
        let encoder = ParakeetEncoder::load_canary(directory, device)?;
        let checkpoint = MappedCheckpoint::open(directory)?;
        let stream = Arc::clone(&device.stream);
        let blas = CudaBlas::new(Arc::clone(&stream))?;
        unsafe {
            cublas_sys::cublasSetMathMode(
                *blas.handle(),
                cublas_sys::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        let vision = cubin::module(&device.ctx, "vision_ops")?;
        let speech = cubin::module(&device.ctx, "speech_ops")?;
        let common = cubin::module(&device.ctx, "q38_common")?;
        let sample = cubin::module(&device.ctx, "sample")?;
        let ops = Ops {
            gather: vision.load_function("vision_row_gather_f32")?,
            place: vision.load_function("bias_row_place_f32")?,
            residual: speech.load_function("speech_residual_f32")?,
            activation: vision.load_function("activation_f32")?,
            bias: vision.load_function("vision_bias_f32")?,
            bias_residual: vision.load_function("bias_residual_f32")?,
            layer_norm: common.load_function("q38_layer_norm_f32")?,
            argmax: sample.load_function("argmax_f32")?,
            finite: common.load_function("copy_finite_f32")?,
        };
        let mut layers = Vec::with_capacity(spec.decoder_layers as usize);
        for index in 0..spec.decoder_layers {
            let prefix = format!("model.decoder.layers.{index}");
            layers.push(Layer {
                input_norm: norm(&checkpoint, &stream, &format!("{prefix}.input_layernorm"))?,
                post_norm: norm(
                    &checkpoint,
                    &stream,
                    &format!("{prefix}.post_attention_layernorm"),
                )?,
                final_norm: norm(&checkpoint, &stream, &format!("{prefix}.final_layernorm"))?,
                self_attn: attention(&checkpoint, &stream, &format!("{prefix}.self_attn"))?,
                cross_attn: attention(&checkpoint, &stream, &format!("{prefix}.encoder_attn"))?,
                fc1: linear(
                    &checkpoint,
                    &stream,
                    &format!("{prefix}.mlp.fc1"),
                    INTERMEDIATE,
                    spec.hidden,
                )?,
                fc2: linear(
                    &checkpoint,
                    &stream,
                    &format!("{prefix}.mlp.fc2"),
                    spec.hidden,
                    INTERMEDIATE,
                )?,
            });
        }
        let decoder = Self {
            encoder,
            embed: tensor(
                &checkpoint,
                &stream,
                "model.decoder.embed_tokens.weight",
                &[spec.vocab as usize, spec.hidden as usize],
            )?,
            positions: stream.clone_htod(&sinusoidal_rows(MAX_POSITIONS, spec.hidden as usize)?)?,
            embedding_norm: norm(&checkpoint, &stream, "model.decoder.embedding_layernorm")?,
            layers,
            norm: norm(&checkpoint, &stream, "model.decoder.norm")?,
            proj: linear(&checkpoint, &stream, "proj_out", spec.vocab, spec.hidden)?,
            ops,
            vocab: spec.vocab,
            hidden: spec.hidden,
            graph_on: Cell::new(true),
            blas,
            stream,
            #[cfg(test)]
            tally: Tally::new(),
            #[cfg(test)]
            steps: RefCell::new(Vec::new()),
            #[cfg(test)]
            cross_writes: AtomicU64::new(0),
        };
        // Device::new opens a second stream, so event tracking stays on until finish_upload.
        device.finish_upload()?;
        Ok(decoder)
    }

    pub(super) fn linear(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        weight: &Linear,
    ) -> Result<CudaSlice<f32>> {
        let mut output = self
            .stream
            .alloc_zeros(rows as usize * weight.output as usize)?;
        self.linear_into(input, rows, weight, &mut output, 0)?;
        Ok(output)
    }

    pub(super) fn linear_into(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        weight: &Linear,
        output: &mut CudaSlice<f32>,
        row0: u32,
    ) -> Result<()> {
        let destination = self.project_into(input, rows, weight, output, row0)?;
        let count = rows as usize * weight.output as usize;
        unsafe {
            self.stream
                .launch_builder(&self.ops.bias)
                .arg(&destination)
                .arg(&weight.bias)
                .arg(&destination)
                .arg(&rows)
                .arg(&weight.output)
                .launch(ops::flat(count))?;
            self.mark(Mark::Bias);
        }
        Ok(())
    }

    pub(super) fn project_residual_into(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        weight: &Linear,
        hidden: &mut CudaSlice<f32>,
        projected: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let count = rows as usize * weight.output as usize;
        ensure!(
            hidden.len() == count && projected.len() == count,
            "projection residual length"
        );
        let destination = self.project_into(input, rows, weight, projected, 0)?;
        unsafe {
            self.stream
                .launch_builder(&self.ops.bias_residual)
                .arg(&destination)
                .arg(&weight.bias)
                .arg(&*hidden)
                .arg(&(count as u64))
                .arg(&weight.output)
                .arg(&1u64)
                .launch(ops::flat(count))?;
        }
        self.mark(Mark::BiasResidual);
        std::mem::swap(hidden, projected);
        Ok(())
    }

    pub(super) fn project_residual(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        weight: &Linear,
        hidden: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let mut projected = self.stream.alloc_zeros(hidden.len())?;
        self.project_residual_into(input, rows, weight, hidden, &mut projected)
    }

    fn project_into<'a>(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        weight: &Linear,
        output: &'a mut CudaSlice<f32>,
        row0: u32,
    ) -> Result<CudaView<'a, f32>> {
        ensure!(rows > 0, "linear requires rows");
        ensure!(
            input.len() == rows as usize * weight.input as usize,
            "linear input length"
        );
        let width = weight.output as usize;
        let start = row0 as usize * width;
        let count = rows as usize * width;
        ensure!(start + count <= output.len(), "linear output length");
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let destination = output.slice(start..start + count);
        let pointer = destination.device_ptr(&self.stream).0;
        unsafe {
            cublas_sys::cublasGemmEx(
                *self.blas.handle(),
                cublas_sys::cublasOperation_t::CUBLAS_OP_T,
                cublas_sys::cublasOperation_t::CUBLAS_OP_N,
                weight.output as i32,
                rows as i32,
                weight.input as i32,
                (&alpha as *const f32).cast(),
                weight.weight.device_ptr(&self.stream).0 as *const core::ffi::c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                weight.input as i32,
                input.device_ptr(&self.stream).0 as *const core::ffi::c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                weight.input as i32,
                (&beta as *const f32).cast(),
                pointer as *mut core::ffi::c_void,
                cublas_sys::cudaDataType_t::CUDA_R_32F,
                weight.output as i32,
                cublas_sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublas_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
            self.mark(Mark::GemmEx);
        }
        Ok(destination)
    }

    pub(super) fn mark(&self, kind: Mark) {
        #[cfg(test)]
        self.tally.mark(kind);
        #[cfg(not(test))]
        let _ = kind;
    }

    pub(super) fn mark_bytes(&self, kind: Mark, bytes: u64) {
        #[cfg(test)]
        self.tally.add_bytes(kind, bytes);
        #[cfg(not(test))]
        let _ = (kind, bytes);
    }

    pub(super) fn normalize_into(
        &self,
        input: &impl DevicePtr<f32>,
        rows: u32,
        norm: &Norm,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let width = self.hidden;
        ensure!(
            input.len() == rows as usize * width as usize && output.len() == input.len(),
            "layer norm length"
        );
        let (source, _hold) = input.device_ptr(&self.stream);
        unsafe {
            self.stream
                .launch_builder(&self.ops.layer_norm)
                .arg(&source)
                .arg(&norm.weight)
                .arg(&norm.bias)
                .arg(&*output)
                .arg(&rows)
                .arg(&1u32)
                .arg(&width)
                .arg(&u64::from(width))
                .arg(&u64::from(width))
                .arg(&1u64)
                .arg(&u64::from(width))
                .arg(&u64::from(width))
                .arg(&1u64)
                .arg(&1e-5f32)
                .launch(ops::grid(rows as usize, 256))?;
        }
        self.mark(Mark::Norm);
        Ok(())
    }

    pub(super) fn normalize(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        norm: &Norm,
    ) -> Result<CudaSlice<f32>> {
        let mut output = self.stream.alloc_zeros(input.len())?;
        self.normalize_into(input, rows, norm, &mut output)?;
        Ok(output)
    }

    pub(super) fn residual(
        &self,
        hidden: &mut CudaSlice<f32>,
        delta: &CudaSlice<f32>,
        scale: f32,
    ) -> Result<()> {
        ensure!(hidden.len() == delta.len(), "residual length mismatch");
        let count = hidden.len() as u64;
        unsafe {
            self.stream
                .launch_builder(&self.ops.residual)
                .arg(&*hidden)
                .arg(delta)
                .arg(&*hidden)
                .arg(&count)
                .arg(&scale)
                .launch(ops::flat(hidden.len()))?;
        }
        self.mark(Mark::Residual);
        Ok(())
    }

    pub(super) fn activate_into(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        width: u32,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        ensure!(
            input.len() == rows as usize * width as usize && output.len() == input.len(),
            "activation length"
        );
        let mode = 0i32;
        unsafe {
            self.stream
                .launch_builder(&self.ops.activation)
                .arg(input)
                .arg(&*output)
                .arg(&rows)
                .arg(&width)
                .arg(&mode)
                .launch(ops::flat(input.len()))?;
        }
        self.mark(Mark::Activation);
        Ok(())
    }

    pub(super) fn activate(
        &self,
        input: &CudaSlice<f32>,
        rows: u32,
        width: u32,
    ) -> Result<CudaSlice<f32>> {
        let mut output = self.stream.alloc_zeros(input.len())?;
        self.activate_into(input, rows, width, &mut output)?;
        Ok(output)
    }

    pub(super) fn gather_device(
        &self,
        table: &CudaSlice<f32>,
        indices: &CudaSlice<i32>,
        rows: u32,
        in_rows: u32,
        output: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let width = self.hidden;
        ensure!(
            rows > 0
                && indices.len() >= rows as usize
                && table.len() == in_rows as usize * width as usize
                && output.len() == rows as usize * width as usize,
            "gather length"
        );
        unsafe {
            self.stream
                .launch_builder(&self.ops.gather)
                .arg(table)
                .arg(indices)
                .arg(&*output)
                .arg(&rows)
                .arg(&in_rows)
                .arg(&width)
                .launch(ops::flat(output.len()))?;
        }
        self.mark(Mark::Gather);
        Ok(())
    }

    pub(super) fn gather(
        &self,
        table: &CudaSlice<f32>,
        indices: &[i32],
        in_rows: u32,
    ) -> Result<CudaSlice<f32>> {
        let rows = u32::try_from(indices.len()).context("gather rows")?;
        let mut output = self
            .stream
            .alloc_zeros(indices.len() * self.hidden as usize)?;
        let index = self.stream.clone_htod(indices)?;
        self.gather_device(table, &index, rows, in_rows, &mut output)?;
        Ok(output)
    }

    pub(super) fn project_cache_row(
        &self,
        scratch: &mut RowScratch,
        weight: &Linear,
        dst: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let width = self.hidden as usize;
        let extent = MAX_POSITIONS.checked_mul(width).context("KV cache size")?;
        ensure!(
            weight.output == self.hidden
                && scratch.kv.len() == width
                && weight.bias.len() == width
                && dst.len() == extent
                && scratch.bounds.len() == 2,
            "KV projection placement geometry"
        );
        let raw = self.project_into(&scratch.mix, 1, weight, &mut scratch.kv, 0)?;
        unsafe {
            self.stream
                .launch_builder(&self.ops.place)
                .arg(&raw)
                .arg(&weight.bias)
                .arg(&*dst)
                .arg(&scratch.bounds)
                .arg(&self.hidden)
                .arg(&(MAX_POSITIONS as u32))
                .launch(ops::flat(width))?;
        }
        self.mark(Mark::Place);
        Ok(())
    }

    pub(super) fn attend_into(
        &self,
        attention: &F32Attention,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        keys_mask: (u32, F32Mask),
    ) -> Result<()> {
        let (keys, mask) = keys_mask;
        let hidden = self.hidden as usize;
        ensure!(
            hidden > 0 && q.len().is_multiple_of(hidden) && output.len() == q.len(),
            "attention query length"
        );
        let queries = u32::try_from(q.len() / hidden).context("attention queries")?;
        ensure!(
            k.len() >= keys as usize * hidden && v.len() >= keys as usize * hidden,
            "attention buffer length"
        );
        let stride = [u64::from(HEAD_DIM), u64::from(self.hidden), 1];
        let q = view(q, &self.stream, 0, [HEADS, queries, HEAD_DIM], stride)?;
        let k = view(k, &self.stream, 0, [HEADS, keys, HEAD_DIM], stride)?;
        let v = view(v, &self.stream, 0, [HEADS, keys, HEAD_DIM], stride)?;
        let seen = view(
            &*output,
            &self.stream,
            0,
            [HEADS, queries, HEAD_DIM],
            stride,
        )?;
        attention.run_cublas(&self.blas, q, k, v, &mut TensorMut(seen), mask)?;
        Ok(())
    }

    pub(super) fn attend(
        &self,
        attention: &F32Attention,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        keys: u32,
        mask: F32Mask,
    ) -> Result<CudaSlice<f32>> {
        let mut output = self.stream.alloc_zeros(q.len())?;
        self.attend_into(attention, q, k, v, &mut output, (keys, mask))?;
        Ok(output)
    }

    fn layer(&self, layer: &Layer, hidden: &mut CudaSlice<f32>, pass: &Pass<'_>) -> Result<()> {
        let normed = self.normalize(hidden, pass.queries, &layer.input_norm)?;
        let q = self.linear(&normed, pass.queries, &layer.self_attn.q)?;
        let k = self.linear(&normed, pass.queries, &layer.self_attn.k)?;
        let v = self.linear(&normed, pass.queries, &layer.self_attn.v)?;
        let attended = self.attend(
            pass.self_attn,
            &q,
            &k,
            &v,
            pass.queries,
            F32Mask {
                causal: true,
                valid_keys: pass.queries,
                query_base: 0,
                window: 0,
            },
        )?;
        self.project_residual(&attended, pass.queries, &layer.self_attn.o, hidden)?;
        let normed = self.normalize(hidden, pass.queries, &layer.post_norm)?;
        let q = self.linear(&normed, pass.queries, &layer.cross_attn.q)?;
        let k = self.linear(pass.encoder, pass.keys, &layer.cross_attn.k)?;
        let v = self.linear(pass.encoder, pass.keys, &layer.cross_attn.v)?;
        let attended = self.attend(
            pass.cross_attn,
            &q,
            &k,
            &v,
            pass.keys,
            F32Mask {
                causal: false,
                valid_keys: pass.valid,
                query_base: 0,
                window: 0,
            },
        )?;
        self.project_residual(&attended, pass.queries, &layer.cross_attn.o, hidden)?;
        let normed = self.normalize(hidden, pass.queries, &layer.final_norm)?;
        let expanded = self.linear(&normed, pass.queries, &layer.fc1)?;
        let activated = self.activate(&expanded, pass.queries, layer.fc1.output)?;
        self.project_residual(&activated, pass.queries, &layer.fc2, hidden)?;
        Ok(())
    }

    /// `encoder` is `[rows, 1024]` including padded rows. Returns embedding, layer 0 and logits.
    pub fn decode(
        &self,
        encoder: &[f32],
        valid: usize,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        require_prompt_length(tokens.len())?;
        require_token_ids(tokens, self.vocab)?;
        let (keys, valid_keys) = self.encoder_rows(encoder.len(), valid)?;
        ensure!(
            encoder.iter().all(|x| x.is_finite()),
            "non-finite encoder state"
        );
        let encoder_state = self.stream.clone_htod(encoder)?;
        self.decode_device(&encoder_state, keys, valid_keys, tokens)
    }

    fn decode_device(
        &self,
        encoder_state: &CudaSlice<f32>,
        keys: u32,
        valid_keys: u32,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let queries = u32::try_from(tokens.len()).context("decoder sequence length")?;
        let token_index: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let position_index: Vec<i32> = (0..queries as i32).collect();
        let mut hidden = self.gather(&self.embed, &token_index, self.vocab)?;
        let positions = self.gather(&self.positions, &position_index, MAX_POSITIONS as u32)?;
        self.residual(&mut hidden, &positions, 1.0)?;
        hidden = self.normalize(&hidden, queries, &self.embedding_norm)?;
        let embeddings = self.stream.clone_dtoh(&hidden)?;
        let self_attn = self.new_attention(queries, queries)?;
        let cross_attn = self.new_attention(queries, keys)?;
        let pass = Pass {
            encoder: encoder_state,
            queries,
            keys,
            valid: valid_keys,
            self_attn: &self_attn,
            cross_attn: &cross_attn,
        };
        let mut layer0 = None;
        for (index, layer) in self.layers.iter().enumerate() {
            self.layer(layer, &mut hidden, &pass)?;
            if index == 0 {
                layer0 = Some(self.stream.clone_dtoh(&hidden)?);
            }
        }
        hidden = self.normalize(&hidden, queries, &self.norm)?;
        let logits = self.linear(&hidden, queries, &self.proj)?;
        Ok((
            embeddings,
            layer0.context("decoder layer 0 missing")?,
            self.stream.clone_dtoh(&logits)?,
        ))
    }

    /// Mel is `[frames, 128]`. `valid_frames` is the unpadded frame count.
    pub fn logits_from_mel(
        &self,
        mel: &[f32],
        valid_frames: usize,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        require_prompt_length(tokens.len())?;
        require_token_ids(tokens, self.vocab)?;
        let encoded = self.encoder.encode_device(mel, valid_frames, 0)?;
        self.encoder.check_device_encoder(&encoded.hidden)?;
        let (rows, valid) = self.encoder_rows(encoded.hidden.len(), encoded.valid)?;
        self.decode_device(&encoded.hidden, rows, valid, tokens)
    }
}
