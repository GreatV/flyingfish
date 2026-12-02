//! Sophon audio tower and Ultravox projector on shared GPU ops.
//! Batch is 1. Mel is 128 by 100. Head dimension is 64.

use super::contracts::{self, RowDomain, SeqRef, Tensor, TensorMut};
use super::copy::{self, Rect};
use super::cubin;
use super::flash::{Flash, Query, Score, Shape};
use super::linear::LinearBiasMode;
use super::ops::{self, CommonOpsRef, GeluMode, RmsMode, RmsOptions};
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use crate::sophon::{AudioActivation, AudioStack};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::sync::Arc;

const MEL_BINS: usize = 128;
const CHUNK: usize = 100;
const CONV_HIDDEN: usize = 480;
const D_MODEL: usize = 896;
const HEADS: usize = 14;
const HD: usize = 64;
const FFN: usize = 3584;
const LAYERS: usize = 18;
const TIME: usize = 13;
const FREQ3: usize = 16;
const FLAT_IN: usize = 7680;
const PROJ_ROWS: usize = 7;
const STACK: usize = 2;
const DIN: usize = 1792;
const PROJ_HID: usize = 4096;
const MID: usize = 2048;
const TEXT: usize = 5120;
const MAX_CONV: usize = 1_536_000;
const HIDDEN: usize = TIME * D_MODEL;
const FFN_N: usize = TIME * FFN;
const FLAT_N: usize = TIME * FLAT_IN;
const STACK_N: usize = PROJ_ROWS * DIN;
const PROJ_H_N: usize = PROJ_ROWS * PROJ_HID;
const MID_N: usize = PROJ_ROWS * MID;
const TEXT_N: usize = PROJ_ROWS * TEXT;
const LN_EPS: f32 = 1e-5;
const RMS_EPS: f32 = 1e-6;
const ROWS_ENC: u32 = 13;
const ROWS_PROJ: u32 = 7;
const DIM: u32 = 896;
const FFN_U: u32 = 3584;
const FLAT_U: u32 = 7680;
const DIN_U: u32 = 1792;
const HID_U: u32 = 4096;
const MID_U: u32 = 2048;
const TEXT_U: u32 = 5120;
const META: [i32; 8] = [0, 7, 7, 7, 1, 0, 0, 0];

const fn stride2(n: usize) -> usize {
    n.div_ceil(2)
}

const _: () = assert!(MAX_CONV == 64 * 50 * 480);
const _: () = assert!(stride2(stride2(stride2(128))) == FREQ3);
const _: () = assert!(stride2(stride2(stride2(100))) == TIME);
const _: () = assert!(FLAT_IN == CONV_HIDDEN * FREQ3);
const _: () = assert!(D_MODEL == HEADS * HD);
const _: () = assert!(HIDDEN == HEADS * TIME * HD);
const _: () = assert!(HIDDEN.is_multiple_of(8) && FFN_N.is_multiple_of(8));
const _: () = assert!(DIN.is_multiple_of(8) && MID.is_multiple_of(8) && PROJ_HID.is_multiple_of(8));
const _: () = assert!(TIME.div_ceil(STACK) == PROJ_ROWS);
const _: () = assert!(META[1] as usize == PROJ_ROWS);

#[derive(Clone, Copy)]
struct ConvGeom {
    height: u32,
    width: u32,
    in_channels: u32,
    out_channels: u32,
}

#[derive(Clone, Copy)]
struct Gemm {
    rows: u32,
    output: u32,
    input: u32,
}

struct NormIn<'a> {
    x: &'a CudaSlice<bf16>,
    weight: &'a CudaSlice<bf16>,
    bias: &'a CudaSlice<bf16>,
    y: &'a CudaSlice<bf16>,
    rows: u32,
    cols: u32,
    eps: f32,
}

struct Proj<'a> {
    weight: &'a CudaSlice<bf16>,
    bias: &'a CudaSlice<bf16>,
    x: &'a CudaSlice<bf16>,
    spec: Gemm,
}

struct Kernels {
    conv: CudaFunction,
    transpose_f32: CudaFunction,
    transpose_bf16: CudaFunction,
    pack: CudaFunction,
    upcast: CudaFunction,
    downcast: CudaFunction,
    residual: CudaFunction,
}

struct LayerW {
    norm1_w: CudaSlice<bf16>,
    norm1_b: CudaSlice<bf16>,
    q_w: CudaSlice<bf16>,
    q_b: CudaSlice<bf16>,
    k_w: CudaSlice<bf16>,
    k_b: CudaSlice<bf16>,
    v_w: CudaSlice<bf16>,
    v_b: CudaSlice<bf16>,
    o_w: CudaSlice<bf16>,
    o_b: CudaSlice<bf16>,
    norm2_w: CudaSlice<bf16>,
    norm2_b: CudaSlice<bf16>,
    fc1_w: CudaSlice<bf16>,
    fc1_b: CudaSlice<bf16>,
    fc2_w: CudaSlice<bf16>,
    fc2_b: CudaSlice<bf16>,
}

struct ProjW {
    ln_pre: CudaSlice<bf16>,
    linear_1: CudaSlice<bf16>,
    ln_mid: CudaSlice<bf16>,
    linear_2: CudaSlice<bf16>,
}

struct Work {
    mel: CudaSlice<bf16>,
    f32_a: CudaSlice<f32>,
    f32_b: CudaSlice<f32>,
    scratch: CudaSlice<bf16>,
    nchw: CudaSlice<bf16>,
    flat: CudaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    normed: CudaSlice<bf16>,
    q: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    ffn: CudaSlice<bf16>,
    ffn_act: CudaSlice<bf16>,
    packed_k: CudaSlice<bf16>,
    packed_v: CudaSlice<bf16>,
    stack: CudaSlice<bf16>,
    pre: CudaSlice<bf16>,
    proj_h: CudaSlice<bf16>,
    value: CudaSlice<bf16>,
    gate: CudaSlice<bf16>,
    mid: CudaSlice<bf16>,
    proj_out: CudaSlice<bf16>,
}

#[cfg(feature = "cuda")]
struct F16Bufs {
    q: CudaSlice<half::f16>,
    k: CudaSlice<half::f16>,
    v: CudaSlice<half::f16>,
    out: CudaSlice<half::f16>,
}

pub(crate) struct AudioCuda {
    stream: Arc<CudaStream>,
    blas: super::blas::Blas,
    common: CommonOpsRef,
    kernels: Kernels,
    fp16: bool,
    flash: Option<Flash>,
    #[cfg(feature = "cuda")]
    flash_f16: Option<Flash>,
    #[cfg(feature = "cuda")]
    f16: Option<F16Bufs>,
    conv1_w: CudaSlice<f32>,
    conv1_b: CudaSlice<f32>,
    conv2_w: CudaSlice<f32>,
    conv2_b: CudaSlice<f32>,
    conv3_w: CudaSlice<f32>,
    conv3_b: CudaSlice<f32>,
    conv_out_w: CudaSlice<bf16>,
    layers: Vec<LayerW>,
    ln_post_w: CudaSlice<bf16>,
    ln_post_b: CudaSlice<bf16>,
    proj: ProjW,
    sinusoid: CudaSlice<bf16>,
    zeros: CudaSlice<bf16>,
    meta: CudaSlice<i32>,
    work: Work,
}

impl AudioCuda {
    pub(crate) fn open(
        device: &super::Device,
        stack: &AudioStack,
        sinusoid: &[bf16],
        scale: f32,
    ) -> Result<Self> {
        expect_stack(stack)?;
        ensure!(sinusoid.len() == HIDDEN, "sinusoid length");
        let fp16 = device.info.arch.fp16_stored_half();
        let stream = device.stream.clone();
        let kernels = load_kernels(&device.ctx)?;
        let common = CommonOpsRef::new(&device.ctx)?;
        let blas = new_blas(device, &stream)?;
        let narrow = fp16;
        let conv1_w = upload_f32(&stream, "audio_tower.conv2d1.weight", &stack.conv1_w)?;
        let conv1_b = upload_f32(&stream, "audio_tower.conv2d1.bias", &stack.conv1_b)?;
        let conv2_w = upload_f32(&stream, "audio_tower.conv2d2.weight", &stack.conv2_w)?;
        let conv2_b = upload_f32(&stream, "audio_tower.conv2d2.bias", &stack.conv2_b)?;
        let conv3_w = upload_f32(&stream, "audio_tower.conv2d3.weight", &stack.conv3_w)?;
        let conv3_b = upload_f32(&stream, "audio_tower.conv2d3.bias", &stack.conv3_b)?;
        let conv_out_w = upload_bf16(
            &stream,
            "audio_tower.conv_out.weight",
            &stack.conv_out_w,
            narrow,
        )?;
        let layers = upload_layers(&stream, stack, narrow)?;
        let ln_post_w = upload_bf16(
            &stream,
            "audio_tower.ln_post.weight",
            &stack.ln_post_w,
            narrow,
        )?;
        let ln_post_b = upload_bf16(
            &stream,
            "audio_tower.ln_post.bias",
            &stack.ln_post_b,
            narrow,
        )?;
        let proj = ProjW {
            ln_pre: upload_bf16(
                &stream,
                "multi_modal_projector.ln_pre.weight",
                &stack.projector.ln_pre,
                narrow,
            )?,
            linear_1: upload_bf16(
                &stream,
                "multi_modal_projector.linear_1.weight",
                &stack.projector.linear_1,
                narrow,
            )?,
            ln_mid: upload_bf16(
                &stream,
                "multi_modal_projector.ln_mid.weight",
                &stack.projector.ln_mid,
                narrow,
            )?,
            linear_2: upload_bf16(
                &stream,
                "multi_modal_projector.linear_2.weight",
                &stack.projector.linear_2,
                narrow,
            )?,
        };
        let sinusoid = upload_bf16(&stream, "sinusoid", sinusoid, narrow)?;
        let zeros = stream.alloc_zeros::<bf16>(TEXT)?;
        let meta = stream.clone_htod(&META)?;
        let work = alloc_work(&stream)?;
        let score = Score::from_tokens(scale, None)?;
        let flash = if fp16 {
            None
        } else {
            Some(Flash::new_with_score(
                stream.clone(),
                TIME,
                HEADS,
                HEADS,
                HD,
                score,
                TIME,
            )?)
        };
        #[cfg(feature = "cuda")]
        let flash_f16 = if fp16 {
            Some(Flash::new_f16(
                stream.clone(),
                TIME,
                HEADS,
                HEADS,
                HD,
                score,
            )?)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let f16 = if fp16 {
            Some(F16Bufs {
                q: stream.alloc_zeros(HIDDEN)?,
                k: stream.alloc_zeros(HIDDEN)?,
                v: stream.alloc_zeros(HIDDEN)?,
                out: stream.alloc_zeros(HIDDEN)?,
            })
        } else {
            None
        };
        let mut audio = Self {
            stream,
            blas,
            common,
            kernels,
            fp16,
            flash,
            #[cfg(feature = "cuda")]
            flash_f16,
            #[cfg(feature = "cuda")]
            f16,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv_out_w,
            layers,
            ln_post_w,
            ln_post_b,
            proj,
            sinusoid,
            zeros,
            meta,
            work,
        };
        audio.bind()?;
        Ok(audio)
    }

    pub(crate) fn forward(&mut self, mel: &[bf16], split_last: bool) -> Result<Vec<bf16>> {
        self.stage_mel(mel)?;
        self.conv_stage(
            0,
            ConvGeom {
                height: 128,
                width: 100,
                in_channels: 1,
                out_channels: 480,
            },
        )?;
        self.conv_stage(
            1,
            ConvGeom {
                height: 64,
                width: 50,
                in_channels: 480,
                out_channels: 480,
            },
        )?;
        self.conv_stage(
            2,
            ConvGeom {
                height: 32,
                width: 25,
                in_channels: 480,
                out_channels: 480,
            },
        )?;
        self.permute()?;
        self.project_conv_out()?;
        self.add_sinusoid()?;
        for index in 0..LAYERS {
            self.layer(index, split_last)?;
        }
        self.project_out()?;
        let AudioCuda { stream, work, .. } = self;
        let out = stream.clone_dtoh(&work.proj_out)?;
        Ok(out)
    }

    fn stage_mel(&mut self, mel: &[bf16]) -> Result<()> {
        ensure!(mel.len() == MEL_BINS * CHUNK, "audio chunk length");
        let narrowed = if self.fp16 {
            Some(narrow_audio("mel", mel)?)
        } else {
            require_finite("mel", mel)?;
            None
        };
        let values = narrowed.as_deref().unwrap_or(mel);
        let AudioCuda { stream, work, .. } = self;
        let out = stream.memcpy_htod(values, &mut work.mel)?;
        Ok(out)
    }

    fn conv_stage(&self, index: usize, geom: ConvGeom) -> Result<()> {
        let stream = &self.stream;
        let src = if geom.in_channels == 1 {
            pointer(&self.work.mel, stream)
        } else {
            pointer(&self.work.nchw, stream)
        };
        let (weight, bias) = match index {
            0 => (
                pointer(&self.conv1_w, stream),
                pointer(&self.conv1_b, stream),
            ),
            1 => (
                pointer(&self.conv2_w, stream),
                pointer(&self.conv2_b, stream),
            ),
            2 => (
                pointer(&self.conv3_w, stream),
                pointer(&self.conv3_b, stream),
            ),
            _ => bail!("audio conv index {index}"),
        };
        let count = conv_f32(stream, &self.kernels, &self.work, geom, weight, bias, src)?;
        gelu_exact(&self.common, stream, &self.work, count)
    }

    fn permute(&self) -> Result<()> {
        let stream = &self.stream;
        let src = pointer(&self.work.nchw, stream);
        let dst = pointer(&self.work.flat, stream);
        // NCHW [480, 16, 13] is [7680, 13]. transpose_bf16 writes [13, 7680].
        launch_transpose_bf16(
            stream,
            &self.kernels.transpose_bf16,
            src,
            dst,
            i64::try_from(FLAT_IN)?,
            i64::try_from(TIME)?,
        )
    }

    fn project_conv_out(&self) -> Result<()> {
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &self.conv_out_w,
                bias: &self.zeros,
                x: &self.work.flat,
                spec: Gemm {
                    rows: ROWS_ENC,
                    output: DIM,
                    input: FLAT_U,
                },
            },
            &self.work.hidden,
        )
    }

    fn add_sinusoid(&mut self) -> Result<()> {
        add_residual(self, ResidualSrc::Sinusoid)
    }

    fn layer(&mut self, index: usize, split_last: bool) -> Result<()> {
        self.norm(index, true)?;
        self.qkv(index)?;
        self.attend_all(split_last)?;
        self.out_proj(index)?;
        self.add_normed()?;
        self.norm(index, false)?;
        self.ffn(index)?;
        self.add_normed()
    }

    fn norm(&self, index: usize, first: bool) -> Result<()> {
        let layer = &self.layers[index];
        let (weight, bias) = if first {
            (&layer.norm1_w, &layer.norm1_b)
        } else {
            (&layer.norm2_w, &layer.norm2_b)
        };
        layer_norm(
            &self.common,
            &self.stream,
            NormIn {
                x: &self.work.hidden,
                weight,
                bias,
                y: &self.work.normed,
                rows: ROWS_ENC,
                cols: DIM,
                eps: LN_EPS,
            },
        )
    }

    fn qkv(&self, index: usize) -> Result<()> {
        let layer = &self.layers[index];
        let spec = Gemm {
            rows: ROWS_ENC,
            output: DIM,
            input: DIM,
        };
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &layer.q_w,
                bias: &layer.q_b,
                x: &self.work.normed,
                spec,
            },
            &self.work.q,
        )?;
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &layer.k_w,
                bias: &layer.k_b,
                x: &self.work.normed,
                spec,
            },
            &self.work.k,
        )?;
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &layer.v_w,
                bias: &layer.v_b,
                x: &self.work.normed,
                spec,
            },
            &self.work.v,
        )
    }

    fn out_proj(&self, index: usize) -> Result<()> {
        let layer = &self.layers[index];
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &layer.o_w,
                bias: &layer.o_b,
                x: &self.work.attn,
                spec: Gemm {
                    rows: ROWS_ENC,
                    output: DIM,
                    input: DIM,
                },
            },
            &self.work.normed,
        )
    }

    fn ffn(&self, index: usize) -> Result<()> {
        let layer = &self.layers[index];
        let stream = &self.stream;
        project(
            &self.blas,
            stream,
            Proj {
                weight: &layer.fc1_w,
                bias: &layer.fc1_b,
                x: &self.work.normed,
                spec: Gemm {
                    rows: ROWS_ENC,
                    output: FFN_U,
                    input: DIM,
                },
            },
            &self.work.ffn,
        )?;
        gelu_rows(
            &self.common,
            stream,
            &self.work.ffn,
            &self.work.ffn_act,
            FFN_N,
        )?;
        project(
            &self.blas,
            stream,
            Proj {
                weight: &layer.fc2_w,
                bias: &layer.fc2_b,
                x: &self.work.ffn_act,
                spec: Gemm {
                    rows: ROWS_ENC,
                    output: DIM,
                    input: FFN_U,
                },
            },
            &self.work.normed,
        )
    }

    fn add_normed(&mut self) -> Result<()> {
        add_residual(self, ResidualSrc::Normed)
    }

    fn attend_all(&mut self, split_last: bool) -> Result<()> {
        if split_last {
            ensure!(TIME > 1, "split cu");
            self.attend(0, TIME - 1)?;
            self.attend(TIME - 1, 1)
        } else {
            self.attend(0, TIME)
        }
    }

    fn attend(&mut self, start: usize, len: usize) -> Result<()> {
        pack_kv(self, start, len)?;
        #[cfg(feature = "cuda")]
        if self.fp16 {
            return self.attend_f16(start, len);
        }
        self.attend_bf16(start, len)
    }

    fn attend_bf16(&mut self, start: usize, len: usize) -> Result<()> {
        let AudioCuda { flash, work, .. } = self;
        let flash = flash.as_mut().context("bf16 audio attention")?;
        // Packed K/V capacity is the segment length.
        flash.run_masked_with_offsets(
            Query {
                q: &work.q,
                q_row_stride: D_MODEL,
                k: &work.packed_k,
                v: &work.packed_v,
                out: &mut work.attn,
                shape: Shape {
                    rows: len,
                    start: 0,
                    q_heads: HEADS,
                    kv_heads: HEADS,
                    capacity: len,
                    head_dim: HD,
                    causal: false,
                    window_left: None,
                },
                keys: len,
                prefix: None,
                image_blocks: None,
            },
            [start * D_MODEL, 0, 0, start * D_MODEL],
        )
    }

    #[cfg(feature = "cuda")]
    fn attend_f16(&mut self, start: usize, len: usize) -> Result<()> {
        let q_from = start * D_MODEL;
        let n = len * D_MODEL;
        let q_to = q_from + n;
        let q_f = as_f16(&self.stream.clone_dtoh(&self.work.q.slice(q_from..q_to))?);
        let k_f = as_f16(&self.stream.clone_dtoh(&self.work.packed_k.slice(..n))?);
        let v_f = as_f16(&self.stream.clone_dtoh(&self.work.packed_v.slice(..n))?);
        {
            let AudioCuda {
                stream,
                f16,
                flash_f16,
                ..
            } = self;
            let bufs = f16.as_mut().context("fp16 attention buffers")?;
            stream.memcpy_htod(&q_f, &mut bufs.q.slice_mut(..n))?;
            stream.memcpy_htod(&k_f, &mut bufs.k.slice_mut(..n))?;
            stream.memcpy_htod(&v_f, &mut bufs.v.slice_mut(..n))?;
            let flash = flash_f16.as_mut().context("fp16 audio attention")?;
            let q = &bufs.q;
            let k = &bufs.k;
            let v = &bufs.v;
            let out = &mut bufs.out;
            flash.run_f16(
                &q.slice(..n),
                D_MODEL,
                &k.slice(..n),
                &v.slice(..n),
                &mut out.slice_mut(..n),
                (len, len, len),
            )?;
        }
        let out_host = self.stream.clone_dtoh(
            &self
                .f16
                .as_ref()
                .context("fp16 attention buffers")?
                .out
                .slice(..n),
        )?;
        let back = as_bf16(&out_host);
        Ok(self
            .stream
            .memcpy_htod(&back, &mut self.work.attn.slice_mut(q_from..q_to))?)
    }

    fn project_out(&mut self) -> Result<()> {
        self.ln_post()?;
        self.stack_frames()?;
        self.rms_pre()?;
        self.linear_1()?;
        self.split_halves()?;
        self.swiglu_mid()?;
        self.rms_mid()?;
        self.linear_2()
    }

    fn ln_post(&self) -> Result<()> {
        layer_norm(
            &self.common,
            &self.stream,
            NormIn {
                x: &self.work.hidden,
                weight: &self.ln_post_w,
                bias: &self.ln_post_b,
                y: &self.work.normed,
                rows: ROWS_ENC,
                cols: DIM,
                eps: LN_EPS,
            },
        )
    }

    fn stack_frames(&mut self) -> Result<()> {
        let AudioCuda { stream, work, .. } = self;
        stream.memset_zeros(&mut work.stack)?;
        copy::columns(
            stream,
            &work.normed,
            &mut work.stack,
            Rect {
                rows: PROJ_ROWS,
                width: D_MODEL,
                src_pitch: DIN,
                src_col: 0,
                dst_pitch: DIN,
                dst_col: 0,
            },
        )?;
        copy::columns(
            stream,
            &work.normed,
            &mut work.stack,
            Rect {
                rows: TIME / 2,
                width: D_MODEL,
                src_pitch: DIN,
                src_col: D_MODEL,
                dst_pitch: DIN,
                dst_col: D_MODEL,
            },
        )
    }

    fn rms_pre(&self) -> Result<()> {
        rms(
            &self.common,
            &self.stream,
            &self.meta,
            &self.proj.ln_pre,
            &self.work.stack,
            &self.work.pre,
            DIN_U,
        )
    }

    fn linear_1(&self) -> Result<()> {
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &self.proj.linear_1,
                bias: &self.zeros,
                x: &self.work.pre,
                spec: Gemm {
                    rows: ROWS_PROJ,
                    output: HID_U,
                    input: DIN_U,
                },
            },
            &self.work.proj_h,
        )
    }

    fn split_halves(&mut self) -> Result<()> {
        let AudioCuda { stream, work, .. } = self;
        copy::columns(
            stream,
            &work.proj_h,
            &mut work.value,
            Rect {
                rows: PROJ_ROWS,
                width: MID,
                src_pitch: PROJ_HID,
                src_col: 0,
                dst_pitch: MID,
                dst_col: 0,
            },
        )?;
        copy::columns(
            stream,
            &work.proj_h,
            &mut work.gate,
            Rect {
                rows: PROJ_ROWS,
                width: MID,
                src_pitch: PROJ_HID,
                src_col: MID,
                dst_pitch: MID,
                dst_col: 0,
            },
        )
    }

    fn swiglu_mid(&self) -> Result<()> {
        let stream = &self.stream;
        let rows = domain(&self.meta, stream)?;
        let x = plane(&self.work.gate, stream, ROWS_PROJ, MID_U)?;
        let up = plane(&self.work.value, stream, ROWS_PROJ, MID_U)?;
        let mut y = TensorMut(plane(&self.work.mid, stream, ROWS_PROJ, MID_U)?);
        self.common.gate.swiglu(stream, rows, x, up, &mut y)
    }

    fn rms_mid(&self) -> Result<()> {
        rms(
            &self.common,
            &self.stream,
            &self.meta,
            &self.proj.ln_mid,
            &self.work.mid,
            &self.work.value,
            MID_U,
        )
    }

    fn linear_2(&self) -> Result<()> {
        project(
            &self.blas,
            &self.stream,
            Proj {
                weight: &self.proj.linear_2,
                bias: &self.zeros,
                x: &self.work.value,
                spec: Gemm {
                    rows: ROWS_PROJ,
                    output: TEXT_U,
                    input: MID_U,
                },
            },
            &self.work.proj_out,
        )
    }

    fn bind(&mut self) -> Result<()> {
        let AudioCuda {
            blas,
            stream,
            zeros,
            layers,
            ..
        } = self;
        prepare(
            blas,
            stream,
            zeros,
            Gemm {
                rows: ROWS_ENC,
                output: DIM,
                input: FLAT_U,
            },
        )?;
        prepare(
            blas,
            stream,
            zeros,
            Gemm {
                rows: ROWS_PROJ,
                output: HID_U,
                input: DIN_U,
            },
        )?;
        prepare(
            blas,
            stream,
            zeros,
            Gemm {
                rows: ROWS_PROJ,
                output: TEXT_U,
                input: MID_U,
            },
        )?;
        let q = Gemm {
            rows: ROWS_ENC,
            output: DIM,
            input: DIM,
        };
        let fc1 = Gemm {
            rows: ROWS_ENC,
            output: FFN_U,
            input: DIM,
        };
        let fc2 = Gemm {
            rows: ROWS_ENC,
            output: DIM,
            input: FFN_U,
        };
        for layer in layers.iter() {
            prepare(blas, stream, &layer.q_b, q)?;
            prepare(blas, stream, &layer.k_b, q)?;
            prepare(blas, stream, &layer.v_b, q)?;
            prepare(blas, stream, &layer.o_b, q)?;
            prepare(blas, stream, &layer.fc1_b, fc1)?;
            prepare(blas, stream, &layer.fc2_b, fc2)?;
        }
        Ok(())
    }
}

enum ResidualSrc {
    Normed,
    Sinusoid,
}

fn add_residual(audio: &mut AudioCuda, src: ResidualSrc) -> Result<()> {
    let n = i32::try_from(HIDDEN)?;
    let AudioCuda {
        stream,
        kernels,
        work,
        sinusoid,
        ..
    } = audio;
    let src_ptr = match src {
        ResidualSrc::Normed => pointer(&work.normed, stream),
        ResidualSrc::Sinusoid => pointer(sinusoid, stream),
    };
    let dst = pointer(&work.hidden, stream);
    unsafe {
        stream
            .launch_builder(&kernels.residual)
            .arg(&dst)
            .arg(&src_ptr)
            .arg(&n)
            .launch(ops::flat(HIDDEN))?;
    }
    Ok(())
}

fn pack_kv(audio: &AudioCuda, start: usize, len: usize) -> Result<()> {
    let stream = &audio.stream;
    let src_k = ptr_at(&audio.work.k, stream, start * D_MODEL)?;
    let src_v = ptr_at(&audio.work.v, stream, start * D_MODEL)?;
    let dst_k = pointer(&audio.work.packed_k, stream);
    let dst_v = pointer(&audio.work.packed_v, stream);
    launch_pack(stream, &audio.kernels.pack, src_k, dst_k, len)?;
    launch_pack(stream, &audio.kernels.pack, src_v, dst_v, len)
}

fn conv_f32(
    stream: &Arc<CudaStream>,
    kernels: &Kernels,
    work: &Work,
    geom: ConvGeom,
    weight: u64,
    bias: u64,
    src: u64,
) -> Result<usize> {
    let in_count = geom.in_elems()?;
    let out_h = stride2_u32(geom.height);
    let out_w = stride2_u32(geom.width);
    let out_count =
        usize::try_from(out_h)? * usize::try_from(out_w)? * usize::try_from(geom.out_channels)?;
    ensure!(
        out_count > 0 && out_count <= MAX_CONV,
        "conv elements {out_count}"
    );
    let a = pointer(&work.f32_a, stream);
    let b = pointer(&work.f32_b, stream);
    let scratch = pointer(&work.scratch, stream);
    launch_upcast(stream, &kernels.upcast, src, a, u32::try_from(in_count)?)?;
    let (nhwc, nchw) = if geom.in_channels == 1 {
        launch_conv(stream, &kernels.conv, a, weight, bias, b, geom)?;
        (b, a)
    } else {
        let spatial = i64::from(geom.height) * i64::from(geom.width);
        launch_transpose_f32(
            stream,
            &kernels.transpose_f32,
            a,
            b,
            i64::from(geom.in_channels),
            spatial,
        )?;
        launch_conv(stream, &kernels.conv, b, weight, bias, a, geom)?;
        (a, b)
    };
    let out_spatial = i64::from(out_h) * i64::from(out_w);
    launch_transpose_f32(
        stream,
        &kernels.transpose_f32,
        nhwc,
        nchw,
        out_spatial,
        i64::from(geom.out_channels),
    )?;
    launch_downcast(
        stream,
        &kernels.downcast,
        nchw,
        scratch,
        u32::try_from(out_count)?,
    )?;
    Ok(out_count)
}

fn gelu_exact(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    work: &Work,
    count: usize,
) -> Result<()> {
    let src = flat_tensor(&work.scratch, stream, count)?;
    let mut dst = TensorMut(flat_tensor(&work.nchw, stream, count)?);
    common.gate.gelu(stream, src, &mut dst, GeluMode::Exact)
}

fn gelu_rows(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    src: &CudaSlice<bf16>,
    dst: &CudaSlice<bf16>,
    count: usize,
) -> Result<()> {
    let x = flat_tensor(src, stream, count)?;
    let mut y = TensorMut(flat_tensor(dst, stream, count)?);
    common.gate.gelu(stream, x, &mut y, GeluMode::Exact)
}

fn layer_norm(common: &CommonOpsRef, stream: &Arc<CudaStream>, spec: NormIn<'_>) -> Result<()> {
    let input = plane(spec.x, stream, spec.rows, spec.cols)?;
    let w = vector(spec.weight, stream)?;
    let b = vector(spec.bias, stream)?;
    let mut output = TensorMut(plane(spec.y, stream, spec.rows, spec.cols)?);
    common
        .norm
        .layer_norm(stream, input, w, b, &mut output, spec.eps)
}

fn rms(
    common: &CommonOpsRef,
    stream: &Arc<CudaStream>,
    meta: &CudaSlice<i32>,
    weight: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &CudaSlice<bf16>,
    cols: u32,
) -> Result<()> {
    let rows = domain(meta, stream)?;
    let input = plane(x, stream, ROWS_PROJ, cols)?;
    let w = vector(weight, stream)?;
    let mut output = TensorMut(plane(y, stream, ROWS_PROJ, cols)?);
    common.norm.rms_with(
        stream,
        rows,
        input,
        w,
        &mut output,
        RmsOptions {
            mode: RmsMode::Standard,
            eps: RMS_EPS,
        },
    )
}

fn project(
    blas: &super::blas::Blas,
    stream: &Arc<CudaStream>,
    call: Proj<'_>,
    output: &CudaSlice<bf16>,
) -> Result<()> {
    let weight = matrix(call.weight, stream, call.spec.output, call.spec.input)?;
    let bias = bias_tensor(call.bias, stream, call.spec.output)?;
    let input = matrix(call.x, stream, call.spec.rows, call.spec.input)?;
    let mut y = TensorMut(matrix(output, stream, call.spec.rows, call.spec.output)?);
    blas.linear_biased(
        weight,
        bias,
        input,
        &mut y,
        LinearBiasMode::BeforeOutputRound,
    )
}

fn prepare(
    blas: &mut super::blas::Blas,
    stream: &Arc<CudaStream>,
    bias: &CudaSlice<bf16>,
    spec: Gemm,
) -> Result<()> {
    let bias = bias_tensor(bias, stream, spec.output)?;
    blas.prepare_biased(
        spec.rows,
        spec.output,
        spec.input,
        bias,
        LinearBiasMode::BeforeOutputRound,
    )
}

fn domain(meta: &CudaSlice<i32>, stream: &Arc<CudaStream>) -> Result<RowDomain> {
    let (ptr, _guard) = meta.device_ptr(stream);
    Ok(RowDomain {
        meta: SeqRef { ptr },
        row_base: 0,
        row_capacity: ROWS_PROJ,
    })
}

fn matrix(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: u32,
    cols: u32,
) -> Result<Tensor<bf16, 2>> {
    contracts::view(slice, stream, 0, [rows, cols], [u64::from(cols), 1])
}

fn plane(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: u32,
    cols: u32,
) -> Result<Tensor<bf16, 3>> {
    let cols64 = u64::from(cols);
    contracts::view(slice, stream, 0, [rows, 1, cols], [cols64, cols64, 1])
}

fn vector(slice: &CudaSlice<bf16>, stream: &Arc<CudaStream>) -> Result<Tensor<bf16, 1>> {
    let n = u32::try_from(slice.len())?;
    contracts::view(slice, stream, 0, [n], [1])
}

fn bias_tensor(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    width: u32,
) -> Result<Tensor<bf16, 1>> {
    ensure!(
        usize::try_from(width)? <= slice.len(),
        "bias prefix {width}"
    );
    contracts::view(slice, stream, 0, [width], [1])
}

fn flat_tensor(
    slice: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    count: usize,
) -> Result<Tensor<bf16, 3>> {
    let n = u32::try_from(count)?;
    contracts::view(slice, stream, 0, [n, 1, 1], [1, 1, 1])
}

fn pointer<T>(b: &CudaSlice<T>, s: &Arc<CudaStream>) -> u64 {
    b.device_ptr(s).0
}

fn ptr_at(slice: &CudaSlice<bf16>, stream: &Arc<CudaStream>, elems: usize) -> Result<u64> {
    let bytes = u64::try_from(elems.checked_mul(2).context("audio offset")?)?;
    pointer(slice, stream)
        .checked_add(bytes)
        .context("audio offset")
}

fn stride2_u32(n: u32) -> u32 {
    n.div_ceil(2)
}

impl ConvGeom {
    fn in_elems(self) -> Result<usize> {
        let n = usize::try_from(self.height)?
            * usize::try_from(self.width)?
            * usize::try_from(self.in_channels)?;
        ensure!(n > 0 && n <= MAX_CONV, "conv input {n}");
        Ok(n)
    }
}

fn launch_upcast(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    count: u32,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&count)
            .launch(ops::flat(usize::try_from(count)?))?;
    }
    Ok(())
}

fn launch_downcast(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    count: u32,
) -> Result<()> {
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&count)
            .launch(ops::flat(usize::try_from(count)?))?;
    }
    Ok(())
}

fn launch_transpose_f32(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    channels: i64,
    length: i64,
) -> Result<()> {
    let n = usize::try_from(channels)? * usize::try_from(length)?;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&channels)
            .arg(&length)
            .launch(ops::flat(n))?;
    }
    Ok(())
}

fn launch_transpose_bf16(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    channels: i64,
    length: i64,
) -> Result<()> {
    launch_transpose_f32(stream, kernel, src, dst, channels, length)
}

fn launch_conv(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    weight: u64,
    bias: u64,
    dst: u64,
    geom: ConvGeom,
) -> Result<()> {
    let groups = 1u32;
    let pad = 1u32;
    let lanes = 1u32;
    let out_h = stride2_u32(geom.height);
    let out_w = stride2_u32(geom.width);
    let count =
        usize::try_from(out_h)? * usize::try_from(out_w)? * usize::try_from(geom.out_channels)?;
    // speech_conv2d_f32 time is NCHW height. speech_conv2d_f32 frequency is NCHW width.
    // valid_time equals out_time, so the kernel does not zero a tail.
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&weight)
            .arg(&bias)
            .arg(&dst)
            .arg(&geom.height)
            .arg(&geom.width)
            .arg(&geom.in_channels)
            .arg(&geom.out_channels)
            .arg(&groups)
            .arg(&out_h)
            .arg(&pad)
            .arg(&pad)
            .arg(&lanes)
            .launch(ops::flat(count))?;
    }
    Ok(())
}

fn launch_pack(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    src: u64,
    dst: u64,
    tokens: usize,
) -> Result<()> {
    let n = tokens * D_MODEL;
    let tokens = i64::try_from(tokens)?;
    let heads = i64::try_from(HEADS)?;
    let hd = i64::try_from(HD)?;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&tokens)
            .arg(&heads)
            .arg(&hd)
            .launch(ops::flat(n))?;
    }
    Ok(())
}

fn load_kernels(ctx: &Arc<crate::backend::gpu::CudaContext>) -> Result<Kernels> {
    let speech = cubin::module(ctx, "speech_ops")?;
    let common = cubin::module(ctx, "q38_common")?;
    let vision = cubin::module(ctx, "vision_ops")?;
    let norm = cubin::module(ctx, "norm")?;
    Ok(Kernels {
        conv: speech.load_function("speech_conv2d_f32")?,
        transpose_f32: common.load_function("transpose_f32")?,
        transpose_bf16: common.load_function("transpose_bf16")?,
        pack: common.load_function("pack_heads_bf16")?,
        upcast: vision.load_function("vision_upcast_f32")?,
        downcast: vision.load_function("vision_downcast_f32_to_bf16_checked")?,
        residual: norm.load_function("residual")?,
    })
}

#[cfg(feature = "cuda")]
fn new_blas(device: &super::Device, _stream: &Arc<CudaStream>) -> Result<super::blas::Blas> {
    let ops = super::ops::Ops::new(&device.ctx)?;
    let closure = std::rc::Rc::new(super::closure::Closure::new(false, "sophon audio".into()));
    let runtime = std::env::temp_dir();
    super::blas::Blas::new(device, &ops, &runtime, closure)
}

#[cfg(feature = "rocm")]
fn new_blas(_device: &super::Device, stream: &Arc<CudaStream>) -> Result<super::blas::Blas> {
    super::blas::Blas::new(stream.clone())
}

fn alloc_work(stream: &Arc<CudaStream>) -> Result<Work> {
    Ok(Work {
        mel: stream.alloc_zeros(MEL_BINS * CHUNK)?,
        f32_a: stream.alloc_zeros(MAX_CONV)?,
        f32_b: stream.alloc_zeros(MAX_CONV)?,
        scratch: stream.alloc_zeros(MAX_CONV)?,
        nchw: stream.alloc_zeros(MAX_CONV)?,
        flat: stream.alloc_zeros(FLAT_N)?,
        hidden: stream.alloc_zeros(HIDDEN)?,
        normed: stream.alloc_zeros(HIDDEN)?,
        q: stream.alloc_zeros(HIDDEN)?,
        k: stream.alloc_zeros(HIDDEN)?,
        v: stream.alloc_zeros(HIDDEN)?,
        attn: stream.alloc_zeros(HIDDEN)?,
        ffn: stream.alloc_zeros(FFN_N)?,
        ffn_act: stream.alloc_zeros(FFN_N)?,
        packed_k: stream.alloc_zeros(HIDDEN)?,
        packed_v: stream.alloc_zeros(HIDDEN)?,
        stack: stream.alloc_zeros(STACK_N)?,
        pre: stream.alloc_zeros(STACK_N)?,
        proj_h: stream.alloc_zeros(PROJ_H_N)?,
        value: stream.alloc_zeros(MID_N)?,
        gate: stream.alloc_zeros(MID_N)?,
        mid: stream.alloc_zeros(MID_N)?,
        proj_out: stream.alloc_zeros(TEXT_N)?,
    })
}

fn upload_layers(
    stream: &Arc<CudaStream>,
    stack: &AudioStack,
    narrow: bool,
) -> Result<Vec<LayerW>> {
    let mut layers = Vec::with_capacity(LAYERS);
    for (index, layer) in stack.layers.iter().enumerate() {
        let prefix = format!("audio_tower.layers.{index}");
        layers.push(LayerW {
            norm1_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn_layer_norm.weight"),
                &layer.norm1_w,
                narrow,
            )?,
            norm1_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn_layer_norm.bias"),
                &layer.norm1_b,
                narrow,
            )?,
            q_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &layer.q_w,
                narrow,
            )?,
            q_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.q_proj.bias"),
                &layer.q_b,
                narrow,
            )?,
            k_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.k_proj.weight"),
                &layer.k_w,
                narrow,
            )?,
            k_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.k_proj.bias"),
                &layer.k_b,
                narrow,
            )?,
            v_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.v_proj.weight"),
                &layer.v_w,
                narrow,
            )?,
            v_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.v_proj.bias"),
                &layer.v_b,
                narrow,
            )?,
            o_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.out_proj.weight"),
                &layer.o_w,
                narrow,
            )?,
            o_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.out_proj.bias"),
                &layer.o_b,
                narrow,
            )?,
            norm2_w: upload_bf16(
                stream,
                &format!("{prefix}.final_layer_norm.weight"),
                &layer.norm2_w,
                narrow,
            )?,
            norm2_b: upload_bf16(
                stream,
                &format!("{prefix}.final_layer_norm.bias"),
                &layer.norm2_b,
                narrow,
            )?,
            fc1_w: upload_bf16(
                stream,
                &format!("{prefix}.fc1.weight"),
                &layer.fc1_w,
                narrow,
            )?,
            fc1_b: upload_bf16(stream, &format!("{prefix}.fc1.bias"), &layer.fc1_b, narrow)?,
            fc2_w: upload_bf16(
                stream,
                &format!("{prefix}.fc2.weight"),
                &layer.fc2_w,
                narrow,
            )?,
            fc2_b: upload_bf16(stream, &format!("{prefix}.fc2.bias"), &layer.fc2_b, narrow)?,
        });
    }
    Ok(layers)
}

fn upload_bf16(
    stream: &Arc<CudaStream>,
    name: &str,
    values: &[bf16],
    narrow: bool,
) -> Result<CudaSlice<bf16>> {
    if narrow {
        let host = narrow_audio(name, values)?;
        Ok(stream.clone_htod(&host)?)
    } else {
        require_finite(name, values)?;
        Ok(stream.clone_htod(values)?)
    }
}

fn upload_f32(stream: &Arc<CudaStream>, name: &str, values: &[bf16]) -> Result<CudaSlice<f32>> {
    require_finite(name, values)?;
    let host: Vec<f32> = values.iter().copied().map(bf16::to_f32).collect();
    let out = stream.clone_htod(&host)?;
    Ok(out)
}

fn require_finite(name: &str, values: &[bf16]) -> Result<()> {
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        bail!("non-finite {name} index {index}");
    }
    Ok(())
}

fn narrow_audio(name: &str, values: &[bf16]) -> Result<Vec<bf16>> {
    let mut out = Vec::with_capacity(values.len());
    for (index, value) in values.iter().copied().enumerate() {
        let x = value.to_f32();
        if !x.is_finite() {
            bail!("non-finite {name} index {index}");
        }
        if x.abs() > 65504.0 {
            bail!("{name} index {index} exceeds fp16 finite range");
        }
        out.push(bf16::from_bits(half::f16::from_f32(x).to_bits()));
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn as_f16(values: &[bf16]) -> Vec<half::f16> {
    values
        .iter()
        .map(|value| half::f16::from_bits(value.to_bits()))
        .collect()
}

#[cfg(feature = "cuda")]
fn as_bf16(values: &[half::f16]) -> Vec<bf16> {
    values
        .iter()
        .map(|value| bf16::from_bits(value.to_bits()))
        .collect()
}

fn expect_stack(stack: &AudioStack) -> Result<()> {
    ensure!(
        stack.mel_bins == MEL_BINS
            && stack.conv_hidden == CONV_HIDDEN
            && stack.d_model == D_MODEL
            && stack.n_window == 50
            && stack.max_positions == TIME
            && stack.layers.len() == LAYERS
            && stack.conv1_w.len() == CONV_HIDDEN * 9
            && stack.conv2_w.len() == CONV_HIDDEN * CONV_HIDDEN * 9
            && stack.conv3_w.len() == CONV_HIDDEN * CONV_HIDDEN * 9
            && stack.conv_out_w.len() == D_MODEL * FLAT_IN
            && stack.ln_post_w.len() == D_MODEL
            && stack.ln_post_b.len() == D_MODEL
            && stack.projector.stack == STACK
            && stack.projector.ln_pre.len() == DIN
            && stack.projector.linear_1.len() == PROJ_HID * DIN
            && stack.projector.ln_mid.len() == MID
            && stack.projector.linear_2.len() == TEXT * MID,
        "audio stack shape"
    );
    ensure!(
        stack.layers.iter().all(|layer| {
            layer.activation == AudioActivation::GeluExact
                && layer.heads == HEADS
                && layer.q_w.len() == D_MODEL * D_MODEL
                && layer.fc1_w.len() == FFN * D_MODEL
                && layer.fc2_w.len() == D_MODEL * FFN
        }),
        "audio layer shape"
    );
    Ok(())
}
