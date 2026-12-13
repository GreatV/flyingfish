use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::SeqRef;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::engine::*;
use crate::backend::gpu::ops::attention::decode::GqaDecodeInput;
use crate::backend::gpu::ops::common::AddRmsNorm;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::weights::LoopvlVisionWeights;
use crate::backend::gpu::{CudaFunction, DevicePtr};

pub(in crate::backend::gpu::engine) struct Runtime {
    initial: CudaSlice<bf16>,
    high: CudaSlice<bf16>,
    low: CudaSlice<bf16>,
    rope: CudaSlice<bf16>,
    fp16_store: bool,
    prefix: usize,
    meta: CudaSlice<i32>,
    embed: CudaFunction,
    embed_fault: crate::backend::gpu::ops::common::Fp16Fault,
    program: Vec<(bool, usize)>,
    vision: VisionRuntime,
    vision_attention: Flash,
    vision_weights: LoopvlVisionWeights,
    media: Option<Media>,
    #[cfg(test)]
    control: u8,
}

struct Media {
    work: VisionWorkspace,
    anchor: CudaSlice<bf16>,
    slot: crate::media::vision_input::ImageSlot,
}

impl Runtime {
    pub(in crate::backend::gpu::engine) fn reset(
        &mut self,
        s: &Arc<CudaStream>,
        capacity: usize,
    ) -> Result<()> {
        self.media = None;
        self.prefix = 0;
        s.memcpy_htod(
            &runtime_yarn_table(
                &(0..capacity).map(|p| [p, p]).collect::<Vec<_>>(),
                self.fp16_store,
            )?,
            &mut self.rope,
        )?;
        Ok(())
    }
}

fn matrix(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 2>> {
    view(
        b,
        s,
        0,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [width as u64, 1],
    )
}

fn vector(b: &CudaSlice<bf16>, s: &Arc<CudaStream>, width: usize) -> Result<Tensor<bf16, 1>> {
    view(b, s, 0, [u32::try_from(width)?], [1])
}

fn linear(
    blas: &Blas,
    s: &Arc<CudaStream>,
    w: &CudaSlice<bf16>,
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
) -> Result<()> {
    let phase = if x.shape[0] == 1 {
        crate::plan::op_contract::ExecutionPhase::Decode
    } else {
        crate::plan::op_contract::ExecutionPhase::Prefill
    };
    blas.linear_typed(
        phase,
        LinearWeightRef::Bf16(matrix(w, s, y.shape[1] as usize, x.shape[1] as usize)?),
        x,
        &mut TensorMut(y),
    )
}

fn runtime_yarn_table(positions: &[[usize; 2]], fp16_store: bool) -> Result<Vec<bf16>> {
    let mut table = yarn_table(positions);
    if fp16_store {
        crate::format::tensors::bf16_table_to_runtime_half("LoopVL yarn_table", &mut table)?;
    }
    Ok(table)
}

fn yarn_table(positions: &[[usize; 2]]) -> Vec<bf16> {
    let correction = |rotations: f32| {
        128.0 * (4096.0 / (rotations * 2.0 * std::f32::consts::PI)).ln() / (2.0 * 10000.0f32.ln())
    };
    let low = correction(32.0).floor().max(0.0);
    let high = correction(1.0).ceil().min(127.0);
    let inv: Vec<_> = (0..64)
        .map(|d| {
            let extrapolation = 1.0 / 10000.0f32.powf((2 * d) as f32 / 128.0);
            let ramp = ((d as f32 - low) / (high - low)).clamp(0.0, 1.0);
            bf16::from_f32(extrapolation / 2.0 * ramp + extrapolation * (1.0 - ramp)).to_f32()
        })
        .collect();
    let scale = (0.1 * 2.0f64.ln() + 1.0) as f32;
    positions
        .iter()
        .flat_map(|axes| {
            let inv = &inv;
            (0..256).map(move |d| {
                let p = axes[d / 128];
                let angle = p as f32 * inv[d % 64];
                bf16::from_f32(if d % 128 < 64 {
                    angle.cos() * scale
                } else {
                    angle.sin() * scale
                })
            })
        })
        .collect()
}

struct VisionWorkspace {
    x: CudaSlice<bf16>,
    n: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
    gu: CudaSlice<bf16>,
    act: CudaSlice<bf16>,
    k: CudaSlice<bf16>,
    v: CudaSlice<bf16>,
    positions: CudaSlice<i32>,
    start: CudaSlice<i32>,
    meta: CudaSlice<i32>,
    f32_a: CudaSlice<f32>,
    f32_b: CudaSlice<f32>,
    f32_c: CudaSlice<f32>,
    projected_f32: CudaSlice<f32>,
    projected_bf16: CudaSlice<bf16>,
    instruction: CudaSlice<bf16>,
    gates: CudaSlice<bf16>,
    gate_query: CudaSlice<f32>,
}

impl VisionWorkspace {
    fn new(s: &Arc<CudaStream>, rows: usize) -> Result<Self> {
        Ok(Self {
            x: s.alloc_zeros(rows * 1024)?,
            n: s.alloc_zeros(rows * 1024)?,
            qkv: s.alloc_zeros(rows * 4096)?,
            attn: s.alloc_zeros(rows * 2048)?,
            out: s.alloc_zeros(rows * 1024)?,
            gu: s.alloc_zeros(rows * 6144)?,
            act: s.alloc_zeros(rows * 3072)?,
            k: s.alloc_zeros(rows * 1024)?,
            v: s.alloc_zeros(rows * 1024)?,
            positions: s.alloc_zeros(rows * 2)?,
            start: s.alloc_zeros(1)?,
            meta: s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?,
            f32_a: s.alloc_zeros(rows * 1536)?,
            f32_b: s.alloc_zeros(rows * 1536)?,
            f32_c: s.alloc_zeros(rows * 1536)?,
            projected_f32: s.alloc_zeros(rows * 1536)?,
            projected_bf16: s.alloc_zeros(rows * 1536)?,
            instruction: s.alloc_zeros(1536)?,
            gates: s.alloc_zeros(rows)?,
            gate_query: s.alloc_zeros(256)?,
        })
    }
}

struct VisionEncoderCall<'a> {
    weights: &'a LoopvlVisionWeights,
    pixels: &'a CudaSlice<bf16>,
    rows: usize,
    grid_h: usize,
    grid_w: usize,
}

struct ReinjectCall<'a> {
    weights: &'a LoopvlVisionWeights,
    states: &'a mut CudaSlice<bf16>,
    anchor: &'a CudaSlice<bf16>,
    visual_begin: usize,
    visual_rows: usize,
    instruction_begin: usize,
    instruction_end: usize,
    cycle: usize,
}

fn check_loopvl_vision_arch(arch: &crate::backend::setup::DeviceArchitecture) -> Result<()> {
    ensure!(
        !arch.fp16_stored_half(),
        "LoopVL vision execution requires native BF16 (sm80+); {arch} uses FP16 half storage and published vision encoder activations overflow IEEE FP16 max (65504.0) from layer 19 (99840..4816896)"
    );
    Ok(())
}

struct VisionRuntime {
    #[cfg(test)]
    reinjection_calls: std::cell::Cell<usize>,
    #[cfg(test)]
    encoder_calls: std::cell::Cell<usize>,
    #[cfg(test)]
    projector_calls: std::cell::Cell<usize>,
    arch: Option<crate::backend::setup::DeviceArchitecture>,
    rope_2d: CudaFunction,
    rotary: CudaFunction,
    rope_fault: crate::backend::gpu::ops::common::Fp16Fault,
    upcast: CudaFunction,
    bias: CudaFunction,
    bias_gelu: CudaFunction,
    rms_scale: CudaFunction,
    add_row_silu: CudaFunction,
    gate_round: CudaFunction,
    masked_mean: CudaFunction,
    anchor: CudaFunction,
    common: CommonOpsRef,
    ops: Ops,
}

fn f32_weight(
    bytes: &CudaSlice<u8>,
    s: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<f32, 2>> {
    ensure!(
        bytes.len() == rows * width * 4,
        "FP32 weight byte extent mismatch"
    );
    unsafe {
        Tensor::new(
            bytes.device_ptr(s).0,
            [rows as u32, width as u32],
            [width as u64, 1],
            bytes.len() as u64,
        )
    }
}

fn matrix32(
    b: &CudaSlice<f32>,
    s: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<f32, 2>> {
    view(
        b,
        s,
        0,
        [u32::try_from(rows)?, u32::try_from(width)?],
        [width as u64, 1],
    )
}

impl VisionRuntime {
    fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let arch = Some(crate::backend::setup::DeviceArchitecture::Cuda(
            cubin::capability(ctx)?,
        ));
        #[cfg(not(feature = "cuda"))]
        let arch = None;
        let rope = cubin::module(ctx, "rope")?;
        let vision = cubin::module(ctx, "vision_ops")?;
        let mut ops = Ops::new_with_swiglu_rounding(ctx, crate::model_spec::SwigluRounding::Twice)?;
        let norm = cubin::module(ctx, "norm")?;
        ops.add_norm = cubin::bind(&norm, "norm", "add_rmsnorm_bf16")?;
        Ok(Self {
            #[cfg(test)]
            reinjection_calls: std::cell::Cell::new(0),
            #[cfg(test)]
            encoder_calls: std::cell::Cell::new(0),
            #[cfg(test)]
            projector_calls: std::cell::Cell::new(0),
            arch,
            rope_2d: cubin::bind(&rope, "rope", "rope_2d_qk")?,
            rotary: cubin::bind(&rope, "rope", "rope_table_kv")?,
            rope_fault: crate::backend::gpu::ops::common::fp16_fault(ctx, &rope, "LoopVL rotary")?,
            upcast: cubin::bind(&vision, "vision_ops", "vision_upcast_f32")?,
            bias: cubin::bind(&vision, "vision_ops", "vision_bias_f32")?,
            bias_gelu: cubin::bind(&vision, "vision_ops", "vision_bias_gelu_f32")?,
            rms_scale: cubin::bind(&vision, "vision_ops", "vision_rms_scale_f32")?,
            add_row_silu: cubin::bind(&vision, "vision_ops", "vision_add_row_silu_f32")?,
            gate_round: cubin::bind(&vision, "vision_ops", "vision_gate_round_bf16")?,
            masked_mean: cubin::bind(&vision, "vision_ops", "vision_masked_mean_bf16")?,
            anchor: cubin::bind(&vision, "vision_ops", "vision_anchor_reinject_bf16")?,
            common: CommonOpsRef::new(ctx)?,
            ops,
        })
    }

    fn apply_rotary(
        &self,
        s: &Arc<CudaStream>,
        (qkv, k, v): (
            &mut CudaSlice<bf16>,
            &mut CudaSlice<bf16>,
            &mut CudaSlice<bf16>,
        ),
        (rope, position): (&CudaSlice<bf16>, &CudaSlice<i32>),
        shape: [i32; 6],
    ) -> Result<()> {
        let [rows, qh, kh, dim, capacity, stride] = shape;
        crate::backend::gpu::ops::common::run_fp16_fault(&self.rope_fault, s, || unsafe {
            s.launch_builder(&self.rotary)
                .arg(qkv)
                .arg(k)
                .arg(v)
                .arg(rope)
                .arg(position)
                .arg(&rows)
                .arg(&qh)
                .arg(&kh)
                .arg(&dim)
                .arg(&capacity)
                .arg(&stride)
                .launch(flat((rows * (qh + kh) * (dim / 2)) as usize))?;
            Ok(())
        })
    }

    fn run_encoder(
        &self,
        blas: &mut Blas,
        attention: &mut Flash,
        s: &Arc<CudaStream>,
        work: &mut VisionWorkspace,
        call: VisionEncoderCall<'_>,
    ) -> Result<()> {
        if let Some(arch) = &self.arch {
            check_loopvl_vision_arch(arch)?;
        }
        #[cfg(test)]
        self.encoder_calls.set(self.encoder_calls.get() + 1);
        let VisionEncoderCall {
            weights,
            pixels,
            rows,
            grid_h,
            grid_w,
        } = call;
        ensure!(
            rows > 0 && rows == grid_h * grid_w && pixels.len() == rows * 588,
            "PenguinVL pixel/grid shape mismatch"
        );
        for (output, input) in [
            (1024usize, 588usize),
            (4096, 1024),
            (1024, 2048),
            (6144, 1024),
            (1024, 3072),
        ] {
            blas.prepare_request_fixed(rows as u32, output as u32, input as u32)?;
        }
        blas.prepare_biased(
            rows as u32,
            1024,
            588,
            vector(&weights.patch_bias, s, 1024)?,
            LinearBiasMode::AfterOutputRound,
        )?;
        blas.linear_biased(
            matrix(&weights.patch_weight, s, 1024, 588)?,
            vector(&weights.patch_bias, s, 1024)?,
            matrix(pixels, s, rows, 588)?,
            &mut TensorMut(matrix(&work.x, s, rows, 1024)?),
            LinearBiasMode::AfterOutputRound,
        )?;
        let positions: Vec<i32> = (0..grid_h)
            .flat_map(|r| (0..grid_w).map(move |c| (r, c)))
            .flat_map(|(r, c)| [r as i32, c as i32])
            .collect();
        let axis0: Vec<i32> = positions.iter().step_by(2).copied().collect();
        let axis1: Vec<i32> = positions.iter().skip(1).step_by(2).copied().collect();
        s.memcpy_htod(&axis0, &mut work.positions.slice_mut(..rows))?;
        s.memcpy_htod(&axis1, &mut work.positions.slice_mut(rows..rows * 2))?;
        let domain = RowDomain {
            meta: SeqRef {
                ptr: work.meta.device_ptr(s).0,
            },
            row_base: 0,
            row_capacity: rows as u32,
        };
        let rms = |weight: &CudaSlice<bf16>, input: &CudaSlice<bf16>, output: &CudaSlice<bf16>| {
            self.common.norm.rms_with(
                s,
                domain,
                view(input, s, 0, [rows as u32, 1, 1024], [1024, 1024, 1])?,
                vector(weight, s, 1024)?,
                &mut TensorMut(view(output, s, 0, [rows as u32, 1, 1024], [1024, 1024, 1])?),
                RmsOptions {
                    mode: RmsMode::Standard,
                    eps: 1e-6,
                },
            )
        };
        rms(&weights.layers[0].input_norm, &work.x, &work.n)?;
        for (index, layer) in weights.layers.iter().enumerate() {
            linear(
                blas,
                s,
                &layer.qkv,
                matrix(&work.n, s, rows, 1024)?,
                matrix(&work.qkv, s, rows, 4096)?,
            )?;
            for (offset, heads, weight) in
                [(0usize, 16usize, &layer.q_norm), (2048, 8, &layer.k_norm)]
            {
                let qk = view(
                    &work.qkv,
                    s,
                    offset,
                    [rows as u32, heads as u32, 128],
                    [4096, 128, 1],
                )?;
                self.common.norm.rms_with(
                    s,
                    domain,
                    qk,
                    vector(weight, s, 128)?,
                    &mut TensorMut(qk),
                    RmsOptions {
                        mode: RmsMode::Standard,
                        eps: 1e-6,
                    },
                )?;
            }
            unsafe {
                s.launch_builder(&self.rope_2d)
                    .arg(&mut work.qkv)
                    .arg(&work.positions)
                    .arg(&(rows as i32))
                    .arg(&16i32)
                    .arg(&8i32)
                    .arg(&128i32)
                    .arg(&4096i32)
                    .arg(&1_000_000.0f32)
                    .launch(flat(rows * 24 * 64))?;
                s.launch_builder(&self.ops.kv_write)
                    .arg(&work.qkv)
                    .arg(&mut work.k)
                    .arg(&mut work.v)
                    .arg(&work.start)
                    .arg(&(rows as i32))
                    .arg(&16i32)
                    .arg(&8i32)
                    .arg(&128i32)
                    .arg(&(rows as i32))
                    .launch(flat(rows * 1024))?;
            }
            attention.run(
                &work.qkv,
                4096,
                &work.k,
                &work.v,
                &mut work.attn,
                crate::backend::gpu::ops::attention::flash::Shape {
                    rows,
                    start: 0,
                    q_heads: 16,
                    kv_heads: 8,
                    capacity: rows,
                    head_dim: 128,
                    causal: false,
                    window_left: None,
                },
            )?;
            linear(
                blas,
                s,
                &layer.o,
                matrix(&work.attn, s, rows, 2048)?,
                matrix(&work.out, s, rows, 1024)?,
            )?;
            self.ops.add_rmsnorm(
                s,
                AddRmsNorm {
                    input: matrix(&work.out, s, rows, 1024)?,
                    residual: matrix(&work.x, s, rows, 1024)?,
                    weight: Some(vector(&layer.post_norm, s, 1024)?),
                    output: TensorMut(matrix(&work.n, s, rows, 1024)?),
                    sum: TensorMut(matrix(&work.x, s, rows, 1024)?),
                    eps: 1e-6,
                },
            )?;
            linear(
                blas,
                s,
                &layer.gu,
                matrix(&work.n, s, rows, 1024)?,
                matrix(&work.gu, s, rows, 6144)?,
            )?;
            let cfg = crate::backend::gpu::ops::common::silu_mul_grid(
                rows,
                3072,
                work.gu.device_ptr(s).0,
                work.act.device_ptr(s).0,
            )?;
            unsafe {
                s.launch_builder(&self.ops.act)
                    .arg(&work.gu)
                    .arg(&mut work.act)
                    .arg(&(rows as i32))
                    .arg(&3072i32)
                    .arg(&0i32)
                    .launch(cfg)?;
            }
            linear(
                blas,
                s,
                &layer.down,
                matrix(&work.act, s, rows, 3072)?,
                matrix(&work.out, s, rows, 1024)?,
            )?;
            let next = weights
                .layers
                .get(index + 1)
                .map(|next| &next.input_norm)
                .unwrap_or(&weights.norm);
            self.ops.add_rmsnorm(
                s,
                AddRmsNorm {
                    input: matrix(&work.out, s, rows, 1024)?,
                    residual: matrix(&work.x, s, rows, 1024)?,
                    weight: Some(vector(next, s, 1024)?),
                    output: TensorMut(matrix(&work.n, s, rows, 1024)?),
                    sum: TensorMut(matrix(&work.x, s, rows, 1024)?),
                    eps: 1e-6,
                },
            )?;
        }
        Ok(())
    }

    fn run_projector(
        &self,
        blas: &Blas,
        weights: &LoopvlVisionWeights,
        s: &Arc<CudaStream>,
        work: &mut VisionWorkspace,
        rows: usize,
    ) -> Result<()> {
        #[cfg(test)]
        self.projector_calls.set(self.projector_calls.get() + 1);
        ensure!(rows > 0, "vision projector requires rows");
        unsafe {
            s.launch_builder(&self.upcast)
                .arg(&work.n)
                .arg(&mut work.f32_a)
                .arg(&((rows * 1024) as i32))
                .launch(flat(rows * 1024))?;
        }
        blas.linear_f32(
            f32_weight(&weights.fc1_weight, s, 1536, 1024)?,
            matrix32(&work.f32_a, s, rows, 1024)?,
            &mut TensorMut(matrix32(&work.f32_b, s, rows, 1536)?),
        )?;
        unsafe {
            let f32_b = work.f32_b.device_ptr(s).0;
            s.launch_builder(&self.bias_gelu)
                .arg(&f32_b)
                .arg(&f32_weight(&weights.fc1_bias, s, 1, 1536)?.ptr)
                .arg(&mut work.f32_b)
                .arg(&(rows as i32))
                .arg(&1536i32)
                .launch(flat(rows * 1536))?;
        }
        blas.linear_f32(
            f32_weight(&weights.fc2_weight, s, 1536, 1536)?,
            matrix32(&work.f32_b, s, rows, 1536)?,
            &mut TensorMut(matrix32(&work.f32_c, s, rows, 1536)?),
        )?;
        unsafe {
            let f32_c = work.f32_c.device_ptr(s).0;
            s.launch_builder(&self.bias)
                .arg(&f32_c)
                .arg(&f32_weight(&weights.fc2_bias, s, 1, 1536)?.ptr)
                .arg(&mut work.f32_c)
                .arg(&(rows as i32))
                .arg(&1536i32)
                .launch(flat(rows * 1536))?;
            s.launch_builder(&self.rms_scale)
                .arg(&work.f32_c)
                .arg(&f32_weight(&weights.visual_scale, s, 1, 1)?.ptr)
                .arg(&0u32)
                .arg(&mut work.projected_f32)
                .arg(&mut work.projected_bf16)
                .arg(&1536i32)
                .arg(&1e-6f32)
                .launch(grid(rows, 256))?;
        }
        Ok(())
    }

    fn run_reinject(
        &self,
        blas: &Blas,
        s: &Arc<CudaStream>,
        work: &mut VisionWorkspace,
        call: ReinjectCall<'_>,
    ) -> Result<()> {
        let ReinjectCall {
            weights,
            states,
            anchor,
            visual_begin,
            visual_rows,
            instruction_begin,
            instruction_end,
            cycle,
        } = call;
        ensure!(
            visual_rows > 0
                && visual_begin + visual_rows <= states.len() / 1536
                && anchor.len() == visual_rows * 1536
                && instruction_begin < instruction_end
                && instruction_end <= states.len() / 1536,
            "reinjection mask extent"
        );
        #[cfg(test)]
        self.reinjection_calls.set(self.reinjection_calls.get() + 1);
        unsafe {
            s.launch_builder(&self.masked_mean)
                .arg(&*states)
                .arg(&mut work.instruction)
                .arg(&(instruction_begin as i32))
                .arg(&(instruction_end as i32))
                .arg(&1536i32)
                .launch(flat(1536))?;
            s.launch_builder(&self.upcast)
                .arg(&states.slice(visual_begin * 1536..(visual_begin + visual_rows) * 1536))
                .arg(&mut work.f32_a)
                .arg(&((visual_rows * 1536) as i32))
                .launch(flat(visual_rows * 1536))?;
            s.launch_builder(&self.upcast)
                .arg(&work.instruction)
                .arg(&mut work.f32_c)
                .arg(&1536i32)
                .launch(flat(1536))?;
        }
        blas.linear_f32(
            f32_weight(&weights.gate_visual, s, 256, 1536)?,
            matrix32(&work.f32_a, s, visual_rows, 1536)?,
            &mut TensorMut(matrix32(&work.f32_b, s, visual_rows, 256)?),
        )?;
        blas.linear_f32(
            f32_weight(&weights.gate_query, s, 256, 1536)?,
            matrix32(&work.f32_c, s, 1, 1536)?,
            &mut TensorMut(matrix32(&work.gate_query, s, 1, 256)?),
        )?;
        unsafe {
            let gate_b = work.f32_b.device_ptr(s).0;
            s.launch_builder(&self.add_row_silu)
                .arg(&gate_b)
                .arg(&work.gate_query)
                .arg(&gate_b)
                .arg(&((visual_rows * 256) as i32))
                .arg(&256i32)
                .launch(flat(visual_rows * 256))?;
        }
        blas.linear_f32(
            f32_weight(&weights.gate_out, s, 1, 256)?,
            matrix32(&work.f32_b, s, visual_rows, 256)?,
            &mut TensorMut(matrix32(&work.f32_c, s, visual_rows, 1)?),
        )?;
        unsafe {
            let score = work.f32_c.device_ptr(s).0;
            let state_ptr = states.device_ptr(s).0 + (visual_begin * 1536 * 2) as u64;
            s.launch_builder(&self.bias)
                .arg(&score)
                .arg(&f32_weight(&weights.gate_bias, s, 1, 1)?.ptr)
                .arg(&score)
                .arg(&(visual_rows as i32))
                .arg(&1i32)
                .launch(flat(visual_rows))?;
            s.launch_builder(&self.gate_round)
                .arg(&score)
                .arg(&mut work.gates)
                .arg(&(visual_rows as i32))
                .launch(flat(visual_rows))?;
            s.launch_builder(&self.anchor)
                .arg(&state_ptr)
                .arg(anchor)
                .arg(&work.gates)
                .arg(&f32_weight(&weights.raw_alpha, s, 1, 2)?.ptr)
                .arg(&(visual_rows as i32))
                .arg(&1536i32)
                .arg(&(cycle as i32))
                .launch(flat(visual_rows * 1536))?;
        }
        Ok(())
    }
}

impl Engine {
    pub(in crate::backend::gpu::engine) fn load_recurrent(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        model_spec: crate::model_spec::ModelSpec,
    ) -> Result<Self> {
        let runtime = settings
            .runtime_dir
            .clone()
            .context("LoopVL setup requires Settings.runtime_dir")?;
        let started = Instant::now();
        ensure!(
            (2..=model_spec.max_position as usize).contains(&capacity),
            "LoopVL KV capacity outside 2..={}",
            model_spec.max_position
        );
        ensure!(
            settings.draft_model.is_none() && !settings.prefix_cache,
            "LoopVL L1a does not support draft or prefix-cache execution"
        );
        ensure!(
            settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "LoopVL requires BF16 KV"
        );
        let rows = capacity - 1;
        ensure!(
            requested_chunk.is_none_or(|n| n == rows),
            "LoopVL bidirectional prefix requires a whole-prompt workspace of {rows} rows"
        );
        let device = Device::new(ordinal)?;
        let config = model_spec.config();
        let manifest = crate::format::checkpoint::MappedCheckpoint::open(dir)?.manifest(
            &model_spec,
            crate::format::checkpoint::LoadPolicy::TextWithVision,
        )?;
        let (free, total, _) = device.pool_memory()?;
        let row_bytes = crate::plan::work_layout::RowWorkSpec::new(&model_spec)?.row_bytes()?
            + 4 * config.hidden_size
            + config.num_attention_heads * 4;
        let fixed = manifest.resident_bytes
            + rows * row_bytes
            + capacity * 256 * 2
            + 2048 * 16 * 4
            + 8 * 1024 * 1024;
        let per_token = model_spec.layers.len() * 2 * config.kv_dim() * 2;
        let available = free
            .checked_sub(total / 16 + fixed)
            .context("LoopVL resident weights/workspace exceed device memory budget")?;
        let admitted = (available / per_token).min(model_spec.max_position as usize);
        ensure!(
            capacity <= admitted,
            "LoopVL KV_CAPACITY_LIMIT={admitted}; requested={capacity}"
        );
        let (weights, initial) = Weights::load_loopvl(dir, &model_spec, &device)?;
        let vision_weights = LoopvlVisionWeights::load(dir, &model_spec, &device)?;
        let s = &device.stream;
        let state =
            crate::backend::gpu::engine::mixer_state::StateStore::new(&model_spec, capacity, s)?;
        let checkpoint = crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
            &state,
            &model_spec,
            1,
            s,
        )?;
        let ops = Ops::new_with_swiglu_rounding(&device.ctx, model_spec.swiglu_rounding())?;
        let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "LoopVL fixed setup".into(),
        ));
        #[cfg(feature = "cuda")]
        let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
        #[cfg(feature = "rocm")]
        let mut blas = Blas::new(s.clone())?;
        blas.bind_invariant(&device.ctx, 1)?;
        for n in [1] {
            for (output, input) in [
                (4 * config.hidden_size, config.hidden_size),
                (config.hidden_size, config.hidden_size),
                (2 * config.intermediate_size, config.hidden_size),
                (config.hidden_size, config.intermediate_size),
            ] {
                blas.prepare_fixed(n as u32, output as u32, input as u32)?;
            }
        }
        blas.prepare_fixed(1, config.vocab_size as u32, config.hidden_size as u32)?;
        let blocks = device.info.sms.div_ceil(config.num_attention_heads).max(1);
        let chunk = capacity.div_ceil(blocks).div_ceil(32) * 32;
        let threads = device.info.max_threads.min(256) / 32 * 32;
        let plan = crate::backend::setup::AttentionPlan {
            chunk,
            qpack: 1,
            threads,
            merge_threads: 128,
        };
        let decode = Attention::new(&device.ctx, s, &config, capacity, plan)?;
        let embed = cubin::module(&device.ctx, "embed")?;
        let embed_fault =
            crate::backend::gpu::ops::common::fp16_fault(&device.ctx, &embed, "LoopVL embed")?;
        let recurrent = Runtime {
            initial,
            high: s.alloc_zeros(rows * config.hidden_size)?,
            low: s.alloc_zeros(rows * config.hidden_size)?,
            rope: s.clone_htod(&runtime_yarn_table(
                &(0..capacity).map(|p| [p, p]).collect::<Vec<_>>(),
                device.info.arch.fp16_stored_half(),
            )?)?,
            fp16_store: device.info.arch.fp16_stored_half(),
            prefix: 0,
            // Elementwise metadata spans the workspace; attention uses the request prefix.
            meta: s.clone_htod(&[0i32, rows as i32, rows as i32, capacity as i32, 1, 0, 0, 0])?,
            embed: cubin::bind(&embed, "embed", "embed_scale_broadcast")?,
            embed_fault,
            program: (0..8).map(|call| (call % 4 == 3, call * 16)).collect(),
            vision: VisionRuntime::new(&device.ctx)?,
            vision_attention: Flash::new(s.clone(), 2048, 16, 8, 128)?,
            vision_weights,
            media: None,
            #[cfg(test)]
            control: 0,
        };
        let work = Work::new(s, &model_spec, rows)?;
        let flash = Flash::new(s.clone(), rows, 12, 12, 128)?;
        let mut engine = Self {
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            #[cfg(test)]
            moe_test_ffn: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            qwen_device_prefix: false,
            forward_rows: (1..=rows).collect(),
            graphs: Vec::new(),
            closure,
            graph: None,
            poisoned: false,
            spec_budget: settings.spec_budget,
            spec_graph: settings.spec_graph,
            tree_builder: settings.tree_builder,
            compare_builders: false,
            profile_rounds: false,
            runtime,
            spec: None,
            hidden_capture: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: Some(recurrent),
            #[cfg(feature = "cuda")]
            diffusion: None,
            hc: None,
            glm_dsa: None,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            native_route: None,
            flint_frozen_decode_length: false,
            #[cfg(feature = "cuda")]
            mtp: None,
            #[cfg(feature = "cuda")]
            mtp_state: None,
            #[cfg(feature = "cuda")]
            mtp_epoch: 0,
            images: None,
            weights,
            catalog: None,
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            state,
            capture_checkpoint: Some(checkpoint),
            work,
            ops,
            blas,
            flash: Some(flash),
            decode: Some(decode),
            logits_f32: None,
            device,
            config,
            model_spec,
            capacity,
            chunk: rows,
            workspace_rows: rows,
            trace_layer: 0,
            position: 0,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity_load_ms: 0.0,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(all(test, feature = "cuda"))]
            diffusion_single_step: false,
            #[cfg(all(test, feature = "cuda"))]
            diffusion_forced_draws: None,
        };
        engine.closure.freeze_fixed()?;
        engine.reset()?;
        engine.capture()?;
        engine.closure.expect_captures(1)?;
        engine.reset()?;
        engine.closure.ready(started)?;
        Ok(engine)
    }

    pub(in crate::backend::gpu::engine) fn prefill_recurrent_media(
        &mut self,
        input: &crate::media::vision_input::MultimodalInput<'_>,
        trace: Option<&mut Trace>,
    ) -> Result<u32> {
        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned && self.position == 0,
            "LoopVL image prefill requires reset"
        );
        let plan = input.validate(&self.model_spec, self.capacity)?;
        ensure!(
            input.input_ids.len() <= self.chunk,
            "LoopVL image prompt exceeds prefix workspace"
        );
        check_loopvl_vision_arch(&self.device.info.arch)?;
        let slot = plan.slots()[0].clone();
        let rows = slot.tokens.len();
        let (free, total, _) = self.device.pool_memory()?;
        // Workspace, pixels and anchor: 73,066 B/patch plus 4,132 B.
        ensure!(
            free.checked_sub(total / 16)
                .is_some_and(|n| rows * 73_066 + 4_132 <= n),
            "LoopVL vision request exceeds device memory budget"
        );
        let s = &self.device.stream;
        let mut work = VisionWorkspace::new(s, rows)?;
        let pixels = input
            .pixel_values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>();
        ensure!(
            pixels.iter().all(|p| p.is_finite()),
            "LoopVL pixels overflow BF16"
        );
        let pixels = s.clone_htod(&pixels)?;
        let runtime = self
            .recurrent
            .as_mut()
            .context("recurrent runtime missing")?;
        let result = (|| -> Result<()> {
            runtime.vision.run_encoder(
                &mut self.blas,
                &mut runtime.vision_attention,
                s,
                &mut work,
                VisionEncoderCall {
                    weights: &runtime.vision_weights,
                    pixels: &pixels,
                    rows,
                    grid_h: slot.grid.h as usize,
                    grid_w: slot.grid.w as usize,
                },
            )?;
            runtime.vision.run_projector(
                &self.blas,
                &runtime.vision_weights,
                s,
                &mut work,
                rows,
            )?;
            let axes = plan.packed_axes()?;
            let positions = axes
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| [p[0] as usize, p[1] as usize])
                .collect::<Vec<_>>();
            #[cfg(test)]
            let positions = if runtime.control == 4 {
                (0..self.capacity).map(|p| [p, p]).collect()
            } else if runtime.control == 7 {
                positions.into_iter().map(|p| [p[1], p[0]]).collect()
            } else {
                positions
            };
            let table = runtime_yarn_table(&positions, runtime.fp16_store)?;
            s.memcpy_htod(&table, &mut runtime.rope)?;
            runtime.media = Some(Media {
                work,
                anchor: s.alloc_zeros(rows * 1536)?,
                slot,
            });
            Ok(())
        })();
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error);
        }
        self.prefill_recurrent(
            input.input_ids,
            input.input_ids.len(),
            trace,
            input.input_ids.len(),
        )
    }

    pub(in crate::backend::gpu::engine) fn prefill_recurrent(
        &mut self,
        ids: &[u32],
        prefix: usize,
        trace: Option<&mut Trace>,
        keep: usize,
    ) -> Result<u32> {
        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned && self.position == 0,
            "LoopVL prefix requires reset before prefill"
        );
        ensure!(
            !ids.is_empty() && ids.len() <= self.chunk,
            "LoopVL prefix workspace={} exceeded: rows={}",
            self.chunk,
            ids.len()
        );
        ensure!(
            (1..=ids.len()).contains(&prefix),
            "LoopVL prefix boundary outside input"
        );
        ensure!(
            ids.iter().all(|&v| v < self.model_spec.vocab),
            "LoopVL input id outside vocabulary"
        );
        for (output, input) in [
            (4 * self.config.hidden_size, self.config.hidden_size),
            (self.config.hidden_size, self.config.hidden_size),
            (2 * self.config.intermediate_size, self.config.hidden_size),
            (self.config.hidden_size, self.config.intermediate_size),
        ] {
            self.blas
                .prepare_request_fixed(ids.len() as u32, output as u32, input as u32)?;
        }
        let s = &self.device.stream;
        s.memcpy_htod(ids, &mut self.work.ids.slice_mut(..ids.len()))?;
        self.recurrent
            .as_mut()
            .context("recurrent runtime missing")?
            .prefix = prefix;
        if let Err(e) = self.run_recurrent(
            ids.len(),
            false,
            trace.map(|trace| Target {
                trace,
                prefix: "prefill",
                skip: ids.len() - keep,
            }),
        ) {
            self.poisoned = true;
            return Err(e);
        }
        self.position = ids.len();
        let s = &self.device.stream;
        s.memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        s.memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        self.committed_prefix_ids = ids.to_vec();
        let token = self.token()?;
        self.pending_token = Some(token);
        Ok(token)
    }

    pub(in crate::backend::gpu::engine) fn run_recurrent(
        &mut self,
        rows: usize,
        token: bool,
        mut trace: Option<Target<'_>>,
    ) -> Result<()> {
        let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
            self.device.info.arch.fp16_stored_half(),
            &self.device.stream,
        )?;
        let r = self
            .recurrent
            .as_mut()
            .context("recurrent runtime missing")?;
        let s = &self.device.stream;
        let w = &mut self.work;
        let h = self.config.hidden_size;
        let f = self.config.intermediate_size;
        let qh = self.config.num_attention_heads;
        let kh = self.config.num_key_value_heads;
        let dim = self.config.head_dim;
        let domain = RowDomain {
            meta: SeqRef {
                ptr: r.meta.device_ptr(s).0,
            },
            row_base: 0,
            row_capacity: rows as u32,
        };
        {
            let (visual, visual_begin, visual_rows) = if !token {
                r.media
                    .as_ref()
                    .map_or((self.weights.embedding(), 0, 0), |m| {
                        (
                            &m.work.projected_bf16,
                            m.slot.tokens.start as i32,
                            m.slot.tokens.len() as i32,
                        )
                    })
            } else {
                (self.weights.embedding(), 0, 0)
            };
            crate::backend::gpu::ops::common::run_fp16_fault(&r.embed_fault, s, || unsafe {
                s.launch_builder(&r.embed)
                    .arg(self.weights.embedding())
                    .arg(if token { &w.token } else { &w.ids })
                    .arg(&r.initial)
                    .arg(&mut r.high)
                    .arg(&mut r.low)
                    .arg(&(rows as i32))
                    .arg(&(h as i32))
                    .arg(&(39.191835884530846f64 as f32))
                    .arg(visual)
                    .arg(&visual_begin)
                    .arg(&visual_rows)
                    .launch(flat(rows * h))?;
                Ok(())
            })?;
        }
        if !token && let Some(media) = &mut r.media {
            s.memcpy_dtod(
                &r.high
                    .slice(media.slot.tokens.start * h..media.slot.tokens.end * h),
                &mut media.anchor,
            )?;
        }
        for &(high, offset) in &r.program {
            #[cfg(test)]
            let skip_reinjection = r.control == 5 && offset == 0;
            #[cfg(not(test))]
            let skip_reinjection = false;
            if !token
                && !skip_reinjection
                && offset % 64 == 0
                && let Some(media) = &mut r.media
            {
                r.vision.run_reinject(
                    &self.blas,
                    s,
                    &mut media.work,
                    ReinjectCall {
                        weights: &r.vision_weights,
                        states: &mut r.high,
                        anchor: &media.anchor,
                        visual_begin: media.slot.tokens.start,
                        visual_rows: media.slot.tokens.len(),
                        instruction_begin: media.slot.tokens.end,
                        instruction_end: r.prefix,
                        cycle: offset / 64,
                    },
                )?;
            }
            let (target, other) = if high {
                (&mut r.high, &r.low)
            } else {
                (&mut r.low, &r.high)
            };
            self.ops.add_rmsnorm(
                s,
                AddRmsNorm {
                    input: matrix(other, s, rows, h)?,
                    residual: matrix(target, s, rows, h)?,
                    weight: None,
                    output: TensorMut(matrix(&w.n, s, rows, h)?),
                    sum: TensorMut(matrix(&w.x, s, rows, h)?),
                    eps: self.config.rms_norm_eps,
                },
            )?;
            for layer in 0..16 {
                let weight = &self.weights.layers[usize::from(high) * 16 + layer];
                linear(
                    &self.blas,
                    s,
                    &weight.qkv,
                    matrix(&w.n, s, rows, h)?,
                    matrix(&w.qkv, s, rows, 4 * h)?,
                )?;
                let slot = offset + layer;
                #[cfg(test)]
                let slot = if r.control == 6 { slot % 32 } else { slot };
                let kv = &mut self.state.kv[slot];
                r.vision.apply_rotary(
                    s,
                    (&mut w.qkv, &mut kv.k, &mut kv.v),
                    (&r.rope, &w.position),
                    [
                        rows as i32,
                        qh as i32,
                        kh as i32,
                        dim as i32,
                        self.capacity as i32,
                        (4 * h) as i32,
                    ],
                )?;
                if token {
                    self.decode
                        .as_mut()
                        .context("decode attention missing")?
                        .run_with(
                            s,
                            GqaDecodeInput {
                                q: &w.qkv,
                                q_offset: 0,
                                k: &kv.k,
                                v: &kv.v,
                                output: &mut w.attn,
                                output_offset: 0,
                                length: &w.length,
                                sinks: None,
                                window: None,
                            },
                        )?;
                } else {
                    self.flash
                        .as_mut()
                        .context("native prefix attention missing")?
                        .run_masked(crate::backend::gpu::ops::attention::flash::Query {
                            q: &w.qkv,
                            q_row_stride: 4 * h,
                            k: &kv.k,
                            v: &kv.v,
                            out: &mut w.attn,
                            keys: rows,
                            prefix: Some(r.prefix),
                            image_blocks: None,
                            shape: crate::backend::gpu::ops::attention::flash::Shape {
                                rows,
                                start: 0,
                                q_heads: qh,
                                kv_heads: kh,
                                capacity: self.capacity,
                                head_dim: dim,
                                causal: false,
                                window_left: None,
                            },
                        })?;
                }
                let attn = view(
                    &w.attn,
                    s,
                    0,
                    [rows as u32, 1, h as u32],
                    [h as u64, h as u64, 1],
                )?;
                let gate = view(
                    &w.qkv,
                    s,
                    3 * h,
                    [rows as u32, 1, h as u32],
                    [(4 * h) as u64, h as u64, 1],
                )?;
                let gated = view(
                    &w.n,
                    s,
                    0,
                    [rows as u32, 1, h as u32],
                    [h as u64, h as u64, 1],
                )?;
                #[cfg(test)]
                let bypass = r.control == 3;
                #[cfg(not(test))]
                let bypass = false;
                if bypass {
                    s.memcpy_dtod(&w.attn.slice(..rows * h), &mut w.n.slice_mut(..rows * h))?;
                } else {
                    r.vision.common.gate.sigmoid_mul(
                        s,
                        domain,
                        attn,
                        gate,
                        &mut TensorMut(gated),
                    )?;
                }
                linear(
                    &self.blas,
                    s,
                    &weight.o,
                    matrix(&w.n, s, rows, h)?,
                    matrix(&w.out, s, rows, h)?,
                )?;
                self.ops.add_rmsnorm(
                    s,
                    AddRmsNorm {
                        input: matrix(&w.out, s, rows, h)?,
                        residual: matrix(&w.x, s, rows, h)?,
                        weight: None,
                        output: TensorMut(matrix(&w.n, s, rows, h)?),
                        sum: TensorMut(matrix(&w.x, s, rows, h)?),
                        eps: self.config.rms_norm_eps,
                    },
                )?;
                linear(
                    &self.blas,
                    s,
                    &weight.gu,
                    matrix(&w.n, s, rows, h)?,
                    matrix(&w.gu, s, rows, 2 * f)?,
                )?;
                let cfg = crate::backend::gpu::ops::common::silu_mul_grid(
                    rows,
                    f,
                    w.gu.device_ptr(s).0,
                    w.act.device_ptr(s).0,
                )?;
                crate::backend::gpu::ops::common::run_fp16_fault(
                    self.ops.act_fault(),
                    s,
                    || unsafe {
                        s.launch_builder(&self.ops.act)
                            .arg(&w.gu)
                            .arg(&mut w.act)
                            .arg(&(rows as i32))
                            .arg(&(f as i32))
                            .arg(&0i32)
                            .launch(cfg)?;
                        Ok(())
                    },
                )?;
                linear(
                    &self.blas,
                    s,
                    &weight.down,
                    matrix(&w.act, s, rows, f)?,
                    matrix(&w.out, s, rows, h)?,
                )?;
                self.ops.add_rmsnorm(
                    s,
                    AddRmsNorm {
                        input: matrix(&w.out, s, rows, h)?,
                        residual: matrix(&w.x, s, rows, h)?,
                        weight: None,
                        output: TensorMut(matrix(
                            if layer == 15 { target } else { &w.n },
                            s,
                            rows,
                            h,
                        )?),
                        sum: TensorMut(matrix(&w.x, s, rows, h)?),
                        eps: self.config.rms_norm_eps,
                    },
                )?;
                #[cfg(test)]
                if r.control == 2 && high && layer == 15 {
                    s.memcpy_dtod(&w.x.slice(..rows * h), &mut target.slice_mut(..rows * h))?;
                }
            }
            if trace.is_some() {
                crate::backend::gpu::engine::dispatch::trace_value_half(
                    &mut trace,
                    s,
                    &format!("stack.{}", offset / 16),
                    target,
                    (rows, h),
                    self.device.info.arch.fp16_stored_half(),
                )?;
            }
        }
        linear(
            &self.blas,
            s,
            &self.weights.head,
            view(&r.high, s, (rows - 1) * h, [1, h as u32], [h as u64, 1])?,
            matrix(&w.logits, s, 1, self.config.vocab_size)?,
        )?;
        unsafe {
            s.launch_builder(&self.ops.argmax)
                .arg(&w.logits)
                .arg(&mut w.token)
                .arg(&(self.config.vocab_size as i32))
                .launch(grid(1, 1024))?;
        }
        batch.finish()?;
        self.logits_cache.mark_valid();
        Ok(())
    }
}

#[cfg(test)]
mod tests;
