//! Host-side routed-expert FFN for decode misses; model-independent.
use crate::experts::arena::{BlockLease, HostBlocks};
use crate::experts::catalogue::{ExpertGeometry, ExpertLayout, Fp8Slot};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::{
    Arc, Condvar, Mutex, RwLock,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence},
};
use std::thread::{self, JoinHandle};

/// Partial-sum lanes shared by every arm; the scalar arm defines this order.
const LANES: usize = 16;

/// The reduction form the GPU kernel would select for these rows. `Lane16` is the draft-attached
/// lane16 kernel: 16 lanes, each accumulating one element per 16, reduced by the 1/2/4/8 pairwise
/// tree. `Lane8` is the production kernel: 8 lanes, each accumulating one 8-element vector per 8,
/// reduced by the 4/2/1 group tree. Both round differently, so the CPU must not mix them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Form {
    Lane16,
    Lane8,
}

impl Form {
    /// The GPU tree for this form: pairwise 1/2/4/8 for `Lane16`, group 4/2/1 for `Lane8`.
    fn reduce(self, lanes: &mut [f32; LANES]) -> f32 {
        match self {
            Self::Lane16 => pairwise(lanes),
            Self::Lane8 => group_sum(&lanes[..LANES / 2]),
        }
    }
}

/// The production kernel's group tree: `v += shfl_down(v, 4)`, then 2, then 1.
fn group_sum(lanes: &[f32]) -> f32 {
    assert_eq!(lanes.len(), LANES / 2, "group tree needs eight lanes");
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// Spin rounds a parked worker and the calling thread run before they block.
const SPIN_ROUNDS: u32 = 65_536;

fn validate_swiglu(rounding: crate::model_spec::SwigluRounding, limit: f32) -> Result<()> {
    if matches!(
        rounding,
        crate::model_spec::SwigluRounding::ClampedTwice
            | crate::model_spec::SwigluRounding::ClampedOnce
    ) {
        ensure!(limit.is_finite() && limit > 0.0, "invalid SwiGLU limit");
    }
    Ok(())
}

#[inline]
fn silu_mul_value(
    gate: bf16,
    up: bf16,
    rounding: crate::model_spec::SwigluRounding,
    limit: f32,
    form: Form,
) -> f32 {
    let gelu = matches!(rounding, crate::model_spec::SwigluRounding::GeluTwice);
    let (gate, up) = match rounding {
        crate::model_spec::SwigluRounding::ClampedTwice
        | crate::model_spec::SwigluRounding::ClampedOnce => {
            (gate.to_f32().min(limit), up.to_f32().clamp(-limit, limit))
        }
        crate::model_spec::SwigluRounding::Twice
        | crate::model_spec::SwigluRounding::Once
        | crate::model_spec::SwigluRounding::GeluTwice => (gate.to_f32(), up.to_f32()),
    };
    // Once uses division; the other lane16 SiLU forms use reciprocal multiplication.
    let activated = if gelu {
        let cube = gate * gate * gate;
        let inner = 0.797_884_6f32 * (gate + 0.044_715f32 * cube);
        0.5f32 * gate * (1.0f32 + inner.tanh())
    } else {
        match (form, rounding) {
            (Form::Lane16, crate::model_spec::SwigluRounding::Once) | (Form::Lane8, _) => {
                gate / (1.0 + (-gate).exp())
            }
            (Form::Lane16, _) => gate * (1.0 / (1.0 + (-gate).exp())),
        }
    };
    match rounding {
        crate::model_spec::SwigluRounding::Twice
        | crate::model_spec::SwigluRounding::ClampedTwice => {
            bf16::from_f32(activated).to_f32() * up
        }
        crate::model_spec::SwigluRounding::Once
        | crate::model_spec::SwigluRounding::ClampedOnce => activated * up,
        crate::model_spec::SwigluRounding::GeluTwice => {
            let g = bf16::from_f32(activated);
            bf16::from_f32(g.to_f32() * up).to_f32()
        }
    }
}

/// Apply the published optional clamp and the selected BF16 rounding boundary.
pub fn silu_mul(
    gate: bf16,
    up: bf16,
    rounding: crate::model_spec::SwigluRounding,
    limit: f32,
    form: Form,
) -> Result<bf16> {
    validate_swiglu(rounding, limit)?;
    Ok(bf16::from_f32(silu_mul_value(
        gate, up, rounding, limit, form,
    )))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub hidden: usize,
    pub intermediate: usize,
}

impl Shape {
    pub fn new(hidden: usize, intermediate: usize) -> Result<Self> {
        ensure!(hidden > 0 && intermediate > 0, "zero expert dimension");
        ensure!(
            intermediate.is_multiple_of(8) && hidden.is_multiple_of(4),
            "expert dimensions are not multiple-of-lane shaped"
        );
        Ok(Self {
            hidden,
            intermediate,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Avx2,
    Avx512Bf16,
    Neon,
}

impl Isa {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx512bf16") && has!("avx512f") && has!("avx2") && has!("fma") {
                return Self::Avx512Bf16;
            }
            if has!("avx2") && has!("fma") {
                return Self::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return Self::Neon;
            }
        }
        Self::Scalar
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2+fma",
            Self::Avx512Bf16 => "avx512bf16",
            Self::Neon => "neon",
        }
    }

    pub(crate) fn available(self) -> bool {
        match self {
            Self::Scalar => true,
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => {
                use std::arch::is_x86_feature_detected as has;
                has!("avx2") && has!("fma")
            }
            #[cfg(target_arch = "x86_64")]
            Self::Avx512Bf16 => {
                use std::arch::is_x86_feature_detected as has;
                has!("avx512bf16") && has!("avx512f") && has!("avx2") && has!("fma")
            }
            #[cfg(target_arch = "aarch64")]
            Self::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            _ => false,
        }
    }
}

/// BF16 arena-word ranges: fused matrices for BF16 or the full native FP8 slot in both ranges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertWeights {
    pub gate_up: Range<usize>,
    pub gate_up_stride: usize,
    pub down: Range<usize>,
    pub down_stride: usize,
}

impl ExpertWeights {
    pub fn from_slot(shape: Shape, range: Range<usize>, layout: &ExpertLayout) -> Result<Self> {
        ensure!(
            range.end >= range.start
                && range.len().checked_mul(2) == Some(usize::try_from(layout.slot_bytes())?),
            "expert slot extent differs from layout"
        );
        let (gate_up, down) = match layout {
            ExpertLayout::Bf16Fused { gate_up_bytes, .. } => {
                let down = range.start + usize::try_from(gate_up_bytes / 2)?;
                (range.start..down, down..range.end)
            }
            ExpertLayout::Bf16Separate { matrix_bytes, .. } => {
                let down = range.start + usize::try_from(*matrix_bytes)?;
                (range.start..down, down..range.end)
            }
            ExpertLayout::Fp8W8a16(_) => (range.clone(), range),
            ExpertLayout::Fp8W8a16Block(..) => {
                anyhow::bail!("block-scale CPU expert arithmetic is not bound yet")
            }
            ExpertLayout::Fp4E2m1Block(..) => {
                anyhow::bail!("E2M1 CPU expert arithmetic is not bound yet")
            }
        };
        Ok(Self {
            gate_up,
            gate_up_stride: shape.hidden,
            down,
            down_stride: shape.intermediate,
        })
    }

    fn validate(&self, shape: &Shape, arena: usize, fp8: Option<&Fp8Slot>) -> Result<()> {
        let (hidden, intermediate) = (shape.hidden, shape.intermediate);
        if let Some(slot) = fp8 {
            ensure!(
                self.gate_up.start <= self.gate_up.end
                    && self.gate_up == self.down
                    && self.gate_up.end <= arena
                    && self.gate_up.len().checked_mul(2)
                        == Some(usize::try_from(slot.down_scale.end)?)
                    && self.gate_up_stride == hidden
                    && self.down_stride == intermediate,
                "FP8 expert slot differs from the pool layout"
            );
            return Ok(());
        }
        ensure!(
            self.gate_up_stride >= hidden && self.down_stride >= intermediate,
            "expert stride below the row width"
        );
        let gate_up_span = intermediate
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .and_then(|n| n.checked_mul(self.gate_up_stride))
            .and_then(|n| n.checked_add(hidden))
            .context("gate-up span overflow")?;
        let gate_up_end = self
            .gate_up
            .start
            .checked_add(gate_up_span)
            .context("gate-up range overflow")?;
        ensure!(
            gate_up_end <= self.gate_up.end && self.gate_up.end <= arena,
            "gate-up range exceeds the arena"
        );
        let down_span = hidden
            .checked_sub(1)
            .and_then(|n| n.checked_mul(self.down_stride))
            .and_then(|n| n.checked_add(intermediate))
            .context("down span overflow")?;
        let down_end = self
            .down
            .start
            .checked_add(down_span)
            .context("down range overflow")?;
        ensure!(
            down_end <= self.down.end && self.down.end <= arena,
            "down range exceeds the arena"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Assignment {
    pub row: u32,
    pub choice: u32,
    pub expert: u32,
    pub weight: f32,
}

pub struct Scratch {
    hidden: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    gate_bf: Vec<bf16>,
    up_bf: Vec<bf16>,
    product: Vec<f32>,
    activated: Vec<bf16>,
    activated_f: Vec<f32>,
    down: Vec<f32>,
    down_bf: Vec<bf16>,
    weighted: Vec<f32>,
}

impl Scratch {
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn stages(&self) -> [&[bf16]; 4] {
        [&self.gate_bf, &self.up_bf, &self.activated, &self.down_bf]
    }

    pub fn new(shape: &Shape) -> Self {
        Self {
            hidden: vec![0.0; shape.hidden],
            gate: vec![0.0; shape.intermediate],
            up: vec![0.0; shape.intermediate],
            gate_bf: vec![bf16::ZERO; shape.intermediate],
            up_bf: vec![bf16::ZERO; shape.intermediate],
            product: vec![0.0; shape.intermediate],
            activated: vec![bf16::ZERO; shape.intermediate],
            activated_f: vec![0.0; shape.intermediate],
            down: vec![0.0; shape.hidden],
            down_bf: vec![bf16::ZERO; shape.hidden],
            weighted: vec![0.0; shape.hidden],
        }
    }

    fn check(&self, shape: &Shape) -> Result<()> {
        ensure!(
            self.hidden.len() == shape.hidden
                && self.gate.len() == shape.intermediate
                && self.up.len() == shape.intermediate
                && self.gate_bf.len() == shape.intermediate
                && self.up_bf.len() == shape.intermediate
                && self.product.len() == shape.intermediate
                && self.activated.len() == shape.intermediate
                && self.activated_f.len() == shape.intermediate
                && self.down.len() == shape.hidden
                && self.down_bf.len() == shape.hidden
                && self.weighted.len() == shape.hidden,
            "scratch dimensions differ from the expert shape"
        );
        Ok(())
    }
}

/// The arm and the reduction form it must use; the form is engine state, not shape state.
#[derive(Clone, Copy)]
struct Plan {
    arm: &'static Arm,
    form: Form,
}

/// One FP8 gate/up code pair and the scratch its weights are decoded into.
struct Fp8Pair<'a> {
    gate: &'a [u8],
    up: &'a [u8],
    scratch_w: &'a mut [f32],
}

type DotFn = unsafe fn(&[f32], &[bf16], Form) -> f32;
type Fp8DotFn = unsafe fn(&[f32], &[u8], bf16, Form) -> f32;
type GateUpFn = unsafe fn(&[f32], &[usize], &[bf16], &[bf16], &mut [(f32, f32)], Form);
type Fp8GateUpFn = unsafe fn(&[f32], &[usize], Fp8Pair<'_>, (bf16, bf16), &mut [(f32, f32)], Form);
type DownRowsFn = unsafe fn(&[f32], &[usize], &[bf16], &mut [f32], Form);
type Fp8DownRowsFn = unsafe fn(&[f32], &[usize], &[u8], bf16, &mut [f32], &mut [f32], Form);
type RoundFn = unsafe fn(&[f32], &mut [bf16], Form);

struct Arm {
    dot: DotFn,
    dot_e4m3: Fp8DotFn,
    gate_up: GateUpFn,
    gate_up_e4m3: Fp8GateUpFn,
    down_rows: DownRowsFn,
    down_rows_e4m3: Fp8DownRowsFn,
    gate_up_lane8_pre: GateUpFn,
    gate_up_e4m3_lane8_pre: Fp8GateUpFn,
    down_rows_lane8_pre: DownRowsFn,
    down_rows_e4m3_lane8_pre: Fp8DownRowsFn,
    round: RoundFn,
}

const SCALAR_ARM: Arm = Arm {
    dot: scalar_dot,
    dot_e4m3: scalar_dot_e4m3,
    gate_up: scalar_gate_up,
    gate_up_e4m3: scalar_gate_up_e4m3,
    down_rows: scalar_down_rows,
    down_rows_e4m3: scalar_down_rows_e4m3,
    gate_up_lane8_pre: scalar_gate_up,
    gate_up_e4m3_lane8_pre: scalar_gate_up_e4m3,
    down_rows_lane8_pre: scalar_down_rows,
    down_rows_e4m3_lane8_pre: scalar_down_rows_e4m3,
    round: scalar_round,
};

fn arm_for(isa: Isa) -> Result<&'static Arm> {
    match isa {
        Isa::Scalar => Ok(&SCALAR_ARM),
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => {
            ensure!(isa.available(), "AVX2+FMA not available");
            Ok(&AVX2_ARM)
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512Bf16 => {
            ensure!(isa.available(), "AVX512_BF16 not available");
            Ok(&AVX512_ARM)
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => {
            ensure!(isa.available(), "NEON not available");
            Ok(&NEON_ARM)
        }
        _ => bail!("unsupported ISA arm {}", isa.name()),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ExpertBoundaries {
    pub swiglu_rounding: crate::model_spec::SwigluRounding,
    pub swiglu_limit: f32,
    pub routed_weight: crate::model_spec::RoutedWeightBoundary,
}

/// One routed-expert contribution input.
pub struct Contribution<'a> {
    pub shape: &'a Shape,
    pub arena: &'a [bf16],
    pub weights: &'a ExpertWeights,
    pub hidden: &'a [bf16],
    pub routing: f32,
    pub rounding: crate::model_spec::SwigluRounding,
    pub limit: f32,
    pub routed_weight: crate::model_spec::RoutedWeightBoundary,
    /// The GPU reduction form this contribution must reproduce.
    pub form: Form,
}

fn validate_routed_weight(boundary: crate::model_spec::RoutedWeightBoundary) -> Result<()> {
    ensure!(
        boundary != crate::model_spec::RoutedWeightBoundary::BeforeDownQuantization,
        "before-down quantization execution is not supported on CPU expert FFN"
    );
    Ok(())
}

/// One `(row, choice)` contribution with the model-definition BF16 boundaries.
pub fn contribution(
    isa: Isa,
    input: Contribution<'_>,
    out: &mut [bf16],
    scratch: &mut Scratch,
) -> Result<()> {
    ensure!(
        input.hidden.len() == input.shape.hidden && out.len() == input.shape.hidden,
        "hidden/out width differs from the expert shape"
    );
    input
        .weights
        .validate(input.shape, input.arena.len(), None)?;
    scratch.check(input.shape)?;
    validate_swiglu(input.rounding, input.limit)?;
    validate_routed_weight(input.routed_weight)?;
    compute(arm_for(isa)?, input, out, scratch);
    Ok(())
}

fn compute(arm: &Arm, input: Contribution<'_>, out: &mut [bf16], scratch: &mut Scratch) {
    let Contribution {
        shape,
        arena,
        weights,
        hidden,
        routing,
        rounding,
        limit,
        routed_weight,
        form,
    } = input;
    let (hidden_width, intermediate) = (shape.hidden, shape.intermediate);
    for (value, source) in scratch.hidden.iter_mut().zip(hidden) {
        *value = f32::from(*source);
    }
    let gate_up = &arena[weights.gate_up.clone()];
    let offsets = [0usize];
    let mut pair = [(0.0f32, 0.0f32)];
    for j in 0..intermediate {
        let gate = &gate_up[j * weights.gate_up_stride..][..hidden_width];
        let up = &gate_up[(intermediate + j) * weights.gate_up_stride..][..hidden_width];
        // SAFETY: the arm was selected by `Isa::detect` or checked by `Isa::available`.
        unsafe { (arm.gate_up)(&scratch.hidden, &offsets, gate, up, &mut pair, form) };
        scratch.gate[j] = pair[0].0;
        scratch.up[j] = pair[0].1;
    }
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.gate, &mut scratch.gate_bf, form) };
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.up, &mut scratch.up_bf, form) };
    for j in 0..intermediate {
        scratch.product[j] =
            silu_mul_value(scratch.gate_bf[j], scratch.up_bf[j], rounding, limit, form);
    }
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.product, &mut scratch.activated, form) };
    for (value, source) in scratch.activated_f.iter_mut().zip(&scratch.activated) {
        *value = f32::from(*source);
    }
    let down = &arena[weights.down.clone()];
    for k in 0..hidden_width {
        let row = &down[k * weights.down_stride..][..intermediate];
        // SAFETY: as above.
        scratch.down[k] = unsafe { (arm.dot)(&scratch.activated_f, row, form) };
    }
    let weight = routing;
    match routed_weight {
        crate::model_spec::RoutedWeightBoundary::AfterDownBf16 => {
            // SAFETY: as above.
            unsafe { (arm.round)(&scratch.down, &mut scratch.down_bf, form) };
            for (value, source) in scratch.weighted.iter_mut().zip(&scratch.down_bf) {
                *value = f32::from(*source) * weight;
            }
        }
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16 => {
            for (value, source) in scratch.weighted.iter_mut().zip(&scratch.down) {
                *value = *source * weight;
            }
        }
        crate::model_spec::RoutedWeightBoundary::BeforeDownQuantization => {
            unreachable!("before-down quantization execution is not bound")
        }
    }
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.weighted, out, form) };
}

/// One routed-expert contribution over one native FP8 slot: E4M3 weights scaled per output
/// channel, the BF16 arm's rounding boundaries and accumulation order.
pub struct Fp8Contribution<'a> {
    pub shape: &'a Shape,
    /// The six layout ranges address this borrowed buffer, including any ring padding.
    pub slot: &'a [u8],
    pub slot_layout: &'a crate::experts::catalogue::Fp8Slot,
    pub hidden: &'a [bf16],
    pub routing: f32,
    pub rounding: crate::model_spec::SwigluRounding,
    pub limit: f32,
    pub routed_weight: crate::model_spec::RoutedWeightBoundary,
    /// The GPU reduction form this contribution must reproduce.
    pub form: Form,
}

struct Fp8Rows<'a> {
    gate: &'a [u8],
    up: &'a [u8],
    down: &'a [u8],
    gate_scale: &'a [u8],
    up_scale: &'a [u8],
    down_scale: &'a [u8],
    rounding: crate::model_spec::SwigluRounding,
    limit: f32,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
}

fn fp8_slice<'a>(slot: &'a [u8], range: &Range<u64>, bytes: usize, role: &str) -> Result<&'a [u8]> {
    let start = usize::try_from(range.start).context("FP8 slot offset exceeds usize")?;
    let end = usize::try_from(range.end).context("FP8 slot end exceeds usize")?;
    ensure!(
        start <= end && end <= slot.len(),
        "FP8 {role} range {start}..{end} exceeds the {}-byte slot",
        slot.len()
    );
    ensure!(
        end - start == bytes,
        "FP8 {role} range holds {} bytes, expected {bytes}",
        end - start
    );
    Ok(&slot[start..end])
}

fn row_scale(bytes: &[u8], row: usize) -> bf16 {
    let at = 2 * row;
    bf16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

pub fn fp8_contribution(
    isa: Isa,
    input: Fp8Contribution<'_>,
    out: &mut [bf16],
    scratch: &mut Scratch,
) -> Result<()> {
    let (hidden, intermediate) = (input.shape.hidden, input.shape.intermediate);
    ensure!(
        input.hidden.len() == hidden && out.len() == hidden,
        "hidden/out width differs from the expert shape"
    );
    validate_routed_weight(input.routed_weight)?;
    let layout = input.slot_layout;
    let rows = Fp8Rows {
        gate: fp8_slice(input.slot, &layout.gate, intermediate * hidden, "gate")?,
        up: fp8_slice(input.slot, &layout.up, intermediate * hidden, "up")?,
        down: fp8_slice(input.slot, &layout.down, hidden * intermediate, "down")?,
        gate_scale: fp8_slice(
            input.slot,
            &layout.gate_scale,
            intermediate * 2,
            "gate scale",
        )?,
        up_scale: fp8_slice(input.slot, &layout.up_scale, intermediate * 2, "up scale")?,
        down_scale: fp8_slice(input.slot, &layout.down_scale, hidden * 2, "down scale")?,
        rounding: input.rounding,
        limit: input.limit,
        routed_weight: input.routed_weight,
    };
    scratch.check(input.shape)?;
    validate_swiglu(input.rounding, input.limit)?;
    compute_fp8(
        Plan {
            arm: arm_for(isa)?,
            form: input.form,
        },
        input.shape,
        rows,
        input.hidden,
        input.routing,
        out,
        scratch,
    );
    Ok(())
}

fn compute_fp8(
    plan: Plan,
    shape: &Shape,
    rows: Fp8Rows<'_>,
    hidden: &[bf16],
    routing: f32,
    out: &mut [bf16],
    scratch: &mut Scratch,
) {
    let Plan { arm, form } = plan;
    let (hidden_width, intermediate) = (shape.hidden, shape.intermediate);
    for (value, source) in scratch.hidden.iter_mut().zip(hidden) {
        *value = f32::from(*source);
    }
    let offsets = [0usize];
    let mut pair = [(0.0f32, 0.0f32)];
    for j in 0..intermediate {
        let gate = &rows.gate[j * hidden_width..][..hidden_width];
        let up = &rows.up[j * hidden_width..][..hidden_width];
        // SAFETY: the arm was selected by `Isa::detect` or checked by `Isa::available`.
        unsafe {
            (arm.gate_up_e4m3)(
                &scratch.hidden,
                &offsets,
                Fp8Pair {
                    gate,
                    up,
                    scratch_w: &mut scratch.down,
                },
                (row_scale(rows.gate_scale, j), row_scale(rows.up_scale, j)),
                &mut pair,
                form,
            );
        }
        scratch.gate[j] = pair[0].0;
        scratch.up[j] = pair[0].1;
    }
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.gate, &mut scratch.gate_bf, form) };
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.up, &mut scratch.up_bf, form) };
    for j in 0..intermediate {
        scratch.product[j] = silu_mul_value(
            scratch.gate_bf[j],
            scratch.up_bf[j],
            rows.rounding,
            rows.limit,
            form,
        );
    }
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.product, &mut scratch.activated, form) };
    for (value, source) in scratch.activated_f.iter_mut().zip(&scratch.activated) {
        *value = f32::from(*source);
    }
    for k in 0..hidden_width {
        let row = &rows.down[k * intermediate..][..intermediate];
        // SAFETY: as above.
        scratch.down[k] = unsafe {
            (arm.dot_e4m3)(
                &scratch.activated_f,
                row,
                row_scale(rows.down_scale, k),
                form,
            )
        };
    }
    let weight = routing;
    match rows.routed_weight {
        crate::model_spec::RoutedWeightBoundary::AfterDownBf16 => {
            // SAFETY: as above.
            unsafe { (arm.round)(&scratch.down, &mut scratch.down_bf, form) };
            for (value, source) in scratch.weighted.iter_mut().zip(&scratch.down_bf) {
                *value = f32::from(*source) * weight;
            }
        }
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16 => {
            for (value, source) in scratch.weighted.iter_mut().zip(&scratch.down) {
                *value = *source * weight;
            }
        }
        crate::model_spec::RoutedWeightBoundary::BeforeDownQuantization => {
            unreachable!("before-down quantization execution is not bound")
        }
    }
    // SAFETY: as above.
    unsafe { (arm.round)(&scratch.weighted, out, form) };
}

fn pairwise(lanes: &[f32; LANES]) -> f32 {
    let low = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    let high = ((lanes[8] + lanes[9]) + (lanes[10] + lanes[11]))
        + ((lanes[12] + lanes[13]) + (lanes[14] + lanes[15]));
    low + high
}

fn scalar_dot(x: &[f32], weights: &[bf16], form: Form) -> f32 {
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let mut lanes = [0f32; LANES];
    match form {
        Form::Lane16 => {
            let mut k = 0;
            while k + LANES <= x.len() {
                for lane in 0..LANES {
                    lanes[lane] = x[k + lane].mul_add(f32::from(weights[k + lane]), lanes[lane]);
                }
                k += LANES;
            }
            while k < x.len() {
                let lane = k % LANES;
                lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
                k += 1;
            }
        }
        Form::Lane8 => {
            // The production kernel: lane L owns the 8-element vector at v = L, L+8, ...; each
            // vector is summed in index order from zero, then added to the lane accumulator.
            let vectors = x.len() / (LANES / 2);
            let mut accs = [0.0f32; LANES / 2];
            for v in 0..vectors {
                let mut inner = 0.0f32;
                for step in 0..LANES / 2 {
                    let index = v * (LANES / 2) + step;
                    inner = x[index].mul_add(f32::from(weights[index]), inner);
                }
                accs[v % (LANES / 2)] += inner;
            }
            for (lane, value) in lanes.iter_mut().zip(accs) {
                *lane = value;
            }
            let mut k = vectors * (LANES / 2);
            while k < x.len() {
                let lane = k % (LANES / 2);
                lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
                k += 1;
            }
        }
    }
    form.reduce(&mut lanes)
}

fn scalar_dot_e4m3(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let mut lanes = [0f32; LANES];
    let weight = |index: usize| f32::from(crate::fp8::effective_weight(codes[index], scale));
    match form {
        Form::Lane16 => {
            let mut k = 0;
            while k + LANES <= x.len() {
                for lane in 0..LANES {
                    lanes[lane] = x[k + lane].mul_add(weight(k + lane), lanes[lane]);
                }
                k += LANES;
            }
            while k < x.len() {
                let lane = k % LANES;
                lanes[lane] = x[k].mul_add(weight(k), lanes[lane]);
                k += 1;
            }
        }
        Form::Lane8 => {
            let vectors = x.len() / (LANES / 2);
            let mut accs = [0.0f32; LANES / 2];
            for v in 0..vectors {
                let mut inner = 0.0f32;
                for step in 0..LANES / 2 {
                    let index = v * (LANES / 2) + step;
                    inner = x[index].mul_add(weight(index), inner);
                }
                accs[v % (LANES / 2)] += inner;
            }
            for (lane, value) in lanes.iter_mut().zip(accs) {
                *lane = value;
            }
            let mut k = vectors * (LANES / 2);
            while k < x.len() {
                let lane = k % (LANES / 2);
                lanes[lane] = x[k].mul_add(weight(k), lanes[lane]);
                k += 1;
            }
        }
    }
    form.reduce(&mut lanes)
}

fn scalar_gate_up(
    x_buf: &[f32],
    row_offsets: &[usize],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [(f32, f32)],
    form: Form,
) {
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        let x = &x_buf[offset..offset + width];
        *dst = (scalar_dot(x, gate, form), scalar_dot(x, up, form));
    }
}

fn scalar_gate_up_e4m3(
    x_buf: &[f32],
    row_offsets: &[usize],
    pair: Fp8Pair<'_>,
    (gate_scale, up_scale): (bf16, bf16),
    out: &mut [(f32, f32)],
    form: Form,
) {
    let Fp8Pair {
        gate,
        up,
        scratch_w,
    } = pair;
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    assert!(
        scratch_w.len() >= width,
        "gate_up_e4m3 scratch_w smaller than width"
    );
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        let x = &x_buf[offset..offset + width];
        *dst = (
            scalar_dot_e4m3(x, gate, gate_scale, form),
            scalar_dot_e4m3(x, up, up_scale, form),
        );
    }
}

fn scalar_down_rows(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [f32],
    form: Form,
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        *dst = scalar_dot(&x_buf[offset..offset + width], down, form);
    }
}

fn scalar_down_rows_e4m3(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[u8],
    down_scale: bf16,
    out: &mut [f32],
    scratch_w: &mut [f32],
    form: Form,
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert!(
        scratch_w.len() >= width,
        "down_rows_e4m3 scratch_w smaller than width"
    );
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        *dst = scalar_dot_e4m3(&x_buf[offset..offset + width], down, down_scale, form);
    }
}

fn scalar_round(values: &[f32], out: &mut [bf16], _form: Form) {
    assert_eq!(values.len(), out.len(), "round operand width mismatch");
    for (value, target) in values.iter().zip(out.iter_mut()) {
        *target = bf16::from_f32(*value);
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "expert_ffn_x86.rs"]
mod x86;

#[cfg(target_arch = "x86_64")]
use x86::{AVX2 as AVX2_ARM, AVX512 as AVX512_ARM};

#[cfg(target_arch = "aarch64")]
#[path = "expert_ffn_aarch64.rs"]
mod aarch64;

#[cfg(target_arch = "aarch64")]
use aarch64::NEON as NEON_ARM;

/// A fixed worker pool over native expert slices with per-job block read leases.
pub struct ExpertPool {
    shape: Shape,
    workers: usize,
    max_rows: usize,
    max_assignments: usize,
    isa: Isa,
    fp8_slot: Option<Fp8Slot>,
    participants: crate::experts::plan::ParticipantTable,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

pub struct Job<'a> {
    pub form: Form,
    pub arena: Arc<HostBlocks>,
    pub hidden: &'a [bf16],
    pub rows: usize,
    pub experts: &'a [ExpertWeights],
    pub assignments: &'a [Assignment],
    pub out: &'a mut [bf16],
}

/// A published pool job; dropping it waits for completion and releases the lease.
/// `ExpertPool::finish` is the form that reports a worker error.
pub struct PendingJob<'a> {
    pool: &'a ExpertPool,
    out: Option<&'a mut [bf16]>,
    armed: bool,
}

impl Drop for PendingJob<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        if let Some(out) = self.out.take() {
            let _ = self.pool.complete(out);
        }
    }
}

/// Fixed-size buffer written at disjoint indices across workers between Release/Acquire barriers.
struct SharedBuf<T>(Box<[UnsafeCell<T>]>);

// SAFETY: writers touch strictly disjoint indices; readers only run after a Release/Acquire barrier.
unsafe impl<T: Send> Sync for SharedBuf<T> {}

impl<T: Copy> SharedBuf<T> {
    fn new(len: usize, value: T) -> Self {
        Self(
            (0..len)
                .map(|_| UnsafeCell::new(value))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        )
    }

    /// SAFETY: caller must guarantee no other thread accesses `index` concurrently.
    #[inline]
    unsafe fn write_disjoint(&self, index: usize, value: T) {
        unsafe { *self.0[index].get() = value };
    }

    /// SAFETY: caller must guarantee no thread writes to this buffer while the slice is live.
    #[inline]
    unsafe fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast::<T>(), self.0.len()) }
    }
}

struct PoolShared {
    job: RwLock<JobSlot>,
    park: Mutex<()>,
    wake: Condvar,
    caller_parked: AtomicBool,
    error: Mutex<Option<String>>,
    boundaries: ExpertBoundaries,
    // Low nine bits are the published participant count.
    generation: AtomicU64,
    pending: AtomicBool,
    prewake: AtomicBool,
    participants: AtomicUsize,
    shutdown: AtomicBool,
    phase1: AtomicUsize,
    finished: AtomicUsize,
    failed: AtomicBool,
    activated: SharedBuf<f32>,
    out: SharedBuf<bf16>,
    worker_wakes: Box<[Arc<WorkerWake>]>,
}

struct WorkerWake {
    park: Mutex<()>,
    wake: Condvar,
    parked: AtomicBool,
}

struct WorkerContext {
    shared: Arc<PoolShared>,
    wake: Arc<WorkerWake>,
    shape: Shape,
    isa: Isa,
    max_assignments: usize,
    fp8_slot: Option<Fp8Slot>,
}

#[derive(Clone, Copy)]
struct ExpertGroup {
    expert: u32,
    start: u16,
    len: u16,
}

#[derive(Clone, Copy)]
struct GroupedItem {
    item: u16,
    row: u16,
    choice: u32,
    weight: f32,
}

struct JobSlot {
    form: Form,
    rows: usize,
    arena: Option<Arc<BlockLease>>,
    hidden_f: Vec<f32>,
    hidden_lane8: Vec<f32>,
    experts: Vec<ExpertWeights>,
    groups: Vec<ExpertGroup>,
    grouped_items: Vec<GroupedItem>,
    expert_group: Vec<u16>,
    group_cursor: Vec<u16>,
    choice_epoch: Vec<u32>,
    epoch: u32,
    blocks: Vec<u32>,
}

impl JobSlot {
    fn new(shape: &Shape, max_rows: usize, max_assignments: usize) -> Self {
        Self {
            form: Form::Lane16,
            rows: 0,
            arena: None,
            hidden_f: vec![0.0; max_rows * shape.hidden],
            hidden_lane8: Vec::new(),
            experts: Vec::with_capacity(max_assignments),
            groups: Vec::with_capacity(max_assignments),
            grouped_items: Vec::with_capacity(max_assignments),
            expert_group: vec![u16::MAX; max_assignments],
            group_cursor: Vec::with_capacity(max_assignments),
            choice_epoch: vec![0u32; max_assignments],
            epoch: 0,
            blocks: Vec::with_capacity(max_assignments),
        }
    }
}

struct Local {
    row_offsets: Vec<usize>,
    pair_out: Vec<(f32, f32)>,
    down_out: Vec<f32>,
    act_lane8: Vec<f32>,
    scratch_w: Vec<f32>,
}

impl Local {
    fn new(shape: &Shape, max_assignments: usize) -> Self {
        Self {
            row_offsets: Vec::with_capacity(max_assignments),
            pair_out: vec![(0.0, 0.0); max_assignments],
            down_out: vec![0.0; max_assignments],
            act_lane8: Vec::new(),
            scratch_w: vec![0.0; shape.hidden.max(shape.intermediate)],
        }
    }
}

/// Host block of every assignment expert; each expert's slices must stay inside one block.
fn fill_assignment_blocks(
    arena: &HostBlocks,
    experts: &[ExpertWeights],
    assignments: &[Assignment],
    blocks: &mut Vec<u32>,
) -> Result<()> {
    let per_block = arena.block_elements();
    blocks.clear();
    for (index, assignment) in assignments.iter().enumerate() {
        let weights = experts
            .get(assignment.expert as usize)
            .with_context(|| format!("assignment {index} expert {}", assignment.expert))?;
        let block = weights.gate_up.start / per_block;
        let end = (block + 1) * per_block;
        ensure!(
            weights.gate_up.end <= end
                && weights.down.start >= block * per_block
                && weights.down.end <= end,
            "expert {} weights span host blocks",
            assignment.expert
        );
        blocks.push(u32::try_from(block).context("host block index exceeds u32")?);
    }
    Ok(())
}

/// Cache-line-aligned work partition across `workers`.
fn block_aligned(
    index: usize,
    workers: usize,
    total: usize,
    align: usize,
) -> std::ops::Range<usize> {
    let raw = total.div_ceil(workers);
    let chunk = if align > 1 && total >= align * workers {
        raw.div_ceil(align) * align
    } else {
        raw
    };
    let start = (index * chunk).min(total);
    let end = ((index + 1) * chunk).min(total);
    start..end
}

include!("expert_ffn_pool.rs");

pub fn measure_service_table(
    shape: Shape,
    ring_experts: u32,
    workers: &[u32],
    rows: &[u32],
    missed: &[u32],
    format: crate::model_spec::ExpertFormat,
    form: Form,
) -> Result<Vec<crate::experts::plan::ServiceCell>> {
    Shape::new(shape.hidden, shape.intermediate)?;
    let rows_max = *rows.iter().max().context("empty service row lattice")? as usize;
    let missed_max = *missed.iter().max().context("empty service miss lattice")? as usize;
    ensure!(
        !workers.is_empty()
            && workers.iter().all(|&n| n > 0 && n <= 256)
            && rows.iter().all(|&n| n > 0)
            && missed.iter().all(|&n| n > 0),
        "invalid expert service lattice: workers={workers:?} rows={rows:?} missed={missed:?}"
    );
    ensure!(
        ring_experts as usize >= missed_max,
        "expert service ring {ring_experts} cannot hold {missed_max} misses"
    );
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: ring_experts,
        hidden: u32::try_from(shape.hidden)?,
        intermediate: u32::try_from(shape.intermediate)?,
        top_k: u32::try_from(missed_max)?,
    };
    let layout = ExpertLayout::new(format, &geometry)?;
    let per = usize::try_from(layout.slot_bytes() / 2)?;
    let max_assignments = rows_max
        .checked_mul(missed_max)
        .context("service assignment extent overflow")?;
    ensure!(
        max_assignments <= usize::from(u16::MAX),
        "service assignments {max_assignments} exceed pool capacity {}",
        u16::MAX
    );
    let arena = HostBlocks::new(ring_experts, per)?;
    let mut values = vec![bf16::ZERO; per];
    match &layout {
        ExpertLayout::Bf16Fused { .. } | ExpertLayout::Bf16Separate { .. } => {
            for (index, value) in values.iter_mut().enumerate() {
                *value = bf16::from_f32((((index % 251) as f32) - 125.0) / 128.0);
            }
        }
        ExpertLayout::Fp8W8a16(slot) => {
            for (word, value) in values[..slot.gate_scale.start as usize / 2]
                .iter_mut()
                .enumerate()
            {
                let code =
                    |index| (((index * 37 + 11) % 64) as u8) | ((((index / 7) & 1) as u8) << 7);
                *value = bf16::from_le_bytes([code(2 * word), code(2 * word + 1)]);
            }
            for (row, value) in values[slot.gate_scale.start as usize / 2..]
                .iter_mut()
                .enumerate()
            {
                *value = bf16::from_f32((1.0 + (row % 19) as f32 / 32.0) / 8.0);
            }
        }
        ExpertLayout::Fp8W8a16Block(..) => {
            unreachable!("block-scale fixtures are covered by the real checkpoint gate")
        }
        ExpertLayout::Fp4E2m1Block(..) => {
            anyhow::bail!("E2M1 CPU expert fixtures are not bound yet")
        }
    }
    for expert in 0..ring_experts {
        arena.claim(expert)?.slice()?.copy_from_slice(&values);
    }
    let hidden: Vec<bf16> = (0..rows_max * shape.hidden)
        .map(|k| bf16::from_f32(((k as f64 * 0.6180339887498949 + 0.9).sin() * 0.75) as f32))
        .collect();
    let mut cells = Vec::new();
    let mut cursor = 0usize;
    for &workers in workers {
        let pool = ExpertPool::new(
            workers as usize,
            shape,
            rows_max,
            max_assignments,
            layout.fp8_slot().cloned(),
        )?;
        for &rows in rows {
            let row_started = std::time::Instant::now();
            for &missed in missed {
                let assignments: Vec<Assignment> = (0..rows * missed)
                    .map(|slot| Assignment {
                        row: slot / missed,
                        choice: slot,
                        expert: slot % missed,
                        weight: bf16::from_f32(0.125 * ((slot % missed) as f32 + 1.0)).to_f32(),
                    })
                    .collect();
                let mut out = vec![bf16::ZERO; assignments.len() * shape.hidden];
                let mut samples = [0.0; 5];
                for trial in 0..6 {
                    cursor = (cursor + missed as usize) % ring_experts as usize;
                    let selected: Vec<ExpertWeights> = (0..missed as usize)
                        .map(|choice| {
                            let start = ((cursor + choice) % ring_experts as usize) * per;
                            ExpertWeights::from_slot(shape, start..start + per, &layout)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let started = std::time::Instant::now();
                    pool.run(Job {
                        form,
                        arena: arena.clone(),
                        hidden: &hidden[..rows as usize * shape.hidden],
                        rows: rows as usize,
                        experts: &selected,
                        assignments: &assignments,
                        out: &mut out,
                    })?;
                    let seconds = started.elapsed().as_secs_f64();
                    ensure!(
                        out.iter().all(|x| x.to_f32().is_finite()),
                        "non-finite CPU service output: workers={workers} rows={rows} missed={missed}"
                    );
                    if trial > 0 {
                        samples[trial - 1] = seconds;
                    }
                }
                samples.sort_by(f64::total_cmp);
                cells.push(crate::experts::plan::ServiceCell {
                    workers,
                    rows,
                    experts: missed,
                    seconds: samples[2],
                });
            }
            eprintln!(
                "{}",
                serde_json::json!({"expert_service_setup":{"form":form,"workers":workers,"rows":rows,"cells":missed.len(),"wall_seconds":row_started.elapsed().as_secs_f64()}})
            );
        }
    }
    Ok(cells)
}

#[cfg(test)]
#[path = "expert_ffn_tests.rs"]
mod tests;
