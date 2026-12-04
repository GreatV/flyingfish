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
        Self::Scalar
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2+fma",
            Self::Avx512Bf16 => "avx512bf16",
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
            #[cfg(not(target_arch = "x86_64"))]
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
        #[cfg(not(target_arch = "x86_64"))]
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
mod x86 {
    use super::{Arm, Form, Fp8Pair, LANES, bf16};
    use std::arch::x86_64::*;

    /// Input row r contains GPU lane r's eight consecutive dot elements.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn transpose8(rows: [__m256; 8]) -> [__m256; 8] {
        let mut pairs = [_mm256_setzero_ps(); 8];
        for j in 0..4 {
            pairs[2 * j] = _mm256_unpacklo_ps(rows[2 * j], rows[2 * j + 1]);
            pairs[2 * j + 1] = _mm256_unpackhi_ps(rows[2 * j], rows[2 * j + 1]);
        }
        let mut quads = [_mm256_setzero_ps(); 8];
        for j in 0..2 {
            let b = j * 4;
            quads[b] = _mm256_shuffle_ps::<0x44>(pairs[b], pairs[b + 2]);
            quads[b + 1] = _mm256_shuffle_ps::<0xee>(pairs[b], pairs[b + 2]);
            quads[b + 2] = _mm256_shuffle_ps::<0x44>(pairs[b + 1], pairs[b + 3]);
            quads[b + 3] = _mm256_shuffle_ps::<0xee>(pairs[b + 1], pairs[b + 3]);
        }
        let mut cols = [_mm256_setzero_ps(); 8];
        for j in 0..4 {
            cols[j] = _mm256_permute2f128_ps::<0x20>(quads[j], quads[j + 4]);
            cols[j + 4] = _mm256_permute2f128_ps::<0x31>(quads[j], quads[j + 4]);
        }
        cols
    }

    /// Pre-transposes every full 64-element block of `src` into `[step 0..8][lane 0..8]` for
    /// zero-transpose `Form::Lane8` matvecs; copies the `< 64` tail row-major.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn pretranspose_lane8_row(src: &[f32], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len(), "lane8 pretranspose length mismatch");
        let full64 = src.len() / 64 * 64;
        let mut k = 0;
        while k < full64 {
            let mut xs = [_mm256_setzero_ps(); 8];
            for (j, slot) in xs.iter_mut().enumerate() {
                *slot = unsafe { _mm256_loadu_ps(src.as_ptr().add(k + j * 8)) };
            }
            let t = unsafe { transpose8(xs) };
            for (j, &row) in t.iter().enumerate() {
                unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(k + j * 8), row) };
            }
            k += 64;
        }
        if full64 < src.len() {
            dst[full64..].copy_from_slice(&src[full64..]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn widen_bf16_slice(src: &[bf16], dst: &mut [f32]) {
        assert_eq!(src.len(), dst.len(), "widen length mismatch");
        let mut k = 0;
        while k + 8 <= src.len() {
            unsafe {
                let v = widen8(src.as_ptr().add(k));
                _mm256_storeu_ps(dst.as_mut_ptr().add(k), v);
            }
            k += 8;
        }
        for (d, &s) in dst[k..].iter_mut().zip(&src[k..]) {
            *d = f32::from(s);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn round_avx2(values: &[f32], out: &mut [bf16], _form: Form) {
        assert_eq!(values.len(), out.len(), "round operand width mismatch");
        let c_7fff = _mm256_set1_epi32(0x7fff);
        let c_1 = _mm256_set1_epi32(1);
        let mut k = 0;
        while k + 16 <= values.len() {
            unsafe {
                let v0 = _mm256_loadu_ps(values.as_ptr().add(k));
                let v1 = _mm256_loadu_ps(values.as_ptr().add(k + 8));
                let nan0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
                let nan1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
                if (nan0 | nan1) == 0 {
                    let b0 = _mm256_castps_si256(v0);
                    let l0 = _mm256_and_si256(_mm256_srli_epi32(b0, 16), c_1);
                    let r0 =
                        _mm256_srli_epi32(_mm256_add_epi32(b0, _mm256_add_epi32(c_7fff, l0)), 16);
                    let b1 = _mm256_castps_si256(v1);
                    let l1 = _mm256_and_si256(_mm256_srli_epi32(b1, 16), c_1);
                    let r1 =
                        _mm256_srli_epi32(_mm256_add_epi32(b1, _mm256_add_epi32(c_7fff, l1)), 16);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(r0, r1));
                    _mm256_storeu_si256(out.as_mut_ptr().add(k).cast(), packed);
                } else {
                    for (target, &value) in out[k..k + 16].iter_mut().zip(&values[k..k + 16]) {
                        *target = bf16::from_f32(value);
                    }
                }
            }
            k += 16;
        }
        for (value, target) in values[k..].iter().zip(out[k..].iter_mut()) {
            *target = bf16::from_f32(*value);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn load_x64<const PRE: bool>(x: *const f32, k: usize) -> [__m256; 8] {
        let mut xs = [_mm256_setzero_ps(); 8];
        for (j, slot) in xs.iter_mut().enumerate() {
            *slot = unsafe { _mm256_loadu_ps(x.add(k + j * 8)) };
        }
        if PRE { xs } else { unsafe { transpose8(xs) } }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn load_bf16_w64(weights: *const bf16, k: usize) -> [__m256; 8] {
        let mut ws = [_mm256_setzero_ps(); 8];
        for (j, slot) in ws.iter_mut().enumerate() {
            *slot = unsafe { widen8(weights.add(k + j * 8)) };
        }
        unsafe { transpose8(ws) }
    }

    /// Decodes 64 consecutive E4M3 weights via 4x16-byte SIMD passes.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn load_e4m3_w64(codes: *const u8, k: usize, factor: __m256) -> [__m256; 8] {
        let (w0, w1) = unsafe { decode16_scaled(codes.add(k), factor) };
        let (w2, w3) = unsafe { decode16_scaled(codes.add(k + 16), factor) };
        let (w4, w5) = unsafe { decode16_scaled(codes.add(k + 32), factor) };
        let (w6, w7) = unsafe { decode16_scaled(codes.add(k + 48), factor) };
        unsafe { transpose8([w0, w1, w2, w3, w4, w5, w6, w7]) }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn lane8_chain_add(acc: __m256, xs: &[__m256; 8], ws: &[__m256; 8]) -> __m256 {
        let mut chain = _mm256_setzero_ps();
        for j in 0..8 {
            chain = _mm256_fmadd_ps(xs[j], ws[j], chain);
        }
        _mm256_add_ps(acc, chain)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn lane8_bf16_tail(mut acc: __m256, x: &[f32], weights: &[bf16], full64: usize) -> f32 {
        let rem_vecs = (x.len() - full64) / 8;
        if rem_vecs > 0 {
            let mut xs = [_mm256_setzero_ps(); 8];
            let mut ws = [_mm256_setzero_ps(); 8];
            for j in 0..rem_vecs {
                xs[j] = unsafe { _mm256_loadu_ps(x.as_ptr().add(full64 + j * 8)) };
                ws[j] = unsafe { widen8(weights.as_ptr().add(full64 + j * 8)) };
            }
            let xs = unsafe { transpose8(xs) };
            let ws = unsafe { transpose8(ws) };
            acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
        }
        let mut lanes = [0.0; LANES];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        for k in (x.len() / 8 * 8)..x.len() {
            lanes[k % 8] = x[k].mul_add(weights[k].to_f32(), lanes[k % 8]);
        }
        Form::Lane8.reduce(&mut lanes)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn lane8_e4m3_tail(
        mut acc: __m256,
        x: &[f32],
        codes: &[u8],
        scale: bf16,
        factor: __m256,
        full64: usize,
    ) -> f32 {
        let rem_vecs = (x.len() - full64) / 8;
        if rem_vecs > 0 {
            let mut xs = [_mm256_setzero_ps(); 8];
            let mut ws = [_mm256_setzero_ps(); 8];
            for (j, slot) in xs.iter_mut().enumerate().take(rem_vecs) {
                *slot = unsafe { _mm256_loadu_ps(x.as_ptr().add(full64 + j * 8)) };
            }
            let mut j = 0;
            while j + 2 <= rem_vecs {
                let (wl, wh) =
                    unsafe { decode16_scaled(codes.as_ptr().add(full64 + j * 8), factor) };
                ws[j] = wl;
                ws[j + 1] = wh;
                j += 2;
            }
            if j < rem_vecs {
                let mut packed = [0u8; 16];
                packed[..8].copy_from_slice(&codes[full64 + j * 8..full64 + j * 8 + 8]);
                let (wl, _) = unsafe { decode16_scaled(packed.as_ptr(), factor) };
                ws[j] = wl;
            }
            let xs = unsafe { transpose8(xs) };
            let ws = unsafe { transpose8(ws) };
            acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
        }
        let mut lanes = [0.0; LANES];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
        for k in (x.len() / 8 * 8)..x.len() {
            let weight = crate::fp8::effective_weight(codes[k], scale).to_f32();
            lanes[k % 8] = x[k].mul_add(weight, lanes[k % 8]);
        }
        Form::Lane8.reduce(&mut lanes)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_lane8(x: &[f32], weights: &[bf16]) -> f32 {
        assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
        let full64 = x.len() / 64 * 64;
        let mut acc = _mm256_setzero_ps();
        let mut k = 0;
        while k < full64 {
            let xs = unsafe { load_x64::<false>(x.as_ptr(), k) };
            let ws = unsafe { load_bf16_w64(weights.as_ptr(), k) };
            acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
            k += 64;
        }
        unsafe { lane8_bf16_tail(acc, x, weights, full64) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_e4m3_lane8(x: &[f32], codes: &[u8], scale: bf16) -> f32 {
        assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
        let factor = _mm256_set1_ps(scale.to_f32());
        let full64 = x.len() / 64 * 64;
        let mut acc = _mm256_setzero_ps();
        let mut k = 0;
        while k < full64 {
            let xs = unsafe { load_x64::<false>(x.as_ptr(), k) };
            let ws = unsafe { load_e4m3_w64(codes.as_ptr(), k, factor) };
            acc = unsafe { lane8_chain_add(acc, &xs, &ws) };
            k += 64;
        }
        unsafe { lane8_e4m3_tail(acc, x, codes, scale, factor, full64) }
    }

    #[inline]
    fn assert_row_offsets(buf_len: usize, row_offsets: &[usize], width: usize) {
        for &offset in row_offsets {
            assert!(
                offset.checked_add(width).is_some_and(|end| end <= buf_len),
                "row offset {offset} + width {width} exceeds x_buf len {buf_len}"
            );
        }
    }

    /// Fused gate+up for `Form::Lane8` sharing transposed `x` across gate & up and transposed weights across rows.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gate_up_lane8_impl<const PRE: bool>(
        x_buf: &[f32],
        row_offsets: &[usize],
        gate: &[bf16],
        up: &[bf16],
        out: &mut [(f32, f32)],
    ) {
        let width = gate.len();
        assert_eq!(width, up.len(), "gate/up width mismatch");
        assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        let full64 = width / 64 * 64;
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let mut g_acc = [_mm256_setzero_ps(); 4];
            let mut u_acc = [_mm256_setzero_ps(); 4];
            let mut k = 0;
            while k < full64 {
                let wg = unsafe { load_bf16_w64(gate.as_ptr(), k) };
                let wu = unsafe { load_bf16_w64(up.as_ptr(), k) };
                for r in 0..chunk {
                    let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                    let xs = unsafe { load_x64::<PRE>(xp, k) };
                    g_acc[r] = unsafe { lane8_chain_add(g_acc[r], &xs, &wg) };
                    u_acc[r] = unsafe { lane8_chain_add(u_acc[r], &xs, &wu) };
                }
                k += 64;
            }
            for r in 0..chunk {
                let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] = unsafe {
                    (
                        lane8_bf16_tail(g_acc[r], x, gate, full64),
                        lane8_bf16_tail(u_acc[r], x, up, full64),
                    )
                };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn gate_up_e4m3_lane8_impl<const PRE: bool>(
        x_buf: &[f32],
        row_offsets: &[usize],
        pair: Fp8Pair<'_>,
        (gate_scale, up_scale): (bf16, bf16),
        out: &mut [(f32, f32)],
    ) {
        let width = pair.gate.len();
        assert_eq!(width, pair.up.len(), "gate/up width mismatch");
        assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        let g_factor = _mm256_set1_ps(gate_scale.to_f32());
        let u_factor = _mm256_set1_ps(up_scale.to_f32());
        let full64 = width / 64 * 64;
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let mut g_acc = [_mm256_setzero_ps(); 4];
            let mut u_acc = [_mm256_setzero_ps(); 4];
            let mut k = 0;
            while k < full64 {
                let wg = unsafe { load_e4m3_w64(pair.gate.as_ptr(), k, g_factor) };
                let wu = unsafe { load_e4m3_w64(pair.up.as_ptr(), k, u_factor) };
                for r in 0..chunk {
                    let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                    let xs = unsafe { load_x64::<PRE>(xp, k) };
                    g_acc[r] = unsafe { lane8_chain_add(g_acc[r], &xs, &wg) };
                    u_acc[r] = unsafe { lane8_chain_add(u_acc[r], &xs, &wu) };
                }
                k += 64;
            }
            for r in 0..chunk {
                let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] = unsafe {
                    (
                        lane8_e4m3_tail(g_acc[r], x, pair.gate, gate_scale, g_factor, full64),
                        lane8_e4m3_tail(u_acc[r], x, pair.up, up_scale, u_factor, full64),
                    )
                };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn down_rows_lane8_impl<const PRE: bool>(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[bf16],
        out: &mut [f32],
    ) {
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        let full64 = width / 64 * 64;
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut k = 0;
            while k < full64 {
                let ws = unsafe { load_bf16_w64(down.as_ptr(), k) };
                for r in 0..chunk {
                    let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                    let xs = unsafe { load_x64::<PRE>(xp, k) };
                    acc[r] = unsafe { lane8_chain_add(acc[r], &xs, &ws) };
                }
                k += 64;
            }
            for r in 0..chunk {
                let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] = unsafe { lane8_bf16_tail(acc[r], x, down, full64) };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn down_rows_e4m3_lane8_impl<const PRE: bool>(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[u8],
        down_scale: bf16,
        out: &mut [f32],
    ) {
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        let factor = _mm256_set1_ps(down_scale.to_f32());
        let full64 = width / 64 * 64;
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let mut acc = [_mm256_setzero_ps(); 4];
            let mut k = 0;
            while k < full64 {
                let ws = unsafe { load_e4m3_w64(down.as_ptr(), k, factor) };
                for r in 0..chunk {
                    let xp = unsafe { x_buf.as_ptr().add(row_offsets[cursor + r]) };
                    let xs = unsafe { load_x64::<PRE>(xp, k) };
                    acc[r] = unsafe { lane8_chain_add(acc[r], &xs, &ws) };
                }
                k += 64;
            }
            for r in 0..chunk {
                let x = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] =
                    unsafe { lane8_e4m3_tail(acc[r], x, down, down_scale, factor, full64) };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gate_up_lane8_pre(
        x_buf: &[f32],
        row_offsets: &[usize],
        gate: &[bf16],
        up: &[bf16],
        out: &mut [(f32, f32)],
        _form: Form,
    ) {
        unsafe { gate_up_lane8_impl::<true>(x_buf, row_offsets, gate, up, out) };
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gate_up_e4m3_lane8_pre(
        x_buf: &[f32],
        row_offsets: &[usize],
        pair: Fp8Pair<'_>,
        scales: (bf16, bf16),
        out: &mut [(f32, f32)],
        _form: Form,
    ) {
        unsafe { gate_up_e4m3_lane8_impl::<true>(x_buf, row_offsets, pair, scales, out) };
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn down_rows_lane8_pre(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[bf16],
        out: &mut [f32],
        _form: Form,
    ) {
        unsafe { down_rows_lane8_impl::<true>(x_buf, row_offsets, down, out) };
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn down_rows_e4m3_lane8_pre(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[u8],
        down_scale: bf16,
        out: &mut [f32],
        _scratch_w: &mut [f32],
        _form: Form,
    ) {
        unsafe { down_rows_e4m3_lane8_impl::<true>(x_buf, row_offsets, down, down_scale, out) };
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot(x: &[f32], weights: &[bf16], form: Form) -> f32 {
        if form == Form::Lane8 {
            return unsafe { dot_lane8(x, weights) };
        }
        assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
        let mut low = _mm256_setzero_ps();
        let mut high = _mm256_setzero_ps();
        let mut k = 0;
        while k + LANES <= x.len() {
            unsafe {
                let xl = _mm256_loadu_ps(x.as_ptr().add(k));
                let xh = _mm256_loadu_ps(x.as_ptr().add(k + 8));
                low = _mm256_fmadd_ps(xl, widen8(weights.as_ptr().add(k)), low);
                high = _mm256_fmadd_ps(xh, widen8(weights.as_ptr().add(k + 8)), high);
            }
            k += LANES;
        }
        unsafe { reduce_pair(low, high, x, weights, k, form) }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce_pair(
        low: __m256,
        high: __m256,
        x: &[f32],
        weights: &[bf16],
        mut k: usize,
        form: Form,
    ) -> f32 {
        let mut lanes = [0f32; LANES];
        unsafe {
            _mm256_storeu_ps(lanes.as_mut_ptr(), low);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), high);
        }
        while k < x.len() {
            let lane = k % LANES;
            lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
            k += 1;
        }
        form.reduce(&mut lanes)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn reduce_pair_e4m3(
        low: __m256,
        high: __m256,
        x: &[f32],
        codes: &[u8],
        scale: bf16,
        mut k: usize,
        form: Form,
    ) -> f32 {
        let mut lanes = [0f32; LANES];
        unsafe {
            _mm256_storeu_ps(lanes.as_mut_ptr(), low);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), high);
        }
        while k < x.len() {
            let lane = k % LANES;
            let weight = f32::from(crate::fp8::effective_weight(codes[k], scale));
            lanes[lane] = x[k].mul_add(weight, lanes[lane]);
            k += 1;
        }
        form.reduce(&mut lanes)
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn widen8(values: *const bf16) -> __m256 {
        unsafe {
            let packed = _mm_loadu_si128(values as *const __m128i);
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16))
        }
    }

    /// 16-byte in-register E4M3 decode to BF16 bit patterns (`u16x16`): bias 7, no infinity,
    /// magnitude 0x7f is NaN (`0x7fc0`), exponent 0 decodes to mantissa / 512.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn decode16_bf16_bits(codes: *const u8) -> __m256i {
        unsafe {
            let raw = _mm_loadu_si128(codes as *const __m128i);
            let mag8 = _mm_and_si128(raw, _mm_set1_epi8(0x7f));
            let lut = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, 17, 10, 7, 4, 3, 2, 1);
            let adj8 = _mm_shuffle_epi8(lut, _mm_add_epi8(mag8, _mm_set1_epi8(0x78)));
            let raw16 = _mm256_cvtepu8_epi16(raw);
            let adj16 = _mm256_cvtepi8_epi16(adj8);
            let sign16 = _mm256_and_si256(_mm256_slli_epi16(raw16, 8), _mm256_set1_epi16(-32768));
            let mag16 = _mm256_and_si256(raw16, _mm256_set1_epi16(0x007f));
            let base16 = _mm256_add_epi16(mag16, _mm256_set1_epi16(0x03c0));
            let abs16 = _mm256_slli_epi16(_mm256_subs_epu16(base16, adj16), 4);
            let nan_fix = _mm256_and_si256(
                _mm256_cmpeq_epi16(mag16, _mm256_set1_epi16(0x007f)),
                _mm256_set1_epi16(0x3c30),
            );
            _mm256_or_si256(sign16, _mm256_xor_si256(abs16, nan_fix))
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn decode16_vpshufb(codes: *const u8) -> (__m256, __m256) {
        unsafe {
            let bf16_16 = decode16_bf16_bits(codes);
            let low16 = _mm256_castsi256_si128(bf16_16);
            let high16 = _mm256_extracti128_si256::<1>(bf16_16);
            let dl = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(low16), 16));
            let dh = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(high16), 16));
            (dl, dh)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode16_scaled(codes: *const u8, factor: __m256) -> (__m256, __m256) {
        unsafe {
            let (dl, dh) = decode16_vpshufb(codes);
            (
                round_bf16x8(_mm256_mul_ps(dl, factor)),
                round_bf16x8(_mm256_mul_ps(dh, factor)),
            )
        }
    }

    /// Rounds f32 lanes to BF16 (RNE) and widens back; matches `bf16::from_f32` for finite values.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn round_bf16x8(values: __m256) -> __m256 {
        let bits = _mm256_castps_si256(values);
        let lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        let bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
        let rounded = _mm256_add_epi32(bits, bias);
        _mm256_castsi256_ps(_mm256_and_si256(rounded, _mm256_set1_epi32(-65536)))
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_e4m3(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
        if form == Form::Lane8 {
            return unsafe { dot_e4m3_lane8(x, codes, scale) };
        }
        assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
        let factor = _mm256_set1_ps(scale.to_f32());
        let mut low = _mm256_setzero_ps();
        let mut high = _mm256_setzero_ps();
        let mut k = 0;
        while k + LANES <= x.len() {
            unsafe {
                let xl = _mm256_loadu_ps(x.as_ptr().add(k));
                let xh = _mm256_loadu_ps(x.as_ptr().add(k + 8));
                let (wl, wh) = decode16_scaled(codes.as_ptr().add(k), factor);
                low = _mm256_fmadd_ps(xl, wl, low);
                high = _mm256_fmadd_ps(xh, wh, high);
            }
            k += LANES;
        }
        unsafe { reduce_pair_e4m3(low, high, x, codes, scale, k, form) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gate_up(
        x_buf: &[f32],
        row_offsets: &[usize],
        gate: &[bf16],
        up: &[bf16],
        out: &mut [(f32, f32)],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe { gate_up_lane8_impl::<false>(x_buf, row_offsets, gate, up, out) };
            return;
        }
        let width = gate.len();
        assert_eq!(width, up.len(), "gate/up width mismatch");
        assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
        if row_offsets.len() == 1 {
            let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
            let mut g0_l = _mm256_setzero_ps();
            let mut g0_h = _mm256_setzero_ps();
            let mut u0_l = _mm256_setzero_ps();
            let mut u0_h = _mm256_setzero_ps();
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                    let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                    g0_l = _mm256_fmadd_ps(x0l, widen8(gate.as_ptr().add(k)), g0_l);
                    g0_h = _mm256_fmadd_ps(x0h, widen8(gate.as_ptr().add(k + 8)), g0_h);
                    u0_l = _mm256_fmadd_ps(x0l, widen8(up.as_ptr().add(k)), u0_l);
                    u0_h = _mm256_fmadd_ps(x0h, widen8(up.as_ptr().add(k + 8)), u0_h);
                }
                k += LANES;
            }
            out[0] = unsafe {
                (
                    reduce_pair(g0_l, g0_h, x0, gate, k, form),
                    reduce_pair(u0_l, u0_h, x0, up, k, form),
                )
            };
            return;
        }
        if row_offsets.len() == 2 {
            let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
            let x1 = &x_buf[row_offsets[1]..row_offsets[1] + width];
            let mut g0_l = _mm256_setzero_ps();
            let mut g0_h = _mm256_setzero_ps();
            let mut u0_l = _mm256_setzero_ps();
            let mut u0_h = _mm256_setzero_ps();
            let mut g1_l = _mm256_setzero_ps();
            let mut g1_h = _mm256_setzero_ps();
            let mut u1_l = _mm256_setzero_ps();
            let mut u1_h = _mm256_setzero_ps();
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let gl = widen8(gate.as_ptr().add(k));
                    let gh = widen8(gate.as_ptr().add(k + 8));
                    let ul = widen8(up.as_ptr().add(k));
                    let uh = widen8(up.as_ptr().add(k + 8));
                    let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                    let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                    let x1l = _mm256_loadu_ps(x1.as_ptr().add(k));
                    let x1h = _mm256_loadu_ps(x1.as_ptr().add(k + 8));
                    g0_l = _mm256_fmadd_ps(x0l, gl, g0_l);
                    g0_h = _mm256_fmadd_ps(x0h, gh, g0_h);
                    u0_l = _mm256_fmadd_ps(x0l, ul, u0_l);
                    u0_h = _mm256_fmadd_ps(x0h, uh, u0_h);
                    g1_l = _mm256_fmadd_ps(x1l, gl, g1_l);
                    g1_h = _mm256_fmadd_ps(x1h, gh, g1_h);
                    u1_l = _mm256_fmadd_ps(x1l, ul, u1_l);
                    u1_h = _mm256_fmadd_ps(x1h, uh, u1_h);
                }
                k += LANES;
            }
            out[0] = unsafe {
                (
                    reduce_pair(g0_l, g0_h, x0, gate, k, form),
                    reduce_pair(u0_l, u0_h, x0, up, k, form),
                )
            };
            out[1] = unsafe {
                (
                    reduce_pair(g1_l, g1_h, x1, gate, k, form),
                    reduce_pair(u1_l, u1_h, x1, up, k, form),
                )
            };
            return;
        }
        let mut cursor = 0;
        let mut gate_tmp = [0.0f32; 4];
        let mut up_tmp = [0.0f32; 4];
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            unsafe {
                down_rows(
                    x_buf,
                    &row_offsets[cursor..cursor + chunk],
                    gate,
                    &mut gate_tmp[..chunk],
                    form,
                );
                down_rows(
                    x_buf,
                    &row_offsets[cursor..cursor + chunk],
                    up,
                    &mut up_tmp[..chunk],
                    form,
                );
            }
            for r in 0..chunk {
                out[cursor + r] = (gate_tmp[r], up_tmp[r]);
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn gate_up_e4m3(
        x_buf: &[f32],
        row_offsets: &[usize],
        pair: Fp8Pair<'_>,
        (gate_scale, up_scale): (bf16, bf16),
        out: &mut [(f32, f32)],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe {
                gate_up_e4m3_lane8_impl::<false>(
                    x_buf,
                    row_offsets,
                    pair,
                    (gate_scale, up_scale),
                    out,
                );
            }
            return;
        }
        let Fp8Pair {
            gate,
            up,
            scratch_w,
        } = pair;
        let width = gate.len();
        assert_eq!(width, up.len(), "gate/up width mismatch");
        assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
        let g_factor = _mm256_set1_ps(gate_scale.to_f32());
        let u_factor = _mm256_set1_ps(up_scale.to_f32());
        if row_offsets.len() == 1 {
            let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
            let mut g0_l = _mm256_setzero_ps();
            let mut g0_h = _mm256_setzero_ps();
            let mut u0_l = _mm256_setzero_ps();
            let mut u0_h = _mm256_setzero_ps();
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                    let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                    let (gl, gh) = decode16_scaled(gate.as_ptr().add(k), g_factor);
                    let (ul, uh) = decode16_scaled(up.as_ptr().add(k), u_factor);
                    g0_l = _mm256_fmadd_ps(x0l, gl, g0_l);
                    g0_h = _mm256_fmadd_ps(x0h, gh, g0_h);
                    u0_l = _mm256_fmadd_ps(x0l, ul, u0_l);
                    u0_h = _mm256_fmadd_ps(x0h, uh, u0_h);
                }
                k += LANES;
            }
            out[0] = unsafe {
                (
                    reduce_pair_e4m3(g0_l, g0_h, x0, gate, gate_scale, k, form),
                    reduce_pair_e4m3(u0_l, u0_h, x0, up, up_scale, k, form),
                )
            };
            return;
        }
        if row_offsets.len() == 2 {
            let x0 = &x_buf[row_offsets[0]..row_offsets[0] + width];
            let x1 = &x_buf[row_offsets[1]..row_offsets[1] + width];
            let mut g0_l = _mm256_setzero_ps();
            let mut g0_h = _mm256_setzero_ps();
            let mut u0_l = _mm256_setzero_ps();
            let mut u0_h = _mm256_setzero_ps();
            let mut g1_l = _mm256_setzero_ps();
            let mut g1_h = _mm256_setzero_ps();
            let mut u1_l = _mm256_setzero_ps();
            let mut u1_h = _mm256_setzero_ps();
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let (gl, gh) = decode16_scaled(gate.as_ptr().add(k), g_factor);
                    let (ul, uh) = decode16_scaled(up.as_ptr().add(k), u_factor);
                    let x0l = _mm256_loadu_ps(x0.as_ptr().add(k));
                    let x0h = _mm256_loadu_ps(x0.as_ptr().add(k + 8));
                    let x1l = _mm256_loadu_ps(x1.as_ptr().add(k));
                    let x1h = _mm256_loadu_ps(x1.as_ptr().add(k + 8));
                    g0_l = _mm256_fmadd_ps(x0l, gl, g0_l);
                    g0_h = _mm256_fmadd_ps(x0h, gh, g0_h);
                    u0_l = _mm256_fmadd_ps(x0l, ul, u0_l);
                    u0_h = _mm256_fmadd_ps(x0h, uh, u0_h);
                    g1_l = _mm256_fmadd_ps(x1l, gl, g1_l);
                    g1_h = _mm256_fmadd_ps(x1h, gh, g1_h);
                    u1_l = _mm256_fmadd_ps(x1l, ul, u1_l);
                    u1_h = _mm256_fmadd_ps(x1h, uh, u1_h);
                }
                k += LANES;
            }
            out[0] = unsafe {
                (
                    reduce_pair_e4m3(g0_l, g0_h, x0, gate, gate_scale, k, form),
                    reduce_pair_e4m3(u0_l, u0_h, x0, up, up_scale, k, form),
                )
            };
            out[1] = unsafe {
                (
                    reduce_pair_e4m3(g1_l, g1_h, x1, gate, gate_scale, k, form),
                    reduce_pair_e4m3(u1_l, u1_h, x1, up, up_scale, k, form),
                )
            };
            return;
        }
        // Decodes `gate` once for all rows, then `up` once for all rows.
        unsafe {
            down_rows_e4m3_pair::<false>(
                x_buf,
                row_offsets,
                gate,
                gate_scale,
                out,
                scratch_w,
                form,
            );
            down_rows_e4m3_pair::<true>(x_buf, row_offsets, up, up_scale, out, scratch_w, form);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn down_rows_e4m3_pair<const SECOND: bool>(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[u8],
        down_scale: bf16,
        out: &mut [(f32, f32)],
        scratch_w: &mut [f32],
        form: Form,
    ) {
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        assert!(
            scratch_w.len() >= width,
            "down_rows_e4m3 scratch_w smaller than width"
        );
        let factor = _mm256_set1_ps(down_scale.to_f32());
        let save_decoded = row_offsets.len() > 4;
        let mut cursor = 0;
        let mut write_slot = |idx: usize, val: f32| {
            if SECOND {
                out[idx].1 = val;
            } else {
                out[idx].0 = val;
            }
        };
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let use_saved = save_decoded && cursor > 0;
            let mut l = [_mm256_setzero_ps(); 4];
            let mut h = [_mm256_setzero_ps(); 4];
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let (wl, wh) = if use_saved {
                        (
                            _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                            _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                        )
                    } else {
                        let (wl, wh) = decode16_scaled(down.as_ptr().add(k), factor);
                        if save_decoded {
                            _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k), wl);
                            _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k + 8), wh);
                        }
                        (wl, wh)
                    };
                    for r in 0..chunk {
                        let xp = x_buf.as_ptr().add(row_offsets[cursor + r] + k);
                        l[r] = _mm256_fmadd_ps(_mm256_loadu_ps(xp), wl, l[r]);
                        h[r] = _mm256_fmadd_ps(_mm256_loadu_ps(xp.add(8)), wh, h[r]);
                    }
                }
                k += LANES;
            }
            for r in 0..chunk {
                let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                let val = unsafe { reduce_pair_e4m3(l[r], h[r], xr, down, down_scale, k, form) };
                write_slot(cursor + r, val);
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn down_rows(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[bf16],
        out: &mut [f32],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe { down_rows_lane8_impl::<false>(x_buf, row_offsets, down, out) };
            return;
        }
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            match chunk {
                1 => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    out[cursor] = unsafe { dot(x0, down, form) };
                }
                2 => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut l1 = _mm256_setzero_ps();
                    let mut h1 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let wl = widen8(down.as_ptr().add(k));
                            let wh = widen8(down.as_ptr().add(k + 8));
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                            l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                            h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                        }
                        k += LANES;
                    }
                    out[cursor] = unsafe { reduce_pair(l0, h0, x0, down, k, form) };
                    out[cursor + 1] = unsafe { reduce_pair(l1, h1, x1, down, k, form) };
                }
                3 => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                    let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut l1 = _mm256_setzero_ps();
                    let mut h1 = _mm256_setzero_ps();
                    let mut l2 = _mm256_setzero_ps();
                    let mut h2 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let wl = widen8(down.as_ptr().add(k));
                            let wh = widen8(down.as_ptr().add(k + 8));
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                            l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                            h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                            l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                            h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                        }
                        k += LANES;
                    }
                    out[cursor] = unsafe { reduce_pair(l0, h0, x0, down, k, form) };
                    out[cursor + 1] = unsafe { reduce_pair(l1, h1, x1, down, k, form) };
                    out[cursor + 2] = unsafe { reduce_pair(l2, h2, x2, down, k, form) };
                }
                _ => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                    let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                    let x3 = &x_buf[row_offsets[cursor + 3]..row_offsets[cursor + 3] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut l1 = _mm256_setzero_ps();
                    let mut h1 = _mm256_setzero_ps();
                    let mut l2 = _mm256_setzero_ps();
                    let mut h2 = _mm256_setzero_ps();
                    let mut l3 = _mm256_setzero_ps();
                    let mut h3 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let wl = widen8(down.as_ptr().add(k));
                            let wh = widen8(down.as_ptr().add(k + 8));
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                            l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                            h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                            l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                            h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                            l3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k)), wl, l3);
                            h3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k + 8)), wh, h3);
                        }
                        k += LANES;
                    }
                    out[cursor] = unsafe { reduce_pair(l0, h0, x0, down, k, form) };
                    out[cursor + 1] = unsafe { reduce_pair(l1, h1, x1, down, k, form) };
                    out[cursor + 2] = unsafe { reduce_pair(l2, h2, x2, down, k, form) };
                    out[cursor + 3] = unsafe { reduce_pair(l3, h3, x3, down, k, form) };
                }
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn down_rows_e4m3(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[u8],
        down_scale: bf16,
        out: &mut [f32],
        scratch_w: &mut [f32],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe {
                down_rows_e4m3_lane8_impl::<false>(x_buf, row_offsets, down, down_scale, out);
            }
            return;
        }
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert!(
            scratch_w.len() >= width,
            "down_rows_e4m3 scratch_w smaller than width"
        );
        let factor = _mm256_set1_ps(down_scale.to_f32());
        let save_decoded = row_offsets.len() > 4;
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let use_saved = save_decoded && cursor > 0;
            match chunk {
                1 => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let (wl, wh) = if use_saved {
                                (
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                                )
                            } else {
                                decode16_scaled(down.as_ptr().add(k), factor)
                            };
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                        }
                        k += LANES;
                    }
                    out[cursor] =
                        unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                }
                2 => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut l1 = _mm256_setzero_ps();
                    let mut h1 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let (wl, wh) = if use_saved {
                                (
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                                )
                            } else {
                                decode16_scaled(down.as_ptr().add(k), factor)
                            };
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                            l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                            h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                        }
                        k += LANES;
                    }
                    out[cursor] =
                        unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                    out[cursor + 1] =
                        unsafe { reduce_pair_e4m3(l1, h1, x1, down, down_scale, k, form) };
                }
                3 => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                    let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut l1 = _mm256_setzero_ps();
                    let mut h1 = _mm256_setzero_ps();
                    let mut l2 = _mm256_setzero_ps();
                    let mut h2 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let (wl, wh) = if use_saved {
                                (
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                                )
                            } else {
                                decode16_scaled(down.as_ptr().add(k), factor)
                            };
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                            l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                            h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                            l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                            h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                        }
                        k += LANES;
                    }
                    out[cursor] =
                        unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                    out[cursor + 1] =
                        unsafe { reduce_pair_e4m3(l1, h1, x1, down, down_scale, k, form) };
                    out[cursor + 2] =
                        unsafe { reduce_pair_e4m3(l2, h2, x2, down, down_scale, k, form) };
                }
                _ => {
                    let x0 = &x_buf[row_offsets[cursor]..row_offsets[cursor] + width];
                    let x1 = &x_buf[row_offsets[cursor + 1]..row_offsets[cursor + 1] + width];
                    let x2 = &x_buf[row_offsets[cursor + 2]..row_offsets[cursor + 2] + width];
                    let x3 = &x_buf[row_offsets[cursor + 3]..row_offsets[cursor + 3] + width];
                    let mut l0 = _mm256_setzero_ps();
                    let mut h0 = _mm256_setzero_ps();
                    let mut l1 = _mm256_setzero_ps();
                    let mut h1 = _mm256_setzero_ps();
                    let mut l2 = _mm256_setzero_ps();
                    let mut h2 = _mm256_setzero_ps();
                    let mut l3 = _mm256_setzero_ps();
                    let mut h3 = _mm256_setzero_ps();
                    let mut k = 0;
                    while k + LANES <= width {
                        unsafe {
                            let (wl, wh) = if use_saved {
                                (
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k)),
                                    _mm256_loadu_ps(scratch_w.as_ptr().add(k + 8)),
                                )
                            } else {
                                let (wl, wh) = decode16_scaled(down.as_ptr().add(k), factor);
                                if save_decoded {
                                    _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k), wl);
                                    _mm256_storeu_ps(scratch_w.as_mut_ptr().add(k + 8), wh);
                                }
                                (wl, wh)
                            };
                            l0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k)), wl, l0);
                            h0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0.as_ptr().add(k + 8)), wh, h0);
                            l1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k)), wl, l1);
                            h1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1.as_ptr().add(k + 8)), wh, h1);
                            l2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k)), wl, l2);
                            h2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2.as_ptr().add(k + 8)), wh, h2);
                            l3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k)), wl, l3);
                            h3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3.as_ptr().add(k + 8)), wh, h3);
                        }
                        k += LANES;
                    }
                    out[cursor] =
                        unsafe { reduce_pair_e4m3(l0, h0, x0, down, down_scale, k, form) };
                    out[cursor + 1] =
                        unsafe { reduce_pair_e4m3(l1, h1, x1, down, down_scale, k, form) };
                    out[cursor + 2] =
                        unsafe { reduce_pair_e4m3(l2, h2, x2, down, down_scale, k, form) };
                    out[cursor + 3] =
                        unsafe { reduce_pair_e4m3(l3, h3, x3, down, down_scale, k, form) };
                }
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    #[inline]
    unsafe fn reduce_512(
        acc: __m512,
        x: &[f32],
        weights: &[bf16],
        mut k: usize,
        form: Form,
    ) -> f32 {
        let mut lanes = [0f32; LANES];
        unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), acc) };
        while k < x.len() {
            let lane = k % LANES;
            lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
            k += 1;
        }
        form.reduce(&mut lanes)
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    #[inline]
    unsafe fn reduce_e4m3_512(
        acc: __m512,
        x: &[f32],
        codes: &[u8],
        scale: bf16,
        mut k: usize,
        form: Form,
    ) -> f32 {
        let mut lanes = [0f32; LANES];
        unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), acc) };
        while k < x.len() {
            let lane = k % LANES;
            let weight = f32::from(crate::fp8::effective_weight(codes[k], scale));
            lanes[lane] = x[k].mul_add(weight, lanes[lane]);
            k += 1;
        }
        form.reduce(&mut lanes)
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn dot_512(x: &[f32], weights: &[bf16], form: Form) -> f32 {
        if form == Form::Lane8 {
            return unsafe { dot_lane8(x, weights) };
        }
        assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
        let mut acc = _mm512_setzero_ps();
        let mut k = 0;
        while k + LANES <= x.len() {
            unsafe {
                let xv = _mm512_loadu_ps(x.as_ptr().add(k));
                acc = _mm512_fmadd_ps(xv, widen16(weights.as_ptr().add(k)), acc);
            }
            k += LANES;
        }
        unsafe { reduce_512(acc, x, weights, k, form) }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    #[inline]
    unsafe fn widen16(values: *const bf16) -> __m512 {
        unsafe {
            let packed = _mm256_loadu_si256(values as *const __m256i);
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(packed), 16))
        }
    }

    /// Decodes 16 E4M3 weights, multiplies by `factor`, and rounds to BF16 (RNE, preserving subnormals).
    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    #[inline]
    unsafe fn decode16_scaled_512(codes: *const u8, factor: __m512) -> __m512 {
        unsafe {
            let bf16_16 = decode16_bf16_bits(codes);
            let w_f32 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16_16), 16));
            let scaled = _mm512_mul_ps(w_f32, factor);
            let bits = _mm512_castps_si512(scaled);
            let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
            let bias = _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb);
            let rounded = _mm512_add_epi32(bits, bias);
            _mm512_castsi512_ps(_mm512_and_si512(rounded, _mm512_set1_epi32(-65536)))
        }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn dot_e4m3_512(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
        if form == Form::Lane8 {
            return unsafe { dot_e4m3_lane8(x, codes, scale) };
        }
        assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
        let factor = _mm512_set1_ps(scale.to_f32());
        let mut acc = _mm512_setzero_ps();
        let mut k = 0;
        while k + LANES <= x.len() {
            unsafe {
                let xv = _mm512_loadu_ps(x.as_ptr().add(k));
                let weights = decode16_scaled_512(codes.as_ptr().add(k), factor);
                acc = _mm512_fmadd_ps(xv, weights, acc);
            }
            k += LANES;
        }
        unsafe { reduce_e4m3_512(acc, x, codes, scale, k, form) }
    }

    /// 512-bit 8-row tiled BF16 matvec for `Form::Lane16`.
    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn down_rows_512(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[bf16],
        out: &mut [f32],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe { down_rows_lane8_impl::<false>(x_buf, row_offsets, down, out) };
            return;
        }
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(8);
            let mut acc = [_mm512_setzero_ps(); 8];
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let w = widen16(down.as_ptr().add(k));
                    for r in 0..chunk {
                        let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                        acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
                    }
                }
                k += LANES;
            }
            for r in 0..chunk {
                let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] = unsafe { reduce_512(acc[r], xr, down, k, form) };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn down_rows_e4m3_512(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[u8],
        down_scale: bf16,
        out: &mut [f32],
        scratch_w: &mut [f32],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe {
                down_rows_e4m3_lane8_impl::<false>(x_buf, row_offsets, down, down_scale, out);
            }
            return;
        }
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        assert!(
            scratch_w.len() >= width,
            "down_rows_e4m3_512 scratch_w smaller than width"
        );
        let factor = _mm512_set1_ps(down_scale.to_f32());
        let save_decoded = row_offsets.len() > 8;
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(8);
            let use_saved = save_decoded && cursor > 0;
            let mut acc = [_mm512_setzero_ps(); 8];
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let w = if use_saved {
                        _mm512_loadu_ps(scratch_w.as_ptr().add(k))
                    } else {
                        let w = decode16_scaled_512(down.as_ptr().add(k), factor);
                        if save_decoded {
                            _mm512_storeu_ps(scratch_w.as_mut_ptr().add(k), w);
                        }
                        w
                    };
                    for r in 0..chunk {
                        let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                        acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
                    }
                }
                k += LANES;
            }
            for r in 0..chunk {
                let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] = unsafe { reduce_e4m3_512(acc[r], xr, down, down_scale, k, form) };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    unsafe fn down_rows_e4m3_512_pair<const SECOND: bool>(
        x_buf: &[f32],
        row_offsets: &[usize],
        down: &[u8],
        down_scale: bf16,
        out: &mut [(f32, f32)],
        scratch_w: &mut [f32],
        form: Form,
    ) {
        let width = down.len();
        assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        assert!(
            scratch_w.len() >= width,
            "down_rows_e4m3_512 scratch_w smaller than width"
        );
        let factor = _mm512_set1_ps(down_scale.to_f32());
        let save_decoded = row_offsets.len() > 8;
        let mut cursor = 0;
        let mut write_slot = |idx: usize, val: f32| {
            if SECOND {
                out[idx].1 = val;
            } else {
                out[idx].0 = val;
            }
        };
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(8);
            let use_saved = save_decoded && cursor > 0;
            let mut acc = [_mm512_setzero_ps(); 8];
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let w = if use_saved {
                        _mm512_loadu_ps(scratch_w.as_ptr().add(k))
                    } else {
                        let w = decode16_scaled_512(down.as_ptr().add(k), factor);
                        if save_decoded {
                            _mm512_storeu_ps(scratch_w.as_mut_ptr().add(k), w);
                        }
                        w
                    };
                    for r in 0..chunk {
                        let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                        acc[r] = _mm512_fmadd_ps(xv, w, acc[r]);
                    }
                }
                k += LANES;
            }
            for r in 0..chunk {
                let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                let val = unsafe { reduce_e4m3_512(acc[r], xr, down, down_scale, k, form) };
                write_slot(cursor + r, val);
            }
            cursor += chunk;
        }
    }

    /// 512-bit 4-row fused gate+up matvec for `Form::Lane16`.
    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn gate_up_512(
        x_buf: &[f32],
        row_offsets: &[usize],
        gate: &[bf16],
        up: &[bf16],
        out: &mut [(f32, f32)],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe { gate_up_lane8_impl::<false>(x_buf, row_offsets, gate, up, out) };
            return;
        }
        let width = gate.len();
        assert_eq!(width, up.len(), "gate/up width mismatch");
        assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        let mut cursor = 0;
        while cursor < row_offsets.len() {
            let chunk = (row_offsets.len() - cursor).min(4);
            let mut g_acc = [_mm512_setzero_ps(); 4];
            let mut u_acc = [_mm512_setzero_ps(); 4];
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let g = widen16(gate.as_ptr().add(k));
                    let u = widen16(up.as_ptr().add(k));
                    for r in 0..chunk {
                        let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[cursor + r] + k));
                        g_acc[r] = _mm512_fmadd_ps(xv, g, g_acc[r]);
                        u_acc[r] = _mm512_fmadd_ps(xv, u, u_acc[r]);
                    }
                }
                k += LANES;
            }
            for r in 0..chunk {
                let xr = &x_buf[row_offsets[cursor + r]..row_offsets[cursor + r] + width];
                out[cursor + r] = unsafe {
                    (
                        reduce_512(g_acc[r], xr, gate, k, form),
                        reduce_512(u_acc[r], xr, up, k, form),
                    )
                };
            }
            cursor += chunk;
        }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn gate_up_e4m3_512(
        x_buf: &[f32],
        row_offsets: &[usize],
        pair: Fp8Pair<'_>,
        (gate_scale, up_scale): (bf16, bf16),
        out: &mut [(f32, f32)],
        form: Form,
    ) {
        if form == Form::Lane8 {
            unsafe {
                gate_up_e4m3_lane8_impl::<false>(
                    x_buf,
                    row_offsets,
                    pair,
                    (gate_scale, up_scale),
                    out,
                );
            }
            return;
        }
        let Fp8Pair {
            gate,
            up,
            scratch_w,
        } = pair;
        let width = gate.len();
        assert_eq!(width, up.len(), "gate/up width mismatch");
        assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
        assert_row_offsets(x_buf.len(), row_offsets, width);
        if row_offsets.len() <= 4 {
            let g_factor = _mm512_set1_ps(gate_scale.to_f32());
            let u_factor = _mm512_set1_ps(up_scale.to_f32());
            let chunk = row_offsets.len();
            let mut g_acc = [_mm512_setzero_ps(); 4];
            let mut u_acc = [_mm512_setzero_ps(); 4];
            let mut k = 0;
            while k + LANES <= width {
                unsafe {
                    let g = decode16_scaled_512(gate.as_ptr().add(k), g_factor);
                    let u = decode16_scaled_512(up.as_ptr().add(k), u_factor);
                    for r in 0..chunk {
                        let xv = _mm512_loadu_ps(x_buf.as_ptr().add(row_offsets[r] + k));
                        g_acc[r] = _mm512_fmadd_ps(xv, g, g_acc[r]);
                        u_acc[r] = _mm512_fmadd_ps(xv, u, u_acc[r]);
                    }
                }
                k += LANES;
            }
            for r in 0..chunk {
                let xr = &x_buf[row_offsets[r]..row_offsets[r] + width];
                out[r] = unsafe {
                    (
                        reduce_e4m3_512(g_acc[r], xr, gate, gate_scale, k, form),
                        reduce_e4m3_512(u_acc[r], xr, up, up_scale, k, form),
                    )
                };
            }
            return;
        }
        unsafe {
            down_rows_e4m3_512_pair::<false>(
                x_buf,
                row_offsets,
                gate,
                gate_scale,
                out,
                scratch_w,
                form,
            );
            down_rows_e4m3_512_pair::<true>(x_buf, row_offsets, up, up_scale, out, scratch_w, form);
        }
    }

    #[target_feature(enable = "avx512f,avx512bf16,avx2,fma")]
    pub(super) unsafe fn round_512(values: &[f32], out: &mut [bf16], _form: Form) {
        assert_eq!(values.len(), out.len(), "round operand width mismatch");
        let c_7fff = _mm512_set1_epi32(0x7fff);
        let c_1 = _mm512_set1_epi32(1);
        let mut k = 0;
        while k + 16 <= values.len() {
            let v = unsafe { _mm512_loadu_ps(values.as_ptr().add(k)) };
            if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(v, v) == 0 {
                let bits = _mm512_castps_si512(v);
                let lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), c_1);
                let rounded =
                    _mm512_srli_epi32(_mm512_add_epi32(bits, _mm512_add_epi32(c_7fff, lsb)), 16);
                let packed = _mm512_cvtepi32_epi16(rounded);
                unsafe { _mm256_storeu_si256(out.as_mut_ptr().add(k).cast(), packed) };
            } else {
                for (target, &value) in out[k..k + 16].iter_mut().zip(&values[k..k + 16]) {
                    *target = bf16::from_f32(value);
                }
            }
            k += 16;
        }
        for (value, target) in values[k..].iter().zip(out[k..].iter_mut()) {
            *target = bf16::from_f32(*value);
        }
    }

    pub(super) const AVX2: Arm = Arm {
        dot,
        dot_e4m3,
        gate_up,
        gate_up_e4m3,
        down_rows,
        down_rows_e4m3,
        gate_up_lane8_pre,
        gate_up_e4m3_lane8_pre,
        down_rows_lane8_pre,
        down_rows_e4m3_lane8_pre,
        round: round_avx2,
    };

    pub(super) const AVX512: Arm = Arm {
        dot: dot_512,
        dot_e4m3: dot_e4m3_512,
        gate_up: gate_up_512,
        gate_up_e4m3: gate_up_e4m3_512,
        down_rows: down_rows_512,
        down_rows_e4m3: down_rows_e4m3_512,
        gate_up_lane8_pre,
        gate_up_e4m3_lane8_pre,
        down_rows_lane8_pre,
        down_rows_e4m3_lane8_pre,
        round: round_512,
    };
}

#[cfg(target_arch = "x86_64")]
use x86::{AVX2 as AVX2_ARM, AVX512 as AVX512_ARM};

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

impl ExpertPool {
    pub fn new(
        workers: usize,
        shape: Shape,
        max_rows: usize,
        max_assignments: usize,
        fp8_slot: Option<Fp8Slot>,
    ) -> Result<Self> {
        Self::new_with_swiglu_rounding(
            workers,
            shape,
            max_rows,
            max_assignments,
            fp8_slot,
            crate::model_spec::SwigluRounding::Twice,
        )
    }

    pub fn new_with_swiglu_rounding(
        workers: usize,
        shape: Shape,
        max_rows: usize,
        max_assignments: usize,
        fp8_slot: Option<Fp8Slot>,
        swiglu_rounding: crate::model_spec::SwigluRounding,
    ) -> Result<Self> {
        Self::new_with_boundaries(
            workers,
            shape,
            max_rows,
            max_assignments,
            fp8_slot,
            ExpertBoundaries {
                swiglu_rounding,
                swiglu_limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            crate::experts::plan::ParticipantTable::uniform(
                u32::try_from(max_rows)?,
                u32::try_from(max_assignments)?,
                u32::try_from(workers)?,
            )?,
        )
    }

    pub fn new_with_boundaries(
        workers: usize,
        shape: Shape,
        max_rows: usize,
        max_assignments: usize,
        fp8_slot: Option<Fp8Slot>,
        boundaries: ExpertBoundaries,
        participants: crate::experts::plan::ParticipantTable,
    ) -> Result<Self> {
        validate_swiglu(boundaries.swiglu_rounding, boundaries.swiglu_limit)?;
        validate_routed_weight(boundaries.routed_weight)?;
        ensure!(
            workers > 0 && workers <= 256,
            "invalid expert worker count {workers}"
        );
        ensure!(
            max_rows > 0 && max_rows <= usize::from(u16::MAX),
            "invalid expert row capacity {max_rows}"
        );
        ensure!(
            max_assignments > 0 && max_assignments <= usize::from(u16::MAX),
            "invalid expert assignment capacity {max_assignments}"
        );
        ensure!(
            participants.participant(max_rows, max_assignments).is_ok(),
            "participant table does not cover rows={max_rows} assignments={max_assignments}"
        );
        ensure!(
            participants.worker_count() as usize <= workers,
            "participant table exceeds pool worker capacity {workers}"
        );
        let isa = Isa::detect();
        if let Some(slot) = &fp8_slot {
            let geometry = ExpertGeometry {
                first_layer: 0,
                layers: 1,
                experts: 1,
                hidden: u32::try_from(shape.hidden)?,
                intermediate: u32::try_from(shape.intermediate)?,
                top_k: 1,
            };
            ensure!(
                ExpertLayout::new(crate::model_spec::ExpertFormat::Fp8W8a16, &geometry)?
                    == ExpertLayout::Fp8W8a16(slot.clone()),
                "FP8 pool slot differs from the expert shape"
            );
        }
        let shared = Arc::new(PoolShared {
            job: RwLock::new(JobSlot::new(&shape, max_rows, max_assignments)),
            park: Mutex::new(()),
            wake: Condvar::new(),
            caller_parked: AtomicBool::new(false),
            error: Mutex::new(None),
            boundaries,
            generation: AtomicU64::new(0),
            pending: AtomicBool::new(false),
            prewake: AtomicBool::new(false),
            participants: AtomicUsize::new(workers),
            shutdown: AtomicBool::new(false),
            phase1: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            activated: SharedBuf::new(max_assignments * shape.intermediate, 0.0),
            out: SharedBuf::new(max_assignments * shape.hidden, bf16::ZERO),
            worker_wakes: (0..workers)
                .map(|_| {
                    Arc::new(WorkerWake {
                        park: Mutex::new(()),
                        wake: Condvar::new(),
                        parked: AtomicBool::new(false),
                    })
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        });
        let mut handles = Vec::with_capacity(workers);
        for index in 0..workers {
            let context = WorkerContext {
                shared: shared.clone(),
                wake: shared.worker_wakes[index].clone(),
                shape,
                isa,
                max_assignments,
                fp8_slot: fp8_slot.clone(),
            };
            let spawned = thread::Builder::new()
                .name(format!("expert-ffn-{index}"))
                .spawn(move || worker(index, context));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    {
                        let _guard = shared.park.lock();
                        shared.shutdown.store(true, Ordering::Release);
                        shared.wake.notify_all();
                        for worker in &shared.worker_wakes {
                            let _guard = worker.park.lock();
                            worker.wake.notify_all();
                        }
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(error).context("spawn expert worker");
                }
            }
        }
        Ok(Self {
            shape,
            workers,
            max_rows,
            max_assignments,
            isa,
            fp8_slot,
            participants,
            shared,
            handles,
        })
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn prewake(&self) -> Result<()> {
        ensure!(
            !self.shared.shutdown.load(Ordering::Acquire),
            "expert pool worker synchronization failed"
        );
        ensure!(
            !self.shared.pending.load(Ordering::Acquire),
            "expert pool job is already pending"
        );
        self.shared.prewake.store(true, Ordering::Release);
        fence(Ordering::SeqCst);
        for worker in &self.shared.worker_wakes {
            if worker.parked.load(Ordering::SeqCst) {
                let _guard = worker.park.lock();
                worker.wake.notify_all();
            }
        }
        Ok(())
    }

    pub fn stop_prewake(&self) -> Result<()> {
        self.shared.prewake.store(false, Ordering::Release);
        Ok(())
    }

    /// Publishes a job; the guard holds the output and the lease until finish or drop.
    pub fn submit<'a>(&'a self, job: Job<'a>) -> Result<PendingJob<'a>> {
        ensure!(
            !self.shared.shutdown.load(Ordering::Acquire),
            "expert pool worker synchronization failed"
        );
        ensure!(
            !self.shared.pending.swap(true, Ordering::AcqRel),
            "expert pool job is already pending"
        );
        if let Err(error) = self.publish(&job) {
            self.shared.pending.store(false, Ordering::Release);
            return Err(error);
        }
        Ok(PendingJob {
            pool: self,
            out: Some(job.out),
            armed: true,
        })
    }

    fn publish(&self, job: &Job<'_>) -> Result<()> {
        let Job {
            arena,
            hidden,
            rows,
            experts,
            assignments,
            out,
            form,
        } = job;
        let rows = *rows;
        let out_len = out.len();
        let participants;
        {
            let mut slot = self
                .shared
                .job
                .write()
                .map_err(|_| anyhow::anyhow!("expert pool job lock poisoned"))?;
            let slot = &mut *slot;
            self.validate(
                (arena.elements(), hidden.len(), rows, out_len),
                experts,
                assignments,
                &mut slot.choice_epoch,
                &mut slot.epoch,
            )?;
            fill_assignment_blocks(arena, experts, assignments, &mut slot.blocks)?;
            slot.groups.clear();
            slot.group_cursor.clear();
            for item in *assignments {
                let expert_idx = item.expert as usize;
                let group_idx = slot.expert_group[expert_idx];
                if group_idx == u16::MAX {
                    slot.expert_group[expert_idx] = slot.groups.len() as u16;
                    slot.groups.push(ExpertGroup {
                        expert: item.expert,
                        start: 0,
                        len: 1,
                    });
                } else {
                    slot.groups[group_idx as usize].len += 1;
                }
            }
            let mut offset = 0u16;
            for group in &mut slot.groups {
                group.start = offset;
                slot.group_cursor.push(offset);
                offset += group.len;
            }
            slot.grouped_items.resize(
                assignments.len(),
                GroupedItem {
                    item: 0,
                    row: 0,
                    choice: 0,
                    weight: 0.0,
                },
            );
            for (item_idx, item) in assignments.iter().enumerate() {
                let group_idx = slot.expert_group[item.expert as usize] as usize;
                let dst = slot.group_cursor[group_idx] as usize;
                slot.group_cursor[group_idx] += 1;
                slot.grouped_items[dst] = GroupedItem {
                    item: item_idx as u16,
                    row: item.row as u16,
                    choice: item.choice,
                    weight: item.weight,
                };
            }
            for group in &slot.groups {
                slot.expert_group[group.expert as usize] = u16::MAX;
            }
            // Validate participants before leasing host blocks so an error never leaks a BlockLease.
            participants = self.participants.participant(rows, slot.groups.len())? as usize;
            ensure!(
                participants > 0 && participants <= self.workers,
                "expert participant count {participants} outside 1..={}",
                self.workers
            );
            let lease = Arc::new(arena.lease(&slot.blocks)?);
            slot.rows = rows;
            slot.form = *form;
            slot.arena = Some(lease);
            slot.experts.clear();
            slot.experts.extend_from_slice(experts);
            let dst_hidden = &mut slot.hidden_f[..hidden.len()];
            #[cfg(target_arch = "x86_64")]
            if self.isa != Isa::Scalar {
                // SAFETY: Isa::Avx2 and Isa::Avx512Bf16 both guarantee avx2+fma.
                unsafe { x86::widen_bf16_slice(hidden, dst_hidden) };
            } else {
                for (dst, &src) in dst_hidden.iter_mut().zip(*hidden) {
                    *dst = f32::from(src);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for (dst, &src) in dst_hidden.iter_mut().zip(*hidden) {
                *dst = f32::from(src);
            }
            #[cfg(target_arch = "x86_64")]
            if *form == Form::Lane8 && self.isa != Isa::Scalar {
                let need = rows * self.shape.hidden;
                if slot.hidden_lane8.len() < need {
                    slot.hidden_lane8.resize(need, 0.0);
                }
                let h = self.shape.hidden;
                for row in 0..rows {
                    // SAFETY: Isa::Avx2 and Isa::Avx512Bf16 both guarantee avx2+fma.
                    unsafe {
                        x86::pretranspose_lane8_row(
                            &slot.hidden_f[row * h..(row + 1) * h],
                            &mut slot.hidden_lane8[row * h..(row + 1) * h],
                        );
                    }
                }
            }
        }
        {
            let mut error = self
                .shared
                .error
                .lock()
                .map_err(|_| anyhow::anyhow!("expert pool error mutex poisoned"))?;
            *error = None;
        }
        self.shared
            .participants
            .store(participants, Ordering::Release);
        self.shared.prewake.store(false, Ordering::Release);
        self.shared.phase1.store(0, Ordering::Release);
        self.shared.finished.store(0, Ordering::Release);
        self.shared.failed.store(false, Ordering::Release);
        let generation = self.shared.generation.load(Ordering::Relaxed);
        self.shared.generation.store(
            (generation.wrapping_add(512) & !511) | participants as u64,
            Ordering::Release,
        );
        fence(Ordering::SeqCst);
        for worker in &self.shared.worker_wakes[..participants] {
            if worker.parked.load(Ordering::SeqCst) {
                let _guard = worker.park.lock();
                worker.wake.notify_all();
            }
        }
        Ok(())
    }

    /// Waits for the pending job and copies its output; on error the output is left unmodified.
    pub fn finish(&self, mut pending: PendingJob<'_>) -> Result<()> {
        ensure!(
            std::ptr::eq(self, pending.pool),
            "pending job belongs to a different expert pool"
        );
        pending.armed = false;
        let out = pending.out.take().context("pending job has no output")?;
        self.complete(out)
    }

    pub fn run(&self, job: Job<'_>) -> Result<()> {
        let pending = self.submit(job)?;
        self.finish(pending)
    }

    fn complete(&self, out: &mut [bf16]) -> Result<()> {
        let mut spins = 0u32;
        let participants = self.shared.participants.load(Ordering::Acquire);
        loop {
            ensure!(
                !self.shared.shutdown.load(Ordering::Acquire),
                "expert pool worker synchronization failed"
            );
            if self.shared.finished.load(Ordering::Acquire) >= participants {
                break;
            }
            if spins < SPIN_ROUNDS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut guard = self
                .shared
                .park
                .lock()
                .map_err(|_| anyhow::anyhow!("expert pool park mutex poisoned"))?;
            self.shared.caller_parked.store(true, Ordering::Release);
            fence(Ordering::SeqCst);
            while self.shared.finished.load(Ordering::Acquire) < participants
                && !self.shared.shutdown.load(Ordering::Acquire)
            {
                guard =
                    self.shared.wake.wait(guard).map_err(|_| {
                        anyhow::anyhow!("expert pool completion wait mutex poisoned")
                    })?;
            }
            self.shared.caller_parked.store(false, Ordering::Release);
        }
        ensure!(
            !self.shared.shutdown.load(Ordering::Acquire),
            "expert pool worker synchronization failed"
        );
        if let Some(error) = self
            .shared
            .error
            .lock()
            .map_err(|_| anyhow::anyhow!("expert pool error mutex poisoned"))?
            .take()
        {
            self.release()?;
            bail!("{error}");
        }
        // Copy only the choice slices assigned by this job so unassigned slots in `out` are untouched.
        {
            let slot = self
                .shared
                .job
                .read()
                .map_err(|_| anyhow::anyhow!("expert pool job lock poisoned at complete"))?;
            // SAFETY: finished.load(Acquire) >= participants establishes happens-before after all worker writes.
            let out_src = unsafe { self.shared.out.as_slice() };
            let hidden = self.shape.hidden;
            for item in &slot.grouped_items {
                let start = item.choice as usize * hidden;
                out[start..start + hidden].copy_from_slice(&out_src[start..start + hidden]);
            }
        }
        self.release()?;
        Ok(())
    }

    fn release(&self) -> Result<()> {
        {
            let mut slot = self
                .shared
                .job
                .write()
                .map_err(|_| anyhow::anyhow!("expert pool job lock poisoned at release"))?;
            slot.arena = None;
        }
        self.shared.pending.store(false, Ordering::Release);
        Ok(())
    }

    fn validate(
        &self,
        (arena_len, hidden_len, rows, out_len): (usize, usize, usize, usize),
        experts: &[ExpertWeights],
        assignments: &[Assignment],
        choice_epoch: &mut [u32],
        epoch: &mut u32,
    ) -> Result<()> {
        let hidden = self.shape.hidden;
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "rows {rows} exceed the pool's {}",
            self.max_rows
        );
        ensure!(
            hidden_len == rows * hidden,
            "hidden extent differs from rows * hidden"
        );
        ensure!(
            assignments.len() <= self.max_assignments,
            "assignments exceed the pool's {}",
            self.max_assignments
        );
        ensure!(
            experts.len() <= self.max_assignments,
            "experts exceed the pool's {}",
            self.max_assignments
        );
        ensure!(
            out_len.is_multiple_of(hidden) && out_len >= hidden,
            "out extent is not a whole number of rows"
        );
        let out_rows = out_len / hidden;
        ensure!(
            out_rows <= self.max_assignments,
            "out extent exceeds the pool's {} slots",
            self.max_assignments
        );
        for (index, weights) in experts.iter().enumerate() {
            weights
                .validate(&self.shape, arena_len, self.fp8_slot.as_ref())
                .with_context(|| format!("expert {index} weights"))?;
        }
        *epoch = epoch.wrapping_add(1);
        if *epoch == 0 {
            choice_epoch.fill(0);
            *epoch = 1;
        }
        let stamp = *epoch;
        for (index, assignment) in assignments.iter().enumerate() {
            ensure!(
                (assignment.row as usize) < rows,
                "assignment {index} row {} outside {rows}",
                assignment.row
            );
            ensure!(
                (assignment.expert as usize) < experts.len(),
                "assignment {index} expert {} outside {}",
                assignment.expert,
                experts.len()
            );
            ensure!(
                (assignment.choice as usize) < out_rows,
                "assignment {index} choice {} outside {out_rows}",
                assignment.choice
            );
            let slot_mark = &mut choice_epoch[assignment.choice as usize];
            ensure!(
                *slot_mark != stamp,
                "duplicate choice slot {}",
                assignment.choice
            );
            *slot_mark = stamp;
        }
        Ok(())
    }
}

impl Drop for ExpertPool {
    fn drop(&mut self) {
        {
            let guard = self.shared.park.lock();
            if guard.is_err() {
                eprintln!("expert pool park mutex poisoned during drop");
            }
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.wake.notify_all();
            for worker in &self.shared.worker_wakes {
                let _guard = worker.park.lock();
                worker.wake.notify_all();
            }
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker(index: usize, context: WorkerContext) {
    let WorkerContext {
        shared,
        wake: worker_wake,
        shape,
        isa,
        max_assignments,
        fp8_slot,
    } = context;
    let mut local = Local::new(&shape, max_assignments);
    let phases = if fp8_slot.is_some() {
        phases::<true>
    } else {
        phases::<false>
    };
    let result = (|| -> Result<()> {
        let mut seen = 0u64;
        loop {
            let mut spins = 0u32;
            loop {
                if shared.shutdown.load(Ordering::Acquire) {
                    return Ok(());
                }
                let current = shared.generation.load(Ordering::Acquire);
                if current != seen {
                    seen = current;
                    if index >= (current & 511) as usize {
                        continue;
                    }
                    break;
                }
                if spins < SPIN_ROUNDS {
                    spins += 1;
                    std::hint::spin_loop();
                    continue;
                }
                if shared.prewake.load(Ordering::Acquire) {
                    spins = 0;
                    std::hint::spin_loop();
                    continue;
                }
                let mut guard = worker_wake
                    .park
                    .lock()
                    .map_err(|_| anyhow::anyhow!("expert worker park mutex poisoned"))?;
                worker_wake.parked.store(true, Ordering::Release);
                fence(Ordering::SeqCst);
                while shared.generation.load(Ordering::Acquire) == seen
                    && !shared.shutdown.load(Ordering::Acquire)
                    && !shared.prewake.load(Ordering::Acquire)
                {
                    guard = worker_wake
                        .wake
                        .wait(guard)
                        .map_err(|_| anyhow::anyhow!("expert worker wake mutex poisoned"))?;
                }
                worker_wake.parked.store(false, Ordering::Release);
                drop(guard);
            }
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                phases(
                    index,
                    &shared,
                    &shape,
                    isa,
                    &mut local,
                    fp8_slot.as_ref(),
                    shared.boundaries,
                )
            }));
            let message = match outcome {
                Ok(Ok(())) => None,
                Ok(Err(error)) => Some(error.to_string()),
                Err(_) => Some("expert worker panicked".to_string()),
            };
            if let Some(message) = message {
                let mut error = shared
                    .error
                    .lock()
                    .map_err(|_| anyhow::anyhow!("expert worker error mutex poisoned"))?;
                if error.is_none() {
                    *error = Some(message);
                }
                shared.failed.store(true, Ordering::Release);
            }
            let done = shared.finished.fetch_add(1, Ordering::AcqRel) + 1;
            if done == (seen & 511) as usize {
                fence(Ordering::SeqCst);
                if shared.caller_parked.load(Ordering::SeqCst) {
                    let _guard = shared
                        .park
                        .lock()
                        .map_err(|_| anyhow::anyhow!("expert worker completion mutex poisoned"))?;
                    shared.wake.notify_all();
                }
            }
        }
    })();
    if let Err(failure) = result {
        shared.failed.store(true, Ordering::Release);
        match shared.error.lock() {
            Ok(mut error) => {
                if error.is_none() {
                    *error = Some(format!("{failure:#}"));
                }
            }
            Err(_) => eprintln!("expert worker error mutex poisoned: {failure:#}"),
        }
        let _guard = shared.park.lock();
        shared.shutdown.store(true, Ordering::Release);
        shared.wake.notify_all();
        for worker in &shared.worker_wakes {
            let _guard = worker.park.lock();
            worker.wake.notify_all();
        }
    }
}

pub(crate) fn native_bytes(values: &[bf16]) -> &[u8] {
    // BF16 storage contains initialized bytes and the caller holds the block read lease.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn phases<const FP8: bool>(
    index: usize,
    shared: &PoolShared,
    shape: &Shape,
    isa: Isa,
    local: &mut Local,
    fp8_slot: Option<&Fp8Slot>,
    boundaries: ExpertBoundaries,
) -> Result<()> {
    use crate::model_spec::RoutedWeightBoundary;
    let arm = arm_for(isa)?;
    let (hidden, intermediate) = (shape.hidden, shape.intermediate);
    let workers = shared.participants.load(Ordering::Acquire);
    // Workers read JobSlot concurrently under RwLockReadGuard (publish/release only run while pending==false/finished).
    let slot = shared
        .job
        .read()
        .map_err(|_| anyhow::anyhow!("expert worker job lock poisoned"))?;
    let lease = slot.arena.as_ref().context("job lease missing")?;
    let groups_len = slot.groups.len();
    let form = slot.form;
    #[cfg(target_arch = "x86_64")]
    let use_pre = form == Form::Lane8 && isa != Isa::Scalar;
    #[cfg(not(target_arch = "x86_64"))]
    let use_pre = false;
    let hidden_src: &[f32] = if use_pre {
        &slot.hidden_lane8
    } else {
        &slot.hidden_f
    };
    let range1 = block_aligned(index, workers, groups_len * intermediate, 16);
    let block_elements = lease.block_elements();
    let mut cursor1 = range1.start;
    while cursor1 < range1.end {
        let u = cursor1 / intermediate;
        let j_start = cursor1 % intermediate;
        let j_end = intermediate.min(j_start + (range1.end - cursor1));
        cursor1 += j_end - j_start;
        let group = slot.groups[u];
        let r_len = group.len as usize;
        let group_items = &slot.grouped_items[group.start as usize..][..r_len];
        local.row_offsets.clear();
        for item in group_items {
            local.row_offsets.push(item.row as usize * hidden);
        }
        let expert = &slot.experts[group.expert as usize];
        let block_id = expert.gate_up.start / block_elements;
        let data = lease.read(u32::try_from(block_id)?)?;
        let gate_up = &data[expert.gate_up.start % block_elements..]
            [..expert.gate_up.end - expert.gate_up.start];
        if FP8 {
            let fp8 = fp8_slot.context("FP8 worker slot missing")?;
            let bytes = native_bytes(gate_up);
            let gate_base = &bytes[fp8.gate.start as usize..];
            let up_base = &bytes[fp8.up.start as usize..];
            let gate_scales = &bytes[fp8.gate_scale.start as usize..];
            let up_scales = &bytes[fp8.up_scale.start as usize..];
            let kernel = if use_pre {
                arm.gate_up_e4m3_lane8_pre
            } else {
                arm.gate_up_e4m3
            };
            for j in j_start..j_end {
                let gate = &gate_base[j * hidden..][..hidden];
                let up = &up_base[j * hidden..][..hidden];
                let gate_scale = row_scale(gate_scales, j);
                let up_scale = row_scale(up_scales, j);
                unsafe {
                    kernel(
                        hidden_src,
                        &local.row_offsets,
                        Fp8Pair {
                            gate,
                            up,
                            scratch_w: &mut local.scratch_w[..hidden],
                        },
                        (gate_scale, up_scale),
                        &mut local.pair_out[..r_len],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let (gate, up) = local.pair_out[r];
                    let gate = bf16::from_f32(gate);
                    let up = bf16::from_f32(up);
                    let act = bf16::from_f32(silu_mul_value(
                        gate,
                        up,
                        boundaries.swiglu_rounding,
                        boundaries.swiglu_limit,
                        form,
                    ));
                    // SAFETY: (u, j) is uniquely owned by this worker and each item belongs to one group u.
                    unsafe {
                        shared
                            .activated
                            .write_disjoint(item.item as usize * intermediate + j, f32::from(act));
                    }
                }
            }
        } else {
            let stride = expert.gate_up_stride;
            let kernel = if use_pre {
                arm.gate_up_lane8_pre
            } else {
                arm.gate_up
            };
            for j in j_start..j_end {
                let gate = &gate_up[j * stride..][..hidden];
                let up = &gate_up[(intermediate + j) * stride..][..hidden];
                unsafe {
                    kernel(
                        hidden_src,
                        &local.row_offsets,
                        gate,
                        up,
                        &mut local.pair_out[..r_len],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let (gate, up) = local.pair_out[r];
                    let gate = bf16::from_f32(gate);
                    let up = bf16::from_f32(up);
                    let act = bf16::from_f32(silu_mul_value(
                        gate,
                        up,
                        boundaries.swiglu_rounding,
                        boundaries.swiglu_limit,
                        form,
                    ));
                    // SAFETY: (u, j) is uniquely owned by this worker and each item belongs to one group u.
                    unsafe {
                        shared
                            .activated
                            .write_disjoint(item.item as usize * intermediate + j, f32::from(act));
                    }
                }
            }
        }
    }
    if shared.failed.load(Ordering::Acquire) {
        return Ok(());
    }
    shared.phase1.fetch_add(1, Ordering::Release);
    let mut spins = 0u32;
    while shared.phase1.load(Ordering::Acquire) < workers && !shared.failed.load(Ordering::Acquire)
    {
        if spins < 4096 {
            std::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
    if shared.failed.load(Ordering::Acquire) {
        return Ok(());
    }
    // SAFETY: phase1 Release/Acquire barrier guarantees all Phase-1 writes to `activated` are complete.
    let activated_all = unsafe { shared.activated.as_slice() };
    let range2 = block_aligned(index, workers, groups_len * hidden, 32);
    let mut cursor2 = range2.start;
    while cursor2 < range2.end {
        let u = cursor2 / hidden;
        let k_start = cursor2 % hidden;
        let k_end = hidden.min(k_start + (range2.end - cursor2));
        cursor2 += k_end - k_start;
        let group = slot.groups[u];
        let r_len = group.len as usize;
        let group_items = &slot.grouped_items[group.start as usize..][..r_len];
        local.row_offsets.clear();
        let act_src: &[f32] = if use_pre {
            let need = r_len * intermediate;
            if local.act_lane8.len() < need {
                local.act_lane8.resize(need, 0.0);
            }
            for (r, item) in group_items.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                {
                    let act_base = item.item as usize * intermediate;
                    unsafe {
                        x86::pretranspose_lane8_row(
                            &activated_all[act_base..act_base + intermediate],
                            &mut local.act_lane8[r * intermediate..(r + 1) * intermediate],
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = item;
                local.row_offsets.push(r * intermediate);
            }
            &local.act_lane8
        } else {
            for item in group_items {
                local.row_offsets.push(item.item as usize * intermediate);
            }
            activated_all
        };
        let expert = &slot.experts[group.expert as usize];
        let block_id = expert.down.start / block_elements;
        let data = lease.read(u32::try_from(block_id)?)?;
        let down =
            &data[expert.down.start % block_elements..][..expert.down.end - expert.down.start];
        if FP8 {
            let fp8 = fp8_slot.context("FP8 worker slot missing")?;
            let bytes = native_bytes(down);
            let down_base = &bytes[fp8.down.start as usize..];
            let down_scales = &bytes[fp8.down_scale.start as usize..];
            let kernel = if use_pre {
                arm.down_rows_e4m3_lane8_pre
            } else {
                arm.down_rows_e4m3
            };
            for k in k_start..k_end {
                let row = &down_base[k * intermediate..][..intermediate];
                let scale = row_scale(down_scales, k);
                unsafe {
                    kernel(
                        act_src,
                        &local.row_offsets,
                        row,
                        scale,
                        &mut local.down_out[..r_len],
                        &mut local.scratch_w[..intermediate],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let value = local.down_out[r];
                    let weight = item.weight;
                    let scaled = match boundaries.routed_weight {
                        RoutedWeightBoundary::AfterDownBf16 => {
                            f32::from(bf16::from_f32(value)) * weight
                        }
                        RoutedWeightBoundary::BeforeContributionBf16 => value * weight,
                        RoutedWeightBoundary::BeforeDownQuantization => {
                            unreachable!("before-down quantization execution is not bound")
                        }
                    };
                    let weighted = bf16::from_f32(scaled);
                    // SAFETY: (u, k) is uniquely owned by this worker and all assignment choices are unique.
                    unsafe {
                        shared
                            .out
                            .write_disjoint(item.choice as usize * hidden + k, weighted);
                    }
                }
            }
        } else {
            let stride = expert.down_stride;
            let kernel = if use_pre {
                arm.down_rows_lane8_pre
            } else {
                arm.down_rows
            };
            for k in k_start..k_end {
                let row = &down[k * stride..][..intermediate];
                unsafe {
                    kernel(
                        act_src,
                        &local.row_offsets,
                        row,
                        &mut local.down_out[..r_len],
                        form,
                    );
                }
                for (r, item) in group_items.iter().enumerate() {
                    let value = local.down_out[r];
                    let weight = item.weight;
                    let scaled = match boundaries.routed_weight {
                        RoutedWeightBoundary::AfterDownBf16 => {
                            f32::from(bf16::from_f32(value)) * weight
                        }
                        RoutedWeightBoundary::BeforeContributionBf16 => value * weight,
                        RoutedWeightBoundary::BeforeDownQuantization => {
                            unreachable!("before-down quantization execution is not bound")
                        }
                    };
                    let weighted = bf16::from_f32(scaled);
                    // SAFETY: (u, k) is uniquely owned by this worker and all assignment choices are unique.
                    unsafe {
                        shared
                            .out
                            .write_disjoint(item.choice as usize * hidden + k, weighted);
                    }
                }
            }
        }
    }
    Ok(())
}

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
