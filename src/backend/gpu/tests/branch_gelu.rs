//! Self-contained oracle gates for decode rms_branch_add_vec and linear_gelu_mul.
use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::KernelResources;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::grid;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

const MAX_ULP: u32 = 1;
const BIT_EQUAL_MIN: f64 = 0.999;
const MUTANT_ULP: u32 = 4;
const MUTANT_FRACTION: f64 = 0.01;

fn bf16_ulp(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        2f32.powi(v.abs().log2().floor() as i32 - 7)
    }
}

fn ordered(x: bf16) -> i32 {
    let bits = i32::from(x.to_bits());
    if bits & 0x8000 != 0 {
        -(bits & 0x7fff)
    } else {
        bits
    }
}

struct Stats {
    elements: usize,
    max_ulp: u32,
    bit_equal: usize,
    beyond_mutant: usize,
    exempt: usize,
}

impl Stats {
    fn new(candidate: &[bf16], reference: &[bf16]) -> Result<Self> {
        Self::with_floor(candidate, reference, None)
    }

    fn with_floor(candidate: &[bf16], reference: &[bf16], floor: Option<&[f32]>) -> Result<Self> {
        ensure!(
            candidate.len() == reference.len() && !candidate.is_empty(),
            "RUNNER_FAIL candidate and reference extents differ"
        );
        ensure!(
            candidate
                .iter()
                .chain(reference)
                .all(|x| x.to_f32().is_finite()),
            "RUNNER_FAIL non-finite value"
        );
        let mut stats = Self {
            elements: candidate.len(),
            max_ulp: 0,
            bit_equal: 0,
            beyond_mutant: 0,
            exempt: 0,
        };
        for (i, (c, r)) in candidate.iter().zip(reference).enumerate() {
            let ulp = ordered(*c).abs_diff(ordered(*r));
            let within = floor.is_some_and(|f| (c.to_f32() - r.to_f32()).abs() <= f[i]);
            stats.exempt += usize::from(within && ulp > 0);
            if !within {
                stats.max_ulp = stats.max_ulp.max(ulp);
                stats.beyond_mutant += usize::from(ulp > MUTANT_ULP);
            }
            stats.bit_equal += usize::from(ulp == 0 || within);
        }
        Ok(stats)
    }

    fn passes(&self) -> bool {
        self.max_ulp <= MAX_ULP && self.bit_equal as f64 / self.elements as f64 >= BIT_EQUAL_MIN
    }

    fn is_detected_mutant(&self) -> bool {
        self.beyond_mutant as f64 / self.elements as f64 >= MUTANT_FRACTION
    }

    fn line(&self, name: &str) -> String {
        format!(
            "{name} elements={} max_ulp={} bit_equal={:.6} exempt={} beyond_{}ulp={:.6}",
            self.elements,
            self.max_ulp,
            self.bit_equal as f64 / self.elements as f64,
            self.exempt,
            MUTANT_ULP,
            self.beyond_mutant as f64 / self.elements as f64
        )
    }
}

fn pattern(period: usize, offset: usize, count: usize, scale: f32, bias: f32) -> Vec<bf16> {
    (0..count)
        .map(|i| bf16::from_f32(((i * 37 + offset) % period) as f32 * scale + bias))
        .collect()
}

fn weights(period: usize, offset: usize, count: usize) -> Vec<bf16> {
    (0..count)
        .map(|i| bf16::from_f32(0.25 + ((i * 17 + offset) % period) as f32 / 64.0))
        .collect()
}

struct RmsBranchArgs<'a> {
    s: &'a Arc<CudaStream>,
    f: &'a CudaFunction,
    x: u64,
    b: u64,
    wb: u64,
    scalar: u64,
    wn: u64,
    n: u64,
    width: usize,
    eps: f32,
}

fn launch_rms_branch_add(args: RmsBranchArgs<'_>) -> Result<()> {
    let RmsBranchArgs {
        s,
        f,
        x,
        b,
        wb,
        scalar,
        wn,
        n,
        width,
        eps,
    } = args;
    unsafe {
        s.launch_builder(f)
            .arg(&x)
            .arg(&b)
            .arg(&wb)
            .arg(&scalar)
            .arg(&wn)
            .arg(&n)
            .arg(&(width as u32))
            .arg(&eps)
            .launch(grid(1, 256))?;
    }
    Ok(())
}

fn reference_rms_branch(
    x: &[bf16],
    b: &[bf16],
    wb: &[bf16],
    scalar: Option<bf16>,
    wn: Option<&[bf16]>,
    eps: f32,
) -> (Vec<bf16>, Vec<bf16>) {
    let width = b.len();
    let sum_b: f32 = b.iter().map(|v| v.to_f32() * v.to_f32()).sum();
    let inv = 1.0 / (sum_b / width as f32 + eps).sqrt();
    let mut out_x = Vec::with_capacity(width);
    for i in 0..width {
        let r = bf16::from_f32((b[i].to_f32() * inv) * wb[i].to_f32());
        let mut v = bf16::from_f32(x[i].to_f32() + r.to_f32());
        if let Some(s) = scalar {
            v = bf16::from_f32(v.to_f32() * s.to_f32());
        }
        out_x.push(v);
    }
    let mut out_n = vec![bf16::from_f32(0.0); width];
    if let Some(wn) = wn {
        let sum_x: f32 = out_x.iter().map(|v| v.to_f32() * v.to_f32()).sum();
        let inv_x = 1.0 / (sum_x / width as f32 + eps).sqrt();
        for (i, slot) in out_n.iter_mut().enumerate() {
            *slot = bf16::from_f32((out_x[i].to_f32() * inv_x) * wn[i].to_f32());
        }
    }
    (out_x, out_n)
}

fn branch_floors(
    x: &[bf16],
    x_ref: &[bf16],
    n_ref: &[bf16],
    scalar: Option<bf16>,
    wn: Option<&[bf16]>,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let scale = scalar.map_or(1.0, |s| s.to_f32().abs());
    let floor_x: Vec<f32> = x
        .iter()
        .map(|v| 2.0 * scale * bf16_ulp(v.to_f32()))
        .collect();
    let width = x.len();
    let floor_n = if let Some(wn) = wn {
        let mean = x_ref.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / width as f32;
        let inv = 1.0 / (mean + eps).sqrt();
        x_ref
            .iter()
            .zip(wn)
            .zip(n_ref)
            .enumerate()
            .map(|(i, ((_, w), n))| inv * w.to_f32().abs() * floor_x[i] + bf16_ulp(n.to_f32()))
            .collect()
    } else {
        vec![0.0; width]
    };
    (floor_x, floor_n)
}

#[test]
#[ignore = "requires a GPU"]
fn rms_branch_add_vec_matches_definition_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "q38_common")?;
    let scalar_fn = module.load_function("rms_branch_add")?;
    let vec_fn = module.load_function("rms_branch_add_vec")?;
    let resources = KernelResources::attributes(&vec_fn, 0)?;
    ensure!(
        resources.local_bytes == 0,
        "rms_branch_add_vec local_bytes={} must be zero",
        resources.local_bytes
    );
    println!(
        "RMS_BRANCH_ADD_VEC_RESOURCES reg={} local={} smem={}",
        resources.registers, resources.local_bytes, resources.static_shared_bytes
    );
    let eps = 1e-6f32;
    let (mut cases, mut defects, mut controls) = (0usize, 0usize, 0usize);
    for &width in &[768usize, 1536, 2560, 3840, 5376] {
        let xh = pattern(1009, 11, width, 1.0 / 256.0, -1.0);
        let bh = pattern(1013, 23, width, 1.0 / 256.0, -1.0);
        let wb = weights(101, 5, width);
        let wn = weights(103, 7, width);
        let scalar = bf16::from_f32(0.875);
        for (label, with_scalar, with_wn) in [
            ("post_attention", false, true),
            ("layer_end", true, true),
            ("residual_only", false, false),
        ] {
            let scalar_host = with_scalar.then_some(scalar);
            let wn_host = with_wn.then_some(wn.as_slice());
            let (ref_x, ref_n) = reference_rms_branch(&xh, &bh, &wb, scalar_host, wn_host, eps);
            let (floor_x, floor_n) = branch_floors(&xh, &ref_x, &ref_n, scalar_host, wn_host, eps);
            let b = s.clone_htod(&bh)?;
            let wb_d = s.clone_htod(&wb)?;
            let wn_d = s.clone_htod(&wn)?;
            let scalar_d = s.clone_htod(&[scalar])?;
            let scalar_ptr = if with_scalar {
                scalar_d.device_ptr(s).0
            } else {
                0u64
            };
            let wn_ptr = if with_wn { wn_d.device_ptr(s).0 } else { 0u64 };
            for (kernel, f) in [("scalar", &scalar_fn), ("vec", &vec_fn)] {
                let x = s.clone_htod(&xh)?;
                let n = s.alloc_zeros::<bf16>(width)?;
                let (xp, bp, np) = (x.device_ptr(s).0, b.device_ptr(s).0, n.device_ptr(s).0);
                launch_rms_branch_add(RmsBranchArgs {
                    s,
                    f,
                    x: xp,
                    b: bp,
                    wb: wb_d.device_ptr(s).0,
                    scalar: scalar_ptr,
                    wn: wn_ptr,
                    n: np,
                    width,
                    eps,
                })?;
                let got_x = s.clone_dtoh(&x)?;
                let got_n = s.clone_dtoh(&n)?;
                let sx = Stats::with_floor(&got_x, &ref_x, Some(&floor_x))?;
                let sn = Stats::with_floor(&got_n, &ref_n, Some(&floor_n))?;
                println!(
                    "RMS_BRANCH_ADD width={width} mode={label} kernel={kernel} x: {} | n: {}",
                    sx.line("x"),
                    sn.line("n")
                );
                defects += usize::from(!(sx.passes() && sn.passes()));
            }
            cases += 1;
        }
    }
    {
        let width = 1536usize;
        let xh = pattern(1009, 11, width, 1.0 / 256.0, -1.0);
        let bh = pattern(1013, 23, width, 1.0 / 256.0, -1.0);
        let wb = weights(101, 5, width);
        let wn = weights(103, 7, width);
        let scalar = bf16::from_f32(0.875);
        let (ref_x, ref_n) = reference_rms_branch(&xh, &bh, &wb, Some(scalar), Some(&wn), eps);
        let b = s.clone_htod(&bh)?;
        let wb_d = s.clone_htod(&wb)?;
        let wn_d = s.clone_htod(&wn)?;
        let scalar_d = s.clone_htod(&[scalar])?;
        let x = s.clone_htod(&xh)?;
        let n = s.alloc_zeros::<bf16>(width)?;
        let (xp, bp, np) = (x.device_ptr(s).0, b.device_ptr(s).0, n.device_ptr(s).0);
        launch_rms_branch_add(RmsBranchArgs {
            s,
            f: &vec_fn,
            x: xp,
            b: bp,
            wb: wb_d.device_ptr(s).0,
            scalar: 0,
            wn: wn_d.device_ptr(s).0,
            n: np,
            width,
            eps,
        })?;
        let omitted = Stats::new(&s.clone_dtoh(&x)?, &ref_x)?;
        ensure!(
            omitted.is_detected_mutant() && !omitted.passes(),
            "omitted scalar not detected: {}",
            omitted.line("x")
        );
        controls += 1;
        let x = s.clone_htod(&xh)?;
        let n = s.alloc_zeros::<bf16>(width)?;
        let (xp, bp, np) = (x.device_ptr(s).0, b.device_ptr(s).0, n.device_ptr(s).0);
        launch_rms_branch_add(RmsBranchArgs {
            s,
            f: &vec_fn,
            x: xp,
            b: bp,
            wb: wb_d.device_ptr(s).0,
            scalar: scalar_d.device_ptr(s).0,
            wn: wb_d.device_ptr(s).0,
            n: np,
            width,
            eps,
        })?;
        let wrong_wn = Stats::new(&s.clone_dtoh(&n)?, &ref_n)?;
        ensure!(
            wrong_wn.is_detected_mutant() && !wrong_wn.passes(),
            "wrong norm weight not detected: {}",
            wrong_wn.line("n")
        );
        controls += 1;
        let eager_x = s.clone_htod(&xh)?;
        let eager_n = s.alloc_zeros::<bf16>(width)?;
        let (eager_xp, bp, eager_np) = (
            eager_x.device_ptr(s).0,
            b.device_ptr(s).0,
            eager_n.device_ptr(s).0,
        );
        launch_rms_branch_add(RmsBranchArgs {
            s,
            f: &vec_fn,
            x: eager_xp,
            b: bp,
            wb: wb_d.device_ptr(s).0,
            scalar: scalar_d.device_ptr(s).0,
            wn: wn_d.device_ptr(s).0,
            n: eager_np,
            width,
            eps,
        })?;
        let eager_x = s.clone_dtoh(&eager_x)?;
        let eager_n = s.clone_dtoh(&eager_n)?;
        let graph_wb = wb_d.device_ptr(s).0;
        let graph_scalar = scalar_d.device_ptr(s).0;
        let graph_wn = wn_d.device_ptr(s).0;
        let graph_x = s.clone_htod(&xh)?;
        let graph_n = s.alloc_zeros::<bf16>(width)?;
        let (graph_xp, bp, graph_np) = (
            graph_x.device_ptr(s).0,
            b.device_ptr(s).0,
            graph_n.device_ptr(s).0,
        );
        let captured = crate::backend::gpu::testing::capture(s, || {
            launch_rms_branch_add(RmsBranchArgs {
                s,
                f: &vec_fn,
                x: graph_xp,
                b: bp,
                wb: graph_wb,
                scalar: graph_scalar,
                wn: graph_wn,
                n: graph_np,
                width,
                eps,
            })
        })?;
        captured.launch()?;
        let graph_x = s.clone_dtoh(&graph_x)?;
        let graph_n = s.clone_dtoh(&graph_n)?;
        ensure!(
            crate::test_support::bit_diff(&eager_x, &graph_x) == 0
                && crate::test_support::bit_diff(&eager_n, &graph_n) == 0,
            "rms_branch_add_vec eager/graph mismatch"
        );
        let (ref_no_scalar, _) = reference_rms_branch(&xh, &bh, &wb, None, Some(&wn), eps);
        let scalar_omitted = Stats::new(&eager_x, &ref_no_scalar)?;
        controls += usize::from(scalar_omitted.is_detected_mutant() && !scalar_omitted.passes());
        cases += 1;
    }
    println!("PASS RMS_BRANCH_ADD_VEC cases={cases} defects={defects} controls={controls}");
    ensure!(
        defects == 0 && controls == 3,
        "rms_branch_add_vec gate failed defects={defects} controls={controls}"
    );
    Ok(())
}

fn gelu_tanh_f32(value: f32) -> f32 {
    let cubic = value * value * value;
    let inner = 0.797_884_6_f32 * (value + 0.044_715_f32 * cubic);
    0.5_f32 * value * (1.0_f32 + inner.tanh())
}

fn reference_linear_gelu(
    x: &[bf16],
    weight: &[bf16],
    gate: &[bf16],
    out_rows: usize,
    silu: bool,
) -> Vec<bf16> {
    let hidden = x.len();
    let mut out = Vec::with_capacity(out_rows);
    for row in 0..out_rows {
        let mut dot = 0.0f64;
        for (i, xv) in x.iter().enumerate() {
            dot += f64::from(xv.to_f32()) * f64::from(weight[row * hidden + i].to_f32());
        }
        let g = bf16::from_f32(dot as f32);
        let value = g.to_f32();
        let act = if silu {
            value / (1.0 + (-value).exp())
        } else {
            gelu_tanh_f32(value)
        };
        let act_bf = bf16::from_f32(act);
        out.push(bf16::from_f32(act_bf.to_f32() * gate[row].to_f32()));
    }
    out
}

#[test]
#[ignore = "requires a GPU"]
fn linear_gelu_mul_matches_definition_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::TensorMut;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::common::CommonOpsRef;
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "q38_common")?;
    let function = module.load_function("linear_gelu_mul")?;
    let resources = KernelResources::attributes(&function, 0)?;
    ensure!(
        resources.local_bytes == 0,
        "linear_gelu_mul local_bytes={} must be zero",
        resources.local_bytes
    );
    println!(
        "LINEAR_GELU_MUL_RESOURCES reg={} local={} smem={}",
        resources.registers, resources.local_bytes, resources.static_shared_bytes
    );
    let common = CommonOpsRef::new(&device.ctx)?;
    let (mut cases, mut defects, mut mutants, mut guards) = (0usize, 0usize, 0usize, 0usize);
    for &(hidden, out_rows) in &[(1536usize, 256usize), (2560, 512)] {
        let xh: Vec<bf16> = (0..hidden)
            .map(|i| {
                let u = ((i * 37 + 11) % 1009) as f32 / 1009.0;
                bf16::from_f32(u * 2.0 - 1.0)
            })
            .collect();
        let mut wh = Vec::with_capacity(out_rows * hidden);
        for row in 0..out_rows {
            for i in 0..hidden {
                let idx = row * hidden + i;
                let u = ((idx * 37 + 11 + row * 7) % 1013) as f32 / 1013.0;
                wh.push(bf16::from_f32(u * 2.0 - 1.0));
            }
        }
        let gh: Vec<bf16> = (0..out_rows)
            .map(|i| {
                let u = ((i * 53 + 7) % 251) as f32 / 251.0;
                bf16::from_f32(u * 2.0 - 1.0)
            })
            .collect();
        let ref_y = reference_linear_gelu(&xh, &wh, &gh, out_rows, false);
        let floor_y: Vec<f32> = ref_y.iter().map(|v| 2.0 * bf16_ulp(v.to_f32())).collect();
        let x = s.clone_htod(&xh)?;
        let weight = s.clone_htod(&wh)?;
        let gate = s.clone_htod(&gh)?;
        let x_view = view(&x, s, 0, [1u32, hidden as u32], [hidden as u64, 1])?;
        let weight_view = view(
            &weight,
            s,
            0,
            [out_rows as u32, hidden as u32],
            [hidden as u64, 1],
        )?;
        let gate_view = view(&gate, s, 0, [1u32, out_rows as u32], [out_rows as u64, 1])?;
        for &rpb in &[1u32, 2, 13] {
            let y = s.alloc_zeros::<bf16>(out_rows)?;
            let y_view = view(&y, s, 0, [1u32, out_rows as u32], [out_rows as u64, 1])?;
            common.gate.linear_gelu_mul(
                s,
                x_view,
                weight_view,
                gate_view,
                &mut TensorMut(y_view),
                rpb,
            )?;
            let got = s.clone_dtoh(&y)?;
            let stats = Stats::with_floor(&got, &ref_y, Some(&floor_y))?;
            println!(
                "LINEAR_GELU_MUL hidden={hidden} out={out_rows} rpb={rpb} {}",
                stats.line("y")
            );
            defects += usize::from(!stats.passes());
            cases += 1;
            if hidden == 1536 && rpb == 2 {
                let y_eager = s.clone_htod(&vec![bf16::from_f32(-9.0); out_rows])?;
                let y_eager_view = view(
                    &y_eager,
                    s,
                    0,
                    [1u32, out_rows as u32],
                    [out_rows as u64, 1],
                )?;
                common.gate.linear_gelu_mul(
                    s,
                    x_view,
                    weight_view,
                    gate_view,
                    &mut TensorMut(y_eager_view),
                    rpb,
                )?;
                let y_eager = s.clone_dtoh(&y_eager)?;
                let y_graph = s.clone_htod(&vec![bf16::from_f32(-9.0); out_rows])?;
                let y_graph_view = view(
                    &y_graph,
                    s,
                    0,
                    [1u32, out_rows as u32],
                    [out_rows as u64, 1],
                )?;
                let captured = crate::backend::gpu::testing::capture(s, || {
                    common.gate.linear_gelu_mul(
                        s,
                        x_view,
                        weight_view,
                        gate_view,
                        &mut TensorMut(y_graph_view),
                        rpb,
                    )
                })?;
                captured.launch()?;
                let y_graph = s.clone_dtoh(&y_graph)?;
                ensure!(
                    crate::test_support::bit_diff(&y_eager, &y_graph) == 0,
                    "linear_gelu_mul eager/graph mismatch"
                );
                let mut wh_wrong = wh.clone();
                for row in 0..out_rows {
                    let src = (row + out_rows / 2) % out_rows;
                    let (dst_slice, src_slice) = (row * hidden, src * hidden);
                    let copy: Vec<bf16> = wh[src_slice..src_slice + hidden].to_vec();
                    wh_wrong[dst_slice..dst_slice + hidden].copy_from_slice(&copy);
                }
                let weight_wrong = s.clone_htod(&wh_wrong)?;
                let weight_wrong_view = view(
                    &weight_wrong,
                    s,
                    0,
                    [out_rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?;
                let wrong_out = s.alloc_zeros::<bf16>(out_rows)?;
                let wrong_view = view(
                    &wrong_out,
                    s,
                    0,
                    [1u32, out_rows as u32],
                    [out_rows as u64, 1],
                )?;
                common.gate.linear_gelu_mul(
                    s,
                    x_view,
                    weight_wrong_view,
                    gate_view,
                    &mut TensorMut(wrong_view),
                    rpb,
                )?;
                let wrong_out = s.clone_dtoh(&wrong_out)?;
                let row_mutant = Stats::new(&wrong_out, &ref_y)?;
                ensure!(
                    row_mutant.is_detected_mutant() && !row_mutant.passes(),
                    "wrong weight row mutant not detected: {}",
                    row_mutant.line("y")
                );
                mutants += 1;
                let gate_one = vec![bf16::from_f32(1.0); out_rows];
                let gate_one_d = s.clone_htod(&gate_one)?;
                let gate_one_view = view(
                    &gate_one_d,
                    s,
                    0,
                    [1u32, out_rows as u32],
                    [out_rows as u64, 1],
                )?;
                let omit_gate = s.alloc_zeros::<bf16>(out_rows)?;
                let omit_view = view(
                    &omit_gate,
                    s,
                    0,
                    [1u32, out_rows as u32],
                    [out_rows as u64, 1],
                )?;
                common.gate.linear_gelu_mul(
                    s,
                    x_view,
                    weight_view,
                    gate_one_view,
                    &mut TensorMut(omit_view),
                    rpb,
                )?;
                let omit_gate = s.clone_dtoh(&omit_gate)?;
                let gate_mutant = Stats::new(&omit_gate, &ref_y)?;
                ensure!(
                    gate_mutant.is_detected_mutant() && !gate_mutant.passes(),
                    "omitted gate multiply mutant not detected: {}",
                    gate_mutant.line("y")
                );
                mutants += 1;
                let mut xh_last = xh.clone();
                for x in &mut xh_last[hidden - 8..] {
                    *x = bf16::from_f32(x.to_f32() + 16.0);
                }
                let x_last = s.clone_htod(&xh_last)?;
                let x_last_view = view(&x_last, s, 0, [1u32, hidden as u32], [hidden as u64, 1])?;
                let ref_last = reference_linear_gelu(&xh_last, &wh, &gh, out_rows, false);
                let floor_last: Vec<f32> = ref_last
                    .iter()
                    .map(|v| 2.0 * bf16_ulp(v.to_f32()))
                    .collect();
                let out_last = s.alloc_zeros::<bf16>(out_rows)?;
                let out_last_view = view(
                    &out_last,
                    s,
                    0,
                    [1u32, out_rows as u32],
                    [out_rows as u64, 1],
                )?;
                common.gate.linear_gelu_mul(
                    s,
                    x_last_view,
                    weight_view,
                    gate_view,
                    &mut TensorMut(out_last_view),
                    rpb,
                )?;
                let out_last = s.clone_dtoh(&out_last)?;
                let last_pass = Stats::with_floor(&out_last, &ref_last, Some(&floor_last))?;
                let last_control = Stats::new(&out_last, &got)?;
                ensure!(
                    last_pass.passes()
                        && last_control.is_detected_mutant()
                        && !last_control.passes(),
                    "last-vector control failed pass={} {}",
                    last_pass.line("y"),
                    last_control.line("y")
                );
                mutants += 1;
                let ref_silu = reference_linear_gelu(&xh, &wh, &gh, out_rows, true);
                let silu_mutant = Stats::new(&got, &ref_silu)?;
                ensure!(
                    silu_mutant.is_detected_mutant() && !silu_mutant.passes(),
                    "silu control not detected: {}",
                    silu_mutant.line("y")
                );
                mutants += 1;
                let bad_gate = view(
                    &gate,
                    s,
                    0,
                    [1u32, (out_rows - 1) as u32],
                    [out_rows as u64, 1],
                )?;
                let g_out = s.alloc_zeros::<bf16>(out_rows)?;
                let g_view = view(&g_out, s, 0, [1u32, out_rows as u32], [out_rows as u64, 1])?;
                ensure!(
                    common
                        .gate
                        .linear_gelu_mul(
                            s,
                            x_view,
                            weight_view,
                            bad_gate,
                            &mut TensorMut(g_view),
                            rpb
                        )
                        .is_err(),
                    "shape guard accepted mismatched gate"
                );
                ensure!(
                    common
                        .gate
                        .linear_gelu_mul(
                            s,
                            x_view,
                            weight_view,
                            gate_view,
                            &mut TensorMut(g_view),
                            0
                        )
                        .is_err(),
                    "rows_per_block guard accepted zero"
                );
                let odd_hidden = view(&x, s, 0, [1u32, 1532u32], [hidden as u64, 1])?;
                let odd_weight = view(
                    &weight,
                    s,
                    0,
                    [out_rows as u32, 1532u32],
                    [hidden as u64, 1],
                )?;
                ensure!(
                    common
                        .gate
                        .linear_gelu_mul(
                            s,
                            odd_hidden,
                            odd_weight,
                            gate_view,
                            &mut TensorMut(g_view),
                            rpb,
                        )
                        .is_err(),
                    "hidden-multiple guard accepted 1532"
                );
                guards += 3;
            }
        }
    }
    println!(
        "PASS LINEAR_GELU_MUL cases={cases} defects={defects} mutants={mutants} guards={guards}"
    );
    ensure!(
        defects == 0 && cases == 6 && mutants == 4 && guards == 3,
        "linear_gelu_mul gate failed cases={cases} defects={defects} mutants={mutants} guards={guards}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn rms_branch_add_vec_spill_free_all_cuda_arches() -> Result<()> {
    use crate::test_support::sass::{cuobjdump_bin, function_resources, function_sass, sass_ops};
    use anyhow::Context;
    let cuobjdump = cuobjdump_bin();
    let arches = cubin::arches();
    ensure!(!arches.is_empty(), "no compiled CUDA arches");
    for &arch in arches {
        let bytes = cubin::bytes("q38_common", arch)
            .with_context(|| format!("q38_common sm_{arch} missing"))?;
        let path = std::env::temp_dir().join(format!(
            "branch-gelu-res-{arch}-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes)?;
        let res = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let sass = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            res.status.success() && sass.status.success(),
            "cuobjdump failed for sm_{arch}"
        );
        let res = String::from_utf8_lossy(&res.stdout).into_owned();
        let sass = String::from_utf8_lossy(&sass.stdout).into_owned();
        for symbol in ["rms_branch_add_vec", "linear_gelu_mul"] {
            let (reg, stack, local) = function_resources(&res, symbol)?;
            let body = function_sass(&sass, symbol)
                .with_context(|| format!("sm_{arch} {symbol} missing from SASS"))?;
            let spills = sass_ops(body)
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            println!(
                "KERNEL_RES sm_{arch} {symbol} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                stack == 0 && local == 0 && spills == 0,
                "sm_{arch} {symbol} spills: stack={stack} local={local} spills={spills}"
            );
        }
    }
    Ok(())
}
