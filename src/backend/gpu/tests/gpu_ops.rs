use crate::backend::gpu::Device;
#[cfg(feature = "rocm")]
use crate::backend::gpu::contracts;
use crate::backend::gpu::copy;
use crate::backend::gpu::cubin;
use crate::backend::gpu::engine::mixer_state as state;
use crate::backend::gpu::ops::attention::decode::{self, Attention, GqaDecodeInput, SlidingWindow};
use crate::backend::gpu::ops::attention::flash::{Flash, Shape};
use crate::backend::gpu::ops::attention::verification;
use crate::backend::gpu::ops::common as ops;
#[cfg(feature = "rocm")]
use crate::backend::gpu::ops::{blas, gdn, linear};
use crate::backend::gpu::{
    CudaContext, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg,
};
use crate::backend::setup::AttentionPlan;
use crate::backend::setup::MultiImpl;
use crate::backend::setup::MultiPlan;
use crate::backend::setup::MultiShape;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

#[derive(Default)]
struct Gate {
    cells: usize,
    defects: usize,
}
impl Gate {
    fn check(&mut self, name: &str, pass: bool) {
        self.cells += 1;
        if !pass {
            self.defects += 1;
        }
        println!(
            "DENSE_HIP_CELL name={name} result={}",
            if pass { "PASS" } else { "DEFECT" }
        );
    }
    fn compare(
        &mut self,
        name: &str,
        actual: &[bf16],
        expected: &[bf16],
        roundings: u32,
        reduction: usize,
    ) -> Result<bool> {
        self.compare_physical(name, actual, expected, roundings, reduction, false)
    }
    fn compare_physical(
        &mut self,
        name: &str,
        actual: &[bf16],
        expected: &[bf16],
        roundings: u32,
        reduction: usize,
        fp16: bool,
    ) -> Result<bool> {
        use crate::backend::gpu::testing::widen_half;
        if fp16 {
            let a_f16: Vec<_> = actual
                .iter()
                .map(|v| half::f16::from_bits(v.to_bits()))
                .collect();
            let e_f16: Vec<_> = expected
                .iter()
                .map(|v| half::f16::from_bits(v.to_bits()))
                .collect();
            crate::numerics::verify::max_abs_rmse(name, &a_f16, &e_f16)?;
        } else {
            crate::numerics::verify::max_abs_rmse(name, actual, expected)?;
        }
        let error = actual
            .iter()
            .zip(expected)
            .map(|(&a, &b)| {
                let (a, b) = (
                    f64::from(widen_half(a, fp16)),
                    f64::from(widen_half(b, fp16)),
                );
                (a - b).abs() / (1.0 + b.abs())
            })
            .fold(0f64, f64::max);
        let nu = reduction as f64 * 2f64.powi(-24);
        let bound = 2.0 * (f64::from(roundings) * 2f64.powi(-8) + nu / (1.0 - nu)) + 1e-5;
        println!(
            "DENSE_HIP_ERROR name={name} normalized_max={error:e} bound={bound:e} roundings={roundings} reduction={reduction}"
        );
        let root = std::path::PathBuf::from(
            std::env::var_os("FF_DENSE_CAPTURE_DIR").context("FF_DENSE_CAPTURE_DIR required")?,
        );
        let bytes: Vec<_> = actual
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        std::fs::write(root.join(format!("{name}.bf16")), bytes)?;
        self.check(name, error <= bound);
        Ok(error <= bound)
    }
}

fn pattern(n: usize, seed: usize) -> Vec<bf16> {
    (0..n)
        .map(|i| {
            bf16::from_f32(
                (((i * 17 + seed * 31) % 257) as f32 - 128.0) / 256.0
                    + (((i * 29 + seed * 13) % 263) as f32 - 131.0) / 512.0,
            )
        })
        .collect()
}
fn config() -> Result<Config> {
    Ok(serde_json::from_value(serde_json::json!({
        "model_type":"llama", "hidden_size":2048,"intermediate_size":6144,
        "num_hidden_layers":42,"num_attention_heads":16,"num_key_value_heads":2,
        "head_dim":128,"vocab_size":130560,"max_position_embeddings":131072,
        "rms_norm_eps":1e-6,"rope_theta":5000000.0,"hidden_act":"silu",
        "tie_word_embeddings":false,"torch_dtype":"bfloat16","eos_token_id":[1,130073]
    }))?)
}

#[cfg(feature = "rocm")]
fn gdn_core_reference(
    rows: usize,
    heads: usize,
    initial: &[f32],
    prepared: [&[f64]; 5],
) -> (Vec<bf16>, Vec<f64>) {
    let [q, k, v, beta, g] = prepared;
    let mut state: Vec<_> = initial.iter().map(|x| f64::from(*x)).collect();
    let mut out = vec![bf16::ZERO; rows * heads * 128];
    for row in 0..rows {
        for head in 0..heads {
            let base = (row * heads + head) * 128;
            let s = &mut state[head * 128 * 128..][..128 * 128];
            let decay = g[row * heads + head].exp();
            for value in s.iter_mut() {
                *value *= decay;
            }
            for column in 0..128 {
                let dot: f64 = (0..128).map(|d| k[base + d] * s[d * 128 + column]).sum();
                let delta = (v[base + column] - dot) * beta[row * heads + head];
                for d in 0..128 {
                    s[d * 128 + column] += k[base + d] * delta;
                }
                let value: f64 = (0..128).map(|d| q[base + d] * s[d * 128 + column]).sum();
                out[base + column] = bf16::from_f64(value);
            }
        }
    }
    (out, state)
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires HIP GPU lease and FF_DENSE_GPU_WINDOW=granted"]
fn hip_gdn_runtime_gpu() -> Result<()> {
    let minicpm = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!("../../../../tests/data/minicpm-config.json"))?,
        &serde_json::json!({"eos_token_id":[248044,248046]}),
    )?;
    let qwen = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../../tests/data/q38-config.json"))?,
        &serde_json::json!({}),
    )?;
    for model in [minicpm.clone(), qwen.clone()] {
        hip_gdn_case(model, None)?;
    }
    let device = crate::backend::gpu::Device::new(0)?;
    for model in [minicpm, qwen] {
        let policy = crate::plan::gdn::GdnPolicy::for_model(&device.info, model.architecture);
        hip_gdn_case(model, Some(policy))?;
    }
    Ok(())
}

#[cfg(feature = "rocm")]
fn hip_gdn_case(
    model: crate::model_spec::ModelSpec,
    policy: Option<crate::plan::gdn::GdnPolicy>,
) -> Result<()> {
    use crate::backend::gpu::ops::gdn::GdnBindings;
    use crate::backend::gpu::ops::gdn::GdnOps;
    use crate::backend::gpu::testing::capture;
    use crate::backend::gpu::testing::view;
    use crate::plan::gdn::GdnWorkspace;
    use crate::plan::op_contract::ExecutionPhase;
    use crate::plan::op_contract::GdnSpec;
    use contracts::{Scratch, SeqRef, TensorMut};
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let device = crate::backend::gpu::Device::new(0)?;
    let stream = &device.stream;
    let spec = GdnSpec::from_model(&model)?;
    let (heads, cd) = (spec.hv as usize, spec.conv_dim()? as usize);
    ensure!(
        matches!((heads, cd, spec.hk), (32, 8192, 16) | (48, 10240, 16)),
        "GDN fixture geometry"
    );
    let mut gate = Gate::default();
    if policy.is_none() {
        let mut store = state::StateStore::new(&model, 129, stream)?;
        gate.check(
            "gdn.store_layout",
            store.gdn.len() == if heads == 32 { 30 } else { 48 }
                && store.kv.len() == if heads == 32 { 10 } else { 16 }
                && store
                    .gdn
                    .iter()
                    .all(|s| s.s.len() == heads * 128 * 128 && s.history.len() == cd * 3),
        );
        for state in &mut store.gdn {
            stream.memcpy_htod(&vec![0.25f32; state.s.len()], &mut state.s)?;
            stream.memcpy_htod(&vec![-0.5f32; state.history.len()], &mut state.history)?;
        }
        store.set_sequence(stream, 23, 17, 17)?;
        gate.check(
            "gdn.store_sequence",
            stream.clone_dtoh(store.sequence.as_ref().context("GDN sequence missing")?)?
                == [23, 17, 40, 129, 1, 0, 0, 0],
        );
        store.reset(stream)?;
        let mut cleared = true;
        for state in &store.gdn {
            cleared &= stream
                .clone_dtoh(&state.s)?
                .iter()
                .all(|v| v.to_bits() == 0)
                && stream
                    .clone_dtoh(&state.history)?
                    .iter()
                    .all(|v| v.to_bits() == 0);
        }
        gate.check("gdn.store_reset", cleared);
        gate.check(
            "gdn.store_compact_rejected",
            state::StateStore::new_with_format(
                &model,
                129,
                crate::generate::kv::KvFormat::Affine8,
                stream,
            )
            .is_err(),
        );
    }
    let rows_list: &[(u32, u32)] = if policy.is_some() {
        &[(37, 33), (200, 99), (257, 257), (2048, 2048)]
    } else {
        &[(1, 1), (37, 33), (257, 257)]
    };
    for &(rows, valid) in rows_list {
        let n = valid as usize;
        let mut qkv = pattern(rows as usize * cd, 71);
        qkv[n * cd..].fill(bf16::NAN);
        let conv = pattern(cd * 4, 73);
        let a = pattern(rows as usize * heads, 79);
        let b = pattern(rows as usize * heads, 83);
        let a_log: Vec<_> = (0..heads)
            .map(|h| bf16::from_f32(-3.0 + h as f32 / 128.0))
            .collect();
        let dt = pattern(heads, 89);
        let history: Vec<_> = pattern(cd * 3, 97).iter().map(|v| v.to_f32()).collect();
        let initial: Vec<_> = (0..heads * 128 * 128)
            .map(|i| ((i * 19 % 251) as f32 - 125.0) / 1024.0)
            .collect();
        let dqkv = stream.clone_htod(&qkv)?;
        let dc = stream.clone_htod(&conv)?;
        let da = stream.clone_htod(&a)?;
        let db = stream.clone_htod(&b)?;
        let dal = stream.clone_htod(&a_log)?;
        let ddt = stream.clone_htod(&dt)?;
        let mut dh = stream.clone_htod(&history)?;
        let mut ds = stream.clone_htod(&initial)?;
        let dout =
            stream.clone_htod(&vec![bf16::from_bits(0x7fc5); rows as usize * heads * 128])?;
        let metadata =
            stream.clone_htod(&[23i32, valid as i32, 23 + valid as i32, 8192, 1, 0, 0, 0])?;
        let meta = SeqRef {
            ptr: metadata.device_ptr(stream).0,
        };
        let ws = match policy {
            Some(p) => GdnWorkspace::for_policy(&spec, rows, p)?,
            None => GdnWorkspace::new(&spec, rows, false)?,
        };
        let f32_p2 = policy.is_some_and(|p| p.cw_f32_for_step(&spec, rows));
        if let crate::backend::setup::DeviceArchitecture::Hip(gfx) = &device.info.arch
            && gfx.starts_with("gfx11")
            && policy.is_some()
        {
            gate.check("gdn.f32_p2_selected", f32_p2 && ws.p2.bytes > 0);
        }
        let scratch = stream.clone_htod(&vec![0xa5u8; ws.bytes as usize + 256])?;
        let bindings = GdnBindings {
            qkv: view(&dqkv, stream, [rows, cd as u32], [cd as u64, 1])?,
            a: gdn::GdnGateInput::PerHead(view(&da, stream, [rows, spec.hv], [heads as u64, 1])?),
            b: view(&db, stream, [rows, spec.hv], [heads as u64, 1])?,
            conv_weight: gdn::GdnConvWeights::Fused(view(&dc, stream, [cd as u32, 4], [4, 1])?),
            decay: gdn::GdnDecayWeights::Bf16 {
                a_log: view(&dal, stream, [spec.hv], [1])?,
                dt_bias: view(&ddt, stream, [spec.hv], [1])?,
            },
            core_out: TensorMut(view(
                &dout,
                stream,
                [rows, spec.hv, 128],
                [heads as u64 * 128, 128, 1],
            )?),
            s: TensorMut(view(&ds, stream, [spec.hv, 128, 128], [128 * 128, 128, 1])?),
            history: TensorMut(view(&dh, stream, [cd as u32, 3], [3, 1])?),
        };
        let plan = match policy {
            Some(p) => GdnOps::prepare_policy(&device.ctx, &spec, rows, bindings, p)?,
            None => GdnOps::prepare(&device.ctx, &spec, rows, bindings, false)?,
        };
        let phase = if rows == 1 {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let execute = || {
            GdnOps::run(
                &plan,
                stream,
                meta,
                phase,
                Scratch {
                    ptr: scratch.device_ptr(stream).0,
                    bytes: ws.bytes,
                },
            )
        };
        execute()?;
        let actual = stream.clone_dtoh(&dout)?;
        let state = stream.clone_dtoh(&ds)?;
        let hist = stream.clone_dtoh(&dh)?;
        let bytes = stream.clone_dtoh(&scratch)?;
        gate.check(
            "gdn.output_guard",
            actual[n * heads * 128..]
                .iter()
                .all(|v| v.to_bits() == 0x7fc5),
        );
        gate.check(
            "gdn.scratch_guard",
            bytes[ws.bytes as usize..].iter().all(|v| *v == 0xa5),
        );
        let read = |offset: u64, count: usize| -> Result<Vec<f64>> {
            let start = offset as usize;
            let result: Vec<_> = bytes[start..start + count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f64::from(f32::from_le_bytes(*v)))
                .collect();
            ensure!(
                result.iter().all(|v| v.is_finite()),
                "RUNNER_FAIL nonfinite GDN workspace"
            );
            Ok(result)
        };
        let conv_actual: Vec<_> = bytes[ws.conv_out.offset as usize..][..n * cd * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
            .collect();
        let v_offset = 2 * spec.hk as usize * 128;
        let v_expected = if f32_p2 {
            (0..n * heads * 128)
                .map(|i| {
                    conv_actual[(i / (heads * 128)) * cd + v_offset + i % (heads * 128)].to_f64()
                })
                .collect()
        } else {
            read(ws.v_fp32.offset, n * heads * 128)?
        };
        let prepared = [
            read(ws.q_fp32.offset, n * heads * 128)?,
            read(ws.k_fp32.offset, n * heads * 128)?,
            v_expected,
            read(ws.beta_fp32.offset, n * heads)?,
            read(ws.g.offset, n * heads)?,
        ];
        let mut conv_ref = Vec::with_capacity(n * cd);
        for row in 0..n {
            for ch in 0..cd {
                let value: f64 = (0..4)
                    .map(|tap| {
                        let index = row + tap;
                        let x = if index < 3 {
                            history[ch * 3 + index]
                        } else {
                            qkv[(index - 3) * cd + ch].to_f32()
                        };
                        f64::from(x) * f64::from(conv[ch * 4 + tap].to_f32())
                    })
                    .sum();
                let rounded = bf16::from_f64(value).to_f64();
                conv_ref.push(bf16::from_f64(rounded / (1.0 + (-rounded).exp())));
            }
        }
        gate.compare(&format!("gdn.conv.{rows}"), &conv_actual, &conv_ref, 2, 4)?;
        let mut norm_ratio = 0f64;
        let norm_bound = crate::backend::gpu::gamma(136, 2f64.powi(-24));
        for row in 0..n {
            for head in 0..heads {
                for (side, prepared_side) in prepared[..2].iter().enumerate() {
                    let key_heads = spec.hk as usize;
                    let base = row * cd + (side * key_heads + head / (heads / key_heads)) * 128;
                    let source = &conv_actual[base..base + 128];
                    let scale = (source.iter().map(|v| v.to_f64().powi(2)).sum::<f64>()
                        + f64::from(spec.l2_eps))
                    .sqrt()
                    .recip()
                        / if side == 0 { 128f64.sqrt() } else { 1.0 };
                    for (d, value) in source.iter().enumerate() {
                        let index = (row * heads + head) * 128 + d;
                        let prepared = prepared_side[index];
                        ensure!(
                            value.is_finite() && prepared.is_finite(),
                            "Runner FAIL gdn.qk_norm: non-finite candidate[{index}]={prepared} reference={value:?}"
                        );
                        let expected = value.to_f64() * scale;
                        let error = (prepared - expected).abs();
                        norm_ratio = norm_ratio.max(if expected == 0.0 {
                            if error == 0.0 { 0.0 } else { f64::INFINITY }
                        } else {
                            error / (expected.abs() * norm_bound)
                        });
                    }
                }
            }
        }
        gate.check("gdn.qk_norm", norm_ratio <= 1.0);
        let actual_beta: Vec<_> = prepared[3].iter().map(|v| bf16::from_f64(*v)).collect();
        let expected_beta: Vec<_> = b[..n * heads]
            .iter()
            .map(|v| bf16::from_f64(1.0 / (1.0 + (-v.to_f64()).exp())))
            .collect();
        gate.compare(
            &format!("gdn.beta.{rows}"),
            &actual_beta,
            &expected_beta,
            1,
            1,
        )?;
        let gate_bound = crate::backend::gpu::gamma(8, 2f64.powi(-24));
        let expected_gate: Vec<f64> = prepared[4]
            .iter()
            .enumerate()
            .map(|(i, _)| {
                let h = i % heads;
                let t = f64::from(a[i].to_f32() + dt[h].to_f32());
                -a_log[h].to_f64().exp() * t.exp().ln_1p()
            })
            .collect();
        crate::numerics::verify::max_abs_rmse("gdn.decay_gate", &prepared[4], &expected_gate)?;
        let gate_error = prepared[4]
            .iter()
            .zip(&expected_gate)
            .map(|(actual, expected)| (actual - expected).abs() / (1.0 + expected.abs()))
            .fold(0f64, f64::max);
        gate.check("gdn.decay_gate", gate_error <= gate_bound);
        if !f32_p2 {
            gate.check(
                "gdn.value_widen",
                prepared[2].iter().enumerate().all(|(i, v)| {
                    *v == conv_actual[(i / (heads * 128)) * cd + 4096 + i % (heads * 128)].to_f64()
                }),
            );
        }
        let (expected, expected_state) =
            gdn_core_reference(n, heads, &initial, prepared.each_ref().map(Vec::as_slice));
        gate.compare(
            &format!("gdn.core.{rows}"),
            &actual[..n * heads * 128],
            &expected,
            1,
            n * 512,
        )?;
        let bound = crate::backend::gpu::gamma(n * 512 + 128, 2f64.powi(-24));
        crate::numerics::verify::max_abs_rmse("gdn.state", &state, &expected_state)?;
        let error = state
            .iter()
            .zip(&expected_state)
            .map(|(a, b)| (f64::from(*a) - b).abs() / (1.0 + b.abs()))
            .fold(0f64, f64::max);
        gate.check("gdn.state", error <= bound);
        let history_bad = hist
            .iter()
            .enumerate()
            .filter(|(i, v)| {
                let (ch, tap) = (i / 3, i % 3);
                let index = n + tap;
                let expected = if index < 3 {
                    history[ch * 3 + index]
                } else {
                    qkv[(index - 3) * cd + ch].to_f32()
                };
                v.to_bits() != expected.to_bits()
            })
            .count();
        gate.check("gdn.raw_history", history_bad == 0);
        stream.memcpy_htod(&initial, &mut ds)?;
        stream.memcpy_htod(&history, &mut dh)?;
        let graph = capture(stream, execute)?;
        for replay in 0..2 {
            if replay != 0 {
                stream.memcpy_htod(&initial, &mut ds)?;
                stream.memcpy_htod(&history, &mut dh)?;
            }
            graph.launch()?;
            let observed = stream.clone_dtoh(&dout)?;
            let observed_state = stream.clone_dtoh(&ds)?;
            let observed_hist = stream.clone_dtoh(&dh)?;
            gate.check(
                "gdn.graph_bits",
                observed
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && observed_state
                        .iter()
                        .zip(&state)
                        .chain(observed_hist.iter().zip(&hist))
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
        }
        if rows == 37 {
            let differences = state[..128 * 128]
                .iter()
                .zip(&state[128 * 128..2 * 128 * 128])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(differences > 0, "GDN head0-for-head1 control escaped");
            println!("PASS HIP_GDN_CONTROL wrong_state_head differences={differences}");
        }
        if let Some(p) = policy
            && rows == 2048
            && heads == 32
        {
            let full_rows = 4096u32;
            let mut full_qkv = vec![bf16::NAN; full_rows as usize * cd];
            full_qkv[..n * cd].copy_from_slice(&qkv[..n * cd]);
            let mut full_a = vec![bf16::NAN; full_rows as usize * heads];
            full_a[..n * heads].copy_from_slice(&a[..n * heads]);
            let mut full_b = vec![bf16::NAN; full_rows as usize * heads];
            full_b[..n * heads].copy_from_slice(&b[..n * heads]);
            let dfqkv = stream.clone_htod(&full_qkv)?;
            let dfa = stream.clone_htod(&full_a)?;
            let dfb = stream.clone_htod(&full_b)?;
            let dfh = stream.clone_htod(&history)?;
            let dfs = stream.clone_htod(&initial)?;
            let dfout = stream.clone_htod(&vec![
                bf16::from_bits(0x7fc5);
                full_rows as usize * heads * 128
            ])?;
            let fws = GdnWorkspace::for_policy(&spec, full_rows, p)?;
            let fscratch = stream.clone_htod(&vec![0xa5u8; fws.bytes as usize + 256])?;
            let fbindings = GdnBindings {
                qkv: view(&dfqkv, stream, [full_rows, cd as u32], [cd as u64, 1])?,
                a: gdn::GdnGateInput::PerHead(view(
                    &dfa,
                    stream,
                    [full_rows, spec.hv],
                    [heads as u64, 1],
                )?),
                b: view(&dfb, stream, [full_rows, spec.hv], [heads as u64, 1])?,
                conv_weight: gdn::GdnConvWeights::Fused(view(&dc, stream, [cd as u32, 4], [4, 1])?),
                decay: gdn::GdnDecayWeights::Bf16 {
                    a_log: view(&dal, stream, [spec.hv], [1])?,
                    dt_bias: view(&ddt, stream, [spec.hv], [1])?,
                },
                core_out: TensorMut(view(
                    &dfout,
                    stream,
                    [full_rows, spec.hv, 128],
                    [heads as u64 * 128, 128, 1],
                )?),
                s: TensorMut(view(
                    &dfs,
                    stream,
                    [spec.hv, 128, 128],
                    [128 * 128, 128, 1],
                )?),
                history: TensorMut(view(&dfh, stream, [cd as u32, 3], [3, 1])?),
            };
            let full_plan = GdnOps::prepare_policy(&device.ctx, &spec, full_rows, fbindings, p)?;
            let narrowed = full_plan.for_rows(rows, None)?;
            GdnOps::run(
                &narrowed,
                stream,
                meta,
                ExecutionPhase::Prefill,
                Scratch {
                    ptr: fscratch.device_ptr(stream).0,
                    bytes: fws.bytes,
                },
            )?;
            let n_actual = stream.clone_dtoh(&dfout)?;
            let n_state = stream.clone_dtoh(&dfs)?;
            let n_hist = stream.clone_dtoh(&dfh)?;
            let n_bytes = stream.clone_dtoh(&fscratch)?;
            gate.check(
                "gdn.for_rows_output_guard",
                n_actual[n * heads * 128..]
                    .iter()
                    .all(|v| v.to_bits() == 0x7fc5),
            );
            gate.check(
                "gdn.for_rows_scratch_guard",
                n_bytes[fws.bytes as usize..].iter().all(|v| *v == 0xa5),
            );
            gate.compare(
                "gdn.for_rows_core.2048",
                &n_actual[..n * heads * 128],
                &expected,
                1,
                n * 512,
            )?;
            let n_err = n_state
                .iter()
                .zip(&expected_state)
                .map(|(a, b)| (f64::from(*a) - b).abs() / (1.0 + b.abs()))
                .fold(0f64, f64::max);
            gate.check("gdn.for_rows_state", n_err <= bound);
            gate.check(
                "gdn.for_rows_history",
                n_hist
                    .iter()
                    .zip(&hist)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
        }
        println!(
            "HIP_GDN heads={heads} rows={rows} valid={valid} norm_ratio={norm_ratio:e} state_error={error:e} state_bound={bound:e}"
        );
    }
    println!(
        "HIP_GDN_SUMMARY heads={heads} cells={} defects={}",
        gate.cells, gate.defects
    );
    ensure!(gate.defects == 0, "GDN defects={}", gate.defects);
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and FF_DENSE_GPU_WINDOW=granted"]
fn dense_runtime_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    // Capture calls Flash::run via CudaSlice::device_ptr; copy_gate fences upload and s explicitly.
    unsafe {
        ctx.disable_event_tracking();
    }
    #[cfg(feature = "cuda")]
    let arch = crate::backend::setup::DeviceArchitecture::Cuda(
        crate::backend::gpu::cubin::capability(&ctx)?,
    );
    #[cfg(not(feature = "cuda"))]
    let arch = crate::backend::setup::DeviceArchitecture::Hip(ctx.architecture().to_owned());
    let fp16 = arch.fp16_stored_half();
    let s = ctx.new_stream()?;
    let ops = ops::Ops::new(&ctx)?;
    let mut gate = Gate::default();
    #[cfg(feature = "cuda")]
    gate.check(
        "context.event_tracking_disabled_for_capture",
        !ctx.is_managing_stream_synchronization(),
    );
    let c = config()?;
    for stride in [2048, 2560, 6144, 12288, 130560, 129 * 128, 4096 * 128] {
        for prime in [257, 263] {
            ensure!(
                stride % prime != 0,
                "RUNNER_FAIL fixture period divides stride"
            );
        }
    }
    println!(
        "DENSE_HIP_GEOMETRY hidden=[rows,2048] qkv=[rows,2560] kv=[2,capacity,128] periods=257,263 model_layers=42"
    );
    copy_gate(&ctx, &s, &mut gate)?;
    if fp16 {
        println!(
            "SKIP dense_runtime_gpu cells=norm_gate,rope_gate: {arch} uses FP16 half storage; BF16 norm/rope cells require sm80+"
        );
    } else {
        norm_gate(&ctx, &s, &ops, &mut gate)?;
        rope_gate(&s, &ops, &mut gate)?;
    }
    activation_sample(&s, &ops, &mut gate, fp16)?;
    #[cfg(feature = "cuda")]
    attention_gate(&ctx, &s, &c, &mut gate, fp16)?;
    conversion_gate(&ctx, &s, &mut gate)?;
    #[cfg(feature = "rocm")]
    blas_gate(&s, &mut gate)?;
    #[cfg(feature = "rocm")]
    graph_gate(&ctx, &s, &mut gate)?;
    #[cfg(feature = "rocm")]
    {
        if ctx.supports_wmma() {
            attention_gate(&ctx, &s, &c, &mut gate, fp16)?;
            wmma_gate(&s, &mut gate)?;
            fp8_encoding_gate(&ctx, &s, &mut gate)?;
            for layout in [
                crate::numerics::fp8::Fp8ScaleLayout::PerChannel,
                crate::numerics::fp8::Fp8ScaleLayout::Block(
                    crate::numerics::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)?,
                ),
            ] {
                fp8_projection_gate(&ctx, &s, &mut gate, layout)?;
            }
            tcmqa_gate(&ctx, &s, &c, &mut gate)?;
            markov_gate(&ctx, &s, &mut gate)?;
        } else {
            println!("WMMA cells NOT_COVERED arch={}", ctx.device_info()?.arch);
        }
    }
    s.synchronize()?;
    println!(
        "DENSE_RUNTIME_RESULT cells={} defects={} result={}",
        gate.cells,
        gate.defects,
        if gate.defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(gate.defects == 0, "dense runtime defects={}", gate.defects);
    Ok(())
}

#[cfg(feature = "rocm")]
fn fp8_projection_gate(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    gate: &mut Gate,
    layout: crate::numerics::fp8::Fp8ScaleLayout,
) -> Result<()> {
    let module = cubin::module(ctx, "fp8_linear")?;
    let mut shapes = vec![
        (263usize, 257usize, false),
        (512, 2048, false),
        (2048, 512, false),
        (263, 257, true),
    ];
    let kind = if layout == crate::numerics::fp8::Fp8ScaleLayout::PerChannel {
        "channel"
    } else {
        shapes.push((17408, 5120, false));
        "block"
    };
    for (n, k, tiny) in shapes {
        let codes: Vec<u8> = (0..n * k)
            .map(|i| ((i * 17 % 257) % 127) as u8 | (u8::from(i * 29 % 263 > 131) << 7))
            .collect();
        let count = layout.scale_shape(n as u32, k as u32).iter().product();
        let scales: Vec<_> = (0..count)
            .map(|i| {
                if tiny {
                    bf16::from_bits((1 + i * 31 % 263) as u16)
                } else {
                    bf16::from_f32((1 + i * 31 % 263) as f32 / 65536.0)
                }
            })
            .collect();
        let max_rows = if n > 2048 { 3 } else { 33 };
        let input = pattern(max_rows * k, 19);
        let reference = fp8_projection_reference(&codes, &scales, &input, k, layout)?;
        let weights = stream.clone_htod(&codes)?;
        let scale = stream.clone_htod(&scales)?;
        let x = stream.clone_htod(&input)?;
        let wrong: Vec<_> = scales.iter().cycle().skip(1).take(count).copied().collect();
        let wrong_scale = stream.clone_htod(&wrong)?;
        let sentinel = bf16::from_bits(0x7fc1);
        for mode in ["simt", "wmma"] {
            let name = format!("fp8_{kind}_bf16_{mode}");
            let function = module.load_function(&name)?;
            let tiled = name.ends_with("wmma");
            let mut longest = None;
            for rows in [33usize, 16, 1] {
                if rows > max_rows {
                    continue;
                }
                let mut y = stream.clone_htod(&vec![sentinel; rows * n + 16])?;
                let launch = |y: &mut CudaSlice<bf16>, scales: &CudaSlice<bf16>| unsafe {
                    stream
                        .launch_builder(&function)
                        .arg(&weights)
                        .arg(scales)
                        .arg(&x)
                        .arg(y)
                        .arg(&(rows as i32))
                        .arg(&(n as i32))
                        .arg(&(k as i32))
                        .launch(LaunchConfig {
                            grid_dim: if tiled {
                                (n.div_ceil(128) as u32, rows.div_ceil(128) as u32, 1)
                            } else {
                                (n.div_ceil(4) as u32, rows as u32, 1)
                            },
                            block_dim: (if tiled { 256 } else { 128 }, 1, 1),
                            shared_mem_bytes: 0,
                        })
                };
                launch(&mut y, &scale)?;
                let eager = stream.clone_dtoh(&y)?;
                let graph =
                    crate::backend::gpu::testing::capture(stream, || launch(&mut y, &scale))?;
                graph.launch()?;
                let replay = stream.clone_dtoh(&y)?;
                let label = format!("fp8.{kind}.{name}.M{rows}.W[{n},{k}].tiny{tiny}");
                ensure!(
                    eager[..rows * n].iter().all(|v| v.is_finite()),
                    "RUNNER_FAIL {label}: nonfinite output"
                );
                let errors = eager[..rows * n]
                    .iter()
                    .zip(&reference)
                    .filter(|(a, (value, bound))| (f64::from(a.to_f32()) - value).abs() > *bound)
                    .count();
                println!(
                    "FP8_CHANNEL_REFERENCE name={label} elements={} defects={errors} fp64=true",
                    rows * n
                );
                gate.check(&label, errors == 0);
                gate.check(
                    &format!("{label}.graph_identity_guard"),
                    eager
                        .iter()
                        .zip(&replay)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                        && eager[rows * n..]
                            .iter()
                            .all(|v| v.to_bits() == sentinel.to_bits()),
                );
                if let Some(previous) = &longest {
                    let previous: &Vec<bf16> = previous;
                    gate.check(
                        &format!("{label}.batch_position_identity"),
                        eager[..rows * n]
                            .iter()
                            .zip(previous)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    );
                } else {
                    longest = Some(eager[..rows * n].to_vec());
                }
                if rows == 1 {
                    launch(&mut y, &wrong_scale)?;
                    let mutant = stream.clone_dtoh(&y)?;
                    gate.check(
                        &format!("{label}.scale_index_mutant_rejected"),
                        mutant[..n]
                            .iter()
                            .zip(&reference)
                            .any(|(a, (value, bound))| {
                                (f64::from(a.to_f32()) - value).abs() > *bound
                            }),
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "rocm")]
fn fp8_projection_reference(
    codes: &[u8],
    scales: &[bf16],
    input: &[bf16],
    k: usize,
    layout: crate::numerics::fp8::Fp8ScaleLayout,
) -> Result<Vec<(f64, f64)>> {
    ensure!(
        k > 0 && codes.len().is_multiple_of(k) && input.len().is_multiple_of(k),
        "RUNNER_FAIL FP8 reference extents"
    );
    let n = codes.len() / k;
    let shape = layout.scale_shape(n as u32, k as u32);
    ensure!(scales.len() == shape[0] * shape[1], "FP8 reference scales");
    let mut reference = Vec::with_capacity(input.len() / k * n);
    let nu = (k + 6) as f64 * 2f64.powi(-24);
    for x in input.chunks_exact(k) {
        for (i, row) in codes.chunks_exact(k).enumerate() {
            let (value, absolute) =
                row.iter()
                    .zip(x)
                    .enumerate()
                    .fold((0.0f64, 0.0f64), |a, (j, (&w, x))| {
                        let index = match layout {
                            crate::numerics::fp8::Fp8ScaleLayout::PerChannel => i,
                            crate::numerics::fp8::Fp8ScaleLayout::Block(block) => {
                                let [bn, bk] = block.block();
                                i / bn as usize * shape[1] + j / bk as usize
                            }
                        };
                        let scale = scales[index];
                        let product =
                            f64::from(crate::numerics::fp8::effective_weight(w, scale).to_f32())
                                * f64::from(x.to_f32());
                        (a.0 + product, a.1 + product.abs())
                    });
            let bound = value.abs() / 256.0 + (nu / (1.0 - nu)) * absolute + 2f64.powi(-134);
            reference.push((value, bound));
        }
    }
    Ok(reference)
}

#[test]
#[cfg(feature = "rocm")]
#[ignore = "requires GPU lease, FF_MODEL published per-channel FP8 checkpoint and FF_DENSE_CAPTURE_DIR"]
fn fp8_published_expert_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let path = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL required")?);
    let spec = crate::model_spec::ModelSpec::read(&path)?;
    let moe = spec.moe.context("RUNNER_FAIL expert geometry missing")?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::MiniCpmV47
            && spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
            && spec.hidden == 2048
            && moe.expert_intermediate == 512
            && moe.experts == 256
            && moe.experts_per_tok == 8,
        "RUNNER_FAIL published MiniCPM per-channel geometry"
    );
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&path)?;
    mapped.typed_headers()?;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    {
        let arch = crate::backend::setup::DeviceArchitecture::Cuda(
            crate::backend::gpu::cubin::capability(&ctx)?,
        );
        ensure!(
            !arch.fp16_stored_half(),
            "fp8_published_expert_gpu requires native BF16 (sm80+); {arch} uses FP16 half storage"
        );
    }
    ctx.require_wmma()?;
    let s = ctx.new_stream()?;
    let act = cubin::module(&ctx, "act")?.load_function("silu_mul_split")?;
    let mut weights = Vec::new();
    for (role, n, k) in [
        ("gate", 512usize, 2048usize),
        ("up", 512, 2048),
        ("down", 2048, 512),
    ] {
        let name = format!("model.language_model.layers.0.mlp.experts.0.{role}_proj.weight");
        let scale_name = format!("{name}_scale");
        let w = mapped.tensor(&name)?;
        let scale = mapped.tensor(&scale_name)?;
        ensure!(
            w.dtype() == safetensors::Dtype::F8_E4M3
                && w.shape() == [n, k]
                && scale.dtype() == safetensors::Dtype::BF16
                && scale.shape() == [n, 1],
            "RUNNER_FAIL native FP8 projection layout {name}"
        );
        let host_scale = scale
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| bf16::from_bits(u16::from_le_bytes(b)))
            .collect::<Vec<_>>();
        ensure!(
            w.data().iter().all(|v| v & 127 != 127)
                && host_scale.iter().all(|v| v.is_finite() && *v > bf16::ZERO),
            "RUNNER_FAIL nonfinite published projection {name}"
        );
        weights.push((
            w.data(),
            host_scale.clone(),
            s.clone_htod(w.data())?,
            s.clone_htod(&host_scale)?,
        ));
    }
    let device_weight_bytes: usize = weights.iter().map(|w| w.2.len() + 2 * w.3.len()).sum();
    ensure!(
        device_weight_bytes == 3 * 512 * 2048 + 2 * (512 + 512 + 2048),
        "RUNNER_FAIL native storage footprint"
    );
    let channel_ops = linear::Fp8Ops::new(&ctx)?;
    let mut gate = Gate::default();
    let sentinel = bf16::from_bits(0x7fc1);
    for name in ["bound_channel", "bound_channel_invariant"] {
        let mut longest = None;
        for rows in [33usize, 16, 1] {
            let host_input = pattern(rows * 2048, 23);
            let original = s.clone_htod(&host_input)?;
            let mut input = s.alloc_zeros::<bf16>(rows * 2048)?;
            let g = s.clone_htod(&vec![sentinel; rows * 512 + 16])?;
            let u = s.clone_htod(&vec![sentinel; rows * 512 + 16])?;
            let mut hidden = s.clone_htod(&vec![sentinel; rows * 512 + 16])?;
            let mut hidden_before_quantize = s.alloc_zeros::<bf16>(rows * 512)?;
            let output = s.clone_htod(&vec![sentinel; rows * 2048 + 16])?;
            let input_view = contracts::view(&input, &s, 0, [rows as u32, 2048], [2048, 1])?;
            let hidden_view = contracts::view(&hidden, &s, 0, [rows as u32, 512], [512, 1])?;
            let bind = |stage: usize, x, y, n: u32, k: u32| {
                channel_ops.bind_native(
                    linear::LinearWeightRef::Fp8 {
                        codes: contracts::view(
                            &weights[stage].2,
                            &s,
                            0,
                            [n, k],
                            [u64::from(k), 1],
                        )?,
                        scale: crate::backend::gpu::ops::linear::Fp8ScaleRef::Bf16(
                            contracts::view(&weights[stage].3, &s, 0, [n, 1], [1, 1])?,
                        ),
                        layout: crate::numerics::fp8::Fp8ScaleLayout::PerChannel,
                    },
                    x,
                    &contracts::TensorMut(contracts::view(
                        y,
                        &s,
                        0,
                        [rows as u32, n],
                        [u64::from(n), 1],
                    )?),
                    name == "bound_channel_invariant",
                )
            };
            let bound = [
                bind(0, input_view, &g, 512, 2048)?,
                bind(1, input_view, &u, 512, 2048)?,
                bind(2, hidden_view, &output, 2048, 512)?,
            ];
            let mut run = || -> Result<()> {
                s.memcpy_dtod(&original, &mut input)?;
                channel_ops.fake_quant(&s, &mut contracts::TensorMut(input_view), None)?;
                bound[0].run(&s)?;
                bound[1].run(&s)?;
                let act_cfg = ops::silu_mul_split_grid(
                    rows * 512,
                    g.device_ptr(&s).0,
                    u.device_ptr(&s).0,
                    hidden.device_ptr(&s).0,
                )?;
                unsafe {
                    s.launch_builder(&act)
                        .arg(&g)
                        .arg(&u)
                        .arg(&mut hidden)
                        .arg(&((rows * 512) as i32))
                        .arg(&0i32)
                        .launch(act_cfg)?;
                }
                s.memcpy_dtod(&hidden.slice(..rows * 512), &mut hidden_before_quantize)?;
                channel_ops.fake_quant(&s, &mut contracts::TensorMut(hidden_view), None)?;
                bound[2].run(&s)
            };
            run()?;
            let graph = crate::backend::gpu::testing::capture(&s, run)?;
            let eager = [&input, &g, &u, &hidden, &output, &hidden_before_quantize]
                .map(|v| s.clone_dtoh(v))
                .into_iter()
                .collect::<Result<Vec<_>>>()?;
            let label = format!("fp8.expert0.{name}.M{rows}");
            for repeat in 0..2 {
                graph.launch()?;
                for (buffer, expected) in
                    [&input, &g, &u, &hidden, &output, &hidden_before_quantize]
                        .into_iter()
                        .zip(&eager)
                {
                    let actual = s.clone_dtoh(buffer)?;
                    gate.check(
                        &format!("{label}.graph{repeat}"),
                        actual
                            .iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    );
                }
            }
            for (stage, input_index, output_index, k) in
                [(0, 0, 1, 2048), (1, 0, 2, 2048), (2, 3, 4, 512)]
            {
                let reference = fp8_projection_reference(
                    weights[stage].0,
                    &weights[stage].1,
                    &eager[input_index][..rows * k],
                    k,
                    crate::numerics::fp8::Fp8ScaleLayout::PerChannel,
                )?;
                let actual = &eager[output_index][..reference.len()];
                ensure!(
                    actual.iter().all(|v| v.is_finite()),
                    "RUNNER_FAIL {label} nonfinite stage{stage}"
                );
                let errors = actual
                    .iter()
                    .zip(&reference)
                    .filter(|(a, (value, bound))| (f64::from(a.to_f32()) - value).abs() > *bound)
                    .count();
                let first = actual
                    .iter()
                    .zip(&reference)
                    .enumerate()
                    .find(|(_, (a, (v, b)))| (f64::from(a.to_f32()) - v).abs() > *b);
                if let Some((index, (value, (expected, bound)))) = first {
                    println!(
                        "FP8_EXPERT_ERROR name={label}.stage{stage} count={errors} first={index} actual={} expected={expected:e} bound={bound:e}",
                        value.to_f32()
                    );
                }
                gate.check(&format!("{label}.stage{stage}.fp64"), errors == 0);
            }
            let activated = eager[1][..rows * 512]
                .iter()
                .zip(&eager[2])
                .map(|(g, u)| {
                    let v = g.to_f32();
                    let silu = bf16::from_f32(v / (1.0 + (-v).exp()));
                    bf16::from_f32(silu.to_f32() * u.to_f32())
                })
                .collect::<Vec<_>>();
            gate.compare(&format!("{label}.swiglu"), &eager[5], &activated, 2, 1)?;
            for (which, before, after, width) in [
                ("input", host_input, &eager[0], 2048usize),
                ("down", eager[5].clone(), &eager[3], 512),
            ] {
                let reference = before
                    .chunks_exact(width)
                    .map(crate::numerics::fp8::fake_quant_reference)
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flat_map(|(_, _, v)| v)
                    .collect::<Vec<_>>();
                gate.check(
                    &format!("{label}.quantize.{which}.bits"),
                    reference.len() == rows * width
                        && reference
                            .iter()
                            .zip(after)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                );
            }
            gate.check(
                &format!("{label}.guards"),
                [(1, 512), (2, 512), (3, 512), (4, 2048)]
                    .iter()
                    .all(|&(i, width)| {
                        eager[i][rows * width..]
                            .iter()
                            .all(|v| v.to_bits() == sentinel.to_bits())
                    }),
            );
            if let Some(previous) = &longest {
                let previous: &Vec<bf16> = previous;
                gate.check(
                    &format!("{label}.batch_identity"),
                    eager[4][..rows * 2048]
                        .iter()
                        .zip(previous)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                );
            } else {
                longest = Some(eager[4][..rows * 2048].to_vec());
            }
        }
    }
    println!(
        "FP8_PUBLISHED_EXPERT cells={} defects={} native_weight_bytes={device_weight_bytes} gpu_weight_materialization_bytes=0",
        gate.cells, gate.defects
    );
    ensure!(
        gate.defects == 0,
        "published expert defects={}",
        gate.defects
    );
    Ok(())
}

#[cfg(feature = "rocm")]
fn fp8_encoding_gate(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    gate: &mut Gate,
) -> Result<()> {
    let module = cubin::module(ctx, "fp8_linear")?;
    let decode = module.load_function("fp8_dequant_bf16_per_channel")?;
    let codes = stream.clone_htod(&(0..=255u8).collect::<Vec<_>>())?;
    let scales = stream.clone_htod(&vec![bf16::ONE; 256])?;
    let mut decoded = stream.alloc_zeros::<bf16>(256)?;
    unsafe {
        stream
            .launch_builder(&decode)
            .arg(&codes)
            .arg(&scales)
            .arg(&mut decoded)
            .arg(&256i32)
            .arg(&1i32)
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let actual = stream.clone_dtoh(&decoded)?;
    for (code, value) in actual.into_iter().enumerate() {
        let expected = bf16::from_f32(crate::numerics::fp8::decode_e4m3(code as u8));
        let equal = if expected.is_nan() {
            value.is_nan() && value.is_sign_negative() == expected.is_sign_negative()
        } else {
            value.to_bits() == expected.to_bits()
        };
        gate.check(&format!("fp8.decode.code{code:02x}"), equal);
    }

    let width = 269usize;
    let mut values = vec![bf16::ZERO; 4 * width];
    for code in 0..126u8 {
        let midpoint = 0.5
            * (crate::numerics::fp8::decode_e4m3(code)
                + crate::numerics::fp8::decode_e4m3(code + 1));
        values[2 * usize::from(code)] = bf16::from_f32(midpoint);
        values[2 * usize::from(code) + 1] = bf16::from_f32(-midpoint);
    }
    values[252] = bf16::from_f32(448.0);
    values[253] = bf16::from_f32(-448.0);
    values[254] = bf16::NEG_ZERO;
    for i in 0..width {
        values[2 * width + i] = bf16::from_bits(1 + (i % 127) as u16);
        values[3 * width + i] = bf16::from_f32(
            (((i * 17) % 257) as f32 - 128.0) / 256.0 + (((i * 29) % 263) as f32 - 131.0) / 512.0,
        );
    }
    let expected = values
        .chunks_exact(width)
        .map(crate::numerics::fp8::fake_quant_reference)
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .flat_map(|(_, _, row)| row)
        .collect::<Vec<_>>();
    let mut input = stream.clone_htod(&values)?;
    let quantize = module.load_function("e4m3_fake_quant_bf16")?;
    unsafe {
        stream
            .launch_builder(&quantize)
            .arg(&mut input)
            .arg(&4i32)
            .arg(&(width as i32))
            .arg(&0u64)
            .arg(&0u32)
            .arg(&4u32)
            .launch(LaunchConfig {
                grid_dim: (4, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let actual = stream.clone_dtoh(&input)?;
    for row in 0..4 {
        let range = row * width..(row + 1) * width;
        gate.check(
            &format!("fp8.quantize.row{row}.rne_zero_subnormal"),
            actual[range.clone()]
                .iter()
                .zip(&expected[range])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
    }
    Ok(())
}

#[cfg(feature = "rocm")]
fn graph_gate(ctx: &Arc<CudaContext>, s: &Arc<CudaStream>, gate: &mut Gate) -> Result<()> {
    use crate::backend::setup::LinearShape;
    let shape = LinearShape {
        rows: 3,
        input: 259,
        output: 32,
    };
    let blas = blas::Blas::new(s.clone())?;
    let bias = Arc::new(s.clone_htod(&pattern(32, 17))?);
    blas.prepare_choice(shape, Some(bias.clone()), None)?;
    let weight = s.clone_htod(&pattern(32 * 259, 3))?;
    let input = s.clone_htod(&pattern(3 * 259, 7))?;
    let norm_weight = s.clone_htod(&pattern(32, 11))?;
    let mut linear = s.alloc_zeros::<bf16>(96)?;
    let mut output = s.alloc_zeros::<bf16>(96)?;
    let norm = cubin::module(ctx, "norm")?.load_function("rms_norm")?;
    let mut run = || -> Result<()> {
        blas.linear_with_bias(shape, Some(&bias), &weight, &input, &mut linear)?;
        unsafe {
            s.launch_builder(&norm)
                .arg(&linear)
                .arg(&norm_weight)
                .arg(&mut output)
                .arg(&3i32)
                .arg(&32i32)
                .arg(&1e-6f32)
                .launch(ops::grid(3, 256))?;
        }
        Ok(())
    };
    run()?;
    let capture = s.begin_capture()?;
    run()?;
    let graph = capture.finish()?;
    let expected = s.clone_dtoh(&output)?;
    ensure!(
        expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.to_f32() != 0.0),
        "RUNNER_FAIL graph reference"
    );
    drop((blas, bias, weight, input, norm_weight, linear, norm));
    graph.upload()?;
    for repeat in 0..3 {
        s.memset_zeros(&mut output)?;
        gate.check(
            "graph.missing_launch_control_rejected",
            s.clone_dtoh(&output)? != expected,
        );
        graph.launch()?;
        gate.check(
            &format!("graph.retained_library_module_allocations.{repeat}"),
            s.clone_dtoh(&output)? == expected,
        );
    }
    let other = ctx.new_stream()?;
    gate.check(
        "graph.retained_allocation_handoff_rejected",
        output.handoff(&other).is_err(),
    );
    drop(graph);
    output.handoff(&other)?;
    gate.check(
        "graph.destroy_releases_allocation",
        other.clone_dtoh(&output)? == expected,
    );
    output.handoff(s)?;
    let capture = s.begin_capture()?;
    gate.check(
        "graph.capture_allocation_rejected",
        s.alloc_zeros::<u32>(1).is_err(),
    );
    gate.check(
        "graph.capture_htod_rejected",
        s.memcpy_htod(&expected, &mut output).is_err(),
    );
    gate.check(
        "graph.capture_dtoh_rejected",
        s.clone_dtoh(&output).is_err(),
    );
    s.memset_zeros(&mut output)?;
    drop(capture);
    gate.check(
        "graph.aborted_capture_not_executed",
        s.clone_dtoh(&output)? == expected,
    );
    let capture = s.begin_capture()?;
    s.memset_zeros(&mut output)?;
    let graph = capture.finish()?;
    graph.launch()?;
    gate.check(
        "graph.capture_after_abort",
        s.clone_dtoh(&output)?.iter().all(|v| v.to_bits() == 0),
    );
    Ok(())
}

mod ops_gates;

mod attention;

mod bf16_rounding;
use ops_gates::*;
