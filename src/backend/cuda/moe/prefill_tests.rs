//! CPU gates for the MoE prefill op (scratch sizing, problem grouping) and
//! the frozen GPU gate. The GPU test is ignored by default and runs only
//! under an acknowledged window with --include-ignored --test-threads=1.
use super::combine::{
    CombineOps, MoeCombine, MoeCombineResidual, MoeCombineRouted, MoeJoinRouted,
    MoeJoinRoutedResidual,
};
use super::prefill::{
    GEMM1_PTR_WORDS, GEMM2_PTR_WORDS, MAX_EXPERTS, MoePrefill, MoePrefillContribute,
    MoePrefillFinish, PrefillOps, d2h_window_words, group_runs, prefill_layout,
    prefill_scratch_bytes, prefill_scratch_bytes_mixed, prefill_scratch_bytes_mixed_with_boundary,
    problem_order, read_count_window,
};
use super::reference::{self, Combine, MoeDims, MoeFixture};
use super::testing;
use crate::backend::cuda::contracts::{Scratch, TensorMut};
use crate::backend::cuda::cubin;
use crate::backend::cuda::ops::grid;
use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use anyhow::{Context, Result};
use half::bf16;
use std::sync::Arc;

fn up256(n: u64) -> u64 {
    n.div_ceil(256) * 256
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA sm_80+, include the sm_86 cubin for the live-band path on Ada"]
fn w8a16_live_bands_gpu() -> Result<()> {
    use crate::backend::gpu::{DevicePtrMut, LaunchConfig};
    use cudarc::nvrtc::Ptx;

    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let arch = cubin::capability(&d.ctx)?;
    anyhow::ensure!(arch >= 80, "BF16 W8A16 tensor-core gate requires sm_80+");
    let mut arches = vec![arch];
    if arch == 89 {
        arches.push(86);
    }
    let guard = bf16::from_bits(0x7fc1);
    for sm in arches {
        let bytes = cubin::bytes("moe_prefill", sm)
            .with_context(|| format!("missing sm_{sm} prefill cubin"))?;
        let module = d.ctx.load_module(Ptx::from_binary(bytes.to_vec()))?;
        let kernel = module.load_function("moe_gemm_w8a16")?;
        for (columns, inner) in [(1024usize, 2048usize), (2048, 512)] {
            let weight_bytes = columns * inner;
            let mut codes = vec![0u8; weight_bytes];
            let coordinate = |c: usize| (17 * c + 13) % inner;
            for c in 0..columns {
                codes[c * inner + coordinate(c)] = 0x38;
            }
            for _ in 0..columns {
                codes.extend_from_slice(&bf16::ONE.to_bits().to_ne_bytes());
            }
            let weights = s.clone_htod(&codes)?;
            for rows in [16usize, 17, 24, 25, 32, 33, 40, 41, 48, 49, 56, 57, 64, 65] {
                let value = |r: usize, k: usize| {
                    let v = if r + 1 == rows {
                        1 + (k % 13) as i32
                    } else {
                        ((r * 3 + k * 5) % 29) as i32 - 14
                    };
                    bf16::from_f32(v as f32)
                };
                let input: Vec<_> = (0..rows * inner)
                    .map(|i| value(i / inner, i % inner))
                    .collect();
                let x = s.clone_htod(&input)?;
                let extent = rows * columns;
                let padded = rows.next_multiple_of(64) * columns;
                let mut output = s.clone_htod(&vec![guard; padded + 32])?;
                {
                    let (output_ptr, _output_use) = output.device_ptr_mut(s);
                    let (weight_ptr, _weight_use) = weights.device_ptr(s);
                    let (x_ptr, _x_use) = x.device_ptr(s);
                    let ptrs = s.clone_htod(&[weight_ptr, x_ptr, output_ptr + 32, rows as u64])?;
                    // SAFETY: each problem spans its declared dense shape and its guarded output is 16-byte aligned.
                    unsafe {
                        s.launch_builder(&kernel)
                            .arg(&ptrs)
                            .arg(&1i32)
                            .arg(&1i32)
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .arg(&(weight_bytes as u64))
                            .launch(LaunchConfig {
                                grid_dim: (
                                    columns.div_ceil(128) as u32,
                                    rows.div_ceil(64) as u32,
                                    1,
                                ),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                let observed = s.clone_dtoh(&output)?;
                anyhow::ensure!(
                    observed[..16]
                        .iter()
                        .chain(&observed[16 + extent..])
                        .all(|v| v.to_bits() == guard.to_bits()),
                    "sm_{sm} rows={rows} {columns}x{inner} guard changed"
                );
                for (i, v) in observed[16..16 + extent].iter().enumerate() {
                    let expected = value(i / columns, coordinate(i % columns));
                    anyhow::ensure!(
                        v.to_bits() == expected.to_bits(),
                        "sm_{sm} rows={rows} {columns}x{inner} element={i} observed={v} expected={expected}"
                    );
                }
            }
        }
        eprintln!(
            "PASS sm_{sm} W8A16 both projections at fourteen live-row boundaries with last-row signal and output guards"
        );
    }
    Ok(())
}

#[test]
fn scratch_sizing_matches_region_math() {
    for (rows, contribute_rows, top_k, experts, hidden, inter) in [
        (2usize, 2usize, 2usize, 4usize, 8usize, 4usize),
        (37, 37, 8, 256, 2048, 512),
        (256, 16352, 8, 256, 2048, 512),
        (4096, 4096, 8, 256, 2048, 512),
    ] {
        let assignments = rows * top_k;
        let contribute_assignments = contribute_rows * top_k;
        let metadata = [
            experts * 4,
            4,
            (experts + 1) * 4,
            experts * 4,
            contribute_assignments * 4,
            assignments * 4,
        ];
        let metadata: u64 = metadata.into_iter().map(|bytes| up256(bytes as u64)).sum();
        let routed = up256((2 * assignments * hidden.max(inter)) as u64)
            + up256((assignments * (4 * inter).max(2 * hidden)) as u64);
        let shared: u64 = [
            rows * 4 * inter,
            rows * 2 * inter,
            rows * 2 * hidden,
            rows * 2,
        ]
        .into_iter()
        .map(|bytes| up256(bytes as u64))
        .sum();
        let expected = metadata + routed.max(shared);
        let got = prefill_scratch_bytes(rows, contribute_rows, top_k, experts, hidden, inter, None)
            .unwrap();
        assert_eq!(
            got, expected,
            "rows={rows} contribute_rows={contribute_rows} top_k={top_k}"
        );
        assert_eq!(got % 256, 0);
        let layout =
            prefill_layout(rows, contribute_rows, top_k, experts, hidden, inter, None).unwrap();
        assert_eq!(layout.act, metadata);
        assert_eq!(layout.h1, layout.y_perm);
    }
    for (rows, expected) in [(16, 1_053_184), (64, 4_201_984)] {
        assert_eq!(
            prefill_scratch_bytes(rows, rows, 8, 256, 2048, 512, None).unwrap(),
            expected
        );
    }
    // Production scratch includes 8192 compact-index bytes at 256 active rows.
    assert_eq!(
        prefill_scratch_bytes(256, 2144, 8, 256, 2048, 512, None).unwrap(),
        16_857_600
    );
    assert_eq!(
        prefill_scratch_bytes(256, 16352, 8, 256, 2048, 512, None).unwrap(),
        17_312_256
    );
    assert!(prefill_scratch_bytes(256, 16352, 8, 256, 2048, 512, None).unwrap() <= 33_312_768);
    assert_eq!(
        prefill_scratch_bytes(4096, 4096, 8, 256, 2048, 512, None).unwrap(),
        268_701_184
    );
    assert!(
        prefill_scratch_bytes(4096, 4096, 8, 256, 2048, 512, None).unwrap()
            > prefill_scratch_bytes(512, 512, 8, 256, 2048, 512, None).unwrap()
    );
    use crate::{
        experts::catalogue::{ExpertGeometry, ExpertLayout},
        model_spec::ExpertFormat,
    };
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let native = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry).unwrap();
    let wave = ExpertLayout::new(ExpertFormat::Bf16, &geometry).unwrap();
    assert_eq!(native.slot_bytes(), 3_151_872);
    assert_eq!(wave.slot_bytes(), 6_291_456);
    for rows in [1usize, 2, 37, 4096] {
        let baseline = prefill_scratch_bytes(rows, rows, 8, 256, 2048, 512, None).unwrap();
        let got = prefill_scratch_bytes(rows, rows, 8, 256, 2048, 512, native.fp8_slot()).unwrap();
        assert_eq!(got, baseline);
    }
    for (hidden, intermediate, supported) in [
        (64, 128, false),
        (192, 128, false),
        (128, 96, false),
        (128, 64, true),
        (384, 192, true),
    ] {
        let geometry = ExpertGeometry {
            hidden,
            intermediate,
            ..geometry
        };
        let native = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry).unwrap();
        let scratch = prefill_scratch_bytes(
            37,
            37,
            8,
            256,
            hidden as usize,
            intermediate as usize,
            native.fp8_slot(),
        );
        assert_eq!(scratch.is_ok(), supported, "native geometry {geometry:?}");
    }
    assert!(
        prefill_scratch_bytes(usize::MAX, usize::MAX, 2, 256, 2048, 512, native.fp8_slot())
            .is_err()
    );
    assert!(prefill_scratch_bytes(1, 1, 1, 256, usize::MAX, 512, native.fp8_slot()).is_err());
    let mut wrong = native.fp8_slot().unwrap().clone();
    wrong.up.start += 16;
    assert!(prefill_scratch_bytes(37, 37, 8, 256, 2048, 512, Some(&wrong)).is_err());
}

#[test]
#[ignore = "GPU window and FF_MINICPM_REFERENCE_DIR required"]
fn fp8_prefill_gpu() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("FF_MINICPM_REFERENCE_DIR missing")?,
    );
    let bytes = std::fs::read(root.join("expert_l0e0_dequant.safetensors"))?;
    let anchor = safetensors::SafeTensors::deserialize(&bytes)?;
    compare_prefill_projections(Some(&anchor))
}

#[test]
#[ignore = "requires a CUDA or HIP device"]
fn fp8_prefill_scratch_gpu() -> Result<()> {
    compare_prefill_projections(None)
}

fn compare_prefill_projections(anchor: Option<&safetensors::SafeTensors<'_>>) -> Result<()> {
    use crate::{
        experts::catalogue::{ExpertGeometry, ExpertLayout},
        model_spec::ExpertFormat,
    };
    use anyhow::{Context, ensure};
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id":[248044,248046]}),
    )?;
    let production = ExpertGeometry::from_model(&model)?;
    let (experts, top_k, hidden, inter) = (
        16usize,
        production.top_k as usize,
        production.hidden as usize,
        production.intermediate as usize,
    );
    let geometry = ExpertGeometry {
        experts: experts as u32,
        ..production
    };
    let native_layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let slot = native_layout
        .fp8_slot()
        .context("native FP8 descriptor missing")?;
    let mut fx = reference::fixture(MoeDims::new(257, experts, top_k, hidden, inter), 47);
    let mut native = vec![0u8; native_layout.slot_bytes() as usize * experts];
    for (op, n, k, code_range, scale_range) in [
        ("gate", inter, hidden, &slot.gate, &slot.gate_scale),
        ("up", inter, hidden, &slot.up, &slot.up_scale),
        ("down", hidden, inter, &slot.down, &slot.down_scale),
    ] {
        let (codes, scales, reference_words) = if let Some(anchor) = anchor {
            let code = anchor.tensor(&format!("{op}_proj.weight_fp8"))?;
            let scale = anchor.tensor(&format!("{op}_proj.weight_scale"))?;
            let want = anchor.tensor(op)?;
            ensure!(
                code.dtype() == safetensors::Dtype::F8_E4M3
                    && code.shape() == [n, k]
                    && scale.dtype() == safetensors::Dtype::BF16
                    && scale.shape() == [n, 1]
                    && want.dtype() == safetensors::Dtype::BF16
                    && want.shape() == [n, k],
                "invalid real expert anchor {op}"
            );
            (
                code.data().to_vec(),
                scale.data().to_vec(),
                Some(want.data().to_vec()),
            )
        } else {
            let mut codes = vec![0u8; n * k];
            for row in 0..n {
                for j in 0..5 {
                    codes[row * k + (row * 37 + j * 53 + op.len()) % k] =
                        [0x38, 0xb0, 0x30, 0x28, 0xa0][j];
                }
            }
            let scales = (0..n)
                .flat_map(|row| bf16::from_f32(if row % 3 == 0 { 0.5 } else { 0.25 }).to_le_bytes())
                .collect();
            (codes, scales, None)
        };
        for e in 0..experts {
            let base = e * native_layout.slot_bytes() as usize;
            for row in 0..n {
                for col in 0..k {
                    native[base + code_range.start as usize + row * k + col] =
                        codes[row * k + (col + e * 37) % k];
                }
            }
            for (row, value) in scales.as_chunks::<2>().0.iter().enumerate() {
                let scale = bf16::from_f32(
                    bf16::from_le_bytes(*value).to_f32() * (1.0 + ((e * 3) % 7) as f32 / 16.0),
                );
                let at = base + scale_range.start as usize + row * 2;
                native[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                for col in 0..k {
                    let code = native[base + code_range.start as usize + row * k + col];
                    let value = crate::fp8::effective_weight(code, scale);
                    ensure!(value.is_finite(), "nonfinite effective expert weight");
                    if e == 0
                        && let Some(want) = &reference_words
                    {
                        let at = (row * k + col) * 2;
                        ensure!(
                            value.to_le_bytes() == want[at..at + 2],
                            "real expert scalar anchor mismatch"
                        );
                    }
                    if op == "down" {
                        fx.down[(e * hidden + row) * inter + col] = value;
                    } else {
                        let offset = usize::from(op == "up") * inter;
                        fx.gate_up[(e * 2 * inter + offset + row) * hidden + col] = value;
                    }
                }
            }
        }
    }
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, ExpertFormat::Fp8W8a16)?;
    let native_buf = s.clone_htod(&native)?;
    let native_base = native_buf.device_ptr(s).0;
    let addresses = (0..experts)
        .map(|e| native_base + e as u64 * native_layout.slot_bytes())
        .collect::<Vec<_>>();
    let fp8_slots = device_slots(
        s,
        addresses.clone(),
        addresses,
        vec![1; experts],
        vec![1; experts],
    )?;
    let gu = s.clone_htod(&fx.gate_up)?;
    let dn = s.clone_htod(&fx.down)?;
    let bf16_slots = device_slots(
        s,
        (0..experts)
            .map(|e| gu.device_ptr(s).0 + (e * 2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts)
            .map(|e| dn.device_ptr(s).0 + (e * hidden * inter * 2) as u64)
            .collect(),
        vec![1; experts],
        vec![1; experts],
    )?;
    let shared = SharedBufs {
        sg: s.clone_htod(&fx.shared_gate)?,
        su: s.clone_htod(&fx.shared_up)?,
        sd: s.clone_htod(&fx.shared_down)?,
        seg: s.clone_htod(&fx.shared_expert_gate)?,
    };
    let mut ops = ops;
    let mut defects = 0;
    for (rows, arithmetic) in [1usize, 17, 37, 129, 257]
        .into_iter()
        .flat_map(|rows| (0..3).map(move |arithmetic| (rows, arithmetic)))
    {
        let cpu_arithmetic = (0..experts)
            .map(|e| arithmetic == 2 || (arithmetic == 1 && e % 3 == 1))
            .collect::<Vec<_>>();
        let layout = prefill_layout(rows, rows, top_k, experts, hidden, inter, Some(slot))?;
        let scratch_bytes =
            prefill_scratch_bytes(rows, rows, top_k, experts, hidden, inter, Some(slot))?;
        let scratch_buf = s.clone_htod(&vec![0xa5u8; scratch_bytes as usize + 256])?;
        let scratch = Scratch {
            ptr: scratch_buf.device_ptr(s).0,
            bytes: scratch_bytes,
        };
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let bufs = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &vec![1; rows * top_k],
            &weights,
            &vec![1; rows * top_k],
        )?;
        let reference = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        let mut reference_input =
            contribute_input(s, &fx, rows, &bufs, &bf16_slots, &shared, &reference)?;
        reference_input.cpu_arithmetic = &cpu_arithmetic;
        ops.gate_up_snapshot = Some(s.alloc_zeros(rows * top_k * 4 * inter)?);
        ops.prefill_contribute(s, reference_input, &scratch)?;
        let expected = s.clone_dtoh(&reference.contributions)?;
        let canonical = || -> Result<Vec<u8>> {
            ensure!(
                s.clone_dtoh(&scratch_buf.slice(scratch_bytes as usize..))?
                    .iter()
                    .all(|&v| v == 0xa5),
                "FP8 scratch tail changed"
            );
            let assignments = rows * top_k;
            let positions = s.clone_dtoh(
                &scratch_buf
                    .slice(layout.pos_of as usize..layout.pos_of as usize + assignments * 4),
            )?;
            let gate_up = s.clone_dtoh(
                ops.gate_up_snapshot
                    .as_ref()
                    .context("missing first projection snapshot")?,
            )?;
            let down = s.clone_dtoh(&scratch_buf.slice(
                layout.y_perm as usize..layout.y_perm as usize + assignments * hidden * 2,
            ))?;
            let mut ordered = Vec::with_capacity(gate_up.len() + down.len());
            for bytes in positions.as_chunks::<4>().0 {
                let position = u32::from_le_bytes(*bytes) as usize;
                ensure!(position < assignments, "prefill gate segment position");
                ordered
                    .extend_from_slice(&gate_up[position * 4 * inter..(position + 1) * 4 * inter]);
                ordered
                    .extend_from_slice(&down[position * 2 * hidden..(position + 1) * 2 * hidden]);
            }
            Ok(ordered)
        };
        let expected_gemms = canonical()?;
        let candidate = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        let mut input = contribute_input(s, &fx, rows, &bufs, &fp8_slots, &shared, &candidate)?;
        input.fp8_slot = Some(slot);
        input.cpu_arithmetic = &cpu_arithmetic;
        d.finish_upload()?;
        ops.prefill_contribute(s, input, &scratch)?;
        let actual = s.clone_dtoh(&candidate.contributions)?;
        ensure!(
            actual.iter().all(|v| v.is_finite()),
            "nonfinite FP8 prefill contribution"
        );
        let output_bad = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let actual_gemms = canonical()?;
        let gemm_bad = actual_gemms
            .iter()
            .zip(&expected_gemms)
            .filter(|(a, b)| a != b)
            .count();
        if let Some(first) = actual_gemms
            .as_chunks::<2>()
            .0
            .iter()
            .zip(expected_gemms.as_chunks::<2>().0)
            .position(|(a, b)| a != b)
        {
            let assignment = first / (2 * inter + hidden);
            let column = first % (2 * inter + hidden);
            let actual = bf16::from_le_bytes(actual_gemms[2 * first..2 * first + 2].try_into()?);
            let expected =
                bf16::from_le_bytes(expected_gemms[2 * first..2 * first + 2].try_into()?);
            if column < 2 * inter {
                let row = assignment / top_k;
                let expert = ids[assignment] as usize;
                let weight = &fx.gate_up[(expert * 2 * inter + column) * hidden..][..hidden];
                let input = &fx.x[row * hidden..][..hidden];
                let exact = weight
                    .iter()
                    .zip(input)
                    .map(|(w, x)| w.to_f64() * x.to_f64())
                    .sum::<f64>();
                eprintln!(
                    "FP8_GEMM_DIAGNOSTIC assignment={assignment} expert={expert} column={column} actual={actual:e} library={expected:e} fp64={exact:e}"
                );
            }
        }
        let done_bad = s
            .clone_dtoh(&candidate.done)?
            .iter()
            .filter(|&&v| v != 1)
            .count();
        #[cfg(feature = "cuda")]
        let bad = output_bad + gemm_bad + done_bad;
        #[cfg(feature = "rocm")]
        let bad = {
            let positions = s.clone_dtoh(
                &scratch_buf
                    .slice(layout.pos_of as usize..layout.pos_of as usize + rows * top_k * 4),
            )?;
            let activation = s.clone_dtoh(
                &scratch_buf
                    .slice(layout.act as usize..layout.act as usize + rows * top_k * inter * 2),
            )?;
            let activation = activation
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b))
                .collect::<Vec<_>>();
            let mut ordered = Vec::with_capacity(activation.len());
            for position in positions.as_chunks::<4>().0 {
                let p = u32::from_le_bytes(*position) as usize;
                ordered.extend_from_slice(&activation[p * inter..(p + 1) * inter]);
            }
            hip_fp8_prefill_reference(&fx, &ids, &weights, &actual_gemms, &ordered, &actual)?
                + done_bad
                + if arithmetic == 2 {
                    output_bad + gemm_bad
                } else {
                    0
                }
        };
        println!(
            "FP8_PREFILL rows={rows} arithmetic={arithmetic} expert_subset={experts} top_k={top_k} native_gate=[{inter},{hidden}] native_up=[{inter},{hidden}] native_down=[{hidden},{inter}] native_slot_bytes={} expert_materialization_bytes=0 gemm_byte_mismatches={gemm_bad} contribution_bit_mismatches={output_bad} done_mismatches={done_bad} {}",
            native_layout.slot_bytes(),
            if bad == 0 { "PASS" } else { "DEFECT" }
        );
        defects += usize::from(bad != 0);
        if rows == 257 {
            let reverse_ids = ids
                .chunks_exact(top_k)
                .rev()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let reverse_weights = weights
                .chunks_exact(top_k)
                .rev()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let reverse_x = fx.x[..rows * hidden]
                .chunks_exact(hidden)
                .rev()
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let reverse_bufs = case_bufs(
                s,
                &fx,
                rows,
                &reverse_ids,
                &vec![1; rows * top_k],
                &reverse_weights,
                &vec![1; rows * top_k],
            )?;
            raw_htod(s, reverse_bufs.x.device_ptr(s).0, &reverse_x)?;
            for (format, tables, descriptor) in
                [("BF16", &bf16_slots, None), ("FP8", &fp8_slots, Some(slot))]
            {
                let reversed = CohortBufs {
                    contributions: s.alloc_zeros(rows * top_k * hidden)?,
                    done: s.alloc_zeros(rows * top_k)?,
                };
                let mut input =
                    contribute_input(s, &fx, rows, &reverse_bufs, tables, &shared, &reversed)?;
                input.fp8_slot = descriptor;
                input.cpu_arithmetic = &cpu_arithmetic;
                input.mask_from_slots = true;
                input.assignment_gen = None;
                ops.prefill_contribute(s, input, &scratch)?;
                let values = s.clone_dtoh(&reversed.contributions)?;
                let mismatches = values
                    .chunks_exact(top_k * hidden)
                    .zip(
                        if format == "FP8" { &actual } else { &expected }
                            .chunks_exact(top_k * hidden)
                            .rev(),
                    )
                    .flat_map(|(a, b)| a.iter().zip(b))
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "{} PREFILL_REVERSED_ROWS format={format} rows={rows} arithmetic={arithmetic} bit_mismatches={mismatches}",
                    if mismatches == 0 { "PASS" } else { "DEFECT" }
                );
                defects += usize::from(mismatches != 0);
            }
        }
        for control in ["code", "scale"]
            .into_iter()
            .filter(|_| rows == 17 && arithmetic == 1)
        {
            let mut swapped = native.clone();
            let ranges = if control == "code" {
                [&slot.gate, &slot.up, &slot.down]
            } else {
                [&slot.gate_scale, &slot.up_scale, &slot.down_scale]
            };
            for range in ranges {
                for i in range.clone() {
                    swapped.swap(i as usize, native_layout.slot_bytes() as usize + i as usize);
                }
            }
            ensure!(
                swapped != native,
                "distinct expert fixture control is not discriminating"
            );
            let swapped_buf = s.clone_htod(&swapped)?;
            let base = swapped_buf.device_ptr(s).0;
            let addresses = (0..experts)
                .map(|e| base + e as u64 * native_layout.slot_bytes())
                .collect::<Vec<_>>();
            let swapped_slots = device_slots(
                s,
                addresses.clone(),
                addresses,
                vec![1; experts],
                vec![1; experts],
            )?;
            let mutant = CohortBufs {
                contributions: s.alloc_zeros(rows * top_k * hidden)?,
                done: s.alloc_zeros(rows * top_k)?,
            };
            let mut input =
                contribute_input(s, &fx, rows, &bufs, &swapped_slots, &shared, &mutant)?;
            input.fp8_slot = Some(slot);
            input.cpu_arithmetic = &cpu_arithmetic;
            ops.prefill_contribute(s, input, &scratch)?;
            let changed = s
                .clone_dtoh(&mutant.contributions)?
                .iter()
                .zip(&actual)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(changed > 0, "FP8 expert swap control undetected");
            println!(
                "PASS FP8_PREFILL_SWAP control={control} rows={rows} arithmetic={arithmetic} contribution_bit_mismatches={changed}"
            );
        }
    }
    println!(
        "FP8_PREFILL_SUMMARY cases=15 defects={defects} reference={}",
        if cfg!(feature = "rocm") {
            "fp64_stages_lane16_bits"
        } else {
            "bf16_grouped_bits"
        }
    );
    ensure!(defects == 0, "FP8 prefill DEFECT cases={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU window required"]
fn fp8_prefill_boundary_gpu() -> Result<()> {
    use crate::experts::catalogue::{ExpertGeometry, ExpertLayout};
    use crate::model_spec::{ExpertFormat, ModelSpec};
    use half::f16;
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let config = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minicpm-config.json"
    )))?;
    let spec = ModelSpec::minicpm(
        &config,
        &serde_json::json!({"eos_token_id":[248044,248046]}),
    )?;
    let geometry = ExpertGeometry::from_model(&spec)?;
    let (h, i, k) = (
        geometry.hidden as usize,
        geometry.intermediate as usize,
        geometry.top_k as usize,
    );
    let e = k + 1;
    // The eighth and ninth router logits in fixture row 1 are -0.9453125 and -1.4375.
    let mut fx = reference::fixture(MoeDims::new(65, e, k, h, i), 1);
    let layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let slot = layout.fp8_slot().context("missing per-channel FP8 slot")?;
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let mut ops = PrefillOps::new(&d.ctx, s, ExpertFormat::Fp8W8a16)?;
    let fp16 = d.info.arch.fp16_stored_half();
    let bits = |v: f32| {
        if fp16 {
            f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let value = |b: u16| {
        if fp16 {
            f16::from_bits(b).to_f32()
        } else {
            bf16::from_bits(b).to_f32()
        }
    };
    let round = |v| value(bits(v));
    let round64 = |v| {
        if fp16 {
            f16::from_f64(v).to_f64()
        } else {
            bf16::from_f64(v).to_f64()
        }
    };
    let mut native = vec![0u8; slot.down_scale.end as usize];
    let mut weights = [Vec::new(), Vec::new(), Vec::new()];
    for (op, (codes, scales, rows, cols)) in [
        (&slot.gate, &slot.gate_scale, i, h),
        (&slot.up, &slot.up_scale, i, h),
        (&slot.down, &slot.down_scale, h, i),
    ]
    .into_iter()
    .enumerate()
    {
        for row in 0..rows {
            let start = codes.start as usize + row * cols;
            let at = scales.start as usize + row * 2;
            let (col, code, scale) = match (op, row) {
                (_, 0) => (0, 0x38, bf16::ONE),
                (0, 1) => (9, 0x38, bf16::ONE),
                (1, 1) => (9, 0, bf16::ONE),
                (2, 1) => (0, 0x78, bf16::ONE),
                _ => {
                    let col = 32 + (row * 37 + op * 19) % (cols - 32);
                    (
                        col,
                        (0x24 + ((row * 19 + op * 11) % 39) as u8) | (((row + op) as u8 & 1) << 7),
                        bf16::from_f32((64 + (row * 13 + op * 7) % 31) as f32 / 256.0),
                    )
                }
            };
            native[start + col] = code;
            native[at..at + 2].copy_from_slice(&scale.to_le_bytes());
            weights[op].push((col, round(crate::fp8::decode_e4m3(code) * scale.to_f32())));
        }
    }
    native[slot.gate.start as usize + h + 17] = 0x38;
    for (r, input) in fx.x.chunks_exact_mut(h).take(65).enumerate() {
        for (c, x) in input.iter_mut().enumerate() {
            *x = bf16::from_bits(bits([-1.0, 0.5, 2.0, -0.25, 1.0][(r * 3 + c * 7) % 5]));
        }
        input[0] = bf16::from_bits(bits(1.0));
        input[9] = bf16::from_bits(bits(if r % 2 == 0 { 65280.0 } else { -65280.0 }));
        input[17] = bf16::from_bits(bits(if r % 2 == 0 { 224.0 } else { -224.0 }));
    }

    let mut expected: [Vec<u16>; 5] = Default::default();
    let mut reference_disagreements = 0;
    let route = |r: usize| bf16::from_f32(if r.is_multiple_of(2) { 0.5 } else { 0.75 });
    for (r, input) in fx.x.chunks_exact(h).take(65).enumerate() {
        expected[0].extend(input.iter().map(|x| x.to_bits()));
        let mut activation = Vec::with_capacity(i);
        for (op, projection) in weights.iter().take(2).enumerate() {
            for (row, &(col, w)) in projection.iter().enumerate() {
                let second = if op == 0 && row == 1 {
                    value(input[17].to_bits())
                } else {
                    0.0
                };
                expected[1].push(bits(w.mul_add(value(input[col].to_bits()), second)));
            }
        }
        let offset = 2 * r * i;
        for c in 0..i {
            let g = value(expected[1][offset + c]);
            let u = value(expected[1][offset + i + c]);
            let f = round(round(g / (1.0 + (-g).exp())) * u);
            let gd = f64::from(g);
            let wide = round64(round64(gd / (1.0 + (-gd).exp())) * f64::from(u));
            reference_disagreements += usize::from(f64::from(f) != wide);
            activation.push(f);
            expected[2].push(bits(f));
        }
        for &(col, w) in &weights[2] {
            let y = round(w * activation[col] + 0.0);
            expected[3].push(bits(y));
            expected[4].push(bits(y * route(r).to_f32()));
        }
    }
    anyhow::ensure!(
        reference_disagreements == 0,
        "Runner FAIL staged FP16 reference floor differs at {reference_disagreements} values"
    );
    let misread = f16::from_bits(0x3f80).to_f32();
    let wrong = round(round(misread / (1.0 + (-misread).exp())) * misread);
    anyhow::ensure!(
        expected[0][0] == if fp16 { 0x3c00 } else { 0x3f80 }
            && expected[1][1] == bits(65504.0)
            && expected[1][2 * i + 1] == bits(-65504.0)
            && expected[4][0] != bits(wrong * route(0).to_f32()),
        "Runner FAIL 0x3f80 encoding or finite-limit control"
    );
    println!(
        "FP8_PREFILL_BOUNDARY_REFERENCE fp16={fp16} staged_f32_f64_mismatches=0 tolerance_bits=0 control=0x3f80 finite_limit=65504"
    );
    let native = s.clone_htod(&native)?;
    let ptr = native.device_ptr(s).0;
    let slots = device_slots(s, vec![ptr; e], vec![ptr; e], vec![1; e], vec![1; e])?;
    let shared = SharedBufs {
        sg: s.clone_htod(&fx.shared_gate)?,
        su: s.clone_htod(&fx.shared_up)?,
        sd: s.clone_htod(&fx.shared_down)?,
        seg: s.clone_htod(&fx.shared_expert_gate)?,
    };
    d.finish_upload()?;
    let mut defects = 0;
    for rows in [1usize, 16, 17, 32, 33, 64, 65] {
        let assignments = rows * k;
        let ids: Vec<_> = (0..assignments).map(|a| (a % k) as i32).collect();
        let active: Vec<_> = ids.iter().map(|&expert| u32::from(expert == 0)).collect();
        let routes: Vec<_> = (0..assignments).map(|a| route(a / k)).collect();
        let layout = prefill_layout(rows, rows, k, e, h, i, Some(slot))?;
        let bytes = prefill_scratch_bytes(rows, rows, k, e, h, i, Some(slot))?;
        let scratch_buf = s.alloc_zeros::<u8>(bytes as usize)?;
        let base = scratch_buf.device_ptr(s).0;
        let scratch = Scratch { ptr: base, bytes };
        let permuted = s.alloc_zeros::<u8>(rows * h * 2)?;
        let gate_up = s.alloc_zeros::<u8>(rows * i * 4)?;
        let x_at = permuted.device_ptr(s).0;
        let gate_up_at = gate_up.device_ptr(s).0;
        ops.x_perm_snapshot = Some(permuted);
        ops.gate_up_snapshot = Some(gate_up);
        for lane16 in [false, true] {
            let mask = vec![lane16; e];
            let run = |fx: &MoeFixture, route_words: &[bf16]| -> Result<CohortBufs> {
                let b = case_bufs(
                    s,
                    fx,
                    rows,
                    &ids,
                    &active,
                    route_words,
                    &vec![1; assignments],
                )?;
                let c = CohortBufs {
                    contributions: s.alloc_zeros(assignments * h)?,
                    done: s.alloc_zeros(assignments)?,
                };
                let mut input = contribute_input(s, fx, rows, &b, &slots, &shared, &c)?;
                input.fp8_slot = Some(slot);
                input.cpu_arithmetic = &mask;
                ops.prefill_contribute(s, input, &scratch)?;
                Ok(c)
            };
            if rows == 17 {
                for (col, input, stage, at, width, channel, expected_value) in [
                    (0, 65536.0, "input permutation", x_at, h, 0, 65536.0),
                    (17, 256.0, "gate/up", gate_up_at, 2 * i, 1, 65536.0),
                    (h + 17, -256.0, "gate/up", gate_up_at, 2 * i, 1, -65536.0),
                    (0, 256.0, "SiLU product", base + layout.act, i, 0, 65536.0),
                    (0, 16.0, "down", base + layout.y_perm, h, 1, 65536.0),
                    (17, f32::NAN, "input permutation", x_at, h, 17, f32::NAN),
                ] {
                    let saved = fx.x[col];
                    fx.x[col] = bf16::from_bits(bits(input));
                    let result = run(&fx, &routes);
                    fx.x[col] = saved;
                    let detected = if fp16 {
                        result
                            .err()
                            .is_some_and(|err| err.to_string().contains(stage))
                    } else {
                        result?;
                        let mut pos = [0i32];
                        raw_dtoh(s, base + layout.pos_of + (col / h * k * 4) as u64, &mut pos)?;
                        let p = usize::try_from(pos[0])?;
                        anyhow::ensure!(p < rows, "invalid wide-range control position");
                        let mut out = [bf16::ZERO];
                        raw_dtoh(s, at + ((p * width + channel) * 2) as u64, &mut out)?;
                        out[0].to_f32() == expected_value
                            || (out[0].is_nan() && expected_value.is_nan())
                    };
                    defects += usize::from(!detected);
                    println!(
                        "FP8_PREFILL_BOUNDARY_OVERFLOW lane16={lane16} col={col} value={input} stage={stage} {}",
                        if detected { "PASS" } else { "DEFECT" }
                    );
                }
            }
            if rows == 17 {
                let mut large = routes.clone();
                large[0] = bf16::from_f32(131_072.0);
                let result = run(&fx, &large);
                let detected = if fp16 {
                    result
                        .err()
                        .is_some_and(|err| err.to_string().contains("MoE weighted scatter"))
                } else {
                    s.clone_dtoh(&result?.contributions.slice(..1))?[0].to_bits()
                        == bits(value(expected[3][0]) * large[0].to_f32())
                };
                defects += usize::from(!detected);
            }
            let c = run(&fx, &routes)?;
            let mut positions = vec![0i32; assignments];
            raw_dtoh(s, base + layout.pos_of, &mut positions)?;
            let done = s.clone_dtoh(&c.done)?;
            let outputs = s.clone_dtoh(&c.contributions)?;
            let mut errors = [0usize; 5];
            let mut seen = vec![false; rows];
            for r in 0..rows {
                let p = usize::try_from(positions[r * k])?;
                anyhow::ensure!(p < rows && !seen[p], "Runner FAIL expert segment position");
                seen[p] = true;
            }
            for (j, (at, width)) in [
                (x_at, h),
                (gate_up_at, 2 * i),
                (base + layout.act, i),
                (base + layout.y_perm, h),
            ]
            .into_iter()
            .enumerate()
            {
                let mut actual = vec![0u16; rows * width];
                raw_dtoh(s, at, &mut actual)?;
                for r in 0..rows {
                    let p = positions[r * k] as usize;
                    errors[j] += actual[p * width..(p + 1) * width]
                        .iter()
                        .zip(&expected[j][r * width..(r + 1) * width])
                        .filter(|&(a, b)| a != b && (*a | *b) & 0x7fff != 0)
                        .count();
                }
            }
            for a in 0..assignments {
                for (col, v) in outputs[a * h..(a + 1) * h].iter().enumerate() {
                    let bits = if active[a] == 1 {
                        expected[4][(a / k) * h + col]
                    } else {
                        0
                    };
                    errors[4] +=
                        usize::from(v.to_bits() != bits && (v.to_bits() | bits) & 0x7fff != 0);
                }
            }
            let ok = errors == [0; 5] && done == active;
            defects += usize::from(!ok);
            println!(
                "FP8_PREFILL_BOUNDARY expert_rows={rows} lane16={lane16} stage_errors={errors:?} {}",
                if ok { "PASS" } else { "DEFECT" }
            );
        }
    }
    println!("FP8_PREFILL_BOUNDARY_SUMMARY arms=14 controls=14 defects={defects} fp16={fp16}");
    anyhow::ensure!(
        defects == 0,
        "FP8_PREFILL_BOUNDARY {defects} defective arms"
    );
    Ok(())
}

#[cfg(feature = "rocm")]
fn hip_fp8_prefill_reference(
    fx: &MoeFixture,
    ids: &[i32],
    weights: &[bf16],
    gemms: &[u8],
    activation: &[bf16],
    contributions: &[bf16],
) -> Result<usize> {
    let (h, inter, top_k) = (fx.dims.hidden, fx.dims.inter, fx.dims.top_k);
    let width = 2 * inter + h;
    anyhow::ensure!(
        gemms.len() == ids.len() * width * 2
            && activation.len() == ids.len() * inter
            && contributions.len() == ids.len() * h
            && weights.len() == ids.len(),
        "Runner FAIL FP8 staged reference extents"
    );
    let values = gemms
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect::<Vec<_>>();
    anyhow::ensure!(
        values
            .iter()
            .chain(activation)
            .chain(contributions)
            .all(|v| v.is_finite()),
        "Runner FAIL FP8 staged nonfinite value"
    );
    let mut errors = [0usize; 4];
    let mut activated_error = 0.0f64;
    for (a, &expert) in ids.iter().enumerate() {
        let expert = usize::try_from(expert)?;
        anyhow::ensure!(
            expert < fx.dims.experts,
            "Runner FAIL FP8 expert reference index"
        );
        let row = a / top_k;
        let observed = &values[a * width..(a + 1) * width];
        let input = &fx.x[row * h..(row + 1) * h];
        let act = &activation[a * inter..(a + 1) * inter];
        for (stage, weight, input, actual) in [
            (
                0,
                &fx.gate_up[expert * 2 * inter * h..(expert + 1) * 2 * inter * h],
                input,
                &observed[..2 * inter],
            ),
            (
                1,
                &fx.down[expert * h * inter..(expert + 1) * h * inter],
                act,
                &observed[2 * inter..],
            ),
        ] {
            let k = input.len();
            let nu = (k + 6) as f64 * 2f64.powi(-24);
            for (column, (w, actual)) in weight.chunks_exact(k).zip(actual).enumerate() {
                let (value, absolute) =
                    w.iter().zip(input).fold((0.0f64, 0.0f64), |sum, (w, x)| {
                        let product = w.to_f64() * x.to_f64();
                        (sum.0 + product, sum.1 + product.abs())
                    });
                let bound = value.abs() / 256.0 + nu / (1.0 - nu) * absolute + 2f64.powi(-134);
                if (actual.to_f64() - value).abs() > bound {
                    if errors[stage] == 0 {
                        eprintln!(
                            "FP8_PREFILL_FP64_ERROR assignment={a} stage={stage} column={column} actual={actual:e} expected={value:e} bound={bound:e}"
                        );
                    }
                    errors[stage] += 1;
                }
            }
        }
        for d in 0..inter {
            let g = observed[d].to_f32();
            let silu = bf16::from_f32(g / (1.0 + (-g).exp()));
            let expected = bf16::from_f32(silu.to_f32() * observed[inter + d].to_f32()).to_f64();
            activated_error =
                activated_error.max((act[d].to_f64() - expected).abs() / (1.0 + expected.abs()));
        }
        for d in 0..h {
            let expected = bf16::from_f32(observed[2 * inter + d].to_f32() * weights[a].to_f32());
            errors[3] += usize::from(expected.to_bits() != contributions[a * h + d].to_bits());
        }
    }
    let normalized = activated_error;
    let activation_bound = crate::backend::cuda::bf16_chain_bound(2, &[1]) + 1e-5;
    errors[2] = usize::from(normalized > activation_bound);
    println!(
        "FP8_PREFILL_FP64 assignments={} projection_bound=abs(v)/256+gamma(K+6)*sum_abs+2^-134 swiglu_normalized={normalized:e} swiglu_bound={activation_bound:e} errors={errors:?}",
        ids.len()
    );
    Ok(errors.into_iter().sum())
}

#[test]
fn stage_capacity_math() {
    for experts in 1..=MAX_EXPERTS {
        let sentinel = experts * 4;
        let counts_at = up256((sentinel + 4) as u64) as usize;
        let total_at = counts_at + up256(sentinel as u64) as usize;
        let words = (total_at - sentinel) / 4 + 1;
        assert_eq!(d2h_window_words(experts), words);
        assert!(words <= d2h_window_words(MAX_EXPERTS));
        let counts: Vec<i32> = (0..experts).map(|e| (e % 7) as i32).collect();
        let total = counts.iter().sum::<i32>();
        let mut readback = vec![-99; words];
        let first = (counts_at - sentinel) / 4;
        readback[first..first + experts].copy_from_slice(&counts);
        readback[0] = total;
        readback[words - 1] = total;
        assert_eq!(
            read_count_window(&readback, experts).unwrap(),
            (counts.as_slice(), total as u64)
        );
        readback[0] += 1;
        assert!(read_count_window(&readback, experts).is_err());
    }
    assert_eq!(d2h_window_words(256) * 4, 1284);
    assert_eq!(d2h_window_words(MAX_EXPERTS) * 4, 4356);
    assert_eq!(GEMM1_PTR_WORDS, 4 * (MAX_EXPERTS + 2));
    assert_eq!(GEMM2_PTR_WORDS, 4 * (MAX_EXPERTS + 1));
}

#[test]
fn grouping_orders_and_runs() {
    let mut order = Vec::new();
    let mut runs = Vec::new();
    let counts = [0i32, 3, 0, 1, 3, 2];
    problem_order(&counts, &[false; 6], &mut order);
    assert_eq!(order, vec![3, 5, 1, 4]);
    group_runs(&order, &counts, &mut runs);
    assert_eq!(runs, vec![(1, 1), (2, 1), (3, 2)]);
    problem_order(&[0, 0, 0], &[false; 3], &mut order);
    assert!(order.is_empty());
    group_runs(&order, &[0, 0, 0], &mut runs);
    assert!(runs.is_empty());
    let flat = [2, 2, 2, 2];
    problem_order(&flat, &[false; 4], &mut order);
    assert_eq!(order, vec![0, 1, 2, 3]);
    group_runs(&order, &flat, &mut runs);
    assert_eq!(runs, vec![(2, 4)]);
    problem_order(
        &counts,
        &[false, true, false, true, false, false],
        &mut order,
    );
    assert_eq!(order, vec![5, 4, 3, 1]);
    group_runs(&order[..2], &counts, &mut runs);
    assert_eq!(runs, vec![(2, 1), (3, 1)]);
}

/// The eviction-arm fixture: hot-expert weights scaled by 1.25 (bf16 round);
/// the hot expert occupies choice 0, the other choices are distinct experts
/// (router outputs are distinct per row).
fn eviction_fixture(fx: &MoeFixture, rows: usize) -> (MoeFixture, Vec<i32>, Vec<bf16>) {
    let (h, i) = (fx.dims.hidden, fx.dims.inter);
    let mut dims = fx.dims;
    dims.rows = rows;
    let mut fx2 = reference::fixture(dims, 0);
    let gu_base = HOT_EXPERT * 2 * i * h;
    for (dst, src) in fx2.gate_up[gu_base..gu_base + 2 * i * h]
        .iter_mut()
        .zip(fx.gate_up[gu_base..gu_base + 2 * i * h].iter())
    {
        *dst = bf16::from_f32(src.to_f32() * 1.25);
    }
    let dn_base = HOT_EXPERT * h * i;
    for (dst, src) in fx2.down[dn_base..dn_base + h * i]
        .iter_mut()
        .zip(fx.down[dn_base..dn_base + h * i].iter())
    {
        *dst = bf16::from_f32(src.to_f32() * 1.25);
    }
    let top_k = fx.dims.top_k;
    let mut ids = Vec::with_capacity(rows * top_k);
    for _ in 0..rows {
        ids.push(HOT_EXPERT as i32);
        for c in 0..top_k - 1 {
            let mut e = c;
            if e == HOT_EXPERT {
                e = top_k;
            }
            ids.push(e as i32);
        }
    }
    let weights: Vec<bf16> = (0..rows * top_k)
        .map(|a| bf16::from_f32(0.1 + 0.0125 * (a % 5) as f32))
        .collect();
    (fx2, ids, weights)
}

fn planted_noise(
    fx: &MoeFixture,
    ids: &[i32],
    weights: &[bf16],
    active: &[u32],
    rows: &[usize],
) -> Result<reference::CombineNoise> {
    let k = fx.dims.top_k;
    let mut noise = reference::CombineNoise {
        ascending_vs_descending: 0.0,
        ascending_vs_fp32: 0.0,
        max_abs: 0.0,
    };
    for &row in rows {
        let ids = &ids[row * k..(row + 1) * k];
        let weights = &weights[row * k..(row + 1) * k];
        let mut keep: Vec<usize> = (0..k)
            .filter(|&choice| active[row * k + choice] == 1)
            .collect();
        let zero = vec![bf16::ZERO; k];
        let weights = if keep.is_empty() {
            keep.extend(0..k);
            &zero
        } else {
            weights
        };
        let row = reference::row_noise(fx, row, ids, weights, &keep)?;
        noise.ascending_vs_descending = noise
            .ascending_vs_descending
            .max(row.ascending_vs_descending);
        noise.ascending_vs_fp32 = noise.ascending_vs_fp32.max(row.ascending_vs_fp32);
        noise.max_abs = noise.max_abs.max(row.max_abs);
    }
    Ok(noise)
}

#[test]
fn eviction_noise_cell_is_pinned() {
    let fx = reference::fixture(MoeDims::minicpm47(6), 0);
    let (fx2, ids, weights) = eviction_fixture(&fx, 6);
    let active = all_active(6, fx.dims.top_k);
    let noise = planted_noise(&fx2, &ids, &weights, &active, &[0, 1, 2, 3, 4]).unwrap();
    assert_eq!(
        noise
            .ascending_vs_descending
            .max(noise.ascending_vs_fp32)
            .to_bits(),
        0.001953125f32.to_bits()
    );
}

const SKEW_SUBSET: [usize; 16] = [
    3, 17, 42, 77, 100, 137, 150, 171, 190, 201, 220, 231, 240, 247, 250, 255,
];

/// Hot-expert id of the skew and eviction cases.
const HOT_EXPERT: usize = 7;

fn planted_uniform(rows: usize, experts: usize, top_k: usize) -> (Vec<i32>, Vec<bf16>) {
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    for r in 0..rows {
        for kk in 0..top_k {
            ids[r * top_k + kk] = ((r * top_k + kk) % experts) as i32;
            weights[r * top_k + kk] = bf16::from_f32(0.1 + 0.0125 * ((r + 3 * kk) % 5) as f32);
        }
    }
    (ids, weights)
}

fn planted_skewed(rows: usize, top_k: usize) -> (Vec<i32>, Vec<bf16>) {
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    for r in 0..rows {
        for kk in 0..top_k {
            ids[r * top_k + kk] = SKEW_SUBSET[(r + kk) % 16] as i32;
            weights[r * top_k + kk] = bf16::from_f32(0.1 + 0.0125 * ((r + 5 * kk) % 5) as f32);
        }
    }
    (ids, weights)
}

/// One expert takes ~1/3 of all assignments: the hot expert occupies choice 0
/// of every row (distinct top-k caps a single expert at rows assignments);
/// other choices are distinct experts.
fn planted_hot(rows: usize, experts: usize, top_k: usize) -> (Vec<i32>, Vec<bf16>) {
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    for r in 0..rows {
        ids[r * top_k] = HOT_EXPERT as i32;
        for c in 1..top_k {
            let mut e = (r + c - 1) % (experts - 1);
            if e == HOT_EXPERT {
                e = experts - 1;
            }
            ids[r * top_k + c] = e as i32;
        }
        for c in 0..top_k {
            weights[r * top_k + c] = bf16::from_f32(0.1 + 0.0125 * ((r + 3 * c) % 5) as f32);
        }
    }
    (ids, weights)
}

/// 16 rows at an odd stride, coprime with the power-of-two counts under test.
fn sample_rows(rows: usize) -> Vec<usize> {
    (0..16).map(|j| (403 * j) % rows).collect()
}

fn all_active(rows: usize, top_k: usize) -> Vec<u32> {
    vec![1u32; rows * top_k]
}

struct CaseBufs {
    x: CudaSlice<bf16>,
    ids: CudaSlice<i32>,
    active: CudaSlice<u32>,
    weights: CudaSlice<bf16>,
    gens: CudaSlice<u64>,
    contributions: CudaSlice<bf16>,
    done: CudaSlice<u32>,
    y: CudaSlice<bf16>,
}

#[test]
#[ignore = "requires a CUDA or HIP device"]
fn prefill_writable_views_gpu() -> Result<()> {
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let fx = reference::fixture(MoeDims::new(2, 16, 4, 128, 64), 3);
    let setup = child_setup(s, &fx, vec![1; 16])?;
    let routes = fx.dims.rows * fx.dims.top_k;
    let bufs = case_bufs(
        s,
        &fx,
        fx.dims.rows,
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[1; 8],
        &[bf16::ONE; 8],
        &[1; 8],
    )?;
    let cohort = CohortBufs {
        contributions: s.clone_htod(&vec![bf16::from_bits(0x4242); routes * fx.dims.hidden])?,
        done: s.alloc_zeros(routes)?,
    };
    let input = || {
        contribute_input(
            s,
            &fx,
            fx.dims.rows,
            &bufs,
            &setup.slots,
            &setup.shared,
            &cohort,
        )
    };
    let ops = PrefillOps::new(&device.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let tail = (cohort.contributions.len() * 2 - 16) as u64;
    for offset in [0, tail] {
        let mut alias = input()?;
        alias.done.0.ptr = alias.contributions.ptr + offset;
        anyhow::ensure!(
            ops.prefill_contribute(s, alias, &setup.scratch).is_err(),
            "overlapping done word accepted"
        );
    }
    let mut alias = input()?;
    alias.done.0.ptr = setup.scratch.ptr;
    anyhow::ensure!(
        ops.prefill_contribute(s, alias, &setup.scratch).is_err(),
        "scratch alias accepted"
    );
    assert!(
        s.clone_dtoh(&cohort.contributions)?
            .iter()
            .all(|v| v.to_bits() == 0x4242)
    );
    let used = setup.scratch.bytes;
    let storage = s.alloc_zeros::<u32>((used / 4 + 64) as usize)?;
    let ptr = storage.device_ptr(s).0;
    let scratch = Scratch {
        ptr,
        bytes: used + 256,
    };
    let mut adjacent = input()?;
    adjacent.done.0.ptr = ptr + used;
    ops.prefill_contribute(s, adjacent, &scratch)?;
    let words = s.clone_dtoh(&storage)?;
    let first = used as usize / 4;
    assert_eq!(&words[first..first + routes], &[1; 8]);
    assert_eq!(words[first + routes], 0);
    let make_finish = || -> Result<MoePrefillFinish> {
        let v = input()?;
        Ok(MoePrefillFinish {
            expert_inter: 64,
            x: v.x,
            ids: v.ids,
            final_active: v.active,
            done: v.done.read(),
            contributions: v.contributions,
            experts: 16,
            shared_gate: v.shared_gate,
            shared_up: v.shared_up,
            shared_down: v.shared_down,
            shared_expert_gate: v.shared_expert_gate,
            y: TensorMut(testing::dense(&bufs.y, s, fx.dims.rows as u32, 128)?),
        })
    };
    for name in ["done", "active", "peer"] {
        let mut fin = make_finish()?;
        match name {
            "done" => fin.done.ptr = fin.y.0.ptr,
            "active" => fin.final_active.ptr = fin.y.0.ptr,
            _ => {
                let mut peer = fin.x;
                peer.ptr = ptr;
                assert!(
                    ops.prefill_finish_routed_residual(s, fin, peer, &scratch)
                        .is_err()
                );
                continue;
            }
        }
        assert!(ops.prefill_finish(s, fin, &scratch).is_err());
    }
    assert!(s.clone_dtoh(&bufs.y)?.iter().all(|v| v.to_bits() == 0));
    Ok(())
}

fn case_bufs(
    s: &Arc<CudaStream>,
    fx: &MoeFixture,
    rows: usize,
    ids: &[i32],
    active: &[u32],
    weights: &[bf16],
    gens: &[u64],
) -> Result<CaseBufs> {
    let (top_k, hidden) = (fx.dims.top_k, fx.dims.hidden);
    Ok(CaseBufs {
        x: s.clone_htod(&fx.x[..rows * hidden])?,
        ids: s.clone_htod(ids)?,
        active: s.clone_htod(active)?,
        weights: s.clone_htod(weights)?,
        gens: s.clone_htod(gens)?,
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
        y: s.alloc_zeros(rows * hidden)?,
    })
}

struct SharedBufs {
    sg: CudaSlice<bf16>,
    su: CudaSlice<bf16>,
    sd: CudaSlice<bf16>,
    seg: CudaSlice<bf16>,
}

/// Host slot tables plus the device tables (pointer arrays, valid mask,
/// generation) they were published with.
struct DeviceSlots {
    gu_host: Vec<u64>,
    dn_host: Vec<u64>,
    gu_dev: CudaSlice<u64>,
    dn_dev: CudaSlice<u64>,
    valid: CudaSlice<u32>,
    generation: CudaSlice<u64>,
}

fn device_slots(
    s: &Arc<CudaStream>,
    gu_host: Vec<u64>,
    dn_host: Vec<u64>,
    valid: Vec<u32>,
    generation: Vec<u64>,
) -> Result<DeviceSlots> {
    Ok(DeviceSlots {
        gu_dev: s.clone_htod(&gu_host)?,
        dn_dev: s.clone_htod(&dn_host)?,
        valid: s.clone_htod(&valid)?,
        generation: s.clone_htod(&generation)?,
        gu_host,
        dn_host,
    })
}

fn moe_input<'a>(
    s: &Arc<CudaStream>,
    fx: &MoeFixture,
    rows: usize,
    bufs: &CaseBufs,
    slots: &'a DeviceSlots,
    shared: &SharedBufs,
    y: TensorMut<bf16, 2>,
) -> Result<MoePrefill<'a>> {
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    Ok(MoePrefill {
        expert_inter: inter as u32,
        x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
        ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
        active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
        weights: testing::dense(&bufs.weights, s, rows as u32, top_k as u32)?,
        slots_gate_up: testing::view(&slots.gu_dev, s, [experts as u32], [1])?,
        slots_down: testing::view(&slots.dn_dev, s, [experts as u32], [1])?,
        slot_valid: testing::view(&slots.valid, s, [experts as u32], [1])?,
        slot_generation: testing::view(&slots.generation, s, [experts as u32], [1])?,
        assignment_gen: testing::dense(&bufs.gens, s, rows as u32, top_k as u32)?,
        slots_gate_up_host: &slots.gu_host,
        slots_down_host: &slots.dn_host,
        shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
        shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
        shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
        shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
        contributions: testing::view(
            &bufs.contributions,
            s,
            [rows as u32, top_k as u32, hidden as u32],
            [(top_k * hidden) as u64, hidden as u64, 1],
        )?,
        done: testing::mut_view(
            &bufs.done,
            s,
            [rows as u32, top_k as u32],
            [top_k as u64, 1],
        )?,
        y,
    })
}

/// Caller-owned contribute targets: the contributions/done pair a cohort
/// writes into.
struct CohortBufs {
    contributions: CudaSlice<bf16>,
    done: CudaSlice<u32>,
}

/// A contribute input over caller-owned contributions/done buffers.
fn contribute_input<'a>(
    s: &Arc<CudaStream>,
    fx: &MoeFixture,
    rows: usize,
    bufs: &CaseBufs,
    slots: &'a DeviceSlots,
    shared: &SharedBufs,
    cohort: &CohortBufs,
) -> Result<MoePrefillContribute<'a>> {
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    Ok(MoePrefillContribute {
        mask_from_slots: false,
        expert_inter: inter as u32,
        cpu_arithmetic: &[false; MAX_EXPERTS][..experts],
        fp8_slot: None,
        wave: None,
        wait_copy: None,
        reader_event: None,
        x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
        ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
        active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
        weights: testing::dense(&bufs.weights, s, rows as u32, top_k as u32)?,
        slots_gate_up: testing::view(&slots.gu_dev, s, [experts as u32], [1])?,
        slots_down: testing::view(&slots.dn_dev, s, [experts as u32], [1])?,
        slot_valid: testing::view(&slots.valid, s, [experts as u32], [1])?,
        slot_generation: testing::view(&slots.generation, s, [experts as u32], [1])?,
        assignment_gen: Some(testing::dense(&bufs.gens, s, rows as u32, top_k as u32)?),
        slots_gate_up_host: &slots.gu_host,
        slots_down_host: &slots.dn_host,
        shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
        shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
        shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
        shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
        contributions: testing::view(
            &cohort.contributions,
            s,
            [rows as u32, top_k as u32, hidden as u32],
            [(top_k * hidden) as u64, hidden as u64, 1],
        )?,
        done: testing::mut_view(
            &cohort.done,
            s,
            [rows as u32, top_k as u32],
            [top_k as u64, 1],
        )?,
    })
}

/// Raw device-address copies for the mutant/join cells.
fn raw_dtoh<T>(s: &Arc<CudaStream>, src: u64, dst: &mut [T]) -> Result<()> {
    s.context().bind_to_thread()?;
    unsafe {
        #[cfg(feature = "rocm")]
        s.copy_raw(dst.as_mut_ptr() as u64, src, std::mem::size_of_val(dst), 2)?;
        #[cfg(feature = "cuda")]
        cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
            dst.as_mut_ptr().cast(),
            src,
            std::mem::size_of_val(dst),
            s.cu_stream(),
        )
        .result()?;
    }
    s.synchronize()?;
    Ok(())
}

fn raw_htod<T>(s: &Arc<CudaStream>, dst: u64, src: &[T]) -> Result<()> {
    s.context().bind_to_thread()?;
    unsafe {
        #[cfg(feature = "rocm")]
        s.copy_raw(dst, src.as_ptr() as u64, std::mem::size_of_val(src), 1)?;
        #[cfg(feature = "cuda")]
        cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
            dst,
            src.as_ptr().cast(),
            std::mem::size_of_val(src),
            s.cu_stream(),
        )
        .result()?;
    }
    s.synchronize()?;
    Ok(())
}

struct Arm<'a> {
    label: &'a str,
    rows: usize,
    ids: &'a [i32],
    active: &'a [u32],
    weights: &'a [bf16],
    check: &'a [usize],
    gens: &'a [u64],
    slots: &'a DeviceSlots,
}

struct GpuCase<'a> {
    s: &'a Arc<CudaStream>,
    ops: &'a PrefillOps,
    fx: &'a MoeFixture,
    scratch: &'a Scratch,
    shared: &'a SharedBufs,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
}

impl GpuCase<'_> {
    fn bufs(
        &self,
        rows: usize,
        ids: &[i32],
        active: &[u32],
        weights: &[bf16],
        gens: &[u64],
    ) -> Result<CaseBufs> {
        case_bufs(self.s, self.fx, rows, ids, active, weights, gens)
    }

    /// Runs one arm, compares the active choices of every checked row against
    /// the reference and records tolerance misses into `defects`.
    fn run(&self, arm: Arm<'_>, defects: &mut Vec<String>) -> Result<()> {
        let Arm {
            label,
            rows,
            ids,
            active,
            weights,
            check,
            gens,
            slots,
        } = arm;
        let tol = planted_noise(self.fx, ids, weights, active, check)?.tolerance()?;
        let s = self.s;
        let (top_k, hidden) = (self.fx.dims.top_k, self.fx.dims.hidden);
        let case_bufs = self.bufs(rows, ids, active, weights, gens)?;
        let y_view = testing::dense_mut(&case_bufs.y, s, rows as u32, hidden as u32)?;
        let input = moe_input(s, self.fx, rows, &case_bufs, slots, self.shared, y_view)?;
        self.ops.prefill(s, input, self.scratch)?;
        s.synchronize()?;
        let y = s.clone_dtoh(&case_bufs.y)?;
        let mut max_diff = 0.0f64;
        for &row in check {
            let keep_row: Vec<usize> = (0..top_k)
                .filter(|&c| active[row * top_k + c] == 1)
                .collect();
            let ids_row = &ids[row * top_k..(row + 1) * top_k];
            let weights_row = &weights[row * top_k..(row + 1) * top_k];
            // Zero router weights make every contribution an exact zero, so
            // the expected row of an all-inactive arm is the gated shared
            // expert alone.
            let expected = if keep_row.is_empty() {
                let zeros = vec![bf16::ZERO; top_k];
                let all: Vec<usize> = (0..top_k).collect();
                reference::moe_row_ids_with_boundary(
                    self.fx,
                    row,
                    ids_row,
                    &zeros,
                    &all,
                    Combine::Fp32,
                    self.routed_weight,
                )
            } else {
                reference::moe_row_ids_with_boundary(
                    self.fx,
                    row,
                    ids_row,
                    weights_row,
                    &keep_row,
                    Combine::Fp32,
                    self.routed_weight,
                )
            };
            let got_row = &y[row * hidden..(row + 1) * hidden];
            let (row_diff, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.{label}.r{row}"),
                got_row,
                &expected,
            )?;
            max_diff = max_diff.max(row_diff);
        }
        eprintln!(
            "moe_prefill {label} rows={rows} checked={} max_diff={max_diff:.6} tol={:.6}",
            check.len(),
            tol
        );
        if max_diff > f64::from(tol) {
            defects.push(format!(
                "{label} rows={rows} max_diff {max_diff:.6} > tol {:.6}",
                tol
            ));
        }
        Ok(())
    }
}

/// Shared context of the K2/K4 join cells.
struct GateCtx<'a> {
    s: &'a Arc<CudaStream>,
    ops: &'a PrefillOps,
    combine: &'a CombineOps,
    fx: &'a MoeFixture,
    slots: &'a DeviceSlots,
    shared: &'a SharedBufs,
    scratch: &'a Scratch,
}

/// Real shared-FFN bits for the join cells: one wrapper run on this input,
/// then the shared_out region read back from scratch.
fn capture_shared_out(
    ctx: &GateCtx<'_>,
    rows: usize,
    ids: &[i32],
    active: &[u32],
    weights: &[bf16],
    gens: &[u64],
) -> Result<CudaSlice<bf16>> {
    let fx = ctx.fx;
    let (top_k, hidden, experts, inter) = (
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.experts,
        fx.dims.inter,
    );
    let case_bufs = case_bufs(ctx.s, fx, rows, ids, active, weights, gens)?;
    let y: CudaSlice<bf16> = ctx.s.alloc_zeros(rows * hidden)?;
    let y_view = testing::dense_mut(&y, ctx.s, rows as u32, hidden as u32)?;
    let input = moe_input(ctx.s, fx, rows, &case_bufs, ctx.slots, ctx.shared, y_view)?;
    ctx.ops.prefill(ctx.s, input, ctx.scratch)?;
    ctx.s.synchronize()?;
    let layout = prefill_layout(rows, rows, top_k, experts, hidden, inter, None)?;
    let mut host = vec![bf16::ZERO; rows * hidden];
    raw_dtoh(ctx.s, ctx.scratch.ptr + layout.shared_out, &mut host)?;
    ctx.s.clone_htod(&host).context("upload MoE gate metadata")
}

/// One wrapper-style join over caller-owned buffers: sigmoid gate once per
/// row, then the combine with `bufs.active` as the final union mask;
/// returns the y bits.
fn join_combine(
    ctx: &GateCtx<'_>,
    rows: usize,
    bufs: &CaseBufs,
    shared_out: &CudaSlice<bf16>,
    contributions: &CudaSlice<bf16>,
    done: &CudaSlice<u32>,
) -> Result<Vec<u16>> {
    let (s, fx, shared) = (ctx.s, ctx.fx, ctx.shared);
    let (top_k, hidden) = (fx.dims.top_k, fx.dims.hidden);
    let scale: CudaSlice<bf16> = s.alloc_zeros(rows)?;
    let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    let mut scale_view = testing::dense_mut(&scale, s, rows as u32, 1)?;
    ctx.combine.shared_scale(
        s,
        testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
        testing::view(&shared.seg, s, [hidden as u32], [1])?,
        &mut scale_view,
    )?;
    let input = MoeCombine {
        ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
        final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
        done: testing::view(done, s, [rows as u32, top_k as u32], [top_k as u64, 1])?,
        contributions: testing::view(
            contributions,
            s,
            [rows as u32, top_k as u32, hidden as u32],
            [(top_k * hidden) as u64, hidden as u64, 1],
        )?,
        shared_out: testing::dense(shared_out, s, rows as u32, hidden as u32)?,
        x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
        shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
        scale: Some(scale_view),
        y: testing::dense_mut(&y, s, rows as u32, hidden as u32)?,
    };
    ctx.combine.combine(s, &input)?;
    s.synchronize()?;
    Ok(s.clone_dtoh(&y)?.iter().map(|v| v.to_bits()).collect())
}

/// Contribute `cohorts` sequentially into one caller-owned
/// contributions/done pair, then one join; returns the y bits.
fn join_bits(
    ctx: &GateCtx<'_>,
    rows: usize,
    ids: &[i32],
    weights: &[bf16],
    gens: &[u64],
    shared_out: &CudaSlice<bf16>,
    cohorts: &[Vec<u32>],
) -> Result<Vec<u16>> {
    let (s, fx) = (ctx.s, ctx.fx);
    let (top_k, hidden) = (fx.dims.top_k, fx.dims.hidden);
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    for active in cohorts {
        let bufs = case_bufs(s, fx, rows, ids, active, weights, gens)?;
        let input = contribute_input(s, fx, rows, &bufs, ctx.slots, ctx.shared, &cohort)?;
        ctx.ops.prefill_contribute(s, input, ctx.scratch)?;
        s.synchronize()?;
    }
    let union = case_bufs(s, fx, rows, ids, &all_active(rows, top_k), weights, gens)?;
    join_combine(
        ctx,
        rows,
        &union,
        shared_out,
        &cohort.contributions,
        &cohort.done,
    )
}

/// Runs one control input and returns its max diff against the reference on
/// the original ids/weights.
fn control_diff(
    case: &GpuCase<'_>,
    rows: usize,
    ids: &[i32],
    active: &[u32],
    weights: &[bf16],
    gens: &[u64],
    slots: &DeviceSlots,
) -> Result<f64> {
    let s = case.s;
    let (top_k, hidden) = (case.fx.dims.top_k, case.fx.dims.hidden);
    let case_bufs = case.bufs(rows, ids, active, weights, gens)?;
    let y_view = testing::dense_mut(&case_bufs.y, s, rows as u32, hidden as u32)?;
    let input = moe_input(s, case.fx, rows, &case_bufs, slots, case.shared, y_view)?;
    case.ops.prefill(s, input, case.scratch)?;
    s.synchronize()?;
    let y = s.clone_dtoh(&case_bufs.y)?;
    let all: Vec<usize> = (0..top_k).collect();
    let mut max_diff = 0.0f64;
    for row in 0..rows {
        let expected = reference::moe_row_ids_with_boundary(
            case.fx,
            row,
            &ids[row * top_k..(row + 1) * top_k],
            &weights[row * top_k..(row + 1) * top_k],
            &all,
            Combine::Fp32,
            case.routed_weight,
        );
        let (row_diff, _) = crate::verify::max_abs_rmse(
            &format!("moe.prefill.control.r{row}"),
            &y[row * hidden..(row + 1) * hidden],
            &expected,
        )?;
        max_diff = max_diff.max(row_diff);
    }
    Ok(max_diff)
}

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn moe_prefill_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    match std::env::var("FF_MOE_CHILD").as_deref() {
        Ok(
            mode @ ("stale" | "slot-generation" | "slot-valid" | "wave-count" | "compact-capacity"),
        ) => {
            return prefill_guard_child(mode);
        }
        Ok("dup") => return duplicate_ids_child(),
        Ok("oobpos") => return pos_of_oob_child(),
        Ok("k5c") => return k5c_seam_child(),
        _ => {}
    }
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let mut defects: Vec<String> = Vec::new();
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    // The 16384-row arm slices the same fixture, so its weights are the ones
    // every smaller-rows arm already scores against.
    let fx = reference::fixture(MoeDims::minicpm47(16384), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let gu_buf: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn_buf: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _g1) = gu_buf.device_ptr(s);
    let (dn_ptr, _g2) = dn_buf.device_ptr(s);
    let gu_stride = (2 * inter * hidden * 2) as u64;
    let dn_stride = (hidden * inter * 2) as u64;
    let main_gu: Vec<u64> = (0..experts)
        .map(|e| gu_ptr + e as u64 * gu_stride)
        .collect();
    let main_dn: Vec<u64> = (0..experts)
        .map(|e| dn_ptr + e as u64 * dn_stride)
        .collect();
    let main_slots = device_slots(
        s,
        main_gu.clone(),
        main_dn.clone(),
        vec![1u32; experts],
        vec![1u64; experts],
    )?;
    let scratch_bytes = prefill_scratch_bytes(16384, 16384, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    let case = GpuCase {
        s,
        ops: &ops,
        fx: &fx,
        scratch: &scratch,
        shared: &shared,
        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
    };
    let flint_ops = PrefillOps::new_with_boundaries(
        &d.ctx,
        s,
        crate::model_spec::ExpertFormat::Bf16,
        crate::model_spec::SwigluRounding::Once,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    let flint_scratch_bytes = prefill_scratch_bytes_mixed_with_boundary(
        512,
        512,
        top_k,
        experts,
        hidden,
        (inter, fx.dims.shared_inter),
        (
            None,
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        ),
    )?;
    let flint_scratch_buf: CudaSlice<u8> = s.alloc_zeros(flint_scratch_bytes as usize)?;
    let (flint_scratch_ptr, _fgs) = flint_scratch_buf.device_ptr(s);
    let flint_scratch = Scratch {
        ptr: flint_scratch_ptr,
        bytes: flint_scratch_bytes,
    };
    let flint_case = GpuCase {
        s,
        ops: &flint_ops,
        fx: &fx,
        scratch: &flint_scratch,
        shared: &shared,
        routed_weight: crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    };

    // The per-expert GEMM2 shape (n = m_e per expert, restored from the
    // per-assignment n=1 problems) is confirmed on device by every arm
    // below: they score the full path against the unchanged oracle under
    // the frozen tolerance.
    for rows in [1usize, 37, 512, 4096] {
        // Full-row reference compares run only at rows <= 37; above that the
        // debug-build host reference (about 0.1 GFLOP per row) exceeds the
        // GPU window, so checks sample rows and every arm still runs.
        let check: Vec<usize> = if rows <= 37 {
            (0..rows).collect()
        } else {
            sample_rows(rows)
        };
        let active = all_active(rows, top_k);
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "uniform",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        if rows <= 512 {
            flint_case.run(
                Arm {
                    label: "uniform-flint-before",
                    rows,
                    ids: &ids,
                    active: &active,
                    weights: &weights,
                    check: &check,
                    gens: &gens,
                    slots: &main_slots,
                },
                &mut defects,
            )?;
        }
        let (ids, weights) = planted_skewed(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "skewed",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        if rows == 4096 {
            let (ids, weights) = planted_hot(rows, experts, top_k);
            let gens = vec![1u64; rows * top_k];
            case.run(
                Arm {
                    label: "hot",
                    rows,
                    ids: &ids,
                    active: &active,
                    weights: &weights,
                    check: &check,
                    gens: &gens,
                    slots: &main_slots,
                },
                &mut defects,
            )?;
        }
        // Fixture-driven end-to-end: route_row ids/weights for every row at
        // rows <= 512, and for the coprime-stride sample at 4096.
        let sample = sample_rows(rows);
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            if rows <= 512 || sample.contains(&r) {
                let routed = reference::route_row(&fx, r);
                ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
                weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
            } else {
                for kk in 0..top_k {
                    ids[r * top_k + kk] = ((r * top_k + kk) % experts) as i32;
                    weights[r * top_k + kk] = bf16::from_f32(0.1);
                }
            }
        }
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "routed",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // rows=16384: 131072 assignments drive the permute/scatter grids, the
    // count loop and the largest per-expert GEMM2 segments; 16-row coprime
    // sample checks like the 512/4096 arms.
    {
        let rows = 16384usize;
        let check = sample_rows(rows);
        let active = all_active(rows, top_k);
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "uniform",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        let (ids, weights) = planted_skewed(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "skewed",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // Flint geometry: routed experts use I=64 while the always-on shared
    // expert uses I=128. The old single-width path read past each routed
    // down-projection row.
    {
        let mut mixed_dims = MoeDims::new(2, 16, 4, 128, 64);
        mixed_dims.shared_inter = 128;
        let mixed = reference::fixture(mixed_dims, 11);
        let (mi, msi, mh, mk, me) = (
            mixed.dims.inter,
            mixed.dims.shared_inter,
            mixed.dims.hidden,
            mixed.dims.top_k,
            mixed.dims.experts,
        );
        let x_m = testing::upload_device(&d, mixed.x.clone())?;
        let gu_m = testing::upload_device(&d, mixed.gate_up.clone())?;
        let dn_m = testing::upload_device(&d, mixed.down.clone())?;
        let sg_m = testing::upload_device(&d, mixed.shared_gate.clone())?;
        let su_m = testing::upload_device(&d, mixed.shared_up.clone())?;
        let sd_m = testing::upload_device(&d, mixed.shared_down.clone())?;
        let seg_m = testing::upload_device(&d, mixed.shared_expert_gate.clone())?;
        d.finish_upload()?;
        let routed0 = reference::route_row(&mixed, 0);
        let routed1 = reference::route_row(&mixed, 1);
        let mut ids_host_m = routed0.ids.clone();
        ids_host_m.extend_from_slice(&routed1.ids);
        let mut weights_host_m = routed0.weights.clone();
        weights_host_m.extend_from_slice(&routed1.weights);
        let active_m = vec![1u32; 2 * mk];
        let generations_m = vec![1u64; me];
        let valid_m = vec![1u32; me];
        let gu_base_m = gu_m.device_ptr(s).0;
        let dn_base_m = dn_m.device_ptr(s).0;
        let gu_stride_m = (2 * mi * mh * 2) as u64;
        let dn_stride_m = (mh * mi * 2) as u64;
        let gu_table_m: Vec<u64> = (0..me)
            .map(|expert| gu_base_m + expert as u64 * gu_stride_m)
            .collect();
        let dn_table_m: Vec<u64> = (0..me)
            .map(|expert| dn_base_m + expert as u64 * dn_stride_m)
            .collect();
        let gu_table_dev = testing::upload(s, gu_table_m.clone())?;
        let dn_table_dev = testing::upload(s, dn_table_m.clone())?;
        let ids_m = testing::upload(s, ids_host_m.clone())?;
        let weights_m = testing::upload(s, weights_host_m.clone())?;
        let valid_dev_m = testing::upload(s, valid_m)?;
        let generations_dev_m = testing::upload(s, generations_m)?;
        let assignment_gen_m = testing::upload(s, vec![1u64; 2 * mk])?;
        let active_dev_m = testing::upload(s, active_m)?;
        let contributions_buf_m = testing::zeros::<bf16>(s, 2 * mk * mh)?;
        let done_buf_m = testing::zeros::<u32>(s, 2 * mk)?;
        let contributions_m = testing::view(
            &contributions_buf_m,
            s,
            [2, mk as u32, mh as u32],
            [(mk * mh) as u64, mh as u64, 1],
        )?;
        let done_m = testing::mut_view(&done_buf_m, s, [2, mk as u32], [mk as u64, 1])?;
        let scratch_bytes_m = prefill_scratch_bytes_mixed(2, 2, mk, me, mh, (mi, msi), None)?;
        let scratch_m = testing::zeros::<u8>(s, scratch_bytes_m as usize)?;
        let scratch_view_m = Scratch {
            ptr: scratch_m.device_ptr(s).0,
            bytes: scratch_bytes_m,
        };
        let y_m = testing::zeros::<bf16>(s, 2 * mh)?;
        let input_m = MoePrefill {
            expert_inter: mi as u32,
            x: testing::dense(&x_m, s, 2, mh as u32)?,
            ids: testing::dense(&ids_m, s, 2, mk as u32)?,
            active: testing::dense(&active_dev_m, s, 2, mk as u32)?,
            weights: testing::dense(&weights_m, s, 2, mk as u32)?,
            slots_gate_up: testing::view(&gu_table_dev, s, [me as u32], [1])?,
            slots_down: testing::view(&dn_table_dev, s, [me as u32], [1])?,
            slot_valid: testing::view(&valid_dev_m, s, [me as u32], [1])?,
            slot_generation: testing::view(&generations_dev_m, s, [me as u32], [1])?,
            assignment_gen: testing::dense(&assignment_gen_m, s, 2, mk as u32)?,
            slots_gate_up_host: &gu_table_m,
            slots_down_host: &dn_table_m,
            shared_gate: testing::dense(&sg_m, s, msi as u32, mh as u32)?,
            shared_up: testing::dense(&su_m, s, msi as u32, mh as u32)?,
            shared_down: testing::dense(&sd_m, s, mh as u32, msi as u32)?,
            shared_expert_gate: Some(testing::view(&seg_m, s, [mh as u32], [1])?),
            contributions: contributions_m,
            done: done_m,
            y: testing::dense_mut(&y_m, s, 2, mh as u32)?,
        };
        ops.prefill(s, input_m, &scratch_view_m)?;
        s.synchronize()?;
        let got_m = s.clone_dtoh(&y_m)?;
        let want_m = reference::moe_row_ids(
            &mixed,
            0,
            &routed0.ids,
            &routed0.weights,
            &(0..mk).collect::<Vec<_>>(),
            reference::Combine::Fp32,
        );
        let (diff_m, _) = crate::verify::max_abs_rmse(
            &format!("moe.prefill.mixed.i{mi}.s{msi}"),
            &got_m[..mh],
            &want_m,
        )?;
        let tol_m = reference::tolerance(&mixed, &[0])?;
        if diff_m > f64::from(tol_m) {
            defects.push(format!(
                "mixed prefill expert_inter={mi} shared_inter={msi} max_diff={diff_m:e} tol={tol_m:e}"
            ));
        } else {
            println!(
                "MOE_PREFILL_MIXED expert_inter={mi} shared_inter={msi} max_diff={diff_m:e} tol={tol_m:e} PASS"
            );
        }
    }

    // Partial-active cohort at rows=37: every 5th assignment inactive; the
    // reference computes exactly the kept choices of each row.
    {
        let rows = 37usize;
        let check: Vec<usize> = (0..rows).collect();
        let mut active = all_active(rows, top_k);
        for (a, v) in active.iter_mut().enumerate() {
            if a % 5 == 0 {
                *v = 0;
            }
        }
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "partial-active",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // All-inactive cohort at rows=2: active_total == 0 skips the routed
    // problems and the combine writes the gated shared expert only.
    {
        let rows = 2usize;
        let check: Vec<usize> = (0..rows).collect();
        let active = vec![0u32; rows * top_k];
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        case.run(
            Arm {
                label: "all-inactive",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
    }

    // Negative controls at rows=37 (uniform arm covers every expert, so
    // experts 3 and 17 receive rows).
    {
        let rows = 37usize;
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let active = all_active(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        let tol = planted_noise(&fx, &ids, &weights, &active, &(0..rows).collect::<Vec<_>>())?
            .tolerance()?;
        let mut swapped_gu = main_gu.clone();
        let mut swapped_dn = main_dn.clone();
        swapped_gu.swap(3, 17);
        swapped_dn.swap(3, 17);
        let swapped = device_slots(
            s,
            swapped_gu,
            swapped_dn,
            vec![1u32; experts],
            vec![1u64; experts],
        )?;
        let diff = control_diff(&case, rows, &ids, &active, &weights, &gens, &swapped)?;
        anyhow::ensure!(
            diff > f64::from(tol),
            "swapped slot-table control was not detected: {diff:.6} <= {tol:.6}"
        );

        // Gate/up split off-by-one: every expert block of gate_up rolled by
        // one row.
        let mut rolled = fx.gate_up.clone();
        for e in 0..experts {
            let base = e * 2 * inter * hidden;
            for j in 0..2 * inter {
                let src = base + ((j + 1) % (2 * inter)) * hidden;
                let dst = base + j * hidden;
                rolled.copy_within(src..src + hidden, dst);
            }
        }
        let rolled_buf: CudaSlice<bf16> = s.clone_htod(rolled.as_slice())?;
        let (rolled_ptr, _gr) = rolled_buf.device_ptr(s);
        let rolled_slots = device_slots(
            s,
            (0..experts)
                .map(|e| rolled_ptr + e as u64 * gu_stride)
                .collect(),
            main_dn.clone(),
            vec![1u32; experts],
            vec![1u64; experts],
        )?;
        let diff = control_diff(&case, rows, &ids, &active, &weights, &gens, &rolled_slots)?;
        anyhow::ensure!(
            diff > f64::from(tol),
            "rolled gate/up split control was not detected: {diff:.6} <= {tol:.6}"
        );
    }

    // Eviction-reuse control: all assignments route to the hot expert, whose
    // weights move to a new device buffer scaled by 1.25 (bf16 round) with
    // the slot generation bumped to 2; the relaunch must read the replaced
    // weights. Each checked row has a measured combine-order spread and BF16 ulp bound.
    {
        let rows = 37usize;
        let (fx2, ids, weights) = eviction_fixture(&fx, rows);
        let check: Vec<usize> = (0..rows).collect();
        let active = all_active(rows, top_k);
        let tol_evict = planted_noise(&fx2, &ids, &weights, &active, &check)?.tolerance()?;
        let gens = vec![1u64; rows * top_k];
        let ev_case = GpuCase {
            s: case.s,
            ops: case.ops,
            fx: case.fx,
            scratch: case.scratch,
            shared: case.shared,
            routed_weight: case.routed_weight,
        };
        ev_case.run(
            Arm {
                label: "eviction-before",
                rows,
                ids: &ids,
                active: &active,
                weights: &weights,
                check: &check,
                gens: &gens,
                slots: &main_slots,
            },
            &mut defects,
        )?;
        let scale_block = |src: &[bf16], e: usize, rows_n: usize, width: usize| -> Vec<bf16> {
            let mut out = src[e * rows_n * width..(e + 1) * rows_n * width].to_vec();
            for v in &mut out {
                *v = bf16::from_f32(v.to_f32() * 1.25);
            }
            out
        };
        let hot_gu = scale_block(&fx.gate_up, HOT_EXPERT, 2 * inter, hidden);
        let hot_dn = scale_block(&fx.down, HOT_EXPERT, hidden, inter);
        let hot_gu_buf: CudaSlice<bf16> = s.clone_htod(&hot_gu)?;
        let hot_dn_buf: CudaSlice<bf16> = s.clone_htod(&hot_dn)?;
        let (hot_gu_ptr, _h1) = hot_gu_buf.device_ptr(s);
        let (hot_dn_ptr, _h2) = hot_dn_buf.device_ptr(s);
        let mut ev_gu = main_gu.clone();
        let mut ev_dn = main_dn.clone();
        ev_gu[HOT_EXPERT] = hot_gu_ptr;
        ev_dn[HOT_EXPERT] = hot_dn_ptr;
        // Only the replaced slot advances to generation 2; the snapshot each
        // assignment carries comes from the table observed at routing time.
        let mut ev_gen = vec![1u64; experts];
        ev_gen[HOT_EXPERT] = 2;
        let mut snapshot = vec![1u64; rows * top_k];
        for r in 0..rows {
            snapshot[r * top_k] = 2;
        }
        let evicted = device_slots(s, ev_gu, ev_dn, vec![1u32; experts], ev_gen)?;
        let case_bufs = case.bufs(rows, &ids, &active, &weights, &snapshot)?;
        let y_view = testing::dense_mut(&case_bufs.y, s, rows as u32, hidden as u32)?;
        let input = moe_input(s, case.fx, rows, &case_bufs, &evicted, case.shared, y_view)?;
        case.ops.prefill(s, input, case.scratch)?;
        s.synchronize()?;
        let y = s.clone_dtoh(&case_bufs.y)?;
        let all: Vec<usize> = (0..top_k).collect();
        let (mut new_diff, mut old_diff) = (0.0f32, 0.0f32);
        for row in 0..rows {
            let ids_row = &ids[row * top_k..(row + 1) * top_k];
            let weights_row = &weights[row * top_k..(row + 1) * top_k];
            let expected_new =
                reference::moe_row_ids(&fx2, row, ids_row, weights_row, &all, Combine::Fp32);
            let expected_old =
                reference::moe_row_ids(&fx, row, ids_row, weights_row, &all, Combine::Fp32);
            for c in 0..hidden {
                let got = y[row * hidden + c].to_f32();
                new_diff = new_diff.max((got - expected_new[c].to_f32()).abs());
                old_diff = old_diff.max((got - expected_old[c].to_f32()).abs());
            }
        }
        eprintln!(
            "moe_prefill eviction-reuse rows={rows} expert={HOT_EXPERT} generation=2 new-weight max_diff={new_diff:.6} old-weight max_diff={old_diff:.6} tol={tol_evict:.6}"
        );
        if new_diff > tol_evict {
            defects.push(format!(
                "eviction-reuse new-weight {new_diff:.6} > tol {tol_evict:.6}"
            ));
        }
        anyhow::ensure!(
            old_diff > tol_evict,
            "eviction-reuse matched the old weights: new {new_diff:.6} old {old_diff:.6} tol {tol_evict:.6}"
        );
    }

    // K2 duplicate-pos_of mutant: after a clean all-active contribute, the
    // real moe_scatter is re-launched over a planted pos_of where choice 1
    // of row 0 points at choice 0's Y_perm row; the joined output must move
    // beyond the frozen tolerance (two active assignments reading one
    // Y_perm row).
    {
        let rows = 37usize;
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let active = all_active(rows, top_k);
        let gens = vec![1u64; rows * top_k];
        let tol = planted_noise(&fx, &ids, &weights, &active, &(0..rows).collect::<Vec<_>>())?
            .tolerance()?;
        let combine_ops = CombineOps::new(&d.ctx)?;
        let ctx = GateCtx {
            s,
            ops: &ops,
            combine: &combine_ops,
            fx: &fx,
            slots: &main_slots,
            shared: &shared,
            scratch: &scratch,
        };
        let shared_out = capture_shared_out(&ctx, rows, &ids, &active, &weights, &gens)?;
        let cohort = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        let bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &gens)?;
        let input = contribute_input(s, &fx, rows, &bufs, &main_slots, &shared, &cohort)?;
        ops.prefill_contribute(s, input, &scratch)?;
        s.synchronize()?;
        let layout = prefill_layout(rows, rows, top_k, experts, hidden, inter, None)?;
        let mut pos_of = vec![0i32; rows * top_k];
        raw_dtoh(s, scratch.ptr + layout.pos_of, &mut pos_of)?;
        let planted = (pos_of[0], pos_of[1]);
        pos_of[1] = pos_of[0];
        raw_htod(s, scratch.ptr + layout.pos_of + 4, &pos_of[1..2])?;
        let module = cubin::module(&d.ctx, "moe_prefill")?;
        let scatter = module.load_function("moe_scatter")?;
        let (contributions_ptr, _gc) = cohort.contributions.device_ptr(s);
        let (weights_ptr, _gw) = bufs.weights.device_ptr(s);
        unsafe {
            s.launch_builder(&scatter)
                .arg(&(scratch.ptr + layout.y_perm))
                .arg(&weights_ptr)
                .arg(&(scratch.ptr + layout.pos_of))
                .arg(&(scratch.ptr + layout.compact_active))
                .arg(&contributions_ptr)
                .arg(&((rows * top_k) as i64))
                .arg(&(hidden as i64))
                .arg(&((rows * top_k) as i32))
                .launch(grid(rows * top_k, 256))?;
        }
        s.synchronize()?;
        let bits = join_combine(
            &ctx,
            rows,
            &bufs,
            &shared_out,
            &cohort.contributions,
            &cohort.done,
        )?;
        let mut row0_diff = 0.0f64;
        let mut max_diff = 0.0f64;
        for row in 0..rows {
            let expected = reference::moe_row_ids(
                &fx,
                row,
                &ids[row * top_k..(row + 1) * top_k],
                &weights[row * top_k..(row + 1) * top_k],
                &(0..top_k).collect::<Vec<_>>(),
                Combine::Fp32,
            );
            let got_row: Vec<bf16> = bits[row * hidden..(row + 1) * hidden]
                .iter()
                .copied()
                .map(bf16::from_bits)
                .collect();
            let (row_diff, _) = crate::verify::max_abs_rmse(
                &format!("moe.prefill.pos_of.r{row}"),
                &got_row,
                &expected,
            )?;
            if row == 0 {
                row0_diff = row_diff;
            }
            max_diff = max_diff.max(row_diff);
        }
        eprintln!(
            "moe_prefill K2 duplicate-pos_of rows={rows} planted pos_of[1]={} (was {}) row0 max_diff={row0_diff:.6} max_diff={max_diff:.6} tol={:.6}",
            planted.0, planted.1, tol
        );
        anyhow::ensure!(
            row0_diff > f64::from(tol) && max_diff > f64::from(tol),
            "duplicate pos_of was not detected: row0 {row0_diff:.6} max {max_diff:.6} <= tol {tol:.6}"
        );
    }

    // K4 two-cohort join, two partitions of the routed rows=37 input into
    // ONE caller-owned contributions/done pair plus one wrapper-style join
    // with the union mask. The FAIL predicate is the production cohort
    // form: split by expert id parity (every expert's rows wholly in one
    // cohort). The choice-parity split is reported only (first differing
    // word if any).
    {
        let rows = 37usize;
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        let combine_ops = CombineOps::new(&d.ctx)?;
        let ctx = GateCtx {
            s,
            ops: &ops,
            combine: &combine_ops,
            fx: &fx,
            slots: &main_slots,
            shared: &shared,
            scratch: &scratch,
        };
        let shared_out =
            capture_shared_out(&ctx, rows, &ids, &all_active(rows, top_k), &weights, &gens)?;
        let single = join_bits(
            &ctx,
            rows,
            &ids,
            &weights,
            &gens,
            &shared_out,
            &[all_active(rows, top_k)],
        )?;
        let mut by_expert = (vec![0u32; rows * top_k], vec![0u32; rows * top_k]);
        for (a, &id) in ids.iter().enumerate() {
            if id % 2 == 0 {
                by_expert.0[a] = 1;
            } else {
                by_expert.1[a] = 1;
            }
        }
        let expert_split = join_bits(
            &ctx,
            rows,
            &ids,
            &weights,
            &gens,
            &shared_out,
            &[by_expert.0, by_expert.1],
        )?;
        let expert_bad = single.iter().zip(&expert_split).position(|(a, b)| a != b);
        eprintln!(
            "moe_prefill K4 two-cohort join rows={rows} cohorts=expert-parity words={} first_differing_word={:?} (FAIL predicate)",
            single.len(),
            expert_bad
        );
        anyhow::ensure!(
            expert_bad.is_none(),
            "expert-parity two-cohort join is not bitwise equal to the single cohort: first differing word {expert_bad:?} of {}",
            single.len()
        );
        let mut even = vec![0u32; rows * top_k];
        let mut odd = vec![0u32; rows * top_k];
        for a in 0..rows * top_k {
            if a % 2 == 0 {
                even[a] = 1;
            } else {
                odd[a] = 1;
            }
        }
        let split = join_bits(&ctx, rows, &ids, &weights, &gens, &shared_out, &[even, odd])?;
        let first_bad = single.iter().zip(&split).position(|(a, b)| a != b);
        eprintln!(
            "moe_prefill K4 two-cohort join rows={rows} cohorts=choice-parity words={} first_differing_word={:?} (reported result, not a FAIL predicate)",
            single.len(),
            first_bad
        );
    }

    // K5c seam cell (child-isolated so a trap cannot cascade): two
    // contribute cohorts plus a CPU-completed choice set merged on host into
    // the caller-owned buffers, then prefill_finish — bitwise equal to the
    // wrapper.
    {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "moe_prefill_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("FF_Q38_GPU_WINDOW", "granted")
            .env("FF_MOE_CHILD", "k5c")
            .status()?;
        anyhow::ensure!(status.success(), "K5c seam child failed: {status:?}");
    }

    anyhow::ensure!(defects.is_empty(), "recorded defects: {defects:?}");
    Ok(())
}

/// True when the error chain reports the device-side trap's launch failure.
#[cfg(feature = "cuda")]
fn trap_launched(err: &anyhow::Error) -> bool {
    const MARKERS: [&str; 4] = [
        "illegal instruction",
        "launch failed",
        "unspecified launch failure",
        "assert",
    ];
    err.chain().any(|cause| {
        let text = cause.to_string().to_lowercase();
        MARKERS.iter().any(|marker| text.contains(marker))
    })
}

#[cfg(feature = "rocm")]
fn trap_launched(err: &anyhow::Error) -> bool {
    err.downcast_ref::<crate::backend::hip::RuntimeError>()
        .is_some_and(|error| error.status == 719)
}

/// Child shared setup: fixture-sized slot tables, shared expert buffers and
/// scratch. Returns the weight buffers so their device storage outlives the
/// launch.
struct ChildSetup {
    slots: DeviceSlots,
    shared: SharedBufs,
    scratch: Scratch,
    _weights: (CudaSlice<bf16>, CudaSlice<bf16>),
    _scratch_buf: CudaSlice<u8>,
}

fn child_setup(s: &Arc<CudaStream>, fx: &MoeFixture, generation: Vec<u64>) -> Result<ChildSetup> {
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let gu_ptr = {
        let (ptr, _guard) = gu.device_ptr(s);
        ptr
    };
    let dn_ptr = {
        let (ptr, _guard) = dn.device_ptr(s);
        ptr
    };
    let slots = device_slots(
        s,
        (0..experts)
            .map(|e| gu_ptr + e as u64 * (2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts)
            .map(|e| dn_ptr + e as u64 * (hidden * inter * 2) as u64)
            .collect(),
        vec![1u32; experts],
        generation,
    )?;
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    let scratch_bytes = prefill_scratch_bytes(
        fx.dims.rows,
        fx.dims.rows,
        top_k,
        experts,
        hidden,
        inter,
        None,
    )?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let scratch_ptr = {
        let (ptr, _guard) = scratch_buf.device_ptr(s);
        ptr
    };
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    Ok(ChildSetup {
        slots,
        shared,
        scratch,
        _weights: (gu, dn),
        _scratch_buf: scratch_buf,
    })
}

/// Invalid slot snapshots, validity and packed capacities trap before expert output writes.
fn prefill_guard_child(mode: &str) -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::new(8, 16, 4, 32, 16), 0);
    let (experts, top_k, hidden) = (fx.dims.experts, fx.dims.top_k, fx.dims.hidden);
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let mut table_gen = vec![1u64; experts];
    table_gen[ids[0] as usize] = if mode == "slot-generation" { 0 } else { 2 };
    let mut snapshot: Vec<u64> = ids.iter().map(|&e| table_gen[e as usize]).collect();
    snapshot[0] = 1;
    let setup = child_setup(s, &fx, table_gen)?;
    if mode == "slot-valid" {
        let mut valid = vec![1u32; experts];
        valid[ids[0] as usize] = 2;
        raw_htod(s, setup.slots.valid.device_ptr(s).0, &valid)?;
    }
    let active = all_active(rows, top_k);
    let case_bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &snapshot)?;
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    let mut input = contribute_input(
        s,
        &fx,
        rows,
        &case_bufs,
        &setup.slots,
        &setup.shared,
        &cohort,
    )?;
    if mode != "stale" {
        input.mask_from_slots = true;
        input.assignment_gen = None;
    }
    if matches!(mode, "wave-count" | "compact-capacity") {
        let missing = if mode == "wave-count" { 1 } else { top_k };
        input.wave = Some((0, 0, (rows * top_k - missing) as u32));
    }
    match ops.prefill_contribute(s, input, &setup.scratch) {
        Ok(()) => anyhow::bail!("prefill guard {mode} did not trap"),
        Err(err) if trap_launched(&err) => std::process::exit(3),
        Err(err) => anyhow::bail!("prefill failed without the trap: {err:#}"),
    }
}

/// Duplicate expert ids within a row's active choices must trip the permute
/// guard. Exits 3 only on the trap's launch failure; every other outcome
/// fails the test (harness exit 101).
fn duplicate_ids_child() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::new(2, 16, 4, 32, 16), 0);
    let (experts, top_k, hidden) = (fx.dims.experts, fx.dims.top_k, fx.dims.hidden);
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let mut dup = ids.clone();
    dup[1] = dup[0];
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let setup = child_setup(s, &fx, vec![1u64; experts])?;
    let case_bufs = case_bufs(s, &fx, rows, &dup, &active, &weights, &gens)?;
    let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    let y_view = testing::dense_mut(&y, s, rows as u32, hidden as u32)?;
    let input = moe_input(
        s,
        &fx,
        rows,
        &case_bufs,
        &setup.slots,
        &setup.shared,
        y_view,
    )?;
    match ops.prefill(s, input, &setup.scratch) {
        Ok(_event) => anyhow::bail!("duplicate ids did not trap"),
        Err(err) if trap_launched(&err) => std::process::exit(3),
        Err(err) => anyhow::bail!("prefill failed without the trap: {err:#}"),
    }
}

/// pos_of[0] planted to `assignments` (out of range) before a direct
/// moe_scatter relaunch over the cohort's scratch; the scatter's position
/// guard must trap. Exits 3 only on the trap's launch failure; every other
/// outcome fails the test (harness exit 101).
fn pos_of_oob_child() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::new(8, 16, 4, 32, 16), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let setup = child_setup(s, &fx, vec![1u64; experts])?;
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    let bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &gens)?;
    let input = contribute_input(s, &fx, rows, &bufs, &setup.slots, &setup.shared, &cohort)?;
    ops.prefill_contribute(s, input, &setup.scratch)?;
    s.synchronize()?;
    let layout = prefill_layout(rows, rows, top_k, experts, hidden, inter, None)?;
    let planted = [(rows * top_k) as i32];
    raw_htod(s, setup.scratch.ptr + layout.pos_of, &planted)?;
    let module = cubin::module(&d.ctx, "moe_prefill")?;
    let scatter = module.load_function("moe_scatter")?;
    let (contributions_ptr, _gc) = cohort.contributions.device_ptr(s);
    let (weights_ptr, _gw) = bufs.weights.device_ptr(s);
    let launched = unsafe {
        s.launch_builder(&scatter)
            .arg(&(setup.scratch.ptr + layout.y_perm))
            .arg(&weights_ptr)
            .arg(&(setup.scratch.ptr + layout.pos_of))
            .arg(&(setup.scratch.ptr + layout.compact_active))
            .arg(&contributions_ptr)
            .arg(&((rows * top_k) as i64))
            .arg(&(hidden as i64))
            .arg(&((rows * top_k) as i32))
            .launch(grid(rows * top_k, 256))
    };
    let outcome = launched
        .and_then(|_| s.synchronize())
        .context("synchronize MoE guard control");
    eprintln!(
        "moe_prefill K2 out-of-range pos_of rows={rows} planted pos_of[0]={} assignments={}",
        planted[0],
        rows * top_k
    );
    match outcome {
        Ok(()) => anyhow::bail!("out-of-range pos_of did not trap"),
        Err(err) if trap_launched(&err) => std::process::exit(3),
        Err(err) => anyhow::bail!("scatter relaunch failed without the trap: {err:#}"),
    }
}

// Same isolation as the gate children: the parent makes no CUDA call.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_stale_generation_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    for mode in ["stale", "slot-generation", "slot-valid"] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "moe_prefill_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("FF_Q38_GPU_WINDOW", "granted")
            .env("FF_MOE_CHILD", mode)
            .status()?;
        anyhow::ensure!(
            status.code() == Some(3),
            "slot guard {mode} child exit {:?} != 3 (trap not proven)",
            status.code()
        );
        println!("PASS prefill_slot_guard mode={mode} child_exit=3");
    }
    Ok(())
}

// Parent for the duplicate-ids child; no CUDA call in the parent.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_duplicate_ids_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "moe_prefill_gpu",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("FF_Q38_GPU_WINDOW", "granted")
        .env("FF_MOE_CHILD", "dup")
        .status()?;
    anyhow::ensure!(
        status.code() == Some(3),
        "duplicate-ids child exit {:?} != 3 (the permute trap was not proven)",
        status.code()
    );
    Ok(())
}

// Parent for the out-of-range pos_of child; no CUDA call in the parent.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_pos_of_bounds_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "moe_prefill_gpu",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("FF_Q38_GPU_WINDOW", "granted")
        .env("FF_MOE_CHILD", "oobpos")
        .status()?;
    anyhow::ensure!(
        status.code() == Some(3),
        "out-of-range pos_of child exit {:?} != 3 (the scatter trap was not proven)",
        status.code()
    );
    Ok(())
}

#[test]
fn stage_accounting_is_pinned() {
    assert_eq!(super::prefill::stage_host_pinned_bytes(), 69_988);
    assert_eq!(super::prefill::stage_device_bytes(), 69_736);
}

fn check_compact_dispatch(
    d: &crate::backend::cuda::Device,
    module: &Arc<crate::backend::gpu::CudaModule>,
    dimensions: (usize, usize, usize),
    live: usize,
    from_slots: bool,
) -> Result<()> {
    let s = &d.stream;
    let (rows, hidden, experts) = dimensions;
    let top_k = 8usize;
    let assignments = rows * top_k;
    let mut ids: Vec<i32> = (0..assignments)
        .map(|a| ((a / top_k * 13 + a % top_k * 17) % (experts - 1) + 1) as i32)
        .collect();
    let mut active = vec![0u32; assignments];
    if live == assignments {
        active.fill(1);
    } else {
        for i in 0..live {
            let a = (i * 37 % rows) * top_k + i % top_k;
            active[a] = 1;
            ids[a] = 0;
        }
    }
    let expected_indices: Vec<i32> = active
        .iter()
        .enumerate()
        .filter_map(|(a, &v)| (v != 0).then_some(a as i32))
        .collect();
    anyhow::ensure!(
        expected_indices.len() == live,
        "compact fixture cardinality"
    );
    let mut want_counts = vec![0i32; experts];
    for &a in &expected_indices {
        want_counts[ids[a as usize] as usize] += 1;
    }
    let mut want_offsets = vec![0i32; experts + 1];
    for e in 0..experts {
        want_offsets[e + 1] = want_offsets[e] + want_counts[e];
    }
    let values: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i / hidden * 37 + i % hidden * 11) % 127) as f32 / 64.0 - 1.0))
        .collect();
    let weights: Vec<bf16> = (0..assignments)
        .map(|a| bf16::from_f32((a % 29 + 1) as f32 / 32.0))
        .collect();
    let mut valid = vec![1u32; experts];
    if from_slots && live != assignments {
        valid.fill(0);
        valid[0] = u32::from(live > 0);
    }
    let ids_d = s.clone_htod(&ids)?;
    let active_d = s.clone_htod(&active)?;
    let valid_d = s.clone_htod(&valid)?;
    let generation = s.clone_htod(&vec![3u64; experts])?;
    let assignment_gen = s.clone_htod(&vec![if from_slots { 0u64 } else { 3u64 }; assignments])?;
    let weights_d = s.clone_htod(&weights)?;
    let x = s.clone_htod(&values)?;
    let state = s.alloc_zeros::<u32>(MAX_EXPERTS + 2)?;
    let counts = s.alloc_zeros::<i32>(experts)?;
    let offsets = s.alloc_zeros::<i32>(experts + 1)?;
    let cursor = s.alloc_zeros::<i32>(experts)?;
    let total = s.alloc_zeros::<i32>(1)?;
    let compact = s.alloc_zeros::<i32>(live.max(1))?;
    let done = s.alloc_zeros::<u32>(assignments)?;
    let pos_of = s.alloc_zeros::<i32>(assignments)?;
    let permuted = s.alloc_zeros::<bf16>(live.max(1) * hidden)?;
    let sentinel = bf16::from_f32(-4.0);
    let contributions = s.clone_htod(&vec![sentinel; assignments * hidden])?;
    let count = module.load_function("moe_count_scan")?;
    let permute = module.load_function("moe_permute")?;
    let scatter = module.load_function("moe_scatter")?;
    #[cfg(feature = "cuda")]
    let sms = d.ctx.attribute(
        cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
    )? as usize;
    #[cfg(feature = "rocm")]
    let sms = d.ctx.properties.compute_units as usize;
    let limit = sms * count.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)? as usize;
    anyhow::ensure!(limit > 0, "compact count occupancy");
    let blocks = assignments.div_ceil(2048).max(1).min(limit);
    let copy_out = || -> Result<Vec<u16>> {
        if live > 0 {
            unsafe {
                s.launch_builder(&scatter)
                    .arg(&permuted.device_ptr(s).0)
                    .arg(&weights_d.device_ptr(s).0)
                    .arg(&pos_of.device_ptr(s).0)
                    .arg(&compact.device_ptr(s).0)
                    .arg(&contributions.device_ptr(s).0)
                    .arg(&(assignments as i64))
                    .arg(&(hidden as i64))
                    .arg(&(live as i32))
                    .launch(grid(live, 256))?;
            }
        }
        Ok(s.clone_dtoh(&contributions)?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    };
    let mut first = None;
    for repeat in 0..3 {
        raw_htod(s, done.device_ptr(s).0, &vec![0u32; assignments])?;
        raw_htod(
            s,
            contributions.device_ptr(s).0,
            &vec![sentinel; assignments * hidden],
        )?;
        let exact = if repeat == 2 { -1i32 } else { live as i32 };
        unsafe {
            s.launch_builder(&count)
                .arg(&ids_d.device_ptr(s).0)
                .arg(&active_d.device_ptr(s).0)
                .arg(&valid_d.device_ptr(s).0)
                .arg(&generation.device_ptr(s).0)
                .arg(&assignment_gen.device_ptr(s).0)
                .arg(&done.device_ptr(s).0)
                .arg(&state.device_ptr(s).0)
                .arg(&compact.device_ptr(s).0)
                .arg(&counts.device_ptr(s).0)
                .arg(&total.device_ptr(s).0)
                .arg(&offsets.device_ptr(s).0)
                .arg(&cursor.device_ptr(s).0)
                .arg(&(assignments as i64))
                .arg(&(experts as i32))
                .arg(&(top_k as i32))
                .arg(&(live as i32))
                .arg(&exact)
                .arg(&i32::from(from_slots))
                .launch(grid(blocks, 256))?;
        }
        anyhow::ensure!(
            s.clone_dtoh(&counts)? == want_counts,
            "compact counts repeat={repeat}"
        );
        let actual_offsets = s.clone_dtoh(&offsets)?;
        anyhow::ensure!(
            actual_offsets == want_offsets,
            "compact offsets repeat={repeat}"
        );
        anyhow::ensure!(
            s.clone_dtoh(&cursor)? == want_offsets[..experts],
            "compact initial cursors"
        );
        if experts > 32 && want_offsets[32] > 0 {
            let within_group = actual_offsets[32] - want_counts[..32].iter().sum::<i32>();
            anyhow::ensure!(
                within_group == 0 && actual_offsets[32] != within_group,
                "expert 32 fails to distinguish a dropped group carry"
            );
        }
        anyhow::ensure!(
            s.clone_dtoh(&total)? == [live as i32],
            "compact active total"
        );
        anyhow::ensure!(
            s.clone_dtoh(&state)?.iter().all(|&v| v == 0),
            "compact retirement state reset"
        );
        let mut indices = s.clone_dtoh(&compact)?;
        indices.truncate(live);
        let mut sorted = indices.clone();
        sorted.sort_unstable();
        anyhow::ensure!(sorted == expected_indices, "compact membership/bijection");
        if repeat == 1 && live > 0 {
            indices.reverse();
            raw_htod(s, compact.device_ptr(s).0, &indices)?;
        }
        unsafe {
            s.launch_builder(&permute)
                .arg(&ids_d.device_ptr(s).0)
                .arg(&x.device_ptr(s).0)
                .arg(&offsets.device_ptr(s).0)
                .arg(&cursor.device_ptr(s).0)
                .arg(&valid_d.device_ptr(s).0)
                .arg(&generation.device_ptr(s).0)
                .arg(&assignment_gen.device_ptr(s).0)
                .arg(&compact.device_ptr(s).0)
                .arg(&total.device_ptr(s).0)
                .arg(&done.device_ptr(s).0)
                .arg(&pos_of.device_ptr(s).0)
                .arg(&permuted.device_ptr(s).0)
                .arg(&(rows as i32))
                .arg(&(top_k as i32))
                .arg(&(experts as i32))
                .arg(&(hidden as i64))
                .arg(&i32::from(from_slots))
                .launch(grid(if exact < 0 { assignments } else { live.max(1) }, 256))?;
        }
        let got = copy_out()?;
        anyhow::ensure!(s.clone_dtoh(&done)? == active, "compact done mask");
        for (a, &is_active) in active.iter().enumerate() {
            for c in 0..hidden {
                let expected = if is_active != 0 {
                    bf16::from_f32(values[a / top_k * hidden + c].to_f32() * weights[a].to_f32())
                } else {
                    sentinel
                };
                anyhow::ensure!(
                    got[a * hidden + c] == expected.to_bits(),
                    "compact scatter a={a} c={c} repeat={repeat}"
                );
            }
        }
        if let Some(ref previous) = first {
            anyhow::ensure!(&got == previous, "compact three-run output identity");
        } else {
            first = Some(got);
        }
    }
    if live == 3 && !from_slots && rows == 16320 {
        let inactive = active.iter().position(|&v| v == 0).unwrap();
        raw_htod(s, compact.device_ptr(s).0, &[inactive as i32])?;
        raw_htod(
            s,
            contributions.device_ptr(s).0,
            &vec![sentinel; assignments * hidden],
        )?;
        let corrupted = copy_out()?;
        let changed = corrupted
            .iter()
            .zip(first.as_ref().unwrap())
            .filter(|(a, b)| a != b)
            .count();
        anyhow::ensure!(changed > 0, "compact-index corruption was not detected");
        println!("PASS compact_index_control rows={rows} output_mismatches={changed}");
    }
    println!(
        "PASS compact_dispatch rows={rows} hidden={hidden} assignments={assignments} active={live} from_slots={from_slots} count_ctas={blocks} repeats=3 counts_offsets_bits=0 output_bits=0"
    );
    Ok(())
}

fn check_prefix_boundaries(
    d: &crate::backend::cuda::Device,
    module: &Arc<crate::backend::gpu::CudaModule>,
) -> Result<()> {
    for experts in [31, 32, 33, 255, 256, 257, 1023, 1024] {
        for from_slots in [false, true] {
            for live in [0, 4, 2056] {
                check_compact_dispatch(d, module, (257, 8, experts), live, from_slots)?;
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "CUDA GPU, include the sm_86 cubin for the warp scan on Ada"]
fn prefill_warp_prefix_gpu() -> Result<()> {
    use cudarc::nvrtc::Ptx;
    let d = crate::backend::cuda::Device::new(0)?;
    let arch = cubin::capability(&d.ctx)?;
    let sm = if arch == 89 { 86 } else { arch };
    let bytes = cubin::bytes("moe_prefill", sm)
        .with_context(|| format!("missing sm_{sm} prefill cubin"))?;
    let module = d.ctx.load_module(Ptx::from_binary(bytes.to_vec()))?;
    check_prefix_boundaries(&d, &module)?;
    eprintln!(
        "PASS sm_{sm} two-CTA prefix scan across eight expert extents with exact cursors and carry control"
    );
    Ok(())
}

/// Small frozen case for the prefill racecheck: rows=64, E=16, K=4, H=128,
/// I=64 exercises count/scan/permute/GEMMs/silu/scatter/shared_scale/
/// combine once each within a sanitizer budget.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_racecheck_small_gpu() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let module = cubin::module(&d.ctx, "moe_prefill")?;
    for (rows, hidden, active) in [
        (1, 128, 0),
        (257, 2048, 2056),
        (16320, 128, 3),
        (16320, 128, 400),
        (19, 260, 3),
    ] {
        for from_slots in [false, true] {
            check_compact_dispatch(&d, &module, (rows, hidden, 256), active, from_slots)?;
        }
    }
    let s = &d.stream;
    check_prefix_boundaries(&d, &module)?;
    let fx = reference::fixture(MoeDims::new(64, 16, 4, 128, 64), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = gu.device_ptr(s);
    let (dn_ptr, _b) = dn.device_ptr(s);
    let table = testing::slots(
        s,
        experts,
        gu_ptr,
        (2 * inter * hidden * 2) as u64,
        dn_ptr,
        (hidden * inter * 2) as u64,
    )?;
    let sg: CudaSlice<bf16> = s.clone_htod(fx.shared_gate.as_slice())?;
    let su: CudaSlice<bf16> = s.clone_htod(fx.shared_up.as_slice())?;
    let sd: CudaSlice<bf16> = s.clone_htod(fx.shared_down.as_slice())?;
    let seg: CudaSlice<bf16> = s.clone_htod(fx.shared_expert_gate.as_slice())?;
    let scratch_bytes = prefill_scratch_bytes(64, 64, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _c) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let rows = fx.dims.rows;
    let (ids, weights) = planted_uniform(rows, experts, top_k);
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let x: CudaSlice<bf16> = s.clone_htod(fx.x.as_slice())?;
    let ids_buf: CudaSlice<i32> = s.clone_htod(&ids)?;
    let active_buf: CudaSlice<u32> = s.clone_htod(&active)?;
    let weights_buf: CudaSlice<bf16> = s.clone_htod(&weights)?;
    let gens_buf: CudaSlice<u64> = s.clone_htod(&gens)?;
    let contributions_buf: CudaSlice<bf16> = s.alloc_zeros(rows * top_k * hidden)?;
    let done_buf: CudaSlice<u32> = s.alloc_zeros(rows * top_k)?;
    let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    let y_view = testing::dense_mut(&y, s, rows as u32, hidden as u32)?;
    let input = MoePrefill {
        expert_inter: inter as u32,
        x: testing::dense(&x, s, rows as u32, hidden as u32)?,
        ids: testing::dense(&ids_buf, s, rows as u32, top_k as u32)?,
        active: testing::dense(&active_buf, s, rows as u32, top_k as u32)?,
        weights: testing::dense(&weights_buf, s, rows as u32, top_k as u32)?,
        assignment_gen: testing::dense(&gens_buf, s, rows as u32, top_k as u32)?,
        slots_gate_up: testing::view(&table.gate_up, s, [experts as u32], [1])?,
        slots_down: testing::view(&table.down, s, [experts as u32], [1])?,
        slot_valid: testing::view(&table.valid, s, [experts as u32], [1])?,
        slot_generation: testing::view(&table.generation, s, [experts as u32], [1])?,
        slots_gate_up_host: &gu_host_vecs(gu_ptr, experts, 2 * inter * hidden * 2).0,
        slots_down_host: &gu_host_vecs(dn_ptr, experts, hidden * inter * 2).1,
        shared_gate: testing::dense(&sg, s, inter as u32, hidden as u32)?,
        shared_up: testing::dense(&su, s, inter as u32, hidden as u32)?,
        shared_down: testing::dense(&sd, s, hidden as u32, inter as u32)?,
        shared_expert_gate: Some(testing::view(&seg, s, [hidden as u32], [1])?),
        contributions: testing::view(
            &contributions_buf,
            s,
            [rows as u32, top_k as u32, hidden as u32],
            [(top_k * hidden) as u64, hidden as u64, 1],
        )?,
        done: testing::mut_view(&done_buf, s, [rows as u32, top_k as u32], [top_k as u64, 1])?,
        y: y_view,
    };
    ops.prefill(s, input, &scratch)?;
    s.synchronize()?;
    Ok(())
}

fn gu_host_vecs(base: u64, experts: usize, stride: usize) -> (Vec<u64>, Vec<u64>) {
    let v: Vec<u64> = (0..experts as u64)
        .map(|e| base + e * stride as u64)
        .collect();
    (v.clone(), v)
}

// K5c mutant: a finish whose done bits were reset must fail the
// exactly-once combine check. Child runs contribute, zeroes one done bit,
// then prefill_finish; parent requires exit 3.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_reset_done_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    if std::env::var("FF_MOE_CHILD").as_deref() == Ok("resetdone") {
        let d = crate::backend::cuda::Device::new(0)?;
        let s = &d.stream;
        let fx = reference::fixture(MoeDims::minicpm47(8), 0);
        let (experts, top_k, hidden, inter) = (
            fx.dims.experts,
            fx.dims.top_k,
            fx.dims.hidden,
            fx.dims.inter,
        );
        let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
        let rows = fx.dims.rows;
        let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
        let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
        let (gu_ptr, _a) = gu.device_ptr(s);
        let (dn_ptr, _b) = dn.device_ptr(s);
        let gu_host: Vec<u64> = (0..experts as u64)
            .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
            .collect();
        let dn_host: Vec<u64> = (0..experts as u64)
            .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
            .collect();
        let slots = device_slots(
            s,
            gu_host,
            dn_host,
            vec![1u32; experts],
            vec![1u64; experts],
        )?;
        let scratch_bytes = prefill_scratch_bytes(rows, rows, top_k, experts, hidden, inter, None)?;
        let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
        let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
        let scratch = Scratch {
            ptr: scratch_ptr,
            bytes: scratch_bytes,
        };
        let shared = SharedBufs {
            sg: s.clone_htod(fx.shared_gate.as_slice())?,
            su: s.clone_htod(fx.shared_up.as_slice())?,
            sd: s.clone_htod(fx.shared_down.as_slice())?,
            seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
        };
        let (ids, weights) = planted_uniform(rows, experts, top_k);
        let gens = vec![1u64; rows * top_k];
        let mut cohort = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        let bufs = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &all_active(rows, top_k),
            &weights,
            &gens,
        )?;
        let input = contribute_input(s, &fx, rows, &bufs, &slots, &shared, &cohort)?;
        ops.prefill_contribute(s, input, &scratch)?;
        s.synchronize()?;
        let mut host_d: Vec<u32> = s.clone_dtoh(&cohort.done)?;
        host_d[0] = 0;
        s.memcpy_htod(&host_d, &mut cohort.done)?;
        let y: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
        let union = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &all_active(rows, top_k),
            &weights,
            &gens,
        )?;
        let fin = MoePrefillFinish {
            expert_inter: fx.dims.inter as u32,
            x: testing::dense(&union.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&union.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&union.active, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            experts: experts as u32,
            shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&y, s, rows as u32, hidden as u32)?,
        };
        let outcome = ops
            .prefill_finish(s, fin, &scratch)
            .and_then(|_| s.synchronize().context("synchronize MoE guard control"));
        eprintln!("moe_prefill reset-done child outcome: {outcome:?}");
        let trapped = match &outcome {
            Err(err) => {
                let text = format!("{err:#}");
                text.contains("illegal")
                    || text.contains("assert")
                    || text.contains("unspecified launch failure")
                    || text.contains("launch failed")
            }
            Ok(_) => false,
        };
        if trapped {
            std::process::exit(3);
        }
        anyhow::bail!("reset done did not fail the combine discriminantly: {outcome:?}")
    }
    let status = std::process::Command::new(std::env::current_exe()?)
        .args([
            "prefill_reset_done_gpu",
            "--ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("FF_Q38_GPU_WINDOW", "granted")
        .env("FF_MOE_CHILD", "resetdone")
        .status()?;
    anyhow::ensure!(!status.success(), "reset-done child exited successfully");
    anyhow::ensure!(
        status.code() == Some(3),
        "reset-done child must discriminate (exit 3), got {status:?}"
    );
    eprintln!(
        "moe_prefill reset-done child exit={:?} DETECTED",
        status.code()
    );
    Ok(())
}

/// K5c seam cell body, run via FF_MOE_CHILD=k5c.
fn k5c_seam_child() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let fx = reference::fixture(MoeDims::minicpm47(37), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let main_gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let main_dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = main_gu.device_ptr(s);
    let (dn_ptr, _b) = main_dn.device_ptr(s);
    let main_slots = device_slots(
        s,
        (0..experts as u64)
            .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts as u64)
            .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
            .collect(),
        vec![1u32; experts],
        vec![1u64; experts],
    )?;
    let scratch_bytes = prefill_scratch_bytes(37, 37, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    // Two contribute cohorts plus a CPU-completed choice set merged on host
    // into the same caller-owned buffers, then prefill_finish ==
    // the single wrapper run, bitwise.
    {
        let rows = 37usize;
        let mut ids = vec![0i32; rows * top_k];
        let mut weights = vec![bf16::ZERO; rows * top_k];
        for r in 0..rows {
            let routed = reference::route_row(&fx, r);
            ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
            weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
        }
        let gens = vec![1u64; rows * top_k];
        let y_wrap: CudaSlice<bf16> = {
            let bufs = case_bufs(
                s,
                &fx,
                rows,
                &ids,
                &all_active(rows, top_k),
                &weights,
                &gens,
            )?;
            let y = s.alloc_zeros(rows * hidden)?;
            let y_view = testing::dense_mut(&y, s, rows as u32, hidden as u32)?;
            let input = moe_input(s, &fx, rows, &bufs, &main_slots, &shared, y_view)?;
            ops.prefill(s, input, &scratch)?;
            s.synchronize()?;
            y
        };
        let mask = |pred: &dyn Fn(usize) -> bool| -> Vec<u32> {
            (0..rows * top_k)
                .map(|a| if pred(a) { 1 } else { 0 })
                .collect()
        };
        let cpu_set = mask(&|a| a % 3 == 0);
        let even = mask(&|a| a % 3 != 0 && ids[a] % 2 == 0);
        let odd = mask(&|a| a % 3 != 0 && ids[a] % 2 == 1);
        let mut cohort = CohortBufs {
            contributions: s.alloc_zeros(rows * top_k * hidden)?,
            done: s.alloc_zeros(rows * top_k)?,
        };
        for active in [&even, &odd] {
            let bufs = case_bufs(s, &fx, rows, &ids, active, &weights, &gens)?;
            let input = contribute_input(s, &fx, rows, &bufs, &main_slots, &shared, &cohort)?;
            ops.prefill_contribute(s, input, &scratch)?;
            s.synchronize()?;
        }
        // CPU completion stand-in: a third contribute restricted to the CPU
        // set, its bits round-tripped through host memory into the caller
        // buffers.
        {
            let tmp = CohortBufs {
                contributions: s.alloc_zeros(rows * top_k * hidden)?,
                done: s.alloc_zeros(rows * top_k)?,
            };
            let bufs = case_bufs(s, &fx, rows, &ids, &cpu_set, &weights, &gens)?;
            let input = contribute_input(s, &fx, rows, &bufs, &main_slots, &shared, &tmp)?;
            ops.prefill_contribute(s, input, &scratch)?;
            s.synchronize()?;
            let tmp_c: Vec<bf16> = s.clone_dtoh(&tmp.contributions)?;
            let tmp_d: Vec<u32> = s.clone_dtoh(&tmp.done)?;
            let mut host_c: Vec<bf16> = s.clone_dtoh(&cohort.contributions)?;
            let mut host_d: Vec<u32> = s.clone_dtoh(&cohort.done)?;
            for (a, &m) in cpu_set.iter().enumerate() {
                if m == 1 {
                    host_d[a] = tmp_d[a];
                    host_c[a * hidden..(a + 1) * hidden]
                        .copy_from_slice(&tmp_c[a * hidden..(a + 1) * hidden]);
                }
            }
            s.memcpy_htod(&host_c, &mut cohort.contributions)?;
            s.memcpy_htod(&host_d, &mut cohort.done)?;
            s.synchronize()?;
        }
        let y_fin: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
        let fin = {
            let union = case_bufs(
                s,
                &fx,
                rows,
                &ids,
                &all_active(rows, top_k),
                &weights,
                &gens,
            )?;
            let y_view = testing::dense_mut(&y_fin, s, rows as u32, hidden as u32)?;
            MoePrefillFinish {
                expert_inter: fx.dims.inter as u32,
                x: testing::dense(&union.x, s, rows as u32, hidden as u32)?,
                ids: testing::dense(&union.ids, s, rows as u32, top_k as u32)?,
                final_active: testing::dense(&union.active, s, rows as u32, top_k as u32)?,
                contributions: testing::view(
                    &cohort.contributions,
                    s,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?,
                done: testing::view(
                    &cohort.done,
                    s,
                    [rows as u32, top_k as u32],
                    [top_k as u64, 1],
                )?,
                experts: fx.dims.experts as u32,
                shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
                shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
                shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
                shared_expert_gate: Some(testing::view(&shared.seg, s, [hidden as u32], [1])?),
                y: y_view,
            }
        };
        ops.prefill_finish(s, fin, &scratch)?;
        s.synchronize()?;
        let wrap_bits: Vec<u16> = s.clone_dtoh(&y_wrap)?.iter().map(|v| v.to_bits()).collect();
        let fin_bits: Vec<u16> = s.clone_dtoh(&y_fin)?.iter().map(|v| v.to_bits()).collect();
        let first_bad = wrap_bits.iter().zip(&fin_bits).position(|(a, b)| a != b);
        eprintln!(
            "moe_prefill K5c seam rows={rows} cohorts=2+cpu words={} first_differing_word={:?}",
            wrap_bits.len(),
            first_bad
        );
        anyhow::ensure!(
            first_bad.is_none(),
            "K5c seam join is not bitwise equal to the wrapper: first differing word {first_bad:?} of {}",
            wrap_bits.len()
        );
    }
    Ok(())
}

#[test]
fn k5c_partition_is_disjoint_and_covers_all() {
    let top_k = 8usize;
    let rows = 37usize;
    let ids: Vec<i32> = (0..rows * top_k)
        .map(|a| ((a * 7 + 3) % 251) as i32)
        .collect();
    let cpu: Vec<bool> = (0..rows * top_k).map(|a| a % 3 == 0).collect();
    let even: Vec<bool> = (0..rows * top_k)
        .map(|a| a % 3 != 0 && ids[a] % 2 == 0)
        .collect();
    let odd: Vec<bool> = (0..rows * top_k)
        .map(|a| a % 3 != 0 && ids[a] % 2 == 1)
        .collect();
    for a in 0..rows * top_k {
        let n = cpu[a] as u8 + even[a] as u8 + odd[a] as u8;
        assert_eq!(n, 1, "assignment {a} covered {n} times");
    }
    // The host merge writes exactly the cpu rows: done word a and
    // contribution words [a*hidden, (a+1)*hidden).
    let hidden = 2048usize;
    let mut done = vec![0u32; rows * top_k];
    let mut contributions = vec![bf16::ZERO; rows * top_k * hidden];
    let tmp_d = vec![1u32; rows * top_k];
    let tmp_c = vec![bf16::ONE; rows * top_k * hidden];
    for (a, &m) in cpu.iter().enumerate() {
        if m {
            done[a] = tmp_d[a];
            contributions[a * hidden..(a + 1) * hidden]
                .copy_from_slice(&tmp_c[a * hidden..(a + 1) * hidden]);
        }
    }
    assert_eq!(
        done.iter().filter(|&&v| v == 1).count(),
        cpu.iter().filter(|&v| *v).count()
    );
    assert!(
        contributions
            .chunks(hidden)
            .enumerate()
            .all(|(a, c)| (c[0] == bf16::ONE) == cpu[a])
    );
}

/// H1 discriminator: three prefill calls queued back-to-back with no host
/// sync between them (the stage mirror is rewritten while earlier copies may
/// still be queued); the third output must equal three independent runs.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_stage_backtoback_gpu() -> Result<()> {
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let fx = reference::fixture(MoeDims::minicpm47(8), 0);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = gu.device_ptr(s);
    let (dn_ptr, _b) = dn.device_ptr(s);
    let slots = device_slots(
        s,
        (0..experts as u64)
            .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
            .collect(),
        (0..experts as u64)
            .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
            .collect(),
        vec![1u32; experts],
        vec![1u64; experts],
    )?;
    let scratch_bytes = prefill_scratch_bytes(
        fx.dims.rows,
        fx.dims.rows,
        top_k,
        experts,
        hidden,
        inter,
        None,
    )?;
    let mut scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let first = experts * 4;
    let end = first + d2h_window_words(experts) * 4;
    s.memcpy_htod(&vec![0xa5u8; end], &mut scratch_buf.slice_mut(..end))?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    let rows = fx.dims.rows;
    let (ids, weights) = planted_skewed(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let run_once = |y: &CudaSlice<bf16>| -> Result<()> {
        let bufs = case_bufs(
            s,
            &fx,
            rows,
            &ids,
            &all_active(rows, top_k),
            &weights,
            &gens,
        )?;
        let y_view = testing::dense_mut(y, s, rows as u32, hidden as u32)?;
        let input = moe_input(s, &fx, rows, &bufs, &slots, &shared, y_view)?;
        ops.prefill(s, input, &scratch)?;
        Ok(())
    };
    let mut queued: Vec<CudaSlice<bf16>> = Vec::new();
    for _ in 0..3 {
        let y = s.alloc_zeros(rows * hidden)?;
        run_once(&y)?;
        queued.push(y);
    }
    s.synchronize()?;
    let mut all_equal = true;
    for y in &queued {
        let a: Vec<u16> = s.clone_dtoh(y)?.iter().map(|v| v.to_bits()).collect();
        let b: Vec<u16> = s
            .clone_dtoh(&queued[0])?
            .iter()
            .map(|v| v.to_bits())
            .collect();
        if a != b {
            all_equal = false;
        }
    }
    anyhow::ensure!(
        all_equal,
        "back-to-back prefill outputs diverged: the stage mirror was rewritten before a queued copy completed"
    );
    let bytes = s.clone_dtoh(&scratch_buf.slice(first..end))?;
    let mut words: Vec<i32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| i32::from_ne_bytes(*v))
        .collect();
    let mut wanted = vec![0i32; experts];
    for &id in &ids {
        wanted[id as usize] += 1;
    }
    let (counts, active) = read_count_window(&words, experts)?;
    anyhow::ensure!(
        counts == wanted && active == ids.len() as u64,
        "count readback differs"
    );
    anyhow::ensure!(
        words[1] == i32::from_ne_bytes([0xa5; 4]),
        "count padding overwritten"
    );
    words[0] += 1;
    anyhow::ensure!(
        read_count_window(&words, experts).is_err(),
        "mismatched scan sentinel accepted"
    );
    eprintln!(
        "PASS prefill back-to-back outputs and {}-byte count window",
        bytes.len()
    );
    Ok(())
}

/// Packed and fixed waves agree for coprime spans at 256 and 2048 scratch rows.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_packed_waves_gpu() -> Result<()> {
    for mode in ["wave-count", "compact-capacity"] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "moe_prefill_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("FF_Q38_GPU_WINDOW", "granted")
            .env("FF_MOE_CHILD", mode)
            .status()?;
        anyhow::ensure!(
            status.code() == Some(3),
            "packed guard {mode} exit={status}"
        );
        println!("PASS prefill_packed_wave_count_control mode={mode} child_exit=3");
    }
    for wave_rows in [256, 2048] {
        prefill_packed_waves(wave_rows, false)?;
    }
    prefill_packed_waves(256, true)?;
    Ok(())
}

fn prefill_packed_waves(wave_rows: usize, grouped: bool) -> Result<()> {
    use crate::backend::cuda::contracts::view;
    use crate::experts::{
        catalogue::{ExpertGeometry, ExpertLayout},
        plan::{ServiceCell, ServiceTable},
        span::{SpanPlan, SpanRates},
    };
    use crate::model_spec::ExpertFormat;
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let first_wave_rows = 2 * wave_rows;
    let rows = first_wave_rows + 257;
    let mut fx = reference::fixture(MoeDims::minicpm47(rows), 19);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    // Confirm consecutive rows of fx.x carry distinct signal.
    for r in 0..rows - 1 {
        anyhow::ensure!(
            fx.x[r * hidden..(r + 1) * hidden] != fx.x[(r + 1) * hidden..(r + 2) * hidden],
            "fixture rows {r} and {} are identical",
            r + 1
        );
    }
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: experts as u32,
        hidden: hidden as u32,
        intermediate: inter as u32,
        top_k: top_k as u32,
    };
    let slot_bytes = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?.slot_bytes();
    let native_layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let fp8_slot = native_layout
        .fp8_slot()
        .ok_or_else(|| anyhow::anyhow!("native FP8 descriptor missing"))?;
    let mut native = vec![0u8; native_layout.slot_bytes() as usize * experts];
    let mut k_swapped_native = vec![0u8; native_layout.slot_bytes() as usize * experts];
    for (op_idx, (op, n, k, code_range, scale_range)) in [
        ("gate", inter, hidden, &fp8_slot.gate, &fp8_slot.gate_scale),
        ("up", inter, hidden, &fp8_slot.up, &fp8_slot.up_scale),
        ("down", hidden, inter, &fp8_slot.down, &fp8_slot.down_scale),
    ]
    .into_iter()
    .enumerate()
    {
        for e in 0..20 {
            let base = e * native_layout.slot_bytes() as usize;
            for row in 0..n {
                let scale =
                    bf16::from_f32(0.015625 * (1 + ((e * 5 + op_idx * 3 + row * 11) % 13)) as f32);
                let scale_at = base + scale_range.start as usize + row * 2;
                native[scale_at..scale_at + 2].copy_from_slice(&scale.to_le_bytes());
                k_swapped_native[scale_at..scale_at + 2].copy_from_slice(&scale.to_le_bytes());
                for col in 0..k {
                    let half = (col >> 5) & 1;
                    let mag =
                        1u8 + ((e * 17 + op_idx * 13 + row * 7 + col * 11 + half * 23) % 72) as u8;
                    let sign = if (e + row + col + half) % 3 == 0 {
                        0x80u8
                    } else {
                        0u8
                    };
                    let code = sign | mag;
                    native[base + code_range.start as usize + row * k + col] = code;
                    let value = crate::fp8::effective_weight(code, scale);
                    if op == "down" {
                        fx.down[(e * hidden + row) * inter + col] = value;
                    } else {
                        let offset = usize::from(op == "up") * inter;
                        fx.gate_up[(e * 2 * inter + offset + row) * hidden + col] = value;
                    }
                }
                for col in 0..k {
                    k_swapped_native[base + code_range.start as usize + row * k + col] =
                        native[base + code_range.start as usize + row * k + (col ^ 32)];
                }
            }
        }
    }
    anyhow::ensure!(
        k_swapped_native != native,
        "stage k-half swap control must perturb FP8 weight codes"
    );

    let mut cells = Vec::new();
    for workers in [1u32, 2] {
        for r in [1u32, 16, 256, 1024] {
            for exp in [1u32, 2] {
                cells.push(ServiceCell {
                    workers,
                    rows: r,
                    experts: exp,
                    seconds: f64::from(r) * 0.01 * f64::from(exp) / f64::from(workers),
                });
            }
        }
    }
    let service = ServiceTable::new("packed_wave_test", cells)?;
    let rates = SpanRates {
        cpu_row_limit: 16,
        service: &service,
        h2d_bytes_per_second: 1e10,
    };

    // Four resident and four staged choices per row; the final 257 rows contain tile boundaries.
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    let mut counts = vec![0u32; experts];
    const WAVE0_RESIDENT: [i32; 4] = [9, 12, 13, 14];
    for r in 0..rows {
        for c in 0..top_k {
            let expert = if c < 4 {
                if r < first_wave_rows {
                    if r < 11 && c == 0 {
                        10
                    } else if r < 11 && c == 1 {
                        11
                    } else {
                        WAVE0_RESIDENT[(r + c) & 3]
                    }
                } else {
                    let u = r - first_wave_rows;
                    match c {
                        0 => {
                            if u < 256 {
                                0
                            } else {
                                8
                            }
                        }
                        1 => {
                            if u < 65 {
                                1
                            } else if u < 129 {
                                2
                            } else if u < 162 {
                                3
                            } else if u < 194 {
                                4
                            } else if u < 225 {
                                5
                            } else if u < 242 {
                                6
                            } else {
                                7
                            }
                        }
                        2 => {
                            if u == 0 {
                                7
                            } else {
                                9
                            }
                        }
                        _ => 12,
                    }
                }
            } else {
                16 + ((r * 5 + (c - 4)) % 4) as i32
            };
            ids[r * top_k + c] = expert;
            counts[expert as usize] += 1;
            weights[r * top_k + c] =
                bf16::from_f32(0.0625 + 0.015625 * ((r * 13 + c * 7) % 11) as f32);
        }
    }
    anyhow::ensure!(
        counts[0..=8] == [256, 65, 64, 33, 32, 31, 17, 16, 1]
            && counts[10] == 11
            && counts[11] == 11
            && counts[16] > 16,
        "expected boundary expert counts [256,65,64,33,32,31,17,16,1] and lane16=11: counts={:?}",
        &counts[..20]
    );
    let mut resident = vec![false; experts];
    for flag in &mut resident[..15] {
        *flag = true;
    }
    let mut plan = SpanPlan::new(&geometry, slot_bytes, 2, 2)?
        .with_resident_group_size(if grouped { 4 } else { geometry.experts })?;
    plan.update(&counts, &resident, rows as u32, wave_rows as u32, &rates)?;
    plan.pack_waves(&counts, &ids)?;
    anyhow::ensure!(
        grouped
            || (plan.cohort_waves(0)?
                == [
                    (0, first_wave_rows as u32, (wave_rows * top_k) as u32),
                    (first_wave_rows as u32, 257, 1028),
                ]
                && plan.cohort_waves(1)?.len() == 1),
        "packed wave geometry differs at wave_rows={wave_rows}: c0={:?} c1={:?}",
        plan.cohort_waves(0)?,
        plan.cohort_waves(1)?
    );
    anyhow::ensure!(
        !grouped || plan.resident_cohort_count() == 4,
        "grouped fixture must execute four resident cohorts"
    );

    let mut cpu_arithmetic = vec![false; experts];
    cpu_arithmetic[10] = true;
    cpu_arithmetic[11] = true;
    anyhow::ensure!(
        cpu_arithmetic[10] && !cpu_arithmetic[0] && !cpu_arithmetic[8] && !cpu_arithmetic[16],
        "expected both lane16 (true) and tensor-core GEMM (false) in cpu_arithmetic"
    );

    let ops = PrefillOps::new(&d.ctx, s, ExpertFormat::Bf16)?;
    let fp8_ops = PrefillOps::new(&d.ctx, s, ExpertFormat::Fp8W8a16)?;
    let total_cohorts = plan.resident_cohort_count() + plan.cohort_count() as usize;
    let cohort_sets: Vec<Vec<u32>> = plan
        .resident_cohorts()
        .chain(plan.cohorts())
        .map(<[u32]>::to_vec)
        .collect();
    let multi_cohort_slots = |gu_addrs: &[u64], dn_addrs: &[u64]| -> Result<DeviceSlots> {
        let mut gu_all = vec![0u64; total_cohorts * experts];
        let mut dn_all = vec![0u64; total_cohorts * experts];
        let valid_all = vec![1u32; total_cohorts * experts];
        let gen_all = vec![1u64; total_cohorts * experts];
        for (cohort, set) in cohort_sets.iter().enumerate() {
            for e in 0..experts {
                let idx = cohort * experts + e;
                let src = if set.contains(&(e as u32)) {
                    e
                } else {
                    (e + cohort + 1) % experts
                };
                gu_all[idx] = gu_addrs[src];
                dn_all[idx] = dn_addrs[src];
            }
        }
        device_slots(s, gu_all, dn_all, valid_all, gen_all)
    };
    let gu: CudaSlice<bf16> = s.clone_htod(fx.gate_up.as_slice())?;
    let dn: CudaSlice<bf16> = s.clone_htod(fx.down.as_slice())?;
    let (gu_ptr, _a) = gu.device_ptr(s);
    let (dn_ptr, _b) = dn.device_ptr(s);
    let bf16_gu_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| gu_ptr + e * (2 * inter * hidden * 2) as u64)
        .collect();
    let bf16_dn_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| dn_ptr + e * (hidden * inter * 2) as u64)
        .collect();
    let slots = multi_cohort_slots(&bf16_gu_addrs, &bf16_dn_addrs)?;
    let native_buf: CudaSlice<u8> = s.clone_htod(&native)?;
    let (native_base, _nb) = native_buf.device_ptr(s);
    let native_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| native_base + e * native_layout.slot_bytes())
        .collect();
    let fp8_slots = multi_cohort_slots(&native_addrs, &native_addrs)?;
    let k_swapped_buf: CudaSlice<u8> = s.clone_htod(&k_swapped_native)?;
    let (k_swapped_base, _ksb) = k_swapped_buf.device_ptr(s);
    let k_swapped_addrs: Vec<u64> = (0..experts as u64)
        .map(|e| k_swapped_base + e * native_layout.slot_bytes())
        .collect();
    let k_swapped_slots = multi_cohort_slots(&k_swapped_addrs, &k_swapped_addrs)?;
    let shared = SharedBufs {
        sg: s.clone_htod(fx.shared_gate.as_slice())?,
        su: s.clone_htod(fx.shared_up.as_slice())?,
        sd: s.clone_htod(fx.shared_down.as_slice())?,
        seg: s.clone_htod(fx.shared_expert_gate.as_slice())?,
    };
    // Scratch holds wave_rows * top_k assignments and span-wide position indices.
    let scratch_bytes =
        prefill_scratch_bytes(wave_rows, rows, top_k, experts, hidden, inter, None)?;
    let scratch_buf: CudaSlice<u8> = s.alloc_zeros(scratch_bytes as usize)?;
    let (scratch_ptr, _gs) = scratch_buf.device_ptr(s);
    let scratch = Scratch {
        ptr: scratch_ptr,
        bytes: scratch_bytes,
    };

    let x_dev: CudaSlice<bf16> = s.clone_htod(&fx.x[..rows * hidden])?;
    let ids_dev: CudaSlice<i32> = s.clone_htod(&ids)?;
    let weights_dev: CudaSlice<bf16> = s.clone_htod(&weights)?;
    let gens_dev: CudaSlice<u64> = s.clone_htod(&vec![1u64; rows * top_k])?;
    let cohort_masks: Vec<CudaSlice<u32>> = cohort_sets
        .iter()
        .map(|set| {
            let mask: Vec<u32> = ids
                .iter()
                .map(|&e| u32::from(set.contains(&(e as u32))))
                .collect();
            s.clone_htod(&mask).context("upload MoE gate mask")
        })
        .collect::<Result<_>>()?;
    let copy_event = d.ctx.new_event(None)?;
    let reader_event = d.ctx.new_event(None)?;

    let run_waves = |run_ops: &PrefillOps,
                     run_slots: &DeviceSlots,
                     run_fp8_slot: Option<&crate::experts::catalogue::Fp8Slot>,
                     packed: bool,
                     shift_first_packed_wave: bool,
                     corrupt_cohort_offset: bool|
     -> Result<(Vec<u16>, Vec<u32>)> {
        let contributions: CudaSlice<bf16> = s.alloc_zeros(rows * top_k * hidden)?;
        let done: CudaSlice<u32> = s.alloc_zeros(rows * top_k)?;
        for (cohort, active_dev) in cohort_masks.iter().enumerate() {
            if cohort > 0 {
                copy_event.record(s)?;
            }
            let table_offset = if corrupt_cohort_offset && cohort == 1 {
                cohort * experts + experts
            } else {
                cohort * experts
            };
            let waves: Vec<(u32, u32, Option<u32>)> = if packed {
                plan.cohort_waves(cohort)?
                    .iter()
                    .map(|&(base, w_rows, active)| (base, w_rows, Some(active)))
                    .collect()
            } else {
                let fixed_rows = if wave_rows == 2048 { 16 } else { wave_rows };
                (0..rows as u32)
                    .step_by(fixed_rows)
                    .map(|base| (base, (fixed_rows as u32).min(rows as u32 - base), None))
                    .collect()
            };
            for (w_idx, (base, w_rows, wave_active)) in waves.into_iter().enumerate() {
                let x_base = if shift_first_packed_wave && cohort == 0 && w_idx == 1 {
                    base - 1
                } else {
                    base
                };
                let b = base as usize;
                run_ops.prefill_contribute(
                    s,
                    MoePrefillContribute {
                        mask_from_slots: false,
                        expert_inter: inter as u32,
                        cpu_arithmetic: &cpu_arithmetic,
                        fp8_slot: run_fp8_slot,
                        wave: wave_active.map(|a| (cohort, base, a)),
                        wait_copy: (cohort > 0 && w_idx == 0).then_some(&copy_event),
                        reader_event: Some(&reader_event),
                        x: view(
                            &x_dev,
                            s,
                            x_base as usize * hidden,
                            [w_rows, hidden as u32],
                            [hidden as u64, 1],
                        )?,
                        ids: view(
                            &ids_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?,
                        weights: view(
                            &weights_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?,
                        active: view(
                            active_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?,
                        assignment_gen: Some(view(
                            &gens_dev,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?),
                        slots_gate_up: view(
                            &run_slots.gu_dev,
                            s,
                            table_offset,
                            [experts as u32],
                            [1],
                        )?,
                        slots_down: view(
                            &run_slots.dn_dev,
                            s,
                            table_offset,
                            [experts as u32],
                            [1],
                        )?,
                        slot_valid: view(&run_slots.valid, s, table_offset, [experts as u32], [1])?,
                        slot_generation: view(
                            &run_slots.generation,
                            s,
                            table_offset,
                            [experts as u32],
                            [1],
                        )?,
                        slots_gate_up_host: &run_slots.gu_host
                            [table_offset..table_offset + experts],
                        slots_down_host: &run_slots.dn_host[table_offset..table_offset + experts],
                        shared_gate: testing::dense(&shared.sg, s, inter as u32, hidden as u32)?,
                        shared_up: testing::dense(&shared.su, s, inter as u32, hidden as u32)?,
                        shared_down: testing::dense(&shared.sd, s, hidden as u32, inter as u32)?,
                        shared_expert_gate: Some(testing::view(
                            &shared.seg,
                            s,
                            [hidden as u32],
                            [1],
                        )?),
                        contributions: view(
                            &contributions,
                            s,
                            b * top_k * hidden,
                            [w_rows, top_k as u32, hidden as u32],
                            [(top_k * hidden) as u64, hidden as u64, 1],
                        )?,
                        done: TensorMut(view(
                            &done,
                            s,
                            b * top_k,
                            [w_rows, top_k as u32],
                            [top_k as u64, 1],
                        )?),
                    },
                    &scratch,
                )?;
            }
        }
        s.synchronize()?;
        let bits = s
            .clone_dtoh(&contributions)?
            .into_iter()
            .map(|v| v.to_bits())
            .collect();
        let done_host = s.clone_dtoh(&done)?;
        Ok((bits, done_host))
    };

    let bf16_bits = if wave_rows == 256 {
        let (fixed_bits, fixed_done) = run_waves(&ops, &slots, None, false, false, false)?;
        let (packed_bits, packed_done) = run_waves(&ops, &slots, None, true, false, false)?;
        anyhow::ensure!(
            fixed_done.iter().all(|&d| d == 1) && packed_done.iter().all(|&d| d == 1),
            "incomplete done bits in fixed or packed wave run"
        );
        let diff_bits = fixed_bits
            .iter()
            .zip(&packed_bits)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "prefill_packed_waves_gpu bf16 rows={rows} cohorts={total_cohorts} c0_waves={} c1_waves={} diff_bits={diff_bits}",
            plan.cohort_waves(0)?.len(),
            plan.cohort_waves(1)?.len()
        );
        anyhow::ensure!(
            diff_bits == 0,
            "packed waves diverged from forced {wave_rows}-row waves: diff_bits={diff_bits}"
        );
        Some((fixed_bits, packed_bits))
    } else {
        None
    };

    let (fp8_fixed_bits, fp8_fixed_done) =
        run_waves(&fp8_ops, &fp8_slots, Some(fp8_slot), false, false, false)?;
    let (fp8_packed_bits, fp8_packed_done) =
        run_waves(&fp8_ops, &fp8_slots, Some(fp8_slot), true, false, false)?;
    anyhow::ensure!(
        fp8_fixed_done.iter().all(|&d| d == 1) && fp8_packed_done.iter().all(|&d| d == 1),
        "incomplete done bits in FP8 fixed or packed wave run"
    );
    let fp8_wave_diff = fp8_fixed_bits
        .iter()
        .zip(&fp8_packed_bits)
        .filter(|(a, b)| a != b)
        .count();
    let fp8_vs_bf16_diff = bf16_bits.as_ref().map(|(_, packed)| {
        fp8_packed_bits
            .iter()
            .zip(packed)
            .filter(|(a, b)| a != b)
            .count()
    });
    eprintln!(
        "prefill_packed_waves_gpu fp8 rows={rows} wave_rows={wave_rows} acts={:?} fp8_wave_diff_bits={fp8_wave_diff} fp8_vs_bf16_diff_bits={fp8_vs_bf16_diff:?}",
        &counts[0..=8]
    );
    anyhow::ensure!(
        fp8_wave_diff == 0 && fp8_vs_bf16_diff.is_none_or(|diff| diff == 0),
        "FP8 packed waves diverged: fp8_wave_diff={fp8_wave_diff} fp8_vs_bf16_diff={fp8_vs_bf16_diff:?}"
    );

    if let Some((fixed_bits, packed_bits)) = bf16_bits {
        // Control 0 (Step 2B): swap the two k-halves (col ^ 32) of each 64-K stage in FP8 codes; must FAIL (>0 differing bits).
        let (k_swapped_bits, _) = run_waves(
            &fp8_ops,
            &k_swapped_slots,
            Some(fp8_slot),
            true,
            false,
            false,
        )?;
        let k_swap_diff = fp8_packed_bits
            .iter()
            .zip(&k_swapped_bits)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "prefill_packed_waves_gpu fp8 stage k-half swap control k_swap_diff_bits={k_swap_diff} DETECTED"
        );
        anyhow::ensure!(
            k_swap_diff > 0,
            "FP8 stage k-half swap control was not detected"
        );

        if !grouped {
            // Control 1: plant an off-by-one wave base (shifted by 1 row); must FAIL (>0 differing bits).
            let (shifted_bits, _) = run_waves(&ops, &slots, None, true, true, false)?;
            let shifted_diff = fixed_bits
                .iter()
                .zip(&shifted_bits)
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "prefill_packed_waves_gpu off-by-one base control shifted_diff_bits={shifted_diff} DETECTED"
            );
            anyhow::ensure!(
                shifted_diff > 0,
                "off-by-one wave base control was not detected"
            );
        }

        // Control 3 (Step 2C): corrupted cohort slice offset (cohort * experts + experts); must FAIL (>0 differing bits).
        let (corrupted_cohort_bits, _) = run_waves(&ops, &slots, None, true, false, true)?;
        let cohort_offset_diff = packed_bits
            .iter()
            .zip(&corrupted_cohort_bits)
            .filter(|(a, b)| a != b)
            .count();
        let (fp8_corrupted_cohort_bits, _) =
            run_waves(&fp8_ops, &fp8_slots, Some(fp8_slot), true, false, true)?;
        let fp8_cohort_offset_diff = fp8_packed_bits
            .iter()
            .zip(&fp8_corrupted_cohort_bits)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!(
            "prefill_packed_waves_gpu cohort offset control bf16_diff_bits={cohort_offset_diff} fp8_diff_bits={fp8_cohort_offset_diff} DETECTED"
        );
        anyhow::ensure!(
            cohort_offset_diff > 0 && fp8_cohort_offset_diff > 0,
            "corrupted cohort slice offset control was not detected: bf16={cohort_offset_diff} fp8={fp8_cohort_offset_diff}"
        );
    }

    Ok(())
}

/// Deterministic unit-interval sample stream.
fn next_sample(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32) / 8388608.0 - 1.0
}

/// The routed sum of one row in the given expert order, FP32 per element.
fn routed_row_sum(
    contributions: &[bf16],
    row: usize,
    top_k: usize,
    hidden: usize,
    order: &[usize],
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for &choice in order {
        let src = &contributions[(row * top_k + choice) * hidden..][..hidden];
        for d in 0..hidden {
            acc[d] += src[d].to_f32();
        }
    }
    acc
}

/// The fused combine group against the unfused kernel sequence: the shared
/// scale, the combine and the residual add read as one in-place launch.
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn moe_combine_residual_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let combine = CombineOps::new(&d.ctx)?;
    let norm = cubin::module(&d.ctx, "norm")?;
    let residual_kernel = norm.load_function("residual")?;
    // The MiniCPM-V text tower MoE hidden extent and top_k.
    let (rows, top_k, hidden) = (512usize, 8usize, 2048usize);
    let count = rows * hidden;
    let mut state = 0x5eed_1234_u64;
    let mut samples = |n: usize| -> Vec<bf16> {
        (0..n)
            .map(|_| bf16::from_f32(next_sample(&mut state)))
            .collect()
    };
    let contributions_host = samples(rows * top_k * hidden);
    let shared_out_host = samples(count);
    let x_host = samples(count);
    let seg_host = samples(hidden);
    let residual_host = samples(count);
    let routed_host = samples(count);
    // Distinct expert ids per row, ascending order a permutation of the choices.
    let ids_host: Vec<i32> = (0..rows * top_k)
        .map(|i| ((i / top_k) * 7 + (i % top_k) * 13) as i32 % 256)
        .collect();
    // Every fifth choice of every row stays inactive.
    let active_host: Vec<u32> = (0..rows * top_k)
        .map(|i| u32::from((i / top_k + i % top_k) % 5 != 0))
        .collect();

    let contributions = testing::upload(s, contributions_host.clone())?;
    let shared_out = testing::upload(s, shared_out_host.clone())?;
    let x = testing::upload(s, x_host.clone())?;
    let seg = testing::upload(s, seg_host.clone())?;
    let routed_in = testing::upload(s, routed_host.clone())?;
    let ids = testing::upload(s, ids_host.clone())?;
    let active = testing::upload(s, active_host.clone())?;
    let done = testing::upload(s, active_host.clone())?;
    let contributions_view = testing::view(
        &contributions,
        s,
        [rows as u32, top_k as u32, hidden as u32],
        [(top_k * hidden) as u64, hidden as u64, 1],
    )?;
    let ids_view = testing::dense(&ids, s, rows as u32, top_k as u32)?;
    let active_view = testing::dense(&active, s, rows as u32, top_k as u32)?;
    let done_view = testing::dense(&done, s, rows as u32, top_k as u32)?;
    let shared_out_view = testing::dense(&shared_out, s, rows as u32, hidden as u32)?;
    let x_view = testing::dense(&x, s, rows as u32, hidden as u32)?;
    let seg_view = testing::view(&seg, s, [hidden as u32], [1])?;

    // The unfused sequence: the shared scale, the combine and the residual add.
    let scale: CudaSlice<bf16> = s.alloc_zeros(rows)?;
    let mut scale_view = testing::dense_mut(&scale, s, rows as u32, 1)?;
    combine.shared_scale(s, x_view, seg_view, &mut scale_view)?;
    let combined: CudaSlice<bf16> = s.alloc_zeros(count)?;
    combine.combine(
        s,
        &MoeCombine {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            scale: Some(scale_view),
            y: testing::dense_mut(&combined, s, rows as u32, hidden as u32)?,
        },
    )?;
    let mut expected: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut expected)?;
    unsafe {
        s.launch_builder(&residual_kernel)
            .arg(&mut expected)
            .arg(&combined)
            .arg(&(i32::try_from(count)?))
            .launch(crate::backend::cuda::ops::flat(count))?;
    }
    s.synchronize()?;

    // The fused combine writes the residual in place.
    let mut fused: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut fused)?;
    combine.combine_residual(
        s,
        &MoeCombineResidual {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            residual: Some(testing::dense_mut(&fused, s, rows as u32, hidden as u32)?),
            y_out: None,
        },
        1,
    )?;
    s.synchronize()?;
    let expected_host = s.clone_dtoh(&expected)?;
    let fused_host = s.clone_dtoh(&fused)?;
    let mismatches = expected_host
        .iter()
        .zip(&fused_host)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        mismatches == 0,
        "fused combine_residual differs from the unfused sequence in {mismatches} of {count} values"
    );

    // The fused peer join against the unfused join and residual add.
    let joined: CudaSlice<bf16> = s.alloc_zeros(count)?;
    combine.join_routed(
        s,
        &MoeJoinRouted {
            routed_in: testing::dense(&routed_in, s, rows as u32, hidden as u32)?,
            shared_out: shared_out_view,
            scale: Some(testing::dense(&scale, s, rows as u32, 1)?),
            y: testing::dense_mut(&joined, s, rows as u32, hidden as u32)?,
        },
    )?;
    let mut expected_join: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut expected_join)?;
    unsafe {
        s.launch_builder(&residual_kernel)
            .arg(&mut expected_join)
            .arg(&joined)
            .arg(&(i32::try_from(count)?))
            .launch(crate::backend::cuda::ops::flat(count))?;
    }
    let mut fused_join: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&residual_host, &mut fused_join)?;
    combine.join_routed_residual(
        s,
        &MoeJoinRoutedResidual {
            routed_in: testing::dense(&routed_in, s, rows as u32, hidden as u32)?,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            residual: Some(testing::dense_mut(
                &fused_join,
                s,
                rows as u32,
                hidden as u32,
            )?),
            y_out: None,
        },
        1,
    )?;
    s.synchronize()?;
    let expected_join_host = s.clone_dtoh(&expected_join)?;
    let fused_join_host = s.clone_dtoh(&fused_join)?;
    let join_mismatches = expected_join_host
        .iter()
        .zip(&fused_join_host)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        join_mismatches == 0,
        "fused join_routed_residual differs from the unfused sequence in {join_mismatches} of {count} values"
    );

    // The routed sum against the ascending expert order on the host.
    let routed_out: CudaSlice<bf16> = s.alloc_zeros(count)?;
    combine.combine_routed_prefill(
        s,
        &MoeCombineRouted {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            routed_out: testing::dense_mut(&routed_out, s, rows as u32, hidden as u32)?,
        },
    )?;
    s.synchronize()?;
    let routed_host_bits = s.clone_dtoh(&routed_out)?;
    let mut descending_rows = 0usize;
    for row in 0..rows {
        let mut order: Vec<usize> = (0..top_k)
            .filter(|&choice| active_host[row * top_k + choice] == 1)
            .collect();
        order.sort_by_key(|&choice| ids_host[row * top_k + choice]);
        let ascending = routed_row_sum(&contributions_host, row, top_k, hidden, &order);
        let mut reverse = order.clone();
        reverse.reverse();
        let descending = routed_row_sum(&contributions_host, row, top_k, hidden, &reverse);
        let mut ascending_mismatch = 0usize;
        let mut descending_mismatch = 0usize;
        for ((got, ascending), descending) in routed_host_bits[row * hidden..(row + 1) * hidden]
            .iter()
            .zip(&ascending)
            .zip(&descending)
        {
            if got.to_bits() != bf16::from_f32(*ascending).to_bits() {
                ascending_mismatch += 1;
            }
            if got.to_bits() != bf16::from_f32(*descending).to_bits() {
                descending_mismatch += 1;
            }
        }
        anyhow::ensure!(
            ascending_mismatch == 0,
            "routed row {row} differs from the ascending oracle in {ascending_mismatch} of {hidden} values"
        );
        if descending_mismatch > 0 {
            descending_rows += 1;
        }
    }
    let _ = descending_rows;
    // Order sensitivity of the comparator itself: an adversarial row whose
    // FP32 routed sum rounds differently by accumulation order.
    {
        let mut adversarial = vec![bf16::ZERO; 4 * 2];
        let big = bf16::from_f32(16_777_216.0);
        for d in 0..2 {
            adversarial[d] = big;
            adversarial[2 + d] = bf16::from_f32(1.0);
            adversarial[4 + d] = bf16::from_f32(-big.to_f32());
            adversarial[6 + d] = bf16::from_f32(1.0);
        }
        let ascending = routed_row_sum(&adversarial, 0, 4, 2, &[0, 1, 2, 3]);
        let descending = routed_row_sum(&adversarial, 0, 4, 2, &[3, 2, 1, 0]);
        let differ = (0..2)
            .filter(|&d| ascending[d].to_bits() != descending[d].to_bits())
            .count();
        anyhow::ensure!(
            differ > 0,
            "the comparator cannot distinguish accumulation order (adversarial row identical)"
        );
    }

    // Negative control: a perturbed residual lane must move and leave the
    // other lanes untouched.
    let mut perturbed_host = residual_host.clone();
    perturbed_host[7] = bf16::from_f32(perturbed_host[7].to_f32() * 0.5 + 0.25);
    let mut perturbed: CudaSlice<bf16> = s.alloc_zeros(count)?;
    s.memcpy_htod(&perturbed_host, &mut perturbed)?;
    combine.combine_residual(
        s,
        &MoeCombineResidual {
            ids: ids_view,
            final_active: active_view,
            done: done_view,
            contributions: contributions_view,
            shared_out: shared_out_view,
            x: x_view,
            shared_expert_gate: Some(seg_view),
            residual: Some(testing::dense_mut(
                &perturbed,
                s,
                rows as u32,
                hidden as u32,
            )?),
            y_out: None,
        },
        1,
    )?;
    s.synchronize()?;
    let perturbed_bits = s.clone_dtoh(&perturbed)?;
    let moved: Vec<usize> = (0..count)
        .filter(|&index| perturbed_bits[index].to_bits() != fused_host[index].to_bits())
        .collect();
    anyhow::ensure!(
        moved == vec![7],
        "the perturbed residual lane moved {moved:?} instead of the perturbed lane alone"
    );
    Ok(())
}

fn check_combine_residual_shape(
    s: &Arc<CudaStream>,
    combine: &CombineOps,
    dims: (usize, usize, usize),
    gated: bool,
    hidden_blocks: usize,
) -> Result<()> {
    use crate::backend::cuda::contracts::view;
    let (rows, top_k, hidden) = dims;
    let stride_x = hidden;
    let mut ids_h = Vec::with_capacity(rows * top_k);
    let mut active_h = Vec::with_capacity(rows * top_k);
    for r in 0..rows {
        for c in 0..top_k {
            ids_h.push(((r * 17 + c * 31 + 5) % 251) as i32);
            active_h.push(u32::from((r + c) % 5 != 0));
        }
    }
    let contrib_h: Vec<bf16> = (0..rows * top_k * hidden)
        .map(|i| bf16::from_f32(((i * 37 % 257) as f32 - 128.0) / 128.0))
        .collect();
    let shared_h: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i * 53 % 241) as f32 - 120.0) / 96.0))
        .collect();
    let x_padded_h: Vec<bf16> = (0..rows * stride_x)
        .map(|i| bf16::from_f32(((i * 71 % 233) as f32 - 116.0) / 64.0))
        .collect();
    let seg_h: Vec<bf16> = (0..hidden)
        .map(|i| bf16::from_f32(((i * 19 % 199) as f32 - 99.0) / 256.0))
        .collect();
    let res_init_h: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i * 43 % 229) as f32 - 114.0) / 32.0))
        .collect();

    let ids_d = s.clone_htod(&ids_h)?;
    let active_d = s.clone_htod(&active_h)?;
    let done_d = s.clone_htod(&active_h)?;
    let contrib_d = s.clone_htod(&contrib_h)?;
    let shared_d = s.clone_htod(&shared_h)?;
    let x_d = s.clone_htod(&x_padded_h)?;
    let seg_d = s.clone_htod(&seg_h)?;
    let x_view = view(
        &x_d,
        s,
        0,
        [rows as u32, hidden as u32],
        [stride_x as u64, 1],
    )?;
    let seg_view = testing::view(&seg_d, s, [hidden as u32], [1])?;

    let scale_d: CudaSlice<bf16> = s.alloc_zeros(rows)?;
    let mut scale_view = testing::dense_mut(&scale_d, s, rows as u32, 1)?;
    if gated {
        combine.shared_scale(s, x_view, seg_view, &mut scale_view)?;
    }
    let y_ref_d: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    combine.combine(
        s,
        &MoeCombine {
            ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
            done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &contrib_d,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
            x: x_view,
            shared_expert_gate: gated.then_some(seg_view),
            scale: gated.then_some(scale_view),
            y: testing::dense_mut(&y_ref_d, s, rows as u32, hidden as u32)?,
        },
    )?;
    s.synchronize()?;
    let y_ref = s.clone_dtoh(&y_ref_d)?;
    let res_ref: Vec<bf16> = res_init_h
        .iter()
        .zip(&y_ref)
        .map(|(&r, &y)| bf16::from_f32(r.to_f32() + y.to_f32()))
        .collect();

    {
        let res_d = s.clone_htod(&res_init_h)?;
        combine.combine_residual(
            s,
            &MoeCombineResidual {
                ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
                final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
                done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
                contributions: testing::view(
                    &contrib_d,
                    s,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?,
                shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
                x: x_view,
                shared_expert_gate: gated.then_some(seg_view),
                residual: Some(testing::dense_mut(&res_d, s, rows as u32, hidden as u32)?),
                y_out: None,
            },
            hidden_blocks as u32,
        )?;
        s.synchronize()?;
        let got_res = s.clone_dtoh(&res_d)?;
        let res_bad = got_res
            .iter()
            .zip(&res_ref)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if res_bad > 0 {
            let first = got_res
                .iter()
                .zip(&res_ref)
                .position(|(a, b)| a.to_bits() != b.to_bits())
                .unwrap();
            let scales = s.clone_dtoh(&scale_d)?;
            let zeros = s.alloc_zeros::<bf16>(rows * top_k * hidden)?;
            let ones = s.clone_htod(&vec![bf16::ONE; rows * hidden])?;
            let diagnostic = s.alloc_zeros::<bf16>(rows * hidden)?;
            combine.combine_residual(
                s,
                &MoeCombineResidual {
                    ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
                    final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
                    done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
                    contributions: testing::view(
                        &zeros,
                        s,
                        [rows as u32, top_k as u32, hidden as u32],
                        [(top_k * hidden) as u64, hidden as u64, 1],
                    )?,
                    shared_out: testing::dense(&ones, s, rows as u32, hidden as u32)?,
                    x: x_view,
                    shared_expert_gate: gated.then_some(seg_view),
                    residual: None,
                    y_out: Some(testing::dense_mut(
                        &diagnostic,
                        s,
                        rows as u32,
                        hidden as u32,
                    )?),
                },
                hidden_blocks as u32,
            )?;
            let scale_fused = s.clone_dtoh(&diagnostic)?;
            eprintln!(
                "COMBINE_DIAGNOSTIC row={} column={} initial={} y_ref={} actual={} expected={} scale_separate={} scale_fused={} scale_bit_differences={}",
                first / hidden,
                first % hidden,
                res_init_h[first],
                y_ref[first],
                got_res[first],
                res_ref[first],
                scales[first / hidden],
                scale_fused[first],
                scale_fused
                    .iter()
                    .enumerate()
                    .filter(|(i, value)| value.to_bits() != scales[*i / hidden].to_bits())
                    .count()
            );
        }
        anyhow::ensure!(
            res_bad == 0,
            "combine_residual mismatch hidden={hidden} gated={gated}: {res_bad}"
        );
    }

    {
        let y_fused_d = s.alloc_zeros(rows * hidden)?;
        combine.combine_residual(
            s,
            &MoeCombineResidual {
                ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
                final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
                done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
                contributions: testing::view(
                    &contrib_d,
                    s,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?,
                shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
                x: x_view,
                shared_expert_gate: gated.then_some(seg_view),
                residual: None,
                y_out: Some(testing::dense_mut(
                    &y_fused_d,
                    s,
                    rows as u32,
                    hidden as u32,
                )?),
            },
            hidden_blocks as u32,
        )?;
        s.synchronize()?;
        let got_y = s.clone_dtoh(&y_fused_d)?;
        let y_bad = got_y
            .iter()
            .zip(&y_ref)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        anyhow::ensure!(
            y_bad == 0,
            "combine_residual y_out mismatch hidden={hidden} gated={gated}: {y_bad}"
        );
    }

    let routed_d: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    combine.combine_routed_prefill(
        s,
        &MoeCombineRouted {
            ids: testing::dense(&ids_d, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&active_d, s, rows as u32, top_k as u32)?,
            done: testing::dense(&done_d, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &contrib_d,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            routed_out: testing::dense_mut(&routed_d, s, rows as u32, hidden as u32)?,
        },
    )?;
    let res_join_d = s.clone_htod(&res_init_h)?;
    combine.join_routed_residual(
        s,
        &MoeJoinRoutedResidual {
            routed_in: testing::dense(&routed_d, s, rows as u32, hidden as u32)?,
            shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
            x: x_view,
            shared_expert_gate: gated.then_some(seg_view),
            residual: Some(testing::dense_mut(
                &res_join_d,
                s,
                rows as u32,
                hidden as u32,
            )?),
            y_out: None,
        },
        hidden_blocks as u32,
    )?;
    s.synchronize()?;
    let join_res = s.clone_dtoh(&res_join_d)?;
    let join_res_bad = join_res
        .iter()
        .zip(&res_ref)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        join_res_bad == 0,
        "join_routed_residual mismatch hidden={hidden} gated={gated}: res={join_res_bad}"
    );

    let y_join_d = s.alloc_zeros(rows * hidden)?;
    combine.join_routed_residual(
        s,
        &MoeJoinRoutedResidual {
            routed_in: testing::dense(&routed_d, s, rows as u32, hidden as u32)?,
            shared_out: testing::dense(&shared_d, s, rows as u32, hidden as u32)?,
            x: x_view,
            shared_expert_gate: gated.then_some(seg_view),
            residual: None,
            y_out: Some(testing::dense_mut(
                &y_join_d,
                s,
                rows as u32,
                hidden as u32,
            )?),
        },
        hidden_blocks as u32,
    )?;
    s.synchronize()?;
    let join_y = s.clone_dtoh(&y_join_d)?;
    let join_y_bad = join_y
        .iter()
        .zip(&y_ref)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        join_y_bad == 0,
        "join_routed_residual y_out mismatch hidden={hidden} gated={gated}: {join_y_bad}"
    );
    Ok(())
}

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_combine_residual_and_routed_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let d = crate::backend::cuda::Device::new(0)?;
    let s = &d.stream;
    let source: CudaSlice<bf16> = s.alloc_zeros(8)?;
    let mut destination: CudaSlice<bf16> = s.alloc_zeros(8)?;
    assert!(
        crate::backend::cuda::copy::columns(
            s,
            &source,
            &mut destination,
            crate::backend::cuda::copy::Rect {
                rows: 0,
                width: 8,
                src_pitch: 8,
                src_col: 0,
                dst_pitch: 8,
                dst_col: 0,
            },
        )
        .is_err()
    );
    let combine = CombineOps::new(&d.ctx)?;
    for dims in [(37, 8, 2048), (257, 8, 2048), (19, 8, 260)] {
        for gated in [true, false] {
            check_combine_residual_shape(s, &combine, dims, gated, 1)?;
            check_combine_residual_shape(s, &combine, dims, gated, dims.2.div_ceil(256))?;
        }
    }
    let ops = PrefillOps::new(&d.ctx, s, crate::model_spec::ExpertFormat::Bf16)?;
    let rows = 37usize;
    let fx = reference::fixture(MoeDims::minicpm47(rows), 11);
    let (experts, top_k, hidden, inter) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let setup = child_setup(s, &fx, vec![1u64; experts])?;
    let mut ids = vec![0i32; rows * top_k];
    let mut weights = vec![bf16::ZERO; rows * top_k];
    for r in 0..rows {
        let routed = reference::route_row(&fx, r);
        ids[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.ids);
        weights[r * top_k..(r + 1) * top_k].copy_from_slice(&routed.weights);
    }
    let active = all_active(rows, top_k);
    let gens = vec![1u64; rows * top_k];
    let cohort = CohortBufs {
        contributions: s.alloc_zeros(rows * top_k * hidden)?,
        done: s.alloc_zeros(rows * top_k)?,
    };
    let bufs = case_bufs(s, &fx, rows, &ids, &active, &weights, &gens)?;
    ops.prefill_contribute(
        s,
        contribute_input(s, &fx, rows, &bufs, &setup.slots, &setup.shared, &cohort)?,
        &setup.scratch,
    )?;
    let y_standalone: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    ops.prefill_finish(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            experts: experts as u32,
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&y_standalone, s, rows as u32, hidden as u32)?,
        },
        &setup.scratch,
    )?;
    let res_init: Vec<bf16> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i * 61 % 251) as f32 - 125.0) / 32.0))
        .collect();
    let res_inplace = s.clone_htod(&res_init)?;
    ops.prefill_finish_residual(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            experts: experts as u32,
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&res_inplace, s, rows as u32, hidden as u32)?,
        },
        &setup.scratch,
    )?;
    let routed_buf: CudaSlice<bf16> = s.alloc_zeros(rows * hidden)?;
    ops.combine_routed(
        s,
        &MoeCombineRouted {
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            routed_out: testing::dense_mut(&routed_buf, s, rows as u32, hidden as u32)?,
        },
    )?;
    let res_routed = s.clone_htod(&res_init)?;
    ops.prefill_finish_routed_residual(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            experts: experts as u32,
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&res_routed, s, rows as u32, hidden as u32)?,
        },
        testing::dense(&routed_buf, s, rows as u32, hidden as u32)?,
        &setup.scratch,
    )?;
    s.synchronize()?;
    let y_host = s.clone_dtoh(&y_standalone)?;
    let expected_res: Vec<bf16> = res_init
        .iter()
        .zip(&y_host)
        .map(|(&r, &y)| bf16::from_f32(r.to_f32() + y.to_f32()))
        .collect();
    let got_inplace = s.clone_dtoh(&res_inplace)?;
    let got_routed = s.clone_dtoh(&res_routed)?;
    let inplace_bad = got_inplace
        .iter()
        .zip(&expected_res)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let routed_bad = got_routed
        .iter()
        .zip(&expected_res)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        inplace_bad == 0 && routed_bad == 0,
        "prefill_finish residual mismatch inplace={inplace_bad} routed={routed_bad}"
    );
    let mut perturbed_init = res_init;
    perturbed_init[hidden + 7] = bf16::from_f32(perturbed_init[hidden + 7].to_f32() + 1.0);
    let res_perturbed = s.clone_htod(&perturbed_init)?;
    ops.prefill_finish_residual(
        s,
        MoePrefillFinish {
            expert_inter: inter as u32,
            x: testing::dense(&bufs.x, s, rows as u32, hidden as u32)?,
            ids: testing::dense(&bufs.ids, s, rows as u32, top_k as u32)?,
            final_active: testing::dense(&bufs.active, s, rows as u32, top_k as u32)?,
            contributions: testing::view(
                &cohort.contributions,
                s,
                [rows as u32, top_k as u32, hidden as u32],
                [(top_k * hidden) as u64, hidden as u64, 1],
            )?,
            done: testing::view(
                &cohort.done,
                s,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?,
            experts: experts as u32,
            shared_gate: testing::dense(&setup.shared.sg, s, inter as u32, hidden as u32)?,
            shared_up: testing::dense(&setup.shared.su, s, inter as u32, hidden as u32)?,
            shared_down: testing::dense(&setup.shared.sd, s, hidden as u32, inter as u32)?,
            shared_expert_gate: Some(testing::view(&setup.shared.seg, s, [hidden as u32], [1])?),
            y: testing::dense_mut(&res_perturbed, s, rows as u32, hidden as u32)?,
        },
        &setup.scratch,
    )?;
    s.synchronize()?;
    let got_perturbed = s.clone_dtoh(&res_perturbed)?;
    let perturbed_diff = got_perturbed
        .iter()
        .zip(&expected_res)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    anyhow::ensure!(
        perturbed_diff == 1,
        "perturbed residual negative control expected 1 differing word, got {perturbed_diff}"
    );
    println!(
        "PASS prefill_combine_residual_and_routed rows={rows} hidden={hidden} inplace_bad=0 routed_bad=0 control_diff={perturbed_diff}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU window; frozen Clover MoE reference required"]
fn clover_moe_fp32_residency_cohorts_gpu() -> Result<()> {
    anyhow::ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let fixture = reference::CloverMoeFixture::open()?;
    let device = crate::backend::cuda::Device::new(0)?;
    let mut defects = 0;
    for case in fixture.table["moe_cases"]
        .as_array()
        .context("MoE cases missing")?
    {
        defects += clover_layer_cohorts(&device, &fixture, case)?;
    }
    println!(
        "CLOVER_COHORTS {} cases={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        fixture.table["moe_cases"].as_array().unwrap().len()
    );
    anyhow::ensure!(defects == 0, "Clover cohort defects={defects}");
    Ok(())
}

fn clover_layer_cohorts(
    device: &crate::backend::cuda::Device,
    fixture: &reference::CloverMoeFixture,
    case: &serde_json::Value,
) -> Result<usize> {
    use super::route::{BlockRouteBindings, BlockRoutePlan, RouteOps};
    use crate::cpu::expert_ffn::{
        Assignment, ExpertBoundaries, ExpertPool, ExpertWeights, Form, Job, Shape,
    };
    use crate::experts::{
        arena::HostBlocks,
        catalogue::{ExpertGeometry, ExpertLayout},
        plan::ParticipantTable,
    };
    use crate::model_spec::{ExpertFormat, RoutedWeightBoundary, SwigluRounding};
    use anyhow::ensure;
    let s = &device.stream;
    let tag = case["tag"].as_str().context("MoE tag missing")?;
    let weight_tag = case["weights_tag"]
        .as_str()
        .context("weights tag missing")?;
    let selected: Vec<usize> = case["experts"]
        .as_array()
        .context("experts missing")?
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    let layout = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?;
    let slot_words = layout.slot_bytes() as usize / 2;
    let shape = Shape::new(2048, 512)?;
    let host = HostBlocks::new(selected.len() as u32, slot_words)?;
    let mut experts = Vec::new();
    for (compact, &expert) in selected.iter().enumerate() {
        let gu = fixture.bf16(&format!("{weight_tag}.expert{expert}.gate_up_proj"))?;
        let down = fixture.bf16(&format!("{weight_tag}.expert{expert}.down_proj"))?;
        ensure!(
            gu.len() == 2 * 512 * 2048 && down.len() == 2048 * 512,
            "Runner FAIL expert layout"
        );
        let mut claim = host.claim(compact as u32)?;
        let target = claim.slice()?;
        target[..gu.len()].copy_from_slice(&gu);
        target[gu.len()..].copy_from_slice(&down);
        experts.push(ExpertWeights::from_slot(
            shape,
            host.block_range(compact as u32)?,
            &layout,
        )?);
    }
    let x_host = fixture.bf16(&format!("{tag}.x"))?;
    ensure!(x_host.len() == 32 * 2048, "Runner FAIL production rows");
    let x = s.clone_htod(&x_host)?;
    let x_cpu = s.clone_dtoh(&x)?;
    ensure!(x_cpu == x_host, "Runner FAIL CPU cohort input transfer");
    let router = s.clone_htod(&fixture.bf16(&format!("{weight_tag}.gate.weight"))?)?;
    let logits = s.alloc_zeros::<bf16>(32 * 256)?;
    let valid = s.clone_htod(&[1i32; 32])?;
    let ids = s.alloc_zeros::<i32>(32 * 8)?;
    let weights = s.alloc_zeros::<f32>(32 * 8)?;
    let allowed = s.alloc_zeros::<u32>(256)?;
    let route_scratch = s.alloc_zeros::<u8>(32 * 256 * 4)?;
    let route = RouteOps::new(&device.ctx, s, 256, 32)?;
    route.logits_bf16(
        testing::dense(&x, s, 32, 2048)?,
        testing::dense(&router, s, 256, 2048)?,
        &mut testing::dense_mut(&logits, s, 32, 256)?,
    )?;
    let plan = BlockRoutePlan::prepare(
        &device.ctx,
        BlockRouteBindings {
            logits: testing::dense(&logits, s, 32, 256)?,
            valid: testing::view(&valid, s, [32], [1])?,
            ids: testing::dense_mut(&ids, s, 32, 8)?,
            weights: testing::dense_mut(&weights, s, 32, 8)?,
            allowed: testing::mut_view(&allowed, s, [256], [1])?,
        },
        Scratch {
            ptr: route_scratch.device_ptr(s).0,
            bytes: route_scratch.len() as u64,
        },
        case["top_p"].as_f64().map(|p| p as f32),
    )?;
    plan.run(s)?;
    let reference_logits = fixture.values(&format!("{tag}.logits"))?;
    let native_logits = s.clone_dtoh(&logits)?;
    let logit_bits_bad = native_logits
        .iter()
        .zip(&reference_logits)
        .filter(|(a, b)| a.to_bits() != bf16::from_f32(**b).to_bits())
        .count();
    let (logit_delta, _) = crate::verify::max_abs_rmse(
        &format!("moe.clover.{tag}.logits"),
        &native_logits,
        &reference_logits,
    )?;
    let mut margin = f32::INFINITY;
    let mut ties = 0;
    for row in reference_logits.as_chunks::<256>().0 {
        let mut ranked = row.to_vec();
        ranked.sort_by(|a, b| b.total_cmp(a));
        let gap = ranked[7] - ranked[8];
        margin = margin.min(gap);
        ties += usize::from(gap == 0.0);
    }
    println!(
        "CLOVER_LAYER_ROUTE_MARGIN tag={tag} logit_max_abs={logit_delta} logit_bits_bad={logit_bits_bad} top8_logit_gap_min={margin} boundary_ties={ties}"
    );
    let route_ids = s.clone_dtoh(&ids)?;
    let route_weights = s.clone_dtoh(&weights)?;
    ensure!(
        route_weights.iter().all(|w| w.is_finite()),
        "Runner FAIL nonfinite route"
    );
    let expected_ids = fixture.values(&format!("{tag}.ids"))?;
    let id_bad = route_ids
        .iter()
        .zip(&expected_ids)
        .filter(|(a, b)| **a != **b as i32)
        .count();
    println!(
        "CLOVER_LAYER_ROUTE {} tag={tag} ids_bad={id_bad}",
        if id_bad == 0 && logit_bits_bad == 0 {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    if id_bad > 0 {
        return Ok(1);
    }
    let expected_weights = fixture.values(&format!("{tag}.weights"))?;
    let mut defects = usize::from(logit_bits_bad > 0)
        + usize::from(route_weights.iter().zip(&expected_weights).any(|(a, b)| {
            f64::from((a - b).abs())
                > fixture.table["route_atol"].as_f64().unwrap()
                    + fixture.table["route_rtol"].as_f64().unwrap() * f64::from(b.abs())
        }));
    let shared = SharedBufs {
        sg: s
            .clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert.gate_proj.weight"))?)?,
        su: s.clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert.up_proj.weight"))?)?,
        sd: s
            .clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert.down_proj.weight"))?)?,
        seg: s.clone_htod(&fixture.bf16(&format!("{weight_tag}.shared_expert_gate.weight"))?)?,
    };
    let ops = PrefillOps::new_with_boundaries(
        &device.ctx,
        s,
        ExpertFormat::Bf16,
        SwigluRounding::Once,
        RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    let combine = CombineOps::new(&device.ctx)?;
    let scratch_bytes = prefill_scratch_bytes_mixed_with_boundary(
        32,
        32,
        8,
        256,
        2048,
        (512, 512),
        (None, RoutedWeightBoundary::BeforeContributionBf16),
    )?;
    let scratch_buf = s.clone_htod(&vec![0xa5u8; scratch_bytes as usize + 256])?;
    let scratch = Scratch {
        ptr: scratch_buf.device_ptr(s).0,
        bytes: scratch_bytes,
    };
    let pool = ExpertPool::new_with_boundaries(
        2,
        shape,
        32,
        256,
        None,
        ExpertBoundaries {
            swiglu_rounding: SwigluRounding::Once,
            swiglu_limit: 0.0,
            routed_weight: RoutedWeightBoundary::BeforeContributionBf16,
        },
        ParticipantTable::uniform(32, 256, 2)?,
    )?;
    let final_active = s.clone_htod(&vec![1u32; 256])?;
    let mut baseline: Vec<bf16> = Vec::new();
    let mut cpu_baseline: Vec<bf16> = Vec::new();
    for mode in [
        "resident",
        "stream2",
        "stream3",
        "cpu",
        "mixed",
        "resident_cast",
        "cpu_cast",
    ] {
        let cast = mode.ends_with("cast");
        if cast && case["top_p"].as_f64().unwrap() < 0.1 {
            continue;
        }
        let use_cpu = mode == "cpu" || mode == "cpu_cast" || mode == "mixed";
        let host_route: Vec<f32> = route_weights
            .iter()
            .map(|w| {
                if cast {
                    bf16::from_f32(*w).to_f32()
                } else {
                    *w
                }
            })
            .collect();
        let mut cpu_mask = vec![0u32; 256];
        let mut assignments = Vec::new();
        for (choice, &expert) in route_ids.iter().enumerate() {
            let compact = selected
                .iter()
                .position(|e| *e == expert as usize)
                .context("Runner FAIL selected expert missing")?;
            if use_cpu && (mode != "mixed" || compact % 2 == 0) {
                assignments.push(Assignment {
                    row: (choice / 8) as u32,
                    choice: choice as u32,
                    expert: compact as u32,
                    weight: host_route[choice],
                });
                cpu_mask[choice] = 1;
            }
        }
        let mut cpu_output = vec![bf16::ZERO; 256 * 2048];
        if !assignments.is_empty() {
            pool.run(Job {
                form: Form::Lane16,
                arena: host.clone(),
                hidden: &x_cpu,
                rows: 32,
                experts: &experts,
                assignments: &assignments,
                out: &mut cpu_output,
            })?;
        }
        let mut initial = cpu_output;
        initial.extend_from_slice(&[bf16::from_f32(-991.0); 64]);
        let contributions = s.clone_htod(&initial)?;
        let mut initial_done = cpu_mask.clone();
        initial_done.extend_from_slice(&[991u32; 64]);
        let done = s.clone_htod(&initial_done)?;
        let active_weights = s.clone_htod(&host_route)?;
        let gpu_experts: Vec<usize> = selected
            .iter()
            .enumerate()
            .filter(|(i, _)| !use_cpu || (mode == "mixed" && i % 2 != 0))
            .map(|(_, e)| *e)
            .collect();
        let capacity = match mode {
            "stream2" | "mixed" => 2,
            "stream3" => 3,
            _ => gpu_experts.len().max(1),
        };
        let mut slots = s.alloc_zeros::<bf16>(capacity * slot_words)?;
        for (cohort, chunk) in gpu_experts.chunks(capacity).enumerate() {
            let generation = (cohort + 1) as u64;
            let mut gu = vec![0u64; 256];
            let mut dn = vec![0u64; 256];
            let mut live = vec![0u32; 256];
            let native_base = slots.device_ptr(s).0;
            for (slot, &expert) in chunk.iter().enumerate() {
                let compact = selected.iter().position(|e| *e == expert).unwrap();
                let lease = host.lease(&[compact as u32])?;
                s.memcpy_htod(
                    lease.read(compact as u32)?,
                    &mut slots.slice_mut(slot * slot_words..(slot + 1) * slot_words),
                )?;
                gu[expert] = native_base + (slot * slot_words * 2) as u64;
                dn[expert] = gu[expert] + layout.down_offset();
                live[expert] = 1;
            }
            let tables = device_slots(s, gu.clone(), dn.clone(), live, vec![generation; 256])?;
            let mask: Vec<u32> = route_ids
                .iter()
                .map(|e| u32::from(chunk.contains(&(*e as usize))))
                .collect();
            let active = s.clone_htod(&mask)?;
            let generations = s.clone_htod(&vec![generation; 256])?;
            ops.prefill_contribute(
                s,
                MoePrefillContribute {
                    mask_from_slots: false,
                    expert_inter: 512,
                    wave: Some((cohort, 0, mask.iter().sum())),
                    wait_copy: None,
                    reader_event: None,
                    cpu_arithmetic: &[true; 256],
                    fp8_slot: None,
                    x: testing::dense(&x, s, 32, 2048)?,
                    ids: testing::dense(&ids, s, 32, 8)?,
                    weights: testing::dense(&active_weights, s, 32, 8)?,
                    active: testing::dense(&active, s, 32, 8)?,
                    assignment_gen: Some(testing::dense(&generations, s, 32, 8)?),
                    slots_gate_up: testing::view(&tables.gu_dev, s, [256], [1])?,
                    slots_down: testing::view(&tables.dn_dev, s, [256], [1])?,
                    slot_valid: testing::view(&tables.valid, s, [256], [1])?,
                    slot_generation: testing::view(&tables.generation, s, [256], [1])?,
                    slots_gate_up_host: &gu,
                    slots_down_host: &dn,
                    shared_gate: testing::dense(&shared.sg, s, 512, 2048)?,
                    shared_up: testing::dense(&shared.su, s, 512, 2048)?,
                    shared_down: testing::dense(&shared.sd, s, 2048, 512)?,
                    shared_expert_gate: Some(testing::view(&shared.seg, s, [2048], [1])?),
                    contributions: testing::view(
                        &contributions,
                        s,
                        [32, 8, 2048],
                        [8 * 2048, 2048, 1],
                    )?,
                    done: testing::dense_mut(&done, s, 32, 8)?,
                },
                &scratch,
            )?;
            s.synchronize()?;
        }
        let routed = s.alloc_zeros::<bf16>(32 * 2048)?;
        combine.combine_routed_prefill(
            s,
            &MoeCombineRouted {
                ids: testing::dense(&ids, s, 32, 8)?,
                final_active: testing::dense(&final_active, s, 32, 8)?,
                done: testing::dense(&done, s, 32, 8)?,
                contributions: testing::view(
                    &contributions,
                    s,
                    [32, 8, 2048],
                    [8 * 2048, 2048, 1],
                )?,
                routed_out: testing::dense_mut(&routed, s, 32, 2048)?,
            },
        )?;
        let y = s.alloc_zeros::<bf16>(32 * 2048)?;
        ops.prefill_finish(
            s,
            MoePrefillFinish {
                expert_inter: 512,
                x: testing::dense(&x, s, 32, 2048)?,
                ids: testing::dense(&ids, s, 32, 8)?,
                final_active: testing::dense(&final_active, s, 32, 8)?,
                contributions: testing::view(
                    &contributions,
                    s,
                    [32, 8, 2048],
                    [8 * 2048, 2048, 1],
                )?,
                done: testing::dense(&done, s, 32, 8)?,
                experts: 256,
                shared_gate: testing::dense(&shared.sg, s, 512, 2048)?,
                shared_up: testing::dense(&shared.su, s, 512, 2048)?,
                shared_down: testing::dense(&shared.sd, s, 2048, 512)?,
                shared_expert_gate: Some(testing::view(&shared.seg, s, [2048], [1])?),
                y: testing::dense_mut(&y, s, 32, 2048)?,
            },
            &scratch,
        )?;
        let got = s.clone_dtoh(&contributions)?;
        let done_values = s.clone_dtoh(&done)?;
        let values = &got[..256 * 2048];
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Runner FAIL nonfinite contribution {tag} {mode}"
        );
        let guards = got[256 * 2048..]
            .iter()
            .all(|v| *v == bf16::from_f32(-991.0))
            && done_values[256..].iter().all(|v| *v == 991)
            && s.clone_dtoh(&scratch_buf)?[scratch_bytes as usize..]
                .iter()
                .all(|v| *v == 0xa5);
        let complete = done_values[..256].iter().all(|v| *v == 1);
        let zero_bad = host_route
            .iter()
            .enumerate()
            .filter(|(a, w)| {
                **w == 0.0
                    && values[a * 2048..(a + 1) * 2048]
                        .iter()
                        .any(|v| *v != bf16::ZERO)
            })
            .count();
        if cast {
            let original = if mode == "cpu_cast" {
                &cpu_baseline
            } else {
                &baseline
            };
            let changed = values
                .iter()
                .zip(original)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(changed == 0);
            println!("CLOVER_COHORT_CONTROL tag={tag} mode={mode} changed={changed}");
        } else {
            defects += usize::from(!guards || !complete || zero_bad != 0);
            println!(
                "CLOVER_COHORT_STRUCTURE tag={tag} mode={mode} capacity={capacity} cohorts={} cpu_assignments={} complete={complete} guards={guards} zero_bad={zero_bad}",
                gpu_experts.len().div_ceil(capacity),
                assignments.len()
            );
            for (metric, value) in [
                ("contributions", values.to_vec()),
                ("routed", s.clone_dtoh(&routed)?),
                ("output", s.clone_dtoh(&y)?),
            ] {
                let pass = fixture.score(tag, metric, &value, &case["bounds"][metric])?;
                defects += usize::from(!pass);
            }
            if mode == "resident" {
                baseline = values.to_vec();
            }
            if mode == "cpu" {
                cpu_baseline = values.to_vec();
            }
            if mode == "stream2" || mode == "stream3" {
                let equal = values
                    .iter()
                    .zip(&baseline)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                defects += usize::from(!equal);
                println!("CLOVER_COHORT_EQUAL tag={tag} mode={mode} resident_bit_equal={equal}");
            }
        }
    }
    Ok(defects)
}
