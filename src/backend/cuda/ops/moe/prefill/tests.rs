//! CPU gates for the MoE prefill op (scratch sizing, problem grouping) and
//! the frozen GPU gate. The GPU test is ignored by default and runs only
//! under an acknowledged window with --include-ignored --test-threads=1.
use crate::backend::cuda::contracts::Scratch;
use crate::backend::cuda::contracts::TensorMut;
use crate::backend::cuda::cubin;
use crate::backend::cuda::ops::common::grid;
use crate::backend::cuda::ops::moe::combine::CombineOps;
use crate::backend::cuda::ops::moe::combine::MoeCombine;
use crate::backend::cuda::ops::moe::combine::MoeCombineResidual;
use crate::backend::cuda::ops::moe::combine::MoeCombineRouted;
use crate::backend::cuda::ops::moe::combine::MoeJoinRouted;
use crate::backend::cuda::ops::moe::combine::MoeJoinRoutedResidual;
use crate::backend::cuda::ops::moe::prefill::GEMM1_PTR_WORDS;
use crate::backend::cuda::ops::moe::prefill::GEMM2_PTR_WORDS;
use crate::backend::cuda::ops::moe::prefill::MAX_EXPERTS;
use crate::backend::cuda::ops::moe::prefill::MoePrefill;
use crate::backend::cuda::ops::moe::prefill::MoePrefillContribute;
use crate::backend::cuda::ops::moe::prefill::MoePrefillFinish;
use crate::backend::cuda::ops::moe::prefill::PrefillOps;
use crate::backend::cuda::ops::moe::prefill::d2h_window_words;
use crate::backend::cuda::ops::moe::prefill::group_runs;
use crate::backend::cuda::ops::moe::prefill::prefill_layout;
use crate::backend::cuda::ops::moe::prefill::prefill_scratch_bytes;
use crate::backend::cuda::ops::moe::prefill::prefill_scratch_bytes_mixed;
use crate::backend::cuda::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary;
use crate::backend::cuda::ops::moe::prefill::problem_order;
use crate::backend::cuda::ops::moe::prefill::read_count_window;
use crate::backend::cuda::ops::moe::reference;
use crate::backend::cuda::ops::moe::reference::Combine;
use crate::backend::cuda::ops::moe::reference::MoeDims;
use crate::backend::cuda::ops::moe::reference::MoeFixture;
use crate::backend::cuda::testing;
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
            for rows in [16usize, 17, 33, 64, 65] {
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
    for rows in [1usize, 37, 4096] {
        let baseline = prefill_scratch_bytes(rows, rows, 8, 256, 2048, 512, None).unwrap();
        let got = prefill_scratch_bytes(rows, rows, 8, 256, 2048, 512, native.fp8_slot()).unwrap();
        assert_eq!(got, baseline);
    }
    for (hidden, intermediate, supported) in [(64, 128, false), (128, 96, false), (128, 64, true)] {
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
#[ignore = "requires a CUDA or HIP device"]
fn fp8_prefill_scratch_gpu() -> Result<()> {
    use crate::{
        experts::catalogue::{ExpertGeometry, ExpertLayout},
        model_spec::ExpertFormat,
    };
    use anyhow::{Context, ensure};
    crate::test_support::gpu_window("GPU window required")?;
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
        let mut codes = vec![0u8; n * k];
        for row in 0..n {
            for j in 0..5 {
                codes[row * k + (row * 37 + j * 53 + op.len()) % k] =
                    [0x38, 0xb0, 0x30, 0x28, 0xa0][j];
            }
        }
        let scales: Vec<u8> = (0..n)
            .flat_map(|row| bf16::from_f32(if row % 3 == 0 { 0.5 } else { 0.25 }).to_le_bytes())
            .collect();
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
                    let value = crate::numerics::fp8::effective_weight(code, scale);
                    ensure!(value.is_finite(), "nonfinite effective expert weight");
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
    for (rows, arithmetic) in [17usize, 257]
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
    crate::test_support::gpu_window("GPU window required")?;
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
            weights[op].push((
                col,
                round(crate::numerics::fp8::decode_e4m3(code) * scale.to_f32()),
            ));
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
    for rows in [17usize, 65] {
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
    assert_eq!(
        crate::backend::cuda::ops::moe::prefill::stage_host_pinned_bytes(),
        69_988
    );
    assert_eq!(
        crate::backend::cuda::ops::moe::prefill::stage_device_bytes(),
        69_736
    );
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
            let (row_diff, _) = crate::numerics::verify::max_abs_rmse(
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
        let (row_diff, _) = crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.control.r{row}"),
            &y[row * hidden..(row + 1) * hidden],
            &expected,
        )?;
        max_diff = max_diff.max(row_diff);
    }
    Ok(max_diff)
}

mod dispatch;

mod waves_combine;
use dispatch::*;

mod local;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn moe_w8a16_weight_decode_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::{CudaFunction, DevicePtrMut};
    use anyhow::ensure;

    crate::test_support::gpu_window("GPU window required")?;
    let d = crate::backend::cuda::Device::new(0)?;
    if !d.info.arch.fp16_stored_half() {
        return Ok(());
    }
    d.finish_upload()?;
    let s = &d.stream;
    let module = cubin::module(&d.ctx, "moe_prefill")?;
    let w8a16 = module.load_function("moe_gemm_w8a16")?;
    let lane16 = module.load_function("moe_gemm_lane16_w8a16")?;
    let (rows, columns, inner) = (17usize, 16usize, 64usize);
    let weight_bytes = columns * inner;
    let x = s.alloc_zeros::<bf16>(rows * inner)?;
    let mut y = s.alloc_zeros::<bf16>(rows * columns)?;
    let (xp, _xg) = x.device_ptr(s);
    let (yp, _yg) = y.device_ptr_mut(s);
    let run_kernel = |kernel: &CudaFunction,
                      lane16_mode: bool,
                      e4m3: u8,
                      scale_bits: u16,
                      graph: bool|
     -> Result<()> {
        let mut codes = vec![e4m3; weight_bytes];
        for _ in 0..columns {
            codes.extend_from_slice(&scale_bits.to_le_bytes());
        }
        let weights = s.clone_htod(&codes)?;
        let (wp, _wg) = weights.device_ptr(s);
        let table = s.clone_htod(&[wp, xp, yp, rows as u64])?;
        let third = if lane16_mode { 0i32 } else { 1i32 };
        let cols = columns as i32;
        let k_len = inner as i32;
        let wbytes = weight_bytes as u64;
        let cfg = if lane16_mode {
            crate::backend::gpu::LaunchConfig {
                grid_dim: (columns.div_ceil(16) as u32, rows as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            crate::backend::gpu::LaunchConfig {
                grid_dim: (columns.div_ceil(128) as u32, rows.div_ceil(64) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            }
        };
        let launch = || -> Result<()> {
            cubin::prepare_fp16_store_at(true, s, &module)?;
            unsafe {
                s.launch_builder(kernel)
                    .arg(&table)
                    .arg(&1i32)
                    .arg(&third)
                    .arg(&cols)
                    .arg(&k_len)
                    .arg(&wbytes)
                    .launch(cfg)?;
            }
            cubin::finish_fp16_store_at(true, s, &module, "MoE w8a16 decode")
        };
        if graph {
            let fault = crate::backend::cuda::ops::linear::skinny_fault::StoreFault::for_operation(
                module.clone(),
                s,
                "MoE w8a16 decode",
            )?;
            crate::backend::cuda::testing::capture(s, || {
                fault.run(s, || unsafe {
                    s.launch_builder(kernel)
                        .arg(&table)
                        .arg(&1i32)
                        .arg(&third)
                        .arg(&cols)
                        .arg(&k_len)
                        .arg(&wbytes)
                        .launch(cfg)?;
                    Ok(())
                })
            })?
            .launch()?;
            Ok(())
        } else {
            launch()
        }
    };
    let ok_scale = bf16::from_f32(65280.0).to_bits();
    for (name, kernel, lane16_mode) in [
        ("moe_gemm_w8a16", &w8a16, false),
        ("moe_gemm_lane16_w8a16", &lane16, true),
    ] {
        run_kernel(kernel, lane16_mode, 0x38, ok_scale, false)?;
        run_kernel(kernel, lane16_mode, 0x38, ok_scale, true)?;
        for (label, e4m3, scale_bits) in [
            ("pos_overflow", 0x3cu8, ok_scale),
            ("neg_overflow", 0xbcu8, ok_scale),
            ("nan", 0x38u8, bf16::NAN.to_bits()),
            ("pos_inf", 0x38u8, bf16::INFINITY.to_bits()),
        ] {
            for graph in [false, true] {
                let err = run_kernel(kernel, lane16_mode, e4m3, scale_bits, graph)
                    .expect_err("w8a16 weight decode overflow escaped");
                let msg = format!("{err:#}");
                ensure!(
                    msg.contains("MoE w8a16 decode") && msg.contains("65504"),
                    "unexpected {name} {label} graph={graph} error: {msg}"
                );
                run_kernel(kernel, lane16_mode, 0x38, ok_scale, graph)?;
            }
        }
    }
    Ok(())
}
