//! GPU probes. Default cargo test never initializes a GPU here.
use super::{
    Device,
    attention_d256::{AttentionBindings, D, FullAttentionOps, PositionBindings},
    blas::Blas,
    closure::Closure,
    contracts::{RowDomain, Scratch, SeqRef, Tensor, TensorMut},
    cubin,
    linear::{Fp8Ops, Fp8ScaleRef, LinearWeightRef},
    moe::testing::view,
    ops::{
        CommonOpsRef, GatedRmsInput, GdnGateBindings, Ops, ResidualRmsInput, RmsMode, RmsOptions,
        grid,
    },
};
use crate::{
    fp8::{Fp8ScaleLayout, effective_weight},
    op_contract::{
        AttentionLimits, AttentionWorkspace, ExecutionPhase, FullAttentionSpec, SequenceMeta,
    },
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use half::bf16;
use std::{rc::Rc, sync::Arc};

fn meta(
    s: &Arc<CudaStream>,
    prefix: i32,
    rows: i32,
    capacity: i32,
) -> Result<(CudaSlice<i32>, SeqRef)> {
    let m = SequenceMeta {
        prefix,
        valid_rows: rows,
        key_count: prefix + rows,
        capacity,
        causal: 1,
        reserved: [0; 3],
    };
    m.validate(capacity as u32, rows as u32)?;
    let b = s.clone_htod(&[
        m.prefix,
        m.valid_rows,
        m.key_count,
        m.capacity,
        m.causal,
        0,
        0,
        0,
    ])?;
    let (p, _r) = b.device_ptr(s);
    drop(_r);
    Ok((b, SeqRef { ptr: p }))
}
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted and FF_Q38_PROBE_DIR"]
fn q38_primitives_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = Device::new(0)?;
    invariant_attention(&d)?;
    let _dense = super::profile::Range::new(true, c"q38_primitives_dense");
    let s = &d.stream;
    let fixture_dir = std::env::temp_dir().join(format!("ff-q38-upload-{}", std::process::id()));
    std::fs::create_dir(&fixture_dir)?;
    let uploaded = (|| -> Result<()> {
        use safetensors::{
            Dtype,
            tensor::{TensorView, serialize_to_file},
        };
        use std::collections::BTreeMap;
        let codes = vec![0x38u8; 129 * 257];
        let scales: Vec<u8> = [0u16, 0x8000, 0x3f80, 0xbf80, 0x0001, 0x3f81]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        serialize_to_file(
            [
                (
                    "w",
                    TensorView::new(Dtype::F8_E4M3, vec![129, 257], &codes)?,
                ),
                ("s", TensorView::new(Dtype::BF16, vec![2, 3], &scales)?),
            ],
            None,
            &fixture_dir.join("model.safetensors"),
        )?;
        let mapped = crate::checkpoint::MappedCheckpoint::open(&fixture_dir)?;
        let manifest = crate::checkpoint::TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: codes.len() + scales.len(),
        };
        super::weights::checkpoint_mapped::<()>(&mapped, &d, Some(&manifest), false, |loader| {
            let w = loader.load_bytes("w", &[129, 257], safetensors::Dtype::F8_E4M3)?;
            let scale = loader.load(&[("s".into(), vec![2, 3])])?;
            ensure!(
                d.upload.clone_dtoh(&w)? == codes,
                "uploaded FP8 payload mismatch"
            );
            let bits: Vec<u8> = d
                .upload
                .clone_dtoh(&scale)?
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            ensure!(bits == scales, "uploaded BF16 payload mismatch");
            ensure!(
                loader.bytes == manifest.resident_bytes,
                "upload accounting mismatch"
            );
            Ok(())
        })
        .map(|(value, _)| value)
    })();
    std::fs::remove_dir_all(&fixture_dir)?;
    uploaded?;
    let fp8 = Fp8Ops::new(&d.ctx)?;
    // All codes, including the two NaNs, plus non-integral 128-block scale tails.
    for layout in [
        Fp8ScaleLayout::Block(
            crate::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                .expect("valid BF16 block scale"),
        ),
        Fp8ScaleLayout::PerChannel,
    ] {
        for (n, k) in [(1u32, 256u32), (129, 272), (129, 257)] {
            let codes: Vec<u8> = (0..n * k).map(|i| i as u8).collect();
            let shape = layout.scale_shape(n, k).map(|v| v as u32);
            let scales: Vec<bf16> = (0..shape[0] * shape[1])
                .map(|i| bf16::from_f32([1.0078125, 0.03125, 3.140625][i as usize % 3]))
                .collect();
            let wb = s.clone_htod(&codes)?;
            let mut sb = s.clone_htod(&scales)?;
            let y = s.alloc_zeros::<bf16>((n * k) as usize)?;
            let w = view(&wb, s, [n, k], [u64::from(k), 1])?;
            let sc = view(&sb, s, shape, [u64::from(shape[1]), 1])?;
            let mut out = TensorMut(view(&y, s, [n, k], [u64::from(k), 1])?);
            fp8.materialize(s, w, Fp8ScaleRef::Bf16(sc), layout, &mut out)?;
            let got = s.clone_dtoh(&y)?;
            for row in 0..n {
                for col in 0..k {
                    let i = (row * k + col) as usize;
                    let want = effective_weight(
                        codes[i],
                        scales[match layout {
                            Fp8ScaleLayout::Block(_) => {
                                ((row / 128) * k.div_ceil(128) + col / 128) as usize
                            }
                            Fp8ScaleLayout::PerChannel => row as usize,
                        }],
                    );
                    ensure!(
                        if want.to_f32().is_nan() {
                            got[i].to_f32().is_nan()
                        } else {
                            got[i].to_bits() == want.to_bits()
                        },
                        "dequant mismatch at {n}x{k} ({row},{col})"
                    );
                }
            }
            if layout == Fp8ScaleLayout::PerChannel && n > 1 {
                let mut permuted = scales.clone();
                permuted.rotate_left(1);
                s.memcpy_htod(&permuted, &mut sb)?;
                fp8.materialize(s, w, Fp8ScaleRef::Bf16(sc), layout, &mut out)?;
                let wrong = s.clone_dtoh(&y)?;
                let differences = got
                    .iter()
                    .zip(&wrong)
                    .filter(|(a, b)| a.is_finite() && b.is_finite() && a.to_bits() != b.to_bits())
                    .count();
                ensure!(differences > 0, "FP8 swapped-row-scale control undetected");
                eprintln!(
                    "PASS FP8_SWAPPED_ROW_SCALE stored_weight=[{n},{k}] layout={layout:?} mismatches={differences}"
                );
            }
        }
    }
    let ops = Ops::new(&d.ctx)?;
    let closure = Rc::new(Closure::new(false, "GPU primitive probe".into()));
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FF_Q38_PROBE_DIR").context("FF_Q38_PROBE_DIR is required")?,
    );
    std::fs::create_dir_all(&runtime)?;
    let mut blas = Blas::new(&d, &ops, &runtime, closure)?;
    blas.enable_fp8(&d.ctx)?;
    // Exact sums isolate wiring, phase, tail and storage errors from backend rounding noise.
    for (n, k) in [
        (129u32, 257u32),
        (12288, 5120),
        (17408, 5120),
        (5120, 17408),
        (10240, 5120),
        (6144, 5120),
        (5120, 6144),
    ] {
        let codes: Vec<u8> = (0..n * k)
            .map(|i| if (i / k) % 2 == 0 { 0x38 } else { 0xb8 })
            .collect();
        let scales = vec![bf16::ONE; (n.div_ceil(128) * k.div_ceil(128)) as usize];
        let wb = s.clone_htod(&codes)?;
        let sb = s.clone_htod(&scales)?;
        let w = view(&wb, s, [n, k], [u64::from(k), 1])?;
        let sc = view(
            &sb,
            s,
            [n.div_ceil(128), k.div_ceil(128)],
            [u64::from(k.div_ceil(128)), 1],
        )?;
        let materialized = s.alloc_zeros::<bf16>((n * k) as usize)?;
        let mut mat = TensorMut(view(&materialized, s, [n, k], [u64::from(k), 1])?);
        fp8.materialize(
            s,
            w,
            Fp8ScaleRef::Bf16(sc),
            Fp8ScaleLayout::Block(
                crate::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                    .expect("valid BF16 block scale"),
            ),
            &mut mat,
        )?;
        for m in [1u32, 2, 3, 4, 5, 63, 64, 65] {
            let row_values = [1.0f32, -1.0, 2.0, -2.0, 4.0];
            let inputs: Vec<_> = (0..m * k)
                .map(|i| bf16::from_f32(row_values[(i / k) as usize % 5]))
                .collect();
            let xb = s.clone_htod(&inputs)?;
            let yb = s.alloc_zeros::<bf16>((m * n) as usize)?;
            let x = view(&xb, s, [m, k], [u64::from(k), 1])?;
            let mut y = TensorMut(view(&yb, s, [m, n], [u64::from(n), 1])?);
            blas.prepare_fixed(m, n, k)?;
            blas.linear_typed(
                ExecutionPhase::Prefill,
                LinearWeightRef::Bf16(mat.read()),
                x,
                &mut y,
            )?;
            let got = s.clone_dtoh(&yb)?;
            ensure!(
                got.iter().all(|v| v.is_finite()),
                "Lt reference non-finite M={m}"
            );
            for (i, value) in got.iter().enumerate() {
                let want = bf16::from_f32(if (i % n as usize).is_multiple_of(2) {
                    k as f32 * row_values[(i / n as usize) % 5]
                } else {
                    -(k as f32) * row_values[(i / n as usize) % 5]
                });
                ensure!(
                    value.to_bits() == want.to_bits(),
                    "Lt exact-sum mismatch {m}x{n}x{k} at {i}"
                );
            }
            if m <= 5 {
                blas.linear_typed(
                    if m == 1 {
                        ExecutionPhase::Decode
                    } else {
                        ExecutionPhase::Prefill
                    },
                    LinearWeightRef::Fp8 {
                        layout: Fp8ScaleLayout::Block(
                            crate::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                                .expect("valid BF16 block scale"),
                        ),
                        codes: w,
                        scale: Fp8ScaleRef::Bf16(sc),
                    },
                    x,
                    &mut y,
                )?;
                let decoded = s.clone_dtoh(&yb)?;
                ensure!(
                    decoded.iter().all(|v| v.is_finite()),
                    "direct FP8 non-finite M={m}"
                );
                ensure!(
                    got.iter()
                        .zip(decoded)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "direct FP8 exact-sum mismatch {m}x{n}x{k}"
                );
            }
        }
    }
    // Sparse inputs across scale blocks expose skipped effective-BF16 rounding.
    for layout in [
        Fp8ScaleLayout::Block(
            crate::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                .expect("valid BF16 block scale"),
        ),
        Fp8ScaleLayout::PerChannel,
    ] {
        for (n, k) in [(129u32, 257u32), (6144, 5120), (8192, 2048)] {
            let columns: &[usize] = if k == 257 {
                &[127, 128, 256]
            } else if k == 2048 {
                &[0, 127, 128, 511, 512, 1023, 1024, 2047]
            } else {
                &[0, 127, 128, 511, 512, 1023, 1024, 5119]
            };
            let shape = layout.scale_shape(n, k).map(|v| v as u32);
            let scale_cols = shape[1];
            let codes: Vec<u8> = (0..n * k)
                .map(|i| [0x2d, 0x35, 0x41][i as usize % 131 % 3])
                .collect();
            let scales: Vec<bf16> = (0..shape[0] * scale_cols)
                .map(|i| bf16::from_f32([1.0078125, 0.03125, 3.140625][i as usize % 137 % 3]))
                .collect();
            let wb = s.clone_htod(&codes)?;
            let sb = s.clone_htod(&scales)?;
            let codes_view = view(&wb, s, [n, k], [u64::from(k), 1])?;
            let scales_view = view(&sb, s, shape, [u64::from(scale_cols), 1])?;
            for m in 1u32..=5 {
                let mut inputs = vec![bf16::ZERO; (m * k) as usize];
                for row in 0..m as usize {
                    for (i, &col) in columns.iter().enumerate() {
                        let coefficients = [1.0f32, 1.0, -1.0, 2.0, -2.0, 1.0, 1.0, -1.0];
                        let row_values = [1.0f32, -1.0, 2.0, -2.0, 4.0];
                        inputs[row * k as usize + col] =
                            bf16::from_f32(coefficients[i] * row_values[row]);
                    }
                }
                let mut xb = s.clone_htod(&inputs)?;
                let yb = s.alloc_zeros::<bf16>((m * n) as usize)?;
                let x = view(&xb, s, [m, k], [u64::from(k), 1])?;
                let mut y = TensorMut(view(&yb, s, [m, n], [u64::from(n), 1])?);
                blas.linear_typed(
                    if m == 1 {
                        ExecutionPhase::Decode
                    } else {
                        ExecutionPhase::Prefill
                    },
                    LinearWeightRef::Fp8 {
                        layout,
                        codes: codes_view,
                        scale: Fp8ScaleRef::Bf16(scales_view),
                    },
                    x,
                    &mut y,
                )?;
                let got = s.clone_dtoh(&yb)?;
                ensure!(
                    got.iter().all(|v| v.is_finite()),
                    "direct FP8 sparse non-finite M={m}"
                );
                let expected: Vec<_> = (0..(m * n) as usize)
                    .map(|index| {
                        let row = index / n as usize;
                        let out = index % n as usize;
                        bf16::from_f32(
                            columns
                                .iter()
                                .map(|&col| {
                                    effective_weight(
                                        codes[out * k as usize + col],
                                        scales[match layout {
                                            Fp8ScaleLayout::Block(_) => {
                                                (out / 128) * scale_cols as usize + col / 128
                                            }
                                            Fp8ScaleLayout::PerChannel => out,
                                        }],
                                    )
                                    .to_f32()
                                        * inputs[row * k as usize + col].to_f32()
                                })
                                .sum::<f32>(),
                        )
                    })
                    .collect();
                ensure!(
                    got.iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "direct FP8 effective-weight rounding mismatch M={m}"
                );
                if m > 1 {
                    let rotated: Vec<_> = inputs[k as usize..]
                        .iter()
                        .chain(&inputs[..k as usize])
                        .copied()
                        .collect();
                    s.memcpy_htod(&rotated, &mut xb)?;
                    blas.linear_typed(
                        ExecutionPhase::Prefill,
                        LinearWeightRef::Fp8 {
                            layout,
                            codes: codes_view,
                            scale: Fp8ScaleRef::Bf16(scales_view),
                        },
                        x,
                        &mut y,
                    )?;
                    let mutant = s.clone_dtoh(&yb)?;
                    ensure!(
                        mutant.iter().all(|v| v.is_finite()),
                        "direct FP8 mutant non-finite M={m}"
                    );
                    ensure!(
                        mutant.iter().enumerate().all(|(i, v)| v.is_finite()
                            && v.to_bits()
                                == expected[((i / n as usize + 1) % m as usize) * n as usize
                                    + i % n as usize]
                                    .to_bits()),
                        "FP8 rotated-input reference mismatch M={m}"
                    );
                    let mutant_mismatches = mutant
                        .iter()
                        .zip(&expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(
                        mutant_mismatches > 0,
                        "FP8 wrong-row mutant undetected M={m}"
                    );
                    eprintln!("Q38_FP8_ROW_MUTANT M={m} mismatches={mutant_mismatches} PASS");
                }
                eprintln!(
                    "Q38_FP8_DIRECT layout={layout:?} M={m} stored_weight=[{n},{k}] scale=[{},{}] exact=PASS",
                    shape[0], scale_cols
                );
            }
        }
    }
    if let Ok(path) = std::env::var("FF_Q38_OFFICIAL_SAMPLE") {
        let path = std::path::Path::new(&path);
        let dir = path
            .parent()
            .ok_or_else(|| anyhow::anyhow!("official fixture has no parent"))?;
        // Fixture uses the same safetensors basename and shared Loader as a checkpoint.
        let mapped = crate::checkpoint::MappedCheckpoint::open(dir)?;
        let views = mapped.views()?;
        let tensors = views
            .get("model.safetensors")
            .ok_or_else(|| anyhow::anyhow!("official fixture shard missing"))?;
        let manifest = crate::checkpoint::TensorManifest {
            entries: std::collections::BTreeMap::new(),
            resident_bytes: 204497280,
        };
        let (uploaded, _) =
            super::weights::checkpoint_mapped(&mapped, &d, Some(&manifest), false, |loader| {
                let mut values = Vec::new();
                for (label, n, k) in [
                    ("q", 12288u32, 5120u32),
                    ("gdn", 10240, 5120),
                    ("mlp", 17408, 5120),
                ] {
                    let codes = loader.load_bytes(
                        &format!("{label}.weight"),
                        &[n as usize, k as usize],
                        safetensors::Dtype::F8_E4M3,
                    )?;
                    let scales = loader.load(&[(
                        format!("{label}.weight_scale_inv"),
                        vec![n.div_ceil(128) as usize, k.div_ceil(128) as usize],
                    )])?;
                    values.push((label, n, k, codes, scales));
                }
                Ok(values)
            })?;
        for (label, n, k, codes, scales) in uploaded {
            let source = tensors.tensor(&format!("{label}.weight"))?;
            let scale_source = tensors.tensor(&format!("{label}.weight_scale_inv"))?;
            let expected = |row: u32, col: u32| {
                let code = source.data()[(u64::from(row) * u64::from(k) + u64::from(col)) as usize];
                let index = ((row / 128) * k.div_ceil(128) + col / 128) as usize * 2;
                let scale = bf16::from_bits(u16::from_le_bytes([
                    scale_source.data()[index],
                    scale_source.data()[index + 1],
                ]));
                effective_weight(code, scale)
            };
            let w = view(&codes, s, [n, k], [u64::from(k), 1])?;
            let sc = view(
                &scales,
                s,
                [n.div_ceil(128), k.div_ceil(128)],
                [u64::from(k.div_ceil(128)), 1],
            )?;
            let materialized = s.alloc_zeros::<bf16>((u64::from(n) * u64::from(k)) as usize)?;
            let mut mat = TensorMut(view(&materialized, s, [n, k], [u64::from(k), 1])?);
            fp8.materialize(
                s,
                w,
                Fp8ScaleRef::Bf16(sc),
                Fp8ScaleLayout::Block(
                    crate::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                        .expect("valid BF16 block scale"),
                ),
                &mut mat,
            )?;
            for row in [0u32, 127, 128, n - 1] {
                let base = row as usize * k as usize;
                let got = s.clone_dtoh(&materialized.slice(base..base + k as usize))?;
                for (col, value) in got.iter().enumerate() {
                    ensure!(
                        value.to_bits() == expected(row, col as u32).to_bits(),
                        "official {label} dequant mismatch ({row},{col})"
                    );
                }
            }
            let mut xb = s.alloc_zeros::<bf16>(k as usize)?;
            let yb = s.alloc_zeros::<bf16>(n as usize)?;
            let x = view(&xb, s, [1, k], [u64::from(k), 1])?;
            let mut y = TensorMut(view(&yb, s, [1, n], [u64::from(n), 1])?);
            blas.prepare_fixed(1, n, k)?;
            for col in [127u32, 128, k - 1] {
                let mut onehot = vec![bf16::ZERO; k as usize];
                onehot[col as usize] = bf16::ONE;
                s.memcpy_htod(&onehot, &mut xb)?;
                for (phase, weight) in [
                    (ExecutionPhase::Prefill, LinearWeightRef::Bf16(mat.read())),
                    (
                        ExecutionPhase::Decode,
                        LinearWeightRef::Fp8 {
                            layout: Fp8ScaleLayout::Block(
                                crate::fp8::Fp8BlockScale::new(
                                    [128, 128],
                                    safetensors::Dtype::BF16,
                                )
                                .expect("valid BF16 block scale"),
                            ),
                            codes: w,
                            scale: Fp8ScaleRef::Bf16(sc),
                        },
                    ),
                ] {
                    blas.linear_typed(phase, weight, x, &mut y)?;
                    let got = s.clone_dtoh(&yb)?;
                    for (row, value) in got.iter().enumerate() {
                        ensure!(
                            value.to_f32() == expected(row as u32, col).to_f32(),
                            "official {label} {phase:?} onehot mismatch ({row},{col})"
                        );
                    }
                }
            }
            eprintln!(
                "Q38_OFFICIAL_MATRIX {label} N={n} K={k} raw_upload/dequant_samples/Lt_onehot/direct_GEMV_onehot PASS"
            );
        }
    } else {
        eprintln!("Q38_OFFICIAL_MATRIX SKIP: FF_Q38_OFFICIAL_SAMPLE unset");
    }
    let common = CommonOpsRef::new(&d.ctx)?;
    let (mut metadata, mref) = meta(s, 7, 2, 64)?;
    let rows = RowDomain {
        meta: mref,
        row_base: 0,
        row_capacity: 3,
    };
    for width in [128u32, 256, 5120] {
        let x = s.clone_htod(&vec![bf16::ONE; (3 * width) as usize])?;
        let weight = s.clone_htod(&vec![bf16::ZERO; width as usize])?;
        let y = s.clone_htod(&vec![bf16::from_f32(-17.0); (3 * width) as usize])?;
        let xv = view(
            &x,
            s,
            [3, 1, width],
            [u64::from(width), u64::from(width), 1],
        )?;
        let wv = view(&weight, s, [width], [1])?;
        let mut yv = TensorMut(view(&y, s, xv.shape, xv.stride)?);
        common.norm.rms_with(
            s,
            rows,
            xv,
            wv,
            &mut yv,
            RmsOptions {
                mode: RmsMode::ZeroCentered,
                eps: 1e-6,
            },
        )?;
        let got = s.clone_dtoh(&y)?;
        ensure!(
            got[..(2 * width) as usize]
                .iter()
                .all(|v| v.to_bits() == bf16::ONE.to_bits()),
            "zero-centered w=0 counterexample failed"
        );
        ensure!(
            got[(2 * width) as usize..]
                .iter()
                .all(|v| v.to_bits() == bf16::from_f32(-17.0).to_bits()),
            "inactive norm row was written"
        );
        common.norm.rms_with(
            s,
            rows,
            xv,
            wv,
            &mut yv,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: 1e-6,
            },
        )?;
        ensure!(
            s.clone_dtoh(&y)?[..(2 * width) as usize]
                .iter()
                .all(|v| v.to_f32() == 0.0),
            "Standard norm did not use w directly"
        );
        common.norm.rms_gated(
            s,
            rows,
            GatedRmsInput {
                mode: super::ops::GatedRmsMode::SiluBf16,
                x: xv,
                weight: wv,
                gate: xv,
            },
            &mut yv,
            1e-6,
        )?;
        ensure!(
            s.clone_dtoh(&y)?[..(2 * width) as usize]
                .iter()
                .all(|v| v.to_f32() == 0.0),
            "gated Standard norm mismatch"
        );
    }
    let width = 128u32;
    let mut data = vec![bf16::ZERO; 3 * 128];
    data[0] = bf16::ONE;
    data[128] = bf16::from_f32(2.0);
    let x = s.clone_htod(&data)?;
    let y = s.alloc_zeros::<bf16>(3 * 128)?;
    let xv = view(&x, s, [3, 1, width], [128, 128, 1])?;
    let mut yv = TensorMut(view(&y, s, xv.shape, xv.stride)?);
    common.norm.l2_heads(s, rows, xv, &mut yv, 1e-6)?;
    let got = s.clone_dtoh(&y)?;
    for (i, v) in got.iter().enumerate() {
        ensure!(
            v.to_bits()
                == if i == 0 || i == 128 {
                    bf16::ONE.to_bits()
                } else {
                    0
                },
            "BF16 l2 one-hot mismatch"
        );
    }
    // This dyadic fixture distinguishes the mandated BF16 chain from FP32-only L2.
    // Rounded BF16 squares sum exactly to 87; the two algorithms differ at 85 lanes.
    let chain_data: Vec<bf16> = (0..3 * 128)
        .map(|i| bf16::from_f32(if i % 128 % 3 == 0 { 0.125 } else { 1.0078125 }))
        .collect();
    let chain_x = s.clone_htod(&chain_data)?;
    let chain_view = view(&chain_x, s, [3, 1, 128], [128, 128, 1])?;
    common.norm.l2_heads(s, rows, chain_view, &mut yv, 1e-6)?;
    let chain_y = s.clone_dtoh(&y)?;
    for (i, value) in chain_y[..256].iter().enumerate() {
        let want = bf16::from_f32(if i % 128 % 3 == 0 {
            55.0 / 4096.0
        } else {
            111.0 / 1024.0
        });
        ensure!(
            value.to_bits() == want.to_bits(),
            "L2 visible BF16 chain mismatch at {i}; FP32 shortcut would produce 0.10791015625 on large lanes"
        );
    }
    let zero = s.alloc_zeros::<bf16>(3 * 128)?;
    let zv = view(&zero, s, xv.shape, xv.stride)?;
    common.gate.sigmoid_mul(s, rows, xv, zv, &mut yv)?;
    let got = s.clone_dtoh(&y)?;
    ensure!(
        got[0].to_f32() == 0.5 && got[128].to_f32() == 1.0,
        "sigmoid gate boundary mismatch"
    );
    common.gate.silu(s, rows, zv, &mut yv)?;
    ensure!(
        s.clone_dtoh(&y)?.iter().all(|v| v.to_f32() == 0.0),
        "SiLU zero mismatch"
    );
    for width in [128u32, 17_408] {
        let count = 3 * width as usize;
        let swiglu_gate = (0..count)
            .map(|i| bf16::from_f32(((i % 17) as f32) * 0.125 - 1.0))
            .collect::<Vec<_>>();
        let swiglu_up = (0..count)
            .map(|i| bf16::from_f32(1.0 + ((i % 5) as f32) * 0.25))
            .collect::<Vec<_>>();
        let gate_x = s.clone_htod(&swiglu_gate)?;
        let up_x = s.clone_htod(&swiglu_up)?;
        let baseline = s.alloc_zeros::<bf16>(count)?;
        let fused = s.clone_htod(&vec![bf16::from_f32(-17.0); count])?;
        let gate_view = view(
            &gate_x,
            s,
            [3, 1, width],
            [u64::from(width), u64::from(width), 1],
        )?;
        let up_view = view(&up_x, s, gate_view.shape, gate_view.stride)?;
        let mut baseline_view = TensorMut(view(&baseline, s, gate_view.shape, gate_view.stride)?);
        let mut fused_view = TensorMut(view(&fused, s, gate_view.shape, gate_view.stride)?);
        common.gate.silu(s, rows, gate_view, &mut baseline_view)?;
        common
            .gate
            .swiglu(s, rows, gate_view, up_view, &mut fused_view)?;
        let activated = s.clone_dtoh(&baseline)?;
        let multiplied = s.clone_dtoh(&fused)?;
        ensure!(
            activated.iter().chain(&multiplied).all(|v| v.is_finite()),
            "nonfinite SwiGLU component output"
        );
        let mismatches = (0..2 * width as usize)
            .filter(|&i| {
                multiplied[i].to_bits()
                    != bf16::from_f32(activated[i].to_f32() * swiglu_up[i].to_f32()).to_bits()
            })
            .count();
        let inactive = multiplied[2 * width as usize..]
            .iter()
            .filter(|v| v.to_bits() != bf16::from_f32(-17.0).to_bits())
            .count();
        eprintln!(
            "Q38_SWIGLU width={width} finite=true active_mismatches={mismatches} inactive_mismatches={inactive}"
        );
        for i in 0..2 * width as usize {
            let want = bf16::from_f32(activated[i].to_f32() * swiglu_up[i].to_f32());
            ensure!(
                multiplied[i].to_bits() == want.to_bits(),
                "fused SwiGLU bit mismatch at {i}"
            );
        }
        ensure!(
            multiplied[2 * width as usize..]
                .iter()
                .all(|v| v.to_bits() == bf16::from_f32(-17.0).to_bits()),
            "inactive fused SwiGLU row was written"
        );
    }
    let a = s.alloc_zeros::<bf16>(3 * 48)?;
    let log = s.alloc_zeros::<bf16>(48)?;
    let beta = s.alloc_zeros::<bf16>(3 * 48)?;
    let g = s.alloc_zeros::<f32>(3 * 48)?;
    let av = view(&a, s, [3, 48], [48, 1])?;
    let lv = view(&log, s, [48], [1])?;
    let mut bv = TensorMut(view(&beta, s, [3, 48], [48, 1])?);
    let mut gv = TensorMut(view(&g, s, [3, 48], [48, 1])?);
    super::ops::GateOps::gdn_gates_with(
        &cubin::module(&d.ctx, "q38_common")?
            .load_function(crate::op_contract::GdnSpec::q38().gate_kernel()?)?,
        s,
        rows,
        GdnGateBindings {
            a: av,
            b: av,
            a_log: lv,
            dt_bias: lv,
            beta: &mut bv,
            g: &mut gv,
        },
    )?;
    ensure!(
        s.clone_dtoh(&beta)?[..96].iter().all(|v| v.to_f32() == 0.5),
        "beta zero-input mismatch"
    );
    let values = s.clone_dtoh(&g)?;
    let want = vec![-std::f32::consts::LN_2; 96];
    let (max_err, _) = crate::verify::max_abs_rmse("q38.g", &values[..96], &want)?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "nonfinite g for finite zero input"
    );
    // Captured common ops reread device valid_rows on every replay.
    s.synchronize()?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let capture_result = common.norm.l2_heads(s, rows, chain_view, &mut yv, 1e-6);
    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    capture_result?;
    let graph = captured?.ok_or_else(|| anyhow::anyhow!("empty common-op graph"))?;
    let marker = vec![bf16::from_f32(-17.0); 3 * 128];
    let mut y_store = y;
    s.memcpy_htod(&marker, &mut y_store)?;
    s.memcpy_htod(&[9i32, 1, 10, 64, 1, 0, 0, 0], &mut metadata)?;
    graph.launch()?;
    let replayed = s.clone_dtoh(&y_store)?;
    ensure!(
        replayed[..128]
            .iter()
            .zip(&chain_y[..128])
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "Graph/eager L2 mismatch"
    );
    ensure!(
        replayed[128..].iter().all(|v| v.to_f32() == -17.0),
        "Graph captured stale valid_rows"
    );
    drop(graph);
    eprintln!(
        "Q38_PRIMITIVE_PROBE exact_dequant=true exact_linear_shapes=true visible_norm_boundaries=true g_zero_max_abs={max_err:e}; full G2/G3 acceptance requires reference fixtures"
    );
    Ok(())
}

include!("q38_attention_tests.rs");

include!("q38_checkpoint_vision_tests.rs");

include!("q38_norm_tests.rs");

#[test]
#[ignore = "exclusive CUDA; FF_Q38_GPU_WINDOW=granted"]
fn dsa_bounded_topk_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    use super::{
        moe::testing,
        selection::{DsaSelectionPlan, DsaTopKInput, DsaTopKOutput},
    };
    for shape in [[0, 7, 7], [4, 0, 7], [4, 7, 0], [4, 7, 2049]] {
        ensure!(
            DsaSelectionPlan::new(&device.ctx, shape[0], shape[1], shape[2]).is_err(),
            "selection setup capacity control"
        );
    }
    let mut defects = 0;
    for (candidates, keep) in [
        (7, 7),
        (512, 512),
        (2048, 512),
        (2048, 2047),
        (2048, 2048),
        (65536, 512),
        (65536, 2048),
    ] {
        let plan = DsaSelectionPlan::new(&device.ctx, 4, candidates as u32, keep as u32)?;
        let mut scores = vec![0.0f32; 4 * candidates];
        let mut ids = vec![0i32; 4 * candidates];
        let mut expected_ids = vec![-1; 4 * keep];
        let mut expected_scores = vec![f32::NEG_INFINITY; 4 * keep];
        let mut expected_margin = [f32::INFINITY; 4];
        for row in 0..4 {
            let mut sorted = Vec::new();
            for candidate in 0..candidates {
                let score = if row == 3 {
                    f32::NEG_INFINITY
                } else if row == 1 {
                    if candidate % 2 == 0 { 0.0 } else { -0.0 }
                } else if row == 2 && candidate % 11 == 0 {
                    f32::NEG_INFINITY
                } else {
                    ((candidate * 29 + 13) % 1031) as f32 / 128.0
                };
                let id = if row == 3 || (row == 2 && candidate % 13 == 0) {
                    -1
                } else {
                    ((candidate * 37) % candidates) as i32
                };
                scores[row * candidates + candidate] = score;
                ids[row * candidates + candidate] = id;
                if id >= 0 && score.is_finite() {
                    sorted.push((id, score));
                }
            }
            sorted.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .expect("finite score")
                    .then(a.0.cmp(&b.0))
            });
            for (slot, &(id, score)) in sorted.iter().take(keep).enumerate() {
                expected_ids[row * keep + slot] = id;
                expected_scores[row * keep + slot] = score;
            }
            if sorted.len() > keep {
                expected_margin[row] = sorted[keep - 1].1 - sorted[keep].1;
            }
        }
        let scores = s.clone_htod(&scores)?;
        let ids = s.clone_htod(&ids)?;
        let selected = s.clone_htod(&vec![i32::MIN; 4 * keep + 8])?;
        let values = s.clone_htod(&vec![-12345.0f32; 4 * keep + 8])?;
        let margins = s.clone_htod(&[-12345.0f32; 12])?;
        let input = DsaTopKInput {
            scores: testing::dense(&scores, s, 4, candidates as u32)?,
            ids: testing::dense(&ids, s, 4, candidates as u32)?,
        };
        let output = DsaTopKOutput {
            scores: testing::dense_mut(&values, s, 4, keep as u32)?,
            ids: testing::dense_mut(&selected, s, 4, keep as u32)?,
            margins: testing::mut_view(&margins, s, [4], [1])?,
        };
        let wrong_extent =
            DsaSelectionPlan::new(&device.ctx, 4, candidates as u32 + 1, keep as u32)?;
        ensure!(
            wrong_extent.select_scores(&input, &output, s).is_err(),
            "selection extent control"
        );
        let alias = DsaTopKOutput {
            scores: testing::dense_mut(&values, s, 4, keep as u32)?,
            ids: testing::dense_mut(&selected, s, 4, keep as u32)?,
            margins: testing::mut_view(&scores, s, [4], [1])?,
        };
        ensure!(
            plan.select_scores(&input, &alias, s).is_err(),
            "selection alias control"
        );
        device.finish_upload()?;
        for graph in [false, true] {
            if graph {
                s.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
            }
            plan.select_scores(&input, &output, s)?;
            if graph {
                s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                    .context("Runner FAIL empty selection graph")?
                    .launch()?;
            }
            let selected = s.clone_dtoh(&selected)?;
            let values = s.clone_dtoh(&values)?;
            let margins = s.clone_dtoh(&margins)?;
            ensure!(
                selected[4 * keep..].iter().all(|&v| v == i32::MIN)
                    && values[4 * keep..].iter().all(|&v| v == -12345.0)
                    && margins[4..].iter().all(|&v| v == -12345.0),
                "selection output guard"
            );
            let pass = selected[..4 * keep] == expected_ids
                && values[..4 * keep] == expected_scores
                && margins[..4] == expected_margin;
            defects += usize::from(!pass);
            println!(
                "{} DSA_BOUNDED_TOPK candidates={candidates} keep={keep} rows=4 graph={graph} exact_ids_scores_margin={pass}",
                if pass { "PASS" } else { "DEFECT" }
            );
        }
    }
    println!("DSA_BOUNDED_TOPK_SUMMARY cases=7 modes=2 defects={defects}");
    ensure!(defects == 0, "DEFECT bounded topk count={defects}");
    Ok(())
}
