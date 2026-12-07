use super::*;
#[cfg(feature = "cuda")]
use super::{
    hi3d::Hi3DImageConditioner,
    idol::{IdolCamera, IdolConfig, IdolOctreeDecoder, IdolVisionEncoderRuntime},
    pixal3d_conditioning::{PixalConditioningRuntime, PixalConditioningShape, ProjectionCamera},
};
use crate::backend::cuda::weights::StoredTensor;
#[cfg(feature = "cuda")]
use crate::backend::cuda::{env_path, fixture_reference};

pub(super) fn test_blas(
    device: &Device,
    output: &std::path::Path,
    closure: std::rc::Rc<crate::backend::cuda::closure::Closure>,
) -> Result<Blas> {
    #[cfg(feature = "cuda")]
    {
        let ops = crate::backend::cuda::ops::Ops::new(&device.ctx)?;
        Blas::new(device, &ops, output, closure)
    }
    #[cfg(feature = "rocm")]
    {
        let _ = (output, closure);
        Blas::new(device.stream.clone())
    }
}

fn q38_geometry() -> VisionGeometry {
    VisionGeometry {
        spec: VisionSpec::q38(),
        patch: PATCH,
        mlp: 4304,
        insert_scale: 1,
        insert_layer: None,
        deepstack: None,
    }
}
#[test]
fn minicpm_window_attention_holds_no_key_tile_padding() -> Result<()> {
    let root = serde_json::from_str(include_str!("../../../tests/data/minicpm-config.json"))?;
    let model = ModelSpec::minicpm(&root, &serde_json::json!({"eos_token_id":[248044,248046]}))?;
    let geometry = VisionGeometry::from_model(&model)?;
    // One image of 1,120 patches, the recorded 4090 media request.
    let grid = [crate::vision_input::ImageGrid { t: 1, h: 28, w: 40 }];
    let mut packings = VisionPackings::new(&geometry, &grid)?;
    let window = packings.window.as_ref().context("insert window packing")?;
    assert_eq!((window.real_rows(), window.padded_rows()), (1120, 1120));
    let prefix = if cfg!(feature = "rocm") { 5_160_960 } else { 0 };
    assert_eq!(
        tower_bytes(&geometry, &packings, true)?.0,
        44_383_000 + prefix
    );
    // Planted mutant: the windows padded to the key tile, the recorded request bytes.
    packings.window = Some(PatchPacking::build(&[PatchGrid { h: 2, w: 2 }; 280])?);
    assert_eq!(
        tower_bytes(&geometry, &packings, true)?.0,
        121_649_944 + prefix
    );
    Ok(())
}

#[test]
fn tower_budget_includes_image_padding_and_merger_output() -> Result<()> {
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }, PatchGrid { h: 2, w: 4 }])?;
    assert_eq!((packing.real_rows(), packing.padded_rows()), (12, 128));
    let packings = VisionPackings {
        tower: packing.clone(),
        down: None,
        window: None,
    };
    let (bytes, scratch) = tower_bytes(&q38_geometry(), &packings, true)?;
    let row_bytes = if cfg!(feature = "rocm") { 23072 } else { 18464 };
    let expected =
        12 * row_bytes + 12 * (1152 * 5 + 4304) * 2 + 128 * 1152 * 2 + 3 * 5120 * 2 + 40 + scratch;
    assert_eq!(bytes, expected);
    assert!(scratch >= VisionMergerOps::workspace(&VisionSpec::q38(), 12)?.bytes as usize);
    let deepstack = VisionGeometry {
        deepstack: Some([8, 16, 24]),
        ..q38_geometry()
    };
    assert_eq!(
        tower_bytes(&deepstack, &packings, true)?,
        (expected + 3 * 3 * 5120 * 2, scratch)
    );
    let root = serde_json::from_str(include_str!("../../../tests/data/gemma4-e2b-config.json"))?;
    let model = ModelSpec::gemma4(&root, &serde_json::json!({"eos_token_id":1}))?;
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let ids = [
        vec![vision.start_token],
        vec![vision.image_token; 280],
        vec![vision.end_token],
    ]
    .concat()
    .repeat(2);
    let modalities = [vec![0], vec![1; 280], vec![0]].concat().repeat(2);
    let pixels = vec![0.25; 2 * 2520 * 768];
    let grids = [ImageGrid { t: 1, h: 42, w: 60 }; 2];
    let input = MultimodalInput {
        audio: &[],
        input_ids: &ids,
        modality_ids: &modalities,
        pixel_values: &pixels,
        grids: &grids,
    };
    let single = MultimodalInput {
        audio: &[],
        input_ids: &ids[..282],
        modality_ids: &modalities[..282],
        pixel_values: &pixels[..2520 * 768],
        grids: &grids[..1],
    };
    let single_bytes = VisionRuntime::request_bytes(&model, &single, 1024, false)?;
    let pair_bytes = VisionRuntime::request_bytes(&model, &input, 1024, false)?;
    assert_eq!(
        pair_bytes - single_bytes,
        2520 * (4 * 768 + 2 * 64) + 280 * 1536 * 2 + 64
    );
    assert!(single_bytes >= 2520 * 768 * 4 + 280 * 1536 * 2 + 2520 * 768 * 2);
    assert!(VisionRuntime::request_bytes(&model, &input, 512, false).is_err());
    Ok(())
}

#[test]
#[ignore = "requires local vision GPU window; pack and graph position checks"]
fn vision_pack_positions_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let io = VisionIo::new(&device, OUTPUT)?;
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }, PatchGrid { h: 14, w: 20 }])?;
    let rows = packing.real_rows();
    let padded = packing.padded_rows();
    let host: Vec<_> = (0..rows as usize * 3456)
        .map(|i| bf16::from_bits((i as u16).wrapping_mul(40503)))
        .collect();
    let raw = s.clone_htod(&host)?;
    let guard = bf16::from_bits(0xa55a);
    let guard_words = 8;
    let guarded = |n| s.clone_htod(&vec![guard; n + 2 * guard_words]);
    let q = guarded(rows as usize * 1152)?;
    let k = guarded(rows as usize * 1152)?;
    let v = guarded(padded as usize * 1152)?;
    let input = dense(&raw, s, [rows, 3456])?;
    let qv = dense_at(&q, s, [16, rows, 72], guard_words)?;
    let kv = dense_at(&k, s, [16, rows, 72], guard_words)?;
    let vv = dense_at(&v, s, [16, padded, 72], guard_words)?;
    let mut misaligned = qv;
    misaligned.ptr += 2;
    assert!(
        io.pack_fused(s, &input, [&misaligned, &kv, &vv], [[0, 0, 1]])
            .is_err()
    );
    let wrong_shape = dense_at(&q, s, [16, rows, 71], guard_words)?;
    assert!(
        io.pack_fused(s, &input, [&wrong_shape, &kv, &vv], [[0, 0, 1]])
            .is_err()
    );
    for image in 0..packing.images() {
        let first = packing.cu_seqlens()[image] as u32;
        let n = packing.cu_seqlens()[image + 1] as u32 - first;
        let key_first = packing.k_bases()[image] as u32;
        for (offset, count) in [(0, n - 1), (n - 1, 1)] {
            io.pack_fused(
                s,
                &input,
                [&qv, &kv, &vv],
                [[first + offset, key_first + offset, count]],
            )?;
        }
    }
    let q = s.clone_dtoh(&q)?;
    let k = s.clone_dtoh(&k)?;
    let v = s.clone_dtoh(&v)?;
    let mut expected_v = vec![guard.to_bits(); v.len()];
    for image in 0..packing.images() {
        let first = packing.cu_seqlens()[image] as usize;
        let end = packing.cu_seqlens()[image + 1] as usize;
        for row in first..end {
            for h in 0..16usize {
                for d in 0..72 {
                    let src = row * 3456 + h * 72 + d;
                    let dst = guard_words + (h * rows as usize + row) * 72 + d;
                    assert_eq!(q[dst].to_bits(), host[src].to_bits());
                    assert_eq!(k[dst].to_bits(), host[src + 1152].to_bits());
                    let vr = packing.k_bases()[image] as usize + row - first;
                    expected_v[guard_words + (h * padded as usize + vr) * 72 + d] =
                        host[src + 2304].to_bits();
                }
            }
        }
    }
    let bits: Vec<_> = v.into_iter().map(bf16::to_bits).collect();
    assert_eq!(
        bits, expected_v,
        "V packing changed an image or its padding"
    );
    let wrong_base = packing.cu_seqlens()[1] as usize;
    assert_ne!(
        bits[guard_words + wrong_base * 72],
        host[wrong_base * 3456 + 2304].to_bits()
    );
    for plane in [&q, &k] {
        assert!(
            plane[..guard_words]
                .iter()
                .chain(&plane[plane.len() - guard_words..])
                .all(|word| word.to_bits() == guard.to_bits())
        );
    }

    let gather =
        cubin::module(&device.ctx, "q38_vision_io")?.load_function("q38_text_positions")?;
    let image_axes: Vec<i32> = (0..12).flat_map(|p| [p, p / 2, p / 3]).collect();
    let mut table = s.clone_htod(&image_axes)?;
    let active = s.clone_htod(&[-1i32; 15])?;
    let mut meta = s.clone_htod(&[2i32, 3, 5, 12, 1, 0, 0, 0])?;
    let tp = {
        let (ptr, _guard) = table.device_ptr(s);
        ptr
    };
    let ap = {
        let (ptr, _guard) = active.device_ptr(s);
        ptr
    };
    let mp = {
        let (ptr, _guard) = meta.device_ptr(s);
        ptr
    };
    let launch = || -> Result<()> {
        unsafe {
            s.launch_builder(&gather)
                .arg(&tp)
                .arg(&ap)
                .arg(&mp)
                .arg(&5u32)
                .launch(grid(1, 256))?;
        }
        Ok(())
    };
    launch()?;
    let got = s.clone_dtoh(&active)?;
    assert_eq!(&got[..9], &image_axes[6..15]);
    assert_eq!(&got[9..], &[-1; 6]);
    s.memcpy_htod(&[5i32, 1, 6, 12, 1, 0, 0, 0], &mut meta)?;
    s.synchronize()?;
    let graph = crate::backend::cuda::moe::testing::capture(s, launch)?;
    graph.launch()?;
    assert_eq!(&s.clone_dtoh(&active)?[..3], &image_axes[15..18]);
    let text: Vec<i32> = (0..12).flat_map(|p| [p; 3]).collect();
    s.memcpy_htod(&text, &mut table)?;
    s.memcpy_htod(&[6i32, 1, 7, 12, 1, 0, 0, 0], &mut meta)?;
    graph.launch()?;
    assert_eq!(&s.clone_dtoh(&active)?[..3], &[6; 3]);
    eprintln!("VISION_PACK_AND_POSITIONS two images/padding/nonzero prefix/tail/graph/reset PASS");
    Ok(())
}
#[test]
fn prefix_budget_is_checked_and_counts_each_live_buffer() {
    let row_bytes = if cfg!(feature = "rocm") { 23072 } else { 18464 };
    assert_eq!(
        prefix_bytes(256, &q38_geometry(), true).unwrap(),
        256 * row_bytes
    );
    for (rows, delta) in [(1120, 5_160_960), (7104, 32_735_232)] {
        let geometry = q38_geometry();
        let off = prefix_bytes(rows, &geometry, false).unwrap();
        let on = prefix_bytes(rows, &geometry, true).unwrap();
        assert_eq!(on - off, delta);
        let packing = VisionPackings::new(
            &geometry,
            &[ImageGrid {
                t: 1,
                h: 2,
                w: rows as u32 / 2,
            }],
        )
        .unwrap();
        let (off_total, scratch) = tower_bytes(&geometry, &packing, false).unwrap();
        let (on_total, trace_scratch) = tower_bytes(&geometry, &packing, true).unwrap();
        assert_eq!(on_total - off_total, delta);
        assert_eq!(scratch, trace_scratch);
        let free = off_total + 4096;
        assert!(check_vision_budget(off_total, free, 4096).is_ok());
        assert!(check_vision_budget(on_total, free, 4096).is_err());
    }
    assert!(prefix_bytes(0, &q38_geometry(), true).is_err());
    assert!(prefix_bytes(usize::MAX, &q38_geometry(), true).is_err());
}
#[test]
fn splice_guards_reject_mismatched_ranges_and_aliases() -> Result<()> {
    let features = unsafe {
        Tensor::new(
            0x10000,
            [4, OUTPUT],
            [u64::from(OUTPUT), 1],
            4 * u64::from(OUTPUT) * 2,
        )?
    };
    let output = unsafe {
        Tensor::new(
            0x100000,
            [6, OUTPUT],
            [u64::from(OUTPUT), 1],
            6 * u64::from(OUTPUT) * 2,
        )?
    };
    let good = SpliceRange {
        chunk_rows: 2..5,
        feature_rows: 1..4,
    };
    assert_eq!(splice_bounds(&features, &output, &good, OUTPUT)?, 3);
    assert!(
        splice_bounds(
            &features,
            &output,
            &SpliceRange {
                chunk_rows: 2..5,
                feature_rows: 2..5
            },
            OUTPUT
        )
        .is_err()
    );
    assert!(
        splice_bounds(
            &features,
            &output,
            &SpliceRange {
                chunk_rows: 2..6,
                feature_rows: 1..4
            },
            OUTPUT
        )
        .is_err()
    );
    assert!(splice_bounds(&features, &features, &good, OUTPUT).is_err());
    Ok(())
}

#[test]
#[ignore = "requires explicit local vision GPU window: FF_Q38_VISION_WINDOW=granted"]
fn vision_io_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let io = Arc::new(VisionIo::new(&device, OUTPUT)?);
    let model = ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
        &serde_json::Value::Null,
    )?;
    let image_grids = [crate::vision_input::ImageGrid { t: 1, h: 4, w: 6 }];
    let rows = 24u32;
    let physical_fp16 = device.info.arch.fp16_stored_half();
    let store = |x: f32| {
        if physical_fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let load = |x: bf16| {
        if physical_fp16 {
            half::f16::from_bits(x.to_bits()).to_f32()
        } else {
            x.to_f32()
        }
    };
    let pattern = [
        -1.0f32,
        -0.25,
        -0.0,
        0.0,
        0.1,
        f32::from_bits(0x3f80_8000),
        1.0039064,
        f32::from_bits(0xbf80_8000),
    ];
    let pixels: Vec<_> = (0..rows as usize * PATCH as usize)
        .map(|i| pattern[i % pattern.len()])
        .collect();
    let input = s.clone_htod(&pixels)?;
    let packed = s.clone_htod(&vec![bf16::NAN; pixels.len()])?;
    io.cast_patches(
        s,
        dense(&input, s, [rows, PATCH])?,
        &mut TensorMut(dense(&packed, s, [rows, PATCH])?),
        PATCH,
    )?;
    ensure!(
        s.clone_dtoh(&packed)?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
            == pixels
                .iter()
                .copied()
                .map(|v| store(v).to_bits())
                .collect::<Vec<_>>(),
        "patch cast mismatch"
    );

    let tables = VisionPositions::new(
        model.vision.as_ref().unwrap(),
        model.architecture,
        &image_grids,
        rows as usize,
    )?;
    let indices: Vec<_> = tables.bilinear_indices.iter().flatten().copied().collect();
    let coefficients: Vec<_> = tables.bilinear_weights.iter().flatten().copied().collect();
    let position_host: Vec<_> = (0..2304 * HIDDEN as usize)
        .map(|i| bf16::from_f32((i % 17) as f32 / 32.0 - 0.25))
        .collect();
    let patch_host: Vec<_> = (0..rows as usize * HIDDEN as usize)
        .map(|i| store((i % 7) as f32 / 16.0 - 0.125))
        .collect();
    let position = s.clone_htod(&position_host)?;
    let patch = s.clone_htod(&patch_host)?;
    let index = s.clone_htod(&indices)?;
    let mut expected_pos = Vec::with_capacity(patch_host.len());
    let mut expected_hidden = Vec::with_capacity(patch_host.len());
    for (i, patch_word) in patch_host.iter().enumerate() {
        let row = i / HIDDEN as usize;
        let col = i % HIDDEN as usize;
        let mut sum = 0f32;
        for corner in 0..4 {
            let ix = corner * rows as usize + row;
            sum += position_host[indices[ix] as usize * HIDDEN as usize + col].to_f32()
                * coefficients[ix];
        }
        expected_pos.push(sum.to_bits());
        expected_hidden.push(store(load(*patch_word) + load(store(sum))).to_bits());
    }
    let rounded_mismatches = expected_pos
        .iter()
        .filter(|&&word| load(store(f32::from_bits(word))).to_bits() != word)
        .count();
    ensure!(
        rounded_mismatches > 0,
        "rounded-position control did not discriminate"
    );
    for trace in [false, true] {
        let tables = BilinearTables::new(s, &coefficients, patch_host.len(), trace)?;
        assert_eq!(tables.values.is_some(), trace);
        assert_eq!(tables.trace_values().is_ok(), trace);
        for graph in [false, true] {
            let hidden = s.clone_htod(&vec![bf16::NAN; patch_host.len()])?;
            device.finish_upload()?;
            let pos = tables
                .values
                .as_ref()
                .map(|v| dense(v, s, [rows, HIDDEN]).map(TensorMut))
                .transpose()?;
            let inputs = PositionInputs {
                table: dense(&position, s, [2304, HIDDEN])?,
                indices: dense(&index, s, [4, rows])?,
                weights: dense(&tables.coefficients, s, [4, rows])?,
                patches: dense(&patch, s, [rows, HIDDEN])?,
                bias: None,
                trace_patches: false,
            };
            let hidden_view = dense(&hidden, s, [rows, HIDDEN])?;
            let launch = || io.position_add(s, inputs, &mut TensorMut(hidden_view), pos, HIDDEN);
            if graph {
                crate::backend::cuda::moe::testing::capture(s, launch)?.launch()?;
            } else {
                launch()?;
            }
            ensure!(
                s.clone_dtoh(&hidden)?
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(expected_hidden.iter().copied()),
                "position hidden mismatch trace={trace} graph={graph}"
            );
            if let Some(values) = &tables.values {
                ensure!(
                    s.clone_dtoh(values)?
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected_pos.iter().copied()),
                    "FP32 position trace mismatch graph={graph}"
                );
            }
            println!(
                "VISION_POSITION_PASS trace={trace} graph={graph} trace_elements={} rounded_control_mismatches={rounded_mismatches}",
                tables.values.as_ref().map_or(0, |v| v.len())
            );
        }
    }

    let mut ids = vec![100, 248053];
    ids.extend([248056; 6]);
    ids.extend([248054, 200]);
    let mut modalities = vec![0; 10];
    modalities[2..8].fill(1);
    for width in [1536, 2048, 2560, OUTPUT] {
        let io = Arc::new(VisionIo::new(&device, width)?);
        let plan = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: &pixels,
            grids: &image_grids,
        }
        .validate(&model, 32)?;
        let feature_host: Vec<_> = (0..6 * width as usize)
            .map(|i| bf16::from_bits(0x3e00 + ((i * 37) % 509) as u16))
            .collect();
        let mut encoded = EncodedImages::new(plan, s.clone_htod(&feature_host)?, io)?;
        let sentinel = bf16::from_f32(-7.0);
        for first in [0usize, 5, 10] {
            let output = s.clone_htod(&vec![sentinel; 5 * width as usize])?;
            encoded.splice(s, first, &mut TensorMut(dense(&output, s, [5, width])?))?;
            let got = s.clone_dtoh(&output)?;
            for row in 0..5 {
                let absolute = first + row;
                let begin = row * width as usize;
                let expected = if (2..8).contains(&absolute) {
                    &feature_host[(absolute - 2) * width as usize..][..width as usize]
                } else {
                    &vec![sentinel; width as usize]
                };
                ensure!(
                    got[begin..begin + width as usize] == *expected,
                    "splice width={width} corrupted image/text row={absolute}"
                );
            }
        }
        let mut shifted = feature_host.clone();
        shifted.rotate_left(width as usize);
        s.memcpy_htod(&shifted, &mut encoded.features)?;
        let output = s.clone_htod(&vec![sentinel; 10 * width as usize])?;
        encoded.splice(s, 0, &mut TensorMut(dense(&output, s, [10, width])?))?;
        let got = s.clone_dtoh(&output)?;
        let mismatches = got[2 * width as usize..8 * width as usize]
            .iter()
            .zip(&feature_host)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            mismatches > 0,
            "splice wrong-source-row control width={width} was not detected"
        );
        eprintln!(
            "VISION_SPLICE width={width} chunks=3 bitwise=true wrong_source_row_mismatches={mismatches} PASS"
        );
    }
    eprintln!("VISION_IO cast/bilinear_fp32/cast_before_add/chunk_splice/text_preservation PASS");
    Ok(())
}

struct MergedInput {
    ids: Vec<u32>,
    modalities: Vec<u8>,
    /// Per-image packs `[channels, side, patches*side]`, merged per (c, ky) stripe before use.
    pixel_packs: Vec<(usize, Vec<f32>)>,
    grids: Vec<ImageGrid>,
}

/// Interleaves NaViT packs along the patch axis: for every (channel, ky) row, each pack's columns
/// follow in order, matching the official processor's multi-image layout.
fn merge_pixel_packs(packs: &[(usize, Vec<f32>)], channels: usize, side: usize) -> Vec<f32> {
    let total: usize = packs.iter().map(|(patches, _)| *patches).sum();
    let mut merged = vec![0f32; channels * side * total * side];
    for c in 0..channels {
        for ky in 0..side {
            let row = c * side + ky;
            let mut column = 0usize;
            for (patches, pixels) in packs {
                let source = row * patches * side;
                let span = patches * side;
                merged[row * total * side + column..][..span]
                    .copy_from_slice(&pixels[source..source + span]);
                column += span;
            }
        }
    }
    merged
}

fn tensor_values<T, const N: usize>(
    source: &safetensors::SafeTensors<'_>,
    name: &str,
    dtype: safetensors::Dtype,
    convert: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let tensor = source.tensor(name)?;
    ensure!(tensor.dtype() == dtype, "{name} must be {dtype:?}");
    Ok(tensor
        .data()
        .as_chunks::<N>()
        .0
        .iter()
        .map(|v| convert(*v))
        .collect())
}

/// Metrics of one candidate/reference tap: max and mean absolute difference, p99, and cosine.
fn tap_metrics(candidate: &[f32], reference: &[f32]) -> Result<serde_json::Value> {
    let measured = crate::verify::metrics("minicpm.vision.tap", candidate, reference)?;
    let mut diffs: Vec<f64> = candidate
        .iter()
        .zip(reference)
        .map(|(&c, &r)| (f64::from(c) - f64::from(r)).abs())
        .collect();
    diffs.sort_by(f64::total_cmp);
    let p99 = diffs[(diffs.len() - 1) * 99 / 100];
    Ok(serde_json::json!({
        "elements": candidate.len(),
        "max_abs": measured.max_abs,
        "mean_abs": measured.mean_abs,
        "p99_abs": p99,
        "cosine": measured.cosine,
    }))
}

/// Gate of the MiniCPM tower against the T0 fixtures.
#[test]
#[ignore = "requires FF_MINICPM_VISION_WINDOW=granted, FF_MODEL, FF_MINICPM_REFERENCE_DIR, \
                FF_MINICPM_VISION_OUTPUT_DIR, FF_MINICPM_TOLERANCES and FF_MINICPM_VISION_REFERENCE"]
fn minicpm_vision_tower_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{collections::BTreeMap, path::PathBuf, rc::Rc};
    ensure!(
        std::env::var("FF_MINICPM_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let model_dir = PathBuf::from(std::env::var_os("FF_MODEL").context("model directory missing")?);
    let fixture_reference = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR")
            .context("reference fixture directory missing")?,
    );
    let output = PathBuf::from(
        std::env::var_os("FF_MINICPM_VISION_OUTPUT_DIR")
            .context("vision output directory missing")?,
    );
    #[cfg(feature = "cuda")]
    let tolerance_path =
        PathBuf::from(std::env::var_os("FF_MINICPM_TOLERANCES").context("tolerance file missing")?);
    let reference_dir = PathBuf::from(
        std::env::var_os("FF_MINICPM_VISION_REFERENCE").context("reference directory missing")?,
    );
    #[cfg(feature = "cuda")]
    let tolerances: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&tolerance_path)?)?;
    #[cfg(feature = "rocm")]
    let tolerances = serde_json::from_str::<serde_json::Value>(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/minicpm_reference.json"
    )))?["vision_tower"]
        .clone();
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&model_dir)?;
    ensure!(
        model.architecture == Architecture::MiniCpmV47,
        "MiniCPM model directory required"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut blas = test_blas(
        &device,
        &output,
        Rc::new(Closure::new(false, "minicpm vision gate".into())),
    )?;
    let mut catalog = WeightCatalog::load_with_policy(
        &model_dir,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    ensure!(
        catalog.bytes == 1_105_972_064,
        "vision-only weight ledger mismatch"
    );
    let runtime = LayerNormTower::from_catalog(&model, &mut catalog, &device, common)?;
    ensure!(
        catalog.tensors.is_empty(),
        "vision binding left unloaded owners"
    );
    let mut standalone: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut verdict: BTreeMap<String, (f64, f64, bool)> = BTreeMap::new();
    let mut merged_input: Option<MergedInput> = None;
    let mut merged_expected: Vec<(&str, usize)> = Vec::new();
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    for (case, pixels_key, sizes_key, video) in [
        ("image_hockey_16x", "pixel_values", "target_sizes", false),
        ("image_boat_16x", "pixel_values", "target_sizes", false),
        (
            "video_football_16x",
            "pixel_values_videos",
            "target_sizes_videos",
            true,
        ),
        (
            "video_control_same_grid_16x",
            "pixel_values_videos",
            "target_sizes_videos",
            true,
        ),
        (
            "video_control_clip2_16x",
            "pixel_values_videos",
            "target_sizes_videos",
            true,
        ),
    ] {
        let path = fixture_reference.join(format!("{case}.safetensors"));
        let file =
            std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let source = safetensors::SafeTensors::deserialize(&map)?;
        let sizes = tensor_values(
            &source,
            sizes_key,
            safetensors::Dtype::I32,
            i32::from_le_bytes,
        )?;
        ensure!(sizes.len().is_multiple_of(2), "target_sizes extent");
        let grids: Vec<ImageGrid> = sizes
            .chunks(2)
            .map(|pair| -> Result<ImageGrid> {
                Ok(ImageGrid {
                    t: 1,
                    h: u32::try_from(pair[0])?,
                    w: u32::try_from(pair[1])?,
                })
            })
            .collect::<Result<_>>()?;
        let ids: Vec<u32> = tensor_values(
            &source,
            "input_ids",
            safetensors::Dtype::I64,
            i64::from_le_bytes,
        )?
        .into_iter()
        .map(|id| Ok(u32::try_from(id)?))
        .collect::<Result<_>>()?;
        let modalities: Vec<u8> = tensor_values(
            &source,
            "mm_token_type_ids",
            safetensors::Dtype::I64,
            i64::from_le_bytes,
        )?
        .into_iter()
        .map(|m| Ok(u8::try_from(m)?))
        .collect::<Result<_>>()?;
        let pixel_tensor = source.tensor(pixels_key)?;
        ensure!(
            pixel_tensor.dtype() == safetensors::Dtype::F32,
            "fixture pixel dtype"
        );
        let pixels: Vec<f32> = pixel_tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let input = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: &pixels,
            grids: &grids,
        };
        let request = runtime.prepare(
            &device,
            &mut blas,
            &input,
            input.validate(&model, ids.len())?,
            device.ctx.mem_get_info()?.1 / 16,
            true,
        )?;
        let feature_rows = request.prefix.positions.feature_rows();
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        let images = runtime.encode(s, &blas, request, Some(&mut trace))?;
        ensure!(
            images.features.len() == feature_rows * model.vision.as_ref().unwrap().output as usize,
            "merger output extent"
        );
        trace.save(&output.join(format!("{case}-tower.safetensors")))?;
        let ref_path = reference_dir.join(format!("ref-{case}.safetensors"));
        let ref_file = std::fs::File::open(&ref_path)
            .with_context(|| format!("open {}", ref_path.display()))?;
        let ref_map = unsafe { memmap2::MmapOptions::new().map(&ref_file)? };
        let reference = safetensors::SafeTensors::deserialize(&ref_map)?;
        let insert_tap = format!(
            "vision_layer_{:02}_out",
            model
                .vision
                .as_ref()
                .and_then(|v| v.minicpm.as_ref())
                .context("MiniCPM vision configuration missing")?
                .insert_layer
        );
        let mut taps = vec![
            "vision_patch_embeddings",
            insert_tap.as_str(),
            "vit_merger_out",
            "vision_tower_out",
            "merger_out",
        ];
        if video {
            taps.push("vit_merger_in");
        }
        for tap in taps {
            let trace_tap = if tap == "vision_patch_embeddings" {
                "after_pos_add"
            } else if tap == "vit_merger_in" {
                insert_tap.as_str()
            } else {
                tap
            };
            let candidate = trace.values(trace_tap)?;
            let reference_values = tensor_values(&reference, tap, safetensors::Dtype::BF16, |v| {
                bf16::from_bits(u16::from_le_bytes(v)).to_f32()
            })?;
            let metrics = tap_metrics(&candidate, &reference_values)?;
            let k = tolerances[case][tap]["k"]
                .as_f64()
                .with_context(|| format!("missing k {case}/{tap}"))?;
            let rms = tolerances[case][tap]["rms"]
                .as_f64()
                .with_context(|| format!("missing rms {case}/{tap}"))?;
            ensure!(
                k.is_finite() && k >= 0.0 && rms.is_finite() && rms >= 0.0,
                "invalid tolerance {case}/{tap}: k={k} rms={rms}"
            );
            let ratio = crate::verify::half_ulp_ratio(
                &format!("minicpm_vision.{case}.{tap}"),
                &candidate,
                &reference_values,
                rms as f32,
            )?;
            let fixture_values = tensor_values(&source, tap, safetensors::Dtype::BF16, |v| {
                bf16::from_bits(u16::from_le_bytes(v)).to_f32()
            })?;
            let fixture_metrics = tap_metrics(&candidate, &fixture_values)?;
            let pass = ratio <= k;
            eprintln!(
                "{}",
                serde_json::json!({"minicpm_vision_gate": {"case": case, "tap": tap,
                        "max_abs": metrics["max_abs"], "max_ulp_ratio": ratio, "k": k, "rms": rms,
                        "cosine": metrics["cosine"],
                        "max_abs_over_rms": metrics["max_abs"].as_f64().context("max_abs")? / rms,
                        "pass": pass, "fixture_secondary": fixture_metrics}})
            );
            verdict.insert(
                format!("{case}/{tap}"),
                (metrics["max_abs"].as_f64().context("max_abs")?, ratio, pass),
            );
            standalone.insert(format!("{case}/{tap}"), candidate);
        }
        let patches: usize = grids.iter().map(|g| (g.h * g.w) as usize).sum();
        ensure!(
            pixels.len()
                == vision.channels as usize
                    * vision.patch as usize
                    * patches
                    * vision.patch as usize,
            "fixture pixel extent"
        );
        if !video {
            match merged_input.as_mut() {
                Some(merged) => {
                    merged.ids.extend_from_slice(&ids);
                    merged.modalities.extend_from_slice(&modalities);
                    merged.pixel_packs.push((patches, pixels));
                    merged.grids.extend_from_slice(&grids);
                }
                None => {
                    merged_input = Some(MergedInput {
                        ids,
                        modalities,
                        pixel_packs: vec![(patches, pixels)],
                        grids,
                    });
                }
            }
            merged_expected.push((case, feature_rows));
        }
    }
    // Two-image reach control: each packed merger block is scored against its standalone run at
    // `merger_out_packed`; one-row-shifted and swapped-order reads must exceed that bound and the
    // two blocks must not be byte-identical.
    if let Some(merged) = merged_input {
        ensure!(
            merged_expected.len() == 2,
            "two-image reach control needs exactly two image cases, got {}",
            merged_expected.len()
        );
        let vision_config = model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let merged_pixels = merge_pixel_packs(
            &merged.pixel_packs,
            vision_config.channels as usize,
            vision_config.patch as usize,
        );
        let input = MultimodalInput {
            audio: &[],
            input_ids: &merged.ids,
            modality_ids: &merged.modalities,
            pixel_values: &merged_pixels,
            grids: &merged.grids,
        };
        let request = runtime.prepare(
            &device,
            &mut blas,
            &input,
            input.validate(&model, merged.ids.len())?,
            device.ctx.mem_get_info()?.1 / 16,
            true,
        )?;
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        let _images = runtime.encode(s, &blas, request, Some(&mut trace))?;
        trace.save(&output.join("merged-tower.safetensors"))?;
        let merged = trace.values("merger_out")?;
        let output_width = model.vision.as_ref().unwrap().output as usize;
        let first = merged_expected[0].1 * output_width;
        let second = merged_expected[1].1 * output_width;
        ensure!(
            merged.len() == first + second,
            "merged merger output extent"
        );
        let mut packed_bounds = Vec::new();
        for (index, (case, rows)) in merged_expected.iter().enumerate() {
            let start = if index == 0 { 0 } else { first };
            let extent = rows * output_width;
            let block = &merged[start..start + extent];
            let reference = standalone
                .get(&format!("{case}/merger_out"))
                .with_context(|| format!("standalone merger missing for {case}"))?;
            let metrics = tap_metrics(block, reference)?;
            let bound = &tolerances[case]["merger_out_packed"];
            let k = bound["k"]
                .as_f64()
                .with_context(|| format!("missing k {case}/merger_out_packed"))?;
            let rms = bound["rms"]
                .as_f64()
                .with_context(|| format!("missing rms {case}/merger_out_packed"))?;
            ensure!(
                k.is_finite() && k >= 0.0 && rms.is_finite() && rms >= 0.0,
                "invalid tolerance {case}/merger_out_packed: k={k} rms={rms}"
            );
            let ratio = crate::verify::half_ulp_ratio(
                &format!("minicpm_vision.{case}.merger_out_packed"),
                block,
                reference,
                rms as f32,
            )?;
            let shifted = if index == 0 {
                start + output_width
            } else {
                start - output_width
            };
            let shifted_ratio = crate::verify::half_ulp_ratio(
                &format!("minicpm_vision.{case}.merger_out_packed_shifted"),
                &merged[shifted..shifted + extent],
                reference,
                rms as f32,
            )?;
            let pass = ratio <= k;
            eprintln!(
                "{}",
                serde_json::json!({"minicpm_vision_control": {"case": case,
                        "tap": "merger_out_packed", "max_ulp_ratio": ratio, "k": k, "rms": rms,
                        "shifted_ratio": shifted_ratio, "shifted_margin": shifted_ratio / k,
                        "pass": pass, "metrics": metrics}})
            );
            ensure!(
                shifted_ratio > k,
                "{case} one-row-shifted block is within the packed bound: {shifted_ratio} <= {k}"
            );
            verdict.insert(
                format!("{case}/merger_out_packed"),
                (metrics["max_abs"].as_f64().context("max_abs")?, ratio, pass),
            );
            packed_bounds.push((k, rms));
        }
        let (case, rows) = merged_expected[0];
        let extent = rows * output_width;
        ensure!(
            extent <= second,
            "swapped-order control needs the second block to cover the first"
        );
        let (k, rms) = packed_bounds[0];
        let swapped_ratio = crate::verify::half_ulp_ratio(
            &format!("minicpm_vision.{case}.merger_out_packed_swapped"),
            &merged[first..first + extent],
            standalone
                .get(&format!("{case}/merger_out"))
                .with_context(|| format!("standalone merger missing for {case}"))?,
            rms as f32,
        )?;
        eprintln!(
            "{}",
            serde_json::json!({"minicpm_vision_control": {"case": case,
                    "tap": "merger_out_packed_swapped", "swapped_ratio": swapped_ratio, "k": k,
                    "swapped_margin": swapped_ratio / k}})
        );
        ensure!(
            swapped_ratio > k,
            "{case} swapped-order block is within the packed bound: {swapped_ratio} <= {k}"
        );
        ensure!(
            merged[..first] != merged[first..],
            "the two images produced identical merger blocks"
        );
    }
    let tap_reports: Vec<_> = verdict
            .iter()
            .map(|(key, (max_abs, ratio, pass))| {
                serde_json::json!({"tap": key, "max_abs": max_abs, "max_ulp_ratio": ratio, "pass": pass})
            })
            .collect();
    let defects: Vec<&String> = verdict
        .iter()
        .filter(|(_, (_, _, pass))| !pass)
        .map(|(key, _)| key)
        .collect();
    eprintln!(
        "{}",
        serde_json::json!({"minicpm_vision_verdict": {"taps": tap_reports, "defects": defects}})
    );
    ensure!(
        defects.is_empty(),
        "vision gate exceeds the frozen bound at {defects:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires FF_Q38_VISION_WINDOW=granted, FF_Q38_MODEL, FF_Q38_MERGER_INPUT_DIR and FF_Q38_VISION_OUTPUT_DIR"]
fn vision_merger_stages_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let path = |name| -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(name).with_context(|| format!("{name} is required"))?,
        ))
    };
    let model_dir = path("FF_Q38_MODEL")?;
    let input_dir = path("FF_Q38_MERGER_INPUT_DIR")?;
    let output = path("FF_Q38_VISION_OUTPUT_DIR")?;
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&model_dir)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut blas = test_blas(
        &device,
        &output,
        Rc::new(Closure::new(false, "merger stages".into())),
    )?;
    let mut catalog = WeightCatalog::load_with_policy(
        &model_dir,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    let geometry = VisionGeometry::from_model(&model)?;
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let weights = VisionWeights::take(&mut catalog, geometry, vision, model.architecture)?;
    let m = &weights.merger;
    for case in ["img-report", "img-nonsquare", "img-marker", "img-tiny"] {
        let source =
            crate::trace::Trace::read(&input_dir.join(format!("{case}-tower.safetensors")))?;
        let host: Vec<_> = source
            .values("block26_out")?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let rows = u32::try_from(host.len() / HIDDEN as usize)?;
        let tokens = rows / 4;
        let x = s.clone_htod(&host)?;
        let out = s.alloc_zeros::<bf16>((tokens * OUTPUT) as usize)?;
        let spec = VisionSpec::q38();
        let req = VisionMergerOps::workspace(&spec, rows)?;
        let scratch = s.alloc_zeros::<u8>(req.bytes as usize)?;
        let plan = VisionMergerOps::prepare(
            &spec,
            VisionMergerBindings {
                x: dense(&x, s, [rows, HIDDEN])?,
                norm_w: dense(&m.norm.weight, s, [HIDDEN])?,
                norm_b: dense(&m.norm.bias, s, [HIDDEN])?,
                fc1_w: dense(&m.fc1.weight, s, m.fc1.shape)?,
                fc1_b: dense(&m.fc1.bias, s, [4608])?,
                fc2_w: dense(&m.fc2.weight, s, m.fc2.shape)?,
                fc2_b: dense(&m.fc2.bias, s, [OUTPUT])?,
                out: TensorMut(dense(&out, s, [tokens, OUTPUT])?),
            },
            common.clone(),
            &mut blas,
        )?;
        let (ptr, _hold) = scratch.device_ptr(s);
        VisionMergerOps::run(
            &plan,
            s,
            &blas,
            Scratch {
                ptr,
                bytes: req.bytes,
            },
        )?;
        let actual = s.clone_dtoh(&out)?;
        let expected = source.values("merger_out")?;
        ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_f32().to_bits() == b.to_bits()),
            "isolated merger differs from tower: {case}"
        );
        let raw = s.clone_dtoh(&scratch)?;
        // The merger workspace contains two equally sized row buffers.
        let bytes = host.len() * size_of::<bf16>();
        ensure!(raw.len() == 2 * bytes, "merger workspace layout changed");
        let decode = |data: &[u8]| -> Vec<bf16> {
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
                .collect()
        };
        let ln = decode(&raw[..bytes]);
        let gelu = decode(&raw[bytes..]);
        // GELU overwrites fc1 in place; the replayed fc1 must equal the production scratch bits.
        let ln_device = s.clone_htod(&ln)?;
        let fc1_device = s.alloc_zeros::<bf16>(host.len())?;
        m.fc1.run(
            s,
            &blas,
            dense(&ln_device, s, [tokens, 4608])?,
            &mut TensorMut(dense(&fc1_device, s, [tokens, 4608])?),
        )?;
        let fc1 = s.clone_dtoh(&fc1_device)?;
        let activation = dense(&fc1_device, s, [tokens, 1, 4608])?;
        common
            .gate
            .gelu(s, activation, &mut TensorMut(activation), GeluMode::Exact)?;
        ensure!(
            s.clone_dtoh(&fc1_device)?
                .iter()
                .zip(&gelu)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "fc1 replay differs from production GELU: {case}"
        );
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        for (name, width, values) in [
            ("merger_input", HIDDEN, host),
            ("merger_ln", HIDDEN, ln),
            ("merger_fc1", 4608, fc1),
            ("merger_gelu", 4608, gelu),
            ("merger_out", OUTPUT, actual),
        ] {
            trace.add(
                name.into(),
                vec![values.len() / width as usize, width as usize],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
        }
        trace.save(&output.join(format!("{case}-merger.safetensors")))?;
    }
    Ok(())
}

fn patch_position_bits(
    device: &Device,
    blas: &mut Blas,
    patch: &BiasedWeight,
    host: &[bf16],
    expected_patch: &[bf16],
    cell: (u32, bool, bool),
) -> Result<usize> {
    let (rows, bilinear, zero_position) = cell;
    let s = &device.stream;
    let width = patch.shape[0];
    let table_rows = if bilinear { 2304 } else { 4900 };
    let position_host: Vec<_> = (0..table_rows * width)
        .map(|i| {
            if zero_position {
                bf16::ZERO
            } else {
                bf16::from_f32((i % 17) as f32 / 32.0 - 0.25)
            }
        })
        .collect();
    let position = s.clone_htod(&position_host)?;
    let (indices, coefficients) = if bilinear {
        let (h, w) = match rows {
            1 => (2, 2),
            37 => (2, 20),
            1120 => (28, 40),
            7104 => (96, 74),
            _ => bail!("patch position fixture row extent unsupported"),
        };
        let model = ModelSpec::qwen(
            &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
            &serde_json::Value::Null,
        )?;
        let tables = VisionPositions::new(
            model.vision.as_ref().context("vision fixture missing")?,
            model.architecture,
            &[ImageGrid { t: 1, h, w }],
            (h * w) as usize,
        )?;
        let indices = tables
            .bilinear_indices
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect::<Vec<_>>();
        let coefficients = tables
            .bilinear_weights
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect::<Vec<_>>();
        (indices, coefficients)
    } else {
        (
            (0..rows)
                .map(|row| ((row * 13) % table_rows) as i32)
                .collect(),
            Vec::new(),
        )
    };
    let expected: Vec<_> = expected_patch
        .iter()
        .enumerate()
        .map(|(i, patch)| {
            let (row, column) = (i / width as usize, i % width as usize);
            let pos = if bilinear {
                let mut sum = 0.0f32;
                for corner in 0..4 {
                    let offset = corner * rows as usize + row;
                    sum += position_host[indices[offset] as usize * width as usize + column]
                        .to_f32()
                        * coefficients[offset];
                }
                bf16::from_f32(sum)
            } else {
                position_host[indices[row] as usize * width as usize + column]
            };
            bf16::from_f32(patch.to_f32() + pos.to_f32())
        })
        .collect();
    let x = s.clone_htod(host)?;
    let y = s.alloc_zeros::<bf16>((rows * width) as usize)?;
    let hidden = s.alloc_zeros::<bf16>((rows * width) as usize)?;
    let indices = s.clone_htod(&indices)?;
    let tables = if bilinear {
        #[cfg(feature = "cuda")]
        blas.prepare_fixed(rows, width, patch.shape[1])?;
        #[cfg(feature = "rocm")]
        patch.prepare(s, blas, rows)?;
        Some(BilinearTables {
            coefficients: s.clone_htod(&coefficients)?,
            values: Some(s.alloc_zeros((rows * width) as usize)?),
        })
    } else {
        patch.prepare(s, blas, rows)?;
        None
    };
    let io = VisionIo::new(device, OUTPUT)?;
    device.finish_upload()?;
    let execute = |trace_patches| {
        io.project_position(
            s,
            blas,
            PatchPositionBindings {
                patch,
                position: &position,
                indices: &indices,
                bilinear: tables.as_ref(),
                packed: &x,
                patch_output: &y,
                hidden: &hidden,
                trace_patches,
            },
        )
    };
    let mut defects = 0;
    for graph in [false, true] {
        for trace in [false, true] {
            let captured = if graph {
                Some(crate::backend::cuda::moe::testing::capture(s, || {
                    execute(trace)
                })?)
            } else {
                None
            };
            for _ in 0..2 {
                if let Some(graph) = &captured {
                    graph.launch()?;
                } else {
                    execute(trace)?;
                }
                let actual = s.clone_dtoh(&hidden)?;
                ensure!(
                    actual.iter().all(|v| v.is_finite()),
                    "nonfinite positioned patch"
                );
                let wrong = actual
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let pre_position = if trace || !bilinear {
                    s.clone_dtoh(&y)?
                        .iter()
                        .zip(expected_patch)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                } else {
                    0
                };
                defects += wrong + pre_position;
                println!(
                    "{} VISION_PATCH_POSITION rows={rows} bilinear={bilinear} zero_position={zero_position} graph={graph} trace={trace} bit_mismatches={wrong} pre_position_mismatches={pre_position}",
                    if wrong + pre_position == 0 {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
            }
        }
    }
    Ok(defects)
}

#[test]
#[ignore = "requires FF_Q38_VISION_WINDOW=granted and FF_Q38_VISION_OUTPUT_DIR"]
fn vision_merger_bias_rounding_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use crate::backend::gpu::DevicePtr;
    use std::{path::PathBuf, rc::Rc, time::Instant};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let output = PathBuf::from(
        std::env::var_os("FF_Q38_VISION_OUTPUT_DIR").context("vision output directory missing")?,
    );
    std::fs::create_dir_all(&output)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let closure = Rc::new(Closure::new(false, "merger bias rounding".into()));
    let mut blas = test_blas(&device, &output, closure.clone())?;
    for rows in [1u32, 37, 1120, 7104] {
        blas.prepare_fixed(rows, HIDDEN, PATCH)?;
    }
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;
    let mut patch_defects = 0;
    let mut position_defects = 0;
    {
        use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
        use std::collections::BTreeMap;

        for (prefix, stored_shape) in [
            (
                "model.vision_tower.embeddings.patch_embedding",
                vec![1152usize, 3, 14, 14],
            ),
            (
                "model.visual.patch_embed.proj",
                vec![1152usize, 3, 2, 16, 16],
            ),
        ] {
            let width = stored_shape[0] as u32;
            let input = stored_shape[1..].iter().product::<usize>() as u32;
            let half_ulp = bf16::from_f32(bf16::EPSILON.to_f32() / 2.0);
            let mut weight = vec![bf16::ZERO; (width * input) as usize];
            let mut bias = Vec::with_capacity(width as usize);
            for (column, values) in weight.chunks_exact_mut(input as usize).enumerate() {
                let sign = if column < width as usize / 2 {
                    1.0
                } else {
                    -1.0
                };
                values[0] = bf16::from_f32(sign);
                values[1] = bf16::from_f32(sign * half_ulp.to_f32());
                bias.push(values[1]);
            }
            let mut tensors = BTreeMap::new();
            let mut entries = BTreeMap::new();
            let mut bytes = 0;
            for (suffix, shape, values) in [
                ("weight", stored_shape.to_vec(), weight),
                ("bias", vec![width as usize], bias),
            ] {
                let name = format!("{prefix}.{suffix}");
                let size = values.len() * size_of::<bf16>();
                tensors.insert(name.clone(), StoredTensor::Bf16(s.clone_htod(&values)?));
                entries.insert(
                    name,
                    TensorEntry {
                        dtype: safetensors::Dtype::BF16,
                        shape,
                        shard: "patch-fixture.safetensors".into(),
                        bytes: size,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, size as u64],
                        scope: TensorScope::Vision,
                        layer: None,
                        role: suffix.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
                bytes += size;
            }
            let mut catalog = WeightCatalog {
                #[cfg(feature = "cuda")]
                dense: None,
                linear_format: crate::model_spec::LinearFormat::Bf16,
                tensors,
                manifest: TensorManifest {
                    entries,
                    resident_bytes: bytes,
                },
                bytes,
                #[cfg(feature = "cuda")]
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
                classic: None,
            };
            let patch = BiasedWeight::patch(&mut catalog, prefix, [width, input], &stored_shape)?;
            let bias_pointer = patch.bias.device_ptr(s).0;
            for rows in [1u32, 37, 1120, 7104] {
                let mut host = vec![bf16::ZERO; (rows * input) as usize];
                for row in host.chunks_exact_mut(input as usize) {
                    row[..2].fill(bf16::ONE);
                }
                let x = s.clone_htod(&host)?;
                let y = s.alloc_zeros::<bf16>((rows * width) as usize)?;
                if rows == 1 {
                    let zero = s.alloc_zeros::<bf16>(width as usize)?;
                    blas.prepare_biased(
                        rows,
                        width,
                        input,
                        dense(&zero, s, [width])?,
                        LinearBiasMode::AfterOutputRound,
                    )?;
                    blas.linear_biased(
                        dense(&patch.weight, s, [width, input])?,
                        dense(&zero, s, [width])?,
                        dense(&x, s, [rows, input])?,
                        &mut TensorMut(dense(&y, s, [rows, width])?),
                        LinearBiasMode::AfterOutputRound,
                    )?;
                    let actual = s.clone_dtoh(&y)?;
                    let wrong = actual
                        .iter()
                        .enumerate()
                        .filter(|(i, value)| {
                            value.to_bits()
                                != bf16::from_f32(if *i < width as usize / 2 { 1.0 } else { -1.0 })
                                    .to_bits()
                        })
                        .count();
                    patch_defects += usize::from(wrong != 0);
                    println!(
                        "{} VISION_PATCH_ZERO_BIAS input={input} bit_mismatches={wrong} positive_bits={} negative_bits={}",
                        if wrong == 0 { "PASS" } else { "DEFECT" },
                        actual[0].to_bits(),
                        actual[width as usize / 2].to_bits()
                    );
                }
                if rows == 1 {
                    ensure!(
                        patch
                            .run(
                                s,
                                &blas,
                                dense(&x, s, [rows, input])?,
                                &mut TensorMut(dense(&y, s, [rows, width])?),
                            )
                            .is_err(),
                        "unprepared patch projection executed after Ready"
                    );
                }
                for mode in [
                    LinearBiasMode::AfterOutputRound,
                    LinearBiasMode::BeforeOutputRound,
                    LinearBiasMode::AfterOutputRound,
                ] {
                    match mode {
                        LinearBiasMode::AfterOutputRound => patch.prepare(s, &mut blas, rows)?,
                        LinearBiasMode::BeforeOutputRound => blas.prepare_biased(
                            rows,
                            width,
                            input,
                            dense(&patch.bias, s, [width])?,
                            mode,
                        )?,
                    }
                    match mode {
                        LinearBiasMode::AfterOutputRound => patch.run(
                            s,
                            &blas,
                            dense(&x, s, [rows, input])?,
                            &mut TensorMut(dense(&y, s, [rows, width])?),
                        )?,
                        LinearBiasMode::BeforeOutputRound => blas.linear_biased(
                            dense(&patch.weight, s, [width, input])?,
                            dense(&patch.bias, s, [width])?,
                            dense(&x, s, [rows, input])?,
                            &mut TensorMut(dense(&y, s, [rows, width])?),
                            mode,
                        )?,
                    }
                    let magnitude = match mode {
                        LinearBiasMode::AfterOutputRound => 1.0,
                        LinearBiasMode::BeforeOutputRound => 1.0 + 2.0 * half_ulp.to_f32(),
                    };
                    let actual = s.clone_dtoh(&y)?;
                    let wrong = actual
                        .iter()
                        .enumerate()
                        .filter(|(index, value)| {
                            let sign = if index % (width as usize) < width as usize / 2 {
                                1.0
                            } else {
                                -1.0
                            };
                            value.to_bits() != bf16::from_f32(sign * magnitude).to_bits()
                        })
                        .count();
                    ensure!(
                        patch.bias.device_ptr(s).0 == bias_pointer,
                        "patch preparation moved the bias pointer"
                    );
                    patch_defects += usize::from(wrong != 0);
                    println!(
                        "{} vision_patch_bias_rounding projection={prefix} stored_shape={stored_shape:?} rows={rows} width={width} input={input} mode={mode:?} bit_mismatches={wrong} positive_bits={} negative_bits={}",
                        if wrong == 0 { "PASS" } else { "DEFECT" },
                        actual[0].to_bits(),
                        actual[width as usize / 2].to_bits()
                    );
                }
                let expected: Vec<_> = (0..rows as usize * width as usize)
                    .map(|i| {
                        bf16::from_f32(if i % (width as usize) < width as usize / 2 {
                            1.0
                        } else {
                            -1.0
                        })
                    })
                    .collect();
                position_defects += patch_position_bits(
                    &device,
                    &mut blas,
                    &patch,
                    &host,
                    &expected,
                    (rows, input == PATCH, true),
                )?;
            }
        }
    }
    println!(
        "VISION_PATCH_BIAS_SUMMARY layouts=2 row_shapes=4 request_modes=3 defects={patch_defects}"
    );
    {
        let (input, width) = (1536u32, 1152u32);
        let activation = |phase: usize, k: usize| ((k * 5 + phase * 7) % 23) as i32 - 11;
        let coefficient = |phase: usize, k: usize| ((k * 11 + phase * 3) % 31) as i32 - 15;
        ensure!(
            input * 11 * 15 < 1 << 24,
            "full-K dot exceeds FP32 exact integers"
        );
        let mut expected = vec![0u16; 23 * 31];
        let mut truncated_differences = 0;
        for rp in 0..23 {
            for cp in 0..31 {
                let dot: i32 = (0..input as usize)
                    .map(|k| activation(rp, k) * coefficient(cp, k))
                    .sum();
                let short: i32 = (0..2).map(|k| activation(rp, k) * coefficient(cp, k)).sum();
                let bias = (cp as f32 - 15.0) / 8.0;
                let rounded =
                    |value| bf16::from_f32(bf16::from_f32(value as f32).to_f32() + bias).to_bits();
                expected[rp * 31 + cp] = rounded(dot);
                truncated_differences += usize::from(rounded(dot) != rounded(short));
            }
        }
        ensure!(
            truncated_differences > 0,
            "truncated-K patch control escaped"
        );
        println!(
            "PASS VISION_PATCH_FULL_K_CONTROL truncated_k=2 differing_phases={truncated_differences}"
        );
        let weights: Vec<_> = (0..width as usize * input as usize)
            .map(|i| {
                bf16::from_f32(coefficient((i / input as usize) % 31, i % input as usize) as f32)
            })
            .collect();
        let weight = s.clone_htod(&weights)?;
        let bias = s.clone_htod(
            &(0..width as usize)
                .map(|c| bf16::from_f32(((c % 31) as f32 - 15.0) / 8.0))
                .collect::<Vec<_>>(),
        )?;
        let patch = BiasedWeight {
            f32_bias: None,
            weight,
            bias,
            shape: [width, input],
            bias_mode: LinearBiasMode::AfterOutputRound,
        };
        for rows in [1u32, 37, 1120, 7104] {
            let host: Vec<_> = (0..rows as usize * input as usize)
                .map(|i| {
                    bf16::from_f32(activation((i / input as usize) % 23, i % input as usize) as f32)
                })
                .collect();
            let expected: Vec<_> = (0..rows as usize * width as usize)
                .map(|i| {
                    bf16::from_bits(
                        expected[(i / width as usize % 23) * 31 + i % width as usize % 31],
                    )
                })
                .collect();
            let wrong = patch_position_bits(
                &device,
                &mut blas,
                &patch,
                &host,
                &expected,
                (rows, true, false),
            )?;
            println!(
                "{} VISION_PATCH_FULL_K rows={rows} input={input} width={width} periods=23,31 bit_mismatches={wrong}",
                if wrong == 0 { "PASS" } else { "DEFECT" }
            );
            patch_defects += usize::from(wrong != 0);
        }
    }
    let input = 4608u32;
    let half_ulp = bf16::from_f32(1.0 / 256.0);
    // The dot product is a BF16 midpoint. Adding bias before conversion
    // gives 1 + 1/128; rounding the dot product first instead gives 1.
    let expected = bf16::from_bits(0x3f81);
    for width in [4608u32, 5120] {
        let mut weight = vec![bf16::ZERO; (width * input) as usize];
        for row in weight.chunks_exact_mut(input as usize) {
            row[0] = bf16::ONE;
            row[input as usize / 2] = half_ulp;
        }
        let weight = s.clone_htod(&weight)?;
        let bias = s.clone_htod(&vec![half_ulp; width as usize])?;
        for rows in [64u32, 1024] {
            let x = s.clone_htod(&vec![bf16::ONE; (rows * input) as usize])?;
            let y = s.clone_htod(&vec![bf16::NAN; (rows * width) as usize])?;
            let bias = dense(&bias, s, [width])?;
            blas.prepare_biased(rows, width, input, bias, LinearBiasMode::BeforeOutputRound)?;
            blas.linear_biased(
                dense(&weight, s, [width, input])?,
                bias,
                dense(&x, s, [rows, input])?,
                &mut TensorMut(dense(&y, s, [rows, width])?),
                LinearBiasMode::BeforeOutputRound,
            )?;
            let got = s.clone_dtoh(&y)?;
            let wrong = got
                .iter()
                .filter(|v| v.to_bits() != expected.to_bits())
                .count();
            ensure!(
                wrong == 0,
                "bias rounded after GEMM: M={rows} N={width}, {wrong} wrong elements"
            );
        }
    }
    closure.assert_ready()?;
    println!("VISION_PATCH_POSITION_SUMMARY bit_mismatches={position_defects}");
    ensure!(
        patch_defects == 0 && position_defects == 0,
        "VISION_PATCH_BIAS DEFECT cases={patch_defects} positioned={position_defects}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires exclusive sm89 vision window and the native Qwen checkpoint"]
fn vision_patch_operation_timing_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc, time::Instant};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let directory =
        PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("model directory missing")?);
    let output = PathBuf::from(
        std::env::var_os("FF_Q38_VISION_OUTPUT_DIR").context("vision output directory missing")?,
    );
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&directory)?;
    ensure!(
        model.architecture == Architecture::Qwen35Text,
        "patch timing requires the Qwen checkpoint"
    );
    let geometry = VisionGeometry::from_model(&model)?;
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let stored_shape = [
        vision.hidden as usize,
        vision.channels as usize,
        vision.temporal_patch as usize,
        vision.patch as usize,
        vision.patch as usize,
    ];
    ensure!(
        stored_shape == [1152, 3, 2, 16, 16] && geometry.patch == 1536,
        "patch timing checkpoint geometry mismatch"
    );
    let device = Device::new(0)?;
    ensure!(
        device.info.arch == crate::backend::setup::DeviceArchitecture::Cuda(89),
        "operator timing requires sm89"
    );
    let stream = &device.stream;
    let closure = Rc::new(Closure::new(false, "patch operation timing".into()));
    let blas = test_blas(&device, &output, closure.clone())?;
    let mut catalog = WeightCatalog::load_with_policy(
        &directory,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    let patch = BiasedWeight::patch(
        &mut catalog,
        "model.visual.patch_embed.proj",
        [vision.hidden, geometry.patch],
        &stored_shape,
    )?;
    let position = catalog.take_bf16(
        "model.visual.pos_embed.weight",
        &[2304, vision.hidden as usize],
    )?;
    let io = VisionIo::new(&device, geometry.output())?;
    drop(catalog);
    for rows in [1u32, 37, 1120, 7104] {
        blas.prepare_fixed(rows, vision.hidden, geometry.patch)?;
    }
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;
    device.finish_upload()?;
    for (rows, h, w) in [(1u32, 2, 2), (37, 2, 20), (1120, 28, 40), (7104, 96, 74)] {
        let input: Vec<_> = (0..rows as usize * geometry.patch as usize)
            .map(|index| bf16::from_f32(((index * 17 % 251) as f32 - 125.0) / 128.0))
            .collect();
        let input = stream.clone_htod(&input)?;
        let output = stream.alloc_zeros::<bf16>(rows as usize * vision.hidden as usize)?;
        let tables = VisionPositions::new(
            vision,
            model.architecture,
            &[ImageGrid { t: 1, h, w }],
            (h * w) as usize,
        )?;
        let indices: Vec<_> = tables
            .bilinear_indices
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect();
        let coefficients: Vec<_> = tables
            .bilinear_weights
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect();
        let indices = stream.clone_htod(&indices)?;
        let bilinear = BilinearTables {
            coefficients: stream.clone_htod(&coefficients)?,
            values: None,
        };
        let hidden = stream.alloc_zeros::<bf16>(rows as usize * vision.hidden as usize)?;
        let execute = || {
            io.project_position(
                stream,
                &blas,
                PatchPositionBindings {
                    patch: &patch,
                    position: &position,
                    indices: &indices,
                    bilinear: Some(&bilinear),
                    packed: &input,
                    patch_output: &output,
                    hidden: &hidden,
                    trace_patches: false,
                },
            )
        };
        execute()?;
        let reference = stream.clone_dtoh(&hidden)?;
        ensure!(
            reference.iter().all(|value| value.is_finite()),
            "nonfinite native patch output"
        );
        for graph in [false, true] {
            let captured = if graph {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                let result = execute();
                let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                result?;
                Some(captured?.context("empty patch operation graph")?)
            } else {
                None
            };
            let mean_ms = crate::backend::cuda::time_prepared_operation(
                stream,
                || Ok(()),
                || {
                    if let Some(graph) = &captured {
                        graph.launch()?;
                        Ok(())
                    } else {
                        execute()
                    }
                },
            )?;
            ensure!(
                stream
                    .clone_dtoh(&hidden)?
                    .iter()
                    .zip(&reference)
                    .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
                "patch operation replay changed rows={rows} graph={graph}"
            );
            println!(
                "T20_OP_SAMPLE {}",
                serde_json::json!({"operation":"patch","mode":"projection_bias_position",
                        "rows":rows,"valid":rows,"graph":graph,"warm":16,"calls":32,
                        "mean_ms":mean_ms,"native_weights":true,"bias_mode":format!("{:?}",patch.bias_mode)})
            );
        }
    }
    closure.assert_ready()?;
    Ok(())
}

#[test]
#[ignore = "requires local vision GPU window and model/fixture/output paths; full tower diagnostics"]
fn vision_tower_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use safetensors::{Dtype, SafeTensors};
    use std::{path::PathBuf, rc::Rc, time::Instant};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let model_dir =
        PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("model directory missing")?);
    let fixtures =
        PathBuf::from(std::env::var_os("FF_Q38_FIXTURE_DIR").context("fixture directory missing")?);
    let output = PathBuf::from(
        std::env::var_os("FF_Q38_VISION_OUTPUT_DIR").context("vision output directory missing")?,
    );
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&model_dir)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let closure = Rc::new(Closure::new(false, "vision prefix diagnostic".into()));
    let mut blas = test_blas(&device, &output, closure.clone())?;
    let mut catalog = WeightCatalog::load_with_policy(
        &model_dir,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    ensure!(
        catalog.bytes == 921_460_192,
        "vision-only weight ledger mismatch"
    );
    let runtime = LayerNormTower::from_catalog(&model, &mut catalog, &device, common)?;
    ensure!(
        catalog.tensors.is_empty(),
        "vision binding left unloaded owners"
    );
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;
    for case in ["img-report", "img-nonsquare", "img-marker", "img-tiny"] {
        let file = std::fs::File::open(fixtures.join(format!("{case}.safetensors")))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let source = SafeTensors::deserialize(&map)?;
        let integers = |key: &str| -> Result<Vec<i64>> {
            let t = source.tensor(key)?;
            ensure!(t.dtype() == Dtype::I64, "fixture integer dtype mismatch");
            Ok(t.data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect())
        };
        let ids = integers("input_ids")?
            .into_iter()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let modalities = integers("mm_token_type_ids")?
            .into_iter()
            .map(u8::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let grid = integers("image_grid_thw")?;
        ensure!(grid.len() == 3, "single image fixture expected");
        let grids = [crate::vision_input::ImageGrid {
            t: grid[0].try_into()?,
            h: grid[1].try_into()?,
            w: grid[2].try_into()?,
        }];
        let pixels = source.tensor("pixel_values_fp32")?;
        ensure!(pixels.dtype() == Dtype::F32, "fixture pixel dtype mismatch");
        let pixels: Vec<_> = pixels
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let input = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: &pixels,
            grids: &grids,
        };
        let request = runtime.prepare(
            &device,
            &mut blas,
            &input,
            input.validate(&model, ids.len())?,
            device.ctx.mem_get_info()?.1 / 16,
            true,
        )?;
        let rows = request.prefix.positions.patch_rows();
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        let images = runtime.encode(s, &blas, request, Some(&mut trace))?;
        ensure!(
            images.features.len() == rows / 4 * OUTPUT as usize,
            "merger output missing"
        );
        trace.save(&output.join(format!("{case}-tower.safetensors")))?;
        eprintln!(
            "VISION_TOWER_DIAGNOSTIC {case} rows={rows} written; numerical verdict requires per-stage reference checks"
        );
    }
    closure.assert_ready()?;
    eprintln!("VISION_REQUEST_BINDINGS PASS cases=4 after_ready=true");
    Ok(())
}

fn temp_config_dir(tag: &str, json: &serde_json::Value) -> Result<std::path::PathBuf> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ff-vision-cfg-{tag}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(json)?)?;
    Ok(dir)
}

#[test]
fn tower_projection_extent_covers_each_phase() -> Result<()> {
    let geometry = q38_geometry();
    for (rows, saving) in [(1120, 7_741_440), (7104, 49_102_848)] {
        let shared = geometry.projection_words(rows)? * size_of::<bf16>();
        assert_eq!(shared, rows * 4304 * 2);
        assert_eq!(rows * (3456 + 4304) * 2 - shared, saving);
    }
    assert_eq!(
        VisionGeometry {
            mlp: 1024,
            ..geometry
        }
        .projection_words(3)?,
        3 * 3456
    );
    assert!(geometry.projection_words(usize::MAX).is_err());
    assert!(
        VisionGeometry {
            mlp: 4303,
            ..geometry
        }
        .projection_words(3)
        .is_err()
    );
    Ok(())
}

#[test]
fn tower_bytes_omits_k_buffer_when_rope_disabled() -> Result<()> {
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }, PatchGrid { h: 2, w: 4 }])?;
    let packings = VisionPackings {
        tower: packing,
        down: None,
        window: None,
    };
    let rope_geom = VisionGeometry {
        spec: VisionSpec::q38(),
        patch: PATCH,
        mlp: 4304,
        insert_scale: 1,
        insert_layer: None,
        deepstack: None,
    };
    let no_rope_geom = VisionGeometry {
        spec: VisionSpec {
            rope: false,
            ..VisionSpec::q38()
        },
        ..rope_geom
    };
    let (rope_bytes, rope_scratch) = tower_bytes(&rope_geom, &packings, true)?;
    let (no_rope_bytes, no_rope_scratch) = tower_bytes(&no_rope_geom, &packings, true)?;
    let saved_k = 12 * (rope_geom.hidden() as usize) * 2;
    assert_eq!(
        (rope_bytes - rope_scratch) - (no_rope_bytes - no_rope_scratch),
        saved_k
    );
    Ok(())
}

#[test]
fn vision_geometry_honors_qwen35_output_width() -> Result<()> {
    let mut model = ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
        &serde_json::Value::Null,
    )?;
    model.vision.as_mut().context("vision missing")?.output = 3584;
    let geom = VisionGeometry::from_model(&model)?;
    assert_eq!(geom.output(), 3584);
    assert_eq!(geom.spec.merger_fc2, 3584);
    Ok(())
}

#[test]
fn axial_head_dim_policy_matches_backend_boundary() -> Result<()> {
    super::backend::validate_axial_head_dim(64)?;
    let d72 = super::backend::validate_axial_head_dim(72);
    if cfg!(feature = "rocm") {
        let err = d72.expect_err("ROCm must reject AxialTower head_dim=72");
        assert!(err.to_string().contains("head_dim=72"), "{err}");
    } else {
        d72?;
    }
    Ok(())
}

include!("engine_vision_conditioning_tests.rs");

include!("engine_vision_pixal_tests.rs");
