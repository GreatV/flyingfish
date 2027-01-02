use super::super::*;
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::ops::common::Ops;
use crate::format::checkpoint::MappedCheckpoint;
use safetensors::{Dtype, SafeTensors};
use std::{collections::BTreeMap, fs, path::PathBuf, rc::Rc};

fn geometry() -> Result<VaeSpec> {
    Ok(
        crate::models::minimax_h3::ImageVaeSpec::parse(&serde_json::from_str(include_str!(
            "../../../../../../../tests/data/minimax-h3-image-vae-config.json"
        ))?)?
        .single_frame(),
    )
}

#[test]
fn keyframe_encoder_charges_retained_slices_and_checks_the_load_peak() -> Result<()> {
    let shapes: [&[usize]; 5] = [
        &[64, 48, 3, 3, 3],
        &[96, 64, 3, 3, 3],
        &[64, 64, 3, 3, 3],
        &[96, 96, 1, 1, 1],
        &[64],
    ];
    let full = 4 * (64 * 48 * 27 + 96 * 64 * 27 + 64 * 64 * 27 + 96 * 96 + 64);
    let retained = 4 * (64 * 48 * 9 + 96 * 64 * 9 + 64 * 64 * 9 + 96 * 96 + 64);
    let peak = 4 * 96 * 64 * 27;
    assert!(retained + peak < full);
    let total = 16 << 20;
    let budget = |remaining: usize| {
        crate::backend::gpu::models::minimax_h3::H3Budget::from_measured(
            total / 16 + remaining,
            total,
            1,
            8 << 30,
        )
    };
    let mut fits = budget(retained + peak)?;
    assert_eq!(
        charge_keyframe_encoder(&mut fits, shapes.into_iter())?,
        retained
    );
    assert_eq!(fits.device_remaining, peak);
    assert!(
        charge_keyframe_encoder(&mut budget(retained + peak - 1)?, shapes.into_iter()).is_err()
    );
    Ok(())
}

#[test]
fn single_frame_weight_selects_the_last_temporal_slice() {
    let (out, input, k): (usize, usize, usize) = (2, 3, 3);
    let full: Vec<f32> = (0..out * input * k.pow(3)).map(|v| v as f32).collect();
    let sliced = single_frame_weight(&full, out, input, k);
    assert_eq!(sliced.len(), out * input * k * k);
    for outer in 0..out * input {
        for j in 0..k * k {
            assert_eq!(sliced[outer * k * k + j], full[(outer * 3 + 2) * k * k + j]);
        }
    }
    assert_ne!(sliced, full);
}

#[test]
fn image_encoder_shapes_keep_noise_before_patch_crop() -> Result<()> {
    let spec = geometry()?;
    assert_eq!(
        image_encode_shape(&spec, [270, 286], 270 * 286 * 3, 24 * 16 * 17)?,
        ([256, 272], [16, 16])
    );
    assert!(image_encode_shape(&spec, [270, 286], 270 * 286 * 3, 24 * 16 * 16).is_err());
    assert_eq!(
        image_encode_shape(&spec, [32, 32], 32 * 32 * 3, 24 * 2 * 2)?,
        ([32, 32], [2, 2])
    );
    assert!(image_encode_shape(&spec, [31, 32], 31 * 32 * 3, 24 * 2).is_err());
    assert!(image_encode_shape(&spec, [usize::MAX, 32], 0, 0).is_err());
    Ok(())
}

#[test]
fn image_workspace_respects_memory_and_launch_limits() -> Result<()> {
    let spec = geometry()?;
    let tiles = VaeTiles::released(&spec, 4096, 4096)?;
    let canvas = [4096, 4096];
    let full = ImageDecoder::work_size(&spec, &tiles, canvas, tiles.count())?;
    assert_eq!(tiles.count(), 441);
    assert_eq!(
        ImageDecoder::batch(&spec, &tiles, canvas, full, i32::MAX as usize)?,
        (441, full)
    );
    let serial = ImageDecoder::work_size(&spec, &tiles, canvas, 1)?;
    assert!(ImageDecoder::batch(&spec, &tiles, canvas, serial - 1, i32::MAX as usize).is_err());
    assert_eq!(
        ImageDecoder::batch(&spec, &tiles, canvas, serial, i32::MAX as usize)?,
        (1, serial)
    );
    assert!(ImageDecoder::batch(&spec, &tiles, canvas, full, 1).is_err());
    let (bounded, _) = ImageDecoder::batch(&spec, &tiles, canvas, full, 65535)?;
    assert_eq!(bounded, 7);
    assert!(ImageDecoder::batch(&spec, &tiles, canvas, full, 8351).is_err());
    assert_eq!(
        ImageDecoder::batch(&spec, &tiles, canvas, full, 8352)?,
        (1, serial)
    );

    Ok(())
}

fn tensor(file: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let value = file.tensor(name)?;
    ensure!(
        value.dtype() == Dtype::F32,
        "RUNNER_FAIL {name} fixture dtype"
    );
    Ok(value
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn score(
    label: &str,
    actual: &[f32],
    reference: &[f32],
    threshold: &serde_json::Value,
) -> Result<bool> {
    ensure!(
        !actual.is_empty() && actual.len() == reference.len(),
        "RUNNER_FAIL {label} lengths"
    );
    let (max_abs, rmse) = crate::numerics::verify::max_abs_rmse(label, actual, reference)?;
    let max_tau = threshold["max_abs"]
        .as_f64()
        .context("RUNNER_FAIL missing max_abs tau")?;
    let rmse_tau = threshold["rmse"]
        .as_f64()
        .context("RUNNER_FAIL missing rmse tau")?;
    ensure!(
        max_tau.is_finite() && rmse_tau.is_finite() && max_tau > 0.0 && rmse_tau > 0.0,
        "RUNNER_FAIL invalid taus"
    );
    let defect = max_abs > max_tau || rmse > rmse_tau;
    println!(
        "IMAGE_VAE_CELL {label} max_abs={max_abs:.10e} rmse={rmse:.10e} tau_max={max_tau:.10e} tau_rmse={rmse_tau:.10e} status={}",
        if defect { "DEFECT" } else { "PASS" }
    );
    Ok(defect)
}

fn path(key: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os(key).with_context(|| format!("{key} missing"))?,
    ))
}

#[test]
#[ignore = "GPU; FF_MODEL, longest video capacity and forced BF16 streaming"]
fn video_decoder_longest_capacity_gpu() -> Result<()> {
    let model = path("FF_MODEL")?;
    let spec = VaeSpec::read(&model)?;
    let component = model.join("vae");
    let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let runtime = std::env::temp_dir().join(format!("ff-video-capacity-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let d = Device::new(0)?;
        let s = &d.stream;
        let ops = Ops::new(&d.ctx)?;
        let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &d,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "BF16 video capacity".into())),
        )?;
        let (height, width) = (576, 1856);
        let r = spec.spatial_ratio;
        let tiles = VaeTiles::released(&spec, height, width)?;
        let tile = (
            spec.chunk_latents() + spec.overlap_latents(),
            tiles.height / r,
            tiles.width / r,
        );
        for (frames, latent_frames, caller) in [(345, 102, "MiniMax-H3"), (362, 107, "HyperFlow")] {
            let plan = DecodePlan::new(&spec, latent_frames)?;
            ensure!(
                plan.frames == frames && plan.pad == 0,
                "RUNNER_FAIL longest frame layout"
            );
            let total = plan.chunks
                * (spec.chunk_latents() * spec.temporal_ratio - spec.frame_pre_padding())
                + tile.0 * spec.temporal_ratio
                - spec.chunk_latents() * spec.temporal_ratio
                - spec.frame_pre_padding();
            let count = spec.latent_channels * latent_frames * (height / r) * (width / r);
            let output_count = spec.out_channels * total * height * width;
            let scratch = decode_bytes(&spec, &tiles)?;
            let future =
                TileWork::bytes(&spec, tile) + scratch + 2 * (count + output_count) + (1 << 30);
            for placement in [
                crate::backend::gpu::models::minimax_h3::Placement::Derived,
                crate::backend::gpu::models::minimax_h3::Placement::Streamed,
            ] {
                let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&d)?;
                let mut decoder = VideoDecoder::new(
                    &d,
                    &spec,
                    &component,
                    &manifest,
                    (future, placement),
                    None,
                    &mut budget,
                )?;
                decoder.prefix_only = true;
                let mut work = decoder.work(
                    &d,
                    &blas,
                    &tiles,
                    (latent_frames, height / r, width / r),
                    &mut budget,
                )?;
                decoder.post_quant.bind(&mut blas, work.patches)?;
                decoder.proj_in.bind(&mut blas, work.patches)?;
                ensure!(
                    work.allocated_bytes()
                        == TileWork::charged_bytes(
                            &spec,
                            tile,
                            work.batch,
                            tiles.count(),
                            1,
                            0,
                            work.pad,
                        )?,
                    "RUNNER_FAIL capacity workspace count"
                );
                let mut input: Vec<_> = (0..count)
                    .map(|i| bf16::from_f32(((i * 73 % 65521) as f32 - 32760.0) / 8192.0))
                    .collect();
                if d.info.arch.fp16_stored_half() {
                    crate::format::tensors::bf16_table_to_runtime_half("video_latent", &mut input)?;
                }
                let input_device = s.clone_htod(&input)?;
                let output = s.alloc_zeros::<bf16>(output_count)?;
                let raw = s.alloc_zeros::<bf16>(tiles.count() * work.pixels())?;
                ensure!(2 * raw.len() == scratch, "RUNNER_FAIL longest stitch count");
                let first_frame = (plan.chunks - 1) * spec.chunk_latents();
                let row = *tiles.rows.0.last().context("no tile rows")? / r;
                let col = *tiles.cols.0.last().context("no tile columns")? / r;
                decoder.tile(
                    s,
                    &blas,
                    &mut work,
                    &LatentVideo {
                        data: &input_device,
                        frames: latent_frames,
                        height: height / r,
                        width: width / r,
                    },
                    (&[(row, col)], first_frame),
                    (&raw, tiles.count() - 1),
                )?;
                let actual =
                    s.clone_dtoh(&work.latent.slice(..work.patches * spec.latent_channels))?;
                let mut differing = 0;
                for (i, value) in actual.iter().enumerate() {
                    let c = i % spec.latent_channels;
                    let token = i / spec.latent_channels;
                    let x = token % tile.2;
                    let y = token / tile.2 % tile.1;
                    let t = token / (tile.1 * tile.2);
                    let index = ((c * latent_frames + first_frame + t) * (height / r) + row + y)
                        * (width / r)
                        + col
                        + x;
                    differing += usize::from(value.to_bits() != input[index].to_bits());
                }
                ensure!(
                    differing == 0,
                    "DEFECT longest last-tile BF16 gather {differing}"
                );
                let active =
                    2 * (input_device.len() + output.len() + raw.len()) + work.allocated_bytes();
                println!(
                    "PASS VIDEO_BF16_CAPACITY caller={caller} frames={frames} latent=[1,24,{latent_frames},{},{}] canvas=[{height},{width}] placement={placement:?} linear={} attention={} activation_bytes={active} last_tile_differences={differing} transformer_forwards=0",
                    height / r,
                    width / r,
                    work.batch,
                    work.batch
                );
                drop((raw, output, input_device, work, decoder));
                s.synchronize()?;
            }
        }
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

#[test]
#[ignore = "GPU; FF_MODEL, publisher BF16 prefix floors and FF_H3_CAPTURE"]
fn video_decoder_prefix_capture_gpu() -> Result<()> {
    let (model, root, capture) = (
        path("FF_MODEL")?,
        path("FF_HYPERFLOW_COMPOSITION")?,
        path("FF_H3_CAPTURE")?,
    );
    let case = std::env::var("FF_HYPERFLOW_CASE")?;
    let frozen: serde_json::Value =
        serde_json::from_slice(&fs::read(root.join("BF16_VIDEO_REPLAY_FLOORS.json"))?)?;
    ensure!(
        matches!(case.as_str(), "text" | "first" | "last" | "both")
            && frozen["precision"] == "publisher-bf16"
            && frozen["formula"] == "max(2 * worst_valid_reference_pair, 1e-6)"
            && frozen["native_arrays_read"] == false
            && frozen["controls"]["replay"][&case] == true,
        "RUNNER_FAIL unqualified BF16 prefix floor"
    );
    let spec = VaeSpec::read(&model)?;
    let shape = (
        spec.chunk_latents() + spec.overlap_latents(),
        VAE_TILE / spec.spatial_ratio,
        VAE_TILE / spec.spatial_ratio,
    );
    ensure!(
        shape == (7, 16, 16) && spec.latent_channels == 24 && spec.dim == 2048,
        "RUNNER_FAIL prefix production shape"
    );
    let bytes = fs::read(root.join(format!(
        "arm-a/replay-a/{case}/decoder-video-input.safetensors"
    )))?;
    let input = SafeTensors::deserialize(&bytes)?;
    ensure!(
        input.tensor("value")?.shape() == [1, 24, 37, 48, 84],
        "RUNNER_FAIL prefix input shape"
    );
    let values = tensor(&input, "value")?;
    let runtime = std::env::temp_dir().join(format!("ff-video-prefix-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    fs::create_dir_all(&capture)?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "video decoder prefix capture".into())),
        )?;
        let component = model.join("vae");
        let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
            .minimax_h3_vae_manifest(&spec)?;
        let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&device)?;
        let mut decoder = VideoDecoder::new(
            &device,
            &spec,
            &component,
            &manifest,
            (
                TileWork::bytes(&spec, shape),
                crate::backend::gpu::models::minimax_h3::Placement::Derived,
            ),
            None,
            &mut budget,
        )?;
        decoder.prefix_only = true;
        let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
        decoder.bind(&mut blas, &work)?;
        let rounded = crate::backend::gpu::models::minimax_h3::pipeline::video_latent_entry(
            &values,
            device.info.arch.fp16_stored_half(),
        )?;
        let input = s.clone_htod(&rounded)?;
        let raw = s.alloc_zeros::<bf16>(work.pixels())?;
        decoder.tile(
            s,
            &blas,
            &mut work,
            &LatentVideo {
                data: &input,
                frames: 37,
                height: 48,
                width: 84,
            },
            (&[(0, 0)], 0),
            (&raw, 0),
        )?;
        let mut defects = 0;
        for (name, shape, actual) in [
            ("packed", [work.patches, 24], s.clone_dtoh(&work.latent)?),
            (
                "post_quant",
                [work.patches, 24],
                s.clone_dtoh(&work.latent_q)?,
            ),
            (
                "proj_in",
                [16, 2048],
                s.clone_dtoh(&work.o.slice(..16 * 2048))?,
            ),
        ] {
            let actual: Vec<_> = actual.into_iter().map(bf16::to_f32).collect();
            let floor = &frozen["prefix"][format!("replay/{case}/{name}")];
            let tau_abs = floor["tau_abs"]
                .as_f64()
                .context("RUNNER_FAIL prefix abs floor")?;
            let tau_rmse = floor["tau_rmse"]
                .as_f64()
                .context("RUNNER_FAIL prefix RMSE floor")?;
            ensure!(
                [tau_abs, tau_rmse]
                    .iter()
                    .all(|x| x.is_finite() && *x >= 1e-6),
                "RUNNER_FAIL invalid taus for BF16 prefix {name}"
            );
            for arm in ["arm-a", "arm-b", "arm-c"] {
                let bytes = fs::read(root.join(format!(
                    "{arm}/bf16-video/replay-a/{case}/{name}.safetensors"
                )))?;
                let expected = SafeTensors::deserialize(&bytes)?;
                ensure!(
                    expected.tensor("value")?.shape() == shape,
                    "RUNNER_FAIL BF16 prefix {name} shape"
                );
                let expected = tensor(&expected, "value")?;
                let (max_abs, rmse) =
                    crate::numerics::verify::max_abs_rmse(name, &actual, &expected)?;
                let pass = if name == "packed" {
                    actual
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().map(|x| x.to_bits()))
                } else {
                    max_abs <= tau_abs && rmse <= tau_rmse
                };
                defects += usize::from(!pass);
                println!(
                    "VIDEO_PREFIX_CELL {} boundary={name} ref={arm} max_abs={max_abs} rmse={rmse} tau_abs={tau_abs} tau_rmse={tau_rmse}",
                    if pass { "PASS" } else { "DEFECT" }
                );
            }
            let file = capture.join(name).with_extension("safetensors");
            ensure!(!file.exists(), "RUNNER_FAIL prefix capture exists");
            let mut trace = crate::format::trace::Trace::default();
            trace.set_device(&device.info.name)?;
            trace.add("value".into(), shape.to_vec(), actual)?;
            trace.save(&file)?;
        }
        println!(
            "VIDEO_PREFIX_CAPTURE boundaries=3 comparisons=9 defects={defects} latent_channel_control=true transformer_forwards=0 input_bytes={} work_bytes={} raw_bytes={} blas_workspace_bytes={}",
            2 * values.len(),
            work.allocated_bytes(),
            2 * work.pixels(),
            blas.workspace_bytes()
        );
        ensure!(defects == 0, "DEFECT video BF16 prefix boundaries");
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

fn input(root: &Path, name: &str, shape: [usize; 2]) -> Result<Vec<f32>> {
    let bytes = fs::read(root.join(format!("inputs/decode-{name}.safetensors")))?;
    let file = SafeTensors::deserialize(&bytes)?;
    ensure!(
        file.tensor("normalized_latent")?.shape() == [1, 24, shape[0] / 16, shape[1] / 16],
        "RUNNER_FAIL {name} input shape"
    );
    tensor(&file, "normalized_latent")
}

pub(crate) fn save_taps(
    path: &Path,
    taps: &BTreeMap<String, Vec<f32>>,
    reference: &SafeTensors<'_>,
) -> Result<()> {
    let bytes: BTreeMap<_, Vec<u8>> = taps
        .iter()
        .filter(|(name, _)| name.as_str() != "rgb")
        .map(|(name, values)| {
            (
                name.as_str(),
                values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
            )
        })
        .collect();
    let views: BTreeMap<_, _> = bytes
        .iter()
        .map(|(name, data)| {
            Ok((
                *name,
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    reference.tensor(name)?.shape().to_vec(),
                    data,
                )?,
            ))
        })
        .collect::<Result<_>>()?;
    safetensors::tensor::serialize_to_file(views, None, path)?;
    Ok(())
}

/// Value rounded to the stored half of the device: FP16 bits below sm80, BF16 otherwise.
fn stored_half_round(fp16: bool, v: f32) -> bf16 {
    if fp16 {
        bf16::from_bits(half::f16::from_f32(v).to_bits())
    } else {
        bf16::from_f32(v)
    }
}

fn stored_half_widen(fp16: bool, w: bf16) -> f32 {
    if fp16 {
        half::f16::from_bits(w.to_bits()).to_f32()
    } else {
        w.to_f32()
    }
}

fn stored_half_on_grid(fp16: bool, values: &[f32]) -> bool {
    values.iter().all(|&x| {
        x.is_finite()
            && stored_half_widen(fp16, stored_half_round(fp16, x)).to_bits() == x.to_bits()
    })
}

fn decode_stored_half_tap(
    fp16: bool,
    role: &str,
    head_dim: usize,
    norm_eps: f32,
    mut values: Vec<bf16>,
) -> Result<Vec<f32>> {
    if matches!(role, "q0" | "k0") {
        for head in values.chunks_exact_mut(head_dim) {
            let rstd = cpu_rms_rstd(
                &head
                    .iter()
                    .map(|&v| stored_half_widen(fp16, v))
                    .collect::<Vec<_>>(),
                norm_eps,
            );
            for value in head {
                *value = stored_half_round(fp16, stored_half_widen(fp16, *value) * rstd);
            }
        }
    }
    let widened: Vec<f32> = values
        .into_iter()
        .map(|v| stored_half_widen(fp16, v))
        .collect();
    if role == "proj_in" {
        ensure!(
            stored_half_on_grid(fp16, &widened),
            "image decoder ingress precision control failed"
        );
    }
    Ok(widened)
}

fn shift_latent_channels(latent: &[f32], channels: usize) -> Vec<f32> {
    let plane = latent.len() / channels;
    let mut shifted = Vec::with_capacity(latent.len());
    shifted.extend_from_slice(&latent[plane..]);
    shifted.extend_from_slice(&latent[..plane]);
    shifted
}

fn vae_arms_path() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/h3_image_vae_arms.json")
}

fn resolve_vae_arm(
    root: &Path,
    arms_path: &Path,
    arch: &crate::backend::setup::DeviceArchitecture,
    encoder: bool,
) -> Result<(String, serde_json::Value)> {
    use crate::backend::setup::DeviceArchitecture;
    let legacy = |sm: u32| -> Result<(String, serde_json::Value)> {
        if encoder {
            let frozen: serde_json::Value =
                serde_json::from_slice(&fs::read(root.join("FROZEN_ENCODER_FLOORS.json"))?)?;
            ensure!(
                frozen["formula"] == "max(2*worst_valid_pair,1e-6)",
                "RUNNER_FAIL encoder floor formula"
            );
            Ok((format!("reference-sm{sm}-cudnn"), frozen))
        } else {
            let frozen: serde_json::Value =
                serde_json::from_slice(&fs::read(root.join("FROZEN_DECODER_FLOORS.json"))?)?;
            ensure!(
                frozen["formula"] == "max(2*worst_valid_pair,1e-6)"
                    && frozen["dtype"] == "BF16/F32"
                    && frozen["precision_control"]["bf16_off_grid"] == 0
                    && frozen["precision_control"]["old_f32_off_grid"]
                        .as_u64()
                        .is_some_and(|n| n != 0),
                "RUNNER_FAIL decoder floor formula"
            );
            Ok((format!("reference-sm{sm}"), frozen))
        }
    };
    match arch {
        DeviceArchitecture::Cuda(89) => legacy(89),
        DeviceArchitecture::Cuda(86) if encoder => legacy(86),
        // gfx1151 ROCm passed the sm89 decoder (108 cells) and encoder (30 cells) gates.
        DeviceArchitecture::Hip(gfx) if gfx == "gfx1151" => legacy(89),
        DeviceArchitecture::Cuda(sm) => {
            let arm = format!("sm{sm}");
            let kind = if encoder { "encoder" } else { "decoder" };
            let arms: serde_json::Value = serde_json::from_slice(&fs::read(arms_path)?)?;
            let frozen = arms[kind]
                .get(&arm)
                .filter(|v| !v.is_null())
                .cloned()
                .with_context(|| format!("RUNNER_FAIL VAE {kind} fixture has no {arm} arm"))?;
            // 2026-12-13: prior runs before final corrections — sm121 (86/108 at 1.25x within-arch) and
            // sm75 (r2 pre-batch graph; r3 69/108 against degenerate FP16/F32 floor) decoders, sm120 encoder
            // (28/30, crop mean 1.0512x at 1.25x within-arch), and sm80 decoder (r10 107/108, overlap
            // block23.tile3 1.0165x when canonical1/bulk0 were omitted from cross-GPU pairs).
            ensure!(
                frozen["formula"] == "max(2*worst_valid_pair,1e-6)",
                "RUNNER_FAIL {kind} floor formula for {arm}"
            );
            if !encoder {
                let expected_dtype = if arch.fp16_stored_half() {
                    "FP16/F32"
                } else {
                    "BF16/F32"
                };
                ensure!(
                    frozen["dtype"] == expected_dtype
                        && frozen["precision_control"]["half_off_grid"] == 0
                        && frozen["precision_control"]["old_f32_off_grid"]
                            .as_u64()
                            .is_some_and(|n| n != 0),
                    "RUNNER_FAIL decoder floor precision metadata for {arm}"
                );
            }
            let dir = if encoder {
                format!("reference-{arm}-cudnn")
            } else if arch.fp16_stored_half() {
                // FP16/F32 targets gate directly against the publisher's sm89 BF16 reference.
                "reference-sm89".to_owned()
            } else {
                format!("reference-{arm}")
            };
            Ok((dir, frozen))
        }
        other => anyhow::bail!("RUNNER_FAIL VAE fixture has no {other} arm"),
    }
}

#[test]
fn image_decoder_arm_and_half_grid_contract() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    let dir = std::env::temp_dir().join(format!("ff-vae-arms-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;
    let result = (|| -> Result<()> {
        fs::write(
            dir.join("FROZEN_DECODER_FLOORS.json"),
            serde_json::to_vec(&serde_json::json!({
                "formula": "max(2*worst_valid_pair,1e-6)",
                "dtype": "BF16/F32",
                "precision_control": { "bf16_off_grid": 0, "old_f32_off_grid": 42 },
                "origin": "legacy-decoder"
            }))?,
        )?;
        fs::write(
            dir.join("FROZEN_ENCODER_FLOORS.json"),
            serde_json::to_vec(&serde_json::json!({
                "formula": "max(2*worst_valid_pair,1e-6)",
                "origin": "legacy-encoder"
            }))?,
        )?;
        let arms_file = dir.join("arms.json");
        fs::write(
            &arms_file,
            serde_json::to_vec(&serde_json::json!({
                "decoder": {
                    "sm80": {
                        "formula": "max(2*worst_valid_pair,1e-6)",
                        "dtype": "BF16/F32",
                        "precision_control": { "half_off_grid": 0, "old_f32_off_grid": 19 },
                    },
                    "sm75": {
                        "formula": "max(2*worst_valid_pair,1e-6)",
                        "dtype": "FP16/F32",
                        "precision_control": { "half_off_grid": 0, "old_f32_off_grid": 19 },
                    },
                    "sm70": {
                        "formula": "max(2*worst_valid_pair,1e-6)",
                        "dtype": "BF16/F32",
                        "precision_control": { "half_off_grid": 0, "old_f32_off_grid": 19 },
                    },
                    "sm90": {
                        "formula": "max(1.25*worst_valid_pair,1e-6)",
                        "dtype": "BF16/F32",
                        "precision_control": { "half_off_grid": 0, "old_f32_off_grid": 19 },
                    },
                },
                "encoder": {
                    "sm80": { "formula": "max(2*worst_valid_pair,1e-6)" },
                    "sm90": { "formula": "max(1.25*worst_valid_pair,1e-6)" }
                }
            }))?,
        )?;

        assert_eq!(
            resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(89), false)?,
            (
                "reference-sm89".to_owned(),
                serde_json::json!({
                    "formula": "max(2*worst_valid_pair,1e-6)",
                    "dtype": "BF16/F32",
                    "precision_control": { "bf16_off_grid": 0, "old_f32_off_grid": 42 },
                    "origin": "legacy-decoder"
                })
            )
        );
        assert_eq!(
            resolve_vae_arm(
                &dir,
                &arms_file,
                &DeviceArchitecture::Hip("gfx1151".into()),
                false
            )?
            .0,
            "reference-sm89"
        );
        assert_eq!(
            resolve_vae_arm(
                &dir,
                &arms_file,
                &DeviceArchitecture::Hip("gfx1151".into()),
                true
            )?,
            (
                "reference-sm89-cudnn".to_owned(),
                serde_json::json!({
                    "formula": "max(2*worst_valid_pair,1e-6)",
                    "origin": "legacy-encoder"
                })
            )
        );
        assert_eq!(
            resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(86), true)?.0,
            "reference-sm86-cudnn"
        );
        assert!(resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(86), false).is_err());
        assert!(
            resolve_vae_arm(
                &dir,
                &arms_file,
                &DeviceArchitecture::Hip("gfx1100".into()),
                false
            )
            .is_err()
        );
        assert_eq!(
            resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(80), false)?.0,
            "reference-sm80"
        );
        assert_eq!(
            resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(80), true)?.0,
            "reference-sm80-cudnn"
        );
        let (sm75_dir, sm75_frozen) =
            resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(75), false)?;
        assert_eq!(sm75_dir, "reference-sm89");
        assert_eq!(sm75_frozen["dtype"], "FP16/F32");
        assert!(resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(75), true).is_err());
        assert!(resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(70), false).is_err());
        assert!(resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(90), false).is_err());
        assert!(resolve_vae_arm(&dir, &arms_file, &DeviceArchitecture::Cuda(90), true).is_err());

        let committed: serde_json::Value = serde_json::from_slice(&fs::read(vae_arms_path())?)?;
        assert!(committed["decoder"].is_object() && committed["encoder"].is_object());

        let bf16_only = bf16::from_f32(1e-10);
        let fp16_only = half::f16::from_f32(1.0 + 1.0 / 1024.0);
        assert!(stored_half_on_grid(false, &[bf16_only.to_f32()]));
        assert!(!stored_half_on_grid(true, &[bf16_only.to_f32()]));
        assert!(stored_half_on_grid(true, &[fp16_only.to_f32()]));
        assert!(!stored_half_on_grid(false, &[fp16_only.to_f32()]));
        assert!(!stored_half_on_grid(false, &[1.0 + 1e-6]));
        assert!(!stored_half_on_grid(true, &[1.0 + 1e-6]));

        assert_eq!(
            decode_stored_half_tap(
                true,
                "proj_in",
                4,
                1e-6,
                vec![bf16::from_bits(fp16_only.to_bits())]
            )?,
            vec![fp16_only.to_f32()]
        );
        assert_ne!(
            decode_stored_half_tap(
                false,
                "proj_in",
                4,
                1e-6,
                vec![bf16::from_bits(fp16_only.to_bits())]
            )?,
            vec![fp16_only.to_f32()]
        );
        assert!(
            decode_stored_half_tap(
                true,
                "proj_in",
                4,
                1e-6,
                vec![bf16::from_bits(half::f16::INFINITY.to_bits())],
            )
            .is_err()
        );

        assert_eq!(
            shift_latent_channels(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3),
            vec![3.0, 4.0, 5.0, 6.0, 1.0, 2.0]
        );
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&dir);
    result?;
    cleanup?;
    Ok(())
}

fn reference_gate(
    root: &Path,
    arms_path: &Path,
    model: &Path,
    runtime: &Path,
    capture: &Path,
) -> Result<()> {
    let spec = geometry()?;
    let component = model.join("vae_diffusers");
    let published = crate::models::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &fs::read(component.join("config.json"))?,
    )?)?;
    ensure!(
        published.single_frame() == spec,
        "RUNNER_FAIL published VAE differs from the frozen geometry"
    );
    let checkpoint = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_image_vae_manifest(&published)?;
    ensure!(
        manifest.entries.len() == 511 && decoder_weight_bytes(&manifest) == 807_981_744,
        "RUNNER_FAIL VAE tensor census or decoder dtype inventory"
    );
    let device = Device::new(0)?;
    let (arm_dir, frozen) = resolve_vae_arm(root, arms_path, &device.info.arch, false)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "image VAE gate".into())),
    )?;
    let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&device)?;
    let decoder = ImageDecoder::new(&device, &spec, &component, &manifest, &mut budget)?;
    let mut defects = 0;
    let mut cells = 0;
    for (name, canvas) in [
        ("small", [128, 192]),
        ("overlap", [272, 304]),
        ("2048", [2048, 2048]),
        ("4096", [4096, 4096]),
    ] {
        let latent = input(root, name, canvas)?;
        let z = s.clone_htod(&latent)?;
        let expected_bytes = fs::read(root.join(format!(
            "{arm_dir}/output/decode-{name}-canonical0.safetensors"
        )))?;
        let expected = SafeTensors::deserialize(&expected_bytes)?;
        for low in [false, true] {
            let (free, total) = device.ctx.mem_get_info()?;
            let used = device.memory_used()?;
            let live = device.workspace_budget(free, used, free, total / 16)?;
            let budget = if low {
                let tiles = VaeTiles::released(&spec, canvas[0], canvas[1])?;
                live.min(ImageDecoder::work_size(&spec, &tiles, canvas, 1)?)
            } else {
                live
            };
            let mut work = decoder.work(&device, canvas, budget)?;
            decoder.core.bind(&mut blas, &work.core)?;
            if low {
                ensure!(
                    work.core.batch == 1,
                    "RUNNER_FAIL serial budget did not force serial tiles"
                );
            }
            let selected: std::collections::BTreeSet<_> =
                [0, work.tiles.count() / 2, work.tiles.count() - 1]
                    .into_iter()
                    .collect();
            let mut taps = BTreeMap::new();
            decoder.launch(
                s,
                &blas,
                &mut work,
                &z,
                |role, first, active, (data, offset, rows, width)| {
                    let role = if role == "block_last" {
                        "block23"
                    } else {
                        role
                    };
                    for &tile in &selected {
                        if (first..first + active).contains(&tile) {
                            let start = offset + (tile - first) * rows * width;
                            let end = start + rows * width;
                            let value: Vec<f32> = match data {
                                DecoderRows::Bf16(data) => decode_stored_half_tap(
                                    fp16,
                                    role,
                                    spec.head_dim,
                                    spec.norm_eps,
                                    s.clone_dtoh(&data.slice(start..end))?,
                                )?,
                                DecoderRows::F32(data) => {
                                    let values = s.clone_dtoh(&data.slice(start..end))?;
                                    if role == "proj_in" {
                                        ensure!(
                                            stored_half_on_grid(fp16, &values),
                                            "image decoder ingress precision control failed"
                                        );
                                    }
                                    values
                                }
                            };
                            ensure!(
                                taps.insert(format!("{role}.tile{tile}"), value).is_none(),
                                "RUNNER_FAIL duplicate tap"
                            );
                        }
                    }
                    Ok(())
                },
            )?;
            taps.insert("rgb".into(), s.clone_dtoh(&work.rgb)?);
            ensure!(
                taps.len()
                    == expected
                        .names()
                        .iter()
                        .filter(|key| !key.starts_with("norm_out."))
                        .count(),
                "RUNNER_FAIL missing boundary tap"
            );
            for (key, actual) in &taps {
                defects += usize::from(score(
                    &format!("case={name} low={low} boundary={key}"),
                    actual,
                    &tensor(&expected, key)?,
                    &frozen["cases"][name][key],
                )?);
                cells += 1;
            }
            save_taps(
                &capture.join(format!("{name}-{low}-{}.safetensors", std::process::id())),
                &taps,
                &expected,
            )?;
            if name == "2048" && !low {
                let fp16_batch = crate::backend::gpu::models::minimax_h3::Fp16StoreBatch::begin(
                    fp16,
                    s,
                    "image_vae_decode_graph",
                )?;
                fp16_batch.arm(
                    s,
                    &[
                        (&decoder.core.kernels.vision, "vision"),
                        (&decoder.core.kernels.common, "common"),
                        (&decoder.core.kernels.act, "act"),
                    ],
                )?;
                crate::backend::gpu::models::minimax_h3::capture_graph(s, false, || {
                    decoder.launch(s, &blas, &mut work, &z, |_, _, _, _| Ok(()))
                })?
                .launch()?;
                fp16_batch.finish(s)?;
                let actual = s.clone_dtoh(&work.rgb)?;
                let bits = actual
                    .iter()
                    .zip(&taps["rgb"])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(
                    actual.iter().all(|v| v.is_finite()),
                    "RUNNER_FAIL image VAE graph nonfinite"
                );
                println!(
                    "IMAGE_VAE_GRAPH case=2048 linear={} attention={} tail={} bit_differences={bits} status={}",
                    work.core.batch,
                    work.core.batch,
                    work.tiles.count() % work.core.batch,
                    if bits == 0 { "PASS" } else { "DEFECT" }
                );
                defects += usize::from(bits != 0);
            }
            if name == "small" && !low {
                let z_ctrl = s.clone_htod(&shift_latent_channels(&latent, spec.latent_channels))?;
                decoder.launch(s, &blas, &mut work, &z_ctrl, |_, _, _, _| Ok(()))?;
                let detected = score(
                    "decoder control=shifted_latent",
                    &s.clone_dtoh(&work.rgb)?,
                    &tensor(&expected, "rgb")?,
                    &frozen["cases"][name]["rgb"],
                )?;
                ensure!(
                    detected,
                    "RUNNER_FAIL decoder shifted-latent control not detected"
                );
                println!("IMAGE_VAE_DECODER_CONTROL shifted_latent_detected=true status=PASS");
            }
        }
    }
    let canvas = [272, 304];
    let latent = input(root, "overlap", canvas)?;
    let z = s.clone_htod(&latent)?;
    let mut work = decoder.work(&device, canvas, usize::MAX)?;
    decoder.core.bind(&mut blas, &work.core)?;
    decoder.launch(s, &blas, &mut work, &z, |_, _, _, _| Ok(()))?;
    let resident = s.clone_dtoh(&work.rgb)?;
    drop(work);
    drop(decoder);
    let ([device_layers, source_layers], _, _) = decoder_layer_sizes(&manifest, spec.layers);
    let slots = 2 * device_layers
        .iter()
        .max()
        .context("RUNNER_FAIL no decoder layers")?;
    let source_bytes: usize = source_layers.iter().sum();
    for (name, host_bytes) in [("pinned", source_bytes), ("disk", 0)] {
        let plan = crate::generate::prefill::DensePlacement::new(
            &device_layers,
            Some(&source_layers),
            slots,
            host_bytes,
        )?;
        ensure!(
            plan.resident_bytes == 0
                && plan.host_bytes == host_bytes
                && plan.disk_bytes == source_bytes - host_bytes,
            "RUNNER_FAIL image VAE {name} tier not forced"
        );
        let mut stage_budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&device)?;
        let work = ImageDecodeStage::prepare_work(&device, &spec, canvas, 0, &mut stage_budget)?;
        let mut stage = ImageDecodeStage::bind(
            &device,
            &mut blas,
            (&component, &spec, &manifest),
            work,
            plan,
            &stage_budget,
        )?;
        for request in 1..=2 {
            let output = stage.run(&device, &blas, &latent)?;
            ensure!(
                output.len() == resident.len(),
                "RUNNER_FAIL image VAE {name} output shape"
            );
            let diff = output
                .iter()
                .zip(&resident)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "IMAGE_VAE_TIER tier={name} request={request} bit_differences={diff} source_bytes={source_bytes}"
            );
            defects += usize::from(diff != 0);
        }
    }
    println!(
        "{} IMAGE_VAE_DECODER cells={cells} graph_cells=1 tier_cells=4 control=F32_OFF_GRID+shifted_latent defects={defects}",
        if defects == 0 { "PASS" } else { "FAIL" }
    );
    ensure!(
        defects == 0,
        "image VAE decoder has {defects} finite numerical defects"
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_S0 frozen references, FF_H3_CAPTURE output"]
fn image_decoder_matches_the_frozen_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let root = path("FF_H3_S0")?;
    let model = path("FF_MODEL")?;
    let capture = path("FF_H3_CAPTURE")?;
    fs::create_dir_all(&capture)?;
    let runtime = std::env::temp_dir().join(format!("ff-image-vae-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = reference_gate(&root, &vae_arms_path(), &model, &runtime, &capture);
    fs::remove_dir_all(&runtime)?;
    result
}

#[test]
#[ignore = "GPU; production and ragged im2col indexing"]
fn causal_frame_im2col_matches_cpu_indexing_gpu() -> Result<()> {
    struct Case {
        name: &'static str,
        channels: usize,
        height: usize,
        width: usize,
        out_w: usize,
        kt: usize,
        k: usize,
        stride: usize,
        pad: usize,
        first: usize,
        rows: usize,
        layout: u32,
    }
    fn expected(case: &Case, x: &[f32]) -> Vec<f32> {
        let taps = case.k * case.k;
        let frame_cols = case.kt * taps;
        let cols = case.channels * frame_cols;
        let reflect = |i: isize, n: usize| {
            let n = n as isize;
            if i < 0 {
                -i
            } else if i >= n {
                2 * (n - 1) - i
            } else {
                i
            }
        };
        let mut out = vec![0.0f32; case.rows * cols];
        for (i, value) in out.iter_mut().enumerate() {
            let r = i / cols;
            let col = i - r * cols;
            let c = col / frame_cols;
            let rem = col - c * frame_cols;
            if rem / taps + 1 < case.kt {
                continue;
            }
            let j = rem % taps;
            let p = case.first + r;
            let (oy, ox) = (p / case.out_w, p % case.out_w);
            let iy = reflect(
                (oy * case.stride + j / case.k) as isize - case.pad as isize,
                case.height,
            ) as usize;
            let ix = reflect(
                (ox * case.stride + j % case.k) as isize - case.pad as isize,
                case.width,
            ) as usize;
            let pixel = iy * case.width + ix;
            *value = x[if case.layout == 1 {
                c * case.height * case.width + pixel
            } else {
                pixel * case.channels + c
            }];
        }
        out
    }
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernel =
        cubin::module(&device.ctx, "vision_ops")?.load_function("causal_frame_im2col_f32")?;
    let run = |case: &Case, negative: bool| -> Result<(Vec<f32>, Vec<f32>)> {
        let taps = case.k * case.k;
        let cols = case.channels * case.kt * taps;
        let count = case.rows * cols;
        let mut x: Vec<f32> = (0..case.channels * case.height * case.width)
            .map(|i| ((i * 37 % 251) as f32 - 125.0) / 17.0)
            .collect();
        if negative {
            let center = 2 * case.channels;
            x[center] += 1.0;
        }
        let want = expected(case, &x);
        let input = s.clone_htod(&x)?;
        let mut output = s.clone_htod(&vec![-12345.5f32; count + 16])?;
        unsafe {
            s.launch_builder(&kernel)
                .arg(&input)
                .arg(&mut output)
                .arg(&(case.channels as u32))
                .arg(&(case.height as u32))
                .arg(&(case.width as u32))
                .arg(&(case.out_w as u32))
                .arg(&(case.kt as u32))
                .arg(&(case.k as u32))
                .arg(&(case.stride as u32))
                .arg(&(case.pad as u32))
                .arg(&(case.first as u64))
                .arg(&(case.rows as u32))
                .arg(&case.layout)
                .launch(flat(count))?;
        }
        let got = s.clone_dtoh(&output)?;
        ensure!(
            got[count..].iter().all(|&v| v == -12345.5),
            "guard overwrite"
        );
        let got = got[..count].to_vec();
        if got != want {
            let differences: Vec<usize> = got
                .iter()
                .zip(&want)
                .enumerate()
                .filter_map(|(i, (a, b))| (a.to_bits() != b.to_bits()).then_some(i))
                .take(8)
                .collect();
            anyhow::bail!(
                "{} mismatches in {} at {differences:?}",
                got.len(),
                case.name
            );
        }
        Ok((got, want))
    };
    for kt in [3, 1] {
        for (name, layout) in [("production", 0), ("production-layout1", 1)] {
            run(
                &Case {
                    name,
                    channels: 512,
                    height: 256,
                    width: 256,
                    out_w: 256,
                    kt,
                    k: 3,
                    stride: 1,
                    pad: 1,
                    first: 0,
                    rows: 1024,
                    layout,
                },
                false,
            )?;
        }
        for layout in [0, 1] {
            let ragged = Case {
                name: "ragged",
                channels: 3,
                height: 5,
                width: 7,
                out_w: 7,
                kt,
                k: 3,
                stride: 1,
                pad: 1,
                first: 2,
                rows: 5,
                layout,
            };
            let (base, _) = run(&ragged, false)?;
            let (negative, _) = run(&ragged, true)?;
            ensure!(
                base != negative,
                "one-pixel control did not change the output"
            );
        }
        for layout in [0, 1] {
            run(
                &Case {
                    name: "stride2",
                    channels: 5,
                    height: 6,
                    width: 8,
                    out_w: 4,
                    kt,
                    k: 3,
                    stride: 2,
                    pad: 0,
                    first: 0,
                    rows: 12,
                    layout,
                },
                false,
            )?;
        }
    }
    run(
        &Case {
            name: "pointwise",
            channels: 7,
            height: 5,
            width: 7,
            out_w: 7,
            kt: 1,
            k: 1,
            stride: 1,
            pad: 0,
            first: 0,
            rows: 5,
            layout: 0,
        },
        false,
    )?;
    println!("CAUSAL_FRAME_IM2COL_GATE PASS production=4 layouts=8 edge_cases=9 control=DIFFERS");
    Ok(())
}

fn encoder_layouts(device: &Device, encoder: &KeyframeEncoder) -> Result<usize> {
    let s = &device.stream;
    let rgb: Vec<f32> = (0..60).map(|i| ((i * 37) % 251) as f32 / 8.0).collect();
    let pixels = s.clone_htod(&rgb)?;
    let norm = s.clone_htod(&vec![-12345.5f32; 18 + 64])?;
    let plane = 16 * 17;
    let count = 24 * plane;
    let moments = s.clone_htod(&vec![0f32; 2 * count])?;
    let noise: Vec<f32> = (0..count)
        .map(|i| ((i * 37) % 251) as f32 / 137.0 - 1.0)
        .collect();
    let eps = s.clone_htod(&noise)?;
    let mean = s.clone_htod(&vec![-12345.5f32; count + 64])?;
    let std = s.clone_htod(&vec![-12345.5f32; count + 64])?;
    let latent = s.clone_htod(&vec![-12345.5f32; 24 * 256 + 64])?;
    let launch = || -> Result<()> {
        unsafe {
            s.launch_builder(&encoder.kernels.pixels)
                .arg(&pointer(&pixels, s))
                .arg(&pointer(&encoder.pixel_table, s))
                .arg(&(pointer(&norm, s) + 128))
                .arg(&3u32)
                .arg(&4u32)
                .arg(&5u32)
                .arg(&1u32)
                .arg(&1u32)
                .arg(&2u32)
                .arg(&3u32)
                .launch(flat(18))?;
            s.launch_builder(&encoder.kernels.posterior)
                .arg(&pointer(&moments, s))
                .arg(&pointer(&eps, s))
                .arg(&pointer(&encoder.latent_table, s))
                .arg(&(pointer(&mean, s) + 128))
                .arg(&(pointer(&std, s) + 128))
                .arg(&(pointer(&latent, s) + 128))
                .arg(&24u32)
                .arg(&16u32)
                .arg(&17u32)
                .arg(&16u32)
                .arg(&16u32)
                .launch(flat(count))?;
        }
        Ok(())
    };
    launch()?;
    let eager = [&norm, &mean, &std, &latent]
        .into_iter()
        .map(|b| s.clone_dtoh(b))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    for values in &eager {
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "RUNNER_FAIL encoder layout nonfinite"
        );
        ensure!(
            values[..32]
                .iter()
                .chain(&values[values.len() - 32..])
                .all(|v| *v == -12345.5),
            "RUNNER_FAIL encoder layout guard overwritten"
        );
    }
    let mut fractional_bits = 0usize;
    for y in 0..2 {
        for x in 0..3 {
            for c in 0..3 {
                let v = rgb[((y + 1) * 5 + x + 1) * 3 + c] * (1f32 / 255.0);
                let expected = (v - VAE_PIXEL_MEAN[c] as f32) / VAE_PIXEL_STD[c] as f32;
                fractional_bits += (eager[0][32 + (y * 3 + x) * 3 + c].to_bits()
                    ^ expected.to_bits())
                .count_ones() as usize;
            }
        }
    }
    let moment_errors = eager[1][32..32 + count]
        .iter()
        .filter(|v| **v != 0.0)
        .count()
        + eager[2][32..32 + count]
            .iter()
            .filter(|v| **v != 1.0)
            .count();
    let mut crop_bits = 0usize;
    for c in 0..24 {
        for y in 0..16 {
            for x in 0..16 {
                let rounded = half::f16::from_f32(noise[(c * 16 + y) * 17 + x]).to_f32();
                let expected =
                    (rounded - encoder.spec.latents_mean[c]) / encoder.spec.latents_std[c];
                crop_bits += (eager[3][32 + (c * 16 + y) * 16 + x].to_bits() ^ expected.to_bits())
                    .count_ones() as usize;
            }
        }
    }
    crate::backend::gpu::models::minimax_h3::capture_graph(s, false, launch)?.launch()?;
    let mut graph_bits = 0usize;
    for (buffer, before) in [&norm, &mean, &std, &latent].into_iter().zip(eager) {
        let after = s.clone_dtoh(buffer)?;
        ensure!(
            after.iter().all(|v| v.is_finite()),
            "RUNNER_FAIL encoder layout graph nonfinite"
        );
        graph_bits += after
            .iter()
            .zip(before)
            .map(|(a, b)| (a.to_bits() ^ b.to_bits()).count_ones() as usize)
            .sum::<usize>();
    }
    let defects = [fractional_bits, moment_errors, crop_bits, graph_bits]
        .into_iter()
        .filter(|v| *v != 0)
        .count();
    println!(
        "{} IMAGE_VAE_ENCODER_LAYOUTS exports=2 fractional_rgb_bits={fractional_bits} mean_std_bad_values={moment_errors} posterior_crop_bits={crop_bits} graph_eager_bits={graph_bits} guards=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    Ok(defects)
}

fn encoder_reference_gate(
    root: &Path,
    arms_path: &Path,
    model: &Path,
    runtime: &Path,
    capture: &Path,
) -> Result<()> {
    let spec = geometry()?;
    let component = model.join("vae_diffusers");
    let published = crate::models::minimax_h3::ImageVaeSpec::parse(&serde_json::from_slice(
        &fs::read(component.join("config.json"))?,
    )?)?;
    ensure!(
        published.single_frame() == spec,
        "RUNNER_FAIL encoder published geometry differs"
    );
    let checkpoint = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_image_vae_manifest(&published)?;
    let device = Device::new(0)?;
    let (arm_dir, frozen) = resolve_vae_arm(root, arms_path, &device.info.arch, true)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let blas = crate::backend::gpu::models::minimax_h3::open_blas(
        &device,
        &ops,
        runtime,
        Rc::new(Closure::new(true, "image VAE encoder gate".into())),
    )?;
    let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&device)?;
    let encoder = KeyframeEncoder::load(&device, &spec, &component, &manifest, true, &mut budget)?;
    let s = &device.stream;
    let mut defects = encoder_layouts(&device, &encoder)?;
    let mut cells = 0;
    for (name, extent) in [
        ("edit0", [1536, 1024]),
        ("edit1", [1536, 1024]),
        ("crop", [270, 286]),
        ("landscape0", [1024, 1536]),
        ("landscape1", [1024, 1536]),
    ] {
        let input_bytes = fs::read(root.join(format!("encoder-inputs/encode-{name}.safetensors")))?;
        let input = SafeTensors::deserialize(&input_bytes)?;
        ensure!(
            input.tensor("rgb")?.shape() == [extent[0], extent[1], 3],
            "RUNNER_FAIL encoder RGB fixture shape"
        );
        let rgb = tensor(&input, "rgb")?;
        let noise = tensor(&input, "epsilon")?;
        let shape = image_encode_shape(&spec, extent, rgb.len(), noise.len())?;
        let pixels = s.clone_htod(&rgb)?;
        let eps = s.clone_htod(&noise)?;
        let tiles = VaeTiles::released(&spec, shape.0[0], shape.0[1])?;
        let expected_bytes = fs::read(root.join(format!(
            "{arm_dir}/output/encode-{name}-canonical0.safetensors"
        )))?;
        let expected = SafeTensors::deserialize(&expected_bytes)?;
        for low in [false, true] {
            let (free, total) = device.ctx.mem_get_info()?;
            let used = device.memory_used()?;
            let available = device
                .workspace_budget(free, used, free, total / 16)?
                .checked_sub(image_encode_future(&spec, &tiles, shape.0, shape.1)?)
                .context("RUNNER_FAIL encoder future memory budget")?;
            let budget = if low {
                available.min(167_772_160 + (16 << 20))
            } else {
                available
            };
            let mut work =
                EncodeWork::with_budget(s, &encoder, (tiles.height, tiles.width), budget)?;
            ensure!(
                !low || work.pad.len() * 4 <= 16 << 20,
                "RUNNER_FAIL low encoder budget not forced"
            );
            ensure!(
                EncodeWork::with_budget(
                    s,
                    &encoder,
                    (tiles.height, tiles.width),
                    5 * work.x.len() * 4 - 1
                )
                .is_err(),
                "RUNNER_FAIL encoder accepted insufficient activation budget"
            );
            let canvas = encoder.encode_canvas(
                (s, &blas),
                &mut work,
                &tiles,
                (&pixels, extent[0], extent[1]),
                shape.0,
            )?;
            let outputs = encoder.sample_posterior(s, &canvas, &eps, shape.0)?;
            let mut taps = BTreeMap::new();
            for (role, buffer) in ["mean", "std", "normalized_latent"]
                .into_iter()
                .zip(&outputs)
            {
                let actual = s.clone_dtoh(buffer)?;
                defects += usize::from(score(
                    &format!("encoder case={name} low={low} boundary={role}"),
                    &actual,
                    &tensor(&expected, role)?,
                    &frozen["cases"][name][role],
                )?);
                cells += 1;
                taps.insert(role.to_owned(), actual);
            }
            save_taps(
                &capture.join(format!(
                    "encoder-{name}-{low}-{}.safetensors",
                    std::process::id()
                )),
                &taps,
                &expected,
            )?;
            println!(
                "IMAGE_VAE_ENCODER_PLAN case={name} low={low} tiles={} pad_bytes={} output={:?}",
                tiles.count(),
                4 * work.pad.len(),
                shape.1
            );
        }
        if name == "edit0" {
            let eps = s.clone_htod(&vec![0f32; noise.len()])?;
            let (free, total) = device.ctx.mem_get_info()?;
            let used = device.memory_used()?;
            let budget = device
                .workspace_budget(free, used, free, total / 16)?
                .checked_sub(image_encode_future(&spec, &tiles, shape.0, shape.1)?)
                .context("RUNNER_FAIL control budget")?;
            let mut work =
                EncodeWork::with_budget(s, &encoder, (tiles.height, tiles.width), budget)?;
            let canvas = encoder.encode_canvas(
                (s, &blas),
                &mut work,
                &tiles,
                (&pixels, extent[0], extent[1]),
                shape.0,
            )?;
            let [_, _, out] = encoder.sample_posterior(s, &canvas, &eps, shape.0)?;
            let detected = score(
                "encoder control=posterior_mode",
                &s.clone_dtoh(&out)?,
                &tensor(&expected, "normalized_latent")?,
                &frozen["cases"][name]["normalized_latent"],
            )?;
            ensure!(detected, "RUNNER_FAIL posterior-mode control not detected");
            println!("IMAGE_VAE_ENCODER_CONTROL posterior_mode_detected=true status=PASS");
        }
    }
    println!(
        "{} IMAGE_VAE_ENCODER cells={cells} modes=2 control=FAIL_AS_REQUIRED defects={defects}",
        if defects == 0 { "PASS" } else { "FAIL" }
    );
    ensure!(
        defects == 0,
        "image VAE encoder has {defects} finite numerical defects"
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_S0 encoder references, FF_H3_CAPTURE output"]
fn image_encoder_matches_the_frozen_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let root = path("FF_H3_S0")?;
    let model = path("FF_MODEL")?;
    let capture = path("FF_H3_CAPTURE")?;
    fs::create_dir_all(&capture)?;
    let runtime = std::env::temp_dir().join(format!("ff-image-vae-encoder-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = encoder_reference_gate(&root, &vae_arms_path(), &model, &runtime, &capture);
    fs::remove_dir_all(&runtime)?;
    result
}

fn cpu_rms_rstd(row: &[f32], eps: f32) -> f32 {
    let dim = row.len();
    let active_warps = dim.div_ceil(32).min(8);
    let mut partials = [0.0f32; 8];
    for (w, partial) in partials.iter_mut().enumerate().take(active_warps) {
        let mut warp = [0.0f32; 32];
        for (lane, slot) in warp.iter_mut().enumerate() {
            let idx = w * 32 + lane;
            if idx < dim {
                let x = row[idx];
                *slot = x * x;
            }
        }
        for step in [16usize, 8, 4, 2, 1] {
            for lane in 0..32 - step {
                warp[lane] += warp[lane + step];
            }
        }
        *partial = warp[0];
    }
    let e0 = (partials[0] + partials[4]) + (partials[2] + partials[6]);
    let e1 = (partials[1] + partials[5]) + (partials[3] + partials[7]);
    1.0f32 / ((e0 + e1) / (dim as f32) + eps).sqrt()
}

/// `rms_rotary_pack_qkv_lanes_bf16` against `rms_rotary_pack_qkv_bf16` on the video (heads 32, dim 64, rotary
/// 48, 2 x 1,797-token tiles), image (rotary 32) and a narrow odd shape (37 rows, 3 heads, dim 40, rotary 24, a
/// partial last item group): q, k and v bit-identical, and the q/k outputs differ from their inputs.
#[test]
#[ignore = "GPU; CPU-reference parity (<=1 BF16 ULP Q/K, 0 ULP V) and negative control for rms_rotary_pack_qkv_bf16"]
fn video_head_pack_fusion_matches_cpu_reference_bf16_gpu() -> Result<()> {
    struct Case {
        label: &'static str,
        rows: usize,
        tokens: usize,
        heads: usize,
        dim: usize,
        rotary: usize,
        eps: f32,
    }
    fn make_qkv(elements: usize, fp16: bool) -> Vec<bf16> {
        (0..3 * elements)
            .map(|i| {
                let sign = if (i.wrapping_mul(29) ^ (i >> 4)) & 1 == 0 {
                    1.0f32
                } else {
                    -1.0f32
                };
                let mag = 1.0f32 + ((i.wrapping_mul(37).wrapping_add(11)) % 127) as f32 / 512.0;
                stored_half_round(fp16, sign * mag)
            })
            .collect()
    }
    fn make_table(tokens: usize, rotary: usize) -> Vec<f32> {
        let half = rotary / 2;
        (0..tokens * rotary)
            .map(|i| {
                let p = i % half;
                let t = i / rotary;
                let sign = if (p + t).is_multiple_of(3) {
                    -1.0f32
                } else {
                    1.0f32
                };
                let angle = sign * ((((p * 17 + t * 13) % 37) + 1) as f32) * 0.005;
                if (i / half).is_multiple_of(2) {
                    angle.cos()
                } else {
                    angle.sin()
                }
            })
            .collect()
    }
    fn cpu_head_pack_reference(
        qkv: &[bf16],
        table: &[f32],
        c: &Case,
        fp16: bool,
    ) -> [Vec<bf16>; 3] {
        let elements = c.rows * c.heads * c.dim;
        let half = c.rotary / 2;
        let mut q_ref = vec![bf16::ZERO; elements];
        let mut k_ref = vec![bf16::ZERO; elements];
        let mut v_ref = vec![bf16::ZERO; elements];
        let mut norm = vec![bf16::ZERO; c.dim];
        for row in 0..c.rows {
            let t_row = &table[(row % c.tokens) * c.rotary..];
            for head in 0..c.heads {
                let src = (row * c.heads + head) * c.dim;
                let kv = (head * c.rows + row) * c.dim;
                v_ref[kv..kv + c.dim]
                    .copy_from_slice(&qkv[2 * elements + src..2 * elements + src + c.dim]);
                for (in_off, out, out_off) in
                    [(src, &mut q_ref, src), (elements + src, &mut k_ref, kv)]
                {
                    let row: Vec<f32> = qkv[in_off..in_off + c.dim]
                        .iter()
                        .map(|&w| stored_half_widen(fp16, w))
                        .collect();
                    let rstd = cpu_rms_rstd(&row, c.eps);
                    for (dst, &src_v) in norm.iter_mut().zip(&row) {
                        *dst = stored_half_round(fp16, src_v * rstd);
                    }
                    for pair in 0..half {
                        let a = stored_half_widen(fp16, norm[pair]);
                        let b = stored_half_widen(fp16, norm[pair + half]);
                        let c_v = stored_half_widen(fp16, stored_half_round(fp16, t_row[pair]));
                        let s_v =
                            stored_half_widen(fp16, stored_half_round(fp16, t_row[pair + half]));
                        let ac = stored_half_widen(fp16, stored_half_round(fp16, a * c_v));
                        let bs = stored_half_widen(fp16, stored_half_round(fp16, b * s_v));
                        let bc = stored_half_widen(fp16, stored_half_round(fp16, b * c_v));
                        let a_s = stored_half_widen(fp16, stored_half_round(fp16, a * s_v));
                        out[out_off + pair] = stored_half_round(fp16, ac - bs);
                        out[out_off + pair + half] = stored_half_round(fp16, bc + a_s);
                    }
                    out[out_off + c.rotary..out_off + c.dim]
                        .copy_from_slice(&norm[c.rotary..c.dim]);
                }
            }
        }
        [q_ref, k_ref, v_ref]
    }
    fn ulp_diff(fp16: bool, a: bf16, b: bf16) -> Result<u16> {
        ensure!(
            stored_half_widen(fp16, a).is_finite() && stored_half_widen(fp16, b).is_finite(),
            "C1 parity FAIL non-finite word: a={:#06x} b={:#06x}",
            a.to_bits(),
            b.to_bits()
        );
        let map = |x: bf16| -> i32 {
            let bits = x.to_bits() as i32;
            if bits & 0x8000 != 0 {
                0x8000 - (bits & 0x7fff)
            } else {
                0x8000 + bits
            }
        };
        Ok((map(a) - map(b)).unsigned_abs() as u16)
    }
    fn run_fused(
        s: &Arc<CudaStream>,
        head_pack: &CudaFunction,
        c: &Case,
        qkv_host: &[bf16],
        table_host: &[f32],
    ) -> Result<[Vec<bf16>; 3]> {
        let elements = c.rows * c.heads * c.dim;
        let table_dev = s.clone_htod(table_host)?;
        let qkv_dev = s.clone_htod(qkv_host)?;
        let q_dev = s.alloc_zeros::<bf16>(elements)?;
        let k_dev = s.alloc_zeros::<bf16>(elements)?;
        let v_dev = s.alloc_zeros::<bf16>(elements)?;
        unsafe {
            s.launch_builder(head_pack)
                .arg(&pointer(&qkv_dev, s))
                .arg(&pointer(&table_dev, s))
                .arg(&pointer(&q_dev, s))
                .arg(&pointer(&k_dev, s))
                .arg(&pointer(&v_dev, s))
                .arg(&(c.rows as u32))
                .arg(&(c.tokens as u32))
                .arg(&(c.heads as u32))
                .arg(&(c.dim as u32))
                .arg(&(c.rotary as u32))
                .arg(&c.eps)
                .launch(ops::grid((c.rows * c.heads).div_ceil(8), 256))?;
        }
        Ok([
            s.clone_dtoh(&q_dev)?,
            s.clone_dtoh(&k_dev)?,
            s.clone_dtoh(&v_dev)?,
        ])
    }

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "vision_ops")?;
    let head_pack = module.load_function("rms_rotary_pack_qkv_bf16")?;
    let fp16 = device.info.arch.fp16_stored_half();
    let mut pass = true;
    for (label, rows, tokens, heads, dim, rotary) in [
        ("video", 2 * 1797, 1797, 32, 64, 48),
        ("image", 2 * 261, 261, 32, 64, 32),
        ("narrow", 37, 37, 3, 40, 24),
    ] {
        let elements = rows * heads * dim;
        let mut state = 0x51ed_270bu32;
        let qkv: Vec<u16> = (0..3 * elements)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = ((state >> 20) as f32 - 2048.0) / 512.0;
                if fp16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    bf16::from_f32(v).to_bits()
                }
            })
            .collect();
        let table: Vec<f32> = (0..tokens * rotary)
            .map(|i| ((i * 37 % 1009) as f32 / 1009.0 * std::f32::consts::TAU).sin())
            .collect();
        let (qkv_d, table_d) = (s.clone_htod(&qkv)?, s.clone_htod(&table)?);
        let run = |name: &str, per_block: usize| -> Result<Vec<u16>> {
            let function = module.load_function(name)?;
            let mut out = s.alloc_zeros::<u16>(3 * elements)?;
            {
                let mut whole = out.slice_mut(..);
                let (mut q, mut rest) = whole.split_at_mut(elements);
                let (mut k, mut v) = rest.split_at_mut(elements);
                unsafe {
                    s.launch_builder(&function)
                        .arg(&qkv_d)
                        .arg(&table_d)
                        .arg(&mut q)
                        .arg(&mut k)
                        .arg(&mut v)
                        .arg(&(rows as u32))
                        .arg(&(tokens as u32))
                        .arg(&(heads as u32))
                        .arg(&(dim as u32))
                        .arg(&(rotary as u32))
                        .arg(&1e-5f32)
                        .launch(ops::grid((rows * heads).div_ceil(per_block), 256))?;
                }
            }
            let values = s.clone_dtoh(&out)?;
            Ok(values)
        };
        let old = run("rms_rotary_pack_qkv_bf16", 8)?;
        let new = run("rms_rotary_pack_qkv_lanes_bf16", 32)?;
        let differing = old.iter().zip(&new).filter(|(a, b)| a != b).count();
        let changed = new[..elements]
            .iter()
            .zip(&qkv[..elements])
            .any(|(a, b)| a != b);
        let ok = differing == 0 && changed;
        pass &= ok;
        println!(
            "H3_HEAD_PACK_LANES shape={label} fp16={fp16} values={} differing={differing} q_changed={changed} {}",
            new.len(),
            if ok { "PASS" } else { "FAIL" }
        );
    }
    ensure!(
        pass,
        "a head-pack shape differs from rms_rotary_pack_qkv_bf16"
    );
    let cases = [
        Case {
            label: "prod",
            rows: 50_316,
            tokens: 1_797,
            heads: 32,
            dim: 64,
            rotary: 48,
            eps: 1.0e-5,
        },
        Case {
            label: "ragged_tail_96",
            rows: 91,
            tokens: 13,
            heads: 7,
            dim: 96,
            rotary: 64,
            eps: 1.0e-6,
        },
    ];
    let names = ["q_out", "k_out", "v_out"];
    let max_ulps = [1u16, 1u16, 0u16];
    for c in &cases {
        let elements = c.rows * c.heads * c.dim;
        let qkv_host = make_qkv(elements, fp16);
        let table_host = make_table(c.tokens, c.rotary);
        let expected = cpu_head_pack_reference(&qkv_host, &table_host, c, fp16);
        let got = run_fused(s, &head_pack, c, &qkv_host, &table_host)?;
        let mut worst = [0u16; 3];
        let mut nz = [0usize; 3];
        for (ti, ((tensor_name, a), b)) in names
            .iter()
            .zip(got.iter())
            .zip(expected.iter())
            .enumerate()
        {
            let mut bad = Vec::new();
            for (i, (&ga, &eb)) in a.iter().zip(b.iter()).enumerate() {
                let ulp = if ti == 2 {
                    u16::from(ga.to_bits() != eb.to_bits())
                } else {
                    ulp_diff(fp16, ga, eb)?
                };
                if ulp > 0 {
                    nz[ti] += 1;
                    worst[ti] = worst[ti].max(ulp);
                }
                if ulp > max_ulps[ti] && bad.len() < 8 {
                    bad.push((i, ulp, ga.to_bits(), eb.to_bits()));
                }
            }
            ensure!(
                bad.is_empty(),
                "C1 CPU-ref FAIL case={} tensor={} max_ulp={} limit={} first={:?}",
                c.label,
                tensor_name,
                worst[ti],
                max_ulps[ti],
                bad
            );
        }
        println!(
            "PASS C1_CPU_REF case={} rows={} tokens={} heads={} dim={} rotary={} max_ulp={:?} nonzero_ulp={:?}",
            c.label, c.rows, c.tokens, c.heads, c.dim, c.rotary, worst, nz
        );
    }
    let prod = &cases[0];
    let elements = prod.rows * prod.heads * prod.dim;
    let qkv_host = make_qkv(elements, fp16);
    let table_host = make_table(prod.tokens, prod.rotary);
    let expected = cpu_head_pack_reference(&qkv_host, &table_host, prod, fp16);
    let mut perturbed = qkv_host;
    let (bad_row, bad_head, bad_d) = (17usize, 5usize, 3usize);
    let src_off = (bad_row * prod.heads + bad_head) * prod.dim + bad_d;
    for j in 0..3 {
        let idx = j * elements + src_off;
        perturbed[idx] = stored_half_round(fp16, stored_half_widen(fp16, perturbed[idx]) + 1.0);
    }
    let got = run_fused(s, &head_pack, prod, &perturbed, &table_host)?;
    let q_range = (bad_row * prod.heads + bad_head) * prod.dim
        ..(bad_row * prod.heads + bad_head + 1) * prod.dim;
    let kv_range = (bad_head * prod.rows + bad_row) * prod.dim
        ..(bad_head * prod.rows + bad_row + 1) * prod.dim;
    let ranges = [&q_range, &kv_range, &kv_range];
    let mut bad_counts = [0usize; 3];
    for (ti, ((tensor_name, a), b)) in names
        .iter()
        .zip(got.iter())
        .zip(expected.iter())
        .enumerate()
    {
        for (i, (&ga, &eb)) in a.iter().zip(b.iter()).enumerate() {
            let ulp = if ti == 2 {
                u16::from(ga.to_bits() != eb.to_bits())
            } else {
                ulp_diff(fp16, ga, eb)?
            };
            if ulp > max_ulps[ti] {
                ensure!(
                    ranges[ti].contains(&i),
                    "C1 negative control FAIL tensor={} spilled outside [{bad_row}, {bad_head}] at idx={i} ulp={ulp}",
                    tensor_name
                );
                bad_counts[ti] += 1;
            }
        }
        ensure!(
            bad_counts[ti] > 0,
            "C1 negative control FAIL tensor={} missed perturbation",
            tensor_name
        );
    }
    println!(
        "PASS C1_NEGATIVE_CONTROL row={} head={} q_exceed={} k_exceed={} v_diff={}",
        bad_row, bad_head, bad_counts[0], bad_counts[1], bad_counts[2]
    );
    Ok(())
}

#[test]
#[ignore = "requires a reserved GPU window"]
fn vae_residual_rms_fusion_matches_parent_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let s = &d.stream;
    let vision = cubin::module(&d.ctx, "vision_ops")?;
    let residual = vision.load_function("scaled_residual_f32")?;
    let rms = vision.load_function("vision_rms_scale_f32")?;
    let fused = vision.load_function("scaled_residual_rms_f32")?;

    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::{CUdevice_attribute as DA, CUfunction_attribute as FA};
        let max_threads_sm = u32::try_from(
            d.ctx
                .attribute(DA::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?,
        )?;
        let local_bytes = fused.get_attribute(FA::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let regs = fused.get_attribute(FA::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
        let smem = fused.get_attribute(FA::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        let active_blocks = fused.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
        let active_warps = active_blocks * 8;
        println!(
            "H3_VAE_RESIDUAL_RMS_OCCUPANCY threads=256 active_blocks={active_blocks} active_warps={active_warps} regs={regs} smem={smem} local={local_bytes}"
        );
        ensure!(
            local_bytes == 0,
            "scaled_residual_rms_f32 spills to local memory ({local_bytes} B)"
        );
        ensure!(
            active_blocks * 256 >= max_threads_sm.min(1536),
            "scaled_residual_rms_f32 occupancy {active_warps} warps/SM below target on max_threads={max_threads_sm}"
        );
    }
    #[cfg(feature = "rocm")]
    {
        let local_bytes = fused.local_size_bytes()?;
        let smem = fused.shared_size_bytes()?;
        let active_blocks = fused.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
        println!(
            "H3_VAE_RESIDUAL_RMS_OCCUPANCY threads=256 active_blocks={active_blocks} smem={smem} local={local_bytes}"
        );
        ensure!(
            local_bytes == 0,
            "scaled_residual_rms_f32 spills to local memory ({local_bytes} B)"
        );
        ensure!(
            active_blocks > 0,
            "scaled_residual_rms_f32 has zero resident blocks"
        );
    }

    let cases = [
        ("video_prod", 50316usize, 2048usize, false),
        ("video_ragged", 17usize, 768usize, false),
        ("image_prod_f32out", 31581usize, 1024usize, true),
        ("image_ragged_f32out", 19usize, 512usize, true),
    ];
    for (label, rows, width, out_f32) in cases {
        let count = rows * width;
        let eps = 1.0e-6f32;
        let x_host: Vec<f32> = (0..count)
            .map(|i| (((i * 29 + 7) % 509) as f32 - 254.0) / 64.0)
            .collect();
        let delta_host: Vec<bf16> = (0..count)
            .map(|i| bf16::from_f32((((i * 43 + 11) % 389) as f32 - 194.0) / 128.0))
            .collect();
        let res_scale_host: Vec<f32> = (0..width)
            .map(|i| 0.25 + ((i * 17) % 61) as f32 / 64.0)
            .collect();
        let norm_scale_host: Vec<f32> = (0..width)
            .map(|i| 0.5 + ((i * 13 + 3) % 47) as f32 / 32.0)
            .collect();

        let x_ref = s.clone_htod(&x_host)?;
        let x_got = s.clone_htod(&x_host)?;
        let delta = s.clone_htod(&delta_host)?;
        let res_scale = s.clone_htod(&res_scale_host)?;
        let norm_scale = s.clone_htod(&norm_scale_host)?;
        let y_f32_ref = s.alloc_zeros::<f32>(if out_f32 { count } else { 1 })?;
        let y_bf16_ref = s.alloc_zeros::<bf16>(if out_f32 { 1 } else { count })?;
        let y_f32_got = s.alloc_zeros::<f32>(if out_f32 { count } else { 1 })?;
        let y_bf16_got = s.alloc_zeros::<bf16>(if out_f32 { 1 } else { count })?;

        let out_f32_ref_ptr = if out_f32 { pointer(&y_f32_ref, s) } else { 0 };
        let out_bf16_ref_ptr = if out_f32 { 0 } else { pointer(&y_bf16_ref, s) };
        let out_f32_got_ptr = if out_f32 { pointer(&y_f32_got, s) } else { 0 };
        let out_bf16_got_ptr = if out_f32 { 0 } else { pointer(&y_bf16_got, s) };
        let width_u = u32::try_from(width)?;
        let count_u = u64::try_from(count)?;
        let row_grid = ops::grid(rows, 256);

        unsafe {
            s.launch_builder(&residual)
                .arg(&pointer(&x_ref, s))
                .arg(&delta)
                .arg(&res_scale)
                .arg(&count_u)
                .arg(&width_u)
                .launch(flat(count))?;
            s.launch_builder(&rms)
                .arg(&pointer(&x_ref, s))
                .arg(&norm_scale)
                .arg(&1u32)
                .arg(&out_f32_ref_ptr)
                .arg(&out_bf16_ref_ptr)
                .arg(&width_u)
                .arg(&eps)
                .launch(row_grid)?;
            s.launch_builder(&fused)
                .arg(&pointer(&x_got, s))
                .arg(&delta)
                .arg(&res_scale)
                .arg(&norm_scale)
                .arg(&out_f32_got_ptr)
                .arg(&out_bf16_got_ptr)
                .arg(&width_u)
                .arg(&eps)
                .launch(row_grid)?;
        }

        let res_ref_h = s.clone_dtoh(&x_ref)?;
        let res_got_h = s.clone_dtoh(&x_got)?;
        let res_diff = res_ref_h
            .iter()
            .zip(&res_got_h)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let out_diff = if out_f32 {
            let a = s.clone_dtoh(&y_f32_ref)?;
            let b = s.clone_dtoh(&y_f32_got)?;
            a.iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        } else {
            let a = s.clone_dtoh(&y_bf16_ref)?;
            let b = s.clone_dtoh(&y_bf16_got)?;
            a.iter()
                .zip(&b)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count()
        };
        ensure!(
            res_diff == 0 && out_diff == 0,
            "scaled_residual_rms_f32 mismatch on {label}: res_diff={res_diff} out_diff={out_diff}"
        );

        if label == "video_ragged" {
            let norm_ref_h = s.clone_dtoh(&y_bf16_ref)?;
            // Control A: perturb delta[row=7, col=13]; assert zero cross-row bleed.
            let (p_row, p_col) = (7usize, 13usize);
            let idx = p_row * width + p_col;
            let mut delta_mut_h = delta_host.clone();
            delta_mut_h[idx] = bf16::from_f32(delta_mut_h[idx].to_f32() + 1.0);
            let delta_mut = s.clone_htod(&delta_mut_h)?;
            let x_mut = s.clone_htod(&x_host)?;
            let y_mut = s.alloc_zeros::<bf16>(count)?;
            unsafe {
                s.launch_builder(&fused)
                    .arg(&pointer(&x_mut, s))
                    .arg(&delta_mut)
                    .arg(&res_scale)
                    .arg(&norm_scale)
                    .arg(&0u64)
                    .arg(&pointer(&y_mut, s))
                    .arg(&width_u)
                    .arg(&eps)
                    .launch(row_grid)?;
            }
            let x_mut_h = s.clone_dtoh(&x_mut)?;
            let y_mut_h = s.clone_dtoh(&y_mut)?;
            let mut res_hit = 0usize;
            let mut res_bleed = 0usize;
            for (i, (a, b)) in res_ref_h.iter().zip(&x_mut_h).enumerate() {
                if a.to_bits() != b.to_bits() {
                    if i == idx {
                        res_hit += 1;
                    } else {
                        res_bleed += 1;
                    }
                }
            }
            let row_range = p_row * width..(p_row + 1) * width;
            let mut norm_hit = 0usize;
            let mut norm_bleed = 0usize;
            for (i, (a, b)) in norm_ref_h.iter().zip(&y_mut_h).enumerate() {
                if a.to_bits() != b.to_bits() {
                    if row_range.contains(&i) {
                        norm_hit += 1;
                    } else {
                        norm_bleed += 1;
                    }
                }
            }
            ensure!(
                res_hit == 1 && res_bleed == 0 && norm_hit > 0 && norm_bleed == 0,
                "delta control failed: res=({res_hit},{res_bleed}) norm=({norm_hit},{norm_bleed})"
            );

            // Control B: perturb norm_scale[col=13]; assert residual unchanged and norm differs only at col=13.
            let mut ns_mut_h = norm_scale_host.clone();
            ns_mut_h[p_col] += 0.5;
            let ns_mut = s.clone_htod(&ns_mut_h)?;
            let x_ns = s.clone_htod(&x_host)?;
            let y_ns = s.alloc_zeros::<bf16>(count)?;
            unsafe {
                s.launch_builder(&fused)
                    .arg(&pointer(&x_ns, s))
                    .arg(&delta)
                    .arg(&res_scale)
                    .arg(&ns_mut)
                    .arg(&0u64)
                    .arg(&pointer(&y_ns, s))
                    .arg(&width_u)
                    .arg(&eps)
                    .launch(row_grid)?;
            }
            let x_ns_h = s.clone_dtoh(&x_ns)?;
            let y_ns_h = s.clone_dtoh(&y_ns)?;
            let ns_res_diff = res_ref_h
                .iter()
                .zip(&x_ns_h)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let mut col_hit = 0usize;
            let mut col_bleed = 0usize;
            for (i, (a, b)) in norm_ref_h.iter().zip(&y_ns_h).enumerate() {
                if a.to_bits() != b.to_bits() {
                    if i % width == p_col {
                        col_hit += 1;
                    } else {
                        col_bleed += 1;
                    }
                }
            }
            ensure!(
                ns_res_diff == 0 && col_hit == rows && col_bleed == 0,
                "norm_scale control failed: res_diff={ns_res_diff} col=({col_hit},{col_bleed})"
            );
            println!(
                "H3_VAE_RESIDUAL_RMS_CONTROLS res_hit={res_hit}/{res_bleed} norm_row_hit={norm_hit}/{norm_bleed} col_hit={col_hit}/{col_bleed}"
            );
        }
        println!(
            "H3_VAE_RESIDUAL_RMS_PARITY case={label} rows={rows} width={width} out_f32={out_f32} res_diff={res_diff} out_diff={out_diff}"
        );
    }
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "HIP GPU; FF_MODEL, video decoder full, split and tail groups"]
fn video_decoder_group_invariance_gpu() -> Result<()> {
    use crate::backend::gpu::models::minimax_h3::Placement;

    crate::test_support::gpu_window("GPU window required")?;
    let model = path("FF_MODEL")?;
    let spec = VaeSpec::read(&model)?;
    let component = model.join("vae");
    let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let tiles = VaeTiles::released(&spec, 768, 1344)?;
    let shape = (
        spec.chunk_latents() + spec.overlap_latents(),
        tiles.height / spec.spatial_ratio,
        tiles.width / spec.spatial_ratio,
    );
    let d = Device::new(0)?;
    let s = &d.stream;
    let cap = VideoDecoder::work_batch_cap(&d, &spec, shape, tiles.count())?;
    ensure!(
        cap == 28 && cap == tiles.count(),
        "RUNNER_FAIL expected 28 tiles"
    );
    let future = TileWork::batch_bytes(&spec, shape, cap, cap)? + decode_bytes(&spec, &tiles)?;
    let mut budget = H3Budget::sample(&d)?;
    let decoder = VideoDecoder::new(
        &d,
        &spec,
        &component,
        &manifest,
        (future, Placement::Derived),
        None,
        &mut budget,
    )?;
    let mut reference = BTreeMap::new();
    let mut defects = 0;
    for batch in [cap, cap / 2, cap / 3] {
        let mut blas = Blas::new(Arc::clone(s))?;
        let mut work = TileWork::new(s, &spec, shape, (batch, cap))?;
        if batch == cap {
            decoder.bind(&mut blas, &work)?;
        } else {
            decoder.bind_groups(&mut blas, &work, cap)?;
        }
        let pixels = work.pixels();
        let mut raw = s.alloc_zeros::<bf16>(batch * pixels)?;
        let words = work.patches * spec.latent_channels;
        for active in [batch, cap % batch].into_iter().filter(|&n| n != 0) {
            let mut input: Vec<_> = (0..active * words)
                .map(|i| bf16::from_f32((((i * 73 + 17) % 65521) as f32 - 32760.0) / 8192.0))
                .collect();
            // Tile 14 starts at row 25,158 in the full group and row 0 in the second half.
            let positions = [0, active - 1, active / 2];
            let selected = &positions[..active.min(3)];
            for &tile in &selected[1..] {
                input.copy_within(..words, tile * words);
            }
            s.memcpy_htod(&input, &mut work.latent)?;
            s.memset_zeros(&mut raw.slice_mut(..active * pixels))?;
            let mut compare = |role: &str, tile: usize, values: Vec<f32>| -> Result<()> {
                ensure!(
                    values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.0),
                    "RUNNER_FAIL invalid {role} at {batch}/{active}/{tile}"
                );
                let bits: Vec<_> = values.into_iter().map(f32::to_bits).collect();
                if batch == cap && tile == 0 {
                    ensure!(reference.insert(role.to_owned(), bits).is_none());
                } else {
                    let expected = reference.get(role).context("missing full-group tap")?;
                    ensure!(expected.len() == bits.len(), "RUNNER_FAIL {role} shape");
                    let diffs = bits.iter().zip(expected).filter(|(a, b)| a != b).count();
                    println!(
                        "VIDEO_GROUP batch={batch} active={active} tile={tile} role={role} diffs={diffs}"
                    );
                    defects += usize::from(diffs != 0);
                }
                Ok(())
            };
            decoder.project_tiles(
                (s, &blas),
                &mut work,
                active,
                (&raw, 0),
                |role, (data, offset, rows, width)| {
                    for &tile in selected {
                        let first = offset + tile * rows * width;
                        let range = first..first + rows * width;
                        let values = match data {
                            DecoderRows::Bf16(x) => s
                                .clone_dtoh(&x.slice(range))?
                                .into_iter()
                                .map(bf16::to_f32)
                                .collect(),
                            DecoderRows::F32(x) => s.clone_dtoh(&x.slice(range))?,
                        };
                        compare(role, tile, values)?;
                    }
                    Ok(())
                },
            )?;
            for &tile in selected {
                let output = s.clone_dtoh(&raw.slice(tile * pixels..(tile + 1) * pixels))?;
                if tile == 0 && active > 2 {
                    let other = s.clone_dtoh(&raw.slice(pixels..2 * pixels))?;
                    ensure!(other != output, "RUNNER_FAIL neighboring tile control");
                }
                compare("raw", tile, output.into_iter().map(bf16::to_f32).collect())?;
            }
        }
    }
    ensure!(
        defects == 0,
        "DEFECT video decoder group mismatches {defects}"
    );
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "HIP GPU; FF_MODEL, video VAE pitched FFN down + 2D-staged norm parity"]
fn video_vae_pad_invariance_gpu() -> Result<()> {
    use crate::backend::gpu::models::minimax_h3::Placement;
    use crate::backend::gpu::models::minimax_h3::vae::TilePad;

    crate::test_support::gpu_window("GPU window required")?;
    let model = path("FF_MODEL")?;
    let spec = VaeSpec::read(&model)?;
    let component = model.join("vae");
    let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let tiles = VaeTiles::released(&spec, 768, 1344)?;
    let shape = (
        spec.chunk_latents() + spec.overlap_latents(),
        tiles.height / spec.spatial_ratio,
        tiles.width / spec.spatial_ratio,
    );
    let d = Device::new(0)?;
    let s = &d.stream;
    let cap = VideoDecoder::work_batch_cap(&d, &spec, shape, tiles.count())?;
    ensure!(
        cap == 28 && cap == tiles.count(),
        "RUNNER_FAIL expected 28 tiles"
    );
    let pad_both = TilePad {
        ffn_down: true,
        norm_2d: true,
    };
    let future = TileWork::charged_bytes(&spec, shape, cap, cap, 1, 0, pad_both)?
        + decode_bytes(&spec, &tiles)?;
    let mut budget = H3Budget::sample(&d)?;
    let decoder = VideoDecoder::new(
        &d,
        &spec,
        &component,
        &manifest,
        (future, Placement::Derived),
        None,
        &mut budget,
    )?;
    let blas_probe = Blas::new(Arc::clone(s))?;
    if s.context().architecture() == "gfx1151" {
        let (can_dim, can_ffn) = TilePad::eligibility(&blas_probe, &spec, shape)?;
        ensure!(
            can_dim && can_ffn,
            "RUNNER_FAIL gfx1151 must support biased 4K row pad"
        );
        let mut work_budget = H3Budget::sample(&d)?;
        let derived = decoder.work(
            &d,
            &blas_probe,
            &tiles,
            (
                spec.chunk_latents() + spec.overlap_latents(),
                768 / spec.spatial_ratio,
                1344 / spec.spatial_ratio,
            ),
            &mut work_budget,
        )?;
        ensure!(
            derived.pad == pad_both,
            "DEFECT gfx1151 video decoder did not enable both pads: {:?}",
            derived.pad
        );
        #[cfg(feature = "rocm")]
        {
            let tokens = shape.0 * shape.1 * shape.2 + spec.registers + 1;
            let blas_lib = Blas::new(Arc::clone(s))?;
            for (output, input) in [
                (spec.dim, spec.dim),
                (2 * spec.ffn, spec.dim),
                (spec.dim, spec.ffn),
            ] {
                blas_lib.force_invariant_library_for_test(
                    tokens,
                    output,
                    input,
                    LinearBiasMode::BeforeOutputRound,
                );
            }
            let mut lib_budget = H3Budget::sample(&d)?;
            let lib_work = decoder.work(
                &d,
                &blas_lib,
                &tiles,
                (
                    spec.chunk_latents() + spec.overlap_latents(),
                    768 / spec.spatial_ratio,
                    1344 / spec.spatial_ratio,
                ),
                &mut lib_budget,
            )?;
            ensure!(
                lib_work.pad == TilePad::NONE,
                "DEFECT library row families must disable video VAE pad: {:?}",
                lib_work.pad
            );
            let blas_partial = Blas::new(Arc::clone(s))?;
            blas_partial.force_invariant_library_for_test(
                tokens,
                2 * spec.ffn,
                spec.dim,
                LinearBiasMode::BeforeOutputRound,
            );
            let mut partial_budget = H3Budget::sample(&d)?;
            let partial_work = decoder.work(
                &d,
                &blas_partial,
                &tiles,
                (
                    spec.chunk_latents() + spec.overlap_latents(),
                    768 / spec.spatial_ratio,
                    1344 / spec.spatial_ratio,
                ),
                &mut partial_budget,
            )?;
            ensure!(
                !partial_work.pad.norm_2d && partial_work.pad.ffn_down,
                "DEFECT ff_in library row family must disable norm_2d only: {:?}",
                partial_work.pad
            );
        }
    }
    let mut reference = BTreeMap::new();
    let mut defects = 0;
    let cases = [
        ("unpadded_b28", cap, TilePad::NONE),
        ("padded_b28", cap, pad_both),
        ("padded_b14", cap / 2, pad_both),
    ];
    for (label, batch, pad) in cases {
        let mut blas = Blas::new(Arc::clone(s))?;
        let mut work = TileWork::with_output(s, &spec, shape, (batch, cap), (3, 0), pad)?;
        if batch == cap {
            decoder.bind(&mut blas, &work)?;
        } else {
            decoder.bind_groups(&mut blas, &work, cap)?;
        }
        let pixels = work.pixels();
        let mut raw = s.alloc_zeros::<bf16>(batch * pixels)?;
        let words = work.patches * spec.latent_channels;
        let mut input: Vec<_> = (0..batch * words)
            .map(|i| bf16::from_f32((((i * 73 + 17) % 65521) as f32 - 32760.0) / 8192.0))
            .collect();
        let positions = [0, batch - 1, batch / 2];
        for &tile in &positions[1..] {
            input.copy_within(..words, tile * words);
        }
        s.memcpy_htod(&input, &mut work.latent)?;
        s.memset_zeros(&mut raw)?;
        let mut compare = |role: &str, tile: usize, values: Vec<f32>| -> Result<()> {
            ensure!(
                values.iter().all(|v| v.is_finite()) && values.iter().any(|&v| v != 0.0),
                "RUNNER_FAIL invalid {role} at {label}/{tile}"
            );
            let bits: Vec<_> = values.into_iter().map(f32::to_bits).collect();
            if pad == TilePad::NONE && tile == 0 {
                ensure!(reference.insert(role.to_owned(), bits).is_none());
            } else {
                let expected = reference.get(role).context("missing unpadded tap")?;
                ensure!(expected.len() == bits.len(), "RUNNER_FAIL {role} shape");
                let diffs = bits.iter().zip(expected).filter(|(a, b)| a != b).count();
                println!("VIDEO_PAD case={label} tile={tile} role={role} diffs={diffs}");
                defects += usize::from(diffs != 0);
            }
            Ok(())
        };
        decoder.project_tiles(
            (s, &blas),
            &mut work,
            batch,
            (&raw, 0),
            |role, (data, offset, rows, width)| {
                for &tile in &positions {
                    let first = offset + tile * rows * width;
                    let range = first..first + rows * width;
                    let values = match data {
                        DecoderRows::Bf16(x) => s
                            .clone_dtoh(&x.slice(range))?
                            .into_iter()
                            .map(bf16::to_f32)
                            .collect(),
                        DecoderRows::F32(x) => s.clone_dtoh(&x.slice(range))?,
                    };
                    compare(role, tile, values)?;
                }
                Ok(())
            },
        )?;
        for &tile in &positions {
            let output = s.clone_dtoh(&raw.slice(tile * pixels..(tile + 1) * pixels))?;
            compare("raw", tile, output.into_iter().map(bf16::to_f32).collect())?;
        }
        if label == "padded_b28" {
            let rows = batch * work.tokens;
            let f = spec.ffn;
            let bad = rows_view(&work.gated, s, 0, rows, f, f + 64)?;
            let out = rows_view(&work.o, s, 0, rows, spec.dim, spec.dim)?;
            ensure!(
                decoder.blocks[0].ff_out.apply(&blas, bad, out).is_err(),
                "DEFECT linear_biased accepted non-128 pitch"
            );
            let good_y = s.alloc_zeros::<bf16>(rows * spec.dim)?;
            let wrong_y = s.alloc_zeros::<bf16>(rows * spec.dim)?;
            decoder.blocks[0].ff_out.apply(
                &blas,
                rows_view(&work.gated, s, 0, rows, f, f + 128)?,
                rows_view(&good_y, s, 0, rows, spec.dim, spec.dim)?,
            )?;
            decoder.blocks[0].ff_out.apply(
                &blas,
                rows_view(&work.gated, s, 0, rows, f, f)?,
                rows_view(&wrong_y, s, 0, rows, spec.dim, spec.dim)?,
            )?;
            ensure!(
                s.clone_dtoh(&good_y)? != s.clone_dtoh(&wrong_y)?,
                "RUNNER_FAIL wrong-pitch negative control matched"
            );
            println!("VIDEO_PAD_NEG_CTRL bad_pitch_rejected=true wrong_pitch_detected=true");
        }
    }
    ensure!(defects == 0, "DEFECT video VAE pad mismatches {defects}");
    Ok(())
}

#[test]
#[ignore = "GPU; FF_MODEL, Derived vs Streamed full video decoder block parity over one and two visits"]
fn video_decoder_streamed_matches_derived_gpu() -> Result<()> {
    let model = path("FF_MODEL")?;
    let spec = VaeSpec::read(&model)?;
    let component = model.join("vae");
    let manifest = MappedCheckpoint::open_component(&component, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let shape = (
        spec.chunk_latents() + spec.overlap_latents(),
        VAE_TILE / spec.spatial_ratio,
        VAE_TILE / spec.spatial_ratio,
    );
    let count = spec.latent_channels * shape.0 * shape.1 * shape.2;
    let mut input_host: Vec<_> = (0..count)
        .map(|i| bf16::from_f32((((i * 73 + 17) % 65521) as f32 - 32760.0) / 8192.0))
        .collect();
    let runtime = std::env::temp_dir().join(format!("ff-video-streamed-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let d = Device::new(0)?;
        let s = &d.stream;
        let ops = Ops::new(&d.ctx)?;
        if d.info.arch.fp16_stored_half() {
            crate::format::tensors::bf16_table_to_runtime_half("video_latent", &mut input_host)?;
        }
        let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &d,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "BF16 video full tile".into())),
        )?;
        // One decode of one full tile of `input` with `decoder`: the latent rows go up, every block
        // runs once and the raw tile comes back.
        let decode = |decoder: &VideoDecoder,
                      blas: &mut Blas,
                      work: &mut TileWork,
                      input: &[bf16]|
         -> Result<Vec<bf16>> {
            let input = s.clone_htod(input)?;
            let raw = s.alloc_zeros::<bf16>(work.pixels())?;
            decoder.tile(
                s,
                blas,
                work,
                &LatentVideo {
                    data: &input,
                    frames: shape.0,
                    height: shape.1,
                    width: shape.2,
                },
                (&[(0, 0)], 0),
                (&raw, 0),
            )?;
            let out = s.clone_dtoh(&raw)?;
            drop((raw, input));
            s.synchronize()?;
            Ok(out)
        };
        let streamed_decoder = || -> Result<VideoDecoder> {
            let future = TileWork::bytes(&spec, shape) + (1 << 30);
            let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&d)?;
            VideoDecoder::new(
                &d,
                &spec,
                &component,
                &manifest,
                (
                    future,
                    crate::backend::gpu::models::minimax_h3::Placement::Streamed,
                ),
                None,
                &mut budget,
            )
        };
        let derived = |blas: &mut Blas, input: &[bf16]| -> Result<Vec<bf16>> {
            let future = TileWork::bytes(&spec, shape) + (1 << 30);
            let mut budget = crate::backend::gpu::models::minimax_h3::H3Budget::sample(&d)?;
            let decoder = VideoDecoder::new(
                &d,
                &spec,
                &component,
                &manifest,
                (
                    future,
                    crate::backend::gpu::models::minimax_h3::Placement::Derived,
                ),
                None,
                &mut budget,
            )?;
            let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
            decoder.bind(blas, &work)?;
            let out = decode(&decoder, blas, &mut work, input)?;
            drop((work, decoder));
            s.synchronize()?;
            Ok(out)
        };
        let differing = |got: &[bf16], want: &[bf16]| -> usize {
            got.iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        };
        // One decoder a placement, the same latent.
        let reference = derived(&mut blas, &input_host)?;
        let once = streamed_decoder()?;
        {
            let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
            once.bind(&mut blas, &work)?;
            let out = decode(&once, &mut blas, &mut work, &input_host)?;
            drop((work, once));
            s.synchronize()?;
            let differing = differing(&out, &reference);
            println!(
                "VIDEO_DERIVED_VS_STREAMED_FULL_TILE len={} differing={differing}",
                out.len()
            );
            ensure!(
                differing == 0,
                "DEFECT Derived vs Streamed full-block parity mismatch: {differing} differing bits"
            );
        }
        // One streamed decoder over two visits of its slots: every block is demanded again after the
        // first visit released it, and the second visit decodes another latent.
        let mut second_host: Vec<_> = (0..count)
            .map(|i| bf16::from_f32((((i * 61 + 5) % 65521) as f32 - 32760.0) / 4096.0))
            .collect();
        if d.info.arch.fp16_stored_half() {
            crate::format::tensors::bf16_table_to_runtime_half("video_latent", &mut second_host)?;
        }
        let reference_second = derived(&mut blas, &second_host)?;
        let two_visits = streamed_decoder()?;
        {
            let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
            two_visits.bind(&mut blas, &work)?;
            let first = decode(&two_visits, &mut blas, &mut work, &input_host)?;
            let second = decode(&two_visits, &mut blas, &mut work, &second_host)?;
            drop((work, two_visits));
            s.synchronize()?;
            for (visit, (got, want)) in
                [(1, (&first, &reference)), (2, (&second, &reference_second))]
            {
                let differing = differing(got, want);
                println!(
                    "VIDEO_STREAMED_TWO_VISITS visit={visit} len={} differing={differing}",
                    got.len()
                );
                ensure!(
                    differing == 0,
                    "DEFECT streamed video decoder visit {visit} differs from Derived: {differing} differing bits"
                );
            }
        }
        // Control: block 0 reads the content of block 1, the other slot of a disk supply or the other
        // pinned window, through its own bound addresses. The output must differ from the derived one.
        let mut control = streamed_decoder()?;
        {
            let (first, rest) = control.blocks.split_at_mut(1);
            let (bound, other) = (&mut first[0], &rest[0]);
            let mut tensors = 0usize;
            for (to, from) in [
                (&mut bound.q, &other.q),
                (&mut bound.k, &other.k),
                (&mut bound.v, &other.v),
                (&mut bound.out, &other.out),
                (&mut bound.ff_in, &other.ff_in),
                (&mut bound.ff_out, &other.ff_out),
            ] {
                ensure!(
                    to.weight.ptr != from.weight.ptr && to.bias.ptr != from.bias.ptr,
                    "control needs block 0 and block 1 in different places"
                );
                to.weight.ptr = from.weight.ptr;
                to.bias.ptr = from.bias.ptr;
                tensors += 2;
            }
            println!("VIDEO_OTHER_SLOT_CONTROL tensors={tensors}");
        }
        {
            let mut work = TileWork::new(s, &spec, shape, (1, 1))?;
            control.bind(&mut blas, &work)?;
            let out = decode(&control, &mut blas, &mut work, &input_host)?;
            drop((work, control));
            s.synchronize()?;
            let differing = differing(&out, &reference);
            println!(
                "VIDEO_OTHER_SLOT_CONTROL len={} differing={differing}",
                out.len()
            );
            ensure!(
                differing > 0,
                "DEFECT block 0 reading block 1's content gave the derived output"
            );
        }
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn vae_swiglu_down_image_matches_biased_down_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let d = Device::new(0)?;
    let arch = &d.info.arch;
    let crate::backend::setup::DeviceArchitecture::Cuda(sm) = arch else {
        anyhow::bail!("vae_swiglu_down requires cuda sm >= 80, got {arch}");
    };
    ensure!(
        *sm >= 80,
        "vae_swiglu_down requires cuda sm >= 80, got {sm}"
    );
    let act = cubin::module(&d.ctx, "act")?;
    let swiglu = act.load_function("silu_mul")?;
    let runtime = std::env::temp_dir().join(format!(
        "ff-vae-swiglu-down-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|stamp| stamp.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let ops = Ops::new(&d.ctx)?;
        let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &d,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "BF16 vae swiglu down".into())),
        )?;
        let fixture = vae_down_fixture(&d.stream)?;
        ensure!(fixture.storage.len() == 4, "vae_swiglu_down fixture");
        let upload = |count: usize| -> Result<CudaSlice<bf16>> {
            let host: Vec<bf16> = (0..count).map(vae_down_pattern).collect();
            Ok(d.stream.clone_htod(&host)?)
        };
        let (dim, ffn) = (1024usize, 4096usize);
        let gate_width = ffn * 2;
        let ff_in_w = upload(gate_width * dim)?;
        let ff_in_b = upload(gate_width)?;
        let ff_out_w = upload(dim * ffn)?;
        let ff_out_b = upload(dim)?;
        let image = VaeDownWeights {
            ff_in_w: vae_down_matrix(&d.stream, &ff_in_w, gate_width, dim)?,
            ff_in_b: view(&ff_in_b, &d.stream, 0, [u32::try_from(gate_width)?], [1])?,
            ff_out_w: vae_down_matrix(&d.stream, &ff_out_w, dim, ffn)?,
            ff_out_b: view(&ff_out_b, &d.stream, 0, [u32::try_from(dim)?], [1])?,
        };
        type Gate =
            fn(&mut Blas, &CudaFunction, &VaeDownWeights, usize, bool) -> Result<VaeDownGate>;
        let cases: [(&str, &VaeDownWeights, Gate, usize, bool, &str); 4] = [
            (
                "vae_swiglu_down",
                &fixture.weights,
                vae_swiglu_down_gate,
                VAE_SWIGLU_DOWN_TAIL_ROWS,
                false,
                "skip-round",
            ),
            (
                "vae_swiglu_down",
                &fixture.weights,
                vae_swiglu_down_gate,
                VAE_SWIGLU_DOWN_FULL_ROWS,
                true,
                "skip-round",
            ),
            (
                "vae_swiglu_down_image",
                &image,
                vae_down_sibling_gate,
                261,
                false,
                "zero-weight",
            ),
            (
                "vae_swiglu_down_image",
                &image,
                vae_down_sibling_gate,
                64,
                true,
                "zero-weight",
            ),
        ];
        for (label, weights, gate, rows, control, control_kind) in cases {
            let scored = gate(&mut blas, &swiglu, weights, rows, control)?;
            vae_down_accept_fp64(&scored, rows, label)?;
            if control {
                let diffs = scored
                    .control_diffs
                    .with_context(|| format!("{label} {control_kind} control missing"))?;
                ensure!(
                    diffs > 0,
                    "{label} {control_kind} control matched the biased down output"
                );
            }
        }
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn vae_down_fixture(s: &Arc<CudaStream>) -> Result<VaeDownFixture> {
    let upload = |count: usize| -> Result<CudaSlice<bf16>> {
        let host: Vec<bf16> = (0..count).map(vae_down_pattern).collect();
        Ok(s.clone_htod(&host)?)
    };
    let ff_in_w = upload(VAE_SWIGLU_DOWN_GATE * VAE_SWIGLU_DOWN_DIM)?;
    let ff_in_b = upload(VAE_SWIGLU_DOWN_GATE)?;
    let ff_out_w = upload(VAE_SWIGLU_DOWN_DIM * VAE_SWIGLU_DOWN_FFN)?;
    let ff_out_b = upload(VAE_SWIGLU_DOWN_DIM)?;
    let weights = VaeDownWeights {
        ff_in_w: vae_down_matrix(s, &ff_in_w, VAE_SWIGLU_DOWN_GATE, VAE_SWIGLU_DOWN_DIM)?,
        ff_in_b: view(&ff_in_b, s, 0, [u32::try_from(VAE_SWIGLU_DOWN_GATE)?], [1])?,
        ff_out_w: vae_down_matrix(s, &ff_out_w, VAE_SWIGLU_DOWN_DIM, VAE_SWIGLU_DOWN_FFN)?,
        ff_out_b: view(&ff_out_b, s, 0, [u32::try_from(VAE_SWIGLU_DOWN_DIM)?], [1])?,
    };
    Ok(VaeDownFixture {
        storage: vec![ff_in_w, ff_in_b, ff_out_w, ff_out_b],
        weights,
    })
}

#[cfg(feature = "cuda")]
#[test]
fn vae_down_nearest_bf16_round_bits() {
    assert_eq!(vae_down_nearest_bf16(1.0), 0x3f80);
    assert_eq!(vae_down_nearest_bf16(1.0 + 0.5 / 128.0), 0x3f80);
    let lo = bf16::from_bits(0x3f81).to_f64();
    let hi = bf16::from_bits(0x3f82).to_f64();
    assert_eq!(vae_down_nearest_bf16((lo + hi) / 2.0), 0x3f82);
    // Bits 0..31 of the f64 are dropped before the bf16 round.
    assert_eq!(
        vae_down_nearest_bf16(f64::from_bits((1023u64 << 52) | (1u64 << 44) | 1)),
        0x3f80
    );
    assert_eq!(vae_down_bf16_ulp_between(0x3f80, 0x3f81), 1);
    assert_eq!(vae_down_bf16_ulp_between(0x8001, 0x0001), 2);
}

// Pattern values are in [-2, 2].
#[cfg(feature = "cuda")]
fn vae_f16_pattern_bits(i: usize) -> u16 {
    let mag = (((i.wrapping_mul(17).wrapping_add(5)) % 257) as i32 - 128) as f32 / 64.0;
    half::f16::from_f32(mag).to_bits()
}

#[cfg(feature = "cuda")]
fn vae_f16_ulp_between(a: u16, b: u16) -> u32 {
    fn ord(h: u16) -> i32 {
        let mag = (h & 0x7fff) as i32;
        if (h & 0x8000) != 0 { -mag } else { mag }
    }
    ord(a).abs_diff(ord(b))
}

#[cfg(feature = "cuda")]
fn vae_f16_mode3_bits(g: u16, u: u16) -> u16 {
    let gv = f32::from(half::f16::from_bits(g));
    let uv = f32::from(half::f16::from_bits(u));
    let silu = uv / (1.0 + (-uv).exp());
    let silu_r = f32::from(half::f16::from_f32(silu));
    half::f16::from_f32(silu_r * gv).to_bits()
}

#[cfg(feature = "cuda")]
fn vae_f16_mode3_single_bits(g: u16, u: u16) -> u16 {
    let gv = f32::from(half::f16::from_bits(g));
    let uv = f32::from(half::f16::from_bits(u));
    let silu = uv / (1.0 + (-uv).exp());
    half::f16::from_f32(silu * gv).to_bits()
}

#[cfg(feature = "cuda")]
fn vae_f16_skip_pair() -> (u16, u16) {
    (0x3f00, 0x39ea)
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Default)]
struct VaeF16Score {
    max_ulp: u32,
    ulp_gt1: usize,
    nonfinite: usize,
}

#[cfg(feature = "cuda")]
impl VaeF16Score {
    fn observe(&mut self, got: u16, oracle: u16) {
        let left = half::f16::from_bits(got);
        let right = half::f16::from_bits(oracle);
        if !left.is_finite() || !right.is_finite() {
            self.nonfinite += 1;
        }
        let ulp = vae_f16_ulp_between(got, oracle);
        self.max_ulp = self.max_ulp.max(ulp);
        if ulp > 1 {
            self.ulp_gt1 += 1;
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            max_ulp: self.max_ulp.max(other.max_ulp),
            ulp_gt1: self.ulp_gt1 + other.ulp_gt1,
            nonfinite: self.nonfinite + other.nonfinite,
        }
    }
}

#[cfg(feature = "cuda")]
fn vae_f16_score(
    gu: &[bf16],
    weight: &[bf16],
    bias: &[bf16],
    y: &[bf16],
    rows: usize,
    n: usize,
    k: usize,
) -> Result<VaeF16Score> {
    ensure!(
        gu.len() == rows * 2 * k && weight.len() == n * k && bias.len() == n && y.len() == rows * n,
        "vae f16 fp64 shape"
    );
    let threads = std::thread::available_parallelism()
        .map(|count| count.get().clamp(1, 8))
        .unwrap_or(1);
    let mut parts = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(threads);
        for t in 0..threads {
            let r0 = rows * t / threads;
            let r1 = rows * (t + 1) / threads;
            joins.push(scope.spawn(move || {
                let mut score = VaeF16Score::default();
                let mut act = vec![0u16; k];
                for row in r0..r1 {
                    let base = row * 2 * k;
                    for i in 0..k {
                        act[i] =
                            vae_f16_mode3_bits(gu[base + i].to_bits(), gu[base + k + i].to_bits());
                    }
                    for col in 0..n {
                        let mut acc = f64::from(half::f16::from_bits(bias[col].to_bits()));
                        let w = &weight[col * k..(col + 1) * k];
                        for (term, coeff) in act.iter().zip(w) {
                            acc += f64::from(half::f16::from_bits(*term))
                                * f64::from(half::f16::from_bits(coeff.to_bits()));
                        }
                        score.observe(
                            y[row * n + col].to_bits(),
                            half::f16::from_f64(acc).to_bits(),
                        );
                    }
                }
                score
            }));
        }
        for join in joins {
            parts.push(join.join().expect("vae f16 fp64 row"));
        }
    });
    Ok(parts
        .into_iter()
        .fold(VaeF16Score::default(), VaeF16Score::merge))
}

#[cfg(feature = "cuda")]
fn vae_f16_accept(score: VaeF16Score, rows: usize, n: usize, k: usize) -> Result<()> {
    println!(
        "H3_VAE_SWIGLU_DOWN_F16 rows={rows} n={n} k={k} kernel_max_ulp={} kernel_ulp_gt1={} nonfinite={}",
        score.max_ulp, score.ulp_gt1, score.nonfinite
    );
    ensure!(
        score.nonfinite == 0 && score.max_ulp <= VAE_DOWN_FP64_MAX_FP16_ULP && score.ulp_gt1 == 0,
        "vae f16 fp64 rows={rows} kernel_max_ulp={} kernel_ulp_gt1={} nonfinite={}",
        score.max_ulp,
        score.ulp_gt1,
        score.nonfinite
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn vae_f16_pattern_case(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    rows: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    let gu: Vec<bf16> = (0..rows * 2 * k)
        .map(|i| bf16::from_bits(vae_f16_pattern_bits(i)))
        .collect();
    let weight: Vec<bf16> = (0..n * k)
        .map(|i| bf16::from_bits(vae_f16_pattern_bits(i.wrapping_add(1))))
        .collect();
    let bias: Vec<bf16> = (0..n)
        .map(|i| bf16::from_bits(vae_f16_pattern_bits(i.wrapping_add(3))))
        .collect();
    let y = super::super::vae_f16_unfused(blas, swiglu, rows, n, k, (&gu, &weight, &bias))?;
    vae_f16_accept(
        vae_f16_score(&gu, &weight, &bias, &y, rows, n, k)?,
        rows,
        n,
        k,
    )
}

#[cfg(feature = "cuda")]
fn vae_f16_filled(count: usize, bits: u16) -> Vec<bf16> {
    vec![bf16::from_bits(bits); count]
}

#[cfg(feature = "cuda")]
fn vae_f16_pair_gu(k: usize, g: u16, u: u16) -> Vec<bf16> {
    let mut gu = vae_f16_filled(2 * k, 0);
    gu[0] = bf16::from_bits(g);
    gu[k] = bf16::from_bits(u);
    gu
}

#[cfg(feature = "cuda")]
fn vae_f16_one_weight(n: usize, k: usize, term: u16) -> Vec<bf16> {
    let mut weight = vae_f16_filled(n * k, 0);
    weight[0] = bf16::from_bits(term);
    weight
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn vae_swiglu_down_image_f16_matches_fp64_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let d = Device::new(0)?;
    let arch = &d.info.arch;
    let crate::backend::setup::DeviceArchitecture::Cuda(75) = arch else {
        anyhow::bail!("vae f16 unfused requires cuda sm 75, got {arch}");
    };
    let act = cubin::module(&d.ctx, "act")?;
    let swiglu = act.load_function("silu_mul")?;
    let runtime = std::env::temp_dir().join(format!(
        "ff-vae-swiglu-down-f16-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|stamp| stamp.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let ops = Ops::new(&d.ctx)?;
        let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &d,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "FP16 vae swiglu down".into())),
        )?;
        let (g, u) = vae_f16_skip_pair();
        let single = vae_f16_mode3_single_bits(g, u);
        let k = 8192usize;
        let n = 2048usize;
        let gu = vae_f16_pair_gu(k, g, u);
        let weight = vae_f16_one_weight(n, k, 0x3c00);
        let bias = vae_f16_filled(n, 0);
        let y = super::super::vae_f16_unfused(&mut blas, &swiglu, 1, n, k, (&gu, &weight, &bias))?;
        vae_f16_accept(vae_f16_score(&gu, &weight, &bias, &y, 1, n, k)?, 1, n, k)?;
        let diffs = y
            .iter()
            .enumerate()
            .filter(|(i, got)| {
                let expect = if *i == 0 { single } else { 0 };
                got.to_bits() != expect
            })
            .count();
        println!("H3_VAE_SWIGLU_DOWN_F16 control=skip_round rows=1 diffs={diffs} FAIL_AS_REQUIRED");
        ensure!(
            diffs > 0,
            "vae f16 skip-round matched the single-round output"
        );
        for (rows, n, k) in [
            (1797usize, 2048usize, 8192usize),
            (5391, 2048, 8192),
            (64, 1024, 4096),
            (261, 1024, 4096),
        ] {
            vae_f16_pattern_case(&mut blas, &swiglu, rows, n, k)?;
        }
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

/// Products are integers in `-4..4`. Each output sums at most `9 * 128 * 4 = 4608` of them, below `2^24`.
const ENCODER_TAP_MAX_ABS: f32 = 0.0;

fn encoder_tap_reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    if i < 0 {
        (-i) as usize
    } else if i >= n {
        (2 * (n - 1) - i) as usize
    } else {
        i as usize
    }
}

fn encoder_tap_activation(y: usize, x: usize, c: usize) -> f32 {
    ((y * 3 + x * 5 + c * 7) % 5) as f32
}

fn encoder_tap_weight(j: usize, o: usize, c: usize) -> f32 {
    ((j * 2 + o * 3 + c) % 3) as f32 - 1.0
}

fn encoder_tap_conv(
    x: &[f32],
    weight: &[f32],
    (height, width, input, out, stride): (usize, usize, usize, usize, usize),
    reflect: bool,
) -> Vec<f32> {
    let out_h = output_extent(height, 3, stride);
    let out_w = output_extent(width, 3, stride);
    let pad = if stride == 1 { 1isize } else { 0 };
    let mut y = vec![0f32; out_h * out_w * out];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(out_h.max(1));
    let rows = out_h.div_ceil(workers);
    std::thread::scope(|scope| {
        for (band, dest) in y.chunks_mut(rows * out_w * out).enumerate() {
            let row0 = band * rows;
            scope.spawn(move || {
                let nrows = dest.len() / (out_w * out);
                for local in 0..nrows {
                    let oy = row0 + local;
                    for ox in 0..out_w {
                        for o in 0..out {
                            let mut acc = 0f64;
                            for ky in 0..3usize {
                                for kx in 0..3usize {
                                    let iy0 = oy as isize * stride as isize + ky as isize - pad;
                                    let ix0 = ox as isize * stride as isize + kx as isize - pad;
                                    let sample = if reflect {
                                        Some((
                                            encoder_tap_reflect(iy0, height),
                                            encoder_tap_reflect(ix0, width),
                                        ))
                                    } else if iy0 < 0
                                        || ix0 < 0
                                        || iy0 >= height as isize
                                        || ix0 >= width as isize
                                    {
                                        None
                                    } else {
                                        Some((iy0 as usize, ix0 as usize))
                                    };
                                    let Some((iy, ix)) = sample else {
                                        continue;
                                    };
                                    let j = ky * 3 + kx;
                                    for c in 0..input {
                                        let a = x[(iy * width + ix) * input + c] as f64;
                                        let wt = weight[(o * input + c) * 9 + j] as f64;
                                        acc += a * wt;
                                    }
                                }
                            }
                            dest[(local * out_w + ox) * out + o] = acc as f32;
                        }
                    }
                }
            });
        }
    });
    y
}

#[test]
fn encoder_tap_geometry_matches_the_reflect_pad() -> Result<()> {
    let (out, input) = (4usize, 3usize);
    let mut sliced = vec![0f32; out * input * 9];
    for o in 0..out {
        for c in 0..input {
            for j in 0..9 {
                sliced[(o * input + c) * 9 + j] = encoder_tap_weight(j, o, c);
            }
        }
    }
    let packed = pack_spatial_taps(&sliced, out, input, 3)?;
    for o in 0..out {
        for c in 0..input {
            for j in 0..9 {
                assert_eq!(
                    packed[(j * out + o) * input + c],
                    sliced[(o * input + c) * 9 + j]
                );
            }
        }
    }
    assert_eq!((out * input * std::mem::size_of::<f32>()) % 16, 0);
    let (w, c) = (256usize, 128usize);
    assert_eq!((w + 2) * c - w * c, 2 * c);
    let ox = 3usize;
    assert_eq!(((ox + 1) * 2 - ox * 2) * c, 2 * c);
    assert_eq!((w / 2 + 1) * c - (w / 2) * c, c);
    assert_eq!(tap_pad_elements(1, w, c, w)?, 258 * 258 * c);
    assert_eq!(tap_pad_elements(2, w, c, w / 2)?, 4 * 129 * 129 * c);
    assert_eq!(tap_pad_elements(1, w, c, w)?, 8_520_192);
    assert_eq!(tap_pad_elements(1, w, c, w)? * 4, 34_080_768);
    assert_eq!(
        tap_pad_elements(1, w, c, w)?,
        tap_pad_elements(2, w, c, w / 2)?
    );
    assert_eq!(
        tap_chunk_rows(tap_pad_elements(1, w, c, w)?, 1, w, c, w)?,
        w
    );
    assert_eq!(
        tap_chunk_rows(tap_pad_elements(2, w, c, w / 2)?, 2, w, c, w / 2)?,
        w / 2
    );
    let one = tap_pad_elements(1, 7, 3, 1)?;
    assert_eq!(tap_chunk_rows(one, 1, 7, 3, 5)?, 1);
    assert!(tap_chunk_rows(one - 1, 1, 7, 3, 5).is_err());
    assert_eq!(
        tap_chunk_rows(tap_pad_elements(1, 7, 3, 5)?, 1, 7, 3, 5)?,
        5
    );
    assert_eq!(
        tap_chunk_rows(tap_pad_elements(2, w, c, 1)?, 2, w, c, w / 2)?,
        1
    );
    assert_eq!(output_extent(7, 3, 2), 3);
    assert_eq!(2 / 2 + output_extent(7, 3, 2), 7 / 2 + 1);
    assert_eq!(output_extent(5, 3, 2), 2);
    assert_eq!(2 / 2 + output_extent(5, 3, 2), 5 / 2 + 1);
    assert_eq!(output_extent(2, 3, 2), 1);
    assert_eq!(output_extent(1, 3, 2), 0);
    assert_eq!(output_extent(0, 3, 2), 0);
    assert_eq!(encoder_tap_reflect(-1, 7), 1);
    assert_eq!(encoder_tap_reflect(-1, 5), 1);
    assert_eq!(encoder_tap_reflect(256, 256), 254);
    assert_eq!(encoder_tap_reflect(257, 256), 253);
    assert_eq!(encoder_tap_reflect(4, 5), 4);
    assert_eq!(encoder_tap_reflect(5, 5), 3);
    let (ky, kx) = (0usize, 1usize);
    let border = (ky * (7 + 2) + kx) * 3 * std::mem::size_of::<f32>();
    assert_eq!(border % 4, 0);
    assert_eq!(border % 16, 12);
    let (h, width, channels, outputs) = (5usize, 7usize, 3usize, 4usize);
    let x: Vec<f32> = (0..h * width * channels)
        .map(|i| {
            let c = i % channels;
            let p = i / channels;
            encoder_tap_activation(p / width, p % width, c)
        })
        .collect();
    let weight: Vec<f32> = (0..outputs * channels * 9)
        .map(|i| {
            let j = i % 9;
            let oc = i / 9;
            encoder_tap_weight(j, oc / channels, oc % channels)
        })
        .collect();
    let reflected = encoder_tap_conv(&x, &weight, (h, width, channels, outputs, 1), true);
    let zeroed = encoder_tap_conv(&x, &weight, (h, width, channels, outputs, 1), false);
    assert_ne!(reflected[0].to_bits(), zeroed[0].to_bits());
    assert_ne!(reflected, zeroed);
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn encoder_tap_conv_matches_f64_reflect_oracle_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-encoder-tap-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = (|| {
        let blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "encoder taps".into())),
        )?;
        ensure!(
            std::sync::Arc::ptr_eq(s, blas.stream()),
            "tap stream is not the cuBLAS stream"
        );
        #[cfg(feature = "cuda")]
        let _f32_workspace = blas.bind_f32_workspace()?;
        let pad_kernel =
            cubin::module(&device.ctx, "vision_ops")?.load_function("encoder_tap_pad_f32")?;
        // Reflect and zero-pad differ only when a tap index falls outside the image.
        let mut pad_controls = 0usize;
        for (height, width, input, out, stride, one_row) in [
            (256usize, 256usize, 128usize, 128usize, 1usize, false),
            (256, 256, 128, 128, 2, false),
            (5, 7, 3, 4, 1, true),
            (2, 2, 3, 4, 2, false),
            (5, 7, 3, 4, 2, true),
        ] {
            let out_h = output_extent(height, 3, stride);
            let out_w = output_extent(width, 3, stride);
            let x: Vec<f32> = (0..height * width * input)
                .map(|i| {
                    let c = i % input;
                    let p = i / input;
                    encoder_tap_activation(p / width, p % width, c)
                })
                .collect();
            let sliced: Vec<f32> = (0..out * input * 9)
                .map(|i| {
                    let j = i % 9;
                    let oc = i / 9;
                    encoder_tap_weight(j, oc / input, oc % input)
                })
                .collect();
            let packed = pack_spatial_taps(&sliced, out, input, 3)?;
            let want = encoder_tap_conv(&x, &sliced, (height, width, input, out, stride), true);
            let pad_rows = if one_row { 1 } else { out_h };
            let pad_n = tap_pad_elements(stride, width, input, pad_rows)?;
            if one_row {
                assert_eq!(tap_chunk_rows(pad_n, stride, width, input, out_h)?, 1);
                assert!(out_h > 1);
            }
            let x_d = s.clone_htod(&x)?;
            let weight_d = s.clone_htod(&packed)?;
            let pad = s.alloc_zeros::<f32>(pad_n)?;
            let y_len = out_h * out_w * out;
            let mut y = s.alloc_zeros::<f32>(y_len)?;
            let sentinel = vec![f32::NAN; y_len];
            s.memcpy_htod(&sentinel, &mut y)?;
            s.synchronize()?;
            #[cfg(feature = "cuda")]
            s.context().synchronize()?;
            let graph = {
                #[cfg(feature = "cuda")]
                let _published = publish_tap_buffers(s, &x_d, &weight_d, &pad, &y);
                crate::backend::gpu::models::minimax_h3::capture_graph(s, false, || {
                    let (h, w) = spatial_taps(
                        (s, &blas),
                        &pad_kernel,
                        &pad,
                        &weight_d,
                        (out, input),
                        (&x_d, height, width, stride),
                        &y,
                    )?;
                    ensure!(h == out_h && w == out_w, "tap graph extent");
                    Ok(())
                })?
            };
            graph.launch()?;
            let replayed = s.clone_dtoh(&y)?;
            s.memcpy_htod(&sentinel, &mut y)?;
            let (got_h, got_w) = spatial_taps(
                (s, &blas),
                &pad_kernel,
                &pad,
                &weight_d,
                (out, input),
                (&x_d, height, width, stride),
                &y,
            )?;
            ensure!(got_h == out_h && got_w == out_w, "tap extent");
            let got = s.clone_dtoh(&y)?;
            let mut max_abs = 0f32;
            ensure!(got.len() == want.len(), "tap oracle length");
            for (a, b) in got.iter().zip(&want) {
                ensure!(a.is_finite() && b.is_finite(), "tap non-finite");
                max_abs = max_abs.max((a - b).abs());
            }
            ensure!(
                max_abs <= ENCODER_TAP_MAX_ABS,
                "tap max abs {max_abs} at {height}x{width} stride {stride}"
            );
            let zeroed = encoder_tap_conv(&x, &sliced, (height, width, input, out, stride), false);
            if want
                .iter()
                .zip(&zeroed)
                .any(|(a, b)| a.to_bits() != b.to_bits())
            {
                ensure!(
                    got.iter()
                        .zip(&zeroed)
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                    "tap matched the zero-pad reference at {height}x{width} stride {stride}"
                );
                pad_controls += 1;
            }
            ensure!(
                replayed.len() == got.len()
                    && replayed
                        .iter()
                        .zip(&got)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "tap graph differs at {height}x{width} stride {stride}"
            );
        }
        ensure!(pad_controls > 0, "tap zero-pad control did not run");
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn encoder_tap_pad_has_no_stack_or_spills() -> Result<()> {
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|home| std::path::Path::new(&home).join("bin/cuobjdump"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    for &sm in cubin::arches() {
        let bytes = cubin::bytes("vision_ops", sm)
            .with_context(|| format!("vision_ops sm_{sm} missing"))?;
        let path = std::env::temp_dir().join(format!(
            "encoder-tap-pad-sm{sm}-{}.cubin",
            std::process::id()
        ));
        fs::write(&path, bytes)?;
        let resources = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output();
        let sass = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output();
        let _ = fs::remove_file(&path);
        let resources = resources.context("cuobjdump -res-usage")?;
        let sass = sass.context("cuobjdump -sass")?;
        ensure!(
            resources.status.success() && sass.status.success(),
            "cuobjdump sm_{sm} failed"
        );
        let usage = String::from_utf8_lossy(&resources.stdout);
        let marker = "Function encoder_tap_pad_f32:";
        let rest = usage
            .find(marker)
            .map(|start| &usage[start + marker.len()..])
            .context("encoder_tap_pad_f32 resources")?;
        let block = &rest[..rest.find("Function ").unwrap_or(rest.len())];
        let field = |name: &str| -> Result<u32> {
            block
                .split_whitespace()
                .find_map(|word| word.strip_prefix(name)?.parse().ok())
                .with_context(|| format!("missing {name}"))
        };
        let (reg, stack, local) = (field("REG:")?, field("STACK:")?, field("LOCAL:")?);
        let listing = String::from_utf8_lossy(&sass.stdout);
        let smarker = "Function : encoder_tap_pad_f32\n";
        let body = listing
            .find(smarker)
            .map(|start| &listing[start + smarker.len()..])
            .context("encoder_tap_pad_f32 sass")?;
        let body = &body[..body.find("Function :").unwrap_or(body.len())];
        let spills = body
            .split_whitespace()
            .map(|word| word.trim_end_matches(';'))
            .filter(|word| {
                *word == "STL"
                    || word.starts_with("STL.")
                    || *word == "LDL"
                    || word.starts_with("LDL.")
            })
            .count();
        println!("ENCODER_TAP_PAD sm_{sm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}");
        ensure!(
            stack == 0 && local == 0 && spills == 0,
            "sm_{sm} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn vae_posterior_fp16_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::{flat, fp16_fault, run_fp16_fault};

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16_store = device.info.arch.fp16_stored_half();
    let vision = cubin::module(&device.ctx, "vision_ops")?;
    let posterior = vision.load_function("gaussian_posterior_f32")?;
    let fault = fp16_fault(&device.ctx, &vision, "VAE posterior")?;
    let (channels, plane) = (2usize, 16usize);
    let count = channels * plane;
    let mut moments = s.alloc_zeros::<f32>(2 * count)?;
    let eps = s.clone_htod(&vec![1.0f32; count])?;
    let table = s.clone_htod(&[vec![0.0f32; channels], vec![1.0f32; channels]].concat())?;
    let mean = s.alloc_zeros::<f32>(count)?;
    let stdev = s.alloc_zeros::<f32>(count)?;
    let latents = s.alloc_zeros::<f32>(count)?;
    let mut run_posterior = |m0: f32| -> Result<()> {
        let mut host = vec![0.0f32; 2 * count];
        host[0] = m0;
        s.memcpy_htod(&host, &mut moments)?;
        run_fp16_fault(&fault, s, || unsafe {
            s.launch_builder(&posterior)
                .arg(&pointer(&moments, s))
                .arg(&pointer(&eps, s))
                .arg(&pointer(&table, s))
                .arg(&pointer(&mean, s))
                .arg(&pointer(&stdev, s))
                .arg(&pointer(&latents, s))
                .arg(&(channels as u32))
                .arg(&(plane as u64))
                .launch(flat(count))?;
            Ok(())
        })
    };
    run_posterior(65503.0)?;
    for (label, m0) in [
        ("pos_overflow", 65519.0f32),
        ("neg_overflow", -70001.0),
        ("nan", f32::NAN),
        ("pos_inf", f32::INFINITY),
    ] {
        let res = run_posterior(m0);
        if fp16_store {
            let err = res.expect_err("VAE posterior FP16 store fault escaped");
            ensure!(
                format!("{err:#}").contains("VAE posterior"),
                "{label} posterior error missing module: {err:#}"
            );
        } else {
            res?;
        }
    }
    run_posterior(65503.0)?;
    Ok(())
}
