//! MiniMax-H3 FL2VA geometry, layout, schedule and request-producer gates.
use anyhow::{Context, Result, bail, ensure};
use flyingfish::{
    checkpoint::{MappedCheckpoint, TensorScope},
    minimax_h3::{
        AUDIO_TAG, AdalnPlan, DecodePlan, FlowStep, Geometry, H3Spec, IMAGE_MIN_GENERATION_AREA,
        IMAGE_TAG, ImageLayout, ImageSchedule, ImageSpec, ImageVaeSpec, KeyframeAnchor,
        LinearStorage, PackedLayout, RowTimesteps, Schedule, TEXT_TAG, VIDEO_TAG, VaeSpec,
        VaeTiles, convrot_scratch_bytes, dropped_block, hyperflow_steps, image_canvas,
        image_edit_rows, image_latent_extent, image_layout, image_picture_label,
        image_reference_latent_extent, image_reference_size, image_rgb8, image_row_plan,
        image_row_timesteps, image_text_rows, mix_temb, pad_lowrank, patchify_latents,
        report_stored_placement, row_timestep_plan, stored_scratch_bytes, stored_scratch_extents,
        unchunked_activation_bytes, unpatchify_latents,
    },
    prefill::DensePlacement,
};
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
};

/// Turbo 8-NFE recipe: 9 grid points, video shift 6, audio shift 3.
const GRID_POINTS: usize = 9;
const VIDEO_SHIFT: f64 = 6.0;
const AUDIO_SHIFT: f64 = 3.0;

fn spec() -> Result<H3Spec> {
    H3Spec::parse(&serde_json::from_str(include_str!(
        "data/minimax-h3-transformer-config.json"
    ))?)
}

/// 6 label rows, a 1,010-row vision block tagged video, and a 311-token prompt.
fn text_tags() -> Vec<u8> {
    let mut tags = vec![TEXT_TAG; 6];
    tags.extend([VIDEO_TAG; 1010]);
    tags.extend([TEXT_TAG; 311]);
    tags
}

fn f64_bits(position: [f64; 3]) -> [u64; 3] {
    position.map(f64::to_bits)
}

#[test]
fn minimax_h3_config_normalizes_the_published_transformer() -> Result<()> {
    let spec = spec()?;
    ensure!(
        spec.hidden == 5376
            && spec.heads == 56
            && spec.head_dim == 128
            && spec.layers == 50
            && spec.refiner_layers == 2
            && spec.ffn == 14336
            && spec.video_row_width() == 96
            && spec.audio_in_channels == 32
            && spec.text_dim == 5120
            && spec.time_dim == 2688
            && spec.rope_freq_dim == 16,
        "unexpected MiniMax-H3 geometry: {spec:?}"
    );
    ensure!(spec.block_linears().len() == 312, "block linear count");
    ensure!(
        spec.hyperflow_gate.is_none()
            && spec.dropped_blocks.is_none()
            && spec.lowrank_ranks.is_none()
            && spec.int8_convrot.is_none()
            && !spec.is_hyperflow()?,
        "MiniMax-H3 config set a HyperFlow field"
    );
    let mut unknown: serde_json::Value =
        serde_json::from_str(include_str!("data/minimax-h3-transformer-config.json"))?;
    unknown["sliding_window"] = 1.into();
    ensure!(H3Spec::parse(&unknown).is_err(), "accepted an unknown key");
    Ok(())
}

/// Video VAE decode geometry equals the model definition's `_split_tiles` / `_decode` (tile starts and overlaps at
/// 768 x 1344; output frames per latent length, read from `_decode` on shape-only clips, including padded lengths).
#[test]
fn minimax_h3_vae_decode_geometry_equals_the_model_definition() -> Result<()> {
    let vae = VaeSpec::parse(&serde_json::from_str(include_str!(
        "data/minimax-h3-vae-config.json"
    ))?)?;
    assert_eq!(
        (
            vae.dim,
            vae.layers,
            vae.heads,
            vae.head_dim,
            vae.registers,
            vae.ffn,
            vae.rope_dims
        ),
        (2048, 36, 32, 64, 4, 8192, 48)
    );
    assert_eq!(vae.patch_width(), 3072);
    assert_eq!(
        (
            vae.chunk_latents(),
            vae.overlap_latents(),
            vae.frame_pre_padding(),
            vae.frame_overlap()
        ),
        (5, 2, 3, 5)
    );
    let tiles = VaeTiles::released(&vae, 768, 1344)?;
    assert_eq!((tiles.height, tiles.width, tiles.count()), (256, 256, 28));
    assert_eq!(tiles.rows, (vec![0, 160, 336, 512], vec![96, 80, 80]));
    assert_eq!(
        tiles.cols,
        (
            vec![0, 176, 352, 528, 704, 896, 1088],
            vec![80, 80, 80, 80, 64, 64]
        )
    );
    for (latents, frames) in [
        (3, 9),
        (7, 22),
        (12, 39),
        (36, 120),
        (37, 124),
        (38, 128),
        (39, 132),
        (40, 136),
        (41, 137),
        (57, 192),
    ] {
        assert_eq!(
            DecodePlan::new(&vae, latents)?.frames,
            frames,
            "{latents} latents"
        );
    }
    assert_eq!(DecodePlan::new(&vae, 37)?.chunks, 7);
    assert_eq!(DecodePlan::new(&vae, 57)?.chunks, 11);
    assert!(DecodePlan::new(&vae, 2).is_err());
    let spec = spec()?;
    assert!(Geometry::resolve(&spec, 768, 1344, usize::MAX).is_err());
    assert_eq!(Geometry::resolve(&spec, 768, 1344, 120)?.frames, 124);
    for requested in 120..=345 {
        let geometry = Geometry::resolve(&spec, 768, 1344, requested)?;
        assert_eq!(
            DecodePlan::new(&vae, geometry.latent_frames)?.frames,
            geometry.frames,
            "{requested} requested frames"
        );
    }
    Ok(())
}

#[test]
fn minimax_h3_schedule_reproduces_the_reference_grids() -> Result<()> {
    let expected = |bits: [u32; 9]| bits.map(f32::from_bits).to_vec();
    let video = Schedule::new(GRID_POINTS, VIDEO_SHIFT)?;
    let audio = Schedule::new(GRID_POINTS, AUDIO_SHIFT)?;
    ensure!(
        video.sigmas
            == expected([
                0x3f800000, 0x3f7a0be8, 0x3f7286bd, 0x3f68ba2f, 0x3f5b6db7, 0x3f48590b, 0x3f2aaaab,
                0x3eec4ec5, 0
            ]),
        "video sigmas {:?}",
        video.sigmas
    );
    ensure!(
        audio.sigmas
            == expected([
                0x3f800000, 0x3f745d17, 0x3f666666, 0x3f555555, 0x3f400000, 0x3f249249, 0x3f000000,
                0x3e99999a, 0
            ]),
        "audio sigmas {:?}",
        audio.sigmas
    );
    ensure!(
        Schedule::new(GRID_POINTS, 12.0)?.sigmas[1] == f32::from_bits(0x3f7cfcfd),
        "shift 12 grid"
    );
    ensure!(
        Schedule::new(16, VIDEO_SHIFT).is_err(),
        "accepted a grid outside the scalar linspace form"
    );
    Ok(())
}

#[test]
fn minimax_h3_layout_reproduces_the_reference_rows() -> Result<()> {
    let spec = spec()?;
    let tags = text_tags();
    let small = Geometry::resolve(&spec, 768, 1344, 124)?;
    let production = Geometry::resolve(&spec, 768, 1344, 192)?;
    ensure!(
        (small.frames, small.latent_frames, small.audio_latents) == (124, 37, 207)
            && (
                production.frames,
                production.latent_frames,
                production.audio_latents
            ) == (192, 57, 320)
            && (small.latent_height, small.latent_width) == (48, 84),
        "geometry {small:?} {production:?}"
    );
    ensure!(
        Geometry::resolve(&spec, 768, 1344, 22).is_err(),
        "accepted a clip shorter than 5 s"
    );
    let (h0, h23) = (0x400f3db865602068u64, 0x403b1642df0cfc49u64);
    let (w0, w5, w41) = (
        0xc014a9fea74be3a4u64,
        0x4027efcf5dc802b2u64,
        0x4042143ccac5fc9eu64,
    );
    let origin = 0x4094bc0000000000u64;
    let zero = 0u64;

    let first = PackedLayout::build(&spec, &small, &tags, &[KeyframeAnchor::First])?;
    let p = |layout: &PackedLayout, row: usize| f64_bits(layout.position_ids[row]);
    ensure!(
        first.rows() == 40045
            && first.condition_video_rows == 1008
            && first.audio_indices.first() == Some(&2335)
            && first.video_indices[1008] == 2749
            && first.video_indices.len() == 1008 + 37 * 1008,
        "small layout extents"
    );
    ensure!(
        p(&first, 1326) == [0x4094b80000000000, zero, zero]
            && p(&first, 1327) == [origin, h0, w0]
            && p(&first, 2334) == [origin, h23, w41]
            && p(&first, 2541) == [0x4097f40000000000, zero, w0]
            && p(&first, 2542) == [origin, zero, w41]
            && p(&first, 3757) == [0x4094c2aaaaaaaaab, h0, w0]
            && p(&first, 7806) == [0x40952d5555555555, h0, w5]
            && p(&first, 40044) == [0x4097dc0000000000, h23, w41],
        "small layout coordinates"
    );
    ensure!(
        first.token_tags[1327] == VIDEO_TAG
            && first.token_tags[2335] == AUDIO_TAG
            && first.token_tags[2748] == AUDIO_TAG
            && first.token_tags[2749] == VIDEO_TAG,
        "small layout tags"
    );

    let both = PackedLayout::build(
        &spec,
        &small,
        &tags,
        &[KeyframeAnchor::First, KeyframeAnchor::Last],
    )?;
    ensure!(
        both.rows() == 41053
            && both.condition_video_rows == 2016
            && p(&both, 2335) == [0x4097efffffffffff, h0, w0]
            && p(&both, 3342) == [0x4097efffffffffff, h23, w41]
            && p(&both, 3343) == [origin, zero, w0]
            && p(&both, 41052) == [0x4097dc0000000000, h23, w41],
        "last-anchor layout"
    );
    // At 42 latent frames the pairwise and sequential span sums round to different anchor times.
    let pairwise = PackedLayout::build(
        &spec,
        &Geometry::resolve(&spec, 768, 1344, 141)?,
        &tags,
        &[KeyframeAnchor::First, KeyframeAnchor::Last],
    )?;
    ensure!(
        p(&pairwise, 2335)[0] == 0x4098615555555555,
        "pairwise last-anchor time"
    );

    let long = PackedLayout::build(&spec, &production, &tags, &[KeyframeAnchor::First])?;
    ensure!(
        long.rows() == 60431
            && p(&long, 2654) == [0x4099b80000000000, zero, w0]
            && p(&long, 60430) == [0x4099a15555555556, h23, w41],
        "production layout"
    );
    Ok(())
}

#[test]
fn minimax_h3_row_timesteps_reproduce_the_reference_plan() -> Result<()> {
    let spec = spec()?;
    let layout = PackedLayout::build(
        &spec,
        &Geometry::resolve(&spec, 768, 1344, 124)?,
        &text_tags(),
        &[KeyframeAnchor::First],
    )?;
    let plan = row_timestep_plan(
        &layout,
        &Schedule::new(GRID_POINTS, VIDEO_SHIFT)?,
        &Schedule::new(GRID_POINTS, AUDIO_SHIFT)?,
    )?;
    let bits = |step: &RowTimesteps| {
        step.timesteps
            .iter()
            .map(|t| t.to_bits())
            .collect::<Vec<_>>()
    };
    let rows = |step: &RowTimesteps| [0usize, 1327, 2335, 40044].map(|row| step.indices[row]);
    ensure!(plan.len() == 8, "evaluation count");
    ensure!(
        bits(&plan[0]) == [0, 0x3f7fbe77] && rows(&plan[0]) == [0, 1, 0, 0],
        "step 0 plan"
    );
    ensure!(
        bits(&plan[1]) == [0x3cbe8300, 0x3d3a2e90, 0x3f7fbe77]
            && bits(&plan[7]) == [0x3f09d89e, 0x3f333333, 0x3f7fbe77]
            && plan[1..].iter().all(|step| rows(step) == [0, 2, 1, 0]),
        "steps 1-7 plan"
    );
    let adaln = plan[1].adaln_indices(&layout);
    ensure!(
        [adaln[0], adaln[6], adaln[1327], adaln[2335], adaln[40044]] == [1, 0, 6, 5, 0],
        "AdaLN row indices"
    );
    Ok(())
}

fn tensor<T>(
    file: &SafeTensors<'_>,
    name: &str,
    dtype: Dtype,
    decode: fn(&[u8]) -> T,
) -> Result<Vec<T>> {
    let view = file
        .tensor(name)
        .with_context(|| format!("capture lacks {name}"))?;
    ensure!(view.dtype() == dtype, "{name} dtype {:?}", view.dtype());
    let width = dtype.bitsize() / 8;
    Ok(view.data().chunks_exact(width).map(decode).collect())
}

fn le_i64(b: &[u8]) -> i64 {
    i64::from_le_bytes(b.try_into().expect("8 bytes"))
}
fn le_f64(b: &[u8]) -> f64 {
    f64::from_le_bytes(b.try_into().expect("8 bytes"))
}
fn le_f32(b: &[u8]) -> f32 {
    f32::from_le_bytes(b.try_into().expect("4 bytes"))
}

fn indices(values: &[u32]) -> Vec<i64> {
    values.iter().map(|&v| i64::from(v)).collect()
}

fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Every layout tensor, both sigma grids and every step's `(timestep, timestep_indices)` equal the capture bit for bit.
fn check_capture(spec: &H3Spec, run: &std::path::Path, video_shift: f64) -> Result<()> {
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(run.join("meta.json"))?)?;
    let resolved = &meta["resolved"];
    let field = |v: &serde_json::Value, key: &str| {
        v[key]
            .as_u64()
            .map(|n| n as usize)
            .with_context(|| format!("meta lacks {key}"))
    };
    let geometry = Geometry::resolve(
        spec,
        field(resolved, "height")?,
        field(resolved, "width")?,
        field(&meta["cell"], "frames")?,
    )?;
    ensure!(
        geometry.frames == field(resolved, "num_frames")?
            && geometry.latent_frames == field(resolved, "num_latent_frames")?
            && geometry.audio_latents == field(resolved, "num_audio_latents")?,
        "geometry {geometry:?} vs {resolved}"
    );
    let anchors: &[KeyframeAnchor] = if meta["cell"]["last_image"].is_null() {
        &[KeyframeAnchor::First]
    } else {
        &[KeyframeAnchor::First, KeyframeAnchor::Last]
    };
    let bytes = fs::read(run.join("layout.safetensors"))?;
    let captured = SafeTensors::deserialize(&bytes)?;
    let tags = tensor(&captured, "token_tags", Dtype::I64, le_i64)?;
    let text = tensor(&captured, "text_indices", Dtype::I64, le_i64)?;
    let text_tags = text
        .iter()
        .map(|&row| u8::try_from(tags[row as usize]))
        .collect::<Result<Vec<_>, _>>()?;
    let layout = PackedLayout::build(spec, &geometry, &text_tags, anchors)?;
    ensure!(
        layout.condition_video_rows == field(resolved, "num_condition_video_rows")?,
        "condition rows"
    );
    let positions = tensor(&captured, "position_ids", Dtype::F64, le_f64)?;
    ensure!(
        positions.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            == layout
                .position_ids
                .iter()
                .flat_map(|p| f64_bits(*p))
                .collect::<Vec<_>>(),
        "position_ids differ"
    );
    ensure!(
        tags == layout
            .token_tags
            .iter()
            .map(|&t| i64::from(t))
            .collect::<Vec<_>>()
            && tensor(&captured, "video_indices", Dtype::I64, le_i64)?
                == indices(&layout.video_indices)
            && tensor(&captured, "audio_indices", Dtype::I64, le_i64)?
                == indices(&layout.audio_indices)
            && text == indices(&layout.text_indices),
        "tags or indices differ"
    );
    let bytes = fs::read(run.join("final.safetensors"))?;
    let finals = SafeTensors::deserialize(&bytes)?;
    let video = Schedule::new(GRID_POINTS, video_shift)?;
    let audio = Schedule::new(GRID_POINTS, AUDIO_SHIFT)?;
    ensure!(
        f32_bits(&tensor(&finals, "video_sigmas", Dtype::F32, le_f32)?) == f32_bits(&video.sigmas)
            && f32_bits(&tensor(&finals, "audio_sigmas", Dtype::F32, le_f32)?)
                == f32_bits(&audio.sigmas),
        "sigma grids differ"
    );
    for (k, step) in row_timestep_plan(&layout, &video, &audio)?
        .iter()
        .enumerate()
    {
        let bytes = fs::read(run.join(format!("step{k}.safetensors")))?;
        let captured = SafeTensors::deserialize(&bytes)?;
        ensure!(
            f32_bits(&tensor(&captured, "timestep", Dtype::F32, le_f32)?)
                == f32_bits(&step.timesteps)
                && tensor(&captured, "timestep_indices", Dtype::I64, le_i64)?
                    == indices(&step.indices),
            "step {k} row timesteps differ"
        );
    }
    Ok(())
}

#[test]
#[ignore = "CPU-only Stage 0 capture equality; set FF_MODEL and FF_H3_CAPTURES (comma-separated run dirs)"]
fn minimax_h3_layout_and_schedule_equal_the_reference_captures() -> Result<()> {
    let spec = H3Spec::read(&PathBuf::from(
        env::var_os("FF_MODEL").context("FF_MODEL missing")?,
    ))?;
    let runs = env::var("FF_H3_CAPTURES").context("FF_H3_CAPTURES missing")?;
    for run in runs.split(',').map(PathBuf::from) {
        check_capture(&spec, &run, VIDEO_SHIFT).with_context(|| format!("{}", run.display()))?;
        ensure!(
            check_capture(&spec, &run, 12.0).is_err(),
            "{}: shift 12 control matched the capture",
            run.display()
        );
        println!("H3_CAPTURE_EQUAL {}", run.display());
    }
    Ok(())
}

#[test]
#[ignore = "CPU-only published checkpoint audit; set FF_MODEL and FF_H3_LORA"]
fn minimax_h3_manifests_match_the_published_checkpoints() -> Result<()> {
    let model = PathBuf::from(env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = H3Spec::read(&model)?;
    let manifest =
        MappedCheckpoint::open_component(&model.join("transformer"), "diffusion_pytorch_model")?
            .minimax_h3_manifest(&spec)?;
    let f32_tensors = manifest
        .entries
        .values()
        .filter(|entry| entry.dtype == Dtype::F32)
        .count();
    let dormant = manifest
        .entries
        .values()
        .filter(|entry| !entry.load)
        .count();
    ensure!(
        manifest.entries.len() == 638
            && f32_tensors == 12
            && dormant == 100
            && manifest.resident_bytes == 66_280_430_080 - 26_020_915_200,
        "transformer manifest: tensors={} f32={f32_tensors} dormant={dormant} loaded bytes={}",
        manifest.entries.len(),
        manifest.resident_bytes
    );
    let mut layer_matrices = vec![0usize; spec.layers];
    for entry in manifest.entries.values() {
        if let Some(layer) = entry.layer
            && entry.load
            && entry.shape.len() == 2
        {
            layer_matrices[layer as usize] += entry.bytes;
        }
    }
    ensure!(
        layer_matrices.iter().all(|&bytes| bytes == 770_703_360),
        "streamed block matrices per layer: {layer_matrices:?}"
    );
    let lora = PathBuf::from(env::var_os("FF_H3_LORA").context("FF_H3_LORA missing")?);
    let stem = lora
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(".safetensors"))
        .context("FF_H3_LORA is not a .safetensors file")?;
    let (manifest, adapter) =
        MappedCheckpoint::open_component(lora.parent().context("LoRA directory")?, stem)?
            .minimax_h3_lora_manifest(&spec)?;
    ensure!(
        manifest.entries.len() == 624 && adapter.rank == 128 && adapter.scale == 0.0625,
        "LoRA manifest: tensors={} {adapter:?}",
        manifest.entries.len()
    );
    let mut shallow = spec.clone();
    shallow.layers -= 1;
    ensure!(
        MappedCheckpoint::open_component(&model.join("transformer"), "diffusion_pytorch_model")?
            .minimax_h3_manifest(&shallow)
            .is_err(),
        "accepted a 49-block manifest"
    );
    println!(
        "H3_MANIFEST tensors=638 f32=12 dormant=100 loaded=40259514880 block_matrices=770703360x50 lora=624 rank=128 scale=0.0625"
    );
    Ok(())
}

#[test]
fn minimax_h3_adaln_plan_addresses_every_row_pair() -> Result<()> {
    let spec = spec()?;
    let geometry = Geometry::resolve(&spec, 768, 1344, 124)?;
    let video = Schedule::new(GRID_POINTS, VIDEO_SHIFT)?;
    let audio = Schedule::new(GRID_POINTS, AUDIO_SHIFT)?;
    for anchors in [
        &[KeyframeAnchor::First][..],
        &[KeyframeAnchor::First, KeyframeAnchor::Last],
    ] {
        let layout = PackedLayout::build(&spec, &geometry, &text_tags(), anchors)?;
        let plan = row_timestep_plan(&layout, &video, &audio)?;
        let adaln = AdalnPlan::build(&layout, &plan)?;
        ensure!(
            adaln.timesteps.len() == 16 && adaln.pairs.len() == 25,
            "AdaLN extent: timesteps={} pairs={}",
            adaln.timesteps.len(),
            adaln.pairs.len()
        );
        for (k, step) in plan.iter().enumerate() {
            for row in 0..layout.rows() {
                let t = adaln.row_timesteps[k][row];
                ensure!(
                    adaln.timesteps[t as usize] == step.timesteps[step.indices[row] as usize]
                        && adaln.pairs[adaln.row_pairs[k][row] as usize]
                            == (t, layout.token_tags[row]),
                    "step {k} row {row} AdaLN pair"
                );
            }
        }
    }
    Ok(())
}

struct ConditionerCell {
    tokens: Vec<u32>,
    grids: Vec<flyingfish::vision_input::ImageGrid>,
    pixel_values: Vec<f32>,
}

/// Packs the u8 keyframes `k*.pixels [1, 3, 1, h, w]` of `runs` through the published processor configuration.
fn conditioner_pixels(
    processor: &flyingfish::serve::image::Processor,
    frames: &[(PathBuf, usize)],
) -> Result<(Vec<flyingfish::vision_input::ImageGrid>, Vec<f32>)> {
    let (mut grids, mut values) = (Vec::new(), Vec::new());
    for (run, index) in frames {
        let bytes = fs::read(run.join("keyframes.safetensors"))?;
        let file = SafeTensors::deserialize(&bytes)?;
        let name = format!("k{index}.pixels");
        let view = file
            .tensor(&name)
            .with_context(|| format!("capture lacks {name}"))?;
        ensure!(view.dtype() == Dtype::U8, "{name} dtype {:?}", view.dtype());
        let &[1, 3, 1, height, width] = view.shape() else {
            anyhow::bail!("{name} shape {:?}", view.shape());
        };
        let plane = height * width;
        let chw = view.data();
        let image = flyingfish::serve::image::RgbImage {
            width,
            height,
            pixels: (0..plane)
                .flat_map(|p| (0..3).map(move |c| chw[c * plane + p]))
                .collect(),
        };
        let packed = processor.prepare_rgb(&image)?;
        grids.extend(packed.grids);
        values.extend(packed.pixel_values);
    }
    Ok((grids, values))
}

fn check_conditioner_cell(
    spec: &flyingfish::model_spec::ModelSpec,
    cell: &ConditionerCell,
    reference: &SafeTensors<'_>,
) -> Result<()> {
    use flyingfish::vision_input::{MultimodalInput, VisionPositions};
    let vision = spec
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let section = vision.mrope_section.context("mRoPE section missing")?;
    let rows = cell.tokens.len();
    let modality: Vec<u8> = cell
        .tokens
        .iter()
        .map(|&id| u8::from(id == vision.image_token))
        .collect();
    let plan = MultimodalInput {
        input_ids: &cell.tokens,
        modality_ids: &modality,
        pixel_values: &cell.pixel_values,
        grids: &cell.grids,
        audio: &[],
    }
    .validate(spec, rows)?;
    let axes = plan.chunk(0..rows)?;
    let positions = tensor(reference, "rope_position_ids", Dtype::I64, le_i64)?;
    for (axis, values) in axes.iter().enumerate() {
        ensure!(
            values
                .iter()
                .map(|&v| i64::from(v))
                .eq(positions[axis * rows..(axis + 1) * rows].iter().copied()),
            "rope position axis {axis} differs"
        );
    }
    let half = spec.head_dim as usize / 2;
    let table =
        flyingfish::minimax_h3::mrope_table(&plan, section, spec.rope_theta, spec.head_dim)?;
    let mut worst = 0f32;
    for (name, offset) in [("text_cos", 0), ("text_sin", half)] {
        let expected = tensor(reference, name, Dtype::F32, le_f32)?;
        ensure!(expected.len() == rows * 2 * half, "{name} extent");
        for row in 0..rows {
            for j in 0..2 * half {
                let got = table[row * 2 * half + offset + j % half];
                worst = worst.max((got - expected[row * 2 * half + j]).abs());
            }
        }
    }
    ensure!(worst <= 4e-6, "mRoPE table max_abs {worst:e} above 4e-6");
    let patches: usize = cell.grids.iter().map(|g| (g.t * g.h * g.w) as usize).sum();
    let positions = VisionPositions::new(vision, spec.architecture, &cell.grids, patches)?;
    let coordinates = tensor(reference, "vision_position_ids", Dtype::I64, le_i64)?;
    ensure!(
        positions
            .coordinates
            .iter()
            .flat_map(|c| c.map(i64::from))
            .eq(coordinates.iter().copied()),
        "vision coordinates differ"
    );
    let indices = tensor(reference, "interp_indices", Dtype::I64, le_i64)?;
    let weights = tensor(reference, "interp_weights", Dtype::F32, le_f32)?;
    for k in 0..4 {
        ensure!(
            positions.bilinear_indices[k]
                .iter()
                .enumerate()
                .all(|(n, &i)| i64::from(i) == indices[n * 4 + k]),
            "interpolation corner {k} indices differ"
        );
        ensure!(
            positions.bilinear_weights[k]
                .iter()
                .enumerate()
                .all(|(n, w)| w.to_bits() == weights[n * 4 + k].to_bits()),
            "interpolation corner {k} weights differ"
        );
    }
    println!("H3_MROPE_TABLE rows={rows} patches={patches} mrope_max_abs={worst:e}");
    Ok(())
}

/// Qwen3-VL conditioner inputs on the CPU: processor pixels bit-equal to the captured `pixel_values`; mRoPE
/// positions, vision coordinates and bilinear tables equal to the model-definition dump; the mRoPE table within 4e-6.
#[test]
#[ignore = "CPU-only conditioner gate; set FF_H3_TEXT_ENCODER, FF_H3_S0 (Stage 0 run root) and FF_H3_N6A_REF"]
fn minimax_h3_conditioner_inputs_equal_the_reference() -> Result<()> {
    let encoder =
        PathBuf::from(env::var_os("FF_H3_TEXT_ENCODER").context("FF_H3_TEXT_ENCODER missing")?);
    let s0 = PathBuf::from(env::var_os("FF_H3_S0").context("FF_H3_S0 missing")?);
    let dumps = PathBuf::from(env::var_os("FF_H3_N6A_REF").context("FF_H3_N6A_REF missing")?);
    let spec = flyingfish::model_spec::ModelSpec::read(&encoder)?;
    ensure!(
        spec.architecture == flyingfish::model_spec::Architecture::Qwen3Vl,
        "text encoder parsed as {:?}",
        spec.architecture
    );
    let processor = flyingfish::serve::image::Processor::load(&encoder, None)?
        .context("text encoder has no processor")?;
    let cells = [
        ("A", "A-bf16", vec![("A-bf16", 0)], vec!["A-bf16"]),
        (
            "D",
            "D-bf16",
            vec![("D-bf16", 0), ("D-bf16", 1)],
            vec!["D-bf16"],
        ),
        (
            "E",
            "D-bf16",
            vec![("A-bf16", 0), ("B-bf16", 0)],
            vec!["A-bf16", "B-bf16"],
        ),
    ];
    for (name, tokens_from, frames, captured) in cells {
        let bytes = fs::read(s0.join(tokens_from).join("text.safetensors"))?;
        let text = SafeTensors::deserialize(&bytes)?;
        let tokens = tensor(&text, "token_ids", Dtype::I64, le_i64)?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let frames: Vec<_> = frames
            .into_iter()
            .map(|(run, k)| (s0.join(run), k))
            .collect();
        let (grids, pixel_values) = conditioner_pixels(&processor, &frames)?;
        let mut expected = Vec::new();
        for run in captured {
            let bytes = fs::read(s0.join(run).join("text.safetensors"))?;
            expected.extend(f32_bits(&tensor(
                &SafeTensors::deserialize(&bytes)?,
                "pixel_values",
                Dtype::F32,
                le_f32,
            )?));
        }
        ensure!(
            f32_bits(&pixel_values) == expected,
            "cell {name}: pixel_values differ from the capture"
        );
        let dump = fs::read(dumps.join(format!("{name}.safetensors")))?;
        let reference = SafeTensors::deserialize(&dump)?;
        let cell = ConditionerCell {
            tokens,
            grids,
            pixel_values,
        };
        check_conditioner_cell(&spec, &cell, &reference).with_context(|| format!("cell {name}"))?;
        let swapped = ConditionerCell {
            grids: cell
                .grids
                .iter()
                .map(|g| flyingfish::vision_input::ImageGrid {
                    t: g.t,
                    h: g.w,
                    w: g.h,
                })
                .collect(),
            ..cell
        };
        ensure!(
            check_conditioner_cell(&spec, &swapped, &reference).is_err(),
            "cell {name}: h/w swapped grid control matched the reference"
        );
        println!("H3_CONDITIONER_CELL cell={name} PASS");
    }
    println!("H3_CONDITIONER_GATE PASS cells=3 control=FAIL_AS_REQUIRED");
    Ok(())
}

/// `FF_MODEL`, `FF_H3_S0` (Stage 0 runs) and `FF_H3_N9` (the recorded freeze) for the producer gates.
/// A word-level `tokenizer.json` with the Qwen3-VL vision specials, written under `root/text_encoder`.
fn fixture_text_encoder(root: &Path) -> Result<PathBuf> {
    let vocab = [
        "[UNK]",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<",
        "Picture",
        "1",
        "2",
        ">:",
        "a",
        "red",
        "cube",
        "on",
        "the",
        "white",
        "table",
    ]
    .into_iter()
    .enumerate()
    .map(|(id, token)| (token.to_owned(), id as u32))
    .collect();
    let model = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(vocab)
        .unk_token("[UNK]".into())
        .build()
        .map_err(|error| anyhow::anyhow!("fixture model: {error}"))?;
    let mut tokenizer = tokenizers::Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::whitespace::Whitespace));
    let encoder = root.join("text_encoder");
    fs::create_dir_all(&encoder)?;
    tokenizer
        .save(encoder.join("tokenizer.json"), false)
        .map_err(|error| anyhow::anyhow!("fixture save: {error}"))?;
    Ok(encoder)
}

fn fixture_root(label: &str) -> Result<PathBuf> {
    let root = env::temp_dir().join(format!("flyingfish-h3-{label}-{}", std::process::id()));
    if root.exists() {
        fs::remove_dir_all(&root)?;
    }
    fs::create_dir_all(&root)?;
    Ok(root)
}

#[test]
fn minimax_h3_shared_tokenizer_presentations_equal_fresh_loads() -> Result<()> {
    let root = fixture_root("shared-tokenizer")?;
    let result = (|| -> Result<()> {
        let encoder = fixture_text_encoder(&root)?;
        let shared = flyingfish::serve::detok::Shared::load(&encoder)?;
        let cases: [(&str, &[usize]); 4] = [
            ("a red cube", &[]),
            ("the white table", &[3]),
            ("a red cube", &[2, 5]),
            ("a cube on the table", &[]),
        ];
        let mut outputs = Vec::new();
        for (prompt, image_tokens) in cases {
            let reused = flyingfish::minimax_h3::presentation(&shared, prompt, image_tokens)?;
            let fresh = flyingfish::minimax_h3::presentation(
                &flyingfish::serve::detok::Shared::load(&encoder)?,
                prompt,
                image_tokens,
            )?;
            println!(
                "H3_SHARED_TOKENIZER prompt={prompt:?} images={image_tokens:?} tokens={} equal={}",
                reused.0.len(),
                reused == fresh
            );
            ensure!(
                reused == fresh,
                "prompt {prompt:?}: shared tokenizer ids/tags differ from a fresh load"
            );
            ensure!(
                !reused.0.contains(&0),
                "prompt {prompt:?}: fixture produced [UNK]"
            );
            outputs.push(reused);
        }
        ensure!(
            outputs[0] != outputs[1] && outputs[0] != outputs[2] && outputs[0] != outputs[3],
            "fixture requests must differ"
        );
        Ok(())
    })();
    fs::remove_dir_all(&root)?;
    result
}

#[test]
fn minimax_h3_request_builders_reject_a_tokenizer_from_another_encoder() -> Result<()> {
    let root = fixture_root("tokenizer-directory")?;
    let result = (|| -> Result<()> {
        let model = root.join("model");
        for (component, config) in [
            (
                "transformer",
                include_str!("data/minimax-h3-transformer-config.json"),
            ),
            ("vae", include_str!("data/minimax-h3-vae-config.json")),
        ] {
            fs::create_dir_all(model.join(component))?;
            fs::write(model.join(component).join("config.json"), config)?;
        }
        let other = fixture_text_encoder(&root.join("other"))?;
        let shared = flyingfish::serve::detok::Shared::load(&other)?;
        let own = model.join("text_encoder");
        let keyframe = flyingfish::serve::image::RgbImage {
            width: 16,
            height: 9,
            pixels: (0..16 * 9 * 3).map(|i| (i % 251) as u8).collect(),
        };
        let image_spec = ImageSpec::parse(&serde_json::from_str(include_str!(
            "data/minimax-h3-image-transformer-config.json"
        ))?)?;
        let mut messages = Vec::new();
        for directory in [&other, &own] {
            let video = flyingfish::minimax_h3::prepare_i2va(
                &model,
                "a red cube",
                &keyframe,
                (124, 42),
                (8, (6.0, 3.0)),
                (directory, &shared),
            )
            .err()
            .map(|error| format!("{error:#}"));
            let image = flyingfish::minimax_h3::image_presentation(
                &model,
                &image_spec,
                "a red cube",
                &[],
                (directory, &shared),
            )
            .err()
            .map(|error| format!("{error:#}"));
            messages.push((video, image));
        }
        let rejected = |message: &Option<String>| {
            message
                .as_deref()
                .is_some_and(|text| text.contains("tokenizer loaded from"))
        };
        println!(
            "H3_TOKENIZER_DIRECTORY other_video={} other_image={} own_video={} own_image={}",
            rejected(&messages[0].0),
            rejected(&messages[0].1),
            rejected(&messages[1].0),
            rejected(&messages[1].1)
        );
        ensure!(
            rejected(&messages[0].0) && rejected(&messages[0].1),
            "a tokenizer from another encoder directory was accepted: {messages:?}"
        );
        ensure!(
            !rejected(&messages[1].0) && !rejected(&messages[1].1),
            "the request's own encoder directory was rejected: {messages:?}"
        );
        Ok(())
    })();
    fs::remove_dir_all(&root)?;
    result
}

fn producer_env() -> Result<(PathBuf, PathBuf, PathBuf)> {
    let var = |key: &str| -> Result<PathBuf> {
        Ok(PathBuf::from(
            env::var_os(key).with_context(|| format!("{key} missing"))?,
        ))
    };
    Ok((var("FF_MODEL")?, var("FF_H3_S0")?, var("FF_H3_N9")?))
}

/// The tensor `name` of a recorded safetensors file as raw little-endian bytes with its dtype and shape.
fn recorded(path: &std::path::Path, name: &str) -> Result<(Dtype, Vec<usize>, Vec<u8>)> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let file = SafeTensors::deserialize(&bytes)?;
    let t = file.tensor(name)?;
    Ok((t.dtype(), t.shape().to_vec(), t.data().to_vec()))
}

fn i64s(data: &[u8]) -> Vec<i64> {
    data.as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect()
}

/// The recorded run `cell`'s prompt and its keyframe image tokens (`t * h * w / 4` per image grid).
fn recorded_presentation(s0: &std::path::Path, cell: &str) -> Result<(String, Vec<usize>)> {
    let run = s0.join(format!("{cell}-bf16"));
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(run.join("meta.json"))?)?;
    let prompt = meta["prompt"].as_str().context("meta prompt")?.to_owned();
    let (_, shape, grid) = recorded(&run.join("text.safetensors"), "image_grid_thw")?;
    ensure!(
        shape.len() == 2 && shape[1] == 3,
        "image_grid_thw {shape:?}"
    );
    let tokens = i64s(&grid)
        .chunks(3)
        .map(|g| (g[0] * g[1] * g[2]) as usize / 4)
        .collect();
    Ok((prompt, tokens))
}

/// The native presentation of the recorded prompt and image grids equals the recorded token ids and text-row
/// tags of cells A, P, B and D (D: two keyframes); control: one prompt character changed changes the ids.
#[test]
#[ignore = "FF_MODEL, FF_H3_S0, FF_H3_N9"]
fn minimax_h3_presentation_matches_the_recorded_tokens() -> Result<()> {
    let (model, s0, _) = producer_env()?;
    let tokenizer = flyingfish::serve::detok::Shared::load(&model.join("text_encoder"))?;
    for cell in ["A", "P", "B", "D"] {
        let (prompt, image_tokens) = recorded_presentation(&s0, cell)?;
        let (ids, tags) = flyingfish::minimax_h3::presentation(&tokenizer, &prompt, &image_tokens)?;
        let run = s0.join(format!("{cell}-bf16"));
        let want: Vec<u32> = i64s(&recorded(&run.join("text.safetensors"), "token_ids")?.2)
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let token_tags = i64s(&recorded(&run.join("layout.safetensors"), "token_tags")?.2);
        let rows = i64s(&recorded(&run.join("layout.safetensors"), "text_indices")?.2);
        let want_tags: Vec<u8> = rows.iter().map(|&r| token_tags[r as usize] as u8).collect();
        println!(
            "H3_PRESENTATION cell={cell} keyframes={} tokens={} ids_equal={} tags_equal={}",
            image_tokens.len(),
            ids.len(),
            ids == want,
            tags == want_tags
        );
        ensure!(
            ids == want && tags == want_tags,
            "cell {cell}: presentation differs from the recording"
        );
        let mut changed = prompt.clone();
        changed.replace_range(0..1, "f");
        let (control, _) =
            flyingfish::minimax_h3::presentation(&tokenizer, &changed, &image_tokens)?;
        ensure!(
            control != want,
            "cell {cell}: a changed prompt kept the recorded ids"
        );
    }
    println!("H3_PRESENTATION_GATE PASS cells=4 control=FAIL_AS_REQUIRED");
    Ok(())
}

/// The native canvas equals the model definition's `resolve_canvas_size` table of the recorded freeze.
#[test]
#[ignore = "FF_MODEL, FF_H3_S0, FF_H3_N9"]
fn minimax_h3_canvas_matches_the_definition_table() -> Result<()> {
    let (model, _, n9) = producer_env()?;
    let spec = H3Spec::read(&model)?;
    let table: serde_json::Value = serde_json::from_slice(&fs::read(n9.join("canvas.json"))?)?;
    let rows = table["rows"].as_array().context("canvas rows")?;
    for row in rows {
        let v = |i: usize| row[i].as_f64().context("canvas row value");
        let got = flyingfish::minimax_h3::canvas_size(&spec, v(0)?, v(1)?)?;
        let want = (v(2)? as usize, v(3)? as usize);
        ensure!(
            got == want,
            "aspect {}:{} gives {got:?}, the definition {want:?}",
            v(0)?,
            v(1)?
        );
    }
    println!("H3_CANVAS_TABLE PASS rows={}", rows.len());
    Ok(())
}

/// The text encoder's image processor on the recorded canvas u8 reproduces the recorded `pixel_values` and grid
/// (cells A and B, exact); the native keyframe (decode + Lanczos-3 of the source JPEG) lies within the frozen floor of
/// the recorded canvas (max_abs at most twice the freeze's combined floor; the differing fraction is diagnostic).
/// Control: the native keyframe shifted one pixel horizontally must exceed the max_abs bound by at least 10x in every
/// cell; otherwise the keyframe comparison is a measurement only (the pixel_values check still gates).
#[test]
#[ignore = "FF_MODEL, FF_H3_S0, FF_H3_N9"]
fn minimax_h3_image_producers_match_the_recording() -> Result<()> {
    let (model, s0, n9) = producer_env()?;
    let floor: serde_json::Value = serde_json::from_slice(&fs::read(n9.join("floor.json"))?)?;
    let combined = |key: &str| -> Result<f64> {
        ["i2va_test_1_chef.jpg", "i2va_test_11_rally_car.jpg"]
            .iter()
            .map(|name| {
                floor[name]["combined_floor"][key]
                    .as_f64()
                    .context("combined floor")
            })
            .try_fold(0f64, |m, v| Ok(m.max(v?)))
    };
    let (max_bound, fraction_bound) = (
        2.0 * combined("max_abs")?,
        2.0 * combined("differing_fraction")?,
    );
    let processor = flyingfish::serve::image::Processor::load(&model.join("text_encoder"), None)?
        .context("text encoder image processor")?;
    let encoder = model.join("text_encoder");
    let tokenizer = flyingfish::serve::detok::Shared::load(&encoder)?;
    let (mut detected_all, mut within_all) = (true, true);
    for cell in ["A", "B"] {
        let run = s0.join(format!("{cell}-bf16"));
        let (_, shape, planes) = recorded(&run.join("keyframes.safetensors"), "k0.pixels")?;
        let (height, width) = (shape[3], shape[4]);
        let plane = height * width;
        let pixels: Vec<u8> = (0..plane)
            .flat_map(|p| (0..3).map(move |c| (c, p)))
            .map(|(c, p)| planes[c * plane + p])
            .collect();
        let canvas = flyingfish::serve::image::RgbImage {
            width,
            height,
            pixels,
        };
        let packed = processor.prepare_rgb(&canvas)?;
        let (_, _, want) = recorded(&run.join("text.safetensors"), "pixel_values")?;
        let want: Vec<f32> = want
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let grid = i64s(&recorded(&run.join("text.safetensors"), "image_grid_thw")?.2);
        let grid_equal = packed
            .grids
            .iter()
            .flat_map(|g| [g.t as i64, g.h as i64, g.w as i64])
            .collect::<Vec<_>>()
            == grid;
        println!(
            "H3_IMAGE_PRODUCER cell={cell} pixel_values_equal={} grid_equal={grid_equal}",
            packed.pixel_values == want
        );
        ensure!(
            packed.pixel_values == want && grid_equal,
            "cell {cell}: pixel_values differ from the recording"
        );
        let meta: serde_json::Value = serde_json::from_slice(&fs::read(run.join("meta.json"))?)?;
        let source = flyingfish::serve::image::decode_image(
            &fs::read(meta["cell"]["image"].as_str().context("meta image")?)?,
            Some("image/jpeg"),
        )?;
        let (prompt, _) = recorded_presentation(&s0, cell)?;
        let request = flyingfish::minimax_h3::prepare_i2va(
            &model,
            &prompt,
            &source,
            (124, 42),
            (8, (6.0, 3.0)),
            (&encoder, &tokenizer),
        )?;
        ensure!(
            request.height == height && request.width == width,
            "canvas {}x{}",
            request.height,
            request.width
        );
        let diff: Vec<u8> = request.keyframes[0]
            .1
            .iter()
            .zip(&planes)
            .map(|(&a, &b)| a.abs_diff(b))
            .collect();
        let max = f64::from(*diff.iter().max().context("empty keyframe")?);
        let fraction = diff.iter().filter(|&&d| d > 0).count() as f64 / diff.len() as f64;
        let mean = diff.iter().map(|&d| f64::from(d)).sum::<f64>() / diff.len() as f64;
        let ok = max <= max_bound;
        println!(
            "H3_IMAGE_PRODUCER cell={cell} keyframe max_abs={max} bound={max_bound} within={ok} differing_fraction={fraction:.6} (diagnostic, floor x2 {fraction_bound:.6}) mean_abs={mean:.6} native_pixel_values_equal={}",
            request.pixel_values == want
        );
        within_all &= ok;
        let shifted_max = (0..request.keyframes[0].1.len())
            .map(|i| {
                let x = i % width;
                let from = if x + 1 < width { i + 1 } else { i };
                request.keyframes[0].1[from].abs_diff(planes[i])
            })
            .max()
            .context("empty keyframe")?;
        let detected = f64::from(shifted_max) > 10.0 * max_bound;
        println!(
            "H3_IMAGE_PRODUCER cell={cell} one-pixel-shift control max_abs={shifted_max} required>{} detected={detected}",
            10.0 * max_bound
        );
        detected_all &= detected;
    }
    if detected_all {
        ensure!(within_all, "native keyframe outside the frozen floor");
        println!("H3_IMAGE_PRODUCER_GATE PASS cells=2 keyframe=GATED control=DETECTED");
    } else {
        println!(
            "H3_IMAGE_PRODUCER_GATE PASS cells=2 keyframe=MEASUREMENT within={within_all} control=NOT_DETECTED_AT_10X"
        );
    }
    Ok(())
}

fn image_spec() -> Result<ImageSpec> {
    ImageSpec::parse(&serde_json::from_str(include_str!(
        "data/minimax-h3-image-transformer-config.json"
    ))?)
}

fn image_json() -> Result<serde_json::Value> {
    Ok(serde_json::from_str(include_str!(
        "data/minimax-h3-image-transformer-config.json"
    ))?)
}

#[test]
fn minimax_h3_image_config_matches_the_published_transformer() -> Result<()> {
    let spec = image_spec()?;
    ensure!(
        spec.hidden == 5376
            && spec.heads == 56
            && spec.head_dim == 128
            && spec.layers == 50
            && spec.refiner_layers == 2
            && spec.ffn == 14336
            && spec.row_width() == 96
            && spec.text_dim == 5120
            && spec.freq_dim == 256
            && spec.time_hidden == 5376
            && spec.time_dim == 2688
            && spec.rope_freq_dim == 16
            && spec.pdd_heads == 6
            && spec.patch == [1, 2, 2]
            && spec.block_linears().len() == 312
            && IMAGE_TAG == 0
            && TEXT_TAG == 1,
        "unexpected MiniMax-H3-Image geometry: {spec:?}"
    );
    let vae = ImageVaeSpec::parse(&serde_json::from_str(include_str!(
        "data/minimax-h3-image-vae-config.json"
    ))?)?;
    ensure!(
        (
            vae.dim,
            vae.layers,
            vae.heads,
            vae.head_dim,
            vae.registers,
            vae.ffn,
            vae.rope_dims
        ) == (1024, 24, 16, 64, 4, 4096, 32)
            && vae.spatial_ratio == 16
            && vae.temporal_ratio == 4
            && vae.latent_channels == 24
            && vae.latents_mean.len() == 24
            && vae.latents_std.len() == 24,
        "unexpected MiniMax-H3-Image VAE geometry: {vae:?}"
    );
    let mut unknown = image_json()?;
    unknown["audio_in_channels"] = 32.into();
    ensure!(ImageSpec::parse(&unknown).is_err(), "accepted an audio key");
    unknown = image_json()?;
    unknown["num_pdd_heads"] = 5.into();
    ensure!(
        ImageSpec::parse(&unknown).is_err(),
        "accepted a head count other than the six evaluations"
    );
    unknown = image_json()?;
    unknown["_class_name"] = "MiniMaxH3Transformer3DModel".into();
    ensure!(
        ImageSpec::parse(&unknown).is_err(),
        "accepted the video class"
    );
    let mut vae_json: serde_json::Value =
        serde_json::from_str(include_str!("data/minimax-h3-image-vae-config.json"))?;
    vae_json["clip_length"] = 17.into();
    ensure!(
        ImageVaeSpec::parse(&vae_json).is_err(),
        "accepted a video VAE key"
    );
    Ok(())
}

#[test]
fn minimax_h3_image_canvas_matches_the_definition_table() -> Result<()> {
    let spec = image_spec()?;
    let rows = |h: usize, w: usize| (h / 32) * (w / 32);
    for (height, width, canvas_h, canvas_w) in [
        (4096, 4096, 4096, 4096),
        (1024, 1024, 2048, 2048),
        (768, 1280, 1600, 2656),
        (4736, 3552, 4736, 3552),
        (5472, 3072, 5472, 3072),
        (6272, 2688, 6272, 2688),
    ] {
        let got = image_canvas(&spec, height, width, IMAGE_MIN_GENERATION_AREA)?;
        ensure!(
            got == (canvas_h, canvas_w) && rows(got.0, got.1) == rows(canvas_h, canvas_w),
            "{height}x{width} -> {got:?}"
        );
    }
    ensure!(
        image_canvas(&spec, 512, 512, 1024)? == (512, 512),
        "512 with min area 1024 was scaled"
    );
    ensure!(
        image_canvas(&spec, 0, 512, 1024).is_err()
            && image_canvas(&spec, 512, 512, 1023).is_err()
            && image_canvas(&spec, 512, 512, 4096 * 4096 + 1).is_err(),
        "accepted an illegal canvas input"
    );
    Ok(())
}

#[test]
fn minimax_h3_image_reference_extent_and_presentation() -> Result<()> {
    let spec = image_spec()?;
    ensure!(
        image_reference_size((44, 20), (32, 64), 8)? == (72, 32)
            && image_reference_size((100, 80), (32, 64), 8)? == (80, 64)
            && image_reference_size((60, 50), (32, 64), 8)? == (60, 50)
            && image_reference_size((22, 16), (32, 64), 8)? == (48, 32)
            && image_reference_size((18, 16), (32, 64), 8)? == (32, 32)
            && image_reference_size((1100, 1030), (1024, 2048), 32)? == (1100, 1030)
            && image_reference_size((3000, 2000), (1024, 1024), 32)? == (1536, 1024),
        "reference size"
    );
    ensure!(
        image_reference_size((16, 40), (32, 64), 32).is_err(),
        "accepted a side shorter than the multiple"
    );
    ensure!(
        image_latent_extent(&spec, 2048, 2048)? == (128, 128)
            && image_reference_latent_extent(&spec, 1200, 1500)? == (74, 92)
            && image_latent_extent(&spec, 1500, 1500).is_err(),
        "latent extent"
    );
    ensure!(
        image_picture_label(0) == "Picture 1: " && !image_picture_label(0).contains('<'),
        "picture label"
    );
    let (ids, tags) = image_edit_rows(&[&[1, 2]], &[&[9, 9, 9]], &[3, 4, 5])?;
    ensure!(
        ids == [1, 2, 9, 9, 9, 3, 4, 5]
            && tags
                == [
                    TEXT_TAG, TEXT_TAG, IMAGE_TAG, IMAGE_TAG, IMAGE_TAG, TEXT_TAG, TEXT_TAG,
                    TEXT_TAG
                ],
        "edit rows"
    );
    let long = vec![7u32; 4097];
    let prompt = vec![8u32; 4097];
    let (ids, tags) = image_edit_rows(&[&long], &[&[9, 9]], &prompt)?;
    ensure!(
        ids.len() == 8194
            && ids[..4096].iter().all(|&id| id == 7)
            && ids[4096..4098] == [9, 9]
            && ids[4098..].iter().all(|&id| id == 8)
            && tags[..4096].iter().all(|&tag| tag == TEXT_TAG)
            && tags[4096..4098].iter().all(|&tag| tag == IMAGE_TAG)
            && tags[4098..].iter().all(|&tag| tag == TEXT_TAG)
            && image_edit_rows(&[&[1]], &[&[9]], &[]).is_err()
            && image_text_rows(&[]).is_err(),
        "edit truncation"
    );
    let canvas = [0.0f32, 0.5, 1.0, -0.2, 1.2, 0.25];
    ensure!(
        image_rgb8(&canvas, [2, 1], [2, 1])? == [0, 127, 255, 0, 255, 63]
            && image_rgb8(&[0.0, 0.0, f32::NAN], [1, 1], [1, 1]).is_err(),
        "rgb8 truncation"
    );
    let wide = vec![0.5f32; 12];
    let quant: Vec<u8> = wide
        .iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0).trunc() as u8)
        .collect();
    ensure!(
        image_rgb8(&wide, [2, 2], [1, 1])?
            == flyingfish::serve::image::resize_lanczos(
                &quant,
                [2, 2, 3],
                [1, 1],
                flyingfish::serve::image::ResizeRounding::F64,
            )?,
        "rgb8 resize"
    );
    let (frames, h, w) = (1usize, 4, 6);
    let n = spec.in_channels * frames * h * w;
    let values: Vec<f32> = (0..n).map(|i| (i * 17 % 251) as f32 + 0.125).collect();
    let rows = patchify_latents(&values, (spec.in_channels, frames, h, w), spec.patch);
    ensure!(
        unpatchify_latents(&rows, (spec.in_channels, frames, h, w), spec.patch) == values,
        "patch roundtrip"
    );
    let mut swapped = rows.clone();
    swapped.swap(0, 1);
    ensure!(
        unpatchify_latents(&swapped, (spec.in_channels, frames, h, w), spec.patch) != values,
        "patch column order"
    );
    Ok(())
}

/// Edit layout: 5 text rows, one 14x22 reference latent (77 rows), a 32x32 target (256 rows).
fn image_edit_layout(spec: &ImageSpec) -> Result<ImageLayout> {
    image_layout(
        spec,
        &[TEXT_TAG, TEXT_TAG, IMAGE_TAG, TEXT_TAG, TEXT_TAG],
        &[(14, 22)],
        32,
        32,
    )
}

#[test]
fn minimax_h3_image_layout_matches_the_frozen_coordinates() -> Result<()> {
    let spec = image_spec()?;
    let p = |layout: &ImageLayout, row: usize| f64_bits(layout.position_ids[row]);
    let edit = image_edit_layout(&spec)?;
    ensure!(
        edit.rows() == 338
            && edit.reference_rows == 77
            && edit.text_indices.len() == 5
            && edit.image_indices.len() == 333
            && edit.image_indices[0] == 5
            && edit.token_tags[2] == IMAGE_TAG
            && edit.token_tags[4] == TEXT_TAG
            && edit.token_tags[5] == IMAGE_TAG
            && edit.token_tags[82] == IMAGE_TAG,
        "edit extents"
    );
    ensure!(
        p(&edit, 2) == [0x4000000000000000, 0, 0]
            && p(&edit, 5) == [0x4014000000000000, 0x4009e42dc6c100ac, 0xc0103a6e518ced30]
            && p(&edit, 81) == [0x4014000000000000, 0x40391de9a08a323a, 0x4040348576e2c6ce]
            && p(&edit, 82) == [0x4018000000000000, 0, 0]
            && p(&edit, 83) == [0x4018000000000000, 0, 0x4000000000000000]
            && p(&edit, 337) == [0x4018000000000000, 0x403e000000000000, 0x403e000000000000],
        "edit coordinates"
    );
    let t2i = image_layout(&spec, &[TEXT_TAG; 7], &[], 32, 32)?;
    ensure!(
        t2i.rows() == 263
            && t2i.reference_rows == 0
            && p(&t2i, 7) == [0x401c000000000000, 0, 0]
            && p(&t2i, 22) == [0x401c000000000000, 0, 0x403e000000000000]
            && p(&t2i, 262) == [0x401c000000000000, 0x403e000000000000, 0x403e000000000000],
        "text2image coordinates"
    );
    ensure!(
        image_layout(&spec, &[AUDIO_TAG], &[], 32, 32).is_err()
            && image_layout(&spec, &[TEXT_TAG], &[(14, 21)], 32, 32).is_err(),
        "accepted an illegal layout"
    );
    let schedule = ImageSchedule::published()?;
    let plan = image_row_plan(&edit, &schedule)?;
    let bits = |step: &RowTimesteps| {
        step.timesteps
            .iter()
            .map(|t| t.to_bits())
            .collect::<Vec<_>>()
    };
    ensure!(plan.len() == 6, "evaluation count");
    ensure!(
        bits(&plan[0]) == [0, 0x3f7fbe77]
            && bits(&plan[5]) == [0x3f449b11, 0x3f7fbe77]
            && plan
                .iter()
                .all(|step| { [step.indices[0], step.indices[5], step.indices[82]] == [0, 1, 0] }),
        "published row timesteps"
    );
    let adaln = edit.adaln_indices(&plan[0]);
    ensure!(
        [adaln[0], adaln[5], adaln[82]] == [1, 3, 0],
        "AdaLN indices at step 0"
    );
    let table = AdalnPlan::from_tags(&edit.token_tags, &plan)?;
    ensure!(
        table.row_pairs.len() == plan.len()
            && table
                .row_pairs
                .iter()
                .zip(&table.row_timesteps)
                .zip(&plan)
                .all(|((pairs, times), step)| {
                    pairs.len() == edit.rows()
                        && times.len() == edit.rows()
                        && pairs
                            .iter()
                            .zip(times)
                            .zip(&edit.token_tags)
                            .all(|((&pair, &time), &tag)| table.pairs[pair as usize] == (time, tag))
                        && step.indices.iter().zip(times).all(|(&local, &time)| {
                            table.timesteps[time as usize].to_bits()
                                == step.timesteps[local as usize].to_bits()
                        })
                }),
        "image AdaLN pair table"
    );
    let above = image_row_timesteps(&edit, f32::from_bits(0x3f7fdf3b))?;
    let above_adaln = edit.adaln_indices(&above);
    ensure!(
        bits(&above) == [0x3f7fbe77, 0x3f7fdf3b]
            && [above.indices[0], above.indices[5], above.indices[82]] == [1, 0, 1]
            && [above_adaln[0], above_adaln[5], above_adaln[82]] == [4, 0, 3],
        "a timestep above 0.999 lifted the reference rows"
    );
    Ok(())
}

#[test]
fn minimax_h3_image_schedule_matches_the_published_sigmas() -> Result<()> {
    let schedule = ImageSchedule::published()?;
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    ensure!(
        bits(&schedule.sigmas)
            == [
                0x3f800000, 0x3f77afa2, 0x3f633661, 0x3f400000, 0x3f0863df, 0x3e6d93bc, 0
            ]
            && bits(&schedule.timesteps)
                == [
                    0, 0x3d0505e0, 0x3de64cf8, 0x3e800000, 0x3eef3842, 0x3f449b11
                ],
        "published grid {:?} {:?}",
        schedule.sigmas,
        schedule.timesteps
    );
    ensure!(
        bits(&Schedule::new(7, 12.0)?.sigmas) != bits(&schedule.sigmas)
            && bits(&Schedule::new(7, 1.0)?.sigmas) != bits(&schedule.sigmas),
        "image grid matched a shifted linspace"
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only published image checkpoint audit; set FF_H3_IMAGE"]
fn minimax_h3_image_manifest_matches_the_published_checkpoint() -> Result<()> {
    let model = PathBuf::from(env::var_os("FF_H3_IMAGE").context("FF_H3_IMAGE missing")?);
    let spec = ImageSpec::read(&model)?;
    let manifest = MappedCheckpoint::open_component(
        &model.join("transformer_diffusers"),
        "diffusion_pytorch_model",
    )?
    .minimax_h3_image_manifest(&spec)?;
    let f32_count = manifest
        .entries
        .values()
        .filter(|entry| entry.dtype == Dtype::F32)
        .count();
    let dormant = manifest
        .entries
        .values()
        .filter(|entry| entry.scope == TensorScope::Dormant)
        .count();
    ensure!(
        manifest.entries.len() == 644 && f32_count == 18 && dormant == 100,
        "manifest {} entries, {f32_count} F32, {dormant} dormant",
        manifest.entries.len()
    );
    ensure!(
        manifest.entries.contains_key("pdd_proj_out.5.weight")
            && manifest.entries["pdd_proj_out.5.weight"].shape == [96, 5376]
            && !manifest.entries.keys().any(|name| name.contains("audio")),
        "published head set"
    );
    println!("H3_IMAGE_MANIFEST PASS tensors=644 f32=18 dormant=100");
    Ok(())
}

struct Image512Cell {
    name: &'static str,
    cross_max_abs: f64,
    cross_rmse: f64,
}

const IMAGE_512_EPS: f64 = 1e-6;

/// Cross-device pair of the 512 canvas. Same-box repeats are bit-identical, so each tau is
/// `max(2 * this pair, 1e-6)`.
const IMAGE_512_CELLS: &[Image512Cell] = &[
    Image512Cell {
        name: "conditioner_edit",
        cross_max_abs: 10964.0,
        cross_rmse: 4.837_434_178_563_576,
    },
    Image512Cell {
        name: "conditioner_edit_pixel",
        cross_max_abs: 19423.0,
        cross_rmse: 8.556_175_050_112_666,
    },
    Image512Cell {
        name: "conditioner_edit_two",
        cross_max_abs: 14804.0,
        cross_rmse: 4.628_175_131_716_904,
    },
    Image512Cell {
        name: "conditioner_t2i",
        cross_max_abs: 2.0,
        cross_rmse: 5.6267461982255844e-2,
    },
    Image512Cell {
        name: "dit_edit_step0",
        cross_max_abs: 4.986_862_897_872_925,
        cross_rmse: 1.7005365820597132e-1,
    },
    Image512Cell {
        name: "dit_step0",
        cross_max_abs: 7.214_647_103_101_015e-1,
        cross_rmse: 5.7145887678887466e-2,
    },
    Image512Cell {
        name: "dit_step5",
        cross_max_abs: 2.703_127_861_022_949e-1,
        cross_rmse: 2.1146607018288893e-2,
    },
    Image512Cell {
        name: "euler_edit_step0",
        cross_max_abs: 2.859_330_177_307_129e-2,
        cross_rmse: 1.3387505749533405e-3,
    },
    Image512Cell {
        name: "euler_step0",
        cross_max_abs: 2.343_052_625_656_128e-2,
        cross_rmse: 1.8558872180865057e-3,
    },
    Image512Cell {
        name: "vae_decode",
        cross_max_abs: 3.921_568_393_707_275e-3,
        cross_rmse: 1.5944132011252836e-5,
    },
    Image512Cell {
        name: "vae_encode_one",
        cross_max_abs: 0.0,
        cross_rmse: 0.0,
    },
    Image512Cell {
        name: "vae_encode_pixel",
        cross_max_abs: 0.0,
        cross_rmse: 0.0,
    },
];

const IMAGE_512_EXACT: &[&str] = &[
    "conditioner_edit_pixel_tags",
    "conditioner_edit_tags",
    "conditioner_edit_two_tags",
    "conditioner_t2i_tags",
];

fn image_512_tau(cross: f64) -> f64 {
    (2.0 * cross).max(IMAGE_512_EPS)
}

struct Image512Capture {
    f32: BTreeMap<String, Vec<f32>>,
    i64: BTreeMap<String, Vec<i64>>,
    shape: BTreeMap<String, Vec<usize>>,
}

fn image_512_capture(path: &Path) -> Result<Image512Capture> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let file = SafeTensors::deserialize(&bytes)?;
    let mut capture = Image512Capture {
        f32: BTreeMap::new(),
        i64: BTreeMap::new(),
        shape: BTreeMap::new(),
    };
    for name in file.names() {
        let tensor = file.tensor(name)?;
        capture
            .shape
            .insert(name.to_owned(), tensor.shape().to_vec());
        match tensor.dtype() {
            Dtype::F32 => {
                let (chunks, rest) = tensor.data().as_chunks::<4>();
                ensure!(rest.is_empty(), "{name} trailing bytes");
                capture.f32.insert(
                    name.to_owned(),
                    chunks.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                );
            }
            Dtype::I64 => {
                let (chunks, rest) = tensor.data().as_chunks::<8>();
                ensure!(rest.is_empty(), "{name} trailing bytes");
                capture.i64.insert(
                    name.to_owned(),
                    chunks.iter().map(|b| i64::from_le_bytes(*b)).collect(),
                );
            }
            other => bail!("{name} dtype {other:?}"),
        }
    }
    Ok(capture)
}

fn image_512_error(left: &[f32], right: &[f32]) -> Result<(f64, f64)> {
    flyingfish::verify::max_abs_rmse("h3.image512", left, right)
}

fn image_512_bits_equal(left: &[f32], right: &[f32]) -> Result<bool> {
    Ok(flyingfish::verify::bit_mismatches("h3.image512.bits", left, right)? == 0)
}

fn image_512_close(measured: f64, frozen: f64) -> bool {
    if frozen == 0.0 {
        measured == 0.0
    } else {
        (measured - frozen).abs() <= 1e-9 * frozen.abs()
    }
}

/// The 512 reference pair matches the frozen cross-device floor. Same-box repeats are bit-identical.
#[test]
#[ignore = "FF_H3_IMAGE_DEVICE0 and FF_H3_IMAGE_DEVICE1, each with a.safetensors and b.safetensors"]
fn minimax_h3_image_512_floor_matches_the_frozen_pair() -> Result<()> {
    let device0 = PathBuf::from(env::var_os("FF_H3_IMAGE_DEVICE0").context("FF_H3_IMAGE_DEVICE0")?);
    let device1 = PathBuf::from(env::var_os("FF_H3_IMAGE_DEVICE1").context("FF_H3_IMAGE_DEVICE1")?);
    let (a0, b0) = (
        image_512_capture(&device0.join("a.safetensors"))?,
        image_512_capture(&device0.join("b.safetensors"))?,
    );
    let (a1, b1) = (
        image_512_capture(&device1.join("a.safetensors"))?,
        image_512_capture(&device1.join("b.safetensors"))?,
    );
    ensure!(
        a0.shape == b0.shape && a1.shape == b1.shape && a0.shape == a1.shape,
        "pair shapes differ"
    );
    for name in IMAGE_512_EXACT {
        let (left, right) = (
            a0.i64.get(*name).context(*name)?,
            a1.i64.get(*name).context(*name)?,
        );
        ensure!(
            left == right
                && left == b0.i64.get(*name).context(*name)?
                && left == b1.i64.get(*name).context(*name)?,
            "{name} tags differ"
        );
    }
    for cell in IMAGE_512_CELLS {
        let left = a0.f32.get(cell.name).context(cell.name)?;
        let right = a1.f32.get(cell.name).context(cell.name)?;
        let repeat0 = b0.f32.get(cell.name).context(cell.name)?;
        let repeat1 = b1.f32.get(cell.name).context(cell.name)?;
        ensure!(
            image_512_bits_equal(left, repeat0)? && image_512_bits_equal(right, repeat1)?,
            "{} same-box pair differs",
            cell.name
        );
        let (max_abs, rmse) = image_512_error(left, right)?;
        ensure!(
            image_512_close(max_abs, cell.cross_max_abs) && image_512_close(rmse, cell.cross_rmse),
            "{} measured max_abs={max_abs:.16e} rmse={rmse:.16e} frozen max_abs={:.16e} rmse={:.16e}",
            cell.name,
            cell.cross_max_abs,
            cell.cross_rmse
        );
        println!(
            "H3_IMAGE_512_CELL {name} max_abs={max_abs:.8e} rmse={rmse:.8e} tau_max={tau_max:.8e} tau_rmse={tau_rmse:.8e}",
            name = cell.name,
            tau_max = image_512_tau(cell.cross_max_abs),
            tau_rmse = image_512_tau(cell.cross_rmse)
        );
    }
    let names: Vec<_> = a0
        .shape
        .keys()
        .map(String::as_str)
        .filter(|name| !IMAGE_512_EXACT.contains(name))
        .collect();
    ensure!(
        names.len() == IMAGE_512_CELLS.len()
            && IMAGE_512_CELLS
                .iter()
                .all(|cell| names.contains(&cell.name)),
        "cell set {names:?}"
    );
    let edit = a0
        .shape
        .get("conditioner_edit")
        .context("conditioner_edit")?;
    let two = a0
        .shape
        .get("conditioner_edit_two")
        .context("conditioner_edit_two")?;
    ensure!(edit != two, "two-reference conditioner shapes match");
    let tensor = |name: &str| -> Result<&Vec<f32>> { a0.f32.get(name).context(name.to_owned()) };
    let (pixel_max, _) = image_512_error(
        tensor("conditioner_edit")?,
        tensor("conditioner_edit_pixel")?,
    )?;
    let (head_max, _) = image_512_error(tensor("dit_step0")?, tensor("dit_step5")?)?;
    let (vae_max, _) = image_512_error(tensor("vae_encode_one")?, tensor("vae_encode_pixel")?)?;
    let edit_tau = image_512_tau(
        IMAGE_512_CELLS
            .iter()
            .find(|cell| cell.name == "conditioner_edit")
            .context("conditioner_edit")?
            .cross_max_abs,
    );
    let head_tau = image_512_tau(
        IMAGE_512_CELLS
            .iter()
            .find(|cell| cell.name == "dit_step5")
            .context("dit_step5")?
            .cross_max_abs,
    );
    let vae_tau = image_512_tau(0.0);
    println!(
        "H3_IMAGE_512_CONTROL pixel_max={pixel_max:.8e} pixel_gt_10tau={} head_max={head_max:.8e} head_gt_10tau={} vae_max={vae_max:.8e} vae_gt_10tau={}",
        pixel_max > 10.0 * edit_tau,
        head_max > 10.0 * head_tau,
        vae_max > 10.0 * vae_tau
    );
    println!(
        "H3_IMAGE_512_FLOOR PASS cells={} exact={}",
        IMAGE_512_CELLS.len(),
        IMAGE_512_EXACT.len()
    );
    Ok(())
}

/// Counted 4090 budget after the image workspace: free 22375430048, total 24 GiB, host cap 44 GiB.
/// Native BF16 image blocks: the dequant staging and transient are 0. One slot less free is the discriminator.
#[test]
fn minimax_h3_image_4096_placement_matches_the_counted_budget() -> Result<()> {
    let spec = image_spec()?;
    let linears: Vec<_> = spec
        .block_linears()
        .into_iter()
        .filter(|(name, _, _)| name.starts_with("transformer_blocks.0."))
        .collect();
    ensure!(linears.len() == 6, "transformer block linears");
    let mut slot = 0usize;
    let mut largest = 0usize;
    for (_, out, input) in &linears {
        let bytes = out
            .checked_mul(*input)
            .and_then(|n| n.checked_mul(2))
            .context("block linear bytes")?;
        slot = slot.checked_add(bytes).context("block slot bytes")?;
        largest = largest.max(bytes);
    }
    let owned = spec.layers * 2 * (2 * spec.hidden + 2 * spec.head_dim);
    ensure!(
        slot == 770_703_360 && largest == 308_281_344 && owned == 1_100_800,
        "block bytes slot={slot} largest={largest} owned={owned}"
    );
    let layers = vec![slot; spec.layers];
    let free = 22_375_430_048usize;
    let total = 24usize << 30;
    let host_cap = 44usize << 30;
    let device_budget = DensePlacement::device_budget(free, total, owned, 0, 0)?;
    let reserved = 2 * slot + largest + (4usize << 30);
    let host_budget = host_cap
        .checked_sub(reserved)
        .context("host reserve exceeds the 44 GiB cap")?;
    ensure!(
        device_budget == 20_763_716_512
            && host_budget == 41_099_984_896
            && host_budget / slot == 53,
        "budget device={device_budget} host={host_budget}"
    );
    let counts = |plan: &DensePlacement| {
        let resident = plan.slots.iter().filter(|entry| entry.is_none()).count();
        let host = plan.host.iter().filter(|flag| **flag).count();
        let disk = plan
            .slots
            .iter()
            .zip(&plan.host)
            .filter(|(entry, flag)| entry.is_some() && !**flag)
            .count();
        (resident, host, disk)
    };
    let plan = DensePlacement::new(&layers, Some(&layers), device_budget, host_budget)?;
    ensure!(
        counts(&plan) == (24, 26, 0)
            && plan.slot_bytes == slot
            && plan.resident_bytes == 24 * slot
            && plan.host_bytes == 26 * slot
            && plan.disk_bytes == 0,
        "counted placement {:?} resident={} host_bytes={} disk={}",
        counts(&plan),
        plan.resident_bytes,
        plan.host_bytes,
        plan.disk_bytes
    );
    let free_less = free - slot;
    let budget_less = DensePlacement::device_budget(free_less, total, owned, 0, 0)?;
    ensure!(
        budget_less == 19_993_013_152,
        "one-slot budget {budget_less}"
    );
    let less = DensePlacement::new(&layers, Some(&layers), budget_less, host_budget)?;
    ensure!(
        counts(&less) == (23, 27, 0)
            && less.slot_bytes == slot
            && less.resident_bytes == 23 * slot
            && less.host_bytes == 27 * slot
            && less.disk_bytes == 0,
        "one slot less free {:?} resident={} host_bytes={} disk={}",
        counts(&less),
        less.resident_bytes,
        less.host_bytes,
        less.disk_bytes
    );
    let tokens = 128usize;
    let latent = tokens * spec.patch[1];
    let layout = image_layout(&spec, &[TEXT_TAG; 7], &[], latent, latent)?;
    ensure!(
        latent == 256
            && layout.rows() == 7 + tokens * tokens
            && layout.image_indices.len() == tokens * tokens
            && layout.text_indices.len() == 7
            && layout.reference_rows == 0,
        "4096 layout extents"
    );
    ensure!(
        layout
            .text_indices
            .iter()
            .enumerate()
            .all(|(k, &row)| layout.position_ids[row as usize] == [k as f64, 0.0, 0.0]),
        "text position ids"
    );
    ensure!(
        (0..tokens).all(|h| {
            (0..tokens).all(|w| {
                let id = layout.position_ids[7 + h * tokens + w];
                id[0] == 7.0 && id[1] == h as f64 * 0.25 && id[2] == w as f64 * 0.25
            })
        }),
        "spatial position ids"
    );
    Ok(())
}

fn hyperflow_json() -> serde_json::Value {
    serde_json::json!({
        "_class_name": "HyperFlowH3FlashTransformer3DModel",
        "_diffusers_version": "0.0.0",
        "num_attention_heads": 2,
        "attention_head_dim": 128,
        "hidden_size": 256,
        "num_layers": 3,
        "num_refiner_layers": 1,
        "ffn_dim": 256,
        "in_channels": 4,
        "audio_in_channels": 8,
        "patch_size": [1, 2, 2],
        "text_dim": 16,
        "freq_dim": 8,
        "time_embed_hidden_dim": 32,
        "time_embed_dim": 16,
        "rope_freq_dim": 16,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "qk_norm_eps": 1e-5,
        "final_norm_eps": 1e-5,
        "hyperflow_gate": 0.25,
        "dropped_blocks": [1],
        "lowrank_ranks": {"transformer_blocks.2.ff.net.2": 2},
        "auto_map": {},
        "quantization": {
            "method": "int8_convrot",
            "group": 256,
            "linears": [
                "transformer_blocks.0.attn.to_q",
                "transformer_blocks.0.attn.to_k"
            ]
        }
    })
}

#[test]
fn hyperflow_config_reads_the_published_fields_without_defaults() -> Result<()> {
    let mut mini = spec()?;
    mini.hyperflow_gate = Some(0.25);
    ensure!(mini.is_hyperflow().is_err(), "partial fields");
    let spec = H3Spec::parse(&hyperflow_json())?;
    ensure!(spec.is_hyperflow()?, "HyperFlow class");
    assert_eq!(Geometry::resolve(&spec, 768, 1344, 360)?.frames, 362);
    assert!(Geometry::resolve(&spec, 768, 1344, 363).is_err());
    ensure!(
        spec.hyperflow_gate == Some(0.25),
        "gate {:?}",
        spec.hyperflow_gate
    );
    ensure!(spec.dropped_blocks.as_deref() == Some(&[1][..]), "dropped");
    let linears = spec.block_linears();
    ensure!(linears.len() == 18, "kept linears {}", linears.len());
    ensure!(
        linears
            .iter()
            .all(|(name, _, _)| !name.starts_with("transformer_blocks.1.")),
        "dropped block listed"
    );
    let mut int8 = 0;
    let mut low = 0;
    for (name, _, _) in &linears {
        match spec.linear_storage(name)? {
            LinearStorage::Int8 { group } => {
                ensure!(group == 256, "group {group}");
                int8 += 1;
            }
            LinearStorage::LowRank { rank } => {
                ensure!(rank == 2, "rank {rank}");
                low += 1;
            }
            LinearStorage::Dense => {}
        }
    }
    ensure!(int8 == 2 && low == 1, "roles int8 {int8} low {low}");
    let mut missing = hyperflow_json();
    missing
        .as_object_mut()
        .context("object")?
        .remove("hyperflow_gate");
    ensure!(H3Spec::parse(&missing).is_err(), "missing gate defaulted");
    let mut partial = hyperflow_json();
    partial
        .as_object_mut()
        .context("object")?
        .remove("auto_map");
    ensure!(H3Spec::parse(&partial).is_err(), "missing auto_map");
    let mut group = hyperflow_json();
    group["quantization"]["group"] = 128.into();
    ensure!(H3Spec::parse(&group).is_err(), "group 128");
    let mut both = hyperflow_json();
    both["quantization"]["linears"]
        .as_array_mut()
        .context("linears")?
        .push("transformer_blocks.2.ff.net.2".into());
    ensure!(H3Spec::parse(&both).is_err(), "name in both sets");
    let mut dropped = hyperflow_json();
    dropped["quantization"]["linears"]
        .as_array_mut()
        .context("linears")?
        .push("transformer_blocks.1.attn.to_v".into());
    ensure!(H3Spec::parse(&dropped).is_err(), "name on a dropped block");
    let mut other = hyperflow_json();
    other["quantization"]["linears"]
        .as_array_mut()
        .context("linears")?
        .push("proj_in".into());
    ensure!(H3Spec::parse(&other).is_err(), "non-block linear");
    let mut duplicate = hyperflow_json();
    duplicate["quantization"]["linears"]
        .as_array_mut()
        .context("linears")?
        .push("transformer_blocks.0.attn.to_q".into());
    ensure!(H3Spec::parse(&duplicate).is_err(), "duplicate int8 name");
    let mut bf16_json = hyperflow_json();
    bf16_json
        .as_object_mut()
        .context("object")?
        .remove("quantization");
    let bf16 = H3Spec::parse(&bf16_json)?;
    ensure!(
        bf16.is_hyperflow()?
            && bf16.int8_convrot.is_none()
            && bf16.linear_storage("transformer_blocks.0.attn.to_q")? == LinearStorage::Dense
            && bf16.linear_storage("transformer_blocks.2.ff.net.2")?
                == LinearStorage::LowRank { rank: 2 },
        "fl2va_bf16 roles"
    );
    let mut only_quant = mini;
    only_quant.hyperflow_gate = None;
    only_quant.int8_convrot = Some((256, BTreeSet::new()));
    ensure!(
        only_quant.is_hyperflow().is_err(),
        "quantization without HyperFlow fields"
    );
    Ok(())
}

fn pair_bits(steps: &[FlowStep]) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    (
        steps.iter().map(|step| step.video_t.to_bits()).collect(),
        steps.iter().map(|step| step.video_r.to_bits()).collect(),
        steps.iter().map(|step| step.audio_t.to_bits()).collect(),
        steps.iter().map(|step| step.audio_r.to_bits()).collect(),
    )
}

#[test]
fn hyperflow_steps_match_the_shifted_4_6_8_grids() -> Result<()> {
    let four = hyperflow_steps(4)?;
    let six = hyperflow_steps(6)?;
    let eight = hyperflow_steps(8)?;
    ensure!(
        (four.len(), six.len(), eight.len()) == (4, 6, 8),
        "forward count"
    );
    ensure!(
        pair_bits(&four)
            == (
                vec![0, 1025067536, 1048187984, 1060110372],
                vec![1025067536, 1048187984, 1060110372, 1065353216],
                vec![0, 1040830728, 1058035013, 1063641270],
                vec![1040830728, 1058035013, 1063641270, 1065353216],
            ),
        "4-step bits {:?}",
        pair_bits(&four)
    );
    ensure!(
        pair_bits(&six)
            == (
                vec![
                    0, 1015944480, 1034866656, 1051100780, 1058890234, 1062684710
                ],
                vec![
                    1015944480, 1034866656, 1051100780, 1058890234, 1062684710, 1065353216
                ],
                vec![
                    0, 1032261168, 1049308268, 1059623432, 1063080981, 1064595728
                ],
                vec![
                    1032261168, 1049308268, 1059623432, 1063080981, 1064595728, 1065353216
                ],
            ),
        "6-step bits {:?}",
        pair_bits(&six)
    );
    ensure!(
        pair_bits(&eight)
            == (
                vec![
                    0, 1002934400, 1015068544, 1024131280, 1033734616, 1042875616, 1050359350,
                    1057488840
                ],
                vec![
                    1002934400, 1015068544, 1024131280, 1033734616, 1042875616, 1050359350,
                    1057488840, 1065353216
                ],
                vec![
                    0, 1019476896, 1031133280, 1039946080, 1048576000, 1055004180, 1059230366,
                    1062321156
                ],
                vec![
                    1019476896, 1031133280, 1039946080, 1048576000, 1055004180, 1059230366,
                    1062321156, 1065353216
                ],
            ),
        "8-step bits {:?}",
        pair_bits(&eight)
    );
    for steps in [&four[..], &six[..], &eight[..]] {
        ensure!(
            steps.iter().all(|step| {
                step.keyframe_t.to_bits() == 1065336439
                    && step.keyframe_r.to_bits() == 1065336439
                    && step.reference_t == 1.0
                    && step.reference_r == 1.0
            }),
            "keyframe or reference pair"
        );
    }
    ensure!(
        hyperflow_steps(5).is_err() && hyperflow_steps(9).is_err() && hyperflow_steps(0).is_err(),
        "unknown step count"
    );
    Ok(())
}

#[test]
fn hyperflow_temb_and_dropped_block_and_lowrank_pad() -> Result<()> {
    let mixed = mix_temb(4.0, 8.0, 0.25);
    ensure!(mixed == 5.0, "temb {mixed}");
    ensure!(mixed != 4.0 + (8.0 - 4.0), "gate omitted");
    let input = [1.0f32, -2.0, 0.5];
    ensure!(dropped_block(&input) == input, "dropped block");
    let residual: Vec<f32> = input.iter().map(|value| value + 1.0).collect();
    ensure!(residual != dropped_block(&input), "residual mutant");
    let down = [1.0f32, 2.0, 3.0, 4.0];
    let up = [5.0f32, 6.0, 7.0, 8.0];
    let x = [0.5f32, -1.0];
    let product = |down: &[f32], up: &[f32], rank: usize| -> [f32; 2] {
        let mut hidden = vec![0.0f32; rank];
        for row in 0..rank {
            hidden[row] = down[row * 2] * x[0] + down[row * 2 + 1] * x[1];
        }
        let mut y = [0.0f32; 2];
        for column in 0..2 {
            for row in 0..rank {
                y[column] += up[column * rank + row] * hidden[row];
            }
        }
        y
    };
    let original = product(&down, &up, 2);
    let (padded_down, padded_up) = pad_lowrank(&down, &up, 2, 2, 2, 8)?;
    ensure!(
        padded_down.len() == 16 && padded_up.len() == 16,
        "pad extents {} {}",
        padded_down.len(),
        padded_up.len()
    );
    ensure!(
        padded_down[4..].iter().all(|value| *value == 0.0)
            && (0..2).all(|column| (2..8).all(|row| padded_up[column * 8 + row] == 0.0)),
        "pad is not zero"
    );
    let padded = product(&padded_down, &padded_up, 8);
    ensure!(padded == original, "padded product {padded:?} {original:?}");
    let layout = PackedLayout {
        position_ids: vec![[0.0; 3]; 4],
        token_tags: vec![TEXT_TAG, VIDEO_TAG, AUDIO_TAG, VIDEO_TAG],
        video_indices: vec![1, 3],
        audio_indices: vec![2],
        text_indices: vec![0],
        condition_video_rows: 1,
    };
    let step = &hyperflow_steps(4)?[0];
    ensure!(
        step.video_t == 0.0 && step.audio_t == 0.0 && step.video_r != step.audio_r,
        "step 0 shares t and splits r"
    );
    let rows = RowTimesteps::hyperflow(&layout, step);
    let video = rows.indices[0] as usize;
    let key = rows.indices[1] as usize;
    let audio = rows.indices[2] as usize;
    ensure!(
        rows.timesteps.len() == 3
            && rows.endpoints.len() == 3
            && rows.indices[3] == rows.indices[0]
            && video != audio
            && key != video
            && key != audio
            && rows.timesteps[video] == step.video_t
            && rows.endpoints[video] == step.video_r
            && rows.timesteps[audio] == step.audio_t
            && rows.endpoints[audio] == step.audio_r
            && rows.timesteps[key] == step.keyframe_t
            && rows.endpoints[key] == step.keyframe_r,
        "row pairs {:?} {:?}",
        rows.timesteps,
        rows.indices
    );
    let plan = AdalnPlan::from_tags(&layout.token_tags, std::slice::from_ref(&rows))?;
    ensure!(
        plan.endpoints.len() == 3
            && plan.row_timesteps[0][0] != plan.row_timesteps[0][2]
            && plan.row_timesteps[0] == rows.indices,
        "plan keeps distinct endpoints at one t"
    );
    Ok(())
}

#[test]
fn hyperflow_stored_placement_prints_124_resident_and_345_streamed() -> Result<()> {
    let spec = spec()?;
    let device = 24_564u64 * 1024 * 1024;
    let weights = 15_880_568_448u64;
    let short = Geometry::resolve(&spec, 768, 1344, 124)?;
    let long = Geometry::resolve(&spec, 768, 1344, 345)?;
    ensure!(
        (short.frames, short.latent_frames, short.audio_latents) == (124, 37, 207),
        "124 geometry {short:?}"
    );
    ensure!(
        (long.frames, long.latent_frames, long.audio_latents) == (345, 102, 575),
        "345 geometry {long:?}"
    );
    let short_act = unchunked_activation_bytes(&spec, &short)?;
    let long_act = unchunked_activation_bytes(&spec, &long)?;
    ensure!(short_act == 4_346_043_840, "124 activations {short_act}");
    ensure!(device - (weights + short_act) == 5_530_608_576, "124 slack");
    ensure!(long_act == 11_981_801_408, "345 activations {long_act}");
    ensure!((weights + long_act) - device == 2_105_148_992, "345 over");
    ensure!(
        report_stored_placement(&spec, &short, device, weights)?,
        "124 streamed"
    );
    ensure!(
        !report_stored_placement(&spec, &long, device, weights)?,
        "345 resident"
    );
    ensure!(
        report_stored_placement(&spec, &long, weights + long_act, weights)?,
        "mode hardcoded"
    );
    ensure!(
        stored_scratch_extents(&spec)?.is_none() && stored_scratch_bytes(&spec, 1)? == 0,
        "dense spec allocated convrot scratch"
    );
    let mut hyper = spec.clone();
    hyper.hyperflow_gate = Some(0.25);
    hyper.dropped_blocks = Some(vec![6, 21, 22]);
    hyper.lowrank_ranks = Some(BTreeMap::from([(
        "transformer_blocks.49.ff.net.2".to_string(),
        2,
    )]));
    hyper.int8_convrot = Some((256, BTreeSet::new()));
    let frame_rows = (short.latent_height / hyper.patch[1]) * (short.latent_width / hyper.patch[2]);
    let rows = short.latent_frames * frame_rows + short.audio_latents * 2;
    ensure!(
        rows == 37710 && frame_rows == 1008,
        "124 scratch rows {rows}"
    );
    let packed = rows + 2044 + 2 * frame_rows;
    let text_rows = 2044usize;
    ensure!(packed == 41770, "124 packed scratch rows {packed}");
    let (k, low_rank) = stored_scratch_extents(&hyper)?.context("hyperflow scratch")?;
    ensure!(
        k == 14336 && low_rank == 2,
        "scratch extents {k} {low_rank}"
    );
    let per_row = |n: usize| -> Result<u64> {
        let convrot = convrot_scratch_bytes(n, k)?;
        let n = u64::try_from(n)?;
        let pitch = if low_rank == 0 {
            1
        } else {
            low_rank.div_ceil(8) * 8
        };
        Ok(convrot + n * 4 + n * u64::try_from(pitch)? * 2)
    };
    let video_audio_scratch = per_row(rows)?;
    let scratch = per_row(packed)? + per_row(text_rows)?;
    ensure!(
        stored_scratch_bytes(&hyper, packed)? == per_row(packed)?
            && stored_scratch_bytes(&hyper, text_rows)? == per_row(text_rows)?
            && scratch > video_audio_scratch,
        "scratch bytes {scratch}"
    );
    let hyper_act = unchunked_activation_bytes(&hyper, &short)?;
    ensure!(
        hyper_act == short_act + scratch,
        "124 hyperflow activations {hyper_act}"
    );
    ensure!(
        !report_stored_placement(&hyper, &short, weights + short_act, weights)?,
        "old 124 budget accepted the convrot scratch"
    );
    ensure!(
        !report_stored_placement(
            &hyper,
            &short,
            weights + short_act + video_audio_scratch,
            weights
        )?,
        "video-plus-audio scratch accepted the text copy"
    );
    ensure!(
        report_stored_placement(&hyper, &short, weights + hyper_act, weights)?,
        "exact 124 hyperflow budget streamed"
    );
    let mut bf16_hyper = hyper.clone();
    bf16_hyper.int8_convrot = None;
    ensure!(
        stored_scratch_extents(&bf16_hyper)? == Some((0, 2)),
        "bf16 hyperflow scratch extents"
    );
    let bf16_mid_only = u64::try_from(packed + text_rows)? * 8 * 2;
    ensure!(
        stored_scratch_bytes(&bf16_hyper, packed)? + stored_scratch_bytes(&bf16_hyper, text_rows)?
            == bf16_mid_only
            && unchunked_activation_bytes(&bf16_hyper, &short)? == short_act + bf16_mid_only,
        "bf16 hyperflow allocated convrot scratch"
    );
    Ok(())
}

#[test]
#[ignore = "requires FF_HYPERFLOW_FL2VA"]
fn hyperflow_fl2va_role_table_matches_the_published_shards() -> Result<()> {
    let dir = PathBuf::from(env::var("FF_HYPERFLOW_FL2VA").context("FF_HYPERFLOW_FL2VA")?);
    let spec = H3Spec::parse(&serde_json::from_slice(&fs::read(
        dir.join("config.json"),
    )?)?)?;
    ensure!(spec.is_hyperflow()?, "published config");
    let quantized = spec.int8_convrot.is_some();
    ensure!(
        spec.hyperflow_gate == Some(0.25)
            && spec.dropped_blocks.as_deref() == Some(&[6, 21, 22][..])
            && spec.lowrank_ranks.as_ref().context("ranks")?.len() == 102
            && spec.block_linears().len() == 294,
        "published role counts"
    );
    if let Some((group, names)) = spec.int8_convrot.as_ref() {
        ensure!(names.len() == 180, "int8 role count {}", names.len());
        let mut shared = 0usize;
        for index in 0..spec.layers {
            let q = format!("transformer_blocks.{index}.attn.to_q");
            let k = format!("transformer_blocks.{index}.attn.to_k");
            let q_int8 = spec.linear_storage(&q)? == LinearStorage::Int8 { group: *group };
            let k_int8 = spec.linear_storage(&k)? == LinearStorage::Int8 { group: *group };
            ensure!(q_int8 == k_int8, "block {index} splits to_q and to_k");
            shared += usize::from(q_int8);
        }
        ensure!(shared == 30, "shared rotate-quant blocks {shared}");
    }
    let checkpoint = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_manifest(&spec)?;
    let (expected_entries, expected_qweight) = if quantized { (888, 180) } else { (708, 0) };
    ensure!(
        manifest.entries.len() == expected_entries,
        "names {} != {expected_entries}",
        manifest.entries.len()
    );
    let qweight = manifest
        .entries
        .keys()
        .filter(|name| name.ends_with(".qweight"))
        .count();
    let down = manifest
        .entries
        .keys()
        .filter(|name| name.ends_with(".down.weight"))
        .count();
    ensure!(
        qweight == expected_qweight && down == 102,
        "qweight {qweight} down {down}"
    );
    for block in [6, 21, 22] {
        let prefix = format!("transformer_blocks.{block}.");
        ensure!(
            manifest
                .entries
                .keys()
                .all(|name| !name.starts_with(&prefix)),
            "dropped block {block}"
        );
    }
    let bytes: usize = manifest.entries.values().map(|entry| entry.bytes).sum();
    let expected_bytes = if quantized {
        15_880_568_448
    } else {
        27_433_807_488
    };
    ensure!(
        bytes == expected_bytes,
        "payload {bytes} != {expected_bytes}"
    );
    let ranks = spec.lowrank_ranks.as_ref().context("ranks")?;
    for (name, entry) in &manifest.entries {
        if let Some(base) = name.strip_suffix(".qweight") {
            ensure!(
                entry.dtype == Dtype::I8 && entry.shape.len() == 2 && entry.shape[1] % 256 == 0,
                "{name} {:?}",
                entry.shape
            );
            let scale = &manifest.entries[&format!("{base}.wscale")];
            ensure!(
                scale.dtype == Dtype::F32 && scale.shape == vec![entry.shape[0]],
                "{base} wscale"
            );
        }
        if let Some(base) = name.strip_suffix(".down.weight") {
            let rank = ranks[base];
            ensure!(entry.shape.first() == Some(&rank), "{name} rank");
            let up = &manifest.entries[&format!("{base}.up.weight")];
            ensure!(
                up.dtype == Dtype::BF16 && up.shape.len() == 2 && up.shape[1] == rank,
                "{base} up {:?}",
                up.shape
            );
        }
    }
    Ok(())
}
