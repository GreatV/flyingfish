use super::*;
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::ops::common::Ops;
use crate::format::checkpoint::MappedCheckpoint;
use crate::models::minimax_h3::AUDIO_TAG;
use crate::models::minimax_h3::Geometry;
use crate::models::minimax_h3::IMAGE_MIN_GENERATION_AREA;
use crate::models::minimax_h3::IMAGE_TAG;
use crate::models::minimax_h3::ImageLayout;
use crate::models::minimax_h3::ImageSchedule;
use crate::models::minimax_h3::ImageSpec;
use crate::models::minimax_h3::KEYFRAME_NOISE_AUG;
use crate::models::minimax_h3::KeyframeAnchor;
use crate::models::minimax_h3::PackedLayout;
use crate::models::minimax_h3::RowTimesteps;
use crate::models::minimax_h3::Schedule;
use crate::models::minimax_h3::TEXT_TAG;
use crate::models::minimax_h3::VIDEO_TAG;
use crate::models::minimax_h3::hyperflow_steps;
use crate::models::minimax_h3::image_canvas;
use crate::models::minimax_h3::image_latent_extent;
use crate::models::minimax_h3::image_layout;
use crate::models::minimax_h3::image_reference_latent_extent;
use crate::models::minimax_h3::image_vae_reference_size;
use crate::models::minimax_h3::noise_draws;
use crate::models::minimax_h3::patchify_latents;
use crate::models::minimax_h3::rotary_rows;
use crate::models::minimax_h3::row_timestep_plan;
use crate::models::minimax_h3::unpatchify_latents;
use anyhow::bail;
use safetensors::SafeTensors;
use std::{collections::BTreeMap, fs, rc::Rc};

/// The compact pair offsets pick the same tag blocks as the full 3-slot table, and a perturbed
/// audio block changes no gathered pair.
#[test]
fn adaln_compact_pairs_match_the_full_table() {
    let (width, timesteps) = (4usize, 2usize);
    let full: Vec<u16> = (0..timesteps * MODALITIES as usize * width)
        .map(|i| i as u16)
        .collect();
    let tags = adaln_tags(&[(0, TEXT_TAG), (0, IMAGE_TAG), (1, IMAGE_TAG)]);
    assert_eq!(tags, vec![IMAGE_TAG, TEXT_TAG]);
    let gather = |table: &[u16]| -> Vec<u16> {
        (0..timesteps)
            .flat_map(|t| {
                tags.iter().flat_map(move |&tag| {
                    table[t * MODALITIES as usize * width + usize::from(tag) * width..][..width]
                        .to_vec()
                })
            })
            .collect()
    };
    let compact = gather(&full);
    for &(t, tag) in &[(0, IMAGE_TAG), (0, TEXT_TAG), (1, IMAGE_TAG)] {
        let at = adaln_pair_offset(&tags, width, t, tag).unwrap();
        let from = (t as usize * MODALITIES as usize + usize::from(tag)) * width;
        assert_eq!(&compact[at..at + width], &full[from..from + width]);
    }
    assert!(crate::models::minimax_h3::adaln_block(&tags, AUDIO_TAG).is_err());
    let mut perturbed = full.clone();
    for t in 0..timesteps {
        let at = (t * MODALITIES as usize + usize::from(AUDIO_TAG)) * width;
        for value in &mut perturbed[at..at + width] {
            *value = 999;
        }
    }
    assert_eq!(gather(&perturbed), compact);
}

#[test]
fn stored_placement_preserves_the_physical_reserve() -> Result<()> {
    use crate::format::checkpoint::TensorScope;
    use crate::generate::prefill::DensePlacement;
    let mut spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    spec.layers = 3;
    spec.hidden = 3;
    spec.head_dim = 2;
    spec.dropped_blocks = Some(vec![1]);
    let mut entries = BTreeMap::new();
    for (name, layer, bytes, shape) in [
        ("transformer_blocks.0.a.weight", 0, 33, vec![3, 11]),
        ("transformer_blocks.0.b.weight", 0, 17, vec![1, 17]),
        ("transformer_blocks.2.a.weight", 2, 33, vec![3, 11]),
        ("transformer_blocks.2.b.weight", 2, 17, vec![1, 17]),
        ("transformer_blocks.2.a.wscale", 2, 4, vec![1]),
    ] {
        entries.insert(
            name.to_owned(),
            TensorEntry {
                dtype: if name.ends_with(".wscale") {
                    Dtype::F32
                } else {
                    Dtype::I8
                },
                shape,
                shard: String::new(),
                bytes,
                load: true,
                data_start: 0,
                data_offsets: [0, bytes as u64],
                scope: TensorScope::Text,
                layer: Some(layer),
                role: name.to_owned(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
    }
    let manifest = TensorManifest {
        entries,
        resident_bytes: 104,
    };
    let (layers, owned) = stored_allocation_costs(&manifest, &spec, 16, 64)?;
    assert_eq!(layers, [80, 0, 80]);
    assert_eq!(owned, 3_584);
    let arena = VectorArenaLayout::new(&manifest, &spec)?;
    assert_eq!(arena.offsets.len(), 14);
    assert_eq!(arena.bytes, 3_584);
    let mut spans: Vec<_> = arena.offsets.values().copied().collect();
    spans.sort_unstable_by_key(|&(offset, _, _)| offset);
    for (index, &(offset, bytes, _)) in spans.iter().enumerate() {
        assert_eq!(offset % 256, 0);
        assert!(bytes > 0 && offset + bytes <= arena.bytes);
        if let Some(&(next, _, _)) = spans.get(index + 1) {
            assert!(offset + bytes <= next);
        }
    }
    let &(offset, bytes, _) = spans.last().context("arena is empty")?;
    assert_eq!(offset + stored_allocation_bytes(bytes, 256)?, arena.bytes);
    let total = 65_536;
    let reserve = total / 16;
    let exact = reserve + owned + 160;
    let budget = DensePlacement::device_budget(exact, total, owned, 0, 0)?;
    let plan = DensePlacement::new(&[layers[0], layers[2]], Some(&[50, 50]), budget, 0)?;
    assert_eq!(plan.resident_bytes, 160);
    assert_eq!(
        exact.checked_sub(reserve + owned + plan.resident_bytes),
        Some(0)
    );
    let short = DensePlacement::device_budget(exact - 1, total, owned, 0, 0)?;
    assert!(DensePlacement::new(&[layers[0], layers[2]], Some(&[50, 50]), short, 0).is_err());
    assert!(DensePlacement::new(&[50, 50], None, exact - 1 - reserve - 64, 0).is_ok());
    assert_eq!(
        DensePlacement::device_budget(reserve + owned, total, owned, 0, 0)?,
        0
    );
    assert!(DensePlacement::device_budget(reserve + owned - 1, total, owned, 0, 0).is_err());
    let streamed = DensePlacement::with_allocations(
        &[96, 80, 80, 80],
        &[64, 64, 64, 64],
        Some(&[50, 50, 50, 50]),
        256,
        150,
        16,
        2,
    )?;
    let streamed_count = streamed.slots.iter().filter(|slot| slot.is_some()).count();
    assert_eq!(
        streamed.resident_bytes + 2 * streamed.slot_bytes + streamed_count * 16,
        256
    );
    assert_eq!(streamed_count, 3);
    assert_eq!(streamed.host_bytes, 150);
    assert_eq!(streamed.disk_bytes, 0);
    assert!(
        DensePlacement::with_allocations(
            &[96, 80, 80, 80],
            &[64, 64, 64, 64],
            Some(&[50, 50, 50, 50]),
            191,
            150,
            16,
            2,
        )
        .is_err()
    );
    assert!(stored_allocation_bytes(usize::MAX, 2).is_err());
    assert!(stored_allocation_bytes(1, 0).is_err());
    println!(
        "PASS STORED_PHYSICAL_RESERVE arena_tensors=14 aligned_disjoint=true exact_headroom=0 one_byte_short=ERROR logical_only_control=FAIL_AS_REQUIRED"
    );
    Ok(())
}

/// Initial chunks avoid skinny tails; selection counts scratch and workspace replacements.
#[test]
fn ffn_chunks_leave_no_skinny_tail() -> Result<()> {
    for rows in [60_431, 40_045, 1_025, 2_049, 3_073, 1_024, 300] {
        let chunk = ffn_chunk(rows);
        let tail = rows % chunk;
        assert!(chunk <= FFN_CHUNK_ROWS, "rows={rows} chunk={chunk}");
        assert!(
            tail == 0 || tail > crate::plan::linear::MAX_SKINNY_ROWS,
            "rows={rows} chunk={chunk} tail={tail}"
        );
    }
    let baseline = FfnPlan {
        chunk: 1_002,
        storage: FfnStorage::Owned,
        allocation: 0,
        workspace: 0,
        tensor_cost: 80.0,
        launches: 280,
    };
    let efficient = FfnPlan {
        chunk: 6_675,
        storage: FfnStorage::Owned,
        allocation: FfnPlan::allocation(6_675, 14_336)?,
        workspace: 0,
        tensor_cost: 54.0,
        launches: 42,
    };
    let larger = FfnPlan {
        chunk: 8_009,
        storage: FfnStorage::Owned,
        allocation: FfnPlan::allocation(8_009, 14_336)?,
        workspace: 0,
        tensor_cost: 55.0,
        launches: 35,
    };
    let choices = [baseline, efficient, larger];
    let full = efficient.allocation;
    assert_eq!(FfnPlan::select(&choices, full)?.chunk, 6_675);
    assert_eq!(FfnPlan::select(&choices, full - 1)?.chunk, 1_002);
    assert_eq!(FfnPlan::select(&choices, 0)?.chunk, 1_002);
    let with_workspace = FfnPlan {
        workspace: 4096,
        ..efficient
    };
    assert!(FfnPlan::select(&[with_workspace], full + 4095).is_err());
    assert_eq!(
        FfnPlan::select(&[with_workspace], full + 4096)?.chunk,
        6_675
    );
    assert!(FfnPlan::allocation(usize::MAX, 2).is_err());
    for (rows, expected_full, expected_half) in [
        (37_717usize, 25_144usize, 37_717usize),
        (40_045, 26_696, 40_045),
        (60_431, 40_287, 60_431),
    ] {
        let attn_kv = 4 * (rows * 7_168).next_multiple_of(128);
        let full_cap = FfnPlan::full_alias_capacity(attn_kv, 14_336)?;
        let half_cap = FfnPlan::half_alias_capacity(attn_kv, 14_336)?;
        assert_eq!(full_cap, expected_full);
        assert_eq!(half_cap, expected_half);
        assert!(full_cap * 43_008 <= attn_kv);
        assert!((full_cap + 1) * 43_008 > attn_kv);
        assert_eq!(FfnPlan::full_alias_capacity(43_007, 14_336)?, 0);
    }
    assert!(FfnPlan::full_alias_capacity(usize::MAX, usize::MAX).is_err());
    assert!(FfnPlan::full_alias_capacity(1, 0).is_err());
    assert!(FfnPlan::half_alias_capacity(1, 0).is_err());
    let family_ws = 8_192usize;
    let row_ws = 1_024usize;
    let priced = |base_family, index| {
        if ffn_projection_family(base_family, index) {
            family_ws
        } else {
            row_ws
        }
    };
    assert_eq!([priced(true, 0), priced(true, 1)], [family_ws, family_ws]);
    assert_eq!([priced(false, 0), priced(false, 1)], [row_ws, row_ws]);
    assert_eq!(priced(false, 2), family_ws);
    let old = |index| {
        if index >= 2 { family_ws } else { row_ws }
    };
    assert!(priced(true, 0) > old(0) && priced(true, 1) > old(1));
    assert_eq!(QUALIFIED_ROLES, [Q, FF_IN, FF_OUT, OUT]);
    assert!(qualification_plan_family(true, FF_IN));
    assert!(qualification_plan_family(true, FF_OUT));
    assert!(!qualification_plan_family(true, Q));
    assert!(!qualification_plan_family(true, OUT));
    assert!(!qualification_plan_family(false, FF_IN));
    assert!(!qualification_plan_family(false, FF_OUT));
    assert!(
        FfnPlan::select(
            &[FfnPlan {
                allocation: usize::MAX,
                workspace: 1,
                ..baseline
            }],
            usize::MAX
        )
        .is_err()
    );
    Ok(())
}

/// 2026-11-30 (Packet D): replaces the legacy post-placement `image_ffn_reserve_is_subtracted_once`
/// check. FFN now binds before block placement against `H3Budget::device_available_after`, where
/// `device_reserve(total)` is deducted once at open and never spent by FFN or subtracted a second time.
#[test]
fn image_ffn_uses_single_budget_reserve_without_double_subtraction() -> Result<()> {
    let rows = 4_103usize;
    let initial = 821usize;
    let element = 86_016usize;
    let plan = |chunk: usize, tensor_cost: f64| FfnPlan {
        chunk,
        storage: FfnStorage::Owned,
        allocation: if chunk == initial { 0 } else { chunk * element },
        workspace: 0,
        tensor_cost,
        launches: rows.div_ceil(chunk),
    };
    let choices = [
        plan(4_103, 256.0 / 231.0),
        plan(2_052, 128.0 / 119.0),
        plan(1_368, 256.0 / 231.0),
        plan(1_026, 256.0 / 189.0),
        plan(821, 256.0 / 147.0),
    ];
    let mut padded = FfnPlan {
        storage: FfnStorage::PaddedHalfAlias,
        ..choices[0]
    };
    padded.allocation = padded.retained_bytes(14336)?;
    let bytes = rows * (28672 + 256);
    assert_eq!(padded.allocation, bytes);
    assert!(FfnPlan::select(&[padded], bytes - 1).is_err());
    assert_eq!(FfnPlan::select(&[padded], bytes)?.allocation, bytes);
    let video_rows = 39_747usize;
    let video_half = FfnPlan {
        chunk: video_rows,
        storage: FfnStorage::HalfAlias,
        allocation: FfnPlan::gated_allocation(video_rows, 14_336)?,
        ..choices[0]
    };
    let video_padded = FfnPlan {
        storage: FfnStorage::PaddedHalfAlias,
        allocation: FfnPlan::gated_allocation(
            video_rows,
            FfnStorage::PaddedHalfAlias.gated_pitch(14_336),
        )?,
        ..video_half
    };
    assert_eq!(
        video_padded.retained_bytes(14_336)? - video_half.retained_bytes(14_336)?,
        video_rows * 256
    );
    assert!(FfnPlan::select(&[video_padded], video_padded.allocation - 1).is_err());
    assert_eq!(
        FfnPlan::select(&[video_padded], video_padded.allocation)?.storage,
        FfnStorage::PaddedHalfAlias
    );
    let total = 25_252_724_736usize;
    let reserve = crate::generate::prefill::device_reserve(total);
    let fixed_and_pending = 12_000_000_000usize;
    let remaining_for_ffn = 1_683_750_912usize;
    let initial_free = reserve + fixed_and_pending + remaining_for_ffn;
    let budget = H3Budget::from_measured(initial_free, total, 1, 32usize << 30)?;
    let ffn_budget = budget.device_available_after("image_ffn", fixed_and_pending)?;
    assert_eq!(ffn_budget, remaining_for_ffn);
    assert_eq!(FfnPlan::select(&choices, ffn_budget)?.chunk, 2_052);
    // Discriminating control: subtracting `device_reserve(total)` a second time drops to chunk 1026.
    let doubled = ffn_budget - reserve;
    assert_eq!(doubled, 105_455_616);
    assert_eq!(FfnPlan::select(&choices, doubled)?.chunk, 1_026);
    assert!(choices[1].allocation <= ffn_budget);
    assert!(choices[3].allocation <= doubled && choices[2].allocation > doubled);
    Ok(())
}

#[test]
fn ffn_plan_derives_half_alias_on_4090_and_full_alias_on_16gb_from_sensed_bandwidth() -> Result<()>
{
    use crate::backend::setup::{DeviceArchitecture, DeviceInfo};
    use crate::format::checkpoint::TensorScope;
    let mut spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let dropped = vec![6usize, 21, 22];
    let mut lowrank_ranks = BTreeMap::new();
    let mut int8_set = std::collections::BTreeSet::new();
    let mut entries = BTreeMap::new();
    let push = |entries: &mut BTreeMap<String, TensorEntry>,
                name: String,
                layer: usize,
                dtype: Dtype,
                shape: Vec<usize>,
                bytes: usize| {
        entries.insert(
            name.clone(),
            TensorEntry {
                dtype,
                shape,
                shard: String::new(),
                bytes,
                load: true,
                data_start: 0,
                data_offsets: [0, bytes as u64],
                scope: TensorScope::Text,
                layer: Some(layer as u32),
                role: name,
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
    };
    let (h, f) = (spec.hidden, spec.ffn);
    let lowrank_layers = [
        1usize, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 23,
    ];
    let mut expected_ffn_bytes = 0usize;
    for layer in 0..spec.layers {
        if dropped.contains(&layer) {
            continue;
        }
        for (is_in, suffix, out, input) in
            [(true, "ff.net.0.proj", 2 * f, h), (false, "ff.net.2", h, f)]
        {
            let prefix = format!("transformer_blocks.{layer}.{suffix}");
            let is_lowrank =
                lowrank_layers.contains(&layer) || (layer == 2 && is_in) || (layer == 49 && !is_in);
            if is_lowrank {
                let rank = if is_in { 640 } else { 1536 };
                lowrank_ranks.insert(prefix.clone(), rank);
                let down_bytes = rank * input * 2;
                let up_bytes = out * rank * 2;
                push(
                    &mut entries,
                    format!("{prefix}.down.weight"),
                    layer,
                    Dtype::BF16,
                    vec![rank, input],
                    down_bytes,
                );
                push(
                    &mut entries,
                    format!("{prefix}.up.weight"),
                    layer,
                    Dtype::BF16,
                    vec![out, rank],
                    up_bytes,
                );
                expected_ffn_bytes += down_bytes + up_bytes;
            } else {
                int8_set.insert(prefix.clone());
                let q_bytes = out * input;
                let s_bytes = out * 4;
                push(
                    &mut entries,
                    format!("{prefix}.qweight"),
                    layer,
                    Dtype::I8,
                    vec![out, input],
                    q_bytes,
                );
                push(
                    &mut entries,
                    format!("{prefix}.wscale"),
                    layer,
                    Dtype::F32,
                    vec![out],
                    s_bytes,
                );
                expected_ffn_bytes += q_bytes + s_bytes;
            }
        }
    }
    spec.hyperflow_gate = Some(0.25);
    spec.dropped_blocks = Some(dropped);
    spec.lowrank_ranks = Some(lowrank_ranks);
    spec.int8_convrot = Some((256, int8_set));
    let manifest = TensorManifest {
        entries,
        resident_bytes: expected_ffn_bytes,
    };
    let device_info =
        |arch: DeviceArchitecture, sms: usize, l2_bytes: usize, clock_khz: i32, bw: f64| {
            DeviceInfo {
                name: String::new(),
                arch,
                sms,
                l2_bytes,
                warp: 32,
                max_threads: 1024,
                shared_bytes: 49_152,
                sm_shared_bytes: 65_536,
                cooperative: true,
                optin_shared_bytes: 65_536,
                clock_khz,
                memory_bytes_per_second: bw,
            }
        };
    let rtx4090 = device_info(
        DeviceArchitecture::Cuda(89),
        128,
        75_497_472,
        2_520_000,
        1_008_000_000_000.0,
    );
    let t4 = device_info(
        DeviceArchitecture::Cuda(75),
        40,
        4_194_304,
        1_590_000,
        320_000_000_000.0,
    );
    let a4000 = device_info(
        DeviceArchitecture::Cuda(86),
        48,
        4_194_304,
        1_560_000,
        448_000_000_000.0,
    );

    let rows = 37_717usize;
    let baseline = ffn_chunk(rows);
    let attn_elems = 4 * (rows * spec.heads * spec.head_dim).next_multiple_of(128);
    let profile_4090 = FfnBlockProfile::from_manifest(&spec, &manifest, 0, &rtx4090)?;
    assert!(!profile_4090.has_dense_ffn());
    assert_eq!(profile_4090.kept_blocks, 47);
    assert_eq!(profile_4090.int8_in_blocks, 30);
    assert_eq!(profile_4090.int8_out_blocks, 30);
    let mean_bytes = expected_ffn_bytes as f64 / 47.0;
    assert!((profile_4090.reload_weight_bytes - mean_bytes).abs() < 1.0);

    let budget_4090 = 2_212_030_464usize;
    let choices_4090 =
        profile_4090.stored_choices((rows, baseline, attn_elems, budget_4090), &spec)?;
    let chosen_4090 = FfnPlan::select(&choices_4090, budget_4090)?;
    assert_eq!(chosen_4090.storage, FfnStorage::HalfAlias);
    assert_eq!(chosen_4090.chunk, rows);
    assert_eq!(rows.div_ceil(chosen_4090.chunk), 1);
    assert_eq!(chosen_4090.allocation, 1_081_421_824);
    let starved_4090 = choices_4090
        .iter()
        .find(|p| p.chunk == 1_509)
        .context("1509 choice on 4090")?;
    assert!(chosen_4090.tensor_cost < starved_4090.tensor_cost);
    assert_eq!(
        (rows * f * 4) as u64 - crate::models::minimax_h3::convrot_scratch_bytes(rows, f)?,
        1_622_132_736
    );
    assert_eq!(
        FfnPlan::allocation(rows, f)? - chosen_4090.allocation,
        2_162_843_648
    );

    for (label, info) in [("t4", &t4), ("a4000", &a4000)] {
        let profile = FfnBlockProfile::from_manifest(&spec, &manifest, 0, info)?;
        let choices = profile.stored_choices((rows, baseline, attn_elems, 0), &spec)?;
        let chosen = FfnPlan::select(&choices, 0)?;
        assert_eq!(chosen.storage, FfnStorage::FullAlias, "{label}");
        assert_eq!(chosen.chunk, 18_859, "{label}");
        assert_eq!(chosen.allocation, 0, "{label}");
        let starved = choices
            .iter()
            .find(|p| p.chunk == 1_509)
            .context("1509 choice")?;
        assert!(
            chosen.tensor_cost < starved.tensor_cost,
            "{label} must prefer chunks=2 over chunks=25"
        );
    }

    let half_bw = device_info(
        DeviceArchitecture::Cuda(89),
        128,
        75_497_472,
        2_520_000,
        504_000_000_000.0,
    );
    let profile_half = FfnBlockProfile::from_manifest(&spec, &manifest, 0, &half_bw)?;
    let (sv, mv) = (
        FfnBlockProfile::image_visits::<usize>(16, &[]),
        FfnBlockProfile::image_visits(16, &[7]),
    );
    assert_eq!((sv, mv), (16, 0));
    #[cfg(feature = "rocm")]
    {
        let (ps, pm) = (profile_half.with_visits(sv), profile_half.with_visits(mv));
        let sh = crate::backend::setup::LinearShape {
            rows: 4_103,
            output: 28_672,
            input: 5_376,
        };
        let rt = (59.392e12, 256e9);
        assert!(Blas::row_family_gemm_ex_worth(sh, ps.visits * 42, 1.0, rt));
        assert!(!Blas::row_family_gemm_ex_worth(sh, pm.visits * 42, 1.0, rt));
    }
    let ratio = (profile_half.reload_seconds(25) - profile_half.reload_seconds(1))
        / (profile_4090.reload_seconds(25) - profile_4090.reload_seconds(1));
    assert!((ratio - 2.0).abs() < 1e-12);

    let tiny_rows = 300usize;
    let tiny_attn = 4 * (tiny_rows * spec.heads * spec.head_dim).next_multiple_of(128);
    let tiny_choices =
        profile_4090.stored_choices((tiny_rows, ffn_chunk(tiny_rows), tiny_attn, 0), &spec)?;
    let tiny_chosen = FfnPlan::select(&tiny_choices, 0)?;
    assert_eq!(tiny_chosen.chunk, tiny_rows);
    assert_eq!(tiny_chosen.storage, FfnStorage::Owned);
    assert_eq!(tiny_chosen.allocation, 0);

    let base_ptr = 0x1_0000_0000u64;
    let chunk = 18_859usize;
    let hidden_elems = chunk * 2 * f;
    let gated_elems = chunk * f;
    let gated_offset = (attn_elems - gated_elems) & !127usize;
    let hidden_view = unsafe {
        Tensor::<bf16, 2>::new(
            base_ptr,
            [chunk as u32, (2 * f) as u32],
            [(2 * f) as u64, 1],
            (hidden_elems * 2) as u64,
        )?
    };
    let valid_gated = unsafe {
        Tensor::<bf16, 2>::new(
            base_ptr + (gated_offset * 2) as u64,
            [chunk as u32, f as u32],
            [f as u64, 1],
            (gated_elems * 2) as u64,
        )?
    };
    crate::backend::gpu::contracts::no_overlap(
        &hidden_view,
        &valid_gated,
        "FFN hidden",
        "FFN gated",
    )?;
    let overlapping_gated = unsafe {
        Tensor::<bf16, 2>::new(
            base_ptr + ((hidden_elems - 128) * 2) as u64,
            [chunk as u32, f as u32],
            [f as u64, 1],
            (gated_elems * 2) as u64,
        )?
    };
    ensure!(
        crate::backend::gpu::contracts::no_overlap(
            &hidden_view,
            &overlapping_gated,
            "FFN hidden",
            "FFN gated",
        )
        .is_err(),
        "planted overlap inside attention_kv was not rejected by contracts::no_overlap"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn ffn_tail_qualification_uses_exact_output_span_before_k_raw() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let rows = 4_103usize;
    let chunk = 1_026usize;
    let tail = rows % chunk;
    assert_eq!(tail, 1_025);
    let width = spec.heads * spec.head_dim;
    let ff_out = 2 * spec.ffn;
    let row_elems = rows * width;
    let attn_stride = row_elems.next_multiple_of(128);
    let attn_elems = 4 * attn_stride;
    assert_eq!(
        FfnPlan::storage_for(chunk, ffn_chunk(rows), attn_elems, spec.ffn)?,
        (FfnStorage::FullAlias, 0)
    );
    let available = attn_stride.min(row_elems);
    assert!(chunk * ff_out > available);
    assert!(tail * ff_out <= available);

    let attn_base = 0x1_0000_0000u64;
    let v_raw_base = 0x2_0000_0000u64;
    let normed_base = 0x3_0000_0000u64;
    let hidden = unsafe {
        Tensor::<bf16, 2>::new(
            attn_base,
            [chunk as u32, ff_out as u32],
            [ff_out as u64, 1],
            (chunk * ff_out * 2) as u64,
        )?
    };
    let gated_elems = chunk * spec.ffn;
    let gated_offset = (attn_elems - gated_elems) & !127usize;
    let gated = unsafe {
        Tensor::<bf16, 2>::new(
            attn_base + (gated_offset * 2) as u64,
            [chunk as u32, spec.ffn as u32],
            [spec.ffn as u64, 1],
            (gated_elems * 2) as u64,
        )?
    };
    crate::backend::gpu::contracts::no_overlap(&hidden, &gated, "FFN hidden", "FFN gated")?;

    let k_raw = unsafe {
        Tensor::<bf16, 2>::new(
            attn_base + (attn_stride * 2) as u64,
            [tail as u32, ff_out as u32],
            [ff_out as u64, 1],
            (tail * ff_out * 2) as u64,
        )?
    };
    let v_raw = unsafe {
        Tensor::<bf16, 2>::new(
            v_raw_base,
            [tail as u32, ff_out as u32],
            [ff_out as u64, 1],
            (tail * ff_out * 2) as u64,
        )?
    };
    let input = unsafe {
        Tensor::<bf16, 2>::new(
            normed_base,
            [tail as u32, spec.hidden as u32],
            [spec.hidden as u64, 1],
            (tail * spec.hidden * 2) as u64,
        )?
    };

    let retained = hidden.prefix_rows(tail as u32)?;
    assert_eq!(retained.span_bytes, (chunk * ff_out * 2) as u64);
    let retained_err =
        crate::backend::gpu::contracts::no_overlap(&retained, &k_raw, "dense_lt output", "k_raw")
            .err()
            .context("retained span must cross k_raw on 4103/1026/1025")?;
    assert!(
        retained_err
            .to_string()
            .contains("tensors overlap: dense_lt output vs k_raw"),
        "unexpected error: {retained_err}"
    );

    let copies = [k_raw, v_raw];
    let out_view = check_qualify_views(tail, &input, hidden, &copies)?;
    assert_eq!(out_view.ptr, attn_base);
    assert_eq!(out_view.shape, [tail as u32, ff_out as u32]);
    assert_eq!(out_view.stride, [ff_out as u64, 1]);
    assert_eq!(out_view.span_bytes, (tail * ff_out * 2) as u64);
    assert!(out_view.ptr + out_view.span_bytes <= k_raw.ptr);

    let chunk_input = unsafe {
        Tensor::<bf16, 2>::new(
            normed_base,
            [chunk as u32, spec.hidden as u32],
            [spec.hidden as u64, 1],
            (chunk * spec.hidden * 2) as u64,
        )?
    };
    let chunk_err = check_qualify_views(chunk, &chunk_input, hidden, &copies)
        .err()
        .context("main chunk crossing k_raw must be rejected")?;
    assert!(
        chunk_err
            .to_string()
            .contains("tensors overlap: dense_lt output vs reference"),
        "unexpected chunk overlap error: {chunk_err}"
    );

    let strided = unsafe {
        Tensor::<bf16, 2>::new(
            attn_base,
            [chunk as u32, ff_out as u32],
            [(ff_out + 16) as u64, 1],
            (chunk * (ff_out + 16) * 2) as u64,
        )?
    };
    assert!(check_qualify_views(tail, &input, strided, &copies).is_err());
    Ok(())
}

/// The small (40,045) and production (60,431) cell rows fit every launch's index type; the 1024x1792 canvas at
/// 345 frames does not, and the rotary limit is named.
#[test]
fn launch_extents_reject_rows_beyond_the_rotary_index() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    for rows in [40_045, 60_431, 149_796] {
        launch_extents(&spec, rows)?;
    }
    let tags = vec![crate::models::minimax_h3::TEXT_TAG; 1327];
    let geometry = Geometry::resolve(&spec, 1024, 1792, 345)?;
    let layout = PackedLayout::build(&spec, &geometry, &tags, &[KeyframeAnchor::First])?;
    let error = launch_extents(&spec, layout.rows())
        .err()
        .context("1024x1792 at 345 frames passed the launch extents")?;
    ensure!(
        layout.rows() > 149_796
            && error.to_string().contains("rotary_prefix_kv")
            && error.to_string().contains("at most 149796 rows"),
        "rows={} error={error}",
        layout.rows()
    );
    ensure!(
        launch_extents(&spec, 149_797).is_err(),
        "149,797 rows passed"
    );
    Ok(())
}

/// Token-refiner block 0 (published weights, Turbo LoRA at its scale) on 1, 12, 16 and 17 text rows: the LoRA A
/// projections of the skinny class (rows <= 16, input a multiple of 256) run on the bound fixed plans; every
/// output is finite.
#[test]
#[ignore = "GPU; FF_MODEL and FF_H3_LORA"]
fn refiner_block_runs_on_skinny_text_rows_gpu() -> Result<()> {
    let path = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = path("FF_MODEL")?;
    let lora_path = path("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    let transformer = model.join("transformer");
    let manifest = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
        .minimax_h3_manifest(&spec)?;
    let lora_dir = lora_path.parent().context("LoRA directory")?.to_owned();
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file stem")?;
    let (lora_manifest, adapter) =
        MappedCheckpoint::open_component(&lora_dir, stem)?.minimax_h3_lora_manifest(&spec)?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-refiner-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(
            true,
            "MiniMax-H3 refiner skinny-row test".into(),
        )),
    )?;
    let kernels = BlockKernels::new(&device)?;
    let weights = BlockWeights::resident::<true>(
        s,
        &spec,
        adapter.rank,
        "token_refiner.refiner_blocks.0",
        &mut Source::new(&transformer, &manifest, device.info.arch.fp16_stored_half()),
        Some(&mut Source::new(
            &lora_dir,
            &lora_manifest,
            device.info.arch.fp16_stored_half(),
        )),
    )?;
    for rows in [1usize, 12, 16, 17] {
        let mut work = BlockWork::new(s, &spec, adapter.rank, rows)?;
        work.prepare::<true>(&blas, &spec)?;
        let mut flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let input: Vec<bf16> = (0..rows * spec.hidden)
            .map(|i| bf16::from_f32(((i * 37 % 509) as f32 - 254.0) / 127.0))
            .collect();
        let mut x = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "block_hidden",
            &input,
        )?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: adapter.scale,
        };
        block_forward::<true>(
            &context,
            &mut flash,
            &weights,
            &Conditioning::Plain,
            &mut x,
            &mut work,
        )?;
        let output = s.clone_dtoh(&x)?;
        ensure!(
            output.iter().all(|v| v.to_f32().is_finite()),
            "rows={rows}: non-finite refiner output"
        );
        if rows == 17 {
            let bufs = [
                (work.gated.ptr, work.gated.span_bytes as usize),
                (pointer(&work.normed, s), work.normed.len() * 2),
                (work.hidden.ptr, work.hidden.span_bytes as usize),
            ];
            for (p, n) in bufs {
                unsafe { crate::backend::gpu::copy::memset_bytes(p, 0xff, n, s)? };
            }
            let fp16 = device.info.arch.fp16_stored_half();
            let mut x2 = upload_runtime_half(s, fp16, "block_hidden", &input)?;
            block_forward::<true>(
                &context,
                &mut flash,
                &weights,
                &Conditioning::Plain,
                &mut x2,
                &mut work,
            )?;
            let got2 = s.clone_dtoh(&x2)?;
            let eq = got2.len() == output.len()
                && got2
                    .iter()
                    .zip(&output)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            ensure!(eq, "DEFECT BlockWork scratch poison leaked");
        }
        println!("H3_REFINER_SKINNY rows={rows} finite=true");
    }
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn decoded_rgb_is_byte_invariant_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    device.finish_upload()?;
    let kernel = cubin::module(&device.ctx, "vision_ops")?.load_function("planar_f32_to_rgb_u8")?;
    let (mean, std) = (
        crate::models::minimax_h3::VAE_PIXEL_MEAN.map(|v| v as f32),
        crate::models::minimax_h3::VAE_PIXEL_STD.map(|v| v as f32),
    );
    let convert = |input, output, shape, affine| {
        super::vae::planar_f32_to_rgb_u8(&device, &kernel, input, output, shape, affine)
    };
    let mut cells = 0;
    let mut defects = 0;
    let mut control_differences = 0;
    for (frames, allocated, pixels) in [
        (1usize, 1usize, 1usize),
        (2, 3, 17),
        (3, 5, 257),
        (1, 1, 65536),
        (124, 124, 768 * 1344),
        (192, 192, 768 * 1344),
    ] {
        let plane = allocated * pixels;
        let count = 3 * frames * pixels;
        let guard = -23.0f32;
        let mut host = vec![guard; 3 * plane + 6];
        for c in 0..3 {
            for i in 0..plane {
                host[3 + c * plane + i] = if pixels == 65536 {
                    f32::from_bits((((i * 73 + c * 1009) % 65536) as u32) << 16)
                } else {
                    ((i * 73 + i / pixels * 37 + c * 101) % 251) as f32 / 31.0 - 4.0
                };
            }
        }
        let input = s.clone_htod(&host)?;
        let output = s.clone_htod(&vec![0xa5u8; count + 14])?;
        super::vae::planar_f32_to_rgb_u8(
            &device,
            &kernel,
            &input.slice(3..3 + 3 * plane),
            &output.slice(7..7 + count),
            (frames, allocated, pixels),
            (mean, std),
        )?;
        let observed = s.clone_dtoh(&output)?;
        ensure!(
            observed[..7]
                .iter()
                .chain(&observed[count + 7..])
                .all(|&v| v == 0xa5),
            "RGB output guard changed"
        );
        ensure!(
            s.clone_dtoh(&input.slice(..3))? == [guard; 3]
                && s.clone_dtoh(&input.slice(3 + 3 * plane..))? == [guard; 3],
            "RGB input guard changed"
        );
        let mut differences = 0usize;
        for (i, &actual) in observed[7..7 + count].iter().enumerate() {
            let c = i % 3;
            let v = (host[3 + c * plane + i / 3] * std[c] + mean[c]).clamp(0.0, 1.0) * 255.0;
            let expected = v.round_ties_even() as u8;
            differences += usize::from(actual != expected);
            if pixels == 65536 {
                control_differences += usize::from(actual != v as u8);
            }
        }
        defects += usize::from(differences != 0);
        cells += 1;
        println!(
            "H3_RGB_IDENTITY frames={frames} allocated_frames={allocated} pixels={pixels} elements={count} byte_differences={differences} byte_limit=0 guards=true"
        );
    }
    let input = s.alloc_zeros::<f32>(9)?;
    let output = s.alloc_zeros::<u8>(9)?;
    convert(&input, &output, (1, 1, 1), (mean, std))?;
    let zero = s.clone_dtoh(&output.slice(..3))?;
    let zero_pass = zero == [124, 116, 104];
    defects += usize::from(!zero_pass);
    cells += 1;
    println!(
        "H3_RGB_IDENTITY decoded_zero={zero:?} expected=[124,116,104] byte_limit=0 {}",
        if zero_pass { "PASS" } else { "DEFECT" }
    );
    let invalid = [
        (0, 1, 1),
        (2, 1, 1),
        (1, 1, 0),
        (1, 1, 4),
        (1, usize::MAX, 2),
        (usize::MAX, usize::MAX, 1),
    ];
    for shape in invalid {
        ensure!(
            convert(&input, &output, shape, (mean, std)).is_err(),
            "RGB invalid extent accepted: {shape:?}"
        );
    }
    ensure!(
        super::vae::planar_f32_to_rgb_u8(
            &device,
            &kernel,
            &input,
            &output.slice(..2),
            (1, 1, 1),
            (mean, std)
        )
        .is_err(),
        "RGB short output accepted"
    );
    ensure!(
        convert(&input, &output, (1, 1, 1), ([f32::NAN; 3], std)).is_err(),
        "RGB nonfinite affine accepted"
    );
    ensure!(
        control_differences > 0,
        "RGB truncation control did not discriminate"
    );
    println!(
        "H3_RGB_CONTROL nearest_even_to_truncation byte_differences={control_differences} status=FAIL_AS_REQUIRED"
    );
    println!(
        "H3_RGB_GATE cells={cells} defects={defects} byte_limit=0 invalid_extents=8 exhaustive_patterns_per_channel=65536 channels=3"
    );
    ensure!(defects == 0, "H3_RGB_GATE DEFECT cells={defects}");
    Ok(())
}

/// Fused RMSNorm and indexed modulation preserve the five BF16 rounding boundaries.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn rms_norm_modulation_is_bitwise_invariant_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    device.finish_upload()?;
    let kernels = BlockKernels::new(&device)?;
    let plain_active = kernels
        .norm
        .occupancy_max_active_blocks_per_multiprocessor(HIDDEN_NORM_THREADS, 0, None)?;
    let fused_active = kernels
        .norm_modulate
        .occupancy_max_active_blocks_per_multiprocessor(HIDDEN_NORM_THREADS, 0, None)?;
    let gated_active = kernels
        .gated_add_rms
        .occupancy_max_active_blocks_per_multiprocessor(HIDDEN_NORM_THREADS, 0, None)?;
    println!(
        "H3_NORM_MODULATE_RESOURCE threads={HIDDEN_NORM_THREADS} plain_active={plain_active} fused_active={fused_active} gated_active={gated_active}"
    );
    ensure!(
        gated_active >= plain_active,
        "gated_add_rms_norm_modulate occupancy {gated_active} below rms_norm_bf16 {plain_active}"
    );
    let dim = 5376;
    let fp16 = device.info.arch.fp16_stored_half();
    let raw_guard = bf16::from_f32(-23.0);
    let guard = kernels::stored_half_words(fp16, "guard", vec![raw_guard])?[0];
    let mut cells = 0;
    let mut defects = 0;
    let mut control_bits = 0;
    for rows in [1usize, 2, 33, 65, 40_045, 60_431] {
        for (stride, entries) in [(2 * dim, 1u32), (2 * dim, 7), (6 * dim, 1), (6 * dim, 7)] {
            let index: Vec<u32> = (0..rows)
                .map(|r| ((r * 5 + r / 7) % entries as usize) as u32)
                .collect();
            let indices = s.clone_htod(&index)?;
            let mut weight: Vec<bf16> = (0..dim)
                .map(|d| bf16::from_f32(0.75 + (d * 31 % 257) as f32 / 512.0))
                .collect();
            weight[0] = bf16::from_f32(129.0 / 128.0);
            let gamma = s.clone_htod(&kernels::stored_half_words(fp16, "weight", weight)?)?;
            let mut table: Vec<bf16> = (0..stride * entries as usize)
                .map(|i| bf16::from_f32(((i * 37 + i / dim * 13) % 251) as f32 / 256.0 - 0.5))
                .collect();
            for entry in 0..entries as usize {
                table[entry * stride] = bf16::from_f32(-130.0 / 128.0);
                table[entry * stride + dim] = bf16::from_f32(1.0 / 128.0);
            }
            let params = s.clone_htod(&kernels::stored_half_words(fp16, "table", table)?)?;
            let mut input = s.alloc_zeros::<bf16>(rows * dim + 16)?;
            let mut serial = s.clone_htod(&vec![guard; rows * dim + 16])?;
            let mut fused = s.clone_htod(&vec![guard; rows * dim + 16])?;
            let input_at = pointer(&input, s) + 16;
            let serial_at = pointer(&serial, s) + 16;
            let fused_at = pointer(&fused, s) + 16;
            let norm = |output: u64| NormRows {
                input: input_at,
                weight: pointer(&gamma, s),
                output,
                rows,
                dim,
                threads: HIDDEN_NORM_THREADS,
                eps: 1e-5,
            };
            let modulation = |output: u64| ModulateRows {
                data: output,
                shift: pointer(&params, s),
                scale: pointer(&params, s) + 2 * dim as u64,
                index: pointer(&indices, s),
                rows,
                dim,
                stride,
                entries,
            };
            let launch = || kernels.rms_norm_modulate_f32(s, norm(fused_at), modulation(fused_at));
            s.synchronize()?;
            let fp16_batch = Fp16StoreBatch::begin(kernels.fp16_store, s, "rms_norm_modulate")?;
            fp16_batch.arm(s, &[(&kernels.norm_module, "norm")])?;
            let graph = capture_graph(s, true, launch)?;
            for replay in 0..2 {
                let host: Vec<bf16> = (0..rows * dim + 16)
                    .map(|i| {
                        if i < 8 || i >= rows * dim + 8 {
                            raw_guard
                        } else if replay == 0 && i < dim + 8 {
                            bf16::ONE
                        } else {
                            bf16::from_f32(
                                (((i - 8) * 43 + (i - 8) / dim * 17 + replay * 71) % 509) as f32
                                    / 127.0
                                    - 2.0,
                            )
                        }
                    })
                    .collect();
                // The captured input pointer remains fixed across both replays.
                let mut view = input.slice_mut(..);
                s.memcpy_htod(&kernels::stored_half_words(fp16, "input", host)?, &mut view)?;
                for captured in [false, true] {
                    s.memcpy_htod(&vec![guard; serial.len()], &mut serial)?;
                    s.memcpy_htod(&vec![guard; fused.len()], &mut fused)?;
                    kernels.rms_norm_f32(s, norm(serial_at))?;
                    kernels.row_modulate(s, modulation(serial_at))?;
                    if captured {
                        graph.launch()?;
                    } else {
                        launch()?;
                    }
                    let expected = s.clone_dtoh(&serial)?;
                    let actual = s.clone_dtoh(&fused)?;
                    ensure!(
                        expected
                            .iter()
                            .chain(&actual)
                            .all(|v| kernels::is_stored_finite(fp16, *v)),
                        "RUNNER_FAIL nonfinite norm/modulation"
                    );
                    ensure!(
                        actual[..8]
                            .iter()
                            .chain(&actual[actual.len() - 8..])
                            .all(|v| *v == guard),
                        "RUNNER_FAIL norm/modulation output guard"
                    );
                    let bits = expected
                        .iter()
                        .zip(&actual)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(bits > 0);
                    cells += 1;
                    if replay == 0 && rows == 1 && entries == 1 && stride == 2 * dim && !captured {
                        let unrounded_product = (129.0f32 / 128.0) * (129.0 / 128.0);
                        let control = bf16::from_f32(unrounded_product - 130.0 / 128.0);
                        ensure!(
                            expected[8] == bf16::ZERO && control.to_f32() == 1.0 / 16384.0,
                            "RUNNER_FAIL scaled-product round control fixture"
                        );
                        let control_word =
                            kernels::stored_half_words(fp16, "control", vec![control])?[0];
                        control_bits = usize::from(actual[8].to_bits() != control_word.to_bits());
                        let correct = if fp16 {
                            half::f16::from_bits(actual[8].to_bits()).to_f32()
                        } else {
                            actual[8].to_f32()
                        };
                        println!(
                            "H3_NORM_MODULATE_CONTROL omitted_scaled_product_round={} correct={correct} bit_differences={control_bits}",
                            control.to_f32(),
                        );
                    }
                    println!(
                        "H3_NORM_MODULATE_CELL rows={rows} stride={stride} entries={entries} replay={replay} captured={captured} bit_differences={bits}"
                    );
                }
            }
            fp16_batch.finish(s)?;
            for case in 0..6 {
                let mut n = norm(fused_at);
                let mut m = modulation(fused_at);
                match case {
                    0 => {
                        n.output += 2;
                        m.data = n.output;
                    }
                    1 => {
                        n.dim += 1;
                        m.dim = n.dim;
                    }
                    2 => n.threads -= 32,
                    3 => m.index = 0,
                    4 => m.entries = 0,
                    _ => {
                        m.stride = usize::MAX;
                        m.entries = 2;
                    }
                }
                ensure!(
                    kernels.rms_norm_modulate_f32(s, n, m).is_err(),
                    "invalid norm/modulation case={case} accepted"
                );
            }
        }
    }
    println!(
        "H3_NORM_MODULATE_GATE cells={cells} defects={defects} bit_limit=0 control_bit_differences={control_bits}"
    );
    ensure!(
        control_bits > 0,
        "RUNNER_FAIL scaled-product control undetected"
    );
    ensure!(
        defects == 0,
        "DEFECT norm/modulation bitwise cells={defects}"
    );
    let mut gated_cells = 0usize;
    let mut gated_defects = 0usize;
    for cell in [
        GatedRmsCell {
            rows: 4_103,
            gate_stride: 6 * dim,
            gate_entries: 7,
            norm_stride: 6 * dim,
            norm_entries: 7,
            alias_output: false,
        },
        GatedRmsCell {
            rows: 4_103,
            gate_stride: 6 * dim,
            gate_entries: 7,
            norm_stride: 2 * dim,
            norm_entries: 4,
            alias_output: true,
        },
        GatedRmsCell {
            rows: 39_741,
            gate_stride: 6 * dim,
            gate_entries: 4,
            norm_stride: 6 * dim,
            norm_entries: 4,
            alias_output: false,
        },
    ] {
        let bits = gated_rms_parent_bits(s, &kernels, dim, &cell)?;
        gated_defects += usize::from(bits > 0);
        gated_cells += 1;
        println!(
            "H3_GATED_RMS_CELL rows={} gate_stride={} norm_stride={} alias={} bit_differences={bits}",
            cell.rows, cell.gate_stride, cell.norm_stride, cell.alias_output
        );
    }
    let control_rows = gated_rms_raw_control(s, &kernels, dim)?;
    println!(
        "H3_GATED_RMS_GATE cells={gated_cells} defects={gated_defects} bit_limit=0 raw_variance_rows={control_rows}"
    );
    ensure!(
        control_rows == 1,
        "RUNNER_FAIL raw-variance control rows={control_rows}"
    );
    ensure!(
        gated_defects == 0,
        "DEFECT gated RMSNorm bitwise cells={gated_defects}"
    );
    Ok(())
}

struct GatedRmsCell {
    rows: usize,
    gate_stride: usize,
    gate_entries: u32,
    norm_stride: usize,
    norm_entries: u32,
    alias_output: bool,
}

#[test]
#[ignore = "GPU test"]
fn terminal_head_rows_match_parent_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernels = BlockKernels::new(&device)?;
    let (rows, dim, first) = (7usize, 5376usize, 2usize);
    let real = |i: usize, seed: usize| ((i * seed + seed) % 251) as f32 / 89.0 - 1.0;
    let word = |v: f32| {
        if kernels.fp16_store {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let data = |n: usize, seed: usize| (0..n).map(|i| word(real(i, seed))).collect::<Vec<_>>();
    let index = s.clone_htod(&[1u32, 0, 0, 1, 1, 0, 1])?;
    let gate = s.clone_htod(&data(2 * dim, 37))?;
    let weight = s.clone_htod(&data(dim, 13))?;
    let shift = s.clone_htod(&data(2 * dim, 23))?;
    let scale = s.clone_htod(&data(2 * dim, 43))?;
    for wide in [false, true] {
        if wide && !kernels.fp16_store {
            continue;
        }
        for gated in [false, true] {
            let xdata = data(rows * dim, 19);
            let x0 = s.clone_htod(&xdata)?;
            let x1 = s.clone_htod(&xdata)?;
            let update = s.clone_htod(&data(rows * dim, 41))?;
            let fw: Vec<_> = (0..rows * dim).map(|i| real(i, 19)).collect();
            let fx0 = s.clone_htod(&fw)?;
            let fx1 = s.clone_htod(&fw)?;
            let fy = s.clone_htod(&(0..rows * dim).map(|i| real(i, 41)).collect::<Vec<_>>())?;
            let expected = s.alloc_zeros::<bf16>(rows * dim)?;
            let output = s.clone_htod(&vec![-99f32; (rows - first + 1) * dim])?;
            let args = |xp| GatedAddRms {
                x: xp,
                y: if wide {
                    pointer(&fy, s)
                } else {
                    pointer(&update, s)
                },
                gate: if gated { pointer(&gate, s) } else { 0 },
                gate_index: pointer(&index, s),
                gate_entries: 2,
                gate_stride: dim,
                weight: pointer(&weight, s),
                output: pointer(&expected, s),
                shift: pointer(&shift, s),
                scale: pointer(&scale, s),
                norm_index: pointer(&index, s),
                norm_entries: 2,
                norm_stride: dim,
                rows,
                dim,
                eps: 1e-6,
            };
            let parent = args(if wide {
                pointer(&fx0, s)
            } else {
                pointer(&x0, s)
            });
            if gated {
                if wide {
                    kernels.gated_add_rms_wide(s, &parent)?;
                } else {
                    kernels.gated_add_rms(s, &parent)?;
                }
            } else {
                let n = NormRows {
                    input: parent.x,
                    weight: parent.weight,
                    output: parent.output,
                    rows,
                    dim,
                    eps: parent.eps,
                    threads: HIDDEN_NORM_THREADS,
                };
                let m = ModulateRows {
                    data: parent.output,
                    shift: parent.shift,
                    scale: parent.scale,
                    index: parent.norm_index,
                    rows,
                    dim,
                    stride: dim,
                    entries: 2,
                };
                if wide {
                    kernels.rms_wide_mod(s, n, m)?;
                } else {
                    kernels.rms_norm_modulate_f32(s, n, m)?;
                }
            }
            let head = HeadRows {
                ptr: pointer(&output, s),
                first,
                rows: rows - first,
                dim,
            };
            kernels.terminal_norm(
                s,
                &args(if wide {
                    pointer(&fx1, s)
                } else {
                    pointer(&x1, s)
                }),
                head,
                wide,
            )?;
            let words = s.clone_dtoh(&expected)?;
            let widen = |x: bf16| {
                if kernels.fp16_store {
                    half::f16::from_bits(x.to_bits()).to_f32()
                } else {
                    x.to_f32()
                }
            };
            let got = s.clone_dtoh(&output)?;
            let used = (rows - first) * dim;
            ensure!(
                got[..used]
                    .iter()
                    .zip(&words[first * dim..])
                    .all(|(&a, &b)| a.to_bits() == widen(b).to_bits()),
                "terminal head F32 words"
            );
            ensure!(
                got[used..].iter().all(|&a| a == -99.0),
                "terminal head guard"
            );
            ensure!(
                got[..used]
                    .iter()
                    .zip(&words[(first - 1) * dim..])
                    .any(|(&a, &b)| a.to_bits() != widen(b).to_bits()),
                "wrong suffix escaped"
            );
            if wide {
                ensure!(s.clone_dtoh(&fx0)? == s.clone_dtoh(&fx1)?, "wide residual");
            } else {
                ensure!(s.clone_dtoh(&x0)? == s.clone_dtoh(&x1)?, "half residual");
            }
        }
    }
    Ok(())
}

mod kernels;

mod ffn_gguf;

mod video_replay;

mod e2e;

mod image;

mod resident;

mod hyperflow_block;

mod hyperflow_step;
use e2e::*;
use hyperflow_block::*;
use image::*;
use kernels::*;
use video_replay::*;

mod direct_batch;
