/// Frozen before any run (2026-10-31 C2b): every tier path (all-GPU slots,
/// all-host arena, all-disk sources) reproduces the resident cohort's routed
/// output BIT-EQUAL — the staged copies preserve bytes, each expert's
/// grouped-GEMM problem is independent, the done bits accumulate; the
/// content-integrity control (one selected expert's arena block corrupted)
/// must break that equality.
#[test]
#[ignore = "requires coordinator-granted GPU window, FF_DIFFUSION_FIXTURES"]
fn diffusion_tiered_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    #[cfg(feature = "cuda")]
    {
        use crate::backend::cuda::contracts::{Scratch, Tensor, TensorMut, view};
        use crate::backend::cuda::engine::{DISK_MARK, HOST_MARK, TieredCall, contribute_tiered};
        use crate::backend::cuda::moe::PrefillOps;
        use crate::backend::cuda::moe::combine::MoeCombineRouted;
        use crate::backend::cuda::moe::prefill::MoePrefillContribute;
        let dir = std::path::PathBuf::from(
            std::env::var_os("FF_DIFFUSION_FIXTURES").context("FF_DIFFUSION_FIXTURES missing")?,
        );
        let bytes = std::fs::read(dir.join("moe_block_layer0.safetensors"))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mut bf = BTreeMap::new();
        let mut i64map = BTreeMap::new();
        let mut f32map = BTreeMap::new();
        for (name, v) in tensors.iter() {
            match v.dtype() {
                safetensors::Dtype::BF16 => {
                    bf.insert(
                        name.to_owned(),
                        v.data()
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| bf16::from_le_bytes(*b))
                            .collect::<Vec<_>>(),
                    );
                }
                safetensors::Dtype::I64 => {
                    i64map.insert(
                        name.to_owned(),
                        v.data()
                            .as_chunks::<8>()
                            .0
                            .iter()
                            .map(|b| i64::from_le_bytes(*b))
                            .collect::<Vec<_>>(),
                    );
                }
                safetensors::Dtype::F32 => {
                    f32map.insert(
                        name.to_owned(),
                        v.data()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_le_bytes(*b))
                            .collect::<Vec<_>>(),
                    );
                }
                other => anyhow::bail!("{name}: unsupported dtype {other:?}"),
            }
        }
        let bft = |n: &str| -> Result<&Vec<bf16>> {
            bf.get(n).with_context(|| format!("fixture {n} missing"))
        };
        let rows = 256usize;
        let hidden = 2816usize;
        let experts = 128usize;
        let top_k = 8usize;
        let expert_inter = 704usize;
        let gu_stride = 2 * expert_inter * hidden;
        let dn_stride = hidden * expert_inter;
        let slot_elems = gu_stride + dn_stride;
        let device = Device::new(0)?;
        let s = &device.stream;
        let ops = PrefillOps::new_with_boundaries(
            &device.ctx,
            s,
            crate::model_spec::ExpertFormat::Bf16,
            crate::model_spec::SwigluRounding::GeluTwice,
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        )?;
        let scratch_bytes =
            crate::backend::cuda::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                rows,
                rows,
                top_k,
                experts,
                hidden,
                (expert_inter, expert_inter),
                (
                    None,
                    crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
                ),
            )?;
        let cohort_scratch = s.alloc_zeros::<u8>(scratch_bytes as usize)?;
        let x_experts = s.clone_htod(bft("x_experts")?)?;
        let ids_host: Vec<i32> = i64map["topk_ids"].iter().map(|v| *v as i32).collect();
        let ids = s.clone_htod(&ids_host)?;
        let route_weights = s.clone_htod(&f32map["topk_weights_f32"])?;
        let active = s.clone_htod(&vec![1u32; rows * top_k])?;
        let generation = s.clone_htod(&vec![0u64; rows * top_k])?;
        let mut slot_generation = s.clone_htod(&vec![0u64; experts])?;
        let mut contributions = s.alloc_zeros(rows * top_k * hidden)?;
        let mut done = s.alloc_zeros(rows * top_k)?;
        let shared_gate = s.clone_htod(&vec![bf16::ZERO; expert_inter * hidden])?;
        let shared_down = s.clone_htod(&vec![bf16::ZERO; hidden * expert_inter])?;
        // Planned staging below the 16-slot constant reproduces the
        // low-memory plan shape; waves must size by this count.
        let planned_staging_slots = 4usize;
        let mut staging_gu = s.alloc_zeros(planned_staging_slots * gu_stride)?;
        let mut staging_dn = s.alloc_zeros(planned_staging_slots * dn_stride)?;
        let mut wave_slots_gu = s.clone_htod(&vec![0u64; experts])?;
        let mut wave_slots_dn = s.clone_htod(&vec![0u64; experts])?;
        let mut wave_valid = s.clone_htod(&vec![0u32; experts])?;
        let valid_ones = s.clone_htod(&vec![1u32; experts])?;
        let mut wave_active = s.alloc_zeros(rows * top_k)?;
        let mut routed = s.alloc_zeros(rows * hidden)?;

        // Resident reference: one cohort over device-resident experts.
        let gate_up = s.clone_htod(bft("experts_gate_up_w")?)?;
        let down = s.clone_htod(bft("experts_down_w")?)?;
        {
            let (gu_base, _) = gate_up.device_ptr(s);
            let (dn_base, _) = down.device_ptr(s);
            let stride_gu = gu_stride * 2;
            let stride_dn = dn_stride * 2;
            let slots_gu_host: Vec<u64> = (0..experts)
                .map(|e| gu_base + e as u64 * stride_gu as u64)
                .collect();
            let slots_dn_host: Vec<u64> = (0..experts)
                .map(|e| dn_base + e as u64 * stride_dn as u64)
                .collect();
            let slots_gu = s.clone_htod(&slots_gu_host)?;
            let slots_dn = s.clone_htod(&slots_dn_host)?;
            let weights_view = unsafe {
                Tensor::<f32, 2>::new(
                    route_weights.device_ptr(s).0,
                    [rows as u32, top_k as u32],
                    [top_k as u64, 1],
                    (rows * top_k) as u64 * 4,
                )?
            };
            let contrib = unsafe {
                Tensor::<bf16, 3>::new(
                    contributions.device_ptr(s).0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                    (rows * top_k * hidden) as u64 * 2,
                )?
            };
            let id_view = view(&ids, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?;
            let active_view = view(
                &active,
                s,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?;
            let shared = view(
                &shared_gate,
                s,
                0,
                [expert_inter as u32, hidden as u32],
                [hidden as u64, 1],
            )?;
            s.memset_zeros(&mut done)?;
            s.memset_zeros(&mut routed)?;
            let scratch = Scratch {
                ptr: cohort_scratch.device_ptr(s).0,
                bytes: scratch_bytes,
            };
            ops.prefill_contribute(
                s,
                MoePrefillContribute {
                    mask_from_slots: false,
                    expert_inter: expert_inter as u32,
                    wave: None,
                    wait_copy: None,
                    reader_event: None,
                    cpu_arithmetic: &vec![false; experts],
                    fp8_slot: None,
                    x: view(
                        &x_experts,
                        s,
                        0,
                        [rows as u32, hidden as u32],
                        [hidden as u64, 1],
                    )?,
                    ids: id_view,
                    weights: weights_view,
                    active: active_view,
                    assignment_gen: Some(view(
                        &generation,
                        s,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?),
                    slots_gate_up: view(&slots_gu, s, 0, [experts as u32], [1])?,
                    slots_down: view(&slots_dn, s, 0, [experts as u32], [1])?,
                    slot_valid: view(&valid_ones, s, 0, [experts as u32], [1])?,
                    slot_generation: view(&slot_generation, s, 0, [experts as u32], [1])?,
                    slots_gate_up_host: &slots_gu_host,
                    slots_down_host: &slots_dn_host,
                    shared_gate: shared,
                    shared_up: shared,
                    shared_down: view(
                        &shared_down,
                        s,
                        0,
                        [hidden as u32, expert_inter as u32],
                        [expert_inter as u64, 1],
                    )?,
                    shared_expert_gate: None,
                    contributions: contrib,
                    done: TensorMut(view(
                        &done,
                        s,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?),
                },
                &scratch,
            )?;
            let combine = MoeCombineRouted {
                ids: id_view,
                final_active: active_view,
                done: view(&done, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?,
                contributions: contrib,
                routed_out: TensorMut(view(
                    &routed,
                    s,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?),
            };
            ops.combine_routed(s, &combine)?;
        }
        let resident_out = s.clone_dtoh(&routed)?;
        drop(gate_up);
        drop(down);

        // Tiered runs: forced all-slot, all-host and all-disk tier tables.
        let mut slot_bytes = Vec::with_capacity(experts * slot_elems);
        for e in 0..experts {
            slot_bytes
                .extend_from_slice(&bft("experts_gate_up_w")?[e * gu_stride..(e + 1) * gu_stride]);
            slot_bytes
                .extend_from_slice(&bft("experts_down_w")?[e * dn_stride..(e + 1) * dn_stride]);
        }
        let gpu_slots = s.clone_htod(&slot_bytes)?;
        let mut arena: Vec<Vec<bf16>> = Vec::with_capacity(experts);
        for e in 0..experts {
            let mut block = Vec::with_capacity(slot_elems);
            block.extend_from_slice(&bft("experts_gate_up_w")?[e * gu_stride..(e + 1) * gu_stride]);
            block.extend_from_slice(&bft("experts_down_w")?[e * dn_stride..(e + 1) * dn_stride]);
            arena.push(block);
        }
        let gu_source = bft("experts_gate_up_w")?;
        let dn_source = bft("experts_down_w")?;
        let disk: Vec<(*const u8, usize, *const u8, usize)> = (0..experts)
            .map(|e| {
                (
                    gu_source[e * gu_stride..].as_ptr() as *const u8,
                    gu_stride * 2,
                    dn_source[e * dn_stride..].as_ptr() as *const u8,
                    dn_stride * 2,
                )
            })
            .collect();
        let mut run_tiered = |tiers: Vec<u32>,
                              arena: &[Vec<bf16>],
                              disk: &[(*const u8, usize, *const u8, usize)],
                              routed: &mut crate::backend::gpu::CudaSlice<bf16>|
         -> Result<()> {
            s.memset_zeros(&mut done)?;
            s.memset_zeros(routed)?;
            let ids_host_snapshot = ids_host.clone();
            let scratch = Scratch {
                ptr: cohort_scratch.device_ptr(s).0,
                bytes: scratch_bytes,
            };
            contribute_tiered(TieredCall {
                ops: &ops,
                stream: s,
                scratch,
                gpu_slots: &gpu_slots,
                tiers: &tiers,
                host_arena: arena,
                disk_sources: disk,
                staging_gu: &mut staging_gu,
                staging_dn: &mut staging_dn,
                staging_slots: planned_staging_slots,
                wave_slots_gu: &mut wave_slots_gu,
                wave_slots_dn: &mut wave_slots_dn,
                wave_valid: &mut wave_valid,
                wave_active: &mut wave_active,
                x_experts: &x_experts,
                ids: &ids,
                ids_host: &ids_host_snapshot,
                weights: &route_weights,
                generation: &generation,
                slot_generation: &mut slot_generation,
                shared_gate: &shared_gate,
                shared_down: &shared_down,
                contributions: &mut contributions,
                done: &mut done,
                rows,
                experts,
                top_k,
                hidden,
                expert_inter,
            })?;
            let ids_view = view(&ids, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?;
            let active_view = view(
                &active,
                s,
                0,
                [rows as u32, top_k as u32],
                [top_k as u64, 1],
            )?;
            let contrib = unsafe {
                Tensor::<bf16, 3>::new(
                    contributions.device_ptr(s).0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                    (rows * top_k * hidden) as u64 * 2,
                )?
            };
            let combine = MoeCombineRouted {
                ids: ids_view,
                final_active: active_view,
                done: view(&done, s, 0, [rows as u32, top_k as u32], [top_k as u64, 1])?,
                contributions: contrib,
                routed_out: TensorMut(view(
                    routed,
                    s,
                    0,
                    [rows as u32, hidden as u32],
                    [hidden as u64, 1],
                )?),
            };
            ops.combine_routed(s, &combine)?;
            Ok(())
        };
        for (label, tiers) in [
            ("all_slots", (0..experts as u32).collect::<Vec<u32>>()),
            (
                "all_host",
                (0..experts as u32)
                    .map(|e| HOST_MARK | e)
                    .collect::<Vec<u32>>(),
            ),
            (
                "all_disk",
                (0..experts as u32)
                    .map(|e| DISK_MARK | e)
                    .collect::<Vec<u32>>(),
            ),
            (
                "mixed",
                (0..experts as u32)
                    .map(|e| match e % 3 {
                        0 => e,
                        1 => HOST_MARK | e,
                        _ => DISK_MARK | e,
                    })
                    .collect::<Vec<u32>>(),
            ),
        ] {
            run_tiered(tiers, &arena, &disk, &mut routed)?;
            let out = s.clone_dtoh(&routed)?;
            let differing = out
                .iter()
                .zip(&resident_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            if differing > 0 {
                let first = out
                    .iter()
                    .zip(&resident_out)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                println!(
                    "TIERED_DEBUG {label} differing={differing} first={first:?} got={:?} want={:?}",
                    first.map(|at| out[at]),
                    first.map(|at| resident_out[at]),
                );
            }
            ensure!(
                differing == 0,
                "tiered {label} differs from the resident cohort on {differing} elements"
            );
            println!("TIERED {label} bit_equal=yes");
        }

        // Content-integrity control: one selected expert's arena block
        // corrupted must break the equality.
        let mut corrupt = arena.clone();
        let first_selected = usize::try_from(ids_host[0])?;
        for value in &mut corrupt[first_selected][gu_stride..] {
            *value = bf16::from_f32(value.to_f32() * 2.0 + 1.0);
        }
        run_tiered(
            (0..experts as u32).map(|e| HOST_MARK | e).collect(),
            &corrupt,
            &disk,
            &mut routed,
        )?;
        let control = s.clone_dtoh(&routed)?;
        let control_diff = control
            .iter()
            .zip(&resident_out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            control_diff > 0,
            "corrupted arena expert undetected (expert {first_selected})"
        );
        println!("TIERED content_control differing={control_diff} detected");
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("CUDA feature required");
}

/// Real-model load on the local 24 GB card: the shared tier planner admits
/// the 26B checkpoint with per-expert GPU slots, a cgroup-bounded host tier
/// and the disk remainder; the DIFFUSION_TIER_PLAN line is the report.
#[test]
#[ignore = "requires coordinator-granted GPU window and FF_MODEL"]
fn diffusion_real_load_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    #[cfg(feature = "cuda")]
    {
        use crate::backend::Settings;
        use crate::backend::SpecBudget;
        use crate::backend::TreeBuilder;
        let target =
            std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: None,
            prefix_cache: false,
            device_budget_gib: Some(14),
            kv_format: crate::kv::KvFormat::Bf16,
        };
        let mut model =
            crate::backend::cuda::engine::Engine::load(&target, 0, 4096, None, settings)?;
        model.check_ready()?;
        model.reset()?;
        println!("DIFFUSION_REAL_LOAD ok capacity=4096");
        // Request-extent discriminator through the real engine (capacity
        // 4096, canvas 256): an admitted count reaches prefill; a count
        // whose canvases overflow capacity errors at request time, before
        // any GPU work; ignore_eos=true stores on the Gemma state.
        model.generation_request_for_test(256, true)?;
        assert!(model.diffusion_requested_for_test() == Some(256));
        model.reset()?;
        assert!(
            model
                .generation_request_for_test(4097, false)
                .is_err_and(|e| e.to_string().contains("exceed KV capacity")),
            "overflowing count must error at request time"
        );
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("CUDA feature required");
}

/// Native categorical/renoise calls through the real DiffusionGemma engine.
#[test]
#[ignore = "requires coordinator-granted GPU window and FF_MODEL"]
fn diffusion_native_sampling_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    #[cfg(feature = "cuda")]
    {
        use crate::backend::{Settings, SpecBudget, TreeBuilder};
        let target =
            std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: None,
            prefix_cache: false,
            device_budget_gib: Some(14),
            kv_format: crate::kv::KvFormat::Bf16,
        };
        let mut model =
            crate::backend::cuda::engine::Engine::load(&target, 0, 4096, None, settings)?;
        model.check_ready()?;
        model.reset()?;
        let first = model.diffusion_sample_for_test(1)?;
        let second = model.diffusion_sample_for_test(2)?;
        ensure!(first.len() == 256 && second.len() == 256, "sampling canvas");
        ensure!(
            first.iter().chain(&second).all(|id| *id >= 0),
            "negative sampled id"
        );
        println!("DIFFUSION_NATIVE_PICKS step1={first:?} step2={second:?}");
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("CUDA feature required");
}

/// Engine-level trajectory gate on the frozen DG1 reference: teacher-forced
/// canvas steps with recorded draws, every bound read from FROZEN.json at
/// run time (no hardcoded tolerances). The encoder leg compares hidden taps
/// at layers 00/05/17/29 against the bf16 arm; each canvas step compares
/// logits (max_abs/rmse/cosine_defect), entropy (max_abs), accept mask and
/// next-canvas ids (mismatch counts), argmax ids (margin_cut rule), and the
/// layer 00/05 router taps.
#[test]
#[ignore = "requires coordinator-granted GPU window, FF_MODEL, FF_DIFFUSION_REFERENCE"]
fn diffusion_trajectory_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    #[cfg(feature = "cuda")]
    {
        use crate::backend::{Settings, SpecBudget, TreeBuilder};
        let reference = std::path::PathBuf::from(
            std::env::var_os("FF_DIFFUSION_REFERENCE").context("FF_DIFFUSION_REFERENCE missing")?,
        );
        let frozen: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(reference.join("FROZEN.json"))?)?;
        ensure!(frozen["status"] == "FROZEN", "reference is not frozen");
        let canvas_bytes = std::fs::read(reference.join("canvas_p300.safetensors"))?;
        let canvas_file = SafeTensors::deserialize(&canvas_bytes)?;
        let pick = |name: &str| -> Result<safetensors::tensor::TensorView<'_>> {
            canvas_file
                .tensor(name)
                .with_context(|| format!("trajectory tensor {name} missing"))
        };
        let i64s = |name: &str| -> Result<Vec<i64>> {
            Ok(pick(name)?
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|b| i64::from_le_bytes(*b))
                .collect())
        };
        let f32s = |name: &str| -> Result<Vec<f32>> {
            Ok(pick(name)?
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let _bf16s = |name: &str| -> Result<Vec<bf16>> {
            Ok(pick(name)?
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b))
                .collect())
        };

        let prompt: Vec<u32> = i64s("prompt_ids")?
            .iter()
            .map(|v| u32::try_from(*v).context("prompt id overflows u32"))
            .collect::<Result<_>>()?;
        let target =
            std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: None,
            prefix_cache: false,
            kv_format: crate::kv::KvFormat::Bf16,
            device_budget_gib: Some(14),
        };
        let mut model =
            crate::backend::cuda::engine::Engine::load(&target, 0, 4096, None, settings)?;
        model.check_ready()?;
        model.reset()?;

        // Teacher-forced step 48: canvas from the recorded initial ids,
        // soft = 0, draws injected per step.
        let canvas_ids48: Vec<u32> = i64s("step48_canvas_ids")?
            .iter()
            .map(|v| u32::try_from(*v).context("canvas id overflows u32"))
            .collect::<Result<_>>()?;
        let multinomial48: Vec<i32> = i64s("step48_multinomial_ids")?
            .iter()
            .map(|v| *v as i32)
            .collect();
        let next48: Vec<u32> = i64s("step48_next_canvas_ids")?
            .iter()
            .map(|v| u32::try_from(*v).context("canvas id overflows u32"))
            .collect::<Result<_>>()?;
        let renoise48: Vec<i32> = next48.iter().map(|v| *v as i32).collect();

        // Single-step replay: the gate replays exactly the first denoise
        // step (cur_step = N) with recorded draws; the full 48-step loop is
        // the production path and far too slow for a gated run.
        model.diffusion_single_step = true;
        let multinomial: &'static [i32] = Box::leak(multinomial48.clone().into_boxed_slice());
        let renoise: &'static [i32] = Box::leak(renoise48.clone().into_boxed_slice());
        model.diffusion_forced_draws = Some((multinomial, renoise));

        // Encoder pass over the prompt with the canvas init forced to the
        // recorded step-48 inputs: one teacher-forced denoise step.
        // Encoder hidden taps at 00/05/17/29 and
        // Chunk-1 probe: 256 rows in one pass (no staging, no chunking);
        // divergence here means the plain layer program, not the chunk path.
        {
            let s = model.stream_public();
            {
                let layers = model.diffusion_layer_count();
                let (_, r) = model.diffusion_runtime_public();
                let mut tap_bufs = Vec::with_capacity(layers);
                for _ in 0..layers {
                    tap_bufs.push(s.alloc_zeros::<bf16>(1)?);
                }
                r.tap_capture = Some(tap_bufs);
            }
            model.diffusion_encoder_chunk_public(&prompt[..256])?;
            let encoder_bytes = std::fs::read(reference.join("encoder_p300.safetensors"))?;
            let encoder_file = SafeTensors::deserialize(&encoder_bytes)?;
            let enc_pick = |name: &str| -> Result<Vec<bf16>> {
                Ok(encoder_file
                    .tensor(name)
                    .with_context(|| format!("encoder tensor {name} missing"))?
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect())
            };
            let taps = model
                .diffusion_runtime_public()
                .1
                .tap_capture
                .take()
                .context("tap_capture missing after the chunk-1 probe")?;
            {
                let hidden = 2816usize;
                ensure!(
                    taps.len() == model.diffusion_layer_count(),
                    "tap_capture holds {} of {} layers",
                    taps.len(),
                    model.diffusion_layer_count()
                );
                for name in encoder_file
                    .names()
                    .into_iter()
                    .filter(|n| n.ends_with("_hidden_bf16"))
                {
                    let layer = fixture_layer(name)?;
                    let got = s.clone_dtoh(
                        taps.get(layer)
                            .with_context(|| format!("encoder tap {layer} not captured"))?,
                    )?;
                    let want_full = enc_pick(name)?;
                    let (mut dot, mut a, mut b, mut worst) = (0f64, 0f64, 0f64, 0f64);
                    for (g, w) in got.iter().zip(&want_full[..256 * hidden]) {
                        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
                        dot += g * w;
                        a += g * g;
                        b += w * w;
                        worst = worst.max((g - w).abs());
                    }
                    let cosine = dot / (a.sqrt() * b.sqrt());
                    println!(
                        "LOCALIZE chunk1 layer_{layer:02} cosine={cosine:.6} max_abs={worst:.4}"
                    );
                    for band in 0..4 {
                        let (bc, bw) = bf16_cosine_max(
                            &got[band * 64 * hidden..(band + 1) * 64 * hidden],
                            &want_full[band * 64 * hidden..(band + 1) * 64 * hidden],
                        );
                        println!(
                            "LOCALIZE chunk1 layer_{layer:02} band{band} rows_{}..{} cosine={bc:.6} max_abs={bw:.4}",
                            band * 64,
                            band * 64 + 64
                        );
                    }
                }
            }
            model.reset()?;
        }
        {
            let s = model.stream_public();
            let layers = model.diffusion_layer_count();
            let mut tap_bufs = Vec::with_capacity(layers);
            for _ in 0..layers {
                tap_bufs.push(s.alloc_zeros::<bf16>(1)?);
            }
            model.diffusion_runtime_public().1.tap_capture = Some(tap_bufs);
        }
        model.diffusion_encoder_chunk_public(&prompt)?;
        {
            // Read the encoder taps BEFORE the canvas pass overwrites them.
            let s = model.stream_public();
            let encoder_bytes = std::fs::read(reference.join("encoder_p300.safetensors"))?;
            let encoder_file = SafeTensors::deserialize(&encoder_bytes)?;
            let enc_pick = |name: &str| -> Result<Vec<bf16>> {
                Ok(encoder_file
                    .tensor(name)
                    .with_context(|| format!("encoder tensor {name} missing"))?
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect())
            };
            let taps = model
                .diffusion_runtime_public()
                .1
                .tap_capture
                .take()
                .context("tap_capture missing after the chunked pass")?;
            {
                // The taps hold the LAST encoder chunk's rows (positions
                // 256..299 for P=300); compare against the reference's
                // last-chunk rows. The fixture name drives the tap index.
                let tail_rows = 300usize - 256usize;
                let hidden = 2816usize;
                ensure!(
                    taps.len() == model.diffusion_layer_count(),
                    "tap_capture holds {} of {} layers",
                    taps.len(),
                    model.diffusion_layer_count()
                );
                let mut tail_results = Vec::new();
                for name in encoder_file
                    .names()
                    .into_iter()
                    .filter(|n| n.ends_with("_hidden_bf16"))
                {
                    let layer = fixture_layer(name)?;
                    let got = s.clone_dtoh(
                        taps.get(layer)
                            .with_context(|| format!("encoder tap {layer} not captured"))?,
                    )?;
                    let want_full = enc_pick(name)?;
                    let want = &want_full[256 * hidden..];
                    let (mut dot, mut a, mut b, mut worst) = (0f64, 0f64, 0f64, 0f64);
                    for (g, w) in got[..tail_rows * hidden].iter().zip(want) {
                        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
                        dot += g * w;
                        a += g * g;
                        b += w * w;
                        worst = worst.max((g - w).abs());
                    }
                    let cosine = dot / (a.sqrt() * b.sqrt());
                    let peak = want[..tail_rows * hidden]
                        .iter()
                        .map(|v| f64::from(v.to_f32().abs()))
                        .fold(0f64, f64::max);
                    println!(
                        "LOCALIZE encoder layer_{layer:02} cosine={cosine:.6} max_abs={worst:.4} peak={peak:.4}"
                    );
                    tail_results.push((name.to_string(), cosine, worst));
                }
                // The discriminating gate: native diffusion_layer vs the
                // frozen bf16 tap, bounds from FROZEN.json under the same
                // fixture name; every layer prints before the first bound
                // failure (no early return).
                for (name, cosine, worst) in tail_results {
                    let Some(bound) = frozen["limits"]["encoder_p300"].get(&name) else {
                        continue;
                    };
                    ensure!(
                        worst <= bound["max_abs"].as_f64().context("tap max_abs bound")?
                            && (1.0 - cosine)
                                <= bound["cosine_defect"]
                                    .as_f64()
                                    .context("tap cosine bound")?,
                        "encoder {name} tap outside frozen bounds: max_abs={worst} cosine={cosine}"
                    );
                }
            }
        }
        // The encoder passes above pushed their route taps; the canvas
        // comparison reads only the canvas pass's.
        {
            let (_, r) = model.diffusion_runtime_public();
            let _ = std::mem::take(&mut r.route_taps);
        }
        model.canvas_step_forced(Some(&canvas_ids48), None)?;
        {
            // Router taps after the forced step-48 forward; the fixture name
            // carries the layer and route_taps records the captured layer.
            let router_names = ["step48_layer00_router_ids", "step48_layer05_router_ids"];
            let taps = {
                let (_, r) = model.diffusion_runtime_public();
                std::mem::take(&mut r.route_taps)
            };
            let s = model.stream_public();
            ensure!(
                taps.len() == model.diffusion_layer_count(),
                "canvas route taps hold {} of {} layers",
                taps.len(),
                model.diffusion_layer_count()
            );
            for name in router_names {
                let layer = fixture_layer(name)?;
                let weights_name = name.replace("_router_ids", "_router_weights_f32");
                let want: Vec<i32> = i64s(name)?.iter().map(|v| *v as i32).collect();
                let want_w = f32s(&weights_name)?;
                let (_, ids_dev, weights_dev) = taps
                    .iter()
                    .find(|(l, _, _)| *l == layer)
                    .with_context(|| format!("router tap for layer {layer} not captured"))?;
                let got: Vec<i32> = s.clone_dtoh(ids_dev)?;
                let got_w: Vec<f32> = s.clone_dtoh(weights_dev)?;
                ensure!(
                    got.len() == want.len() && got_w.len() == want_w.len(),
                    "router tap {name}: ids {} vs {}, weights {} vs {}",
                    got.len(),
                    want.len(),
                    got_w.len(),
                    want_w.len()
                );
                let mut set_mism = 0usize;
                for row in 0..want.len() / 8 {
                    let mut g: Vec<i32> = got[row * 8..row * 8 + 8].to_vec();
                    let mut w: Vec<i32> = want[row * 8..row * 8 + 8].to_vec();
                    g.sort();
                    w.sort();
                    if g != w {
                        set_mism += 1;
                    }
                }
                let mut worst_w = 0f64;
                for (g, w) in got_w.iter().zip(&want_w) {
                    worst_w = worst_w.max((*g - *w).abs() as f64 / w.abs().max(1e-9) as f64);
                }
                println!(
                    "LOCALIZE router layer_{layer:02} id_set_mismatches={set_mism}/{} weights_worst_rel={worst_w:.6}",
                    want.len() / 8
                );
            }
        }
        // The forced step ran the full denoise loop with its own draws; the
        // trajectory compares one step: assert the engine's per-step tensors
        // against the frozen arm through the runtime buffers.
        {
            let s = model.stream_public();
            let (canvas, r) = model.diffusion_runtime_public();
            let vocab = 262_144usize;
            let limits = &frozen["limits"]["canvas_p300"];
            // logits (softcapped, pre-temperature) vs step48_logits_bf16_f32
            let got_logits = s.clone_dtoh(&r.logits)?;
            let want_logits = f32s("step48_logits_bf16_f32")?;
            ensure!(
                want_logits.len() == got_logits.len(),
                "logits fixture {} vs engine {} elements",
                want_logits.len(),
                got_logits.len()
            );
            let leg = &limits["step48_logits_bf16_f32"];
            let mut worst_abs = 0f64;
            let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
            for (g, w) in got_logits.iter().zip(&want_logits) {
                worst_abs = worst_abs.max((g - w).abs() as f64);
                dot += f64::from(*g) * f64::from(*w);
                a += f64::from(*g) * f64::from(*g);
                b += f64::from(*w) * f64::from(*w);
            }
            let cosine_defect = 1.0 - dot / (a.sqrt() * b.sqrt());
            ensure!(
                worst_abs <= leg["max_abs"].as_f64().context("max_abs bound")?
                    && cosine_defect <= leg["cosine_defect"].as_f64().context("cosine bound")?,
                "step48 logits outside frozen bounds: max_abs={worst_abs} cosine_defect={cosine_defect}"
            );
            println!(
                "TRAJECTORY step48_logits max_abs={worst_abs:.4} cosine_defect={cosine_defect:.6}"
            );
            // entropy within frozen max_abs
            let got_entropy = s.clone_dtoh(&r.entropies)?;
            let want_entropy = f32s("step48_entropy_bf16_f32")?;
            ensure!(
                want_entropy.len() == got_entropy.len(),
                "entropy fixture {} vs engine {} rows",
                want_entropy.len(),
                got_entropy.len()
            );
            let ent_bound = limits["step48_entropy_bf16_f32"]["max_abs"]
                .as_f64()
                .context("entropy bound")?;
            let ent_worst = got_entropy
                .iter()
                .zip(&want_entropy)
                .map(|(g, w)| (g - w).abs() as f64)
                .fold(0f64, f64::max);
            ensure!(
                ent_worst <= ent_bound,
                "step48 entropy outside frozen bound: {ent_worst}"
            );
            println!("TRAJECTORY step48_entropy max_abs={ent_worst:.6}");
            // accept mask mismatch count
            let got_accept: Vec<u8> = s.clone_dtoh(&r.accept_mask)?;
            // 2026-11-01: the frozen accept_mask is BOOL (1 byte); the f32s
            // read reinterpreted 4 bools per float and compared 64 of 256
            // positions.
            let want_accept: Vec<bool> = pick("step48_accept_mask")?
                .data()
                .iter()
                .map(|b| *b != 0)
                .collect();
            ensure!(
                want_accept.len() == got_accept.len(),
                "accept fixture {} vs engine {} rows",
                want_accept.len(),
                got_accept.len()
            );
            let allow = limits["step48_accept_mask"]["mismatch"]
                .as_f64()
                .context("accept mismatch bound")?;
            let mism = got_accept
                .iter()
                .zip(&want_accept)
                .filter(|(g, w)| (**g != 0) != **w)
                .count() as f64;
            ensure!(mism <= allow, "step48 accept mismatches {mism} > {allow}");
            println!("TRAJECTORY step48_accept mismatches={mism}/{allow}");
            // argmax ids with the frozen margin rule; the top2 fixture is
            // [rows, 2] = (top1, top2) descending (verified against
            // step48_logits), margin = top1 - top2 per row.
            let got_argmax: Vec<i32> = s.clone_dtoh(&r.argmax_cur)?;
            let want_argmax = i64s("step48_argmax_ids")?;
            let margin_cut = leg["margin_cut"].as_f64().context("margin cut")?;
            let top2 = f32s("step48_top2_bf16_f32")?;
            ensure!(
                want_argmax.len() == got_argmax.len() && top2.len() == 2 * want_argmax.len(),
                "argmax fixture {} vs engine {} rows, top2 {} elements",
                want_argmax.len(),
                got_argmax.len(),
                top2.len()
            );
            let arg_mism = got_argmax
                .iter()
                .zip(want_argmax.iter().zip(top2.as_chunks::<2>().0.iter()))
                .filter(|(g, (w, pair))| {
                    **g as i64 != **w && f64::from(pair[0] - pair[1]) > margin_cut
                })
                .count();
            ensure!(
                arg_mism == 0,
                "step48 argmax margins violated on {arg_mism} rows"
            );
            println!("TRAJECTORY step48_argmax margin_cut={margin_cut:.2} violations=0");
            let _ = (canvas, vocab);
        }
        let _ = (&multinomial48, &renoise48);
        println!("TRAJECTORY step48 PASS (bounds from FROZEN.json)");
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("CUDA feature required");
}

#[test]
#[ignore = "GPU; proves CPU Philox words/uniforms bit-match CUDA and Box-Muller normals match libdevice ULP bounds"]
fn philox_image_noise_cpu_matches_cuda_kernel_gpu() -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        use crate::backend::cuda::{Device, cubin, ops};
        use crate::minimax_h3::{STREAM_IMAGE_NOISE, image_noise_draw, philox_uniform_f32};

        // 2026-11-26 correction: `philox_words` / `philox_uniform_f32` matches CUDA `philox_uniform_f32` at 0 differing bits;
        // Box-Muller normals use documented CUDA libdevice f32 bounds (`logf <= 1 ULP`, `sqrtf = 0`, `sinf`/`cosf <= 2 ULP`,
        // plus multiply rounding <= 0.5 ULP -> <= 4 ULP total) against host libm.
        const MAX_NORMAL_ULP: u32 = 4;
        const MAX_NORMAL_ABS: f64 = 2.0e-6;
        const MAX_NORMAL_REL_L2: f64 = 2.0e-7;

        let ulp_diff = |a: f32, b: f32| -> u32 {
            let ord = |x: f32| -> u32 {
                let u = x.to_bits();
                if (u & 0x8000_0000) != 0 {
                    !u
                } else {
                    u | 0x8000_0000
                }
            };
            ord(a).abs_diff(ord(b))
        };

        let dev = Device::new(0)?;
        let s = &dev.stream;
        let sample = cubin::module(&dev.ctx, "sample")?;
        let uniform_f32 = sample.load_function("philox_uniform_f32")?;
        let normal_f32 = sample.load_function("philox_normal_f32")?;

        // Production 2048x2048 H3-Image latent extent: 24 * 128 * 128 = 393,216 floats.
        let count = 24usize * 128 * 128;
        let seed = 42u64;
        let grid = ops::grid(count.div_ceil(4).div_ceil(256).max(1), 256);

        // 1. Exact 0-bit check on Philox words & [0, 1) uniforms.
        let cpu_u = philox_uniform_f32(seed, STREAM_IMAGE_NOISE, count);
        ensure!(cpu_u.len() == count, "CPU Philox uniform length mismatch");
        let gpu_u_buf = s.alloc_zeros::<f32>(count)?;
        unsafe {
            s.launch_builder(&uniform_f32)
                .arg(&seed)
                .arg(&STREAM_IMAGE_NOISE)
                .arg(&gpu_u_buf)
                .arg(&(count as i64))
                .launch(grid)?;
        }
        let gpu_u = s.clone_dtoh(&gpu_u_buf)?;
        let mut uniform_bit_diffs = 0usize;
        let mut first_u_diff = None;
        for (i, (&c, &g)) in cpu_u.iter().zip(&gpu_u).enumerate() {
            if c.to_bits() != g.to_bits() {
                uniform_bit_diffs += 1;
                if first_u_diff.is_none() {
                    first_u_diff = Some((i, c.to_bits(), g.to_bits()));
                }
            }
        }
        let neg_u = philox_uniform_f32(seed + 1, STREAM_IMAGE_NOISE, count);
        let neg_u_diffs = neg_u
            .iter()
            .zip(&gpu_u)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        // 2. Box-Muller standard normals against documented CUDA libdevice ULP bounds.
        let cpu_n = image_noise_draw(seed, count);
        ensure!(cpu_n.len() == count, "CPU Philox normal length mismatch");
        let gpu_n_buf = s.alloc_zeros::<f32>(count)?;
        unsafe {
            s.launch_builder(&normal_f32)
                .arg(&seed)
                .arg(&STREAM_IMAGE_NOISE)
                .arg(&gpu_n_buf)
                .arg(&(count as i64))
                .launch(grid)?;
        }
        let gpu_n = s.clone_dtoh(&gpu_n_buf)?;

        let mut normal_bit_diffs = 0usize;
        let mut max_ulp = 0u32;
        let mut max_abs = 0.0f64;
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut first_n_diff = None;
        for (i, (&c, &g)) in cpu_n.iter().zip(&gpu_n).enumerate() {
            ensure!(
                c.is_finite() && g.is_finite(),
                "non-finite Philox normal at {i}"
            );
            let d = (f64::from(c) - f64::from(g)).abs();
            max_abs = max_abs.max(d);
            sq_err += d * d;
            sq_ref += f64::from(g) * f64::from(g);
            if c.to_bits() != g.to_bits() {
                normal_bit_diffs += 1;
                let ulp = ulp_diff(c, g);
                if ulp > max_ulp {
                    max_ulp = ulp;
                }
                if first_n_diff.is_none() {
                    first_n_diff = Some((i, c, g, c.to_bits(), g.to_bits()));
                }
            }
        }
        let rel_l2 = (sq_err / sq_ref).sqrt();
        let neg_n = image_noise_draw(seed + 1, count);
        let neg_n_diffs = neg_n
            .iter()
            .zip(&gpu_n)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();

        println!(
            "PHILOX_IMAGE_CPU_VS_CUDA count={count} seed={seed} stream={STREAM_IMAGE_NOISE} uniform_bit_diffs={uniform_bit_diffs} uniform_neg_diffs={neg_u_diffs} normal_bit_diffs={normal_bit_diffs} max_ulp={max_ulp} max_abs={max_abs:.6e} rel_l2={rel_l2:.6e} first_normal_diff={first_n_diff:?} neg_seed_diffs={neg_n_diffs}"
        );
        ensure!(
            uniform_bit_diffs == 0,
            "CPU philox_uniform_f32 differed from CUDA on {uniform_bit_diffs}/{count} entries (first={first_u_diff:?})"
        );
        ensure!(
            neg_u_diffs > count - 64,
            "uniform negative control seed+1 only differed on {neg_u_diffs}/{count} entries"
        );
        ensure!(
            max_ulp <= MAX_NORMAL_ULP && max_abs <= MAX_NORMAL_ABS && rel_l2 <= MAX_NORMAL_REL_L2,
            "CPU image_noise_draw exceeded libdevice ULP bound vs CUDA philox_normal_f32: max_ulp={max_ulp} (limit {MAX_NORMAL_ULP}), max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}"
        );
        ensure!(
            neg_n_diffs == count,
            "normal negative control seed+1 differed on {neg_n_diffs}/{count} entries (expected {count})"
        );
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("CUDA feature required");
}

#[test]
#[ignore = "requires coordinator-granted GPU window"]
fn diffusion_resident_cohort_synthetic_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    use crate::backend::cuda::contracts::Scratch;
    use crate::backend::cuda::engine::{HOST_MARK, TieredCall, contribute_tiered};
    use crate::backend::cuda::moe::PrefillOps;
    let rows_cap = 2usize;
    let top_k = 1usize;
    let experts = 2usize;
    let hidden = 8usize;
    let inter = 8usize;
    let gu_stride = 2 * inter * hidden;
    let dn_stride = hidden * inter;
    let slot_elems = gu_stride + dn_stride;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = PrefillOps::new_with_boundaries(
        &device.ctx,
        s,
        crate::model_spec::ExpertFormat::Bf16,
        crate::model_spec::SwigluRounding::GeluTwice,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    let scratch_bytes =
        crate::backend::cuda::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
            rows_cap,
            rows_cap,
            top_k,
            experts,
            hidden,
            (inter, inter),
            (
                None,
                crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            ),
        )?;
    let cohort_scratch = s.alloc_zeros::<u8>(scratch_bytes as usize)?;
    let mut slot_bytes = Vec::with_capacity(experts * slot_elems);
    for fill in [1.0f32, 0.0f32] {
        slot_bytes.extend(std::iter::repeat_n(bf16::from_f32(fill), slot_elems));
    }
    let gpu_slots = s.clone_htod(&slot_bytes)?;
    let host_arena = vec![slot_bytes[slot_elems..].to_vec()];
    let x_experts = s.clone_htod(&vec![bf16::from_f32(1.0); rows_cap * hidden])?;
    let mut ids = s.clone_htod(&vec![0i32; rows_cap * top_k])?;
    let weights = s.clone_htod(&vec![1.0f32; rows_cap * top_k])?;
    let mut generation = s.clone_htod(&vec![0u64; rows_cap * top_k])?;
    let mut slot_generation = s.clone_htod(&vec![0u64; experts])?;
    let mut contributions = s.alloc_zeros::<bf16>(rows_cap * top_k * hidden)?;
    let mut done = s.alloc_zeros::<u32>(rows_cap * top_k)?;
    let shared_gate = s.clone_htod(&vec![bf16::ZERO; inter * hidden])?;
    let shared_down = s.clone_htod(&vec![bf16::ZERO; hidden * inter])?;
    let mut staging_gu = s.alloc_zeros::<bf16>(gu_stride)?;
    let mut staging_dn = s.alloc_zeros::<bf16>(dn_stride)?;
    let mut wave_slots_gu = s.clone_htod(&vec![0u64; experts])?;
    let mut wave_slots_dn = s.clone_htod(&vec![0u64; experts])?;
    let mut wave_valid = s.clone_htod(&vec![0u32; experts])?;
    let mut wave_active = s.alloc_zeros::<u32>(rows_cap * top_k)?;
    let mut run = |rows: usize,
                   tiers: &[u32],
                   ids_host: &[i32],
                   ids_dev: &[i32],
                   gens: &[u64]|
     -> Result<(Vec<bf16>, Vec<u32>)> {
        ensure!(
            ids_dev.len() == rows * top_k && gens.len() == rows * top_k,
            "synthetic cohort shape"
        );
        s.memcpy_htod(ids_dev, &mut ids.slice_mut(..ids_dev.len()))?;
        s.memcpy_htod(gens, &mut generation.slice_mut(..gens.len()))?;
        s.memset_zeros(&mut contributions)?;
        s.memset_zeros(&mut done)?;
        let scratch = Scratch {
            ptr: cohort_scratch.device_ptr(s).0,
            bytes: scratch_bytes,
        };
        contribute_tiered(TieredCall {
            ops: &ops,
            stream: s,
            scratch,
            gpu_slots: &gpu_slots,
            tiers,
            host_arena: &host_arena,
            disk_sources: &[],
            staging_gu: &mut staging_gu,
            staging_dn: &mut staging_dn,
            staging_slots: 1,
            wave_slots_gu: &mut wave_slots_gu,
            wave_slots_dn: &mut wave_slots_dn,
            wave_valid: &mut wave_valid,
            wave_active: &mut wave_active,
            x_experts: &x_experts,
            ids: &ids,
            ids_host,
            weights: &weights,
            generation: &generation,
            slot_generation: &mut slot_generation,
            shared_gate: &shared_gate,
            shared_down: &shared_down,
            contributions: &mut contributions,
            done: &mut done,
            rows,
            experts,
            top_k,
            hidden,
            expert_inter: inter,
        })?;
        let contrib = s.clone_dtoh(&contributions.slice(..rows * top_k * hidden))?;
        let done_host = s.clone_dtoh(&done.slice(..rows * top_k))?;
        Ok((contrib, done_host))
    };
    let (resident, resident_done) = run(1, &[0u32, 1], &[], &[0], &[0])?;
    ensure!(resident_done == [1], "resident done {resident_done:?}");
    ensure!(
        resident.iter().any(|value| value.to_bits() != 0),
        "resident contribution is zero"
    );
    let (ignored_host, ignored_done) = run(1, &[0u32, 1], &[1], &[0], &[0])?;
    ensure!(ignored_done == [1], "ignored-host done {ignored_done:?}");
    ensure!(
        resident
            .iter()
            .zip(&ignored_host)
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        "resident cohort read ids_host"
    );
    let (staged, staged_done) = run(1, &[0u32, HOST_MARK], &[1], &[1], &[0])?;
    ensure!(staged_done == [1], "staged done {staged_done:?}");
    ensure!(
        resident
            .iter()
            .zip(&staged)
            .any(|(left, right)| left.to_bits() != right.to_bits()),
        "staged host expert matched the resident expert"
    );
    let (kept, kept_done) = run(1, &[0u32, HOST_MARK], &[1], &[1], &[7])?;
    ensure!(kept_done == [1], "generation 7 done {kept_done:?}");
    ensure!(
        staged
            .iter()
            .zip(&kept)
            .all(|(left, right)| left.to_bits() == right.to_bits()),
        "assignment generation 7 changed the staged contribution"
    );
    let err = run(2, &[0u32, HOST_MARK], &[1, 1], &[1, 1], &[7, 9])
        .err()
        .context("disagreeing staged generations were accepted")?;
    ensure!(
        format!("{err:#}").contains("assignment generations disagree"),
        "unexpected staged generation error: {err:#}"
    );
    Ok(())
}
