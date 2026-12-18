use super::*;
use crate::backend::cpu::expert_ffn::Contribution;
use crate::backend::cpu::expert_ffn::Fp8Contribution;
use crate::backend::cpu::expert_ffn::Isa;
use crate::backend::cpu::expert_ffn::Scratch;
use crate::backend::cpu::expert_ffn::contribution;
use crate::backend::cpu::expert_ffn::fp8_contribution;
use crate::backend::gpu::engine::moe::tests::graph_state;
use crate::backend::gpu::engine::moe::tests::hybrid_spec;
use crate::backend::gpu::engine::moe::tests::native_fixture;
use crate::backend::gpu::engine::moe::tests::tier_capacity;
use crate::backend::gpu::engine::moe::tests::tier_fixture;
use crate::backend::gpu::engine::moe::tests::tier_service;
use crate::backend::gpu::ops::moe::reference::MoeFixture;

#[test]
fn prefill_cpu_experts_exchange_physical_words() -> Result<()> {
    let raw = [0xdead, 0x3c00, 0xb800, 0x8000, 0xbeef];
    let mut words = raw.map(bf16::from_bits);
    assert_eq!(trace_hidden_words(&words[1..4], true), [1.0, -0.5, -0.0]);
    let mut trace = Trace::default();
    record_wave_hidden_trace(
        &mut trace,
        &[(0, 1, 0, true, "cpu".to_owned())],
        (0, 0, false),
        3,
        true,
        Some(&words[1..4]),
        &words[1..4],
    )?;
    assert_eq!(trace.values("cpu.ffn")?, [1.0, -0.5, -0.0]);
    assert_eq!(trace.values("cpu.layer.0")?, [1.0, -0.5, -0.0]);
    Cpu::decode_input(&mut words[1..4], true)?;
    assert_eq!(
        words.map(bf16::to_bits),
        [0xdead, 0x3f80, 0xbf00, 0x8000, 0xbeef]
    );
    assert_eq!(trace_hidden_words(&words[1..4], false), [1.0, -0.5, -0.0]);
    Cpu::encode_output(&mut words[1..4], true)?;
    assert_eq!(words.map(bf16::to_bits), raw);
    let mut native = [bf16::from_f32(65_536.0), bf16::ONE];
    let expected = native.map(bf16::to_bits);
    Cpu::decode_input(&mut native, false)?;
    Cpu::encode_output(&mut native, false)?;
    assert_eq!(native.map(bf16::to_bits), expected);
    for bits in [0x7c00, 0xfc00, 0x7e00] {
        assert!(Cpu::decode_input(&mut [bf16::from_bits(bits)], true).is_err());
    }
    for value in [65_536.0, -65_536.0, f32::INFINITY, f32::NAN] {
        assert!(Cpu::encode_output(&mut [bf16::from_f32(value)], true).is_err());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn prefill_peer_physical_words_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let module = crate::backend::gpu::cubin::module(&device.ctx, "moe_ffn")?;
    let function = module.load_function("moe_convert_peer_words")?;
    let fault =
        crate::backend::gpu::ops::common::fp16_fault(&device.ctx, &module, "MoE peer conversion")?;
    let pattern = [0x3c00, 0xc200, 0x2100, 0x3c01, 0x8000, 0x7bf0, 0x3555, 1];
    let convert = |word, to_half| {
        if to_half {
            half::f16::from_f32(bf16::from_bits(word).to_f32()).to_bits()
        } else {
            bf16::from_f32(half::f16::from_bits(word).to_f32()).to_bits()
        }
    };
    let count = 3 * 257;
    for peer_half in [true, false] {
        let handles = crate::backend::gpu::engine::moe::PeerConvertHandles {
            to_peer: (function.clone(), fault.clone()),
            to_local: (function.clone(), fault.clone()),
            peer_half,
        };
        let mut expected = vec![0x5a5a; count + 16];
        for (i, word) in expected[8..8 + count].iter_mut().enumerate() {
            let half = pattern[(i * 3 + i / 257) % pattern.len()];
            *word = if peer_half {
                convert(half, false)
            } else {
                half
            };
        }
        let data = stream.clone_htod(&expected)?;
        let ptr = data.device_ptr(stream).0 + 16;
        for (to_peer, half) in [(true, peer_half), (false, !peer_half)] {
            let mut skipped = 0;
            for word in &mut expected[8..8 + count] {
                let converted = convert(*word, half);
                skipped += usize::from(converted != *word);
                *word = converted;
            }
            ensure!(
                skipped > count / 2,
                "skipped peer conversion is indistinguishable"
            );
            Decode::convert_peer_words(stream, &handles, ptr, count, to_peer)?;
            ensure!(
                stream.clone_dtoh(&data)? == expected,
                "peer_half={peer_half} to_peer={to_peer} word or guard mismatch"
            );
        }
    }
    if device.info.arch.fp16_stored_half() {
        let handles = crate::backend::gpu::engine::moe::PeerConvertHandles {
            to_peer: (function.clone(), fault.clone()),
            to_local: (function, fault),
            peer_half: true,
        };
        let ok_words = [bf16::from_f32(65280.0).to_bits(); 16];
        let mut ok = stream.clone_htod(&ok_words)?;
        Decode::convert_peer_words(stream, &handles, ok.device_ptr(stream).0, 16, true)?;
        for (label, bad_word) in [
            ("pos_overflow", 0x4780u16),
            ("neg_overflow", 0xc780u16),
            ("nan", 0x7fc0u16),
            ("pos_inf", 0x7f80u16),
        ] {
            let bad = stream.clone_htod(&[bad_word; 16])?;
            let ptr = bad.device_ptr(stream).0;
            for graph in [false, true] {
                let err = if graph {
                    crate::backend::gpu::testing::capture(stream, || {
                        Decode::convert_peer_words(stream, &handles, ptr, 16, true)
                    })?
                    .launch()
                    .expect_err("peer conversion overflow graph escaped")
                } else {
                    Decode::convert_peer_words(stream, &handles, ptr, 16, true)
                        .expect_err("peer conversion overflow escaped")
                };
                ensure!(
                    format!("{err:#}")
                        .contains("MoE peer conversion FP16 output is non-finite or above 65504"),
                    "unexpected peer conversion fault {label} graph={graph}: {err:#}"
                );
                stream.memcpy_htod(&ok_words, &mut ok)?;
                Decode::convert_peer_words(stream, &handles, ok.device_ptr(stream).0, 16, true)?;
                ensure!(
                    stream.clone_dtoh(&ok)? == [half::f16::from_f32(65280.0).to_bits(); 16],
                    "peer conversion recovery word mismatch"
                );
            }
        }
    }
    eprintln!("PREFILL_PEER_WORDS_PASS orientations=2 conversions=4 live_words=771 guards=16");
    Ok(())
}

#[test]
fn multi_wave_span_trace_concatenates_rows_without_duplicates() -> Result<()> {
    let hidden = 4usize;
    let top_k = 2usize;
    let cpu_arithmetic = [false, true, false, true];
    let mut all_trace = Trace::all_layers();
    let all_waves = vec![(0usize, 17usize, 0usize, true, "layer".to_owned())];
    let host_ids: Vec<i32> = (0..17 * top_k).map(|i| (i % 4) as i32).collect();
    let host_weights: Vec<bf16> = (0..17 * top_k)
        .map(|i| bf16::from_f32((i + 1) as f32 * 0.125))
        .collect();
    let ffn_all: Vec<bf16> = (0..17 * hidden)
        .map(|i| bf16::from_f32(100.0 + i as f32))
        .collect();
    let residual_all: Vec<bf16> = (0..17 * hidden)
        .map(|i| bf16::from_f32(200.0 + i as f32))
        .collect();
    for (base, rows) in [(0usize, 16usize), (16usize, 1usize)] {
        let route_prefix = route_trace_prefix(true, "layer", 0, base);
        record_route_trace(
            &mut all_trace,
            &route_prefix,
            (base, rows, top_k),
            (&host_ids, &host_weights, &cpu_arithmetic, &[2]),
        )?;
        assert_eq!(
            all_trace.values(&format!("{route_prefix}.moe.cpu_selected"))?,
            host_ids[base * top_k..(base + rows) * top_k]
                .iter()
                .map(|id| u8::from(*id == 2) as f32)
                .collect::<Vec<_>>()
        );
    }
    record_wave_hidden_trace(
        &mut all_trace,
        &all_waves,
        (0, 0, true),
        hidden,
        false,
        Some(&ffn_all),
        &residual_all,
    )?;
    assert_eq!(all_trace.shape("layer.0.wave.0.moe.ids")?, &[16, top_k]);
    assert_eq!(all_trace.shape("layer.0.wave.16.moe.ids")?, &[1, top_k]);
    assert_eq!(all_trace.shape("layer.0.ffn")?, &[1, 17, hidden]);
    assert_eq!(all_trace.shape("layer.0")?, &[1, 17, hidden]);
    assert_eq!(
        all_trace.values("layer.0.ffn")?,
        ffn_all
            .iter()
            .copied()
            .map(bf16::to_f32)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        all_trace.values("layer.0")?,
        residual_all
            .iter()
            .copied()
            .map(bf16::to_f32)
            .collect::<Vec<_>>()
    );

    let mut tail_trace = Trace::default();
    let tail_waves = vec![(0usize, 32usize, 12usize, true, "prefill.0".to_owned())];
    let tail_ids: Vec<i32> = (0..32 * top_k).map(|i| (i % 4) as i32).collect();
    let tail_weights: Vec<bf16> = (0..32 * top_k)
        .map(|i| bf16::from_f32((i + 1) as f32 * 0.25))
        .collect();
    let ffn_tail: Vec<bf16> = (0..32 * hidden)
        .map(|i| bf16::from_f32(300.0 + i as f32))
        .collect();
    let residual_l0: Vec<bf16> = (0..32 * hidden)
        .map(|i| bf16::from_f32(400.0 + i as f32))
        .collect();
    let residual_l3: Vec<bf16> = (0..32 * hidden)
        .map(|i| bf16::from_f32(500.0 + i as f32))
        .collect();
    record_route_trace(
        &mut tail_trace,
        &route_trace_prefix(false, "prefill.0", 0, 12),
        (12, 20, top_k),
        (&tail_ids, &tail_weights, &cpu_arithmetic, &[2]),
    )?;
    record_wave_hidden_trace(
        &mut tail_trace,
        &tail_waves,
        (0, 0, false),
        hidden,
        false,
        Some(&ffn_tail),
        &residual_l0,
    )?;
    record_wave_hidden_trace(
        &mut tail_trace,
        &tail_waves,
        (3, 0, false),
        hidden,
        false,
        None,
        &residual_l3,
    )?;
    assert_eq!(tail_trace.shape("prefill.0.moe.ids")?, &[20, top_k]);
    assert_eq!(tail_trace.shape("prefill.0.ffn")?, &[1, 20, hidden]);
    assert_eq!(tail_trace.shape("prefill.0.layer.0")?, &[1, 20, hidden]);
    assert_eq!(tail_trace.shape("prefill.0.layer.3")?, &[1, 20, hidden]);
    assert_eq!(
        tail_trace.values("prefill.0.layer.3")?,
        residual_l3[12 * hidden..32 * hidden]
            .iter()
            .copied()
            .map(bf16::to_f32)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn coalesced_finish_wave_rows_preserves_trace_flint_dense_and_partial_paths() -> Result<()> {
    use crate::experts::catalogue::ExpertLayout;
    use crate::experts::plan::{Capacity, equal_slots};
    use crate::model_spec::ExpertFormat;
    let geometry = ExpertGeometry {
        layers: 4,
        first_layer: 0,
        experts: 80,
        hidden: 256,
        intermediate: 64,
        top_k: 8,
    };
    let layout = ExpertLayout::new(ExpertFormat::Bf16, &geometry)?;
    let full_slots = vec![80; 4];
    let mut capacity = Capacity {
        layout,
        span_rows: 2048,
        wave_rows: 8,
        device_expert_bytes: 80 * 4 * 1024,
        peer_expert_bytes: 0,
        gpu0_layers: 4,
        host_expert_bytes: 0,
        slots_per_layer: full_slots.clone(),
        host_blocks: 0,
        spare_blocks: 0,
        disk_bytes: 0,
        worker_count: 4,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    let routed = 640u32;
    assert_eq!(
        finish_wave_rows(geometry, &capacity, routed, true, false, false),
        640
    );
    assert_eq!(
        finish_wave_rows(geometry, &capacity, routed, true, false, true),
        8
    );
    assert_eq!(
        finish_wave_rows(geometry, &capacity, routed, true, true, false),
        8
    );
    assert_eq!(
        finish_wave_rows(geometry, &capacity, routed, false, false, false),
        8
    );
    capacity.slots_per_layer = equal_slots(319, 4)?;
    assert_eq!(
        finish_wave_rows(geometry, &capacity, routed, true, false, false),
        8
    );
    capacity.slots_per_layer = full_slots;
    capacity.gpu0_layers = 3;
    assert_eq!(
        finish_wave_rows(geometry, &capacity, routed, true, false, false),
        8
    );
    capacity.gpu0_layers = 4;

    let admitted = 2048usize;
    let step = finish_wave_rows(geometry, &capacity, routed, true, false, false);
    let coalesced: Vec<(usize, usize)> = (0..admitted)
        .step_by(step)
        .map(|base| (base, step.min(admitted - base)))
        .collect();
    assert_eq!(
        coalesced,
        vec![(0, 640), (640, 640), (1280, 640), (1920, 128)]
    );
    assert_eq!(coalesced.iter().map(|&(_, r)| r).sum::<usize>(), admitted);
    let partial_step = finish_wave_rows(geometry, &capacity, routed, true, false, true);
    assert_eq!((0..admitted).step_by(partial_step).count(), 256);
    Ok(())
}

fn reserves(geometry: ExpertGeometry) -> Reserves {
    Reserves {
        device_fixed_bytes: 0,
        host_fixed_bytes: 0,
        residual_row_bytes: u64::from(geometry.hidden) * 2,
        normalized_row_bytes: u64::from(geometry.hidden) * 2,
        contribution_row_bytes: u64::from(geometry.top_k) * u64::from(geometry.hidden) * 2,
        done_row_bytes: u64::from(geometry.top_k) * 4,
        route_row_bytes: u64::from(geometry.top_k) * 10,
        prefill_staging_slots: 2,
        disk_ring_slots: 2,
    }
}

#[test]
#[ignore = "requires CUDA, FF_MODEL and FF_MINICPM_REFERENCE_DIR"]
fn published_expert_contributions_match_across_tiers_gpu() -> Result<()> {
    use crate::backend::cpu::expert_ffn::Job;
    use crate::backend::gpu::testing;
    let directory = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("reference directory missing")?,
    );
    let model = crate::model_spec::ModelSpec::read(&directory)?;
    let geometry = ExpertGeometry::from_model(&model)?;
    ensure!(
        model.expert_format == Some(crate::model_spec::ExpertFormat::Bf16)
            && geometry.hidden == 2048
            && geometry.intermediate == 512
            && geometry.experts == 256,
        "published BF16 expert identity geometry required: {geometry:?}"
    );
    let checkpoint = crate::format::checkpoint::MappedCheckpoint::open(&directory)?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(
        &checkpoint.manifest(&model, crate::format::checkpoint::LoadPolicy::TextOnly)?,
        geometry,
        crate::model_spec::ExpertFormat::Bf16,
    )?);
    drop(checkpoint);
    let expert = 160u32;
    let reader = DiskReader::open(&catalogue, &directory, 1)?;
    let slot = reader.read_expert(0, expert, &catalogue, catalogue.slot_bytes())?;
    let native = reader.values(slot)?.values().to_vec();
    let hidden = geometry.hidden as usize;
    let intermediate = geometry.intermediate as usize;
    let cut = usize::try_from(catalogue.layout().down_offset() / 2)?;
    let host = HostBlocks::new(1, native.len())?;
    host.claim(0)?.slice()?.copy_from_slice(&native);
    let weights = [ExpertWeights {
        gate_up: 0..cut,
        gate_up_stride: hidden,
        down: cut..native.len(),
        down_stride: intermediate,
    }];
    let bytes = std::fs::read(fixtures.join("text_32_layer00_moe.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let read = |tensors: &safetensors::SafeTensors<'_>,
                name: &str,
                shape: &[usize]|
     -> Result<Vec<bf16>> {
        let tensor = tensors.tensor(name)?;
        ensure!(
            tensor.dtype() == safetensors::Dtype::BF16 && tensor.shape() == shape,
            "expert identity fixture {name} dtype={:?} shape={:?}",
            tensor.dtype(),
            tensor.shape()
        );
        Ok(tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|value| bf16::from_bits(u16::from_le_bytes(*value)))
            .collect())
    };
    let input = read(&tensors, "layer_00_moe_in_norm", &[32, hidden])?;
    let routing = read(
        &tensors,
        "layer_00_router_topk_weights",
        &[32, geometry.top_k as usize],
    )?;
    let reference_bytes = std::fs::read(fixtures.join("expert-tier-reference.safetensors"))?;
    let reference = safetensors::SafeTensors::deserialize(&reference_bytes)?;
    ensure!(
        read(&reference, "input", &[32, hidden])? == input
            && read(&reference, "routing", &[32, geometry.top_k as usize])? == routing,
        "expert tier reference input differs from T0"
    );
    let reference_bound = |a: &[bf16], b: &[bf16]| -> Result<f32> {
        let (delta, _) = crate::numerics::verify::max_abs_rmse("moe.expert_tier.bound", a, b)?;
        let twice = delta + delta;
        let twice_f = twice as f32;
        let rounded = bf16::from_f32(twice_f);
        Ok(bf16::from_bits(rounded.to_bits() + u16::from(rounded.to_f32() < twice_f)).to_f32())
    };
    let device = Device::new(0)?;
    let stream = &device.stream;
    let count = usize::from(u16::MAX) + 1;
    let domain: Vec<_> = (0..=u16::MAX)
        .map(bf16::from_bits)
        .chain(std::iter::repeat_n(bf16::ONE, count))
        .collect();
    let domain_device = stream.clone_htod(&domain)?;
    let silu_device = stream.alloc_zeros::<bf16>(count)?;
    #[cfg(feature = "cuda")]
    let silu_symbol = crate::backend::gpu::ops::moe::prefill::prefill_silu_symbol(
        &device.info.arch,
        crate::model_spec::ExpertFormat::Bf16,
    );
    #[cfg(not(feature = "cuda"))]
    let silu_symbol = "silu_mul";
    let silu =
        crate::backend::gpu::cubin::module(&device.ctx, "act")?.load_function(silu_symbol)?;
    let domain_ptr = domain_device.device_ptr(stream).0;
    let silu_ptr = silu_device.device_ptr(stream).0;
    let silu_cfg = crate::backend::gpu::ops::common::silu_mul_grid(1, count, domain_ptr, silu_ptr)?;
    // SAFETY: the dense [1, 131072] input and [1, 65536] output cover the BF16 domain.
    unsafe {
        stream
            .launch_builder(&silu)
            .arg(&domain_ptr)
            .arg(&silu_ptr)
            .arg(&1i32)
            .arg(&(count as i32))
            .arg(&0i32)
            .launch(silu_cfg)?;
    }
    let silu_map = stream.clone_dtoh(&silu_device)?;
    let silu_mismatches = silu_map
        .iter()
        .enumerate()
        .filter(|(bits, actual)| {
            let value = bf16::from_bits(*bits as u16).to_f32();
            let silu = value * (1.0 / (1.0 + (-value).exp()));
            value.is_finite()
                && actual.to_bits() != bf16::from_f32(f32::from(bf16::from_f32(silu))).to_bits()
        })
        .count();
    ensure!(
        silu_mismatches == 0,
        "BF16 SiLU CPU/GPU map mismatches={silu_mismatches}"
    );
    println!("PASS expert_tier_silu_map finite_inputs=65280 bit_mismatches=0");
    let mut defects = 0;
    let gate = bf16::from_bits(0x3f49);
    let up = bf16::from_bits(0x3e5f);
    let mut joint = [bf16::ZERO; 16];
    joint[0] = gate;
    joint[8] = up;
    let joint_device = stream.clone_htod(&joint)?;
    let joint_output = stream.alloc_zeros::<bf16>(8)?;
    let joint_ptr = joint_device.device_ptr(stream).0;
    let joint_out_ptr = joint_output.device_ptr(stream).0;
    // SAFETY: the dense [1,16] input and disjoint [1,8] output cover one vector.
    unsafe {
        stream
            .launch_builder(&silu)
            .arg(&joint_ptr)
            .arg(&joint_out_ptr)
            .arg(&1i32)
            .arg(&8i32)
            .arg(&1i32)
            .launch(crate::backend::gpu::ops::common::silu_mul_grid(
                1,
                8,
                joint_ptr,
                joint_out_ptr,
            )?)?;
    }
    let actual = stream.clone_dtoh(&joint_output)?[0];
    let reciprocal =
        bf16::from_f32((gate.to_f32() * (1.0 / (1.0 + (-gate.to_f32()).exp()))) * up.to_f32());
    ensure!(
        reciprocal.to_bits() == 0x3df0,
        "Once control is not discriminating"
    );
    for form in [
        crate::backend::cpu::expert_ffn::Form::Lane8,
        crate::backend::cpu::expert_ffn::Form::Lane16,
    ] {
        let cpu = crate::backend::cpu::expert_ffn::silu_mul(
            gate,
            up,
            crate::model_spec::SwigluRounding::Once,
            0.0,
            form,
        )?;
        let pass = actual.to_bits() == 0x3df1 && cpu.to_bits() == actual.to_bits();
        defects += usize::from(!pass);
        println!(
            "{} expert_tier_once_control form={form:?} gate=3f49 up=3e5f expected=3df1 gpu={:04x} cpu={:04x} reciprocal={:04x}",
            if pass { "PASS" } else { "DEFECT" },
            actual.to_bits(),
            cpu.to_bits(),
            reciprocal.to_bits()
        );
    }
    let native_device = stream.clone_htod(&native)?;
    let gate_up_pointer = native_device.device_ptr(stream).0;
    let down_pointer = gate_up_pointer + (cut * 2) as u64;
    let mut host_gate_up = vec![0u64; geometry.experts as usize];
    let mut host_down = host_gate_up.clone();
    let mut valid = vec![0u32; geometry.experts as usize];
    host_gate_up[expert as usize] = gate_up_pointer;
    host_down[expert as usize] = down_pointer;
    valid[expert as usize] = 1;
    let tables = testing::SlotTable {
        gate_up: stream.clone_htod(&host_gate_up)?,
        down: stream.clone_htod(&host_down)?,
        valid: stream.clone_htod(&valid)?,
        generation: stream.clone_htod(&valid.iter().copied().map(u64::from).collect::<Vec<_>>())?,
    };
    for (rounding, routed_weight) in [
        (
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        ),
        (
            crate::model_spec::SwigluRounding::Once,
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        ),
    ] {
        println!("expert_tier_boundaries rounding={rounding:?} routed_weight={routed_weight:?}");
        let pool = ExpertPool::new_with_boundaries(
            2,
            Shape::new(hidden, intermediate)?,
            32,
            32,
            None,
            crate::backend::cpu::expert_ffn::ExpertBoundaries {
                swiglu_rounding: rounding,
                swiglu_limit: 0.0,
                routed_weight,
            },
            crate::experts::plan::ParticipantTable::uniform(32, 32, 2)?,
        )?;
        let mut disk = DiskExperts::new_with_swiglu_rounding(
            catalogue.clone(),
            &directory,
            1,
            32,
            rounding,
            routed_weight,
            0.0,
        )?;
        let mut ops = PrefillOps::new_with_boundaries(
            &device.ctx,
            stream,
            crate::model_spec::ExpertFormat::Bf16,
            rounding,
            routed_weight,
        )?;
        for (rows, weighted) in [
            (1usize, false),
            (32, false),
            (32, true),
            (LANE16_ROWS as usize, true),
            (LANE16_ROWS as usize + 1, true),
        ] {
            let x = &input[..rows * hidden];
            let routing: Vec<_> = (0..rows)
                .map(|row| {
                    if weighted {
                        routing[row * geometry.top_k as usize]
                    } else {
                        bf16::ONE
                    }
                })
                .collect();
            ensure!(
                routing
                    .iter()
                    .all(|value| value.is_finite() && *value > bf16::ZERO)
                    && (!weighted || routing.iter().all(|value| *value != bf16::ONE)),
                "expert identity routing weights invalid"
            );
            let assignments: Vec<_> = routing
                .iter()
                .enumerate()
                .map(|(row, &weight)| Assignment {
                    row: row as u32,
                    choice: row as u32,
                    expert: 0,
                    weight: weight.to_f32(),
                })
                .collect();
            let routes: Vec<_> = assignments
                .iter()
                .map(|item| crate::experts::runtime::Route {
                    row: item.row,
                    choice: item.choice,
                    expert,
                    weight: item.weight,
                })
                .collect();
            let x_device = stream.clone_htod(x)?;
            let ids = stream.clone_htod(&vec![expert as i32; rows])?;
            let routing_device = stream.clone_htod(&routing)?;
            let active = stream.clone_htod(&vec![1u32; rows])?;
            let generation = stream.clone_htod(&vec![1u64; rows])?;
            let layout = crate::backend::gpu::ops::moe::prefill::prefill_layout_mixed(
                rows,
                rows,
                1,
                geometry.experts as usize,
                hidden,
                (intermediate, intermediate),
                (None, routed_weight),
            )?;
            let scratch = stream.alloc_zeros::<u8>(usize::try_from(
                crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                    rows,
                    rows,
                    1,
                    geometry.experts as usize,
                    hidden,
                    (intermediate, intermediate),
                    (None, routed_weight),
                )?,
            )?)?;
            let boundary = rows == LANE16_ROWS as usize || rows == LANE16_ROWS as usize + 1;
            let mut arithmetic = vec![true; geometry.experts as usize];
            if boundary {
                let mut counts = vec![0; geometry.experts as usize];
                counts[expert as usize] = rows as u32;
                arithmetic_mask(&counts, &mut arithmetic)?;
                ensure!(
                    arithmetic[expert as usize] == (rows <= LANE16_ROWS as usize),
                    "expert arithmetic boundary rows={rows}"
                );
            }
            let inspect_stages =
                !weighted && !boundary && rounding == crate::model_spec::SwigluRounding::Twice;
            ops.gate_up_snapshot = inspect_stages
                .then(|| stream.alloc_zeros::<u8>(rows * intermediate * 4))
                .transpose()?;
            let run_gpu = |tables: &testing::SlotTable,
                           host_gate_up: &[u64],
                           host_down: &[u64]|
             -> Result<Vec<bf16>> {
                let contributions = stream.alloc_zeros::<bf16>(rows * hidden)?;
                let done = stream.alloc_zeros::<u32>(rows)?;
                {
                    let _range = crate::backend::gpu::profile::Range::new(
                        cfg!(feature = "cuda"),
                        c"expert_tier_grouped",
                    );
                    ops.prefill_contribute(
                        stream,
                        MoePrefillContribute {
                            mask_from_slots: false,
                            expert_inter: geometry.intermediate,
                            cpu_arithmetic: &arithmetic,
                            fp8_slot: None,
                            wave: None,
                            wait_copy: None,
                            reader_event: None,
                            x: crate::backend::gpu::engine::models::qwen::matrix(
                                &x_device, stream, 0, rows, hidden,
                            )?,
                            ids: testing::dense(&ids, stream, rows as u32, 1)?,
                            weights: testing::dense(&routing_device, stream, rows as u32, 1)?,
                            active: testing::dense(&active, stream, rows as u32, 1)?,
                            assignment_gen: Some(testing::dense(
                                &generation,
                                stream,
                                rows as u32,
                                1,
                            )?),
                            slots_gate_up: testing::view(
                                &tables.gate_up,
                                stream,
                                [geometry.experts],
                                [1],
                            )?,
                            slots_down: testing::view(
                                &tables.down,
                                stream,
                                [geometry.experts],
                                [1],
                            )?,
                            slot_valid: testing::view(
                                &tables.valid,
                                stream,
                                [geometry.experts],
                                [1],
                            )?,
                            slot_generation: testing::view(
                                &tables.generation,
                                stream,
                                [geometry.experts],
                                [1],
                            )?,
                            slots_gate_up_host: host_gate_up,
                            slots_down_host: host_down,
                            shared_gate: crate::backend::gpu::engine::models::qwen::matrix(
                                &native_device,
                                stream,
                                0,
                                intermediate,
                                hidden,
                            )?,
                            shared_up: crate::backend::gpu::engine::models::qwen::matrix(
                                &native_device,
                                stream,
                                intermediate * hidden,
                                intermediate,
                                hidden,
                            )?,
                            shared_down: crate::backend::gpu::engine::models::qwen::matrix(
                                &native_device,
                                stream,
                                cut,
                                hidden,
                                intermediate,
                            )?,
                            shared_expert_gate: Some(testing::view(
                                &x_device,
                                stream,
                                [geometry.hidden],
                                [1],
                            )?),
                            contributions: testing::view(
                                &contributions,
                                stream,
                                [rows as u32, 1, geometry.hidden],
                                [geometry.hidden as u64, geometry.hidden as u64, 1],
                            )?,
                            done: testing::mut_view(&done, stream, [rows as u32, 1], [1, 1])?,
                        },
                        &crate::backend::gpu::engine::models::qwen::scratch(&scratch, stream),
                    )?;
                    stream.synchronize()?;
                }
                ensure!(
                    stream.clone_dtoh(&done)?.iter().all(|&value| value == 1),
                    "grouped expert did not complete every assignment"
                );
                let output = stream.clone_dtoh(&contributions)?;
                Ok(output)
            };
            let gpu = run_gpu(&tables, &host_gate_up, &host_down)?;
            let mut cpu = vec![bf16::ZERO; rows * hidden];
            let pending = pool.submit(Job {
                form: crate::backend::cpu::expert_ffn::Form::Lane16,
                arena: host.clone(),
                hidden: x,
                rows,
                experts: &weights,
                assignments: &assignments,
                out: &mut cpu,
            })?;
            pool.finish(pending)?;
            let mut from_disk = vec![bf16::ZERO; rows * hidden];
            disk.start(crate::experts::disk::Job {
                layer: 0,
                hidden: x,
                rows,
                routes: &routes,
                form: crate::backend::cpu::expert_ffn::Form::Lane16,
            })?;
            disk.finish(&mut from_disk)?;
            if boundary || rounding == crate::model_spec::SwigluRounding::Once {
                let staged = stream.clone_htod(&native)?;
                let mut staged_gate_up = host_gate_up.clone();
                let mut staged_down = host_down.clone();
                staged_gate_up[expert as usize] = staged.device_ptr(stream).0;
                staged_down[expert as usize] = staged.device_ptr(stream).0 + (cut * 2) as u64;
                let staged_tables = testing::SlotTable {
                    gate_up: stream.clone_htod(&staged_gate_up)?,
                    down: stream.clone_htod(&staged_down)?,
                    valid: stream.clone_htod(&valid)?,
                    generation: stream
                        .clone_htod(&valid.iter().copied().map(u64::from).collect::<Vec<_>>())?,
                };
                let streamed = run_gpu(&staged_tables, &staged_gate_up, &staged_down)?;
                let mut comparisons = vec![
                    ("gpu_resident_streamed", &gpu, &streamed),
                    ("cpu_pool_disk", &cpu, &from_disk),
                ];
                if arithmetic[expert as usize] {
                    comparisons
                        .extend([("gpu_cpu_pool", &gpu, &cpu), ("gpu_disk", &gpu, &from_disk)]);
                }
                for (name, a, b) in comparisons {
                    ensure!(
                        a.iter().chain(b).all(|value| value.is_finite()),
                        "nonfinite expert boundary contribution {name}"
                    );
                    let mismatches = a
                        .iter()
                        .zip(b)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(mismatches != 0);
                    println!(
                        "{} expert_arithmetic_boundary rows={rows} lane16={} rounding={rounding:?} routed_weight={routed_weight:?} comparison={name} weighted={weighted} bit_mismatches={mismatches} cpu_reference_only={}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" },
                        arithmetic[expert as usize],
                        !arithmetic[expert as usize]
                    );
                }
                continue;
            }
            if inspect_stages {
                let gate_up = stream.clone_dtoh(
                    ops.gate_up_snapshot
                        .as_ref()
                        .context("missing gate/up snapshot")?,
                )?;
                let packed = stream.clone_dtoh(&scratch)?;
                let mut cpu_stages: [Vec<bf16>; 4] = std::array::from_fn(|_| Vec::new());
                let mut gpu_stages: [Vec<bf16>; 4] = std::array::from_fn(|_| Vec::new());
                let shape = Shape::new(hidden, intermediate)?;
                let mut cpu_scratch = Scratch::new(&shape);
                let mut cpu_row = vec![bf16::ZERO; hidden];
                let mut seen = vec![false; rows];
                let gpu_values = |bytes: &[u8], offset: u64, count: usize| -> Result<Vec<bf16>> {
                    let offset = usize::try_from(offset)?;
                    Ok(bytes
                        .get(offset..offset + count * 2)
                        .context("expert GPU stage exceeds captured extent")?
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|value| bf16::from_bits(u16::from_le_bytes(*value)))
                        .collect())
                };
                for row in 0..rows {
                    contribution(
                        Isa::detect(),
                        Contribution {
                            form: crate::backend::cpu::expert_ffn::Form::Lane16,
                            shape: &shape,
                            arena: &native,
                            weights: &weights[0],
                            hidden: &x[row * hidden..(row + 1) * hidden],
                            routing: 1.0,

                            rounding: crate::model_spec::SwigluRounding::Twice,
                            limit: 0.0,
                            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                        },
                        &mut cpu_row,
                        &mut cpu_scratch,
                    )?;
                    let pool_mismatches = cpu_row
                        .iter()
                        .zip(&cpu[row * hidden..(row + 1) * hidden])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(pool_mismatches != 0);
                    println!(
                        "expert_tier_cpu_stage_binding rows={rows} row={row} pool_bit_mismatches={pool_mismatches}"
                    );
                    for (target, values) in cpu_stages.iter_mut().zip(cpu_scratch.stages()) {
                        target.extend_from_slice(values);
                    }
                    let position_at = usize::try_from(layout.pos_of)? + row * 4;
                    let position = usize::try_from(u32::from_le_bytes(
                        packed
                            .get(position_at..position_at + 4)
                            .context("expert position exceeds scratch")?
                            .try_into()?,
                    ))?;
                    ensure!(
                        position < rows && !seen[position],
                        "expert row permutation invalid: row={row} position={position}"
                    );
                    seen[position] = true;
                    for (target, (source, offset, width)) in gpu_stages.iter_mut().zip([
                        (
                            &gate_up,
                            (position * 2 * intermediate * 2) as u64,
                            intermediate,
                        ),
                        (
                            &gate_up,
                            ((position * 2 + 1) * intermediate * 2) as u64,
                            intermediate,
                        ),
                        (
                            &packed,
                            layout.act + (position * intermediate * 2) as u64,
                            intermediate,
                        ),
                        (
                            &packed,
                            layout.y_perm + (position * hidden * 2) as u64,
                            hidden,
                        ),
                    ]) {
                        target.extend(gpu_values(source, offset, width)?);
                    }
                }
                for (stage, (name, width)) in [
                    ("gate", intermediate),
                    ("up", intermediate),
                    ("activated", intermediate),
                    ("down", hidden),
                ]
                .into_iter()
                .enumerate()
                {
                    let batch = read(&reference, &format!("batch{rows}_{name}"), &[rows, width])?;
                    let per_row = read(&reference, &format!("perrow32_{name}"), &[32, width])?;
                    let fp64 = read(&reference, &format!("fp64_{name}"), &[32, width])?;
                    let bound = reference_bound(&batch, &per_row[..rows * width])?;
                    let sources = [
                        ("gpu_grouped", gpu_stages[stage].as_slice()),
                        ("cpu", cpu_stages[stage].as_slice()),
                        ("official_batch", batch.as_slice()),
                        ("official_perrow", &per_row[..rows * width]),
                        ("fp64", &fp64[..rows * width]),
                    ];
                    for a in 0..sources.len() {
                        for b in a + 1..sources.len() {
                            let (left, right) = (sources[a], sources[b]);
                            let cell =
                                format!("moe.expert_tier.stage.{name}.{}.{}", left.0, right.0);
                            let mismatches =
                                crate::numerics::verify::bit_mismatches(&cell, left.1, right.1)?;
                            let (maximum, _) =
                                crate::numerics::verify::max_abs_rmse(&cell, left.1, right.1)?;
                            let first = left
                                .1
                                .iter()
                                .zip(right.1)
                                .enumerate()
                                .find(|(_, (a, b))| a.to_bits() != b.to_bits())
                                .map(|(index, (a, b))| {
                                    (index, a.to_bits(), b.to_bits(), a.to_f32(), b.to_f32())
                                });
                            println!(
                                "expert_tier_stage rows={rows} stage={name} left={} right={} stored=[{rows},{width}] bit_mismatches={mismatches} max_abs={maximum} first={first:?}",
                                left.0, right.0
                            );
                            if a < 2 && (b == 2 || b == 3) {
                                let pass = maximum <= f64::from(bound)
                                    && (bound != 0.0 || mismatches == 0);
                                defects += usize::from(!pass);
                                println!(
                                    "{} expert_tier_stage_reference rows={rows} stage={name} tier={} reference={} max_abs={maximum} bound={bound} bit_mismatches={mismatches}",
                                    if pass { "PASS" } else { "DEFECT" },
                                    left.0,
                                    right.0
                                );
                            }
                        }
                    }
                }
            }
            let weighted_reference = |name: &str, shape: &[usize]| -> Result<Vec<bf16>> {
                Ok(read(&reference, name, shape)?[..rows * hidden]
                    .iter()
                    .enumerate()
                    .map(|(index, value)| {
                        bf16::from_f32(value.to_f32() * routing[index / hidden].to_f32())
                    })
                    .collect())
            };
            let batch = weighted_reference(&format!("batch{rows}_down"), &[rows, hidden])?;
            let per_row = weighted_reference("perrow32_down", &[32, hidden])?;
            let bound = reference_bound(&batch, &per_row)?;
            for (tier, actual) in [("gpu", &gpu), ("cpu", &cpu), ("disk", &from_disk)] {
                for (name, expected) in [("batch", &batch), ("per_row", &per_row)] {
                    let cell = format!("moe.expert_tier.weighted.{tier}.{name}");
                    let mismatches =
                        crate::numerics::verify::bit_mismatches(&cell, actual, expected)?;
                    let (maximum, _) =
                        crate::numerics::verify::max_abs_rmse(&cell, actual, expected)?;
                    let pass = maximum <= f64::from(bound) && (bound != 0.0 || mismatches == 0);
                    defects += usize::from(!pass);
                    println!(
                        "{} expert_tier_weighted_reference rows={rows} weighted={weighted} tier={tier} reference={name} max_abs={maximum} bound={bound} bit_mismatches={mismatches}",
                        if pass { "PASS" } else { "DEFECT" }
                    );
                }
            }
            for (name, a, b) in [
                ("gpu_vs_cpu_pool", &gpu, &cpu),
                ("gpu_vs_disk", &gpu, &from_disk),
                ("cpu_pool_vs_disk", &cpu, &from_disk),
            ] {
                let cell = format!("moe.expert_tier.identity.{name}");
                let mismatches = crate::numerics::verify::bit_mismatches(&cell, a, b)?;
                let (maximum, _) = crate::numerics::verify::max_abs_rmse(&cell, a, b)?;
                let first = a
                    .iter()
                    .zip(b)
                    .enumerate()
                    .find(|(_, (a, b))| a.to_bits() != b.to_bits())
                    .map(|(index, (a, b))| {
                        (index, a.to_bits(), b.to_bits(), a.to_f32(), b.to_f32())
                    });
                println!(
                    "{} expert_tier_identity layer=0 expert={expert} rows={rows} weighted={weighted} comparison={name} stored=[rows,2048] bit_mismatches={mismatches} max_abs={maximum} first={first:?} cpu_isa={}",
                    if mismatches == 0 { "PASS" } else { "DEFECT" },
                    pool.isa().name()
                );
                defects += usize::from(mismatches != 0);
            }
        }
    }
    ensure!(
        defects == 0,
        "expert tier contribution identity DEFECT cells={defects}"
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
fn resident_graph_waits_for_prefill_refill_gpu() -> Result<()> {
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("graph refill runtime missing")?,
    );
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let mut capacity = capacity(
        geometry,
        8,
        false,
        2,
        true,
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    capacity.slots_per_layer.fill(geometry.experts);
    capacity.spare_blocks = 0;
    capacity.host_expert_bytes = u64::from(capacity.host_blocks) * capacity.slot_bytes();
    capacity.disk_bytes = 0;
    capacity.device_expert_bytes = capacity.slot_bytes()
        * (u64::from(geometry.layers) * u64::from(geometry.experts)
            + u64::from(capacity.prefill_staging_slots));
    let initial = vec![(0..geometry.experts).rev().collect::<Vec<_>>(); geometry.layers as usize];
    let mut fixture = tier_fixture(3, 8);
    fixture.router_w.fill(bf16::ZERO);
    let load = |arm| {
        Engine::load_moe_placed(
            &fixture,
            &runtime.join(format!("resident-refill-{arm}")),
            &capacity,
            &initial,
            crate::experts::plan::Admission {
                budget_bytes_per_token: u64::from(capacity.spare_blocks) * capacity.slot_bytes(),
            },
            2,
            8,
        )
    };
    let mut reference = load(0)?;
    let mut candidate = load(1)?;
    for engine in [&mut reference, &mut candidate] {
        engine.closure.freeze_fixed()?;
        engine.declare_graphs()?;
        engine.capture()?;
        engine.closure.expect_captures(1)?;
        engine.closure.ready(Instant::now())?;
        engine.reset()?;
    }
    reference.prefill(&[1, 2, 3, 4, 5], None)?;
    candidate
        .moe_slots
        .as_mut()
        .context("graph refill slots missing")?
        .delay_request = true;
    candidate.prefill(&[1, 2, 3, 4, 5], None)?;
    let slots = candidate
        .moe_slots
        .as_ref()
        .context("graph refill slots missing")?;
    ensure!(
        slots.all_resident() && !slots.moves.is_empty(),
        "refill control issued no resident copies"
    );
    candidate.set_token(7)?;
    candidate.decode(true, None)?;
    reference.set_token(7)?;
    reference.decode(false, None)?;
    let a = reference.decode_logits()?;
    let b = candidate.decode_logits()?;
    ensure!(
        a.iter().chain(&b).all(|value| value.is_finite()),
        "graph refill nonfinite logits"
    );
    let logits = a
        .iter()
        .zip(&b)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let a = graph_state(&reference)?;
    let b = graph_state(&candidate)?;
    let state = a.iter().zip(&b).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len());
    println!(
        "{} resident_prefill_graph_refill logits_bit_mismatches={logits} state_bit_mismatches={state} delayed_upload=true",
        if logits == 0 && state == 0 {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    ensure!(
        logits == 0 && state == 0,
        "resident prefill graph refill DEFECT"
    );
    Ok(())
}

#[test]
fn borrowed_span_views_preserve_global_choice_and_tail_offsets() -> Result<()> {
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?
    .slot_bytes();
    let service = ServiceTable::new(
        "fixture",
        [(1u32, 1u32), (1, 2), (64, 1), (64, 2)]
            .into_iter()
            .map(|(rows, experts)| crate::experts::plan::ServiceCell {
                workers: 2,
                rows,
                experts,
                seconds: f64::from(rows * experts) * 0.00002,
            })
            .collect(),
    )?;
    assert_eq!(
        cpu_bound(geometry, slot_bytes, 263, &service, 1_000_000_000.0)?,
        (32, 32, 2, 2)
    );
    assert_eq!(
        cpu_bound(geometry, slot_bytes, 263, &service, 1_000_000_000_000.0)?,
        (1, 1, 0, 0)
    );
    assert_eq!(
        cpu_bound(geometry, slot_bytes, 263, &service, 1_000_000.0)?,
        (256, 256, 16, 64)
    );
    let mut counts = vec![0; geometry.experts as usize];
    counts[..5].copy_from_slice(&[0, 1, 15, 16, 17]);
    for measured in [15, 16, 64] {
        let copy_seconds = (f64::from(measured) + 0.5) * 0.00002;
        let h2d = slot_bytes as f64 / copy_seconds;
        let cpu = cpu_bound(geometry, slot_bytes, 263, &service, h2d)?;
        assert_eq!(cpu.3, measured);
        assert_eq!(cpu.2, measured.min(LANE16_ROWS));
        let mut mask = vec![false; geometry.experts as usize];
        arithmetic_mask(&counts, &mut mask)?;
        assert_eq!(&mask[..5], &[true, true, true, true, false]);
        let mut plan = SpanPlan::new(&geometry, slot_bytes, 1, 2)?;
        plan.update(
            &counts,
            &vec![false; geometry.experts as usize],
            263,
            4,
            &SpanRates {
                service: &service,
                h2d_bytes_per_second: h2d,
                cpu_row_limit: cpu.2,
            },
        )?;
        assert!(
            plan.cpu()
                .iter()
                .all(|&expert| counts[expert as usize] <= cpu.2)
        );
        assert!(plan.staged().contains(&4));
        assert!(!plan.cpu().contains(&4));
        println!(
            "PASS deterministic_arithmetic_cpu measured={measured} effective={} boundary={LANE16_ROWS} counts=0,1,15,16,17",
            cpu.2
        );
    }
    for span_rows in [8, 17, 37, 263] {
        let layout = ExpertSpanLayout::new(&reserves(geometry), geometry, slot_bytes, span_rows)?;
        layout.validate_wave(4, 8)?;
        assert!(layout.validate_wave(4, 3).is_err());
        if span_rows >= 17 {
            assert!(layout.validate_wave(12, 8).is_err());
        }
        let span = Span {
            base: 0x1000,
            layout,
            geometry,
            positions: vec![7],
        };
        for base in (0..span_rows).step_by(4) {
            let rows = 4.min(span_rows - base);
            let x = span.hidden(&span.layout.normalized, base, rows)?;
            let ids = span.choices::<i32>(&span.layout.ids, base, rows)?;
            let weights = span.choices::<bf16>(&span.layout.weights, base, rows)?;
            let contributions = span.contributions(base, rows)?;
            assert_eq!(
                x.ptr,
                span.base + span.layout.normalized.start as u64 + u64::from(base) * 256
            );
            assert_eq!(
                ids.ptr,
                span.base + span.layout.ids.start as u64 + u64::from(base) * 16
            );
            assert_eq!(
                weights.ptr,
                span.base + span.layout.weights.start as u64 + u64::from(base) * 8
            );
            assert_eq!(
                contributions.ptr,
                span.base + span.layout.contributions.start as u64 + u64::from(base) * 1024
            );
            assert_eq!(contributions.shape, [rows, 4, 128]);
        }
        let tail = span.hidden(&span.layout.normalized, 0, 3)?;
        assert_eq!(tail.ptr, span.base + span.layout.normalized.start as u64);
        assert!(span.contributions(span_rows - 1, 2).is_err());
        assert!(span.choices::<bf16>(&span.layout.weights, 1, 1).is_err());
    }
    for pinned in [false, true] {
        for engines in [1, 2] {
            let capacity = capacity(
                geometry,
                17,
                pinned,
                engines,
                true,
                crate::model_spec::ExpertFormat::Bf16,
            )?;
            assert_eq!(capacity.host_blocks, 25);
            assert_eq!(capacity.spare_blocks, 2);
            assert_eq!(capacity.host_expert_bytes, 27 * slot_bytes);
            assert_eq!(capacity.disk_bytes, 0);
            assert_eq!(capacity.disk_workers, 0);
            assert_eq!(capacity.pinned, pinned);
        }
    }
    let capacity = capacity(
        geometry,
        17,
        false,
        2,
        false,
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    assert_eq!(
        reference_cohorts(&[0, 3, 4, 5], 0, &capacity)?,
        (vec![4, 5], vec![vec![0, 3]])
    );
    assert_eq!(
        reference_cohorts(&[0, 3, 4, 5], 1, &capacity)?,
        (vec![3, 4, 5], vec![vec![0]])
    );
    assert_eq!(
        reference_cohorts(&[0, 3, 4, 5].repeat(3), 1, &capacity)?,
        (vec![], vec![vec![0], vec![3, 4], vec![5]])
    );
    println!(
        "PASS prefill_span_cpu_views spans=8,17,37,263 global_choice_offsets=true borrowed_tail_prefix=true wave_workspace_bound=true derived_host_surplus_blocks=1 GPU_executed=false"
    );
    Ok(())
}

fn inputs(variant: u32, rows: usize, physical_half: bool) -> MoeFixture {
    let mut fixture = tier_fixture(variant, 8);
    if variant == 11 && !physical_half {
        // Lane16: (2^24 + a) - 2^24 = 0; Lane8: (2^24 - 2^24) + a = a.
        for row in fixture.x.as_chunks_mut::<128>().0 {
            row[16] = bf16::from_f32(16_777_216.0);
            row[32] = bf16::ONE;
            row[48] = bf16::from_f32(16_777_216.0);
        }
        fixture.gate_up.fill(bf16::ZERO);
        for expert in 0..16 {
            for j in 0..64 {
                let gate = &mut fixture.gate_up[(expert * 128 + j) * 128..][..128];
                gate[16] = bf16::ONE;
                gate[32] = bf16::from_f32((1 + (j + expert) % 7) as f32 / 8.0);
                gate[48] = bf16::from_f32(-1.0);
                fixture.gate_up[(expert * 128 + 64 + j) * 128 + 32] = bf16::ONE;
            }
        }
    }
    let source = fixture.x.clone();
    let pattern = (0..rows).map(|row| {
        if row + 7 < rows {
            0
        } else if row + 3 < rows {
            1
        } else if row + 1 < rows {
            2
        } else {
            3
        }
    });
    fixture.x = pattern
        .flat_map(|row| source[row * 128..(row + 1) * 128].iter().copied())
        .collect();
    fixture.dims.rows = rows;
    fixture
}

fn capacity(
    geometry: ExpertGeometry,
    rows: u32,
    pinned: bool,
    engines: u32,
    host_complete: bool,
    format: crate::model_spec::ExpertFormat,
) -> Result<Capacity> {
    let mut capacity = tier_capacity(geometry, pinned, format)?;
    capacity.span_rows = rows;
    capacity.wave_rows = 4;
    capacity.prefill_staging_slots = 2;
    if rows > 37 && format == crate::model_spec::ExpertFormat::Bf16 {
        capacity.slots_per_layer = vec![8, 8];
        capacity.device_expert_bytes = 16 * capacity.slot_bytes();
        capacity.disk_bytes = 8 * capacity.slot_bytes();
    } else if rows > 37 {
        let borrowed = crate::experts::plan::span_borrow_slots(
            &reserves(geometry),
            capacity.slot_bytes(),
            rows,
            rows,
        )?;
        let per_layer = (borrowed + geometry.layers)
            .div_ceil(geometry.layers)
            .max(8);
        ensure!(
            per_layer <= geometry.experts,
            "prefill fixture exceeds expert count"
        );
        capacity.slots_per_layer = vec![per_layer; geometry.layers as usize];
        capacity.device_expert_bytes = u64::from(capacity.slots_total()) * capacity.slot_bytes();
        capacity.disk_bytes = u64::from(
            geometry.layers * geometry.experts - capacity.slots_total() - capacity.host_blocks,
        ) * capacity.slot_bytes();
    }
    if host_complete {
        let reserves = reserves(geometry);
        let slot_bytes = capacity.slot_bytes();
        let borrowed = crate::experts::plan::span_borrow_slots(&reserves, slot_bytes, rows, rows)?;
        let non_gpu = geometry.layers * geometry.experts - capacity.slots_total();
        let host_bytes = u64::from(non_gpu + borrowed + capacity.spare_blocks) * slot_bytes;
        let service = ServiceTable::new(
            "fixture",
            vec![
                crate::experts::plan::ServiceCell {
                    workers: capacity.worker_count,
                    rows: 1,
                    experts: 1,
                    seconds: 0.00002,
                },
                crate::experts::plan::ServiceCell {
                    workers: capacity.worker_count,
                    rows: 1,
                    experts: geometry.top_k,
                    seconds: f64::from(geometry.top_k) * 0.00002,
                },
            ],
        )?;
        return crate::experts::plan::capacity(
            &crate::experts::plan::PlanInputs {
                geometry,
                layout: capacity.layout.clone(),
                device_free_bytes: capacity.device_expert_bytes
                    + reserves.persistent_bytes(slot_bytes)?,
                host_available_bytes: host_bytes + reserves.host_bytes(slot_bytes)?,
                h2d_bytes_per_second: 1_000_000_000.0,
                d2h_bytes_per_second: 1_000_000_000.0,
                copy_engines: engines,
                disk_readers: 0,
                host_registration_bytes: if pinned { host_bytes } else { 0 },
                service: &service,
                reserves: &reserves,
                span_rows: rows,
                wave_rows: 4,
            },
            capacity.spare_blocks,
        );
    }
    Ok(capacity)
}

#[test]
fn partial_native_resident_groups_preserve_capacity() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 256,
        hidden: 2048,
        intermediate: 512,
        top_k: 8,
    };
    for format in [
        crate::model_spec::ExpertFormat::Bf16,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    ] {
        let mut capacity = tier_capacity(geometry, false, format)?;
        capacity.slots_per_layer = vec![120; 40];
        capacity.prefill_staging_slots = 2;
        capacity.wave_rows = 256;
        capacity.span_rows = 16320;
        assert_eq!(
            resident_group_size(geometry, &capacity, 256),
            if format == crate::model_spec::ExpertFormat::Fp8W8a16 {
                32
            } else {
                256
            }
        );
        if format == crate::model_spec::ExpertFormat::Fp8W8a16 {
            capacity.prefill_staging_slots = 64;
            assert_eq!(resident_group_size(geometry, &capacity, 256), 64);
            capacity.prefill_staging_slots = 2;
            assert_eq!(resident_group_size(geometry, &capacity, 1), 2);
        }
        capacity.slots_per_layer.fill(256);
        assert_eq!(resident_group_size(geometry, &capacity, 2048), 256);
    }
    Ok(())
}

struct Reference {
    ids: Vec<i32>,
    weights: Vec<bf16>,
    contributions: Vec<bf16>,
    output: Vec<bf16>,
}

fn reference(
    engine: &Engine,
    fixture: &MoeFixture,
    layer: u32,
    wave: usize,
    form: crate::backend::cpu::expert_ffn::Form,
    cohorts: impl FnOnce(&[i32]) -> Result<(Vec<u32>, Vec<Vec<u32>>)>,
) -> Result<Reference> {
    use crate::backend::gpu::testing::physical_half;
    use crate::backend::gpu::testing::widen_half;
    let stream = &engine.device.stream;
    let rows = fixture.dims.rows;
    let decode = engine
        .moe
        .as_ref()
        .context("prefill reference executor missing")?;
    let fp16 = decode.physical_half;
    let ffn = engine.moe_ffn_binding(layer as usize)?;
    let BoundFfn::Moe {
        router,
        score,
        ref shared,
        shared_gate,
        ..
    } = ffn
    else {
        anyhow::bail!("prefill reference has a dense FFN");
    };
    let shared_gate = shared_gate.context("prefill reference has no shared gate")?;
    let packed_x: Vec<bf16> = fixture
        .x
        .iter()
        .map(|w| physical_half(w.to_f32(), fp16))
        .collect();
    let input = stream.clone_htod(&packed_x)?;
    let ids = stream.alloc_zeros::<i32>(rows * 4)?;
    let weights = stream.alloc_zeros::<bf16>(rows * 4)?;
    let logits = stream.alloc_zeros::<bf16>(rows * 16)?;
    decode.route.route_prefill(
        crate::backend::gpu::engine::models::qwen::matrix(&input, stream, 0, rows, 128)?,
        router,
        &mut TensorMut(view(&ids, stream, 0, [rows as u32, 4], [4, 1])?),
        &mut TensorMut(view(&weights, stream, 0, [rows as u32, 4], [4, 1])?),
        &mut TensorMut(crate::backend::gpu::engine::models::qwen::matrix(
            &logits, stream, 0, rows, 16,
        )?),
        score,
    )?;
    let host_ids = stream.clone_dtoh(&ids)?;
    let host_weights = stream.clone_dtoh(&weights)?;
    let mut counts = [0; 16];
    for &expert in &host_ids {
        counts[expert as usize] += 1;
    }
    let mut arithmetic = [false; 16];
    arithmetic_mask(&counts, &mut arithmetic)?;
    let (cpu_experts, cohorts) = cohorts(&host_ids)?;
    let slots = engine
        .moe_slots
        .as_ref()
        .context("prefill reference slots missing")?;
    let table = slots.bindings(layer as usize, stream)?;
    let pointers = (0..16)
        .map(|expert| {
            let position = slots.policy.ledger().slot(layer, expert)?;
            let pointer = slots.physical[position as usize].pointer;
            Ok((pointer, pointer + slots.catalogue.layout().down_offset()))
        })
        .collect::<Result<Vec<_>>>()?;
    let gate_up = pointers.iter().map(|p| p.0).collect::<Vec<_>>();
    let down = pointers.iter().map(|p| p.1).collect::<Vec<_>>();
    let generation = stream.clone_htod(
        &host_ids
            .iter()
            .map(|&expert| slots.published[layer as usize * 16 + expert as usize])
            .collect::<Vec<_>>(),
    )?;
    let mut active = stream.alloc_zeros::<u32>(rows * 4)?;
    let mut contributions = stream.alloc_zeros::<bf16>(rows * 4 * 128)?;
    let mut done = stream.alloc_zeros::<u32>(rows * 4)?;
    let y = stream.alloc_zeros::<bf16>(rows * 128)?;
    let scratch = stream.alloc_zeros::<u8>(prefill_scratch_bytes(
        wave,
        wave,
        4,
        16,
        128,
        64,
        slots.catalogue.layout().fp8_slot(),
    )? as usize)?;
    for experts in &cohorts {
        let mask = host_ids
            .iter()
            .map(|&expert| u32::from(experts.contains(&(expert as u32))))
            .collect::<Vec<_>>();
        stream.memcpy_htod(&mask, &mut active)?;
        for base in (0..rows).step_by(wave) {
            let count = wave.min(rows - base);
            decode.prefill.prefill_contribute(
                stream,
                MoePrefillContribute {
                    mask_from_slots: false,
                    expert_inter: 64,
                    cpu_arithmetic: &arithmetic,
                    fp8_slot: slots.catalogue.layout().fp8_slot(),
                    wave: None,
                    wait_copy: None,
                    reader_event: None,
                    x: crate::backend::gpu::engine::models::qwen::matrix(
                        &input,
                        stream,
                        base * 128,
                        count,
                        128,
                    )?,
                    ids: view(&ids, stream, base * 4, [count as u32, 4], [4, 1])?,
                    weights: view(&weights, stream, base * 4, [count as u32, 4], [4, 1])?,
                    active: view(&active, stream, base * 4, [count as u32, 4], [4, 1])?,
                    assignment_gen: Some(view(
                        &generation,
                        stream,
                        base * 4,
                        [count as u32, 4],
                        [4, 1],
                    )?),
                    slots_gate_up: table.gate_up,
                    slots_down: table.down,
                    slot_valid: table.valid,
                    slot_generation: table.generation,
                    slots_gate_up_host: &gate_up,
                    slots_down_host: &down,
                    shared_gate: shared[0],
                    shared_up: shared[1],
                    shared_down: shared[2],
                    shared_expert_gate: Some(shared_gate),
                    contributions: view(
                        &contributions,
                        stream,
                        base * 4 * 128,
                        [count as u32, 4, 128],
                        [512, 128, 1],
                    )?,
                    done: TensorMut(view(&done, stream, base * 4, [count as u32, 4], [4, 1])?),
                },
                &crate::backend::gpu::engine::models::qwen::scratch(&scratch, stream),
            )?;
            stream.synchronize()?;
        }
    }
    let mut expected = stream.clone_dtoh(&contributions)?;
    let shape = Shape::new(128, 64)?;
    let mut cpu_scratch = Scratch::new(&shape);
    let native = ExpertWeights {
        gate_up: 0..16384,
        gate_up_stride: 128,
        down: 16384..24576,
        down_stride: 64,
    };
    for &expert in &cpu_experts {
        let expert = expert as usize;
        let mut native_slot = vec![0u8; slots.catalogue.slot_bytes() as usize];
        let arena = if slots.catalogue.layout().fp8_slot().is_some() {
            stream.synchronize()?;
            // SAFETY: the resident oracle owns this initialized native slot until this read completes.
            unsafe {
                crate::backend::gpu::copy::dtoh_async(
                    &mut native_slot,
                    pointers[expert].0,
                    stream,
                )?;
                stream.synchronize()?;
            }
            Vec::new()
        } else {
            fixture.gate_up[expert * 16384..(expert + 1) * 16384]
                .iter()
                .chain(&fixture.down[expert * 8192..(expert + 1) * 8192])
                .map(|&value| {
                    if layer == 0 {
                        value
                    } else {
                        bf16::from_f32(-0.75 * value.to_f32())
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut decoded_row = [bf16::ZERO; 128];
        for (choice, (&id, &weight)) in host_ids.iter().zip(&host_weights).enumerate() {
            if id as usize != expert {
                continue;
            }
            let row = choice / 4;
            let hidden: &[bf16] = if fp16 {
                for (dst, &src) in decoded_row
                    .iter_mut()
                    .zip(&packed_x[row * 128..(row + 1) * 128])
                {
                    *dst = bf16::from_f32(widen_half(src, true));
                }
                &decoded_row
            } else {
                &fixture.x[row * 128..(row + 1) * 128]
            };
            let out = &mut expected[choice * 128..(choice + 1) * 128];
            if let Some(slot_layout) = slots.catalogue.layout().fp8_slot() {
                fp8_contribution(
                    Isa::detect(),
                    Fp8Contribution {
                        form,
                        shape: &shape,
                        slot: &native_slot,
                        slot_layout,
                        hidden,
                        routing: weight.to_f32(),

                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    out,
                    &mut cpu_scratch,
                )?;
            } else {
                contribution(
                    Isa::detect(),
                    Contribution {
                        form,
                        shape: &shape,
                        arena: &arena,
                        weights: &native,
                        hidden,
                        routing: weight.to_f32(),

                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    out,
                    &mut cpu_scratch,
                )?;
            }
            if fp16 {
                for word in out.iter_mut() {
                    *word = physical_half(word.to_f32(), true);
                }
            }
        }
    }
    stream.memcpy_htod(&expected, &mut contributions)?;
    let mut completed = stream.clone_dtoh(&done)?;
    for (choice, &expert) in host_ids.iter().enumerate() {
        let gpu = cohorts
            .iter()
            .any(|cohort| cohort.contains(&(expert as u32)));
        ensure!(
            completed[choice] == u32::from(gpu),
            "Runner FAIL direct cohort done choice={choice} expert={expert} done={} expected={gpu}",
            completed[choice]
        );
        if cpu_experts.contains(&(expert as u32)) {
            completed[choice] = 1;
        }
        ensure!(
            completed[choice] == 1,
            "Runner FAIL direct reference choice={choice} is uncovered"
        );
    }
    stream.memcpy_htod(&completed, &mut done)?;
    stream.memcpy_htod(&vec![1u32; rows * 4], &mut active)?;
    for base in (0..rows).step_by(wave) {
        let count = wave.min(rows - base);
        decode.prefill.prefill_finish(
            stream,
            MoePrefillFinish {
                expert_inter: 64,
                x: crate::backend::gpu::engine::models::qwen::matrix(
                    &input,
                    stream,
                    base * 128,
                    count,
                    128,
                )?,
                ids: view(&ids, stream, base * 4, [count as u32, 4], [4, 1])?,
                final_active: view(&active, stream, base * 4, [count as u32, 4], [4, 1])?,
                contributions: view(
                    &contributions,
                    stream,
                    base * 512,
                    [count as u32, 4, 128],
                    [512, 128, 1],
                )?,
                done: view(&done, stream, base * 4, [count as u32, 4], [4, 1])?,
                experts: 16,
                shared_gate: shared[0],
                shared_up: shared[1],
                shared_down: shared[2],
                shared_expert_gate: Some(shared_gate),
                y: TensorMut(crate::backend::gpu::engine::models::qwen::matrix(
                    &y,
                    stream,
                    base * 128,
                    count,
                    128,
                )?),
            },
            &crate::backend::gpu::engine::models::qwen::scratch(&scratch, stream),
        )?;
        stream.synchronize()?;
    }
    Ok(Reference {
        ids: host_ids,
        weights: host_weights,
        contributions: expected,
        output: stream.clone_dtoh(&y)?,
    })
}

fn same_bits<T: Copy>(a: &[T], b: &[T], bits: impl Fn(T) -> u32) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| bits(a) == bits(b))
}

fn check_resident_reader_tickets(slots: &Slots, layer: u32, plan: &SpanPlan) -> Result<()> {
    let mut previous = None;
    for experts in plan.resident_cohorts() {
        let mut group = None;
        for &expert in experts {
            let position = slots.policy.ledger().slot(layer, expert)?;
            let reader = slots.physical[position as usize]
                .reader
                .as_ref()
                .context("resident group reader missing")?
                .id;
            ensure!(
                group.is_none_or(|id| id == reader),
                "DEFECT resident group has mixed reader tickets"
            );
            group = Some(reader);
        }
        ensure!(
            previous.is_none_or(|id| Some(id) < group),
            "DEFECT resident group uses an earlier group's ticket"
        );
        previous = group;
    }
    Ok(())
}

// Measured CPU FP16-vs-BF16 floor at routing=0.5: max_abs=6.557e-7, max_rel=2.439e-2; wrong-expert min=(4.768e-6, 5.161e-1).
const PLACEMENT_HALF_MAX_ABS: f32 = 2.0e-6;
const PLACEMENT_HALF_MAX_REL: f32 = 1.0e-1;

fn placement_move_half_error(candidate: &[bf16], reference: &[bf16]) -> (f32, f32) {
    use crate::backend::gpu::testing::widen_half;
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (&a, &b) in candidate.iter().zip(reference) {
        let av = widen_half(a, true);
        let bv = widen_half(b, true);
        max_abs = max_abs.max((av - bv).abs());
        max_ref = max_ref.max(bv.abs());
    }
    (max_abs, max_abs / max_ref.max(1.0e-7))
}

fn gate(
    row_cases: &[u32],
    variants: &[u32],
    modes: &[(bool, u32)],
    host_complete: bool,
    format: crate::model_spec::ExpertFormat,
) -> Result<()> {
    use crate::backend::gpu::testing::physical_half;
    use crate::backend::gpu::testing::widen_half;
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("prefill gate runtime missing")?,
    );
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let fp16_device = format == crate::model_spec::ExpertFormat::Fp8W8a16
        && Device::new(0)?.info.arch.fp16_stored_half();
    let mut defects = 0;
    let mut total_coverage = [0u64; 5];
    let mut ticket_control = false;
    let mut wrong_expert_control = false;
    let mut placement_choices = [0usize; 2];
    let mut old_form_mismatches = 0usize;
    for &variant in variants {
        for &rows in row_cases {
            let fixture = inputs(variant, rows as usize, fp16_device);
            let oracle = Engine::load_moe_test(
                &fixture,
                &runtime.join(format!("ref-{variant}-{rows}")),
                8,
                format,
            )?;
            let mut expected = Vec::new();
            let reference_capacity = tier_capacity(geometry, false, format)?;
            let ceiling = cpu_bound(
                geometry,
                reference_capacity.slot_bytes(),
                rows,
                &tier_service(reference_capacity.worker_count)?,
                1_000_000_000.0,
            )?
            .2;
            for layer in 0..2 {
                let first = reference(
                    &oracle,
                    &fixture,
                    layer,
                    4,
                    crate::backend::cpu::expert_ffn::Form::Lane16,
                    |_| Ok((vec![], vec![(0..16).collect()])),
                )?;
                let second = reference(
                    &oracle,
                    &fixture,
                    layer,
                    4,
                    crate::backend::cpu::expert_ffn::Form::Lane16,
                    |_| Ok((vec![], vec![(0..16).collect()])),
                )?;
                ensure!(
                    first.ids == second.ids
                        && same_bits(&first.weights, &second.weights, |x| u32::from(x.to_bits()))
                        && same_bits(&first.contributions, &second.contributions, |x| {
                            u32::from(x.to_bits())
                        })
                        && same_bits(&first.output, &second.output, |x| u32::from(x.to_bits())),
                    "Runner FAIL prefill same-form repeat layer={layer} rows={rows}"
                );
                expected.push(first);
            }
            for (pinned, engines, backed) in modes.iter().flat_map(|&(pinned, engines)| {
                [false, true]
                    .into_iter()
                    .filter(move |&backed| !backed || host_complete)
                    .map(move |backed| (pinned, engines, backed))
            }) {
                let directory =
                    runtime.join(format!("span-{variant}-{rows}-{pinned}-{engines}-{backed}"));
                let mut capacity =
                    capacity(geometry, rows, pinned, engines, host_complete, format)?;
                if backed {
                    capacity.host_blocks = geometry.layers * geometry.experts;
                    capacity.spare_blocks = 0;
                    capacity.host_expert_bytes =
                        u64::from(capacity.host_blocks + capacity.spare_blocks)
                            * capacity.slot_bytes();
                    capacity.disk_bytes = 0;
                    capacity.disk_workers = 0;
                }
                let initial = vec![(0..capacity.slots_per_layer[0]).collect::<Vec<_>>(); 2];
                let mut engine = Engine::load_moe_placed(
                    &fixture,
                    &directory,
                    &capacity,
                    &initial,
                    crate::experts::plan::Admission {
                        budget_bytes_per_token: 2 * capacity.slot_bytes(),
                    },
                    engines,
                    8,
                )?;
                let mut prefill = engine
                    .moe_prefill
                    .take()
                    .context("prefill gate executor missing")?;
                ensure!(
                    prefill.cpu_ceiling == ceiling,
                    "prefill oracle CPU ceiling mismatch"
                );
                let mut slots = engine
                    .moe_slots
                    .take()
                    .context("prefill gate arena missing")?;
                let mut decode = engine.moe.take().context("prefill gate CPU pool missing")?;
                ensure!(
                    slots.request_open,
                    "Runner FAIL prefill lifecycle control has no open request"
                );
                ensure!(
                    prefill.begin(&engine.device, &mut slots, rows).is_err()
                        && prefill.span.is_none()
                        && slots.request_open,
                    "DEFECT prefill silently ended an open request"
                );
                slots.end_request()?;
                if host_complete {
                    crate::backend::gpu::engine::moe::residency::delay_stream(
                        &slots.transfers.d2h,
                    )?;
                }
                {
                    let _range = crate::backend::gpu::profile::Range::new(
                        cfg!(feature = "cuda"),
                        c"engine_moe_borrow",
                    );
                    prefill.begin(&engine.device, &mut slots, rows)?;
                }
                let span = prefill.span.as_ref().context("prefill gate span missing")?;
                slots.policy.ledger().check()?;
                if host_complete {
                    ensure!(
                        (prefill.stats[4] == 0) == backed
                            && prefill.stats[5] == 0
                            && slots.disk.is_none(),
                        "Runner FAIL host borrow fixture: backed={backed} D2H_bytes={} dropped_bytes={} disk_reader={}",
                        prefill.stats[4],
                        prefill.stats[5],
                        slots.disk.is_some()
                    );
                }
                let output = engine
                    .device
                    .stream
                    .alloc_zeros::<bf16>(rows as usize * 128)?;
                let packed_x: Vec<bf16> = fixture
                    .x
                    .iter()
                    .map(|w| physical_half(w.to_f32(), decode.physical_half))
                    .collect();
                let input = engine.device.stream.clone_htod(&packed_x)?;
                let span_input = span.hidden(&span.layout.normalized, 0, rows)?;
                device_copy(
                    &engine.device.stream,
                    crate::backend::gpu::engine::models::qwen::matrix(
                        &input,
                        &engine.device.stream,
                        0,
                        rows as usize,
                        128,
                    )?,
                    span_input,
                )?;
                let mut coverage = [0u64; 5];
                let mut forecast = Vec::new();
                let mut expected_cancellations = 0;
                if rows == 263 {
                    ensure!(
                        rows * geometry.top_k / geometry.experts > prefill.service.max_rows()
                            && (capacity.slot_bytes() as f64 / prefill.h2d_bytes_per_second)
                                < prefill.service.rows_time(
                                    prefill.service.max_rows(),
                                    1,
                                    prefill.service.worker_count()?,
                                )?,
                        "Runner FAIL S263 uniform forecast is not wholly streamed"
                    );
                }
                for (layer, all_resident) in expected.iter().enumerate() {
                    let prior_coverage = coverage;
                    let mut counts = vec![0; geometry.experts as usize];
                    for &expert in &all_resident.ids {
                        counts[expert as usize] += 1;
                    }
                    let resident = (0..geometry.experts)
                        .map(|expert| {
                            Ok(slots.policy.ledger().tier(layer as u32, expert)? == Tier::Gpu)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut expected_plan =
                        SpanPlan::new(&geometry, slots.catalogue.slot_bytes(), 2, prefill.workers)?
                            .with_resident_group_size(resident_group_size(
                                geometry, &capacity, 4,
                            ))?;
                    expected_plan.update(
                        &counts,
                        &resident,
                        rows,
                        4,
                        &SpanRates {
                            service: &prefill.service,
                            h2d_bytes_per_second: prefill.h2d_bytes_per_second,
                            cpu_row_limit: prefill.cpu_ceiling,
                        },
                    )?;
                    expected_cancellations += forecast
                        .iter()
                        .filter(|expert| {
                            !expected_plan
                                .cohorts()
                                .any(|cohort| cohort.contains(expert))
                        })
                        .count() as u64;
                    forecast.clear();
                    if rows == 263 && layer + 1 < geometry.layers as usize {
                        for expert in 0..geometry.experts {
                            if slots.policy.ledger().tier(layer as u32 + 1, expert)? == Tier::Disk {
                                forecast.push(expert);
                            }
                        }
                    }
                    coverage[0] += expected_plan
                        .resident()
                        .iter()
                        .map(|&expert| u64::from(counts[expert as usize]))
                        .sum::<u64>();
                    for &expert in expected_plan.cpu() {
                        coverage[if slots.policy.ledger().tier(layer as u32, expert)? == Tier::Host
                        {
                            1
                        } else {
                            2
                        }] += u64::from(counts[expert as usize]);
                    }
                    for &expert in expected_plan.cohorts().flatten() {
                        coverage[if slots.policy.ledger().tier(layer as u32, expert)? == Tier::Host
                        {
                            3
                        } else {
                            4
                        }] += 1;
                    }
                    let ffn = engine.moe_ffn_binding(layer)?;
                    {
                        let _range = crate::backend::gpu::profile::Range::new(
                            cfg!(feature = "cuda"),
                            c"engine_moe_span",
                        );
                        prefill.ffn(
                            &engine.device,
                            &mut slots,
                            &mut decode,
                            layer as u32,
                            rows,
                            ffn.clone(),
                        )?;
                        let receipt = &prefill.gpu.host_ids.as_slice()?
                            [..rows as usize * geometry.top_k as usize];
                        let expected_choices: Vec<_> = expected_plan
                            .cpu()
                            .iter()
                            .flat_map(|&expert| {
                                receipt.iter().enumerate().filter_map(move |(i, &id)| {
                                    (id == expert as i32).then_some(i as u32)
                                })
                            })
                            .collect();
                        ensure!(
                            prefill.cpu.choices == expected_choices,
                            "CPU contribution slot order differs from route receipt"
                        );
                        if expected_choices.is_empty() {
                            ensure!(
                                prefill.cpu.rows.is_empty()
                                    && prefill.cpu.experts.is_empty()
                                    && prefill.cpu.assignments.is_empty()
                                    && prefill.cpu.disk.is_empty(),
                                "empty CPU span retained assignments"
                            );
                        }
                        if let Err(error) =
                            check_resident_reader_tickets(&slots, layer as u32, &prefill.plan)
                        {
                            defects += 1;
                            println!("{error:#}");
                        }
                        if !ticket_control && prefill.plan.resident_cohort_count() > 1 {
                            let mut groups = prefill.plan.resident_cohorts();
                            let first = slots
                                .policy
                                .ledger()
                                .slot(layer as u32, groups.next().unwrap()[0])?;
                            let second = slots
                                .policy
                                .ledger()
                                .slot(layer as u32, groups.next().unwrap()[0])?;
                            let original = slots.physical[second as usize].reader.clone();
                            slots.physical[second as usize].reader =
                                slots.physical[first as usize].reader.clone();
                            let detected =
                                check_resident_reader_tickets(&slots, layer as u32, &prefill.plan)
                                    .is_err();
                            slots.physical[second as usize].reader = original;
                            ensure!(detected, "wrong-group-ticket control was not detected");
                            ticket_control = true;
                            println!(
                                "PASS prefill_wrong_group_ticket_control layer={layer} rows={rows} restored=true"
                            );
                        }
                        if !prefill.cpu.choices.is_empty() {
                            crate::backend::gpu::engine::moe::residency::delay_stream(
                                &prefill.gpu.mailbox,
                            )?;
                            prefill.cpu.upload(
                                &prefill.gpu.mailbox,
                                &engine.device.stream,
                                prefill.span.as_ref().context("upload span missing")?,
                                &mut slots.events,
                            )?;
                            let uploaded = slots.events.record(&prefill.gpu.mailbox)?;
                            ensure!(
                                !uploaded.event.try_is_complete()?,
                                "DEFECT prefill CPU upload blocked the host until completion"
                            );
                            println!(
                                "PASS prefill_upload_async layer={layer} rows={rows} variant={variant} pinned={pinned} engines={engines} backed={backed} upload_pending=true delay_ms=100"
                            );
                        }
                        crate::backend::gpu::engine::moe::residency::delay_stream(
                            &engine.device.stream,
                        )?;
                        for base in (0..rows).step_by(4) {
                            let count = 4.min(rows - base);
                            prefill.finish_wave(
                                &engine.device,
                                &mut decode,
                                ffn.clone(),
                                (layer as u32, base, count),
                                crate::backend::gpu::engine::models::qwen::matrix(
                                    &output,
                                    &engine.device.stream,
                                    base as usize * 128,
                                    count as usize,
                                    128,
                                )?,
                            )?;
                        }
                        engine.device.stream.synchronize()?;
                    }
                    if old_form_mismatches == 0 && !expected_plan.cpu().is_empty() {
                        let legacy = reference(
                            &oracle,
                            &fixture,
                            layer as u32,
                            4,
                            crate::backend::cpu::expert_ffn::Form::Lane8,
                            |_| Ok((expected_plan.cpu().to_vec(), vec![(0..16).collect()])),
                        )?;
                        for (choice, &expert) in legacy.ids.iter().enumerate() {
                            if expected_plan.cpu().contains(&(expert as u32))
                                && counts[expert as usize] <= LANE16_ROWS
                            {
                                old_form_mismatches += legacy.contributions
                                    [choice * 128..(choice + 1) * 128]
                                    .iter()
                                    .zip(
                                        &all_resident.contributions
                                            [choice * 128..(choice + 1) * 128],
                                    )
                                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                                    .count();
                            }
                        }
                    }
                    let reference = reference(
                        &oracle,
                        &fixture,
                        layer as u32,
                        4,
                        crate::backend::cpu::expert_ffn::Form::Lane16,
                        |_| Ok((expected_plan.cpu().to_vec(), vec![(0..16).collect()])),
                    )?;
                    let actual = engine.device.stream.clone_dtoh(&output)?;
                    let span = prefill.span.as_ref().context("prefill gate span missing")?;
                    let mut contributions = vec![bf16::ZERO; rows as usize * 4 * 128];
                    let mut done = vec![0u32; rows as usize * 4];
                    // SAFETY: the borrowed span covers both live prefixes through stream synchronization.
                    unsafe {
                        crate::backend::gpu::copy::dtoh_async(
                            &mut contributions,
                            span.contributions(0, rows)?.ptr,
                            engine.device.stream.as_ref(),
                        )?;
                        crate::backend::gpu::copy::dtoh_async(
                            &mut done,
                            span.choices::<u32>(&span.layout.done, 0, rows)?.ptr,
                            engine.device.stream.as_ref(),
                        )?;
                    }
                    engine.device.stream.synchronize()?;
                    ensure!(
                        actual
                            .iter()
                            .chain(&reference.output)
                            .chain(&contributions)
                            .chain(&reference.contributions)
                            .all(|value| widen_half(*value, decode.physical_half).is_finite()),
                        "Runner FAIL prefill output nonfinite layer={layer} rows={rows}"
                    );
                    let output_mismatches = actual
                        .iter()
                        .zip(&reference.output)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let wave_mismatches = actual
                        .chunks(4 * 128)
                        .zip(reference.output.chunks(4 * 128))
                        .map(|(a, b)| {
                            a.iter()
                                .zip(b)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count()
                        })
                        .collect::<Vec<_>>();
                    println!(
                        "{} prefill_span_waves layer={layer} rows={rows} variant={variant} pinned={pinned} engines={engines} wave_mismatches={wave_mismatches:?} delay_ms=100 ref_outside_NVTX=true",
                        if output_mismatches == 0 {
                            "PASS"
                        } else {
                            "DEFECT"
                        }
                    );
                    let mut cohort_mismatches = [0usize; 2];
                    for (choice, (&expert, values)) in reference
                        .ids
                        .iter()
                        .zip(contributions.as_chunks::<128>().0)
                        .enumerate()
                    {
                        let cpu = expected_plan.cpu().contains(&(expert as u32));
                        if cpu {
                            ensure!(
                                counts[expert as usize] <= LANE16_ROWS,
                                "CPU prefill expert exceeds lane16 counterpart rows={}",
                                counts[expert as usize]
                            );
                            let tier = slots.policy.ledger().tier(layer as u32, expert as u32)?;
                            placement_choices[usize::from(tier == Tier::Disk)] += 1;
                            let all_ref =
                                &all_resident.contributions[choice * 128..(choice + 1) * 128];
                            if decode.physical_half {
                                let (max_abs, max_rel) = placement_move_half_error(values, all_ref);
                                let failed = max_abs > PLACEMENT_HALF_MAX_ABS
                                    || max_rel > PLACEMENT_HALF_MAX_REL;
                                defects += usize::from(failed);
                                if failed {
                                    println!(
                                        "DEFECT prefill_placement_move format={format:?} layer={layer} expert={expert} tier={tier:?} choice={choice} max_abs={max_abs:.6} max_rel={max_rel:.6}"
                                    );
                                }
                                if !wrong_expert_control {
                                    let other = choice ^ 1;
                                    ensure!(
                                        reference.ids[other] != expert,
                                        "Runner FAIL wrong-expert control selected identical expert"
                                    );
                                    let wrong_ref =
                                        &all_resident.contributions[other * 128..(other + 1) * 128];
                                    let (ctrl_abs, ctrl_rel) =
                                        placement_move_half_error(values, wrong_ref);
                                    ensure!(
                                        ctrl_abs > PLACEMENT_HALF_MAX_ABS
                                            || ctrl_rel > PLACEMENT_HALF_MAX_REL,
                                        "wrong-expert placement control was not detected: ctrl_abs={ctrl_abs:.6} ctrl_rel={ctrl_rel:.6}"
                                    );
                                    wrong_expert_control = true;
                                    println!(
                                        "PASS prefill_placement_move_wrong_expert_control layer={layer} expert={expert} vs_expert={} ctrl_abs={ctrl_abs:.6} ctrl_rel={ctrl_rel:.6}",
                                        reference.ids[other]
                                    );
                                }
                            } else {
                                let moved = values
                                    .iter()
                                    .zip(all_ref)
                                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                                    .count();
                                defects += usize::from(moved != 0);
                                if moved != 0 {
                                    println!(
                                        "DEFECT prefill_placement_move format={format:?} layer={layer} expert={expert} tier={tier:?} choice={choice} bit_mismatches={moved}"
                                    );
                                }
                            }
                        }

                        cohort_mismatches[usize::from(cpu)] += values
                            .iter()
                            .zip(&reference.contributions[choice * 128..(choice + 1) * 128])
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    }
                    let mismatches = output_mismatches
                        + cohort_mismatches.iter().sum::<usize>()
                        + done.iter().filter(|&&value| value != 1).count()
                        + prefill.gpu.host_ids.as_slice()?[..rows as usize * 4]
                            .iter()
                            .zip(&reference.ids)
                            .filter(|(a, b)| a != b)
                            .count()
                        + prefill.gpu.host_weights.as_slice()?[..rows as usize * 4]
                            .iter()
                            .zip(&reference.weights)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    defects += usize::from(mismatches != 0);
                    let cell_coverage: [u64; 5] =
                        std::array::from_fn(|index| coverage[index] - prior_coverage[index]);
                    println!(
                        "{} prefill_span layer={layer} rows={rows} wave=4 variant={variant} pinned={pinned} engines={engines} backed={backed} bit_mismatches={mismatches} T3_contribution_mismatches={} CPU_contribution_mismatches={} combine_mismatches={output_mismatches} coverage={cell_coverage:?} ref_outside_NVTX=true",
                        if mismatches == 0 { "PASS" } else { "DEFECT" },
                        cohort_mismatches[0],
                        cohort_mismatches[1]
                    );
                }
                {
                    let _range = crate::backend::gpu::profile::Range::new(
                        cfg!(feature = "cuda"),
                        c"engine_moe_refill",
                    );
                    prefill.end(&engine.device, &mut slots)?;
                    engine.device.stream.synchronize()?;
                }
                ensure!(
                    prefill.span.is_none() && slots.request_open,
                    "Runner FAIL prefill request boundary not restored"
                );
                ensure!(
                    coverage[0] > 0
                        && (format != crate::model_spec::ExpertFormat::Bf16 || coverage[1] > 0)
                        && coverage[3] > 0
                        && if host_complete {
                            coverage[2] == 0 && coverage[4] == 0
                        } else {
                            coverage[2] > 0 && coverage[4] > 0
                        },
                    "Runner FAIL prefill fixture coverage={coverage:?} host_complete={host_complete}"
                );
                for (total, count) in total_coverage.iter_mut().zip(coverage) {
                    *total += count;
                }
                ensure!(
                    rows != 263 || expected_cancellations > 0,
                    "Runner FAIL prefill S263 has no wrong-prediction cancellation decisions"
                );
                let state_mismatch = prefill.stats[0] != 2
                    || prefill.stats[1] != 2 * u64::from(rows)
                    || prefill.stats[2] != (coverage[3] + coverage[4]) * capacity.slot_bytes()
                    || prefill.stats[3] != coverage[1] + coverage[2]
                    || prefill.gpu.read_ahead.stats[4] != expected_cancellations
                    || prefill.gpu.read_ahead.stats[5] != 1;
                defects += usize::from(state_mismatch);
                if let Err(error) = slots.policy.ledger().check() {
                    defects += 1;
                    println!(
                        "DEFECT prefill_span_ledger rows={rows} variant={variant} pinned={pinned} engines={engines} error={error:#}"
                    );
                }
                println!(
                    "{} prefill_span_coverage rows={rows} variant={variant} pinned={pinned} engines={engines} backed={backed} stats={:?} IO={:?} expected={coverage:?} expected_cancellations={expected_cancellations} ref_outside_NVTX=true",
                    if state_mismatch { "DEFECT" } else { "PASS" },
                    prefill.stats,
                    prefill.gpu.read_ahead.stats
                );
                slots.end_request()?;
            }
        }
    }
    ensure!(
        total_coverage[0] > 0
            && total_coverage[1] > 0
            && total_coverage[3] > 0
            && (host_complete || total_coverage[2] > 0 && total_coverage[4] > 0),
        "Runner FAIL prefill gate coverage={total_coverage:?} host_complete={host_complete}"
    );
    ensure!(
        placement_choices[0] > 0 && (host_complete || placement_choices[1] > 0),
        "Runner FAIL prefill placement coverage={placement_choices:?}"
    );
    ensure!(
        !fp16_device || wrong_expert_control,
        "Runner FAIL physical_half wrong-expert placement control not exercised"
    );
    ensure!(
        old_form_mismatches > 0,
        "Runner FAIL old global Lane8 control not detected"
    );
    println!(
        "PASS prefill_placement_move format={format:?} host_choices={} disk_choices={} bit_mismatches={defects} old_global_lane8_mismatches={old_form_mismatches}",
        placement_choices[0], placement_choices[1]
    );
    ensure!(defects == 0, "DEFECT prefill span cells={defects}");
    ensure!(
        format != crate::model_spec::ExpertFormat::Fp8W8a16 || ticket_control,
        "Runner FAIL native FP8 resident group ticket control not exercised"
    );
    println!(
        "PASS prefill_span_gate format={format:?} rows={row_cases:?} variants={variants:?} modes={modes:?} host_complete={host_complete} borrowed=true refill=true CPU_submit=true"
    );
    Ok(())
}

#[test]
#[ignore = "authorized GPU window"]
fn prefill_span_smoke_gpu() -> Result<()> {
    gate(
        &[17],
        &[11],
        &[(false, 1)],
        false,
        crate::model_spec::ExpertFormat::Bf16,
    )
}

#[test]
#[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
fn prefill_borrow_uses_disk_cpu_workers_gpu() -> Result<()> {
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("prefill runtime missing")?,
    );
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let rows = 8;
    let fixture = inputs(3, rows, false);
    let mut capacity = capacity(
        geometry,
        rows as u32,
        false,
        2,
        true,
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    capacity.host_blocks = geometry.layers * geometry.experts - capacity.slots_total();
    capacity.host_expert_bytes =
        u64::from(capacity.host_blocks + capacity.spare_blocks) * capacity.slot_bytes();
    capacity.disk_workers = 1;
    ensure!(capacity.disk_bytes == 0, "fixture has an initial disk tier");
    let initial = vec![(0..capacity.slots_per_layer[0]).collect::<Vec<_>>(); 2];
    let mut engine = Engine::load_moe_placed(
        &fixture,
        &runtime.join("borrow-disk"),
        &capacity,
        &initial,
        crate::experts::plan::Admission {
            budget_bytes_per_token: 2 * capacity.slot_bytes(),
        },
        2,
        8,
    )?;
    let oracle = Engine::load_moe_test(
        &fixture,
        &runtime.join("borrow-oracle"),
        8,
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    let mut prefill = engine.moe_prefill.take().context("prefill missing")?;
    let mut slots = engine.moe_slots.take().context("slots missing")?;
    let mut decode = engine.moe.take().context("decode missing")?;
    ensure!(slots.disk_cpu.is_some(), "borrow has no disk CPU workers");
    slots.end_request()?;
    prefill.begin(&engine.device, &mut slots, rows as u32)?;
    ensure!(prefill.stats[5] > 0, "borrow introduced no disk victims");
    let input = engine.device.stream.clone_htod(&fixture.x)?;
    let span = prefill.span.as_ref().context("span missing")?;
    device_copy(
        &engine.device.stream,
        crate::backend::gpu::engine::models::qwen::matrix(
            &input,
            &engine.device.stream,
            0,
            rows,
            128,
        )?,
        span.hidden(&span.layout.normalized, 0, rows as u32)?,
    )?;
    let lengths = |cpu: &Cpu| {
        [
            cpu.choices.len(),
            cpu.rows.len(),
            cpu.experts.len(),
            cpu.assignments.len(),
            cpu.disk.len(),
        ]
    };
    let mut populated = [false; 5];
    let mut disk_choices = 0;
    for layer in 0..geometry.layers {
        prefill.ffn(
            &engine.device,
            &mut slots,
            &mut decode,
            layer,
            rows as u32,
            engine.moe_ffn_binding(layer as usize)?,
        )?;
        let expected = reference(
            &oracle,
            &fixture,
            layer,
            4,
            crate::backend::cpu::expert_ffn::Form::Lane16,
            |_| Ok((prefill.plan.cpu().to_vec(), vec![(0..16).collect()])),
        )?;
        let span = prefill.span.as_ref().context("span missing")?;
        let mut actual = vec![bf16::ZERO; rows * 4 * 128];
        // SAFETY: the borrowed span owns all live contribution rows until refill.
        unsafe {
            crate::backend::gpu::copy::dtoh_async(
                &mut actual,
                span.contributions(0, rows as u32)?.ptr,
                engine.device.stream.as_ref(),
            )?;
        }
        engine.device.stream.synchronize()?;
        for (choice, &expert) in expected.ids.iter().enumerate() {
            if prefill.plan.cpu().contains(&(expert as u32))
                && slots.policy.ledger().tier(layer, expert as u32)? == Tier::Disk
            {
                disk_choices += 1;
                ensure!(
                    same_bits(
                        &actual[choice * 128..(choice + 1) * 128],
                        &expected.contributions[choice * 128..(choice + 1) * 128],
                        |x| u32::from(x.to_bits())
                    ),
                    "DEFECT borrowed disk contribution layer={layer} choice={choice}"
                );
            }
        }
        let previous = lengths(&prefill.cpu);
        for (seen, size) in populated.iter_mut().zip(previous) {
            *seen |= size != 0;
        }
        let resident = (0..geometry.experts)
            .map(|expert| Ok(slots.policy.ledger().tier(layer, expert)? == Tier::Gpu))
            .collect::<Result<Vec<_>>>()?;
        let mut gpu_only = SpanPlan::new(
            &geometry,
            slots.catalogue.slot_bytes(),
            capacity.prefill_staging_slots,
            prefill.workers,
        )?;
        gpu_only.update(
            &prefill.counts,
            &resident,
            rows as u32,
            rows as u32,
            &SpanRates {
                service: &prefill.service,
                h2d_bytes_per_second: prefill.h2d_bytes_per_second,
                cpu_row_limit: 0,
            },
        )?;
        ensure!(gpu_only.cpu().is_empty(), "second span retained CPU routes");
        prefill.cpu.prepare(
            &prefill.gpu,
            span,
            &slots,
            layer,
            (&gpu_only, &prefill.counts),
            decode.physical_half,
        )?;
        ensure!(
            lengths(&prefill.cpu) == [0; 5],
            "empty span after {previous:?} retained {:?}",
            lengths(&prefill.cpu)
        );
    }
    ensure!(
        populated == [true; 5],
        "missing live CPU state {populated:?}"
    );
    println!("PASS prefill CPU cohort transition choices/rows/experts/assignments/disk cleared");
    ensure!(
        disk_choices > 0,
        "fixture selected no borrowed disk CPU expert"
    );
    prefill.end(&engine.device, &mut slots)?;
    engine.device.stream.synchronize()?;
    slots.policy.ledger().check()?;
    slots.end_request()?;
    println!(
        "PASS prefill_borrow_disk initial_disk_bytes=0 disk_choices={disk_choices} contribution_bit_mismatches=0 refill=true"
    );
    Ok(())
}

#[test]
#[ignore = "authorized GPU window"]
fn prefill_span_gpu() -> Result<()> {
    gate(
        &[17, 263],
        &[3, 7, 11],
        &[(false, 1), (false, 2), (true, 1), (true, 2)],
        false,
        crate::model_spec::ExpertFormat::Bf16,
    )
}

#[test]
#[ignore = "authorized GPU window"]
fn prefill_borrow_host_gpu() -> Result<()> {
    gate(
        &[17],
        &[3, 7, 11],
        &[(false, 1), (false, 2), (true, 1), (true, 2)],
        true,
        crate::model_spec::ExpertFormat::Bf16,
    )
}

#[test]
#[ignore = "GPU window and FLYINGFISH_RUNTIME_DIR required"]
fn fp8_prefill_residency_gpu() -> Result<()> {
    gate(
        &[17, 263],
        &[3, 7, 11],
        &[(false, 1), (true, 2)],
        false,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )?;
    gate(
        &[17],
        &[3, 7, 11],
        &[(false, 1), (true, 2)],
        true,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )?;
    Ok(())
}

fn reference_order(
    engine: &mut Engine,
    ids: &[u32],
    chunk: usize,
) -> Result<(Vec<bf16>, Vec<f32>)> {
    engine.reset()?;
    engine
        .moe_slots
        .as_mut()
        .context("prefill order reference has no slots")?
        .begin_request(&vec![vec![1.0; 16]; 2])?;
    let mut hidden = Vec::new();
    for values in ids.chunks(chunk) {
        engine.state.set_sequence(
            &engine.device.stream,
            engine.position as u32,
            values.len() as u32,
            engine.workspace_rows as u32,
        )?;
        engine
            .device
            .stream
            .memcpy_htod(values, &mut engine.work.ids.slice_mut(..values.len()))?;
        engine
            .device
            .stream
            .memcpy_htod(&[engine.position as i32], &mut engine.work.position)?;
        engine.forward(
            values.len(),
            false,
            engine.position + values.len() == ids.len(),
            None,
        )?;
        hidden.extend(
            engine
                .device
                .stream
                .clone_dtoh(&engine.work.x.slice(..values.len() * 128))?,
        );
        engine.position += values.len();
    }
    Ok((hidden, engine.decode_logits()?))
}

fn reference_cohorts(
    ids: &[i32],
    layer: u32,
    capacity: &Capacity,
) -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    ensure!(
        !ids.is_empty() && ids.len().is_multiple_of(geometry.top_k as usize),
        "order reference choices={} are not complete top_k={} rows",
        ids.len(),
        geometry.top_k
    );
    let layout = crate::experts::arena::SlotLayout::new(geometry, capacity)?;
    let borrowed = crate::experts::plan::span_borrow_slots(
        &reserves(geometry),
        capacity.slot_bytes(),
        capacity.span_rows,
        capacity.span_rows,
    )?;
    let mut resident = vec![false; geometry.experts as usize];
    for expert in 0..layout.slot_count(layer)? {
        let slot = layout.resident_slot(layer, expert)?.start / layout.slot_bytes();
        resident[expert as usize] = slot < (capacity.slots_total() - borrowed) as usize;
    }
    let mut counts = vec![0; geometry.experts as usize];
    for &expert in ids {
        ensure!(
            (0..geometry.experts as i32).contains(&expert),
            "order reference expert={expert} outside0..{}",
            geometry.experts
        );
        counts[expert as usize] += 1;
    }
    let mut plan = SpanPlan::new(
        &geometry,
        capacity.slot_bytes(),
        capacity.prefill_staging_slots,
        capacity.worker_count,
    )?
    .with_resident_group_size(resident_group_size(geometry, capacity, capacity.wave_rows))?;
    plan.update(
        &counts,
        &resident,
        u32::try_from(ids.len() / geometry.top_k as usize)?,
        capacity
            .wave_rows
            .min((ids.len() / geometry.top_k as usize) as u32),
        &SpanRates {
            service: &tier_service(capacity.worker_count)?,
            h2d_bytes_per_second: 1_000_000_000.0,
            cpu_row_limit: LANE16_ROWS,
        },
    )?;
    let mut cohorts = Vec::new();
    cohorts.extend(plan.resident_cohorts().map(<[u32]>::to_vec));
    cohorts.extend(
        plan.staged()
            .chunks(capacity.prefill_staging_slots as usize)
            .map(<[u32]>::to_vec),
    );
    Ok((plan.cpu().to_vec(), cohorts))
}

fn reference_layer_order(
    engine: &mut Engine,
    ids: &[u32],
    schedule: [usize; 3],
    placement: Option<&Capacity>,
) -> Result<(Vec<bf16>, Vec<f32>)> {
    use crate::backend::Operator as O;
    let [span_rows, chunk, wave] = schedule;
    ensure!(
        span_rows > 0
            && chunk > 0
            && wave > 0
            && chunk <= engine.workspace_rows
            && wave <= engine.workspace_rows,
        "order reference schedule={schedule:?} workspace={}",
        engine.workspace_rows
    );
    engine.reset()?;
    let mut fixture = tier_fixture(3, 8);
    let mut hidden = Vec::new();
    for (span_index, admitted) in ids.chunks(span_rows).enumerate() {
        let start = span_index * span_rows;
        let mut residual = Vec::new();
        for (index, values) in admitted.chunks(chunk).enumerate() {
            let step = engine.moe_wave(start + index * chunk, values.len())?;
            engine
                .device
                .stream
                .memcpy_htod(values, &mut engine.work.ids.slice_mut(..values.len()))?;
            engine.run_operator(O::Embed, 0, step, &mut None)?;
            residual.extend(
                engine
                    .device
                    .stream
                    .clone_dtoh(&engine.work.x.slice(..values.len() * 128))?,
            );
        }
        for layer in 0..engine.model_spec.layers.len() {
            let mut normalized = Vec::new();
            for base in (0..admitted.len()).step_by(chunk) {
                let rows = chunk.min(admitted.len() - base);
                let step = engine.moe_wave(start + base, rows)?;
                engine.select_qwen_positions()?;
                engine.device.stream.memcpy_htod(
                    &residual[base * 128..(base + rows) * 128],
                    &mut engine.work.x.slice_mut(..rows * 128),
                )?;
                engine.qwen_layer_begin(layer, step)?;
                engine.run_operator(O::Norm, layer, step, &mut None)?;
                engine.qwen_mixer(layer, step, &mut None)?;
                engine.run_operator(O::PostNorm, layer, step, &mut None)?;
                residual[base * 128..(base + rows) * 128].copy_from_slice(
                    &engine
                        .device
                        .stream
                        .clone_dtoh(&engine.work.x.slice(..rows * 128))?,
                );
                normalized.extend(
                    engine
                        .device
                        .stream
                        .clone_dtoh(&engine.work.n.slice(..rows * 128))?,
                );
            }
            fixture.x = normalized;
            fixture.dims.rows = admitted.len();
            let ffn = reference(
                engine,
                &fixture,
                layer as u32,
                wave,
                crate::backend::cpu::expert_ffn::Form::Lane16,
                |ids| match placement {
                    Some(capacity) => reference_cohorts(ids, layer as u32, capacity),
                    None => Ok((vec![], vec![(0..16).collect()])),
                },
            )?;
            for base in (0..admitted.len()).step_by(wave) {
                let rows = wave.min(admitted.len() - base);
                let step = engine.moe_wave(start + base, rows)?;
                engine.device.stream.memcpy_htod(
                    &residual[base * 128..(base + rows) * 128],
                    &mut engine.work.x.slice_mut(..rows * 128),
                )?;
                engine.device.stream.memcpy_htod(
                    &ffn.output[base * 128..(base + rows) * 128],
                    &mut engine.work.out.slice_mut(..rows * 128),
                )?;
                unsafe {
                    engine
                        .device
                        .stream
                        .launch_builder(&engine.ops.residual)
                        .arg(&mut engine.work.x)
                        .arg(&engine.work.out)
                        .arg(&((rows * 128) as i32))
                        .launch(flat(rows * 128))?;
                }
                engine.run_operator(O::NextNorm, layer, step, &mut None)?;
                residual[base * 128..(base + rows) * 128].copy_from_slice(
                    &engine
                        .device
                        .stream
                        .clone_dtoh(&engine.work.x.slice(..rows * 128))?,
                );
            }
        }
        for base in (0..admitted.len()).step_by(chunk) {
            let rows = chunk.min(admitted.len() - base);
            let mut step = engine.moe_wave(start + base, rows)?;
            engine.device.stream.memcpy_htod(
                &residual[base * 128..(base + rows) * 128],
                &mut engine.work.x.slice_mut(..rows * 128),
            )?;
            if start + base + rows == ids.len() {
                step.head = Head::Last;
            }
            engine.run_operator(O::Head, 0, step, &mut None)?;
        }
        hidden.extend(residual);
    }
    let logits = engine
        .device
        .stream
        .clone_dtoh(&engine.work.logits.slice(..32))?;
    Ok((hidden, logits.into_iter().map(bf16::to_f32).collect()))
}

#[test]
#[ignore = "authorized GPU window"]
fn prefill_layer_order_gpu() -> Result<()> {
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("prefill order gate runtime missing")?,
    );
    let fixture = tier_fixture(3, 8);
    let ids = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3];
    let mut oracle = Engine::load_moe_test(
        &fixture,
        &runtime.join("order-reference"),
        8,
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    let baseline = reference_order(&mut oracle, &ids, 8)?;
    let repeated = reference_order(&mut oracle, &ids, 8)?;
    ensure!(
        same_bits(&baseline.0, &repeated.0, |x| u32::from(x.to_bits()))
            && same_bits(&baseline.1, &repeated.1, f32::to_bits),
        "Runner FAIL prefill order same-form repeat differs"
    );
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let capacities = [
        capacity(
            geometry,
            17,
            false,
            2,
            false,
            crate::model_spec::ExpertFormat::Bf16,
        )?,
        capacity(
            geometry,
            8,
            false,
            2,
            false,
            crate::model_spec::ExpertFormat::Bf16,
        )?,
    ];
    let mut floor_cases = Vec::new();
    for chunk in [1, 4, 2] {
        let other = reference_order(&mut oracle, &ids, chunk)?;
        let repeat = reference_order(&mut oracle, &ids, chunk)?;
        floor_cases.push((format!("chunk{chunk}"), other, repeat));
    }
    let mut wide = Engine::load_moe_test(
        &fixture,
        &runtime.join("order-reference-wide"),
        16,
        crate::model_spec::ExpertFormat::Bf16,
    )?;
    floor_cases.push((
        "chunk16".into(),
        reference_layer_order(&mut wide, &ids, [16, 16, 4], None)?,
        reference_layer_order(&mut wide, &ids, [16, 16, 4], None)?,
    ));
    for capacity in &capacities {
        for wave in [2, 8] {
            let schedule = [capacity.span_rows as usize, 8, wave];
            floor_cases.push((
                format!("span{}-wave{wave}", capacity.span_rows),
                reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?,
                reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?,
            ));
        }
    }
    let mut floor = [0.0f64; 2];
    for (case, other, repeat) in floor_cases {
        ensure!(
            same_bits(&other.0, &repeat.0, |x| u32::from(x.to_bits()))
                && same_bits(&other.1, &repeat.1, f32::to_bits),
            "Runner FAIL prefill floor reference repeat differs case={case}"
        );
        let (hidden, _) = crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.{case}.hidden"),
            &baseline.0,
            &other.0,
        )?;
        let (logits, _) = crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.{case}.logits"),
            &baseline.1,
            &other.1,
        )?;
        floor[0] = floor[0].max(hidden);
        floor[1] = floor[1].max(logits);
        println!(
            "PASS prefill_order_floor_cell case={case} hidden_max_abs={hidden} logits_max_abs={logits} same_form_bitwise=true ref_outside_NVTX=true"
        );
    }
    println!(
        "PASS prefill_order_reference rows=17 chunks=8,4,1,2,16 waves=4,2,8 reference_cells=8 hidden_floor={} logits_floor={} same_form_bitwise=true",
        floor[0], floor[1]
    );
    let mut identities = Vec::new();
    for capacity in &capacities {
        let schedule = [capacity.span_rows as usize, 8, 4];
        let expected = reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?;
        let repeated = reference_layer_order(&mut oracle, &ids, schedule, Some(capacity))?;
        ensure!(
            same_bits(&expected.0, &repeated.0, |x| u32::from(x.to_bits()))
                && same_bits(&expected.1, &repeated.1, f32::to_bits),
            "Runner FAIL same-order reference repeat differs span_rows={}",
            capacity.span_rows
        );
        crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.repeat.{}.hidden", capacity.span_rows),
            &expected.0,
            &repeated.0,
        )?;
        crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.repeat.{}.logits", capacity.span_rows),
            &expected.1,
            &repeated.1,
        )?;
        println!(
            "PASS prefill_order_identity_reference span_rows={} chunk=8 wave=4 hidden_words={} logits_words={} same_form_bitwise=true ref_outside_NVTX=true",
            capacity.span_rows,
            expected.0.len(),
            expected.1.len()
        );
        identities.push(expected);
    }
    let mut defects = 0;
    for (capacity, identity) in capacities.iter().zip(&identities) {
        let span_rows = capacity.span_rows;
        let mut engine = Engine::load_moe_placed(
            &fixture,
            &runtime.join(format!("order-candidate-{span_rows}")),
            capacity,
            &[vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
            crate::experts::plan::Admission {
                budget_bytes_per_token: 2 * capacity.slot_bytes(),
            },
            2,
            8,
        )?;
        engine.closure.freeze_fixed()?;
        engine.closure.ready(Instant::now())?;
        engine.reset()?;
        let mut hidden = Vec::new();
        {
            let _range = crate::backend::gpu::profile::Range::new(
                cfg!(feature = "cuda"),
                c"engine_moe_layer_order",
            );
            engine.prefill_chunks(&ids, None, 0, |engine, values| {
                hidden.extend(
                    engine
                        .device
                        .stream
                        .clone_dtoh(&engine.work.x.slice(..values.len() * 128))?,
                );
                Ok(())
            })?;
            engine.device.stream.synchronize()?;
        }
        let logits = engine.decode_logits()?;
        crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.identity.{span_rows}.hidden"),
            &identity.0,
            &hidden,
        )?;
        crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.identity.{span_rows}.logits"),
            &identity.1,
            &logits,
        )?;
        let identity_hidden = identity
            .0
            .iter()
            .zip(&hidden)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let identity_logits = identity
            .1
            .iter()
            .zip(&logits)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let identity_pass = identity_hidden == 0 && identity_logits == 0;
        println!(
            "{} prefill_order_identity span_rows={span_rows} chunk=8 wave=4 hidden_bit_mismatches={identity_hidden} logits_bit_mismatches={identity_logits} hidden_words={} logits_words={} ref_outside_NVTX=true",
            if identity_pass { "PASS" } else { "DEFECT" },
            hidden.len(),
            logits.len()
        );
        let (hidden_error, _) = crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.candidate.{span_rows}.hidden"),
            &baseline.0,
            &hidden,
        )?;
        let (logits_error, _) = crate::numerics::verify::max_abs_rmse(
            &format!("moe.prefill.order.candidate.{span_rows}.logits"),
            &baseline.1,
            &logits,
        )?;
        let hidden_bitwise = same_bits(&baseline.0, &hidden, |x| u32::from(x.to_bits()));
        let logits_bitwise = same_bits(&baseline.1, &logits, f32::to_bits);
        let drains = engine
            .moe_prefill
            .as_ref()
            .context("prefill order has no executor")?
            .gpu
            .read_ahead
            .stats[5];
        let spans = ids.len().div_ceil(span_rows as usize);
        let pass = (if floor[0] == 0.0 {
            hidden_bitwise
        } else {
            hidden_error <= floor[0]
        }) && (if floor[1] == 0.0 {
            logits_bitwise
        } else {
            logits_error <= floor[1]
        }) && engine.position == ids.len()
            && engine.committed_prefix_ids == ids
            && engine.pending_token.is_some()
            && drains == spans as u64;
        defects += usize::from(!pass || !identity_pass);
        println!(
            "{} prefill_layer_order rows=17 span_rows={span_rows} spans={spans} last_span_rows={} drains={drains} layers=2 GDN=true attention_d256=true rope_kv=false hidden_max_abs={hidden_error} hidden_floor={} logits_max_abs={logits_error} logits_floor={} hidden_bitwise={hidden_bitwise} logits_bitwise={logits_bitwise} ref_outside_NVTX=true",
            if pass { "PASS" } else { "DEFECT" },
            ids.len() - (spans - 1) * span_rows as usize,
            floor[0],
            floor[1]
        );
    }
    ensure!(
        defects == 0,
        "DEFECT prefill layer order or sequence/drain boundary cells={defects}"
    );
    Ok(())
}

fn fp8_lane16_half_contribution(
    slot: &[u8],
    layout: &crate::experts::catalogue::Fp8Slot,
    hidden_f16: &[bf16],
    routing: f32,
) -> [bf16; 128] {
    use half::f16;
    let dot16 = |codes: &[u8], scale_bytes: &[u8], x: &[f32], row: usize, inner: usize| -> f16 {
        let scale = bf16::from_le_bytes([scale_bytes[2 * row], scale_bytes[2 * row + 1]]).to_f32();
        let mut lanes = [0.0f32; 16];
        for (lane, slot_sum) in lanes.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let mut k = lane;
            while k < inner {
                let w = f16::from_f32(
                    crate::numerics::fp8::decode_e4m3(codes[row * inner + k]) * scale,
                )
                .to_f32();
                sum = x[k].mul_add(w, sum);
                k += 16;
            }
            *slot_sum = sum;
        }
        let mut stride = 1;
        while stride < 16 {
            let mut i = 0;
            while i < 16 {
                lanes[i] += lanes[i + stride];
                i += 2 * stride;
            }
            stride *= 2;
        }
        f16::from_f32(lanes[0])
    };
    let x: Vec<f32> = hidden_f16
        .iter()
        .map(|w| f16::from_bits(w.to_bits()).to_f32())
        .collect();
    let gate_codes = &slot[layout.gate.start as usize..layout.gate.end as usize];
    let gate_scales = &slot[layout.gate_scale.start as usize..layout.gate_scale.end as usize];
    let up_codes = &slot[layout.up.start as usize..layout.up.end as usize];
    let up_scales = &slot[layout.up_scale.start as usize..layout.up_scale.end as usize];
    let down_codes = &slot[layout.down.start as usize..layout.down.end as usize];
    let down_scales = &slot[layout.down_scale.start as usize..layout.down_scale.end as usize];
    let mut act = [0.0f32; 64];
    for (j, slot_act) in act.iter_mut().enumerate() {
        let g = dot16(gate_codes, gate_scales, &x, j, 128).to_f32();
        let u = dot16(up_codes, up_scales, &x, j, 128).to_f32();
        let s = f16::from_f32(g / (1.0 + (-g).exp())).to_f32();
        *slot_act = f16::from_f32(s * u).to_f32();
    }
    let mut out = [bf16::ZERO; 128];
    for (c, slot_out) in out.iter_mut().enumerate() {
        let d = dot16(down_codes, down_scales, &act, c, 64).to_f32();
        *slot_out = bf16::from_bits(f16::from_f32(d * routing).to_bits());
    }
    out
}

#[test]
fn fp8_placement_move_half_floor_and_wrong_expert_control() -> Result<()> {
    use crate::backend::gpu::testing::physical_half;
    use crate::backend::gpu::testing::widen_half;
    let dir = crate::test_support::TempDir::new("sm75_fp8_floor")?;
    let shape = Shape::new(128, 64)?;
    let mut scratch = Scratch::new(&shape);
    let mut floor_abs = 0.0f32;
    let mut floor_rel = 0.0f32;
    let mut min_ctrl_abs = f32::INFINITY;
    let mut min_ctrl_rel = f32::INFINITY;
    let routing = bf16::from_f32(0.5).to_f32();
    let base_fixture = inputs(3, 17, true);
    let catalogue = native_fixture(
        &base_fixture,
        dir.path(),
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )?;
    let slot_layout = catalogue
        .layout()
        .fp8_slot()
        .context("FP8 slot layout missing")?;
    let slot_bytes = catalogue.slot_bytes() as usize;
    let reader = crate::experts::disk::DiskReader::open(&catalogue, dir.path(), 1)?;
    let layer_slots: Vec<Vec<Vec<u8>>> = (0..2u32)
        .map(|layer| {
            (0..16u32)
                .map(|expert| {
                    let slot = reader.read_expert(layer, expert, &catalogue, slot_bytes as u64)?;
                    let values = reader.values(slot)?;
                    Ok(crate::backend::cpu::expert_ffn::native_bytes(&values).to_vec())
                })
                .collect::<Result<_>>()
        })
        .collect::<Result<_>>()?;
    for variant in [3u32, 7, 11] {
        let fixture = inputs(variant, 17, true);
        for (layer, slots) in layer_slots.iter().enumerate() {
            let _ = layer;
            for row in [0usize, 10, 14, 16] {
                let packed_row: Vec<bf16> = fixture.x[row * 128..(row + 1) * 128]
                    .iter()
                    .map(|w| physical_half(w.to_f32(), true))
                    .collect();
                let cpu_row: Vec<bf16> = packed_row
                    .iter()
                    .map(|&w| bf16::from_f32(widen_half(w, true)))
                    .collect();
                for expert in 0..16usize {
                    let gpu_half = fp8_lane16_half_contribution(
                        &slots[expert],
                        slot_layout,
                        &packed_row,
                        routing,
                    );
                    let mut cpu_out = [bf16::ZERO; 128];
                    fp8_contribution(
                        Isa::detect(),
                        Fp8Contribution {
                            form: crate::backend::cpu::expert_ffn::Form::Lane16,
                            shape: &shape,
                            slot: &slots[expert],
                            slot_layout,
                            hidden: &cpu_row,
                            routing,
                            rounding: crate::model_spec::SwigluRounding::Twice,
                            limit: 0.0,
                            routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                        },
                        &mut cpu_out,
                        &mut scratch,
                    )?;
                    for word in &mut cpu_out {
                        *word = physical_half(word.to_f32(), true);
                    }
                    let (a, r) = placement_move_half_error(&cpu_out, &gpu_half);
                    floor_abs = floor_abs.max(a);
                    floor_rel = floor_rel.max(r);
                    let wrong = fp8_lane16_half_contribution(
                        &slots[(expert + 1) % 16],
                        slot_layout,
                        &packed_row,
                        routing,
                    );
                    let (ca, cr) = placement_move_half_error(&cpu_out, &wrong);
                    min_ctrl_abs = min_ctrl_abs.min(ca);
                    min_ctrl_rel = min_ctrl_rel.min(cr);
                }
            }
        }
    }
    println!(
        "FP8_PLACEMENT_HALF_FLOOR floor_abs={floor_abs:.3e} floor_rel={floor_rel:.3e} min_ctrl_abs={min_ctrl_abs:.3e} min_ctrl_rel={min_ctrl_rel:.3e} frozen_abs={PLACEMENT_HALF_MAX_ABS:.3e} frozen_rel={PLACEMENT_HALF_MAX_REL:.3e}"
    );
    ensure!(
        floor_abs <= PLACEMENT_HALF_MAX_ABS && floor_rel <= PLACEMENT_HALF_MAX_REL,
        "FP8 half floor ({floor_abs:.3e}, {floor_rel:.3e}) exceeds frozen ({PLACEMENT_HALF_MAX_ABS:.3e}, {PLACEMENT_HALF_MAX_REL:.3e})"
    );
    ensure!(
        min_ctrl_abs > PLACEMENT_HALF_MAX_ABS || min_ctrl_rel > PLACEMENT_HALF_MAX_REL,
        "wrong-expert control ({min_ctrl_abs:.3e}, {min_ctrl_rel:.3e}) fell inside frozen tolerance"
    );
    Ok(())
}
