use super::*;
use crate::backend::gpu::ops::moe::reference::MoeDims;
use crate::backend::gpu::ops::moe::reference::MoeFixture;
use crate::backend::gpu::ops::moe::reference::fixture;
use crate::experts::plan::Capacity;
use crate::format::checkpoint::TensorEntry;
use crate::media::vision_input::ImageGrid;
use crate::media::vision_input::MultimodalInput;
use safetensors::{Dtype, SafeTensors};

#[test]
fn resident_routed_wave_preserves_slots_and_shared_rows() -> Result<()> {
    use crate::experts::{catalogue::ExpertLayout, plan::equal_slots};
    use crate::model_spec::ExpertFormat;
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let geometry = ExpertGeometry::from_model(&model)?;
    let shared = (
        model
            .moe
            .context("MiniCPM MoE geometry missing")?
            .shared_intermediate,
        model.routed_weight_boundary(),
    );
    assert_eq!(shared.0, geometry.intermediate);
    assert_eq!(
        (geometry.experts, geometry.top_k, geometry.hidden),
        (256, 8, 2048)
    );
    let layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    use crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes;
    use crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary;
    for rows in [16, 2048] {
        assert_eq!(
            prefill_scratch_bytes(rows, 16640, 8, 256, 2048, 512, layout.fp8_slot())?,
            prefill_scratch_bytes_mixed_with_boundary(
                rows,
                16640,
                8,
                256,
                2048,
                (512, shared.0 as usize),
                (layout.fp8_slot(), shared.1),
            )?,
        );
    }
    let resident_bytes = layout.slot_bytes() * 10240;
    // Each route adds a 4-byte index and two 2,048-word half rows at the live peak.
    let routed_extra = (2048 - 16) * 8 * (4 + 2 * 2048 + 2 * 2048);
    let mut capacity = Capacity {
        layout,
        span_rows: 16640,
        wave_rows: 16,
        device_expert_bytes: resident_bytes + routed_extra,
        peer_expert_bytes: 0,
        gpu0_layers: 40,
        host_expert_bytes: 1 << 30,
        slots_per_layer: vec![256; 40],
        host_blocks: 218,
        spare_blocks: 0,
        disk_bytes: 0,
        worker_count: 16,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    for (span_rows, workspace_rows) in [(4352, 4096), (16640, 16384)] {
        capacity.span_rows = span_rows;
        let (rows, extra) = routed_wave_rows(geometry, &capacity, workspace_rows, shared)?;
        assert_eq!((rows, extra), (2048, routed_extra));
        assert_eq!(capacity.device_expert_bytes - extra, resident_bytes);
        assert_eq!(capacity.wave_rows, 16);
        assert_eq!(capacity.slots_per_layer, vec![256; 40]);
    }
    for boundary in [
        crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    ] {
        // The shared phase uses three intermediate half rows, the output row and one scale.
        let wide_shared_extra = (2048 - 16) * (8 * 4 + 2 * (3 * 16384 + 2048 + 1)) - 224;
        for (shared_inter, expected) in [(1024, routed_extra), (16384, wide_shared_extra)] {
            let mixed_scratch = |rows| {
                prefill_scratch_bytes_mixed_with_boundary(
                    rows,
                    16640,
                    8,
                    256,
                    2048,
                    (512, shared_inter as usize),
                    (capacity.layout.fp8_slot(), boundary),
                )
            };
            let extra = mixed_scratch(2048)? - mixed_scratch(16)?;
            assert_eq!(extra, expected);
            capacity.device_expert_bytes = resident_bytes + extra;
            assert_eq!(
                routed_wave_rows(geometry, &capacity, 16384, (shared_inter, boundary))?,
                (2048, extra),
            );
        }
    }
    capacity.device_expert_bytes = resident_bytes + routed_extra;
    capacity.device_expert_bytes -= 1;
    let (rows, extra) = routed_wave_rows(geometry, &capacity, 16384, shared)?;
    assert_eq!(rows, 2047);
    assert!(capacity.device_expert_bytes - extra >= resident_bytes);
    capacity.device_expert_bytes = resident_bytes;
    assert_eq!(
        routed_wave_rows(geometry, &capacity, 16384, shared)?,
        (16, 0)
    );
    capacity.device_expert_bytes = resident_bytes - 1;
    assert!(routed_wave_rows(geometry, &capacity, 16384, shared).is_err());
    capacity.device_expert_bytes = resident_bytes + (1 << 30);
    assert!(
        routed_wave_rows(
            ExpertGeometry {
                top_k: 0,
                ..geometry
            },
            &capacity,
            16384,
            shared
        )
        .is_err()
    );
    assert_eq!(
        routed_wave_rows(
            ExpertGeometry {
                top_k: 3,
                ..geometry
            },
            &capacity,
            16384,
            shared
        )?
        .0,
        5456
    );
    assert_eq!(routed_wave_rows(geometry, &capacity, 1024, shared)?.0, 1024);
    capacity.span_rows = 1023;
    assert_eq!(routed_wave_rows(geometry, &capacity, 4096, shared)?.0, 1023);
    capacity.span_rows = 16640;
    capacity.wave_rows = 4096;
    assert_eq!(
        routed_wave_rows(geometry, &capacity, 16384, shared)?,
        (4096, 0)
    );
    assert!(routed_wave_rows(geometry, &capacity, 2048, shared).is_err());
    capacity.wave_rows = 256;
    for (format, span, workspace, slots, host, spare) in [
        (ExpertFormat::Fp8W8a16, 2144, 2048, 4889, 10240, 0),
        (ExpertFormat::Fp8W8a16, 16352, 8192, 4550, 10240, 0),
        (ExpertFormat::Bf16, 2144, 2048, 2411, 7844, 14),
        (ExpertFormat::Bf16, 16352, 8192, 2246, 8101, 14),
    ] {
        capacity.layout = ExpertLayout::new(format, &geometry)?;
        capacity.span_rows = span;
        capacity.slots_per_layer = equal_slots(slots, geometry.layers)?;
        capacity.device_expert_bytes = slots * capacity.slot_bytes();
        capacity.host_blocks = host;
        capacity.spare_blocks = spare;
        assert_eq!(
            routed_wave_rows(geometry, &capacity, workspace, shared)?,
            (256, 0)
        );
        println!(
            "PASS routed_wave_partial_replay format={format:?} span={span} workspace={workspace} slots={slots} shared_rows=256 routed_rows=256 extra_bytes=0"
        );
    }
    capacity.slots_per_layer = vec![256; 40];
    let bf16_resident = 10240 * capacity.slot_bytes();
    let bf16_scratch = |rows: usize, boundary| {
        prefill_scratch_bytes_mixed_with_boundary(
            rows,
            16352,
            8,
            256,
            2048,
            (512, shared.0 as usize),
            (None, boundary),
        )
    };
    let bf16_after = bf16_scratch(2048, crate::model_spec::RoutedWeightBoundary::AfterDownBf16)?
        - bf16_scratch(256, crate::model_spec::RoutedWeightBoundary::AfterDownBf16)?;
    let bf16_before = bf16_scratch(
        2048,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    )? - bf16_scratch(
        256,
        crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
    )?;
    assert!(bf16_before > bf16_after);
    for (boundary, bf16_extra) in [
        (
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            bf16_after,
        ),
        (
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            bf16_before,
        ),
    ] {
        capacity.device_expert_bytes = bf16_resident + bf16_extra;
        assert_eq!(
            routed_wave_rows(geometry, &capacity, 8192, (shared.0, boundary))?,
            (2048, bf16_extra)
        );
        capacity.device_expert_bytes = bf16_resident + bf16_extra - 1;
        assert_eq!(
            routed_wave_rows(geometry, &capacity, 8192, (shared.0, boundary))?.0,
            2047
        );
    }
    capacity.device_expert_bytes = bf16_resident + bf16_after;
    assert!(
        routed_wave_rows(
            geometry,
            &capacity,
            8192,
            (
                shared.0,
                crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            )
        )?
        .0 < 2048
    );
    capacity.slots_per_layer = equal_slots(10239, 40)?;
    capacity.device_expert_bytes = bf16_resident + (1 << 30);
    assert_eq!(
        routed_wave_rows(geometry, &capacity, 8192, shared)?,
        (256, 0)
    );
    capacity.slots_per_layer = vec![256; 40];
    capacity.gpu0_layers = 20;
    capacity.device_expert_bytes = 20 * 256 * capacity.slot_bytes() + (1 << 30);
    assert_eq!(
        routed_wave_rows(geometry, &capacity, 8192, shared)?,
        (256, 0)
    );
    capacity.gpu0_layers = 40;
    capacity.layout = ExpertLayout::new(
        ExpertFormat::Fp4E2m1Block {
            block: [1, 32],
            scale_dtype: Dtype::F8_E8M0,
        },
        &geometry,
    )?;
    capacity.device_expert_bytes = 10240 * capacity.slot_bytes() + (1 << 30);
    assert_eq!(
        routed_wave_rows(geometry, &capacity, 8192, shared)?,
        (256, 0)
    );
    capacity.layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    capacity.gpu0_layers = 20;
    capacity.device_expert_bytes = 20 * 256 * capacity.slot_bytes();
    capacity.peer_expert_bytes = 20 * 256 * capacity.slot_bytes();
    assert_eq!(
        routed_wave_rows(geometry, &capacity, 8192, shared)?,
        (256, 0)
    );
    capacity.span_rows = 1312;
    capacity.wave_rows = 16;
    capacity.gpu0_layers = 21;
    let mut split_slots = vec![188; 21];
    split_slots.extend(std::iter::repeat_n(256, 19));
    capacity.slots_per_layer = split_slots;
    capacity.device_expert_bytes = 21 * 188 * capacity.slot_bytes();
    let peer_base = 19 * 256 * capacity.slot_bytes();
    capacity.peer_expert_bytes = peer_base;
    assert_eq!(peer_routed_wave_rows(geometry, &capacity, shared)?, (16, 0));
    let fp8 = capacity
        .layout
        .fp8_slot()
        .context("FP8 slot missing")?
        .clone();
    let peer_baseline = u64::try_from(residency::peer_prefill_bytes(
        geometry,
        1312,
        16,
        shared,
        Some(&fp8),
    )?)?;
    let peer_full = u64::try_from(residency::peer_prefill_bytes(
        geometry,
        1312,
        1312,
        shared,
        Some(&fp8),
    )?)?;
    let peer_extra = peer_full - peer_baseline;
    capacity.peer_expert_bytes = peer_base + peer_extra;
    assert_eq!(
        peer_routed_wave_rows(geometry, &capacity, shared)?,
        (1312, peer_extra)
    );
    capacity.peer_expert_bytes = peer_base + peer_extra - 1;
    assert_eq!(peer_routed_wave_rows(geometry, &capacity, shared)?.0, 1311);
    capacity.peer_expert_bytes = peer_base + 200_828_000;
    let (a4000_peer_wave, a4000_peer_extra) = peer_routed_wave_rows(geometry, &capacity, shared)?;
    assert!(a4000_peer_wave > 600 && a4000_peer_extra <= 200_828_000);
    capacity.gpu0_layers = 40;
    capacity.slots_per_layer = vec![256; 40];
    assert_eq!(peer_routed_wave_rows(geometry, &capacity, shared)?, (16, 0));
    println!(
        "PASS routed_wave_full_resident target_rows=2048 shared_rows=16 extra_bytes=197676800 exact_budget=true boundary_minus_one_rows=2047 fp4_unchanged=true peer_wave={a4000_peer_wave}"
    );
    Ok(())
}

#[test]
fn peer_send_layout_packs_in_place_aligned_without_overlap() -> Result<()> {
    for (hidden, top_k, exact_gap_free) in
        [(2048usize, 8usize, true), (128, 4, true), (128, 2, false)]
    {
        let max_tail = PeerSendLayout::tail_bf16_elems(16, hidden, top_k)?;
        let workspace_bytes = (16 * hidden + max_tail) * size_of::<bf16>();
        for rows in 1..=16usize {
            let layout = PeerSendLayout::for_rows(rows, hidden, top_k)?;
            let x_bytes = rows * hidden * size_of::<bf16>();
            assert_eq!(layout.ids_off, x_bytes);
            assert_eq!(layout.ids_off % 16, 0);
            assert_eq!(layout.weights_off % 16, 0);
            assert!(layout.ids_off + layout.ids_bytes <= layout.weights_off);
            assert_eq!(layout.send_bytes, layout.weights_off + layout.weights_bytes);
            assert!(layout.send_bytes <= workspace_bytes);
            if exact_gap_free {
                assert_eq!(layout.weights_off, layout.ids_off + layout.ids_bytes);
                assert_eq!(layout.send_bytes, rows * (hidden * 2 + top_k * 6));
            }
        }
    }
    assert_eq!(PeerSendLayout::for_rows(1, 2048, 8)?.send_bytes, 4_144);
    assert_eq!(PeerSendLayout::for_rows(9, 2048, 8)?.send_bytes, 37_296);
    assert!(PeerSendLayout::for_rows(0, 2048, 8).is_err());
    assert!(PeerSendLayout::for_rows(1, 4, 8).is_err());
    Ok(())
}

#[test]
fn decode_phase_reset_recovers_after_completion_errors() -> Result<()> {
    let mut phase = DecodePhase::default();
    for rows in [1, 8, 16] {
        phase.begin(rows, 0x1000, 0x2000)?;
        assert!(phase.begin(rows, 0x1000, 0x2000).is_err());
        assert!(phase.check(0x3000, 0x2000).is_err());
        assert!(phase.check(0x1000, 0x4000).is_err());
        phase.check(0x1000, 0x2000)?;
        phase.reset();
        phase.begin(rows, 0x5000, 0x6000)?;
        phase.check(0x5000, 0x6000)?;
        assert_eq!(phase.rows, rows);
        phase.finish()?;
        assert!(phase.finish().is_err());
    }
    Ok(())
}

#[test]
fn expert_host_reserve_keeps_span_independent_of_cpu_ceiling() -> Result<()> {
    use crate::experts::{
        catalogue::ExpertLayout,
        plan::{PlanInputs, Reserves, ServiceCell, ServiceTable, SpanCandidate, select_span},
    };
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 16,
        hidden: 32,
        intermediate: 64,
        top_k: 2,
    };
    let layout = ExpertLayout::new(crate::model_spec::ExpertFormat::Bf16, &geometry)?;
    let slot = layout.slot_bytes();
    let service = ServiceTable::new(
        "fixture",
        [(1u32, 1u32), (1, 2), (64, 1), (64, 2)]
            .into_iter()
            .map(|(rows, experts)| ServiceCell {
                workers: 2,
                rows,
                experts,
                seconds: f64::from(rows * experts) * 0.00002,
            })
            .collect(),
    )?;
    let mut admitted = Vec::new();
    for measured in [15, 16] {
        let h2d = slot as f64 / ((f64::from(measured) + 0.5) * 0.00002);
        let candidates = [32, 256]
            .map(|span_rows| {
                let cpu = residency::cpu_bound(geometry, slot, span_rows, &service, h2d)?;
                assert_eq!(cpu.3, measured);
                Ok(SpanCandidate {
                    span_rows,
                    wave_rows: 1,
                    reserves: Reserves {
                        device_fixed_bytes: 0,
                        host_fixed_bytes: host_workspace(geometry, span_rows, 2, 1)?,
                        residual_row_bytes: 64,
                        normalized_row_bytes: 64,
                        contribution_row_bytes: 128,
                        done_row_bytes: 8,
                        route_row_bytes: 36,
                        prefill_staging_slots: 1,
                        disk_ring_slots: 0,
                    },
                })
            })
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let inputs = PlanInputs {
            geometry,
            layout: layout.clone(),
            device_free_bytes: slot * 16,
            host_available_bytes: 439_520,
            h2d_bytes_per_second: h2d,
            d2h_bytes_per_second: h2d,
            copy_engines: 1,
            disk_readers: 1,
            host_registration_bytes: 0,
            service: &service,
            reserves: &candidates[0].reserves,
            span_rows: 256,
            wave_rows: 1,
        };
        let (_, capacity) = select_span(&inputs, 1, 256, &candidates)?;
        println!(
            "expert_host_reserve measured_cpu_ceiling={measured} admitted_span={} large_span_host_bytes={}",
            capacity.span_rows, candidates[1].reserves.host_fixed_bytes
        );
        admitted.push(capacity.span_rows);
    }
    assert_eq!(admitted, [32, 32]);
    let extra = |rows| -> Result<usize> {
        Ok(decode_device_bytes(geometry, geometry.intermediate, rows)?
            - decode_device_bytes(geometry, geometry.intermediate, 1)?)
    };
    let total = 24usize << 30;
    let mut request = crate::generate::prefill::WorkspaceRequest {
        capacity: 16,
        requested: Some(16),
        free_after_resident: total / 16 + 16 * 64 + extra(8)?,
        total,
        alignment: 1,
        row_bytes: 64,
        fixed_transient_bytes: extra(8)?,
    };
    assert!(crate::generate::prefill::WorkspaceBudget::new(request, |_| Ok(0), Ok).is_ok());
    request.fixed_transient_bytes = extra(16)?;
    assert!(crate::generate::prefill::WorkspaceBudget::new(request, |_| Ok(0), Ok).is_err());
    assert!(decode_device_bytes(geometry, geometry.intermediate, 17).is_err());
    assert_eq!(extra(1)?, 0);
    // Each row includes a 4-byte router completion counter.
    let row =
        extra(2)? - (decode_scratch_bytes(2, 2, 64) - decode_scratch_bytes(1, 2, 64)) as usize;
    assert_eq!(row, (32 * 2 + 26) * 2 + 32 * 2 + 4 + 16 * 2);
    println!(
        "PASS expert_decode_row_reserve rows=1,8,16 extra8={} extra16={} legacy8_control=admitted full16=rejected",
        extra(8)?,
        extra(16)?
    );
    Ok(())
}

#[test]
fn expert_host_profile_obeys_the_current_cgroup_limit() -> Result<()> {
    use crate::experts::{
        catalogue::ExpertLayout,
        plan::{PlanInputs, Reserves, ServiceCell, ServiceTable, capacity},
    };
    let available = super::host_memory(Path::new("/"))?;
    ensure!(available > 0, "invalid expert host memory profile");
    let root = std::env::temp_dir().join(format!(
        "flyingfish-host-memory-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let write = |path: &str, value: &str| -> Result<()> {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().context("fixture parent missing")?)?;
            Ok(std::fs::write(path, value)?)
        };
        let placement = |available| -> Result<Vec<_>> {
            let model = crate::model_spec::ModelSpec::minicpm(
                &serde_json::from_str(include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/data/minicpm-config.json"
                )))?,
                &serde_json::json!({"eos_token_id": [248044, 248046]}),
            )?;
            let geometry = ExpertGeometry::from_model(&model)?;
            let service = ServiceTable::new(
                "fixture",
                vec![
                    ServiceCell {
                        workers: 2,
                        rows: 1,
                        experts: 1,
                        seconds: 0.001,
                    },
                    ServiceCell {
                        workers: 2,
                        rows: 1,
                        experts: 2,
                        seconds: 0.002,
                    },
                    ServiceCell {
                        workers: 2,
                        rows: 1,
                        experts: 8,
                        seconds: 0.008,
                    },
                ],
            )?;
            let reserves = Reserves {
                device_fixed_bytes: 0,
                host_fixed_bytes: 0,
                residual_row_bytes: 0,
                normalized_row_bytes: 0,
                contribution_row_bytes: 0,
                done_row_bytes: 0,
                route_row_bytes: 0,
                prefill_staging_slots: 1,
                disk_ring_slots: 1,
            };
            [
                crate::model_spec::ExpertFormat::Bf16,
                crate::model_spec::ExpertFormat::Fp8W8a16,
            ]
            .into_iter()
            .map(|format| {
                let inputs = PlanInputs {
                    geometry,
                    layout: ExpertLayout::new(format, &geometry)?,
                    device_free_bytes: 12 << 30,
                    host_available_bytes: available,
                    h2d_bytes_per_second: 1e9,
                    d2h_bytes_per_second: 1e9,
                    copy_engines: 1,
                    disk_readers: 1,
                    host_registration_bytes: 0,
                    service: &service,
                    reserves: &reserves,
                    span_rows: 1,
                    wave_rows: 1,
                };
                let plan = capacity(&inputs, 1)?;
                Ok((plan.slots_per_layer, plan.host_blocks, plan.disk_bytes))
            })
            .collect()
        };
        let expected_placement = placement(5 << 30)?;
        write("proc/meminfo", "MemAvailable: 16777216 kB\n")?;
        write(
            "proc/self/limits",
            "Max resident set unlimited unlimited bytes\n",
        )?;
        let mounts = "1 0 0:1 / /other rw - cgroup none rw,cpuset\n2 0 0:2 /pod /controllers/memory\\040bank rw - cgroup none rw,cpu,memory\n3 0 0:3 / /sys/fs/cgroup rw - cgroup2 none rw\n";
        write("proc/self/mountinfo", mounts)?;
        write(
            "proc/self/cgroup",
            "2:cpuset:/other\n5:cpu,memory:/pod/job/leaf\n",
        )?;
        for (path, limit) in [
            ("controllers/memory bank/job", "6442450944\n"),
            ("controllers/memory bank/job/leaf", "8589934592\n"),
        ] {
            write(&format!("{path}/memory.limit_in_bytes"), limit)?;
            write(&format!("{path}/memory.usage_in_bytes"), "1073741824\n")?;
            write(
                &format!("{path}/memory.stat"),
                "total_active_file 0\ntotal_inactive_file 0\n",
            )?;
        }
        ensure!(
            super::host_memory(&root)? == 5 << 30,
            "v1 ancestor headroom did not bind"
        );
        println!(
            "PASS host_memory_fixture v1 ancestor_available_bytes={}",
            5u64 << 30
        );
        for (active, inactive) in [(0u64, 1u64 << 30), (2 << 30, 1 << 30), (3 << 30, 0), (0, 0)] {
            let cache = active + inactive;
            for path in [
                "controllers/memory bank/job",
                "controllers/memory bank/job/leaf",
            ] {
                write(
                    &format!("{path}/memory.usage_in_bytes"),
                    &format!("{}\n", (1 << 30) + cache),
                )?;
                write(
                    &format!("{path}/memory.stat"),
                    &format!("total_active_file {active}\ntotal_inactive_file {inactive}\n"),
                )?;
            }
            let available = super::host_memory(&root)?;
            ensure!(available == 5 << 30, "v1 cache changed headroom");
            ensure!(
                placement(available)? == expected_placement,
                "v1 cache changed placement"
            );
        }
        for path in [
            "controllers/memory bank/job",
            "controllers/memory bank/job/leaf",
        ] {
            write(
                &format!("{path}/memory.limit_in_bytes"),
                "9223372036854771712\n",
            )?;
        }
        ensure!(
            super::host_memory(&root)? == 16 << 30,
            "v1 unlimited bound MemAvailable"
        );
        write(
            "proc/self/cgroup",
            "0::/unified\n5:cpu,memory:/pod/job/leaf\n",
        )?;
        ensure!(
            super::host_memory(&root)? == 16 << 30,
            "hybrid memory controller was not selected"
        );
        write("proc/self/cgroup", "0::/job/leaf\n")?;
        for (path, limit) in [
            ("sys/fs/cgroup/job", "6442450944\n"),
            ("sys/fs/cgroup/job/leaf", "8589934592\n"),
        ] {
            write(&format!("{path}/memory.max"), limit)?;
            write(&format!("{path}/memory.current"), "1073741824\n")?;
            write(
                &format!("{path}/memory.stat"),
                "file 0\nshmem 0\ninactive_file 0\n",
            )?;
        }
        ensure!(
            super::host_memory(&root)? == 5 << 30,
            "v2 ancestor headroom did not bind"
        );
        for (cache, inactive) in [(1u64 << 30, 1 << 30), (3 << 30, 1 << 30), (0, 0)] {
            for path in ["sys/fs/cgroup/job", "sys/fs/cgroup/job/leaf"] {
                write(
                    &format!("{path}/memory.current"),
                    &format!("{}\n", (1 << 30) + cache),
                )?;
                write(
                    &format!("{path}/memory.stat"),
                    &format!("file {cache}\nshmem 0\ninactive_file {inactive}\n"),
                )?;
            }
            let available = super::host_memory(&root)?;
            ensure!(available == 5 << 30, "v2 cache changed headroom");
            ensure!(
                placement(available)? == expected_placement,
                "v2 cache changed placement"
            );
        }
        write("sys/fs/cgroup/job/memory.current", "3221225472\n")?;
        write(
            "sys/fs/cgroup/job/memory.stat",
            "file 3221225472\nshmem 1073741824\ninactive_file 1073741824\n",
        )?;
        ensure!(
            super::host_memory(&root)? == 5 << 30,
            "shared memory was reclaimed"
        );
        write("sys/fs/cgroup/job/memory.stat", "file 0\n")?;
        ensure!(
            super::host_memory(&root).is_err(),
            "missing shared-memory counter admitted"
        );
        write("sys/fs/cgroup/job/memory.stat", "file invalid\nshmem 0\n")?;
        ensure!(
            super::host_memory(&root).is_err(),
            "invalid file counter admitted"
        );
        for path in ["sys/fs/cgroup/job", "sys/fs/cgroup/job/leaf"] {
            write(&format!("{path}/memory.max"), "max\n")?;
        }
        ensure!(
            super::host_memory(&root)? == 16 << 30,
            "v2 unlimited bound MemAvailable"
        );
        write(
            "proc/self/limits",
            "Max resident set 6442450944 unlimited bytes\n",
        )?;
        write("proc/self/status", "VmRSS: 1048576 kB\n")?;
        ensure!(
            super::host_memory(&root)? == 5 << 30,
            "process resident limit did not bind"
        );
        ensure!(
            placement(super::host_memory(&root)?)? == expected_placement,
            "process resident limit changed placement for equal headroom"
        );
        write("proc/self/status", "VmRSS: 7340032 kB\n")?;
        ensure!(
            super::host_memory(&root)? == 0,
            "exhausted RSS limit admitted"
        );
        write("proc/self/status", "VmRSS: invalid kB\n")?;
        ensure!(super::host_memory(&root).is_err(), "invalid RSS admitted");
        write("proc/meminfo", "MemAvailable: 886853164 kB\n")?;
        write("sys/fs/cgroup/job/memory.max", "128849018880\n")?;
        write("sys/fs/cgroup/job/memory.current", "107595685888\n")?;
        write(
            "sys/fs/cgroup/job/memory.stat",
            "file 106297856000\nshmem 8192\n",
        )?;
        write("proc/self/status", "VmRSS: 1973172 kB\n")?;
        let model = crate::model_spec::ModelSpec::glm5_next(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/glm53-flash-config.json"
            )))?,
            &serde_json::Value::Null,
        )?;
        let geometry = ExpertGeometry::from_model(&model)?;
        let layout = ExpertLayout::new(
            model.expert_format.context("GLM format missing")?,
            &geometry,
        )?;
        let slot = layout.slot_bytes();
        ensure!(slot == 25_171_968, "GLM native slot extent changed");
        for limit in [42_949_672_960u64, 40] {
            write(
                "proc/self/limits",
                &format!("Max resident set {limit} {limit} bytes\n"),
            )?;
            let host = super::host_memory(&root)?;
            let host_bytes = host - host / 16;
            let capacity = crate::experts::plan::staging_capacity(
                geometry,
                layout.clone(),
                8,
                79_600_893_952,
                host_bytes,
                2,
            );
            if limit == 40 {
                ensure!(host == 0, "exhausted 40-byte RSS limit admitted");
                let error = capacity.expect_err("40-byte RSS limit admitted staging");
                ensure!(
                    error
                        .to_string()
                        .ends_with("host_bytes=0 slot=25171968 copies=2 required=151031808"),
                    "native staging failure omits budget operands: {error}"
                );
            } else {
                ensure!(host == 40_929_144_832, "GLM process headroom changed");
                ensure!(host_bytes == 38_371_073_280, "GLM host reserve changed");
                let (capacity, _) = capacity?;
                ensure!(
                    u64::from(capacity.host_blocks + capacity.spare_blocks + 6) * slot
                        <= host_bytes,
                    "GLM host allocation exceeds retained headroom"
                );
            }
        }
        println!(
            "PASS glm_host_staging rss_bytes=42949672960 sampled_rss_bytes=2020528128 host_bytes=38371073280 slot=25171968 copies=2 required=151031808 malformed_rss_bytes=40 rejected=true"
        );
        write(
            "proc/self/limits",
            "Max resident set unlimited unlimited bytes\n",
        )?;
        write("proc/self/cgroup", "2:cpuset:/other\n")?;
        ensure!(
            super::host_memory(&root).is_err(),
            "missing memory hierarchy admitted"
        );
        #[cfg(feature = "cuda")]
        {
            use crate::backend::setup::memory_available;
            let principal = format!("/user.slice/user-{}.slice", unsafe { libc::geteuid() });
            let slice = format!("sys/fs/cgroup{principal}");
            write("proc/self/cgroup", &format!("0::{principal}/job\n"))?;
            write(
                "proc/self/mountinfo",
                "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
            )?;
            write(
                "proc/self/limits",
                "Max resident set unlimited unlimited bytes\n",
            )?;
            write(
                "proc/meminfo",
                "MemAvailable: 32 kB\nKReclaimable: 10 kB\nSReclaimable: 2 kB\n",
            )?;
            write(
                "proc/driver/nvidia/params",
                "EnableSystemMemoryPools: 529\n",
            )?;
            let stat = "file 3000\nshmem 1000\nkernel 12000\nslab 2000\npagetables 1000\nsec_pagetables 500\nkernel_stack 500\npercpu 1000\nvmalloc 500\nsock 500\n";
            for scope in [&slice, &format!("{slice}/job")] {
                write(&format!("{scope}/memory.max"), "30000")?;
                write(&format!("{scope}/memory.high"), "18000")?;
                write(&format!("{scope}/memory.current"), "15000")?;
                write(&format!("{scope}/memory.stat"), stat)?;
            }
            // 6,000 eligible bytes at 93%, counted once across overlapping limits.
            assert_eq!(memory_available(&root, true)?, (5000, 5580));
            assert_eq!(memory_available(&root, false)?, (5000, 0));
            write(&format!("{slice}/job/memory.high"), "12000")?;
            assert_eq!(memory_available(&root, true)?, (0, 4580));
            write(
                "proc/meminfo",
                "MemAvailable: 32 kB\nKReclaimable: 3 kB\nSReclaimable: 2 kB\n",
            )?;
            assert_eq!(memory_available(&root, true)?, (0, 0));
            write(&format!("{slice}/job/memory.high"), "18000")?;
            assert_eq!(memory_available(&root, true)?, (5000, 952));
            for (bad, key) in [
                (stat.replace("sock 500\n", ""), "sock"),
                (stat.replace("percpu 1000", "percpu bad"), "percpu"),
            ] {
                write(&format!("{slice}/job/memory.stat"), &bad)?;
                assert!(
                    memory_available(&root, true)
                        .unwrap_err()
                        .to_string()
                        .contains(key)
                );
            }
        }
        println!(
            "PASS host_memory_fixtures v1_finite=true v1_unlimited=true hybrid=true v2_finite=true v2_unlimited=true rss_finite=true rss_exhausted=true cache_independent_placement=true shmem_retained=true malformed_stats_rejected=true missing_controller_rejected=true"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn expert_host_profile_reads_the_mounted_cgroup2_controller() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-host-memory-cgroup2-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let write = |path: &str, value: &str| -> Result<()> {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().context("fixture parent missing")?)?;
            Ok(std::fs::write(path, value)?)
        };
        write("proc/meminfo", "MemAvailable: 67108864 kB\n")?;
        write(
            "proc/self/limits",
            "Max resident set unlimited unlimited bytes\n",
        )?;
        write(
            "proc/self/mountinfo",
            "1077 1076 0:27 / /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw,nsdelegate,memory_recursiveprot\n1088 1082 0:27 /../../jupyter-children /var/colab/cgroup/jupyter-children ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup2 rw,nsdelegate,memory_recursiveprot\n",
        )?;
        write("proc/self/cgroup", "0::/../../jupyter-children/leaf\n")?;
        write("sys/fs/cgroup/memory.max", "1048576\n")?;
        write("sys/fs/cgroup/memory.current", "0\n")?;
        write("sys/fs/cgroup/memory.stat", "file 0\nshmem 0\n")?;
        write(
            "var/colab/cgroup/jupyter-children/leaf/memory.max",
            "107374182400\n",
        )?;
        write(
            "var/colab/cgroup/jupyter-children/leaf/memory.high",
            "max\n",
        )?;
        write(
            "var/colab/cgroup/jupyter-children/leaf/memory.current",
            "4294967296\n",
        )?;
        write(
            "var/colab/cgroup/jupyter-children/leaf/memory.stat",
            "file 0\nshmem 0\n",
        )?;
        write("var/colab/cgroup/jupyter-children/memory.max", "max\n")?;
        write(
            "var/colab/cgroup/jupyter-children/memory.high",
            "21474836480\n",
        )?;
        write(
            "var/colab/cgroup/jupyter-children/memory.current",
            "8589934592\n",
        )?;
        write(
            "var/colab/cgroup/jupyter-children/memory.stat",
            "file 0\nshmem 0\n",
        )?;
        let child = super::host_memory(&root)?;
        ensure!(
            child == 12 << 30,
            "mounted cgroup2 high watermark did not bind: {child}"
        );
        std::fs::remove_file(root.join("var/colab/cgroup/jupyter-children/leaf/memory.max"))?;
        std::fs::remove_file(root.join("var/colab/cgroup/jupyter-children/leaf/memory.high"))?;
        let ancestor = super::host_memory(&root)?;
        ensure!(
            ancestor == 12 << 30,
            "missing leaf controller did not keep the ancestor high watermark: {ancestor}"
        );
        write("proc/self/cgroup", "0::/../../jupyter-children\n")?;
        write(
            "var/colab/cgroup/jupyter-children/memory.max",
            "8589934592\n",
        )?;
        write("var/colab/cgroup/jupyter-children/memory.high", "max\n")?;
        write("var/colab/cgroup/jupyter-children/memory.current", "0\n")?;
        write(
            "var/colab/cgroup/jupyter-children/memory.stat",
            "file 0\nshmem 0\n",
        )?;
        let mounted = super::host_memory(&root)?;
        ensure!(
            mounted == 8 << 30,
            "mounted cgroup2 memory.max did not bind: {mounted}"
        );
        std::fs::remove_file(root.join("var/colab/cgroup/jupyter-children/memory.max"))?;
        std::fs::remove_file(root.join("var/colab/cgroup/jupyter-children/memory.high"))?;
        let error = super::host_memory(&root)
            .expect_err("missing mounted controller admitted")
            .to_string();
        ensure!(
            error.contains("tried")
                && error.contains("var/colab/cgroup/jupyter-children")
                && !error.contains("sys/fs/cgroup"),
            "missing controller names the wrong path: {error}"
        );
        println!(
            "PASS host_memory_cgroup2_mount child_available_bytes={} mount_available_bytes={} leaf_max=107374182400 mount_high=21474836480 mount_used=8589934592 decoy_max=1048576 missing_controller_rejected=true",
            12u64 << 30,
            8u64 << 30
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn expert_host_profile_keeps_ancestor_limits_across_overlapping_cgroup2_mounts() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-host-memory-cgroup2-overlap-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let write = |path: &str, value: &str| -> Result<()> {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().context("fixture parent missing")?)?;
            Ok(std::fs::write(path, value)?)
        };
        write("proc/meminfo", "MemAvailable: 67108864 kB\n")?;
        write(
            "proc/self/limits",
            "Max resident set unlimited unlimited bytes\n",
        )?;
        write("proc/self/cgroup", "0::/job/leaf\n")?;
        write(
            "proc/self/mountinfo",
            "31 22 0:27 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw,nsdelegate\n32 22 0:27 /job/leaf /mnt/leaf rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw,nsdelegate\n",
        )?;
        for path in ["sys/fs/cgroup/job/leaf", "mnt/leaf"] {
            write(&format!("{path}/memory.max"), "8589934592\n")?;
            write(&format!("{path}/memory.current"), "1073741824\n")?;
            write(&format!("{path}/memory.stat"), "file 0\nshmem 0\n")?;
        }
        write("sys/fs/cgroup/job/memory.max", "6442450944\n")?;
        write("sys/fs/cgroup/job/memory.current", "1073741824\n")?;
        write("sys/fs/cgroup/job/memory.stat", "file 0\nshmem 0\n")?;
        let overlapped = super::host_memory(&root)?;
        ensure!(
            overlapped == 5 << 30,
            "overlapping mounts dropped the ancestor limit: {overlapped}"
        );
        std::fs::remove_file(root.join("sys/fs/cgroup/job/memory.max"))?;
        let leaf_only = super::host_memory(&root)?;
        ensure!(
            leaf_only == 7 << 30,
            "leaf headroom changed after the ancestor file was removed: {leaf_only}"
        );
        println!(
            "PASS host_memory_cgroup2_overlap with_ancestor_bytes={} without_ancestor_bytes={} job_max=6442450944 leaf_max=8589934592 charged=1073741824",
            5u64 << 30,
            7u64 << 30
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn expert_host_profile_treats_the_cgroup2_hierarchy_root_as_unlimited() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-host-memory-cgroup2-root-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let write = |path: &str, value: &str| -> Result<()> {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().context("fixture parent missing")?)?;
            Ok(std::fs::write(path, value)?)
        };
        write("proc/meminfo", "MemAvailable: 16777216 kB\n")?;
        write(
            "proc/self/limits",
            "Max resident set unlimited unlimited bytes\n",
        )?;
        write(
            "proc/self/mountinfo",
            "3 0 0:3 / /sys/fs/cgroup rw - cgroup2 none rw\n",
        )?;
        write("proc/self/cgroup", "0::/\n")?;
        std::fs::create_dir_all(root.join("sys/fs/cgroup"))?;
        let root_available = super::host_memory(&root)?;
        ensure!(
            root_available == 16 << 30,
            "hierarchy root bound a limit: {root_available}"
        );
        write(
            "proc/self/limits",
            "Max resident set 6442450944 unlimited bytes\n",
        )?;
        write("proc/self/status", "VmRSS: 1048576 kB\n")?;
        let rss_available = super::host_memory(&root)?;
        ensure!(
            rss_available == 5 << 30,
            "process resident limit did not bind at the hierarchy root: {rss_available}"
        );
        write(
            "proc/self/limits",
            "Max resident set unlimited unlimited bytes\n",
        )?;
        write("sys/fs/cgroup/memory.max", "8589934592\n")?;
        write("sys/fs/cgroup/memory.current", "0\n")?;
        write("sys/fs/cgroup/memory.stat", "file 0\nshmem 0\n")?;
        let limited = super::host_memory(&root)?;
        ensure!(
            limited == 8 << 30,
            "finite hierarchy-root memory.max did not bind: {limited}"
        );
        std::fs::remove_file(root.join("sys/fs/cgroup/memory.max"))?;
        let restored = super::host_memory(&root)?;
        ensure!(
            restored == 16 << 30,
            "removing hierarchy-root memory.max left a limit: {restored}"
        );
        write("proc/self/cgroup", "0::/job\n")?;
        let missing = super::host_memory(&root)
            .expect_err("missing controller below the hierarchy root admitted")
            .to_string();
        ensure!(
            missing.contains("tried") && missing.contains("sys/fs/cgroup/job"),
            "missing non-root controller names the wrong path: {missing}"
        );
        write("proc/self/cgroup", "0::/../../jupyter-children\n")?;
        let unresolved = super::host_memory(&root)
            .expect_err("unresolved cgroup path admitted")
            .to_string();
        ensure!(
            unresolved.contains("mount missing"),
            "unresolved cgroup path was not rejected: {unresolved}"
        );
        println!(
            "PASS host_memory_cgroup2_root root_available_bytes={} rss_available_bytes={} root_limit_bytes={} missing_non_root_rejected=true unresolved_rejected=true",
            16u64 << 30,
            5u64 << 30,
            8u64 << 30
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

pub(super) fn native_fixture(
    fixture: &MoeFixture,
    directory: &Path,
    format: crate::model_spec::ExpertFormat,
) -> Result<Arc<crate::experts::catalogue::ExpertCatalogue>> {
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let d = fixture.dims;
    let mut bytes = Vec::new();
    let mut manifest = TensorManifest {
        entries: Default::default(),
        resident_bytes: 0,
    };
    if format == crate::model_spec::ExpertFormat::Fp8W8a16 {
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                for (tag, op, n, k) in [
                    (0usize, "gate_proj", d.inter, d.hidden),
                    (1, "up_proj", d.inter, d.hidden),
                    (2, "down_proj", d.hidden, d.inter),
                ] {
                    for scale in [false, true] {
                        let start = bytes.len() as u64;
                        if scale {
                            for row in 0..n {
                                let value = bf16::from_f32(
                                    (1.0 + ((row * 13
                                        + expert as usize * 7
                                        + layer as usize * 11
                                        + tag)
                                        % 31) as f32
                                        / 64.0)
                                        / 128.0,
                                );
                                bytes.extend(value.to_le_bytes());
                            }
                        } else {
                            bytes.extend((0..n * k).map(|index| {
                                let (row, col) = (index / k, index % k);
                                (((row * 37
                                    + col * 11
                                    + expert as usize * 17
                                    + layer as usize * 19
                                    + tag)
                                    % 61) as u8)
                                    | ((((col / 7 + row + expert as usize) % 2) as u8) << 7)
                            }));
                        }
                        let suffix = if scale { "weight_scale" } else { "weight" };
                        let role = format!("mlp.experts.{expert}.{op}.{suffix}");
                        manifest.entries.insert(format!("model.language_model.layers.{layer}.{role}"), TensorEntry {
                            dtype: if scale { safetensors::Dtype::BF16 } else { safetensors::Dtype::F8_E4M3 },
                            shape: if scale { vec![n, 1] } else { vec![n, k] },
                            shard: "expert-fixture.bin".into(), bytes: bytes.len() - start as usize,
                            load: false, data_start: 0, data_offsets: [start, bytes.len() as u64],
                            scope: TensorScope::Text, layer: Some(layer), role,
                            scale_name: (!scale).then(|| format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{op}.weight_scale")),
                            quant: None, swap_halves: false,
                        });
                    }
                }
            }
        }
    }
    for layer in 0..geometry.layers {
        if format != crate::model_spec::ExpertFormat::Bf16 {
            break;
        }
        for (role, values, shape) in [
            (
                "gate_up_proj",
                &fixture.gate_up,
                vec![d.experts, 2 * d.inter, d.hidden],
            ),
            (
                "down_proj",
                &fixture.down,
                vec![d.experts, d.hidden, d.inter],
            ),
        ] {
            let start = bytes.len() as u64;
            bytes.extend(values.iter().flat_map(|value| {
                let value = if layer == 0 {
                    *value
                } else {
                    bf16::from_f32(-0.75 * value.to_f32())
                };
                value.to_bits().to_le_bytes()
            }));
            let end = bytes.len() as u64;
            manifest.entries.insert(
                format!("model.language_model.layers.{layer}.mlp.experts.{role}"),
                TensorEntry {
                    dtype: safetensors::Dtype::BF16,
                    shape,
                    shard: "expert-fixture.bin".into(),
                    bytes: (end - start) as usize,
                    load: false,
                    data_start: 0,
                    data_offsets: [start, end],
                    scope: TensorScope::Text,
                    layer: Some(layer),
                    role: format!("mlp.experts.{role}"),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
    }
    std::fs::create_dir_all(directory)?;
    let path = directory.join("expert-fixture.bin");
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    std::io::Write::write_all(&mut file, &bytes)?;
    Ok(Arc::new(
        crate::experts::catalogue::ExpertCatalogue::from_manifest(&manifest, geometry, format)?,
    ))
}

pub(super) fn hybrid_spec() -> Result<crate::model_spec::ModelSpec> {
    use crate::model_spec::{LayerPlan, Mixer};
    let mut spec = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    spec.hidden = 128;
    spec.intermediate = 64;
    spec.vocab = 32;
    spec.max_position = 32;
    spec.eos = vec![31];
    spec.vision = None;
    spec.moe = Some(crate::model_spec::MoeConfig {
        experts: 16,
        experts_per_tok: 4,
        expert_intermediate: 64,
        shared_intermediate: 64,
        score: crate::model_spec::RouterScore::Softmax,
        shared_gate: true,
    });
    spec.layers = vec![
        LayerPlan {
            geometry: None,
            mixer: Mixer::Gdn,
            state_index: 0,
            rope: false,
            sliding_window: None,
            ffn: crate::model_spec::FfnKind::Moe,
        },
        LayerPlan {
            geometry: None,
            mixer: Mixer::FullAttention,
            state_index: 0,
            rope: true,
            sliding_window: None,
            ffn: crate::model_spec::FfnKind::Moe,
        },
    ];
    Ok(spec)
}

fn hybrid_manifest(
    spec: &crate::model_spec::ModelSpec,
) -> Result<crate::format::checkpoint::TensorManifest> {
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    use crate::model_spec::Mixer;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::MiniCpmV47,
        "hybrid fixture requires MiniCpmV47 architecture, received {:?}",
        spec.architecture
    );
    ensure!(
        spec.layers
            .iter()
            .map(|layer| layer.mixer)
            .eq([Mixer::Gdn, Mixer::FullAttention]),
        "hybrid fixture requires one GDN and one full-attention layer"
    );
    let g = crate::plan::op_contract::GdnSpec::from_model(spec)?;
    let a = crate::plan::op_contract::FullAttentionSpec::from_model(spec)?;
    let h = spec.hidden as usize;
    let m = spec.moe.context("hybrid fixture MoE missing")?;
    let i = m.shared_intermediate as usize;
    let mut manifest = TensorManifest {
        entries: Default::default(),
        resident_bytes: 0,
    };
    for (layer, plan) in spec.layers.iter().enumerate() {
        let mut shapes = vec![
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("mlp.gate.weight", vec![m.experts as usize, h]),
            ("mlp.shared_expert.gate_proj.weight", vec![i, h]),
            ("mlp.shared_expert.up_proj.weight", vec![i, h]),
            ("mlp.shared_expert.down_proj.weight", vec![h, i]),
            ("mlp.shared_expert_gate.weight", vec![1, h]),
        ];
        shapes.extend(match plan.mixer {
            Mixer::Gdn => vec![
                (
                    "linear_attn.in_proj_qkv.weight",
                    vec![g.conv_dim()? as usize, h],
                ),
                (
                    "linear_attn.in_proj_z.weight",
                    vec![(g.hv * g.dv) as usize, h],
                ),
                ("linear_attn.in_proj_a.weight", vec![g.hv as usize, h]),
                ("linear_attn.in_proj_b.weight", vec![g.hv as usize, h]),
                (
                    "linear_attn.out_proj.weight",
                    vec![h, (g.hv * g.dv) as usize],
                ),
                (
                    "linear_attn.conv1d.weight",
                    vec![g.conv_dim()? as usize, 1, g.conv_width as usize],
                ),
                ("linear_attn.A_log", vec![g.hv as usize]),
                ("linear_attn.dt_bias", vec![g.hv as usize]),
                ("linear_attn.norm.weight", vec![g.dv as usize]),
            ],
            Mixer::FullAttention => vec![
                (
                    "self_attn.q_proj.weight",
                    vec![(2 * a.hq * a.d) as usize, h],
                ),
                ("self_attn.k_proj.weight", vec![(a.hkv * a.d) as usize, h]),
                ("self_attn.v_proj.weight", vec![(a.hkv * a.d) as usize, h]),
                ("self_attn.o_proj.weight", vec![h, (a.hq * a.d) as usize]),
                ("self_attn.q_norm.weight", vec![a.d as usize]),
                ("self_attn.k_norm.weight", vec![a.d as usize]),
            ],
        });
        for (role, shape) in shapes {
            let bytes = shape.iter().product::<usize>() * size_of::<bf16>();
            manifest.resident_bytes += bytes;
            manifest.entries.insert(
                format!("model.language_model.layers.{layer}.{role}"),
                TensorEntry {
                    dtype: safetensors::Dtype::BF16,
                    shape,
                    shard: "synthetic.safetensors".into(),
                    bytes,
                    load: true,
                    data_start: 0,
                    data_offsets: [0, bytes as u64],
                    scope: TensorScope::Text,
                    layer: Some(layer as u32),
                    role: role.into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
        }
    }
    Ok(manifest)
}

fn convert_fixture_dense_half(
    spec: &crate::model_spec::ModelSpec,
    arch: &crate::backend::setup::DeviceArchitecture,
    name: &str,
    entry: Option<&TensorEntry>,
    values: &mut [bf16],
) -> Result<()> {
    let selected = match entry {
        Some(entry) => {
            entry.load
                && !entry.native_byte_storage()
                && entry.quant.is_none()
                && WeightCatalog::dense_half_role(
                    spec,
                    arch,
                    (crate::format::checkpoint::LoadPolicy::TextOnly, entry.scope),
                    entry.layer,
                    &entry.role,
                    entry.dtype,
                    entry.is_linear_projection(),
                )
        }
        None => WeightCatalog::dense_half_role(
            spec,
            arch,
            (
                crate::format::checkpoint::LoadPolicy::TextOnly,
                crate::format::checkpoint::TensorScope::Text,
            ),
            None,
            name,
            safetensors::Dtype::BF16,
            false,
        ),
    };
    if selected {
        crate::format::tensors::bf16_weight_to_fp16(
            name,
            crate::backend::gpu::weights::bf16_bytes_mut(values),
            false,
        )?;
    }
    Ok(())
}

impl Engine {
    pub(crate) fn load_moe_test(
        fixture: &MoeFixture,
        runtime: &Path,
        workspace_rows: usize,
        format: crate::model_spec::ExpertFormat,
    ) -> Result<Box<Self>> {
        let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
        let count = geometry.layers * geometry.experts;
        let layout = crate::experts::catalogue::ExpertLayout::new(format, &geometry)?;
        let capacity = Capacity {
            layout: layout.clone(),
            span_rows: fixture
                .dims
                .rows
                .clamp(8, crate::plan::linear::MAX_SKINNY_ROWS) as u32,
            wave_rows: 8,
            device_expert_bytes: layout.slot_bytes() * u64::from(count),
            peer_expert_bytes: 0,
            gpu0_layers: geometry.layers,
            host_expert_bytes: 0,
            slots_per_layer: vec![geometry.experts; geometry.layers as usize],
            host_blocks: 0,
            spare_blocks: 0,
            disk_bytes: 0,
            worker_count: 2,
            disk_workers: 0,
            prefill_staging_slots: 0,
            pinned: false,
        };
        Self::load_moe_placed(
            fixture,
            runtime,
            &capacity,
            &vec![(0..geometry.experts).collect::<Vec<_>>(); geometry.layers as usize],
            crate::experts::plan::Admission {
                budget_bytes_per_token: 0,
            },
            2,
            workspace_rows,
        )
    }

    pub(in crate::backend::gpu::engine) fn load_moe_placed(
        fixture: &MoeFixture,
        runtime: &Path,
        capacity: &Capacity,
        initial: &[Vec<u32>],
        admission: crate::experts::plan::Admission,
        engines: u32,
        workspace_rows: usize,
    ) -> Result<Box<Self>> {
        use crate::backend::gpu::ops::linear::LayerLinearPlan;
        use crate::backend::gpu::weights::StoredTensor;
        use crate::backend::gpu::weights::WeightCatalog;
        let d = fixture.dims;
        ensure!(
            d.hidden == 128 && d.inter == 64 && d.experts == 16 && d.top_k == 4,
            "MoE hook expects H128/I64/E16/K4, received {d:?}"
        );
        ensure!(
            (8..=32).contains(&workspace_rows),
            "hybrid fixture workspace_rows={workspace_rows} outside8..32"
        );
        let mut model_spec = hybrid_spec()?;
        model_spec.expert_format = Some(match &capacity.layout {
            crate::experts::catalogue::ExpertLayout::Bf16Fused { .. } => {
                crate::model_spec::ExpertFormat::Bf16
            }
            crate::experts::catalogue::ExpertLayout::Bf16Separate { .. } => {
                crate::model_spec::ExpertFormat::Bf16Separate
            }
            crate::experts::catalogue::ExpertLayout::Fp8W8a16(_) => {
                crate::model_spec::ExpertFormat::Fp8W8a16
            }
            crate::experts::catalogue::ExpertLayout::Fp8W8a16Block(_, block_scale) => {
                crate::model_spec::ExpertFormat::Fp8W8a16Block {
                    block: block_scale.block(),
                    scale_dtype: block_scale.dtype(),
                }
            }
            crate::experts::catalogue::ExpertLayout::Fp4E2m1Block(..) => {
                anyhow::bail!("E2M1 hybrid fixtures are not bound yet")
            }
        });
        let config = model_spec.config();
        let manifest = hybrid_manifest(&model_spec)?;
        let geometry = ExpertGeometry::from_model(&model_spec)?;
        let service = tier_service(capacity.worker_count)?;
        let decode_rows = fixture.dims.rows.min(crate::plan::linear::MAX_SKINNY_ROWS);
        let cpu_bounds = if capacity.prefill_staging_slots > 0 {
            let bound = residency::cpu_bound(
                geometry,
                capacity.slot_bytes(),
                capacity.span_rows,
                &service,
                1_000_000_000.0,
            )?;
            (
                bound.0.max(decode_rows),
                bound.1.max(decode_rows * geometry.top_k as usize),
            )
        } else {
            (decode_rows, decode_rows * geometry.top_k as usize)
        };
        let device = Device::new(0)?;
        let peer = if capacity.gpu0_layers < geometry.layers {
            Some(match device.peer()? {
                Some(peer) => peer,
                None => Device::new(0)?,
            })
        } else {
            None
        };
        let stream = &device.stream;
        let catalogue = native_fixture(
            fixture,
            runtime,
            model_spec
                .expert_format
                .context("MoE expert_format missing")?,
        )?;
        let mut slots = Slots::load(
            &device,
            peer.as_ref(),
            geometry,
            residency::Load {
                capacity,
                admission,
                initial,
                catalogue,
                directory: runtime,
                engines,
                disk_depth: engines.min(2),
                max_rows: cpu_bounds.0 as u32,
                swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
                swiglu_limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
        )?;
        std::fs::remove_file(runtime.join("expert-fixture.bin"))?;
        let mut frequency = vec![vec![0.0; geometry.experts as usize]; geometry.layers as usize];
        for (layer, experts) in initial.iter().enumerate() {
            for &expert in experts {
                frequency[layer][expert as usize] = 1.0;
            }
        }
        slots.begin_request(&frequency)?;
        device.upload.synchronize()?;
        if let Some(peer) = &peer {
            peer.upload.synchronize()?;
        }
        let mut tensors = std::collections::BTreeMap::new();
        for (name, entry) in &manifest.entries {
            let mut values = match entry.role.as_str() {
                "mlp.gate.weight" => fixture.router_w.clone(),
                "mlp.shared_expert.gate_proj.weight" => fixture.shared_gate.clone(),
                "mlp.shared_expert.up_proj.weight" => fixture.shared_up.clone(),
                "mlp.shared_expert.down_proj.weight" => fixture.shared_down.clone(),
                "mlp.shared_expert_gate.weight" => fixture.shared_expert_gate.clone(),
                role if role.ends_with("norm.weight") => vec![bf16::ONE; entry.bytes / 2],
                "linear_attn.A_log" | "linear_attn.dt_bias" => vec![bf16::ZERO; entry.bytes / 2],
                _ => (0..entry.bytes / 2)
                    .map(|index| {
                        let width = *entry.shape.last().unwrap();
                        bf16::from_f32(
                            (((index / width * 37 + index % width * 11 + 7) % 53) as f32 - 26.0)
                                / 4096.0,
                        )
                    })
                    .collect(),
            };
            ensure!(
                values.len() * 2 == entry.bytes,
                "hybrid fixture tensor extent: {name}"
            );
            convert_fixture_dense_half(
                &model_spec,
                &device.info.arch,
                name,
                Some(entry),
                &mut values,
            )?;
            tensors.insert(
                name.clone(),
                StoredTensor::Bf16(stream.clone_htod(&values)?),
            );
        }
        let bytes = manifest.resident_bytes;
        let catalog = WeightCatalog {
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            dense: None,
            linear_format: model_spec.linear_format,
            tensors,
            manifest,
            bytes,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: 0.0,
            classic: None,
        };
        let plan = crate::plan::linear::LayerDequantPlan::from_manifest(
            &catalog.manifest,
            0,
            model_spec.linear_format,
        )?;
        let mut linear = LayerLinearPlan::bind(&plan, &catalog, None, stream)?;
        let ffn = BoundFfn::bind(&model_spec, &mut linear)?;
        let mut embed = (0..32 * d.hidden)
            .map(|index| {
                let (token, column) = (index / d.hidden, index % d.hidden);
                if column < 8 {
                    if token % 8 == column {
                        bf16::ONE
                    } else {
                        bf16::ZERO
                    }
                } else {
                    bf16::from_f32((((token * 37 + column * 11) % 53) as f32 - 26.0) / 64.0)
                }
            })
            .collect::<Vec<_>>();
        let mut norm = vec![bf16::ONE; d.hidden];
        let mut head = (0..32 * d.hidden)
            .map(|index| {
                bf16::from_f32(
                    (((index / d.hidden * 17 + index % d.hidden * 7) % 61) as f32 - 30.0) / 128.0,
                )
            })
            .collect::<Vec<_>>();
        for (name, values) in [
            ("model.language_model.embed_tokens.weight", &mut embed),
            ("model.language_model.norm.weight", &mut norm),
            ("lm_head.weight", &mut head),
        ] {
            convert_fixture_dense_half(&model_spec, &device.info.arch, name, None, values)?;
        }
        let weights = Weights {
            embed: Some(stream.clone_htod(&embed)?),
            norm: Some(stream.clone_htod(&norm)?),
            head: stream.clone_htod(&head)?,
            bytes: 0,
            layers: Vec::new(),
        };
        let ops = Ops::new(&device.ctx)?;
        let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            true,
            "MoE layer gate".into(),
        ));
        #[cfg(feature = "cuda")]
        let blas = Blas::new(&device, &ops, runtime, closure.clone())?;
        #[cfg(feature = "rocm")]
        let blas = Blas::new(stream.clone())?;
        let state =
            crate::backend::gpu::engine::mixer_state::StateStore::new(&model_spec, 32, stream)?;
        let capture_checkpoint = Some(
            crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
                &state,
                &model_spec,
                1,
                stream,
            )?,
        );
        let peer_tail_elems = if peer.is_some() {
            PeerSendLayout::tail_bf16_elems(
                decode_rows,
                geometry.hidden as usize,
                geometry.top_k as usize,
            )?
        } else {
            0
        };
        let mut work =
            Work::new_with_peer_tail(stream, &model_spec, workspace_rows, peer_tail_elems)?;
        stream.memcpy_htod(&[1i32], &mut work.length)?;
        let flash = Some(Flash::new(
            stream.clone(),
            workspace_rows,
            model_spec.q_heads as usize,
            model_spec.kv_heads as usize,
            model_spec.head_dim as usize,
        )?);
        let (send_ptr, _send_guard) = work.n.device_ptr(stream);
        let send_cap_bytes = work.n.len() * size_of::<bf16>();
        #[cfg(feature = "cuda")]
        drop(_send_guard);
        let moe = Some(Decode::new(
            &device,
            DecodeOptions {
                peer: peer.as_ref().map(|peer| PeerBind {
                    device: peer,
                    gpu0_layers: capacity.gpu0_layers,
                    send_ptr,
                    send_cap_bytes,
                }),
                layers: &model_spec.layers,
                all_resident: slots.all_resident(),
                geometry,
                residual_output: model_spec.architecture != crate::model_spec::Architecture::Flint,
                max_rows: decode_rows,
                workers: capacity.worker_count,
                cpu_bounds,
                participants: crate::experts::plan::ParticipantTable::uniform(
                    u32::try_from(cpu_bounds.0)?,
                    u32::try_from(cpu_bounds.1)?,
                    capacity.worker_count,
                )?,
                format: model_spec
                    .expert_format
                    .context("MoE expert_format missing")?,
                shared_intermediate: model_spec
                    .moe
                    .context("MoE shared geometry missing")?
                    .shared_intermediate,
                swiglu_rounding: model_spec.swiglu_rounding(),
                swiglu_limit: model_spec.swiglu_limit(),
                routed_weight: model_spec.routed_weight_boundary(),
            },
        )?);
        let moe_prefill = if capacity.prefill_staging_slots > 0 {
            let reserves = crate::experts::plan::Reserves {
                device_fixed_bytes: 0,
                host_fixed_bytes: 0,
                residual_row_bytes: u64::from(geometry.hidden) * 2,
                normalized_row_bytes: u64::from(geometry.hidden) * 2,
                contribution_row_bytes: u64::from(geometry.top_k) * u64::from(geometry.hidden) * 2,
                done_row_bytes: u64::from(geometry.top_k) * 4,
                route_row_bytes: u64::from(geometry.top_k) * 10,
                prefill_staging_slots: capacity.prefill_staging_slots,
                disk_ring_slots: 0,
            };
            Some(Prefill::new(
                (&device, peer.as_ref()),
                &mut slots,
                capacity,
                reserves,
                service,
                (1_000_000_000.0, 1_000_000_000.0, 2, Vec::new()),
                (
                    model_spec
                        .moe
                        .context("MoE shared geometry missing")?
                        .shared_intermediate,
                    workspace_rows,
                    8,
                    (capacity.wave_rows, capacity.wave_rows),
                    (
                        model_spec.swiglu_rounding(),
                        model_spec.routed_weight_boundary(),
                    ),
                ),
            )?)
        } else {
            None
        };
        device.finish_upload()?;
        if let Some(peer) = &peer {
            peer.finish_upload()?;
            device.ctx.bind_to_thread()?;
        }
        let mut engine = Box::new(Self {
            hidden_capture: None,
            capture_fail_after_layer: None,
            capture_fail_stage: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            diffusion: None,
            hc: None,
            glm_dsa: None,
            moe,
            moe_slots: Some(slots),
            moe_prefill,
            native_route: None,
            moe_test_ffn: Some(ffn),
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            flint_frozen_decode_length: false,
            #[cfg(feature = "cuda")]
            mtp: None,
            #[cfg(feature = "cuda")]
            mtp_state: None,
            #[cfg(feature = "cuda")]
            mtp_epoch: 0,
            images: None,
            qwen_device_prefix: false,
            forward_rows: (1..=workspace_rows).collect(),
            graphs: Vec::new(),
            closure,
            poisoned: false,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            tree_builder: TreeBuilder::Serial,
            compare_builders: false,
            profile_rounds: false,
            runtime: runtime.to_owned(),
            spec: None,
            graph: None,
            weights,
            catalog: None,
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            state,
            capture_checkpoint,
            work,
            ops,
            blas,
            flash,
            decode: None,
            logits_f32: None,
            device,
            config,
            model_spec,
            capacity: 32,
            chunk: 8,
            workspace_rows,
            trace_layer: 0,
            position: 0,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity_load_ms: 0.0,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
            diffusion_single_step: false,
            #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
            diffusion_forced_draws: None,
        });
        let scratch = engine.device.stream.alloc_zeros(
            crate::backend::gpu::engine::models::qwen::Runtime::workspace(
                &engine.model_spec,
                workspace_rows,
                32,
                #[cfg(feature = "cuda")]
                crate::plan::gdn::GdnPolicy::for_model(
                    &engine.device.info,
                    engine.model_spec.architecture,
                ),
                #[cfg(feature = "rocm")]
                crate::plan::gdn::GdnPolicy::P2,
                (8, false),
                Some(&engine.device.stream),
            )?,
        )?;
        engine.qwen = Some(crate::backend::gpu::engine::models::qwen::Runtime::new(
            &engine,
            runtime,
            catalog,
            None,
            scratch,
            None,
            ((8, false), None),
        )?);
        #[cfg(feature = "rocm")]
        engine.prepare_hip_fixture()?;
        for rows in 1..=workspace_rows {
            engine.prepare_qwen(rows)?;
            engine.prepare_prefill_rows(rows)?;
        }
        engine.device.finish_upload()?;
        Ok(engine)
    }

    pub(crate) fn run_layer_from_reference(
        &mut self,
        layer: usize,
        hidden_in: &[bf16],
        pos_axes: [&[i32]; 3],
        trace: &mut Trace,
    ) -> Result<()> {
        let hidden = self.model_spec.hidden as usize;
        ensure!(
            layer < self.model_spec.layers.len(),
            "layer injection layer={layer} outside layers={}",
            self.model_spec.layers.len()
        );
        ensure!(
            hidden_in.len().is_multiple_of(hidden),
            "layer injection hidden length={} width={hidden}",
            hidden_in.len()
        );
        let rows = hidden_in.len() / hidden;
        ensure!(
            rows > 0 && rows <= self.workspace_rows && pos_axes.iter().all(|a| a.len() == rows),
            "layer injection rows={rows} workspace={} axes={:?}",
            self.workspace_rows,
            pos_axes.map(<[i32]>::len)
        );
        self.inject_moe_test_positions(pos_axes)?;
        let stream = &self.device.stream;
        stream.memcpy_htod(hidden_in, &mut self.work.x.slice_mut(..hidden_in.len()))?;
        ensure!(
            self.qwen.is_some(),
            "layer injection requires the hybrid runtime"
        );
        self.moe_slots
            .as_mut()
            .context("injected layer has no residency")?
            .begin_token()?;
        self.run_layer(
            layer,
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                mask: crate::backend::Mask::Causal,
                head: Head::None,
            },
            &mut Some(Target {
                trace,
                prefix: "layer",
                skip: 0,
            }),
        )?;
        self.moe_slots
            .as_mut()
            .context("injected layer lost residency")?
            .finish_token()
    }

    pub(crate) fn record_test_stats(&self, trace: &mut Trace) -> Result<()> {
        trace.add(
            "stats.vision_encode_calls".into(),
            vec![1],
            vec![self.qwen.as_ref().map_or(0, |q| q.vision_encode_calls) as f32],
        )?;
        let stats = self
            .moe
            .as_ref()
            .context("MoE statistics executor missing")?
            .stats;
        for (name, count) in [
            "route_calls",
            "gpu_resident_hits",
            "cpu_worker_misses",
            "cpu_pool_calls",
            "combine_calls",
        ]
        .into_iter()
        .zip(stats)
        {
            trace.add(format!("stats.{name}"), vec![1], vec![count as f32])?;
        }
        self.moe_slots
            .as_ref()
            .context("MoE residency statistics missing")?
            .trace(trace)?;
        Ok(())
    }
}

pub(super) fn graph_state(engine: &Engine) -> Result<Vec<u32>> {
    let stream = &engine.device.stream;
    let mut values = vec![engine.position as u32];
    for kv in &engine.state.kv {
        for data in [&kv.k, &kv.v] {
            values.extend(
                stream
                    .clone_dtoh(data)?
                    .into_iter()
                    .map(|v| u32::from(v.to_bits())),
            );
        }
    }
    for state in &engine.state.gdn {
        for data in [&state.s, &state.history] {
            values.extend(stream.clone_dtoh(data)?.into_iter().map(f32::to_bits));
        }
    }
    if let Some(sequence) = &engine.state.sequence {
        values.extend(stream.clone_dtoh(sequence)?.into_iter().map(|v| v as u32));
    }
    values.extend(stream.clone_dtoh(&engine.work.token)?);
    values.extend(
        stream
            .clone_dtoh(&engine.work.position)?
            .into_iter()
            .map(|v| v as u32),
    );
    values.extend(
        stream
            .clone_dtoh(&engine.work.length)?
            .into_iter()
            .map(|v| v as u32),
    );
    Ok(values)
}

fn graph_gate(format: crate::model_spec::ExpertFormat) -> Result<()> {
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("graph gate runtime missing")?,
    );
    let fixture = tier_fixture(3, 8);
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let frequency = vec![vec![1.0; 16]; 2];
    let mut defects = 0;
    let mut control = false;
    for (resident, pinned, engines, cap, backed) in [
        (true, false, 1, 0, false),
        (false, false, 1, 2, false),
        (false, true, 2, 2, false),
        (false, false, 2, 0, false),
        (false, false, 1, 2, true),
        (false, true, 2, 2, true),
    ] {
        let mut capacity = tier_capacity(geometry, pinned, format)?;
        if cap == 0 {
            capacity.spare_blocks = 1;
            capacity.host_expert_bytes = 9 * capacity.slot_bytes();
        }
        if backed {
            capacity.host_blocks = geometry.layers * geometry.experts;
            capacity.spare_blocks = 0;
            capacity.host_expert_bytes =
                u64::from(capacity.host_blocks + capacity.spare_blocks) * capacity.slot_bytes();
            capacity.disk_bytes = 0;
            capacity.disk_workers = 0;
        }
        let load = |arm| {
            let directory = runtime.join(format!(
                "graphs-{resident}-{pinned}-{engines}-{cap}-{backed}-{arm}"
            ));
            if resident {
                Engine::load_moe_test(&fixture, &directory, 8, format)
            } else {
                Engine::load_moe_placed(
                    &fixture,
                    &directory,
                    &capacity,
                    &[vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
                    crate::experts::plan::Admission {
                        budget_bytes_per_token: cap * capacity.slot_bytes(),
                    },
                    engines,
                    8,
                )
            }
        };
        let mut reference = load(0)?;
        let mut candidate = load(1)?;
        for engine in [&mut reference, &mut candidate] {
            engine.reset()?;
            engine
                .moe_slots
                .as_mut()
                .context("graph slots missing")?
                .begin_request(&frequency)?;
            engine.closure.freeze_fixed()?;
        }
        candidate.declare_graphs()?;
        let before = graph_state(&candidate)?;
        candidate.capture()?;
        let after = graph_state(&candidate)?;
        let capture_mismatches = before.iter().zip(&after).filter(|(a, b)| a != b).count()
            + before.len().abs_diff(after.len());
        defects += usize::from(capture_mismatches != 0);
        let expected_graphs = if resident { 1 } else { 6 };
        ensure!(
            candidate.graphs.len() == expected_graphs,
            "Runner FAIL graph declaration count"
        );
        candidate.closure.expect_captures(expected_graphs)?;
        candidate.check_graphs()?;
        reference.closure.ready(Instant::now())?;
        candidate.closure.ready(Instant::now())?;
        println!(
            "{} moe_graph_capture resident={resident} pinned={pinned} engines={engines} admission_cap={cap} backed={backed} graphs={expected_graphs} state_bit_mismatches={capture_mismatches}",
            if capture_mismatches == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        for request in 0..2 {
            if request > 0 {
                for engine in [&mut reference, &mut candidate] {
                    engine.reset()?;
                    engine
                        .moe_slots
                        .as_mut()
                        .context("graph reset slots missing")?
                        .begin_request(&frequency)?;
                }
            }
            for step in 0..6 {
                let token = (3 + step * 7 + request * 11) % 32;
                reference.set_token(token)?;
                candidate.set_token(token)?;
                {
                    let _range = crate::backend::gpu::profile::Range::new(
                        cfg!(feature = "cuda"),
                        c"moe_graph_reference",
                    );
                    reference.decode(false, None)?;
                }
                {
                    let _range = crate::backend::gpu::profile::Range::new(
                        cfg!(feature = "cuda"),
                        c"moe_graph_candidate",
                    );
                    candidate.decode(true, None)?;
                }
                let a = reference.decode_logits()?;
                let b = candidate.decode_logits()?;
                ensure!(
                    a.iter().chain(&b).all(|v| v.is_finite()),
                    "Runner FAIL graph comparison is nonfinite"
                );
                let ref_nz = a.iter().filter(|v| **v != 0.0).count();
                ensure!(
                    ref_nz > 0,
                    "Runner FAIL graph comparison reference logits are all zero"
                );
                let logits = a
                    .iter()
                    .zip(&b)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let a = graph_state(&reference)?;
                let b = graph_state(&candidate)?;
                let state =
                    a.iter().zip(&b).filter(|(a, b)| a != b).count() + a.len().abs_diff(b.len());
                let mut a = Trace::default();
                let mut b = Trace::default();
                reference.record_test_stats(&mut a)?;
                candidate.record_test_stats(&mut b)?;
                let mut placement = 0;
                for key in ["residency.tier", "residency.generation"] {
                    let (a, b) = (a.values(key)?, b.values(key)?);
                    placement += a
                        .iter()
                        .zip(b)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                let mismatch = logits + state + placement;
                defects += usize::from(mismatch != 0);
                println!(
                    "{} moe_graph_decode resident={resident} pinned={pinned} engines={engines} admission_cap={cap} backed={backed} request={request} step={step} logits_bit_mismatches={logits} state_bit_mismatches={state} placement_mismatches={placement} graph_launches={expected_graphs}",
                    if mismatch == 0 { "PASS" } else { "DEFECT" }
                );
            }
        }
        if !resident && !control {
            for engine in [&mut reference, &mut candidate] {
                engine.reset()?;
                engine
                    .moe_slots
                    .as_mut()
                    .context("graph control slots missing")?
                    .begin_request(&frequency)?;
                engine.set_token(3)?;
            }
            reference.decode(false, None)?;
            {
                let segments = &mut candidate
                    .moe
                    .as_mut()
                    .context("control executor missing")?
                    .segments;
                let (first, tail) = segments.split_at_mut(1);
                std::mem::swap(&mut first[0].join, &mut tail[0].join);
            }
            candidate.decode(true, None)?;
            let a = reference.decode_logits()?;
            let b = candidate.decode_logits()?;
            ensure!(
                a.iter().chain(&b).all(|v| v.is_finite()),
                "Runner FAIL wrong-join control is nonfinite"
            );
            let ref_nz = a.iter().filter(|v| **v != 0.0).count();
            ensure!(
                ref_nz > 0,
                "Runner FAIL wrong-join control reference logits are all zero"
            );
            let mismatches = a
                .iter()
                .zip(&b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(
                mismatches > 0,
                "Runner FAIL wrong-join control was not detected"
            );
            println!("PASS moe_graph_control wrong_join_logits_bit_mismatches={mismatches}");
            control = true;
        }
    }
    ensure!(control, "Runner FAIL graph control did not execute");
    ensure!(defects == 0, "DEFECT MoE graph cells={defects}");
    println!(
        "PASS moe_graph_gate format={format:?} cases=6 requests=2 steps=6 bitwise=true control=wrong_join backing=partial,complete"
    );
    Ok(())
}

#[test]
fn moe_ffn_trace_decodes_physical_half_words() -> Result<()> {
    let words = [
        bf16::from_bits(0x3c00),
        bf16::from_bits(0xbc00),
        bf16::from_bits(0x4200),
        bf16::from_bits(0x3800),
    ];
    let mut half_trace = Trace::default();
    crate::backend::gpu::engine::dispatch::trace_value_words(
        &mut Target {
            trace: &mut half_trace,
            prefix: "layer",
            skip: 0,
        },
        "ffn",
        &words,
        (1, 4),
        true,
    )?;
    assert_eq!(half_trace.values("layer.ffn")?, vec![1.0, -1.0, 3.0, 0.5]);
    let mut bf16_trace = Trace::default();
    crate::backend::gpu::engine::dispatch::trace_value_words(
        &mut Target {
            trace: &mut bf16_trace,
            prefix: "layer",
            skip: 0,
        },
        "ffn",
        &words,
        (1, 4),
        false,
    )?;
    assert_ne!(bf16_trace.values("layer.ffn")?, vec![1.0, -1.0, 3.0, 0.5]);
    Ok(())
}

#[test]
#[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
fn moe_graphs_match_eager_and_preserve_capture_state_gpu() -> Result<()> {
    graph_gate(crate::model_spec::ExpertFormat::Bf16)
}

#[test]
#[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
fn fp8_moe_graphs_match_eager_and_preserve_capture_state_gpu() -> Result<()> {
    graph_gate(crate::model_spec::ExpertFormat::Fp8W8a16)
}

mod tier;

mod published;
pub(super) use published::*;
pub(super) use tier::*;
