use super::*;

fn geometry() -> ExpertGeometry {
    ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 4,
        hidden: 32,
        intermediate: 32,
        top_k: 2,
    }
}

fn calibration(hits: Vec<Vec<f64>>) -> TierCalibration {
    let mut hits_by_window = std::collections::BTreeMap::new();
    hits_by_window.insert(1, hits.clone());
    TierCalibration {
        schema: 3,
        expert_format: "Fp4E2m1Block".into(),
        slot_bytes: 18_800_640,
        key: DeviceKey {
            device_uuid: "test".into(),
            driver_version: "test".into(),
            binary_version: "test".into(),
        },
        host: HostKey {
            cpu: "test".into(),
            isa: "test".into(),
            affinity: "test".into(),
            threads: 1,
            llc_bytes: 0,
        },
        geometry: geometry(),
        hits,
        hits_by_window,
    }
}

#[test]
fn calibration_admission_is_the_hit_weighted_expert_budget() -> Result<()> {
    let geometry = geometry();
    let slot = 100u64;
    let admission = admission_from_calibration(
        &geometry,
        slot,
        &calibration(vec![vec![1.0, 0.0, 0.5, 0.0], vec![0.0, 0.0, 0.0, 1.0]]),
        1,
    )?;
    // 2.5 experts' worth of hits over 2 layers rounds up to 3 experts/layer.
    assert_eq!(admission.source, AdmissionSource::Calibration);
    assert_eq!(admission.budget_bytes_per_token, 3 * slot);
    Ok(())
}

#[test]
fn capacity_only_admission_is_the_hard_expert_cap() -> Result<()> {
    let geometry = geometry();
    let admission = admission_capacity_only(&geometry, 100, &[4, 2])?;
    assert_eq!(admission.source, AdmissionSource::CapacityOnly);
    assert_eq!(admission.budget_bytes_per_token, 600);
    Ok(())
}

#[test]
fn calibration_shape_errors_are_named() -> Result<()> {
    let geometry = geometry();
    let error = admission_from_calibration(&geometry, 100, &calibration(vec![vec![0.5; 4]]), 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("tier calibration has 1 layers"), "{error}");
    let error = admission_from_calibration(
        &geometry,
        100,
        &calibration(vec![vec![0.5; 3], vec![0.5; 4]]),
        1,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("layer 0 has 3 experts"), "{error}");
    let error = admission_from_calibration(
        &geometry,
        100,
        &calibration(vec![vec![1.5, 0.0, 0.0, 0.0], vec![0.0; 4]]),
        1,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("outside [0, 1]"), "{error}");
    Ok(())
}

#[test]
fn missing_admission_names_both_sources() {
    let error = admission_missing(&geometry()).to_string();
    assert!(error.contains("no per-machine tier calibration"), "{error}");
    assert!(error.contains("no capacity plan"), "{error}");
}

fn disk_geometry(measured: Vec<(u64, f64)>) -> DiskGeometry {
    DiskGeometry {
        block_bytes: 4096,
        read_bytes_per_second: 1.0,
        measured,
        efficient_fraction: 0.9,
    }
}

#[test]
fn chunk_size_is_the_smallest_measured_chunk_at_the_efficient_fraction() -> Result<()> {
    let measured = vec![(4096, 0.5), (8192, 0.95), (16384, 1.0)];
    // Peak 1.0, target 0.9: 8192 is the first measured chunk that reaches it.
    assert_eq!(disk_geometry(measured).chunk_bytes()?, 8192);
    // Peak 0.2, target 0.18: 8192 is the first chunk that reaches it.
    assert_eq!(
        disk_geometry(vec![(4096, 0.1), (8192, 0.2)]).chunk_bytes()?,
        8192
    );
    let error = disk_geometry(vec![]).chunk_bytes().unwrap_err().to_string();
    assert!(
        error.contains("no persisted bench_disk measurement"),
        "{error}"
    );
    let error = disk_geometry(vec![(1024, 1.0)])
        .chunk_bytes()
        .unwrap_err()
        .to_string();
    assert!(error.contains("not a block multiple"), "{error}");
    let bad = DiskGeometry {
        efficient_fraction: 1.5,
        ..disk_geometry(vec![(4096, 1.0)])
    };
    let error = bad.chunk_bytes().unwrap_err().to_string();
    assert!(error.contains("efficient fraction"), "{error}");
    Ok(())
}

#[test]
fn disk_geometry_and_admission_reject_malformed_rates_and_overflow() -> Result<()> {
    let zero_eff = DiskGeometry {
        efficient_fraction: 0.0,
        ..disk_geometry(vec![(4096, 1.0)])
    };
    assert!(zero_eff.chunk_bytes().is_err());
    assert!(
        disk_geometry(vec![(4096, f64::NAN), (8192, 1.0)])
            .chunk_bytes()
            .is_err()
    );
    assert!(
        disk_geometry(vec![(8192, 1.0), (4096, 1.0)])
            .chunk_bytes()
            .is_err()
    );
    assert!(
        disk_geometry(vec![(4096, 1.0), (5000, 1.0)])
            .chunk_bytes()
            .is_err()
    );

    let geom = geometry();
    assert!(admission_capacity_only(&geom, u64::MAX / 2 + 1, &[2, 0]).is_err());
    let cal = calibration(vec![vec![1.0; 4], vec![1.0; 4]]);
    assert!(admission_from_calibration(&geom, u64::MAX, &cal, 1).is_err());
    Ok(())
}
