use super::*;
use crate::checkpoint::{TensorEntry, TensorScope};

#[test]
fn layer_materialization_checks_native_storage_and_scale_layouts() -> Result<()> {
    let entry = TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![8192, 2048],
        shard: "native.safetensors".into(),
        bytes: 8192 * 2048 * 2,
        load: true,
        data_start: 0,
        data_offsets: [0, 8192 * 2048 * 2],
        scope: TensorScope::Text,
        layer: Some(0),
        role: "linear_attn.in_proj_qkv.weight".into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    };
    let mut manifest = TensorManifest {
        entries: [(
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight".into(),
            entry,
        )]
        .into(),
        resident_bytes: 8192 * 2048 * 2,
    };
    let plan = LayerDequantPlan::from_manifest(&manifest, 0, LinearFormat::Bf16)?;
    let error = LayerDequantPlan::from_manifest(
        &manifest,
        0,
        LinearFormat::fp8_block([128, 128], Dtype::BF16)?,
    )
    .unwrap_err();
    assert!(error.to_string().contains("0 FP8 slots"), "{error}");
    assert_eq!(plan.bytes, 0);
    assert!(plan.slots.is_empty());
    assert!(LayerDequantPlan::from_manifest(&manifest, 1, LinearFormat::Bf16).is_err());
    let original = manifest.entries.keys().next().unwrap().clone();
    let mut ignored = manifest.entries.remove(&original).unwrap();
    let role = ignored.role.clone();
    ignored.role = "self_attn.q_proj.weight".into();
    let name = "model.language_model.layers.0.self_attn.q_proj.weight".to_owned();
    manifest.entries.insert(name.clone(), ignored);
    let plan = LayerDequantPlan::from_manifest(&manifest, 0, LinearFormat::Fp8E4m3Channel)?;
    assert_eq!(plan.bytes, 0);
    let mut ignored = manifest.entries.remove(&name).unwrap();
    ignored.role = role;
    manifest.entries.insert(original, ignored);
    let name = manifest.entries.keys().next().unwrap().clone();
    for format in [
        LinearFormat::fp8_block([128, 128], Dtype::BF16)?,
        LinearFormat::Fp8E4m3Channel,
        LinearFormat::fp8_block([128, 128], Dtype::F32)?,
        LinearFormat::fp8_block([32, 32], Dtype::F8_E8M0)?,
    ] {
        let layout = format.fp8_layout().unwrap();
        let scale_name = format!(
            "{}.{}",
            name.strip_suffix(".weight").unwrap(),
            layout.scale_suffix()
        );
        let weight = manifest.entries.get_mut(&name).unwrap();
        weight.dtype = Dtype::F8_E4M3;
        weight.bytes = 8192 * 2048;
        weight.data_offsets = [0, weight.bytes as u64];
        weight.scale_name = Some(scale_name.clone());
        let shape = layout.scale_shape(8192, 2048);
        let bytes = shape.iter().product::<usize>() * (layout.scale_dtype().bitsize() / 8);
        manifest.entries.insert(
            scale_name.clone(),
            TensorEntry {
                dtype: layout.scale_dtype(),
                shape: shape.to_vec(),
                shard: "native.safetensors".into(),
                bytes,
                load: true,
                data_start: 0,
                data_offsets: [0, bytes as u64],
                scope: TensorScope::Text,
                layer: Some(0),
                role: "linear_attn.in_proj_qkv.scale".into(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
        let plan = LayerDequantPlan::from_manifest(&manifest, 0, format)?;
        if layout.scale_dtype() == Dtype::BF16 {
            assert_eq!(plan.bytes, 8192 * 2048 * 2);
            assert_eq!(plan.slots[&name].offset_bytes, 0);
        } else {
            assert_eq!(plan.bytes, 0);
            assert!(plan.slots.is_empty());
        }
        let scale = manifest.entries.get_mut(&scale_name).unwrap();
        scale.shape.swap(0, 1);
        assert!(LayerDequantPlan::from_manifest(&manifest, 0, format).is_err());
        manifest.entries.remove(&scale_name);
    }
    let prefix = "model.language_model.layers.3.";
    let gate_bytes = 6144 * 1536 * 2;
    let q_bytes = 2048 * 1536 * 2;
    let v_bytes = 256 * 1536 * 2;
    let mut gemma_manifest = TensorManifest {
        entries: [
            (
                format!("{prefix}mlp.gate_proj.weight"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![6144, 1536],
                    shard: "model.safetensors".into(),
                    bytes: gate_bytes,
                    load: true,
                    data_start: 1024,
                    data_offsets: [0, gate_bytes as u64],
                    scope: TensorScope::Text,
                    layer: Some(3),
                    role: "mlp.gate_proj.weight".into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            ),
            (
                format!("{prefix}mlp.up_proj.weight"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![6144, 1536],
                    shard: "model.safetensors".into(),
                    bytes: gate_bytes,
                    load: true,
                    data_start: 1024,
                    data_offsets: [gate_bytes as u64, (2 * gate_bytes) as u64],
                    scope: TensorScope::Text,
                    layer: Some(3),
                    role: "mlp.up_proj.weight".into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            ),
            (
                format!("{prefix}self_attn.q_proj.weight"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![2048, 1536],
                    shard: "model.safetensors".into(),
                    bytes: q_bytes,
                    load: true,
                    data_start: 1024,
                    data_offsets: [(2 * gate_bytes) as u64, (2 * gate_bytes + q_bytes) as u64],
                    scope: TensorScope::Text,
                    layer: Some(3),
                    role: "self_attn.q_proj.weight".into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            ),
            (
                format!("{prefix}self_attn.v_proj.weight"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![256, 1536],
                    shard: "model.safetensors".into(),
                    bytes: v_bytes,
                    load: true,
                    data_start: 1024,
                    data_offsets: [
                        (2 * gate_bytes + q_bytes) as u64,
                        (2 * gate_bytes + q_bytes + v_bytes) as u64,
                    ],
                    scope: TensorScope::Text,
                    layer: Some(3),
                    role: "self_attn.v_proj.weight".into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            ),
        ]
        .into(),
        resident_bytes: 2 * gate_bytes + q_bytes + v_bytes,
    };
    let gemma_plan = LayerDequantPlan::from_manifest(&gemma_manifest, 3, LinearFormat::Bf16)?;
    assert_eq!(
        gemma_plan.validate_contiguous_pair(
            &gemma_manifest,
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight"
        )?,
        ([12288, 1536], (2 * gate_bytes) as u64)
    );
    assert_eq!(
        gemma_plan.validate_contiguous_pair(
            &gemma_manifest,
            "self_attn.q_proj.weight",
            "self_attn.v_proj.weight"
        )?,
        ([2304, 1536], (q_bytes + v_bytes) as u64)
    );
    gemma_manifest
        .entries
        .get_mut(&format!("{prefix}mlp.up_proj.weight"))
        .unwrap()
        .data_offsets[0] += 512;
    let gap_err = gemma_plan
        .validate_contiguous_pair(
            &gemma_manifest,
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
        )
        .unwrap_err()
        .to_string();
    assert!(
        gap_err.contains("layer 3")
            && gap_err.contains("model.language_model.layers.3.mlp.gate_proj.weight")
            && gap_err.contains("model.language_model.layers.3.mlp.up_proj.weight"),
        "{gap_err}"
    );
    Ok(())
}

#[test]
fn nvfp4_m_max_uses_the_detected_device_peak() -> Result<()> {
    use crate::backend::setup::{DeviceArchitecture, DeviceInfo};
    let mut info = DeviceInfo {
        name: "NVIDIA GeForce RTX 4090".into(),
        arch: DeviceArchitecture::Cuda(89),
        sms: 128,
        l2_bytes: 0,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 49_152,
        sm_shared_bytes: 65_536,
        cooperative: true,
        optin_shared_bytes: 65_536,
        clock_khz: 2_520_000,
        memory_bytes_per_second: 1_008_096_000_000.0,
    };
    let geforce = "NVIDIA GeForce RTX 4090";
    for (sm, name, sms, clock, bandwidth, rate, m_max) in [
        (89, geforce, 128, 2_520_000, 1_008_096_000_000.0, 512, 385),
        (89, geforce, 128, 2_640_000, 1_008_096_000_000.0, 512, 385),
        (
            86,
            "NVIDIA RTX A4000",
            48,
            1_560_000,
            448_064_000_000.0,
            1024,
            385,
        ),
        (
            89,
            "NVIDIA L4",
            58,
            2_040_000,
            300_000_000_000.0,
            1024,
            1755,
        ),
        (
            120,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            188,
            2_430_000,
            1_792_000_000_000.0,
            1024,
            678,
        ),
        (75, "Tesla T4", 40, 1_590_000, 320_000_000_000.0, 1024, 439),
        // GB10: 48 SMs at 2418 MHz, 273056000000 B a second is its data rate on 256 bits.
        (
            121,
            "NVIDIA GB10",
            48,
            2_418_000,
            273_056_000_000.0,
            1024,
            2272,
        ),
        (
            90,
            "NVIDIA H100",
            132,
            1_830_000,
            3_350_000_000_000.0,
            2048,
            254,
        ),
    ] {
        info.name = name.into();
        info.arch = DeviceArchitecture::Cuda(sm);
        info.sms = sms;
        info.clock_khz = clock;
        info.memory_bytes_per_second = bandwidth;
        let plan = NvFp4MMaxPlan::derive(&info)?;
        assert_eq!(plan.m_max, m_max, "{name}");
        assert_eq!(plan.tc_flops_per_sm_clock, rate, "{name}");
        let peak = info.peak_tensor_ops_per_second(false)?;
        let device_to_warp_ratio = if sm == 90 { 2.0 } else { 1.0 };
        assert_eq!(plan.peak_tc_flops_per_second * device_to_warp_ratio, peak);
    }
    info.memory_bytes_per_second = 8.0e12;
    for (sm, name, rate) in [
        (75, "", 512),
        (80, "", 2048),
        (86, "NVIDIA L4", 512),
        (87, "", 512),
        (89, "", 512),
        (90, "", 2048),
        (100, "", 4096),
        (120, "NVIDIA GeForce RTX 5090", 512),
        (121, "NVIDIA GB10", 1024),
    ] {
        info.name = name.into();
        info.arch = DeviceArchitecture::Cuda(sm);
        assert_eq!(NvFp4MMaxPlan::derive(&info)?.tc_flops_per_sm_clock, rate);
    }
    for unsupported in [0, 70, 88, 91, 101, 122] {
        info.arch = DeviceArchitecture::Cuda(unsupported);
        assert!(NvFp4MMaxPlan::derive(&info).is_err(), "sm_{unsupported}");
    }
    info.arch = DeviceArchitecture::Cuda(100);
    info.memory_bytes_per_second = 1.0;
    assert!(NvFp4MMaxPlan::derive(&info).is_err());
    info.memory_bytes_per_second = 0.0;
    assert!(NvFp4MMaxPlan::derive(&info).is_err());
    info.memory_bytes_per_second = 8.0e12;
    info.clock_khz = 0;
    assert!(NvFp4MMaxPlan::derive(&info).is_err());
    info.clock_khz = 1_830_000;
    info.sms = 0;
    assert!(NvFp4MMaxPlan::derive(&info).is_err());
    Ok(())
}

#[test]
fn fp8_channel_m_max_derivation() -> Result<()> {
    for (name, sm, device, sms, clock_khz, bandwidth, want_m_max) in [
        (
            "RTX 4090",
            89,
            "NVIDIA GeForce RTX 4090",
            128,
            2_520_000,
            1_008_096_000_000.0,
            129,
        ),
        (
            "A100",
            80,
            "NVIDIA A100-SXM4-40GB",
            108,
            1_410_000,
            1_555_200_000_000.0,
            151,
        ),
        (
            "H100",
            90,
            "NVIDIA H100 80GB HBM3",
            132,
            1_755_000,
            3_350_000_000_000.0,
            129,
        ),
        (
            "A4000",
            86,
            "NVIDIA RTX A4000",
            48,
            1_560_000,
            448_064_000_000.0,
            129,
        ),
        ("T4", 75, "Tesla T4", 40, 1_590_000, 320_000_000_000.0, 153),
    ] {
        let plan = Fp8ChannelMMaxPlan::derive(sm, device, sms, clock_khz, bandwidth)?;
        assert_eq!(plan.m_max, want_m_max, "{name}");
        assert_eq!(plan.direct_rows(), want_m_max - 1, "{name}");
        assert_eq!(plan.efficiency, 0.5, "{name}");
        // The rows rise with the ratio of the Tensor Core rate to the memory rate.
        let half_bus = Fp8ChannelMMaxPlan::derive(sm, device, sms, clock_khz, bandwidth / 2.0)?;
        assert!(
            half_bus.direct_rows() > plan.direct_rows(),
            "{name}: half the memory rate serves {} rows, not more than {}",
            half_bus.direct_rows(),
            plan.direct_rows()
        );
    }
    assert!(Fp8ChannelMMaxPlan::derive(70, "Tesla V100-SXM2-16GB", 80, 1_530_000, 9.0e11).is_err());
    assert!(
        Fp8ChannelMMaxPlan::derive(89, "NVIDIA GeForce RTX 4090", 0, 2_520_000, 1.0e12).is_err()
    );
    assert!(Fp8ChannelMMaxPlan::derive(89, "NVIDIA GeForce RTX 4090", 128, 0, 1.0e12).is_err());
    assert!(
        Fp8ChannelMMaxPlan::derive(89, "NVIDIA GeForce RTX 4090", 128, 2_520_000, 0.0).is_err()
    );
    assert!(
        Fp8ChannelMMaxPlan::derive(89, "NVIDIA GeForce RTX 4090", 128, 2_520_000, f64::NAN)
            .is_err()
    );
    assert!(
        Fp8ChannelMMaxPlan::derive(89, "NVIDIA GeForce RTX 4090", 128, 2_520_000, 1.0e6).is_err()
    );
    // A GeForce Turing card runs F32 accumulation at half the rate of a T4: the same topology
    // serves fewer rows.
    let t4 = Fp8ChannelMMaxPlan::derive(75, "Tesla T4", 40, 1_590_000, 3.2e11)?;
    let geforce = Fp8ChannelMMaxPlan::derive(75, "NVIDIA GeForce RTX 2080", 40, 1_590_000, 3.2e11)?;
    assert_eq!(t4.tc_flops_per_sm_clock, 1024);
    assert_eq!(geforce.tc_flops_per_sm_clock, 512);
    assert!(geforce.direct_rows() < t4.direct_rows());
    Ok(())
}
