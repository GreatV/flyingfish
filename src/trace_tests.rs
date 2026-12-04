use super::Trace;
use anyhow::Result;

fn roundtrip(trace: &Trace, name: &str) -> Result<Trace> {
    let path = std::env::temp_dir().join(format!(
        "flyingfish-trace-{name}-{}.safetensors",
        std::process::id()
    ));
    trace.save(&path)?;
    let result = Trace::read(&path);
    std::fs::remove_file(path)?;
    result
}

#[test]
fn device_survives_empty_and_populated_trace_roundtrips() -> Result<()> {
    let mut trace = Trace::default();
    trace.set_device("NVIDIA GeForce RTX 4090")?;
    let mut trace = roundtrip(&trace, "device")?;
    assert_eq!(trace.device.as_deref(), Some("NVIDIA GeForce RTX 4090"));
    trace.add("hidden".into(), vec![2], vec![1.0, -0.5])?;
    let trace = roundtrip(&trace, "device")?;
    assert_eq!(trace.device.as_deref(), Some("NVIDIA GeForce RTX 4090"));
    assert_eq!(trace.values("hidden")?, vec![1.0, -0.5]);
    Ok(())
}

#[test]
fn read_trace_rejects_a_different_device() -> Result<()> {
    let mut trace = Trace::default();
    trace.set_device("NVIDIA GeForce RTX 4090")?;
    let mut trace = roundtrip(&trace, "mixed-device")?;
    assert!(trace.set_device("NVIDIA RTX A4000").is_err());
    assert_eq!(trace.device.as_deref(), Some("NVIDIA GeForce RTX 4090"));
    trace.set_device("NVIDIA GeForce RTX 4090")?;
    Ok(())
}

#[test]
fn trace_values_preserve_ieee754_bits() {
    let bits = [
        0u32, 0x80000000, 1, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc12345,
    ];
    let mut bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.extend([0xaa, 0xbb, 0xcc]);
    let mut trace = Trace::default();
    trace
        .tensors
        .insert("raw".into(), (vec![bits.len()], bytes));
    assert_eq!(
        trace
            .values("raw")
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        bits
    );
}

#[test]
fn trace_add_rejects_duplicate_without_clobber_and_shape_overflow() -> Result<()> {
    let mut trace = Trace::default();
    trace.add("layer.0".into(), vec![2], vec![1.5, -2.5])?;
    assert!(
        trace
            .add("layer.0".into(), vec![2], vec![9.0, 9.0])
            .is_err()
    );
    assert_eq!(trace.values("layer.0")?, vec![1.5, -2.5]);
    let overflow_err = trace
        .add(
            "overflow".into(),
            vec![1usize << (usize::BITS - 1), 2],
            vec![],
        )
        .expect_err("shape product overflow must fail");
    assert!(
        overflow_err.to_string().contains("overflow"),
        "unexpected error: {overflow_err:#}"
    );
    assert!(!trace.names().contains(&"overflow"));
    Ok(())
}
