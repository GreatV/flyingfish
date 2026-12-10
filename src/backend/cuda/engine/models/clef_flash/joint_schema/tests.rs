use super::*;

/// mean_span_rows against a host reference on synthetic spans.
#[test]
#[ignore = "requires coordinator-granted GPU window"]
fn mean_span_rows_matches_host() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let dev = crate::backend::cuda::Device::new(0)?;
    let stream = &dev.stream;
    let rows = 12usize;
    let width = 320usize;
    let host: Vec<bf16> = (0..rows * width)
        .map(|i| bf16::from_f32(((i * 37) % 199) as f32 / 199.0))
        .collect();
    let begins = vec![0i32, 5, 11];
    let ends = vec![5i32, 11, 12];
    let spans = begins.len();
    let mut x = stream.alloc_zeros::<bf16>(rows * width)?;
    stream.memcpy_htod(&host, &mut x)?;
    let mut b = stream.alloc_zeros::<i32>(spans)?;
    stream.memcpy_htod(&begins, &mut b)?;
    let mut e = stream.alloc_zeros::<i32>(spans)?;
    stream.memcpy_htod(&ends, &mut e)?;
    let mut out = stream.alloc_zeros::<bf16>(spans * width)?;
    let module = crate::backend::cuda::engine::cubin::module(&dev.ctx, "q38_common")?;
    let kernel = module.load_function("mean_span_rows")?;
    mean_span_rows(
        stream,
        &kernel,
        SpanMean {
            x: &x,
            begins: &b,
            ends: &e,
            out: &mut out,
            spans,
            width,
        },
    )?;
    let got = stream.clone_dtoh(&out)?;
    for (s, (bs, en)) in begins.iter().zip(ends.iter()).enumerate() {
        for c in 0..width {
            let sum: f32 = (*bs as usize..*en as usize)
                .map(|r| host[r * width + c].to_f32())
                .sum();
            let want = bf16::from_f32(sum / (en - bs) as f32);
            ensure!(
                got[s * width + c].to_bits() == want.to_bits(),
                "span {s} col {c} mismatch"
            );
        }
    }
    println!("MEAN_SPAN_ROWS ok spans={spans} width={width}");
    let _ = (&mut x, &mut b, &mut e);
    Ok(())
}
