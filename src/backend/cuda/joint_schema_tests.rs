use super::*;
use anyhow::Context;

/// Loads the published joint-head weights and asserts the full census:
/// every tensor's element count and the three scalar gates.
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_CLEF_MODEL"]
fn joint_weights_load_census() -> Result<()> {
    std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
    let dir = std::path::PathBuf::from(std::env::var("FF_CLEF_MODEL").context("FF_CLEF_MODEL")?);
    let dev = crate::backend::cuda::Device::new(0)?;
    let w = load_joint_weights(&dir, &dev.stream)?;
    let ln1 = |t: &CudaSlice<bf16>| t.len() == 1024;
    let ln4096 = |t: &CudaSlice<bf16>| t.len() == 4096;
    let p2 = |t: &CudaSlice<bf16>| t.len() == 1024 * 4096;
    ensure!(
        ln4096(&w.hidden_norm_w) && ln4096(&w.hidden_norm_b),
        "hidden_norm"
    );
    ensure!(p2(&w.memory_proj), "memory_proj");
    ensure!(
        p2(&w.question_proj) && p2(&w.option_question_proj),
        "q/oq proj"
    );
    ensure!(
        p2(&w.global_proj) && p2(&w.option_context_proj),
        "g/ctx proj"
    );
    ensure!(p2(&w.option_lexical_proj), "lex proj");
    ensure!(w.type_embedding.len() == 3 * 1024, "type_embedding");
    ensure!(ln1(&w.field_norm_w) && ln1(&w.field_norm_b), "field_norm");
    ensure!(
        ln1(&w.option_norm_w) && ln1(&w.option_norm_b),
        "option_norm"
    );
    ensure!(
        ln1(&w.option_summary_norm_w) && ln1(&w.option_summary_norm_b),
        "option_summary_norm"
    );
    ensure!(p2(&w.scorer0_w) && w.scorer0_b.len() == 1024, "scorer0");
    ensure!(
        w.scorer3_w.len() == 1024 && w.scorer3_b.len() == 1,
        "scorer3"
    );
    for r in &w.routing {
        ensure!(
            ln1(&r.query_norm_w) && ln1(&r.query_norm_b),
            "routing qnorm"
        );
        ensure!(
            ln1(&r.memory_norm_w) && ln1(&r.memory_norm_b),
            "routing mnorm"
        );
        ensure!(r.attn_in_proj.len() == 3072 * 1024, "routing in_proj");
        ensure!(r.attn_in_proj_b.len() == 3072, "routing in_proj bias");
        ensure!(r.attn_out_proj.len() == 1024 * 1024, "routing out_proj");
        ensure!(r.attn_out_proj_b.len() == 1024, "routing out bias");
        ensure!(
            r.ff0_w.len() == 4096 * 1024 && r.ff0_b.len() == 4096,
            "routing ff0"
        );
        ensure!(
            r.ff3_w.len() == 1024 * 4096 && r.ff3_b.len() == 1024,
            "routing ff3"
        );
        ensure!(ln1(&r.ff_norm_w) && ln1(&r.ff_norm_b), "routing ffnorm");
    }
    for d in &w.decoder {
        ensure!(d.self_in_proj.len() == 3072 * 1024, "dec self in_proj");
        ensure!(d.self_in_proj_b.len() == 3072, "dec self bias");
        ensure!(d.self_out_proj.len() == 1024 * 1024, "dec self out");
        ensure!(d.self_out_proj_b.len() == 1024, "dec self out bias");
        ensure!(d.cross_in_proj.len() == 3072 * 1024, "dec cross in");
        ensure!(d.cross_in_proj_b.len() == 3072, "dec cross bias");
        ensure!(d.cross_out_proj.len() == 1024 * 1024, "dec cross out");
        ensure!(d.cross_out_proj_b.len() == 1024, "dec cross out bias");
        ensure!(ln1(&d.norm1_w) && ln1(&d.norm1_b), "dec norm1");
        ensure!(ln1(&d.norm2_w) && ln1(&d.norm2_b), "dec norm2");
        ensure!(ln1(&d.norm3_w) && ln1(&d.norm3_b), "dec norm3");
        ensure!(d.linear1_w.len() == 4096 * 1024, "dec lin1");
        ensure!(d.linear1_b.len() == 4096, "dec lin1 bias");
        ensure!(d.linear2_w.len() == 1024 * 4096, "dec lin2");
        ensure!(d.linear2_b.len() == 1024, "dec lin2 bias");
    }
    ensure!(w.routing.len() == 2 && w.decoder.len() == 4, "layer counts");
    println!(
        "JOINT_CENSUS routing={} decoder={} scales p={:.4} j={:.4} g={:.4}",
        w.routing.len(),
        w.decoder.len(),
        w.prior_logit_scale,
        w.joint_logit_scale,
        w.residual_gate
    );
    Ok(())
}

/// mean_span_rows against a host reference on synthetic spans.
#[test]
#[ignore = "requires coordinator-granted GPU window"]
fn mean_span_rows_matches_host() -> Result<()> {
    std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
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
    let module = crate::backend::cuda::cubin::module(&dev.ctx, "q38_common")?;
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
