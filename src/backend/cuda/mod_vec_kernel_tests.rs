use super::*;
use crate::backend::gpu::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;

fn cuobjdump_bin() -> std::path::PathBuf {
    std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"))
}

fn parse_res_field(block: &str, key: &str) -> Result<u32> {
    block
        .split_whitespace()
        .find_map(|w| w.strip_prefix(key)?.parse().ok())
        .with_context(|| format!("missing {key} in cuobjdump -res-usage"))
}

#[test]
fn vec_kernels_sm89_resources_and_spill_free() -> Result<()> {
    if !cubin::arches().contains(&89) {
        return Ok(());
    }
    struct ResSpec {
        module: &'static str,
        symbol: &'static str,
        max_smem: u32,
        max_reg: u32,
        max_stack: u32,
        max_spills: usize,
    }
    // fp8_lookup_prepare retains baseline act_quant32 trap-path printf stack (32 B, 4 spills).
    let specs = [
        ResSpec {
            module: "add_rmsnorm_capture",
            symbol: "add_rmsnorm_capture",
            max_smem: 256,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "embed",
            symbol: "per_layer_projection",
            max_smem: 64,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "flow",
            symbol: "heun_update_f32",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "flow",
            symbol: "euler_blend_f32",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "flow",
            symbol: "flow_x0_f32",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "flow",
            symbol: "flow_rescale_f32",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "index_score",
            symbol: "index_score_fp4_128",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "index_score",
            symbol: "index_score_fp4_128_candidates",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "markov",
            symbol: "sum_argmax",
            max_smem: 256,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "quantize",
            symbol: "fp8_lookup_prepare",
            max_smem: 0,
            max_reg: 40,
            max_stack: 32,
            max_spills: 4,
        },
        ResSpec {
            module: "quantize",
            symbol: "fp8_lookup_prepare_vec8",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "quantize",
            symbol: "fp8_lookup_decode",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "sample",
            symbol: "guided_topk_bf16",
            max_smem: 416,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "sample",
            symbol: "softmax_rows_dual",
            max_smem: 512,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "sample",
            symbol: "lm_head_f32",
            max_smem: 64,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "sample",
            symbol: "row_entropy_f32",
            max_smem: 512,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "sample",
            symbol: "argmax_rows_f32",
            max_smem: 512,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
        ResSpec {
            module: "speech_ops",
            symbol: "speech_relative_attention_f32",
            max_smem: 0,
            max_reg: 40,
            max_stack: 0,
            max_spills: 0,
        },
    ];
    let cuobjdump = cuobjdump_bin();
    let mut by_module: std::collections::BTreeMap<&str, Vec<&ResSpec>> =
        std::collections::BTreeMap::new();
    for spec in &specs {
        by_module.entry(spec.module).or_default().push(spec);
    }
    for (module, entries) in by_module {
        let bytes = cubin::bytes(module, 89).with_context(|| format!("{module} sm_89 missing"))?;
        let path = std::env::temp_dir().join(format!(
            "vec-res-{module}-sm89-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).with_context(|| format!("write {module} cubin"))?;
        let res_out = std::process::Command::new(&cuobjdump)
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let sass_out = std::process::Command::new(&cuobjdump)
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let _ = std::fs::remove_file(&path);
        ensure!(
            res_out.status.success() && sass_out.status.success(),
            "cuobjdump failed for {module}"
        );
        let res = String::from_utf8_lossy(&res_out.stdout);
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        for spec in entries {
            let symbol = spec.symbol;
            let rmarker = format!("Function {symbol}:");
            let rstart = res
                .find(&rmarker)
                .with_context(|| format!("{module}:{symbol} missing from -res-usage"))?
                + rmarker.len();
            let rrest = &res[rstart..];
            let rblock = &rrest[..rrest.find("Function ").unwrap_or(rrest.len())];
            let reg = parse_res_field(rblock, "REG:")?;
            let stack = parse_res_field(rblock, "STACK:")?;
            let local = parse_res_field(rblock, "LOCAL:")?;
            let smem = parse_res_field(rblock, "SHARED:")?;
            let smarker = format!("Function : {symbol}\n");
            let sstart = sass
                .find(&smarker)
                .with_context(|| format!("{module}:{symbol} missing from -sass"))?
                + smarker.len();
            let srest = &sass[sstart..];
            let body = &srest[..srest.find("Function :").unwrap_or(srest.len())];
            let spills = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|&w| {
                    w == "STL" || w.starts_with("STL.") || w == "LDL" || w.starts_with("LDL.")
                })
                .count();
            println!(
                "VEC_RES_SM89 {module}:{symbol} REG={reg} SMEM={smem} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                reg <= spec.max_reg
                    && smem <= spec.max_smem
                    && stack <= spec.max_stack
                    && local == 0
                    && spills <= spec.max_spills,
                "{module}:{symbol} reg={reg} (max {}) smem={smem} (max {}) stack={stack} (max {}) local={local} spills={spills} (max {})",
                spec.max_reg,
                spec.max_smem,
                spec.max_stack,
                spec.max_spills
            );
        }
    }
    Ok(())
}

struct SpeechAttnRef<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    rel: &'a [f32],
    bu: &'a [f32],
    bv: &'a [f32],
    mask: &'a [u8],
    dims: [usize; 4],
    win: [usize; 3],
    scaling: f32,
}

fn speech_rel_attn_ref(r: &SpeechAttnRef<'_>) -> Vec<f32> {
    let [rows, key_rows, heads, head_dim] = r.dims;
    let [chunk_size, left_chunks, right_chunks] = r.win;
    let hidden = heads * head_dim;
    let mut out = vec![0.0f32; rows * hidden];
    for query in 0..rows {
        let query_valid = r.mask[key_rows - rows + query] != 0;
        let (key_begin, key_end) = if let Some(q_chunk) = query.checked_div(chunk_size) {
            let lo = q_chunk.saturating_sub(left_chunks) * chunk_size;
            let hi = ((q_chunk + 1 + right_chunks) * chunk_size).min(key_rows);
            (lo.min(key_rows), hi)
        } else {
            (0, key_rows)
        };
        for head in 0..heads {
            let h_off = head * head_dim;
            let mut scores = vec![0.0f64; key_rows];
            for (key, score_slot) in scores.iter_mut().enumerate() {
                if !query_valid {
                    *score_slot = 0.0;
                } else if key < key_begin || key >= key_end || r.mask[key] == 0 {
                    *score_slot = f64::NEG_INFINITY;
                } else {
                    let rrow = rows - 1 - query + key;
                    let mut ac = 0.0f64;
                    let mut bd = 0.0f64;
                    for d in 0..head_dim {
                        let qv = f64::from(r.q[query * hidden + h_off + d]);
                        ac += (qv + f64::from(r.bu[h_off + d]))
                            * f64::from(r.k[key * hidden + h_off + d]);
                        bd += (qv + f64::from(r.bv[h_off + d]))
                            * f64::from(r.rel[rrow * hidden + h_off + d]);
                    }
                    *score_slot = (ac + bd) * f64::from(r.scaling);
                }
            }
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut probs = vec![0.0f64; key_rows];
            let mut sum = 0.0f64;
            for (p, &s) in probs.iter_mut().zip(&scores) {
                *p = (s - max_s).exp();
                sum += *p;
            }
            for p in &mut probs {
                *p /= sum;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f64;
                for (key, &p) in probs.iter().enumerate() {
                    acc += p * f64::from(r.v[key * hidden + h_off + d]);
                }
                out[query * hidden + h_off + d] = acc as f32;
            }
        }
    }
    out
}

fn verify_flow_kernels(d: &Device) -> Result<()> {
    let flow = cubin::module(&d.ctx, "flow")?;
    let heun = flow.load_function("heun_update_f32")?;
    let euler = flow.load_function("euler_blend_f32")?;
    let x0_fn = flow.load_function("flow_x0_f32")?;
    let resc_fn = flow.load_function("flow_rescale_f32")?;
    let n = 1029usize;
    let sample: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin() * 2.5).collect();
    let first: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.71 + 0.2).cos()).collect();
    let second: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.53 - 0.4).sin()).collect();
    let d_sample = d.stream.clone_htod(&sample)?;
    let d_first = d.stream.clone_htod(&first)?;
    let d_second = d.stream.clone_htod(&second)?;
    let mut d_out = d.stream.alloc_zeros::<f32>(n)?;
    let (sp, _sg) = d_sample.device_ptr(&d.stream);
    let (fp, _fg) = d_first.device_ptr(&d.stream);
    let (dp, _dg) = d_second.device_ptr(&d.stream);
    let count = n as u64;
    let step = 0.125f32;
    let cfg = LaunchConfig {
        grid_dim: (4, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    for use_second in [false, true] {
        let sec_ptr = if use_second { dp } else { 0u64 };
        {
            let (op, _og) = d_out.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&heun)
                    .arg(&sp)
                    .arg(&fp)
                    .arg(&sec_ptr)
                    .arg(&op)
                    .arg(&count)
                    .arg(&step)
                    .launch(cfg)?;
            }
        }
        d.stream.synchronize()?;
        let got = d.stream.clone_dtoh(&d_out)?;
        for i in 0..n {
            let slope = if use_second {
                0.5f32 * (first[i] + second[i])
            } else {
                first[i]
            };
            let want = sample[i] - step * slope;
            ensure!(
                got[i].to_bits() == want.to_bits(),
                "heun_update_f32 second={use_second} i={i} got={} want={want}",
                got[i]
            );
        }
    }
    let mut d_x = d.stream.clone_htod(&sample)?;
    let (s, r, q) = (0.35f32, 0.8f32, 0.2f32);
    {
        let (xp, _xg) = d_x.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&euler)
                .arg(&xp)
                .arg(&fp)
                .arg(&count)
                .arg(&s)
                .arg(&r)
                .arg(&q)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_e = d.stream.clone_dtoh(&d_x)?;
    for i in 0..n {
        let denoised = sample[i] + s * first[i];
        let want = r * sample[i] + q * denoised;
        ensure!(
            got_e[i].to_bits() == want.to_bits(),
            "euler_blend_f32 i={i} got={} want={want}",
            got_e[i]
        );
    }
    let (alpha, beta) = (1.15f32, 0.65f32);
    for form in [0i32, 1i32] {
        {
            let (op, _og) = d_out.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&x0_fn)
                    .arg(&sp)
                    .arg(&fp)
                    .arg(&op)
                    .arg(&count)
                    .arg(&alpha)
                    .arg(&beta)
                    .arg(&form)
                    .launch(cfg)?;
            }
        }
        d.stream.synchronize()?;
        let got_x0 = d.stream.clone_dtoh(&d_out)?;
        for i in 0..n {
            let left = alpha * sample[i];
            let want = if form == 0 {
                left - beta * first[i]
            } else {
                (left - first[i]) / beta
            };
            ensure!(
                got_x0[i].to_bits() == want.to_bits(),
                "flow_x0_f32 form={form} i={i} got={} want={want}",
                got_x0[i]
            );
        }
    }
    let mut d_r = d.stream.clone_htod(&sample)?;
    let d_sp = d.stream.clone_htod(&[1.4f32])?;
    let d_sc = d.stream.clone_htod(&[0.8f32])?;
    let (spp, _spg) = d_sp.device_ptr(&d.stream);
    let (scp, _scg) = d_sc.device_ptr(&d.stream);
    let amount = 0.7f32;
    {
        let (rp, _rg) = d_r.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&resc_fn)
                .arg(&rp)
                .arg(&spp)
                .arg(&scp)
                .arg(&count)
                .arg(&amount)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_r = d.stream.clone_dtoh(&d_r)?;
    let scale = 1.4f32 / 0.8f32;
    let one_minus = 1.0f32 - amount;
    for (i, (&got_v, &s_v)) in got_r.iter().zip(&sample).enumerate() {
        let want = amount * (s_v * scale) + one_minus * s_v;
        ensure!(
            got_v.to_bits() == want.to_bits(),
            "flow_rescale_f32 i={i} got={got_v} want={want}"
        );
    }
    // Unaligned (+4 B) scalar fallback parity across all four flow kernels.
    let unaligned_count = (n - 1) as u64;
    let sp_u = sp + 4;
    let fp_u = fp + 4;
    let dp_u = dp + 4;
    {
        let (op, _og) = d_out.device_ptr_mut(&d.stream);
        let op_u = op + 4;
        unsafe {
            d.stream
                .launch_builder(&heun)
                .arg(&sp_u)
                .arg(&fp_u)
                .arg(&dp_u)
                .arg(&op_u)
                .arg(&unaligned_count)
                .arg(&step)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_uh = d.stream.clone_dtoh(&d_out)?;
    for i in 1..n {
        let want = sample[i] - step * (0.5f32 * (first[i] + second[i]));
        ensure!(
            got_uh[i].to_bits() == want.to_bits(),
            "heun_update_f32 unaligned i={i} got={} want={want}",
            got_uh[i]
        );
    }
    let mut d_xu = d.stream.clone_htod(&sample)?;
    {
        let (xp, _xg) = d_xu.device_ptr_mut(&d.stream);
        let xp_u = xp + 4;
        unsafe {
            d.stream
                .launch_builder(&euler)
                .arg(&xp_u)
                .arg(&fp_u)
                .arg(&unaligned_count)
                .arg(&s)
                .arg(&r)
                .arg(&q)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_ue = d.stream.clone_dtoh(&d_xu)?;
    for i in 1..n {
        let want = r * sample[i] + q * (sample[i] + s * first[i]);
        ensure!(
            got_ue[i].to_bits() == want.to_bits(),
            "euler_blend_f32 unaligned i={i} got={} want={want}",
            got_ue[i]
        );
    }
    {
        let (op, _og) = d_out.device_ptr_mut(&d.stream);
        let op_u = op + 4;
        let form = 1i32;
        unsafe {
            d.stream
                .launch_builder(&x0_fn)
                .arg(&sp_u)
                .arg(&fp_u)
                .arg(&op_u)
                .arg(&unaligned_count)
                .arg(&alpha)
                .arg(&beta)
                .arg(&form)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_ux0 = d.stream.clone_dtoh(&d_out)?;
    for i in 1..n {
        let want = (alpha * sample[i] - first[i]) / beta;
        ensure!(
            got_ux0[i].to_bits() == want.to_bits(),
            "flow_x0_f32 unaligned i={i} got={} want={want}",
            got_ux0[i]
        );
    }
    let mut d_ru = d.stream.clone_htod(&sample)?;
    {
        let (rp, _rg) = d_ru.device_ptr_mut(&d.stream);
        let rp_u = rp + 4;
        unsafe {
            d.stream
                .launch_builder(&resc_fn)
                .arg(&rp_u)
                .arg(&spp)
                .arg(&scp)
                .arg(&unaligned_count)
                .arg(&amount)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_ur = d.stream.clone_dtoh(&d_ru)?;
    for i in 1..n {
        let want = amount * (sample[i] * scale) + one_minus * sample[i];
        ensure!(
            got_ur[i].to_bits() == want.to_bits(),
            "flow_rescale_f32 unaligned i={i} got={} want={want}",
            got_ur[i]
        );
    }
    println!("VEC_GPU_FLOW count={n} unaligned_count={unaligned_count} exact_0ulp=true");
    Ok(())
}

fn verify_per_layer_projection(d: &Device) -> Result<()> {
    let embed = cubin::module(&d.ctx, "embed")?.load_function("per_layer_projection")?;
    let rows = 3usize;
    let layers = 4usize;
    let cs = 0.75f32;
    let eps = 1e-6f32;
    for width in [128usize, 256usize, 320usize] {
        let ctx_h: Vec<bf16> = (0..rows * layers * width)
            .map(|i| bf16::from_f32(((i as f32) * 0.23).sin() * 1.3))
            .collect();
        let wn_h: Vec<bf16> = (0..width)
            .map(|i| bf16::from_f32(0.8 + 0.3 * ((i as f32) * 0.19).cos()))
            .collect();
        let d_ctx = d.stream.clone_htod(&ctx_h)?;
        let d_wn = d.stream.clone_htod(&wn_h)?;
        let mut d_out = d.stream.alloc_zeros::<bf16>(rows * layers * width)?;
        let (cp, _cg) = d_ctx.device_ptr(&d.stream);
        let (wp, _wg) = d_wn.device_ptr(&d.stream);
        let (rows_i, layers_i, width_i) = (rows as i32, layers as i32, width as i32);
        {
            let (op, _og) = d_out.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&embed)
                    .arg(&cp)
                    .arg(&wp)
                    .arg(&op)
                    .arg(&rows_i)
                    .arg(&layers_i)
                    .arg(&width_i)
                    .arg(&cs)
                    .arg(&eps)
                    .launch(LaunchConfig {
                        grid_dim: ((rows * layers) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        d.stream.synchronize()?;
        let got = d.stream.clone_dtoh(&d_out)?;
        let cs_bf = bf16::from_f32(cs);
        let mut max_abs = 0.0f64;
        for r in 0..rows {
            for l in 0..layers {
                let c_base = (r * layers + l) * width;
                let o_base = (l * rows + r) * width;
                let mut sum = 0.0f64;
                let mut xs = Vec::with_capacity(width);
                for j in 0..width {
                    let x = f64::from(
                        bf16::from_f32(ctx_h[c_base + j].to_f32() * cs_bf.to_f32()).to_f32(),
                    );
                    sum += x * x;
                    xs.push(x);
                }
                let rstd = 1.0 / (sum / width as f64 + f64::from(eps)).sqrt();
                for (j, &x) in xs.iter().enumerate() {
                    let want = bf16::from_f32((x * rstd * f64::from(wn_h[j].to_f32())) as f32);
                    let diff =
                        (f64::from(got[o_base + j].to_f32()) - f64::from(want.to_f32())).abs();
                    max_abs = max_abs.max(diff);
                }
            }
        }
        ensure!(
            max_abs <= 1.6e-2,
            "per_layer_projection width={width} max_abs={max_abs:e}"
        );
        println!("VEC_GPU_PLE width={width} max_abs={max_abs:e}");
    }
    Ok(())
}

fn verify_speech_relative_attention(d: &Device) -> Result<()> {
    let speech =
        cubin::module(&d.ctx, "speech_ops")?.load_function("speech_relative_attention_f32")?;
    for (head_dim, rows, key_rows, chunk, left, right) in [
        (64usize, 19usize, 19usize, 0usize, 0usize, 0usize),
        (128usize, 17usize, 17usize, 0usize, 0usize, 0usize),
        (64usize, 9usize, 25usize, 6usize, 2usize, 1usize),
    ] {
        let heads = 2usize;
        let hidden = heads * head_dim;
        let scaling = (head_dim as f32).powf(-0.5);
        let q: Vec<f32> = (0..rows * hidden)
            .map(|i| ((i as f32) * 0.29).sin() * 0.5)
            .collect();
        let k: Vec<f32> = (0..key_rows * hidden)
            .map(|i| ((i as f32) * 0.41 + 0.3).cos() * 0.5)
            .collect();
        let v: Vec<f32> = (0..key_rows * hidden)
            .map(|i| ((i as f32) * 0.17 - 0.2).sin() * 0.6)
            .collect();
        let rel: Vec<f32> = (0..(2 * key_rows - 1) * hidden)
            .map(|i| ((i as f32) * 0.31 + 0.1).sin() * 0.4)
            .collect();
        let bu: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.57).cos() * 0.2)
            .collect();
        let bv: Vec<f32> = (0..hidden)
            .map(|i| ((i as f32) * 0.61).sin() * 0.2)
            .collect();
        let mut mask = vec![1u8; key_rows];
        mask[key_rows - 1] = 0;
        if key_rows > 4 {
            mask[2] = 0;
        }
        let d_q = d.stream.clone_htod(&q)?;
        let d_k = d.stream.clone_htod(&k)?;
        let d_v = d.stream.clone_htod(&v)?;
        let d_rel = d.stream.clone_htod(&rel)?;
        let d_bu = d.stream.clone_htod(&bu)?;
        let d_bv = d.stream.clone_htod(&bv)?;
        let d_mask = d.stream.clone_htod(&mask)?;
        let mut d_out = d.stream.alloc_zeros::<f32>(rows * hidden)?;
        let (qp, _qg) = d_q.device_ptr(&d.stream);
        let (kp, _kg) = d_k.device_ptr(&d.stream);
        let (vp, _vg) = d_v.device_ptr(&d.stream);
        let (rp, _rg) = d_rel.device_ptr(&d.stream);
        let (bup, _bug) = d_bu.device_ptr(&d.stream);
        let (bvp, _bvg) = d_bv.device_ptr(&d.stream);
        let (mp, _mg) = d_mask.device_ptr(&d.stream);
        let (rows_u, heads_u, hd_u) = (rows as u32, heads as u32, head_dim as u32);
        let (ch_u, lc_u, rc_u, kr_u) = (chunk as u32, left as u32, right as u32, key_rows as u32);
        let (qoff, kvoff) = (0i64, 0i64);
        let (vk_u, lanes_u, slide_u) = (key_rows as u32, 1u32, 0u32);
        let smem = ((8 + key_rows) * 4) as u32;
        {
            let (op, _og) = d_out.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&speech)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&rp)
                    .arg(&bup)
                    .arg(&bvp)
                    .arg(&mp)
                    .arg(&op)
                    .arg(&rows_u)
                    .arg(&heads_u)
                    .arg(&hd_u)
                    .arg(&scaling)
                    .arg(&ch_u)
                    .arg(&lc_u)
                    .arg(&rc_u)
                    .arg(&kr_u)
                    .arg(&qoff)
                    .arg(&kvoff)
                    .arg(&vk_u)
                    .arg(&lanes_u)
                    .arg(&slide_u)
                    .launch(LaunchConfig {
                        grid_dim: (rows_u, heads_u, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: smem,
                    })?;
            }
        }
        d.stream.synchronize()?;
        let got = d.stream.clone_dtoh(&d_out)?;
        let want = speech_rel_attn_ref(&SpeechAttnRef {
            q: &q,
            k: &k,
            v: &v,
            rel: &rel,
            bu: &bu,
            bv: &bv,
            mask: &mask,
            dims: [rows, key_rows, heads, head_dim],
            win: [chunk, left, right],
            scaling,
        });
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            max_abs <= 1e-5,
            "speech_relative_attention_f32 hd={head_dim} chunk={chunk} max_abs={max_abs:e}"
        );
        // Discriminating control: negating bias_u shifts output materially.
        let bu_ctrl: Vec<f32> = bu.iter().map(|x| -x).collect();
        let ctrl = speech_rel_attn_ref(&SpeechAttnRef {
            q: &q,
            k: &k,
            v: &v,
            rel: &rel,
            bu: &bu_ctrl,
            bv: &bv,
            mask: &mask,
            dims: [rows, key_rows, heads, head_dim],
            win: [chunk, left, right],
            scaling,
        });
        let ctrl_diff = got
            .iter()
            .zip(&ctrl)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            ctrl_diff > 1e-3,
            "speech_relative_attention_f32 bias_u control escaped: diff={ctrl_diff:e}"
        );
        println!(
            "VEC_GPU_SPEECH hd={head_dim} rows={rows} keys={key_rows} chunk={chunk} max_abs={max_abs:e} ctrl={ctrl_diff:e}"
        );
    }
    // High key_rows SMEM boundary (48,832 B <= 49,152 B default dynamic limit, 0 B static SMEM).
    let (rows, key_rows, heads, head_dim) = (1usize, 12_200usize, 1usize, 64usize);
    let d_q = d.stream.alloc_zeros::<f32>(rows * head_dim)?;
    let d_k = d.stream.alloc_zeros::<f32>(key_rows * head_dim)?;
    let d_v = d.stream.alloc_zeros::<f32>(key_rows * head_dim)?;
    let d_rel = d.stream.alloc_zeros::<f32>((2 * key_rows - 1) * head_dim)?;
    let d_bu = d.stream.alloc_zeros::<f32>(head_dim)?;
    let d_bv = d.stream.alloc_zeros::<f32>(head_dim)?;
    let d_mask = d.stream.clone_htod(&vec![1u8; key_rows])?;
    let mut d_out = d.stream.alloc_zeros::<f32>(rows * head_dim)?;
    let (qp, _qg) = d_q.device_ptr(&d.stream);
    let (kp, _kg) = d_k.device_ptr(&d.stream);
    let (vp, _vg) = d_v.device_ptr(&d.stream);
    let (rp, _rg) = d_rel.device_ptr(&d.stream);
    let (bup, _bug) = d_bu.device_ptr(&d.stream);
    let (bvp, _bvg) = d_bv.device_ptr(&d.stream);
    let (mp, _mg) = d_mask.device_ptr(&d.stream);
    let (op, _og) = d_out.device_ptr_mut(&d.stream);
    let (rows_u, heads_u, hd_u, scaling) = (1u32, heads as u32, head_dim as u32, 0.125f32);
    let (ch_u, lc_u, rc_u, kr_u) = (16u32, 2u32, 0u32, key_rows as u32);
    let (qoff, kvoff, vk_u, lanes_u, slide_u) = (0i64, 0i64, key_rows as u32, 1u32, 0u32);
    let smem = ((8 + key_rows) * 4) as u32;
    unsafe {
        d.stream
            .launch_builder(&speech)
            .arg(&qp)
            .arg(&kp)
            .arg(&vp)
            .arg(&rp)
            .arg(&bup)
            .arg(&bvp)
            .arg(&mp)
            .arg(&op)
            .arg(&rows_u)
            .arg(&heads_u)
            .arg(&hd_u)
            .arg(&scaling)
            .arg(&ch_u)
            .arg(&lc_u)
            .arg(&rc_u)
            .arg(&kr_u)
            .arg(&qoff)
            .arg(&kvoff)
            .arg(&vk_u)
            .arg(&lanes_u)
            .arg(&slide_u)
            .launch(LaunchConfig {
                grid_dim: (rows_u, heads_u, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem,
            })?;
    }
    d.stream.synchronize()?;
    println!("VEC_GPU_SPEECH_SMEM_BOUNDARY key_rows={key_rows} dyn_smem={smem} ok=true");
    Ok(())
}

#[test]
#[ignore = "GPU lease; verifies vectorized flow, per_layer_projection, and speech_relative_attention_f32 parity and SMEM budget"]
fn vec_flow_embed_speech_parity_gpu() -> Result<()> {
    let d = Device::new(0)?;
    verify_flow_kernels(&d)?;
    verify_per_layer_projection(&d)?;
    verify_speech_relative_attention(&d)?;
    Ok(())
}

fn verify_add_rmsnorm_capture(d: &Device) -> Result<()> {
    let func =
        cubin::module(&d.ctx, "add_rmsnorm_capture")?.load_function("add_rmsnorm_capture")?;
    // hidden=128 exercises the register-cached st_vec_bf16 path; hidden=4096 exercises the uncached path.
    for (rows, hidden, pitch, col) in [(4usize, 128usize, 144usize, 8usize), (2, 4096, 4104, 8)] {
        let eps = 1e-5f32;
        let x: Vec<bf16> = (0..rows * hidden)
            .map(|i| bf16::from_f32(((i * 19 + 7) % 37) as f32 * 0.0625 - 1.1))
            .collect();
        let res: Vec<bf16> = (0..rows * hidden)
            .map(|i| bf16::from_f32(((i * 23 + 3) % 31) as f32 * 0.05 - 0.75))
            .collect();
        let w: Vec<bf16> = (0..hidden)
            .map(|i| bf16::from_f32(0.7 + ((i * 11 + 5) % 17) as f32 * 0.04))
            .collect();
        let d_x = d.stream.clone_htod(&x)?;
        let d_res = d.stream.clone_htod(&res)?;
        let d_w = d.stream.clone_htod(&w)?;
        let mut d_y = d
            .stream
            .clone_htod(&vec![bf16::from_f32(0.0); rows * hidden])?;
        let mut d_ro = d
            .stream
            .clone_htod(&vec![bf16::from_f32(0.0); rows * hidden])?;
        let mut d_cap = d
            .stream
            .clone_htod(&vec![bf16::from_f32(0.0); rows * pitch])?;
        let (ri, hi, pi, ci, mode, base, null_meta) = (
            rows as i32,
            hidden as i32,
            pitch as i32,
            col as i32,
            0i32,
            0i32,
            0u64,
        );
        {
            let (xp, _xg) = d_x.device_ptr(&d.stream);
            let (rp, _rg) = d_res.device_ptr(&d.stream);
            let (wp, _wg) = d_w.device_ptr(&d.stream);
            let (yp, _yg) = d_y.device_ptr_mut(&d.stream);
            let (rop, _rog) = d_ro.device_ptr_mut(&d.stream);
            let (cp, _cg) = d_cap.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&func)
                    .arg(&xp)
                    .arg(&rp)
                    .arg(&wp)
                    .arg(&yp)
                    .arg(&rop)
                    .arg(&cp)
                    .arg(&ri)
                    .arg(&hi)
                    .arg(&eps)
                    .arg(&pi)
                    .arg(&ci)
                    .arg(&mode)
                    .arg(&null_meta)
                    .arg(&base)
                    .launch(LaunchConfig {
                        grid_dim: (rows as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        d.stream.synchronize()?;
        let got_y = d.stream.clone_dtoh(&d_y)?;
        let got_ro = d.stream.clone_dtoh(&d_ro)?;
        let got_cap = d.stream.clone_dtoh(&d_cap)?;
        let mut max_y = 0.0f64;
        let mut max_ro = 0.0f64;
        for r in 0..rows {
            let mut sum_sq = 0.0f64;
            let mut added = vec![0.0f64; hidden];
            for j in 0..hidden {
                let s =
                    f64::from(x[r * hidden + j].to_f32()) + f64::from(res[r * hidden + j].to_f32());
                added[j] = s;
                sum_sq += s * s;
                let er = (f64::from(got_ro[r * hidden + j].to_f32()) - s).abs();
                let ec = (f64::from(got_cap[r * pitch + col + j].to_f32()) - s).abs();
                max_ro = max_ro.max(er).max(ec);
            }
            let inv = 1.0 / (sum_sq / hidden as f64 + f64::from(eps)).sqrt();
            for (j, (&a, &wv)) in added.iter().zip(&w).enumerate() {
                let want = a * inv * f64::from(wv.to_f32());
                max_y = max_y.max((f64::from(got_y[r * hidden + j].to_f32()) - want).abs());
            }
        }
        println!(
            "VEC_GPU_ADD_RMSNORM rows={rows} hidden={hidden} max_y={max_y:e} max_res={max_ro:e}"
        );
        ensure!(
            max_y < 2.5e-2 && max_ro < 2.0e-2,
            "add_rmsnorm_capture hidden={hidden} max_y={max_y} max_ro={max_ro}"
        );
    }
    Ok(())
}

fn verify_sum_argmax(d: &Device) -> Result<()> {
    let func = cubin::module(&d.ctx, "markov")?.load_function("sum_argmax")?;
    let vocab = 1029usize;
    let mut base: Vec<bf16> = (0..vocab)
        .map(|i| bf16::from_f32(((i * 13 + 5) % 41) as f32 * 0.05 - 1.0))
        .collect();
    let mut bias: Vec<bf16> = (0..vocab)
        .map(|i| bf16::from_f32(((i * 17 + 11) % 29) as f32 * 0.05 - 0.7))
        .collect();
    // Tied global maximum at indices 17 and 521; lowest index 17 must win.
    base[17] = bf16::from_f32(3.5);
    bias[17] = bf16::from_f32(1.5);
    base[521] = bf16::from_f32(2.5);
    bias[521] = bf16::from_f32(2.5);
    let d_base = d.stream.clone_htod(&base)?;
    let d_bias = d.stream.clone_htod(&bias)?;
    let mut d_scores_f32 = d.stream.clone_htod(&vec![0.0f32; vocab])?;
    let mut d_scores_bf16 = d.stream.clone_htod(&vec![bf16::from_f32(0.0); vocab])?;
    let mut d_tok = d.stream.clone_htod(&[u32::MAX])?;
    let vi = vocab as i32;
    let cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1024, 1, 1),
        shared_mem_bytes: 0,
    };
    let (bp, _bg) = d_base.device_ptr(&d.stream);
    let (bip, _big) = d_bias.device_ptr(&d.stream);
    // rounding=1 (F32 scores)
    {
        let (sp, _sg) = d_scores_f32.device_ptr_mut(&d.stream);
        let (tp, _tg) = d_tok.device_ptr_mut(&d.stream);
        let rounding = 1i32;
        unsafe {
            d.stream
                .launch_builder(&func)
                .arg(&bp)
                .arg(&bip)
                .arg(&sp)
                .arg(&tp)
                .arg(&vi)
                .arg(&rounding)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_f32 = d.stream.clone_dtoh(&d_scores_f32)?;
    let tok_r1 = d.stream.clone_dtoh(&d_tok)?[0];
    let mut max_err_f32 = 0.0f64;
    for ((&b, &bi), &gs) in base.iter().zip(&bias).zip(&got_f32) {
        let want = f64::from(b.to_f32()) + f64::from(bi.to_f32());
        max_err_f32 = max_err_f32.max((f64::from(gs) - want).abs());
    }
    // rounding=0 (BF16 scores)
    {
        let (sp, _sg) = d_scores_bf16.device_ptr_mut(&d.stream);
        let (tp, _tg) = d_tok.device_ptr_mut(&d.stream);
        let rounding = 0i32;
        unsafe {
            d.stream
                .launch_builder(&func)
                .arg(&bp)
                .arg(&bip)
                .arg(&sp)
                .arg(&tp)
                .arg(&vi)
                .arg(&rounding)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let got_bf16 = d.stream.clone_dtoh(&d_scores_bf16)?;
    let tok_r0 = d.stream.clone_dtoh(&d_tok)?[0];
    let mut max_err_bf16 = 0.0f64;
    for ((&b, &bi), &gs) in base.iter().zip(&bias).zip(&got_bf16) {
        let want = bf16::from_f32(b.to_f32() + bi.to_f32()).to_f32();
        max_err_bf16 = max_err_bf16.max((f64::from(gs.to_f32()) - f64::from(want)).abs());
    }
    // scores=nullptr with rounding=0
    {
        let null_scores = 0u64;
        let (tp, _tg) = d_tok.device_ptr_mut(&d.stream);
        let rounding = 0i32;
        unsafe {
            d.stream
                .launch_builder(&func)
                .arg(&bp)
                .arg(&bip)
                .arg(&null_scores)
                .arg(&tp)
                .arg(&vi)
                .arg(&rounding)
                .launch(cfg)?;
        }
    }
    d.stream.synchronize()?;
    let tok_null = d.stream.clone_dtoh(&d_tok)?[0];
    println!(
        "VEC_GPU_SUM_ARGMAX vocab={vocab} tok_r1={tok_r1} tok_r0={tok_r0} tok_null={tok_null} err_f32={max_err_f32:e} err_bf16={max_err_bf16:e}"
    );
    ensure!(
        tok_r1 == 17 && tok_r0 == 17 && tok_null == 17 && max_err_f32 < 1e-6 && max_err_bf16 == 0.0,
        "sum_argmax tok=({tok_r1},{tok_r0},{tok_null}) err=({max_err_f32},{max_err_bf16})"
    );
    Ok(())
}

fn host_e8m0_decode(code: u8) -> f32 {
    let bits = if code == 0xff {
        0x7fc0_0000u32
    } else if code == 0 {
        0x0040_0000u32
    } else {
        u32::from(code) << 23
    };
    f32::from_bits(bits)
}

fn host_e4m3_decode(code: u8) -> f32 {
    let sign = u32::from(code & 0x80) << 24;
    let mag = u32::from(code & 0x7f);
    if mag == 0x7f {
        return f32::from_bits(sign | 0x7fc0_0000);
    }
    let e = mag >> 3;
    let m = mag & 7;
    if e == 0 {
        f32::from_bits((m as f32 * (1.0f32 / 512.0f32)).to_bits() | sign)
    } else {
        f32::from_bits(sign | ((e + 120) << 23) | (m << 20))
    }
}

fn host_e2m1_decode(code: u8) -> f32 {
    let mag = code & 7;
    let val = match mag {
        0..=3 => f32::from(mag) * 0.5,
        4 => 2.0,
        5 => 3.0,
        6 => 4.0,
        _ => 6.0,
    };
    f32::from_bits(val.to_bits() | (u32::from(code & 8) << 28))
}

fn verify_fp8_lookup(d: &Device) -> Result<()> {
    let m = cubin::module(&d.ctx, "quantize")?;
    // fp8_lookup_prepare and fp8_lookup_decode call modified lookup_value; fp8_lookup_prepare_vec8 is the unmodified baseline.
    let cand_fn = m.load_function("fp8_lookup_prepare")?;
    let base_fn = m.load_function("fp8_lookup_prepare_vec8")?;
    let dec_fn = m.load_function("fp8_lookup_decode")?;
    let (rows, lookups, width) = (2usize, 3usize, 256usize);
    let nrec = rows * lookups;
    let mut records = vec![0u8; nrec * 264];
    for r in 0..nrec {
        for j in 0..256 {
            let raw = ((r * 53 + j * 19 + 11) % 251) as u8;
            records[r * 264 + j] = if (raw & 0x7f) == 0x7f { raw ^ 1 } else { raw };
        }
        for g in 0..8 {
            records[r * 264 + 256 + g] = if r == 0 && g == 0 {
                0u8
            } else {
                120 + ((r * 7 + g * 3) % 15) as u8
            };
        }
    }
    let meta: [i32; 8] = [0, rows as i32, rows as i32, 4, 1, 0, 0, 0];
    let d_rec = d.stream.clone_htod(&records)?;
    let d_meta = d.stream.clone_htod(&meta)?;
    let mut d_codes_cand = d.stream.clone_htod(&vec![0u8; nrec * width])?;
    let mut d_scales_cand = d.stream.clone_htod(&vec![0u8; nrec * 8])?;
    let mut d_codes_base = d.stream.clone_htod(&vec![0u8; nrec * width])?;
    let mut d_scales_base = d.stream.clone_htod(&vec![0u8; nrec * 8])?;
    let mut d_dec = d
        .stream
        .clone_htod(&vec![bf16::from_f32(0.0); nrec * width])?;
    let (ri, li, wi) = (rows as i32, lookups as i32, width as i32);
    {
        let (rp, _rg) = d_rec.device_ptr(&d.stream);
        let (mp, _mg) = d_meta.device_ptr(&d.stream);
        let (ccp, _ccg) = d_codes_cand.device_ptr_mut(&d.stream);
        let (scp, _scg) = d_scales_cand.device_ptr_mut(&d.stream);
        let (cbp, _cbg) = d_codes_base.device_ptr_mut(&d.stream);
        let (sbp, _sbg) = d_scales_base.device_ptr_mut(&d.stream);
        let (dp, _dg) = d_dec.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&cand_fn)
                .arg(&rp)
                .arg(&ccp)
                .arg(&scp)
                .arg(&mp)
                .arg(&ri)
                .arg(&li)
                .arg(&wi)
                .launch(LaunchConfig {
                    grid_dim: (nrec as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            d.stream
                .launch_builder(&base_fn)
                .arg(&rp)
                .arg(&cbp)
                .arg(&sbp)
                .arg(&mp)
                .arg(&ri)
                .arg(&li)
                .arg(&wi)
                .launch(LaunchConfig {
                    grid_dim: (nrec as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            d.stream
                .launch_builder(&dec_fn)
                .arg(&rp)
                .arg(&dp)
                .arg(&mp)
                .arg(&ri)
                .arg(&li)
                .arg(&wi)
                .launch(LaunchConfig {
                    grid_dim: (nrec as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
    }
    d.stream.synchronize()?;
    let cc = d.stream.clone_dtoh(&d_codes_cand)?;
    let sc = d.stream.clone_dtoh(&d_scales_cand)?;
    let cb = d.stream.clone_dtoh(&d_codes_base)?;
    let sb = d.stream.clone_dtoh(&d_scales_base)?;
    let dec = d.stream.clone_dtoh(&d_dec)?;
    ensure!(
        cc == cb && sc == sb,
        "fp8_lookup_prepare differs from unmodified fp8_lookup_prepare_vec8 baseline"
    );
    for r in 0..nrec {
        for j in 0..width {
            let code = records[r * 264 + j];
            let scale = records[r * 264 + 256 + (j >> 5)];
            let want = bf16::from_f32(host_e4m3_decode(code) * host_e8m0_decode(scale));
            let got = dec[r * width + j];
            ensure!(
                got.to_bits() == want.to_bits(),
                "fp8_lookup_decode mismatch at ({r},{j}): got={got} want={want}"
            );
        }
    }
    println!(
        "VEC_GPU_QUANTIZE records={nrec} prepare_exact=true decode_exact_0ulp=true subnormal_scale0=true"
    );
    Ok(())
}

fn verify_sample_vec_kernels(d: &Device) -> Result<()> {
    let m = cubin::module(&d.ctx, "sample")?;
    let sm_fn = m.load_function("softmax_rows_dual")?;
    let lm_fn = m.load_function("lm_head_f32")?;
    let ent_fn = m.load_function("row_entropy_f32")?;
    let arg_fn = m.load_function("argmax_rows_f32")?;

    // softmax_rows_dual: aligned float4 body + scalar tail
    let (rows, vocab) = (3usize, 263usize);
    let logits: Vec<f32> = (0..rows * vocab)
        .map(|i| (((i * 29 + 13) % 53) as f32 - 26.0) * 0.125)
        .collect();
    let d_in = d.stream.clone_htod(&logits)?;
    let mut d_p = d.stream.clone_htod(&vec![0.0f32; rows * vocab])?;
    let mut d_pb = d
        .stream
        .clone_htod(&vec![bf16::from_f32(0.0); rows * vocab])?;
    let (ri, vl) = (rows as i32, vocab as i64);
    {
        let (ip, _ig) = d_in.device_ptr(&d.stream);
        let (pp, _pg) = d_p.device_ptr_mut(&d.stream);
        let (pbp, _pbg) = d_pb.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&sm_fn)
                .arg(&ip)
                .arg(&pp)
                .arg(&pbp)
                .arg(&ri)
                .arg(&vl)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
    }
    d.stream.synchronize()?;
    let got_p = d.stream.clone_dtoh(&d_p)?;
    let got_pb = d.stream.clone_dtoh(&d_pb)?;
    let mut sm_err = 0.0f64;
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denom: f64 = row
            .iter()
            .map(|&v| (f64::from(v) - f64::from(mx)).exp())
            .sum();
        for (c, &v) in row.iter().enumerate() {
            let want = (f64::from(v) - f64::from(mx)).exp() / denom;
            sm_err = sm_err.max((f64::from(got_p[r * vocab + c]) - want).abs());
            ensure!(
                (f64::from(got_pb[r * vocab + c].to_f32()) - want).abs() < 2e-3,
                "softmax_rows_dual bf16 mismatch at ({r},{c})"
            );
        }
    }
    ensure!(sm_err < 1e-6, "softmax_rows_dual max_err={sm_err}");

    // lm_head_f32: uint4 BF16x8 path
    let (lm_v, lm_h) = (17usize, 136usize);
    let x: Vec<bf16> = (0..lm_h)
        .map(|i| bf16::from_f32(((i * 11 + 3) % 23) as f32 * 0.1 - 1.1))
        .collect();
    let w: Vec<bf16> = (0..lm_v * lm_h)
        .map(|i| bf16::from_f32(((i * 17 + 7) % 31) as f32 * 0.05 - 0.75))
        .collect();
    let d_x = d.stream.clone_htod(&x)?;
    let d_w = d.stream.clone_htod(&w)?;
    let mut d_lm = d.stream.clone_htod(&vec![0.0f32; lm_v])?;
    let (lvi, lhi) = (lm_v as i32, lm_h as i32);
    {
        let (xp, _xg) = d_x.device_ptr(&d.stream);
        let (wp, _wg) = d_w.device_ptr(&d.stream);
        let (lp, _lg) = d_lm.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&lm_fn)
                .arg(&xp)
                .arg(&wp)
                .arg(&lp)
                .arg(&lvi)
                .arg(&lhi)
                .launch(LaunchConfig {
                    grid_dim: (lm_v as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
    }
    d.stream.synchronize()?;
    let got_lm = d.stream.clone_dtoh(&d_lm)?;
    let mut lm_err = 0.0f64;
    for (r, &g) in got_lm.iter().enumerate() {
        let mut want = 0.0f64;
        for (j, &xv) in x.iter().enumerate() {
            want += f64::from(xv.to_f32()) * f64::from(w[r * lm_h + j].to_f32());
        }
        lm_err = lm_err.max((f64::from(g) - want).abs());
    }
    ensure!(lm_err < 1e-4, "lm_head_f32 max_err={lm_err}");

    // row_entropy_f32 & argmax_rows_f32 (vocab % 16 == 0 for entropy; tied max + tail for argmax)
    let (erows, evoc) = (3usize, 512usize);
    let elog: Vec<f32> = (0..erows * evoc)
        .map(|i| (((i * 31 + 5) % 47) as f32 - 23.0) * 0.1)
        .collect();
    let d_el = d.stream.clone_htod(&elog)?;
    let mut d_ent = d.stream.clone_htod(&vec![0.0f32; erows])?;
    let (eri, evl, vt) = (erows as i32, evoc as i64, 256i32);
    {
        let (elp, _elg) = d_el.device_ptr(&d.stream);
        let (ep, _eg) = d_ent.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&ent_fn)
                .arg(&elp)
                .arg(&ep)
                .arg(&eri)
                .arg(&evl)
                .arg(&vt)
                .launch(LaunchConfig {
                    grid_dim: (erows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
    }
    d.stream.synchronize()?;
    let got_ent = d.stream.clone_dtoh(&d_ent)?;
    let mut ent_err = 0.0f64;
    for (r, &g) in got_ent.iter().enumerate() {
        let row = &elog[r * evoc..(r + 1) * evoc];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut z = 0.0f64;
        let mut dev = 0.0f64;
        for &v in row {
            let d0 = f64::from(v) - f64::from(mx);
            let e = d0.exp();
            z += e;
            dev += e * d0;
        }
        let want = z.ln() - dev / z;
        ent_err = ent_err.max((f64::from(g) - want).abs());
    }
    ensure!(ent_err < 1e-4, "row_entropy_f32 max_err={ent_err}");

    let (arows, avoc) = (5usize, 1029usize);
    let mut alog: Vec<f32> = (0..arows * avoc)
        .map(|i| (((i * 23 + 9) % 59) as f32 - 30.0) * 0.05)
        .collect();
    // Row 4 starts at byte offset 4 * 1029 * 4 = 16464 (16B-aligned) with tail winner 1028.
    let expected_idx = [19i32, 1028i32, 0i32, 513i32, 1028i32];
    alog[19] = 4.25;
    alog[777] = 4.25;
    alog[avoc + 1028] = 5.0;
    alog[2 * avoc] = 4.75;
    alog[3 * avoc + 513] = 4.5;
    alog[3 * avoc + 514] = 4.5;
    alog[4 * avoc + 1028] = 5.25;
    let d_al = d.stream.clone_htod(&alog)?;
    let mut d_arg = d.stream.clone_htod(&vec![-1i32; arows])?;
    let (ari, avl) = (arows as i32, avoc as i64);
    {
        let (alp, _alg) = d_al.device_ptr(&d.stream);
        let (ap, _ag) = d_arg.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&arg_fn)
                .arg(&alp)
                .arg(&ap)
                .arg(&ari)
                .arg(&avl)
                .arg(&vt)
                .launch(LaunchConfig {
                    grid_dim: (arows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
    }
    d.stream.synchronize()?;
    let got_arg = d.stream.clone_dtoh(&d_arg)?;
    ensure!(
        got_arg == expected_idx,
        "argmax_rows_f32 got={got_arg:?} want={expected_idx:?}"
    );
    println!(
        "VEC_GPU_SAMPLE softmax_err={sm_err:e} lm_head_err={lm_err:e} entropy_err={ent_err:e} argmax={got_arg:?}"
    );
    Ok(())
}

fn verify_guided_topk_bf16(d: &Device) -> Result<()> {
    let func = cubin::module(&d.ctx, "sample")?.load_function("guided_topk_bf16")?;
    let (vocab, begin, count, extra, cond_k, sample_k, scale) = (
        263usize, 17usize, 180usize, 5usize, 40usize, 12usize, 1.75f32,
    );
    let size = count + 1;
    let mut logits: Vec<bf16> = (0..2 * vocab)
        .map(|i| bf16::from_f32(((i * 37 + 13) % 89) as f32 * 0.08 - 3.2))
        .collect();
    // Ensure the extra token dominates both conditional_k and sample_k for the control.
    logits[extra] = bf16::from_f32(6.5);
    logits[vocab + extra] = bf16::from_f32(2.0);
    let run_once = |data: &[bf16]| -> Result<(Vec<f32>, Vec<u8>, Vec<f32>)> {
        let d_log = d.stream.clone_htod(data)?;
        let mut d_probs = d.stream.clone_htod(&vec![0.0f32; vocab])?;
        let mut d_scratch = d.stream.clone_htod(&vec![0.0f32; 2 * size])?;
        let mut d_thr = d.stream.clone_htod(&[0.0f32; 2])?;
        let mut d_keep = d.stream.clone_htod(&vec![0u8; vocab])?;
        let (vi, bi, ci, ei, cki, ski) = (
            vocab as i32,
            begin as i32,
            count as i32,
            extra as i32,
            cond_k as i32,
            sample_k as i32,
        );
        {
            let (lp, _lg) = d_log.device_ptr(&d.stream);
            let (pp, _pg) = d_probs.device_ptr_mut(&d.stream);
            let (sp, _sg) = d_scratch.device_ptr_mut(&d.stream);
            let (tp, _tg) = d_thr.device_ptr_mut(&d.stream);
            let (kp, _kg) = d_keep.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&func)
                    .arg(&lp)
                    .arg(&pp)
                    .arg(&sp)
                    .arg(&tp)
                    .arg(&kp)
                    .arg(&vi)
                    .arg(&bi)
                    .arg(&ci)
                    .arg(&ei)
                    .arg(&cki)
                    .arg(&ski)
                    .arg(&scale)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        d.stream.synchronize()?;
        Ok((
            d.stream.clone_dtoh(&d_probs)?,
            d.stream.clone_dtoh(&d_keep)?,
            d.stream.clone_dtoh(&d_thr)?,
        ))
    };
    let (probs, keep, thr) = run_once(&logits)?;
    let mut cond_vals = Vec::with_capacity(size);
    let mut guided_vals = Vec::with_capacity(size);
    for i in 0..size {
        let id = if i < count { begin + i } else { extra };
        let c = logits[id].to_f32();
        let u = logits[vocab + id].to_f32();
        cond_vals.push(c);
        guided_vals.push(u + (c - u) * scale);
    }
    let mut cond_sorted = cond_vals.clone();
    cond_sorted.sort_by(|a, b| b.total_cmp(a));
    let cond_thr = cond_sorted[cond_k - 1];
    for (g, &c) in guided_vals.iter_mut().zip(&cond_vals) {
        if c < cond_thr {
            *g = -1e9f32;
        }
    }
    let mut guided_sorted = guided_vals.clone();
    guided_sorted.sort_by(|a, b| b.total_cmp(a));
    let samp_thr = guided_sorted[sample_k - 1];
    let mut want_keep = vec![0u8; vocab];
    let mut want_log = vec![f64::NEG_INFINITY; vocab];
    for (i, &g) in guided_vals.iter().enumerate() {
        let id = if i < count { begin + i } else { extra };
        if g >= samp_thr {
            want_keep[id] = 1;
            want_log[id] = f64::from(g);
        }
    }
    let mx = want_log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let denom: f64 = want_log
        .iter()
        .map(|&v| if v.is_finite() { (v - mx).exp() } else { 0.0 })
        .sum();
    let mut max_err = 0.0f64;
    for (i, (&gp, &gk)) in probs.iter().zip(&keep).enumerate() {
        ensure!(
            gk == want_keep[i],
            "guided_topk_bf16 keep mismatch at {i}: got={gk} want={}",
            want_keep[i]
        );
        let want = if want_log[i].is_finite() {
            (want_log[i] - mx).exp() / denom
        } else {
            0.0
        };
        max_err = max_err.max((f64::from(gp) - want).abs());
    }
    let mut perturbed = logits.clone();
    perturbed[extra] = bf16::from_f32(4.5);
    let (probs_ctrl, _, _) = run_once(&perturbed)?;
    let ctrl_delta = (f64::from(probs[extra]) - f64::from(probs_ctrl[extra])).abs();
    println!(
        "VEC_GPU_GUIDED_TOPK vocab={vocab} thr=({},{}) max_err={max_err:e} ctrl_delta={ctrl_delta:e}",
        thr[0], thr[1]
    );
    ensure!(
        thr[0] == cond_thr && thr[1] == samp_thr && max_err < 1e-6 && ctrl_delta > 1e-2,
        "guided_topk_bf16 thr={thr:?} want=({cond_thr},{samp_thr}) max_err={max_err} ctrl_delta={ctrl_delta}"
    );
    Ok(())
}

fn verify_index_score_fp4_128(d: &Device) -> Result<()> {
    let m = cubin::module(&d.ctx, "index_score")?;
    let full_fn = m.load_function("index_score_fp4_128")?;
    let cand_fn = m.load_function("index_score_fp4_128_candidates")?;
    let (rows, heads, capacity, ratio, prefix, weight_scale) =
        (3usize, 4usize, 24usize, 2usize, 8usize, 0.25f32);
    let key_count = prefix + rows;
    let committed_val = (key_count / ratio) as u32;
    let meta: [i32; 8] = [
        prefix as i32,
        rows as i32,
        key_count as i32,
        capacity as i32,
        1,
        0,
        0,
        0,
    ];
    let query: Vec<u8> = (0..rows * heads * 64)
        .map(|i| (((i * 29 + 7) % 16) as u8) | ((((i * 13 + 5) % 16) as u8) << 4))
        .collect();
    let mut query_scales: Vec<u8> = (0..rows * heads * 4)
        .map(|i| 123 + ((i * 3 + 1) % 4) as u8)
        .collect();
    // Exercise E8M0 code=0u subnormal (2^-127) on both query and key scales.
    query_scales[0] = 0u8;
    let mut keys: Vec<u8> = (0..capacity * 64)
        .map(|i| (((i * 19 + 3) % 16) as u8) | ((((i * 31 + 11) % 16) as u8) << 4))
        .collect();
    // Guarantee positive dot product at (row=0, pos=1, head=0) for the scale control.
    keys[64..128].copy_from_slice(&query[0..64]);
    let mut key_scales: Vec<u8> = (0..capacity * 4)
        .map(|i| 123 + ((i * 5 + 2) % 4) as u8)
        .collect();
    key_scales[2] = 0u8;
    let weights: Vec<bf16> = (0..rows * heads)
        .map(|i| bf16::from_f32(0.4 + ((i * 7 + 3) % 11) as f32 * 0.15))
        .collect();
    let host_score = |r: usize, pos: usize, ks: &[u8]| -> f32 {
        let mut key_vals = [[0.0f32; 32]; 4];
        for group in 0..4 {
            let ksc = host_e8m0_decode(ks[pos * 4 + group]);
            for lane in 0..32 {
                let packed = keys[pos * 64 + group * 16 + (lane >> 1)];
                let nib = if (lane & 1) != 0 {
                    packed >> 4
                } else {
                    packed & 15
                };
                key_vals[group][lane] = bf16::from_f32(host_e2m1_decode(nib) * ksc).to_f32();
            }
        }
        let mut total = 0.0f32;
        for h in 0..heads {
            let qrow = r * heads + h;
            let mut lane_dot = [0.0f32; 32];
            for group in 0..4 {
                let qsc = host_e8m0_decode(query_scales[qrow * 4 + group]);
                for lane in 0..32 {
                    let packed = query[qrow * 64 + group * 16 + (lane >> 1)];
                    let nib = if (lane & 1) != 0 {
                        packed >> 4
                    } else {
                        packed & 15
                    };
                    let qv = bf16::from_f32(host_e2m1_decode(nib) * qsc).to_f32();
                    lane_dot[lane] = qv.mul_add(key_vals[group][lane], lane_dot[lane]);
                }
            }
            let mut offset = 16usize;
            while offset > 0 {
                for lane in 0..offset {
                    lane_dot[lane] += lane_dot[lane + offset];
                }
                offset >>= 1;
            }
            let w = bf16::from_f32(weights[qrow].to_f32() * weight_scale).to_f32();
            let prod = bf16::from_f32(bf16::from_f32(lane_dot[0]).to_f32().max(0.0) * w).to_f32();
            total += prod;
        }
        bf16::from_f32(total).to_f32()
    };
    let d_q = d.stream.clone_htod(&query)?;
    let d_qs = d.stream.clone_htod(&query_scales)?;
    let d_k = d.stream.clone_htod(&keys)?;
    let d_w = d.stream.clone_htod(&weights)?;
    let d_meta = d.stream.clone_htod(&meta)?;
    let d_comm = d.stream.clone_htod(&[committed_val])?;
    let run_full = |ks: &[u8]| -> Result<(Vec<f32>, Vec<i32>)> {
        let score_cols = 8usize;
        let tiles = score_cols.div_ceil(4) as u32;
        let d_ks = d.stream.clone_htod(ks)?;
        let mut d_sc = d.stream.clone_htod(&vec![0.0f32; rows * score_cols])?;
        let mut d_pos = d.stream.clone_htod(&vec![0i32; rows * score_cols])?;
        let (ri, hi, ci, sci, rati, null_cand) = (
            rows as i32,
            heads as i32,
            capacity as i32,
            score_cols as i32,
            ratio as i32,
            0u64,
        );
        {
            let (qp, _qg) = d_q.device_ptr(&d.stream);
            let (qsp, _qsg) = d_qs.device_ptr(&d.stream);
            let (kp, _kg) = d_k.device_ptr(&d.stream);
            let (ksp, _ksg) = d_ks.device_ptr(&d.stream);
            let (wp, _wg) = d_w.device_ptr(&d.stream);
            let (mp, _mg) = d_meta.device_ptr(&d.stream);
            let (cp, _cg) = d_comm.device_ptr(&d.stream);
            let (sp, _sg) = d_sc.device_ptr_mut(&d.stream);
            let (pp, _pg) = d_pos.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&full_fn)
                    .arg(&qp)
                    .arg(&qsp)
                    .arg(&kp)
                    .arg(&ksp)
                    .arg(&wp)
                    .arg(&mp)
                    .arg(&cp)
                    .arg(&null_cand)
                    .arg(&sp)
                    .arg(&pp)
                    .arg(&ri)
                    .arg(&hi)
                    .arg(&ci)
                    .arg(&sci)
                    .arg(&rati)
                    .arg(&weight_scale)
                    .launch(LaunchConfig {
                        grid_dim: (rows as u32 * tiles, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        d.stream.synchronize()?;
        Ok((d.stream.clone_dtoh(&d_sc)?, d.stream.clone_dtoh(&d_pos)?))
    };
    let (full_sc, full_pos) = run_full(&key_scales)?;
    let mut full_max_err = 0.0f64;
    for r in 0..rows {
        let limit = (prefix + r + 1) / ratio;
        for c in 0..8usize {
            let idx = r * 8 + c;
            if c >= limit {
                ensure!(
                    full_sc[idx] == f32::NEG_INFINITY && full_pos[idx] == -1,
                    "index_score_fp4_128 causal mask mismatch at ({r},{c})"
                );
            } else {
                let want = host_score(r, c, &key_scales);
                ensure!(
                    full_pos[idx] == c as i32,
                    "index_score_fp4_128 pos mismatch"
                );
                full_max_err = full_max_err.max((f64::from(full_sc[idx]) - f64::from(want)).abs());
            }
        }
    }
    // Discriminating control: perturb key_scales for position 1 (+2 exponent = 4x).
    let mut ks_pert = key_scales.clone();
    for s in &mut ks_pert[4..8] {
        *s = s.saturating_add(2);
    }
    let (pert_sc, _) = run_full(&ks_pert)?;
    let ctrl_delta = (f64::from(full_sc[1]) - f64::from(pert_sc[1])).abs();
    ensure!(
        full_max_err <= 2.0e-2 && ctrl_delta > 1.0e-2,
        "index_score_fp4_128 err={full_max_err} ctrl_delta={ctrl_delta}"
    );
    // Candidates mode: block 0 (positions 0..8) and -1 (masked) per row.
    let score_cols = 16usize;
    let tiles = score_cols.div_ceil(4) as u32;
    let mut candidates = vec![-1i32; rows * 2048];
    for row_cand in candidates.as_chunks_mut::<2048>().0 {
        row_cand[0] = 0;
        row_cand[1] = -1;
    }
    let d_ks = d.stream.clone_htod(&key_scales)?;
    let d_cand = d.stream.clone_htod(&candidates)?;
    let mut d_csc = d.stream.clone_htod(&vec![0.0f32; rows * score_cols])?;
    let mut d_cpos = d.stream.clone_htod(&vec![0i32; rows * score_cols])?;
    let (ri, hi, ci, sci, rati) = (
        rows as i32,
        heads as i32,
        capacity as i32,
        score_cols as i32,
        ratio as i32,
    );
    {
        let (qp, _qg) = d_q.device_ptr(&d.stream);
        let (qsp, _qsg) = d_qs.device_ptr(&d.stream);
        let (kp, _kg) = d_k.device_ptr(&d.stream);
        let (ksp, _ksg) = d_ks.device_ptr(&d.stream);
        let (wp, _wg) = d_w.device_ptr(&d.stream);
        let (mp, _mg) = d_meta.device_ptr(&d.stream);
        let (cp, _cg) = d_comm.device_ptr(&d.stream);
        let (cdp, _cdg) = d_cand.device_ptr(&d.stream);
        let (sp, _sg) = d_csc.device_ptr_mut(&d.stream);
        let (pp, _pg) = d_cpos.device_ptr_mut(&d.stream);
        unsafe {
            d.stream
                .launch_builder(&cand_fn)
                .arg(&qp)
                .arg(&qsp)
                .arg(&kp)
                .arg(&ksp)
                .arg(&wp)
                .arg(&mp)
                .arg(&cp)
                .arg(&cdp)
                .arg(&sp)
                .arg(&pp)
                .arg(&ri)
                .arg(&hi)
                .arg(&ci)
                .arg(&sci)
                .arg(&rati)
                .arg(&weight_scale)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32 * tiles, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
    }
    d.stream.synchronize()?;
    let cand_sc = d.stream.clone_dtoh(&d_csc)?;
    let cand_pos = d.stream.clone_dtoh(&d_cpos)?;
    for r in 0..rows {
        for c in 0..8usize {
            ensure!(
                cand_sc[r * 16 + c].to_bits() == full_sc[r * 8 + c].to_bits()
                    && cand_pos[r * 16 + c] == full_pos[r * 8 + c],
                "index_score_fp4_128_candidates mismatch at ({r},{c})"
            );
        }
        for c in 8..16usize {
            ensure!(
                cand_sc[r * 16 + c] == f32::NEG_INFINITY && cand_pos[r * 16 + c] == -1,
                "index_score_fp4_128_candidates masked block mismatch at ({r},{c})"
            );
        }
    }
    println!(
        "VEC_GPU_INDEX_SCORE rows={rows} heads={heads} full_max_err={full_max_err:e} cand_bit_exact=true ctrl_delta={ctrl_delta:e}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU lease; verifies add_rmsnorm_capture, markov sum_argmax, quantize fp8_lookup_prepare/decode, sample vectorized kernels (incl. guided_topk_bf16), and index_score_fp4_128(_candidates)"]
fn vec_sample_norm_markov_quant_parity_gpu() -> Result<()> {
    let d = Device::new(0)?;
    verify_add_rmsnorm_capture(&d)?;
    verify_sum_argmax(&d)?;
    verify_fp8_lookup(&d)?;
    verify_sample_vec_kernels(&d)?;
    verify_guided_topk_bf16(&d)?;
    verify_index_score_fp4_128(&d)?;
    Ok(())
}
