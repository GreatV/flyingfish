use super::super::*;
use crate::backend::gpu::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;

fn parse_res_field(block: &str, key: &str) -> Result<u32> {
    block
        .split_whitespace()
        .find_map(|w| w.strip_prefix(key)?.parse().ok())
        .with_context(|| format!("missing {key} in cuobjdump -res-usage"))
}

#[test]
fn vec_kernels_sm89_resources_and_spill_free() -> Result<()> {
    use crate::test_support::sass::{cuobjdump_bin, function_resources, function_sass, sass_ops};
    let cuobjdump = cuobjdump_bin();
    let dump_cubin = |tag: &str, bytes: &[u8]| -> Result<(String, String)> {
        let path = std::env::temp_dir().join(format!("vec-res-{tag}-{}.cubin", std::process::id()));
        std::fs::write(&path, bytes).with_context(|| format!("write {tag} cubin"))?;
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
            "cuobjdump failed for {tag}"
        );
        Ok((
            String::from_utf8_lossy(&res_out.stdout).into_owned(),
            String::from_utf8_lossy(&sass_out.stdout).into_owned(),
        ))
    };
    if crate::backend::gpu::cubin::arches().contains(&89) {
        // fp8_lookup_prepare retains baseline act_quant32 trap-path printf stack (32 B, 4 spills).
        let specs: &[(&str, &str, u32, u32, u32, usize)] = &[
            ("add_rmsnorm_capture", "add_rmsnorm_capture", 256, 40, 0, 0),
            ("embed", "per_layer_projection", 64, 40, 0, 0),
            ("flow", "heun_update_f32", 0, 40, 0, 0),
            ("flow", "euler_blend_f32", 0, 40, 0, 0),
            ("flow", "flow_x0_f32", 0, 40, 0, 0),
            ("flow", "flow_rescale_f32", 0, 40, 0, 0),
            ("index_score", "index_score_fp4_128", 0, 40, 0, 0),
            ("index_score", "index_score_fp4_128_candidates", 0, 40, 0, 0),
            ("markov", "sum_argmax", 256, 40, 0, 0),
            ("quantize", "fp8_lookup_prepare", 0, 40, 32, 4),
            ("quantize", "fp8_lookup_prepare_vec8", 0, 40, 0, 0),
            ("quantize", "fp8_lookup_decode", 0, 40, 0, 0),
            ("sample", "guided_topk_bf16", 416, 40, 0, 0),
            ("sample", "softmax_rows_dual", 512, 40, 0, 0),
            ("sample", "lm_head_f32", 64, 40, 0, 0),
            ("sample", "row_entropy_f32", 512, 40, 0, 0),
            ("sample", "argmax_rows_f32", 512, 40, 0, 0),
            ("speech_ops", "speech_relative_attention_f32", 0, 40, 0, 0),
        ];
        let mut by_module: std::collections::BTreeMap<&str, Vec<_>> =
            std::collections::BTreeMap::new();
        for &spec in specs {
            by_module.entry(spec.0).or_default().push(spec);
        }
        for (module, entries) in by_module {
            let bytes = crate::backend::gpu::cubin::bytes(module, 89)
                .with_context(|| format!("{module} sm_89 missing"))?;
            let (res, sass) = dump_cubin(&format!("{module}-sm89"), bytes)?;
            for (_, symbol, max_smem, max_reg, max_stack, max_spills) in entries {
                let (reg, stack, local) = function_resources(&res, symbol)?;
                let rmarker = format!("Function {symbol}:");
                let rstart = res.find(&rmarker).context("res block")? + rmarker.len();
                let rrest = &res[rstart..];
                let smem = parse_res_field(
                    &rrest[..rrest.find("Function ").unwrap_or(rrest.len())],
                    "SHARED:",
                )?;
                let body = function_sass(&sass, symbol)
                    .with_context(|| format!("{module}:{symbol} missing from -sass"))?;
                let spills = sass_ops(body)
                    .iter()
                    .filter(|op| {
                        **op == "STL"
                            || op.starts_with("STL.")
                            || **op == "LDL"
                            || op.starts_with("LDL.")
                    })
                    .count();
                println!(
                    "VEC_RES_SM89 {module}:{symbol} REG={reg} SMEM={smem} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
                ensure!(
                    reg <= max_reg
                        && smem <= max_smem
                        && stack <= max_stack
                        && local == 0
                        && spills <= max_spills,
                    "{module}:{symbol} reg={reg} smem={smem} stack={stack} local={local} spills={spills}"
                );
            }
        }
    }
    if let Some(bytes) = crate::backend::gpu::cubin::bytes("quantize", 121) {
        let (res, sass) = dump_cubin("quantize-sm121", bytes)?;
        let symbol = "fp8_lookup_prepare_vec8";
        let body =
            function_sass(&sass, symbol).context("sm_121 missing fp8_lookup_prepare_vec8")?;
        let spills = sass_ops(body)
            .iter()
            .filter(|op| {
                **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = function_resources(&res, symbol)?;
        println!(
            "FP8_LOOKUP_VEC8_SASS sm=121 {symbol} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            stack == 0 && local == 0 && spills == 0,
            "sm_121 {symbol} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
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
    let flow = crate::backend::gpu::cubin::module(&d.ctx, "flow")?;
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
    let (sp0, _sg) = d_sample.device_ptr(&d.stream);
    let (fp0, _fg) = d_first.device_ptr(&d.stream);
    let (dp0, _dg) = d_second.device_ptr(&d.stream);
    let d_sp = d.stream.clone_htod(&[1.4f32])?;
    let d_sc = d.stream.clone_htod(&[0.8f32])?;
    let (spp, _spg) = d_sp.device_ptr(&d.stream);
    let (scp, _scg) = d_sc.device_ptr(&d.stream);
    let (step, s, r, q, alpha, beta, amount) =
        (0.125f32, 0.35f32, 0.8f32, 0.2f32, 1.15f32, 0.65f32, 0.7f32);
    let scale = 1.4f32 / 0.8f32;
    let one_minus = 1.0f32 - amount;
    let cfg = LaunchConfig {
        grid_dim: (4, 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    for unaligned in [false, true] {
        let start = usize::from(unaligned);
        let byte_off = (start * 4) as u64;
        let count = (n - start) as u64;
        let (sp, fp, dp) = (sp0 + byte_off, fp0 + byte_off, dp0 + byte_off);
        for use_second in if unaligned {
            &[true][..]
        } else {
            &[false, true][..]
        } {
            let sec_ptr = if *use_second { dp } else { 0u64 };
            let op = d_out.device_ptr_mut(&d.stream).0 + byte_off;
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
            d.stream.synchronize()?;
            let got = d.stream.clone_dtoh(&d_out)?;
            for i in start..n {
                let slope = if *use_second {
                    0.5 * (first[i] + second[i])
                } else {
                    first[i]
                };
                let want = sample[i] - step * slope;
                ensure!(
                    got[i].to_bits() == want.to_bits(),
                    "heun unaligned={unaligned} i={i}"
                );
            }
        }
        let mut d_x = d.stream.clone_htod(&sample)?;
        let xp = d_x.device_ptr_mut(&d.stream).0 + byte_off;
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
        d.stream.synchronize()?;
        let got_e = d.stream.clone_dtoh(&d_x)?;
        for i in start..n {
            let want = r * sample[i] + q * (sample[i] + s * first[i]);
            ensure!(
                got_e[i].to_bits() == want.to_bits(),
                "euler unaligned={unaligned} i={i}"
            );
        }
        for &form in if unaligned {
            &[1i32][..]
        } else {
            &[0i32, 1i32][..]
        } {
            let op = d_out.device_ptr_mut(&d.stream).0 + byte_off;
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
            d.stream.synchronize()?;
            let got_x0 = d.stream.clone_dtoh(&d_out)?;
            for i in start..n {
                let left = alpha * sample[i];
                let want = if form == 0 {
                    left - beta * first[i]
                } else {
                    (left - first[i]) / beta
                };
                ensure!(
                    got_x0[i].to_bits() == want.to_bits(),
                    "flow_x0 unaligned={unaligned} form={form} i={i}"
                );
            }
        }
        let mut d_r = d.stream.clone_htod(&sample)?;
        let rp = d_r.device_ptr_mut(&d.stream).0 + byte_off;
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
        d.stream.synchronize()?;
        let got_r = d.stream.clone_dtoh(&d_r)?;
        for i in start..n {
            let want = amount * (sample[i] * scale) + one_minus * sample[i];
            ensure!(
                got_r[i].to_bits() == want.to_bits(),
                "flow_rescale unaligned={unaligned} i={i}"
            );
        }
    }
    println!(
        "VEC_GPU_FLOW count={n} unaligned_count={} exact_0ulp=true",
        n - 1
    );
    Ok(())
}

fn verify_per_layer_projection(d: &Device) -> Result<()> {
    let embed = crate::backend::gpu::cubin::module(&d.ctx, "embed")?
        .load_function("per_layer_projection")?;
    let rows = 3usize;
    let layers = 4usize;
    let cs = 0.75f32;
    let eps = 1e-6f32;
    for width in [128usize, 320usize] {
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
    let speech = crate::backend::gpu::cubin::module(&d.ctx, "speech_ops")?
        .load_function("speech_relative_attention_f32")?;
    let launch_speech = |ptrs: [u64; 8], dims: [u32; 7], scaling: f32| -> Result<()> {
        let [rows_u, heads_u, hd_u, ch_u, lc_u, rc_u, kr_u] = dims;
        let (qoff, kvoff, lanes_u, slide_u) = (0i64, 0i64, 1u32, 0u32);
        let smem = (8 + kr_u) * 4;
        unsafe {
            d.stream
                .launch_builder(&speech)
                .arg(&ptrs[0])
                .arg(&ptrs[1])
                .arg(&ptrs[2])
                .arg(&ptrs[3])
                .arg(&ptrs[4])
                .arg(&ptrs[5])
                .arg(&ptrs[6])
                .arg(&ptrs[7])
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
                .arg(&kr_u)
                .arg(&lanes_u)
                .arg(&slide_u)
                .launch(LaunchConfig {
                    grid_dim: (rows_u, heads_u, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        Ok(())
    };
    for (head_dim, rows, key_rows, chunk, left, right) in [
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
        mask[2] = 0;
        let d_q = d.stream.clone_htod(&q)?;
        let d_k = d.stream.clone_htod(&k)?;
        let d_v = d.stream.clone_htod(&v)?;
        let d_rel = d.stream.clone_htod(&rel)?;
        let d_bu = d.stream.clone_htod(&bu)?;
        let d_bv = d.stream.clone_htod(&bv)?;
        let d_mask = d.stream.clone_htod(&mask)?;
        let mut d_out = d.stream.alloc_zeros::<f32>(rows * hidden)?;
        launch_speech(
            [
                d_q.device_ptr(&d.stream).0,
                d_k.device_ptr(&d.stream).0,
                d_v.device_ptr(&d.stream).0,
                d_rel.device_ptr(&d.stream).0,
                d_bu.device_ptr(&d.stream).0,
                d_bv.device_ptr(&d.stream).0,
                d_mask.device_ptr(&d.stream).0,
                d_out.device_ptr_mut(&d.stream).0,
            ],
            [
                rows as u32,
                heads as u32,
                head_dim as u32,
                chunk as u32,
                left as u32,
                right as u32,
                key_rows as u32,
            ],
            scaling,
        )?;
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
    launch_speech(
        [
            d_q.device_ptr(&d.stream).0,
            d_k.device_ptr(&d.stream).0,
            d_v.device_ptr(&d.stream).0,
            d_rel.device_ptr(&d.stream).0,
            d_bu.device_ptr(&d.stream).0,
            d_bv.device_ptr(&d.stream).0,
            d_mask.device_ptr(&d.stream).0,
            d_out.device_ptr_mut(&d.stream).0,
        ],
        [1, heads as u32, head_dim as u32, 16, 2, 0, key_rows as u32],
        0.125,
    )?;
    d.stream.synchronize()?;
    println!(
        "VEC_GPU_SPEECH_SMEM_BOUNDARY key_rows={key_rows} dyn_smem={} ok=true",
        (8 + key_rows) * 4
    );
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

fn verify_fp8_lookup(d: &Device) -> Result<()> {
    let m = crate::backend::gpu::cubin::module(&d.ctx, "quantize")?;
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
            let want =
                bf16::from_f32(crate::numerics::fp8::decode_e4m3(code) * host_e8m0_decode(scale));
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
    let m = crate::backend::gpu::cubin::module(&d.ctx, "sample")?;
    let sm_fn = m.load_function("softmax_rows_dual")?;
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

    let ulogits: Vec<f32> = std::iter::once(0.0f32)
        .chain(logits.iter().map(|v| v + 1000.0f32))
        .collect();
    let d_in_u = d.stream.clone_htod(&ulogits)?;
    let mut d_p_u = d.stream.clone_htod(&vec![0.0f32; 1 + rows * vocab])?;
    let mut d_pb_u = d
        .stream
        .clone_htod(&vec![bf16::from_f32(0.0); 1 + rows * vocab])?;
    {
        let in_v = d_in_u.slice(1..);
        let mut p_v = d_p_u.slice_mut(1..);
        let mut pb_v = d_pb_u.slice_mut(1..);
        let (ip, _ig) = in_v.device_ptr(&d.stream);
        let (pp, _pg) = p_v.device_ptr_mut(&d.stream);
        let (pbp, _pbg) = pb_v.device_ptr_mut(&d.stream);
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
    let got_pu = d.stream.clone_dtoh(&d_p_u)?;
    let got_pbu = d.stream.clone_dtoh(&d_pb_u)?;
    let mut sm_u_err = 0.0f64;
    for r in 0..rows {
        let row = &ulogits[1 + r * vocab..1 + (r + 1) * vocab];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denom: f64 = row
            .iter()
            .map(|&v| (f64::from(v) - f64::from(mx)).exp())
            .sum();
        for (c, &v) in row.iter().enumerate() {
            let want = (f64::from(v) - f64::from(mx)).exp() / denom;
            sm_u_err = sm_u_err.max((f64::from(got_pu[1 + r * vocab + c]) - want).abs());
            ensure!(
                (f64::from(got_pbu[1 + r * vocab + c].to_f32()) - want).abs() < 2e-3,
                "softmax_rows_dual unaligned bf16 mismatch at ({r},{c})"
            );
        }
    }
    ensure!(
        sm_u_err < 1e-6,
        "softmax_rows_dual unaligned max_err={sm_u_err}"
    );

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
    println!("VEC_GPU_SAMPLE softmax_err={sm_err:e} entropy_err={ent_err:e} argmax={got_arg:?}");
    Ok(())
}

fn verify_guided_topk_bf16(d: &Device) -> Result<()> {
    let func =
        crate::backend::gpu::cubin::module(&d.ctx, "sample")?.load_function("guided_topk_bf16")?;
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

#[test]
#[ignore = "GPU lease; verifies quantize fp8_lookup_prepare/decode and sample vectorized kernels (incl. guided_topk_bf16)"]
fn vec_sample_norm_markov_quant_parity_gpu() -> Result<()> {
    let d = Device::new(0)?;
    verify_fp8_lookup(&d)?;
    verify_sample_vec_kernels(&d)?;
    verify_guided_topk_bf16(&d)?;
    Ok(())
}
