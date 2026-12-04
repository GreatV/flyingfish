use super::*;

/// `rel_l2` limits of refiner layers 0 and 2: 2 × the publisher layer's BF16-vs-F32 floor
/// (2.2609e-3 and 4.1742e-3) on a 9x16x16 latent with 7 text rows.
const REFINER_LIMITS: [(usize, f64); 2] = [(0, 4.52e-3), (2, 8.4e-3)];

/// `(metadata, layer input, layer output, rope, token order, block ranges)` of one fixture.
type RefinerFixture = (
    std::collections::HashMap<String, String>,
    Vec<f32>,
    Vec<f64>,
    Vec<f32>,
    Vec<usize>,
    Vec<(usize, usize)>,
);

fn refiner_fixture(path: &std::path::Path) -> Result<RefinerFixture> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let (_, header) = safetensors::SafeTensors::read_metadata(&bytes)?;
    let metadata = header
        .metadata()
        .clone()
        .context("refiner fixture without metadata")?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let floats = |name: &str| -> Result<Vec<f64>> {
        let t = tensors.tensor(name)?;
        Ok(match t.dtype() {
            safetensors::Dtype::F32 => t
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            safetensors::Dtype::BF16 => t
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f64::from(bf16::from_le_bytes(*b)))
                .collect(),
            other => anyhow::bail!("refiner fixture tensor {name} has dtype {other:?}"),
        })
    };
    let ints = |name: &str| -> Result<Vec<usize>> {
        let t = tensors.tensor(name)?;
        ensure!(
            t.dtype() == safetensors::Dtype::I32,
            "{name} is {:?}",
            t.dtype()
        );
        t.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| Ok(usize::try_from(i32::from_le_bytes(*b))?))
            .collect()
    };
    let input = floats("layer_input")?.iter().map(|&v| v as f32).collect();
    let rope = floats("rope")?.iter().map(|&v| v as f32).collect();
    let ranges = ints("block_ranges")?;
    let blocks = ranges
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[start, end]| (start, end - start))
        .collect();
    Ok((
        metadata,
        input,
        floats("layer_output")?,
        rope,
        ints("token_order")?,
        blocks,
    ))
}

fn triple(metadata: &std::collections::HashMap<String, String>, key: &str) -> Result<[usize; 3]> {
    let parts: Vec<usize> = metadata
        .get(key)
        .with_context(|| format!("metadata {key} missing"))?
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    parts
        .try_into()
        .map_err(|p| anyhow::anyhow!("metadata {key} is {p:?}, not three values"))
}

fn rel_l2(candidate: &[f32], reference: &[f64]) -> f64 {
    let (diff, norm) = candidate
        .iter()
        .zip(reference)
        .fold((0.0, 0.0), |(d, n), (&c, &r)| {
            let e = f64::from(c) - r;
            (d + e * e, n + r * r)
        });
    (diff / norm).sqrt()
}

/// Refiner layers 0 and 2 on the publisher's BF16 layer input: the block window of radius 2
/// and the dense window of radius 3 (covering the 2x4x4 block grid) stay within the limit of
/// the publisher's BF16 outputs. Control: the radius-2 output against the publisher's radius-1
/// output exceeds it.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_REFINER (refiner dir), FF_MAGI2_REFINER_CONFIG (magi2_refiner.json), FF_MAGI2_REFINER_LAYERS (fixture dir)"]
fn refiner_layers_match_the_publisher_layers() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let var = |key: &str| -> Result<std::path::PathBuf> {
        Ok(std::env::var_os(key)
            .with_context(|| format!("{key} missing"))?
            .into())
    };
    let (refiner, config, dir) = (
        var("FF_MAGI2_REFINER")?,
        var("FF_MAGI2_REFINER_CONFIG")?,
        var("FF_MAGI2_REFINER_LAYERS")?,
    );
    let runtime = std::env::temp_dir().join(format!("ff-magi2-refiner-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<bool> {
        let mut pass = true;
        for (index, limit) in REFINER_LIMITS {
            let layer = RefinerLayer::open(&refiner, &config, index, 0, &runtime)?;
            let mut outputs = Vec::new();
            for radius in ["222", "333"] {
                let (metadata, input, reference, rope, order, blocks) =
                    refiner_fixture(&dir.join(format!("layer{index}-bf16-r{radius}.safetensors")))?;
                let latent = triple(&metadata, "latent")?;
                let plan = WindowPlan::new(
                    latent,
                    triple(&metadata, "block_sizes")?,
                    triple(&metadata, "radius")?,
                )?;
                let n = plan.order.len();
                let rows = order.len();
                ensure!(
                    order[..n] == plan.order[..]
                        && order[n..].iter().copied().eq(n..rows)
                        && blocks == plan.blocks,
                    "RUNNER_FAIL the publisher's token order or blocks differ from the window plan"
                );
                let out = layer.forward(
                    &input,
                    &rope,
                    (&[(0, n, 0), (n, rows - n, 2)], &[(0, rows)]),
                    Some(&Window {
                        plan: &plan,
                        video: 0,
                        text: (n, rows - n),
                    }),
                )?;
                let rel = rel_l2(&out, &reference);
                let ok = rel <= limit;
                pass &= ok;
                println!(
                    "MAGI2_REFINER_LAYER layer={index} radius={radius} rel_l2={rel:.4e} limit={limit:.4e} {}",
                    if ok { "PASS" } else { "FAIL" }
                );
                outputs.push(out);
            }
            let (_, _, radius1, ..) =
                refiner_fixture(&dir.join(format!("layer{index}-bf16-r111.safetensors")))?;
            let control = rel_l2(&outputs[0], &radius1);
            println!(
                "MAGI2_REFINER_LAYER_CONTROL layer={index} radius2_vs_publisher_radius1 rel_l2={control:.4e} limit={limit:.4e}"
            );
            ensure!(
                control > limit,
                "layer {index}: the radius-1 control stays within the limit"
            );
        }
        Ok(pass)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let pass = result?;
    println!(
        "MAGI2_REFINER_LAYERS {}",
        if pass { "PASS" } else { "FAIL" }
    );
    ensure!(pass, "a refiner layer exceeds its limit");
    Ok(())
}

#[test]
fn window_plan_groups_blocks_and_clips_neighbourhoods() -> Result<()> {
    let plan = WindowPlan::new([9, 8, 8], [8, 4, 4], [1, 1, 1])?;
    ensure!(plan.blocks.len() == 8 && plan.order.len() == 9 * 64);
    ensure!(
        plan.blocks[0] == (0, 128) && plan.blocks[4] == (512, 16),
        "{:?}",
        plan.blocks
    );
    ensure!(
        plan.order[1] == 1 && plan.order[4] == 8 && plan.order[16] == 64,
        "{:?}",
        &plan.order[..20]
    );
    ensure!(
        plan.order[512] == 8 * 64,
        "block (1, 0, 0) starts at frame 8"
    );
    ensure!(
        plan.keys[0] == [(0, 256), (256, 256), (512, 32), (544, 32)],
        "{:?}",
        plan.keys[0]
    );
    let far = WindowPlan::new([1, 16, 16], [1, 4, 4], [1, 1, 1])?;
    ensure!(
        far.keys[0] == [(0, 32), (64, 32)],
        "corner block keys {:?}",
        far.keys[0]
    );
    ensure!(
        far.keys[5] == [(0, 48), (64, 48), (128, 48)],
        "inner block keys {:?}",
        far.keys[5]
    );
    let mut sorted = plan.order.clone();
    sorted.sort_unstable();
    ensure!(
        sorted == (0..9 * 64).collect::<Vec<_>>(),
        "order is not a permutation"
    );
    Ok(())
}

#[test]
fn window_table_rejects_overlapping_queries() -> Result<()> {
    let bad = WindowPlan {
        order: (0..12).collect(),
        blocks: vec![(0, 8), (4, 8)],
        keys: vec![vec![(0, 12)], vec![(0, 12)]],
    };
    let err = build_window_table(
        &Window {
            plan: &bad,
            video: 0,
            text: (12, 0),
        },
        12,
    )
    .unwrap_err();
    ensure!(
        err.to_string().contains("overlapping window query ranges"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn encode_half_word(v: f32, sm: u32) -> bf16 {
    if sm < 80 {
        bf16::from_bits(half::f16::from_f32(v).to_bits())
    } else {
        bf16::from_f32(v)
    }
}

#[cfg(feature = "cuda")]
fn fill_pattern(len: usize, p0: usize, p1: usize, scale: f32, sm: u32) -> Vec<bf16> {
    (0..len)
        .map(|i| {
            let a = ((i * p0 + 17) % 251) as i32 - 125;
            let b = ((i * p1 + 31) % 199) as i32 - 99;
            let v = (a as f32 * 0.007 + b as f32 * 0.005) * scale;
            encode_half_word(v, sm)
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn gather_block_runs(
    s: &Arc<CudaStream>,
    src: &CudaSlice<bf16>,
    dst: &mut CudaSlice<bf16>,
    (kv_heads, rows, d): (usize, usize, usize),
    (runs, text, count): (&[(usize, usize)], (usize, usize), usize),
) -> Result<()> {
    for h in 0..kv_heads {
        let src_head = h * rows * d;
        let dst_head = h * count * d;
        let mut pos = 0usize;
        for &(first, len) in runs {
            let elems = len * d;
            s.memcpy_dtod(
                &src.slice(src_head + first * d..src_head + first * d + elems),
                &mut dst.slice_mut(dst_head + pos * d..dst_head + pos * d + elems),
            )?;
            pos += len;
        }
        if text.1 > 0 {
            let elems = text.1 * d;
            s.memcpy_dtod(
                &src.slice(src_head + text.0 * d..src_head + text.0 * d + elems),
                &mut dst.slice_mut(dst_head + pos * d..dst_head + pos * d + elems),
            )?;
            pos += text.1;
        }
        ensure!(pos == count, "gathered run length {pos} != {count}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn check_runlist_cell(
    s: &Arc<CudaStream>,
    sm: u32,
    label: &str,
    latent: [usize; 3],
    text_rows: usize,
    run_controls: bool,
) -> Result<()> {
    let (heads, kv_heads, d) = (32usize, 8usize, 128usize);
    let q_width = heads * d;
    let plan = WindowPlan::new(latent, [8, 4, 4], [2, 2, 2])?;
    let video = plan.order.len();
    let rows = video + text_rows;
    let window = Window {
        plan: &plan,
        video: 0,
        text: (video, text_rows),
    };
    let (win_host, idx_host, max_q_rows) = build_window_table(&window, rows)?;
    let widest = win_host.iter().map(|w| w.count as usize).max().unwrap_or(0);
    let q_host = fill_pattern(rows * q_width, 37, 53, 0.35, sm);
    let q_dev = s.clone_htod(&q_host)?;
    let k_dev = {
        let k_host = fill_pattern(kv_heads * rows * d, 41, 61, 0.35, sm);
        s.clone_htod(&k_host)?
    };
    let v_dev = {
        let v_host = fill_pattern(kv_heads * rows * d, 43, 67, 0.35, sm);
        s.clone_htod(&v_host)?
    };
    let win_dev = s.clone_htod(&win_host)?;
    let idx_dev = s.clone_htod(&idx_host)?;
    let mut out_rows = s.alloc_zeros::<bf16>(rows * q_width)?;
    let mut flash = Flash::new(s.clone(), rows, heads, kv_heads, d)?;
    flash.run_bidirectional_rows(
        Query {
            q: &q_dev,
            q_row_stride: q_width,
            k: &k_dev,
            v: &v_dev,
            out: &mut out_rows,
            shape: Shape {
                rows,
                start: 0,
                q_heads: heads,
                kv_heads,
                capacity: rows,
                head_dim: d,
                causal: false,
                window_left: None,
            },
            keys: rows,
            prefix: None,
            image_blocks: None,
        },
        RowWindows {
            windows: &win_dev,
            index: &idx_dev,
            max_q_rows,
        },
    )?;
    let lse_base = if run_controls {
        Some(flash.lse_dtoh()?)
    } else {
        None
    };
    let mut ref_flash = Flash::new(s.clone(), rows, heads, kv_heads, d)?.without_sm90_prefill();
    let mut out_ref = s.alloc_zeros::<bf16>(rows * q_width)?;
    let mut gk = s.alloc_zeros::<bf16>(kv_heads * widest * d)?;
    let mut gv = s.alloc_zeros::<bf16>(kv_heads * widest * d)?;
    let mut ref_lse_windows: [Option<Vec<f32>>; 2] = [None, None];
    for (idx_w, ((&(first, len), runs), win)) in plan
        .blocks
        .iter()
        .zip(&plan.keys)
        .zip(&win_host)
        .enumerate()
    {
        let count = win.count as usize;
        gather_block_runs(
            s,
            &k_dev,
            &mut gk,
            (kv_heads, rows, d),
            (runs, window.text, count),
        )?;
        gather_block_runs(
            s,
            &v_dev,
            &mut gv,
            (kv_heads, rows, d),
            (runs, window.text, count),
        )?;
        ref_flash.run_masked_with_offsets(
            Query {
                q: &q_dev,
                q_row_stride: q_width,
                k: &gk,
                v: &gv,
                out: &mut out_ref,
                shape: Shape {
                    rows: len,
                    start: 0,
                    q_heads: heads,
                    kv_heads,
                    capacity: count,
                    head_dim: d,
                    causal: false,
                    window_left: None,
                },
                keys: count,
                prefix: None,
                image_blocks: None,
            },
            [first * q_width, 0, 0, first * q_width],
        )?;
        if run_controls && idx_w < 2 {
            ref_lse_windows[idx_w] = Some(ref_flash.lse_dtoh()?);
        }
    }
    let got = s.clone_dtoh(&out_rows)?;
    let expected = s.clone_dtoh(&out_ref)?;
    let video_words = video * q_width;
    let diffs = got[..video_words]
        .iter()
        .zip(&expected[..video_words])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "REFINER_ROWS_CELL label={label} sm={sm} blocks={} rows={rows} video_words={video_words} diffs={diffs}",
        win_host.len()
    );
    ensure!(diffs == 0, "{label}: {diffs} differing BF16 words");

    if run_controls {
        // Control 1: offset one run in window 0 by one block.
        let mut bad_idx = idx_host.clone();
        let shift = plan.blocks[0].1 as u32;
        let run0_len = plan.keys[0][0].1;
        for entry in &mut bad_idx[0..run0_len] {
            *entry = (*entry + shift) % (video as u32);
        }
        let bad_idx_dev = s.clone_htod(&bad_idx)?;
        let mut out_ctrl = s.alloc_zeros::<bf16>(rows * q_width)?;
        flash.run_bidirectional_rows(
            Query {
                q: &q_dev,
                q_row_stride: q_width,
                k: &k_dev,
                v: &v_dev,
                out: &mut out_ctrl,
                shape: Shape {
                    rows,
                    start: 0,
                    q_heads: heads,
                    kv_heads,
                    capacity: rows,
                    head_dim: d,
                    causal: false,
                    window_left: None,
                },
                keys: rows,
                prefix: None,
                image_blocks: None,
            },
            RowWindows {
                windows: &win_dev,
                index: &bad_idx_dev,
                max_q_rows,
            },
        )?;
        let ctrl = s.clone_dtoh(&out_ctrl)?;
        let w0_words = win_host[0].q_rows as usize * q_width;
        let offset_diffs = got[..w0_words]
            .iter()
            .zip(&ctrl[..w0_words])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("REFINER_ROWS_CONTROL_OFFSET label={label} diffs={offset_diffs}");
        ensure!(
            offset_diffs > 0,
            "{label}: run-offset control did not differ"
        );

        // Control 2: both windows' baseline LSEs match per-block reference; perturbing window 0
        // queries changes window 0 LSE while leaving window 1 LSE bit-identical.
        let mut q_pert = q_host;
        let w0 = win_host[0];
        let w1 = win_host[1];
        for r in w0.q_first as usize..(w0.q_first + w0.q_rows) as usize {
            for c in 0..q_width {
                let i = r * q_width + c;
                let v = if sm < 80 {
                    half::f16::from_bits(q_pert[i].to_bits()).to_f32()
                } else {
                    q_pert[i].to_f32()
                };
                q_pert[i] = encode_half_word(-1.5 * v, sm);
            }
        }
        let q_pert_dev = s.clone_htod(&q_pert)?;
        flash.run_bidirectional_rows(
            Query {
                q: &q_pert_dev,
                q_row_stride: q_width,
                k: &k_dev,
                v: &v_dev,
                out: &mut out_ctrl,
                shape: Shape {
                    rows,
                    start: 0,
                    q_heads: heads,
                    kv_heads,
                    capacity: rows,
                    head_dim: d,
                    causal: false,
                    window_left: None,
                },
                keys: rows,
                prefix: None,
                image_blocks: None,
            },
            RowWindows {
                windows: &win_dev,
                index: &idx_dev,
                max_q_rows,
            },
        )?;
        let lse_base = lse_base.context("missing baseline LSE")?;
        let lse_pert = flash.lse_dtoh()?;
        let ref_lse_w0 = ref_lse_windows[0].as_ref().context("missing ref w0 LSE")?;
        let ref_lse_w1 = ref_lse_windows[1].as_ref().context("missing ref w1 LSE")?;
        let mut w0_ref_diffs = 0usize;
        let mut w1_ref_diffs = 0usize;
        let mut w0_lse_diffs = 0usize;
        let mut w1_lse_diffs = 0usize;
        for h in 0..heads {
            let h_off = h * rows;
            let w0_len = w0.q_rows as usize;
            for i in 0..w0_len {
                let r = w0.q_first as usize + i;
                if lse_base[h_off + r].to_bits() != ref_lse_w0[h * w0_len + i].to_bits() {
                    w0_ref_diffs += 1;
                }
                if lse_base[h_off + r].to_bits() != lse_pert[h_off + r].to_bits() {
                    w0_lse_diffs += 1;
                }
            }
            let w1_len = w1.q_rows as usize;
            for i in 0..w1_len {
                let r = w1.q_first as usize + i;
                if lse_base[h_off + r].to_bits() != ref_lse_w1[h * w1_len + i].to_bits() {
                    w1_ref_diffs += 1;
                }
                if lse_base[h_off + r].to_bits() != lse_pert[h_off + r].to_bits() {
                    w1_lse_diffs += 1;
                }
            }
        }
        println!(
            "REFINER_ROWS_CONTROL_LSE label={label} w0_ref_diffs={w0_ref_diffs} w1_ref_diffs={w1_ref_diffs} w0_pert_diffs={w0_lse_diffs} w1_pert_diffs={w1_lse_diffs}"
        );
        ensure!(
            w0_ref_diffs == 0 && w1_ref_diffs == 0 && w0_lse_diffs > 0 && w1_lse_diffs == 0,
            "{label}: LSE check failed w0_ref={w0_ref_diffs} w1_ref={w1_ref_diffs} w0_pert={w0_lse_diffs} w1_pert={w1_lse_diffs}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted; verifies 0-diff parity vs gather + offset/LSE controls on non-multiple and production refiner cells"]
fn refiner_runlist_attention_matches_gather_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let dev = Device::new(0)?;
    let sm = crate::backend::cuda::cubin::capability(&dev.ctx)?;
    check_runlist_cell(
        &dev.stream,
        sm,
        "non_multiple_9x15x18",
        [9, 15, 18],
        11,
        true,
    )?;
    check_runlist_cell(
        &dev.stream,
        sm,
        "production_32x68x120",
        [32, 68, 120],
        7,
        false,
    )?;
    println!("PASS REFINER_RUNLIST_ATTENTION cells=2 sm={sm} diffs=0");
    Ok(())
}
