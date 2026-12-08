#[derive(Clone, Debug, Serialize)]
struct Rgb8Metrics {
    elements: usize,
    max_abs: u32,
    mean_abs: f64,
    rmse: f64,
    pct_exact: f64,
    pct_le1: f64,
}

#[derive(Clone, Debug, Serialize)]
struct PddProbeReport {
    head0: BlockMetrics,
    head5: BlockMetrics,
    head5_vs_head0: BlockMetrics,
    head0_vs_eager_bf16: BlockMetrics,
    head5_vs_eager_bf16: BlockMetrics,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct DiskForcedReport {
    disk_blocks: usize,
    host_cap_bytes: u64,
    refiner_pinned_host: bool,
    bit_diffs: usize,
    passed: bool,
    live_plan: TpuPlacementPlan,
}

#[derive(Clone, Debug, Serialize)]
struct ResidentConditionerReport {
    load_open_ms: f64,
    load_read_ms: f64,
    load_h2d_ms: f64,
    load_unaligned_scratch_tensors: Vec<String>,
    pinned_h2d_layer0_bytes: Option<usize>,
    pinned_h2d_layer0_ms: Option<f64>,
    pinned_h2d_layer0_gb_s: Option<f64>,
    call1: ConditionerReport,
    call2: ConditionerReport,
    bit_diffs_call1: usize,
    bit_diffs_call2: usize,
    hbm_before_bytes: i64,
    hbm_after_drop_bytes: i64,
    causal_mask_control: ControlReport,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Qtiled4102ProbeReport {
    rows: usize,
    head_chunk: usize,
    q_tile: usize,
    untiled_peak_bytes: Option<i64>,
    qtiled_peak_bytes: Option<i64>,
    untiled_exec_ms: f64,
    qtiled_exec_ms: f64,
    metrics_vs_untiled: BlockMetrics,
    passed: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Step3Summary {
    device: crate::backend::tpu::DeviceAttributes,
    prompt: String,
    width: usize,
    height: usize,
    seed: u64,
    init_noise_bit_diffs: usize,
    conditioner: ConditionerReport,
    conditioner_metrics: BlockMetrics,
    conditioner_resident: ResidentConditionerReport,
    pdd_probe: PddProbeReport,
    dit_qtiled_4102_probe: Qtiled4102ProbeReport,
    dit_report: DitSampleReport,
    dit_call2_bit_diffs: usize,
    dit_call2_refiner_ms: f64,
    dit_call2_blocks_ms: f64,
    dit_call2_elapsed_ms: f64,
    dit_step0_metrics: BlockMetrics,
    dit_qtiled_step0_metrics: BlockMetrics,
    dit_final_metrics: BlockMetrics,
    dit_forced_disk: DiskForcedReport,
    dit_controls: Vec<ControlReport>,
    vae_report: VaeDecodeReport,
    vae_canvas_metrics: BlockMetrics,
    vae_rgb8_metrics: Rgb8Metrics,
    vae_rope_control: ControlReport,
    e2e_latent_metrics: BlockMetrics,
    e2e_canvas_metrics: BlockMetrics,
    e2e_rgb8_metrics: Rgb8Metrics,
    passed: bool,
}

struct Step3Fixtures {
    token_ids: Vec<u32>,
    cond_ref_bf16: Vec<bf16>,
    init_noise: Vec<f32>,
    position_ids: Vec<[f64; 3]>,
    token_tags: Vec<u8>,
    vel0_ref_bf16: Vec<f32>,
    pdd_norm_out_bf16: Vec<bf16>,
    pdd_head0_fused_f32: Vec<f32>,
    pdd_head5_fused_f32: Vec<f32>,
    pdd_head0_vel_f32: Vec<f32>,
    pdd_head5_vel_f32: Vec<f32>,
    final_latent_ref: Vec<f32>,
    vae_canvas_ref: Vec<f32>,
    vae_rgb8_ref: Vec<u8>,
}

fn compute_f32_metrics(cand: &[f32], reference: &[f32]) -> Result<BlockMetrics> {
    ensure!(
        cand.len() == reference.len() && !cand.is_empty(),
        "f32 metric slice length mismatch {} vs {}",
        cand.len(),
        reference.len()
    );
    let mut all_finite = true;
    let mut max_abs = 0.0f64;
    let mut ref_max_abs = 0.0f64;
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (&c, &r) in cand.iter().zip(reference) {
        let cf = f64::from(c);
        let rf = f64::from(r);
        if !cf.is_finite() || !rf.is_finite() {
            all_finite = false;
        }
        let d = (cf - rf).abs();
        max_abs = max_abs.max(d);
        ref_max_abs = ref_max_abs.max(rf.abs());
        sq_err += d * d;
        sq_ref += rf * rf;
    }
    ensure!(ref_max_abs > 0.0 && sq_ref > 0.0, "zero reference tensor");
    let n = cand.len() as f64;
    Ok(BlockMetrics {
        elements: cand.len(),
        all_finite,
        max_abs,
        rmse: (sq_err / n).sqrt(),
        ref_rms: (sq_ref / n).sqrt(),
        ref_max_abs,
        rel_l2: (sq_err / sq_ref).sqrt(),
        rel_max_abs: max_abs / ref_max_abs,
    })
}

fn compute_rgb8_metrics(cand: &[u8], reference: &[u8]) -> Result<Rgb8Metrics> {
    ensure!(
        cand.len() == reference.len() && !cand.is_empty(),
        "rgb8 slice length mismatch {} vs {}",
        cand.len(),
        reference.len()
    );
    let mut max_abs = 0u32;
    let mut sum_abs = 0u64;
    let mut sum_sq = 0u64;
    let mut exact = 0usize;
    let mut le1 = 0usize;
    for (&c, &r) in cand.iter().zip(reference) {
        let d = u32::from(c.abs_diff(r));
        max_abs = max_abs.max(d);
        sum_abs += u64::from(d);
        sum_sq += u64::from(d) * u64::from(d);
        if d == 0 {
            exact += 1;
        }
        if d <= 1 {
            le1 += 1;
        }
    }
    let n = cand.len() as f64;
    Ok(Rgb8Metrics {
        elements: cand.len(),
        max_abs,
        mean_abs: sum_abs as f64 / n,
        rmse: (sum_sq as f64 / n).sqrt(),
        pct_exact: (exact as f64 / n) * 100.0,
        pct_le1: (le1 as f64 / n) * 100.0,
    })
}

fn open_st_file(path: &Path) -> Result<memmap2::Mmap> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: read-only memory map of a frozen fixture file.
    unsafe { MmapOptions::new().map(&file) }.with_context(|| format!("mmap {}", path.display()))
}

fn st_read_bf16(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == Dtype::BF16 && v.shape() == shape,
        "{name} dtype/shape mismatch: {:?} {:?}",
        v.dtype(),
        v.shape()
    );
    Ok(v.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_le_bytes(c))
        .collect())
}

fn st_read_f32(st: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == Dtype::F32 && v.shape() == shape,
        "{name} dtype/shape mismatch: {:?} {:?}",
        v.dtype(),
        v.shape()
    );
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

fn load_step3_fixtures(dir: &Path, spec: &ImageSpec) -> Result<Step3Fixtures> {
    let cond_mm = open_st_file(&dir.join("cond_ref_bf16.safetensors"))?;
    let cond_st = SafeTensors::deserialize(&cond_mm)?;
    let tids_v = cond_st.tensor("token_ids").context("missing token_ids")?;
    ensure!(
        tids_v.dtype() == Dtype::I32 && tids_v.shape().len() == 1,
        "token_ids dtype/shape mismatch"
    );
    let text_rows = tids_v.shape()[0];
    let token_ids: Vec<u32> = tids_v
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::try_from(i32::from_le_bytes(c)).context("negative token_id"))
        .collect::<Result<Vec<_>>>()?;
    let cond_ref_bf16 = st_read_bf16(&cond_st, "prompt_embeds", &[text_rows, spec.text_dim])?;

    let (lh, lw) = image_latent_extent(spec, STEP3_HEIGHT, STEP3_WIDTH)?;
    let img_rows = (lh / spec.patch[1]) * (lw / spec.patch[2]);
    let total_rows = text_rows + img_rows;
    let patch_dim = spec.row_width();

    let noise_mm = open_st_file(&dir.join("init_noise.safetensors"))?;
    let noise_st = SafeTensors::deserialize(&noise_mm)?;
    let init_noise = st_read_f32(&noise_st, "init_noise", &[img_rows, patch_dim])?;
    let pos_v = noise_st
        .tensor("position_ids")
        .context("missing position_ids")?;
    ensure!(
        pos_v.dtype() == Dtype::F64 && pos_v.shape() == [total_rows, 3],
        "position_ids dtype/shape mismatch"
    );
    let pos_f64: Vec<f64> = pos_v
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    let position_ids: Vec<[f64; 3]> = pos_f64.as_chunks::<3>().0.to_vec();
    let tags_v = noise_st
        .tensor("token_tags")
        .context("missing token_tags")?;
    ensure!(
        tags_v.dtype() == Dtype::U8 && tags_v.shape() == [total_rows],
        "token_tags dtype/shape mismatch"
    );
    let token_tags = tags_v.data().to_vec();

    let pdd_mm = open_st_file(&dir.join("dit_step0_and_pdd_ref.safetensors"))?;
    let pdd_st = SafeTensors::deserialize(&pdd_mm)?;
    let vel0_ref_bf16 = st_read_f32(&pdd_st, "vel0_ref_bf16", &[img_rows, patch_dim])?;
    let pdd_head0_vel_f32 = st_read_f32(&pdd_st, "pdd_head0_vel_f32", &[img_rows, patch_dim])?;
    let pdd_head5_vel_f32 = st_read_f32(&pdd_st, "pdd_head5_vel_f32", &[img_rows, patch_dim])?;

    let pdd_fused_mm = open_st_file(&dir.join("pdd_fused_f32_ref.safetensors"))?;
    let pdd_fused_st = SafeTensors::deserialize(&pdd_fused_mm)?;
    let pdd_norm_out_bf16 =
        st_read_bf16(&pdd_fused_st, "pdd_norm_out_bf16", &[img_rows, spec.hidden])?;
    let pdd_head0_fused_f32 =
        st_read_f32(&pdd_fused_st, "pdd_head0_fused_f32", &[img_rows, patch_dim])?;
    let pdd_head5_fused_f32 =
        st_read_f32(&pdd_fused_st, "pdd_head5_fused_f32", &[img_rows, patch_dim])?;

    let dit_mm = open_st_file(&dir.join("dit_final_latent_ref_bf16.safetensors"))?;
    let dit_st = SafeTensors::deserialize(&dit_mm)?;
    let final_latent_ref = st_read_f32(&dit_st, "final_latent", &[spec.in_channels, lh, lw])?;

    let vae_mm = open_st_file(&dir.join("vae_ref_bf16.safetensors"))?;
    let vae_st = SafeTensors::deserialize(&vae_mm)?;
    let vae_canvas_ref = st_read_f32(&vae_st, "canvas", &[STEP3_HEIGHT, STEP3_WIDTH, 3])?;
    let rgb_v = vae_st.tensor("rgb8").context("missing rgb8")?;
    ensure!(
        rgb_v.dtype() == Dtype::U8 && rgb_v.shape() == [STEP3_HEIGHT, STEP3_WIDTH, 3],
        "rgb8 dtype/shape mismatch"
    );
    let vae_rgb8_ref = rgb_v.data().to_vec();

    Ok(Step3Fixtures {
        token_ids,
        cond_ref_bf16,
        init_noise,
        position_ids,
        token_tags,
        vel0_ref_bf16,
        pdd_norm_out_bf16,
        pdd_head0_fused_f32,
        pdd_head5_fused_f32,
        pdd_head0_vel_f32,
        pdd_head5_vel_f32,
        final_latent_ref,
        vae_canvas_ref,
        vae_rgb8_ref,
    })
}

fn write_rgb_png(path: &Path, width: usize, height: usize, rgb: &[u8]) -> Result<()> {
    let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
    write_png(&mut file, width, height, rgb)
}

fn run_step3_pdd_probe(
    dev: &TpuDevice,
    model: &Path,
    fix: &Step3Fixtures,
) -> Result<PddProbeReport> {
    let got_h0 = run_pdd_proj_out_with_device(dev, model, &fix.pdd_norm_out_bf16, 0)?;
    let got_h5 = run_pdd_proj_out_with_device(dev, model, &fix.pdd_norm_out_bf16, 5)?;
    let head0 = compute_f32_metrics(&got_h0, &fix.pdd_head0_fused_f32)?;
    let head5 = compute_f32_metrics(&got_h5, &fix.pdd_head5_fused_f32)?;
    let head5_vs_head0 = compute_f32_metrics(&got_h5, &fix.pdd_head0_fused_f32)?;
    let head0_vs_eager_bf16 = compute_f32_metrics(&got_h0, &fix.pdd_head0_vel_f32)?;
    let head5_vs_eager_bf16 = compute_f32_metrics(&got_h5, &fix.pdd_head5_vel_f32)?;
    let passed = head0.all_finite
        && head5.all_finite
        && head0.rel_l2 <= STEP3_PDD_F32_REL_L2_TOL
        && head0.rel_max_abs <= STEP3_PDD_F32_REL_MAX_ABS_TOL
        && head5.rel_l2 <= STEP3_PDD_F32_REL_L2_TOL
        && head5.rel_max_abs <= STEP3_PDD_F32_REL_MAX_ABS_TOL
        && head5_vs_head0.rel_l2 > STEP3_PDD_HEAD5_VS_HEAD0_MIN_REL_L2;
    println!(
        "TPU_STEP3_PDD_F32_PROBE head0_rel_l2={:.6e} head0_rel_max_abs={:.6e} head5_rel_l2={:.6e} head5_rel_max_abs={:.6e} head5_vs_head0_rel_l2={:.6e} eager_h0_rel_l2={:.6e} eager_h5_rel_l2={:.6e} pass={passed}",
        head0.rel_l2,
        head0.rel_max_abs,
        head5.rel_l2,
        head5.rel_max_abs,
        head5_vs_head0.rel_l2,
        head0_vs_eager_bf16.rel_l2,
        head5_vs_eager_bf16.rel_l2
    );
    Ok(PddProbeReport {
        head0,
        head5,
        head5_vs_head0,
        head0_vs_eager_bf16,
        head5_vs_eager_bf16,
        passed,
    })
}

fn run_step4c_qtiled_4102_probe(
    dev: &TpuDevice,
    model: &Path,
    spec: &ImageSpec,
    text_rows: usize,
) -> Result<Qtiled4102ProbeReport> {
    let (canvas_h, canvas_w) = image_canvas(spec, 1024, 2048, 2048)?;
    let (lh, lw) = image_latent_extent(spec, canvas_h, canvas_w)?;
    let text_tags = vec![TEXT_TAG; text_rows];
    let layout = image_layout(spec, &text_tags, &[], lh, lw)?;
    let rows = layout.rows();
    let schedule = ImageSchedule::published()?;
    let row_plan = image_row_plan(&layout, &schedule)?;
    let adaln_plan = AdalnPlan::from_tags(&layout.token_tags, &row_plan)?;
    let pairs = adaln_plan.pairs.len();
    let (head_chunk, q_tile) =
        select_dit_attention_plan(rows, spec.heads, 15 * 1024 * 1024 * 1024)?;

    let shard0 = model
        .join("transformer_diffusers")
        .join("diffusion_pytorch_model-00001-of-00012.safetensors");
    let hbm_before = dev.memory_stats()?.bytes_in_use;
    let weights = load_block_active_weights_from_shard(&shard0, spec, 0)?;
    let time_embedder = load_time_embedder_from_shard(&shard0, spec)?;
    let adaln_proj = load_block_adaln_proj_from_shard(&shard0, spec, 0)?;
    let adaln_table =
        compute_block_adaln_table(dev, spec, &time_embedder, &adaln_proj, &adaln_plan)?;
    drop(adaln_proj);

    let sem = HostSemantics::ImmutableOnlyDuringCall;
    let d = spec.hidden as i64;
    let w = (spec.heads * spec.head_dim) as i64;
    let hd = spec.head_dim as i64;
    let f = spec.ffn as i64;
    let f2 = (2 * spec.ffn) as i64;
    let weight_bufs = [
        dev.upload_bf16(&weights.norm1, &[d], sem)?,
        dev.upload_bf16(&weights.to_q, &[w, d], sem)?,
        dev.upload_bf16(&weights.to_k, &[w, d], sem)?,
        dev.upload_bf16(&weights.to_v, &[w, d], sem)?,
        dev.upload_bf16(&weights.norm_q, &[hd], sem)?,
        dev.upload_bf16(&weights.norm_k, &[hd], sem)?,
        dev.upload_bf16(&weights.to_out, &[d, w], sem)?,
        dev.upload_bf16(&weights.norm2, &[d], sem)?,
        dev.upload_bf16(&weights.ff_up, &[f2, d], sem)?,
        dev.upload_bf16(&weights.ff_down, &[d, f], sem)?,
    ];
    drop(weights);

    // Coprime deterministic input signal across rows (period 251) and hidden (period 131).
    let mut x_host = Vec::with_capacity(rows * spec.hidden);
    for r in 0..rows {
        let a = ((r * 37) % 251) as f32 / 251.0 - 0.5;
        for c in 0..spec.hidden {
            let b = ((r * 13 + c * 29) % 131) as f32 / 131.0 - 0.5;
            x_host.push(bf16::from_f32(0.5 * a + 0.5 * b));
        }
    }
    let x_buf = dev.upload_bf16(&x_host, &[rows as i64, d], sem)?;
    let adaln_buf = dev.upload_bf16(&adaln_table, &[pairs as i64, 6, d], sem)?;
    let row_pairs_i32: Vec<i32> = adaln_plan.row_pairs[0]
        .iter()
        .map(|&v| i32::try_from(v).context("row_pair overflows i32"))
        .collect::<Result<Vec<_>>>()?;
    let row_pairs_buf = dev.upload_i32(&row_pairs_i32, &[rows as i64], sem)?;
    let rotary_dim = 6 * spec.rope_freq_dim;
    let rotary_host = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &layout.position_ids);
    let rotary_buf = dev.upload_bf16(&rotary_host, &[rows as i64, rotary_dim as i64], sem)?;

    let mut args: Vec<&crate::backend::tpu::TpuBuffer> = Vec::with_capacity(14);
    args.push(&x_buf);
    args.push(&adaln_buf);
    args.push(&row_pairs_buf);
    args.push(&rotary_buf);
    for wb in &weight_bufs {
        args.push(wb);
    }
    let out_bytes = rows * spec.hidden * 2;

    let untiled_exec = compile_h3_dit_block_tiled(dev, spec, (rows, pairs, head_chunk), 0)?;
    let untiled_peak_bytes = Some(untiled_exec.compiled_memory_stats.peak_memory_in_bytes);
    let _ = untiled_exec.execute(&args, &[out_bytes])?;
    let t_u = Instant::now();
    let untiled_outs = untiled_exec.execute(&args, &[out_bytes])?;
    let untiled_exec_ms = t_u.elapsed().as_secs_f64() * 1e3;
    let untiled_host = untiled_outs[0].download_bf16()?;
    drop((untiled_outs, untiled_exec));

    let qtiled_exec = compile_h3_dit_block_tiled(dev, spec, (rows, pairs, head_chunk), q_tile)?;
    let qtiled_peak_bytes = Some(qtiled_exec.compiled_memory_stats.peak_memory_in_bytes);
    let _ = qtiled_exec.execute(&args, &[out_bytes])?;
    let t_q = Instant::now();
    let qtiled_outs = qtiled_exec.execute(&args, &[out_bytes])?;
    let qtiled_exec_ms = t_q.elapsed().as_secs_f64() * 1e3;
    let qtiled_host = qtiled_outs[0].download_bf16()?;
    drop((
        qtiled_outs,
        qtiled_exec,
        x_buf,
        adaln_buf,
        row_pairs_buf,
        rotary_buf,
        weight_bufs,
    ));

    let hbm_after = dev.memory_stats()?.bytes_in_use;
    let hbm_ok = hbm_after <= hbm_before + HBM_RELEASE_SLACK_BYTES;
    let metrics_vs_untiled = compute_metrics(&qtiled_host, &untiled_host)?;
    let passed = metrics_vs_untiled.all_finite
        && metrics_vs_untiled.rel_l2 <= DIT_REL_L2_TOL
        && metrics_vs_untiled.rel_max_abs <= DIT_REL_MAX_ABS_TOL
        && hbm_ok;
    println!(
        "TPU_STEP4C_QTILED_4102_PROBE rows={rows} hc={head_chunk} q_tile={q_tile} peak_untiled={untiled_peak_bytes:?} peak_qtiled={qtiled_peak_bytes:?} exec_untiled_ms={untiled_exec_ms:.2} exec_qtiled_ms={qtiled_exec_ms:.2} rel_l2={:.6e} rel_max_abs={:.6e} hbm_ok={hbm_ok} pass={passed}",
        metrics_vs_untiled.rel_l2, metrics_vs_untiled.rel_max_abs
    );
    Ok(Qtiled4102ProbeReport {
        rows,
        head_chunk,
        q_tile,
        untiled_peak_bytes,
        qtiled_peak_bytes,
        untiled_exec_ms,
        qtiled_exec_ms,
        metrics_vs_untiled,
        passed,
    })
}

fn run_step3_dit_controls(
    dev: &TpuDevice,
    dit: &TpuImageDit,
    spec: &ImageSpec,
    fix: &Step3Fixtures,
    latent_extent: [usize; 2],
) -> Result<Vec<ControlReport>> {
    let mut controls = Vec::with_capacity(5);
    let min_step0 = STEP3_CONTROL_MIN_MULT * STEP3_DIT_STEP0_REL_L2_TOL;
    let min_final = STEP3_CONTROL_MIN_MULT * STEP3_DIT_FINAL_REL_L2_TOL;

    // Control 1: non-square 16x32 RoPE (h, w) transpose on step-0 velocity.
    let (_, rep_rope) = dit.sample_with_controls(
        dev,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            transpose_rope_hw: true,
            stop_after_step0: true,
            ..Default::default()
        },
    )?;
    let m_rope = compute_f32_metrics(&rep_rope.step0_velocity, &fix.vel0_ref_bf16)?;
    let c_rope = ControlReport {
        name: "dit_step0_rope_hw_transpose".into(),
        rel_l2: m_rope.rel_l2,
        rel_max_abs: m_rope.rel_max_abs,
        min_expected_rel_l2: min_step0,
        failed_as_required: m_rope.rel_l2 > min_step0,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        c_rope.name,
        c_rope.rel_l2,
        c_rope.min_expected_rel_l2,
        c_rope.rel_l2 / STEP3_DIT_STEP0_REL_L2_TOL,
        c_rope.failed_as_required
    );
    controls.push(c_rope);

    // Control 2: wrong step-0 timestep index (timesteps[5] instead of timesteps[0]).
    let (_, rep_ts) = dit.sample_with_controls(
        dev,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            wrong_step0_timestep_index: Some(5),
            stop_after_step0: true,
            ..Default::default()
        },
    )?;
    let m_ts = compute_f32_metrics(&rep_ts.step0_velocity, &fix.vel0_ref_bf16)?;
    let c_ts = ControlReport {
        name: "dit_step0_wrong_timestep".into(),
        rel_l2: m_ts.rel_l2,
        rel_max_abs: m_ts.rel_max_abs,
        min_expected_rel_l2: min_step0,
        failed_as_required: m_ts.rel_l2 > min_step0,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        c_ts.name,
        c_ts.rel_l2,
        c_ts.min_expected_rel_l2,
        c_ts.rel_l2 / STEP3_DIT_STEP0_REL_L2_TOL,
        c_ts.failed_as_required
    );
    controls.push(c_ts);

    // Control 3: skip both text refiner transformer blocks on step-0 velocity (> 3.0x STEP3_DIT_STEP0_REL_L2_TOL).
    let (_, rep_refiner) = dit.sample_with_controls(
        dev,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            skip_refiner_blocks: true,
            stop_after_step0: true,
            ..Default::default()
        },
    )?;
    let m_refiner = compute_f32_metrics(&rep_refiner.step0_velocity, &fix.vel0_ref_bf16)?;
    let c_refiner = ControlReport {
        name: "dit_step0_skip_refiner_blocks".into(),
        rel_l2: m_refiner.rel_l2,
        rel_max_abs: m_refiner.rel_max_abs,
        min_expected_rel_l2: min_step0,
        failed_as_required: m_refiner.rel_l2 > min_step0,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        c_refiner.name,
        c_refiner.rel_l2,
        c_refiner.min_expected_rel_l2,
        c_refiner.rel_l2 / STEP3_DIT_STEP0_REL_L2_TOL,
        c_refiner.failed_as_required
    );
    controls.push(c_refiner);

    // Control 4: Q-tiled attention masking the last key tile (`[rows - q_tile..rows)`) on step-0 velocity
    // (> 3.0x frozen STEP3_DIT_STEP0_REL_L2_TOL = 1.359256e-1).
    let (_, rep_qmask) = dit.sample_with_controls(
        dev,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            force_q_tile: Some(256),
            mask_last_key_tile: true,
            stop_after_step0: true,
            ..Default::default()
        },
    )?;
    let m_qmask = compute_f32_metrics(&rep_qmask.step0_velocity, &fix.vel0_ref_bf16)?;
    let c_qmask = ControlReport {
        name: "dit_step0_qtiled_mask_last_key_tile".into(),
        rel_l2: m_qmask.rel_l2,
        rel_max_abs: m_qmask.rel_max_abs,
        min_expected_rel_l2: min_step0,
        failed_as_required: m_qmask.rel_l2 > min_step0,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        c_qmask.name,
        c_qmask.rel_l2,
        c_qmask.min_expected_rel_l2,
        c_qmask.rel_l2 / STEP3_DIT_STEP0_REL_L2_TOL,
        c_qmask.failed_as_required
    );
    controls.push(c_qmask);

    // Control 5: negated velocity Euler sign (`latents -= dt * vel`) over all 6 steps.
    let (bad_rows, _) = dit.sample_with_controls(
        dev,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            negate_euler_velocity: true,
            ..Default::default()
        },
    )?;
    let bad_lat = unpatchify_latents(
        &bad_rows,
        (spec.in_channels, 1, latent_extent[0], latent_extent[1]),
        spec.patch,
    );
    let m_euler = compute_f32_metrics(&bad_lat, &fix.final_latent_ref)?;
    let c_euler = ControlReport {
        name: "dit_final_wrong_euler_sign".into(),
        rel_l2: m_euler.rel_l2,
        rel_max_abs: m_euler.rel_max_abs,
        min_expected_rel_l2: min_final,
        failed_as_required: m_euler.rel_l2 > min_final,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        c_euler.name,
        c_euler.rel_l2,
        c_euler.min_expected_rel_l2,
        c_euler.rel_l2 / STEP3_DIT_FINAL_REL_L2_TOL,
        c_euler.failed_as_required
    );
    controls.push(c_euler);
    Ok(controls)
}

#[test]
#[ignore = "TPU; FF_TPU_LIB, FF_H3_IMAGE_MODEL, FF_TPU_STEP3_FIXTURES"]
fn tpu_h3_image_full_pipeline_gate() -> Result<()> {
    let lib_path = env_path("FF_TPU_LIB")?;
    let model = env_path("FF_H3_IMAGE_MODEL")?;
    let fixtures_dir = env_path("FF_TPU_STEP3_FIXTURES")?;
    let out_dir = env::var_os("FF_TPU_GATE_OUT").map(PathBuf::from);

    let spec = ImageSpec::read(&model)?;
    let fix = load_step3_fixtures(&fixtures_dir, &spec)?;
    let (canvas_h, canvas_w) = image_canvas(&spec, STEP3_HEIGHT, STEP3_WIDTH, STEP3_MIN_AREA)?;
    ensure!(
        canvas_h == STEP3_HEIGHT && canvas_w == STEP3_WIDTH,
        "Step 3 canvas mismatch: got {canvas_h}x{canvas_w}"
    );
    let (lh, lw) = image_latent_extent(&spec, canvas_h, canvas_w)?;
    let tokenizer = Tokenizer::load(&model.join("text_encoder"))?;
    let raw_ids = tokenizer.encode_chat(STEP3_PROMPT)?;
    let (prompt_token_ids, prompt_text_tags) = image_text_rows(&raw_ids)?;
    ensure!(
        prompt_token_ids == fix.token_ids,
        "prompt tokenization does not match frozen fixture token_ids"
    );
    let text_rows = fix.token_ids.len();
    let text_tags = vec![TEXT_TAG; text_rows];
    ensure!(
        prompt_text_tags == text_tags,
        "prompt text_tags do not match TEXT_TAG"
    );
    let layout = image_layout(&spec, &text_tags, &[], lh, lw)?;
    ensure!(
        layout.position_ids == fix.position_ids && layout.token_tags == fix.token_tags,
        "Step 3 layout does not match frozen init_noise fixture"
    );

    // Stage 0: CPU image_noise_draw bit-exact against frozen init_noise fixture.
    let cpu_noise = image_noise_draw(STEP3_SEED, fix.init_noise.len());
    let init_noise_bit_diffs = cpu_noise
        .iter()
        .zip(&fix.init_noise)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "TPU_STEP3_STAGE0_NOISE elems={} bit_diffs={init_noise_bit_diffs}",
        fix.init_noise.len()
    );
    ensure!(
        init_noise_bit_diffs == 0,
        "CPU image_noise_draw differed from init_noise fixture on {init_noise_bit_diffs} entries"
    );

    let dev = TpuDevice::open(&lib_path, 0)?;

    // Stage 1a: One-shot Qwen3-VL text conditioner (50 layers, selective 11 shards, direct mmap -> HBM).
    let (cond_tpu, cond_report) = run_conditioner_with_device(&dev, &model, &fix.token_ids)?;
    let cond_metrics = compute_metrics(&cond_tpu, &fix.cond_ref_bf16)?;
    let cond_hbm_ok =
        cond_report.hbm_after_drop_bytes <= cond_report.hbm_before_bytes + HBM_RELEASE_SLACK_BYTES;
    let cond_pass = cond_metrics.all_finite
        && cond_metrics.rel_l2 <= STEP3_COND_REL_L2_TOL
        && cond_metrics.rel_max_abs <= STEP3_COND_REL_MAX_ABS_TOL
        && cond_hbm_ok;
    println!(
        "TPU_STEP3_STAGE1_COND layers={} rel_l2={:.6e} rel_max_abs={:.6e} open_ms={:.1} compile_ms={:.1} read_ms={:.1} h2d_ms={:.1} exec_ms={:.1} unaligned={} hbm_before={} hbm_after={} elapsed_ms={:.1} pass={cond_pass}",
        cond_report.layers_run,
        cond_metrics.rel_l2,
        cond_metrics.rel_max_abs,
        cond_report.open_ms,
        cond_report.compile_ms,
        cond_report.read_ms,
        cond_report.h2d_ms,
        cond_report.exec_ms,
        cond_report.unaligned_scratch_tensors.len(),
        cond_report.hbm_before_bytes,
        cond_report.hbm_after_drop_bytes,
        cond_report.elapsed_ms
    );

    // Stage 1b: Resident TpuConditioner (pinned_host + cached compile + direct rows<=128 causal-mask control).
    let cond_res_hbm_before = dev.memory_stats()?.bytes_in_use;
    let mut cond_res = TpuConditioner::load(&dev, &model)?;
    let pinned_h2d_layer0 = cond_res.measure_layer0_pinned_h2d(&dev)?;
    if let Some((bytes, ms, gb_s)) = pinned_h2d_layer0 {
        println!("TPU_STEP4A_PINNED_H2D layer=0 bytes={bytes} elapsed_ms={ms:.2} gb_s={gb_s:.2}");
    }
    let (cond_res_out1, cond_res_call1) = cond_res.encode(&dev, &fix.token_ids)?;
    let bit_diffs_call1 = cond_res_out1
        .iter()
        .zip(&cond_tpu)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let (cond_res_out2, cond_res_call2) = cond_res.encode(&dev, &fix.token_ids)?;
    let bit_diffs_call2 = cond_res_out2
        .iter()
        .zip(&cond_tpu)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let (cond_nocausal_out, _) = cond_res.encode_with_controls(
        &dev,
        &fix.token_ids,
        &ConditionerOptions {
            disable_causal_mask: true,
            disable_deepstack: false,
        },
    )?;
    let m_cond_ctrl = compute_metrics(&cond_nocausal_out, &fix.cond_ref_bf16)?;
    let min_cond_ctrl = STEP3_CONTROL_MIN_MULT * STEP3_COND_REL_L2_TOL;
    let cond_causal_control = ControlReport {
        name: "cond_direct_attn_no_causal_mask".into(),
        rel_l2: m_cond_ctrl.rel_l2,
        rel_max_abs: m_cond_ctrl.rel_max_abs,
        min_expected_rel_l2: min_cond_ctrl,
        failed_as_required: m_cond_ctrl.rel_l2 > min_cond_ctrl,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        cond_causal_control.name,
        cond_causal_control.rel_l2,
        cond_causal_control.min_expected_rel_l2,
        cond_causal_control.rel_l2 / STEP3_COND_REL_L2_TOL,
        cond_causal_control.failed_as_required
    );
    let (res_load_open_ms, res_load_read_ms, res_load_h2d_ms) = cond_res.load_timings_ms();
    let res_load_unaligned = cond_res.unaligned_scratch_tensors().to_vec();
    let res_hbm_layers = cond_res
        .plan()
        .context("resident conditioner missing measured execution plan")?
        .count(BlockPlacement::HbmResident);
    drop(cond_res);
    let cond_res_hbm_after = dev.memory_stats()?.bytes_in_use;
    let cond_res_hbm_ok = cond_res_hbm_after <= cond_res_hbm_before + HBM_RELEASE_SLACK_BYTES;
    let cond_resident_pass = res_hbm_layers == 0
        && bit_diffs_call1 == 0
        && bit_diffs_call2 == 0
        && cond_res_call2.compile_ms == 0.0
        && cond_res_hbm_ok
        && cond_causal_control.failed_as_required;
    println!(
        "TPU_STEP4A_STAGE1_RESIDENT pinned={} disk={} load_open_ms={:.1} load_read_ms={:.1} load_h2d_ms={:.1} call1_ms={:.1} (compile={:.1} h2d={:.1} exec={:.1}) call2_ms={:.1} (compile={:.1} h2d={:.1} exec={:.1}) bit_diffs=({bit_diffs_call1},{bit_diffs_call2}) unaligned={} hbm_ok={cond_res_hbm_ok} pass={cond_resident_pass}",
        cond_res_call1.pinned_host_layers,
        cond_res_call1.disk_layers,
        res_load_open_ms,
        res_load_read_ms,
        res_load_h2d_ms,
        cond_res_call1.elapsed_ms,
        cond_res_call1.compile_ms,
        cond_res_call1.h2d_ms,
        cond_res_call1.exec_ms,
        cond_res_call2.elapsed_ms,
        cond_res_call2.compile_ms,
        cond_res_call2.h2d_ms,
        cond_res_call2.exec_ms,
        res_load_unaligned.len(),
    );
    let conditioner_resident = ResidentConditionerReport {
        load_open_ms: res_load_open_ms,
        load_read_ms: res_load_read_ms,
        load_h2d_ms: res_load_h2d_ms,
        load_unaligned_scratch_tensors: res_load_unaligned,
        pinned_h2d_layer0_bytes: pinned_h2d_layer0.map(|(b, _, _)| b),
        pinned_h2d_layer0_ms: pinned_h2d_layer0.map(|(_, ms, _)| ms),
        pinned_h2d_layer0_gb_s: pinned_h2d_layer0.map(|(_, _, gb)| gb),
        call1: cond_res_call1,
        call2: cond_res_call2,
        bit_diffs_call1,
        bit_diffs_call2,
        hbm_before_bytes: cond_res_hbm_before,
        hbm_after_drop_bytes: cond_res_hbm_after,
        causal_mask_control: cond_causal_control,
        passed: cond_resident_pass,
    };

    // Stage 2a: Direct F32 pdd_proj_out head-0/5 & HIGHEST precision probe on frozen BF16 norm_out rows.
    let pdd_probe = run_step3_pdd_probe(&dev, &model, &fix)?;

    // One resident DiT load serves Stage 2b (calls 1 & 2 + Q-tiled step 0), five Stage 2d controls, and Stage 4 E2E DiT.
    let dit_hbm_before = dev.memory_stats()?.bytes_in_use;
    let dit = TpuImageDit::load(&dev, &model, &layout)?;

    // Stage 2b: Full 50-block 6-step DiT isolated on derived live plan, plus resident 2nd-call bit-exactness.
    let (dit_rows, mut dit_report) = dit.sample(&dev, &fix.init_noise, &fix.cond_ref_bf16)?;
    let (dit_rows_call2, dit_report_call2) =
        dit.sample(&dev, &fix.init_noise, &fix.cond_ref_bf16)?;
    let dit_call2_bit_diffs = dit_rows_call2
        .iter()
        .zip(&dit_rows)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "TPU_STEP4B_DIT_RESIDENT_CALL2 refiner_pinned={} refiner_ms={:.1} blocks_ms={:.1} hbm_blocks_ms={:.1} streamed_blocks_ms={:.1} head_ms={:.1} elapsed_ms={:.1} bit_diffs={dit_call2_bit_diffs}",
        dit_report_call2.refiner_pinned_host,
        dit_report_call2.refiner_ms,
        dit_report_call2.blocks_ms,
        dit_report_call2.hbm_blocks_ms,
        dit_report_call2.streamed_blocks_ms,
        dit_report_call2.head_ms,
        dit_report_call2.elapsed_ms
    );
    let (_, rep_qtiled_step0) = dit.sample_with_controls(
        &dev,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            force_q_tile: Some(256),
            stop_after_step0: true,
            ..Default::default()
        },
    )?;
    let dit_qtiled_step0_metrics =
        compute_f32_metrics(&rep_qtiled_step0.step0_velocity, &fix.vel0_ref_bf16)?;
    let dit_qtiled_vs_untiled =
        compute_f32_metrics(&rep_qtiled_step0.step0_velocity, &dit_report.step0_velocity)?;
    let dit_qtiled_step0_pass = dit_qtiled_step0_metrics.all_finite
        && dit_qtiled_step0_metrics.rel_l2 <= STEP3_DIT_STEP0_REL_L2_TOL
        && dit_qtiled_step0_metrics.rel_max_abs <= STEP3_DIT_STEP0_REL_MAX_ABS_TOL;
    println!(
        "TPU_STEP4C_DIT_QTILED_STEP0 q_tile={} rel_l2={:.6e} rel_max_abs={:.6e} vs_untiled_rel_l2={:.6e} pass={dit_qtiled_step0_pass}",
        rep_qtiled_step0.q_tile,
        dit_qtiled_step0_metrics.rel_l2,
        dit_qtiled_step0_metrics.rel_max_abs,
        dit_qtiled_vs_untiled.rel_l2
    );
    let active_block_bytes = active_dit_block_bytes_from_ckpt(&model, &spec)?;
    check_live_plan(
        &dit_report.live_topology,
        &dit_report.live_plan,
        &spec,
        active_block_bytes,
    )?;
    let refiner_bytes = ((spec.hidden * spec.text_dim + 2 * spec.hidden) * 2) as u64
        + (spec.refiner_layers as u64) * active_block_bytes;
    let expect_refiner_pinned = dit_report.live_topology.has_pinned_host
        && dit_report
            .live_plan
            .host_staged_bytes
            .saturating_add(refiner_bytes)
            <= dit_report.live_plan.usable_host_bytes;
    let refiner_pinned_ok = dit_report.refiner_pinned_host == expect_refiner_pinned;
    let prefetch_ok = dit_report.live_plan.prefetch_depth == 0
        || dit_report
            .per_step_stats
            .iter()
            .all(|st| st.overlapped_prefetches > 0);
    let dit_step0_metrics = compute_f32_metrics(&dit_report.step0_velocity, &fix.vel0_ref_bf16)?;
    let dit_latent = unpatchify_latents(&dit_rows, (spec.in_channels, 1, lh, lw), spec.patch);
    let dit_final_metrics = compute_f32_metrics(&dit_latent, &fix.final_latent_ref)?;

    // Stage 2d: Five Stage 2 discriminating controls (reusing resident DiT, each > 3.0x stage tol).
    let dit_controls = run_step3_dit_controls(&dev, &dit, &spec, &fix, [lh, lw])?;
    let dit_controls_pass =
        dit_controls.len() == 5 && dit_controls.iter().all(|c| c.failed_as_required);

    // Stage 4 (DiT leg): Composed E2E using Stage 0 CPU noise and Stage 1 TPU conditioner output.
    let (e2e_rows, _) = dit.sample(&dev, &cpu_noise, &cond_tpu)?;
    let e2e_latent = unpatchify_latents(&e2e_rows, (spec.in_channels, 1, lh, lw), spec.patch);

    drop(dit);
    dit_report.hbm_before_bytes = dit_hbm_before;
    dit_report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    let dit_hbm_ok =
        dit_report.hbm_after_drop_bytes <= dit_report.hbm_before_bytes + HBM_RELEASE_SLACK_BYTES;
    let dit_pass = dit_step0_metrics.all_finite
        && dit_step0_metrics.rel_l2 <= STEP3_DIT_STEP0_REL_L2_TOL
        && dit_step0_metrics.rel_max_abs <= STEP3_DIT_STEP0_REL_MAX_ABS_TOL
        && dit_qtiled_step0_pass
        && dit_final_metrics.all_finite
        && dit_final_metrics.rel_l2 <= STEP3_DIT_FINAL_REL_L2_TOL
        && dit_final_metrics.rel_max_abs <= STEP3_DIT_FINAL_REL_MAX_ABS_TOL
        && dit_call2_bit_diffs == 0
        && refiner_pinned_ok
        && prefetch_ok
        && dit_hbm_ok;
    println!(
        "TPU_STEP3_STAGE2_DIT resident={} pinned={} disk={} prefetch_depth={} refiner_pinned={} unaligned={} step0_rel_l2={:.6e} final_rel_l2={:.6e} final_rel_max_abs={:.6e} call2_bit_diffs={dit_call2_bit_diffs} prefetch_ok={prefetch_ok} hbm_ok={dit_hbm_ok} load_open_ms={:.1} load_adaln_ms={:.1} load_compile_ms={:.1} load_blocks_ms={:.1} load_refiner_ms={:.1} refiner_ms={:.1} blocks_ms={:.1} hbm_blocks_ms={:.1} streamed_blocks_ms={:.1} head_ms={:.1} elapsed_ms={:.1} pass={dit_pass}",
        dit_report.live_plan.count(BlockPlacement::HbmResident),
        dit_report
            .live_plan
            .count(BlockPlacement::PinnedHostStreamed),
        dit_report.live_plan.count(BlockPlacement::DiskStreamed),
        dit_report.live_plan.prefetch_depth,
        dit_report.refiner_pinned_host,
        dit_report.unaligned_scratch_tensors.len(),
        dit_step0_metrics.rel_l2,
        dit_final_metrics.rel_l2,
        dit_final_metrics.rel_max_abs,
        dit_report.load_open_ms,
        dit_report.load_adaln_ms,
        dit_report.load_compile_ms,
        dit_report.load_blocks_ms,
        dit_report.load_refiner_ms,
        dit_report.refiner_ms,
        dit_report.blocks_ms,
        dit_report.hbm_blocks_ms,
        dit_report.streamed_blocks_ms,
        dit_report.head_ms,
        dit_report.elapsed_ms
    );

    // Stage 2e: Production 2048x1024 (R=4102) Q-tiled vs untiled block-0 probe on frozen Step 2 tolerances.
    let dit_qtiled_4102_probe = run_step4c_qtiled_4102_probe(&dev, &model, &spec, text_rows)?;

    // Stage 2c: Independent fresh load forcing DiskStreamed (>= 2 blocks + DiskStreamed refiner) and bit-exact vs Stage 2b.
    let host_blocks = dit_report
        .live_plan
        .count(BlockPlacement::PinnedHostStreamed)
        + dit_report
            .live_plan
            .count(BlockPlacement::PageableHostStreamed);
    let target_host_bytes = host_blocks.saturating_sub(3) as u64 * active_block_bytes;
    let host_cap_bytes = TpuTopology::host_cap_for_usable_bytes(target_host_bytes);
    let (forced_rows, forced_report) = image_sample_with_device_controls(
        &dev,
        &model,
        &layout,
        &fix.init_noise,
        &fix.cond_ref_bf16,
        &DitSampleOptions {
            host_available_cap_bytes: Some(host_cap_bytes),
            ..Default::default()
        },
    )?;
    check_live_plan(
        &forced_report.live_topology,
        &forced_report.live_plan,
        &spec,
        active_block_bytes,
    )?;
    let forced_disk_blocks = forced_report.live_plan.count(BlockPlacement::DiskStreamed);
    let forced_disk_executed = forced_report
        .per_step_stats
        .iter()
        .all(|st| st.disk_blocks_run == forced_disk_blocks);
    let forced_bit_diffs = forced_rows
        .iter()
        .zip(&dit_rows)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let forced_disk_pass = forced_disk_blocks >= 2
        && forced_disk_executed
        && !forced_report.refiner_pinned_host
        && forced_bit_diffs == 0;
    println!(
        "TPU_STEP3_STAGE2_DISK_FORCED host_cap={host_cap_bytes} disk_blocks={forced_disk_blocks} disk_executed={forced_disk_executed} refiner_pinned={} load_adaln_ms={:.1} load_blocks_ms={:.1} load_refiner_ms={:.1} refiner_ms={:.1} bit_diffs={forced_bit_diffs} pass={forced_disk_pass}",
        forced_report.refiner_pinned_host,
        forced_report.load_adaln_ms,
        forced_report.load_blocks_ms,
        forced_report.load_refiner_ms,
        forced_report.refiner_ms,
    );
    let dit_forced_disk = DiskForcedReport {
        disk_blocks: forced_disk_blocks,
        host_cap_bytes,
        refiner_pinned_host: forced_report.refiner_pinned_host,
        bit_diffs: forced_bit_diffs,
        passed: forced_disk_pass,
        live_plan: forced_report.live_plan,
    };

    // One resident Image VAE load serves Stage 3, the VAE RoPE control, and Stage 4 E2E VAE.
    let vae_hbm_before = dev.memory_stats()?.bytes_in_use;
    let vae = TpuImageVae::load(&dev, &model, [lh, lw])?;

    // Stage 3: Isolated 24-layer mixed-precision Image VAE decoder.
    let (vae_canvas, mut vae_report) = vae.decode(&dev, &fix.final_latent_ref)?;
    let vae_rgb8 = image_rgb8(
        &vae_canvas,
        [STEP3_HEIGHT, STEP3_WIDTH],
        [STEP3_HEIGHT, STEP3_WIDTH],
    )?;
    let vae_canvas_metrics = compute_f32_metrics(&vae_canvas, &fix.vae_canvas_ref)?;
    let vae_rgb8_metrics = compute_rgb8_metrics(&vae_rgb8, &fix.vae_rgb8_ref)?;

    // Stage 3 control: transposed 2D RoPE (h, w) on non-square 16x32 tiles (> 3.0x tol).
    let (vae_bad_canvas, _) = vae.decode_with_controls(
        &dev,
        &fix.final_latent_ref,
        &VaeDecodeOptions {
            transpose_rope_hw: true,
        },
    )?;
    let m_vae_ctrl = compute_f32_metrics(&vae_bad_canvas, &fix.vae_canvas_ref)?;
    let min_vae_ctrl = STEP3_CONTROL_MIN_MULT * STEP3_VAE_CANVAS_REL_L2_TOL;
    let vae_rope_control = ControlReport {
        name: "vae_rope_hw_transpose".into(),
        rel_l2: m_vae_ctrl.rel_l2,
        rel_max_abs: m_vae_ctrl.rel_max_abs,
        min_expected_rel_l2: min_vae_ctrl,
        failed_as_required: m_vae_ctrl.rel_l2 > min_vae_ctrl,
    };
    println!(
        "TPU_STEP3_CONTROL name={} rel_l2={:.6e} min_expected={:.6e} mult_over_tol={:.2}x failed_as_required={}",
        vae_rope_control.name,
        vae_rope_control.rel_l2,
        vae_rope_control.min_expected_rel_l2,
        vae_rope_control.rel_l2 / STEP3_VAE_CANVAS_REL_L2_TOL,
        vae_rope_control.failed_as_required
    );

    // Stage 4 (VAE leg): Composed E2E decode of Stage 4 latents.
    let (e2e_canvas, _) = vae.decode(&dev, &e2e_latent)?;
    let e2e_rgb8 = image_rgb8(
        &e2e_canvas,
        [STEP3_HEIGHT, STEP3_WIDTH],
        [STEP3_HEIGHT, STEP3_WIDTH],
    )?;

    drop(vae);
    vae_report.hbm_before_bytes = vae_hbm_before;
    vae_report.hbm_after_drop_bytes = dev.memory_stats()?.bytes_in_use;
    let vae_hbm_ok =
        vae_report.hbm_after_drop_bytes <= vae_report.hbm_before_bytes + HBM_RELEASE_SLACK_BYTES;
    let vae_pass = vae_canvas_metrics.all_finite
        && vae_canvas_metrics.rel_l2 <= STEP3_VAE_CANVAS_REL_L2_TOL
        && vae_canvas_metrics.rel_max_abs <= STEP3_VAE_CANVAS_REL_MAX_ABS_TOL
        && vae_rgb8_metrics.mean_abs <= STEP3_VAE_RGB8_MEAN_ABS_TOL
        && vae_hbm_ok;
    println!(
        "TPU_STEP3_STAGE3_VAE tiles={} batch={} rel_l2={:.6e} rel_max_abs={:.6e} rgb8_mean={:.4} hbm_ok={vae_hbm_ok} load_weights_ms={:.1} load_compile_ms={:.1} exec_ms={:.1} cpu_stitch_ms={:.1} elapsed_ms={:.1} pass={vae_pass}",
        vae_report.tile_count,
        vae_report.tile_batch,
        vae_canvas_metrics.rel_l2,
        vae_canvas_metrics.rel_max_abs,
        vae_rgb8_metrics.mean_abs,
        vae_report.load_weights_ms,
        vae_report.load_compile_ms,
        vae_report.exec_ms,
        vae_report.cpu_stitch_ms,
        vae_report.elapsed_ms
    );

    let e2e_latent_metrics = compute_f32_metrics(&e2e_latent, &fix.final_latent_ref)?;
    let e2e_canvas_metrics = compute_f32_metrics(&e2e_canvas, &fix.vae_canvas_ref)?;
    let e2e_rgb8_metrics = compute_rgb8_metrics(&e2e_rgb8, &fix.vae_rgb8_ref)?;
    let e2e_pass = e2e_latent_metrics.all_finite
        && e2e_latent_metrics.rel_l2 <= STEP3_E2E_LATENT_REL_L2_TOL
        && e2e_latent_metrics.rel_max_abs <= STEP3_E2E_LATENT_REL_MAX_ABS_TOL
        && e2e_canvas_metrics.all_finite
        && e2e_canvas_metrics.rel_l2 <= STEP3_E2E_CANVAS_REL_L2_TOL
        && e2e_canvas_metrics.rel_max_abs <= STEP3_E2E_CANVAS_REL_MAX_ABS_TOL
        && e2e_rgb8_metrics.mean_abs <= STEP3_E2E_RGB8_MEAN_ABS_TOL;
    println!(
        "TPU_STEP3_STAGE4_E2E lat_rel_l2={:.6e} canvas_rel_l2={:.6e} rgb8_mean={:.4} pass={e2e_pass}",
        e2e_latent_metrics.rel_l2, e2e_canvas_metrics.rel_l2, e2e_rgb8_metrics.mean_abs
    );

    let overall_pass = cond_pass
        && cond_resident_pass
        && pdd_probe.passed
        && dit_qtiled_4102_probe.passed
        && dit_pass
        && forced_disk_pass
        && dit_controls_pass
        && vae_pass
        && vae_rope_control.failed_as_required
        && e2e_pass;
    let summary = Step3Summary {
        device: dev.attributes.clone(),
        prompt: STEP3_PROMPT.into(),
        width: STEP3_WIDTH,
        height: STEP3_HEIGHT,
        seed: STEP3_SEED,
        init_noise_bit_diffs,
        conditioner: cond_report,
        conditioner_metrics: cond_metrics,
        conditioner_resident,
        pdd_probe,
        dit_qtiled_4102_probe,
        dit_report,
        dit_call2_bit_diffs,
        dit_call2_refiner_ms: dit_report_call2.refiner_ms,
        dit_call2_blocks_ms: dit_report_call2.blocks_ms,
        dit_call2_elapsed_ms: dit_report_call2.elapsed_ms,
        dit_step0_metrics,
        dit_qtiled_step0_metrics,
        dit_final_metrics,
        dit_forced_disk,
        dit_controls,
        vae_report,
        vae_canvas_metrics,
        vae_rgb8_metrics,
        vae_rope_control,
        e2e_latent_metrics,
        e2e_canvas_metrics,
        e2e_rgb8_metrics,
        passed: overall_pass,
    };
    if let Some(dir) = out_dir {
        fs::create_dir_all(&dir)?;
        fs::write(
            dir.join("tpu-step3-summary.json"),
            serde_json::to_string_pretty(&summary)?,
        )?;
        write_rgb_png(
            &dir.join("tpu_1024x512_vae_iso.png"),
            STEP3_WIDTH,
            STEP3_HEIGHT,
            &vae_rgb8,
        )?;
        write_rgb_png(
            &dir.join("tpu_1024x512_e2e.png"),
            STEP3_WIDTH,
            STEP3_HEIGHT,
            &e2e_rgb8,
        )?;
    }
    println!(
        "TPU_STEP3_RESULT overall_pass={overall_pass} cond={cond_pass} cond_resident={cond_resident_pass} pdd={} qtiled_4102={} dit={dit_pass} disk_forced={forced_disk_pass} dit_ctrls={dit_controls_pass} vae={vae_pass} vae_ctrl={} e2e={e2e_pass}",
        summary.pdd_probe.passed,
        summary.dit_qtiled_4102_probe.passed,
        summary.vae_rope_control.failed_as_required
    );
    ensure!(
        overall_pass,
        "TPU Step 3 H3-Image full pipeline gate failed"
    );
    Ok(())
}
