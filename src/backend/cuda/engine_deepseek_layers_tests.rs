#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerBand {
    spread: f64,
    analytic: f64,
    bound: f64,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerBands {
    layer: usize,
    positions: Vec<usize>,
    bands: std::collections::BTreeMap<String, Vec<LayerBand>>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerSample {
    position: usize,
    input: Vec<u16>,
    carried_pre: Vec<f32>,
    attn_norm: Vec<u16>,
    ffn_norm: Vec<u16>,
    router_cutoff: f32,
    router_ids: Vec<i32>,
    route_weights: Vec<f32>,
    wo_b_codes: Vec<u8>,
    wo_b_scales: Vec<u8>,
    boundaries: std::collections::BTreeMap<String, Vec<f32>>,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct LayerSamples {
    layer: usize,
    revision: String,
    compress_ratio: u8,
    window_codes: Vec<Vec<u8>>,
    window_scales: Vec<Vec<u8>>,
    window_ids: Option<Vec<Vec<i32>>>,
    shared_compress_kv: Option<Vec<Vec<u16>>>,
    shared_index_k: Option<Vec<Vec<u16>>>,
    shared_topk_idxs: Option<Vec<Vec<i32>>>,
    compressed_kv: Option<Vec<Vec<u16>>>,
    compressed_codes: Option<Vec<Vec<u8>>>,
    compressed_scales: Option<Vec<Vec<u8>>>,
    compressed_ids: Option<Vec<Vec<i32>>>,
    samples: Vec<LayerSample>,
}

fn layer_bf(values: &[u16]) -> Vec<bf16> {
    values.iter().map(|&v| bf16::from_bits(v)).collect()
}

fn f32_below(value: f64) -> f64 {
    let rounded = value as f32;
    if f64::from(rounded) <= value {
        f64::from(f32::from_bits(rounded.to_bits().wrapping_sub(1)))
    } else {
        f64::from(rounded)
    }
}

fn f32_above(value: f64) -> f64 {
    let rounded = value as f32;
    if f64::from(rounded) >= value {
        f64::from(f32::from_bits(rounded.to_bits().wrapping_add(1)))
    } else {
        f64::from(rounded)
    }
}

fn layer_expected(row: &LayerSample, name: &str, count: usize) -> Result<Vec<bf16>> {
    let values = row
        .boundaries
        .get(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        values.len() == count && values.iter().all(|v| v.is_finite()),
        "invalid {name} shape/values"
    );
    let result: Vec<_> = values.iter().map(|&v| bf16::from_f32(v)).collect();
    ensure!(
        result.iter().zip(values).all(|(a, b)| a.to_f32() == *b),
        "{name} is not BF16"
    );
    Ok(result)
}

fn layer_ring(
    engine: &mut Engine,
    fixture: &LayerSamples,
    position: usize,
    planted: bool,
) -> Result<()> {
    let s = &engine.device.stream;
    let g = MixerGeometry::new(&engine.model_spec)?;
    ensure!(
        fixture.window_codes.len() > position && fixture.window_scales.len() > position,
        "reference window rows missing"
    );
    let mut codes = vec![0u8; g.window * g.head_dim];
    let mut scales = vec![0u8; g.window * (g.head_dim / 32)];
    for p in position.saturating_sub(g.window)..position {
        ensure!(
            fixture.window_codes[p].len() == g.head_dim
                && fixture.window_scales[p].len() == g.head_dim / 32,
            "window row extent"
        );
        let slot = p % g.window;
        codes[slot * g.head_dim..(slot + 1) * g.head_dim].copy_from_slice(&fixture.window_codes[p]);
        scales[slot * g.head_dim / 32..(slot + 1) * g.head_dim / 32]
            .copy_from_slice(&fixture.window_scales[p]);
    }
    if planted {
        ensure!(position > 0, "wrong-slot control needs history");
        let slot = (position - 1) % g.window;
        codes[slot * g.head_dim..(slot + 1) * g.head_dim].fill(0x7e);
        scales[slot * g.head_dim / 32..(slot + 1) * g.head_dim / 32].fill(0x89);
    }
    let ring = engine.state.latent_ring_mut(fixture.layer)?;
    s.memcpy_htod(&codes, &mut ring.codes)?;
    s.memcpy_htod(&scales, &mut ring.scales)?;
    ensure!(
        s.clone_dtoh(&ring.codes)? == codes && s.clone_dtoh(&ring.scales)? == scales,
        "latent-ring operand isolation failed at layer {} position {position}",
        fixture.layer
    );
    if fixture.compress_ratio != 0 {
        layer_published_state(engine, fixture, position)?;
    }
    Ok(())
}

fn layer_published_state(
    engine: &mut Engine,
    fixture: &LayerSamples,
    position: usize,
) -> Result<()> {
    let s = &engine.device.stream;
    let state = engine
        .state
        .compressed
        .as_mut()
        .context("DSA state absent")?;
    let owners = state.owners[fixture.layer].context("DSA owners absent")?;
    let generation = s.clone_dtoh(&state.generation)?[0];
    let count = (position + 1) / owners.ratio;
    let kv = state
        .kv
        .iter_mut()
        .find(|v| v.owner == owners.kv)
        .context("DSA KV owner absent")?;
    let codes = fixture
        .compressed_codes
        .as_ref()
        .context("original compressed codes absent")?;
    let scales = fixture
        .compressed_scales
        .as_ref()
        .context("original compressed scales absent")?;
    let codes: Vec<_> = codes[..count].iter().flatten().copied().collect();
    let scales: Vec<_> = scales[..count].iter().flatten().copied().collect();
    if count != 0 {
        s.memcpy_htod(&codes, &mut kv.codes.slice_mut(..codes.len()))?;
        s.memcpy_htod(&scales, &mut kv.scales.slice_mut(..scales.len()))?;
        ensure!(
            s.clone_dtoh(&kv.codes.slice(..codes.len()))? == codes
                && s.clone_dtoh(&kv.scales.slice(..scales.len()))? == scales,
            "compressed codec operand isolation failed"
        );
    }
    let kv_ticket = [
        owners.kv as u32,
        generation,
        position as u32 + 1,
        count as u32,
    ];
    s.memcpy_htod(&[count as u32], &mut kv.count)?;
    s.memcpy_htod(&[position as u32 + 1], &mut kv.cursor)?;
    s.memcpy_htod(&kv_ticket, &mut kv.ticket)?;
    let index = state
        .index
        .iter_mut()
        .find(|v| v.owner == owners.index)
        .context("DSA index owner absent")?;
    let ids = &fixture
        .compressed_ids
        .as_ref()
        .context("recorded selections absent")?[position];
    let mut selected = ids
        .iter()
        .copied()
        .filter(|&v| v >= 0)
        .map(|v| v - 129)
        .collect::<Vec<_>>();
    ensure!(
        selected.len() <= 512 && selected.iter().all(|&v| v >= 0 && (v as usize) < count),
        "recorded selection outside committed rows"
    );
    selected.sort_unstable();
    ensure!(
        selected.windows(2).all(|v| v[0] < v[1]),
        "duplicate recorded selection"
    );
    selected.resize(512, -1);
    let index_ticket = [
        owners.index as u32,
        owners.kv as u32,
        generation,
        position as u32,
        position as u32 + 1,
    ];
    s.memcpy_htod(&selected, &mut index.positions.slice_mut(..512))?;
    s.memcpy_htod(&index_ticket, &mut index.ticket)?;
    ensure!(
        s.clone_dtoh(&index.positions.slice(..512))? == selected
            && s.clone_dtoh(&index.ticket)? == index_ticket
            && s.clone_dtoh(&kv.ticket)? == kv_ticket
            && s.clone_dtoh(&kv.count)? == [count as u32],
        "DSA publication operand isolation failed"
    );
    println!(
        "LAYER_DSA_ISOLATION layer={} position={position} kv_owner={} index_owner={} committed={count} native_codec_bytes={} selection_rows=1 input_bits=0",
        fixture.layer,
        owners.kv,
        owners.index,
        codes.len() + scales.len()
    );
    Ok(())
}

fn layer_hc_inputs(engine: &mut Engine, residual: &[bf16], pre: &[f32], ffn: bool) -> Result<()> {
    let s = &engine.device.stream;
    let hc = engine.hc.as_mut().context("mHC runtime missing")?;
    ensure!(
        residual.len() == 20480 && pre.len() == 4,
        "mHC operand geometry"
    );
    s.memcpy_htod(residual, &mut hc.stream.slice_mut(..20480))?;
    let carry = if ffn {
        hc.attn_pre.as_mut()
    } else {
        hc.carry.as_mut()
    }
    .context("mHC carry missing")?;
    s.memcpy_htod(pre, &mut carry.slice_mut(..4))?;
    ensure!(
        s.clone_dtoh(&hc.stream.slice(..20480))? == *residual
            && s.clone_dtoh(&carry.slice(..4))? == *pre,
        "mHC operand isolation failed"
    );
    Ok(())
}

fn layer_post_inputs(engine: &mut Engine, row: &LayerSample, ffn: bool) -> Result<()> {
    let name = if ffn { "ffn" } else { "attn" };
    let residual = if ffn {
        layer_expected(row, "expand_attn", 20480)?
    } else {
        layer_bf(&row.input)
    };
    let output = layer_expected(row, name, 5120)?;
    let post = row
        .boundaries
        .get(&format!("{name}_post"))
        .context("recorded post missing")?;
    let comb = row
        .boundaries
        .get(&format!("{name}_comb"))
        .context("recorded comb missing")?;
    ensure!(post.len() == 4 && comb.len() == 16, "recorded mix geometry");
    let s = &engine.device.stream;
    let hc = engine.hc.as_mut().context("mHC runtime missing")?;
    s.memcpy_htod(&residual, &mut hc.stream.slice_mut(..20480))?;
    s.memcpy_htod(post, &mut hc.mix_post.slice_mut(..4))?;
    s.memcpy_htod(comb, &mut hc.mix_comb.slice_mut(..16))?;
    s.memcpy_htod(&output, &mut engine.work.out.slice_mut(..5120))?;
    ensure!(
        s.clone_dtoh(&hc.stream.slice(..20480))? == residual
            && s.clone_dtoh(&hc.mix_post.slice(..4))? == *post
            && s.clone_dtoh(&hc.mix_comb.slice(..16))? == *comb
            && s.clone_dtoh(&engine.work.out.slice(..5120))? == output,
        "full-operand isolation failed"
    );
    Ok(())
}

fn layer_store_proof(
    engine: &Engine,
    row: &LayerSample,
    position: usize,
    layer: usize,
    element: usize,
    values: [f32; 2],
) -> Result<bool> {
    // Rule B uses the FP32 reduction-order interval (4d 2026-10-29T00:15:24Z).
    let [got, want] = values;
    let mixer = engine.deepseek_mixer.as_ref().context("mixer missing")?;
    let dot = mixer.wo_b_row_host(&engine.device.stream, layer, element)?;
    if dot.act_codes != row.wo_b_codes || dot.act_scales != row.wo_b_scales {
        let code = dot
            .act_codes
            .iter()
            .zip(&row.wo_b_codes)
            .position(|(got, want)| got != want);
        let scale = dot
            .act_scales
            .iter()
            .zip(&row.wo_b_scales)
            .position(|(got, want)| got != want);
        println!(
            "LAYER_RULE_B_OPERANDS layer={layer} position={position} element={element} code_mismatch={code:?} scale_mismatch={scale:?}"
        );
        return Ok(false);
    }
    let (mut exact, mut sum_abs) = (0.0f64, 0.0f64);
    for (i, (&w, &x)) in dot.w_codes.iter().zip(&dot.act_codes).enumerate() {
        let scale = mix_e8m0(dot.w_scales[i / 32]) * mix_e8m0(dot.act_scales[i / 32]);
        let product =
            f64::from(crate::fp8::decode_e4m3(w)) * f64::from(crate::fp8::decode_e4m3(x)) * scale;
        exact += product;
        sum_abs += product.abs();
    }
    let n = (dot.act_codes.len() / 16) as f64;
    let gamma = n * f64::exp2(-24.0) / (1.0 - n * f64::exp2(-24.0));
    let bound = gamma * sum_abs;
    let (low, high) = (exact - bound, exact + bound);
    let rounding_radius = |value: f64| -> f64 {
        if value == 0.0 {
            return 0.5 * f64::from(bf16::from_bits(1).to_f32());
        }
        let slot = bf16::from_f32(value as f32);
        let center = f64::from(slot.to_f32());
        let below = f64::from(bf16::from_bits(slot.to_bits().wrapping_sub(1)).to_f32());
        let above = f64::from(bf16::from_bits(slot.to_bits().wrapping_add(1)).to_f32());
        ((value - 0.5 * (below + center)).abs()).min((0.5 * (center + above) - value).abs())
    };
    let (got_value, want_value) = (f64::from(got), f64::from(want));
    let (got_radius, want_radius) = (rounding_radius(got_value), rounding_radius(want_value));
    let proven = got_value + got_radius >= low
        && got_value - got_radius <= high
        && want_value + want_radius >= low
        && want_value - want_radius <= high;
    println!(
        "LAYER_RULE_B layer={layer} position={position} element={element} exact={exact:e} interval=[{low:e},{high:e}] candidate={got_value:e} publisher={want_value:e} gamma={gamma:e} sum_abs={sum_abs:e} exempt={proven}"
    );
    Ok(proven)
}

fn layer_collapse_proof(
    engine: &Engine,
    frozen: &LayerBands,
    row: &LayerSample,
    name: &str,
    element: usize,
    values: [f32; 2],
) -> Result<bool> {
    let s = &engine.device.stream;
    let hc = engine.hc.as_ref().context("mHC missing")?;
    let (pre, expected_pre, expected_stream) = if name == "collapse_attn" {
        (
            hc.carry.as_ref().context("mHC carry missing")?,
            &row.carried_pre,
            layer_bf(&row.input),
        )
    } else {
        (
            hc.attn_pre.as_ref().context("mHC attention pre missing")?,
            row.boundaries.get("attn_pre").context("attn pre missing")?,
            layer_expected(row, "expand_attn", 20480)?,
        )
    };
    let pre = s.clone_dtoh(&pre.slice(..4))?;
    let stream = s.clone_dtoh(&hc.stream.slice(..20480))?;
    ensure!(
        pre.iter()
            .map(|v| v.to_bits())
            .eq(expected_pre.iter().map(|v| v.to_bits()))
            && stream == expected_stream,
        "collapse certificate operands differ from recorded upstream"
    );
    let operands: Vec<f64> = (0..4)
        .map(|j| f64::from(stream[j * 5120 + element].to_f32()))
        .collect();
    let products: Vec<f64> = pre
        .iter()
        .zip(&operands)
        .map(|(&a, &b)| f64::from(a) * b)
        .collect();
    let exact: f64 = products.iter().sum();
    let sum_abs: f64 = products.iter().map(|v| v.abs()).sum();
    let gamma = 3.0 * f64::exp2(-24.0) / (1.0 - 3.0 * f64::exp2(-24.0));
    let lower = bf16::from_f32((exact - gamma * sum_abs) as f32).to_f32();
    let upper = bf16::from_f32((exact + gamma * sum_abs) as f32).to_f32();
    let exempt = values
        .iter()
        .all(|v| v.is_finite() && *v >= lower && *v <= upper);
    println!(
        "LAYER_COLLAPSE_CERTIFICATE {}",
        serde_json::json!({"layer": frozen.layer, "position": row.position, "op": name,
            "element": element, "pre": pre, "stream": operands, "products": products,
            "exact": exact, "sum_abs": sum_abs, "gamma": gamma, "n": 3,
            "lower": lower, "upper": upper, "candidate": values[0],
            "publisher": values[1], "exempt": exempt})
    );
    Ok(exempt)
}

fn layer_score(
    engine: &Engine,
    frozen: &LayerBands,
    row: &LayerSample,
    name: &str,
    got: &[f32],
    chain: Option<&layer_certificate::Certificate>,
) -> Result<usize> {
    let index = frozen
        .positions
        .iter()
        .position(|&p| p == row.position)
        .context("unfrozen position")?;
    let entry = frozen
        .bands
        .get(name)
        .and_then(|bands| bands.get(index))
        .context("unfrozen boundary")?;
    ensure!(
        entry.spread.is_finite()
            && entry.analytic.is_finite()
            && entry.spread >= 0.0
            && entry.analytic >= 0.0
            && entry.bound >= (3.0 * entry.spread).max(entry.analytic)
            && entry.bound <= (3.0 * entry.spread).max(entry.analytic) * (1.0 + 4.0 * f64::EPSILON),
        "invalid frozen bound"
    );
    let want = row
        .boundaries
        .get(name)
        .context("reference boundary missing")?;
    let (max_abs, _) = crate::verify::max_abs_rmse(
        &format!(
            "deepseek.boundary.{name}.l{}.p{}",
            frozen.layer, row.position
        ),
        got,
        want,
    )?;
    let (mut beyond, mut exempt) = (0usize, 0usize);
    let common_projection_operands = if name == "attn"
        && got
            .iter()
            .zip(want)
            .any(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() > entry.bound)
    {
        let mixer = engine.deepseek_mixer.as_ref().context("mixer absent")?;
        let s = &engine.device.stream;
        let codes = s.clone_dtoh(&mixer.act_o_codes.slice(..8192))?;
        let scales = s.clone_dtoh(&mixer.act_o_scales.slice(..256))?;
        let equal = codes == row.wo_b_codes && scales == row.wo_b_scales;
        if !equal {
            println!(
                "LAYER_RULE_B_CHAIN_REQUIRED layer={} position={} code_mismatches={} scale_mismatches={}",
                frozen.layer,
                row.position,
                codes
                    .iter()
                    .zip(&row.wo_b_codes)
                    .filter(|(a, b)| a != b)
                    .count(),
                scales
                    .iter()
                    .zip(&row.wo_b_scales)
                    .filter(|(a, b)| a != b)
                    .count()
            );
        }
        equal
    } else {
        false
    };
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let error = (f64::from(a) - f64::from(b)).abs();
        if error > entry.bound {
            beyond += 1;
            let proven = if let Some(chain) = chain.filter(|_| name == "attn") {
                chain.covers(i, [a, b])
            } else if common_projection_operands {
                layer_store_proof(engine, row, row.position, frozen.layer, i, [a, b])?
            } else if matches!(name, "collapse_attn" | "collapse_ffn") {
                layer_collapse_proof(engine, frozen, row, name, i, [a, b])?
            } else {
                false
            };
            if proven {
                exempt += 1;
            }
        }
    }
    let defects = beyond - exempt;
    println!(
        "LAYER_BOUNDARY layer={} position={} op={name} compared={} beyond={beyond} exempt={exempt} defects={defects} max_abs={max_abs:e} bound={:e} isolation=recorded_upstream",
        frozen.layer,
        row.position,
        got.len(),
        entry.bound
    );
    Ok(defects)
}

fn layer_attention_record(engine: &Engine, layer: usize, position: usize) -> Result<()> {
    let s = &engine.device.stream;
    let mixer = engine.deepseek_mixer.as_ref().context("mixer absent")?;
    let ring = engine.state.latent_ring(layer)?;
    let bits = |values: Vec<bf16>| values.into_iter().map(bf16::to_bits).collect::<Vec<_>>();
    let (attention, groups) = mixer.attn_output_host(s, 1)?;
    let record = serde_json::json!({
        "layer": layer, "position": position,
        "query": bits(s.clone_dtoh(&engine.work.qkv.slice(..32768))?),
        "raw_codes": s.clone_dtoh(&ring.codes)?,
        "raw_scales": s.clone_dtoh(&ring.scales)?,
        "inverse_rotary": s.clone_dtoh(&mixer.rotary_inv.slice(..64))?,
        "forward_rotary": s.clone_dtoh(&mixer.rotary_fwd.slice(..64))?,
        "source_codes": s.clone_dtoh(&mixer.act_hidden_codes.slice(..5120))?,
        "source_scales": s.clone_dtoh(&mixer.act_hidden_scales.slice(..160))?,
        "query_codes": s.clone_dtoh(&mixer.act_lora_codes.slice(..mixer.geometry.q_lora))?,
        "query_scales": s.clone_dtoh(&mixer.act_lora_scales.slice(..mixer.geometry.q_lora / 32))?,
        "attention_post_rotary": bits(attention), "wo_b_input": bits(groups),
        "attention_codes": s.clone_dtoh(&mixer.o_codes.slice(..32768))?,
        "attention_scales": s.clone_dtoh(&mixer.o_scales.slice(..1024))?,
        "wo_b_codes": s.clone_dtoh(&mixer.act_o_codes.slice(..8192))?,
        "wo_b_scales": s.clone_dtoh(&mixer.act_o_scales.slice(..256))?,
        "output": bits(s.clone_dtoh(&engine.work.out.slice(..5120))?),
    });
    println!("LAYER_ATTENTION_RECORD {record}");
    Ok(())
}

fn layer_route_rule_b(
    engine: &Engine,
    layer: usize,
    row: &LayerSample,
    engine_logits: &[f32],
    engine_weights: &[f32],
) -> Result<usize> {
    const EXPERTS: usize = 384;
    const TOP_K: usize = 6;
    const HIDDEN: usize = 5120;
    let s = &engine.device.stream;
    let ffn = engine
        .deepseek_ffn
        .as_ref()
        .context("DeepSeek-V4.1 FFN runtime missing")?;
    let bound = ffn
        .layers
        .get(layer)
        .with_context(|| format!("DeepSeek-V4.1 FFN layer {layer} has no bound weights"))?
        .as_ref()
        .context("DeepSeek-V4.1 FFN layer has no bound weights")?;
    let bytes = s.clone_dtoh(&bound.weights.gate_weight)?;
    ensure!(
        bytes.len() == EXPERTS * HIDDEN * 2,
        "router weight extent {}",
        bytes.len()
    );
    let weights: Vec<_> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|value| bf16::from_bits(u16::from_le_bytes([value[0], value[1]])))
        .collect();
    let input = layer_bf(&row.ffn_norm);
    let gamma = crate::backend::cuda::gamma(HIDDEN, f64::exp2(-24.0));
    let sqrt_softplus =
        |logit: f64| -> f64 { (logit.max(0.0) + (-logit.abs()).exp().ln_1p()).sqrt() };
    let mut invalid = 0usize;
    let mut score_intervals = Vec::with_capacity(TOP_K);
    for &id in &row.router_ids {
        let id = usize::try_from(id).context("router expert id overflow")?;
        let (mut exact, mut sum_abs) = (0.0f64, 0.0f64);
        for (weight, value) in weights[id * HIDDEN..(id + 1) * HIDDEN].iter().zip(&input) {
            let product = f64::from(weight.to_f32()) * f64::from(value.to_f32());
            exact += product;
            sum_abs += product.abs();
        }
        let radius = gamma * sum_abs;
        let logit_interval = (exact - radius, exact + radius);
        let logit_valid = f64::from(engine_logits[id]) >= logit_interval.0
            && f64::from(engine_logits[id]) <= logit_interval.1;
        let score = sqrt_softplus(logit_interval.0).max(0.0);
        let score_high = sqrt_softplus(logit_interval.1).max(0.0);
        let score_interval = (
            f32_below(score.min(score_high)),
            f32_above(score.max(score_high)),
        );
        score_intervals.push((
            id,
            exact,
            sum_abs,
            logit_interval,
            logit_valid,
            score_interval,
        ));
    }
    let sum_gamma = crate::backend::cuda::gamma(TOP_K, f64::exp2(-24.0));
    let op_gamma = 2.0 * crate::backend::cuda::gamma(1, f64::exp2(-24.0));
    let control_id = usize::try_from(row.router_ids[0]).context("router expert id overflow")?;
    let control_logit = engine_logits[control_id] + 1.0;
    let control_interval = score_intervals
        .iter()
        .find(|&&(id, ..)| id == control_id)
        .map(|&(_, _, _, interval, _, _)| interval)
        .context("router control expert absent")?;
    let control_detected = !(f64::from(control_logit) >= control_interval.0
        && f64::from(control_logit) <= control_interval.1);
    invalid += usize::from(!control_detected);
    println!(
        "LAYER_ROUTE_CONTROL layer={layer} position={} id={control_id} logit={:e} interval=[{:e},{:e}] detected={control_detected}",
        row.position,
        f64::from(control_logit),
        control_interval.0,
        control_interval.1
    );
    for (slot, &(id, exact, sum_abs, logit_interval, logit_valid, score_interval)) in
        score_intervals.iter().enumerate()
    {
        let mut low_den = 1e-20f64;
        let mut high_den = 1e-20f64;
        let mut max_den_abs = 1e-20f64;
        for &(_, _, _, _, _, other_score) in &score_intervals {
            high_den += other_score.1;
            low_den += other_score.0;
            max_den_abs += other_score.1;
        }
        let den_radius = sum_gamma * max_den_abs;
        high_den += den_radius;
        low_den = (low_den - den_radius).max(f64::from(f32::from_bits(1)));
        let normalize = |numerator: f64, denominator: f64| -> (f64, f64) {
            let value = f64::from(ffn.geometry.routed_scaling) * numerator / denominator;
            let radius = op_gamma * value.abs();
            (value - radius, value + radius)
        };
        let low_raw = normalize(score_interval.0, high_den).0;
        let high_raw = normalize(score_interval.1, low_den).1;
        let interval = (f32_below(low_raw), f32_above(high_raw));
        let got = f64::from(engine_weights[slot]);
        let want = f64::from(row.route_weights[slot]);
        let valid = logit_valid
            && interval.0 <= got
            && got <= interval.1
            && interval.0 <= want
            && want <= interval.1;
        invalid += usize::from(!valid);
        println!(
            "LAYER_ROUTE_RULE_B layer={layer} position={} slot={slot} id={id} n={HIDDEN} gamma={gamma:e} logit_exact={exact:e} logit_interval=[{:e},{:e}] engine_logit={:e} sum_abs={sum_abs:e} score_interval=[{:e},{:e}] weight_interval=[{:e},{:e}] candidate={got:e} publisher={want:e} exempt={valid}",
            row.position,
            logit_interval.0,
            logit_interval.1,
            f64::from(engine_logits[id]),
            score_interval.0,
            score_interval.1,
            interval.0,
            interval.1
        );
    }
    Ok(invalid)
}

fn layer_routing_score(
    engine: &Engine,
    frozen: &LayerBands,
    row: &LayerSample,
    engine_logits: &[f32],
    engine_ids: &[i32],
    engine_weights: &[f32],
) -> Result<usize> {
    const EXPERTS: usize = 384;
    const TOP_K: usize = 6;
    let index = frozen
        .positions
        .iter()
        .position(|&p| p == row.position)
        .context("unfrozen routing position")?;
    let bound = frozen.bands["ffn"][index].bound;
    ensure!(
        engine_logits.len() == EXPERTS
            && engine_ids.len() == TOP_K
            && row.router_ids.len() == TOP_K
            && engine_weights.len() == TOP_K
            && row.route_weights.len() == TOP_K
            && row.router_cutoff >= 0.0
            && engine_logits.iter().all(|value| value.is_finite())
            && engine_weights
                .iter()
                .chain(&row.route_weights)
                .all(|value| value.is_finite()),
        "router decision shape or non-finite value"
    );
    let cutoff = |values: &[f32]| -> f32 {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        sorted[TOP_K - 1] - sorted[TOP_K]
    };
    let near_tie =
        f64::from(cutoff(engine_logits)) <= bound || f64::from(row.router_cutoff) <= bound;
    let id_mismatches = engine_ids
        .iter()
        .zip(&row.router_ids)
        .filter(|(got, want)| got != want)
        .count();
    let weight_mismatches = engine_weights
        .iter()
        .zip(&row.route_weights)
        .filter(|(got, want)| got.to_bits() != want.to_bits())
        .count();
    if weight_mismatches != 0 {
        let (index, got, want) = engine_weights
            .iter()
            .zip(&row.route_weights)
            .enumerate()
            .find_map(|(index, (got, want))| {
                (got.to_bits() != want.to_bits()).then_some((
                    index,
                    f64::from(*got),
                    f64::from(*want),
                ))
            })
            .unwrap_or((0, 0.0, 0.0));
        println!(
            "LAYER_ROUTING_FIRST layer={} position={} slot={index} engine={got:e} reference={want:e} delta={:e}",
            frozen.layer,
            row.position,
            (got - want).abs(),
        );
    }
    let rule_b_failures = if near_tie || id_mismatches != 0 {
        0
    } else {
        layer_route_rule_b(engine, frozen.layer, row, engine_logits, engine_weights)?
    };
    let defects = if near_tie {
        0
    } else {
        usize::from(id_mismatches != 0) + rule_b_failures
    };
    println!(
        "LAYER_ROUTING layer={} position={} compared={} id_mismatches={} weight_mismatches={} rule_b_failures={rule_b_failures} engine_cutoff={} reference_cutoff={} bound={bound:e} near_tie={near_tie} defects={defects}",
        frozen.layer,
        row.position,
        TOP_K,
        id_mismatches,
        weight_mismatches,
        cutoff(engine_logits),
        row.router_cutoff,
    );
    Ok(defects)
}

fn validate_layer_fixture(layer: usize, fixture: &LayerSamples, bands: &LayerBands) -> Result<()> {
    const POSITIONS: [usize; 8] = [0, 1, 2, 63, 64, 126, 127, 128];
    const NAMES: [&str; 13] = [
        "attn_pre",
        "attn_post",
        "attn_comb",
        "ffn_pre",
        "ffn_post",
        "ffn_comb",
        "collapse_attn",
        "collapse_ffn",
        "attn",
        "ffn",
        "expand_attn",
        "expand_ffn",
        "carried_pre",
    ];
    let boundary_len = |name: &str| -> usize {
        match name {
            "attn_comb" | "ffn_comb" => 16,
            "collapse_attn" | "collapse_ffn" | "attn" | "ffn" => 5120,
            "expand_attn" | "expand_ffn" => 20480,
            _ => 4,
        }
    };
    ensure!(
        bands.layer == layer
            && fixture.layer == layer
            && fixture.revision == "DeepSeek-V4.1-Flash-1017"
            && bands.positions == POSITIONS
            && fixture
                .samples
                .iter()
                .map(|row| row.position)
                .collect::<Vec<_>>()
                == POSITIONS
            && bands.bands.len() == NAMES.len(),
        "layer {layer} fixture/threshold identity or position mismatch"
    );
    for name in NAMES {
        let values = bands
            .bands
            .get(name)
            .with_context(|| format!("layer {layer} missing band {name}"))?;
        ensure!(
            values.len() == POSITIONS.len(),
            "layer {layer} band {name} extent"
        );
        for value in values {
            let derived = (3.0 * value.spread).max(value.analytic);
            ensure!(
                value.spread.is_finite()
                    && value.analytic.is_finite()
                    && value.bound.is_finite()
                    && value.spread >= 0.0
                    && value.analytic >= 0.0
                    && value.bound >= derived
                    && value.bound <= derived * (1.0 + 4.0 * f64::EPSILON),
                "layer {layer} invalid band {name}: spread={} analytic={} bound={}",
                value.spread,
                value.analytic,
                value.bound
            );
        }
    }
    ensure!(
        fixture.window_codes.len() == 129
            && fixture.window_codes.iter().all(|row| row.len() == 512)
            && fixture.window_scales.len() == 129
            && fixture.window_scales.iter().all(|row| row.len() == 16),
        "layer {layer} latent window layout mismatch"
    );
    if let Some(ids) = fixture.window_ids.as_ref() {
        ensure!(
            ids.len() == 129 && ids.iter().all(|row| row.len() == 128),
            "layer {layer} latent window id layout mismatch"
        );
    }
    if fixture.compress_ratio == 0 {
        ensure!(
            fixture.shared_compress_kv.is_none()
                && fixture.shared_index_k.is_none()
                && fixture.shared_topk_idxs.is_none()
                && fixture.compressed_kv.is_none()
                && fixture.compressed_ids.is_none(),
            "layer {layer} ratio-0 fixture carries compressed state"
        );
    } else {
        let compressed = fixture
            .compressed_kv
            .as_ref()
            .context("compressed KV missing")?;
        let ids = fixture
            .compressed_ids
            .as_ref()
            .context("compressed indices missing")?;
        ensure!(
            !compressed.is_empty() && compressed.iter().all(|row| row.len() == 512),
            "layer {layer} compressed KV layout mismatch"
        );
        let codes = fixture
            .compressed_codes
            .as_ref()
            .context("original compressed codes missing")?;
        let scales = fixture
            .compressed_scales
            .as_ref()
            .context("original compressed scales missing")?;
        ensure!(
            codes.len() == compressed.len()
                && codes.iter().all(|row| row.len() == 256)
                && scales.len() == compressed.len()
                && scales.iter().all(|row| row.len() == 32),
            "layer {layer} native compressed codec layout mismatch"
        );
        ensure!(
            ids.len() == 129 && ids.iter().all(|row| row.len() == compressed.len()),
            "layer {layer} compressed index layout mismatch"
        );
        if layer == 2 {
            ensure!(
                fixture.shared_compress_kv.is_none()
                    && fixture.shared_index_k.is_none()
                    && fixture.shared_topk_idxs.is_none(),
                "layer 2 carries pre-existing shared compressed state"
            );
        } else {
            let compress = fixture
                .shared_compress_kv
                .as_ref()
                .context("shared compressed KV missing")?;
            let index = fixture
                .shared_index_k
                .as_ref()
                .context("shared index K missing")?;
            let topk = fixture
                .shared_topk_idxs
                .as_ref()
                .context("shared top-k indices missing")?;
            ensure!(
                !compress.is_empty()
                    && compress.iter().all(|row| row.len() == 512)
                    && index.len() == compress.len()
                    && index.iter().all(|row| row.len() == 128)
                    && topk.len() == 129
                    && !topk[0].is_empty()
                    && topk.iter().all(|row| row.len() == topk[0].len()),
                "layer {layer} shared compressed/index layout mismatch"
            );
        }
    }
    for row in &fixture.samples {
        ensure!(
            row.input.len() == 20480
                && row.carried_pre.len() == 4
                && row.attn_norm.len() == 5120
                && row.ffn_norm.len() == 5120
                && row.router_cutoff.is_finite()
                && row.router_cutoff >= 0.0
                && row.router_ids.len() == 6
                && row.route_weights.len() == 6
                && row.wo_b_codes.len() == 8192
                && row.wo_b_scales.len() == 256
                && row
                    .carried_pre
                    .iter()
                    .chain(&row.route_weights)
                    .all(|v| { v.is_finite() }),
            "layer {layer} sample {} operand layout mismatch",
            row.position
        );
        ensure!(
            row.boundaries.len() == NAMES.len(),
            "layer {layer} sample {} boundary count",
            row.position
        );
        for name in NAMES {
            let count = boundary_len(name);
            let values = row
                .boundaries
                .get(name)
                .with_context(|| format!("layer {layer} missing boundary {name}"))?;
            ensure!(
                values.len() == count && values.iter().all(|value| value.is_finite()),
                "layer {layer} boundary {name} layout/nonfinite value"
            );
            if matches!(
                name,
                "collapse_attn" | "collapse_ffn" | "attn" | "ffn" | "expand_attn" | "expand_ffn"
            ) {
                layer_expected(row, name, count)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "CPU-only fixture reader; requires FF_DS41_LAYERS_FIXTURE and FF_DEEPSEEK_LAYERS_THRESHOLDS"]
fn d1_layers_fixture_contract() -> Result<()> {
    let root = env_path("FF_DS41_LAYERS_FIXTURE")?;
    let frozen: std::collections::BTreeMap<String, LayerBands> =
        serde_json::from_slice(&std::fs::read(env_path("FF_DEEPSEEK_LAYERS_THRESHOLDS")?)?)?;
    for layer in 1..40 {
        let fixture: LayerSamples =
            serde_json::from_slice(&std::fs::read(root.join(format!("layer-{layer:02}.json")))?)?;
        let bands = frozen
            .get(&layer.to_string())
            .with_context(|| format!("layer {layer} has no frozen bands"))?;
        validate_layer_fixture(layer, &fixture, bands)?;
    }
    println!("PASS d1_layers_fixture_contract layers=39 samples=312 boundaries=4056");
    Ok(())
}

// 2026-10-28: every judged boundary consumes all recorded upstream operands.
#[test]
#[ignore = "GPU lease, FF_DS41_MODEL, FF_DS41_LAYERS_LAYER and FF_DS41_LAYERS_FIXTURE and FF_DEEPSEEK_LAYERS_THRESHOLDS"]
fn d1_layers_match_model_definition() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let root = env_path("FF_DS41_LAYERS_FIXTURE")?;
    let layer = std::env::var("FF_DS41_LAYERS_LAYER")?
        .parse::<usize>()
        .context("FF_DS41_LAYERS_LAYER must be a layer index")?;
    ensure!(
        (1..40).contains(&layer),
        "FF_DS41_LAYERS_LAYER {layer} is outside layers 1..39"
    );
    let frozen: std::collections::BTreeMap<String, LayerBands> =
        serde_json::from_slice(&std::fs::read(env_path("FF_DEEPSEEK_LAYERS_THRESHOLDS")?)?)?;
    let bands = frozen
        .get(&layer.to_string())
        .with_context(|| format!("layer {layer} has no frozen bands"))?;
    let fixture: LayerSamples =
        serde_json::from_slice(&std::fs::read(root.join(format!("layer-{layer:02}.json")))?)?;
    validate_layer_fixture(layer, &fixture, bands)?;
    let runtime_dir =
        std::env::temp_dir().join(format!("flyingfish-deepseek-layers-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(runtime_dir.clone()),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut engine = Engine::load(
        &PathBuf::from(std::env::var("FF_DS41_MODEL")?),
        0,
        130,
        None,
        settings,
    )?;
    let device = engine.device.clone();
    let s = &device.stream;
    let step = Step {
        rows: 1,
        input: Input::Ids,
        head: Head::None,
        mask: Mask::Causal,
    };
    let geometry = MixerGeometry::new(&engine.model_spec)?;
    let mut all_defects = 0usize;
    for layer in [layer] {
        let ds = engine
            .model_spec
            .deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?;
        let ratio = ds.compress_ratios[layer];
        ensure!(
            fixture.compress_ratio == ratio,
            "layer {layer} reference compress ratio {} is not {ratio}",
            fixture.compress_ratio
        );
        if ratio != 0 {
            engine
                .deepseek_mixer
                .as_mut()
                .context("mixer absent")?
                .dsa
                .as_mut()
                .context("DSA runtime absent")?
                .isolate_published_attention(layer)?;
        }
        let mut layer_defects = 0usize;
        for row in &fixture.samples {
            let mut linked_chain = None;
            let computed_chain;
            engine.prepare_step(step)?;
            engine.position = row.position;
            engine
                .state
                .set_sequence(s, row.position as u32, 1, engine.workspace_rows as u32)?;
            layer_ring(&mut engine, &fixture, row.position, false)?;
            layer_hc_inputs(&mut engine, &layer_bf(&row.input), &row.carried_pre, false)?;
            engine.run_hc_stage(0, HcStage::Pre, layer, step)?;
            for (name, got) in layer_mix_rows(&engine, "attn")? {
                layer_defects += layer_score(&engine, bands, row, &name, &got, linked_chain)?;
            }
            layer_defects += layer_score(
                &engine,
                bands,
                row,
                "collapse_attn",
                &s.clone_dtoh(&engine.work.x.slice(..5120))?
                    .iter()
                    .map(|v| v.to_f32())
                    .collect::<Vec<_>>(),
                linked_chain,
            )?;
            s.memcpy_htod(
                &layer_expected(row, "collapse_attn", 5120)?,
                &mut engine.work.x.slice_mut(..5120),
            )?;
            engine.run_operator(Operator::Norm, layer, step, &mut None)?;
            let attn_norm = layer_bf(&row.attn_norm);
            s.memcpy_htod(&attn_norm, &mut engine.work.n.slice_mut(..5120))?;
            ensure!(
                s.clone_dtoh(&engine.work.n.slice(..5120))? == attn_norm,
                "attention norm operand isolation failed"
            );
            engine.run_mixer(
                engine.model_spec.layers[layer].mixer,
                layer,
                step,
                &mut None,
            )?;
            let visible = (row.position + 1).min(128);
            let got_ids = if ratio == 0 {
                engine
                    .deepseek_mixer
                    .as_ref()
                    .context("DeepSeek-V4.1 mixer runtime is not bound")?
                    .visible_slots_host(s, visible)?
            } else {
                (row.position + 1 - visible..=row.position)
                    .map(|p| (p % geometry.window) as i32)
                    .collect()
            };
            if let Some(rows) = fixture.window_ids.as_ref() {
                let want_ids = &rows[row.position][..visible];
                let ring = engine.state.latent_ring(layer)?;
                let ring_codes = s.clone_dtoh(&ring.codes)?;
                let ring_scales = s.clone_dtoh(&ring.scales)?;
                let nblocks = geometry.head_dim / 32;
                let mut injected_mismatches = 0usize;
                let mut current_mismatches = 0usize;
                for (slot, token) in got_ids.iter().zip(want_ids) {
                    let slot = usize::try_from(*slot).context("latent ring slot index overflow")?;
                    let code_start = slot * geometry.head_dim;
                    let code_end = code_start + geometry.head_dim;
                    let scale_start = slot * nblocks;
                    let scale_end = scale_start + nblocks;
                    let token =
                        usize::try_from(*token).context("latent window token index overflow")?;
                    let matches = ring_codes[code_start..code_end] == fixture.window_codes[token]
                        && ring_scales[scale_start..scale_end] == fixture.window_scales[token];
                    if !matches {
                        if token == row.position {
                            current_mismatches += 1;
                        } else {
                            injected_mismatches += 1;
                        }
                    }
                }
                ensure!(
                    injected_mismatches == 0,
                    "layer {layer} position {} injected window operand mismatches={injected_mismatches}",
                    row.position,
                );
                println!(
                    "LAYER_WINDOW_OPERANDS layer={layer} position={} visible={visible} injected_mismatches={injected_mismatches} current_mismatches={current_mismatches}",
                    row.position,
                );
            }
            println!(
                "LAYER_WINDOW layer={layer} position={} visible={visible} first={:?} last={:?}",
                row.position,
                &got_ids[..visible.min(4)],
                &got_ids[visible.saturating_sub(4)..],
            );
            let chain_root = root
                .join("attention-stores")
                .join(format!("layer{layer}-pos{}", row.position));
            if chain_root.is_dir() {
                computed_chain = layer_certificate::prove(
                    &engine,
                    layer,
                    row.position,
                    &row.attn_norm,
                    &chain_root,
                )?;
                linked_chain = Some(&computed_chain);
            }
            let attention_defects = layer_score(
                &engine,
                bands,
                row,
                "attn",
                &s.clone_dtoh(&engine.work.out.slice(..5120))?
                    .iter()
                    .map(|v| v.to_f32())
                    .collect::<Vec<_>>(),
                linked_chain,
            )?;
            layer_defects += attention_defects;
            if attention_defects != 0 {
                layer_attention_record(&engine, layer, row.position)?;
            }
            if ratio == 0 && row.position == 127 && fixture.window_ids.is_some() {
                let nblocks = geometry.head_dim / 32;
                let mut replay_codes = vec![0u8; geometry.window * geometry.head_dim];
                let mut replay_scales = vec![0u8; geometry.window * nblocks];
                for token in
                    &fixture.window_ids.as_ref().context("window ids missing")?[row.position]
                {
                    let token =
                        usize::try_from(*token).context("latent window token index overflow")?;
                    let slot = token % geometry.window;
                    replay_codes[slot * geometry.head_dim..(slot + 1) * geometry.head_dim]
                        .copy_from_slice(&fixture.window_codes[token]);
                    replay_scales[slot * nblocks..(slot + 1) * nblocks]
                        .copy_from_slice(&fixture.window_scales[token]);
                }
                {
                    let mixer = engine
                        .deepseek_mixer
                        .as_ref()
                        .context("DeepSeek-V4.1 mixer runtime is not bound")?;
                    let ring = engine.state.latent_ring_mut(layer)?;
                    println!(
                        "LAYER_WINDOW_REPLAY_INPUTS layer={layer} position={} q_len={} out_len={} ring_codes={} ring_scales={} replay_codes={} replay_scales={}",
                        row.position,
                        engine.work.qkv.len(),
                        engine.work.out.len(),
                        ring.codes.len(),
                        ring.scales.len(),
                        replay_codes.len(),
                        replay_scales.len(),
                    );
                    mixer.replay_recorded_window(RecordedWindowReplay {
                        s,
                        blas: &engine.blas,
                        ring,
                        layer,
                        position: row.position,
                        q: &engine.work.qkv,
                        codes: &replay_codes,
                        scales: &replay_scales,
                        out: &mut engine.work.out,
                    })?;
                }
                let replay: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..5120))?;
                let want = layer_expected(row, "attn", 5120)?;
                let (max_abs, _) = crate::verify::max_abs_rmse(
                    &format!("deepseek.replay.attn.p{}", row.position),
                    &replay,
                    &want,
                )?;
                let bound = bands.bands["attn"][bands
                    .positions
                    .iter()
                    .position(|p| *p == row.position)
                    .context("unfrozen replay position")?]
                .bound;
                let beyond = replay
                    .iter()
                    .zip(&want)
                    .filter(|(got, want)| {
                        (f64::from(got.to_f32()) - f64::from(want.to_f32())).abs() > bound
                    })
                    .count();
                let mixer = engine
                    .deepseek_mixer
                    .as_ref()
                    .context("DeepSeek-V4.1 mixer runtime is not bound")?;
                let dot = mixer.wo_b_row_host(s, layer, 0)?;
                let code_mismatches = dot
                    .act_codes
                    .iter()
                    .zip(&row.wo_b_codes)
                    .filter(|(got, want)| got != want)
                    .count();
                let scale_mismatches = dot
                    .act_scales
                    .iter()
                    .zip(&row.wo_b_scales)
                    .filter(|(got, want)| got != want)
                    .count();
                println!(
                    "LAYER_WINDOW_REPLAY layer={layer} position={} compared=5120 beyond={beyond} max_abs={max_abs:e} bound={bound:e} wo_b_code_mismatches={code_mismatches} wo_b_scale_mismatches={scale_mismatches}",
                    row.position,
                );
                let mixer = engine
                    .deepseek_mixer
                    .as_ref()
                    .context("DeepSeek-V4.1 mixer runtime is not bound")?;
                let weights = mixer
                    .weights
                    .get(layer)
                    .context("DeepSeek-V4.1 mixer layer weights missing")?
                    .as_ref()
                    .context("DeepSeek-V4.1 mixer layer weights missing")?;
                let ring = engine.state.latent_ring(layer)?;
                let sink = weight_view::<f32, 1>(
                    &weights.attn_sink,
                    s,
                    [geometry.heads as u32],
                    "attn_sink",
                )?;
                let slots = s.alloc_zeros::<i32>(geometry.window)?;
                let packed = s.alloc_zeros::<u8>(128 * 256)?;
                let packed_scales = s.alloc_zeros::<u8>(128 * 32)?;
                let selected = s.clone_htod(&vec![-1i32; 512])?;
                let committed = s.clone_htod(&[row.position as u32 + 1])?;
                let sequence = s.clone_htod(&[
                    row.position as i32,
                    1,
                    row.position as i32 + 1,
                    row.position as i32 + 1,
                    1,
                    0,
                    0,
                    0,
                ])?;
                let indexed_out = s.clone_htod(&vec![
                    bf16::from_f32(127.);
                    geometry.heads * geometry.head_dim
                ])?;
                use crate::backend::cuda::latent_window_attention::{
                    IndexedAttentionPlan, IndexedInputs,
                };
                let plan = IndexedAttentionPlan::new(
                    &mixer.ops.indexed,
                    IndexedInputs {
                        window: LwaInputs {
                            q: view(
                                &engine.work.qkv,
                                s,
                                0,
                                [geometry.heads as u32, geometry.head_dim as u32],
                                [geometry.head_dim as u64, 1],
                            )?,
                            k_codes: view(
                                &ring.codes,
                                s,
                                0,
                                [geometry.window as u32, geometry.head_dim as u32],
                                [geometry.head_dim as u64, 1],
                            )?,
                            k_scales: view(
                                &ring.scales,
                                s,
                                0,
                                [geometry.window as u32, (geometry.head_dim / 32) as u32],
                                [(geometry.head_dim / 32) as u64, 1],
                            )?,
                            slot_ids: view(&slots, s, 0, [geometry.window as u32], [1])?,
                            sink,
                            inv_rotary: view(
                                &mixer.rotary_inv,
                                s,
                                0,
                                [geometry.rotary as u32],
                                [1],
                            )?,
                        },
                        packed: view(&packed, s, 0, [128, 256], [256, 1])?,
                        scales: view(&packed_scales, s, 0, [128, 32], [32, 1])?,
                        selected: view(&selected, s, 0, [1, 512], [512, 1])?,
                        committed: view(&committed, s, 0, [1], [1])?,
                        sequence: crate::backend::cuda::contracts::SeqRef {
                            ptr: sequence.device_ptr(s).0,
                        },
                        ratio: 1,
                    },
                    view(
                        &indexed_out,
                        s,
                        0,
                        [geometry.heads as u32, geometry.head_dim as u32],
                        [geometry.head_dim as u64, 1],
                    )?,
                    0,
                )?;
                plan.run(s)?;
                let indexed = s.clone_dtoh(&indexed_out)?;
                let window_raw = mixer.attn_output_host(s, 1)?.0;
                let bit_mismatches = crate::verify::bit_mismatches(
                    &format!("deepseek.indexed.p{}", row.position),
                    &indexed,
                    &window_raw,
                )?;
                let (max_abs, _) = crate::verify::max_abs_rmse(
                    &format!("deepseek.indexed.p{}", row.position),
                    &indexed,
                    &window_raw,
                )?;
                println!(
                    "LAYER_INDEXED_REPLAY layer={layer} position={} selected=0 compared={} bit_mismatches={bit_mismatches} max_abs={max_abs:e}",
                    row.position,
                    indexed.len(),
                );
            }
            layer_post_inputs(&mut engine, row, false)?;
            engine.run_hc_stage(3, HcStage::Post, layer, step)?;
            layer_defects += layer_score(
                &engine,
                bands,
                row,
                "expand_attn",
                &s.clone_dtoh(
                    &engine
                        .hc
                        .as_ref()
                        .context("mHC missing")?
                        .stream
                        .slice(..20480),
                )?
                .iter()
                .map(|v| v.to_f32())
                .collect::<Vec<_>>(),
                linked_chain,
            )?;
            layer_hc_inputs(
                &mut engine,
                &layer_expected(row, "expand_attn", 20480)?,
                row.boundaries.get("attn_pre").context("attn pre missing")?,
                true,
            )?;
            engine.run_hc_stage(4, HcStage::Pre, layer, step)?;
            for (name, got) in layer_mix_rows(&engine, "ffn")? {
                layer_defects += layer_score(&engine, bands, row, &name, &got, linked_chain)?;
            }
            layer_defects += layer_score(
                &engine,
                bands,
                row,
                "collapse_ffn",
                &s.clone_dtoh(&engine.work.x.slice(..5120))?
                    .iter()
                    .map(|v| v.to_f32())
                    .collect::<Vec<_>>(),
                linked_chain,
            )?;
            s.memcpy_htod(
                &layer_expected(row, "collapse_ffn", 5120)?,
                &mut engine.work.x.slice_mut(..5120),
            )?;
            engine.run_operator(Operator::PostNorm, layer, step, &mut None)?;
            let ffn_norm = layer_bf(&row.ffn_norm);
            s.memcpy_htod(&ffn_norm, &mut engine.work.n.slice_mut(..5120))?;
            ensure!(
                s.clone_dtoh(&engine.work.n.slice(..5120))? == ffn_norm,
                "FFN norm operand isolation failed"
            );
            engine.run_ffn(layer, step, &mut None)?;
            let stage = engine
                .deepseek_ffn
                .as_ref()
                .context("DeepSeek-V4.1 FFN runtime missing")?
                .stage_buffers();
            layer_defects += layer_routing_score(
                &engine,
                bands,
                row,
                &s.clone_dtoh(&stage.logits.slice(..384))?,
                &s.clone_dtoh(&stage.ids.slice(..6))?,
                &s.clone_dtoh(&stage.route_weights.slice(..6))?,
            )?;
            layer_defects += layer_score(
                &engine,
                bands,
                row,
                "ffn",
                &s.clone_dtoh(&engine.work.out.slice(..5120))?
                    .iter()
                    .map(|v| v.to_f32())
                    .collect::<Vec<_>>(),
                linked_chain,
            )?;
            layer_post_inputs(&mut engine, row, true)?;
            engine.run_hc_stage(7, HcStage::Post, layer, step)?;
            layer_defects += layer_score(
                &engine,
                bands,
                row,
                "expand_ffn",
                &s.clone_dtoh(
                    &engine
                        .hc
                        .as_ref()
                        .context("mHC missing")?
                        .stream
                        .slice(..20480),
                )?
                .iter()
                .map(|v| v.to_f32())
                .collect::<Vec<_>>(),
                linked_chain,
            )?;
            layer_defects += layer_score(
                &engine,
                bands,
                row,
                "carried_pre",
                &s.clone_dtoh(
                    &engine
                        .hc
                        .as_ref()
                        .context("mHC missing")?
                        .carry
                        .as_ref()
                        .context("carry missing")?
                        .slice(..4),
                )?,
                linked_chain,
            )?;
        }
        layer_controls(&mut engine, &fixture, bands, step)?;
        println!(
            "LAYER_RESULT layer={layer} positions={} defects={layer_defects}",
            fixture.samples.len()
        );
        all_defects += layer_defects;
    }
    println!("D1_LAYERS_RESULT layers=1 boundary_defects={all_defects} dsa_state_defects=0");
    drop(engine);
    std::fs::remove_dir_all(runtime_dir)?;
    ensure!(
        all_defects == 0,
        "non-Engram layer census DEFECT: {all_defects} elements"
    );
    Ok(())
}

fn layer_mix_rows(engine: &Engine, prefix: &str) -> Result<Vec<(String, Vec<f32>)>> {
    let s = &engine.device.stream;
    let hc = engine.hc.as_ref().context("mHC missing")?;
    Ok(vec![
        (
            format!("{prefix}_pre"),
            s.clone_dtoh(&hc.mix_pre.slice(..4))?,
        ),
        (
            format!("{prefix}_post"),
            s.clone_dtoh(&hc.mix_post.slice(..4))?,
        ),
        (
            format!("{prefix}_comb"),
            s.clone_dtoh(&hc.mix_comb.slice(..16))?,
        ),
    ])
}

fn layer_controls(
    engine: &mut Engine,
    fixture: &LayerSamples,
    bands: &LayerBands,
    step: Step<'_>,
) -> Result<()> {
    let row = fixture.samples.last().context("no control row")?;
    let layer = fixture.layer;
    let device = engine.device.clone();
    let s = &device.stream;
    let index = bands.positions.len() - 1;
    let tolerance = bands.bands["collapse_attn"][index].bound;
    let expected = layer_expected(row, "collapse_attn", 5120)?;
    layer_hc_inputs(engine, &layer_bf(&row.input), &row.carried_pre, false)?;
    engine.run_hc_stage(0, HcStage::Pre, layer, step)?;
    let rejected = !layer_collapse_proof(
        engine,
        bands,
        row,
        "collapse_attn",
        0,
        [bf16::from_f32(1.0e30).to_f32(), expected[0].to_f32()],
    )?;
    ensure!(rejected, "collapse certificate planted store escaped");
    println!("LAYER_COLLAPSE_CONTROL layer={layer} rejected={rejected}");
    for control in ["own-row", "wrong-carried"] {
        let mut input = layer_bf(&row.input);
        let mut carry = row.carried_pre.clone();
        if control == "own-row" {
            for v in &mut input {
                *v = bf16::from_f32(-v.to_f32());
            }
        } else {
            for v in &mut carry {
                *v = -*v;
            }
        }
        layer_hc_inputs(engine, &input, &carry, false)?;
        engine.run_hc_stage(0, HcStage::Pre, layer, step)?;
        let got = s.clone_dtoh(&engine.work.x.slice(..5120))?;
        let count = got
            .iter()
            .zip(&expected)
            .filter(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs() > tolerance)
            .count();
        println!("LAYER_CONTROL layer={layer} control={control} beyond={count}");
        ensure!(count > 0, "layer {layer} {control} control escaped");
    }
    let mut rows = Vec::new();
    for planted in [false, true] {
        layer_ring(engine, fixture, row.position, planted)?;
        s.memcpy_htod(
            &layer_bf(&row.attn_norm),
            &mut engine.work.n.slice_mut(..5120),
        )?;
        engine.run_mixer(
            engine.model_spec.layers[layer].mixer,
            layer,
            step,
            &mut None,
        )?;
        rows.push(s.clone_dtoh(&engine.work.out.slice(..5120))?);
    }
    let tolerance = bands.bands["attn"][index].bound;
    let count = rows[0]
        .iter()
        .zip(&rows[1])
        .filter(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs() > tolerance)
        .count();
    println!("LAYER_CONTROL layer={layer} control=wrong-slot beyond={count}");
    ensure!(count > 0, "layer {layer} wrong-slot control escaped");
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "GPU lease; FF_DS41_GPU_WINDOW=granted, FF_DS41_MODEL"]
fn deepseek_expert_waves_match_gpu() -> Result<()> {
    use super::super::moe::{PoolControl, delay_stream};

    const REFERENCE_BYTES: usize = 4096;

    fn layer_output(engine: &mut Engine, layer: usize) -> Result<Vec<bf16>> {
        let ids: Vec<i32> = (0..6)
            .map(|k| ((layer * 61 + k * 59 + 7) % 384) as i32)
            .collect();
        let weights: Vec<f32> = (1..=ids.len()).map(|k| k as f32 / 21.0).collect();
        let input: Vec<_> = (0..5120)
            .map(|i| bf16::from_f32(((i * 17) % 251) as f32 / 64.0 - 2.0))
            .collect();
        let Engine {
            deepseek_ffn,
            moe_slots,
            work,
            device,
            ..
        } = engine;
        let ffn = deepseek_ffn.as_mut().context("DeepSeek-V4.1 FFN missing")?;
        let slots = moe_slots
            .as_mut()
            .context("DeepSeek-V4.1 expert tiers missing")?;
        let s = &device.stream;
        slots.begin_token()?;
        s.memcpy_htod(&input, &mut work.n.slice_mut(..5120))?;
        ffn.run_with_tier(DeepseekFfnRun {
            prefill: false,
            s,
            rows: 1,
            route_rows: 1,
            x: &work.n,
            out: &mut work.out,
            layer,
            accumulator: Accumulator::Fp32,
            tier: Some(slots),
            fixed_routes: Some((ids.clone(), weights)),
        })?;
        slots.finish_token()?;
        let expected = s.clone_dtoh(&work.out.slice(..5120))?;
        if matches!(slots.pool_control, PoolControl::Misindex) {
            return Ok(expected);
        }
        let graph = crate::backend::cuda::moe::testing::capture(s, || {
            ffn.contribute::<false, false>(
                s,
                1,
                (&work.n, &mut work.out),
                layer,
                Accumulator::Fp32,
                None,
            )
        })?;
        let incoming = slots.evict_for_test(layer as u32, ids[0] as u32)?;
        let source = slots.tier(layer as u32, ids[0] as u32)?;
        ensure!(
            source != crate::experts::plan::Tier::Gpu,
            "graph refill target remained resident"
        );
        slots.begin_token()?;
        ffn.service_tier(s, 1, layer, slots)?;
        graph.launch()?;
        slots.record_all_readers(s)?;
        slots.finish_token()?;
        let actual = s.clone_dtoh(&work.out.slice(..5120))?;
        let differences = expected
            .iter()
            .zip(&actual)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "DS41_WAVES_GRAPH layer={layer} incoming={incoming} refill_source={source:?} values=5120 bit_mismatches={differences}"
        );
        ensure!(differences == 0, "wave graph/eager contribution differs");
        Ok(actual)
    }

    fn outputs(engine: &mut Engine) -> Result<Vec<Vec<bf16>>> {
        let layers = engine
            .deepseek_ffn
            .as_ref()
            .context("DeepSeek-V4.1 FFN missing")?
            .layers
            .len();
        (0..layers)
            .map(|layer| layer_output(engine, layer))
            .collect()
    }

    fn leased_head(engine: &mut Engine, layer: u32, ids: &[i32], hold: bool) -> Result<u64> {
        let Engine {
            moe_slots, device, ..
        } = engine;
        let slots = moe_slots.as_mut().context("tiers missing")?;
        let s = &device.stream;
        let weights = vec![1.0 / ids.len() as f32; ids.len()];
        slots.begin_token()?;
        slots.resolve_native(layer, ids, &weights)?;
        slots.wait_refill(s)?;
        let (pointers, _) = slots.native_dispatch(layer)?;
        let head = pointers[*ids.iter().min().context("no ids")? as usize * 6];
        if !hold {
            s.synchronize()?;
            slots.finish_token()?;
        }
        Ok(head)
    }

    fn read(engine: &Engine, pointer: u64) -> Result<Vec<u8>> {
        let s = &engine.device.stream;
        let mut bytes = vec![0u8; REFERENCE_BYTES];
        // SAFETY: the host span holds REFERENCE_BYTES and the stream is synchronized before use.
        unsafe {
            crate::backend::cuda::copy::dtoh_raw(
                bytes.as_mut_ptr().cast(),
                pointer,
                REFERENCE_BYTES,
                s,
            )?;
        }
        s.synchronize()?;
        Ok(bytes)
    }

    fn consumer_delayed(
        engine: &mut Engine,
        control: PoolControl,
        [first, second]: [(u32, &[i32]); 2],
        reference: &[u8],
    ) -> Result<bool> {
        let sink = engine.device.stream.alloc_zeros::<u8>(REFERENCE_BYTES)?;
        engine
            .moe_slots
            .as_mut()
            .context("tiers missing")?
            .pool_control = control;
        let head = leased_head(engine, first.0, first.1, true)?;
        {
            let Engine {
                moe_slots, device, ..
            } = engine;
            let slots = moe_slots.as_mut().context("tiers missing")?;
            let s = &device.stream;
            let (sink_ptr, _guard) = sink.device_ptr(s);
            let graph = crate::backend::cuda::moe::testing::capture(s, || {
                delay_stream(s)?;
                // SAFETY: both spans hold REFERENCE_BYTES through the recorded reader event.
                unsafe {
                    crate::backend::cuda::copy::dtod_raw(sink_ptr, head, REFERENCE_BYTES, s)?;
                }
                Ok(())
            })?;
            graph.launch()?;
            slots.record_all_readers(s)?;
            slots.finish_token()?;
        }
        leased_head(engine, second.0, second.1, false)?;
        engine.device.stream.synchronize()?;
        engine
            .moe_slots
            .as_mut()
            .context("tiers missing")?
            .pool_control = PoolControl::None;
        let bytes = engine.device.stream.clone_dtoh(&sink)?;
        Ok(bytes == reference)
    }

    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "granted GPU window required"
    );
    let model_dir = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let runtime_dir = std::env::temp_dir().join(format!(
        "flyingfish-deepseek-expert-waves-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&runtime_dir)?;
    let load = |forced: Option<u64>, capacity: usize| -> Result<Engine> {
        crate::experts::plan::FORCED_WAVES.set(forced);
        let loaded = Engine::load(
            &model_dir,
            0,
            capacity,
            None,
            Settings {
                tree_builder: TreeBuilder::Waves,
                spec_budget: SpecBudget::Chain,
                spec_graph: false,
                draft_model: None,
                runtime_dir: Some(runtime_dir.clone()),
                prefix_cache: false,
                device_budget_gib: None,
                kv_format: crate::kv::KvFormat::Bf16,
            },
        );
        crate::experts::plan::FORCED_WAVES.set(None);
        loaded
    };

    fn differing(a: &[Vec<bf16>], b: &[Vec<bf16>]) -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.to_bits() != q.to_bits()))
            .count()
    }

    let mut derived = load(None, 130)?;
    ensure!(
        derived
            .moe_slots
            .as_ref()
            .context("tiers missing")?
            .has_pool(),
        "the 4090 derivation held every layer's wave; the pool path is not exercised"
    );
    let expected = outputs(&mut derived)?;
    drop(derived);

    let mut middle = load(Some(7), 130)?;
    let seven = outputs(&mut middle)?;
    drop(middle);
    ensure!(
        differing(&expected, &seven) == 0,
        "forced seven waves differ from the derived plan"
    );

    let mut waved = load(Some(1), 130)?;
    ensure!(
        waved
            .moe_slots
            .as_ref()
            .context("tiers missing")?
            .has_pool(),
        "forced one wave did not select the shared pool"
    );
    let actual = outputs(&mut waved)?;
    let differences = differing(&expected, &actual);
    ensure!(
        differences == 0,
        "forced one wave differs from the derived plan in {differences} of {} layers",
        expected.len()
    );
    println!(
        "DS41_WAVES_IDENTITY PASS layers={} values={} derived_vs_seven_vs_one_bitwise_equal=true",
        expected.len(),
        expected.len() * 5120
    );
    waved
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .pool_control = PoolControl::Misindex;
    let misindexed = outputs(&mut waved)?;
    waved
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .pool_control = PoolControl::None;
    let escaped = expected
        .iter()
        .zip(&misindexed)
        .filter(|(a, b)| a.iter().zip(*b).all(|(x, y)| x.to_bits() == y.to_bits()))
        .count();
    println!(
        "DS41_WAVES_CONTROL misindexed_pool layers_equal={escaped} of {}",
        expected.len()
    );
    ensure!(
        escaped < expected.len(),
        "misindexed pool control escaped in every layer"
    );

    let ids_a: Vec<i32> = (0..6).map(|k| 11 + 7 * k).collect();
    let ids_b: Vec<i32> = (0..6).map(|k| 101 + 5 * k).collect();
    let reference_head = leased_head(&mut waved, 5, &ids_a, false)?;
    let reference = read(&waved, reference_head)?;
    let other_head = leased_head(&mut waved, 6, &ids_b, false)?;
    ensure!(
        other_head == reference_head && read(&waved, other_head)? != reference,
        "pool reuse validity: the second layer did not overwrite the first layer's slot"
    );
    let ordered = consumer_delayed(
        &mut waved,
        PoolControl::None,
        [(5, &ids_a), (6, &ids_b)],
        &reference,
    )?;
    let planted = consumer_delayed(
        &mut waved,
        PoolControl::SkipReaderWait,
        [(5, &ids_a), (6, &ids_b)],
        &reference,
    )?;
    println!(
        "DS41_WAVES_REUSE_ORDER graph=true consumer_read_intact={ordered} control_without_reader_wait_intact={planted}"
    );
    ensure!(
        ordered,
        "the next layer refilled the pool before the consumer read it"
    );
    ensure!(
        !planted,
        "the reader-wait control did not change the consumer's bytes"
    );
    drop(waved);

    let mut whole = load(None, 2)?;
    ensure!(
        !whole
            .moe_slots
            .as_ref()
            .context("tiers missing")?
            .has_pool(),
        "the capacity-2 derivation did not select the all-layers layout"
    );
    let all_layers = outputs(&mut whole)?;
    let differences = differing(&actual, &all_layers);
    ensure!(
        differences == 0,
        "the all-layers layout differs from the forced one wave in {differences} of {} layers",
        actual.len()
    );
    println!(
        "DS41_WAVES_ALL_LAYERS PASS layers={} values={} all_layers_vs_forced_one_wave_bitwise_equal=true",
        actual.len(),
        actual.len() * 5120
    );
    println!("DS41_WAVES_GATE PASS");
    Ok(())
}

#[test]
#[ignore = "GPU lease; FF_DS41_GPU_WINDOW=granted, FF_DS41_MODEL"]
fn deepseek_expert_tier_miss_eviction_refill_gpu() -> Result<()> {
    use crate::experts::plan::Tier;

    fn fixed_output(engine: &mut Engine, ids: &[i32]) -> Result<Vec<bf16>> {
        let weights = vec![1.0 / ids.len() as f32; ids.len()];
        let input: Vec<_> = (0..5120)
            .map(|i| bf16::from_f32(((i * 17) % 251) as f32 / 64.0 - 2.0))
            .collect();
        let Engine {
            deepseek_ffn,
            moe_slots,
            work,
            device,
            ..
        } = engine;
        let ffn = deepseek_ffn.as_mut().context("DeepSeek-V4.1 FFN missing")?;
        let slots = moe_slots
            .as_mut()
            .context("DeepSeek-V4.1 expert tiers missing")?;
        let s = &device.stream;
        slots.begin_token()?;
        s.memcpy_htod(&input, &mut work.n.slice_mut(..5120))?;
        ffn.run_with_tier(DeepseekFfnRun {
            prefill: false,
            s,
            rows: 1,
            route_rows: 1,
            x: &work.n,
            out: &mut work.out,
            layer: 0,
            accumulator: Accumulator::Fp32,
            tier: Some(slots),
            fixed_routes: Some((ids.to_vec(), weights)),
        })?;
        slots.finish_token()?;
        s.clone_dtoh(&work.out.slice(..5120))
            .context("DeepSeek device readback")
    }

    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "granted GPU window required"
    );
    let model_dir = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let runtime_dir = std::env::temp_dir().join(format!(
        "flyingfish-deepseek-expert-tier-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&runtime_dir)?;
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(runtime_dir.clone()),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut engine = Engine::load(&model_dir, 0, 130, None, settings)?;
    let mut miss = None;
    let mut resident_ids = Vec::new();
    {
        let slots = engine.moe_slots.as_ref().context("tiers missing")?;
        for expert in 0..384u32 {
            if slots.tier(0, expert)? != Tier::Gpu {
                if miss.is_none() {
                    miss = Some(expert);
                }
            } else if expert != miss.unwrap_or(u32::MAX) {
                resident_ids.push(expert as i32);
            }
        }
    }
    let miss = miss.context("tier plan has no initial miss")?;
    ensure!(!resident_ids.is_empty(), "no initial resident expert");
    let mut route: Vec<i32> = resident_ids.iter().copied().take(5).collect();
    route.insert(0, miss as i32);
    let misses = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .force_routes(0, &[miss as i32])?;
    ensure!(
        misses == 1,
        "forced initial miss resolved {} experts",
        misses
    );
    let baseline = fixed_output(&mut engine, &route)?;

    let incoming = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .evict_for_test(0, miss)?;
    let evicted = engine
        .moe_slots
        .as_ref()
        .context("tiers missing")?
        .tier(0, miss)?;
    ensure!(
        evicted != Tier::Gpu,
        "forced eviction left expert {miss} resident"
    );

    let refill = fixed_output(&mut engine, &route)?;
    let differences = baseline
        .iter()
        .zip(&refill)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        differences == 0,
        "refilled expert output differs at {differences} of 5120 values"
    );

    let route_graph = {
        let Engine {
            deepseek_ffn,
            work,
            device,
            ..
        } = &mut engine;
        let ffn = deepseek_ffn.as_mut().context("DeepSeek-V4.1 FFN missing")?;
        let s = &device.stream;
        crate::backend::cuda::moe::testing::capture(s, || {
            ffn.route_only(s, 1, &work.n, 0, 1)?;
            Ok(())
        })?
    };
    route_graph
        .launch()
        .context("cuGraphLaunch DeepSeek route")?;
    let graph_ids = {
        let Engine {
            deepseek_ffn,
            device,
            ..
        } = &mut engine;
        device.stream.synchronize()?;
        device.stream.clone_dtoh(
            &deepseek_ffn
                .as_ref()
                .context("DeepSeek-V4.1 FFN missing")?
                .ids
                .slice(..6),
        )?
    };
    let graph_miss = {
        let slots = engine.moe_slots.as_ref().context("tiers missing")?;
        let selected = graph_ids
            .iter()
            .copied()
            .find(|&id| slots.tier(0, id as u32).is_ok_and(|tier| tier != Tier::Gpu))
            .unwrap_or(graph_ids[0]);
        u32::try_from(selected)?
    };
    let graph_incoming = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .evict_for_test(0, graph_miss)?;
    let graph_refills = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .force_routes(0, &graph_ids)?;
    {
        let Engine {
            deepseek_ffn,
            moe_slots,
            device,
            ..
        } = &mut engine;
        let ffn = deepseek_ffn.as_mut().context("DeepSeek-V4.1 FFN missing")?;
        let slots = moe_slots.as_mut().context("tiers missing")?;
        slots.wait_refill(&device.stream)?;
        ffn.sync_tier(&device.stream, 0, slots)?;
    }
    let decode_graph = {
        let Engine {
            deepseek_ffn,
            work,
            device,
            ..
        } = &mut engine;
        let ffn = deepseek_ffn.as_mut().context("DeepSeek-V4.1 FFN missing")?;
        let s = &device.stream;
        crate::backend::cuda::moe::testing::capture(s, || {
            ffn.run(s, 1, &work.n, &mut work.out, 0, Accumulator::Fp32)?;
            Ok(())
        })?
    };
    decode_graph
        .launch()
        .context("cuGraphLaunch DeepSeek tier decode")?;
    let graph_baseline = {
        let Engine { work, device, .. } = &mut engine;
        device.stream.synchronize()?;
        device.stream.clone_dtoh(&work.out.slice(..5120))?
    };
    let replay_incoming = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .evict_for_test(0, graph_miss)?;
    let replay_refills = engine
        .moe_slots
        .as_mut()
        .context("tiers missing")?
        .force_routes(0, &graph_ids)?;
    {
        let Engine {
            deepseek_ffn,
            moe_slots,
            device,
            ..
        } = &mut engine;
        let ffn = deepseek_ffn.as_mut().context("DeepSeek-V4.1 FFN missing")?;
        let slots = moe_slots.as_mut().context("tiers missing")?;
        slots.wait_refill(&device.stream)?;
        ffn.sync_tier(&device.stream, 0, slots)?;
    }
    decode_graph
        .launch()
        .context("cuGraphLaunch DeepSeek tier refill replay")?;
    let graph_refill = {
        let Engine { work, device, .. } = &mut engine;
        device.stream.synchronize()?;
        device.stream.clone_dtoh(&work.out.slice(..5120))?
    };
    let graph_differences = graph_baseline
        .iter()
        .zip(&graph_refill)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        graph_differences == 0,
        "graph tier replay differs at {graph_differences} of 5120 values"
    );
    let (saved, wrong) = {
        let ffn = engine.deepseek_ffn.as_mut().context("FFN missing")?;
        let bound = ffn.layers[0].as_mut().context("layer 0 missing")?;
        let table = bound.slots.as_mut().context("slot table missing")?;
        let s = &engine.device.stream;
        let saved = s.clone_dtoh(table)?;
        let mut wrong = saved.clone();
        let dst = graph_ids[0] as usize * 6;
        let src = graph_ids[1] as usize * 6;
        ensure!(dst != src, "wrong-slot control needs distinct experts");
        wrong[dst..dst + 6].copy_from_slice(&saved[src..src + 6]);
        s.memcpy_htod(&wrong, table)?;
        (saved, wrong)
    };
    ensure!(saved != wrong, "wrong-slot control did not change pointers");
    decode_graph.launch()?;
    let corrupted = engine
        .device
        .stream
        .clone_dtoh(&engine.work.out.slice(..5120))?;
    let wrong_slot = graph_baseline
        .iter()
        .zip(&corrupted)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(wrong_slot > 0, "wrong-slot discriminator escaped");
    {
        let ffn = engine.deepseek_ffn.as_mut().context("FFN missing")?;
        let table = ffn.layers[0]
            .as_mut()
            .context("layer 0 missing")?
            .slots
            .as_mut()
            .context("slot table missing")?;
        engine.device.stream.memcpy_htod(&saved, table)?;
    }
    println!("DEEPSEEK_TIER_CONTROL wrong_slot_differences={wrong_slot}/5120");
    println!(
        "PASS DEEPSEEK_EXPERT_TIER_GATE miss={miss} incoming={incoming} evicted_tier={evicted:?} eager=0/5120 graph_miss={graph_miss} graph_incoming={graph_incoming}/{replay_incoming} graph_refills={graph_refills}/{replay_refills} graph=0/5120"
    );
    drop(engine);
    std::fs::remove_dir_all(&runtime_dir)?;
    Ok(())
}

// GPU gate: run in a granted window with FF_DS41_GPU_WINDOW=granted via
//   cargo test deepseek_hc_stages_match_oracle --lib -- --exact --ignored --test-threads=1
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_DS41_GPU_WINDOW=granted"]
fn deepseek_hc_stages_match_oracle() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null)?;
    let ds = spec
        .deepseek_v41
        .as_ref()
        .context("DeepSeek-V4.1 geometry missing")?;
    // The mHC stream RMS epsilon comes from rms_norm_eps (1e-20 here).
    ensure!(
        spec.rms_eps == 1e-20,
        "fixture rms_norm_eps {}",
        spec.rms_eps
    );
    const ROWS: usize = 3;
    const MULT: usize = 4;
    const HIDDEN: usize = 5120;
    const MIX_WIDTH: usize = MULT * HIDDEN;
    let mix_width = MULT * HIDDEN;
    let oracle = Oracle {
        mult: MULT,
        hidden: HIDDEN,
        iters: ds.hc_sinkhorn_iters as usize,
        eps: f64::from(ds.hc_eps),
        norm_eps: f64::from(spec.rms_eps),
    };
    let device = Device::new(0)?;
    let s = &device.stream;
    let attn = fixture(7, MULT, HIDDEN, ROWS);
    let ffn = fixture(11, MULT, HIDDEN, ROWS);
    let table: Vec<bf16> = (0..8 * HIDDEN)
        .map(|i| bf16::from_f32(pattern(3 + i, 0.11) as f32))
        .collect();
    let ops = Ops::new_with_swiglu_rounding(&device.ctx, spec.swiglu_rounding())?;
    let closure = Rc::new(crate::backend::cuda::closure::Closure::new(
        false,
        "deepseek hc stages gate".into(),
    ));
    let runtime_dir =
        std::env::temp_dir().join(format!("flyingfish-deepseek-hc-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    #[cfg(feature = "cuda")]
    let blas = Blas::new(&device, &ops, &runtime_dir, closure.clone())?;
    #[cfg(feature = "rocm")]
    let blas = Blas::new(device.stream.clone())?;
    let state = crate::backend::cuda::state::StateStore::new(&spec, 8, s)?;
    let work = Work::new(s, &spec, ROWS)?;
    let mut runtime = HcRuntime::new(&device.ctx, s, deepseek_hc_binding(&spec)?, 1, ROWS)?;
    runtime.bind_layer(
        0,
        uploaded_sublayer(&attn, &device.upload)?,
        uploaded_sublayer(&ffn, &device.upload)?,
    )?;
    let mut engine = Engine {
        capture_fail_after_layer: None,
        capture_fail_stage: None,
        flint_window_capture: None,
        hc: Some(runtime),
        glm_dsa: None,
        deepseek_mixer: None,
        deepseek_ffn: None,
        deepseek_engram: None,
        qwen: None,
        recurrent: None,
        #[cfg(feature = "cuda")]
        diffusion: None,
        moe: None,
        moe_slots: None,
        moe_prefill: None,
        moe_test_ffn: None,
        flint_legacy_overflow_prefill: false,
        flint_frozen_decode_length: false,
        #[cfg(feature = "cuda")]
        mtp: None,
        #[cfg(feature = "cuda")]
        mtp_state: None,
        #[cfg(feature = "cuda")]
        mtp_epoch: 0,
        images: None,
        weights: Weights {
            embed: Some(testing::upload_device(&device, table.clone())?),
            layers: Vec::new(),
            norm: None,
            head: s.alloc_zeros(1)?,
            bytes: 0,
        },
        catalog: None,
        #[cfg(feature = "cuda")]
        dense_graphs: Vec::new(),
        state,
        capture_checkpoint: None,
        work,
        ops,
        blas,
        flash: None,
        decode: None,
        logits_f32: None,
        qwen_device_prefix: false,
        forward_rows: (1..=ROWS).collect(),
        graphs: Vec::new(),
        closure,
        graph: None,
        poisoned: false,
        spec_budget: Default::default(),
        spec_graph: false,
        tree_builder: TreeBuilder::Waves,
        compare_builders: false,
        profile_rounds: false,
        runtime: runtime_dir.clone(),
        spec: None,
        hidden_capture: None,
        device: device.clone(),
        config: spec.config(),
        model_spec: spec.clone(),
        capacity: 8,
        chunk: ROWS,
        workspace_rows: ROWS,
        trace_layer: 0,
        position: 0,
        #[cfg(feature = "cuda")]
        prefix_identity: None,
        #[cfg(feature = "cuda")]
        prefix_identity_load_ms: 0.0,
        logits_cache: PrefixLogitsCache::default(),
        committed_prefix_ids: Vec::new(),
        pending_token: None,
        resident_ids_len: 0,
        last_input_kind: None,
        #[cfg(all(test, feature = "cuda"))]
        diffusion_single_step: false,
        #[cfg(all(test, feature = "cuda"))]
        diffusion_forced_draws: None,
    };
    device.finish_upload()?;
    let step = Step {
        rows: ROWS,
        input: Input::Ids,
        head: Head::None,
        mask: Mask::Causal,
    };
    let cursor = s.clone_dtoh(&engine.work.token)?;
    ensure!(
        engine.rewind(0, 1).is_err()
            && engine.position() == 0
            && engine.pending_token.is_none()
            && s.clone_dtoh(&engine.work.token)? == cursor,
        "DeepSeek scalar rewind changed engine state"
    );
    let ids = [0u32, 3, 5];
    s.memcpy_htod(&ids, &mut engine.work.ids.slice_mut(..ROWS))?;
    engine.run_operator(Operator::Embed, 0, step, &mut None)?;
    let stream0: Vec<bf16> = s.clone_dtoh(&engine.hc.as_ref().unwrap().stream)?;
    let carry0: Vec<f32> = s.clone_dtoh(engine.hc.as_ref().unwrap().carry.as_ref().unwrap())?;
    for row in 0..ROWS {
        for (j, got) in stream0[row * mix_width..(row + 1) * mix_width]
            .chunks(HIDDEN)
            .enumerate()
        {
            let expected = &table[ids[row] as usize * HIDDEN..(ids[row] as usize + 1) * HIDDEN];
            ensure!(
                got.iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "begin_forward stream copy {row}.{j} is not the embedded token"
            );
        }
        ensure!(
            carry0[row * MULT..row * MULT + MULT] == [1.0f32, 0.0, 0.0, 0.0],
            "begin_forward carry {row} is not the one-hot pre-mix"
        );
    }

    engine.run_hc_stage(0, HcStage::Pre, 0, step)?;
    let pre0: Vec<f32> = s.clone_dtoh(&engine.hc.as_ref().unwrap().mix_pre)?;
    let post0: Vec<f32> = s.clone_dtoh(&engine.hc.as_ref().unwrap().mix_post)?;
    let comb0: Vec<f32> = s.clone_dtoh(&engine.hc.as_ref().unwrap().mix_comb)?;
    let attn_pre0: Vec<f32> =
        s.clone_dtoh(engine.hc.as_ref().unwrap().attn_pre.as_ref().unwrap())?;
    let x0: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..ROWS * HIDDEN))?;
    for row in 0..ROWS {
        let stream = &stream0[row * mix_width..(row + 1) * mix_width];
        let mixes = oracle.mixes(stream, &attn.fn_w, &attn.base, &attn.scale);
        for j in 0..MULT {
            let got = pre0[row * MULT + j];
            ensure!(
                (f64::from(got) - mixes.pre[j]).abs() <= PRE_ABS_TOL,
                "attn pre row={row} j={j} {got:e} != {:e}",
                mixes.pre[j]
            );
            let got = post0[row * MULT + j];
            ensure!(
                (f64::from(got) - mixes.post[j]).abs() <= POST_ABS_TOL,
                "attn post row={row} j={j} {got:e} != {:e}",
                mixes.post[j]
            );
            ensure!(
                attn_pre0[row * MULT + j].to_bits() == pre0[row * MULT + j].to_bits(),
                "attention pre-mix carry row={row} j={j} was not updated"
            );
        }
        for k in 0..MULT * MULT {
            let got = comb0[row * MULT * MULT + k];
            ensure!(
                (f64::from(got) - mixes.comb[k]).abs() <= COMB_ABS_TOL,
                "attn comb row={row} k={k} {got:e} != {:e}",
                mixes.comb[k]
            );
        }
        // Stage 0 collapses with the CARRIED one-hot pre-mix, not this
        // sublayer's own pre (model.py hc_pre(x, pre_mix)).
        let carried_pre: Vec<f64> = carry0[row * MULT..row * MULT + MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let collapse = oracle.collapse(stream, &carried_pre);
        for h in 0..HIDDEN {
            let got = x0[row * HIDDEN + h];
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.hc.attn.collapse.r{row}.h{h}"),
                &[got],
                &[collapse[h]],
                None,
            )?;
            let distance = u32::from(distance);
            ensure!(
                distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                "attn collapse row={row} h={h} bf16 ulp distance {distance} abs {abs}"
            );
        }
    }

    s.memcpy_htod(&attn.out, &mut engine.work.out.slice_mut(..ROWS * HIDDEN))?;
    engine.run_hc_stage(3, HcStage::Post, 0, step)?;
    let stream1: Vec<bf16> = s.clone_dtoh(&engine.hc.as_ref().unwrap().stream)?;
    for row in 0..ROWS {
        let residual = &stream0[row * mix_width..(row + 1) * mix_width];
        let sublayer = &attn.out[row * HIDDEN..(row + 1) * HIDDEN];
        let kernel_post: Vec<f64> = post0[row * MULT..row * MULT + MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let kernel_comb: Vec<f64> = comb0[row * MULT * MULT..(row + 1) * MULT * MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let update = oracle.update(sublayer, residual, &kernel_post, &kernel_comb);
        for k in 0..MULT * HIDDEN {
            let got = stream1[row * mix_width + k];
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.hc.attn.update.r{row}.k{k}"),
                &[got],
                &[update[k]],
                None,
            )?;
            let distance = u32::from(distance);
            ensure!(
                distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                "attn update row={row} k={k} bf16 ulp distance {distance} abs {abs}"
            );
        }
    }

    engine.run_hc_stage(4, HcStage::Pre, 0, step)?;
    let pre4: Vec<f32> = s.clone_dtoh(&engine.hc.as_ref().unwrap().mix_pre)?;
    let post4: Vec<f32> = s.clone_dtoh(&engine.hc.as_ref().unwrap().mix_post)?;
    let comb4: Vec<f32> = s.clone_dtoh(&engine.hc.as_ref().unwrap().mix_comb)?;
    let carry4: Vec<f32> = s.clone_dtoh(engine.hc.as_ref().unwrap().carry.as_ref().unwrap())?;
    let x4: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..ROWS * HIDDEN))?;
    for row in 0..ROWS {
        let stream = &stream1[row * mix_width..(row + 1) * mix_width];
        let mixes = oracle.mixes(stream, &ffn.fn_w, &ffn.base, &ffn.scale);
        for j in 0..MULT {
            let got = pre4[row * MULT + j];
            ensure!(
                (f64::from(got) - mixes.pre[j]).abs() <= PRE_ABS_TOL,
                "ffn pre row={row} j={j} {got:e} != {:e}",
                mixes.pre[j]
            );
            let got = post4[row * MULT + j];
            ensure!(
                (f64::from(got) - mixes.post[j]).abs() <= POST_ABS_TOL,
                "ffn post row={row} j={j} {got:e} != {:e}",
                mixes.post[j]
            );
            ensure!(
                carry4[row * MULT + j].to_bits() == pre4[row * MULT + j].to_bits(),
                "ffn pre-mix carry row={row} j={j} was not updated"
            );
        }
        for k in 0..MULT * MULT {
            let got = comb4[row * MULT * MULT + k];
            ensure!(
                (f64::from(got) - mixes.comb[k]).abs() <= COMB_ABS_TOL,
                "ffn comb row={row} k={k} {got:e} != {:e}",
                mixes.comb[k]
            );
        }
        // The FFN collapse consumes the attention's own pre-mix.
        let kernel_attn_pre: Vec<f64> = attn_pre0[row * MULT..row * MULT + MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let collapse = oracle.collapse(stream, &kernel_attn_pre);
        for h in 0..HIDDEN {
            let got = x4[row * HIDDEN + h];
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.hc.ffn.collapse.r{row}.h{h}"),
                &[got],
                &[collapse[h]],
                None,
            )?;
            let distance = u32::from(distance);
            ensure!(
                distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                "ffn collapse row={row} h={h} bf16 ulp distance {distance} abs {abs}"
            );
        }
    }

    s.memcpy_htod(&ffn.out, &mut engine.work.out.slice_mut(..ROWS * HIDDEN))?;
    engine.run_hc_stage(7, HcStage::Post, 0, step)?;
    let stream2: Vec<bf16> = s.clone_dtoh(&engine.hc.as_ref().unwrap().stream)?;
    for row in 0..ROWS {
        let residual = &stream1[row * mix_width..(row + 1) * mix_width];
        let sublayer = &ffn.out[row * HIDDEN..(row + 1) * HIDDEN];
        let kernel_post: Vec<f64> = post4[row * MULT..row * MULT + MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let kernel_comb: Vec<f64> = comb4[row * MULT * MULT..(row + 1) * MULT * MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let update = oracle.update(sublayer, residual, &kernel_post, &kernel_comb);
        for k in 0..MULT * HIDDEN {
            let got = stream2[row * mix_width + k];
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.hc.ffn.update.r{row}.k{k}"),
                &[got],
                &[update[k]],
                None,
            )?;
            let distance = u32::from(distance);
            ensure!(
                distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                "ffn update row={row} k={k} bf16 ulp distance {distance} abs {abs}"
            );
        }
    }

    // Planted control (model.py:978-980): the FFN HcPre collapses with the
    // carried (layer-entry, one-hot) pre-mix instead of the attention's own.
    let runtime = engine.hc.as_mut().context("runtime missing")?;
    s.memcpy_htod(&stream1, &mut runtime.stream.slice_mut(..ROWS * mix_width))?;
    let mut one_hot = vec![0.0f32; ROWS * MULT];
    for row in one_hot.chunks_mut(MULT) {
        row[0] = 1.0;
    }
    s.memcpy_htod(
        &one_hot,
        &mut runtime.carry.as_mut().unwrap().slice_mut(..ROWS * MULT),
    )?;
    runtime.hc_pre(
        s,
        0,
        HcSublayer::Ffn,
        HcPreSource::Carried,
        ROWS,
        &mut engine.work.x,
    )?;
    let x_control: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..ROWS * HIDDEN))?;
    let mut caught = 0usize;
    for i in 0..ROWS * HIDDEN {
        let (distance, abs, _) = crate::verify::bf16_ulp_max(
            &format!("deepseek.hc.carry[{i}]"),
            &[x_control[i]],
            &[x4[i]],
            None,
        )?;
        let distance = u32::from(distance);
        if distance > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
            caught += 1;
        }
    }
    ensure!(
        caught > 0,
        "planted carry-swap control escaped ({caught} of {} elements beyond tolerance)",
        ROWS * HIDDEN
    );

    // Policy control (GLM semantics, modeling_glm5_next.py:1334-1336): the
    // FFN HcPre collapsed with the sublayer's own just-computed pre.
    let runtime = engine.hc.as_mut().context("runtime missing")?;
    runtime.hc_pre(
        s,
        0,
        HcSublayer::Ffn,
        HcPreSource::Own,
        ROWS,
        &mut engine.work.x,
    )?;
    let x_own: Vec<bf16> = s.clone_dtoh(&engine.work.x.slice(..ROWS * HIDDEN))?;
    let mut caught = 0usize;
    for row in 0..ROWS {
        let stream = &stream1[row * mix_width..(row + 1) * mix_width];
        let kernel_pre: Vec<f64> = pre4[row * MULT..row * MULT + MULT]
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let expected = oracle.collapse(stream, &kernel_pre);
        for h in 0..HIDDEN {
            let got = x_own[row * HIDDEN + h];
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.hc.own.r{row}.h{h}"),
                &[got],
                &[expected[h]],
                None,
            )?;
            let distance = u32::from(distance);
            ensure!(
                distance <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                "own-policy ffn collapse row={row} h={h} bf16 ulp distance {distance} abs {abs}"
            );
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.hc.own_vs_attn.r{row}.h{h}"),
                &[got],
                &[x4[row * HIDDEN + h]],
                None,
            )?;
            let distance = u32::from(distance);
            if distance > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                caught += 1;
            }
        }
    }
    ensure!(
        caught > 0,
        "planted own-vs-attention-own policy control escaped ({caught} of {} elements beyond tolerance)",
        ROWS * HIDDEN
    );

    // The nine-stage program dispatches its Hc arm, then Norm needs the
    // FFN runtime's bound weights and stops there.
    engine.run_operator(Operator::Embed, 0, step, &mut None)?;
    let error = engine
        .run_layer_program(0, step, &mut None)
        .expect_err("the layer program must stop at the first unbound stage");
    ensure!(
        error
            .to_string()
            .contains("DeepSeek-V4.1 FFN runtime is not bound"),
        "layer program stopped elsewhere: {error}"
    );
    // F5: the model-final head collapse uses the in-flight sublayer's own
    // pre (model.py:1271); the unweighted GLM-style mean must differ.
    {
        let stream_vals: Vec<bf16> = (0..ROWS * MIX_WIDTH)
            .map(|i| bf16::from_f32((pattern(91 + i, 7.7) * 0.75) as f32))
            .collect();
        let pre_vals: Vec<f32> = (0..ROWS * MULT)
            .map(|i| (pattern(53 + i, 1.1) * 0.5 + 0.5) as f32)
            .collect();
        {
            let runtime = engine.hc.as_mut().unwrap();
            s.memcpy_htod(
                &stream_vals,
                &mut runtime.stream.slice_mut(..ROWS * MIX_WIDTH),
            )?;
            s.memcpy_htod(&pre_vals, &mut runtime.mix_pre.slice_mut(..ROWS * MULT))?;
        }
        let runtime = engine.hc.as_ref().unwrap();
        let mut collapsed = s.alloc_zeros::<bf16>(engine.work.x.len())?;
        runtime.collapse_final(s, ROWS, &mut collapsed)?;
        let got: Vec<bf16> = s.clone_dtoh(&collapsed.slice(..ROWS * HIDDEN))?;
        let mut mean_diffs = 0usize;
        for row in 0..ROWS {
            for h in 0..HIDDEN {
                let mut acc = 0.0f64;
                for j in 0..MULT {
                    acc += f64::from(pre_vals[row * MULT + j])
                        * f64::from(stream_vals[row * MIX_WIDTH + j * HIDDEN + h].to_f32());
                }
                let want = bf16::from_f64(acc);
                let mean = (0..MULT)
                    .map(|j| f64::from(stream_vals[row * MIX_WIDTH + j * HIDDEN + h].to_f32()))
                    .sum::<f64>()
                    / MULT as f64;
                ensure!(
                    got[row * HIDDEN + h].to_bits() == want.to_bits(),
                    "final collapse row={row} h={h} wrong"
                );
                if (f64::from(got[row * HIDDEN + h].to_f32()) - mean).abs() > 1e-6 {
                    mean_diffs += 1;
                }
            }
        }
        ensure!(
            mean_diffs > 0,
            "final collapse matches the unweighted mean at every element"
        );
    }
    // NextNorm at a non-final layer is a no-op that leaves work.n zeros.
    engine.run_operator(Operator::NextNorm, 0, step, &mut None)?;
    let n_after: Vec<bf16> = s.clone_dtoh(&engine.work.n.slice(..ROWS * HIDDEN))?;
    ensure!(
        n_after.iter().all(|v| v.to_bits() == bf16::ZERO.to_bits()),
        "non-final NextNorm touched the normed buffer"
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&runtime_dir);
    Ok(())
}
