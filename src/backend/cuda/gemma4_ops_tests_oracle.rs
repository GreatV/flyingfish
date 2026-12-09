fn oracle_layer_distance(
    trace: &crate::trace::Trace,
    oracle: &ReferenceFixture,
    reference_layers: &ReferenceFixture,
    family: &str,
    mode: &str,
    row: Option<usize>,
    layer: usize,
) -> Result<bool> {
    let name = if mode == "decode" {
        format!("decode_layers.{family}")
    } else {
        format!("layers.{family}")
    };
    let oracle_values = reference(oracle, &name)?.as_f32();
    let reference_values = reference(reference_layers, &name)?.as_f32();
    let candidate_values = trace.values(&format!(".{layer}"))?;
    let hidden = oracle[name.as_str()].0[2];
    let fixture_rows = oracle[name.as_str()].0[1];
    let candidate_rows = candidate_values.len() / hidden;
    ensure!(
        candidate_rows == 1 || candidate_rows == fixture_rows,
        "oracle layer candidate row extent mismatch"
    );
    if let Some(row) = row {
        ensure!(row < fixture_rows, "oracle layer row exceeds cell extent");
    }
    let layer_rows = fixture_rows * hidden;
    let oracle_values = &oracle_values[layer * layer_rows..(layer + 1) * layer_rows];
    let reference_values = &reference_values[layer * layer_rows..(layer + 1) * layer_rows];
    let (candidate_values, oracle_values, reference_values) = if let Some(row) = row {
        let candidate_row = if candidate_rows == 1 { 0 } else { row };
        (
            &candidate_values[candidate_row * hidden..(candidate_row + 1) * hidden],
            &oracle_values[row * hidden..(row + 1) * hidden],
            &reference_values[row * hidden..(row + 1) * hidden],
        )
    } else {
        (candidate_values.as_slice(), oracle_values, reference_values)
    };
    ensure!(
        candidate_values.len() == oracle_values.len()
            && candidate_values.len() == reference_values.len(),
        "oracle layer extent mismatch at layer {layer}"
    );
    let row = row.map_or_else(|| "all".to_owned(), |row| row.to_string());
    let cell = format!("gemma4.oracle.{family}.{mode}.l{layer}.r{row}");
    let (candidate_max, candidate_rmse) = crate::verify::max_abs_rmse(
        &format!("{cell}.candidate"),
        candidate_values,
        oracle_values,
    )?;
    let (reference_max, reference_rmse) = crate::verify::max_abs_rmse(
        &format!("{cell}.reference"),
        reference_values,
        oracle_values,
    )?;
    let beyond = candidate_max > 2.0 * reference_max || candidate_rmse > 2.0 * reference_rmse;
    println!(
        "GEMMA4_ORACLE_LAYER row={row} rows={} layer={layer} candidate_max={candidate_max} candidate_rmse={candidate_rmse} reference_max={reference_max} reference_rmse={reference_rmse} beyond_2x={beyond}",
        candidate_values.len() / hidden
    );
    Ok(beyond)
}

fn oracle_store_distance(
    channel: &str,
    candidate_values: &[f32],
    reference_values: &[f32],
    oracle_values: &[f32],
    row: usize,
    rows: usize,
    store: &str,
) -> Result<bool> {
    ensure!(
        reference_values.len() == oracle_values.len()
            && reference_values.len().is_multiple_of(rows)
            && row < rows,
        "oracle store extent mismatch at {store}"
    );
    let width = reference_values.len() / rows;
    ensure!(
        candidate_values.len() == reference_values.len() || candidate_values.len() == width,
        "oracle store candidate extent mismatch at {store}"
    );
    let candidate_values = if candidate_values.len() == width {
        candidate_values
    } else {
        &candidate_values[row * width..(row + 1) * width]
    };
    let reference_values = &reference_values[row * width..(row + 1) * width];
    let oracle_values = &oracle_values[row * width..(row + 1) * width];
    let cell = format!("gemma4.oracle_store.{channel}.{store}.r{row}");
    let (candidate_max, candidate_rmse) = crate::verify::max_abs_rmse(
        &format!("{cell}.candidate"),
        candidate_values,
        oracle_values,
    )?;
    let (reference_max, reference_rmse) = crate::verify::max_abs_rmse(
        &format!("{cell}.reference"),
        reference_values,
        oracle_values,
    )?;
    let mut reference_bit_equal = 0usize;
    let mut oracle_rounded_bit_equal = 0usize;
    let mut max_index = 0usize;
    let mut seen = 0.0f64;
    let (mut candidate_at_max, mut reference_at_max, mut oracle_at_max) = (0.0f64, 0.0f64, 0.0f64);
    for (index, ((candidate, reference), oracle)) in candidate_values
        .iter()
        .zip(reference_values)
        .zip(oracle_values)
        .enumerate()
    {
        let candidate_delta = f64::from(*candidate) - f64::from(*oracle);
        if candidate_delta.abs() > seen {
            seen = candidate_delta.abs();
            max_index = index;
            candidate_at_max = f64::from(*candidate);
            reference_at_max = f64::from(*reference);
            oracle_at_max = f64::from(*oracle);
        }
        reference_bit_equal += usize::from(candidate.to_bits() == reference.to_bits());
        oracle_rounded_bit_equal +=
            usize::from(candidate.to_bits() == bf16::from_f32(*oracle).to_f32().to_bits());
    }
    let beyond = candidate_max > 2.0 * reference_max || candidate_rmse > 2.0 * reference_rmse;
    let interval = 2.0 * (reference_at_max - oracle_at_max).abs();
    let interval_low = oracle_at_max - interval;
    let interval_high = oracle_at_max + interval;
    println!(
        "GEMMA4_ORACLE_STORE channel={channel} row={row} store={store} width={width} candidate_max={candidate_max} candidate_rmse={candidate_rmse} reference_max={reference_max} reference_rmse={reference_rmse} reference_bit_equal={reference_bit_equal} oracle_rounded_bit_equal={oracle_rounded_bit_equal} max_index={max_index} candidate_value={candidate_at_max} reference_value={reference_at_max} oracle_value={oracle_at_max} interval_low={interval_low} interval_high={interval_high} beyond_2x={beyond}"
    );
    Ok(beyond)
}

fn k_projection_rule_b(
    candidate: &[bf16],
    input: &[bf16],
    reference: &[bf16],
    weight: &[bf16],
    row: usize,
) -> Result<()> {
    let hidden = 1536usize;
    let width = 256usize;
    ensure!(
        candidate.len() == reference.len()
            && candidate.len().is_multiple_of(width)
            && input.len() == candidate.len() / width * hidden
            && weight.len() == width * hidden
            && row < candidate.len() / width,
        "K projection rule-B extent"
    );
    let gamma = hidden as f64 * 2f64.powi(-24);
    let mut differing = 0usize;
    let mut outside = [0usize; 2];
    let mut max_excess = 0.0f64;
    let mut max_excess_index = 0usize;
    for column in 0..width {
        let index = row * width + column;
        if candidate[index].to_bits() == reference[index].to_bits() {
            continue;
        }
        differing += 1;
        let mut sum = 0.0f64;
        let mut absolute = 0.0f64;
        for k in 0..hidden {
            let product = input[row * hidden + k].to_f64() * weight[column * hidden + k].to_f64();
            sum += product;
            absolute += product.abs();
        }
        let interval = gamma * absolute;
        let low = bf16::from_f64(sum - interval).to_f64();
        let high = bf16::from_f64(sum + interval).to_f64();
        let candidate_value = candidate[index].to_f64();
        let reference_value = reference[index].to_f64();
        let candidate_inside = candidate_value >= low && candidate_value <= high;
        let reference_inside = reference_value >= low && reference_value <= high;
        outside[0] += usize::from(!candidate_inside);
        outside[1] += usize::from(!reference_inside);
        let excess = (low - candidate_value)
            .max(candidate_value - high)
            .max(low - reference_value)
            .max(reference_value - high)
            .max(0.0);
        if excess > max_excess {
            max_excess = excess;
            max_excess_index = column;
        }
        println!(
            "GEMMA4_K_RULE_B row={row} index={column} candidate={candidate_value} reference={reference_value} fp64_sum={sum} fp64_bf16={} interval_low={low} interval_high={high} candidate_inside={candidate_inside} reference_inside={reference_inside} excess={excess}",
            bf16::from_f64(sum).to_f64()
        );
    }
    println!(
        "GEMMA4_K_RULE_B_SUMMARY row={row} differing={differing} candidate_outside={} reference_outside={} max_excess={max_excess} max_excess_index={max_excess_index}",
        outside[0], outside[1]
    );
    Ok(())
}

fn oracle_store_set(
    channel: &str,
    prefix: &str,
    stores: &[(&'static str, Vec<f32>)],
    oracle: &ReferenceFixture,
    reference_layers: &ReferenceFixture,
    selected_rows: &[usize],
    rows: usize,
) -> Result<Option<&'static str>> {
    let mut first_beyond = None;
    for (store, candidate) in stores {
        let stage_name = format!("{prefix}.{store}");
        let reference_values = reference(reference_layers, &stage_name)?.as_f32();
        let oracle_values = reference(oracle, &stage_name)?.as_f32();
        for row in selected_rows {
            if oracle_store_distance(
                channel,
                candidate,
                &reference_values,
                &oracle_values,
                *row,
                rows,
                store,
            )? && first_beyond.is_none()
            {
                first_beyond = Some(*store);
            }
        }
    }
    Ok(first_beyond)
}

fn row_nll(values: impl Iterator<Item = f32> + Clone, target: f32) -> f64 {
    let peak = values.clone().fold(f32::NEG_INFINITY, f32::max);
    let sum = values.map(|value| (value - peak).exp() as f64).sum::<f64>();
    -(target - peak) as f64 + sum.ln()
}

fn oracle_token_metrics(
    channel: &str,
    actual: &[bf16],
    reference: &[bf16],
    oracle: &[f32],
    target: Option<usize>,
    row: usize,
) -> Result<[f64; 3]> {
    ensure!(
        actual.len() == reference.len() && actual.len() == oracle.len(),
        "oracle token logit extent mismatch"
    );
    let (candidate_max, candidate_rmse) = crate::verify::max_abs_rmse(
        &format!("gemma4.oracle_token.{channel}.r{row}.candidate"),
        actual,
        oracle,
    )?;
    let (reference_max, reference_rmse) = crate::verify::max_abs_rmse(
        &format!("gemma4.oracle_token.{channel}.r{row}.reference"),
        reference,
        oracle,
    )?;
    let mut best = [f32::NEG_INFINITY; 2];
    for &score in oracle {
        if score > best[0] {
            best[1] = best[0];
            best[0] = score;
        } else if score > best[1] {
            best[1] = score;
        }
    }
    let oracle_margin = best[0] - best[1];
    let losses = if let Some(target) = target {
        [
            row_nll(
                actual.iter().map(|value| value.to_f32()),
                actual[target].to_f32(),
            ),
            row_nll(
                reference.iter().map(|value| value.to_f32()),
                reference[target].to_f32(),
            ),
            row_nll(oracle.iter().copied(), oracle[target]),
        ]
    } else {
        [0.0; 3]
    };
    let candidate_rank = target.map(|target| {
        1 + actual
            .iter()
            .filter(|value| value.to_f32() > actual[target].to_f32())
            .count()
    });
    let reference_rank = target.map(|target| {
        1 + reference
            .iter()
            .filter(|value| value.to_f32() > reference[target].to_f32())
            .count()
    });
    let oracle_rank = target.map(|target| {
        1 + oracle
            .iter()
            .filter(|value| **value > oracle[target])
            .count()
    });
    println!(
        "GEMMA4_ORACLE_TOKEN channel={channel} row={row} target={target:?} candidate_nll={} reference_nll={} oracle_nll={} candidate_delta={} reference_delta={} candidate_max={candidate_max} candidate_rmse={candidate_rmse} reference_max={reference_max} reference_rmse={reference_rmse} oracle_margin={oracle_margin} candidate_rank={candidate_rank:?} reference_rank={reference_rank:?} oracle_rank={oracle_rank:?}",
        losses[0],
        losses[1],
        losses[2],
        losses[0] - losses[2],
        losses[1] - losses[2]
    );
    Ok(losses)
}

fn oracle_nll_summary(
    actual: &[bf16],
    reference_values: &[bf16],
    oracle_values: &[f32],
    sequence: &[u32],
    bounds: &serde_json::Value,
    losses: [f64; 3],
) -> Result<()> {
    let count = sequence.len().saturating_sub(1).max(1) as f64;
    let candidate_sum = (losses[0] / count - losses[2] / count).abs();
    let reference_sum = (losses[1] / count - losses[2] / count).abs();
    let (_, candidate_line, candidate_cell) =
        model_metrics(actual, oracle_values, sequence, bounds)?;
    let (_, reference_line, reference_cell) =
        model_metrics(reference_values, oracle_values, sequence, bounds)?;
    ensure!(
        candidate_sum.to_bits() == candidate_cell.to_bits()
            && reference_sum.to_bits() == reference_cell.to_bits(),
        "per-row NLL contributions do not reconcile with the cell metric"
    );
    println!(
        "GEMMA4_ORACLE_NLL_SUM candidate_sum={candidate_sum} reference_sum={reference_sum} candidate_cell={candidate_cell} reference_cell={reference_cell} reconciled=true"
    );
    println!("GEMMA4_ORACLE_NLL_CELL candidate {candidate_line}");
    println!("GEMMA4_ORACLE_NLL_CELL reference {reference_line}");
    Ok(())
}

fn oracle_first_layer_rule_a(
    engine: &mut super::engine::Engine,
    oracle: &ReferenceFixture,
    reference_layers: &ReferenceFixture,
    family: &str,
    sequence: &[u32],
    selected_rows: &[usize],
) -> Result<()> {
    let rows = sequence.len();
    let prefix = format!("stage.{family}");
    let input = reference_bf16(reference_layers, &format!("{prefix}.embed"))?;
    let mut trace = crate::trace::Trace::default();
    engine.reset()?;
    engine.gemma_layers_probe(sequence, input, 1, &mut trace)?;
    let (cache_k, cache_v) = engine.gemma_kv_rows(0, rows)?;
    let cache_k: Vec<f32> = cache_k.into_iter().map(|value| value.to_f32()).collect();
    let cache_v: Vec<f32> = cache_v.into_iter().map(|value| value.to_f32()).collect();
    let raw = trace.values("layer_rule_a.debug.qkv_projected")?;
    let q_width = reference(oracle, &format!("{prefix}.q_proj"))?
        .as_f32()
        .len()
        / rows;
    let kv_width = reference(oracle, &format!("{prefix}.k_proj"))?
        .as_f32()
        .len()
        / rows;
    ensure!(
        raw.len() == rows * (q_width + 2 * kv_width),
        "first-layer raw QKV extent mismatch"
    );
    let input: Vec<f32> = input.iter().map(|value| value.to_f32()).collect();
    let qv_stride = q_width + kv_width;
    let q_raw: Vec<f32> = raw[..rows * qv_stride]
        .chunks_exact(qv_stride)
        .flat_map(|row| &row[..q_width])
        .copied()
        .collect();
    let v_raw: Vec<f32> = raw[..rows * qv_stride]
        .chunks_exact(qv_stride)
        .flat_map(|row| &row[q_width..])
        .copied()
        .collect();
    let k_raw = raw[rows * qv_stride..rows * (qv_stride + kv_width)].to_vec();
    let stores = vec![
        ("embed", input),
        ("input_layernorm", trace.values("layer_rule_a.debug.norm1")?),
        ("q_proj", q_raw),
        ("k_proj", k_raw),
        ("v_proj", v_raw),
        ("q_rope", trace.values("layer_rule_a.debug.qkv_prepared")?),
        ("k_rope", cache_k),
        ("v_norm", cache_v),
        (
            "attention_out",
            trace.values("layer_rule_a.debug.mixer_out")?,
        ),
        ("self_attn", trace.values("layer_rule_a.debug.o_proj")?),
        (
            "pre_feedforward_layernorm",
            trace.values("layer_rule_a.debug.norm2")?,
        ),
        (
            "mlp_gate_proj",
            trace.values("layer_rule_a.debug.mlp_gate")?,
        ),
        ("mlp_up_proj", trace.values("layer_rule_a.debug.mlp_up")?),
        (
            "mlp_activation",
            trace.values("layer_rule_a.debug.mlp_activation")?,
        ),
        (
            "mlp_product",
            trace.values("layer_rule_a.debug.mlp_product")?,
        ),
        ("mlp", trace.values("layer_rule_a.ffn")?),
        (
            "per_layer_input_gate",
            trace.values("layer_rule_a.debug.ple_gate")?,
        ),
        ("act_fn", trace.values("layer_rule_a.debug.ple_act")?),
        (
            "per_layer_projection",
            trace.values("layer_rule_a.debug.per_layer_input")?,
        ),
    ];
    let layer_name = format!("layers.{family}");
    let layer_values = trace.values("layer_rule_a.layer.0")?;
    let mut first_beyond = oracle_store_set(
        "first_layer_rule_a",
        &prefix,
        &stores,
        oracle,
        reference_layers,
        selected_rows,
        rows,
    )?;
    let reference_values = reference(reference_layers, &layer_name)?.as_f32();
    let oracle_values = reference(oracle, &layer_name)?.as_f32();
    let hidden = layer_values.len() / rows;
    for row in selected_rows {
        if oracle_store_distance(
            "first_layer_rule_a",
            &layer_values,
            &reference_values[..rows * hidden],
            &oracle_values[..rows * hidden],
            *row,
            rows,
            "layer_output",
        )? && first_beyond.is_none()
        {
            first_beyond = Some("layer_output");
        }
    }
    let widen = |values: Vec<bf16>| {
        values
            .into_iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>()
    };
    let norm1 = reference_bf16(reference_layers, &format!("{prefix}.input_layernorm"))?;
    let k_projection = engine.gemma_linear_probe("self_attn.k_proj.weight", norm1)?;
    #[cfg(feature = "cuda")]
    {
        let plans = engine.gemma_linear_plan_receipt()?;
        for output in [256usize, 2048] {
            let selected: Vec<_> = plans["lt"]
                .as_array()
                .context("Lt plan list missing")?
                .iter()
                .filter(|plan| {
                    plan["rows"] == rows && plan["output"] == output && plan["input"] == 1536
                })
                .collect();
            println!(
                "GEMMA4_LINEAR_PLAN rows={rows} output={output} input=1536 {}",
                serde_json::to_string(&selected)?
            );
        }
    }
    let model_dir = std::path::PathBuf::from(
        std::env::var_os("FF_MODEL").context("FF_MODEL missing for K rule B")?,
    );
    let k_weight = checkpoint_tensor(
        &model_dir,
        "model.language_model.layers.0.self_attn.k_proj.weight",
    )?;
    let reference_k = reference_bf16(reference_layers, &format!("{prefix}.k_proj"))?;
    for row in selected_rows {
        k_projection_rule_b(&k_projection, norm1, reference_k, &k_weight, *row)?;
    }
    let attention_stores = [
        (
            "q_proj",
            widen(engine.gemma_linear_probe("self_attn.q_proj.weight", norm1)?),
        ),
        ("k_proj", widen(k_projection)),
        (
            "v_proj",
            widen(engine.gemma_linear_probe("self_attn.v_proj.weight", norm1)?),
        ),
    ];
    let mut first_attention_beyond = None;
    for (store, candidate) in attention_stores {
        let stage_name = format!("{prefix}.{store}");
        let reference_values = reference(reference_layers, &stage_name)?.as_f32();
        let oracle_values = reference(oracle, &stage_name)?.as_f32();
        for row in selected_rows {
            if oracle_store_distance(
                "attention_operand_rule_a",
                &candidate,
                &reference_values,
                &oracle_values,
                *row,
                rows,
                store,
            )? && first_attention_beyond.is_none()
            {
                first_attention_beyond = Some(store);
            }
        }
    }
    let pre_ffn = reference_bf16(
        reference_layers,
        &format!("{prefix}.pre_feedforward_layernorm"),
    )?;
    let reference_gate = reference_bf16(reference_layers, &format!("{prefix}.mlp_gate_proj"))?;
    let reference_up = reference_bf16(reference_layers, &format!("{prefix}.mlp_up_proj"))?;
    let reference_product = reference_bf16(reference_layers, &format!("{prefix}.mlp_product"))?;
    let gate = engine.gemma_linear_probe("mlp.gate_proj.weight", pre_ffn)?;
    let up = engine.gemma_linear_probe("mlp.up_proj.weight", pre_ffn)?;
    let (activation, product) = engine.gemma_mlp_activation_probe(reference_gate, reference_up)?;
    let down = engine.gemma_linear_probe("mlp.down_proj.weight", reference_product)?;
    let operand_stores = [
        ("mlp_gate_proj", widen(gate)),
        ("mlp_up_proj", widen(up)),
        ("mlp_activation", widen(activation)),
        ("mlp_product", widen(product)),
        ("mlp", widen(down)),
    ];
    let mut first_operand_beyond = None;
    for (store, candidate) in operand_stores {
        let stage_name = format!("{prefix}.{store}");
        let reference_values = reference(reference_layers, &stage_name)?.as_f32();
        let oracle_values = reference(oracle, &stage_name)?.as_f32();
        for row in selected_rows {
            if oracle_store_distance(
                "mlp_operand_rule_a",
                &candidate,
                &reference_values,
                &oracle_values,
                *row,
                rows,
                store,
            )? && first_operand_beyond.is_none()
            {
                first_operand_beyond = Some(store);
            }
        }
    }
    println!(
        "GEMMA4_ORACLE_FIRST_LAYER first_beyond={first_beyond:?} attention_operand_first_beyond={first_attention_beyond:?} mlp_operand_first_beyond={first_operand_beyond:?}"
    );
    Ok(())
}

fn localize_oracle_cell(
    engine: &mut super::engine::Engine,
    oracle: &ReferenceFixture,
    reference_layers: &ReferenceFixture,
    ids: &serde_json::Value,
    cell: &str,
    bounds: &serde_json::Value,
) -> Result<()> {
    let (family, mode) = cell
        .split_once('.')
        .context("oracle cell must be family.mode")?;
    ensure!(
        matches!(family, "a" | "b" | "wrap"),
        "unknown oracle family {family}"
    );
    let sequence: Vec<u32> = if family == "wrap" {
        serde_json::from_value(ids["wrap"].clone())?
    } else {
        let index = usize::from(family == "b");
        serde_json::from_value(ids["short"][index].clone())?
    };
    let layers = oracle["layers.a"].0[0];
    let selected_rows: Option<Vec<usize>> = std::env::var_os("FF_ORACLE_ROWS")
        .map(|rows| {
            rows.to_string_lossy()
                .split(',')
                .map(|row| row.parse::<usize>().map_err(anyhow::Error::from))
                .collect()
        })
        .transpose()?;
    if let Some(rows) = &selected_rows {
        ensure!(
            !rows.is_empty() && rows.iter().all(|row| *row < sequence.len()),
            "oracle row selection is empty or exceeds the cell"
        );
    }
    match mode {
        "prefill" => {
            let mut trace = crate::trace::Trace::all_layers();
            engine.gemma_prefill_trace(&sequence, &mut trace)?;
            let mut beyond = false;
            if let Some(rows) = &selected_rows {
                for layer in 0..layers {
                    for row in rows {
                        beyond |= oracle_layer_distance(
                            &trace,
                            oracle,
                            reference_layers,
                            family,
                            "prefill",
                            Some(*row),
                            layer,
                        )?;
                    }
                }
            } else {
                for layer in 0..layers {
                    beyond |= oracle_layer_distance(
                        &trace,
                        oracle,
                        reference_layers,
                        family,
                        "prefill",
                        None,
                        layer,
                    )?;
                }
            }
            let name = format!("{family}.prefill");
            let oracle_values = reference(oracle, &name)?.as_f32();
            let reference_values = reference_bf16(reference_layers, &name)?;
            let vocab = oracle_values.len() / sequence.len();
            let mut actual_values = Vec::with_capacity(oracle_values.len());
            let mut losses = [0.0; 3];
            for row in 0..sequence.len() {
                let actual = engine.gemma_all_logits(row)?;
                let contribution = oracle_token_metrics(
                    "body",
                    &actual,
                    &reference_values[row * vocab..(row + 1) * vocab],
                    &oracle_values[row * vocab..(row + 1) * vocab],
                    sequence.get(row + 1).map(|target| *target as usize),
                    row,
                )?;
                actual_values.extend(actual);
                for (sum, value) in losses.iter_mut().zip(contribution) {
                    *sum += value;
                }
            }
            if !beyond {
                oracle_nll_summary(
                    &actual_values,
                    reference_values,
                    &oracle_values,
                    &sequence,
                    bounds,
                    losses,
                )?;
            }
            if let Some(rows) = &selected_rows {
                oracle_first_layer_rule_a(
                    engine,
                    oracle,
                    reference_layers,
                    family,
                    &sequence,
                    rows,
                )?;
                for (channel, hidden_fixture) in [
                    ("head_oracle", oracle),
                    ("head_bf16_reference", reference_layers),
                ] {
                    let layer_name = format!("layers.{family}");
                    let layer_values = reference(hidden_fixture, &layer_name)?.as_f32();
                    let hidden = hidden_fixture[layer_name.as_str()].0[2];
                    let final_base = (layers - 1) * sequence.len() * hidden;
                    let mut final_input = Vec::with_capacity(rows.len() * hidden);
                    for row in rows {
                        let base = final_base + row * hidden;
                        final_input.extend(
                            layer_values[base..base + hidden]
                                .iter()
                                .map(|value| bf16::from_f32(*value)),
                        );
                    }
                    println!(
                        "GEMMA4_ORACLE_HEAD_INPUT channel={channel} rows={rows:?} storage=bf16"
                    );
                    let head_values = engine.gemma_final_probe(&final_input, None)?;
                    for (probe_row, row) in rows.iter().enumerate() {
                        oracle_token_metrics(
                            channel,
                            &head_values[probe_row * vocab..(probe_row + 1) * vocab],
                            &reference_values[*row * vocab..(*row + 1) * vocab],
                            &oracle_values[*row * vocab..(*row + 1) * vocab],
                            sequence.get(*row + 1).map(|target| *target as usize),
                            *row,
                        )?;
                    }
                }
            }
        }
        "decode" => {
            let name = format!("{family}.decode");
            let oracle_values = reference(oracle, &name)?.as_f32();
            let reference_values = reference_bf16(reference_layers, &name)?;
            let vocab = oracle_values.len() / sequence.len();
            let mut actual_values = Vec::with_capacity(oracle_values.len());
            let mut losses = [0.0; 3];
            let mut beyond = false;
            for (row, &id) in sequence.iter().enumerate() {
                let mut trace = crate::trace::Trace::all_layers();
                engine.gemma_decode_trace(id, &mut trace)?;
                for layer in 0..layers {
                    beyond |= oracle_layer_distance(
                        &trace,
                        oracle,
                        reference_layers,
                        family,
                        "decode",
                        Some(row),
                        layer,
                    )?;
                }
                let actual: Vec<bf16> = engine
                    .decode_logits()?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                let contribution = oracle_token_metrics(
                    "body",
                    &actual,
                    &reference_values[row * vocab..(row + 1) * vocab],
                    &oracle_values[row * vocab..(row + 1) * vocab],
                    sequence.get(row + 1).map(|target| *target as usize),
                    row,
                )?;
                actual_values.extend(actual);
                for (sum, value) in losses.iter_mut().zip(contribution) {
                    *sum += value;
                }
            }
            if !beyond {
                oracle_nll_summary(
                    &actual_values,
                    reference_values,
                    &oracle_values,
                    &sequence,
                    bounds,
                    losses,
                )?;
            }
        }
        _ => anyhow::bail!("unknown oracle cell mode {mode}"),
    }
    Ok(())
}

fn model_metrics(
    actual: &[bf16],
    expected: &[f32],
    ids: &[u32],
    bounds: &serde_json::Value,
) -> Result<(bool, String, f64)> {
    ensure!(
        actual.len() == expected.len(),
        "model logit extent mismatch"
    );
    ensure!(!ids.is_empty(), "model metric requires rows");
    let vocab = expected.len() / ids.len();
    ensure!(
        expected.len() == ids.len() * vocab,
        "model logit rows mismatch"
    );
    let (maximum, rmse) = crate::verify::max_abs_rmse("gemma4.model", actual, expected)?;
    let mut losses = [0.0f64; 2];
    let mut qualified = 0usize;
    let mut id_defects = 0usize;
    let margin_cut = bounds["margin_cut"].as_f64().context("margin cut")?;
    for row in 0..ids.len() {
        let a = &actual[row * vocab..(row + 1) * vocab];
        let b = &expected[row * vocab..(row + 1) * vocab];
        let mut reference_best = 0usize;
        let mut best = [f32::NEG_INFINITY; 2];
        let mut candidate = 0usize;
        let mut candidate_best = f32::NEG_INFINITY;
        for (i, (av, bv)) in a.iter().zip(b).enumerate() {
            let score = *bv;
            if score > best[0] {
                best[1] = best[0];
                best[0] = score;
                reference_best = i;
            } else if score > best[1] {
                best[1] = score;
            }
            if av.to_f32() > candidate_best {
                candidate_best = av.to_f32();
                candidate = i;
            }
        }
        if f64::from(best[0] - best[1]) > margin_cut {
            qualified += 1;
            id_defects += usize::from(candidate != reference_best);
        }
        if row + 1 < ids.len() {
            let target = ids[row + 1] as usize;
            losses[0] += row_nll(a.iter().map(|value| value.to_f32()), a[target].to_f32());
            losses[1] += row_nll(b.iter().copied(), b[target]);
        }
    }
    let count = ids.len().saturating_sub(1).max(1) as f64;
    let nll_delta = (losses[0] / count - losses[1] / count).abs();
    let pass = maximum <= bounds["output_max"].as_f64().context("output max")?
        && rmse <= bounds["output_rmse"].as_f64().context("output rmse")?
        && nll_delta <= bounds["nll_max"].as_f64().context("NLL max")?
        && id_defects == 0;
    Ok((
        pass,
        format!(
            "output_max={maximum} output_rmse={rmse} nll_delta={nll_delta} qualified_ids={qualified} id_defects={id_defects}"
        ),
        nll_delta,
    ))
}

fn write_f32_fixture(path: &std::path::Path, values: &[f32]) -> Result<()> {
    let mut body = Vec::with_capacity(values.len() * 4);
    for value in values {
        body.extend_from_slice(&value.to_le_bytes());
    }
    let header = format!(
        "{{\"a.prefill\":{{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,{}]}}}}",
        body.len()
    );
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(&body);
    std::fs::write(path, bytes)?;
    Ok(())
}

#[test]
fn f32_reference_distances_differ_from_bf16_rounding() -> Result<()> {
    let path = std::env::temp_dir().join(format!(
        "gemma4-f32-reference-{}.safetensors",
        std::process::id()
    ));
    // 1 + 2^-10 sits between the BF16 neighbours 1.0 and 1.0078125.
    let values = [1.0f32 + 2f32.powi(-10), 2.0, 3.0, 4.0];
    write_f32_fixture(&path, &values)?;
    let bf16_loader = load_fixture(&path);
    let reference = load_reference(&path)?;
    std::fs::remove_file(&path)?;
    ensure!(
        bf16_loader.is_err(),
        "BF16 loader must reject an F32 reference tensor"
    );
    let oracle = reference["a.prefill"].1.as_f32();
    ensure!(
        oracle == values,
        "F32 reference values changed in the loader"
    );
    let actual = [
        bf16::from_f32(1.0),
        bf16::from_f32(2.0),
        bf16::from_f32(3.0),
        bf16::from_f32(4.0),
    ];
    let ids = [0u32, 1];
    let bounds = serde_json::json!({
        "output_max": 0.0,
        "output_rmse": 0.0,
        "nll_max": 1e9,
        "margin_cut": 0.0
    });
    let (pass, line, _) = model_metrics(&actual, &oracle, &ids, &bounds)?;
    ensure!(
        !pass && line.starts_with("output_max=0.0009765625"),
        "F32 oracle distance was not scored: {line}"
    );
    let rounded: Vec<f32> = oracle
        .iter()
        .map(|value| bf16::from_f32(*value).to_f32())
        .collect();
    let (pass, line, _) = model_metrics(&actual, &rounded, &ids, &bounds)?;
    ensure!(
        pass && line.starts_with("output_max=0 "),
        "BF16 rounding did not hide the sub-ulp distance: {line}"
    );
    Ok(())
}

fn native_path(
    engine: &mut super::engine::Engine,
    ids: &[u32],
    prefill: usize,
) -> Result<Vec<bf16>> {
    let mut out = Vec::new();
    if prefill > 0 {
        engine.gemma_prefill_all(&ids[..prefill])?;
        for row in 0..prefill {
            out.extend(engine.gemma_all_logits(row)?);
        }
    }
    for token in &ids[prefill..] {
        engine.set_token(*token)?;
        engine.decode(false, None)?;
        out.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
    }
    Ok(out)
}

fn vision_distance(actual: &[f32], expected: &[f32], bounds: &serde_json::Value) -> Result<bool> {
    let (maximum, rmse) = crate::verify::max_abs_rmse("gemma4.vision", actual, expected)?;
    let pass = maximum <= bounds["output_max"].as_f64().context("vision max")?
        && rmse <= bounds["output_rmse"].as_f64().context("vision RMSE")?;
    println!("vision_distance max={maximum} rmse={rmse} pass={pass}");
    Ok(pass)
}

#[cfg(feature = "cuda")]
struct LargeMediaInput {
    ids: Vec<u32>,
    modalities: Vec<u8>,
    pixels: Vec<f32>,
    grids: Vec<crate::vision_input::ImageGrid>,
    audio: Vec<(Vec<f32>, Vec<bool>)>,
}

#[cfg(feature = "cuda")]
impl LargeMediaInput {
    fn read(
        path: &std::path::Path,
        cell: &serde_json::Value,
        samples_per_frame: usize,
    ) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let data = SafeTensors::deserialize(&bytes)?;
        let floats = |name: &str| -> Result<Vec<f32>> {
            let view = data.tensor(name)?;
            ensure!(view.dtype() == safetensors::Dtype::F32, "media float dtype");
            Ok(view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect())
        };
        let ids = data.tensor("ids")?;
        let modalities = data.tensor("modalities")?;
        ensure!(
            ids.dtype() == safetensors::Dtype::I32 && modalities.dtype() == safetensors::Dtype::U8,
            "media identity dtypes"
        );
        let mut grids = Vec::new();
        for grid in cell["grids"].as_array().context("media grids")? {
            grids.push(crate::vision_input::ImageGrid {
                t: u32::try_from(grid[0].as_u64().context("grid t")?)?,
                h: u32::try_from(grid[1].as_u64().context("grid h")?)?,
                w: u32::try_from(grid[2].as_u64().context("grid w")?)?,
            });
        }
        let mut audio = Vec::new();
        let clips = usize::try_from(cell["audio_clips"].as_u64().context("audio clips")?)?;
        if clips != 0 {
            let values = floats("audio")?;
            let mask = data.tensor("audio_mask")?;
            ensure!(
                mask.dtype() == safetensors::Dtype::BOOL && mask.shape()[0] == clips,
                "raw audio mask extent"
            );
            let frames = mask.shape()[1];
            ensure!(
                values.len() == clips * frames * samples_per_frame,
                "raw audio samples extent"
            );
            for clip in 0..clips {
                audio.push((
                    values[clip * frames * samples_per_frame
                        ..(clip + 1) * frames * samples_per_frame]
                        .to_vec(),
                    mask.data()[clip * frames..(clip + 1) * frames]
                        .iter()
                        .map(|v| *v != 0)
                        .collect(),
                ));
            }
        }
        Ok(Self {
            ids: ids
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect(),
            modalities: modalities.data().to_vec(),
            pixels: if grids.is_empty() {
                Vec::new()
            } else {
                floats("pixels")?
            },
            grids,
            audio,
        })
    }

    fn clips(&self) -> Vec<crate::vision_input::AudioClip<'_>> {
        self.audio
            .iter()
            .map(|(features, mask)| crate::vision_input::AudioClip { features, mask })
            .collect()
    }

    fn input<'a>(
        &'a self,
        end: usize,
        audio: &'a [crate::vision_input::AudioClip<'a>],
    ) -> crate::vision_input::MultimodalInput<'a> {
        crate::vision_input::MultimodalInput {
            input_ids: &self.ids[..end],
            modality_ids: &self.modalities[..end],
            pixel_values: &self.pixels,
            grids: &self.grids,
            audio,
        }
    }
}

#[cfg(feature = "cuda")]
fn media_component_distance(
    fixtures: &std::path::Path,
    frozen: &serde_json::Value,
    name: &str,
    form: &str,
    quantity: &str,
    actual: &[f32],
) -> Result<usize> {
    let oracle = load_reference(&fixtures.join(format!(
        "components/oracle/{name}-{form}-{quantity}.safetensors"
    )))?;
    let pass = vision_distance(
        actual,
        &reference(&oracle, "value")?.as_f32(),
        &frozen["components"][name][form][quantity],
    )?;
    println!(
        "{} media_component {name}/{form}/{quantity}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(usize::from(!pass))
}

#[cfg(feature = "cuda")]
fn large_media_components(
    engine: &mut super::engine::Engine,
    fixtures: &std::path::Path,
    metadata: &serde_json::Value,
    frozen: &serde_json::Value,
    inputs: &BTreeMap<String, LargeMediaInput>,
) -> Result<usize> {
    let width = 5376;
    let window = 1024;
    let pair = inputs
        .get("pair")
        .context("prefix pair reservation missing")?;
    let clips = pair.clips();
    engine.gemma_media_prefix_scope(&pair.input(pair.ids.len(), &clips))?;
    let mut defects = 0;
    let mut features = BTreeMap::new();
    for (name, input) in inputs {
        let cell = &metadata[name];
        let clips = input.clips();
        for form in ["bucketed", "decode"] {
            let fixed = load_reference(&fixtures.join(format!(
                "components/fixed/prefix/{name}-{form}-input.safetensors"
            )))?;
            let fixed = reference_bf16(&fixed, "hidden")?;
            let prefix = if form == "decode" {
                input.ids.len() - 16
            } else {
                input.ids.len()
            };
            let mut eager_layers = Vec::<Vec<f32>>::new();
            let mut eager_state = None;
            for graph in [false, true] {
                if graph && form == "bucketed" {
                    continue;
                }
                engine.reset()?;
                let mut trace = crate::trace::Trace::all_layers();
                engine.gemma_media_prefix_probe(
                    &input.input(prefix, &clips),
                    &fixed[..prefix * width],
                    &mut trace,
                )?;
                let media = trace.values("media_features")?;
                defects +=
                    media_component_distance(fixtures, frozen, name, form, "features", &media)?;
                if form == "bucketed" {
                    features.insert(name.clone(), media);
                }
                let mut inserted = trace.values(".embed")?;
                let mut layers = (0..6)
                    .map(|layer| trace.values(&format!(".{layer}")))
                    .collect::<Result<Vec<_>>>()?;
                drop(trace);
                let before = (
                    engine.gemma_kv_rows(0, prefix.min(window))?,
                    engine.gemma_kv_rows(5, prefix)?,
                    engine.gemma_position()?,
                );
                if graph {
                    engine.capture()?;
                    let restored = before
                        == (
                            engine.gemma_kv_rows(0, prefix.min(window))?,
                            engine.gemma_kv_rows(5, prefix)?,
                            engine.gemma_position()?,
                        );
                    defects += usize::from(!restored);
                    println!("media_prefix_capture_restored {name} equal={restored}");
                }
                if form == "decode" {
                    for position in prefix..input.ids.len() {
                        let mut trace = crate::trace::Trace::all_layers();
                        let token = input.ids[position];
                        let hidden = &fixed[position * width..(position + 1) * width];
                        if graph {
                            engine.gemma_graph_layers_probe(token, hidden, &mut trace)?;
                        } else {
                            engine.gemma_layers_probe(&[token], hidden, 6, &mut trace)?;
                            inserted.extend(trace.values(".embed")?);
                        }
                        for (layer, values) in layers.iter_mut().enumerate() {
                            values.extend(trace.values(&format!(".{layer}"))?);
                        }
                        let expected = position + 1;
                        let actual = engine.gemma_position()?;
                        let pass = actual == (expected, expected as i32);
                        defects += usize::from(!pass);
                        println!(
                            "{} media_prefix_position {name} graph={graph} expected={expected} actual={actual:?}",
                            if pass { "PASS" } else { "DEFECT" }
                        );
                    }
                }
                if !graph {
                    defects += media_component_distance(
                        fixtures,
                        frozen,
                        name,
                        form,
                        "insertion",
                        &inserted,
                    )?;
                }
                for (layer, values) in layers.iter().enumerate() {
                    defects += media_component_distance(
                        fixtures,
                        frozen,
                        name,
                        form,
                        &format!("layer{layer}"),
                        values,
                    )?;
                }
                let state = (
                    engine.gemma_kv_rows(0, input.ids.len().min(window))?,
                    engine.gemma_kv_rows(5, input.ids.len())?,
                    engine.gemma_position()?,
                );
                if graph {
                    ensure!(eager_layers.len() == 6, "prefix eager control missing");
                    let bits = layers
                        .iter()
                        .flatten()
                        .zip(eager_layers.iter().flatten())
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let equal = eager_state.as_ref() == Some(&state);
                    defects += usize::from(bits != 0 || !equal);
                    println!(
                        "media_prefix_graph {name} layers=6 bit_mismatches={bits} state_equal={equal}"
                    );
                } else {
                    eager_layers = layers;
                    eager_state = Some(state);
                }
            }
            let fixed = load_reference(
                &fixtures.join(format!("components/fixed/hidden/{name}-{form}.safetensors")),
            )?;
            let fixed = reference_bf16(&fixed, "hidden")?;
            let rows = fixed.len() / width;
            let calls: Vec<_> = if form == "decode" {
                (input.ids.len() - 17..input.ids.len())
                    .map(|row| row..row + 1)
                    .collect()
            } else {
                std::iter::once(0..rows).collect()
            };
            let mut norms = Vec::new();
            let mut logits = Vec::new();
            for range in calls {
                engine.reset()?;
                let mut trace = crate::trace::Trace::default();
                let actual = engine.gemma_final_probe(
                    &fixed[range.start * width..range.end * width],
                    Some(&mut trace),
                )?;
                norms.extend(trace.values(".norm")?);
                if form == "bucketed" {
                    let first = cell["score_first"]
                        .as_u64()
                        .context("component first score")? as usize;
                    let vocab = actual.len() / rows;
                    logits.extend_from_slice(&actual[first * vocab..input.ids.len() * vocab]);
                } else {
                    logits.extend(actual);
                }
            }
            defects += media_component_distance(fixtures, frozen, name, form, "head_norm", &norms)?;
            if name == "street" && form == "bucketed" {
                let oracle = load_reference(
                    &fixtures.join("components/oracle/street-bucketed-head_norm.safetensors"),
                )?;
                let expected = reference(&oracle, "value")?.as_f32();
                let detected = !vision_distance(
                    &vec![0.0; expected.len()],
                    &expected,
                    &frozen["components"][name][form]["head_norm"],
                )?;
                ensure!(
                    detected,
                    "Runner FAIL fresh-head norm omission control undetected"
                );
                println!(
                    "PASS fresh_head_norm_control omitted_norm_detected=true zero_sink_initialized=true"
                );
            }
            let oracle = load_reference(&fixtures.join(format!(
                "components/oracle/{name}-{form}-head_logits.safetensors"
            )))?;
            let first = if form == "decode" {
                input.ids.len() - 17
            } else {
                cell["score_first"]
                    .as_u64()
                    .context("component first score")? as usize
            };
            let (pass, line, _) = model_metrics(
                &logits,
                &reference(&oracle, "value")?.as_f32(),
                &input.ids[first..],
                &frozen["components"][name][form]["head_logits"],
            )?;
            defects += usize::from(!pass);
            println!(
                "{} media_component {name}/{form}/head_logits {line}",
                if pass { "PASS" } else { "DEFECT" }
            );
        }
    }
    let street = features.get("street").context("component street missing")?;
    let winter = features.get("winter").context("component winter missing")?;
    ensure!(
        street.len() == winter.len(),
        "component image control layout differs"
    );
    let different = street
        .iter()
        .zip(winter)
        .any(|(a, b)| a.to_bits() != b.to_bits());
    defects += usize::from(!different);
    let separate: Vec<_> = street.iter().chain(winter).copied().collect();
    let isolated = vision_distance(
        features.get("pair").context("component pair missing")?,
        &separate,
        &frozen["components"]["pair"]["bucketed"]["features"],
    )?;
    defects += usize::from(!isolated);
    println!("media_prefix_images distinct={different} pair_isolation={isolated}");
    println!(
        "{} media_components cells=5 forms=2 layers=6 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn copy_media_defect_trace(
    defect: &mut crate::trace::Trace,
    trace: &crate::trace::Trace,
    mut names: Vec<String>,
    layers: usize,
    scoped: bool,
) -> Result<()> {
    if !scoped {
        names.extend(
            [
                ".embed",
                ".norm",
                ".debug.norm1",
                ".debug.norm2",
                ".debug.qkv_projected",
                ".debug.qkv_prepared",
                ".debug.mixer_out",
                ".debug.o_proj",
                ".debug.mlp_gate",
                ".debug.mlp_up",
                ".debug.mlp_product",
            ]
            .map(str::to_owned),
        );
        names.extend((0..layers).map(|layer| format!(".layer.{layer}")));
    }
    for key in names {
        defect.add(
            key.clone(),
            trace.shape(&key)?.to_vec(),
            trace.values(&key)?,
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn scoped_media_defect_capture_preserves_scored_features_cpu() -> Result<()> {
    let expected = [0.0f32, -0.0, 1.25, -7.0, 3.125, 0.00390625];
    let mut trace = crate::trace::Trace::default();
    trace.add("media_features".into(), vec![2, 3], expected.to_vec())?;
    let mut defect = crate::trace::Trace::default();
    copy_media_defect_trace(&mut defect, &trace, vec!["media_features".into()], 60, true)?;
    ensure!(
        defect.shape("media_features")? == [2, 3],
        "scored feature layout changed"
    );
    let actual = defect.values("media_features")?;
    ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "scored feature bits changed"
    );
    let mut full = crate::trace::Trace::default();
    ensure!(
        copy_media_defect_trace(&mut full, &trace, vec!["media_features".into()], 60, false)
            .is_err(),
        "full capture accepted missing decoder fields"
    );
    println!(
        "PASS scoped_media_defect_capture features_bits=0 full_capture_requires_decoder_fields=true GPU_calls=0"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn large_media_model_definition(
    dir: &std::path::Path,
    fixtures: &std::path::Path,
    settings: crate::backend::Settings,
    spec: &crate::model_spec::ModelSpec,
    metadata: &serde_json::Value,
    frozen: &serde_json::Value,
) -> Result<()> {
    let cells = metadata.as_object().context("large media metadata")?;
    let scoped = frozen["scope"]["prefix_layers"] == 6;
    ensure!(
        spec.hidden != 5376 || scoped,
        "31B media gate requires a six-layer plus long-cell freeze"
    );
    if scoped {
        ensure!(
            spec.hidden == 5376
                && spec.layers.len() == 60
                && frozen["scope"]["full_cells"] == serde_json::json!(["long"])
                && frozen["scope"]["head_input"] == "strict_layer59"
                && frozen["component_arms"]
                    .as_array()
                    .is_some_and(|arms| arms.len() == 6)
                && frozen["candidate_observations"] == 0,
            "invalid 31B media component scope"
        );
    }
    let capacity = 1536;
    let window = spec
        .layers
        .iter()
        .find_map(|layer| layer.sliding_window)
        .context("media window")? as usize;
    let global = spec
        .layers
        .iter()
        .position(|layer| layer.sliding_window.is_none())
        .context("media global layer")?;
    let mut inputs = BTreeMap::new();
    for (name, cell) in cells {
        inputs.insert(
            name.clone(),
            LargeMediaInput::read(
                &fixtures.join(format!("inputs/{name}-input.safetensors")),
                cell,
                640,
            )?,
        );
    }
    let mut reservation = LargeMediaInput {
        ids: Vec::new(),
        modalities: Vec::new(),
        pixels: Vec::new(),
        grids: Vec::new(),
        audio: Vec::new(),
    };
    for name in ["pair", "wide", "audio_pair"] {
        if let Some(input) = inputs.get(name) {
            reservation.ids.extend_from_slice(&input.ids);
            reservation.modalities.extend_from_slice(&input.modalities);
            reservation.pixels.extend_from_slice(&input.pixels);
            reservation.grids.extend_from_slice(&input.grids);
            reservation.audio.extend(input.audio.iter().cloned());
        }
    }
    let clips = reservation.clips();
    let mut engine = super::engine::Engine::load_multimodal(
        dir,
        0,
        capacity,
        Some(capacity),
        settings.clone(),
        &reservation.input(reservation.ids.len(), &clips),
    )?;
    println!(
        "GEMMA4_MEDIA_PLACEMENT {}",
        serde_json::to_string(
            engine
                .dense_placement()
                .context("media dense placement missing")?
        )?
    );
    let mut defects = if scoped {
        let defects = large_media_components(&mut engine, fixtures, metadata, frozen, &inputs)?;
        drop(engine);
        engine = super::engine::Engine::load_multimodal(
            dir,
            0,
            capacity,
            Some(capacity),
            settings.clone(),
            &reservation.input(reservation.ids.len(), &clips),
        )?;
        defects
    } else {
        0
    };
    let mut features = BTreeMap::new();
    for (name, input) in &inputs {
        if scoped && name != "long" {
            continue;
        }
        let audio = input.clips();
        let cell = &metadata[name];
        let bounds = &frozen["cells"][name];
        let oracle = load_reference(&fixtures.join(format!("oracle/{name}-packed.safetensors")))?;
        let first = usize::try_from(cell["score_first"].as_u64().context("media score first")?)?;
        let identities: Vec<_> = input
            .ids
            .iter()
            .zip(&input.modalities)
            .map(|(id, modality)| if matches!(modality, 1 | 3) { 0 } else { *id })
            .collect();
        engine.reset()?;
        let mut trace = crate::trace::Trace::default();
        engine.gemma_vision_trace(
            &input.input(input.ids.len(), &audio),
            &identities,
            &mut trace,
            scoped,
        )?;
        for (key, (_, expected)) in &oracle {
            if key != "logits" {
                let actual = trace.values(if key == "features" {
                    "media_features"
                } else {
                    key
                })?;
                let pass = vision_distance(&actual, &expected.as_f32(), &bounds[key])?;
                defects += usize::from(!pass);
                println!(
                    "{} media_stage {name} {key}",
                    if pass { "PASS" } else { "DEFECT" }
                );
                if key == "features" {
                    features.insert(name.clone(), actual);
                }
            }
        }
        let mut actual = Vec::new();
        for row in first..input.ids.len() {
            actual.extend(engine.gemma_all_logits(row)?);
        }
        let expected = oracle["logits"].1.as_f32();
        let (pass, line, _) =
            model_metrics(&actual, &expected, &input.ids[first..], &bounds["logits"])?;
        defects += usize::from(!pass);
        println!(
            "{} media_model {name} {line}",
            if pass { "PASS" } else { "DEFECT" }
        );
        if !pass {
            let runtime = std::path::PathBuf::from(
                std::env::var_os("FLYINGFISH_RUNTIME_DIR")
                    .context("FLYINGFISH_RUNTIME_DIR missing for media defect trace")?,
            );
            let mut defect = crate::trace::Trace::default();
            defect.set_device(&engine.device_info().name)?;
            let names: Vec<String> = oracle
                .keys()
                .filter(|key| key.as_str() != "logits")
                .map(|key| {
                    if key == "features" {
                        "media_features".into()
                    } else {
                        key.clone()
                    }
                })
                .collect();
            copy_media_defect_trace(&mut defect, &trace, names, spec.layers.len(), scoped)?;
            for (layer, label) in [(0, "sliding"), (global, "global")] {
                let geometry = spec.layers[layer]
                    .geometry
                    .context("media KV geometry missing")?;
                let rows = input
                    .ids
                    .len()
                    .min(if layer == 0 { window } else { capacity });
                let (k, v) = engine.gemma_kv_rows(layer, rows)?;
                let shape = vec![
                    rows,
                    geometry.kv_heads.unwrap_or(spec.kv_heads) as usize,
                    geometry.head_dim as usize,
                ];
                for (kind, values) in [("k", k), ("v", v)] {
                    defect.add(
                        format!("media.{label}.{kind}"),
                        shape.clone(),
                        values.into_iter().map(bf16::to_f32).collect(),
                    )?;
                }
            }
            defect.add(
                "media.logits".into(),
                vec![input.ids.len() - first, spec.vocab as usize],
                actual.iter().map(|value| value.to_f32()).collect(),
            )?;
            defect.save(&runtime.join(format!("media-{name}-defect.safetensors")))?;
        }
        let prompt = input.ids.len() - 16;
        let score = expected.len() - 17 * spec.vocab as usize;
        let mut eager = Vec::new();
        let mut eager_state = None;
        for graph in [false, true] {
            engine.reset()?;
            engine.prefill_multimodal(&input.input(prompt, &audio), None)?;
            let before = (
                engine.gemma_hidden_state()?,
                engine.gemma_kv_rows(0, prompt.min(window))?,
                engine.gemma_kv_rows(global, prompt)?,
                engine.gemma_position()?,
            );
            if graph {
                engine.capture()?;
                let restored = (
                    engine.gemma_hidden_state()?,
                    engine.gemma_kv_rows(0, prompt.min(window))?,
                    engine.gemma_kv_rows(global, prompt)?,
                    engine.gemma_position()?,
                ) == before;
                defects += usize::from(!restored);
                println!("media_capture_restored {name} equal={restored}");
            }
            let mut output: Vec<_> = engine
                .decode_logits()?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            for &token in &input.ids[prompt..] {
                engine.set_token(token)?;
                engine.decode(graph, None)?;
                output.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
            }
            let (pass, line, _) = model_metrics(
                &output,
                &expected[score..],
                &input.ids[prompt - 1..],
                &bounds["logits"],
            )?;
            defects += usize::from(!pass);
            println!(
                "{} media_decode {name} graph={graph} {line}",
                if pass { "PASS" } else { "DEFECT" }
            );
            let state = (
                engine.gemma_hidden_state()?,
                engine.gemma_kv_rows(0, input.ids.len().min(window))?,
                engine.gemma_kv_rows(global, input.ids.len())?,
                engine.gemma_position()?,
            );
            if graph {
                let bits = output.iter().zip(&eager).filter(|(a, b)| a != b).count();
                let equal = eager_state.as_ref() == Some(&state);
                defects += usize::from(bits != 0 || !equal);
                println!("media_graph {name} bits={bits} state_equal={equal}");
            } else {
                eager = output;
                eager_state = Some(state);
            }
        }
    }
    for (a, b) in [("street", "winter"), ("stew", "wizard")] {
        if let (Some(first), Some(second)) = (features.get(a), features.get(b)) {
            let oracle = load_reference(&fixtures.join(format!("oracle/{b}-packed.safetensors")))?;
            let expected = oracle["features"].1.as_f32();
            let common = first.len().min(second.len());
            let detected = !vision_distance(
                &first[..common],
                &expected[..common],
                &frozen["cells"][b]["features"],
            )?;
            defects += usize::from(!detected);
            println!("media_negative_control {a}/{b} detected={detected}");
        }
    }
    if !scoped {
        let mut separate = features.get("street").context("street features")?.clone();
        separate.extend_from_slice(features.get("winter").context("winter features")?);
        let isolated = vision_distance(
            features.get("pair").context("pair features")?,
            &separate,
            &frozen["cells"]["pair"]["features"],
        )?;
        defects += usize::from(!isolated);
        println!("media_pair_isolation pass={isolated}");
    }
    drop(engine);
    let mut engine = super::engine::Engine::load_multimodal(
        dir,
        0,
        capacity,
        Some(512),
        settings,
        &reservation.input(reservation.ids.len(), &clips),
    )?;
    for name in ["long", "pair"] {
        if scoped && name != "long" {
            continue;
        }
        let input = inputs.get(name).context("chunked media input missing")?;
        let audio = input.clips();
        engine.reset()?;
        engine.prefill_multimodal(&input.input(input.ids.len(), &audio), None)?;
        let actual = engine.decode_logits()?;
        let oracle = load_reference(&fixtures.join(format!("oracle/{name}-packed.safetensors")))?;
        let expected = oracle["logits"].1.as_f32();
        let pass = vision_distance(
            &actual,
            &expected[expected.len() - spec.vocab as usize..],
            &frozen["cells"][name]["logits"],
        )?;
        defects += usize::from(!pass);
        println!("media_chunk_control {name} chunk=512 final_logits_pass={pass}");
    }
    println!(
        "{} large_media_model_definition cells={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        if scoped { 1 } else { cells.len() }
    );
    ensure!(defects == 0, "large media candidate defects={defects}");
    Ok(())
}
