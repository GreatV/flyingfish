use super::*;
use anyhow::Context;
use safetensors::{Dtype, SafeTensors};
use std::{path::PathBuf, rc::Rc};

fn values(tensors: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    view_values(tensors.tensor(name)?, name, shape)
}

fn view_values(
    tensor: safetensors::tensor::TensorView<'_>,
    name: &str,
    shape: &[usize],
) -> Result<Vec<f32>> {
    ensure!(tensor.shape() == shape, "reference {name} shape mismatch");
    let result: Vec<_> = match tensor.dtype() {
        Dtype::BF16 => tensor
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32())
            .collect(),
        Dtype::F32 => tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect(),
        _ => anyhow::bail!("reference {name} is not BF16/FP32"),
    };
    ensure!(
        result.iter().all(|v| v.is_finite()),
        "nonfinite reference {name}"
    );
    Ok(result)
}

fn ids(tensors: &SafeTensors<'_>, name: &str, shape: &[usize]) -> Result<Vec<u32>> {
    let tensor = tensors.tensor(name)?;
    ensure!(
        tensor.dtype() == Dtype::I64 && tensor.shape() == shape,
        "reference {name} id layout mismatch"
    );
    tensor
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| u32::try_from(i64::from_le_bytes(*v)).context("id out of u32 range"))
        .collect()
}

fn native(device: &Device, path: &Path, name: &str, shape: &[usize]) -> Result<CudaSlice<bf16>> {
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(path)?;
    mapped.typed_headers()?;
    let shard = mapped
        .index
        .weight_map
        .get(name)
        .context("native tensor absent")?;
    let tensor = mapped.tensor_in_shard(shard, name)?;
    ensure!(
        tensor.dtype() == Dtype::BF16 && tensor.shape() == shape,
        "native {name} layout mismatch"
    );
    let data: Vec<_> = tensor
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
        .collect();
    ensure!(
        data.iter().all(|v| v.to_f32().is_finite()),
        "nonfinite native {name}"
    );
    device
        .stream
        .clone_htod(&data)
        .context("upload native draft tensor")
}

fn coefficient(config: &DraftConfig, context: usize, layers: usize, extra: u32) -> f64 {
    let h = config.hidden_size;
    let d = config.head_dim;
    let keys = context + config.block_size;
    let mut reductions = vec![config.capture_width(), h];
    for _ in 0..layers {
        reductions.extend([h, h, d, d, keys, keys, h, h, h, config.intermediate_size]);
    }
    // Per layer: input norm2, QKV1, Q/K norm2, RoPE3, probability1, PV1, O1, add1,
    // post norm2, gate/up1, SiLU1, product1, down1, add1.
    let rounds = 3 + 19 * layers as u32 + extra;
    let chain = crate::backend::cuda::bf16_chain_bound(rounds, &reductions);
    let norm = crate::backend::cuda::bf16_chain_bound(2 * layers as u32, &[h, d]);
    let silu =
        crate::backend::cuda::bf16_chain_bound(2 * layers as u32, &[h]) / std::f64::consts::E;
    let softmax = crate::backend::cuda::gamma(keys, 2f64.powi(-24)) * 0.5;
    chain + norm + silu + softmax
}

fn compare(
    name: &str,
    actual: &[f32],
    expected: (&[f32], &[f32]),
    coefficient: f64,
    width: usize,
) -> Result<usize> {
    let (reference, floor) = expected;
    ensure!(
        actual.len() == reference.len()
            && floor.len() == reference.len()
            && width > 0
            && reference.len().is_multiple_of(width),
        "{name} extent mismatch"
    );
    let (error, _) = crate::numerics::verify::max_abs_rmse(name, actual, reference)?;
    ensure!(
        floor.iter().all(|v| v.is_finite() && *v >= 0.0),
        "Runner FAIL {name}: non-finite floor"
    );
    let mut failures = 0;
    let mut maximum = 0f64;
    for ((actual, reference), floor) in actual
        .chunks_exact(width)
        .zip(reference.chunks_exact(width))
        .zip(floor.chunks_exact(width))
    {
        let rms =
            (reference.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / width as f64).sqrt();
        for ((a, b), f) in actual.iter().zip(reference).zip(floor) {
            let delta = (f64::from(*a) - f64::from(*b)).abs();
            let bound = coefficient * f64::from(*b).abs().max(rms) + f64::from(*f);
            failures += usize::from(delta > bound);
            maximum = maximum.max(if bound == 0.0 {
                if delta == 0.0 { 0.0 } else { f64::INFINITY }
            } else {
                delta / bound
            });
        }
    }
    println!(
        "T19_TENSOR name={name} max_abs={error} max_bound_ratio={maximum} coefficient={coefficient} violations={failures}"
    );
    Ok(failures)
}

fn confidence_bounds(
    c: &DraftConfig,
    path: &Path,
    reference: (&[f32], &[f32]),
    parents: &[u32],
    propagated: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (hidden, floor) = reference;
    ensure!(
        hidden.len() == c.block_size * c.hidden_size
            && floor.len() == c.block_size
            && parents.len() == c.block_size,
        "confidence reference extent mismatch"
    );
    ensure!(
        parents.iter().all(|p| (*p as usize) < c.vocab_size),
        "confidence parent outside vocabulary"
    );
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(path)?;
    mapped.typed_headers()?;
    let weight = view_values(
        mapped.tensor("confidence_head.proj.weight")?,
        "confidence_head.proj.weight",
        &[1, c.hidden_size + c.markov_rank],
    )?;
    let bias = view_values(
        mapped.tensor("confidence_head.proj.bias")?,
        "confidence_head.proj.bias",
        &[1],
    )?[0]
        .abs();
    let embedding_tensor = mapped.tensor("markov_head.markov_w1.weight")?;
    ensure!(
        embedding_tensor.dtype() == Dtype::BF16
            && embedding_tensor.shape() == [c.vocab_size, c.markov_rank],
        "confidence embedding layout mismatch"
    );
    let local = crate::backend::cuda::bf16_chain_bound(1, &[c.hidden_size + c.markov_rank]);
    let mut complete = Vec::new();
    let mut isolated = Vec::new();
    for (row, &parent) in parents.iter().enumerate() {
        let begin = parent as usize * c.markov_rank;
        let embedding: Vec<_> = embedding_tensor.data()[begin * 2..(begin + c.markov_rank) * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)).to_f32())
            .collect();
        let h_product: f64 = hidden[row * c.hidden_size..(row + 1) * c.hidden_size]
            .iter()
            .zip(&weight[..c.hidden_size])
            .map(|(v, w)| f64::from(*v).abs() * f64::from(*w).abs())
            .sum();
        let m_product: f64 = embedding
            .iter()
            .zip(&weight[c.hidden_size..])
            .map(|(v, w)| f64::from(*v).abs() * f64::from(*w).abs())
            .sum();
        let budget =
            0.25 * local * (h_product + m_product + f64::from(bias)) + f64::from(floor[row]);
        isolated.push(budget as f32);
        complete.push((budget + 0.25 * propagated * h_product) as f32);
    }
    Ok((complete, isolated))
}

fn staged_fixture(root: &Path, name: &str, shape: &[usize], dtype: &str) -> Result<Vec<u8>> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
    let entry = &manifest[name];
    ensure!(
        entry["dtype"] == dtype && entry["shape"] == serde_json::json!(shape),
        "staged fixture {name} layout"
    );
    let file = entry["file"].as_str().context("staged fixture filename")?;
    ensure!(
        Path::new(file)
            .file_name()
            .is_some_and(|name| name == std::ffi::OsStr::new(file)),
        "staged fixture filename escapes case"
    );
    let bytes = std::fs::read(root.join(file))?;
    ensure!(
        Some(bytes.len() as u64) == entry["bytes"].as_u64(),
        "staged fixture {name} byte extent"
    );
    Ok(bytes)
}

fn staged_bf16(root: &Path, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let raw = staged_fixture(root, name, shape, "torch.bfloat16")?;
    ensure!(raw.len() == shape.iter().product::<usize>() * 2);
    let values: Vec<_> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| bf16::from_bits(u16::from_le_bytes(*word)))
        .collect();
    ensure!(values.iter().all(|v| v.is_finite()), "nonfinite {name}");
    Ok(values)
}

fn staged_f64(path: &Path, cells: usize) -> Result<Vec<f64>> {
    let raw = std::fs::read(path)?;
    ensure!(raw.len() == cells * 8, "staged FP64 certificate extent");
    let result: Vec<_> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| f64::from_le_bytes(*word))
        .collect();
    ensure!(
        result.iter().all(|v| v.is_finite()),
        "nonfinite FP64 oracle"
    );
    Ok(result)
}

#[test]
#[ignore = "GPU lease; FF_DS41_MODEL and FF_MARKOV_FIXTURES with the frozen staged oracle"]
fn staged_native_heads_gpu() -> Result<()> {
    use crate::backend::cuda::contracts::view;
    use crate::backend::cuda::ops::linear::Bf16F32Plan;
    use crate::backend::cuda::testing::capture;
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
    let root = PathBuf::from(std::env::var("FF_MARKOV_FIXTURES")?);
    let oracle = root.join("head-oracle-r2");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(oracle.join("manifest.json"))?)?;
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("reference-tolerances-r2.json"))?)?;
    ensure!(
        manifest["candidate_seen"] == false
            && manifest["factor"] == 2
            && manifest["freeze"] == "reference-tolerances-r2.json"
            && frozen["candidate_seen"] == false
            && frozen["tolerances_frozen"] == true
            && frozen["factor"] == 2,
        "staged numerical contract is not frozen r2"
    );
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let ds = spec.deepseek_v41.as_ref().context("staged geometry")?;
    let (h, v, rank, rows) = (
        spec.hidden as usize,
        spec.vocab as usize,
        ds.dspark_markov_rank as usize,
        ds.dspark_block_size as usize,
    );
    ensure!(
        (h, v, rank, rows) == (5120, 129280, 256, 5),
        "staged head production geometry"
    );
    let cases = manifest["fixtures"].as_array().context("head fixtures")?;
    ensure!(cases.len() == 20, "staged head fixture count");
    for (name, width, columns) in [
        ("base_head", h, v),
        ("markov_head", rank, v),
        ("confidence", h + rank, 1),
    ] {
        ensure!(
            manifest["linear"][name]["rows"] == 100
                && manifest["linear"][name]["columns"] == columns
                && manifest["linear"][name]["width"] == width
                && frozen["linear_certificates"][name]["width"] == width,
            "staged {name} certificate geometry"
        );
    }
    let read_certificate = |name: &str, kind: &str, columns| {
        staged_f64(&oracle.join(format!("{name}.{kind}.f64")), 100 * columns)
    };
    let base_exact = read_certificate("base_head", "exact", v)?;
    let base_bound = read_certificate("base_head", "bound", v)?;
    let markov_exact = read_certificate("markov_head", "exact", v)?;
    let markov_bound = read_certificate("markov_head", "bound", v)?;
    let confidence_exact = read_certificate("confidence", "exact", 1)?;
    let confidence_bound = read_certificate("confidence", "bound", 1)?;
    ensure!(
        base_bound
            .iter()
            .chain(&markov_bound)
            .chain(&confidence_bound)
            .all(|v| *v >= 0.0),
        "negative staged arithmetic bound"
    );
    let d = Device::new(0)?;
    let s = &d.stream;
    let head = native(&d, &model, "head.weight", &[v, h])?;
    let embedding = native(&d, &model, "mtp.2.markov_head.embed.weight", &[v, rank])?;
    let markov = native(&d, &model, "mtp.2.markov_head.head.weight", &[v, rank])?;
    let confidence = native(
        &d,
        &model,
        "mtp.2.confidence_head.proj.weight",
        &[1, h + rank],
    )?;
    let module = crate::backend::cuda::cubin::module(&d.ctx, "markov")?;
    let sum = module.load_function("sum_argmax_f32")?;
    let old_sum = module.load_function("sum_argmax")?;
    let dot = module.load_function("concat_dot")?;
    d.finish_upload()?;
    let mut defects = 0usize;
    let mut projections = 0usize;
    let mut graph_cases = 0usize;
    let mut control = 0usize;
    let mut min_margin = f32::INFINITY;
    let mut check = |name: &str, actual: &[f32], exact: &[f64], bound: &[f64]| -> Result<()> {
        ensure!(
            actual.len() == exact.len() && actual.len() == bound.len(),
            "{name} certificate layout"
        );
        ensure!(actual.iter().all(|v| v.is_finite()), "nonfinite {name}");
        let violations = actual
            .iter()
            .zip(exact.iter().zip(bound))
            .filter(|(a, (e, b))| (f64::from(**a) - **e).abs() > **b)
            .count();
        defects += violations;
        println!(
            "STAGED_HEAD name={name} cells={} violations={violations}",
            actual.len()
        );
        Ok(())
    };
    let mut bit_defects = 0usize;
    for (case_index, case) in cases.iter().enumerate() {
        let folder = case["folder"].as_str().context("head case folder")?;
        let case_root = root.join(folder);
        ensure!(
            case_root.canonicalize()?.starts_with(root.canonicalize()?),
            "head case outside fixture root"
        );
        let start = case["row_start"].as_u64().context("head row start")? as usize;
        ensure!(start == case_index * rows && case["rows"] == rows);
        let x = s.clone_htod(&staged_bf16(&case_root, "final_norm.0", &[1, rows, h])?)?;
        let hidden = s.clone_htod(&staged_bf16(
            &case_root,
            "stage2.collapse.2",
            &[1, rows, h],
        )?)?;
        let mut parents = Vec::with_capacity(rows * rank);
        for row in 0..rows {
            parents.extend(staged_bf16(
                &case_root,
                &format!("markov.{row}.1"),
                &[1, rank],
            )?);
        }
        let parent_embeddings = s.clone_htod(&parents)?;
        let raw_ids = staged_fixture(&case_root, "output.0.0", &[1, rows + 1], "torch.int64")?;
        ensure!(raw_ids.len() == (rows + 1) * 8);
        let ids = raw_ids
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| u32::try_from(i64::from_le_bytes(*word)).context("head id out of u32"))
            .collect::<Result<Vec<_>>>()?;
        ensure!(ids.iter().all(|id| (*id as usize) < v), "head parent id");
        let ids = s.clone_htod(&ids)?;
        let mut base = s.clone_htod(&vec![123.0f32; rows * v + 16])?;
        let mut biases = s.clone_htod(&vec![123.0f32; rows * v + 16])?;
        let mut combined = s.alloc_zeros::<f32>(rows * v)?;
        let mut tokens = s.alloc_zeros::<u32>(rows)?;
        let mut confidences = s.alloc_zeros::<f32>(rows)?;
        let mut plans = Vec::new();
        for (name, inputs, weights, width, output, exact, bound) in [
            ("base", &x, &head, h, &base, &base_exact, &base_bound),
            (
                "markov",
                &parent_embeddings,
                &markov,
                rank,
                &biases,
                &markov_exact,
                &markov_bound,
            ),
        ] {
            for m in [rows, 1] {
                for row in (0..rows).step_by(m) {
                    let plan = Bf16F32Plan::new(
                        &d.ctx,
                        view(
                            inputs,
                            s,
                            row * width,
                            [m as u32, width as u32],
                            [width as u64, 1],
                        )?,
                        view(weights, s, 0, [v as u32, width as u32], [width as u64, 1])?,
                        view(output, s, row * v, [m as u32, v as u32], [v as u64, 1])?,
                    )?;
                    plan.run(s)?;
                    let actual = s.clone_dtoh(&output.slice(row * v..(row + m) * v))?;
                    let range = (start + row) * v..(start + row + m) * v;
                    check(name, &actual, &exact[range.clone()], &bound[range])?;
                    projections += 1;
                    if m == rows {
                        plans.push(plan);
                    }
                }
            }
            bit_defects += s
                .clone_dtoh(&output.slice(rows * v..))?
                .iter()
                .filter(|v| **v != 123.0)
                .count();
        }
        let mut proposal_fault = s.alloc_zeros::<u32>(1)?;
        let mut run_heads = |combined: &mut CudaSlice<f32>,
                             tokens: &mut CudaSlice<u32>,
                             confidences: &mut CudaSlice<f32>|
         -> Result<()> {
            for row in 0..rows {
                unsafe {
                    s.launch_builder(&sum)
                        .arg(&base.slice(row * v..(row + 1) * v))
                        .arg(&biases.slice(row * v..(row + 1) * v))
                        .arg(&mut combined.slice_mut(row * v..(row + 1) * v))
                        .arg(&mut tokens.slice_mut(row..row + 1))
                        .arg(&(v as i32))
                        .arg(&mut proposal_fault)
                        .arg(&(row as u32))
                        .launch(grid(1, 1024))?;
                }
            }
            unsafe {
                s.launch_builder(&dot)
                    .arg(&hidden)
                    .arg(&embedding)
                    .arg(&ids.slice(..1))
                    .arg(&ids.slice(1..))
                    .arg(&confidence)
                    .arg(&mut *confidences)
                    .arg(&(rows as i32))
                    .arg(&(h as i32))
                    .arg(&(rank as i32))
                    .arg(&(v as i32))
                    .arg(&proposal_fault)
                    .launch(grid(rows, 256))?;
            }
            Ok(())
        };
        run_heads(&mut combined, &mut tokens, &mut confidences)?;
        let scores = s.clone_dtoh(&combined)?;
        let eager_confidence = s.clone_dtoh(&confidences)?;
        check(
            "confidence",
            &eager_confidence,
            &confidence_exact[start..start + rows],
            &confidence_bound[start..start + rows],
        )?;
        let actual_tokens = s.clone_dtoh(&tokens)?;
        let base_values = s.clone_dtoh(&base.slice(..rows * v))?;
        let bias_values = s.clone_dtoh(&biases.slice(..rows * v))?;
        for (row, &actual_token) in actual_tokens.iter().enumerate() {
            let mut top = [(f32::NEG_INFINITY, u32::MAX); 2];
            for token in 0..v {
                let index = row * v + token;
                let expected = base_values[index] + bias_values[index];
                bit_defects += usize::from(scores[index].to_bits() != expected.to_bits());
                if let Some(slot) = top.iter().position(|&(score, id)| {
                    expected > score || (expected == score && (token as u32) < id)
                }) {
                    top[slot..].rotate_right(1);
                    top[slot] = (expected, token as u32);
                }
            }
            bit_defects += usize::from(actual_token != top[0].1);
            min_margin = min_margin.min(top[0].0 - top[1].0);
        }
        if case_index == 0 || case_index + 1 == cases.len() {
            let graph = capture(s, || {
                for plan in &plans {
                    plan.run(s)?;
                }
                run_heads(&mut combined, &mut tokens, &mut confidences)
            })
            .context("staged head graph capture")?;
            let poison = vec![f32::NAN; rows * v];
            s.memcpy_htod(&poison, &mut base.slice_mut(..rows * v))?;
            s.memcpy_htod(&poison, &mut biases.slice_mut(..rows * v))?;
            s.memcpy_htod(&poison, &mut combined)?;
            s.memcpy_htod(&vec![f32::NAN; rows], &mut confidences)?;
            s.memcpy_htod(&vec![u32::MAX; rows], &mut tokens)?;
            graph.launch()?;
            let replay = s.clone_dtoh(&combined)?;
            let graph_confidence = s.clone_dtoh(&confidences)?;
            ensure!(
                replay
                    .iter()
                    .chain(&graph_confidence)
                    .all(|v| v.is_finite()),
                "nonfinite staged graph output"
            );
            bit_defects += replay
                .iter()
                .zip(&scores)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            bit_defects += graph_confidence
                .iter()
                .zip(&eager_confidence)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            bit_defects += usize::from(s.clone_dtoh(&tokens)? != actual_tokens);
            graph_cases += 1;
        }
        if case_index == 0 {
            let rounded_base = s.clone_htod(
                &base_values[..v]
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )?;
            let rounded_bias = s.clone_htod(
                &bias_values[..v]
                    .iter()
                    .copied()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>(),
            )?;
            unsafe {
                s.launch_builder(&old_sum)
                    .arg(&rounded_base)
                    .arg(&rounded_bias)
                    .arg(&mut combined.slice_mut(..v))
                    .arg(&mut tokens.slice_mut(..1))
                    .arg(&(v as i32))
                    .arg(&1i32)
                    .launch(grid(1, 1024))?;
            }
            control = s
                .clone_dtoh(&combined.slice(..v))?
                .iter()
                .zip(&scores[..v])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(control > 0, "premature BF16 score control escaped");
        }
    }
    println!(
        "STAGED_NATIVE_HEADS cases={} projections={projections} graph_cases={graph_cases} full_vocabulary={v} min_argmax_margin={min_margin} premature_bf16_control={control} numerical_defects={defects} bit_defects={bit_defects}",
        cases.len()
    );
    ensure!(
        defects == 0 && bit_defects == 0,
        "staged native head DEFECT"
    );
    println!(
        "PASS STAGED_NATIVE_HEADS cases={} projections={projections} graph_cases={graph_cases} full_vocabulary={v} premature_bf16_detected=true",
        cases.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and native target/draft, T14 fixtures and frozen reference floors"]
fn fixture_forward_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let draft_path = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
    let reference = PathBuf::from(std::env::var("FF_MARKOV_FIXTURES")?);
    let floor_manifest = PathBuf::from(std::env::var("FF_MINICPM_TOLERANCES")?);
    let floor_root = floor_manifest
        .parent()
        .context("floor manifest parent missing")?;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&floor_manifest)?)?;
    ensure!(
        manifest["candidate_executed"] == false,
        "reference floors were not frozen before the candidate"
    );
    let config = crate::model_spec::ModelSpec::read(&target)?.config();
    let c = DraftConfig::read(&draft_path, &config)?;
    ensure!(
        c.block_size == 15 && c.hidden_size == 2048 && c.head_dim == 256,
        "T14 native draft geometry required"
    );
    let names = ["math-block-0", "code-block-0", "general-block-0"];
    let mut context_max = 0;
    let mut confidence_limits = std::collections::BTreeMap::new();
    for name in names {
        let data = std::fs::read(reference.join(format!("{name}.safetensors")))?;
        let tensors = SafeTensors::deserialize(&data)?;
        let shape = tensors.tensor("target_taps")?.shape().to_vec();
        ensure!(
            shape.len() == 4
                && shape[0] == 1
                && shape[2] == c.target_layer_ids.len()
                && shape[3] == c.hidden_size,
            "T14 tap layout mismatch"
        );
        context_max = context_max.max(shape[1]);
        for depth in 0..=c.num_hidden_layers {
            println!(
                "T19_FROZEN_BOUND fixture={name} layers={depth} coefficient={} context={} block={}",
                coefficient(&c, shape[1], depth, 0),
                shape[1],
                c.block_size
            );
        }
        let floor_data = std::fs::read(floor_root.join(format!("{name}-floor.safetensors")))?;
        let floor = SafeTensors::deserialize(&floor_data)?;
        let b = c.block_size;
        let h = c.hidden_size;
        let block_ids = ids(&tensors, "draft_input_ids", &[1, b])?;
        let proposals = ids(&tensors, "proposals_tensor", &[b])?;
        let parents: Vec<_> = std::iter::once(block_ids[0])
            .chain(proposals.into_iter().take(b - 1))
            .collect();
        let limits = confidence_bounds(
            &c,
            &draft_path,
            (
                &values(&tensors, "draft_norm_hidden", &[1, b, h])?,
                &values(&floor, "confidence_c_k", &[b])?,
            ),
            &parents,
            coefficient(&c, shape[1], c.num_hidden_layers, 2),
        )?;
        println!(
            "T19_CONFIDENCE_BOUND fixture={name} sigmoid_lipschitz=0.25 full_max={} isolated_max={}",
            limits.0.iter().copied().fold(0.0f32, f32::max),
            limits.1.iter().copied().fold(0.0f32, f32::max)
        );
        confidence_limits.insert(name, limits);
    }
    let capacity = context_max
        .checked_add(c.block_size)
        .context("draft fixture capacity overflow")?
        .next_multiple_of(32);
    let rows = context_max.max(c.block_size + 1);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    std::fs::create_dir_all(&runtime)?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
        true,
        "T19 frozen native fixture calibration".into(),
    ));
    let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
    let mut draft = Dense::new(
        &draft_path,
        &device,
        &config,
        capacity,
        rows,
        &mut blas,
        crate::backend::cuda::ops::markov::ScoreRounding::F32,
    )?;
    draft.grow(rows)?;
    let embedding = native(
        &device,
        &target,
        "model.language_model.embed_tokens.weight",
        &[c.vocab_size, c.hidden_size],
    )?;
    let head = native(
        &device,
        &target,
        "lm_head.weight",
        &[c.vocab_size, c.hidden_size],
    )?;
    let profile = crate::backend::cuda::calibrate::closure::Profile::draft(
        &draft.config,
        capacity,
        rows,
        &target,
        &draft_path,
    )?;
    draft.prepare_linears(&head, &mut blas, &profile, true)?;
    draft.prepare_linears(&head, &mut blas, &profile, false)?;
    draft.setup_attention(&device, &ops, &config, &runtime, &closure)?;
    draft.setup_markov(&device, &ops, &runtime, &closure)?;
    let s = &device.stream;
    let mut defects = 0;
    let mut rejected_control = 0;
    let mut graph_replays = 0;
    let mut native_requests = 0;
    let mut reclassified_cells = 0;
    for name in names {
        let data = std::fs::read(reference.join(format!("{name}.safetensors")))?;
        let tensors = SafeTensors::deserialize(&data)?;
        let floor_data = std::fs::read(floor_root.join(format!("{name}-floor.safetensors")))?;
        let floors = SafeTensors::deserialize(&floor_data)?;
        let context = tensors.tensor("target_taps")?.shape()[1];
        let h = c.hidden_size;
        let b = c.block_size;
        let v = c.vocab_size;
        let block_ids = ids(&tensors, "draft_input_ids", &[1, b])?;
        let positions = ids(&tensors, "draft_position_ids", &[1, b])?;
        let ctx_positions = ids(&tensors, "ctx_position_ids", &[1, context])?;
        ensure!(
            positions
                .iter()
                .enumerate()
                .all(|(i, p)| *p as usize == context + i)
                && ctx_positions
                    .iter()
                    .enumerate()
                    .all(|(i, p)| *p as usize == i),
            "T14 frozen absolute positions changed"
        );
        ensure!(
            block_ids[1..].iter().all(|id| *id == c.mask_token_id),
            "T14 mask layout changed"
        );
        let expected_ids = ids(&tensors, "proposals_tensor", &[b])?;
        let expected_hidden = values(&tensors, "draft_norm_hidden", &[1, b, h])?;
        let expected_confidence = values(&tensors, "confidence_c_k", &[b])?;
        let final_coefficient = coefficient(&c, context, c.num_hidden_layers, 2);
        let (confidence_budget, isolated_budget) = confidence_limits
            .get(name)
            .context("confidence budget absent")?;
        let mut taps: Vec<_> = values(&tensors, "target_taps", &[1, context, 5, h])?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        taps.resize(rows * c.capture_width(), bf16::ZERO);
        let taps = s.clone_htod(&taps)?;
        draft.position_shift = 0;
        draft.reset_setup()?;
        let poison = vec![bf16::from_f32(-17.0); capacity * c.kv_dim()];
        for cache in &mut draft.kv {
            s.memcpy_htod(&poison, &mut cache.k)?;
            s.memcpy_htod(&poison, &mut cache.v)?;
        }
        let mut trace = Trace::default();
        let bound_plans = blas.fixed_plan_count();
        draft.inject(
            &taps,
            context,
            0,
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            Some((&mut trace, "context")),
        )?;
        ensure!(
            blas.fixed_plan_count() == bound_plans,
            "draft context injection created a plan after setup"
        );
        let proposals = draft.propose(
            block_ids[0],
            context,
            (&embedding, &head),
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            Some((&mut trace, "draft")),
            Some(&expected_ids),
        )?;
        let mut fixture_defects = 0;
        for (point, key, coef) in [
            (
                "context.c_projected",
                "h_ctx_pre_norm",
                crate::backend::cuda::bf16_chain_bound(1, &[c.capture_width()]),
            ),
            (
                "context.c_committed",
                "h_ctx",
                coefficient(&c, context, 0, 0),
            ),
        ] {
            fixture_defects += compare(
                &format!("{name}.{point}"),
                &trace.values(point)?,
                (
                    &values(&tensors, key, &[1, context, h])?,
                    &values(&floors, key, &[1, context, h])?,
                ),
                coef,
                h,
            )?;
        }
        for layer in 0..c.num_hidden_layers {
            let key = format!("draft_layer_{layer}");
            fixture_defects += compare(
                &format!("{name}.{key}"),
                &trace.values(&format!("draft.layer.{layer}"))?,
                (
                    &values(&tensors, &key, &[1, b, h])?,
                    &values(&floors, &key, &[1, b, h])?,
                ),
                coefficient(&c, context, layer + 1, 0),
                h,
            )?;
        }
        fixture_defects += compare(
            &format!("{name}.final_norm"),
            &trace.values("draft.H")?,
            (
                &expected_hidden,
                &values(&floors, "draft_norm_hidden", &[1, b, h])?,
            ),
            final_coefficient,
            h,
        )?;
        for row in [0, b - 1] {
            for (point, key, coef) in [
                (
                    "draft.B",
                    format!("u_logits_k{row}"),
                    coefficient(&c, context, c.num_hidden_layers, 3),
                ),
                (
                    "draft.M",
                    format!("b_logits_k{row}"),
                    crate::backend::cuda::bf16_chain_bound(1, &[c.markov_rank]),
                ),
                (
                    "draft.s",
                    format!("combined_logits_k{row}"),
                    coefficient(&c, context, c.num_hidden_layers, 3)
                        + crate::backend::cuda::bf16_chain_bound(1, &[c.markov_rank])
                        + crate::backend::cuda::gamma(1, 2f64.powi(-24)),
                ),
            ] {
                let actual = trace.values(point)?;
                fixture_defects += compare(
                    &format!("{name}.{key}"),
                    &actual[row * v..(row + 1) * v],
                    (
                        &values(&tensors, &key, &[v])?,
                        &values(&floors, &key, &[v])?,
                    ),
                    coef,
                    v,
                )?;
            }
        }
        let confidence = trace.values("draft.conf")?;
        ensure!(
            confidence.iter().all(|p| (0.0..=1.0).contains(p)),
            "nonfinite/out-of-range confidence"
        );
        fixture_defects += compare(
            &format!("{name}.confidence"),
            &confidence,
            (&expected_confidence, confidence_budget),
            0.0,
            b,
        )?;
        let supplied: Vec<_> = expected_hidden
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect();
        s.memcpy_htod(&supplied, &mut draft.n)?;
        unsafe {
            s.launch_builder(&draft.concat_dot_sigmoid)
                .arg(&draft.n)
                .arg(&draft.weights.w1)
                .arg(&draft.ids)
                .arg(&draft.forced_tokens)
                .arg(&draft.weights.confidence)
                .arg(&draft.weights.confidence_bias)
                .arg(&mut draft.confidence_values)
                .arg(&(b as i32))
                .arg(&(h as i32))
                .arg(&(c.markov_rank as i32))
                .arg(&(v as i32))
                .launch(grid(b, 256))?;
        }
        fixture_defects += compare(
            &format!("{name}.confidence_isolated"),
            &s.clone_dtoh(&draft.confidence_values)?,
            (&expected_confidence, isolated_budget),
            0.0,
            b,
        )?;
        let top = values(&tensors, "combined_top32_vals", &[b, 32])?;
        let top_floor = values(&floors, "combined_top32_vals", &[b, 32])?;
        let top_ids = ids(&tensors, "combined_top32_ids", &[b, 32])?;
        let qualified: Vec<_> = (0..b)
            .map(|r| top[r * 32] - top[r * 32 + 1] > top_floor[r * 32] + top_floor[r * 32 + 1])
            .collect();
        let winner_valid = |row: usize, token: u32| -> Result<bool> {
            if qualified[row] {
                return Ok(token == expected_ids[row]);
            }
            let lo = row * 32;
            let lower = top[lo] - top_floor[lo];
            ensure!(
                top[lo + 31] + top_floor[lo + 31] < lower,
                "ambiguity interval exceeds stored top32"
            );
            Ok(top_ids[lo..lo + 32]
                .iter()
                .position(|id| *id == token)
                .is_some_and(|index| top[lo + index] + top_floor[lo + index] >= lower))
        };
        let mut teacher_id_defects = 0;
        for (row, actual) in proposals.iter().enumerate() {
            teacher_id_defects += usize::from(!winner_valid(row, *actual)?);
        }
        fixture_defects += teacher_id_defects;
        let scores = trace.values("draft.s")?;
        let mut actual_top = Vec::with_capacity(b * 32);
        for row in scores.chunks_exact(v) {
            let mut sorted = row.to_vec();
            sorted.select_nth_unstable_by(31, |a, b| b.total_cmp(a));
            sorted[..32].sort_unstable_by(|a, b| b.total_cmp(a));
            actual_top.extend_from_slice(&sorted[..32]);
        }
        fixture_defects += compare(
            &format!("{name}.combined_top32_vals"),
            &actual_top,
            (&top, &top_floor),
            coefficient(&c, context, c.num_hidden_layers, 3)
                + crate::backend::cuda::bf16_chain_bound(1, &[c.markov_rank])
                + crate::backend::cuda::gamma(1, 2f64.powi(-24)),
            32,
        )?;
        for (row, (actual, expected)) in proposals.iter().zip(&expected_ids).enumerate() {
            if actual != expected {
                let reference_actual = top_ids[row * 32..(row + 1) * 32]
                    .iter()
                    .position(|id| id == actual)
                    .map(|index| top[row * 32 + index]);
                println!(
                    "T19_PROPOSAL_RAW fixture={name} row={row} expected={expected} actual={actual} candidate_expected={} candidate_actual={} reference_expected={} reference_actual={reference_actual:?} reference_margin={} detection_threshold={} qualified={} winner_valid={}",
                    scores[row * v + *expected as usize],
                    scores[row * v + *actual as usize],
                    top[row * 32],
                    top[row * 32] - top[row * 32 + 1],
                    top_floor[row * 32] + top_floor[row * 32 + 1],
                    qualified[row],
                    winner_valid(row, *actual)?,
                );
            }
        }
        let margin = (0..b)
            .map(|r| top[r * 32] - top[r * 32 + 1])
            .fold(f32::INFINITY, f32::min);
        println!(
            "T19_TEACHER fixture={name} proposal_mismatches={} min_top12_margin={margin} defects={fixture_defects}",
            proposals
                .iter()
                .zip(&expected_ids)
                .filter(|(a, b)| a != b)
                .count()
        );
        defects += fixture_defects;

        draft.reset_setup()?;
        draft.inject(
            &taps,
            context,
            0,
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            None,
        )?;
        let free = draft.propose(
            block_ids[0],
            context,
            (&embedding, &head),
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            None,
            None,
        )?;
        let first_ambiguity = qualified.iter().position(|valid| !valid);
        let mut free_id_defects = 0;
        for (row, actual) in free.iter().enumerate() {
            if first_ambiguity.is_none_or(|first| row <= first) {
                free_id_defects += usize::from(!winner_valid(row, *actual)?);
            }
        }
        defects += free_id_defects;
        let mut expected_bits = Vec::new();
        draft.state_bits(context, b, &mut expected_bits)?;
        let anchor = s.clone_htod(&[block_ids[0]])?;
        let prefix = s.clone_htod(&[context as i32])?;
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        let launched = draft.propose_device(
            &anchor,
            &prefix,
            context,
            (&embedding, &head),
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
        );
        let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
            s.clone(),
            cudarc::driver::sys::CUgraphInstantiate_flags(0),
        );
        launched?;
        let graph = captured?.context("empty draft graph")?;
        for _ in 0..2 {
            graph.launch()?;
            s.synchronize()?;
            let mut actual = Vec::new();
            draft.state_bits(context, b, &mut actual)?;
            defects += usize::from(actual != expected_bits);
            graph_replays += 1;
        }
        drop(graph);
        let requests: Vec<_> = (0..b)
            .map(|row| {
                (
                    row as u8,
                    if row == 0 {
                        block_ids[0]
                    } else {
                        expected_ids[row - 1]
                    },
                )
            })
            .collect();
        let first = draft.distributions_batch(&requests)?;
        let mut native_exact_defects = 0;
        for (row, actual) in first.iter().enumerate() {
            native_exact_defects += usize::from(actual.tokens[0] != proposals[row]);
            native_exact_defects += usize::from(!winner_valid(row, actual.tokens[0])?);
        }
        defects += native_exact_defects;
        let raw_teacher = proposals
            .iter()
            .zip(&expected_ids)
            .filter(|(a, b)| a != b)
            .count();
        let raw_free = free
            .iter()
            .zip(&expected_ids)
            .filter(|(a, b)| a != b)
            .count();
        let raw_native = first
            .iter()
            .zip(&expected_ids)
            .filter(|(a, b)| a.tokens[0] != **b)
            .count();
        let reclassified = usize::from(raw_teacher > 0 && teacher_id_defects == 0)
            + usize::from(raw_free > 0 && free_id_defects == 0)
            + usize::from(raw_native > 0 && native_exact_defects == 0);
        reclassified_cells += reclassified;
        println!(
            "T19_ID_CORRECTION fixture={name} raw_teacher={raw_teacher} raw_free={raw_free} raw_native_reference={raw_native} qualified_rows={} ambiguous_rows={} first_ambiguity={first_ambiguity:?} teacher_id_defects={teacher_id_defects} free_id_defects={free_id_defects} native_same_input_exact_defects={native_exact_defects} reclassified_scored_cells={reclassified}",
            qualified.iter().filter(|v| **v).count(),
            qualified.iter().filter(|v| !**v).count()
        );
        native_requests += requests.len();
        if name == names[0] {
            let maximum = s
                .clone_dtoh(&draft.weights.w2)?
                .iter()
                .map(|v| v.to_f32().abs())
                .fold(0.0f32, f32::max);
            let parent = block_ids[0] as usize;
            let embedding = s.clone_dtoh(
                &draft
                    .weights
                    .w1
                    .slice(parent * c.markov_rank..(parent + 1) * c.markov_rank),
            )?;
            let magnitude: f32 = embedding.iter().map(|v| v.to_f32().abs()).sum::<f32>() * maximum;
            let mut base = vec![bf16::ZERO; v];
            base[v - 1] = bf16::from_f32(2.0 * magnitude + 1.0);
            s.memcpy_htod(&base, &mut draft.base.slice_mut((b - 1) * v..b * v))?;
            let tail = draft.distributions_batch(&[((b - 1) as u8, block_ids[0])])?;
            defects += usize::from(tail[0].tokens[0] as usize != v - 1);
            native_requests += 1;
            println!(
                "T19_VOCAB_TAIL vocab={v} row={} expected={} actual={} defects={defects}",
                b - 1,
                v - 1,
                tail[0].tokens[0]
            );
        }

        draft.position_shift = 257;
        draft.reset_setup()?;
        draft.inject(
            &taps,
            context,
            0,
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            None,
        )?;
        let mut wrong = Trace::default();
        draft.propose(
            block_ids[0],
            context,
            (&embedding, &head),
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            Some((&mut wrong, "draft")),
            Some(&expected_ids),
        )?;
        let mut rejected = 0;
        for layer in 0..c.num_hidden_layers {
            let key = format!("draft_layer_{layer}");
            rejected += compare(
                &format!("{name}.wrong_position.{key}"),
                &wrong.values(&format!("draft.layer.{layer}"))?,
                (
                    &values(&tensors, &key, &[1, b, h])?,
                    &values(&floors, &key, &[1, b, h])?,
                ),
                coefficient(&c, context, layer + 1, 0),
                h,
            )?;
        }
        for row in [0, b - 1] {
            let key = format!("combined_logits_k{row}");
            let actual = wrong.values("draft.s")?;
            rejected += compare(
                &format!("{name}.wrong_position.{key}"),
                &actual[row * v..(row + 1) * v],
                (
                    &values(&tensors, &key, &[v])?,
                    &values(&floors, &key, &[v])?,
                ),
                coefficient(&c, context, c.num_hidden_layers, 3)
                    + crate::backend::cuda::bf16_chain_bound(1, &[c.markov_rank]),
                v,
            )?;
        }
        rejected_control += usize::from(rejected > 0);
        defects += usize::from(rejected == 0);
        println!(
            "T19_FIXTURE fixture={name} free_proposal_mismatches={} wrong_position_violations={rejected} defects={defects}",
            free.iter()
                .zip(&expected_ids)
                .filter(|(a, b)| a != b)
                .count()
        );
    }
    println!(
        "T19_DRAFT fixtures=3 graph_replays={graph_replays} native_markov_requests={native_requests} wrong_position_rejected={rejected_control} reclassified_scored_cells={reclassified_cells} defects={defects} {}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "T19 draft has {defects} finite defects");
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn draft_qknorm_rope_kv_overflow_faults_on_sm75_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = crate::test_support::TempDir::new("ff-draft-qknorm-fault")?;
    let (h, f, heads, kv_heads, dim, vocab, rank, layers, block_size) =
        (2048usize, 256, 16, 2, 128, 256, 256, 5, 2);
    let kv = kv_heads * dim;
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&serde_json::json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3DSparkModel"],
            "dtype": "bfloat16",
            "hidden_size": h,
            "intermediate_size": f,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": dim,
            "vocab_size": vocab,
            "draft_vocab_size": vocab,
            "rms_norm_eps": 1e-6,
            "block_size": block_size,
            "mask_token_id": 0,
            "target_layer_ids": [0, 1, 2, 3, 4],
            "num_target_layers": layers,
            "markov_rank": rank,
            "markov_head_type": "vanilla",
            "projector_type": "dspark",
            "rope_parameters": {
                "rope_theta": 1_000_000.0,
                "rope_type": "default",
                "rope_dim": dim
            }
        }))?,
    )?;
    let zeros = vec![0u8; 5 * h * h * 2];
    let mut tensor_specs: Vec<(String, Vec<usize>)> = vec![
        ("fc.weight".into(), vec![h, 5 * h]),
        ("hidden_norm.weight".into(), vec![h]),
        ("norm.weight".into(), vec![h]),
        ("markov_head.markov_w1.weight".into(), vec![vocab, rank]),
        ("markov_head.markov_w2.weight".into(), vec![vocab, rank]),
        ("confidence_head.proj.weight".into(), vec![1, h + rank]),
        ("confidence_head.proj.bias".into(), vec![1]),
    ];
    for i in 0..layers {
        let p = format!("layers.{i}");
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.o_proj.weight", vec![h, h]),
            ("mlp.down_proj.weight", vec![h, f]),
            ("self_attn.q_norm.weight", vec![dim]),
            ("self_attn.k_norm.weight", vec![dim]),
            ("self_attn.q_proj.weight", vec![h, h]),
            ("self_attn.k_proj.weight", vec![kv, h]),
            ("self_attn.v_proj.weight", vec![kv, h]),
            ("mlp.gate_proj.weight", vec![f, h]),
            ("mlp.up_proj.weight", vec![f, h]),
        ] {
            tensor_specs.push((format!("{p}.{suffix}"), shape));
        }
    }
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = tensor_specs
        .iter()
        .map(|(name, shape)| -> Result<_> {
            let bytes = shape.iter().product::<usize>() * 2;
            Ok((
                name.clone(),
                safetensors::tensor::TensorView::new(Dtype::BF16, shape.clone(), &zeros[..bytes])?,
            ))
        })
        .collect::<Result<_>>()?;
    safetensors::tensor::serialize_to_file(views, None, &dir.path().join("model.safetensors"))?;
    let target = crate::model_spec::config::Config {
        model_type: "qwen3_5".into(),
        hidden_size: h,
        intermediate_size: f,
        num_hidden_layers: layers,
        num_attention_heads: heads,
        num_key_value_heads: kv_heads,
        head_dim: dim,
        vocab_size: vocab,
        max_position_embeddings: 32,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![0],
        attention_bias: false,
        mlp_bias: false,
    };
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
        true,
        "draft qknorm fault test".into(),
    ));
    let mut blas = Blas::new(&device, &ops, dir.path(), closure)?;
    let mut draft = Dense::new(
        dir.path(),
        &device,
        &target,
        8,
        4,
        &mut blas,
        crate::backend::cuda::ops::markov::ScoreRounding::F32,
    )?;
    let s = &device.stream;
    let fp16 = draft.fp16_stimulus;
    let word = |v: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let mut qkv_host = vec![bf16::ZERO; draft.qkv.len()];
    qkv_host[0] = word(32.0);
    s.memcpy_htod(&qkv_host, &mut draft.qkv)?;
    s.memcpy_htod(
        &vec![word(16384.0); dim],
        &mut draft.weights.layers[0].q_norm,
    )?;
    s.memcpy_htod(&vec![word(1.0); dim], &mut draft.weights.layers[0].k_norm)?;
    let launch_qknorm = |draft: &mut Dense| -> Result<()> {
        let layer = &draft.weights.layers[0];
        let cache = &mut draft.kv[0];
        crate::backend::cuda::ops::common::run_fp16_fault(&draft.rope_fault, s, || unsafe {
            s.launch_builder(&draft.qknorm_rope_kv)
                .arg(&mut draft.qkv)
                .arg(&cache.k)
                .arg(&cache.v)
                .arg(&layer.q_norm)
                .arg(&layer.k_norm)
                .arg(&draft.position)
                .arg(&(block_size as i32))
                .arg(&(heads as i32))
                .arg(&(kv_heads as i32))
                .arg(&(dim as i32))
                .arg(&(draft.capacity as i32))
                .arg(&0i32)
                .arg(&draft.config.rope_parameters.rope_theta)
                .arg(&draft.config.rms_norm_eps)
                .launch(grid(block_size * (heads + 2 * kv_heads), 256))?;
            Ok(())
        })
    };
    let overflow = launch_qknorm(&mut draft);
    if fp16 {
        let msg = format!(
            "{:#}",
            overflow.expect_err("draft_qknorm_rope_kv overflow must fault on sm75")
        );
        ensure!(
            msg.contains("draft RoPE FP16 output"),
            "unexpected draft_qknorm_rope_kv error: {msg}"
        );
    } else {
        overflow?;
    }
    s.memcpy_htod(&vec![bf16::ZERO; draft.qkv.len()], &mut draft.qkv)?;
    s.memcpy_htod(&vec![word(1.0); dim], &mut draft.weights.layers[0].q_norm)?;
    launch_qknorm(&mut draft)?;
    println!("DRAFT_QKNORM_ROPE_KV_FAULT fp16={fp16} PASS");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn draft_markov_fp16_fault_controls_gpu() -> Result<()> {
    use crate::backend::cuda::cubin;
    use crate::backend::cuda::ops::common::{fp16_fault, run_fp16_fault};
    use crate::backend::gpu::DevicePtr;

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "markov")?;
    let sum_argmax = module.load_function("sum_argmax")?;
    let concat_dot_sigmoid = module.load_function("concat_dot_sigmoid")?;
    let fault = fp16_fault(&device.ctx, &module, "draft Markov")?;
    let word = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());

    let vocab = 16usize;
    let mut base = s.alloc_zeros::<bf16>(vocab)?;
    let mut bias = s.alloc_zeros::<bf16>(vocab)?;
    let scores = s.alloc_zeros::<u16>(vocab)?;
    let mut token = s.alloc_zeros::<u32>(1)?;
    let mut run_sum_argmax = |base0: f32, bias0: f32, bad_bits: Option<u16>| -> Result<()> {
        let mut base_host = vec![word(0.0); vocab];
        let mut bias_host = vec![word(0.0); vocab];
        base_host[0] = word(base0);
        bias_host[0] = bad_bits.map(bf16::from_bits).unwrap_or_else(|| word(bias0));
        s.memcpy_htod(&base_host, &mut base)?;
        s.memcpy_htod(&bias_host, &mut bias)?;
        let score_ptr = scores.device_ptr(s).0;
        run_fp16_fault(&fault, s, || unsafe {
            s.launch_builder(&sum_argmax)
                .arg(&base)
                .arg(&bias)
                .arg(&score_ptr)
                .arg(&mut token)
                .arg(&(vocab as i32))
                .arg(&0i32)
                .launch(grid(1, 1024))?;
            Ok(())
        })
    };
    run_sum_argmax(65504.0, 0.0, None)?;
    for (label, b0, b1, bad) in [
        ("sum_pos", 65504.0, 32.0, None),
        ("sum_neg", -65504.0, -8192.0, None),
        ("sum_nan", 0.0, 0.0, Some(0x7e00u16)),
        ("sum_inf", 0.0, 0.0, Some(0x7c00u16)),
    ] {
        let err = run_sum_argmax(b0, b1, bad).expect_err("sum_argmax FP16 fault escaped");
        ensure!(
            format!("{err:#}").contains("draft Markov"),
            "{label} error missing module: {err:#}"
        );
    }
    run_sum_argmax(65504.0, 0.0, None)?;

    let (width, rank) = (8usize, 4usize);
    let mut hidden = s.alloc_zeros::<bf16>(width)?;
    let embeddings = s.alloc_zeros::<bf16>(vocab * rank)?;
    let anchor = s.alloc_zeros::<u32>(1)?;
    let previous = s.alloc_zeros::<u32>(1)?;
    let mut weight = s.alloc_zeros::<bf16>(width + rank)?;
    let mut c_bias = s.alloc_zeros::<bf16>(1)?;
    let mut out = s.alloc_zeros::<f32>(1)?;
    let mut run_sig = |h0: f32, w0: f32, b_bits: Option<u16>, cb: f32| -> Result<()> {
        let mut h_host = vec![word(0.0); width];
        let mut w_host = vec![word(0.0); width + rank];
        h_host[0] = word(h0);
        w_host[0] = word(w0);
        s.memcpy_htod(&h_host, &mut hidden)?;
        s.memcpy_htod(&w_host, &mut weight)?;
        let cb_word = b_bits.map(bf16::from_bits).unwrap_or_else(|| word(cb));
        s.memcpy_htod(&[cb_word], &mut c_bias)?;
        run_fp16_fault(&fault, s, || unsafe {
            s.launch_builder(&concat_dot_sigmoid)
                .arg(&hidden)
                .arg(&embeddings)
                .arg(&anchor)
                .arg(&previous)
                .arg(&weight)
                .arg(&c_bias)
                .arg(&mut out)
                .arg(&1i32)
                .arg(&(width as i32))
                .arg(&(rank as i32))
                .arg(&(vocab as i32))
                .launch(grid(1, 256))?;
            Ok(())
        })
    };
    run_sig(65504.0, 1.0, None, 0.0)?;
    for (label, h0, w0, bad, cb) in [
        ("sig_pos", 43680.0, 1.5, None, 0.0),
        ("sig_neg", 40000.0, -1.75, None, 0.0),
        ("sig_nan", 0.0, 0.0, Some(0x7e00u16), 0.0),
        ("sig_inf", 0.0, 0.0, Some(0x7c00u16), 0.0),
    ] {
        let err = run_sig(h0, w0, bad, cb).expect_err("concat_dot_sigmoid FP16 fault escaped");
        ensure!(
            format!("{err:#}").contains("draft Markov"),
            "{label} error missing module: {err:#}"
        );
    }
    run_sig(65504.0, 1.0, None, 0.0)?;
    Ok(())
}
