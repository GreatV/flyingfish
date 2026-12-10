use super::*;
use crate::backend::{Settings, SpecBudget, TreeBuilder};
use std::path::PathBuf;

pub(super) fn load(write: bool) -> Result<Engine> {
    load_capacity(write, 128)
}
pub(super) fn load_capacity(write: bool, capacity: usize) -> Result<Engine> {
    load_format(write, capacity, crate::generate::kv::KvFormat::Bf16)
}
pub(super) fn load_format(
    write: bool,
    capacity: usize,
    format: crate::generate::kv::KvFormat,
) -> Result<Engine> {
    ensure!(
        std::env::var("FF_Q38_FULL_MODEL_WINDOW").as_deref() == Ok("granted"),
        "M2a requires a separate full-model cloud window"
    );
    let dir = PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("FF_Q38_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    Engine::load_kind(
        &dir,
        0,
        capacity,
        Some(16),
        Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            runtime_dir: Some(runtime),
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: format,
        },
        write,
    )
}
pub(super) fn options(k: usize, h2: MtpHiddenTap, h5: MtpRecurrentTap, graph: bool) -> MtpOptions {
    MtpOptions {
        depth: k,
        hidden_tap: h2,
        recurrent_tap: h5,
        graph,
    }
}
pub(super) fn configure(e: &mut Engine, o: MtpOptions) -> Result<()> {
    e.reset()?;
    if let Some(c) = e.mtp.as_mut() {
        o.validate()?;
        c.options = o;
        if let Some(r) = c.runtime.as_mut() {
            r.plan.hidden_tap = o.hidden_tap;
            r.plan.recurrent_tap = o.recurrent_tap;
        }
    } else {
        e.mtp_enable(o)?;
    }
    Ok(())
}
pub(super) fn prompt(case: &str) -> Result<Vec<u32>> {
    let root = PathBuf::from(
        std::env::var_os("FF_Q38_MTP_REF_ROOT").context("FF_Q38_MTP_REF_ROOT missing")?,
    );
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(
        root.join(format!("inputs/{case}.input_ids.json")),
    )?)?;
    Ok(serde_json::from_value(v["input_ids"].clone())?)
}
#[test]
#[ignore = "exclusive full Qwen model, text_2k/text_16k fixtures and calibrated runtime"]
fn q38_dense_layer_prefill_gpu() -> Result<()> {
    use crate::backend::cuda::engine::contracts::RowDomain;
    use crate::backend::cuda::engine::contracts::TensorMut;
    use crate::backend::cuda::ops::common::CommonOpsRef;
    use crate::backend::cuda::ops::common::RmsMode;
    use crate::backend::cuda::ops::common::RmsOptions;
    use safetensors::{Dtype, SafeTensors};
    ensure!(
        std::env::var("FF_Q38_FULL_MODEL_WINDOW").as_deref() == Ok("granted"),
        "full-model GPU window not acknowledged"
    );
    let directory = PathBuf::from(std::env::var("FF_Q38_MODEL")?);
    let fixtures = PathBuf::from(std::env::var("FF_MINICPM_REFERENCE_DIR")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    let signature = |e: &Engine, mtp: bool| -> Result<Vec<u8>> {
        let mut bits = Vec::new();
        for (store, prefix) in std::iter::once((&e.state, e.position)).chain(
            mtp.then(|| -> Result<_> {
                Ok((
                    e.mtp_state.as_ref().context("MTP state missing")?,
                    e.mtp.as_ref().context("MTP missing")?.cursor,
                ))
            })
            .transpose()?,
        ) {
            for gdn in &store.gdn {
                for buffer in [&gdn.s, &gdn.history] {
                    let values = e.device.stream.clone_dtoh(buffer)?;
                    ensure!(
                        values.iter().all(|v| v.is_finite()),
                        "Runner FAIL nonfinite GDN state"
                    );
                    bits.extend(values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()));
                }
            }
            for kv in &store.kv {
                for buffer in [&kv.k, &kv.v] {
                    for head in 0..e.model_spec.kv_heads as usize {
                        let dim = e.model_spec.head_dim as usize;
                        let values =
                            e.device.stream.clone_dtoh(&buffer.slice(
                                head * e.capacity * dim..(head * e.capacity + prefix) * dim,
                            ))?;
                        ensure!(
                            values.iter().all(|v| v.to_f32().is_finite()),
                            "Runner FAIL nonfinite live KV"
                        );
                        bits.extend(values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()));
                    }
                }
            }
            for value in e
                .device
                .stream
                .clone_dtoh(store.sequence.as_ref().context("sequence missing")?)?
            {
                bits.extend_from_slice(&value.to_le_bytes());
            }
        }
        if mtp {
            let chain = e.mtp.as_ref().context("MTP missing")?;
            if let Some(b) = &chain.bootstrap {
                for buffer in [&chain.last_target, &chain.recurrent, &b.carry] {
                    let values = e.device.stream.clone_dtoh(buffer)?;
                    ensure!(
                        values.iter().all(|v| v.to_f32().is_finite()),
                        "Runner FAIL nonfinite bootstrap hidden"
                    );
                    bits.extend(values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()));
                }
                for value in [chain.cursor, chain.committed_position, b.last_rows] {
                    bits.extend_from_slice(&value.to_le_bytes());
                }
            } else {
                for buffer in [&chain.last_target, &chain.recurrent] {
                    let values = e.device.stream.clone_dtoh(buffer)?;
                    ensure!(
                        values.iter().all(|v| v.to_f32().is_finite()),
                        "Runner FAIL nonfinite bootstrap hidden"
                    );
                    bits.extend(values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()));
                }
                for value in [chain.cursor, chain.committed_position, 0usize] {
                    bits.extend_from_slice(&value.to_le_bytes());
                }
            }
            bits.extend_from_slice(&chain.pending.to_le_bytes());
        }
        bits.extend_from_slice(&e.position.to_le_bytes());
        bits.extend_from_slice(&e.token()?.to_le_bytes());
        for value in e.decode_logits()? {
            ensure!(
                value.is_finite(),
                "Runner FAIL nonfinite dense prefill logits"
            );
            bits.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        Ok(bits)
    };
    let mut defects = 0;
    for (case, length) in [
        ("text_2k", 1000usize),
        ("text_2k", 2100),
        ("text_16k", 16320),
    ] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let tensor = source.tensor("input_ids")?;
        ensure!(
            tensor.dtype() == Dtype::I32
                && tensor.shape() == [1, if case == "text_2k" { 2100 } else { 16320 }],
            "Runner FAIL dense prefill fixture layout"
        );
        let ids = tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .take(length)
            .map(|x| Ok(u32::try_from(i32::from_le_bytes(*x))?))
            .collect::<Result<Vec<_>>>()?;
        let capacity = (length + 17).next_multiple_of(32);
        let mut e = Engine::load_kind(&directory, 0, capacity, None, settings.clone(), true)?;
        ensure!(
            e.model_spec.hidden == 5120
                && e.model_spec.layers.len() == 64
                && e.model_spec.vocab == 248320
                && e.model_spec.moe.is_none()
                && matches!(
                    e.model_spec.linear_format,
                    crate::model_spec::LinearFormat::Fp8E4m3Block { .. }
                ),
            "Runner FAIL dense prefill model geometry/format"
        );
        ensure!(
            ids.len() == length && ids.iter().all(|&id| id < e.model_spec.vocab),
            "Runner FAIL dense prefill input extent/vocabulary"
        );
        let common = CommonOpsRef::new(&e.device.ctx)?;
        e.mtp_enable(options(
            4,
            MtpHiddenTap::PostFinalNorm,
            MtpRecurrentTap::PostMtpNorm,
            false,
        ))?;
        e.closure.ready(std::time::Instant::now())?;
        let mut pool = e
            .qwen
            .as_mut()
            .context("Qwen runtime missing")?
            .prompt
            .take();
        ensure!(
            pool.is_some() == (length > e.chunk),
            "Runner FAIL expected dense schedule eligibility"
        );
        if length == 2100 {
            ensure!(
                e.dense_prefill_chunk(&ids, 0, e.chunk, 0).is_err(),
                "out-of-order predecessor was not rejected"
            );
            let mut ordered = Vec::new();
            for reverse in [false, true] {
                e.reset()?;
                for kv in &mut e.state.kv {
                    e.device.stream.memset_zeros(&mut kv.k)?;
                    e.device.stream.memset_zeros(&mut kv.v)?;
                }
                let mut starts: Vec<_> = (0..ids.len()).step_by(e.chunk).collect();
                if reverse {
                    starts.reverse();
                }
                for start in starts {
                    let end = e.dense_prefill_chunk(&ids, 0, start, start)?;
                    e.run_step(
                        crate::backend::Step {
                            rows: end - start,
                            input: crate::backend::Input::Ids,
                            head: crate::backend::Head::None,
                            mask: crate::backend::Mask::Causal,
                        },
                        None,
                    )?;
                }
                let values = e
                    .state
                    .gdn
                    .iter()
                    .map(|g| e.device.stream.clone_dtoh(&g.s))
                    .collect::<std::result::Result<Vec<_>, _>>()?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>();
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "Runner FAIL nonfinite order-control GDN state"
                );
                let values: Vec<_> = values.into_iter().map(f32::to_bits).collect();
                if reverse {
                    ensure!(
                        values != ordered,
                        "Runner FAIL reversed chunks did not perturb GDN state"
                    );
                } else {
                    ordered = values;
                }
            }
            println!(
                "PASS dense_prefill_order_control length=2100 predecessor_rejected=true bypass_changes_gdn_state=true"
            );
        }
        for mtp in [false, true] {
            let mut reference = None;
            for candidate in [false, true] {
                if candidate {
                    e.qwen.as_mut().context("Qwen runtime missing")?.prompt = pool.take();
                }
                e.reset()?;
                let mut norms = Vec::new();
                let token = if mtp {
                    e.mtp_prefill(&ids)?
                } else {
                    e.prefill_chunks(&ids, None, ids.len(), |engine, part| {
                        let stream = &engine.device.stream;
                        let rows = part.len();
                        common.norm.rms_with(
                            stream,
                            RowDomain {
                                meta: engine.state.seq_ref(stream)?,
                                row_base: 0,
                                row_capacity: rows as u32,
                            },
                            heads(&engine.work.x, stream, 0, rows, 1, HIDDEN as u32)?,
                            vector(
                                engine
                                    .weights
                                    .norm
                                    .as_ref()
                                    .context("weighted final norm missing")?,
                                stream,
                            )?,
                            &mut TensorMut(heads(
                                &engine.work.n,
                                stream,
                                0,
                                rows,
                                1,
                                HIDDEN as u32,
                            )?),
                            RmsOptions {
                                mode: RmsMode::ZeroCentered,
                                eps: engine.model_spec.rms_eps,
                            },
                        )?;
                        let mut bits = Vec::new();
                        bits.extend_from_slice(&engine.position.to_le_bytes());
                        for buffer in [&engine.work.x, &engine.work.n] {
                            let values = stream.clone_dtoh(&buffer.slice(..rows * HIDDEN))?;
                            ensure!(
                                values.iter().all(|v| v.to_f32().is_finite()),
                                "Runner FAIL nonfinite norm/hidden"
                            );
                            bits.extend(values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()));
                        }
                        norms.push(bits);
                        Ok(())
                    })?
                };
                ensure!(
                    e.committed_prefix_ids == ids,
                    "Runner FAIL committed dense prefix differs"
                );
                let before = signature(&e, mtp)?;
                let mut continuation = Vec::new();
                for index in 0..4 {
                    e.set_token(ids[index * 263 % ids.len()])?;
                    continuation.push(e.decode(false, None)?);
                    continuation.extend(e.decode_logits()?.into_iter().map(f32::to_bits));
                }
                let observed = (token, norms, before, continuation, signature(&e, false)?);
                if let Some(expected) = reference.take() {
                    let equal = expected == observed;
                    defects += usize::from(!equal);
                    println!(
                        "{} dense_layer_prefill length={length} chunk={} mtp={mtp} bitwise_equal={equal} continuation=4",
                        if equal { "PASS" } else { "DEFECT" },
                        e.chunk
                    );
                } else {
                    reference = Some(observed);
                }
            }
            pool = e
                .qwen
                .as_mut()
                .context("Qwen runtime missing")?
                .prompt
                .take();
        }
    }
    println!(
        "{} dense_layer_prefill_gate cases=6 tolerance_bits=0 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "DEFECT dense layer prefill cases={defects}");
    Ok(())
}

pub(super) fn output() -> Result<PathBuf> {
    let p =
        PathBuf::from(std::env::var_os("FF_Q38_MTP_OUTPUT").context("FF_Q38_MTP_OUTPUT missing")?);
    std::fs::create_dir_all(&p)?;
    Ok(p)
}
pub(super) fn save(e: &mut Engine) -> Result<()> {
    let mut c = e.mtp.take().context("MTP missing")?;
    let r = Bound {
        engine: e,
        chain: &mut c,
    }
    .save(5);
    e.mtp = Some(c);
    r
}
pub(super) fn restore(e: &mut Engine) -> Result<()> {
    let mut c = e.mtp.take().context("MTP missing")?;
    let r = Bound {
        engine: e,
        chain: &mut c,
    }
    .restore(false);
    e.mtp = Some(c);
    r
}
pub(super) fn ordinary(e: &mut Engine, count: usize) -> Result<Vec<u32>> {
    let mut c = e.mtp.take().context("MTP missing")?;
    let result = (|| -> Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut b = Bound {
            engine: e,
            chain: &mut c,
        };
        for _ in 0..count {
            let token = b.pending()?;
            // Keep the old head-producing canonical row as the state oracle.
            let hidden = b.chain.last_target.clone();
            b.row(
                token,
                matrix(&hidden, &b.engine.device.stream, 0, 1, HIDDEN)?,
                OutputMode::Predict,
            )?;
            out.push(b.target_decode(token)?);
        }
        b.chain.committed_position = b.engine.position;
        Ok(out)
    })();
    e.mtp = Some(c);
    result
}
pub(super) fn state_bits(e: &Engine) -> Result<Vec<u8>> {
    state_bits_with_visibility(e, false)
}
pub(super) fn committed_bits(e: &Engine) -> Result<Vec<u8>> {
    state_bits_with_visibility(e, true)
}
pub(super) fn committed_difference(
    e: &Engine,
    expected: &[u8],
    actual: &[u8],
) -> Result<serde_json::Value> {
    if expected.len() != actual.len() {
        return Ok(
            serde_json::json!([{"field":"packed_extent","expected":expected.len(),"actual":actual.len()}]),
        );
    }
    let c = e.mtp.as_ref().context("MTP missing")?;
    let mut fields = Vec::new();
    for (name, store, prefix) in [
        ("target", &e.state, e.position),
        (
            "mtp",
            e.mtp_state.as_ref().context("MTP state missing")?,
            c.cursor,
        ),
    ] {
        for (layer, g) in store.gdn.iter().enumerate() {
            fields.push((format!("{name}.gdn{layer}.s"), g.s.len() * 4));
            fields.push((format!("{name}.gdn{layer}.history"), g.history.len() * 4));
        }
        for layer in 0..store.kv.len() {
            for part in ["k", "v"] {
                for head in 0..4 {
                    fields.push((
                        format!("{name}.kv{layer}.{part}.head{head}"),
                        prefix * 256 * 2,
                    ));
                }
            }
        }
        fields.push((
            format!("{name}.sequence"),
            store.sequence.as_ref().context("metadata missing")?.len() * 4,
        ));
    }
    fields.extend([
        ("target.position".into(), e.work.position.len() * 4),
        ("target.length".into(), e.work.length.len() * 4),
        ("target.token".into(), e.work.token.len() * 4),
    ]);
    if e.position > 0 {
        fields.push(("target.logits".into(), e.work.logits.len() * 2));
    }
    fields.extend([
        ("mtp.pending".into(), 4),
        ("mtp.last_target".into(), c.last_target.len() * 2),
        ("mtp.recurrent".into(), c.recurrent.len() * 2),
        ("target.host_position".into(), size_of::<usize>()),
        ("mtp.cursor".into(), size_of::<usize>()),
        ("mtp.committed_position".into(), size_of::<usize>()),
        ("target.epoch".into(), 8),
        ("mtp.epoch".into(), 8),
    ]);
    let used = fields.iter().map(|(_, bytes)| bytes).sum::<usize>();
    ensure!(
        used <= expected.len(),
        "committed state partition exceeds receipt"
    );
    fields.push(("target.qwen_positions".into(), expected.len() - used));
    let mut offset = 0;
    let mut differences = Vec::new();
    for (field, bytes) in fields {
        let a = &expected[offset..offset + bytes];
        let b = &actual[offset..offset + bytes];
        if let Some(index) = a.iter().zip(b).position(|(a, b)| a != b) {
            let end = (index + 8).min(bytes);
            differences.push(serde_json::json!({"field":field,"byte":index,"expected":a[index..end],"actual":b[index..end]}));
        }
        offset += bytes;
    }
    Ok(serde_json::json!(differences))
}
fn state_bits_with_visibility(e: &Engine, visible_only: bool) -> Result<Vec<u8>> {
    let s = &e.device.stream;
    let mut bits = Vec::new();
    for (index, store) in [&e.state, e.mtp_state.as_ref().context("MTP state missing")?]
        .into_iter()
        .enumerate()
    {
        for g in &store.gdn {
            for buf in [&g.s, &g.history] {
                for v in s.clone_dtoh(buf)? {
                    bits.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
        }
        for kv in &store.kv {
            for buf in [&kv.k, &kv.v] {
                if visible_only {
                    let prefix = if index == 0 {
                        e.position
                    } else {
                        e.mtp.as_ref().context("MTP missing")?.cursor
                    };
                    for head in 0..4 {
                        for v in s.clone_dtoh(
                            &buf.slice(head * e.capacity * 256..(head * e.capacity + prefix) * 256),
                        )? {
                            bits.extend_from_slice(&v.to_bits().to_le_bytes());
                        }
                    }
                    continue;
                }
                for v in s.clone_dtoh(buf)? {
                    bits.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
        }
        for v in s.clone_dtoh(store.sequence.as_ref().context("metadata missing")?)? {
            bits.extend_from_slice(&v.to_le_bytes());
        }
    }
    for buf in [&e.work.position, &e.work.length] {
        for v in s.clone_dtoh(buf)? {
            bits.extend_from_slice(&v.to_le_bytes());
        }
    }
    for v in s.clone_dtoh(&e.work.token)? {
        bits.extend_from_slice(&v.to_le_bytes());
    }
    // Before the first prefill, logits are scratch, including capture warmup.
    if e.position > 0 {
        for v in s.clone_dtoh(&e.work.logits)? {
            bits.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    let c = e.mtp.as_ref().context("MTP missing")?;
    bits.extend_from_slice(&c.pending.to_le_bytes());
    for buf in [&c.last_target, &c.recurrent] {
        for v in s.clone_dtoh(buf)? {
            bits.extend_from_slice(&v.to_bits().to_le_bytes());
        }
    }
    for n in [e.position, c.cursor, c.committed_position] {
        bits.extend_from_slice(&n.to_le_bytes());
    }
    bits.extend_from_slice(&e.mtp_epoch.to_le_bytes());
    bits.extend_from_slice(&c.epoch.to_le_bytes());
    for v in e
        .qwen
        .as_ref()
        .context("Qwen missing")?
        .position_values(s)?
    {
        bits.extend_from_slice(&v.to_le_bytes());
    }
    Ok(bits)
}

mod bound_rows;
mod unit;
