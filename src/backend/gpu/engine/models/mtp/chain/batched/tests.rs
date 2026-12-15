use super::*;
use crate::backend::gpu::engine::models::mtp::chain::tests::committed_bits;
use crate::backend::gpu::engine::models::mtp::chain::tests::committed_difference;
use crate::backend::gpu::engine::models::mtp::chain::tests::configure;
use crate::backend::gpu::engine::models::mtp::chain::tests::load;
use crate::backend::gpu::engine::models::mtp::chain::tests::options;
use crate::backend::gpu::engine::models::mtp::chain::tests::output;
use crate::backend::gpu::engine::models::mtp::chain::tests::prompt;
use crate::backend::gpu::engine::models::mtp::chain::tests::restore;
use crate::backend::gpu::engine::models::mtp::chain::tests::save;
use crate::backend::gpu::engine::models::mtp::chain::tests::state_bits;
use crate::generate::mtp::batched::BatchedBackend;

pub(super) fn staged() -> Result<Engine> {
    let mut e = load(true)?;
    e.mtp_enable(options(
        4,
        MtpHiddenTap::PreFinalNorm,
        MtpRecurrentTap::PostMtpNorm,
        true,
    ))?;
    Ok(e)
}
pub(super) fn ready() -> Result<Engine> {
    let mut e = staged()?;
    e.mtp_batch_enable()?;
    e.capture()?;
    e.closure.ready(std::time::Instant::now())?;
    Ok(e)
}
fn call<T>(e: &mut Engine, f: impl FnOnce(&mut Bound<'_>) -> Result<T>) -> Result<T> {
    let mut c = e.mtp.take().context("MTP missing")?;
    let r = f(&mut Bound {
        engine: e,
        chain: &mut c,
    });
    e.mtp = Some(c);
    r
}
fn counts(e: &Engine) -> Result<(usize, usize, usize)> {
    let b = e
        .mtp
        .as_ref()
        .context("MTP missing")?
        .batch
        .as_ref()
        .context("batch missing")?;
    Ok((b.calls, b.target_restores, b.mtp_restores))
}
// Causal teacher forcing at exactly K+1 rows constructs all-accept proposals; every trial is rolled back.
fn proposals(e: &mut Engine, k: usize) -> Result<Vec<u32>> {
    let anchor = e.token()?;
    let mut inputs = vec![1; k + 1];
    inputs[0] = anchor;
    for depth in 0..k {
        let predictions = call(e, |b| b.verify_batch(&inputs))?;
        inputs[depth + 1] = predictions[depth];
        restore(e)?;
    }
    let predictions = call(e, |b| b.verify_batch(&inputs))?;
    restore(e)?;
    ensure!(
        inputs[1..] == predictions[..k],
        "causal batch fixture is inconsistent"
    );
    ensure!(
        !inputs.iter().any(|t| e.model_spec.eos.contains(t)),
        "fixture reaches EOS too early"
    );
    Ok(inputs[1..].to_vec())
}
// Materializes the chosen GPU slot without the production selector.
fn canonical(e: &mut Engine, inputs: &[u32], rows: usize) -> Result<Vec<u32>> {
    ensure!(
        !e.mtp.as_ref().context("MTP missing")?.options.graph,
        "oracle must run eagerly"
    );
    call(e, |b| {
        let start = b.engine.position;
        let hidden = b.chain.last_target.clone();
        let predictions = b.verify_batch(inputs)?;
        let batch = b.chain.batch.as_ref().context("batch missing")?;
        let frame = b
            .engine
            .device
            .stream
            .clone_dtoh(&batch.frame.slice(..rows * HIDDEN))?;
        let s = &b.engine.device.stream;
        if rows < inputs.len() {
            // On keep (rows == inputs.len()) the live verify state is the last row's state.
            for (state, snapshot) in b.engine.state.gdn.iter_mut().zip(&batch.snapshots) {
                for (target, source) in [
                    (&mut state.s, &snapshot.s),
                    (&mut state.history, &snapshot.history),
                ] {
                    let n = target.len();
                    let values = s.clone_dtoh(&source.slice((rows - 1) * n..rows * n))?;
                    s.memcpy_htod(&values, target)?;
                }
            }
        }
        s.memcpy_dtod(
            &batch.logits.slice((rows - 1) * VOCAB..rows * VOCAB),
            &mut b.engine.work.logits,
        )?;
        s.memcpy_htod(&[predictions[rows - 1]], &mut b.engine.work.token)?;
        let position = start + rows;
        s.memcpy_htod(&[position as i32], &mut b.engine.work.position)?;
        s.memcpy_htod(&[(position + 1) as i32], &mut b.engine.work.length)?;
        b.engine
            .state
            .set_sequence(s, position as u32, 1, b.engine.workspace_rows as u32)?;
        b.engine.position = position;
        b.chain.cursor = b.chain.saved.cursor;
        let token_buf = &mut b
            .chain
            .runtime
            .as_mut()
            .context("MTP runtime missing")?
            .work
            .token;
        b.chain.mtp_checkpoint.restore(
            b.engine.mtp_state.as_mut().context("MTP state missing")?,
            token_buf,
            s,
        )?;
        for (row, &token) in inputs[..rows].iter().enumerate() {
            let h = if row == 0 {
                matrix(&hidden, &b.engine.device.stream, 0, 1, HIDDEN)?
            } else {
                let buffer = b
                    .engine
                    .device
                    .stream
                    .clone_htod(&frame[(row - 1) * HIDDEN..row * HIDDEN])?;
                b.row(
                    token,
                    matrix(&buffer, &b.engine.device.stream, 0, 1, HIDDEN)?,
                    OutputMode::Predict,
                )?;
                continue;
            };
            b.row(token, h, OutputMode::Predict)?;
        }
        b.engine.device.stream.memcpy_htod(
            &frame[(rows - 1) * HIDDEN..rows * HIDDEN],
            &mut b.chain.last_target,
        )?;
        b.chain.pending = predictions[rows - 1];
        b.chain.committed_position = b.engine.position;
        Ok(predictions[..rows].to_vec())
    })
}
fn split_boundary(ids: &[u32], format: crate::generate::kv::KvFormat) -> Result<usize> {
    let mut e =
        crate::backend::gpu::engine::models::mtp::chain::tests::load_format(true, 320, format)?;
    e.mtp_enable(options(
        4,
        MtpHiddenTap::PreFinalNorm,
        MtpRecurrentTap::PostMtpNorm,
        true,
    ))?;
    e.mtp_batch_enable()?;
    e.capture()?;
    e.closure.ready(std::time::Instant::now())?;
    let tokens: Vec<_> = ids.iter().copied().cycle().take(130).collect();
    ensure!(
        tokens.len() == 130 && e.capacity == 320,
        "invalid split fixture"
    );
    e.mtp_prefill(&tokens[..125])?;
    ensure!(e.position == 125, "unexpected MTP prefix");
    save(&mut e)?;
    for rows in 1..=5 {
        let mut eager = None;
        for graph in [false, true] {
            let logits = call(&mut e, |b| {
                let engine = &mut b.engine;
                let batch = b.chain.batch.as_mut().context("M2b not bound")?;
                let s = engine.device.stream.clone();
                s.memset_zeros(&mut batch.status)?;
                s.memcpy_htod(
                    &tokens[125..125 + rows],
                    &mut engine.work.ids.slice_mut(..rows),
                )?;
                if graph {
                    batch.graphs[rows - 1].launch()?;
                } else {
                    engine.mtp_batch_launch(batch, rows)?;
                }
                ensure!(s.clone_dtoh(&batch.status)?[9] == 0, "nonfinite MTP logits");
                s.clone_dtoh(&batch.logits.slice(..rows * VOCAB))
                    .context("MTP boundary logits")
            })?;
            if graph {
                ensure!(
                    eager.as_ref() == Some(&logits),
                    "MTP boundary graph mismatch rows={rows} format={format:?}"
                );
            } else {
                eager = Some(logits);
            }
            restore(&mut e)?;
        }
    }
    e.qwen
        .as_ref()
        .context("Qwen runtime missing")?
        .mtp_split_defects(format == crate::generate::kv::KvFormat::Affine8)
}

fn receipt(name: &str, value: serde_json::Value) -> Result<()> {
    std::fs::write(
        output()?.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&value)?,
    )?;
    Ok(())
}

#[test]
#[ignore = "authorized full-model GPU window required"]
fn q38_mtp_batch_transaction_gpu() -> Result<()> {
    let mut e = ready()?;
    let ids = prompt("math1")?;
    let mut cases = 0;
    for k in 1..=4 {
        for h2 in [MtpHiddenTap::PreFinalNorm, MtpHiddenTap::PostFinalNorm] {
            for h5 in [MtpRecurrentTap::PreMtpNorm, MtpRecurrentTap::PostMtpNorm] {
                configure(&mut e, options(k, h2, h5, false))?;
                e.mtp_prefill(&ids)?;
                save(&mut e)
                    .with_context(|| format!("BF16 K{k} {h2:?}/{h5:?} five-row checkpoint save"))?;
                if k == 1 && h2 == MtpHiddenTap::PreFinalNorm && h5 == MtpRecurrentTap::PreMtpNorm {
                    println!("MTP_CHECKPOINT_CAPACITY_PASS selected_depth=1 saved_rows=5");
                }
                let full = proposals(&mut e, k)?;
                let anchor = e.token()?;
                for j in 0..=k {
                    let mut forced = full.clone();
                    if j < k {
                        forced[j] = (forced[j] + 1) % VOCAB as u32;
                    }
                    let inputs: Vec<_> = std::iter::once(anchor)
                        .chain(forced.iter().copied())
                        .collect();
                    // Eager canonical is also the graph parity oracle.
                    e.mtp.as_mut().context("MTP missing")?.options.graph = false;
                    let expected = canonical(&mut e, &inputs, j + 1)?;
                    let bits = committed_bits(&e)?;
                    restore(&mut e)?;
                    for graph in [false, true] {
                        let c = e.mtp.as_mut().context("MTP missing")?;
                        c.options.graph = graph;
                        c.force_proposals = Some(forced.clone());
                        let head_runs = c.qwen_runtime().head_runs;
                        let before = counts(&e)?;
                        let r = e.mtp_batch_round(64, None)?;
                        let after = counts(&e)?;
                        ensure!(
                            e.mtp
                                .as_ref()
                                .context("MTP missing")?
                                .qwen_runtime()
                                .head_runs
                                - head_runs
                                == k,
                            "canonical repair evaluated an unused MTP head"
                        );
                        let mut tokens = full[..j].to_vec();
                        tokens.push(*expected.last().context("empty canonical head")?);
                        ensure!(
                            r.round.accepted == j
                                && r.round.tokens == tokens
                                && r.kept_verify_state == (j == k),
                            "M2b commit/pending mismatch"
                        );
                        ensure!(
                            (after.0 - before.0, after.1 - before.1, after.2 - before.2)
                                == (1, 0, 1),
                            "M2b full/partial path did extra target work"
                        );
                        let actual = committed_bits(&e)?;
                        if actual != bits {
                            let difference = committed_difference(&e, &bits, &actual)?;
                            receipt("m2b-transaction-difference", difference.clone())?;
                            anyhow::bail!(
                                "M2b state bits mismatch K{k} j{j} {h2:?}/{h5:?} graph{graph}: {difference}"
                            );
                        }
                        restore(&mut e)?;
                        cases += 1;
                    }
                }
            }
        }
    }
    // Metadata tail, K_eff=0 recurrent fallback, budget zero and EOS pending.
    configure(
        &mut e,
        options(
            3,
            MtpHiddenTap::PreFinalNorm,
            MtpRecurrentTap::PostMtpNorm,
            true,
        ),
    )?;
    let mut tail = ids.clone();
    tail.resize(e.capacity - 2, 1);
    e.mtp_prefill(&tail)?;
    save(&mut e)?;
    let expected = crate::backend::gpu::engine::models::mtp::chain::tests::ordinary(&mut e, 1)?;
    let bits = state_bits(&e)?;
    restore(&mut e)?;
    ensure!(
        e.mtp_batch_round(64, None)?.round.tokens == expected && state_bits(&e)? == bits,
        "M2b tail fallback differs"
    );
    ensure!(
        e.mtp_batch_round(64, None)?.round.tokens.is_empty(),
        "M2b exceeded capacity"
    );
    e.mtp_prefill(&ids)?;
    let bits = state_bits(&e)?;
    ensure!(
        e.mtp_batch_round(0, None)?.round.tokens.is_empty() && state_bits(&e)? == bits,
        "zero budget changed state"
    );
    let pending = e.token()?;
    e.model_spec.eos.push(pending);
    ensure!(
        e.mtp_batch_round(64, None)?.round.tokens.is_empty() && state_bits(&e)? == bits,
        "EOS pending was consumed"
    );
    e.model_spec.eos.pop();
    // A verified EOS proposal is left pending: only the anchor is consumed.
    save(&mut e)?;
    let full = proposals(&mut e, 3)?;
    e.model_spec.eos.push(full[0]);
    e.mtp.as_mut().context("MTP missing")?.force_proposals = Some(full);
    let r = e.mtp_batch_round(64, None)?;
    ensure!(
        r.round.accepted == 0 && r.round.consumed == 1 && !r.kept_verify_state,
        "EOS proposal was consumed"
    );
    e.model_spec.eos.pop();
    e.mtp_prefill(&ids)?;
    e.reset()?;
    e.prefill(&ids, None)?;
    let before = state_bits(&e)?;
    ensure!(
        e.mtp_batch_round(1, None).is_err() && state_bits(&e)? == before,
        "stale epoch accepted or mutated"
    );
    drop(e);
    let mut affine = crate::backend::gpu::engine::models::mtp::chain::tests::load_format(
        true,
        128,
        crate::generate::kv::KvFormat::Affine8,
    )?;
    affine.mtp_enable(options(
        4,
        MtpHiddenTap::PreFinalNorm,
        MtpRecurrentTap::PostMtpNorm,
        true,
    ))?;
    affine.mtp_batch_enable()?;
    affine.capture()?;
    affine.closure.ready(std::time::Instant::now())?;
    affine.mtp_prefill(&ids)?;
    save(&mut affine)?;
    let full = proposals(&mut affine, 4)?;
    let anchor = affine.token()?;
    let mut affine_cases = 0;
    for accepted in 0..=4 {
        let mut forced = full.clone();
        if accepted < 4 {
            forced[accepted] = (forced[accepted] + 1) % VOCAB as u32;
        }
        let inputs: Vec<_> = std::iter::once(anchor)
            .chain(forced.iter().copied())
            .collect();
        affine.mtp.as_mut().context("MTP missing")?.options.graph = false;
        let expected = canonical(&mut affine, &inputs, accepted + 1)?;
        let expected_bits = committed_bits(&affine)?;
        restore(&mut affine)?;
        for graph in [false, true] {
            let chain = affine.mtp.as_mut().context("MTP missing")?;
            chain.options.graph = graph;
            chain.force_proposals = Some(forced.clone());
            let round = affine.mtp_batch_round(64, None)?;
            let mut tokens = full[..accepted].to_vec();
            tokens.push(*expected.last().context("empty affine8 canonical head")?);
            ensure!(
                round.round.accepted == accepted && round.round.tokens == tokens,
                "affine8 K4 commit/pending mismatch"
            );
            ensure!(
                committed_bits(&affine)? == expected_bits,
                "affine8 K4 canonical state mismatch accepted={accepted} graph={graph}"
            );
            restore(&mut affine)?;
            affine_cases += 1;
        }
    }
    println!("MTP_AFFINE8_K4_TRANSACTIONS_PASS cases={affine_cases} graph_and_eager");
    drop(affine);
    use crate::generate::kv::KvFormat;
    let defects = split_boundary(&ids, KvFormat::Bf16)? + split_boundary(&ids, KvFormat::Affine8)?;
    ensure!(defects == 0, "MTP attention split mismatches={defects}");
    receipt(
        "m2b-transaction",
        serde_json::json!({"result":"PASS","cases":cases,"affine8_k4_cases":affine_cases,"state_oracle":"independent slot materialization; all target/MTP states and physical KV tail","paths":"all:1batch+0target_restore+1mtp_restore","tail_eos_epoch":"PASS"}),
    )
}

#[test]
#[ignore = "authorized full-model GPU window required"]
fn q38_mtp_batch_failure_capture_gpu() -> Result<()> {
    let mut e = staged()?;
    let before = state_bits(&e)?;
    for occurrence in 1..=5 {
        e.capture_fail_after_layer = Some((0, occurrence));
        ensure!(e.mtp_batch_enable().is_err(), "batch capture fault ignored");
        ensure!(
            e.poisoned && e.mtp.as_ref().unwrap().batch.is_none() && state_bits(&e)? == before,
            "batch capture rollback/publication failure"
        );
        e.capture_fail_after_layer = None;
        e.poisoned = false;
    }
    use crate::backend::gpu::engine::CaptureFault;
    for fault in [
        CaptureFault::Begin,
        CaptureFault::End,
        CaptureFault::Instantiate,
    ] {
        e.capture_fail_stage = Some(fault);
        ensure!(e.mtp_batch_enable().is_err(), "batch stage fault ignored");
        ensure!(
            e.poisoned && e.mtp.as_ref().unwrap().batch.is_none() && state_bits(&e)? == before,
            "batch stage rollback/publication failure"
        );
        e.capture_fail_stage = None;
        e.poisoned = false;
    }
    e.mtp_batch_enable()?;
    ensure!(
        state_bits(&e)? == before,
        "successful batch capture mutated committed state"
    );
    e.capture()?;
    e.closure.ready(std::time::Instant::now())?;
    e.mtp_prefill(&prompt("math1")?)?;
    save(&mut e)?;
    let full = proposals(&mut e, 4)?;
    // Prove the state oracle detects a missed GDN S/history restore and a
    // stale MTP cursor, even when the target token has not changed.
    let oracle = state_bits(&e)?;
    for history in [false, true] {
        let s = e.device.stream.clone();
        let g = &mut e.state.gdn[0];
        let data = if history { &mut g.history } else { &mut g.s };
        let value = s.clone_dtoh(&data.slice(..1))?[0];
        s.memcpy_htod(
            &[f32::from_bits(value.to_bits() ^ 1)],
            &mut data.slice_mut(..1),
        )?;
        ensure!(
            state_bits(&e)? != oracle,
            "GDN restore negative control escaped"
        );
        restore(&mut e)?;
        ensure!(
            state_bits(&e)? == oracle,
            "negative control failed to restore"
        );
    }
    e.mtp.as_mut().unwrap().cursor += 1;
    ensure!(state_bits(&e)? != oracle, "MTP cursor control escaped");
    restore(&mut e)?;
    let mut faults = 0;
    for graph in [false, true] {
        for accepted in 0..=4 {
            let mut forced = full.clone();
            if accepted < 4 {
                forced[accepted] = (forced[accepted] + 1) % VOCAB as u32;
            }
            let c = e.mtp.as_mut().context("MTP missing")?;
            c.options.graph = graph;
            c.force_proposals = Some(forced);
            let before = state_bits(&e)?;
            let mut points = vec![
                policy::Fault::AfterVerify,
                policy::Fault::AfterRepair,
                policy::Fault::BeforePublish,
            ];
            points.extend((0..4).map(policy::Fault::AfterDraft));
            if accepted < 4 {
                points.extend([
                    policy::Fault::AfterPrefixSelect,
                    policy::Fault::AfterMtpRestore,
                ]);
            } else {
                points.push(policy::Fault::AfterMtpRestore);
            }
            for fault in points {
                ensure!(
                    e.mtp_batch_round(64, Some(fault)).is_err(),
                    "batch round fault ignored {fault:?}"
                );
                ensure!(
                    e.poisoned && state_bits(&e)? == before,
                    "batch rollback mismatch {fault:?}"
                );
                e.poisoned = false;
                faults += 1;
            }
            for row in 0..accepted + 1 {
                e.mtp
                    .as_mut()
                    .unwrap()
                    .batch
                    .as_mut()
                    .unwrap()
                    .repair_fail_after = Some(row);
                ensure!(
                    e.mtp_batch_round(64, None).is_err(),
                    "canonical row fault ignored"
                );
                ensure!(
                    e.poisoned && state_bits(&e)? == before,
                    "canonical row rollback mismatch"
                );
                e.mtp
                    .as_mut()
                    .unwrap()
                    .batch
                    .as_mut()
                    .unwrap()
                    .repair_fail_after = None;
                e.poisoned = false;
                faults += 1;
            }
            let r = e.mtp_batch_round(64, None)?;
            let bits = state_bits(&e)?;
            restore(&mut e)?;
            let again = e.mtp_batch_round(64, None)?;
            ensure!(
                r == again && state_bits(&e)? == bits,
                "batch retry changed published tokens/state"
            );
            restore(&mut e)?;
        }
    }
    receipt(
        "m2b-failure-capture",
        serde_json::json!({"result":"PASS","capture_boundaries":8,"round_faults":faults,"state_negative_controls":3,"poison":"required after every failed round; test-only manual clear for further injected faults"}),
    )
}

#[test]
#[ignore = "requires a full-model GPU window, FF_Q38_MODEL and FLYINGFISH_RUNTIME_DIR"]
fn q38_snapshot_poison_rows_gpu() -> Result<()> {
    // select_prefix reads one verify snapshot row per layer (committed - 1); every other row is poisoned.
    let mut e = ready()?;
    let ids = prompt("math1")?;
    let garbage_s = vec![1.0e30f32; 48 * 128 * 128];
    let garbage_h = vec![1.0e30f32; 10240 * 3];
    let mut cases = 0;
    for k in 1..=4 {
        configure(
            &mut e,
            options(
                k,
                MtpHiddenTap::PreFinalNorm,
                MtpRecurrentTap::PreMtpNorm,
                false,
            ),
        )?;
        e.mtp_prefill(&ids)?;
        save(&mut e)?;
        let full = proposals(&mut e, k)?;
        let anchor = e.token()?;
        for j in 0..=k {
            let mut forced = full.clone();
            if j < k {
                forced[j] = (forced[j] + 1) % VOCAB as u32;
            }
            let inputs: Vec<_> = std::iter::once(anchor)
                .chain(forced.iter().copied())
                .collect();
            let _ = canonical(&mut e, &inputs, j + 1)?;
            let expected = gdn_bits(&e)?;
            restore(&mut e)?;
            let _ = call(&mut e, |b| b.verify_batch(&inputs))?;
            // j == k keeps the verify state and never selects; poison every row.
            let keep_row = (j < k).then_some(j);
            poison_snapshot_rows(&mut e, keep_row, &garbage_s, &garbage_h)?;
            if j < k {
                call(&mut e, |b| b.select_prefix(j + 1))?;
            }
            let actual = gdn_bits(&e)?;
            ensure!(
                actual == expected,
                "poisoned snapshot rows changed the GDN state K{k} j{j}"
            );
            restore(&mut e)?;
            cases += 1;
        }
        restore(&mut e)?;
    }
    println!(
        "MTP_SNAPSHOT_POISON_PASS K1..4 cases={cases} allocated_rows=4 full_accept_keeps_live_state=true"
    );
    receipt(
        "snapshot-poison",
        serde_json::json!({"result":"PASS","cases":cases,"allocated_rows":4,"max_depth":4,"keep":"live final state"}),
    )
}

fn gdn_bits(e: &Engine) -> Result<Vec<u8>> {
    let s = &e.device.stream;
    let mut bits = Vec::new();
    for g in &e.state.gdn {
        for buf in [&g.s, &g.history] {
            for v in s.clone_dtoh(buf)? {
                bits.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
    }
    Ok(bits)
}

fn poison_snapshot_rows(
    e: &mut Engine,
    keep_row: Option<usize>,
    garbage_s: &[f32],
    garbage_h: &[f32],
) -> Result<()> {
    let s = e.device.stream.clone();
    let c = e.mtp.as_mut().context("MTP missing")?;
    let batch = c.batch.as_mut().context("M2b not bound")?;
    for snap in &mut batch.snapshots {
        for r in 0..4 {
            if Some(r) == keep_row {
                continue;
            }
            s.memcpy_htod(
                garbage_s,
                &mut snap
                    .s
                    .slice_mut(r * garbage_s.len()..(r + 1) * garbage_s.len()),
            )?;
            s.memcpy_htod(
                garbage_h,
                &mut snap
                    .history
                    .slice_mut(r * garbage_h.len()..(r + 1) * garbage_h.len()),
            )?;
        }
    }
    Ok(())
}

const CHAIN_LOGIT_TOLERANCE: f32 = 0.6875;

fn chain_identity(
    case: &str,
    plain: &[(u32, Vec<f32>)],
    batched: &[(u32, Vec<f32>)],
) -> Result<bool> {
    ensure!(
        !plain.is_empty() && !batched.is_empty(),
        "Runner FAIL empty chain trajectory"
    );
    let mut defects = 0;
    let mut near_ties = 0;
    let mut compared = 0;
    let mut maximum = 0.0f64;
    let mut diverged_at = None;
    for (position, (expected, actual)) in plain.iter().zip(batched).enumerate() {
        ensure!(
            expected.1.len() == VOCAB,
            "Runner FAIL mtp.chain.{case}.p{position}.plain: extent {}",
            expected.1.len()
        );
        let plain_margin = crate::numerics::verify::top_two(
            &format!("mtp.chain.{case}.p{position}.plain"),
            &expected.1,
        )?
        .1;
        ensure!(
            actual.1.len() == VOCAB,
            "Runner FAIL mtp.chain.{case}.p{position}.batched: extent {}",
            actual.1.len()
        );
        let batched_margin = crate::numerics::verify::top_two(
            &format!("mtp.chain.{case}.p{position}.batched"),
            &actual.1,
        )?
        .1;
        let (drift, _) = crate::numerics::verify::max_abs_rmse(
            &format!("mtp.chain.{case}.p{position}"),
            &expected.1,
            &actual.1,
        )?;
        let different_id = expected.0 != actual.0;
        let valid = drift <= f64::from(CHAIN_LOGIT_TOLERANCE)
            && (!different_id || plain_margin <= 2.0 * f64::from(CHAIN_LOGIT_TOLERANCE));
        let near_tie = valid && different_id;
        defects += usize::from(!valid);
        near_ties += usize::from(near_tie);
        maximum = maximum.max(drift);
        compared += 1;
        println!(
            "{} q38_mtp_batch_chain_position {}",
            if !valid {
                "DEFECT"
            } else if near_tie {
                "NEAR_TIE"
            } else {
                "PASS"
            },
            serde_json::json!({"case":case,"position":position,"shared_prefix":true,
                "plain_id":expected.0,"batched_id":actual.0,
                "plain_margin":plain_margin,"batched_margin":batched_margin,
                "max_abs_logit_delta":drift,"tolerance":CHAIN_LOGIT_TOLERANCE,
                "margin_cut":2.0*CHAIN_LOGIT_TOLERANCE})
        );
        if different_id {
            diverged_at = Some(position);
            break;
        }
    }
    if diverged_at.is_none() && plain.len() != batched.len() {
        defects += 1;
        println!(
            "DEFECT q38_mtp_batch_chain_length case={case} plain={} batched={}",
            plain.len(),
            batched.len()
        );
    }
    println!(
        "{} q38_mtp_batch_chain_case {}",
        if defects != 0 {
            "DEFECT"
        } else if near_ties != 0 {
            "NEAR_TIE"
        } else {
            "PASS"
        },
        serde_json::json!({"case":case,"plain_tokens":plain.len(),"batched_tokens":batched.len(),
            "compared_shared_prefix_positions":compared,"diverged_at":diverged_at,
            "post_divergence_positions_scored":0,"max_abs_logit_delta":maximum,
            "defective_positions":defects,"near_ties":near_ties,
            "tolerance":CHAIN_LOGIT_TOLERANCE,"margin_cut":2.0*CHAIN_LOGIT_TOLERANCE})
    );
    Ok(defects == 0)
}

#[test]
fn batch_chain_identity_rejects_logit_perturbation() -> Result<()> {
    let mut logits = vec![0.0; VOCAB];
    logits[17] = 8.0;
    logits[263] = 0.5;
    let plain = [(17, logits)];
    ensure!(
        chain_identity("control-aligned", &plain, &plain)?,
        "aligned control failed"
    );
    let mut changed = plain.clone();
    changed[0].1[VOCAB - 17] += 2.0 * CHAIN_LOGIT_TOLERANCE;
    ensure!(
        !chain_identity("control-planted-logit", &plain, &changed)?,
        "planted logit perturbation was not rejected"
    );
    println!(
        "PASS batch_chain_noise_control planted_position=0 vocab_index={} unchanged_id=17 delta={} tolerance={}",
        VOCAB - 17,
        2.0 * CHAIN_LOGIT_TOLERANCE,
        CHAIN_LOGIT_TOLERANCE
    );
    Ok(())
}

#[test]
#[ignore = "authorized full-model GPU window; production depth4 Batched/graph shared-prefix logits"]
fn q38_mtp_batch_chain_gpu() -> Result<()> {
    let mut e = load(true)?;
    e.mtp_enable(options(
        4,
        MtpHiddenTap::PostFinalNorm,
        MtpRecurrentTap::PostMtpNorm,
        true,
    ))?;
    e.mtp_batch_enable()?;
    e.capture()?;
    e.closure.ready(std::time::Instant::now())?;
    let mut defects = 0;
    for case in ["math1", "code1", "gen1", "gen2", "math2"] {
        let ids = prompt(case)?;
        e.reset()?;
        let first = e.prefill(&ids, None)?;
        let logits = e.decode_logits()?;
        ensure!(
            logits.len() == VOCAB,
            "Runner FAIL mtp.chain.plain.prefill: extent {}",
            logits.len()
        );
        crate::numerics::verify::top_two("mtp.chain.plain.prefill", &logits)?;
        let mut plain = vec![(first, logits)];
        while plain.len() < 64 && !e.model_spec.eos.contains(&plain.last().unwrap().0) {
            let token = e.decode(true, None)?;
            let logits = e.decode_logits()?;
            ensure!(
                logits.len() == VOCAB,
                "Runner FAIL mtp.chain.plain.p{}: extent {}",
                plain.len(),
                logits.len()
            );
            crate::numerics::verify::top_two(
                &format!("mtp.chain.plain.p{}", plain.len()),
                &logits,
            )?;
            plain.push((token, logits));
        }
        let first = e.mtp_prefill(&ids)?;
        let logits = e.decode_logits()?;
        ensure!(
            logits.len() == VOCAB,
            "Runner FAIL mtp.chain.batched.prefill: extent {}",
            logits.len()
        );
        crate::numerics::verify::top_two("mtp.chain.batched.prefill", &logits)?;
        let mut batched = vec![(first, logits)];
        while batched.len() < 64 && !e.model_spec.eos.contains(&batched.last().unwrap().0) {
            let round = e.mtp_batch_round(64 - batched.len(), None)?;
            ensure!(
                !round.round.tokens.is_empty(),
                "Runner FAIL batch stopped before budget"
            );
            if round.verify_predictions.is_empty() {
                ensure!(
                    round.round.tokens.len() == 1,
                    "Runner FAIL single-row tail extent"
                );
                let logits = e.decode_logits()?;
                ensure!(
                    logits.len() == VOCAB,
                    "Runner FAIL mtp.chain.batched.tail: extent {}",
                    logits.len()
                );
                crate::numerics::verify::top_two("mtp.chain.batched.tail", &logits)?;
                batched.push((round.round.tokens[0], logits));
            } else {
                let rows = round.verify_predictions.len();
                ensure!(
                    (2..=crate::generate::mtp::MAX_VERIFY_ROWS).contains(&rows)
                        && round.round.tokens.len() <= rows,
                    "Runner FAIL verify output/logit alignment"
                );
                let logits = e.device.stream.clone_dtoh(
                    &e.mtp
                        .as_ref()
                        .context("MTP missing")?
                        .batch
                        .as_ref()
                        .context("batch missing")?
                        .logits
                        .slice(..rows * VOCAB),
                )?;
                for (&token, values) in round.round.tokens.iter().zip(logits.as_chunks::<VOCAB>().0)
                {
                    let values: Vec<_> = values.iter().map(|x| x.to_f32()).collect();
                    ensure!(
                        values.len() == VOCAB,
                        "Runner FAIL mtp.chain.batched.verify: extent {}",
                        values.len()
                    );
                    crate::numerics::verify::top_two(
                        &format!("mtp.chain.batched.verify.{}", batched.len()),
                        &values,
                    )?;
                    batched.push((token, values));
                }
            }
        }
        println!(
            "q38_mtp_batch_chain_termination {}",
            serde_json::json!({"case":case,"plain_tokens":plain.len(),
                "batched_tokens":batched.len(),
                "plain_eos":e.model_spec.eos.contains(&plain.last().unwrap().0),
                "batched_eos":e.model_spec.eos.contains(&batched.last().unwrap().0)})
        );
        defects += usize::from(!chain_identity(case, &plain, &batched)?);
    }
    println!(
        "{} q38_mtp_batch_chain_gate cases=5 depth=4 graph=true taps=post/post horizon=64 natural_eos=true tolerance={} margin_cut={} defective_cases={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        CHAIN_LOGIT_TOLERANCE,
        2.0 * CHAIN_LOGIT_TOLERANCE
    );
    ensure!(
        defects == 0,
        "DEFECT batched/greedy shared-prefix cases={defects}"
    );
    Ok(())
}

#[test]
#[ignore = "authorized full-model GPU window required"]
fn q38_compact_failed_round_then_plain_decode_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_FULL_MODEL_WINDOW").as_deref() == Ok("granted"),
        "compact rollback regression requires full-model window"
    );
    let mut ids = prompt("math1")?;
    ids.resize(2242, 1);
    {
        let mut e = crate::backend::gpu::engine::models::mtp::chain::tests::load_format(
            true,
            2304,
            crate::generate::kv::KvFormat::Affine8,
        )?;
        let o = options(
            3,
            MtpHiddenTap::PreFinalNorm,
            MtpRecurrentTap::PostMtpNorm,
            false,
        );
        configure(&mut e, o)?;
        e.mtp_batch_enable()?;
        e.closure.ready(std::time::Instant::now())?;
        e.mtp_prefill(&ids)?;
        e.model_spec.eos.clear();
        e.check_logits()?;
        let before = e.decode_logits()?;
        let failure = e
            .mtp_batch_round(1, Some(policy::Fault::BeforePublish))
            .err()
            .context("single-row fault was not injected")?;
        ensure!(
            failure.to_string() == "injected MTP failure at BeforePublish",
            "fault transaction failed before injection: {failure:#}"
        );
        ensure!(
            !e.poisoned && e.position == ids.len(),
            "failed single-row rollback left unhealthy engine"
        );
        e.check_logits()?;
        ensure!(
            e.decode_logits()? == before,
            "failed round changed boundary logits"
        );
        for kv in &e.state.kv {
            let c = kv.compact.as_ref().context("compact cache missing")?;
            ensure!(
                e.device.stream.clone_dtoh(&c.cursor)?[2] == 0,
                "failed round retained seal lock"
            );
        }
        let mut compact_logits = Vec::new();
        let mut inputs = Vec::new();
        for _ in 0..16 {
            inputs.push(e.device.stream.clone_dtoh(&e.work.token)?[0]);
            e.decode(false, None)?;
            e.check_logits()?;
            compact_logits.push(e.decode_logits()?);
        }
        configure(&mut e, o)?;
        e.mtp_prefill(&ids)?;
        for (row, (&input, candidate)) in inputs.iter().zip(&compact_logits).enumerate() {
            e.device.stream.memcpy_htod(&[input], &mut e.work.token)?;
            e.decode(false, None)?;
            e.check_logits()?;
            let healthy = e.decode_logits()?;
            ensure!(
                candidate
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(healthy.iter().map(|x| x.to_bits())),
                "post-fault/healthy compact bits differ at row {row}"
            );
        }
        drop(e);
        let mut bf16 = crate::backend::gpu::engine::models::mtp::chain::tests::load_format(
            false,
            2304,
            crate::generate::kv::KvFormat::Bf16,
        )?;
        bf16.prefill(&ids, None)?;
        for (row, (&input, candidate)) in inputs.iter().zip(&compact_logits).enumerate() {
            bf16.device
                .stream
                .memcpy_htod(&[input], &mut bf16.work.token)?;
            bf16.decode(false, None)?;
            let reference = bf16.decode_logits()?;
            let (max_error, _) = crate::numerics::verify::max_abs_rmse(
                &format!("mtp.compact.row{row}"),
                candidate,
                &reference,
            )?;
            println!(
                "COMPACT_FAILED_ROUND_BF16_COMPARISON affine8 row={row} max_logit_error={max_error}"
            );
        }
    }
    println!(
        "COMPACT_FAILED_ROUND_PLAIN_PASS: affine8; injected k0 failure; 16 rows beyond wrap; healthy compact exact bits; BF16 per-row finite logit differences reported"
    );
    Ok(())
}

mod unit;
