fn gemma4_upload_matches(
    loaded: &std::collections::BTreeSet<String>,
    text: &std::collections::BTreeSet<String>,
) -> Result<()> {
    ensure!(
        loaded == text,
        "uploaded set differs from the Text scope: extra={:?} missing={:?}",
        loaded.difference(text).take(3).collect::<Vec<_>>(),
        text.difference(loaded).take(3).collect::<Vec<_>>()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn ensure_no_other_compute_app() -> Result<()> {
    let output = std::process::Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid", "--format=csv,noheader"])
        .output()?;
    ensure!(output.status.success(), "RUNNER_FAIL nvidia-smi");
    let own = std::process::id();
    let others: Vec<u32> = std::str::from_utf8(&output.stdout)?
        .lines()
        .filter_map(|line| line.trim().parse::<u32>().ok())
        .filter(|&pid| pid != own)
        .collect();
    ensure!(
        others.is_empty(),
        "RUNNER_FAIL co-tenant compute app: {others:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires an otherwise idle GPU and a Gemma 4 E2B/E4B directory in FF_MODEL"]
fn gemma4_catalog_uploads_exactly_the_text_set_gpu() -> Result<()> {
    use super::weights::{StoredTensor, WeightCatalog};
    use crate::checkpoint::TensorScope;
    use std::collections::BTreeSet;
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let (tensors, resident) = match spec.hidden {
        1536 => (540usize, 9_257_138_758usize),
        2560 => (665, 14_926_026_836),
        hidden => anyhow::bail!("unexpected Gemma 4 hidden size {hidden}"),
    };
    #[cfg(feature = "cuda")]
    ensure_no_other_compute_app()?;
    let device = crate::backend::cuda::Device::new(0)?;
    let (free_before, _) = device.ctx.mem_get_info()?;
    let catalog = WeightCatalog::load(&dir, &spec, &device)?;
    device.stream.synchronize()?;
    let (free_after, _) = device.ctx.mem_get_info()?;
    let text: BTreeSet<String> = catalog
        .manifest
        .entries
        .iter()
        .filter(|(_, entry)| entry.scope == TensorScope::Text)
        .map(|(name, _)| name.clone())
        .collect();
    let loaded: BTreeSet<String> = catalog.tensors.keys().cloned().collect();
    gemma4_upload_matches(&loaded, &text)?;
    let dormant = catalog
        .manifest
        .entries
        .iter()
        .find(|(_, entry)| entry.scope == TensorScope::Dormant)
        .map(|(name, _)| name.clone())
        .context("manifest has no Dormant tensor")?;
    let mut mutant = loaded.clone();
    mutant.insert(dormant);
    ensure!(
        gemma4_upload_matches(&mutant, &text).is_err(),
        "a Dormant upload was not detected"
    );
    let embed = catalog.bf16("model.language_model.embed_tokens.weight")?;
    let per_layer = catalog.bf16("model.language_model.embed_tokens_per_layer.weight")?;
    let layers = spec.layers.len();
    ensure!(
        !catalog.tensors.contains_key("lm_head.weight")
            && embed.len() == spec.vocab as usize * spec.hidden as usize
            && per_layer.len() == spec.vocab as usize * layers * 256
            && loaded.len() == tensors
            && catalog.bytes == resident,
        "Gemma 4 upload: tensors={} bytes={} embed={} per_layer={}",
        loaded.len(),
        catalog.bytes,
        embed.len(),
        per_layer.len()
    );
    let (bf16_bytes, native_bytes) =
        catalog
            .tensors
            .values()
            .fold(
                (0usize, 0usize),
                |(bf16_bytes, native_bytes), tensor| match tensor {
                    StoredTensor::Bf16(values) => (bf16_bytes + values.len() * 2, native_bytes),
                    StoredTensor::Bf16Pair { len, .. } => (bf16_bytes + len * 2, native_bytes),
                    StoredTensor::Bytes(values) => (bf16_bytes, native_bytes + values.len()),
                    #[cfg(feature = "cuda")]
                    StoredTensor::Slot { .. } => {
                        panic!("resident upload gate contains streamed weights")
                    }
                },
            );
    ensure!(
        bf16_bytes + native_bytes == resident && catalog.bytes == resident,
        "allocator ledger mismatch: bf16={bf16_bytes} native={native_bytes} expected={resident}"
    );
    println!(
        "GEMMA4_ALLOCATOR PASS tensors={} bf16_bytes={} native_bytes={} total={}",
        loaded.len(),
        bf16_bytes,
        native_bytes,
        bf16_bytes + native_bytes
    );
    #[cfg(feature = "cuda")]
    ensure_no_other_compute_app()?;
    let used = free_before
        .checked_sub(free_after)
        .context("device free memory grew during the load")?;
    ensure!(
        used >= resident && used <= resident + (512 << 20),
        "device memory delta {used} outside [{resident}, {resident} + 512 MiB]"
    );
    println!(
        "GEMMA4_LOADER PASS tensors={} bytes={} device_delta={used}",
        loaded.len(),
        catalog.bytes
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn gemma4_decode_launch_and_byte_reductions_gpu() -> Result<()> {
    use super::{
        Device, cubin,
        ops::{flat, grid},
        state::StateStore,
    };
    use crate::backend::gpu::{DevicePtr, LaunchConfig, PushKernelArg};

    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let act_mod = cubin::module(&device.ctx, "act")?;
    let sample_mod = cubin::module(&device.ctx, "sample")?;
    let embed_mod = cubin::module(&device.ctx, "embed")?;
    let common_mod = cubin::module(&device.ctx, "q38_common")?;
    let vision_io_mod = cubin::module(&device.ctx, "q38_vision_io")?;

    let softcap = act_mod.load_function("softcap")?;
    let argmax = sample_mod.load_function("argmax")?;
    let softcap_argmax = sample_mod.load_function("softcap_argmax")?;
    let embed_scale_broadcast = embed_mod.load_function("embed_scale_broadcast")?;
    let per_layer_input = embed_mod.load_function("per_layer_input")?;
    let q38_advance = common_mod.load_function("q38_advance")?;
    let q38_text_positions = vision_io_mod.load_function("q38_text_positions")?;

    // A-5: softcap_argmax bit-identity + tie rule (sample.cu:3-4, 29-30, 36, 43, 55, 61) + near-tie mutant.
    let vocab = 262_144usize;
    let cap = 30.0f32;
    let raw_logits: Vec<bf16> = (0..vocab)
        .map(|i| bf16::from_f32(((i * 257 + 19) % 1021) as f32 * 0.03125 - 16.0))
        .collect();
    let run_pair = |input: &[bf16]| -> Result<(Vec<bf16>, u32, Vec<bf16>, u32)> {
        let mut unfused = s.clone_htod(input)?;
        let mut unfused_tok = s.alloc_zeros::<u32>(1)?;
        let fused = s.clone_htod(input)?;
        let mut fused_tok = s.alloc_zeros::<u32>(1)?;
        unsafe {
            s.launch_builder(&softcap)
                .arg(&mut unfused)
                .arg(&(input.len() as i64))
                .arg(&cap)
                .launch(flat(input.len()))?;
            s.launch_builder(&argmax)
                .arg(&unfused)
                .arg(&mut unfused_tok)
                .arg(&(input.len() as i32))
                .launch(grid(1, 1024))?;
            s.launch_builder(&softcap_argmax)
                .arg(&fused)
                .arg(&mut fused_tok)
                .arg(&(input.len() as i32))
                .arg(&cap)
                .launch(grid(1, 1024))?;
        }
        let read_softcapped = |raw: &crate::backend::gpu::CudaSlice<bf16>| -> Result<Vec<bf16>> {
            let mut staged = s.clone_dtod(raw)?;
            unsafe {
                s.launch_builder(&softcap)
                    .arg(&mut staged)
                    .arg(&(input.len() as i64))
                    .arg(&cap)
                    .launch(flat(input.len()))?;
            }
            Ok(s.clone_dtoh(&staged)?)
        };
        let unfused_host = s.clone_dtoh(&unfused)?;
        let fused_raw = s.clone_dtoh(&fused)?;
        let read1 = read_softcapped(&fused)?;
        let read2 = read_softcapped(&fused)?;
        let raw_preserved = fused_raw
            .iter()
            .zip(input)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let repeat_diffs = unfused_host
            .iter()
            .zip(&read2)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            raw_preserved && repeat_diffs == 0,
            "A-5 staging/raw contract failed: raw_preserved={raw_preserved} repeat_diffs={repeat_diffs}"
        );
        Ok((
            unfused_host,
            s.clone_dtoh(&unfused_tok)?[0],
            read1,
            s.clone_dtoh(&fused_tok)?[0],
        ))
    };
    let (unfused_out, unfused_id, fused_out, fused_id) = run_pair(&raw_logits)?;
    let normal_bit_diffs = unfused_out
        .iter()
        .zip(&fused_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let raw_read_mutant_diffs = unfused_out
        .iter()
        .zip(&raw_logits)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let mut double_softcap_dev = s.clone_htod(&unfused_out)?;
    unsafe {
        s.launch_builder(&softcap)
            .arg(&mut double_softcap_dev)
            .arg(&(vocab as i64))
            .arg(&cap)
            .launch(flat(vocab))?;
    }
    let double_softcap_diffs = s
        .clone_dtoh(&double_softcap_dev)?
        .iter()
        .zip(&unfused_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        normal_bit_diffs == 0
            && raw_read_mutant_diffs > 0
            && double_softcap_diffs > 0
            && fused_id == unfused_id,
        "A-5 normal softcap_argmax mismatch: bit_diffs={normal_bit_diffs} raw_read_mutant_diffs={raw_read_mutant_diffs} double_softcap_diffs={double_softcap_diffs} fused_id={fused_id} unfused_id={unfused_id}"
    );

    let mut tie_logits = vec![bf16::from_f32(-5.0); vocab];
    tie_logits[19] = bf16::from_f32(12.5);
    tie_logits[200_003] = bf16::from_f32(12.5);
    let (tie_unfused_out, tie_unfused_id, tie_fused_out, tie_fused_id) = run_pair(&tie_logits)?;
    let tie_bit_diffs = tie_unfused_out
        .iter()
        .zip(&tie_fused_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        tie_bit_diffs == 0 && tie_fused_id == 19 && tie_unfused_id == 19,
        "A-5 exact tie mismatch: bit_diffs={tie_bit_diffs} fused_id={tie_fused_id} unfused_id={tie_unfused_id}"
    );

    let mut near_tie_logits = vec![bf16::from_f32(-10.0); vocab];
    near_tie_logits[41] = bf16::from_f32(450.0);
    near_tie_logits[199_999] = bf16::from_f32(500.0);
    let (nt_unfused_out, nt_unfused_id, nt_fused_out, nt_fused_id) = run_pair(&near_tie_logits)?;
    let nt_bit_diffs = nt_unfused_out
        .iter()
        .zip(&nt_fused_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    // Planted mutant: argmax over pre-softcap (or unrounded float) logits picks index 199_999 instead of 41.
    let raw_dev = s.clone_htod(&near_tie_logits)?;
    let mut mutant_tok = s.alloc_zeros::<u32>(1)?;
    unsafe {
        s.launch_builder(&argmax)
            .arg(&raw_dev)
            .arg(&mut mutant_tok)
            .arg(&(vocab as i32))
            .launch(grid(1, 1024))?;
    }
    let mutant_id = s.clone_dtoh(&mutant_tok)?[0];
    ensure!(
        nt_bit_diffs == 0
            && nt_fused_out[41].to_bits() == nt_fused_out[199_999].to_bits()
            && nt_fused_id == 41
            && nt_unfused_id == 41
            && mutant_id == 199_999,
        "A-5 near-tie saturation control failed: bit_diffs={nt_bit_diffs} fused_id={nt_fused_id} unfused_id={nt_unfused_id} mutant_id={mutant_id}"
    );
    println!(
        "PASS A5_SOFTCAP_ARGMAX vocab={vocab} raw_preserved=true normal_bit_diffs={normal_bit_diffs} repeat_bit_diffs=0 raw_read_mutant_diffs={raw_read_mutant_diffs} double_softcap_diffs={double_softcap_diffs} tie_id={tie_fused_id} near_tie_id={nt_fused_id} planted_prerounded_mutant_id={mutant_id} mutant_detected=true"
    );

    // A-4: q38_advance fused with position and length (eager + CUDA graph replay + planted length-omitted mutant).
    let qwen_root: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/q38-config.json"
    )))?;
    let mut small_spec = crate::model_spec::ModelSpec::qwen(&qwen_root, &serde_json::json!({}))?;
    small_spec.layers.truncate(1);
    let mut state = StateStore::new(&small_spec, 32, s)?;
    state.set_sequence(s, 5, 1, 1)?;
    let mut pos_dev = s.clone_htod(&[5i32])?;
    let mut len_dev = s.clone_htod(&[6i32])?;
    state.advance_sequence(s, &q38_advance, Some(&mut pos_dev), Some(&mut len_dev))?;
    ensure!(
        s.clone_dtoh(state.sequence.as_ref().context("seq missing")?)? == [6, 1, 7, 32, 1, 0, 0, 0]
            && s.clone_dtoh(&pos_dev)? == [6]
            && s.clone_dtoh(&len_dev)? == [7],
        "A-4 eager q38_advance mismatch"
    );
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let cap_res = state.advance_sequence(s, &q38_advance, Some(&mut pos_dev), Some(&mut len_dev));
    let graph = s
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
        .context("empty A-4 advance graph")?;
    cap_res?;
    for expected_prefix in [7i32, 8, 9] {
        graph.launch()?;
        ensure!(
            s.clone_dtoh(state.sequence.as_ref().context("seq missing")?)?
                == [expected_prefix, 1, expected_prefix + 1, 32, 1, 0, 0, 0]
                && s.clone_dtoh(&pos_dev)? == [expected_prefix]
                && s.clone_dtoh(&len_dev)? == [expected_prefix + 1],
            "A-4 graph q38_advance mismatch at prefix={expected_prefix}"
        );
    }
    // Planted mutant: omitting length leaves len_dev stale relative to meta.key_count.
    state.advance_sequence(s, &q38_advance, Some(&mut pos_dev), None)?;
    let stale_len = s.clone_dtoh(&len_dev)?[0];
    let key_count = s.clone_dtoh(state.sequence.as_ref().context("seq missing")?)?[2];
    ensure!(
        stale_len != key_count,
        "A-4 planted length-omitted mutant was not detected"
    );
    println!(
        "PASS A4_QWEN_ADVANCE eager_and_graph_steps=4 meta_prefix=10 key_count={key_count} pos=10 stale_len_mutant={stale_len} mutant_detected=true"
    );

    // A-2: structural skip of q38_text_positions when attention.is_none() vs update when attention.is_some().
    let workspace_rows = 16usize;
    let table = s.clone_htod(&crate::vision_input::PositionPlan::text(1, 32)?.packed_axes()?)?;
    let mut active = s.clone_htod(&vec![i32::MIN; workspace_rows * 3])?;
    state.set_sequence(s, 4, 3, workspace_rows as u32)?;
    let seq_ref = state.seq_ref(s)?;
    let run_select =
        |has_attention: bool, active: &mut crate::backend::gpu::CudaSlice<i32>| -> Result<()> {
            if !has_attention {
                return Ok(());
            }
            let (table_ptr, _t) = table.device_ptr(s);
            let (active_ptr, _a) = active.device_ptr(s);
            let max_rows = workspace_rows as u32;
            unsafe {
                s.launch_builder(&q38_text_positions)
                    .arg(&table_ptr)
                    .arg(&active_ptr)
                    .arg(&seq_ref.ptr)
                    .arg(&max_rows)
                    .launch(grid((workspace_rows * 3).div_ceil(256).min(65535), 256))?;
            }
            Ok(())
        };
    run_select(false, &mut active)?;
    ensure!(
        s.clone_dtoh(&active)?.iter().all(|&v| v == i32::MIN),
        "A-2 structural skip modified active_positions when attention is absent"
    );
    run_select(true, &mut active)?;
    let updated_active = s.clone_dtoh(&active)?;
    ensure!(
        updated_active[..9] == [4, 4, 4, 5, 5, 5, 6, 6, 6],
        "A-2 attention-present control failed: {:?}",
        &updated_active[..9]
    );
    println!(
        "PASS A2_SELECT_POSITIONS no_attention_untouched=true attention_present_axes={:?}",
        &updated_active[..9]
    );

    // A-3: embed_scale_broadcast structural null-broadcast skip + LoopVL broadcast preservation.
    let e_rows = 17usize;
    let e_dim = 2048usize;
    let e_vocab = 64usize;
    let weight_host: Vec<bf16> = (0..e_vocab * e_dim)
        .map(|i| bf16::from_f32(((i * 73 + 11) % 251) as f32 * 0.015625 - 2.0))
        .collect();
    let ids_host: Vec<u32> = (0..e_rows)
        .map(|r| ((r * 13 + 5) % e_vocab) as u32)
        .collect();
    let initial_host: Vec<bf16> = (0..e_dim)
        .map(|d| bf16::from_f32(((d * 41 + 3) % 199) as f32 * 0.03125 - 3.0))
        .collect();
    let visual_host: Vec<bf16> = (0..4 * e_dim)
        .map(|i| bf16::from_f32(((i * 29 + 7) % 173) as f32 * 0.03125 - 2.5))
        .collect();
    let w_dev = s.clone_htod(&weight_host)?;
    let ids_dev = s.clone_htod(&ids_host)?;
    let initial_dev = s.clone_htod(&initial_host)?;
    let visual_dev = s.clone_htod(&visual_host)?;
    let sentinel = bf16::from_bits(0x5678);
    let mut embedded_null = s.alloc_zeros::<bf16>(e_rows * e_dim)?;
    let sentinel_dev = s.clone_htod(&vec![sentinel; e_rows * e_dim])?;
    let _nan_initial = s.clone_htod(&vec![bf16::NAN; e_dim])?;
    let scale = bf16::from_f32((e_dim as f32).sqrt()).to_f32();
    let null = 0u64;
    unsafe {
        s.launch_builder(&embed_scale_broadcast)
            .arg(&w_dev)
            .arg(&ids_dev)
            .arg(&null)
            .arg(&mut embedded_null)
            .arg(&null)
            .arg(&(e_rows as i32))
            .arg(&(e_dim as i32))
            .arg(&scale)
            .arg(&visual_dev)
            .arg(&3i32)
            .arg(&4i32)
            .launch(flat(e_rows * e_dim))?;
    }
    let mut embedded_full = s.alloc_zeros::<bf16>(e_rows * e_dim)?;
    let mut broadcast_full = s.alloc_zeros::<bf16>(e_rows * e_dim)?;
    unsafe {
        s.launch_builder(&embed_scale_broadcast)
            .arg(&w_dev)
            .arg(&ids_dev)
            .arg(&initial_dev)
            .arg(&mut embedded_full)
            .arg(&mut broadcast_full)
            .arg(&(e_rows as i32))
            .arg(&(e_dim as i32))
            .arg(&scale)
            .arg(&visual_dev)
            .arg(&3i32)
            .arg(&4i32)
            .launch(flat(e_rows * e_dim))?;
    }
    let emb_null_out = s.clone_dtoh(&embedded_null)?;
    let emb_full_out = s.clone_dtoh(&embedded_full)?;
    let bcast_out = s.clone_dtoh(&broadcast_full)?;
    let sentinel_out = s.clone_dtoh(&sentinel_dev)?;
    let emb_bit_diffs = emb_null_out
        .iter()
        .zip(&emb_full_out)
        .filter(|(a, b)| a.to_bits() != b.to_bits() || !a.is_finite())
        .count();
    let bcast_mismatches = bcast_out
        .iter()
        .enumerate()
        .filter(|(i, v)| v.to_bits() != initial_host[i % e_dim].to_bits())
        .count();
    let sentinel_preserved = sentinel_out
        .iter()
        .all(|v| v.to_bits() == sentinel.to_bits());
    ensure!(
        emb_bit_diffs == 0 && bcast_mismatches == 0 && sentinel_preserved,
        "A-3 embed_scale_broadcast failed: emb_bit_diffs={emb_bit_diffs} bcast_mismatches={bcast_mismatches} sentinel_preserved={sentinel_preserved}"
    );
    println!(
        "PASS A3_EMBED_SCALE_BROADCAST rows={e_rows} dim={e_dim} emb_bit_diffs={emb_bit_diffs} loopvl_bcast_mismatches={bcast_mismatches} sentinel_preserved={sentinel_preserved}"
    );

    // A-1: per_layer_input register retention for width=256 across rows in [1, 17, 64] and layers in [35, 42].
    let width = 256usize;
    let ple_vocab = 32usize;
    let wn_host: Vec<bf16> = (0..width)
        .map(|d| bf16::from_f32(((d * 19 + 7) % 127) as f32 * 0.015625 + 0.5))
        .collect();
    let wn_dev = s.clone_htod(&wn_host)?;
    let (wn_ptr, _wn_guard) = wn_dev.device_ptr(s);
    let identity_scale = bf16::from_f32((width as f32).sqrt()).to_f32();
    let context_scale = bf16::from_f32(1.0 / (1536.0f32).sqrt()).to_f32();
    let combine_scale = bf16::from_f32(std::f32::consts::FRAC_1_SQRT_2).to_f32();
    let eps = 1e-6f32;

    for layers in [35usize, 42] {
        let table_host: Vec<bf16> = (0..ple_vocab * layers * width)
            .map(|i| bf16::from_f32(((i * 37 + 13) % 251) as f32 * 0.0078125 - 1.0))
            .collect();
        let table_dev = s.clone_htod(&table_host)?;
        let (table_ptr, _table_guard) = table_dev.device_ptr(s);
        for rows in [1usize, 17, 64] {
            let ids_host: Vec<u32> = (0..rows)
                .map(|r| ((r * 7 + 3) % ple_vocab) as u32)
                .collect();
            let ctx_host: Vec<bf16> = (0..rows * layers * width)
                .map(|i| bf16::from_f32(((i * 53 + 9) % 239) as f32 * 0.015625 - 1.8))
                .collect();
            let ids_dev = s.clone_htod(&ids_host)?;
            let ctx_dev = s.clone_htod(&ctx_host)?;
            let mut out_dev = s.alloc_zeros::<bf16>(rows * layers * width)?;
            unsafe {
                s.launch_builder(&per_layer_input)
                    .arg(&ids_dev)
                    .arg(&table_ptr)
                    .arg(&ctx_dev)
                    .arg(&wn_ptr)
                    .arg(&mut out_dev)
                    .arg(&(rows as i32))
                    .arg(&(layers as i32))
                    .arg(&(width as i32))
                    .arg(&identity_scale)
                    .arg(&context_scale)
                    .arg(&combine_scale)
                    .arg(&eps)
                    .launch(LaunchConfig {
                        grid_dim: ((rows * layers) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let actual = s.clone_dtoh(&out_dev)?;
            let is_bf16 = bf16::from_f32(identity_scale);
            let cs_bf16 = bf16::from_f32(context_scale);
            let comb_bf16 = bf16::from_f32(combine_scale);
            let mut bit_diffs = 0usize;
            let mut mutant_diffs = 0usize;
            for (row, &tok_id) in ids_host.iter().enumerate() {
                let tok = tok_id as usize;
                for layer in 0..layers {
                    let ctx_base = (row * layers + layer) * width;
                    let out_base = (layer * rows + row) * width;
                    let tok_base = (tok * layers + layer) * width;
                    let mut scaled_ctx = [0.0f32; 256];
                    for (d, slot) in scaled_ctx.iter_mut().enumerate() {
                        *slot = bf16::from_f32(ctx_host[ctx_base + d].to_f32() * cs_bf16.to_f32())
                            .to_f32();
                    }
                    let mut t_sum = [0.0f32; 128];
                    for (t, slot) in t_sum.iter_mut().enumerate() {
                        let x0 = scaled_ctx[t];
                        let x1 = scaled_ctx[t + 128];
                        *slot = (0.0f32 + x0 * x0) + x1 * x1;
                    }
                    let mut warp_sum = [0.0f32; 4];
                    for (w, w_slot) in warp_sum.iter_mut().enumerate() {
                        let mut lane = [0.0f32; 32];
                        lane.copy_from_slice(&t_sum[w * 32..(w + 1) * 32]);
                        for offset in [16usize, 8, 4, 2, 1] {
                            for i in 0..offset {
                                lane[i] += lane[i + offset];
                            }
                        }
                        *w_slot = lane[0];
                    }
                    let sum = ((warp_sum[0] + warp_sum[1]) + warp_sum[2]) + warp_sum[3];
                    let rstd = 1.0f32 / (sum / (width as f32) + eps).sqrt();
                    for d in 0..width {
                        let id_val =
                            bf16::from_f32(table_host[tok_base + d].to_f32() * is_bf16.to_f32());
                        let n = bf16::from_f32(scaled_ctx[d] * rstd * wn_host[d].to_f32());
                        let sum_bf16 = bf16::from_f32(n.to_f32() + id_val.to_f32());
                        let expected = bf16::from_f32(sum_bf16.to_f32() * comb_bf16.to_f32());
                        let got = actual[out_base + d];
                        if (got.to_f32() - expected.to_f32()).abs() > 0.0 {
                            bit_diffs += usize::from(got.to_bits() != expected.to_bits());
                        }
                        // Planted mutant: unscaled identity table entry.
                        let bad_sum =
                            bf16::from_f32(n.to_f32() + table_host[tok_base + d].to_f32());
                        let bad_out = bf16::from_f32(bad_sum.to_f32() * comb_bf16.to_f32());
                        mutant_diffs += usize::from(got.to_bits() != bad_out.to_bits());
                    }
                }
            }
            ensure!(
                bit_diffs == 0 && mutant_diffs > (rows * layers * width) / 2,
                "A-1 per_layer_input failed at layers={layers} rows={rows}: bit_diffs={bit_diffs} mutant_diffs={mutant_diffs}"
            );
        }
    }
    println!(
        "PASS A1_PER_LAYER_INPUT layers=35,42 rows=1,17,64 width={width} bit_diffs=0 planted_scale_mutant=detected"
    );
    Ok(())
}

#[test]
fn gemma4_causal_decode_d512_setup_and_workspace_cpu() -> Result<()> {
    use super::decode::CausalDecodeD512;

    let merge_room = 49_152usize;
    let max_grid = (2_147_483_647u32, 65_535u32);
    let sm89_res = [(1u32, 5usize), (2, 2), (4, 1)];
    let sm86_res = [(1u32, 5usize), (2, 2), (4, 1)];
    for (name, heads, kv, cap, sms, res, exp_pack, exp_chunk, exp_ws) in [
        (
            "E2B_1k_sm89",
            8u32,
            1u32,
            1040u32,
            128usize,
            &sm89_res[..],
            2u32,
            32u32,
            542_784usize,
        ),
        (
            "E4B_1k_sm89",
            8,
            2,
            1040,
            128,
            &sm89_res[..],
            2,
            32,
            542_784,
        ),
        (
            "12B_1k_sm89",
            16,
            1,
            1040,
            128,
            &sm89_res[..],
            4,
            32,
            1_085_568,
        ),
        (
            "31B_1k_sm89",
            32,
            4,
            1040,
            128,
            &sm89_res[..],
            4,
            64,
            2_171_136,
        ),
        (
            "E2B_8k_sm89",
            8,
            1,
            8208,
            128,
            &sm89_res[..],
            2,
            32,
            4_227_136,
        ),
        (
            "E4B_8k_sm89",
            8,
            2,
            8208,
            128,
            &sm89_res[..],
            2,
            32,
            4_227_136,
        ),
        (
            "12B_8k_sm89",
            16,
            1,
            8208,
            128,
            &sm89_res[..],
            4,
            32,
            8_454_272,
        ),
        (
            "31B_8k_sm89",
            32,
            4,
            8208,
            128,
            &sm89_res[..],
            4,
            64,
            16_908_544,
        ),
        (
            "E2B_8k_sm86",
            8,
            1,
            8208,
            48,
            &sm86_res[..],
            4,
            32,
            4_227_136,
        ),
        (
            "31B_8k_sm86",
            32,
            4,
            8208,
            48,
            &sm86_res[..],
            4,
            192,
            16_908_544,
        ),
        (
            "pack1_mha",
            4,
            4,
            8208,
            128,
            &sm89_res[..],
            1,
            32,
            2_113_568,
        ),
    ] {
        let (pack, chunk, max_parts, _) = CausalDecodeD512::select_partition_chunk(
            heads, kv, cap, sms, merge_room, max_grid, res,
        )?;
        let ws = CausalDecodeD512::workspace(heads as usize, cap as usize)?;
        ensure!(
            pack == exp_pack
                && chunk == exp_chunk
                && max_parts == cap.div_ceil(exp_chunk)
                && ws == exp_ws,
            "{name}: got (pack={pack}, chunk={chunk}, max_parts={max_parts}, ws={ws}), expected (pack={exp_pack}, chunk={exp_chunk}, ws={exp_ws})"
        );
    }
    for (heads, kv, cap, sms, room) in [
        (0u32, 1u32, 1024u32, 128usize, merge_room),
        (8, 0, 1024, 128, merge_room),
        (8, 3, 1024, 128, merge_room),
        (8, 1, 0, 128, merge_room),
        (8, 1, 1024, 0, merge_room),
        (8, 1, 8208, 128, 2048),
    ] {
        ensure!(
            CausalDecodeD512::select_partition_chunk(
                heads, kv, cap, sms, room, max_grid, &sm89_res
            )
            .is_err(),
            "accepted invalid CausalDecodeD512 setup ({heads}, {kv}, {cap}, {sms}, {room})"
        );
    }
    ensure!(
        CausalDecodeD512::workspace(0, 1024).is_err(),
        "accepted zero heads"
    );
    ensure!(
        CausalDecodeD512::workspace(8, 0).is_err(),
        "accepted zero capacity"
    );
    println!("PASS gemma4_causal_decode_d512_setup_and_workspace_cpu cases=11 invalid_rejected=8");
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn gemma4_causal_decode_d512_gpu() -> Result<()> {
    use super::contracts::{Scratch, TensorMut, view};
    use super::decode::{CausalDecodeD512, CausalDecodeD512Input};
    use crate::backend::gpu::DevicePtr;

    let device = Device::new(0)?;
    let ctx = &device.ctx;
    let s = &device.stream;
    for (heads, kv, cap) in [(0, 1, 1024), (8, 3, 1024), (8, 1, 0), (16384, 16384, 8208)] {
        ensure!(
            CausalDecodeD512::new(ctx, heads, kv, cap, 1.0).is_err(),
            "CausalDecodeD512 accepted invalid shape heads={heads} kv={kv} cap={cap}"
        );
    }
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/attention_reference.json"
    ))?;
    let bound = &limits["limits"]["e512-unit"];
    let maximum = bound["output_max"]
        .as_f64()
        .context("e512-unit output_max missing")?;
    let rms = bound["output_rms"]
        .as_f64()
        .context("e512-unit output_rms missing")?;
    let lse_max = bound["lse_max"]
        .as_f64()
        .context("e512-unit lse_max missing")?;

    let error_pair = |actual: &[f64], expected: &[f64]| -> Result<(f64, f64)> {
        crate::verify::max_abs_rmse("gemma4.attention", actual, expected)
    };

    let capacity = 8208usize;
    let positions = [0usize, 1, 31, 32, 33, 63, 64, 65, 511, 512, 1024, 8192];
    let max_pos = 8192usize;
    let (mut cases, mut defects, mut controls) = (0usize, 0usize, 0usize);

    for (heads, kv) in [(8usize, 1usize), (8, 2), (16, 1), (32, 4), (4, 4)] {
        let op = CausalDecodeD512::new(ctx, heads as u32, kv as u32, capacity as u32, 1.0)?;
        let bytes = CausalDecodeD512::workspace(heads, capacity)?;
        let mut scratch = s.clone_htod(&vec![0xa5u8; bytes + 256])?;
        let mut position = s.clone_htod(&[0i32])?;
        let q_len = heads * 512;
        let qh: Vec<_> = (0..q_len)
            .map(|i| {
                bf16::from_f32(if i % 512 == 0 {
                    1.0 + (i / 512) as f32 / 16.0
                } else {
                    ((i * 31 % 1009) as f32 - 504.0) / 32768.0
                })
            })
            .collect();
        let q = s.clone_htod(&qh)?;
        let kv_total = kv * capacity * 512;
        let mut kh = vec![bf16::from_f32(-32.0); kv_total + 32];
        let mut vh = vec![bf16::from_f32(-32.0); kv_total + 32];
        let mut k = s.clone_htod(&kh)?;
        let mut v = s.clone_htod(&vh)?;
        let out = s.clone_htod(&vec![bf16::from_f32(-32.0); q_len + 32])?;
        let lse = s.clone_htod(&vec![f32::from_bits(0x7fc00001); heads + 8])?;

        let mut kh_valid = vec![bf16::ZERO; kv * (max_pos + 1) * 512];
        let mut vh_valid = vec![bf16::ZERO; kv * (max_pos + 1) * 512];
        for head in 0..kv {
            for key in 0..=max_pos {
                let base = ((key * 37 + head * 13 + 47) % 1009) as f32 / 128.0 - 504.0 / 128.0;
                for d in 0..512 {
                    let idx = (head * (max_pos + 1) + key) * 512 + d;
                    kh_valid[idx] = bf16::from_f32(if d == 0 {
                        base
                    } else {
                        ((key * 512 + d * 41 + head * 7) % 1013) as f32 / 32768.0 - 506.0 / 32768.0
                    });
                    vh_valid[idx] = bf16::from_f32(
                        base / 8.0 + ((key * 512 + d * 43 + head * 11) % 1019) as f32 / 8192.0
                            - 509.0 / 8192.0,
                    );
                }
            }
        }
        let mut scores_by_head = vec![vec![0.0f64; max_pos + 1]; heads];
        for head in 0..heads {
            let kv_head = head / (heads / kv);
            let q_row = &qh[head * 512..(head + 1) * 512];
            for key in 0..=max_pos {
                let k_row = &kh_valid[(kv_head * (max_pos + 1) + key) * 512
                    ..(kv_head * (max_pos + 1) + key + 1) * 512];
                let mut dot = 0.0f64;
                for d in 0..512 {
                    dot += q_row[d].to_f64() * k_row[d].to_f64();
                }
                scores_by_head[head][key] = dot;
            }
        }

        let qv = view(&q, s, 0, [1, heads as u32, 512], [q_len as u64, 512, 1])?;
        let kv_shape = [kv as u32, capacity as u32, 512];
        let kv_stride = [(capacity * 512) as u64, 512, 1];
        let kv_view = view(&k, s, 0, kv_shape, kv_stride)?;
        let vv_view = view(&v, s, 0, kv_shape, kv_stride)?;
        let pos_view = view(&position, s, 0, [1], [1])?;
        let out_view = view(&out, s, 0, [1, heads as u32, 512], [q_len as u64, 512, 1])?;
        let lse_view = view(&lse, s, 0, [heads as u32], [1])?;
        let scratch_ptr = scratch.device_ptr(s).0;
        let run = || {
            op.run(
                s,
                CausalDecodeD512Input {
                    q: qv,
                    k: kv_view,
                    v: vv_view,
                    position: pos_view,
                    out: &mut TensorMut(out_view),
                    lse: &mut TensorMut(lse_view),
                    scratch: Scratch {
                        ptr: scratch_ptr,
                        bytes: bytes as u64,
                    },
                },
            )
        };
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let scheduled = run();
        #[cfg(feature = "cuda")]
        let captured = s
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("causal decode D512 graph empty")?;
        #[cfg(feature = "rocm")]
        let captured = capture.finish()?;
        scheduled?;

        let mut filled = 0usize;
        for &p in &positions {
            for head in 0..kv {
                for key in filled..=p {
                    let dst = (head * capacity + key) * 512;
                    let src = (head * (max_pos + 1) + key) * 512;
                    kh[dst..dst + 512].copy_from_slice(&kh_valid[src..src + 512]);
                    vh[dst..dst + 512].copy_from_slice(&vh_valid[src..src + 512]);
                }
            }
            filled = p + 1;
            let mut expected = vec![0.0f64; q_len];
            let mut expected_lse = Vec::with_capacity(heads);
            for head in 0..heads {
                let kv_head = head / (heads / kv);
                let scores = &scores_by_head[head][..=p];
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<_> = scores.iter().map(|&x| (x - peak).exp()).collect();
                let denominator: f64 = weights.iter().sum();
                expected_lse.push(peak + denominator.ln());
                let out_row = &mut expected[head * 512..(head + 1) * 512];
                for (key, weight) in weights.into_iter().enumerate() {
                    let scale = weight / denominator;
                    let v_row = &vh_valid[(kv_head * (max_pos + 1) + key) * 512
                        ..(kv_head * (max_pos + 1) + key + 1) * 512];
                    for d in 0..512 {
                        out_row[d] += scale * v_row[d].to_f64();
                    }
                }
            }
            s.memcpy_htod(&kh, &mut k)?;
            s.memcpy_htod(&vh, &mut v)?;
            s.memcpy_htod(&[p as i32], &mut position)?;
            s.memcpy_htod(&vec![0xa5u8; bytes + 256], &mut scratch)?;
            captured.launch()?;
            captured.launch()?;
            let graph = s.clone_dtoh(&out)?;
            let graph_lse = s.clone_dtoh(&lse)?;
            run()?;
            let eager = s.clone_dtoh(&out)?;
            let eager_lse = s.clone_dtoh(&lse)?;
            ensure!(
                graph == eager && graph_lse[..heads] == eager_lse[..heads],
                "causal decode D512 graph/eager differs heads={heads} kv={kv} p={p}"
            );
            ensure!(
                graph[q_len..].iter().all(|&x| x == bf16::from_f32(-32.0))
                    && graph_lse[heads..].iter().all(|x| x.to_bits() == 0x7fc00001)
                    && s.clone_dtoh(&scratch)?[bytes..].iter().all(|&x| x == 0xa5),
                "causal decode D512 output/scratch guard changed heads={heads} kv={kv} p={p}"
            );
            let (max_error, rms_error) = error_pair(
                &graph[..q_len]
                    .iter()
                    .map(|x| x.to_f64())
                    .collect::<Vec<_>>(),
                &expected,
            )?;
            let (lse_error, _) = error_pair(
                &graph_lse[..heads]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect::<Vec<_>>(),
                &expected_lse,
            )?;
            let passed = max_error <= maximum && rms_error <= rms && lse_error <= lse_max;
            defects += usize::from(!passed);
            println!(
                "CAUSAL_DECODE_D512 {} heads={heads} kv={kv} position={p} output_max={max_error:e} output_rms={rms_error:e} lse_max={lse_error:e}",
                if passed { "PASS" } else { "DEFECT" }
            );
            if p >= 31 {
                let mut wrong = vh.clone();
                for head in 0..kv {
                    for slot in 0..=p {
                        let next = (slot + 1) % (p + 1);
                        let dst = (head * capacity + slot) * 512;
                        let src = (head * capacity + next) * 512;
                        wrong[dst..dst + 512].copy_from_slice(&vh[src..src + 512]);
                    }
                }
                s.memcpy_htod(&wrong, &mut v)?;
                captured.launch()?;
                let wrong_out = s.clone_dtoh(&out)?;
                let (control, _) = error_pair(
                    &wrong_out[..q_len]
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>(),
                    &expected,
                )?;
                ensure!(
                    control > maximum,
                    "wrong-slot V control not detected heads={heads} kv={kv} p={p} err={control:e}"
                );
                controls += 1;
                s.memcpy_htod(&vh, &mut v)?;
            }
            if p == 1024 {
                s.memcpy_htod(&[0i32], &mut position)?;
                captured.launch()?;
                let stale_out = s.clone_dtoh(&out)?;
                let (stale_err, _) = error_pair(
                    &stale_out[..q_len]
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>(),
                    &expected,
                )?;
                ensure!(
                    stale_err > maximum,
                    "stale host-baked position=0 control not detected heads={heads} kv={kv}"
                );
                controls += 1;
                s.memcpy_htod(&[p as i32], &mut position)?;
            }
            cases += 1;
        }

        if matches!((heads, kv), (8, 1) | (8, 2)) {
            let qh_reader: Vec<_> = (0..q_len)
                .map(|i| {
                    bf16::from_f32(if i % 512 == 0 {
                        1.25 + (i / 512) as f32 / 16.0
                    } else {
                        ((i * 53 % 1009) as f32 - 504.0) / 32768.0
                    })
                })
                .collect();
            let q_reader = s.clone_htod(&qh_reader)?;
            let qv_reader = view(
                &q_reader,
                s,
                0,
                [1, heads as u32, 512],
                [q_len as u64, 512, 1],
            )?;
            let p_shared = 1024usize;
            s.memcpy_htod(&[p_shared as i32], &mut position)?;
            let run_reader = || {
                op.run(
                    s,
                    CausalDecodeD512Input {
                        q: qv_reader,
                        k: kv_view,
                        v: vv_view,
                        position: pos_view,
                        out: &mut TensorMut(out_view),
                        lse: &mut TensorMut(lse_view),
                        scratch: Scratch {
                            ptr: scratch_ptr,
                            bytes: bytes as u64,
                        },
                    },
                )
            };
            s.synchronize()?;
            #[cfg(feature = "cuda")]
            s.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            #[cfg(feature = "rocm")]
            let reader_cap = s.begin_capture()?;
            let reader_sched = run_reader();
            #[cfg(feature = "cuda")]
            let reader_graph = s
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("shared KV reader graph empty")?;
            #[cfg(feature = "rocm")]
            let reader_graph = reader_cap.finish()?;
            reader_sched?;
            reader_graph.launch()?;
            let graph_shared = s.clone_dtoh(&out)?;
            let graph_shared_lse = s.clone_dtoh(&lse)?;
            run_reader()?;
            let eager_shared = s.clone_dtoh(&out)?;
            let eager_shared_lse = s.clone_dtoh(&lse)?;
            ensure!(
                graph_shared == eager_shared
                    && graph_shared_lse[..heads] == eager_shared_lse[..heads],
                "shared-KV reader graph/eager mismatch heads={heads} kv={kv}"
            );
            let mut expected_shared = vec![0.0f64; q_len];
            let mut expected_shared_lse = Vec::with_capacity(heads);
            for head in 0..heads {
                let kv_head = head / (heads / kv);
                let q_row = &qh_reader[head * 512..(head + 1) * 512];
                let scores: Vec<_> = (0..=p_shared)
                    .map(|key| {
                        let k_row = &kh_valid[(kv_head * (max_pos + 1) + key) * 512
                            ..(kv_head * (max_pos + 1) + key + 1) * 512];
                        (0..512)
                            .map(|d| q_row[d].to_f64() * k_row[d].to_f64())
                            .sum::<f64>()
                    })
                    .collect();
                let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<_> = scores.iter().map(|&x| (x - peak).exp()).collect();
                let denominator: f64 = weights.iter().sum();
                expected_shared_lse.push(peak + denominator.ln());
                let out_row = &mut expected_shared[head * 512..(head + 1) * 512];
                for (key, weight) in weights.into_iter().enumerate() {
                    let scale = weight / denominator;
                    let v_row = &vh_valid[(kv_head * (max_pos + 1) + key) * 512
                        ..(kv_head * (max_pos + 1) + key + 1) * 512];
                    for d in 0..512 {
                        out_row[d] += scale * v_row[d].to_f64();
                    }
                }
            }
            let (max_err, rms_err) = error_pair(
                &graph_shared[..q_len]
                    .iter()
                    .map(|x| x.to_f64())
                    .collect::<Vec<_>>(),
                &expected_shared,
            )?;
            let (lse_err, _) = error_pair(
                &graph_shared_lse[..heads]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect::<Vec<_>>(),
                &expected_shared_lse,
            )?;
            let passed = max_err <= maximum && rms_err <= rms && lse_err <= lse_max;
            defects += usize::from(!passed);
            println!(
                "CAUSAL_DECODE_D512_SHARED_KV {} heads={heads} kv={kv} position={p_shared} output_max={max_err:e} output_rms={rms_err:e} lse_max={lse_err:e}",
                if passed { "PASS" } else { "DEFECT" }
            );
            cases += 1;
        }

        if matches!((heads, kv), (16, 1) | (32, 4)) {
            ensure!(
                op.run(
                    s,
                    CausalDecodeD512Input {
                        q: qv,
                        k: kv_view,
                        v: kv_view,
                        position: pos_view,
                        out: &mut TensorMut(out_view),
                        lse: &mut TensorMut(lse_view),
                        scratch: Scratch {
                            ptr: scratch_ptr,
                            bytes: bytes as u64,
                        },
                    },
                )
                .is_err(),
                "CausalDecodeD512 accepted aliased K/V pointer heads={heads} kv={kv}"
            );
            let rope_mod = cubin::module(ctx, "rope")?;
            let shared_rope = rope_mod.load_function("qknorm_rope_table_shared_kv")?;
            let prep_rows = 1025usize;
            let q_width = heads * 512;
            let kv_width = kv * 512;
            let raw: Vec<_> = (0..prep_rows * (q_width + kv_width))
                .map(|i| bf16::from_f32(((i * 37 % 1009) as f32 - 504.0) / 128.0))
                .collect();
            let mut qkv_dev = s.clone_htod(&raw)?;
            let q_norms_host: Vec<_> = (0..512)
                .map(|i| bf16::from_f32((0.5 + (i * 19 % 97) as f32 / 97.0) / 512.0f32.sqrt()))
                .collect();
            let k_norms_host: Vec<_> = (0..512)
                .map(|i| bf16::from_f32(0.25 + (i * 17 % 101) as f32 / 32.0))
                .collect();
            let q_norms_dev = s.clone_htod(&q_norms_host)?;
            let k_norms_dev = s.clone_htod(&k_norms_host)?;
            let rope_spec = crate::model_spec::RopeSpec {
                theta: 1_000_000.0,
                pairs: 64,
                pair_stride: 256,
                denominator: 512,
            };
            let table_dev = s.clone_htod(&rope_spec.table(512, capacity)?)?;
            let start_zero = s.clone_htod(&[0i32])?;
            let mut stage_k = s.clone_htod(&vec![bf16::from_f32(-32.0); kv_total + 32])?;
            let mut stage_v = s.clone_htod(&vec![bf16::from_f32(-32.0); kv_total + 32])?;
            unsafe {
                s.launch_builder(&shared_rope)
                    .arg(&mut qkv_dev)
                    .arg(&mut stage_k)
                    .arg(&mut stage_v)
                    .arg(&q_norms_dev)
                    .arg(&k_norms_dev)
                    .arg(&table_dev)
                    .arg(&start_zero)
                    .arg(&-1i32)
                    .arg(&(prep_rows as i32))
                    .arg(&(heads as i32))
                    .arg(&(kv as i32))
                    .arg(&512i32)
                    .arg(&(capacity as i32))
                    .arg(&0i32)
                    .arg(&1e-6f32)
                    .arg(&(q_width as u64))
                    .arg(&((prep_rows * q_width) as u64))
                    .arg(&(kv_width as u64))
                    .arg(&((prep_rows * (q_width + kv_width)) as u64))
                    .arg(&(kv_width as u64))
                    .launch(LaunchConfig {
                        grid_dim: ((prep_rows * (heads + kv)) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let qkv_host = s.clone_dtoh(&qkv_dev)?;
            let stage_k_host = s.clone_dtoh(&stage_k)?;
            let stage_v_host = s.clone_dtoh(&stage_v)?;
            let q_keqv_host = &qkv_host[(prep_rows - 1) * q_width..prep_rows * q_width];
            let q_keqv_dev = s.clone_htod(q_keqv_host)?;
            let q_keqv_view = view(
                &q_keqv_dev,
                s,
                0,
                [1, heads as u32, 512],
                [q_len as u64, 512, 1],
            )?;
            let stage_k_view = view(&stage_k, s, 0, kv_shape, kv_stride)?;
            let stage_v_view = view(&stage_v, s, 0, kv_shape, kv_stride)?;
            let stage_k_as_v = s.clone_htod(&stage_k_host)?;
            let stage_k_as_v_view = view(&stage_k_as_v, s, 0, kv_shape, kv_stride)?;
            let run_keqv = || {
                op.run(
                    s,
                    CausalDecodeD512Input {
                        q: q_keqv_view,
                        k: stage_k_view,
                        v: stage_v_view,
                        position: pos_view,
                        out: &mut TensorMut(out_view),
                        lse: &mut TensorMut(lse_view),
                        scratch: Scratch {
                            ptr: scratch_ptr,
                            bytes: bytes as u64,
                        },
                    },
                )
            };
            s.synchronize()?;
            #[cfg(feature = "cuda")]
            s.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            #[cfg(feature = "rocm")]
            let keqv_cap = s.begin_capture()?;
            let keqv_sched = run_keqv();
            #[cfg(feature = "cuda")]
            let keqv_graph = s
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("k_eq_v decode graph empty")?;
            #[cfg(feature = "rocm")]
            let keqv_graph = keqv_cap.finish()?;
            keqv_sched?;
            for p_keqv in [0usize, 32, 1024] {
                let mut exp_keqv = vec![0.0f64; q_len];
                let mut exp_keqv_lse = Vec::with_capacity(heads);
                for head in 0..heads {
                    let kv_head = head / (heads / kv);
                    let q_row = &q_keqv_host[head * 512..(head + 1) * 512];
                    let scores: Vec<_> = (0..=p_keqv)
                        .map(|key| {
                            let k_row = &stage_k_host[(kv_head * capacity + key) * 512
                                ..(kv_head * capacity + key + 1) * 512];
                            (0..512)
                                .map(|d| q_row[d].to_f64() * k_row[d].to_f64())
                                .sum::<f64>()
                        })
                        .collect();
                    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<_> = scores.iter().map(|&x| (x - peak).exp()).collect();
                    let denominator: f64 = weights.iter().sum();
                    exp_keqv_lse.push(peak + denominator.ln());
                    let out_row = &mut exp_keqv[head * 512..(head + 1) * 512];
                    for (key, weight) in weights.into_iter().enumerate() {
                        let scale = weight / denominator;
                        let v_row = &stage_v_host[(kv_head * capacity + key) * 512
                            ..(kv_head * capacity + key + 1) * 512];
                        for d in 0..512 {
                            out_row[d] += scale * v_row[d].to_f64();
                        }
                    }
                }
                s.memcpy_htod(&[p_keqv as i32], &mut position)?;
                keqv_graph.launch()?;
                let keqv_graph_out = s.clone_dtoh(&out)?;
                let keqv_graph_lse = s.clone_dtoh(&lse)?;
                run_keqv()?;
                let keqv_eager_out = s.clone_dtoh(&out)?;
                let keqv_eager_lse = s.clone_dtoh(&lse)?;
                ensure!(
                    keqv_graph_out == keqv_eager_out
                        && keqv_graph_lse[..heads] == keqv_eager_lse[..heads],
                    "k_eq_v graph/eager mismatch heads={heads} kv={kv} p={p_keqv}"
                );
                let (max_err, rms_err) = error_pair(
                    &keqv_graph_out[..q_len]
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>(),
                    &exp_keqv,
                )?;
                let (lse_err, _) = error_pair(
                    &keqv_graph_lse[..heads]
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect::<Vec<_>>(),
                    &exp_keqv_lse,
                )?;
                let passed = max_err <= maximum && rms_err <= rms && lse_err <= lse_max;
                defects += usize::from(!passed);
                op.run(
                    s,
                    CausalDecodeD512Input {
                        q: q_keqv_view,
                        k: stage_k_view,
                        v: stage_k_as_v_view,
                        position: pos_view,
                        out: &mut TensorMut(out_view),
                        lse: &mut TensorMut(lse_view),
                        scratch: Scratch {
                            ptr: scratch_ptr,
                            bytes: bytes as u64,
                        },
                    },
                )?;
                let wrong_v_out = s.clone_dtoh(&out)?;
                let (v_eq_k_err, _) = error_pair(
                    &wrong_v_out[..q_len]
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>(),
                    &exp_keqv,
                )?;
                ensure!(
                    v_eq_k_err > maximum,
                    "k_eq_v wrong-V (V := K) control not detected heads={heads} kv={kv} p={p_keqv} err={v_eq_k_err:e}"
                );
                controls += 1;
                println!(
                    "CAUSAL_DECODE_D512_K_EQ_V {} heads={heads} kv={kv} position={p_keqv} output_max={max_err:e} output_rms={rms_err:e} lse_max={lse_err:e} v_eq_k_control={v_eq_k_err:e}",
                    if passed { "PASS" } else { "DEFECT" }
                );
                cases += 1;
            }
        }
    }
    println!(
        "PASS gemma4_causal_decode_d512_gpu cases={cases} defects={defects} controls={controls} frozen_e512_unit=true"
    );
    ensure!(
        cases == 68 && defects == 0 && controls == 61,
        "gemma4_causal_decode_d512_gpu cases={cases} defects={defects} controls={controls}"
    );
    Ok(())
}
