use crate::backend::gpu::Device;
use crate::backend::gpu::cubin;
use crate::backend::gpu::{LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;

#[test]
#[ignore = "requires a GPU"]
fn gemma4_decode_launch_and_byte_reductions_gpu() -> Result<()> {
    use crate::backend::gpu::Device;
    use crate::backend::gpu::cubin;
    use crate::backend::gpu::engine::mixer_state::StateStore;
    use crate::backend::gpu::ops::common::flat;
    use crate::backend::gpu::ops::common::grid;
    use crate::backend::gpu::{DevicePtr, LaunchConfig, PushKernelArg};

    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let act_mod = cubin::module(&device.ctx, "act")?;
    let sample_mod = cubin::module(&device.ctx, "sample")?;
    let embed_mod = cubin::module(&device.ctx, "embed")?;
    let common_mod = cubin::module(&device.ctx, "q38_common")?;

    let softcap = act_mod.load_function("softcap")?;
    let argmax = sample_mod.load_function("argmax")?;
    let softcap_argmax = sample_mod.load_function("softcap_argmax")?;
    let embed_scale_broadcast = embed_mod.load_function("embed_scale_broadcast")?;
    let per_layer_input = embed_mod.load_function("per_layer_input")?;
    let q38_advance = common_mod.load_function("q38_advance")?;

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
            s.clone_dtoh(&staged).context("softcap readback failed")
        };
        let unfused_host = s.clone_dtoh(&unfused)?;
        let fused_raw = s.clone_dtoh(&fused)?;
        let read1 = read_softcapped(&fused)?;
        let read2 = read_softcapped(&fused)?;
        let raw_preserved = crate::test_support::bit_diff(&fused_raw, input) == 0;
        let repeat_diffs = crate::test_support::bit_diff(&unfused_host, &read2);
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
    let graph = crate::backend::gpu::testing::capture(s, || {
        state.advance_sequence(s, &q38_advance, Some(&mut pos_dev), Some(&mut len_dev))
    })?;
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

    // A-3: embed_scale_broadcast numerical oracle, unscaled mutant, null-broadcast skip and LoopVL broadcast.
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
    let expected_emb: Vec<bf16> = (0..e_rows * e_dim)
        .map(|i| {
            let (row, col) = (i / e_dim, i % e_dim);
            let v = if (3..7).contains(&row) {
                visual_host[(row - 3) * e_dim + col]
            } else {
                weight_host[ids_host[row] as usize * e_dim + col]
            };
            bf16::from_f32(v.to_f32() * scale)
        })
        .collect();
    let unscaled_emb: Vec<bf16> = (0..e_rows * e_dim)
        .map(|i| {
            let (row, col) = (i / e_dim, i % e_dim);
            if (3..7).contains(&row) {
                visual_host[(row - 3) * e_dim + col]
            } else {
                weight_host[ids_host[row] as usize * e_dim + col]
            }
        })
        .collect();
    let emb_null_out = s.clone_dtoh(&embedded_null)?;
    let emb_full_out = s.clone_dtoh(&embedded_full)?;
    let bcast_out = s.clone_dtoh(&broadcast_full)?;
    let sentinel_out = s.clone_dtoh(&sentinel_dev)?;
    let emb_oracle_diffs = crate::test_support::bit_diff(&emb_null_out, &expected_emb);
    let emb_unscaled_mutant = crate::test_support::bit_diff(&emb_null_out, &unscaled_emb);
    let emb_bit_diffs = crate::test_support::bit_diff(&emb_null_out, &emb_full_out);
    let bcast_mismatches = bcast_out
        .iter()
        .enumerate()
        .filter(|(i, v)| v.to_bits() != initial_host[i % e_dim].to_bits())
        .count();
    let sentinel_preserved = sentinel_out
        .iter()
        .all(|v| v.to_bits() == sentinel.to_bits());
    ensure!(
        emb_oracle_diffs == 0
            && emb_unscaled_mutant > (e_rows * e_dim) / 2
            && emb_bit_diffs == 0
            && bcast_mismatches == 0
            && sentinel_preserved,
        "A-3 embed_scale_broadcast failed: oracle={emb_oracle_diffs} mutant={emb_unscaled_mutant} emb_bit_diffs={emb_bit_diffs} bcast_mismatches={bcast_mismatches} sentinel_preserved={sentinel_preserved}"
    );
    println!(
        "PASS A3_EMBED_SCALE_BROADCAST rows={e_rows} dim={e_dim} oracle_diffs={emb_oracle_diffs} unscaled_mutant_diffs={emb_unscaled_mutant} emb_bit_diffs={emb_bit_diffs} loopvl_bcast_mismatches={bcast_mismatches} sentinel_preserved={sentinel_preserved}"
    );

    // A-1: per_layer_input register retention for width=256 across (layers, rows) in [(35, 1), (42, 64)].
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

    for (layers, rows) in [(35usize, 1usize), (42, 64)] {
        let table_host: Vec<bf16> = (0..ple_vocab * layers * width)
            .map(|i| bf16::from_f32(((i * 37 + 13) % 251) as f32 * 0.0078125 - 1.0))
            .collect();
        let table_dev = s.clone_htod(&table_host)?;
        let (table_ptr, _table_guard) = table_dev.device_ptr(s);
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
                    *slot =
                        bf16::from_f32(ctx_host[ctx_base + d].to_f32() * cs_bf16.to_f32()).to_f32();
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
                    let bad_sum = bf16::from_f32(n.to_f32() + table_host[tok_base + d].to_f32());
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
    println!(
        "PASS A1_PER_LAYER_INPUT cases=(35,1),(42,64) width={width} bit_diffs=0 planted_scale_mutant=detected"
    );
    Ok(())
}

#[test]
fn gemma4_causal_decode_d512_setup_and_workspace_cpu() -> Result<()> {
    use crate::backend::gpu::ops::attention::decode::CausalDecodeD512;

    let merge_room = 49_152usize;
    let max_grid = (2_147_483_647u32, 65_535u32);
    let res = [(1u32, 5usize), (2, 2), (4, 1)];
    for (name, heads, kv, cap, sms, exp_pack, exp_chunk, exp_ws) in [
        (
            "E2B_1k_sm89",
            8u32,
            1u32,
            1040u32,
            128usize,
            2u32,
            32u32,
            542_784usize,
        ),
        ("E2B_1k_cap1536_sm89", 8, 1, 1536, 128, 2, 32, 789_504),
        (
            "E2B_32k_cap33280_sm89",
            8,
            1,
            33280,
            128,
            2,
            128,
            17_105_920,
        ),
        ("12B_1k_sm89", 16, 1, 1040, 128, 4, 32, 1_085_568),
        ("31B_8k_sm89", 32, 4, 8208, 128, 4, 64, 16_908_544),
        ("31B_8k_sm86", 32, 4, 8208, 48, 4, 192, 16_908_544),
        ("pack1_mha", 4, 4, 8208, 128, 1, 32, 2_113_568),
    ] {
        let (pack, chunk, max_parts, _) = CausalDecodeD512::select_partition_chunk(
            heads, kv, cap, sms, merge_room, max_grid, &res,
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
        (8u32, 3u32, 1024u32, 128usize, merge_room),
        (8, 1, 8208, 128, 2048),
    ] {
        ensure!(
            CausalDecodeD512::select_partition_chunk(heads, kv, cap, sms, room, max_grid, &res)
                .is_err(),
            "accepted invalid CausalDecodeD512 setup ({heads}, {kv}, {cap}, {sms}, {room})"
        );
    }
    ensure!(CausalDecodeD512::workspace(0, 1024).is_err());
    println!("PASS gemma4_causal_decode_d512_setup_and_workspace_cpu cases=7 invalid_rejected=3");
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn gemma4_causal_decode_d512_gpu() -> Result<()> {
    use crate::backend::gpu::DevicePtr;
    use crate::backend::gpu::contracts::Scratch;
    use crate::backend::gpu::contracts::Tensor;
    use crate::backend::gpu::contracts::TensorMut;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::attention::decode::CausalDecodeD512;
    use crate::backend::gpu::ops::attention::decode::CausalDecodeD512Input;

    let device = Device::new(0)?;
    let ctx = &device.ctx;
    let s = &device.stream;
    for (heads, kv, cap) in [(8, 3, 1024), (16384, 16384, 8208)] {
        ensure!(
            CausalDecodeD512::new(ctx, heads, kv, cap, 1.0).is_err(),
            "CausalDecodeD512 accepted invalid shape heads={heads} kv={kv} cap={cap}"
        );
    }
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../tests/fixtures/attention_reference.json"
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
        crate::numerics::verify::max_abs_rmse("gemma4.attention", actual, expected)
    };
    let d512_oracle = |heads: usize,
                       kv: usize,
                       stride_keys: usize,
                       p: usize,
                       q_host: &[bf16],
                       k_host: &[bf16],
                       v_host: &[bf16]|
     -> (Vec<f64>, Vec<f64>) {
        let mut expected = vec![0.0f64; heads * 512];
        let mut expected_lse = Vec::with_capacity(heads);
        for head in 0..heads {
            let kv_head = head / (heads / kv);
            let q_row = &q_host[head * 512..(head + 1) * 512];
            let scores: Vec<_> = (0..=p)
                .map(|key| {
                    let k_row = &k_host[(kv_head * stride_keys + key) * 512
                        ..(kv_head * stride_keys + key + 1) * 512];
                    (0..512)
                        .map(|d| q_row[d].to_f64() * k_row[d].to_f64())
                        .sum::<f64>()
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<_> = scores.iter().map(|&x| (x - peak).exp()).collect();
            let denominator: f64 = weights.iter().sum();
            expected_lse.push(peak + denominator.ln());
            let out_row = &mut expected[head * 512..(head + 1) * 512];
            for (key, weight) in weights.into_iter().enumerate() {
                let scale = weight / denominator;
                let v_row = &v_host
                    [(kv_head * stride_keys + key) * 512..(kv_head * stride_keys + key + 1) * 512];
                for d in 0..512 {
                    out_row[d] += scale * v_row[d].to_f64();
                }
            }
        }
        (expected, expected_lse)
    };

    let (mut cases, mut defects, mut controls) = (0usize, 0usize, 0usize);

    for (capacity, max_pos, positions, heads, kv) in [
        (8208usize, 8192usize, &[0usize, 33, 1024, 8192][..], 4, 4),
        (8208, 8192, &[0, 33, 1024, 8192][..], 8, 1),
        (8208, 8192, &[0, 33, 1024, 8192][..], 32, 4),
        (
            33280usize,
            33279usize,
            &[0usize, 33, 1024, 16384, 32768, 33279][..],
            8,
            1,
        ),
    ] {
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
        let qv = view(&q, s, 0, [1, heads as u32, 512], [q_len as u64, 512, 1])?;
        let kv_shape = [kv as u32, capacity as u32, 512];
        let kv_stride = [(capacity * 512) as u64, 512, 1];
        let kv_view = view(&k, s, 0, kv_shape, kv_stride)?;
        let vv_view = view(&v, s, 0, kv_shape, kv_stride)?;
        let pos_view = view(&position, s, 0, [1], [1])?;
        let out_view = view(&out, s, 0, [1, heads as u32, 512], [q_len as u64, 512, 1])?;
        let lse_view = view(&lse, s, 0, [heads as u32], [1])?;
        let scratch_ptr = scratch.device_ptr(s).0;
        let run_d512 =
            |qv: Tensor<bf16, 3>, kv_v: Tensor<bf16, 3>, vv_v: Tensor<bf16, 3>| -> Result<()> {
                op.run(
                    s,
                    CausalDecodeD512Input {
                        q: qv,
                        k: kv_v,
                        v: vv_v,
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
        let captured = crate::backend::gpu::testing::capture(s, || run_d512(qv, kv_view, vv_view))?;

        let mut filled = 0usize;
        for &p in positions {
            for head in 0..kv {
                for key in filled..=p {
                    let dst = (head * capacity + key) * 512;
                    let src = (head * (max_pos + 1) + key) * 512;
                    kh[dst..dst + 512].copy_from_slice(&kh_valid[src..src + 512]);
                    vh[dst..dst + 512].copy_from_slice(&vh_valid[src..src + 512]);
                }
            }
            filled = p + 1;
            let (expected, expected_lse) =
                d512_oracle(heads, kv, max_pos + 1, p, &qh, &kh_valid, &vh_valid);
            s.memcpy_htod(&kh, &mut k)?;
            s.memcpy_htod(&vh, &mut v)?;
            s.memcpy_htod(&[p as i32], &mut position)?;
            s.memcpy_htod(&vec![0xa5u8; bytes + 256], &mut scratch)?;
            captured.launch()?;
            captured.launch()?;
            let graph = s.clone_dtoh(&out)?;
            let graph_lse = s.clone_dtoh(&lse)?;
            run_d512(qv, kv_view, vv_view)?;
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
            if capacity == 33280 && (heads, kv) == (8, 1) && p == 1024 {
                let mut permuted = qh.clone();
                for d in 0..512 {
                    permuted.swap(d, 512 + d);
                }
                let (permuted_expected, _) =
                    d512_oracle(heads, kv, max_pos + 1, p, &permuted, &kh_valid, &vh_valid);
                let (head_control, _) = error_pair(
                    &graph[..q_len]
                        .iter()
                        .map(|x| x.to_f64())
                        .collect::<Vec<_>>(),
                    &permuted_expected,
                )?;
                ensure!(
                    head_control > maximum,
                    "wrong head index control not detected capacity={capacity} heads={heads} kv={kv} p={p} err={head_control:e}"
                );
                controls += 1;
                println!(
                    "CAUSAL_DECODE_D512_HEAD_CONTROL capacity={capacity} err={head_control:e}"
                );
            }
            cases += 1;
        }

        if (heads, kv) == (32, 4) {
            ensure!(
                run_d512(qv, kv_view, kv_view).is_err(),
                "CausalDecodeD512 accepted aliased K/V pointer heads={heads} kv={kv}"
            );
            let shared_rope =
                cubin::module(ctx, "rope")?.load_function("qknorm_rope_table_shared_kv")?;
            let prep_rows = 1025usize;
            let q_width = heads * 512;
            let kv_width = kv * 512;
            let raw: Vec<_> = (0..prep_rows * (q_width + kv_width))
                .map(|i| bf16::from_f32(((i * 37 % 1009) as f32 - 504.0) / 128.0))
                .collect();
            let mut qkv_dev = s.clone_htod(&raw)?;
            let q_norms_dev = s.clone_htod(
                &(0..512)
                    .map(|i| bf16::from_f32((0.5 + (i * 19 % 97) as f32 / 97.0) / 512.0f32.sqrt()))
                    .collect::<Vec<_>>(),
            )?;
            let k_norms_dev = s.clone_htod(
                &(0..512)
                    .map(|i| bf16::from_f32(0.25 + (i * 17 % 101) as f32 / 32.0))
                    .collect::<Vec<_>>(),
            )?;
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
            let keqv_graph = crate::backend::gpu::testing::capture(s, || {
                run_d512(q_keqv_view, stage_k_view, stage_v_view)
            })?;
            for p_keqv in [0usize, 1024] {
                let (exp_keqv, exp_keqv_lse) = d512_oracle(
                    heads,
                    kv,
                    capacity,
                    p_keqv,
                    q_keqv_host,
                    &stage_k_host,
                    &stage_v_host,
                );
                s.memcpy_htod(&[p_keqv as i32], &mut position)?;
                keqv_graph.launch()?;
                let keqv_graph_out = s.clone_dtoh(&out)?;
                let keqv_graph_lse = s.clone_dtoh(&lse)?;
                run_d512(q_keqv_view, stage_k_view, stage_v_view)?;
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
                run_d512(q_keqv_view, stage_k_view, stage_k_as_v_view)?;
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
        cases == 20 && defects == 0 && controls == 21,
        "gemma4_causal_decode_d512_gpu cases={cases} defects={defects} controls={controls}"
    );
    Ok(())
}
