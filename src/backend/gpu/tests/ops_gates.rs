use super::*;

pub(in crate::backend::gpu) fn copy_gate(
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    gate: &mut Gate,
) -> Result<()> {
    let upload = ctx.new_stream()?;
    let host = pattern(3 * 272, 7);
    let mut source = upload.alloc_zeros::<bf16>(host.len())?;
    #[cfg(feature = "rocm")]
    {
        gate.check(
            "copy.unfenced_read_rejected",
            s.clone_dtoh(&source).is_err(),
        );
        gate.check(
            "copy.unfenced_write_rejected",
            s.memset_zeros(&mut source).is_err(),
        );
        gate.check(
            "copy.unfenced_view_read_rejected",
            s.clone_dtoh(&source.slice(8..40)).is_err(),
        );
        gate.check(
            "copy.unfenced_view_write_rejected",
            s.memset_zeros(&mut source.slice_mut(8..40)).is_err(),
        );
        let mut destination = s.alloc_zeros::<bf16>(host.len())?;
        gate.check(
            "copy.unfenced_dtod_source_rejected",
            s.memcpy_dtod(&source, &mut destination).is_err(),
        );
        gate.check(
            "copy.unfenced_dtod_destination_rejected",
            s.memcpy_dtod(&destination, &mut source).is_err(),
        );
    }
    let mut staging = copy::pinned_zeros::<u8>(ctx, host.len() * 2)?;
    for (bytes, value) in staging
        .as_mut_slice()?
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(&host)
    {
        bytes.copy_from_slice(&value.to_bits().to_le_bytes());
    }
    copy::htod_bytes(&upload, &mut source, 0, &staging, 0, host.len() * 2)?;
    s.wait(&upload.record_event(None)?)?;
    #[cfg(feature = "rocm")]
    source.handoff(s)?;
    gate.check(
        "copy.typed_subview_after_upload_fence",
        s.clone_dtoh(&source.slice(8..40))? == host[8..40],
    );
    let mut target = s.clone_htod(&vec![bf16::from_f32(-9.0); 3 * 288])?;
    copy::columns(
        s,
        &source,
        &mut target,
        copy::Rect {
            rows: 3,
            width: 256,
            src_pitch: 272,
            src_col: 8,
            dst_pitch: 288,
            dst_col: 16,
        },
    )?;
    let got = s.clone_dtoh(&target)?;
    let mut expected = vec![bf16::from_f32(-9.0); 3 * 288];
    for row in 0..3 {
        expected[row * 288 + 16..row * 288 + 272]
            .copy_from_slice(&host[row * 272 + 8..row * 272 + 264]);
    }
    gate.check("copy.pitched_offsets_guards", got == expected);
    #[cfg(feature = "rocm")]
    {
        gate.check(
            "copy.previous_owner_rejected",
            upload.clone_dtoh(&source).is_err(),
        );
        source.handoff(&upload)?;
        upload.memset_zeros(&mut source)?;
        source.handoff(s)?;
        gate.check(
            "copy.handoff_write_order",
            s.clone_dtoh(&source)?.iter().all(|x| x.to_bits() == 0),
        );
        s.memcpy_htod(&host, &mut source)?;
        let ops = ops::Ops::new(ctx)?;
        let mut word = s.alloc_zeros::<i32>(1)?;
        let mut pending = s.launch_builder(&ops.advance);
        // A retained allocation cannot be handed off while a launch owns it.
        pending.arg(&mut word);
        gate.check(
            "copy.handoff_retained_launch_rejected",
            word.handoff(&upload).is_err(),
        );
        drop(pending);
        word.handoff(&upload)?;
        gate.check("copy.handoff_owner", Arc::ptr_eq(word.stream(), &upload));
        ctx.record_err(Err(anyhow::anyhow!("planted resource failure")));
        gate.check(
            "context.deferred_error_propagates",
            ctx.check_err().is_err(),
        );
        gate.check("context.deferred_error_consumed", ctx.check_err().is_ok());
        let table: Vec<i32> = (0..129).flat_map(|p| [p; 3]).collect();
        let table = s.clone_htod(&table)?;
        let metadata = s.clone_htod(&[23i32, 33, 56, 129, 1, 0, 0, 0])?;
        let mut active = s.clone_htod(&[-7i32; 37 * 3 + 7])?;
        let gather = cubin::module(ctx, "q38_vision_io")?.load_function("q38_text_positions")?;
        unsafe {
            s.launch_builder(&gather)
                .arg(&table)
                .arg(&mut active)
                .arg(&metadata)
                .arg(&37u32)
                .launch(ops::grid(1, 256))?;
        }
        let positions = s.clone_dtoh(&active)?;
        gate.check(
            "positions.text_prefix",
            positions[..33 * 3]
                .iter()
                .copied()
                .eq((23..56).flat_map(|p| [p; 3])),
        );
        gate.check(
            "positions.text_tail_guards",
            positions[33 * 3..].iter().all(|&p| p == -7),
        );
    }
    let mut pinned = copy::pinned_zeros::<u8>(ctx, 96)?;
    copy::dtoh_bytes(s, &source, 16, &mut pinned, 8, 64)?;
    s.synchronize()?;
    let bytes = pinned.as_slice()?;
    let expected_bytes: Vec<_> = host[8..40]
        .iter()
        .flat_map(|x| x.to_bits().to_ne_bytes())
        .collect();
    gate.check(
        "copy.pinned_d2h",
        bytes[8..72] == expected_bytes && bytes[..8].iter().chain(&bytes[72..]).all(|&b| b == 0),
    );
    copy::htod_bytes(s, &mut target, 32, &pinned, 8, 64)?;
    s.synchronize()?;
    let got = s.clone_dtoh(&target)?;
    gate.check("copy.pinned_h2d", got[16..48] == host[8..40]);
    s.memcpy_htod(&host[40..72], &mut target.slice_mut(16..48))?;
    expected[16..48].copy_from_slice(&host[40..72]);
    gate.check(
        "copy.typed_mut_subview_guards",
        s.clone_dtoh(&target)? == expected,
    );
    gate.check(
        "copy.bounds",
        copy::columns(
            s,
            &source,
            &mut target,
            copy::Rect {
                rows: 4,
                width: 256,
                src_pitch: 272,
                src_col: 8,
                dst_pitch: 288,
                dst_col: 16,
            },
        )
        .is_err(),
    );
    let mut raw_input = copy::pinned_zeros::<u32>(ctx, 263)?;
    for (i, value) in raw_input.as_mut_slice()?.iter_mut().enumerate() {
        *value = ((i * 17 % 251) as u32) << 16 | (i * 29 % 257) as u32;
    }
    let mut raw_output = copy::pinned_zeros::<u32>(ctx, 263)?;
    let raw_source = s.clone_htod(&[0xa5a5_a5a5u32; 269])?;
    let raw_target = s.clone_htod(&[0x5a5a_5a5au32; 269])?;
    let (src, _src) = raw_source.device_ptr(s);
    let (dst, _dst) = raw_target.device_ptr(s);
    upload.wait(&s.record_event(None)?)?;
    {
        #[cfg(feature = "cuda")]
        use cudarc::driver::HostSlice;
        let (input, _read) = unsafe { raw_input.stream_synced_slice(&upload) };
        // Both allocations are ordered after their initialization and retained through the final fence.
        unsafe { copy::htod_async(src + 12, input, upload.as_ref())? };
    }
    s.wait(&upload.record_event(None)?)?;
    unsafe {
        copy::dtod_raw(dst + 12, src + 12, 263 * 4, s.as_ref())?;
        copy::memset_bytes(dst + 12 + 7 * 4, 0xab, 7, s.as_ref())?;
        copy::memset_words(dst + 12 + 19 * 4, 0x1122_3344, 5, s.as_ref())?;
    }
    let completed = s.record_event(None)?;
    upload.wait(&completed)?;
    {
        #[cfg(feature = "cuda")]
        use cudarc::driver::HostSlice;
        let (output, _write) = unsafe { raw_output.stream_synced_mut_slice(&upload) };
        // The read follows the compute event and the pinned output is unread until synchronization.
        unsafe { copy::dtoh_async(output, dst + 12, upload.as_ref())? };
    }
    #[cfg(feature = "cuda")]
    upload.synchronize()?;
    #[cfg(feature = "rocm")]
    let syncs_before = ctx
        .device_synchronizations
        .load(std::sync::atomic::Ordering::Relaxed);
    let mut raw_expected = raw_input
        .as_slice()?
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    raw_expected[28..35].fill(0xab);
    raw_expected[76..96].copy_from_slice(&0x1122_3344u32.to_le_bytes().repeat(5));
    let raw_actual = raw_output
        .as_slice()?
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    gate.check("copy.raw_fenced_mailbox", raw_actual == raw_expected);
    gate.check("copy.raw_event_complete", completed.try_is_complete()?);
    #[cfg(feature = "rocm")]
    {
        raw_output.as_mut_slice()?;
        gate.check(
            "copy.pinned_access_buffer_event_only",
            ctx.device_synchronizations
                .load(std::sync::atomic::Ordering::Relaxed)
                == syncs_before,
        );
    }
    raw_expected[76] ^= 1;
    gate.check("copy.raw_wrong_word_control", raw_actual != raw_expected);
    let guarded = s.clone_dtoh(&raw_target)?;
    gate.check(
        "copy.raw_guards",
        guarded[..3]
            .iter()
            .chain(&guarded[266..])
            .all(|&v| v == 0x5a5a_5a5a),
    );
    #[cfg(feature = "rocm")]
    gate.check(
        "copy.raw_safe_api_still_rejects_foreign_owner",
        upload.clone_dtoh(&raw_source).is_err(),
    );
    let model = crate::model_spec::ModelSpec::from_llama(&config()?)?;
    let mut state = state::StateStore::new(&model, 129, s)?;
    gate.check(
        "state.bf16_capacity",
        state.kv.len() == 42
            && state
                .kv
                .iter()
                .all(|kv| kv.k.len() == 2 * 129 * 128 && kv.v.len() == kv.k.len()),
    );
    state.reset(s)?;
    #[cfg(feature = "rocm")]
    {
        let info = ctx.device_info()?;
        for name in [
            "gemm_skinny",
            "tcmqa",
            "markov",
            "moe_prefill",
            "vision_attn",
            "gdn_chunkwise",
        ] {
            gate.check(name, info.require_cuda_tensor_ops(name).is_err());
        }
        gate.check(
            "state.compact_unsupported",
            state::StateStore::new_with_format(
                &model,
                129,
                crate::generate::kv::KvFormat::Affine8,
                s,
            )
            .is_err(),
        );
    }
    Ok(())
}

fn rms(input: &[f32], weights: &[bf16]) -> Vec<bf16> {
    let variance = input.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / input.len() as f64;
    let inv = (variance + 1e-6).sqrt().recip();
    input
        .iter()
        .zip(weights)
        .map(|(&x, w)| bf16::from_f32((f64::from(x) * inv * f64::from(w.to_f32())) as f32))
        .collect()
}
pub(in crate::backend::gpu) fn norm_gate(
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    ops: &ops::Ops,
    gate: &mut Gate,
) -> Result<()> {
    let norm = cubin::module(ctx, "norm")?.load_function("rms_norm")?;
    for dim in [2053usize, 2048, 6144] {
        for rows in [1usize, 17, 33] {
            let x = pattern(rows * dim, 3);
            let z = pattern(rows * dim, 8);
            let w = pattern(dim, 11);
            let dx = s.clone_htod(&x)?;
            let dz = s.clone_htod(&z)?;
            let dw = s.clone_htod(&w)?;
            let mut y = s.alloc_zeros::<bf16>(rows * dim)?;
            let mut residual = s.alloc_zeros::<bf16>(rows * dim)?;
            unsafe {
                s.launch_builder(&norm)
                    .arg(&dx)
                    .arg(&dw)
                    .arg(&mut y)
                    .arg(&(rows as i32))
                    .arg(&(dim as i32))
                    .arg(&1e-6f32)
                    .launch(ops::grid(rows, 256))?;
            }
            let expected: Vec<_> = x
                .chunks_exact(dim)
                .flat_map(|row| rms(&row.iter().map(|x| x.to_f32()).collect::<Vec<_>>(), &w))
                .collect();
            gate.compare(
                &format!("norm.{rows}.{dim}"),
                &s.clone_dtoh(&y)?,
                &expected,
                2,
                dim,
            )?;
            for fp32 in [false, true] {
                if fp32 && dim > 2048 {
                    continue;
                }
                let f = if fp32 {
                    &ops.add_norm_fp32
                } else {
                    &ops.add_norm
                };
                unsafe {
                    s.launch_builder(f)
                        .arg(&dx)
                        .arg(&dz)
                        .arg(&dw)
                        .arg(&mut y)
                        .arg(&mut residual)
                        .arg(&(rows as i32))
                        .arg(&(dim as i32))
                        .arg(&1e-6f32)
                        .launch(ops::grid(rows, 256))?;
                }
                let sums: Vec<_> = x
                    .iter()
                    .zip(&z)
                    .map(|(a, b)| a.to_f32() + b.to_f32())
                    .collect();
                let rounded: Vec<_> = sums.iter().map(|&v| bf16::from_f32(v)).collect();
                let consumed: Vec<_> = if fp32 {
                    sums
                } else {
                    rounded.iter().map(|v| v.to_f32()).collect()
                };
                let expected: Vec<_> = consumed
                    .chunks_exact(dim)
                    .flat_map(|row| rms(row, &w))
                    .collect();
                gate.check("norm.residual_bits", s.clone_dtoh(&residual)? == rounded);
                gate.compare(
                    &format!("add_norm.{rows}.{dim}.fp32{fp32}"),
                    &s.clone_dtoh(&y)?,
                    &expected,
                    3,
                    dim,
                )?;
            }
        }
    }
    let rows = 3usize;
    let ids = [3u32, 17, 36];
    let ids_gpu = s.clone_htod(&ids)?;
    for dim in [2048usize, 7168] {
        let embed = pattern(37 * dim, 4);
        let weights = pattern(dim, 9);
        let e = s.clone_htod(&embed)?;
        let w = s.clone_htod(&weights)?;
        let mut x = s.alloc_zeros::<bf16>(rows * dim)?;
        let mut y = s.alloc_zeros::<bf16>(rows * dim)?;
        unsafe {
            s.launch_builder(&ops.embed_rmsnorm)
                .arg(&e)
                .arg(&ids_gpu)
                .arg(&mut x)
                .arg(&w)
                .arg(&mut y)
                .arg(&(rows as i32))
                .arg(&(dim as i32))
                .arg(&1e-6f32)
                .launch(ops::grid(rows, 256))?;
        }
        let gathered: Vec<_> = ids
            .iter()
            .flat_map(|&id| {
                embed[id as usize * dim..(id as usize + 1) * dim]
                    .iter()
                    .copied()
            })
            .collect();
        gate.check(
            &format!("embed.gather.{dim}"),
            s.clone_dtoh(&x)? == gathered,
        );
        let expected: Vec<_> = gathered
            .chunks_exact(dim)
            .flat_map(|row| {
                rms(
                    &row.iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
                    &weights,
                )
            })
            .collect();
        gate.compare(
            &format!("embed.norm.{dim}"),
            &s.clone_dtoh(&y)?,
            &expected,
            2,
            dim,
        )?;
    }
    Ok(())
}

pub(in crate::backend::gpu) fn rope_gate(
    s: &Arc<CudaStream>,
    ops: &ops::Ops,
    gate: &mut Gate,
) -> Result<()> {
    for capacity in [129usize, 4096] {
        for rows in [1usize, 17, 33] {
            for start in [0usize, 127, capacity - rows] {
                if start + rows > capacity {
                    continue;
                }
                let input = pattern(rows * 2560, 19);
                let mut expected = input.clone();
                let sentinel = bf16::from_f32(-7.0);
                let mut ek = vec![sentinel; 2 * capacity * 128];
                let mut ev = ek.clone();
                for row in 0..rows {
                    for head in 0..20 {
                        for dim in 0..64 {
                            let off = row * 2560 + head * 128 + dim;
                            if head < 18 {
                                let angle = (start + row) as f32
                                    / 5000000f32.powf((2 * dim) as f32 / 128.0);
                                let c = bf16::from_f32(angle.cos()).to_f32();
                                let t = bf16::from_f32(angle.sin()).to_f32();
                                let a = input[off].to_f32();
                                let b = input[off + 64].to_f32();
                                let x = bf16::from_f32(
                                    bf16::from_f32(a * c).to_f32() - bf16::from_f32(b * t).to_f32(),
                                );
                                let y = bf16::from_f32(
                                    bf16::from_f32(b * c).to_f32() + bf16::from_f32(a * t).to_f32(),
                                );
                                expected[off] = x;
                                expected[off + 64] = y;
                                if head >= 16 {
                                    let dst = ((head - 16) * capacity + start + row) * 128 + dim;
                                    ek[dst] = x;
                                    ek[dst + 64] = y;
                                }
                            } else {
                                let dst = ((head - 18) * capacity + start + row) * 128 + dim;
                                ev[dst] = input[off];
                                ev[dst + 64] = input[off + 64];
                            }
                        }
                    }
                }
                let mut q = s.clone_htod(&input)?;
                let mut k = s.clone_htod(&vec![sentinel; ek.len()])?;
                let mut v = s.clone_htod(&vec![sentinel; ev.len()])?;
                let pos = s.clone_htod(&[start as i32])?;
                unsafe {
                    s.launch_builder(&ops.rope_kv)
                        .arg(&mut q)
                        .arg(&mut k)
                        .arg(&mut v)
                        .arg(&pos)
                        .arg(&(rows as i32))
                        .arg(&16i32)
                        .arg(&2i32)
                        .arg(&128i32)
                        .arg(&5000000f32)
                        .arg(&(capacity as i32))
                        .launch(ops::flat(rows * 20 * 64))?;
                }
                gate.compare(
                    &format!("rope.qkv.{capacity}.{rows}.{start}"),
                    &s.clone_dtoh(&q)?,
                    &expected,
                    6,
                    128,
                )?;
                let actual_k = s.clone_dtoh(&k)?;
                gate.compare(
                    &format!("rope.k.{capacity}.{rows}.{start}"),
                    &actual_k,
                    &ek,
                    6,
                    128,
                )?;
                gate.check("rope.v_exact", s.clone_dtoh(&v)? == ev);
                gate.check(
                    "rope.untouched_slots",
                    (0..2 * capacity)
                        .filter(|i| !(start..start + rows).contains(&(i % capacity)))
                        .all(|i| {
                            actual_k[i * 128..(i + 1) * 128]
                                .iter()
                                .all(|&x| x == sentinel)
                        }),
                );
            }
        }
    }
    Ok(())
}

pub(in crate::backend::gpu) fn activation_sample(
    s: &Arc<CudaStream>,
    ops: &ops::Ops,
    gate: &mut Gate,
    fp16: bool,
) -> Result<()> {
    use crate::backend::cuda::moe::testing::{physical_half, widen_half};
    use crate::backend::gpu::DevicePtr;
    let dim = 6144usize;
    for rows in [1usize, 17, 33] {
        let input: Vec<bf16> = pattern(rows * 2 * dim, 5)
            .into_iter()
            .map(|w| physical_half(w.to_f32(), fp16))
            .collect();
        let x = s.clone_htod(&input)?;
        let mut y = s.alloc_zeros::<bf16>(rows * dim)?;
        let cfg = ops::silu_mul_grid(rows, dim, x.device_ptr(s).0, y.device_ptr(s).0)?;
        unsafe {
            s.launch_builder(&ops.act)
                .arg(&x)
                .arg(&mut y)
                .arg(&(rows as i32))
                .arg(&(dim as i32))
                .arg(&0i32)
                .launch(cfg)?;
        }
        let actual = s.clone_dtoh(&y)?;
        if fp16 {
            let expected: Vec<bf16> = (0..rows * dim)
                .map(|i| {
                    let r = i / dim;
                    let d = i % dim;
                    let g = widen_half(input[r * 2 * dim + d], true);
                    let u = widen_half(input[r * 2 * dim + dim + d], true);
                    let act = widen_half(physical_half(g / (1.0 + (-g).exp()), true), true);
                    physical_half(act * u, true)
                })
                .collect();
            let worst = actual
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (widen_half(a, true) - widen_half(b, true)).abs())
                .fold(0.0f32, f32::max);
            gate.check(&format!("activation.twice.{rows}.fp16"), worst <= 2.0e-3);
        } else {
            let expected: Vec<_> = (0..rows * dim)
                .map(|i| {
                    let r = i / dim;
                    let d = i % dim;
                    let g = input[r * 2 * dim + d].to_f32();
                    bf16::from_f32(
                        bf16::from_f32(g / (1.0 + (-g).exp())).to_f32()
                            * input[r * 2 * dim + dim + d].to_f32(),
                    )
                })
                .collect();
            gate.compare(
                &format!("activation.twice.{rows}"),
                &actual,
                &expected,
                3,
                1,
            )?;
        }
    }
    let mut values: Vec<bf16> = pattern(130560, 31)
        .into_iter()
        .map(|w| physical_half(w.to_f32(), fp16))
        .collect();
    values[130007] = physical_half(8.0, fp16);
    values[299] = physical_half(4.0, fp16);
    let logits = s.clone_htod(&values)?;
    let mut token = s.alloc_zeros::<u32>(1)?;
    unsafe {
        s.launch_builder(&ops.argmax)
            .arg(&logits)
            .arg(&mut token)
            .arg(&130560i32)
            .launch(ops::grid(1, 1024))?;
    }
    gate.check("sample.argmax_margin4", s.clone_dtoh(&token)? == [130007]);
    let mut position = s.clone_htod(&[127i32])?;
    unsafe {
        s.launch_builder(&ops.advance)
            .arg(&mut position)
            .launch(ops::grid(1, 1))?;
    }
    gate.check("sample.advance", s.clone_dtoh(&position)? == [128]);
    Ok(())
}

fn attention_reference(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    rows: usize,
    start: usize,
    capacity: usize,
    fp16: bool,
) -> Vec<bf16> {
    let masks: Vec<_> = (0..rows)
        .map(|row| u64::MAX >> (63 - row.min(63)))
        .collect();
    masked_attention_reference_physical(q, k, v, start, capacity, &masks, fp16)
}

fn masked_attention_reference(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    start: usize,
    capacity: usize,
    masks: &[u64],
) -> Vec<bf16> {
    masked_attention_reference_physical(q, k, v, start, capacity, masks, false)
}

fn masked_attention_reference_physical(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    start: usize,
    capacity: usize,
    masks: &[u64],
    fp16: bool,
) -> Vec<bf16> {
    use crate::backend::cuda::moe::testing::{physical_half, widen_half};
    let rows = masks.len();
    let mut out = vec![bf16::ZERO; rows * 2048];
    for row in 0..rows {
        for head in 0..16 {
            let kh = head / 8;
            let positions: Vec<_> = (0..start + rows)
                .filter(|&pos| pos < start || masks[row] & (1u64 << (pos - start)) != 0)
                .collect();
            let scores: Vec<_> = positions
                .iter()
                .copied()
                .map(|pos| {
                    (0..128)
                        .map(|d| {
                            f64::from(widen_half(q[row * 2560 + head * 128 + d], fp16))
                                * f64::from(widen_half(k[(kh * capacity + pos) * 128 + d], fp16))
                        })
                        .sum::<f64>()
                        / 128f64.sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let probabilities: Vec<_> = scores.iter().map(|&v| (v - max).exp()).collect();
            let sum = probabilities.iter().sum::<f64>();
            for d in 0..128 {
                let value = probabilities
                    .iter()
                    .enumerate()
                    .map(|(j, &p)| {
                        p * f64::from(widen_half(
                            v[(kh * capacity + positions[j]) * 128 + d],
                            fp16,
                        ))
                    })
                    .sum::<f64>()
                    / sum;
                out[row * 2048 + head * 128 + d] = physical_half(value as f32, fp16);
            }
        }
    }
    out
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU lease"]
fn tcmqa_d128_precision_gpu() -> Result<()> {
    use crate::backend::cuda::ops::verification::Query;
    use crate::backend::cuda::ops::verification::Verification;
    use half::f16;
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let d = Device::new(0)?;
    d.finish_upload()?;
    let s = &d.stream;
    let c = config()?;
    let capacity = 129;
    let rows = 3;
    let convert = |v: &[bf16], half| {
        v.iter()
            .map(|x| {
                if half {
                    bf16::from_bits(f16::from_f32(x.to_f32()).to_bits())
                } else {
                    *x
                }
            })
            .collect::<Vec<_>>()
    };
    let shape = MultiShape {
        capacity,
        rows,
        causal: true,
    };
    for chunk in [0, (i32::MAX as usize) & !63] {
        let plan = MultiPlan {
            implementation: MultiImpl::Tcmqa,
            launch: AttentionPlan {
                chunk,
                qpack: 8,
                threads: 128,
                merge_threads: 256,
            },
        };
        ensure!(
            Verification::with_plan(&d.ctx, s, &c, shape, plan).is_err(),
            "invalid D128 chunk {chunk} accepted"
        );
    }
    for &native_half in if d.info.arch.fp16_stored_half() {
        &[false, true][..]
    } else {
        &[false][..]
    } {
        let occupancy = verification::phase1_residency(&d.ctx, native_half)?;
        ensure!(
            occupancy[1..].iter().all(|&v| v > 0),
            "D128 phase 1 has zero resident CTAs, native_half={native_half}"
        );
    }
    let mut defects = 0;
    for start in [0usize, 65] {
        let mut q = vec![bf16::ZERO; rows * 2560];
        let mut k = vec![bf16::ZERO; 2 * capacity * 128];
        let mut v = vec![bf16::ZERO; k.len()];
        for r in 0..rows {
            for head in 0..16 {
                let col = (head * 19 + 11) % 128;
                q[r * 2560 + head * 128 + col] = bf16::from_bits(0x3f80);
            }
        }
        for group in 0..2 {
            for pos in 0..capacity {
                let at = (group * capacity + pos) * 128;
                for head in 0..8 {
                    let mark = if head % 2 == 0 { start } else { start + 1 };
                    let col = ((group * 8 + head) * 19 + 11) % 128;
                    k[at + col] = bf16::from_f32(if pos == mark { 512.0 } else { 0.0 });
                }
                for col in 0..128 {
                    let offset = if pos == start || pos == start + 1 {
                        8
                    } else {
                        0
                    };
                    v[at + col] = bf16::from_f32((1 + group * 16 + col % 7 + offset) as f32);
                }
            }
        }
        for tree in [false, true] {
            let masks = if tree { [1, 3, 5] } else { [1, 3, 7] };
            let reference = masked_attention_reference(&q, &k, &v, start, capacity, &masks);
            let mut exact = Vec::with_capacity(rows * 2048);
            for (r, &mask) in masks.iter().enumerate() {
                for head in 0..16 {
                    let mark = usize::from(head % 2 != 0);
                    let visible = mask & (1 << mark) != 0;
                    let live = start + mask.count_ones() as usize;
                    let marked = (mask & 3).count_ones() as usize;
                    for col in 0..128 {
                        let base = 1 + head / 8 * 16 + col % 7;
                        let mean = if visible {
                            (base + 8) as f32
                        } else {
                            base as f32 + 8.0 * marked as f32 / live as f32
                        };
                        exact.push(mean);
                    }
                }
                ensure!(exact.len() == (r + 1) * 2048, "reference row extent");
            }
            ensure!(
                reference
                    .iter()
                    .zip(&exact)
                    .all(|(actual, &want)| *actual == bf16::from_f32(want)),
                "Runner FAIL D128 analytic and numerical references diverged"
            );
            for native_half in [false, true] {
                if native_half && !d.info.arch.fp16_stored_half() {
                    continue;
                }
                let expected: Vec<u16> = exact
                    .iter()
                    .map(|&v| {
                        if native_half {
                            f16::from_f32(v).to_bits()
                        } else if d.info.arch.fp16_stored_half() {
                            bf16::from_f32(f16::from_f32(v).to_f32()).to_bits()
                        } else {
                            bf16::from_f32(v).to_bits()
                        }
                    })
                    .collect();
                let dq = s.clone_htod(&convert(&q, native_half))?;
                let dk = s.clone_htod(&convert(&k, native_half))?;
                let dv = s.clone_htod(&convert(&v, native_half))?;
                let prefix = s.clone_htod(&[start as i32])?;
                let ancestors = s.clone_htod(&masks)?;
                for op in [
                    MultiImpl::Tcmqa,
                    MultiImpl::TcmqaShort,
                    MultiImpl::TcmqaW,
                    MultiImpl::TcmqaWShort,
                    MultiImpl::TcmqaWs,
                ] {
                    let threads = if op.phase1() == MultiImpl::Tcmqa {
                        128
                    } else {
                        256
                    };
                    let plan = MultiPlan {
                        implementation: op,
                        launch: AttentionPlan {
                            chunk: 64,
                            qpack: 8,
                            threads,
                            merge_threads: 256,
                        },
                    };
                    let mut kernel = Verification::with_storage(
                        &d.ctx,
                        s,
                        &c,
                        MultiShape {
                            rows,
                            capacity,
                            causal: !tree,
                        },
                        plan,
                        native_half,
                    )?;
                    let shape = verification::Shape {
                        rows,
                        start,
                        q_heads: 16,
                        kv_heads: 2,
                        head_dim: 128,
                        capacity,
                        causal: !tree,
                        window_left: None,
                    };
                    let mut out = s.alloc_zeros::<bf16>((rows + 1) * 2048)?;
                    for graph in [false, true] {
                        s.memset_zeros(&mut out)?;
                        if graph {
                            s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                        }
                        let launch = if tree {
                            kernel.run_tree(
                                Query {
                                    qkv: &dq,
                                    k: &dk,
                                    v: &dv,
                                    out: &mut out,
                                    prefix: &prefix,
                                    shape,
                                },
                                &ancestors,
                            )
                        } else {
                            kernel.run(&dq, &dk, &dv, &mut out, &prefix, shape)
                        };
                        if graph {
                            let captured =
                                s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                            launch?;
                            captured?.context("empty D128 capture")?.launch()?;
                        } else {
                            launch?;
                        }
                        let got = s.clone_dtoh(&out)?;
                        let bad = got[..rows * 2048]
                            .iter()
                            .zip(&expected)
                            .filter(|(a, b)| a.to_bits() != **b)
                            .count();
                        let ok = bad == 0 && got[rows * 2048..].iter().all(|&x| x == bf16::ZERO);
                        defects += usize::from(!ok);
                        println!(
                            "D128_PRECISION start={start} tree={tree} native_half={native_half} op={op:?} graph={graph} mismatches={bad} {}",
                            if ok { "PASS" } else { "DEFECT" }
                        );
                    }
                }
            }
        }
    }
    println!("D128_PRECISION_SUMMARY defects={defects}");
    ensure!(defects == 0, "D128 precision defects {defects}");
    Ok(())
}

#[cfg(feature = "rocm")]
pub(in crate::backend::gpu) fn tcmqa_gate(
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    c: &Config,
    gate: &mut Gate,
) -> Result<()> {
    for (capacity, rows, start) in [
        (129usize, 1usize, 127usize),
        (129, 7, 1),
        (129, 33, 63),
        (4096, 8, 4088),
    ] {
        let q = pattern(rows * 2560, 7);
        let k = pattern(2 * capacity * 128, 9);
        let v = pattern(2 * capacity * 128, 11);
        let mut dq = s.clone_htod(&q)?;
        let dk = s.clone_htod(&k)?;
        let dv = s.clone_htod(&v)?;
        let prefix = s.clone_htod(&[start as i32])?;
        let guard = bf16::from_f32(13.0);
        let mut output = s.clone_htod(&vec![guard; (rows + 1) * 2048])?;
        for causal in [true, false] {
            let masks: Vec<_> = (0..rows)
                .map(|row| {
                    if causal {
                        u64::MAX >> (63 - row)
                    } else {
                        1 | (1u64 << row) | (1u64 << (row / 2))
                    }
                })
                .collect();
            let expected = masked_attention_reference(&q, &k, &v, start, capacity, &masks);
            let shape = verification::Shape {
                rows,
                start,
                q_heads: 16,
                kv_heads: 2,
                capacity,
                head_dim: 128,
                causal,
                window_left: None,
            };
            let mut mq = verification::Verification::with_plan(
                ctx,
                s,
                c,
                MultiShape {
                    rows,
                    capacity,
                    causal,
                },
                MultiPlan {
                    implementation: MultiImpl::Tcmqa,
                    launch: AttentionPlan {
                        chunk: 64,
                        qpack: 8,
                        threads: 128,
                        merge_threads: 256,
                    },
                },
            )?;
            let mut ancestors = s.clone_htod(&masks)?;
            if causal {
                mq.run(&dq, &dk, &dv, &mut output, &prefix, shape)?;
            } else {
                mq.run_tree(
                    verification::Query {
                        qkv: &dq,
                        k: &dk,
                        v: &dv,
                        out: &mut output,
                        prefix: &prefix,
                        shape,
                    },
                    &ancestors,
                )?;
            }
            gate.compare(
                &format!("tcmqa.{capacity}.{rows}.{start}.causal{causal}"),
                &s.clone_dtoh(&output.slice(..rows * 2048))?,
                &expected,
                2,
                capacity + 128,
            )?;
            gate.check(
                "tcmqa.output_guard",
                s.clone_dtoh(&output.slice(rows * 2048..))?
                    .iter()
                    .all(|&x| x == guard),
            );
            if !causal {
                let same_query: Vec<_> = q[..2560]
                    .iter()
                    .copied()
                    .cycle()
                    .take(rows * 2560)
                    .collect();
                s.memcpy_htod(&same_query, &mut dq)?;
                s.memcpy_htod(&vec![1u64; rows], &mut ancestors)?;
                mq.run_tree(
                    verification::Query {
                        qkv: &dq,
                        k: &dk,
                        v: &dv,
                        out: &mut output,
                        prefix: &prefix,
                        shape,
                    },
                    &ancestors,
                )?;
                let actual = s.clone_dtoh(&output.slice(..rows * 2048))?;
                gate.check(
                    "tcmqa.batch_position_identity",
                    actual
                        .as_chunks::<2048>()
                        .0
                        .iter()
                        .all(|row| row == &actual[..2048]),
                );
                s.memcpy_htod(&q, &mut dq)?;
                if rows == 7 {
                    let mut mutant_v = v.clone();
                    for head in 0..2 {
                        mutant_v
                            [(head * capacity + start) * 128..(head * capacity + start + 1) * 128]
                            .fill(bf16::from_f32(16.0));
                    }
                    let mutant_v = s.clone_htod(&mutant_v)?;
                    let reference = masked_attention_reference(
                        &q,
                        &k,
                        &s.clone_dtoh(&mutant_v)?,
                        start,
                        capacity,
                        &vec![1; rows],
                    );
                    s.memcpy_htod(&vec![2u64; rows], &mut ancestors)?;
                    mq.run_tree(
                        verification::Query {
                            qkv: &dq,
                            k: &dk,
                            v: &mutant_v,
                            out: &mut output,
                            prefix: &prefix,
                            shape,
                        },
                        &ancestors,
                    )?;
                    let actual = s.clone_dtoh(&output.slice(..rows * 2048))?;
                    gate.check(
                        "tcmqa.ancestor_index_mutant_rejected",
                        actual
                            .iter()
                            .zip(reference)
                            .any(|(a, b)| (a.to_f32() - b.to_f32()).abs() > 1.0),
                    );
                }
            }
        }
    }
    Ok(())
}

pub(in crate::backend::gpu) fn attention_gate(
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    c: &Config,
    gate: &mut Gate,
    fp16: bool,
) -> Result<()> {
    use crate::backend::cuda::moe::testing::physical_half;
    let plan = AttentionPlan {
        chunk: 128,
        qpack: 4,
        threads: 128,
        merge_threads: 256,
    };
    let half_pattern = |n: usize, seed: usize| -> Vec<bf16> {
        pattern(n, seed)
            .into_iter()
            .map(|w| physical_half(w.to_f32(), fp16))
            .collect()
    };
    for capacity in [129usize, 4096] {
        for rows in [1usize, 17, 33] {
            for start in [0usize, 127, capacity - rows] {
                if start + rows > capacity {
                    continue;
                }
                let mut q = half_pattern(rows * 2560, 7);
                let mut k = half_pattern(2 * capacity * 128, 9);
                let mut v = half_pattern(2 * capacity * 128, 11);
                for row in 0..rows {
                    q[row * 2560] = physical_half(4.0, fp16);
                }
                k[0] = physical_half(8.0, fp16);
                k[128] = physical_half(-8.0, fp16);
                for d in 0..128 {
                    v[d] = physical_half(2.0, fp16);
                    v[128 + d] = physical_half(-2.0, fp16);
                }
                let expected = attention_reference(&q, &k, &v, rows, start, capacity, fp16);
                let dq = s.clone_htod(&q)?;
                let dk = s.clone_htod(&k)?;
                let mut dv = s.clone_htod(&v)?;
                let guard = physical_half(13.0, fp16);
                let mut output = s.clone_htod(&vec![guard; (rows + 1) * 2048])?;
                let shape = verification::Shape {
                    rows,
                    start,
                    q_heads: 16,
                    kv_heads: 2,
                    capacity,
                    head_dim: 128,
                    causal: true,
                    window_left: None,
                };
                let mut prefill = crate::backend::cuda::ops::attention::flash::Flash::new(
                    s.clone(),
                    rows,
                    16,
                    2,
                    128,
                )?;
                prefill.run(&dq, 2560, &dk, &dv, &mut output, shape)?;
                let actual = s.clone_dtoh(&output.slice(..rows * 2048))?;
                gate.compare_physical(
                    &format!("attention.prefill.{capacity}.{rows}.{start}"),
                    &actual,
                    &expected,
                    2,
                    capacity + 128,
                    fp16,
                )?;
                gate.check(
                    "attention.prefill.output_guard",
                    s.clone_dtoh(&output.slice(rows * 2048..))?
                        .iter()
                        .all(|x| *x == guard),
                );
                let graph = crate::backend::cuda::moe::testing::capture(s, || {
                    prefill.run(&dq, 2560, &dk, &dv, &mut output, shape)
                })?;
                graph.launch()?;
                gate.check(
                    "attention.prefill.graph_identity",
                    s.clone_dtoh(&output.slice(..rows * 2048))? == actual,
                );
                if rows == 1 {
                    let mut single = decode::Attention::new(ctx, s, c, capacity, plan)?;
                    let length = s.clone_htod(&[(start + 1) as i32])?;
                    single.run(s, &dq, &dk, &dv, &mut output, &length)?;
                    gate.compare_physical(
                        &format!("attention.decode.{capacity}.{start}"),
                        &s.clone_dtoh(&output.slice(..rows * 2048))?,
                        &expected,
                        2,
                        capacity + 128,
                        fp16,
                    )?;
                }
                if capacity == 129 && rows == 1 && start == 127 {
                    for d in 0..128 {
                        v.swap(d, 128 + d);
                    }
                    s.memcpy_htod(&v, &mut dv)?;
                    prefill.run(&dq, 2560, &dk, &dv, &mut output, shape)?;
                    let mut control = Gate::default();
                    let incorrectly_passed = control.compare_physical(
                        "EXPECTED_MUTANT.V_slots0_1",
                        &s.clone_dtoh(&output.slice(..rows * 2048))?,
                        &expected,
                        2,
                        capacity + 128,
                        fp16,
                    )?;
                    gate.check("mutant.V_slots0_1_rejected", !incorrectly_passed);
                }
            }
        }
    }
    for rows in [17usize, 33] {
        gate.check(
            "attention.rows_capacity",
            verification::Verification::with_plan(
                ctx,
                s,
                c,
                MultiShape {
                    rows,
                    capacity: 129,
                    causal: true,
                },
                MultiPlan {
                    implementation: MultiImpl::V1,
                    launch: plan,
                },
            )
            .is_err(),
        );
    }
    Ok(())
}

pub(in crate::backend::gpu) fn conversion_gate(
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    gate: &mut Gate,
) -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_DENSE_CAPTURE_DIR").context("FF_DENSE_CAPTURE_DIR required")?,
    );
    std::fs::create_dir_all(&root)?;
    let source = root.join("conversion.cu");
    let binary = root.join("conversion.bin");
    let code = r#"#include "common/gpu_compat.cuh"
extern "C" __global__ void conversion(const float* x, __nv_bfloat16* scalar, __nv_bfloat162* packed, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) scalar[i] = __float2bfloat16_rn(x[i]);
    if (2 * i + 1 < n) packed[i] = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
}
"#;
    std::fs::write(&source, code)?;
    let mut command = conversion_command(ctx)?;
    command
        .arg("-I")
        .arg(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels"))
        .arg(&source)
        .arg("-o")
        .arg(&binary);
    std::fs::write(root.join("conversion.COMMAND"), format!("{command:?}\n"))?;
    let result = command
        .output()
        .context("execute conversion gate compiler")?;
    std::fs::write(
        root.join("conversion.log"),
        [result.stdout, result.stderr].concat(),
    )?;
    std::fs::write(
        root.join("conversion.rc"),
        format!("{:?}\n", result.status.code()),
    )?;
    ensure!(
        result.status.success(),
        "RUNNER_FAIL conversion compiler failed"
    );
    let bytes = std::fs::read(&binary)?;
    #[cfg(feature = "cuda")]
    let module = ctx.load_module(cudarc::nvrtc::Ptx::from_binary(bytes))?;
    #[cfg(feature = "rocm")]
    let module = ctx.load_binary(&bytes)?;
    std::fs::remove_file(binary)?;
    let function = module.load_function("conversion")?;
    let bits = [
        0x3f808000u32,
        0x3f818000,
        0xbf808000,
        0xbf818000,
        0x3f807fff,
        0x3f808001,
        0xbf807fff,
        0xbf808001,
        0,
        0x80000000,
        0x7f800000,
        0xff800000,
        0x7fc12345,
        0xffa12345,
        1,
        0x80000001,
        0x7f7fffff,
        0xff7fffff,
    ];
    let values: Vec<_> = bits.iter().map(|&b| f32::from_bits(b)).collect();
    let input = s.clone_htod(&values)?;
    let mut scalar = s.alloc_zeros::<bf16>(bits.len())?;
    let mut packed = s.alloc_zeros::<bf16>(bits.len())?;
    unsafe {
        s.launch_builder(&function)
            .arg(&input)
            .arg(&mut scalar)
            .arg(&mut packed)
            .arg(&(bits.len() as i32))
            .launch(ops::flat(bits.len()))?;
    }
    for (name, actual) in [
        ("scalar", s.clone_dtoh(&scalar)?),
        ("packed", s.clone_dtoh(&packed)?),
    ] {
        for (i, (&raw, &value)) in bits.iter().zip(&actual).enumerate() {
            let nan = raw & 0x7f800000 == 0x7f800000 && raw & 0x007fffff != 0;
            let expected = (raw.wrapping_add(0x7fff + ((raw >> 16) & 1)) >> 16) as u16;
            gate.check(
                &format!("bf16.{name}.{i}.input_{raw:08x}"),
                if nan {
                    value.is_nan()
                } else {
                    value.to_bits() == expected
                },
            );
        }
    }
    Ok(())
}

fn conversion_command(ctx: &Arc<CudaContext>) -> Result<std::process::Command> {
    #[cfg(feature = "rocm")]
    {
        let compiler = std::env::var_os("HIP_HOME")
            .or_else(|| std::env::var_os("ROCM_PATH"))
            .map(|home| std::path::PathBuf::from(home).join("bin/hipcc"))
            .unwrap_or_else(|| "hipcc".into());
        let mut command = std::process::Command::new(compiler);
        command
            .args(["--genco", "-O3", "--std=c++17", "-mno-wavefrontsize64"])
            .arg(format!("--offload-arch={}", ctx.architecture()));
        Ok(command)
    }
    #[cfg(feature = "cuda")]
    {
        let compiler = std::env::var_os("CUDA_HOME")
            .or_else(|| std::env::var_os("CUDA_PATH"))
            .map(|home| std::path::PathBuf::from(home).join("bin/nvcc"))
            .unwrap_or_else(|| "nvcc".into());
        let mut command = std::process::Command::new(compiler);
        command
            .args(["--cubin", "-O3", "--std=c++17"])
            .arg(format!("-arch=sm_{}", cubin::capability(ctx)?));
        Ok(command)
    }
}

#[cfg(feature = "rocm")]
pub(in crate::backend::gpu) fn blas_gate(s: &Arc<CudaStream>, gate: &mut Gate) -> Result<()> {
    use crate::backend::setup::LinearShape;
    for (output, input, bias) in [(2560usize, 2048usize, false), (264, 272, true)] {
        for rows in [1usize, 3, 16] {
            if rows == 1 && bias {
                continue;
            }
            let shape = LinearShape {
                rows,
                output,
                input,
            };
            let w = pattern(output * input, 33);
            let x = pattern(rows * input, 47);
            let b = pattern(output, 53);
            let dw = s.clone_htod(&w)?;
            let dx = s.clone_htod(&x)?;
            let mut dy = s.alloc_zeros::<bf16>(rows * output)?;
            let db = if bias {
                Some(Arc::new(s.clone_htod(&b)?))
            } else {
                None
            };
            let library = blas::Blas::new(s.clone())?;
            let choice = library.prepare_choice(shape, db.clone(), None)?;
            let frozen: blas::Choice = serde_json::from_slice(&serde_json::to_vec(&choice)?)?;
            let rebound = blas::Blas::new(s.clone())?;
            gate.check(
                "blas.identity_rebind",
                rebound.prepare_choice(shape, db.clone(), Some(&frozen))? == choice,
            );
            println!(
                "HIP_BLAS_CHOICE {} cached=true measurements=0 tuned=false",
                serde_json::to_string(&choice)?
            );
            rebound.linear_with_bias(shape, db.as_deref(), &dw, &dx, &mut dy)?;
            if !bias {
                let original = s.clone_dtoh(&dy)?;
                let weight =
                    contracts::view(&dw, s, 0, [output as u32, input as u32], [input as u64, 1])?;
                let x = contracts::view(&dx, s, 0, [rows as u32, input as u32], [input as u64, 1])?;
                let mut y = contracts::TensorMut(contracts::view(
                    &dy,
                    s,
                    0,
                    [rows as u32, output as u32],
                    [output as u64, 1],
                )?);
                rebound.linear_typed_bound(
                    crate::plan::op_contract::ExecutionPhase::Prefill,
                    linear::LinearWeightRef::Bf16(weight),
                    x,
                    &mut y,
                    0,
                )?;
                gate.check(
                    "blas.typed_library_identity",
                    original == s.clone_dtoh(&dy)?,
                );
            }
            let reference = |bias: Option<&[bf16]>| -> Vec<bf16> {
                (0..rows * output)
                    .map(|i| {
                        let row = i / output;
                        let o = i % output;
                        let sum = (0..input)
                            .map(|k| {
                                f64::from(w[o * input + k].to_f32())
                                    * f64::from(x[row * input + k].to_f32())
                            })
                            .sum::<f64>();
                        bf16::from_f32(
                            (sum + bias.map_or(0.0, |b| f64::from(b[o].to_f32()))) as f32,
                        )
                    })
                    .collect()
            };
            let expected = reference(bias.then_some(&b[..]));
            gate.compare(
                &format!("blas.rows{rows}.weight[{output},{input}].bias{bias}"),
                &s.clone_dtoh(&dy)?,
                &expected,
                2,
                input,
            )?;
            if bias {
                let second_bias: Vec<_> = pattern(output, 71)
                    .into_iter()
                    .map(|b| bf16::from_f32(b.to_f32() + 1.0))
                    .collect();
                let second = Arc::new(s.clone_htod(&second_bias)?);
                let prepared = rebound.prepare_choice(shape, Some(second.clone()), Some(&frozen));
                gate.check("blas.second_bias_same_shape_prepared", prepared.is_ok());
                let unbiased = rebound.prepare_choice(shape, None, None);
                gate.check("blas.unbiased_same_shape_prepared", unbiased.is_ok());
                if prepared.is_ok() && unbiased.is_ok() {
                    for (label, binding, values) in [
                        ("second", Some(second.as_ref()), Some(&second_bias[..])),
                        ("unbiased", None, None),
                        ("first", db.as_deref(), Some(&b[..])),
                    ] {
                        rebound.linear_with_bias(shape, binding, &dw, &dx, &mut dy)?;
                        gate.compare(
                            &format!("blas.binding.{label}.rows{rows}.weight[{output},{input}]"),
                            &s.clone_dtoh(&dy)?,
                            &reference(values),
                            2,
                            input,
                        )?;
                    }
                }
                let unprepared = s.clone_htod(&b)?;
                gate.check(
                    "blas.unprepared_bias_rejected",
                    rebound
                        .linear_with_bias(shape, Some(&unprepared), &dw, &dx, &mut dy)
                        .is_err(),
                );
            }
        }
    }
    Ok(())
}

#[cfg(feature = "rocm")]
pub(in crate::backend::gpu) fn wmma_gate(s: &Arc<CudaStream>, gate: &mut Gate) -> Result<()> {
    use crate::backend::setup::LinearShape;
    let blas = blas::Blas::new(s.clone())?;
    s.context().require_wmma()?;
    for (output, input, padding) in [
        (19usize, 259usize, 0usize),
        (23, 269, 8),
        (2560, 2048, 0),
        (2048, 2048, 0),
        (12288, 2048, 0),
        (2048, 6144, 0),
        (130560, 2048, 0),
    ] {
        let stride = input + padding;
        for period in [257, 263] {
            ensure!(
                input % period != 0 && stride % period != 0 && output % period != 0,
                "RUNNER_FAIL WMMA fixture period divides a matrix stride"
            );
        }
        let weights = pattern(output * stride, 137);
        let dw = s.clone_htod(&weights)?;
        for rows in [1usize, 7, 16] {
            let shape = LinearShape {
                rows,
                output,
                input,
            };
            let mut values = pattern(rows * input, 173);
            let sparse = output >= 2048;
            if sparse {
                for (i, value) in values.iter_mut().enumerate() {
                    let row = i / input;
                    let k = i % input;
                    if !(0..7).any(|j| (row * 263 + j * 257 + 17) % input == k) {
                        *value = bf16::ZERO;
                    }
                }
            }
            let dx = s.clone_htod(&values)?;
            let bias = pattern(output, 181);
            let db = s.clone_htod(&bias)?;
            let expected: Vec<_> = (0..rows)
                .flat_map(|row| {
                    let terms: Vec<_> = if sparse {
                        (0..7).map(|j| (row * 263 + j * 257 + 17) % input).collect()
                    } else {
                        (0..input).collect()
                    };
                    let w = &weights;
                    let x = &values;
                    let b = &bias;
                    (0..output).map(move |o| {
                        let sum: f64 = terms
                            .iter()
                            .map(|&k| {
                                f64::from(w[o * stride + k].to_f32())
                                    * f64::from(x[row * input + k].to_f32())
                            })
                            .sum();
                        bf16::from_f32((sum + f64::from(b[o].to_f32())) as f32)
                    })
                })
                .collect();
            let canary = bf16::from_bits(0x42a5);
            let mut dy = s.clone_htod(&vec![canary; rows * output + 34])?;
            blas.wmma(
                (shape, stride),
                Some(&db),
                &dw,
                &dx,
                &mut dy.slice_mut(17..17 + rows * output),
            )?;
            let actual = s.clone_dtoh(&dy)?;
            gate.check(
                "wmma.output_canaries",
                actual[..17]
                    .iter()
                    .chain(&actual[17 + rows * output..])
                    .all(|v| v.to_bits() == canary.to_bits()),
            );
            gate.compare(
                &format!("wmma.rows{rows}.W[{output},{stride}].K{input}"),
                &actual[17..17 + rows * output],
                &expected,
                2,
                input,
            )?;
            if padding > 0 && rows == 7 {
                blas.wmma(
                    (shape, stride - 1),
                    Some(&db),
                    &dw,
                    &dx,
                    &mut dy.slice_mut(17..17 + rows * output),
                )?;
                let mutant = s.clone_dtoh(&dy)?;
                let got = &mutant[17..17 + rows * output];
                crate::numerics::verify::max_abs_rmse("mutant.wmma_weight_stride", got, &expected)?;
                let error = got
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| {
                        f64::from((a.to_f32() - b.to_f32()).abs())
                            / (1.0 + f64::from(b.to_f32().abs()))
                    })
                    .fold(0.0f64, f64::max);
                gate.check(
                    "mutant.wmma_weight_stride_rejected",
                    error > crate::backend::cuda::bf16_chain_bound(2, &[input]) + 1e-5,
                );
            }
        }
    }
    let shape = LinearShape {
        rows: 3,
        output: 5,
        input: 128,
    };
    let mut weights = vec![bf16::ZERO; shape.output * shape.input];
    for (o, first, second) in [
        (0, 1.0, 0.00390625),
        (1, 1.0, 0.01171875),
        (2, f32::INFINITY, 0.0),
        (3, f32::NAN, 0.0),
        (4, f32::NEG_INFINITY, 0.0),
    ] {
        weights[o * shape.input] = bf16::from_f32(first);
        weights[o * shape.input + 1] = bf16::from_f32(second);
    }
    let mut input = vec![bf16::ZERO; shape.rows * shape.input];
    for row in 0..shape.rows {
        input[row * shape.input..row * shape.input + 2].fill(bf16::ONE);
    }
    let dw = s.clone_htod(&weights)?;
    let dx = s.clone_htod(&input)?;
    let db = s.clone_htod(&vec![bf16::from_f32(0.00390625); shape.output])?;
    let mut dy = s.alloc_zeros::<bf16>(shape.rows * shape.output)?;
    for bias in [None, Some(&db)] {
        blas.wmma((shape, shape.input), bias, &dw, &dx, &mut dy)?;
        for (i, actual) in s.clone_dtoh(&dy)?.iter().enumerate() {
            let o = i % shape.output;
            let expected = bf16::from_f32(
                weights[o * shape.input].to_f32()
                    + weights[o * shape.input + 1].to_f32()
                    + if bias.is_some() { 0.00390625 } else { 0.0 },
            );
            gate.check(
                &format!("wmma.tie_nan_inf.bias{}.element{i}", bias.is_some()),
                if expected.is_nan() {
                    actual.is_nan()
                } else {
                    actual.to_bits() == expected.to_bits()
                },
            );
        }
    }
    Ok(())
}

#[cfg(feature = "rocm")]
pub(in crate::backend::gpu) fn markov_gate(
    ctx: &Arc<CudaContext>,
    s: &Arc<CudaStream>,
    gate: &mut Gate,
) -> Result<()> {
    let module = cubin::module(ctx, "markov")?;
    let first = [1, 8, 64].map(|p| module.load_function(&format!("markov2_top4_phase1_p{p}")));
    let first = first.into_iter().collect::<Result<Vec<_>>>()?;
    let second = module.load_function("markov2_top4_phase2")?;
    let coefficient = |index: usize, period: usize| {
        let v = index * 31 % period;
        (if v.is_multiple_of(2) { 1.0 } else { -1.0 }) * 2f32.powi((v % 5) as i32 - 4)
    };
    let e: Vec<_> = (0..256)
        .map(|k| ((k * 17 % 257) as f32 - 128.0) / 256.0)
        .collect();
    let g: Vec<_> = (0..256)
        .map(|k| ((k * 29 % 263) as f32 - 131.0) / 256.0)
        .collect();
    let dot: f64 = e
        .iter()
        .zip(&g)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    for vocab in [263usize, 130560] {
        let w1: Vec<_> = (0..vocab * 256)
            .map(|i| bf16::from_f32(coefficient(i / 256, 257) * e[i % 256]))
            .collect();
        let w2: Vec<_> = (0..vocab * 256)
            .map(|i| bf16::from_f32(coefficient(i / 256, 263) * g[i % 256]))
            .collect();
        let base: Vec<_> = (0..7 * vocab)
            .map(|i| {
                bf16::from_f32(
                    ((i % vocab * 47 + i / vocab * 31) % 269) as f32 / 32.0 - 134.0 / 32.0,
                )
            })
            .collect();
        let dw1 = s.clone_htod(&w1)?;
        let dw2 = s.clone_htod(&w2)?;
        let db = s.clone_htod(&base)?;
        let mut identities = std::collections::BTreeMap::new();
        for rounding in [0i32, 1] {
            for p in [1usize, 3, 64] {
                let requests: Vec<_> = (0..p)
                    .map(|j| {
                        let id = (j * 3 + p) % 7;
                        ((id * 5 % 7) as i32, ((id * 1009 + 257) % vocab) as u32)
                    })
                    .collect();
                let tokens = s.clone_htod(&requests.iter().map(|r| r.1).collect::<Vec<_>>())?;
                let rows = s.clone_htod(&requests.iter().map(|r| r.0).collect::<Vec<_>>())?;
                let (index, pt) = if p == 1 {
                    (0, 1)
                } else if p <= 8 {
                    (1, 8)
                } else {
                    (2, 64)
                };
                let mut partial_top = s.alloc_zeros::<f32>(vocab.div_ceil(256) * pt * 8)?;
                let mut partial_lse = s.alloc_zeros::<f32>(vocab.div_ceil(256) * pt * 2)?;
                let mut top = s.alloc_zeros::<u32>(p * 4)?;
                let mut logp = s.alloc_zeros::<f32>(p * 4)?;
                let mut lse = s.alloc_zeros::<f32>(p)?;
                unsafe {
                    s.launch_builder(&first[index])
                        .arg(&db)
                        .arg(&dw1)
                        .arg(&dw2)
                        .arg(&tokens)
                        .arg(&rows)
                        .arg(&mut partial_top)
                        .arg(&mut partial_lse)
                        .arg(&(vocab as i32))
                        .arg(&256i32)
                        .arg(&(p as i32))
                        .arg(&rounding)
                        .launch(ops::grid(vocab.div_ceil(256), 256))?;
                    s.launch_builder(&second)
                        .arg(&partial_top)
                        .arg(&partial_lse)
                        .arg(&mut top)
                        .arg(&mut logp)
                        .arg(&mut lse)
                        .arg(&(vocab as i32))
                        .arg(&(p as i32))
                        .arg(&(pt as i32))
                        .launch(ops::grid(p, 256))?;
                }
                let top = s.clone_dtoh(&top)?;
                let logp = s.clone_dtoh(&logp)?;
                let lse = s.clone_dtoh(&lse)?;
                for (j, &(row, token)) in requests.iter().enumerate() {
                    let scores: Vec<_> = (0..vocab)
                        .map(|v| {
                            let bias = bf16::from_f32(
                                (dot * f64::from(coefficient(token as usize, 257))
                                    * f64::from(coefficient(v, 263)))
                                    as f32,
                            )
                            .to_f32();
                            let score = bias + base[row as usize * vocab + v].to_f32();
                            if rounding == 0 {
                                bf16::from_f32(score).to_f32()
                            } else {
                                score
                            }
                        })
                        .collect();
                    let mut order: Vec<_> = (0..vocab as u32).collect();
                    order.sort_unstable_by(|&a, &b| {
                        scores[b as usize]
                            .total_cmp(&scores[a as usize])
                            .then(a.cmp(&b))
                    });
                    let mx = f64::from(scores[order[0] as usize]);
                    let expected_lse = mx
                        + scores
                            .iter()
                            .map(|&x| (f64::from(x) - mx).exp())
                            .sum::<f64>()
                            .ln();
                    let name = format!("markov.v{vocab}.p{p}.round{rounding}.row{j}");
                    let got_row: Vec<f64> = std::iter::once(f64::from(lse[j]))
                        .chain((0..4).map(|k| f64::from(logp[j * 4 + k])))
                        .collect();
                    let want_row: Vec<f64> = std::iter::once(expected_lse)
                        .chain((0..4).map(|k| f64::from(scores[order[k] as usize]) - expected_lse))
                        .collect();
                    let (error, _) =
                        crate::numerics::verify::max_abs_rmse(&name, &got_row, &want_row)?;
                    println!(
                        "MARKOV_ERROR name={name} lse_logp_max={error:e} bound=1e-4 margin4_5={}",
                        scores[order[3] as usize] - scores[order[4] as usize]
                    );
                    gate.check(&name, top[j * 4..j * 4 + 4] == order[..4] && error <= 1e-4);
                    let bits: Vec<_> = top[j * 4..j * 4 + 4]
                        .iter()
                        .copied()
                        .chain(logp[j * 4..j * 4 + 4].iter().map(|x| x.to_bits()))
                        .chain([lse[j].to_bits()])
                        .collect();
                    let key = (rounding, row, token);
                    if let Some(previous) = identities.insert(key, bits.clone()) {
                        gate.check("markov.batch_position_identity", previous == bits);
                    }
                }
                if vocab == 263 && p == 3 && rounding == 0 {
                    let wrong_rows =
                        s.clone_htod(&requests.iter().map(|r| (r.0 + 1) % 7).collect::<Vec<_>>())?;
                    let mut mutant_top = s.alloc_zeros::<u32>(p * 4)?;
                    let mut mutant_logp = s.alloc_zeros::<f32>(p * 4)?;
                    let mut mutant_lse = s.alloc_zeros::<f32>(p)?;
                    unsafe {
                        s.launch_builder(&first[index])
                            .arg(&db)
                            .arg(&dw1)
                            .arg(&dw2)
                            .arg(&tokens)
                            .arg(&wrong_rows)
                            .arg(&mut partial_top)
                            .arg(&mut partial_lse)
                            .arg(&(vocab as i32))
                            .arg(&256i32)
                            .arg(&(p as i32))
                            .arg(&rounding)
                            .launch(ops::grid(vocab.div_ceil(256), 256))?;
                        s.launch_builder(&second)
                            .arg(&partial_top)
                            .arg(&partial_lse)
                            .arg(&mut mutant_top)
                            .arg(&mut mutant_logp)
                            .arg(&mut mutant_lse)
                            .arg(&(vocab as i32))
                            .arg(&(p as i32))
                            .arg(&(pt as i32))
                            .launch(ops::grid(p, 256))?;
                    }
                    gate.check(
                        "markov.request_row_mutant_rejected",
                        s.clone_dtoh(&mutant_top)? != top
                            || s.clone_dtoh(&mutant_lse)?
                                .iter()
                                .zip(&lse)
                                .any(|(a, b)| (a - b).abs() > 1e-4),
                    );
                }
            }
        }
    }
    Ok(())
}
