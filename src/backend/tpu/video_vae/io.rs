use super::*;

pub(in crate::backend::tpu) fn bf16_as_le_bytes(vals: &[bf16]) -> &[u8] {
    const _: () = assert!(cfg!(target_endian = "little"));
    const _: () = assert!(std::mem::size_of::<bf16>() == 2);
    // SAFETY: `bf16` is 2-byte little-endian with no padding bytes; `vals` is live and valid.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

fn validate_f32_view<'a>(
    ckpt: &'a MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<(&'a [u8], usize)> {
    let view = ckpt.tensor(name)?;
    ensure!(
        view.dtype() == Dtype::F32 && view.shape() == expected_shape,
        "{name} dtype/shape mismatch: {:?} {:?} != F32 {:?}",
        view.dtype(),
        view.shape(),
        expected_shape
    );
    let expected_elems = expected_shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .with_context(|| format!("{name} element count overflow: {expected_shape:?}"))
    })?;
    let expected_bytes = expected_elems
        .checked_mul(4)
        .with_context(|| format!("{name} byte length overflow: {expected_shape:?}"))?;
    let data = view.data();
    ensure!(
        data.len() == expected_bytes,
        "{name} byte len {} != {expected_bytes}",
        data.len()
    );
    Ok((data, expected_elems))
}

fn read_f32_ckpt(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let (data, expected_elems) = validate_f32_view(ckpt, name, expected_shape)?;
    let mut out = Vec::with_capacity(expected_elems);
    for &chunk in data.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        ensure!(v.is_finite(), "{name} contains non-finite value");
        out.push(v);
    }
    Ok(out)
}

fn narrow_f32_chunk_to_bf16(src: &[u8], dst: &mut [bf16]) -> bool {
    let mut ok = true;
    for (&raw, slot) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        let b = bf16::from_f32(f32::from_le_bytes(raw));
        ok &= (b.to_bits() & 0x7f80) != 0x7f80;
        *slot = b;
    }
    ok
}

pub(super) fn narrow_f32_bytes_to_bf16(
    data: &[u8],
    expected_elems: usize,
    name: &str,
) -> Result<Vec<bf16>> {
    debug_assert_eq!(data.len(), expected_elems * 4);
    let mut out = vec![bf16::ZERO; expected_elems];
    let finite = if expected_elems < PARALLEL_NARROW_MIN_ELEMS {
        narrow_f32_chunk_to_bf16(data, &mut out)
    } else {
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(32);
        if workers <= 1 {
            narrow_f32_chunk_to_bf16(data, &mut out)
        } else {
            let chunk_elems = expected_elems.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (src_c, dst_c) in data
                    .chunks(chunk_elems * 4)
                    .zip(out.chunks_mut(chunk_elems))
                {
                    handles.push(scope.spawn(move || narrow_f32_chunk_to_bf16(src_c, dst_c)));
                }
                super::super::dit_block::join_bool_workers(handles, name)
            })?
        }
    };
    ensure!(
        finite,
        "{name} contains non-finite value or overflowed bf16 on cast"
    );
    Ok(out)
}

pub(in crate::backend::tpu) fn read_f32_cast_bf16(
    ckpt: &MappedCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<bf16>> {
    let (data, expected_elems) = validate_f32_view(ckpt, name, expected_shape)?;
    narrow_f32_bytes_to_bf16(data, expected_elems, name)
}

pub(super) fn prefetch_video_vae_block_mmap(ckpt: &MappedCheckpoint, layer: usize) {
    let p = format!("decoder.transformer_blocks.{layer}");
    for suffix in VIDEO_VAE_BLOCK_SUFFIXES {
        if let Ok(view) = ckpt.tensor(&format!("{p}.{suffix}")) {
            prefetch_mmap_slice(view.data());
        }
    }
}

pub(super) fn load_fixed_weights(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &VaeSpec,
    patch_w: usize,
    tile_latent: (usize, usize, usize),
    tokens: usize,
) -> Result<VideoVaeFixedWeights> {
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let c = spec.latent_channels;
    let d = spec.dim;
    let regs = spec.registers;
    let norm_out_w = dev.upload_f32(
        &read_f32_ckpt(ckpt, "decoder.norm_out.weight", &[d])?,
        &[d as i64],
        sem,
    )?;
    let norm_out_b = dev.upload_f32(
        &read_f32_ckpt(ckpt, "decoder.norm_out.bias", &[d])?,
        &[d as i64],
        sem,
    )?;
    // Declared before `done_events`: drops after PJRT releases host buffers.
    let host_bf16: [(Vec<bf16>, Vec<i64>); 8] = [
        (
            read_f32_cast_bf16(ckpt, "post_quant_conv.weight", &[c, c, 1, 1, 1])?,
            vec![c as i64, c as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "post_quant_conv.bias", &[c])?,
            vec![c as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_in.weight", &[d, c])?,
            vec![d as i64, c as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_in.bias", &[d])?,
            vec![d as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.register_tokens", &[1, regs, d])?,
            vec![regs as i64, d as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_out.weight", &[patch_w, d])?,
            vec![patch_w as i64, d as i64],
        ),
        (
            read_f32_cast_bf16(ckpt, "decoder.proj_out.bias", &[patch_w])?,
            vec![patch_w as i64],
        ),
        (
            vae_3d_rotary_table(spec, tile_latent)?,
            vec![tokens as i64, spec.rope_dims as i64],
        ),
    ];
    let mut bf16_bufs = Vec::with_capacity(host_bf16.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(host_bf16.len());
    for (vals, dims) in &host_bf16 {
        // SAFETY: `done_events` is declared after `host_bf16` and awaited explicitly (and on Drop on error).
        let (buf, ev) =
            unsafe { dev.upload_bf16_bytes_async(bf16_as_le_bytes(vals), dims, sem, None)? };
        bf16_bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .context("await video VAE fixed weight host buffer release")?;
    }
    drop(host_bf16);
    let [
        post_quant_w,
        post_quant_b,
        proj_in_w,
        proj_in_b,
        register_tokens,
        proj_out_w,
        proj_out_b,
        rotary_hbm,
    ]: [TpuBuffer; 8] = bf16_bufs
        .try_into()
        .map_err(|_| anyhow::anyhow!("video VAE fixed BF16 buffer count mismatch"))?;
    Ok(VideoVaeFixedWeights {
        post_quant_w,
        post_quant_b,
        proj_in_w,
        proj_in_b,
        register_tokens,
        norm_out_w,
        norm_out_b,
        proj_out_w,
        proj_out_b,
        rotary_hbm,
    })
}

pub(super) fn load_block_buffers(
    dev: &TpuDevice,
    ckpt: &MappedCheckpoint,
    spec: &VaeSpec,
    layer: usize,
    target_memory: Option<&MemoryKindInfo>,
) -> Result<VideoVaeBlockBuffers> {
    let sem = HostSemantics::ImmutableUntilTransferCompletes;
    let d = spec.dim;
    let f = spec.ffn;
    let f2 = f.checked_mul(2).context("video VAE 2*ffn overflow")?;
    let p = format!("decoder.transformer_blocks.{layer}");
    let up_f32 = |suffix: &str, shape: &[usize]| -> Result<TpuBuffer> {
        let data = read_f32_ckpt(ckpt, &format!("{p}.{suffix}"), shape)?;
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        dev.upload_f32_to_memory(&data, &dims, sem, target_memory)
    };
    let norm1_w = up_f32("norm1.weight", &[d])?;
    let scale1 = up_f32("scale1", &[d])?;
    let norm2_w = up_f32("norm2.weight", &[d])?;
    let scale2 = up_f32("scale2", &[d])?;

    let s_dd = [d, d];
    let s_d = [d];
    let s_f2d = [f2, d];
    let s_f2 = [f2];
    let s_df = [d, f];
    let bf16_specs: [(&str, &[usize]); 12] = [
        ("attn.to_q.weight", &s_dd),
        ("attn.to_q.bias", &s_d),
        ("attn.to_k.weight", &s_dd),
        ("attn.to_k.bias", &s_d),
        ("attn.to_v.weight", &s_dd),
        ("attn.to_v.bias", &s_d),
        ("attn.to_out.0.weight", &s_dd),
        ("attn.to_out.0.bias", &s_d),
        ("ff.net.0.proj.weight", &s_f2d),
        ("ff.net.0.proj.bias", &s_f2),
        ("ff.net.2.weight", &s_df),
        ("ff.net.2.bias", &s_d),
    ];
    // Declared before `done_events`: drops after PJRT releases host buffers.
    let mut host_bf16: Vec<(Vec<bf16>, Vec<i64>)> = Vec::with_capacity(bf16_specs.len());
    for (suffix, shape) in bf16_specs {
        let vals = read_f32_cast_bf16(ckpt, &format!("{p}.{suffix}"), shape)?;
        let dims: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        host_bf16.push((vals, dims));
    }
    let mut bf16_bufs = Vec::with_capacity(host_bf16.len());
    let mut done_events: Vec<TpuEvent> = Vec::with_capacity(host_bf16.len());
    for (vals, dims) in &host_bf16 {
        // SAFETY: `done_events` is declared after `host_bf16` and awaited explicitly (and on Drop on error).
        let (buf, ev) = unsafe {
            dev.upload_bf16_bytes_async(bf16_as_le_bytes(vals), dims, sem, target_memory)?
        };
        bf16_bufs.push(buf);
        done_events.push(ev);
    }
    for ev in done_events {
        ev.wait()
            .with_context(|| format!("await {p} host buffer release"))?;
    }
    drop(host_bf16);
    let [wq, bq, wk, bk, wv, bv, wout, bout, wff0, bff0, wff2, bff2]: [TpuBuffer; 12] = bf16_bufs
        .try_into()
        .map_err(|_| anyhow::anyhow!("video VAE block BF16 buffer count mismatch for {p}"))?;
    Ok(VideoVaeBlockBuffers {
        norm1_w,
        wq,
        bq,
        wk,
        bk,
        wv,
        bv,
        wout,
        bout,
        scale1,
        norm2_w,
        wff0,
        bff0,
        wff2,
        bff2,
        scale2,
    })
}
