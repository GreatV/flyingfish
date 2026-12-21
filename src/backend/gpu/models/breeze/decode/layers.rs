use super::*;

struct Attn<'a> {
    q: &'a CudaSlice<bf16>,
    k: &'a CudaSlice<bf16>,
    v: &'a CudaSlice<bf16>,
    o: &'a CudaSlice<bf16>,
    qn: &'a CudaSlice<bf16>,
    kn: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    rows: usize,
    hidden: usize,
    q_width: usize,
    kv_width: usize,
    q_heads: usize,
    kv_heads: usize,
    dim: usize,
    eps: f32,
    kind: RopeKind,
    start: i32,
    capacity: usize,
    slot: KvSlot,
    causal: bool,
    window_left: Option<usize>,
}

struct Mlp<'a> {
    gate: &'a CudaSlice<bf16>,
    up: &'a CudaSlice<bf16>,
    down: &'a CudaSlice<bf16>,
    rows: usize,
    hidden: usize,
    intermediate: usize,
    gelu: bool,
}

pub(super) struct DepthIn<'a> {
    pub(super) layers: &'a [DecoderLayer],
    pub(super) norm: &'a CudaSlice<bf16>,
    pub(super) projector: &'a CudaSlice<bf16>,
    pub(super) embed: &'a CudaSlice<bf16>,
    pub(super) table: &'a CudaSlice<bf16>,
    pub(super) flash: &'a mut Flash,
    pub(super) cond: &'a [f32],
    pub(super) ids: &'a [u32],
    pub(super) frame: usize,
    pub(super) slot: KvSlot,
}

fn attend(k: &Kern, buf: &mut Buf, blas: &Blas, call: Attn<'_>) -> Result<()> {
    ensure!(call.q_width == call.q_heads * call.dim, "q width");
    ensure!(call.kv_width == call.kv_heads * call.dim, "kv width");
    let rows = call.rows;
    let q_width = call.q_width;
    let kv_width = call.kv_width;
    let (k_off, v_off) = qkv_layout(rows, call.hidden, q_width, kv_width)?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.q,
            x: &mut buf.n,
            y: &mut buf.qkv,
            x_off: 0,
            y_off: 0,
            logical: rows,
            output: q_width,
            input: call.hidden,
        },
    )?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.k,
            x: &mut buf.n,
            y: &mut buf.qkv,
            x_off: 0,
            y_off: k_off,
            logical: rows,
            output: kv_width,
            input: call.hidden,
        },
    )?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.v,
            x: &mut buf.n,
            y: &mut buf.qkv,
            x_off: 0,
            y_off: v_off,
            logical: rows,
            output: kv_width,
            input: call.hidden,
        },
    )?;
    ensure!(call.start >= 0, "attention origin");
    rope(
        k,
        buf,
        call.qn,
        call.kn,
        call.table,
        RopeGeom {
            rows,
            q_heads: call.q_heads,
            kv_heads: call.kv_heads,
            dim: call.dim,
            capacity: call.capacity,
            q_row_stride: q_width,
            k_offset: k_off,
            k_row_stride: kv_width,
            v_offset: v_off,
            v_row_stride: kv_width,
            eps: call.eps,
            kind: call.kind,
            slot: call.slot,
        },
    )?;
    let shape = Shape {
        rows,
        start: usize::try_from(call.start)?,
        q_heads: call.q_heads,
        kv_heads: call.kv_heads,
        capacity: call.capacity,
        head_dim: call.dim,
        causal: call.causal,
        window_left: call.window_left,
    };
    match call.slot {
        KvSlot::Shared => {
            call.flash
                .run(&buf.qkv, q_width, &buf.k, &buf.v, &mut buf.attn, shape)?;
        }
        KvSlot::Depth => {
            call.flash
                .run(&buf.qkv, q_width, &buf.dk, &buf.dv, &mut buf.attn, shape)?;
        }
        KvSlot::DepthLayer(index) => {
            let Buf {
                qkv,
                ldk,
                ldv,
                attn,
                ..
            } = buf;
            ensure!(index < ldk.len() && index < ldv.len(), "depth layer cache");
            call.flash
                .run(qkv, q_width, &ldk[index], &ldv[index], attn, shape)?;
        }
        KvSlot::Layer(index) => {
            let Buf {
                qkv, lk, lv, attn, ..
            } = buf;
            ensure!(index < lk.len() && index < lv.len(), "layer cache");
            call.flash
                .run(qkv, q_width, &lk[index], &lv[index], attn, shape)?;
        }
    }
    gemm(
        k,
        blas,
        Gemm {
            w: call.o,
            x: &mut buf.attn,
            y: &mut buf.n,
            x_off: 0,
            y_off: 0,
            logical: rows,
            output: call.hidden,
            input: q_width,
        },
    )
}

fn mlp(k: &Kern, buf: &mut Buf, blas: &Blas, call: Mlp<'_>) -> Result<()> {
    gemm(
        k,
        blas,
        Gemm {
            w: call.gate,
            x: &mut buf.n,
            y: &mut buf.gate,
            x_off: 0,
            y_off: 0,
            logical: call.rows,
            output: call.intermediate,
            input: call.hidden,
        },
    )?;
    gemm(
        k,
        blas,
        Gemm {
            w: call.up,
            x: &mut buf.n,
            y: &mut buf.up,
            x_off: 0,
            y_off: 0,
            logical: call.rows,
            output: call.intermediate,
            input: call.hidden,
        },
    )?;
    if call.gelu {
        gelu(
            k,
            &buf.gate,
            &buf.up,
            &mut buf.act,
            call.rows,
            call.intermediate,
        )?;
    } else {
        swiglu(
            k,
            &buf.meta,
            &buf.gate,
            &buf.up,
            &mut buf.act,
            call.rows,
            call.intermediate,
        )?;
    }
    gemm(
        k,
        blas,
        Gemm {
            w: call.down,
            x: &mut buf.act,
            y: &mut buf.n,
            x_off: 0,
            y_off: 0,
            logical: call.rows,
            output: call.hidden,
            input: call.intermediate,
        },
    )
}

pub(super) fn text_layer(
    layer: &TextLayer,
    k: &Kern,
    flash: &mut Flash,
    buf: &mut Buf,
    blas: &Blas,
    step: TextStep,
) -> Result<()> {
    let rows = step.rows;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &layer.pre_attn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    let table = if step.plant == TextPlant::RopeOmitted {
        &k.table_identity
    } else if layer.full {
        &k.table_full
    } else {
        &k.table_slide
    };
    let start = 0;
    attend(
        k,
        buf,
        blas,
        Attn {
            q: &layer.q,
            k: &layer.k,
            v: &layer.v,
            o: &layer.o,
            qn: &layer.qn,
            kn: &layer.kn,
            table,
            flash,
            rows,
            hidden: TEXT_H,
            q_width: TEXT_Q,
            kv_width: TEXT_KVW,
            q_heads: TEXT_HEADS,
            kv_heads: TEXT_KV,
            dim: TEXT_DIM,
            eps: TEXT_EPS,
            kind: RopeKind::OnePlus,
            start,
            capacity: rows,
            slot: KvSlot::Shared,
            causal: false,
            window_left: step.window_left,
        },
    )?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.n,
            y: &mut buf.attn,
            w: &layer.post_attn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    residual(k, &mut buf.h, &buf.attn, rows * TEXT_H)?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &layer.pre_ffn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    mlp(
        k,
        buf,
        blas,
        Mlp {
            gate: &layer.gate,
            up: &layer.up,
            down: &layer.down,
            rows,
            hidden: TEXT_H,
            intermediate: TEXT_I,
            gelu: true,
        },
    )?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.n,
            y: &mut buf.attn,
            w: &layer.post_ffn,
            rows,
            width: TEXT_H,
            mode: RmsMode::ZeroCentered,
            eps: TEXT_EPS,
        },
    )?;
    residual(k, &mut buf.h, &buf.attn, rows * TEXT_H)
}

pub(super) fn decoder_layer(k: &Kern, buf: &mut Buf, blas: &Blas, pass: DecPass<'_>) -> Result<()> {
    let rows = pass.geom.rows;
    let hidden = pass.geom.hidden;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &pass.layer.pre,
            rows,
            width: hidden,
            mode: RmsMode::Standard,
            eps: pass.geom.eps,
        },
    )?;
    attend(
        k,
        buf,
        blas,
        Attn {
            q: &pass.layer.q,
            k: &pass.layer.k,
            v: &pass.layer.v,
            o: &pass.layer.o,
            qn: &pass.layer.qn,
            kn: &pass.layer.kn,
            table: pass.table,
            flash: pass.flash,
            rows,
            hidden,
            q_width: pass.geom.q_heads * pass.geom.dim,
            kv_width: pass.geom.kv_heads * pass.geom.dim,
            q_heads: pass.geom.q_heads,
            kv_heads: pass.geom.kv_heads,
            dim: pass.geom.dim,
            eps: pass.geom.eps,
            kind: pass.kind,
            start: pass.origin,
            capacity: pass.capacity,
            slot: pass.slot,
            causal: true,
            window_left: None,
        },
    )?;
    residual(k, &mut buf.h, &buf.n, rows * hidden)?;
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: &pass.layer.post,
            rows,
            width: hidden,
            mode: RmsMode::Standard,
            eps: pass.geom.eps,
        },
    )?;
    mlp(
        k,
        buf,
        blas,
        Mlp {
            gate: &pass.layer.gate,
            up: &pass.layer.up,
            down: &pass.layer.down,
            rows,
            hidden,
            intermediate: pass.geom.intermediate,
            gelu: false,
        },
    )?;
    residual(k, &mut buf.h, &buf.n, rows * hidden)
}

pub(super) fn launch_row_sum(
    k: &Kern,
    table: &CudaSlice<bf16>,
    ids: &CudaSlice<i32>,
    out: &mut CudaSlice<bf16>,
    rows: usize,
    dim: usize,
) -> Result<()> {
    let rows_i = i32::try_from(rows)?;
    let books_i = i32::try_from(BOOKS)?;
    let dim_i = i32::try_from(dim)?;
    ensure!(
        rows * BOOKS <= ids.len() && rows * dim <= out.len(),
        "audio sum"
    );
    unsafe {
        k.stream
            .launch_builder(&k.embed_rows_sum)
            .arg(table)
            .arg(ids)
            .arg(out)
            .arg(&rows_i)
            .arg(&books_i)
            .arg(&CODEBOOK)
            .arg(&dim_i)
            .launch(ops::flat(rows * dim))?;
    }
    Ok(())
}

pub(super) fn rotate_audio_table(k: &Kern, table: &CudaSlice<bf16>) -> Result<CudaSlice<bf16>> {
    let block = (CODEBOOK as usize) * BB_H;
    let total = BOOKS * block;
    ensure!(table.len() == total, "audio table");
    let mut scratch = k.stream.alloc_zeros::<bf16>(total)?;
    for book in 0..BOOKS {
        let src_book = audio_source_book(book);
        let src = src_book * block;
        let dst = book * block;
        copy_d2d(
            k,
            &table.slice(src..src + block),
            &mut scratch.slice_mut(dst..dst + block),
        )?;
    }
    Ok(scratch)
}

pub(super) fn sum_audio(
    k: &Kern,
    table: &CudaSlice<bf16>,
    buf: &mut Buf,
    codes: &[i32],
    rows: usize,
) -> Result<Vec<bf16>> {
    ensure!(codes.len() == rows * BOOKS, "audio code length");
    ensure!(rows > 0 && rows <= k.geometry.frames, "audio rows {rows}");
    for &id in codes {
        ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
    }
    copy_h2d(k, codes, &mut buf.ids.slice_mut(..codes.len()))?;
    launch_row_sum(k, table, &buf.ids, &mut buf.audio, rows, BB_H)?;
    let wide = download_f32(k, &buf.audio, rows * BB_H)?;
    Ok(wide.into_iter().map(bf16::from_f32).collect())
}

pub(super) fn check_positions(positions: &Positions, geometry: Geometry) -> Result<()> {
    let Positions {
        text,
        audio,
        eos,
        seq,
    } = positions;
    ensure!((1..=geometry.backbone).contains(seq), "seq {seq}");
    ensure!(
        text.len() <= TEXT_MAX && audio.len() <= geometry.frames,
        "position counts"
    );
    let mut seen = vec![0u8; *seq];
    for &index in text {
        ensure!(index < *seq && seen[index] == 0, "text position {index}");
        seen[index] = 1;
    }
    for &index in audio {
        ensure!(index > 0 && index < *seq, "audio position {index}");
        ensure!(seen[index] == 0, "duplicate position {index}");
        seen[index] = 2;
    }
    for &index in eos {
        ensure!(index < *seq && seen[index] == 0, "eos position {index}");
        seen[index] = 3;
    }
    ensure!(seen.iter().all(|&slot| slot != 0), "unassigned position");
    Ok(())
}

pub(super) fn assemble_hidden(
    projected: &[f32],
    positions: &Positions,
    audio: &[bf16],
    eos: Option<&[bf16]>,
) -> Result<Vec<bf16>> {
    ensure!(
        projected.len() == positions.text.len() * BB_H,
        "projected length"
    );
    ensure!(
        audio.len() == positions.audio.len() * BB_H,
        "audio sum length"
    );
    if positions.eos.is_empty() {
        ensure!(eos.is_none(), "eos embedding");
    } else {
        ensure!(eos.is_some_and(|row| row.len() == BB_H), "eos embedding");
    }
    let mut hidden = vec![bf16::ZERO; positions.seq * BB_H];
    for (row, &pos) in positions.text.iter().enumerate() {
        for col in 0..BB_H {
            hidden[pos * BB_H + col] = bf16::from_f32(projected[row * BB_H + col]);
        }
    }
    for (frame, &pos) in positions.audio.iter().enumerate() {
        let dst = pos * BB_H;
        let src = frame * BB_H;
        hidden[dst..dst + BB_H].copy_from_slice(&audio[src..src + BB_H]);
    }
    if let Some(row) = eos {
        for &pos in &positions.eos {
            let dst = pos * BB_H;
            hidden[dst..dst + BB_H].copy_from_slice(row);
        }
    }
    Ok(hidden)
}
