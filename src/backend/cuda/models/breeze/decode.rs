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

struct DepthIn<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    projector: &'a CudaSlice<bf16>,
    embed: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    cond: &'a [f32],
    ids: &'a [u32],
    frame: usize,
    slot: KvSlot,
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

fn text_layer(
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

fn decoder_layer(k: &Kern, buf: &mut Buf, blas: &Blas, pass: DecPass<'_>) -> Result<()> {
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

fn launch_row_sum(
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

fn rotate_audio_table(k: &Kern, table: &CudaSlice<bf16>) -> Result<CudaSlice<bf16>> {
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

fn sum_audio(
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

fn check_positions(positions: &Positions, geometry: Geometry) -> Result<()> {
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

fn assemble_hidden(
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

fn depth_ids(codes: &[i32]) -> Result<[u32; DP_ROWS]> {
    ensure!(codes.len() == DP_ROWS, "depth frame codes");
    ensure!(codes[0] == 0, "depth pad");
    let mut ids = [0u32; DP_ROWS];
    let vocab = CODEBOOK as usize;
    for book in 0..HEAD_N {
        let code = codes[book + 1];
        ensure!((0..CODEBOOK).contains(&code), "depth code {code}");
        let index = book * vocab + usize::try_from(code)?;
        ensure!(index < BOOKS * vocab, "depth embed {index}");
        ids[book + 1] = u32::try_from(index)?;
    }
    Ok(ids)
}

fn depth_frame(k: &Kern, buf: &mut Buf, blas: &Blas, input: DepthIn<'_>) -> Result<()> {
    let DepthIn {
        layers,
        norm,
        projector,
        embed,
        table,
        flash,
        cond,
        ids,
        frame,
        slot,
    } = input;
    ensure!(cond.len() == BB_H && ids.len() == DP_ROWS, "depth frame");
    stage_depth_ids(k, buf, ids)?;
    embed_tokens(
        k,
        Embed {
            weight: embed,
            ids: &buf.tok,
            y: &mut buf.embed_ws,
            id_off: 0,
            y_off: 0,
            rows: DP_ROWS,
            dim: BB_H,
        },
    )?;
    stage_depth_cond(k, buf, cond)?;
    upload_origin(k, &mut buf.start, 0)?;
    depth_after(
        k,
        buf,
        blas,
        DepthRun {
            layers,
            norm,
            projector,
            table,
            flash,
            frame,
            slot,
        },
    )
}

fn stage_depth_ids(k: &Kern, buf: &mut Buf, ids: &[u32]) -> Result<()> {
    ensure!(ids.len() == DP_ROWS, "depth frame");
    k.stream.memset_zeros(&mut buf.embed_ws)?;
    copy_h2d(k, ids, &mut buf.tok.slice_mut(..DP_ROWS))
}

fn stage_depth_cond(k: &Kern, buf: &mut Buf, cond: &[f32]) -> Result<()> {
    ensure!(cond.len() == BB_H, "depth frame");
    let mut row = vec![bf16::ZERO; BB_H];
    for (dst, &value) in row.iter_mut().zip(cond.iter()) {
        *dst = bf16::from_f32(value);
    }
    copy_h2d(k, &row, &mut buf.embed_ws.slice_mut(..BB_H))
}

struct DepthRun<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    projector: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    frame: usize,
    slot: KvSlot,
}

fn depth_after(k: &Kern, buf: &mut Buf, blas: &Blas, run: DepthRun<'_>) -> Result<()> {
    let DepthRun {
        layers,
        norm,
        projector,
        table,
        flash,
        frame,
        slot,
    } = run;
    gemm(
        k,
        blas,
        Gemm {
            w: projector,
            x: &mut buf.embed_ws,
            y: &mut buf.h,
            x_off: 0,
            y_off: 0,
            logical: DP_ROWS,
            output: DP_H,
            input: BB_H,
        },
    )?;
    let geom = DecGeom {
        rows: DP_ROWS,
        hidden: DP_H,
        intermediate: DP_I,
        q_heads: DP_HEADS,
        kv_heads: DP_KV,
        dim: DP_DIM,
        eps: DP_EPS,
    };
    for layer in layers {
        decoder_layer(
            k,
            buf,
            blas,
            DecPass {
                layer,
                table,
                flash: &mut *flash,
                kind: RopeKind::Skip,
                geom,
                origin: 0,
                capacity: DP_ROWS,
                slot,
            },
        )?;
    }
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: norm,
            rows: DP_ROWS,
            width: DP_H,
            mode: RmsMode::Standard,
            eps: DP_EPS,
        },
    )?;
    let n = DP_ROWS * DP_H;
    let dst = frame * n;
    copy_d2d(k, &buf.n.slice(..n), &mut buf.stack.slice_mut(dst..dst + n))
}

fn depth_heads(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    heads: &[CudaSlice<bf16>],
    frames: usize,
    plant: bool,
) -> Result<Vec<f32>> {
    ensure!(heads.len() == HEAD_N, "head count");
    let vocab = CODEBOOK as usize;
    let mut out = vec![0f32; frames * HEAD_N * vocab];
    for book in 0..HEAD_N {
        for frame in 0..frames {
            let src = (frame * DP_ROWS + book + 1) * DP_H;
            let dst = frame * DP_H;
            copy_d2d(
                k,
                &buf.stack.slice(src..src + DP_H),
                &mut buf.head_in.slice_mut(dst..dst + DP_H),
            )?;
        }
        let which = if plant && book == 0 { 1 } else { book };
        gemm(
            k,
            blas,
            Gemm {
                w: &heads[which],
                x: &mut buf.head_in,
                y: &mut buf.head_out,
                x_off: 0,
                y_off: 0,
                logical: frames,
                output: vocab,
                input: DP_H,
            },
        )?;
        let part = download_f32(k, &buf.head_out, frames * vocab)?;
        for frame in 0..frames {
            let dst = (frame * HEAD_N + book) * vocab;
            let src = frame * vocab;
            out[dst..dst + vocab].copy_from_slice(&part[src..src + vocab]);
        }
    }
    Ok(out)
}

struct ScorePass<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    lm: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    rows: usize,
    origin: i32,
    score_row: usize,
}

struct DepthStep<'a> {
    w: &'a Weights,
    flash: &'a mut Flash,
    cond: &'a [f32],
    codes: &'a [i32],
    frame: usize,
    plant: bool,
}

fn upload_hidden(k: &Kern, buf: &mut Buf, src: &[f32]) -> Result<()> {
    ensure!(
        !src.is_empty() && src.len().is_multiple_of(BB_H),
        "hidden rows"
    );
    ensure!(
        src.iter().all(|value| value.is_finite()),
        "non-finite hidden"
    );
    let host: Vec<bf16> = src.iter().copied().map(bf16::from_f32).collect();
    copy_h2d(k, &host, &mut buf.h.slice_mut(..host.len()))
}

fn stage_audio_codes(k: &Kern, buf: &mut Buf, codes: &[i32]) -> Result<()> {
    ensure!(codes.len() == BOOKS, "audio row");
    for &id in codes {
        ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
    }
    copy_h2d(k, codes, &mut buf.ids.slice_mut(..BOOKS))
}

fn apply_audio_row(k: &Kern, table: &CudaSlice<bf16>, buf: &mut Buf) -> Result<()> {
    launch_row_sum(k, table, &buf.ids, &mut buf.audio, 1, BB_H)?;
    copy_d2d(k, &buf.audio.slice(..BB_H), &mut buf.h.slice_mut(..BB_H))
}

fn backbone_rows(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    pass: ScorePass<'_>,
    audio: Option<&CudaSlice<bf16>>,
    keep_scores: bool,
) -> Result<Vec<f32>> {
    ensure!(pass.rows > 0 && pass.score_row < pass.rows, "score row");
    ensure!(pass.origin >= 0, "score origin");
    let end = usize::try_from(pass.origin)?
        .checked_add(pass.rows)
        .context("backbone cache")?;
    ensure!(end <= k.geometry.backbone, "backbone cache");
    ensure!(pass.layers.len() == BB_LAYERS, "backbone layers");
    set_meta(k, &mut buf.meta, pass.rows)?;
    upload_origin(k, &mut buf.start, pass.origin)?;
    let kind = if audio.is_some() {
        Replay::Step
    } else {
        Replay::Prefill(pass.rows)
    };
    with_graph(k, kind, || {
        if let Some(table) = audio {
            apply_audio_row(k, table, buf)?;
        }
        let geom = DecGeom {
            rows: pass.rows,
            hidden: BB_H,
            intermediate: BB_I,
            q_heads: BB_HEADS,
            kv_heads: BB_KV,
            dim: BB_DIM,
            eps: BB_EPS,
        };
        for (index, layer) in pass.layers.iter().enumerate() {
            decoder_layer(
                k,
                buf,
                blas,
                DecPass {
                    layer,
                    table: pass.table,
                    flash: &mut *pass.flash,
                    kind: RopeKind::Cast,
                    geom,
                    origin: pass.origin,
                    capacity: k.geometry.backbone,
                    slot: KvSlot::Layer(index),
                },
            )?;
        }
        rms(
            k,
            &buf.meta,
            Rms {
                x: &buf.h,
                y: &mut buf.n,
                w: pass.norm,
                rows: pass.rows,
                width: BB_H,
                mode: RmsMode::Standard,
                eps: BB_EPS,
            },
        )?;
        gemm(
            k,
            blas,
            Gemm {
                w: pass.lm,
                x: &mut buf.n,
                y: &mut buf.d,
                x_off: 0,
                y_off: 0,
                logical: pass.rows,
                output: BB_VOCAB,
                input: BB_H,
            },
        )?;
        argmax_backbone(k, buf, pass.score_row)
    })?;
    if !keep_scores {
        return Ok(Vec::new());
    }
    download_row(k, &buf.d, pass.score_row, BB_VOCAB)
}

fn depth_input(codes: &[i32]) -> Result<[u32; DP_ROWS]> {
    ensure!(codes.len() == BOOKS, "depth frame codes");
    let mut row = [0i32; DP_ROWS];
    for (book, &code) in codes.iter().take(HEAD_N).enumerate() {
        row[book + 1] = code;
    }
    depth_ids(&row)
}

fn depth_head_row(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    heads: &[CudaSlice<bf16>],
    frame: usize,
    book: usize,
    plant: bool,
) -> Result<()> {
    let vocab = CODEBOOK as usize;
    let src = (frame * DP_ROWS + book + 1) * DP_H;
    copy_d2d(
        k,
        &buf.stack.slice(src..src + DP_H),
        &mut buf.head_in.slice_mut(..DP_H),
    )?;
    let which = if plant && book == 0 { 1 } else { book };
    gemm(
        k,
        blas,
        Gemm {
            w: &heads[which],
            x: &mut buf.head_in,
            y: &mut buf.head_out,
            x_off: 0,
            y_off: 0,
            logical: 1,
            output: vocab,
            input: DP_H,
        },
    )
}

fn depth_pack(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    heads: &[CudaSlice<bf16>],
    frame: usize,
    plant: bool,
) -> Result<()> {
    let vocab = CODEBOOK as usize;
    let pack = gemm_rows(1, DP_H) * vocab;
    let packed = HEAD_N * vocab;
    ensure!(
        pack + packed <= buf.head_out.len() && vocab <= buf.head_in.len(),
        "head pack"
    );
    for book in 0..HEAD_N {
        depth_head_row(k, buf, blas, heads, frame, book, plant)?;
        copy_d2d(
            k,
            &buf.head_out.slice(..vocab),
            &mut buf.head_in.slice_mut(..vocab),
        )?;
        let dst = pack + book * vocab;
        copy_d2d(
            k,
            &buf.head_in.slice(..vocab),
            &mut buf.head_out.slice_mut(dst..dst + vocab),
        )?;
    }
    Ok(())
}

fn depth_step(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    step: DepthStep<'_>,
    keep_scores: bool,
) -> Result<Vec<f32>> {
    set_meta(k, &mut buf.meta, DP_ROWS)?;
    let ids = depth_input(step.codes)?;
    let vocab = CODEBOOK as usize;
    let pack = gemm_rows(1, DP_H) * vocab;
    let packed = HEAD_N * vocab;
    if !k.graph_on.get() || step.plant {
        depth_frame(
            k,
            buf,
            blas,
            DepthIn {
                layers: &step.w.depth,
                norm: &step.w.depth_norm,
                projector: &step.w.projector,
                embed: &step.w.audio,
                table: &k.table_depth,
                flash: step.flash,
                cond: step.cond,
                ids: &ids,
                frame: step.frame,
                slot: KvSlot::Depth,
            },
        )?;
        depth_pack(k, buf, blas, &step.w.heads, step.frame, step.plant)?;
        argmax_heads(k, buf)?;
        if !keep_scores {
            return Ok(Vec::new());
        }
        return download_elems(k, &buf.head_out, pack, packed);
    }
    // Row 0 is the cond. The graph embeds rows 1..15 and does not rewrite row 0.
    stage_depth_ids(k, buf, &ids)?;
    stage_depth_cond(k, buf, step.cond)?;
    upload_origin(k, &mut buf.start, 0)?;
    with_graph(k, Replay::Depth, || {
        embed_tokens(
            k,
            Embed {
                weight: &step.w.audio,
                ids: &buf.tok,
                y: &mut buf.embed_ws,
                id_off: 1,
                y_off: BB_H,
                rows: DP_ROWS - 1,
                dim: BB_H,
            },
        )?;
        depth_after(
            k,
            buf,
            blas,
            DepthRun {
                layers: &step.w.depth,
                norm: &step.w.depth_norm,
                projector: &step.w.projector,
                table: &k.table_depth,
                flash: &mut *step.flash,
                frame: 0,
                slot: KvSlot::Depth,
            },
        )?;
        depth_pack(k, buf, blas, &step.w.heads, 0, false)?;
        argmax_heads(k, buf)
    })?;
    if !keep_scores {
        return Ok(Vec::new());
    }
    download_elems(k, &buf.head_out, pack, packed)
}

fn stage_depth_runtime(k: &Kern, buf: &mut Buf, rows: usize, start: usize) -> Result<()> {
    if k.graph_on.get() {
        let meta = match rows {
            1 => &k.depth_meta_one,
            2 => &k.depth_meta_two,
            _ => bail!("depth sample rows {rows}"),
        };
        copy_d2d(k, meta, &mut buf.meta)?;
        copy_d2d(k, &k.depth_starts.slice(start..start + 1), &mut buf.start)
    } else {
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, i32::try_from(start)?)
    }
}

struct DepthSampleRun<'a> {
    layers: &'a [DecoderLayer],
    norm: &'a CudaSlice<bf16>,
    projector: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
    flash: &'a mut Flash,
    rows: usize,
    start: usize,
}

fn depth_sample_transform(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    run: DepthSampleRun<'_>,
) -> Result<()> {
    let DepthSampleRun {
        layers,
        norm,
        projector,
        table,
        flash,
        rows,
        start,
    } = run;
    gemm(
        k,
        blas,
        Gemm {
            w: projector,
            x: &mut buf.embed_ws,
            y: &mut buf.h,
            x_off: 0,
            y_off: 0,
            logical: rows,
            output: DP_H,
            input: BB_H,
        },
    )?;
    let geom = DecGeom {
        rows,
        hidden: DP_H,
        intermediate: DP_I,
        q_heads: DP_HEADS,
        kv_heads: DP_KV,
        dim: DP_DIM,
        eps: DP_EPS,
    };
    for (index, layer) in layers.iter().enumerate() {
        decoder_layer(
            k,
            buf,
            blas,
            DecPass {
                layer,
                table,
                flash: &mut *flash,
                kind: RopeKind::Skip,
                geom,
                origin: i32::try_from(start)?,
                capacity: DP_ROWS,
                slot: KvSlot::DepthLayer(index),
            },
        )?;
    }
    rms(
        k,
        &buf.meta,
        Rms {
            x: &buf.h,
            y: &mut buf.n,
            w: norm,
            rows,
            width: DP_H,
            mode: RmsMode::Standard,
            eps: DP_EPS,
        },
    )
}

struct DepthSampleHead<'a> {
    weight: &'a CudaSlice<bf16>,
    head: usize,
    hidden_row: usize,
    counter_index: usize,
    sampling: crate::generate::sampling::Sampling,
    seed: u64,
}

fn depth_sample_head(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    call: DepthSampleHead<'_>,
) -> Result<()> {
    ensure!(
        call.head < HEAD_N && call.hidden_row < DP_ROWS,
        "depth sample head"
    );
    gemm(
        k,
        blas,
        Gemm {
            w: call.weight,
            x: &mut buf.n,
            y: &mut buf.head_out,
            x_off: call.hidden_row * DP_H,
            y_off: 0,
            logical: 1,
            output: CODEBOOK as usize,
            input: DP_H,
        },
    )?;
    sample_rows(
        k,
        &buf.head_out,
        &mut buf.probabilities,
        &mut buf.picked,
        &mut buf.backbone_history,
        &buf.sample_counters,
        SampleRequest {
            source_start: 0,
            picked_start: call.head + 1,
            rows: 1,
            vocab: CODEBOOK as usize,
            sampling: call.sampling,
            seed: call.seed,
            stream: 1,
            counter_index: call.counter_index,
            allow: -1,
            repetition: false,
        },
    )
}

fn embed_sampled(
    k: &Kern,
    buf: &mut Buf,
    weight: &CudaSlice<bf16>,
    code_slot: usize,
    book: usize,
    row: usize,
) -> Result<()> {
    ensure!(
        code_slot < BOOKS && book < HEAD_N && row < DP_ROWS,
        "sampled embed"
    );
    let code = buf.picked.slice(code_slot..code_slot + 1);
    let mut out = buf.embed_ws.slice_mut(row * BB_H..(row + 1) * BB_H);
    let offset = i32::try_from(book * CODEBOOK as usize)?;
    unsafe {
        k.stream
            .launch_builder(&k.embed_code)
            .arg(weight)
            .arg(&code)
            .arg(&mut out)
            .arg(&offset)
            .arg(&CODEBOOK)
            .arg(&(BB_H as i32))
            .arg(&1i32)
            .launch(ops::flat(BB_H))?;
    }
    Ok(())
}

struct DepthSample<'a> {
    w: &'a Weights,
    flash: &'a mut Flash,
    cond: &'a [f32],
    frame: usize,
    sampling: crate::generate::sampling::Sampling,
    seed: u64,
}

fn sample_depth(k: &Kern, buf: &mut Buf, blas: &Blas, step: DepthSample<'_>) -> Result<()> {
    stage_depth_cond(k, buf, step.cond)?;
    let flash = &mut *step.flash;
    let counters = (0..HEAD_N)
        .map(|head| depth_sample_counter(step.frame) + head as u64)
        .collect::<Vec<_>>();
    k.stream.memcpy_htod(&counters, &mut buf.sample_counters)?;
    k.h2d
        .set(k.h2d.get() + (HEAD_N * std::mem::size_of::<u64>()) as u64);
    with_graph(k, Replay::DepthSample, || {
        embed_sampled(k, buf, &step.w.audio, 0, 0, 1)?;
        stage_depth_runtime(k, buf, 2, 0)?;
        depth_sample_transform(
            k,
            buf,
            blas,
            DepthSampleRun {
                layers: &step.w.depth,
                norm: &step.w.depth_norm,
                projector: &step.w.projector,
                table: &k.table_depth,
                flash: &mut *flash,
                rows: 2,
                start: 0,
            },
        )?;
        depth_sample_head(
            k,
            buf,
            blas,
            DepthSampleHead {
                weight: &step.w.heads[0],
                head: 0,
                hidden_row: 1,
                counter_index: 0,
                sampling: step.sampling,
                seed: step.seed,
            },
        )?;
        for head in 1..HEAD_N {
            embed_sampled(k, buf, &step.w.audio, head, head, 0)?;
            stage_depth_runtime(k, buf, 1, head + 1)?;
            depth_sample_transform(
                k,
                buf,
                blas,
                DepthSampleRun {
                    layers: &step.w.depth,
                    norm: &step.w.depth_norm,
                    projector: &step.w.projector,
                    table: &k.table_depth,
                    flash: &mut *flash,
                    rows: 1,
                    start: head + 1,
                },
            )?;
            depth_sample_head(
                k,
                buf,
                blas,
                DepthSampleHead {
                    weight: &step.w.heads[head],
                    head,
                    hidden_row: 0,
                    counter_index: head,
                    sampling: step.sampling,
                    seed: step.seed,
                },
            )?;
        }
        Ok(())
    })
}

struct GreedyIn<'a> {
    projected: &'a [f32],
    cond: &'a [f32],
    text_rows: usize,
    fed: &'a [i32],
    frames: &'a [i32],
    plant_head: bool,
    ids_only: bool,
}

struct GreedyOut {
    backbone: Vec<f32>,
    depth: Vec<f32>,
    backbone_ids: Vec<u32>,
    depth_ids: Vec<u32>,
}

impl Breeze {
    pub fn text(&mut self, token_ids: &[u32], plant: TextPlant) -> Result<Vec<f32>> {
        let rows = token_ids.len();
        ensure!((1..=TEXT_MAX).contains(&rows), "text rows {rows}");
        ensure!(
            token_ids
                .iter()
                .all(|&id| id != TEXT_EOI && id < TEXT_VOCAB),
            "text token id"
        );
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.graph_launches.set(0);
        k.graph_captures.set(0);
        let slide_left = flash.slide_left;
        ensure!(slide_left > 0, "sliding window left");
        set_meta(k, &mut buf.meta, rows)?;
        copy_h2d(k, token_ids, &mut buf.tok.slice_mut(..rows))?;
        upload_origin(k, &mut buf.start, 0)?;
        {
            let mut body = || -> Result<()> {
                embed_tokens(
                    k,
                    Embed {
                        weight: &w.text_embed,
                        ids: &buf.tok,
                        y: &mut buf.h,
                        id_off: 0,
                        y_off: 0,
                        rows,
                        dim: TEXT_H,
                    },
                )?;
                for index in 0..w.text.len() {
                    let unwindowed = w.text[index].full || plant == TextPlant::WindowIgnored;
                    let window_left = if unwindowed { None } else { Some(slide_left) };
                    let step = TextStep {
                        rows,
                        plant,
                        window_left,
                    };
                    if unwindowed {
                        text_layer(&w.text[index], k, &mut flash.text_full, buf, blas, step)?;
                    } else {
                        text_layer(&w.text[index], k, &mut flash.text_slide, buf, blas, step)?;
                    }
                }
                rms(
                    k,
                    &buf.meta,
                    Rms {
                        x: &buf.h,
                        y: &mut buf.n,
                        w: &w.text_norm,
                        rows,
                        width: TEXT_H,
                        mode: RmsMode::ZeroCentered,
                        eps: TEXT_EPS,
                    },
                )?;
                gemm(
                    k,
                    blas,
                    Gemm {
                        w: &w.text_proj,
                        x: &mut buf.n,
                        y: &mut buf.d,
                        x_off: 0,
                        y_off: 0,
                        logical: rows,
                        output: TEXT_OUT,
                        input: TEXT_H,
                    },
                )
            };
            if plant == TextPlant::Nominal {
                with_graph(k, Replay::Text(rows), &mut body)?;
            } else {
                body()?;
            }
        }
        eprintln!(
            "GRAPH captures={} launches={}",
            k.graph_captures.get(),
            k.graph_launches.get()
        );
        download_f32(k, &buf.d, rows * TEXT_OUT)
    }

    pub fn sliding_layer(&mut self, hidden: &[f32], plant: TextPlant) -> Result<Vec<f32>> {
        ensure!(
            matches!(plant, TextPlant::Nominal | TextPlant::WindowIgnored),
            "sliding plant"
        );
        ensure!(hidden.len().is_multiple_of(TEXT_H), "sliding input");
        let rows = hidden.len() / TEXT_H;
        ensure!((1..=TEXT_MAX).contains(&rows), "sliding rows {rows}");
        ensure!(
            hidden.iter().all(|value| value.is_finite()),
            "non-finite sliding input"
        );
        let host: Vec<bf16> = hidden.iter().copied().map(bf16::from_f32).collect();
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        ensure!(!w.text[0].full, "layer 0 is full");
        copy_h2d(k, &host, &mut buf.h.slice_mut(..host.len()))?;
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, 0)?;
        let slide_left = flash.slide_left;
        ensure!(slide_left > 0, "sliding window left");
        let ignored = plant == TextPlant::WindowIgnored;
        let window_left = if ignored { None } else { Some(slide_left) };
        let step = TextStep {
            rows,
            plant,
            window_left,
        };
        if ignored {
            text_layer(&w.text[0], k, &mut flash.text_full, buf, blas, step)?;
        } else {
            text_layer(&w.text[0], k, &mut flash.text_slide, buf, blas, step)?;
        }
        download_f32(k, &buf.h, rows * TEXT_H)
    }

    pub fn backbone(
        &mut self,
        projected: &[f32],
        positions: &Positions,
        codes: &[i32],
        plant_audio: bool,
    ) -> Result<Vec<f32>> {
        check_positions(positions, self.k.geometry)?;
        ensure!(
            projected.len() == positions.text.len() * BB_H,
            "projected length"
        );
        ensure!(
            codes.len() == positions.audio.len() * BOOKS,
            "audio code length"
        );
        ensure!(
            projected.iter().all(|value| value.is_finite()),
            "non-finite projected"
        );
        for &id in codes {
            ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
        }
        if plant_audio {
            ensure!(!positions.audio.is_empty(), "audio plant with no audio");
        }
        let rows = positions.seq;
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        let audio = if positions.audio.is_empty() {
            Vec::new()
        } else if plant_audio {
            let rotated = rotate_audio_table(k, &w.audio)?;
            sum_audio(k, &rotated, buf, codes, positions.audio.len())?
        } else {
            sum_audio(k, &w.audio, buf, codes, positions.audio.len())?
        };
        let eos = if positions.eos.is_empty() {
            None
        } else {
            let zeros = [0i32; BOOKS];
            Some(sum_audio(k, &w.audio, buf, &zeros, 1)?)
        };
        let hidden = assemble_hidden(projected, positions, &audio, eos.as_deref())?;
        copy_h2d(k, &hidden, &mut buf.h.slice_mut(..hidden.len()))?;
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, 0)?;
        let geom = DecGeom {
            rows,
            hidden: BB_H,
            intermediate: BB_I,
            q_heads: BB_HEADS,
            kv_heads: BB_KV,
            dim: BB_DIM,
            eps: BB_EPS,
        };
        for index in 0..w.backbone.len() {
            decoder_layer(
                k,
                buf,
                blas,
                DecPass {
                    layer: &w.backbone[index],
                    table: &k.table_backbone,
                    flash: &mut flash.backbone,
                    kind: RopeKind::Cast,
                    geom,
                    origin: 0,
                    capacity: rows,
                    slot: KvSlot::Shared,
                },
            )?;
        }
        rms(
            k,
            &buf.meta,
            Rms {
                x: &buf.h,
                y: &mut buf.n,
                w: &w.backbone_norm,
                rows,
                width: BB_H,
                mode: RmsMode::Standard,
                eps: BB_EPS,
            },
        )?;
        gemm(
            k,
            blas,
            Gemm {
                w: &w.lm,
                x: &mut buf.n,
                y: &mut buf.d,
                x_off: 0,
                y_off: 0,
                logical: rows,
                output: BB_VOCAB,
                input: BB_H,
            },
        )?;
        download_f32(k, &buf.d, rows * BB_VOCAB)
    }

    pub fn depth(
        &mut self,
        cond: &[f32],
        codes: &[i32],
        frames: usize,
        plant_head: bool,
    ) -> Result<Vec<f32>> {
        ensure!(
            (1..=self.k.geometry.frames).contains(&frames),
            "frames {frames}"
        );
        ensure!(cond.len() == frames * BB_H, "cond length");
        ensure!(codes.len() == frames * DP_ROWS, "depth code length");
        ensure!(
            cond.iter().all(|value| value.is_finite()),
            "non-finite cond"
        );
        let mut id_rows = Vec::with_capacity(frames);
        for frame in 0..frames {
            let start = frame * DP_ROWS;
            id_rows.push(depth_ids(&codes[start..start + DP_ROWS])?);
        }
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        let required_kv = DP_KV * DP_ROWS * DP_DIM;
        ensure!(
            buf.k.len() >= required_kv && buf.v.len() >= required_kv,
            "shared depth KV capacity {}/{} below {required_kv}",
            buf.k.len(),
            buf.v.len()
        );
        set_meta(k, &mut buf.meta, DP_ROWS)?;
        for frame in 0..frames {
            let cond_row = &cond[frame * BB_H..(frame + 1) * BB_H];
            depth_frame(
                k,
                buf,
                blas,
                DepthIn {
                    layers: &w.depth,
                    norm: &w.depth_norm,
                    projector: &w.projector,
                    embed: &w.audio,
                    table: &k.table_depth,
                    flash: &mut flash.depth,
                    cond: cond_row,
                    ids: &id_rows[frame],
                    frame,
                    slot: KvSlot::Shared,
                },
            )?;
        }
        depth_heads(k, buf, blas, &w.heads, frames, plant_head)
    }

    pub fn sample_decode(
        &mut self,
        projected: &[f32],
        text_rows: usize,
        sampling: crate::generate::sampling::Sampling,
        seed: u64,
    ) -> Result<Vec<i32>> {
        ensure!((1..=TEXT_MAX).contains(&text_rows), "text rows {text_rows}");
        ensure!(
            projected.len() == text_rows * BB_H && projected.iter().all(|value| value.is_finite()),
            "sampled projected text"
        );
        ensure!(
            self.k.geometry.backbone == text_rows + self.k.geometry.frames,
            "sampled generation geometry"
        );
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.stream.memset_zeros(&mut buf.backbone_history)?;
        k.captured.borrow_mut().depth_sample = None;
        upload_hidden(k, buf, projected)?;
        let mut output = Vec::new();
        for frame in 0..k.geometry.frames {
            let prefill = frame == 0;
            let rows = if prefill { text_rows } else { 1 };
            let origin = if prefill { 0 } else { text_rows + frame - 1 };
            let score_row = if prefill { text_rows - 1 } else { 0 };
            backbone_rows(
                k,
                buf,
                blas,
                ScorePass {
                    layers: &w.backbone,
                    norm: &w.backbone_norm,
                    lm: &w.lm,
                    table: &k.table_backbone,
                    flash: &mut flash.backbone,
                    rows,
                    origin: i32::try_from(origin)?,
                    score_row,
                },
                (!prefill).then_some(&w.audio),
                false,
            )?;
            k.stream
                .memcpy_htod(&[frame as u64], &mut buf.sample_counters.slice_mut(0..1))?;
            k.h2d.set(k.h2d.get() + std::mem::size_of::<u64>() as u64);
            sample_rows(
                k,
                &buf.d,
                &mut buf.probabilities,
                &mut buf.picked,
                &mut buf.backbone_history,
                &buf.sample_counters,
                SampleRequest {
                    source_start: score_row * BB_VOCAB,
                    picked_start: 0,
                    rows: 1,
                    vocab: BB_VOCAB,
                    sampling,
                    seed,
                    stream: 0,
                    counter_index: 0,
                    allow: 2051,
                    repetition: true,
                },
            )?;
            let backbone = download_u32(k, &buf.picked, 0, 1)?[0];
            if backbone == 2051 {
                break;
            }
            ensure!(backbone < 2048, "reserved backbone token {backbone}");
            let cond = download_row(k, &buf.n, score_row, BB_H)?;
            let mut codes = [0i32; BOOKS];
            codes[0] = i32::try_from(backbone)?;
            sample_depth(
                k,
                buf,
                blas,
                DepthSample {
                    w,
                    flash: &mut flash.depth,
                    cond: &cond,
                    frame,
                    sampling,
                    seed,
                },
            )?;
            let depth = download_u32(k, &buf.picked, 1, HEAD_N)?;
            for (book, id) in depth.into_iter().enumerate() {
                ensure!(id < 2048, "reserved depth token {id}");
                codes[book + 1] = i32::try_from(id)?;
            }
            output.extend_from_slice(&codes);
            if frame + 1 < k.geometry.frames {
                stage_audio_codes(k, buf, &codes)?;
            }
        }
        ensure!(!output.is_empty(), "Breeze generated no audio frames");
        Ok(output)
    }

    /// Backbone KV is one BB_MAX cache per layer. Depth KV is DP_KV by DP_ROWS by DP_DIM, rewritten at positions 0..DP_ROWS before each depth attention.
    pub fn greedy_decode(
        &mut self,
        projected: &[f32],
        cond: &[f32],
        text_rows: usize,
        fed: &[i32],
        frames: &[i32],
        plant_head: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = self.decode_greedy(GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head,
            ids_only: false,
        })?;
        Ok((out.backbone, out.depth))
    }

    pub fn greedy_ids(
        &mut self,
        projected: &[f32],
        cond: &[f32],
        text_rows: usize,
        fed: &[i32],
        frames: &[i32],
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let out = self.decode_greedy(GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head: false,
            ids_only: true,
        })?;
        Ok((out.backbone_ids, out.depth_ids))
    }

    fn decode_greedy(&mut self, input: GreedyIn<'_>) -> Result<GreedyOut> {
        let GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head,
            ids_only,
        } = input;
        let keep_scores = !ids_only;
        let (audio_steps, depth_frames) =
            decode_shape(projected, cond, text_rows, fed, frames, self.k.geometry)?;
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.drains.set(0);
        k.h2d.set(0);
        k.d2h.set(0);
        k.d2d.set(0);
        k.graph_launches.set(0);
        k.graph_captures.set(0);
        #[cfg(test)]
        if k.pad_plant.get() == 2 || k.pad_plant.get() == 3 {
            k.pad_once.set(false);
        }
        upload_hidden(k, buf, projected)?;
        let mut backbone = Vec::new();
        let mut depth = Vec::new();
        let mut backbone_ids = Vec::new();
        let mut depth_ids = Vec::new();
        if ids_only {
            backbone_ids.reserve(audio_steps + 1);
            depth_ids.reserve(depth_frames * HEAD_N);
        } else {
            backbone.reserve((audio_steps + 1) * BB_VOCAB);
            depth.reserve(depth_frames * HEAD_N * (CODEBOOK as usize));
        }
        let prefill_scores = backbone_rows(
            k,
            buf,
            blas,
            ScorePass {
                layers: &w.backbone,
                norm: &w.backbone_norm,
                lm: &w.lm,
                table: &k.table_backbone,
                flash: &mut flash.backbone,
                rows: text_rows,
                origin: 0,
                score_row: text_rows - 1,
            },
            None,
            keep_scores,
        )?;
        if ids_only {
            let id = download_u32(k, &buf.picked, 0, 1)?;
            take_backbone_id(&mut backbone_ids, id[0])?;
        } else {
            backbone.extend(prefill_scores);
        }
        let mut fed_rows = fed.chunks(BOOKS);
        let mut cond_rows = cond.chunks(BB_H);
        for (frame, codes) in frames.chunks(BOOKS).enumerate() {
            let row = cond_rows.next().context("cond row")?;
            let depth_scores = depth_step(
                k,
                buf,
                blas,
                DepthStep {
                    w,
                    flash: &mut flash.depth,
                    cond: row,
                    codes,
                    frame,
                    plant: plant_head,
                },
                keep_scores,
            )?;
            if frame < audio_steps {
                let fed_row = fed_rows.next().context("fed row")?;
                stage_audio_codes(k, buf, fed_row)?;
                let origin = i32::try_from(text_rows + frame)?;
                let step_scores = backbone_rows(
                    k,
                    buf,
                    blas,
                    ScorePass {
                        layers: &w.backbone,
                        norm: &w.backbone_norm,
                        lm: &w.lm,
                        table: &k.table_backbone,
                        flash: &mut flash.backbone,
                        rows: 1,
                        origin,
                        score_row: 0,
                    },
                    Some(&w.audio),
                    keep_scores,
                )?;
                if ids_only {
                    let packed = download_u32(k, &buf.picked, 0, BOOKS)?;
                    take_backbone_id(&mut backbone_ids, packed[0])?;
                    take_depth_ids(&mut depth_ids, &packed[1..])?;
                } else {
                    depth.extend(depth_scores);
                    backbone.extend(step_scores);
                }
            } else if ids_only {
                let heads = download_u32(k, &buf.picked, 1, HEAD_N)?;
                take_depth_ids(&mut depth_ids, &heads)?;
            } else {
                depth.extend(depth_scores);
            }
        }
        if ids_only {
            ensure!(backbone_ids.len() == audio_steps + 1, "backbone ids");
            ensure!(depth_ids.len() == depth_frames * HEAD_N, "depth ids");
        } else {
            ensure!(
                backbone.len() == (audio_steps + 1) * BB_VOCAB,
                "backbone scores"
            );
            ensure!(
                depth.len() == depth_frames * HEAD_N * (CODEBOOK as usize),
                "depth scores"
            );
        }
        // per_layer: 2 RMS, 4 QKV/O GEMMs, 1 RoPE, 1 attention, 2 residuals, 3 MLP GEMMs, 1 SwiGLU.
        let per_layer = 14;
        let prefill = BB_LAYERS * per_layer + 3;
        let step = prefill + 1;
        let frame_launches = 2 + DP_LAYERS * per_layer + 1 + HEAD_N + HEAD_N;
        eprintln!(
            "LAUNCH backbone_prefill={prefill} backbone_step={step} depth_frame={frame_launches}"
        );
        let (backbone_row_bytes, depth_row_bytes) = if ids_only {
            (4, 4)
        } else {
            (BB_VOCAB * 4, (CODEBOOK as usize) * 4)
        };
        eprintln!(
            "COPY backbone_row_bytes={backbone_row_bytes} backbone_copies={} depth_row_bytes={depth_row_bytes} depth_copies={} depth_kv_clears={}",
            audio_steps + 1,
            depth_frames * HEAD_N,
            0
        );
        let (drains, h2d, d2h, d2d) = if ids_only {
            traffic_ids(text_rows, audio_steps, depth_frames)
        } else {
            traffic(text_rows, audio_steps, depth_frames)
        };
        eprintln!(
            "TRAFFIC drains={drains} h2d={h2d} d2h={d2h} d2d={d2d} got_drains={} got_h2d={} got_d2h={} got_d2d={}",
            k.drains.get(),
            k.h2d.get(),
            k.d2h.get(),
            k.d2d.get()
        );
        eprintln!(
            "GRAPH captures={} launches={}",
            k.graph_captures.get(),
            k.graph_launches.get()
        );
        ensure!(
            k.drains.get() == drains
                && k.h2d.get() == h2d
                && k.d2h.get() == d2h
                && k.d2d.get() == d2d,
            "traffic"
        );
        Ok(GreedyOut {
            backbone,
            depth,
            backbone_ids,
            depth_ids,
        })
    }
}
