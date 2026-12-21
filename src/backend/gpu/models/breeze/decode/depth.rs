use super::layers::{DepthIn, decoder_layer, launch_row_sum};
use super::*;

pub(super) fn depth_ids(codes: &[i32]) -> Result<[u32; DP_ROWS]> {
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

pub(super) fn depth_frame(k: &Kern, buf: &mut Buf, blas: &Blas, input: DepthIn<'_>) -> Result<()> {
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

pub(super) fn depth_heads(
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

pub(super) struct ScorePass<'a> {
    pub(super) layers: &'a [DecoderLayer],
    pub(super) norm: &'a CudaSlice<bf16>,
    pub(super) lm: &'a CudaSlice<bf16>,
    pub(super) table: &'a CudaSlice<bf16>,
    pub(super) flash: &'a mut Flash,
    pub(super) rows: usize,
    pub(super) origin: i32,
    pub(super) score_row: usize,
}

pub(super) struct DepthStep<'a> {
    pub(super) w: &'a Weights,
    pub(super) flash: &'a mut Flash,
    pub(super) cond: &'a [f32],
    pub(super) codes: &'a [i32],
    pub(super) frame: usize,
    pub(super) plant: bool,
}

pub(super) fn upload_hidden(k: &Kern, buf: &mut Buf, src: &[f32]) -> Result<()> {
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

pub(super) fn stage_audio_codes(k: &Kern, buf: &mut Buf, codes: &[i32]) -> Result<()> {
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

pub(super) fn backbone_rows(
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

pub(super) fn depth_step(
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

pub(super) struct DepthSample<'a> {
    pub(super) w: &'a Weights,
    pub(super) flash: &'a mut Flash,
    pub(super) cond: &'a [f32],
    pub(super) frame: usize,
    pub(super) sampling: crate::generate::sampling::Sampling,
    pub(super) seed: u64,
}

pub(super) fn sample_depth(
    k: &Kern,
    buf: &mut Buf,
    blas: &Blas,
    step: DepthSample<'_>,
) -> Result<()> {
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
