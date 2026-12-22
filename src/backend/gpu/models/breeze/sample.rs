use super::*;

pub(super) fn download_elems(
    k: &Kern,
    src: &CudaSlice<bf16>,
    start: usize,
    n: usize,
) -> Result<Vec<f32>> {
    let end = start.checked_add(n).context("score offset")?;
    ensure!(end <= src.len(), "score row");
    let raw = k.stream.clone_dtoh(&src.slice(start..end))?;
    k.stream.synchronize()?;
    k.d2h.set(k.d2h.get() + (n * 2) as u64);
    k.drains.set(k.drains.get() + 1);
    let out: Vec<f32> = raw.iter().map(|value| value.to_f32()).collect();
    ensure!(
        out.iter().all(|value| value.is_finite()),
        "Runner FAIL non-finite candidate"
    );
    Ok(out)
}

pub(super) fn download_f32(k: &Kern, src: &CudaSlice<bf16>, n: usize) -> Result<Vec<f32>> {
    download_elems(k, src, 0, n)
}

pub(super) fn download_row(
    k: &Kern,
    src: &CudaSlice<bf16>,
    row: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let start = row.checked_mul(width).context("score offset")?;
    download_elems(k, src, start, width)
}

pub(super) fn download_u32(
    k: &Kern,
    src: &CudaSlice<u32>,
    start: usize,
    n: usize,
) -> Result<Vec<u32>> {
    let end = start.checked_add(n).context("id offset")?;
    ensure!(n > 0 && end <= src.len(), "id row");
    let raw = k.stream.clone_dtoh(&src.slice(start..end))?;
    k.stream.synchronize()?;
    k.d2h.set(k.d2h.get() + (n * 4) as u64);
    k.drains.set(k.drains.get() + 1);
    Ok(raw)
}

fn argmax_row(
    k: &Kern,
    logits: &CudaSlice<bf16>,
    row: usize,
    width: usize,
    token: &mut CudaViewMut<'_, u32>,
) -> Result<()> {
    let start = row.checked_mul(width).context("argmax row")?;
    let end = start.checked_add(width).context("argmax row")?;
    ensure!(width > 0 && end <= logits.len(), "argmax row");
    let view = logits.slice(start..end);
    let vocab = i32::try_from(width)?;
    // Strictly greater wins. An equal value keeps the lower index.
    unsafe {
        k.stream
            .launch_builder(&k.ops.argmax)
            .arg(&view)
            .arg(token)
            .arg(&vocab)
            .launch(ops::grid(1, 1024))?;
    }
    Ok(())
}

pub(super) fn argmax_backbone(k: &Kern, buf: &mut Buf, row: usize) -> Result<()> {
    let Buf { d, picked, .. } = buf;
    let mut token = picked.slice_mut(0..1);
    argmax_row(k, d, row, BB_VOCAB, &mut token)
}

pub(super) fn argmax_heads(k: &Kern, buf: &mut Buf) -> Result<()> {
    let vocab = CODEBOOK as usize;
    let base = gemm_rows(1, DP_H);
    let Buf {
        head_out, picked, ..
    } = buf;
    for book in 0..HEAD_N {
        let mut token = picked.slice_mut(book + 1..book + 2);
        argmax_row(k, head_out, base + book, vocab, &mut token)?;
    }
    Ok(())
}

pub(super) fn depth_sample_counter(frame: usize) -> u64 {
    frame as u64 * HEAD_N as u64
}

pub(super) struct SampleRequest {
    pub(super) source_start: usize,
    pub(super) picked_start: usize,
    pub(super) rows: usize,
    pub(super) vocab: usize,
    pub(super) sampling: crate::generate::sampling::Sampling,
    pub(super) seed: u64,
    pub(super) stream: u64,
    pub(super) counter_index: usize,
    pub(super) allow: i32,
    pub(super) repetition: bool,
}

pub(super) fn sample_rows(
    k: &Kern,
    logits: &CudaSlice<bf16>,
    probabilities: &mut CudaSlice<f32>,
    picked: &mut CudaSlice<u32>,
    backbone_history: &mut CudaSlice<i32>,
    sample_counters: &CudaSlice<u64>,
    request: SampleRequest,
) -> Result<()> {
    let elements = request
        .rows
        .checked_mul(request.vocab)
        .context("sampling rows")?;
    ensure!(
        request.source_start + elements <= logits.len() && elements <= probabilities.len(),
        "sampling logits extent"
    );
    ensure!(
        request.picked_start + request.rows <= picked.len(),
        "sampling token extent"
    );
    ensure!(
        backbone_history.len() >= request.vocab,
        "sampling history extent"
    );
    ensure!(
        request.counter_index + request.rows <= sample_counters.len(),
        "sampling counter extent"
    );
    let counter = sample_counters.slice(request.counter_index..request.counter_index + 1);
    let source = logits.slice(request.source_start..request.source_start + elements);
    let mut probs = probabilities.slice_mut(..elements);
    let mut out = picked.slice_mut(request.picked_start..request.picked_start + request.rows);
    let rows_i = i32::try_from(request.rows)?;
    let vocab_i = i64::try_from(request.vocab)?;
    let top_k = i32::try_from(request.sampling.top_k)?;
    let repetition_penalty = if request.repetition {
        request.sampling.repetition_penalty
    } else {
        1.0
    };
    let track_history = request.repetition as i32;
    unsafe {
        k.stream
            .launch_builder(&k.distribution)
            .arg(&source)
            .arg(&mut probs)
            .arg(&rows_i)
            .arg(&vocab_i)
            .arg(&request.sampling.temperature)
            .arg(&top_k)
            .arg(&request.sampling.top_p)
            .arg(&*backbone_history)
            .arg(&repetition_penalty)
            .arg(&2048i32)
            .arg(&2050i32)
            .arg(&request.allow)
            .launch(ops::grid(request.rows, 256u32))?;
        k.stream
            .launch_builder(&k.categorical)
            .arg(&mut probs)
            .arg(&mut out)
            .arg(&rows_i)
            .arg(&vocab_i)
            .arg(&request.seed)
            .arg(&request.stream)
            .arg(&counter)
            .arg(&256i32)
            .arg(backbone_history)
            .arg(&track_history)
            .launch(ops::grid(request.rows, 256u32))?;
    }
    Ok(())
}

pub(super) fn take_backbone_id(ids: &mut Vec<u32>, id: u32) -> Result<()> {
    ensure!((id as usize) < BB_VOCAB, "backbone id {id}");
    ids.push(id);
    Ok(())
}

pub(super) fn take_depth_ids(ids: &mut Vec<u32>, row: &[u32]) -> Result<()> {
    ensure!(row.len() == HEAD_N, "depth ids");
    for &id in row {
        ensure!((id as usize) < CODEBOOK as usize, "depth id {id}");
        ids.push(id);
    }
    Ok(())
}

pub(super) fn depth_d2d_bytes() -> u64 {
    (DP_ROWS * DP_H * 2 + HEAD_N * DP_H * 2 + 2 * HEAD_N * (CODEBOOK as usize) * 2) as u64
}

pub(super) fn depth_sample_d2d_bytes() -> u64 {
    (HEAD_N * 9 * 4) as u64
}

pub(super) fn traffic(
    text_rows: usize,
    audio_steps: usize,
    depth_frames: usize,
) -> (u64, u64, u64, u64) {
    let passes = audio_steps + 1;
    let h2d = (text_rows * BB_H * 2) as u64
        + (passes * 36) as u64
        + (audio_steps * BOOKS * 4) as u64
        + (depth_frames * (32 + 64 + BB_H * 2 + 4)) as u64;
    let d2h =
        (passes * BB_VOCAB * 2) as u64 + (depth_frames * HEAD_N * (CODEBOOK as usize) * 2) as u64;
    let d2d = (depth_frames as u64) * depth_d2d_bytes() + (audio_steps * BB_H * 2) as u64;
    let drains = (passes * 3 + 1 + audio_steps + depth_frames * 5) as u64;
    (drains, h2d, d2h, d2d)
}

pub(super) fn traffic_ids(
    text_rows: usize,
    audio_steps: usize,
    depth_frames: usize,
) -> (u64, u64, u64, u64) {
    let (drains, h2d, _, d2d) = traffic(text_rows, audio_steps, depth_frames);
    let passes = (audio_steps + 1) as u64;
    let d2h = (passes + (depth_frames * HEAD_N) as u64) * 4;
    (drains - audio_steps as u64, h2d, d2h, d2d)
}

pub(super) fn alloc_buf(stream: &Arc<CudaStream>, geometry: Geometry) -> Result<Buf> {
    let workspace_rows = geometry.backbone.max(17);
    let text_rows = geometry.backbone - geometry.frames;
    let mlp_elems = (gemm_rows(text_rows, TEXT_H) * TEXT_I)
        .max(gemm_rows(geometry.backbone, BB_H) * BB_I)
        .max(gemm_rows(geometry.frames, DP_H) * DP_I);
    let h_elems = (workspace_rows * BB_H).max(DP_ROWS * DP_H);
    let kv_elems = (BB_KV * geometry.backbone * BB_DIM).max(DP_KV * DP_ROWS * DP_DIM);
    let qkv_elems = (workspace_rows * (BB_Q + 2 * BB_KVW)).max(DP_ROWS * (DP_Q + 2 * DP_KVW));
    let mut lk = Vec::with_capacity(BB_LAYERS);
    let mut lv = Vec::with_capacity(BB_LAYERS);
    for _ in 0..BB_LAYERS {
        lk.push(stream.alloc_zeros(kv_elems)?);
        lv.push(stream.alloc_zeros(kv_elems)?);
    }
    let depth_kv_elems = DP_KV * DP_ROWS * DP_DIM;
    let mut ldk = Vec::with_capacity(DP_LAYERS);
    let mut ldv = Vec::with_capacity(DP_LAYERS);
    for _ in 0..DP_LAYERS {
        ldk.push(stream.alloc_zeros(depth_kv_elems)?);
        ldv.push(stream.alloc_zeros(depth_kv_elems)?);
    }
    let head_in_rows = geometry.frames.max(gemm_rows(1, DP_H));
    let head_out_rows = geometry.frames.max(gemm_rows(1, DP_H) + HEAD_N);
    Ok(Buf {
        h: stream.alloc_zeros(h_elems)?,
        n: stream.alloc_zeros(h_elems)?,
        d: stream.alloc_zeros(workspace_rows * BB_VOCAB)?,
        gate: stream.alloc_zeros(mlp_elems)?,
        up: stream.alloc_zeros(mlp_elems)?,
        act: stream.alloc_zeros(mlp_elems)?,
        qkv: stream.alloc_zeros(qkv_elems)?,
        k: stream.alloc_zeros(kv_elems)?,
        v: stream.alloc_zeros(kv_elems)?,
        lk,
        lv,
        dk: stream.alloc_zeros(DP_KV * DP_ROWS * DP_DIM)?,
        dv: stream.alloc_zeros(DP_KV * DP_ROWS * DP_DIM)?,
        ldk,
        ldv,
        attn: stream.alloc_zeros(h_elems)?,
        audio: stream.alloc_zeros(geometry.frames * BB_H)?,
        stack: stream.alloc_zeros(geometry.frames * DP_ROWS * DP_H)?,
        head_in: stream.alloc_zeros(head_in_rows * DP_H)?,
        head_out: stream.alloc_zeros(head_out_rows * (CODEBOOK as usize))?,
        embed_ws: stream.alloc_zeros(EMBED_WS)?,
        meta: stream.alloc_zeros(8)?,
        start: stream.alloc_zeros(1)?,
        tok: stream.alloc_zeros(TEXT_MAX)?,
        ids: stream.alloc_zeros(geometry.frames * BOOKS)?,
        picked: stream.alloc_zeros(BOOKS)?,
        probabilities: stream.alloc_zeros(BOOKS * BB_VOCAB)?,
        backbone_history: stream.alloc_zeros(BB_VOCAB)?,
        sample_counters: stream.alloc_zeros(HEAD_N)?,
    })
}

pub(super) fn audio_source_book(book: usize) -> usize {
    (book + 1) % BOOKS
}

pub(super) fn decode_shape(
    projected: &[f32],
    cond: &[f32],
    text_rows: usize,
    fed: &[i32],
    frames: &[i32],
    geometry: Geometry,
) -> Result<(usize, usize)> {
    ensure!(fed.len().is_multiple_of(BOOKS), "fed codes");
    ensure!(frames.len().is_multiple_of(BOOKS), "depth codes");
    ensure!(cond.len().is_multiple_of(BB_H), "cond");
    let audio_steps = fed.len() / BOOKS;
    let depth_frames = frames.len() / BOOKS;
    ensure!(
        (1..=geometry.frames).contains(&depth_frames),
        "frames {depth_frames}"
    );
    ensure!(cond.len() == depth_frames * BB_H, "cond length");
    ensure!((1..=TEXT_MAX).contains(&text_rows), "text rows {text_rows}");
    ensure!(
        audio_steps >= 1 && depth_frames >= audio_steps,
        "decode steps"
    );
    ensure!(
        text_rows + audio_steps <= geometry.backbone,
        "decode length"
    );
    ensure!(projected.len() == text_rows * BB_H, "projected length");
    ensure!(
        projected.iter().all(|value| value.is_finite()),
        "non-finite projected"
    );
    ensure!(
        cond.iter().all(|value| value.is_finite()),
        "non-finite cond"
    );
    Ok((audio_steps, depth_frames))
}
