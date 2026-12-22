use super::*;

pub(super) fn copy_h2d<T: DeviceRepr>(
    k: &Kern,
    host: &[T],
    device: &mut impl DevicePtrMut<T>,
) -> Result<()> {
    k.stream.memcpy_htod(host, device)?;
    k.stream.synchronize()?;
    k.h2d.set(k.h2d.get() + std::mem::size_of_val(host) as u64);
    k.drains.set(k.drains.get() + 1);
    Ok(())
}

pub(super) fn copy_d2d<T: DeviceRepr>(
    k: &Kern,
    src: &impl DevicePtr<T>,
    dst: &mut impl DevicePtrMut<T>,
) -> Result<()> {
    k.stream.memcpy_dtod(src, dst)?;
    k.d2d.set(k.d2d.get() + src.num_bytes() as u64);
    Ok(())
}

fn replay_d2d(kind: Replay) -> u64 {
    match kind {
        Replay::Step => (BB_H * 2) as u64,
        Replay::Depth => depth_d2d_bytes(),
        Replay::DepthSample => depth_sample_d2d_bytes(),
        Replay::Prefill(_) | Replay::Text(_) => 0,
    }
}

pub(super) fn with_graph(
    k: &Kern,
    kind: Replay,
    mut body: impl FnMut() -> Result<()>,
) -> Result<()> {
    if !k.graph_on.get() {
        return body();
    }
    if k.captured.borrow().contains(kind) {
        let graphs = k.captured.borrow();
        let graph = graphs.get(kind).context("graph")?;
        graph.launch().context("graph launch")?;
        drop(graphs);
        k.graph_launches.set(k.graph_launches.get() + 1);
        k.d2d.set(k.d2d.get() + replay_d2d(kind));
        return Ok(());
    }
    let saved = (k.drains.get(), k.h2d.get(), k.d2h.get(), k.d2d.get());
    body()?;
    k.stream.synchronize().context("graph warmup")?;
    k.drains.set(saved.0);
    k.h2d.set(saved.1);
    k.d2h.set(saved.2);
    k.d2d.set(saved.3);
    if !k.closure_frozen.get() {
        k.closure.freeze_fixed()?;
        k.closure_frozen.set(true);
    }
    k.closure.capture()?;
    k.stream
        .begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
        .context("graph begin")?;
    let ran = body();
    let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
        k.stream.clone(),
        cudarc::driver::sys::CUgraphInstantiate_flags(0),
    );
    ran.context("graph body")?;
    let graph = captured?.context("empty graph")?;
    graph.upload().context("graph upload")?;
    k.stream.synchronize().context("graph upload")?;
    k.captured.borrow_mut().insert(kind, graph);
    k.graph_captures.set(k.graph_captures.get() + 1);
    Ok(())
}

pub(super) fn upload_origin(k: &Kern, start: &mut CudaSlice<i32>, origin: i32) -> Result<()> {
    copy_h2d(k, &[origin], start)
}

fn rank3(
    buf: &CudaSlice<bf16>,
    stream: &Arc<CudaStream>,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 3>> {
    contracts::view(
        buf,
        stream,
        0,
        [u32::try_from(rows)?, 1, u32::try_from(width)?],
        [u64::try_from(width)?, u64::try_from(width)?, 1],
    )
}

fn weight1(buf: &CudaSlice<bf16>, stream: &Arc<CudaStream>, n: usize) -> Result<Tensor<bf16, 1>> {
    contracts::view(buf, stream, 0, [u32::try_from(n)?], [1])
}

fn domain(meta: &CudaSlice<i32>, stream: &Arc<CudaStream>, rows: usize) -> Result<RowDomain> {
    let (ptr, _guard) = meta.device_ptr(stream);
    Ok(RowDomain {
        meta: SeqRef { ptr },
        row_base: 0,
        row_capacity: u32::try_from(rows)?,
    })
}

pub(super) fn set_meta(k: &Kern, meta: &mut CudaSlice<i32>, rows: usize) -> Result<()> {
    let rows = i32::try_from(rows)?;
    copy_h2d(k, &[0, rows, rows, rows, 1, 0, 0, 0], meta)
}

pub(super) fn qkv_layout(
    logical: usize,
    input: usize,
    q_width: usize,
    kv_width: usize,
) -> Result<(usize, usize)> {
    let m = gemm_rows(logical, input);
    let k_off = m.checked_mul(q_width).context("qkv offset")?;
    let v_off = k_off
        .checked_add(m.checked_mul(kv_width).context("qkv offset")?)
        .context("qkv offset")?;
    Ok((k_off, v_off))
}

#[cfg(test)]
fn plant_gemm_rows(
    k: &Kern,
    x: &mut CudaSlice<bf16>,
    x_off: usize,
    logical: usize,
    input: usize,
    rows: usize,
) -> Result<()> {
    const BITS: u16 = 0x4280; // bf16 64
    let mode = k.pad_plant.get();
    let (off, n) = if mode == 1 && rows > logical {
        (x_off + logical * input, (rows - logical) * input)
    } else if mode == 2 && !k.pad_once.get() {
        k.pad_once.set(true);
        (x_off, input)
    } else if mode == 3 && !k.pad_once.get() && logical == DP_ROWS && input == BB_H {
        // Projector input row 0 is the depth cond row.
        k.pad_once.set(true);
        (x_off, input)
    } else {
        return Ok(());
    };
    ensure!(n > 0 && off.saturating_add(n) <= x.len(), "pad plant");
    let (ptr, _guard) = x.device_ptr_mut(&k.stream);
    let dst = ptr + (off * std::mem::size_of::<bf16>()) as u64;
    // SAFETY: dst names n bf16 elements inside this stream's slice.
    unsafe {
        cudarc::driver::sys::cuMemsetD16Async(dst, BITS, n, k.stream.cu_stream())
            .result()
            .context("pad plant")?;
    }
    Ok(())
}

pub(super) fn gemm(k: &Kern, blas: &Blas, g: Gemm<'_>) -> Result<()> {
    let rows = gemm_rows(g.logical, g.input);
    let x_need = g
        .x_off
        .checked_add(rows.checked_mul(g.input).context("gemm extent")?)
        .context("gemm extent")?;
    let y_need = g
        .y_off
        .checked_add(rows.checked_mul(g.output).context("gemm extent")?)
        .context("gemm extent")?;
    ensure!(x_need <= g.x.len() && y_need <= g.y.len(), "gemm buffer");
    #[cfg(not(test))]
    let _ = k;
    #[cfg(test)]
    plant_gemm_rows(k, g.x, g.x_off, g.logical, g.input, rows)?;
    blas.linear(
        g.w,
        &g.x.slice(g.x_off..x_need),
        &mut g.y.slice_mut(g.y_off..y_need),
        rows,
        g.output,
        g.input,
    )
}

pub(super) fn rms(k: &Kern, meta: &CudaSlice<i32>, call: Rms<'_>) -> Result<()> {
    let rows = domain(meta, &k.stream, call.rows)?;
    let x = rank3(call.x, &k.stream, call.rows, call.width)?;
    let mut y = TensorMut(rank3(call.y, &k.stream, call.rows, call.width)?);
    let weight = weight1(call.w, &k.stream, call.width)?;
    k.common.norm.rms_with(
        &k.stream,
        rows,
        x,
        weight,
        &mut y,
        RmsOptions {
            mode: call.mode,
            eps: call.eps,
        },
    )
}

pub(super) fn gelu(
    k: &Kern,
    gate: &CudaSlice<bf16>,
    up: &CudaSlice<bf16>,
    act: &mut CudaSlice<bf16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    let x = rank3(gate, &k.stream, rows, width)?;
    let up = rank3(up, &k.stream, rows, width)?;
    let mut y = TensorMut(rank3(act, &k.stream, rows, width)?);
    k.common.gate.gelu_tanh_mul(&k.stream, x, up, &mut y)
}

pub(super) fn swiglu(
    k: &Kern,
    meta: &CudaSlice<i32>,
    gate: &CudaSlice<bf16>,
    up: &CudaSlice<bf16>,
    act: &mut CudaSlice<bf16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    let rows_domain = domain(meta, &k.stream, rows)?;
    let x = rank3(gate, &k.stream, rows, width)?;
    let up = rank3(up, &k.stream, rows, width)?;
    let mut y = TensorMut(rank3(act, &k.stream, rows, width)?);
    k.common.gate.swiglu(&k.stream, rows_domain, x, up, &mut y)
}

pub(super) fn residual(
    k: &Kern,
    a: &mut CudaSlice<bf16>,
    b: &CudaSlice<bf16>,
    n: usize,
) -> Result<()> {
    let count = i64::try_from(n)?;
    let (ap, _ag) = a.device_ptr_mut(&k.stream);
    let (bp, _bg) = b.device_ptr(&k.stream);
    unsafe {
        k.stream
            .launch_builder(&k.residual_scale)
            .arg(&ap)
            .arg(&bp)
            .arg(&1.0f32)
            .arg(&ap)
            .arg(&count)
            .launch(ops::flat(n))?;
    }
    Ok(())
}

struct RopeBind<'a> {
    qkv: &'a mut CudaSlice<bf16>,
    cache_k: &'a mut CudaSlice<bf16>,
    cache_v: &'a mut CudaSlice<bf16>,
    start: &'a CudaSlice<i32>,
    qn: &'a CudaSlice<bf16>,
    kn: &'a CudaSlice<bf16>,
    table: &'a CudaSlice<bf16>,
}

pub(super) fn rope(
    k: &Kern,
    buf: &mut Buf,
    qn: &CudaSlice<bf16>,
    kn: &CudaSlice<bf16>,
    table: &CudaSlice<bf16>,
    g: RopeGeom,
) -> Result<()> {
    match g.slot {
        KvSlot::Shared => rope_launch(
            k,
            RopeBind {
                qkv: &mut buf.qkv,
                cache_k: &mut buf.k,
                cache_v: &mut buf.v,
                start: &buf.start,
                qn,
                kn,
                table,
            },
            g,
        ),
        KvSlot::Depth => rope_launch(
            k,
            RopeBind {
                qkv: &mut buf.qkv,
                cache_k: &mut buf.dk,
                cache_v: &mut buf.dv,
                start: &buf.start,
                qn,
                kn,
                table,
            },
            g,
        ),
        KvSlot::DepthLayer(index) => {
            let Buf {
                qkv,
                ldk,
                ldv,
                start,
                ..
            } = buf;
            ensure!(index < ldk.len() && index < ldv.len(), "depth layer cache");
            rope_launch(
                k,
                RopeBind {
                    qkv,
                    cache_k: &mut ldk[index],
                    cache_v: &mut ldv[index],
                    start,
                    qn,
                    kn,
                    table,
                },
                g,
            )
        }
        KvSlot::Layer(index) => {
            let Buf {
                qkv, lk, lv, start, ..
            } = buf;
            ensure!(index < lk.len() && index < lv.len(), "layer cache");
            rope_launch(
                k,
                RopeBind {
                    qkv,
                    cache_k: &mut lk[index],
                    cache_v: &mut lv[index],
                    start,
                    qn,
                    kn,
                    table,
                },
                g,
            )
        }
    }
}

fn rope_launch(k: &Kern, bind: RopeBind<'_>, g: RopeGeom) -> Result<()> {
    let function = match g.kind {
        RopeKind::OnePlus => &k.rope_one_plus,
        RopeKind::Cast => &k.rope_cast,
        RopeKind::Skip => &k.rope_skip,
    };
    let rows = i32::try_from(g.rows)?;
    let q_heads = i32::try_from(g.q_heads)?;
    let kv_heads = i32::try_from(g.kv_heads)?;
    let dim = i32::try_from(g.dim)?;
    let capacity = i32::try_from(g.capacity)?;
    let q_stride = u64::try_from(g.q_row_stride)?;
    let k_offset = u64::try_from(g.k_offset)?;
    let k_stride = u64::try_from(g.k_row_stride)?;
    let v_offset = u64::try_from(g.v_offset)?;
    let v_stride = u64::try_from(g.v_row_stride)?;
    let ring = 0i32;
    let cache_start = -1i32; // cache_start < 0 writes KV at *start + row.
    let grid = g.rows * (g.q_heads + 2 * g.kv_heads);
    unsafe {
        k.stream
            .launch_builder(function)
            .arg(bind.qkv)
            .arg(bind.cache_k)
            .arg(bind.cache_v)
            .arg(bind.qn)
            .arg(bind.kn)
            .arg(bind.table)
            .arg(bind.start)
            .arg(&cache_start)
            .arg(&rows)
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&dim)
            .arg(&capacity)
            .arg(&ring)
            .arg(&g.eps)
            .arg(&q_stride)
            .arg(&k_offset)
            .arg(&k_stride)
            .arg(&v_offset)
            .arg(&v_stride)
            .launch(ops::grid(grid, 128))?;
    }
    Ok(())
}

pub(super) struct Embed<'a> {
    pub(super) weight: &'a CudaSlice<bf16>,
    pub(super) ids: &'a CudaSlice<u32>,
    pub(super) y: &'a mut CudaSlice<bf16>,
    pub(super) id_off: usize,
    pub(super) y_off: usize,
    pub(super) rows: usize,
    pub(super) dim: usize,
}

pub(super) fn embed_tokens(k: &Kern, call: Embed<'_>) -> Result<()> {
    let Embed {
        weight,
        ids,
        y,
        id_off,
        y_off,
        rows,
        dim,
    } = call;
    let id_end = id_off.checked_add(rows).context("embed ids")?;
    let y_elems = rows.checked_mul(dim).context("embed")?;
    let y_end = y_off.checked_add(y_elems).context("embed")?;
    ensure!(id_end <= ids.len() && y_end <= y.len(), "embed");
    let rows_i = i32::try_from(rows)?;
    let dim_i = i32::try_from(dim)?;
    let ids = ids.slice(id_off..id_end);
    let mut y = y.slice_mut(y_off..y_end);
    unsafe {
        k.stream
            .launch_builder(&k.ops.embed)
            .arg(weight)
            .arg(&ids)
            .arg(&mut y)
            .arg(&rows_i)
            .arg(&dim_i)
            .launch(ops::flat(y_elems))?;
    }
    Ok(())
}
