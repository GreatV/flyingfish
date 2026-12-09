enum GeometryDecay {
    Bf16(
        crate::backend::gpu::CudaSlice<bf16>,
        crate::backend::gpu::CudaSlice<bf16>,
    ),
    F32(
        crate::backend::gpu::CudaSlice<f32>,
        crate::backend::gpu::CudaSlice<f32>,
    ),
}

struct GeometryBuffers {
    /// 16-bit activation storage is FP16 (CUDA below sm80); weights stay BF16 words.
    fp16: bool,
    qkv: crate::backend::gpu::CudaSlice<bf16>,
    a: crate::backend::gpu::CudaSlice<bf16>,
    b: crate::backend::gpu::CudaSlice<bf16>,
    conv: crate::backend::gpu::CudaSlice<bf16>,
    decay: GeometryDecay,
    out: crate::backend::gpu::CudaSlice<bf16>,
    state: crate::backend::gpu::CudaSlice<f32>,
    history: crate::backend::gpu::CudaSlice<f32>,
    snapshots: Option<(
        crate::backend::gpu::CudaSlice<f32>,
        crate::backend::gpu::CudaSlice<f32>,
    )>,
}

/// The 16-bit storage word of `v`: FP16 bits when `fp16`, else BF16.
fn storage_word(fp16: bool, v: f32) -> bf16 {
    if fp16 {
        bf16::from_bits(half::f16::from_f32(v).to_bits())
    } else {
        bf16::from_f32(v)
    }
}

/// The value of a 16-bit storage word.
fn storage_value(fp16: bool, w: bf16) -> f32 {
    if fp16 {
        half::f16::from_bits(w.to_bits()).to_f32()
    } else {
        w.to_f32()
    }
}

fn geometry_state(heads: usize) -> Vec<f32> {
    (0..heads * 128 * 128)
        .map(|i| ((i * 19 % 251) as f32 - 125.0) / 1024.0)
        .collect()
}

fn geometry_view<T: crate::backend::gpu::DeviceRepr + Copy, const R: usize>(
    buffer: &crate::backend::gpu::CudaSlice<T>,
    stream: &Arc<CudaStream>,
    shape: [u32; R],
    stride: [u64; R],
    offset: usize,
) -> Result<Tensor<T, R>> {
    use crate::backend::gpu::DevicePtr;
    let bytes = size_of::<T>();
    let remaining = buffer
        .len()
        .checked_sub(offset)
        .context("fixture offset past buffer")?;
    let (ptr, _hold) = buffer.device_ptr(stream);
    unsafe {
        Tensor::new(
            ptr + (offset * bytes) as u64,
            shape,
            stride,
            (remaining * bytes) as u64,
        )
    }
}

impl GeometryBuffers {
    fn new(stream: &Arc<CudaStream>, spec: GdnSpec, rows: u32, valid: u32) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let fp16 = cubin::capability(stream.context())? < 80;
        #[cfg(not(feature = "cuda"))]
        let fp16 = false;
        // The pattern words are multiples of 1/512 within 0.25 (or NaN): exact in both formats.
        let store = |w: bf16| storage_word(fp16, w.to_f32());
        let hv = spec.hv as usize;
        let cd = spec.conv_dim()? as usize;
        let pattern = |i: usize, period: usize| {
            bf16::from_f32(((i % period) as f32 - (period / 2) as f32) / 512.0)
        };
        let key_width = spec.hk as usize * spec.dk as usize;
        let period = |c: usize| if c < key_width { 251 } else { 257 };
        let zero_head = |c: usize| c < 2 * key_width && c % key_width < 128;
        let qkv: Vec<_> = (0..rows as usize * cd)
            .map(|i| {
                if i / cd < valid as usize {
                    let c = i % cd;
                    if zero_head(c) {
                        bf16::ZERO
                    } else {
                        pattern((i / cd) * 17 + c * 11, period(c))
                    }
                } else {
                    bf16::NAN
                }
            })
            .collect();
        let per_channel = matches!(
            spec.gate_mode,
            crate::op_contract::GdnGateMode::PerChannel { .. }
        );
        let a_width = if per_channel { hv * 128 } else { hv };
        let a: Vec<_> = (0..rows as usize * a_width)
            .map(|i| {
                if i / a_width < valid as usize {
                    let c = i % a_width;
                    pattern(
                        (i / a_width) * 17 + c * 13,
                        if c % 2 == 0 { 251 } else { 257 },
                    )
                } else {
                    bf16::NAN
                }
            })
            .collect();
        let gates = |shift, prime| {
            (0..rows as usize * hv)
                .map(|i| {
                    if i / hv < valid as usize {
                        pattern((i / hv) * 7 + (i % hv) * 13 + shift, prime)
                    } else {
                        bf16::NAN
                    }
                })
                .collect::<Vec<_>>()
        };
        let conv: Vec<_> = (0..cd * 4)
            .map(|i| pattern((i / 4) * 5 + i % 4, period(i / 4)))
            .collect();
        let a_log: Vec<_> = (0..hv)
            .map(|h| bf16::from_f32(-3.0 + h as f32 / 128.0))
            .collect();
        let dt: Vec<_> = (0..a_width)
            .map(|c| pattern(c * 3, if c % 2 == 0 { 251 } else { 257 }))
            .collect();
        let history: Vec<_> = (0..cd * 3)
            .map(|i| {
                if zero_head(i / 3) {
                    0.0
                } else {
                    pattern((i / 3) * 23 + i % 3, period(i / 3)).to_f32()
                }
            })
            .collect();
        Ok(Self {
            fp16,
            qkv: stream.clone_htod(&qkv.iter().map(|&w| store(w)).collect::<Vec<_>>())?,
            a: stream.clone_htod(&a.iter().map(|&w| store(w)).collect::<Vec<_>>())?,
            b: stream.clone_htod(&gates(19, 257).into_iter().map(store).collect::<Vec<_>>())?,
            conv: stream.clone_htod(&conv)?,
            decay: if per_channel {
                GeometryDecay::F32(
                    stream.clone_htod(
                        &(0..hv)
                            .map(|h| -3.0 + h as f32 / 128.0 + 0.00013 * (h % 7 + 1) as f32)
                            .collect::<Vec<_>>(),
                    )?,
                    stream.clone_htod(
                        &(0..a_width)
                            .map(|c| dt[c].to_f32() + 0.00017 * (c % 5 + 1) as f32)
                            .collect::<Vec<_>>(),
                    )?,
                )
            } else {
                GeometryDecay::Bf16(stream.clone_htod(&a_log)?, stream.clone_htod(&dt)?)
            },
            out: stream.clone_htod(&vec![bf16::from_bits(0x7fc5); rows as usize * hv * 128])?,
            state: stream.clone_htod(&geometry_state(hv))?,
            history: stream.clone_htod(&history)?,
            snapshots: None,
        })
    }

    fn bind_snapshots(
        &mut self,
        stream: &Arc<CudaStream>,
        spec: GdnSpec,
    ) -> Result<(Tensor<f32, 4>, Tensor<f32, 3>)> {
        ensure!(self.snapshots.is_none(), "geometry snapshots already bound");
        let cd = spec.conv_dim()?;
        let slots = spec.snapshot_limit()? - 1;
        let poison = f32::from_bits(0x7fc1_0001);
        self.snapshots = Some((
            stream.clone_htod(&vec![poison; slots as usize * spec.hv as usize * 128 * 128])?,
            stream.clone_htod(&vec![poison; slots as usize * cd as usize * 3])?,
        ));
        let (state, history) = self.snapshots.as_ref().context("snapshots not allocated")?;
        Ok((
            geometry_view(
                state,
                stream,
                [slots, spec.hv, 128, 128],
                [u64::from(spec.hv) * 128 * 128, 128 * 128, 128, 1],
                0,
            )?,
            geometry_view(
                history,
                stream,
                [slots, cd, 3],
                [u64::from(cd) * 3, 3, 1],
                0,
            )?,
        ))
    }

    fn bindings(
        &self,
        stream: &Arc<CudaStream>,
        spec: GdnSpec,
        rows: u32,
        offset: u32,
    ) -> Result<GdnBindings> {
        let hv = spec.hv;
        let cd = spec.conv_dim()?;
        let row = offset as usize;
        Ok(GdnBindings {
            qkv: geometry_view(
                &self.qkv,
                stream,
                [rows, cd],
                [u64::from(cd), 1],
                row * cd as usize,
            )?,
            a: match spec.gate_mode {
                crate::op_contract::GdnGateMode::PerHead => GdnGateInput::PerHead(geometry_view(
                    &self.a,
                    stream,
                    [rows, hv],
                    [u64::from(hv), 1],
                    row * hv as usize,
                )?),
                crate::op_contract::GdnGateMode::PerChannel { .. } => {
                    GdnGateInput::PerChannel(geometry_view(
                        &self.a,
                        stream,
                        [rows, hv, 128],
                        [u64::from(hv) * 128, 128, 1],
                        row * hv as usize * 128,
                    )?)
                }
            },
            b: geometry_view(
                &self.b,
                stream,
                [rows, hv],
                [u64::from(hv), 1],
                row * hv as usize,
            )?,
            conv_weight: if matches!(spec.gate_mode, GdnGateMode::PerHead) {
                GdnConvWeights::Fused(geometry_view(&self.conv, stream, [cd, 4], [4, 1], 0)?)
            } else {
                let width = spec.hk * DK;
                GdnConvWeights::Separate([
                    geometry_view(&self.conv, stream, [width, 4], [4, 1], 0)?,
                    geometry_view(&self.conv, stream, [width, 4], [4, 1], width as usize * 4)?,
                    geometry_view(
                        &self.conv,
                        stream,
                        [spec.hv * DV, 4],
                        [4, 1],
                        width as usize * 8,
                    )?,
                ])
            },
            decay: match &self.decay {
                GeometryDecay::Bf16(a, dt) => GdnDecayWeights::Bf16 {
                    a_log: geometry_view(a, stream, [hv], [1], 0)?,
                    dt_bias: geometry_view(dt, stream, [hv], [1], 0)?,
                },
                GeometryDecay::F32(a, dt) => GdnDecayWeights::F32 {
                    a_log: geometry_view(a, stream, [hv], [1], 0)?,
                    dt_bias: geometry_view(dt, stream, [hv * 128], [1], 0)?,
                },
            },
            core_out: TensorMut(geometry_view(
                &self.out,
                stream,
                [rows, hv, 128],
                [u64::from(hv) * 128, 128, 1],
                row * hv as usize * 128,
            )?),
            s: TensorMut(geometry_view(
                &self.state,
                stream,
                [hv, 128, 128],
                [128 * 128, 128, 1],
                0,
            )?),
            history: TensorMut(geometry_view(&self.history, stream, [cd, 3], [3, 1], 0)?),
        })
    }
}

const PER_CHANNEL_ORACLE_LIMIT: f64 = 0.05;

struct GeometryOutput {
    out: Vec<bf16>,
    state: Vec<f32>,
    history: Vec<f32>,
    prefix_states: Vec<f32>,
    prefix_histories: Vec<f32>,
    norm_ratio: f64,
    oracle_out: f64,
    oracle_state: f64,
    oracle_history: usize,
    snapshot_mismatches: usize,
    #[cfg(feature = "cuda")]
    p2_prepared: Vec<u8>,
    #[cfg(feature = "cuda")]
    p2_slots: Vec<u8>,
}

fn geometry_meta(
    stream: &Arc<CudaStream>,
    prefix: u32,
    valid: u32,
) -> Result<crate::backend::gpu::CudaSlice<i32>> {
    let metadata = stream.clone_htod(&[
        prefix as i32,
        valid as i32,
        (prefix + valid) as i32,
        8192,
        1,
        0,
        0,
        0,
    ])?;
    Ok(metadata)
}

fn per_channel_gate_run(
    device: &crate::backend::cuda::Device,
    spec: GdnSpec,
    rows: u32,
    valid: u32,
    buffers: &GeometryBuffers,
    lower_bound: Option<f32>,
) -> Result<(Vec<f32>, Vec<bf16>)> {
    let stream = &device.stream;
    let bindings = buffers.bindings(stream, spec, rows, 0)?;
    let GdnDecayWeights::F32 { a_log, dt_bias } = bindings.decay else {
        anyhow::bail!("per-channel fixture requires native F32 parameters");
    };
    let beta = stream.alloc_zeros::<bf16>(rows as usize * spec.hv as usize)?;
    let g = stream.alloc_zeros::<f32>(rows as usize * spec.hv as usize * 128)?;
    let mut beta_view = TensorMut(geometry_view(
        &beta,
        stream,
        [rows, spec.hv],
        [u64::from(spec.hv), 1],
        0,
    )?);
    let mut g_view = TensorMut(geometry_view(
        &g,
        stream,
        [rows, spec.hv, 128],
        [u64::from(spec.hv) * 128, 128, 1],
        0,
    )?);
    let meta = geometry_meta(stream, 23, valid)?;
    let function =
        cubin::module(&device.ctx, "q38_common")?.load_function("gdn_gates_per_channel")?;
    crate::backend::cuda::ops::GateOps::gdn_channel_gates_with(
        &function,
        stream,
        RowDomain {
            meta: SeqRef {
                ptr: meta.device_ptr(stream).0,
            },
            row_base: 0,
            row_capacity: rows,
        },
        crate::backend::cuda::ops::GdnChannelGateBindings {
            a: match bindings.a {
                GdnGateInput::PerChannel(a) => a,
                GdnGateInput::PerHead(_) => {
                    anyhow::bail!("per-channel gate fixture is per-head")
                }
            },
            b: bindings.b,
            a_log,
            dt_bias,
            beta: &mut beta_view,
            g: &mut g_view,
            lower_bound,
        },
    )?;
    stream.synchronize()?;
    Ok((stream.clone_dtoh(&g)?, stream.clone_dtoh(&beta)?))
}

struct PerChannelGateFixture<'a> {
    a: &'a [bf16],
    b: &'a [bf16],
    a_log: &'a [f32],
    dt: &'a [f32],
    fp16: bool,
}

fn per_channel_gate_reference(
    fixture: PerChannelGateFixture<'_>,
    hv: usize,
    rows: usize,
    valid: usize,
    lower_bound: Option<f32>,
) -> (Vec<f32>, Vec<bf16>) {
    let PerChannelGateFixture {
        a,
        b,
        a_log,
        dt,
        fp16,
    } = fixture;
    let sigmoid = |x: f32| {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    };
    let mut g = vec![0.0f32; rows * hv * 128];
    let mut beta = vec![bf16::ZERO; rows * hv];
    for first in (0..rows).step_by(64) {
        let mut decay = vec![0.0f32; hv * 128];
        for row in first..(first + 64).min(rows) {
            for head in 0..hv {
                let rate = a_log[head].exp();
                beta[row * hv + head] = if row < valid {
                    storage_word(fp16, sigmoid(storage_value(fp16, b[row * hv + head])))
                } else {
                    bf16::ZERO
                };
                for channel in 0..128 {
                    let index = (row * hv + head) * 128 + channel;
                    let local = head * 128 + channel;
                    let value = if row < valid {
                        let t = storage_value(fp16, a[index]) + dt[local];
                        if let Some(bound) = lower_bound {
                            bound * sigmoid(rate * t)
                        } else {
                            -rate * if t > 20.0 { t } else { t.exp().ln_1p() }
                        }
                    } else {
                        0.0
                    };
                    decay[local] = if row < valid {
                        decay[local] + value
                    } else {
                        0.0
                    };
                    g[index] = decay[local];
                }
            }
        }
    }
    (g, beta)
}

#[derive(Clone, Copy, Debug)]
enum GeometryCore {
    Recurrent,
    Selected,
    Verify,
    Replay,
    ChunkedSnapshot,
    RstepSnapshot,
    Chunked,
    #[cfg(feature = "cuda")]
    P1(u32),
    P2,
    #[cfg(feature = "cuda")]
    P2Whole,
    #[cfg(feature = "cuda")]
    P2Expanded,
    #[cfg(feature = "cuda")]
    WrongHeadStride,
}

impl GeometryCore {
    fn covered(self, device: &crate::backend::cuda::Device) -> bool {
        let needs_p2 = matches!(self, Self::P2);
        #[cfg(feature = "cuda")]
        let needs_p2 = needs_p2 || matches!(self, Self::P2Whole | Self::P2Expanded);
        let covered = !needs_p2 || GdnPolicy::for_device(&device.info).cw_p2_for_step(5);
        if !covered {
            println!("GDN NOT_COVERED core={self:?} arch={}", device.info.arch);
        }
        covered
    }
}

#[derive(Clone, Copy)]
enum GeometryControl {
    None,
    ValueInput,
    KeyDecay,
    StrongDecay,
}

fn geometry_plan(
    device: &crate::backend::cuda::Device,
    spec: GdnSpec,
    rows: u32,
    offset: u32,
    buffers: &mut GeometryBuffers,
    core: GeometryCore,
) -> Result<GdnPlan> {
    let stream = &device.stream;
    let compact = matches!(core, GeometryCore::P2)
        || matches!(core, GeometryCore::Selected)
            && GdnPolicy::for_device(&device.info).cw_p2_for_step(rows);
    #[cfg(feature = "cuda")]
    let compact = compact || matches!(core, GeometryCore::P2Whole);
    let mut plan = GdnOps::prepare(
        &device.ctx,
        &spec,
        rows,
        buffers.bindings(stream, spec, rows, offset)?,
        compact,
    )?;
    #[cfg(feature = "cuda")]
    if matches!(core, GeometryCore::P2Expanded) {
        let module = cubin::module(
            &device.ctx,
            &format!("gdn/gdn_cw_p2{}", spec.kernel_suffix()?),
        )?;
        let per_channel = matches!(
            spec.gate_mode,
            crate::op_contract::GdnGateMode::PerChannel { .. }
        );
        Arc::get_mut(&mut plan.kernels)
            .context("expanded P2 kernels are shared")?
            .p2 = Some(ChunkwiseP2 {
            a: module.load_function(if per_channel {
                "gdn_cw_p2_stage_a_per_channel"
            } else {
                "gdn_cw_p2_stage_a"
            })?,
            h: module.load_function(if per_channel {
                "gdn_cw_p2_stage_h_per_channel"
            } else {
                "gdn_cw_p2_stage_h"
            })?,
        });
        plan.cw_p2 = true;
        let bounded = GdnWorkspace::new(&spec, rows, true)?;
        plan.ws.p2 = Region {
            offset: if bounded.p2.offset == bounded.v_fp32.offset {
                plan.ws.v_fp32.offset
            } else {
                plan.ws.bytes
            },
            bytes: bounded.p2.bytes,
        };
        plan.ws.p2_group_rows = bounded.p2_group_rows;
        plan.ws.bytes = plan.ws.bytes.max(add(plan.ws.p2.offset, plan.ws.p2.bytes)?);
        plan.p2_groups = cw_p2_groups(&plan.ws, rows, spec.hv)?;
    }
    #[cfg(feature = "cuda")]
    if matches!(core, GeometryCore::P2Whole) {
        let base = add(plan.ws.k_bf16.offset, plan.ws.k_bf16.bytes)?;
        plan.ws.p2 = Region {
            offset: base,
            bytes: cw_p2_bytes(&spec, rows),
        };
        plan.ws.p2_group_rows = rows.div_ceil(CW_P2_CHUNK) * CW_P2_CHUNK;
        plan.ws.bytes = add(base, plan.ws.p2.bytes)?;
        plan.p2_groups = cw_p2_groups(&plan.ws, rows, spec.hv)?;
    }
    if matches!(
        core,
        GeometryCore::ChunkedSnapshot | GeometryCore::RstepSnapshot
    ) {
        let suffix = spec.kernel_suffix()?;
        let kernels = Arc::get_mut(&mut plan.kernels).context("snapshot kernels are shared")?;
        let per_channel = matches!(
            spec.gate_mode,
            crate::op_contract::GdnGateMode::PerChannel { .. }
        );
        if matches!(core, GeometryCore::RstepSnapshot) {
            let module = cubin::module(&device.ctx, &format!("gdn/gdn_rstep{suffix}"))?;
            kernels.rstep = Some(module.load_function(if per_channel {
                "gdn_rstep_core_per_channel_v1"
            } else {
                "gdn_rstep_core_v1"
            })?);
            kernels.core_snapshot = module.load_function(if per_channel {
                "gdn_rstep_core_per_channel_snapshot"
            } else {
                "gdn_rstep_core_snapshot"
            })?;
        } else {
            ensure!(
                rows <= 5,
                "chunked snapshot kernel supports at most five rows"
            );
            kernels.rstep = None;
            kernels.core_snapshot =
                cubin::module(&device.ctx, &format!("gdn/gdn_chunked{suffix}"))?.load_function(
                    if per_channel {
                        "gdn_chunked_core_per_channel_snapshot"
                    } else {
                        "gdn_chunked_core_snapshot"
                    },
                )?;
            #[cfg(feature = "cuda")]
            super::super::set_max_dynamic_shared_bytes(&kernels.core_snapshot, CHUNKED_SMEM)?;
        }
    }
    if matches!(
        core,
        GeometryCore::Verify | GeometryCore::ChunkedSnapshot | GeometryCore::RstepSnapshot
    ) {
        plan = plan.for_rows(rows, Some(buffers.bind_snapshots(stream, spec)?))?;
    }
    #[cfg(feature = "cuda")]
    if matches!(core, GeometryCore::WrongHeadStride) {
        let directory = std::path::PathBuf::from(
            std::env::var_os("FF_Q38_PROBE_DIR").context("GDN control directory missing")?,
        );
        let module = device
            .ctx
            .load_module(cudarc::nvrtc::Ptx::from_file(directory.join(format!(
                "gdn_prep_h32_wrong_stride_sm{}.cubin",
                device.info.arch
            ))))?;
        Arc::get_mut(&mut plan.kernels)
            .context("GDN control kernels are shared")?
            .prep = module.load_function("gdn_prep_l2_fp32")?;
    }
    Ok(plan)
}

fn geometry_run(
    device: &crate::backend::cuda::Device,
    spec: GdnSpec,
    rows: u32,
    valid: u32,
    core: GeometryCore,
    graph: bool,
) -> Result<GeometryOutput> {
    geometry_run_control(
        device,
        spec,
        rows,
        valid,
        core,
        graph,
        GeometryControl::None,
    )
}

fn geometry_run_control(
    device: &crate::backend::cuda::Device,
    spec: GdnSpec,
    rows: u32,
    valid: u32,
    core: GeometryCore,
    graph: bool,
    control: GeometryControl,
) -> Result<GeometryOutput> {
    use crate::backend::gpu::DevicePtr;
    let label = std::ffi::CString::new(format!(
        "gdn hv={} rows={rows} valid={valid} core={core:?} graph={graph}",
        spec.hv
    ))?;
    let _range = super::super::profile::Range::new(cfg!(feature = "cuda"), &label);
    let stream = &device.stream;
    let mut buffers = GeometryBuffers::new(stream, spec, rows, valid)?;
    let per_channel = matches!(
        spec.gate_mode,
        crate::op_contract::GdnGateMode::PerChannel { .. }
    );
    if matches!(control, GeometryControl::ValueInput) {
        ensure!(per_channel, "channel control requires per-channel gates");
        let mut qkv = stream.clone_dtoh(&buffers.qkv)?;
        let conv_dim = spec.conv_dim()? as usize;
        let index = 59 * conv_dim + 2 * spec.hk as usize * 128 + 4 * 128 + 91;
        qkv[index] = storage_word(buffers.fp16, storage_value(buffers.fp16, qkv[index]) + 8.0);
        buffers.qkv = stream.clone_htod(&qkv)?;
    }
    if matches!(control, GeometryControl::KeyDecay) {
        ensure!(
            per_channel && valid == 1,
            "key-axis control requires one native per-channel row"
        );
        let cd = spec.conv_dim()? as usize;
        let mut qkv = vec![bf16::ZERO; rows as usize * cd];
        qkv[3 * 128 + 17] = bf16::ONE;
        buffers.qkv = stream.clone_htod(&qkv)?;
        let mut conv = vec![bf16::ZERO; cd * 4];
        for channel in 0..cd {
            conv[channel * 4 + 3] = bf16::ONE;
        }
        buffers.conv = stream.clone_htod(&conv)?;
        buffers.history = stream.alloc_zeros(cd * 3)?;
        let mut state = vec![0.0f32; 64 * 128 * 128];
        state[(3 * 128 + 17) * 128 + 91] = 1.0;
        buffers.state = stream.clone_htod(&state)?;
        let mut a = vec![bf16::ZERO; rows as usize * 64 * 128];
        a[3 * 128 + 17] = storage_word(buffers.fp16, -1.828125);
        a[3 * 128 + 91] = storage_word(buffers.fp16, -0.95703125);
        buffers.a = stream.clone_htod(&a)?;
        buffers.b = stream.clone_htod(&vec![
            storage_word(buffers.fp16, -100.0);
            rows as usize * 64
        ])?;
        buffers.decay = GeometryDecay::F32(stream.alloc_zeros(64)?, stream.alloc_zeros(8192)?);
    }
    if matches!(control, GeometryControl::StrongDecay) {
        ensure!(per_channel, "strong decay requires per-channel gates");
        let a: Vec<_> = (0..rows as usize * 8192)
            .map(|index| storage_word(buffers.fp16, if index % 7 < 4 { 128.0 } else { -128.0 }))
            .collect();
        buffers.a = stream.clone_htod(&a)?;
        buffers.decay = GeometryDecay::F32(stream.alloc_zeros(64)?, stream.alloc_zeros(8192)?);
    }
    let initial_state = if per_channel {
        stream.clone_dtoh(&buffers.state)?
    } else {
        Vec::new()
    };
    let raw_history = if per_channel {
        Some((
            stream.clone_dtoh(&buffers.qkv)?,
            stream.clone_dtoh(&buffers.history)?,
        ))
    } else {
        None
    };
    let sequential = matches!(core, GeometryCore::Recurrent);
    let mut plans = Vec::new();
    for row in 0..if sequential { valid } else { 1 } {
        let bound = if sequential { 1 } else { rows };
        let meta = geometry_meta(stream, 23 + row, if sequential { 1 } else { valid })?;
        let plan = geometry_plan(device, spec, bound, row, &mut buffers, core)?;
        plans.push((plan, meta));
    }
    let layout = plans.first().context("empty geometry plans")?.0.ws;
    let bytes = layout.bytes;
    let mut workspace = stream.alloc_zeros::<u8>(bytes as usize)?;
    let ptr = workspace.device_ptr(stream).0;
    if !sequential && valid < rows {
        for (region, element_bytes) in [
            (layout.q_fp32, 4),
            (layout.k_fp32, 4),
            (layout.q_bf16, 2),
            (layout.k_bf16, 2),
        ] {
            if region.bytes == 0 {
                continue;
            }
            let live = valid as usize * layout.qk_heads as usize * 128 * element_bytes;
            let start = region.offset as usize + live;
            let end = (region.offset + region.bytes) as usize;
            stream.memcpy_htod(
                &vec![0xa5u8; end - start],
                &mut workspace.slice_mut(start..end),
            )?;
        }
    }
    #[cfg(feature = "cuda")]
    let p1 = if let GeometryCore::P1(split) = core {
        ensure!(
            cubin::capability(&device.ctx)? >= 80,
            "GDN chunkwise P1 requires an sm80 or later CUDA device"
        );
        let (plan, metadata) = &plans[0];
        let meta = SeqRef {
            ptr: metadata.device_ptr(stream).0,
        };
        GdnOps::run(
            plan,
            stream,
            meta,
            ExecutionPhase::Prefill,
            Scratch { ptr, bytes },
        )?;
        stream.memcpy_htod(&geometry_state(spec.hv as usize), &mut buffers.state)?;
        let module = cubin::module(
            &device.ctx,
            &format!("gdn/gdn_chunkwise_p1{}", spec.kernel_suffix()?),
        )?;
        let function = module.load_function(&format!("gdn_chunkwise_p1_core_s{split}"))?;
        let shared_mem_bytes = match split {
            4 => crate::gdn_plan::cw_p1::S4_BYTES,
            8 => crate::gdn_plan::cw_p1::S8_BYTES,
            16 => crate::gdn_plan::cw_p1::S16_BYTES,
            _ => anyhow::bail!("invalid fixture P1 split"),
        };
        Some((
            function,
            LaunchConfig {
                grid_dim: (split, spec.hv, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes,
            },
        ))
    } else {
        None
    };
    device.finish_upload()?;
    let execute = || -> Result<()> {
        for (plan, metadata) in &plans {
            let meta = SeqRef {
                ptr: metadata.device_ptr(stream).0,
            };
            #[cfg(feature = "cuda")]
            if let Some((function, config)) = &p1 {
                unsafe {
                    stream
                        .launch_builder(function)
                        .arg(&(ptr + plan.ws.q_fp32.offset))
                        .arg(&(ptr + plan.ws.k_fp32.offset))
                        .arg(&(ptr + plan.ws.v_fp32.offset))
                        .arg(&(ptr + plan.ws.beta_fp32.offset))
                        .arg(&(ptr + plan.ws.g.offset))
                        .arg(&plan.bindings.s.0.ptr)
                        .arg(&plan.bindings.core_out.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&0i32)
                        .launch(*config)?;
                }
                continue;
            }
            if matches!(core, GeometryCore::ChunkedSnapshot) {
                GdnOps::run_core(
                    plan,
                    stream,
                    meta,
                    ExecutionPhase::Prefill,
                    Scratch { ptr, bytes },
                    true,
                )?;
            } else if matches!(
                core,
                GeometryCore::Verify | GeometryCore::Replay | GeometryCore::RstepSnapshot
            ) {
                GdnOps::run_verify(plan, stream, meta, Scratch { ptr, bytes })?;
            } else {
                GdnOps::run(
                    plan,
                    stream,
                    meta,
                    if sequential {
                        ExecutionPhase::Decode
                    } else {
                        ExecutionPhase::Prefill
                    },
                    Scratch { ptr, bytes },
                )?;
            }
        }
        Ok(())
    };
    if graph {
        super::super::moe::testing::capture(stream, execute)?.launch()?;
    } else {
        execute()?;
    }
    stream.synchronize()?;
    let plan = &plans.last().context("empty geometry plans")?.0;
    let data_bytes = if per_channel {
        (plan.ws.k_fp32.offset + plan.ws.k_fp32.bytes) as usize
    } else {
        plan.ws.bytes as usize
    };
    let data = stream.clone_dtoh(&workspace.slice(..data_bytes))?;
    let checked_rows = if sequential { 1 } else { valid };
    let norm_ratio = geometry_qk_norm(&data, plan, checked_rows, buffers.fp16)?;
    if !sequential && valid < rows {
        for (region, element_bytes) in [
            (plan.ws.q_fp32, 4),
            (plan.ws.k_fp32, 4),
            (plan.ws.q_bf16, 2),
            (plan.ws.k_bf16, 2),
        ] {
            if region.bytes == 0 {
                continue;
            }
            let live = valid as usize * plan.ws.qk_heads as usize * 128 * element_bytes;
            let start = region.offset as usize + live;
            let end = (region.offset + region.bytes) as usize;
            ensure!(
                data[start..end].iter().all(|byte| *byte == 0xa5),
                "GDN Q/K prep wrote inactive rows"
            );
        }
    }
    let out = stream.clone_dtoh(&buffers.out)?;
    let state = stream.clone_dtoh(&buffers.state)?;
    let history = stream.clone_dtoh(&buffers.history)?;
    let (prefix_states, prefix_histories) = if let Some((states, histories)) = &buffers.snapshots {
        (stream.clone_dtoh(states)?, stream.clone_dtoh(histories)?)
    } else {
        (Vec::new(), Vec::new())
    };
    if matches!(control, GeometryControl::ValueInput) {
        let conv_dim = spec.conv_dim()? as usize;
        let channel = 2 * spec.hk as usize * 128 + 4 * 128 + 91;
        let prepared_offset = plan.ws.conv_out.offset as usize + (59 * conv_dim + channel) * 2;
        let prepared = bf16::from_bits(u16::from_ne_bytes([
            data[prepared_offset],
            data[prepared_offset + 1],
        ]));
        let raw = raw_history
            .as_ref()
            .map(|(qkv, _)| qkv[59 * conv_dim + channel]);
        println!(
            "GDN_PER_CHANNEL_CONTROL_PROBE raw={raw:?} prepared={} out={}",
            storage_value(buffers.fp16, prepared),
            storage_value(buffers.fp16, out[(59 * 64 + 4) * 128 + 91])
        );
    }
    if let Some((index, value)) = out[..valid as usize * spec.hv as usize * 128]
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        eprintln!("Runner FAIL nonfinite output index={index} value={value:?}");
    }
    if let Some((index, value)) = state
        .iter()
        .chain(&history)
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        eprintln!("Runner FAIL nonfinite state/history index={index} value={value:?}");
    }
    ensure!(
        out[..valid as usize * spec.hv as usize * 128]
            .iter()
            .all(|v| v.is_finite())
            && state.iter().chain(&history).all(|v| v.is_finite()),
        "nonfinite geometry fixture output"
    );
    ensure!(
        out[valid as usize * spec.hv as usize * 128..]
            .iter()
            .all(|v| v.to_bits() == 0x7fc5),
        "geometry fixture wrote an inactive row"
    );
    let mut snapshot_mismatches = 0;
    #[cfg(feature = "cuda")]
    let (p2_prepared, p2_slots) = if matches!(core, GeometryCore::P2 | GeometryCore::P2Expanded) {
        let mut prepared = data[plan.ws.conv_out.offset as usize
            ..plan.ws.conv_out.offset as usize + valid as usize * plan.conv_dim as usize * 2]
            .to_vec();
        for row in 0..valid as usize {
            for head in 0..spec.hv as usize {
                let physical = if plan.ws.qk_heads == spec.hk {
                    head / (spec.hv / spec.hk) as usize
                } else {
                    head
                };
                for d in 0..DK as usize {
                    let index = (row * plan.ws.qk_heads as usize + physical) * DK as usize + d;
                    for (full, rounded) in [
                        (plan.ws.q_fp32, plan.ws.q_bf16),
                        (plan.ws.k_fp32, plan.ws.k_bf16),
                    ] {
                        let offset = full.offset as usize + index * 4;
                        let bits = &data[offset..offset + 4];
                        prepared.extend_from_slice(bits);
                        if rounded.bytes > 0 {
                            let offset = rounded.offset as usize + index * 2;
                            prepared.extend_from_slice(&data[offset..offset + 2]);
                        } else {
                            prepared.extend_from_slice(
                                &storage_word(buffers.fp16, f32::from_ne_bytes(bits.try_into()?))
                                    .to_bits()
                                    .to_ne_bytes(),
                            );
                        }
                    }
                }
            }
        }
        let slots = if per_channel {
            Vec::new()
        } else {
            stream.clone_dtoh(&workspace.slice(
                plan.ws.p2.offset as usize..(plan.ws.p2.offset + plan.ws.p2.bytes) as usize,
            ))?
        };
        (prepared, slots)
    } else {
        (Vec::new(), Vec::new())
    };
    if let Some((saved_state, saved_history)) = &buffers.snapshots {
        let states = stream.clone_dtoh(saved_state)?;
        let histories = stream.clone_dtoh(saved_history)?;
        let state_width = spec.hv as usize * 128 * 128;
        let history_width = spec.conv_dim()? as usize * 3;
        for prefix in 0..(spec.snapshot_limit()? - 1) as usize {
            let state = &states[prefix * state_width..(prefix + 1) * state_width];
            let history = &histories[prefix * history_width..(prefix + 1) * history_width];
            if prefix + 1 < valid as usize {
                let reference = geometry_run(
                    device,
                    spec,
                    rows,
                    prefix as u32 + 1,
                    if matches!(core, GeometryCore::ChunkedSnapshot) {
                        GeometryCore::Chunked
                    } else {
                        GeometryCore::Recurrent
                    },
                    false,
                )?;
                ensure!(
                    state.iter().chain(history).all(|value| value.is_finite()),
                    "nonfinite geometry snapshot"
                );
                if per_channel {
                    snapshot_mismatches += state
                        .iter()
                        .zip(&reference.state)
                        .filter(|(actual, reference)| {
                            (f64::from(**actual) - f64::from(**reference)).abs()
                                > PER_CHANNEL_ORACLE_LIMIT * (1e-4 + f64::from(**reference).abs())
                        })
                        .count();
                    snapshot_mismatches += history
                        .iter()
                        .zip(&reference.history)
                        .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
                        .count();
                } else {
                    snapshot_mismatches += state
                        .iter()
                        .zip(&reference.state)
                        .chain(history.iter().zip(&reference.history))
                        .filter(|(actual, reference)| actual.to_bits() != reference.to_bits())
                        .count();
                }
            } else {
                snapshot_mismatches += state
                    .iter()
                    .chain(history)
                    .filter(|value| value.to_bits() != 0x7fc1_0001)
                    .count();
            }
        }
    }
    let mut oracle_history = 0;
    if let Some((qkv, initial)) = &raw_history {
        let conv_dim = spec.conv_dim()? as usize;
        for channel in 0..conv_dim {
            for tap in 0..3 {
                let source = valid as usize + tap;
                let expected = if source < 3 {
                    initial[channel * 3 + source]
                } else {
                    storage_value(buffers.fp16, qkv[(source - 3) * conv_dim + channel])
                };
                oracle_history +=
                    usize::from(history[channel * 3 + tap].to_bits() != expected.to_bits());
            }
        }
    }
    let (oracle_out, oracle_state) = if per_channel && !sequential {
        per_channel_oracle(
            &data,
            plan,
            valid,
            &out,
            &state,
            &initial_state,
            buffers.fp16,
        )?
    } else {
        (0.0, 0.0)
    };
    Ok(GeometryOutput {
        out,
        state,
        history,
        prefix_states,
        prefix_histories,
        norm_ratio,
        oracle_out,
        oracle_state,
        oracle_history,
        snapshot_mismatches,
        #[cfg(feature = "cuda")]
        p2_prepared,
        #[cfg(feature = "cuda")]
        p2_slots,
    })
}

fn invariant_gdn(device: &crate::backend::cuda::Device, spec: GdnSpec) -> Result<usize> {
    let rows = spec.snapshot_limit()?;
    let reference = (1..=rows)
        .map(|valid| geometry_run(device, spec, rows, valid, GeometryCore::Recurrent, false))
        .collect::<Result<Vec<_>>>()?;
    let state_words = (spec.hv * DK * DV) as usize;
    let history_words = (spec.conv_dim()? * spec.history_width) as usize;
    let mut defects = 0;
    let mut controls = 0;
    let per_channel = matches!(
        spec.gate_mode,
        crate::op_contract::GdnGateMode::PerChannel { .. }
    );
    for valid in 1..=rows {
        for graph in [false, true] {
            take_phase_log();
            let candidate = geometry_run(device, spec, rows, valid, GeometryCore::Verify, graph)?;
            let phases = take_phase_log();
            let ordered = phases.first().copied() == Some("rstep");
            let expected = &reference[valid as usize - 1];
            let mismatches = geometry_mismatches(&candidate, expected);
            let history_mismatches = candidate
                .history
                .iter()
                .zip(&expected.history)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let passed = ordered
                && candidate.snapshot_mismatches == 0
                && if per_channel {
                    history_mismatches == 0
                        && candidate.oracle_history == 0
                        && candidate.oracle_out <= PER_CHANNEL_ORACLE_LIMIT
                        && candidate.oracle_state <= PER_CHANNEL_ORACLE_LIMIT
                } else {
                    mismatches == 0
                };
            defects += usize::from(!passed);
            println!(
                "{} INVARIANT_GDN hv={} bound={rows} valid={valid} graph={graph} output_state_history_bit_mismatches={mismatches} history_mismatches={history_mismatches} out_scaled={} state_scaled={} ordered_rstep={ordered}",
                if passed { "PASS" } else { "DEFECT" },
                spec.hv,
                candidate.oracle_out,
                candidate.oracle_state
            );
            for (stage, slots, width) in [
                ("state", &candidate.prefix_states, state_words),
                ("history", &candidate.prefix_histories, history_words),
            ] {
                let used = (valid as usize - 1) * width;
                ensure!(
                    slots[..used].iter().all(|v| v.is_finite()),
                    "nonfinite GDN {stage} prefix"
                );
                ensure!(
                    slots[used..].iter().all(|v| v.to_bits() == 0x7fc1_0001),
                    "GDN {stage} wrote a dead snapshot"
                );
                for prefix in 1..valid as usize {
                    let expected = if stage == "state" {
                        &reference[prefix - 1].state
                    } else {
                        &reference[prefix - 1].history
                    };
                    let got = &slots[(prefix - 1) * width..prefix * width];
                    let mismatches = got
                        .iter()
                        .zip(expected)
                        .filter(|(a, b)| {
                            if per_channel && stage == "state" {
                                (f64::from(**a) - f64::from(**b)).abs()
                                    > PER_CHANNEL_ORACLE_LIMIT * (1e-4 + f64::from(**b).abs())
                            } else {
                                a.to_bits() != b.to_bits()
                            }
                        })
                        .count();
                    defects += usize::from(mismatches != 0);
                    println!(
                        "{} INVARIANT_GDN_PREFIX hv={} valid={valid} prefix={prefix} stage={stage} graph={graph} bit_mismatches={mismatches}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" },
                        spec.hv
                    );
                }
            }
            if valid == rows && !graph {
                let wrong = &candidate.prefix_states[state_words..2 * state_words];
                let mismatches = wrong
                    .iter()
                    .zip(&reference[0].state)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(mismatches > 0, "wrong snapshot row control escaped");
                controls += 1;
                println!(
                    "PASS INVARIANT_GDN_CONTROL wrong_snapshot_row=true hv={} bit_mismatches={mismatches}",
                    spec.hv
                );
            }
        }
    }
    println!(
        "INVARIANT_GDN_SUMMARY hv={} rows=1..{rows} eager_graph=true prefix_control={controls} defects={defects}",
        spec.hv
    );
    ensure!(controls == 1, "invariant GDN control escaped");
    Ok(defects)
}

fn geometry_qk_norm(data: &[u8], plan: &GdnPlan, rows: u32, fp16: bool) -> Result<f64> {
    let spec = plan.spec;
    let read_bf16 = |offset: usize| {
        f64::from(storage_value(
            fp16,
            bf16::from_bits(u16::from_ne_bytes([data[offset], data[offset + 1]])),
        ))
    };
    let read_f32 = |offset: usize| {
        f64::from(f32::from_ne_bytes(
            data[offset..offset + 4].try_into().unwrap(),
        ))
    };
    // DK reduction roundings, rsqrt's 2-ulp error, query scaling and output multiplies.
    let relative_bound = super::super::gamma(spec.dk as usize + 8, 2f64.powi(-24));
    let mut worst_ratio = 0f64;
    for row in 0..rows as usize {
        for kh in 0..spec.hk as usize {
            for (side, region) in [plan.ws.q_fp32, plan.ws.k_fp32].into_iter().enumerate() {
                let offset = plan.ws.conv_out.offset as usize
                    + (row * plan.conv_dim as usize
                        + (side * spec.hk as usize + kh) * spec.dk as usize)
                        * 2;
                let sum: f64 = (0..spec.dk as usize)
                    .map(|d| read_bf16(offset + d * 2).powi(2))
                    .sum();
                ensure!(sum.is_finite(), "nonfinite GDN Q/K reference");
                let inv = (sum + f64::from(plan.l2_eps)).sqrt().recip();
                let scale = if side == 0 {
                    f64::from(spec.dk).sqrt().recip()
                } else {
                    1.0
                };
                for child in 0..spec.hv / spec.hk {
                    let head = if plan.ws.qk_heads == spec.hk {
                        kh
                    } else {
                        kh * (spec.hv / spec.hk) as usize + child as usize
                    };
                    for d in 0..spec.dk as usize {
                        let expected = read_bf16(offset + d * 2) * inv * scale;
                        let index = (row * plan.ws.qk_heads as usize + head) * spec.dk as usize + d;
                        let actual = read_f32(region.offset as usize + index * 4);
                        ensure!(actual.is_finite(), "nonfinite GDN Q/K preparation");
                        let error = (actual - expected).abs();
                        let bound = expected.abs() * relative_bound;
                        let ratio = if bound == 0.0 {
                            if error == 0.0 { 0.0 } else { f64::INFINITY }
                        } else {
                            error / bound
                        };
                        worst_ratio = worst_ratio.max(ratio);
                    }
                }
            }
        }
    }
    println!(
        "GDN_QK_FP32 rows={rows} hv={} relative_bound={relative_bound} worst_ratio={worst_ratio} {}",
        spec.hv,
        if worst_ratio <= 1.0 { "PASS" } else { "DEFECT" }
    );
    Ok(worst_ratio)
}

fn key_axis_column_step(
    state: &mut [f64; 128],
    q: &[f64; 128],
    k: &[f64; 128],
    gate: &[f64; 128],
    value: f64,
    beta: f64,
) -> f64 {
    for (entry, decay) in state.iter_mut().zip(gate) {
        *entry *= decay.exp();
    }
    let memory: f64 = state.iter().zip(k).map(|(s, k)| s * k).sum();
    let delta = beta * (value - memory);
    for (entry, key) in state.iter_mut().zip(k) {
        *entry += key * delta;
    }
    state.iter().zip(q).map(|(s, q)| s * q).sum()
}

#[test]
fn kda_decay_follows_key_axis_on_off_diagonal_state() {
    let mut state = [0.0; 128];
    state[17] = 1.0;
    let mut query = [0.0; 128];
    query[17] = 1.0 / 128.0f64.sqrt();
    let mut gate = [0.0; 128];
    gate[17] = 0.5f64.ln();
    gate[91] = 0.25f64.ln();
    let output = key_axis_column_step(&mut state, &query, &[0.0; 128], &gate, 0.0, 0.0);
    assert_eq!(state[17], 0.5);
    assert_eq!(output, 0.5 / 128.0f64.sqrt());
    let wrong_state = gate[91].exp();
    let wrong_output = wrong_state / 128.0f64.sqrt();
    assert!((state[17] - wrong_state).abs() > 0.05 * state[17]);
    assert!((output - wrong_output).abs() > 0.05 * output);
    println!("PASS kda_key_axis_control key=17 value=91 correct_state=0.5 value_axis_state=0.25");
}

fn per_channel_oracle(
    data: &[u8],
    plan: &GdnPlan,
    valid: u32,
    out: &[bf16],
    state: &[f32],
    initial_state: &[f32],
    fp16: bool,
) -> Result<(f64, f64)> {
    let spec = plan.spec;
    ensure!(
        matches!(
            spec.gate_mode,
            crate::op_contract::GdnGateMode::PerChannel { .. }
        ),
        "per-channel oracle bound to a per-head plan"
    );
    let hv = spec.hv as usize;
    let read_bf16 = |offset: usize| {
        f64::from(storage_value(
            fp16,
            bf16::from_bits(u16::from_ne_bytes([data[offset], data[offset + 1]])),
        ))
    };
    let read_f32 = |offset: usize| {
        f64::from(f32::from_ne_bytes(
            data[offset..offset + 4].try_into().unwrap(),
        ))
    };
    let qk = |region: Region, row: usize, head: usize, d: usize| {
        read_f32(region.offset as usize + ((row * hv + head) * 128 + d) * 4)
    };
    let v_offset = 2 * spec.hk as usize * 128;
    let conv_dim = plan.conv_dim as usize;
    let mut worst_out = 0f64;
    let mut worst_out_detail = (0usize, 0usize, 0usize, 0f64, 0f64);
    let mut worst_state = 0f64;
    for head in [0, 1, 3, 4, 17, hv - 1] {
        for channel in [0, 1, 31, 32, 91, 127] {
            let mut expected = [0f64; 128];
            for (d, value) in expected.iter_mut().enumerate() {
                let index = (head * 128 + d) * 128 + channel;
                *value = f64::from(initial_state[index]);
            }
            for row in 0..valid as usize {
                let gate = std::array::from_fn(|d| {
                    let index = (row * hv + head) * 128 + d;
                    let current = read_f32(plan.ws.g.offset as usize + index * 4);
                    let previous = if row % 64 == 0 {
                        0.0
                    } else {
                        read_f32(plan.ws.g.offset as usize + (index - hv * 128) * 4)
                    };
                    current - previous
                });
                let q = std::array::from_fn(|d| qk(plan.ws.q_fp32, row, head, d));
                let k = std::array::from_fn(|d| qk(plan.ws.k_fp32, row, head, d));
                let beta = read_f32(plan.ws.beta_fp32.offset as usize + (row * hv + head) * 4);
                let v = read_bf16(
                    plan.ws.conv_out.offset as usize
                        + (row * conv_dim + v_offset + head * 128 + channel) * 2,
                );
                let expected_out = key_axis_column_step(&mut expected, &q, &k, &gate, v, beta);
                let actual = f64::from(storage_value(fp16, out[(row * hv + head) * 128 + channel]));
                let ratio = (actual - expected_out).abs() / (1e-4 + expected_out.abs());
                if ratio > worst_out {
                    worst_out = ratio;
                    worst_out_detail = (row, head, channel, expected_out, actual);
                }
            }
            for (d, expected) in expected.iter().enumerate() {
                let actual = state[(head * 128 + d) * 128 + channel] as f64;
                worst_state = worst_state.max((actual - expected).abs() / (1e-4 + expected.abs()));
            }
        }
    }
    if worst_out > 1.0 {
        let (row, head, channel, expected, actual) = worst_out_detail;
        println!(
            "GDN_PER_CHANNEL_ORACLE_WORST row={row} head={head} channel={channel} expected={expected} actual={actual} scaled={worst_out}"
        );
    }
    Ok((worst_out, worst_state))
}

fn geometry_mismatches(a: &GeometryOutput, b: &GeometryOutput) -> usize {
    a.out
        .iter()
        .zip(&b.out)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
        + a.state
            .iter()
            .zip(&b.state)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
        + a.history
            .iter()
            .zip(&b.history)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
        + a.snapshot_mismatches
        + b.snapshot_mismatches
}

#[cfg(feature = "cuda")]
fn geometry_follow(
    device: &crate::backend::cuda::Device,
    spec: GdnSpec,
    prefix: u32,
    prior: &GeometryOutput,
) -> Result<Vec<u32>> {
    use crate::backend::gpu::DevicePtr;
    let stream = &device.stream;
    let mut buffers = GeometryBuffers::new(stream, spec, 1, 1)?;
    stream.memcpy_htod(&prior.state, &mut buffers.state)?;
    stream.memcpy_htod(&prior.history, &mut buffers.history)?;
    let plan = geometry_plan(device, spec, 1, 0, &mut buffers, GeometryCore::Recurrent)?;
    let workspace = stream.alloc_zeros::<u8>(plan.ws.bytes as usize)?;
    let meta = geometry_meta(stream, prefix, 1)?;
    GdnOps::run(
        &plan,
        stream,
        SeqRef {
            ptr: meta.device_ptr(stream).0,
        },
        ExecutionPhase::Decode,
        Scratch {
            ptr: workspace.device_ptr(stream).0,
            bytes: plan.ws.bytes,
        },
    )?;
    stream.synchronize()?;
    let out = stream.clone_dtoh(&buffers.out)?;
    ensure!(
        out[..spec.hv as usize * 128].iter().all(|v| v.is_finite()),
        "Runner FAIL nonfinite following decode output"
    );
    let mut words = out
        .into_iter()
        .map(|v| u32::from(v.to_bits()))
        .collect::<Vec<_>>();
    for buffer in [&buffers.state, &buffers.history] {
        let values = stream.clone_dtoh(buffer)?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Runner FAIL nonfinite following decode state"
        );
        words.extend(values.into_iter().map(f32::to_bits));
    }
    Ok(words)
}
