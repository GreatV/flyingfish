use super::*;
use crate::backend::gpu::ops::moe::combine;
use crate::backend::gpu::ops::moe::route;
pub(crate) struct NativeMoeGeometry {
    pub hidden: u32,
    pub intermediate: u32,
    pub experts: u32,
    pub top_k: u32,
    pub scaling: f32,
    pub limit: f32,
}

pub(crate) struct NativeMoeWeights {
    pub router: Tensor<bf16, 2>,
    pub bias: Tensor<f32, 2>,
    pub slots: Tensor<u64, 2>,
    pub valid: Tensor<u32, 1>,
    pub shared: [crate::backend::gpu::ops::linear::LinearWeightRef; 3],
}

pub(crate) struct NativeMoe {
    geometry: NativeMoeGeometry,
    weights: NativeMoeWeights,
    rows: u32,
    route: route::RouteOps,
    fp8: crate::backend::gpu::ops::linear::Fp8Ops,
    shared_gate_up: [crate::backend::gpu::ops::linear::Fp8BlockPlan; 2],
    shared_down: crate::backend::gpu::ops::linear::NativeProjection,
    common: crate::backend::gpu::ops::common::CommonOpsRef,
    combine: combine::CombineOps,
    dispatch: CudaFunction,
    dispatch_fault: Fp16Fault,
    quant: CudaFunction,
    _buffers: NativeMoeBuffers,
    views: NativeMoeViews,
}

struct RouteReadback {
    words: crate::backend::gpu::CudaSlice<u32>,
    shape: [u32; 2],
}

impl RouteReadback {
    fn new(stream: &Arc<CudaStream>, rows: u32, k: u32) -> Result<Self> {
        let assignments = rows as usize * k as usize;
        Ok(Self {
            words: stream.alloc_zeros(assignments.next_multiple_of(4) + assignments)?,
            shape: [rows, k],
        })
    }

    fn planes(&self, stream: &Arc<CudaStream>) -> Result<(Tensor<i32, 2>, Tensor<f32, 2>)> {
        use crate::backend::gpu::DevicePtr;
        let [rows, k] = self.shape;
        let n = u64::from(rows) * u64::from(k);
        let stride = [u64::from(k), 1];
        let (ptr, _guard) = self.words.device_ptr(stream);
        // Both dense 32-bit planes are 16-byte aligned and share the owned allocation lifetime.
        unsafe {
            Ok((
                Tensor::new(ptr, self.shape, stride, n * 4)?,
                Tensor::new(ptr + n.next_multiple_of(4) * 4, self.shape, stride, n * 4)?,
            ))
        }
    }

    fn read(&self, stream: &Arc<CudaStream>) -> Result<(Vec<i32>, Vec<f32>)> {
        let words = stream.clone_dtoh(&self.words)?;
        let n = self.shape[0] as usize * self.shape[1] as usize;
        Ok(Self::unpack(&words, n))
    }

    fn unpack(words: &[u32], n: usize) -> (Vec<i32>, Vec<f32>) {
        (
            words[..n].iter().map(|&w| w as i32).collect(),
            words[n.next_multiple_of(4)..]
                .iter()
                .map(|&w| f32::from_bits(w))
                .collect(),
        )
    }
}

/// Allocation keepalive for the setup-bound `NativeMoeViews`.
struct NativeMoeBuffers {
    _logits: crate::backend::gpu::CudaSlice<f32>,
    route_ids_and_weights: RouteReadback,
    _codes: crate::backend::gpu::CudaSlice<u8>,
    _scales: crate::backend::gpu::CudaSlice<f32>,
    _gate: crate::backend::gpu::CudaSlice<bf16>,
    _up: crate::backend::gpu::CudaSlice<bf16>,
    _activation: crate::backend::gpu::CudaSlice<bf16>,
    _down_codes: crate::backend::gpu::CudaSlice<u8>,
    _down_scales: crate::backend::gpu::CudaSlice<f32>,
    _contributions: crate::backend::gpu::CudaSlice<bf16>,
    _shared_gate: crate::backend::gpu::CudaSlice<bf16>,
    _shared_up: crate::backend::gpu::CudaSlice<bf16>,
    _shared_activation: crate::backend::gpu::CudaSlice<bf16>,
    _shared_out: crate::backend::gpu::CudaSlice<bf16>,
    _done: crate::backend::gpu::CudaSlice<u32>,
    _active: crate::backend::gpu::CudaSlice<u32>,
    _routed_meta: crate::backend::gpu::CudaSlice<i32>,
    _shared_meta: crate::backend::gpu::CudaSlice<i32>,
}

/// Setup-bound views of the internal buffers; the raw pointers of every
/// `alloc_zeros` slice carry a pending-write event, so per-call views would
/// make captured graphs wait on uncaptured work.
struct NativeMoeViews {
    ids_ptr: u64,
    codes_ptr: u64,
    scales_ptr: u64,
    gate_ptr: u64,
    up_ptr: u64,
    logits: Tensor<f32, 2>,
    ids: Tensor<i32, 2>,
    route_weights: Tensor<f32, 2>,
    gate: Tensor<bf16, 3>,
    up: Tensor<bf16, 3>,
    activation3: Tensor<bf16, 3>,
    activation2: Tensor<bf16, 2>,
    down_codes_ptr: u64,
    down_scales_ptr: u64,
    done: Tensor<u32, 2>,
    contributions: Tensor<bf16, 3>,
    active: Tensor<u32, 2>,
    routed_meta_ptr: u64,
    shared_gate: Tensor<bf16, 2>,
    shared_up: Tensor<bf16, 2>,
    shared_activation2: Tensor<bf16, 2>,
    shared_out: Tensor<bf16, 2>,
    shared_meta_ptr: u64,
}

#[cfg(test)]
mod tests;

impl NativeMoe {
    pub(crate) fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        geometry: NativeMoeGeometry,
        weights: NativeMoeWeights,
        rows: u32,
        route: &route::RouteHandles,
    ) -> Result<Self> {
        use crate::backend::gpu::ops::linear::Fp8Ops;
        use crate::backend::gpu::ops::linear::NativeProjection;
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        ensure!(
            super::native_moe_bf16_supported(&arch),
            "native block-scaled MoE requires BF16 tensor cores"
        );
        let g = &geometry;
        ensure!(
            rows > 0
                && rows <= 16
                && g.top_k > 0
                && g.top_k <= 32
                && g.experts >= g.top_k
                && g.experts <= 1024
                && g.hidden > 0
                && g.intermediate > 0
                && g.hidden.is_multiple_of(128)
                && g.intermediate.is_multiple_of(128),
            "native MoE geometry is outside admitted extents"
        );
        ensure!(
            g.scaling.is_finite() && g.scaling > 0.0 && g.limit.is_finite() && g.limit > 0.0,
            "native MoE scaling and clamp must be positive and finite"
        );
        for (shape, stride, expected) in [
            (
                weights.router.shape,
                weights.router.stride,
                [g.experts, g.hidden],
            ),
            (weights.bias.shape, weights.bias.stride, [rows, g.experts]),
            (weights.slots.shape, weights.slots.stride, [g.experts, 6]),
        ] {
            ensure!(
                shape == expected && stride == [u64::from(expected[1]), 1],
                "native MoE weight/table layout mismatch"
            );
        }
        weights.router.validate()?;
        weights.bias.validate()?;
        weights.slots.validate()?;
        weights.valid.validate()?;
        ensure!(
            weights.valid.shape == [g.experts] && weights.valid.stride == [1],
            "native MoE residency layout mismatch"
        );
        for (index, weight) in weights.shared.iter().enumerate() {
            let crate::backend::gpu::ops::linear::LinearWeightRef::Fp8 { codes, .. } = weight
            else {
                anyhow::bail!("native shared expert requires FP8 weights");
            };
            let expected = if index == 2 {
                [g.hidden, g.intermediate]
            } else {
                [g.intermediate, g.hidden]
            };
            ensure!(
                codes.shape == expected,
                "native shared projection extent mismatch"
            );
        }
        let fp8 = Fp8Ops::new(ctx)?;
        let shared_down = NativeProjection::new(&fp8, stream, weights.shared[2], rows)?;
        let m = rows as usize;
        let assignments = m * g.top_k as usize;
        let h = g.hidden as usize;
        let i = g.intermediate as usize;
        let module = cubin::module(ctx, "moe_ffn")
            .map_err(|e| e.context("NativeMoe::new: loading moe_ffn cubin"))?;
        let logits_buf = stream.alloc_zeros(m * g.experts as usize)?;
        let route_buffer = RouteReadback::new(stream, rows, g.top_k)?;
        let codes_buf = stream.alloc_zeros(m * h)?;
        let scales_buf = stream.alloc_zeros(m * h / 128)?;
        let gate_buf = stream.alloc_zeros(assignments * i)?;
        let up_buf = stream.alloc_zeros(assignments * i)?;
        let activation_buf = stream.alloc_zeros(assignments * i)?;
        let down_codes_buf = stream.alloc_zeros(assignments * i)?;
        let down_scales_buf = stream.alloc_zeros(assignments * i / 128)?;
        let contributions_buf = stream.alloc_zeros(assignments * h)?;
        let shared_gate_buf = stream.alloc_zeros(m * i)?;
        let shared_up_buf = stream.alloc_zeros(m * i)?;
        let shared_activation_buf = stream.alloc_zeros(m * i)?;
        let shared_out_buf = stream.alloc_zeros(m * h)?;
        let done_buf = stream.alloc_zeros(assignments)?;
        let active_buf = stream.clone_htod(&vec![1u32; assignments])?;
        let routed_meta_buf = stream.clone_htod(&[
            0,
            assignments as i32,
            assignments as i32,
            assignments as i32,
            1,
            0,
            0,
            0,
        ])?;
        let shared_meta_buf =
            stream.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
        let views = {
            use crate::backend::gpu::DevicePtr;
            use crate::backend::gpu::contracts::dense_layout;
            use crate::backend::gpu::contracts::view;
            let (ids_stride, _) = dense_layout([rows, g.top_k])?;
            let logits_view = view(
                &logits_buf,
                stream,
                0,
                [rows, g.experts],
                [u64::from(g.experts), 1],
            )?;
            let (ids_view, route_weights_view) = route_buffer.planes(stream)?;
            let gate_view = view(
                &gate_buf,
                stream,
                0,
                [rows * g.top_k, 1, g.intermediate],
                [u64::from(g.intermediate), u64::from(g.intermediate), 1],
            )?;
            let up_view = view(
                &up_buf,
                stream,
                0,
                [rows * g.top_k, 1, g.intermediate],
                [u64::from(g.intermediate), u64::from(g.intermediate), 1],
            )?;
            let activation3_view = view(
                &activation_buf,
                stream,
                0,
                [rows * g.top_k, 1, g.intermediate],
                [u64::from(g.intermediate), u64::from(g.intermediate), 1],
            )?;
            let activation2_view = view(
                &activation_buf,
                stream,
                0,
                [rows * g.top_k, g.intermediate],
                [u64::from(g.intermediate), 1],
            )?;
            let done_view = view(&done_buf, stream, 0, [rows, g.top_k], ids_stride)?;
            let contributions_view = view(
                &contributions_buf,
                stream,
                0,
                [rows, g.top_k, g.hidden],
                [
                    u64::from(g.top_k) * u64::from(g.hidden),
                    u64::from(g.hidden),
                    1,
                ],
            )?;
            let active_view = view(&active_buf, stream, 0, [rows, g.top_k], ids_stride)?;
            let shared_gate_view = view(
                &shared_gate_buf,
                stream,
                0,
                [rows, g.intermediate],
                [u64::from(g.intermediate), 1],
            )?;
            let shared_up_view = view(
                &shared_up_buf,
                stream,
                0,
                [rows, g.intermediate],
                [u64::from(g.intermediate), 1],
            )?;
            let shared_activation2_view = view(
                &shared_activation_buf,
                stream,
                0,
                [rows, g.intermediate],
                [u64::from(g.intermediate), 1],
            )?;
            let shared_out_view = view(
                &shared_out_buf,
                stream,
                0,
                [rows, g.hidden],
                [u64::from(g.hidden), 1],
            )?;
            let (codes_ptr, scales_ptr, gate_ptr, up_ptr, ids_ptr) = (
                codes_buf.device_ptr(stream).0,
                scales_buf.device_ptr(stream).0,
                gate_buf.device_ptr(stream).0,
                up_buf.device_ptr(stream).0,
                ids_view.ptr,
            );
            NativeMoeViews {
                ids_ptr,
                codes_ptr,
                scales_ptr,
                gate_ptr,
                up_ptr,
                logits: logits_view,
                ids: ids_view,
                route_weights: route_weights_view,
                gate: gate_view,
                up: up_view,
                activation3: activation3_view,
                activation2: activation2_view,
                down_codes_ptr: down_codes_buf.device_ptr(stream).0,
                down_scales_ptr: down_scales_buf.device_ptr(stream).0,
                done: done_view,
                contributions: contributions_view,
                active: active_view,
                routed_meta_ptr: routed_meta_buf.device_ptr(stream).0,
                shared_gate: shared_gate_view,
                shared_up: shared_up_view,
                shared_activation2: shared_activation2_view,
                shared_out: shared_out_view,
                shared_meta_ptr: shared_meta_buf.device_ptr(stream).0,
            }
        };
        let codes = crate::backend::gpu::contracts::view(
            &codes_buf,
            stream,
            0,
            [rows, g.hidden],
            [u64::from(g.hidden), 1],
        )?;
        let groups = g.hidden / 128;
        let scales = crate::backend::gpu::ops::linear::Fp8ScaleRef::F32(
            crate::backend::gpu::contracts::view(
                &scales_buf,
                stream,
                0,
                [rows, groups],
                [u64::from(groups), 1],
            )?,
        );
        let shared_gate_up = [
            fp8.bind_block(
                weights.shared[0],
                codes,
                scales,
                &TensorMut(views.shared_gate),
            )?,
            fp8.bind_block(
                weights.shared[1],
                codes,
                scales,
                &TensorMut(views.shared_up),
            )?,
        ];
        let quant_kernel = super::native_fp8_quant_symbol(&arch);
        let route = route::RouteOps::with_handles(ctx, g.experts, m, route)?;
        #[cfg(feature = "cuda")]
        let route = {
            let mut route = route;
            route.prepare_logits_f32(rows, g.hidden)?;
            route
        };
        Ok(Self {
            rows,
            route,
            fp8,
            shared_gate_up,
            shared_down,
            common: crate::backend::gpu::ops::common::CommonOpsRef::new_with_swiglu_rounding(
                ctx,
                crate::model_spec::SwigluRounding::ClampedTwice,
                g.limit,
            )?,
            combine: combine::CombineOps::new(ctx)?,
            dispatch: cubin::bind(&module, "moe_ffn", "moe_ffn_dispatch_e4m3_f32_128")?,
            dispatch_fault: fp16_fault(ctx, &module, "Native MoE dispatch")?,
            quant: cubin::bind(
                &cubin::module(ctx, "fp8_linear")?,
                "fp8_linear",
                quant_kernel,
            )?,
            _buffers: NativeMoeBuffers {
                _logits: logits_buf,
                route_ids_and_weights: route_buffer,
                _codes: codes_buf,
                _scales: scales_buf,
                _gate: gate_buf,
                _up: up_buf,
                _activation: activation_buf,
                _down_codes: down_codes_buf,
                _down_scales: down_scales_buf,
                _contributions: contributions_buf,
                _shared_gate: shared_gate_buf,
                _shared_up: shared_up_buf,
                _shared_activation: shared_activation_buf,
                _shared_out: shared_out_buf,
                _done: done_buf,
                _active: active_buf,
                _routed_meta: routed_meta_buf,
                _shared_meta: shared_meta_buf,
            },
            views,
            geometry,
            weights,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn allocation_bytes(&self) -> usize {
        let b = &self._buffers;
        self.route.allocation_bytes()
            + self.shared_down.allocation_bytes()
            + (b._logits.len()
                + b.route_ids_and_weights.words.len()
                + b._scales.len()
                + b._down_scales.len())
                * std::mem::size_of::<f32>()
            + (b._routed_meta.len() + b._shared_meta.len()) * std::mem::size_of::<i32>()
            + (b._done.len() + b._active.len()) * std::mem::size_of::<u32>()
            + b._codes.len()
            + b._down_codes.len()
            + (b._gate.len()
                + b._up.len()
                + b._activation.len()
                + b._contributions.len()
                + b._shared_gate.len()
                + b._shared_up.len()
                + b._shared_activation.len()
                + b._shared_out.len())
                * std::mem::size_of::<bf16>()
    }

    fn project(&self, stream: &Arc<CudaStream>, projection: i32) -> Result<()> {
        let g = &self.geometry;
        let (n, k) = if projection == 2 {
            (g.hidden, g.intermediate)
        } else {
            (g.intermediate, g.hidden)
        };
        run_fp16_fault(&self.dispatch_fault, stream, || unsafe {
            stream
                .launch_builder(&self.dispatch)
                .arg(&if projection == 2 {
                    self.views.down_codes_ptr
                } else {
                    self.views.codes_ptr
                })
                .arg(&if projection == 2 {
                    self.views.down_scales_ptr
                } else {
                    self.views.scales_ptr
                })
                .arg(&self.weights.slots.ptr)
                .arg(&self.weights.valid.ptr)
                .arg(&self.views.ids_ptr)
                .arg(&if projection == 2 {
                    self.views.contributions.ptr
                } else if projection == 0 {
                    self.views.gate_ptr
                } else {
                    self.views.up_ptr
                })
                .arg(&self.rows)
                .arg(&g.top_k)
                .arg(&g.experts)
                .arg(&n)
                .arg(&k)
                .arg(&projection)
                .arg(&self.views.route_weights.ptr)
                .arg(&self.views.done.ptr)
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(8), self.rows, g.top_k),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    }

    fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        input: Tensor<bf16, 2>,
        codes: u64,
        scales: u64,
    ) -> Result<()> {
        let [m, k] = input.shape;
        unsafe {
            stream
                .launch_builder(&self.quant)
                .arg(&input.ptr)
                .arg(&codes)
                .arg(&scales)
                .arg(&m)
                .arg(&k)
                .launch(crate::backend::gpu::ops::common::grid(
                    (m * (k / 128)).div_ceil(4) as usize,
                    128,
                ))?;
        }
        Ok(())
    }

    pub(crate) fn enqueue_route(&self, stream: &Arc<CudaStream>, x: Tensor<bf16, 2>) -> Result<()> {
        let g = &self.geometry;
        let logits = self.views.logits;
        let ids = self.views.ids;
        let weights = self.views.route_weights;
        #[cfg(feature = "cuda")]
        self.route
            .logits_f32_lt(stream, x, self.weights.router, &mut TensorMut(logits))?;
        #[cfg(feature = "rocm")]
        self.route
            .logits_f32(stream, x, self.weights.router, &mut TensorMut(logits))?;
        self.route.topk_noaux_f32::<_, false>(
            logits,
            Some(self.weights.bias),
            &mut TensorMut(ids),
            &mut TensorMut(weights),
            crate::model_spec::RouterScore::Sigmoid,
            g.scaling,
        )
    }

    pub(crate) fn read_route(&self, stream: &Arc<CudaStream>) -> Result<(Vec<i32>, Vec<f32>)> {
        self._buffers.route_ids_and_weights.read(stream)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn read_contributions(&self, stream: &Arc<CudaStream>) -> Result<Vec<bf16>> {
        Ok(stream.clone_dtoh(&self._buffers._contributions)?)
    }

    pub(crate) fn run(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        output: &TensorMut<bf16, 2>,
    ) -> Result<()> {
        use crate::backend::gpu::contracts::RowDomain;
        use crate::backend::gpu::contracts::SeqRef;
        use crate::backend::gpu::contracts::no_overlap;
        let g = &self.geometry;
        let (m, h, k) = (self.rows, g.hidden, g.top_k);
        x.validate()?;
        output.0.validate()?;
        ensure!(
            x.shape == [m, h]
                && output.0.shape == [m, h]
                && x.stride == [u64::from(h), 1]
                && output.0.stride == x.stride,
            "native MoE input/output layout mismatch"
        );
        no_overlap(&x, &output.0, "native MoE input", "output")?;
        no_overlap(&self.weights.router, &output.0, "router", "output")?;
        no_overlap(&self.weights.bias, &output.0, "bias", "output")?;
        no_overlap(&self.weights.slots, &output.0, "slots", "output")?;
        no_overlap(&self.weights.valid, &output.0, "valid", "output")?;
        for weight in &self.weights.shared {
            let crate::backend::gpu::ops::linear::LinearWeightRef::Fp8 { codes, scale, .. } =
                weight
            else {
                unreachable!()
            };
            no_overlap(codes, &output.0, "shared codes", "output")?;
            let crate::backend::gpu::ops::linear::Fp8ScaleRef::F32(scale) = scale else {
                unreachable!()
            };
            no_overlap(scale, &output.0, "shared scales", "output")?;
        }

        let ids = self.views.ids;
        self.quantize(stream, x, self.views.codes_ptr, self.views.scales_ptr)?;
        self.project(stream, 0)?;
        self.project(stream, 1)?;
        let routed = RowDomain {
            meta: SeqRef {
                ptr: self.views.routed_meta_ptr,
            },
            row_base: 0,
            row_capacity: m * k,
        };
        self.common.gate.swiglu(
            stream,
            routed,
            self.views.gate,
            self.views.up,
            &mut TensorMut(self.views.activation3),
        )?;
        self.quantize(
            stream,
            self.views.activation2,
            self.views.down_codes_ptr,
            self.views.down_scales_ptr,
        )?;
        self.project(stream, 2)?;
        for projection in &self.shared_gate_up {
            projection.run(stream)?;
        }
        crate::backend::gpu::ops::moe::w8a8::MoeSharedW8A8::run_block(
            stream,
            crate::backend::gpu::ops::moe::w8a8::W8A8BlockCall {
                down: &self.shared_down,
                fp8: &self.fp8,
                common: &self.common,
                rows: RowDomain {
                    meta: SeqRef {
                        ptr: self.views.shared_meta_ptr,
                    },
                    row_base: 0,
                    row_capacity: m,
                },
                gate: self.views.shared_gate,
                up: self.views.shared_up,
                activation: self.views.shared_activation2,
                out: self.views.shared_out,
            },
        )?;
        self.combine.combine_bf16(
            stream,
            &combine::MoeCombine {
                ids,
                final_active: self.views.active,
                done: self.views.done,
                contributions: self.views.contributions,
                shared_out: self.views.shared_out,
                x,
                shared_expert_gate: None,
                scale: None,
                y: TensorMut(output.0),
            },
        )
    }
}
