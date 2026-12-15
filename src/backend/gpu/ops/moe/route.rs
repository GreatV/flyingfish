//! BF16 router logits and deterministic top-k. Decode uses one launch;
//! prefill uses cuBLAS GEMM followed by selection over dense BF16 logits.
#[cfg(test)]
mod tests;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::no_overlap;
use crate::backend::gpu::cubin;
#[cfg(feature = "rocm")]
use crate::backend::gpu::ops::blas::Blas as CudaBlas;
use crate::backend::gpu::ops::common::{Fp16Fault, fp16_fault, grid, run_fp16_fault};
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig,
    PushKernelArg,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::cublas::{CudaBlas, sys as bs};
use half::bf16;
use std::{any::TypeId, rc::Rc, sync::Arc};

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub struct BlockRouteBindings {
    pub logits: Tensor<bf16, 2>,
    pub valid: Tensor<i32, 1>,
    pub ids: TensorMut<i32, 2>,
    pub weights: TensorMut<f32, 2>,
    pub allowed: TensorMut<u32, 1>,
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub struct BlockRoutePlan {
    bindings: BlockRouteBindings,
    scratch: crate::backend::gpu::contracts::Scratch,
    kernels: [CudaFunction; 3],
    rows: i32,
    experts: i32,
    top_k: i32,
    top_p: Option<f32>,
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
impl BlockRoutePlan {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn causal_rows(&self, ctx: &Arc<CudaContext>, rows: u32) -> Result<Self> {
        ensure!(
            self.top_p.is_none() && rows > 0 && rows <= self.rows as u32,
            "causal route row extent"
        );
        let mut logits = self.bindings.logits;
        let mut valid = self.bindings.valid;
        let mut ids = self.bindings.ids.0;
        let mut weights = self.bindings.weights.0;
        logits.shape[0] = rows;
        valid.shape[0] = rows;
        ids.shape[0] = rows;
        weights.shape[0] = rows;
        Self::prepare(
            ctx,
            BlockRouteBindings {
                logits,
                valid,
                ids: TensorMut(ids),
                weights: TensorMut(weights),
                allowed: TensorMut(self.bindings.allowed.0),
            },
            crate::backend::gpu::contracts::Scratch {
                ptr: self.scratch.ptr,
                bytes: self.scratch.bytes,
            },
            None,
        )
    }

    pub fn prepare(
        ctx: &Arc<CudaContext>,
        bindings: BlockRouteBindings,
        scratch: crate::backend::gpu::contracts::Scratch,
        top_p: Option<f32>,
    ) -> Result<Self> {
        let b = &bindings;
        b.logits.validate()?;
        b.valid.validate()?;
        b.ids.0.validate()?;
        b.weights.0.validate()?;
        b.allowed.0.validate()?;
        let [rows, experts] = b.logits.shape;
        let top_k = b.ids.0.shape[1];
        ensure!(
            rows > 0 && rows <= 32 && (32..=1024).contains(&experts) && experts.is_power_of_two(),
            "block router requires 1..32 rows and a power-of-two expert count in 32..1024"
        );
        ensure!(
            (1..=32).contains(&top_k) && top_k < experts,
            "invalid block router top-k"
        );
        ensure!(
            b.logits.stride == [u64::from(experts), 1]
                && b.valid.shape == [rows]
                && b.valid.stride == [1]
                && b.ids.0.shape == [rows, top_k]
                && b.ids.0.stride == [u64::from(top_k), 1]
                && b.weights.0.shape == [rows, top_k]
                && b.weights.0.stride == [u64::from(top_k), 1]
                && b.allowed.0.shape == [experts]
                && b.allowed.0.stride == [1],
            "block router layout mismatch"
        );
        ensure!(
            top_p.is_none_or(|p| p.is_finite() && p > 0.0 && p <= 1.0),
            "invalid coreset probability"
        );
        scratch.validate(u64::from(rows) * u64::from(experts) * 4)?;
        let reads = [
            (b.logits.ptr, b.logits.span_bytes),
            (b.valid.ptr, b.valid.span_bytes),
        ];
        let writes = [
            (b.ids.0.ptr, b.ids.0.span_bytes),
            (b.weights.0.ptr, b.weights.0.span_bytes),
            (b.allowed.0.ptr, b.allowed.0.span_bytes),
            (scratch.ptr, scratch.bytes),
        ];
        for (index, &(ptr, bytes)) in writes.iter().enumerate() {
            for &(other, extent) in reads.iter().chain(&writes[..index]) {
                ensure!(
                    crate::backend::gpu::contracts::spans_disjoint(ptr, bytes, other, extent)?,
                    "overlapping block route bindings"
                );
            }
        }
        let module = cubin::module(ctx, "moe_route")?;
        let kernels = [
            cubin::bind(&module, "moe_route", "moe_route_topk_mass")?,
            cubin::bind(&module, "moe_route", "moe_route_mass_coreset")?,
            cubin::bind(&module, "moe_route", "moe_route_topk_masked_f32")?,
        ];
        for kernel in &kernels {
            ensure!(
                kernel.occupancy_max_active_blocks_per_multiprocessor(experts, 0, None)? > 0,
                "block router has zero occupancy"
            );
        }
        Ok(Self {
            bindings,
            scratch,
            kernels,
            rows: rows as i32,
            experts: experts as i32,
            top_k: top_k as i32,
            top_p,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let b = &self.bindings;
        let row_grid = grid(self.rows as usize, self.experts as u32);
        unsafe {
            if let Some(top_p) = self.top_p {
                stream
                    .launch_builder(&self.kernels[0])
                    .arg(&b.logits.ptr)
                    .arg(&b.valid.ptr)
                    .arg(&self.scratch.ptr)
                    .arg(&self.rows)
                    .arg(&self.experts)
                    .arg(&self.top_k)
                    .launch(row_grid)?;
                stream
                    .launch_builder(&self.kernels[1])
                    .arg(&self.scratch.ptr)
                    .arg(&b.allowed.0.ptr)
                    .arg(&self.rows)
                    .arg(&self.experts)
                    .arg(&top_p)
                    .launch(grid(1, self.experts as u32))?;
            }
            stream
                .launch_builder(&self.kernels[2])
                .arg(&b.logits.ptr)
                .arg(&b.valid.ptr)
                .arg(&b.allowed.0.ptr)
                .arg(&b.ids.0.ptr)
                .arg(&b.weights.0.ptr)
                .arg(&self.rows)
                .arg(&self.experts)
                .arg(&self.top_k)
                .arg(&i32::from(self.top_p.is_some()))
                .launch(row_grid)?;
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn diffusion_route_counts(
    rows: usize,
    hidden: usize,
    experts: usize,
    top_k: usize,
    eps: f32,
    capacity: usize,
) -> Result<[usize; 4]> {
    ensure!(
        (1..=capacity).contains(&rows) && i32::try_from(rows).is_ok(),
        "diffusion route rows={rows} outside capacity={capacity}"
    );
    ensure!(
        hidden >= 8 && hidden.is_multiple_of(8) && hidden <= i32::MAX as usize - 255,
        "diffusion route hidden={hidden} outside aligned kernel extent"
    );
    ensure!(
        (1..=32).contains(&top_k) && top_k < experts && experts <= 1024,
        "diffusion route top_k={top_k} experts={experts}"
    );
    ensure!(
        eps.is_finite() && eps >= 0.0,
        "diffusion route invalid epsilon {eps}"
    );
    let mul = |a: usize, b| a.checked_mul(b).context("diffusion route extent overflow");
    Ok([
        mul(rows, hidden)?,
        mul(experts, hidden)?,
        mul(rows, experts)?,
        mul(rows, top_k)?,
    ])
}

/// Affine-prescaled block router call: x [rows, hidden] residual rows,
/// scale [hidden], proj [experts, hidden], per_expert [experts]; outputs
/// ids/weights [rows, top_k] with prescaled/logits caller scratch.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct DiffusionRoute<'a> {
    pub x: &'a CudaSlice<bf16>,
    pub scale: &'a CudaSlice<bf16>,
    pub proj: &'a CudaSlice<bf16>,
    pub per_expert: &'a CudaSlice<bf16>,
    pub prescaled: &'a mut CudaSlice<bf16>,
    pub logits: &'a mut CudaSlice<bf16>,
    pub ids: &'a mut CudaSlice<i32>,
    pub weights: &'a mut CudaSlice<f32>,
    pub rows: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub eps: f32,
}

pub(crate) struct RouteOps {
    physical_half: bool,
    decode: CudaFunction,
    pub(crate) mask: CudaFunction,
    launch: Vec<(u32, LaunchConfig)>,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    prescale: CudaFunction,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    logits_bf16: [CudaFunction; 2],
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    four_row_min: u32,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    topk_scale: CudaFunction,
    completed: CudaSlice<u32>,
    experts: u32,
    topk: CudaFunction,
    sigmoid_topk: CudaFunction,
    noaux_topk: CudaFunction,
    noaux_topk_f32: [CudaFunction; 2],
    handles: RouteHandles,
    decode_fault: Fp16Fault,
    stream: Arc<CudaStream>,
}

/// Device workspace of the MoE route-logits Lt plans.
#[cfg(feature = "cuda")]
pub(crate) const ROUTE_LOGITS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// The cuBLAS handle and the Lt route-logits plans of one `RouteOps`, or of every `RouteOps` built with one pair.
#[derive(Clone)]
pub struct RouteHandles {
    stream: Arc<CudaStream>,
    blas: Rc<CudaBlas>,
    #[cfg(feature = "cuda")]
    logits: Option<Rc<super::super::blas::RouteLogits>>,
}

impl RouteHandles {
    /// A cuBLAS handle of its own on `stream`. The Lt handle and its workspace exist after the first
    /// `prepare_logits_f32`.
    pub fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let blas = CudaBlas::new(stream.clone())?;
        #[cfg(feature = "cuda")]
        unsafe {
            bs::cublasSetMathMode(
                *blas.handle(),
                bs::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        Ok(Self {
            stream: stream.clone(),
            blas: Rc::new(blas),
            #[cfg(feature = "cuda")]
            logits: None,
        })
    }

    /// The Lt plan of one geometry is bound. The Lt handle and its workspace exist from here on.
    #[cfg(feature = "cuda")]
    pub fn prepare_logits_f32(&mut self, rows: usize, experts: usize, hidden: usize) -> Result<()> {
        if self.logits.is_none() {
            self.logits = Some(Rc::new(super::super::blas::RouteLogits::new(&self.stream)?));
        }
        self.logits
            .as_ref()
            .context("Lt route handle missing")?
            .plan_for(rows, experts, hidden)
    }

    /// A pair of its own on `stream` with the Lt handle, its workspace and the plan of one geometry.
    #[cfg(feature = "cuda")]
    pub fn with_logits(
        stream: &Arc<CudaStream>,
        rows: usize,
        experts: usize,
        hidden: usize,
    ) -> Result<Self> {
        let mut handles = Self::new(stream)?;
        handles.prepare_logits_f32(rows, experts, hidden)?;
        Ok(handles)
    }
}

impl RouteOps {
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        experts: u32,
        max_rows: usize,
    ) -> Result<Self> {
        Self::for_decode(ctx, stream, experts, max_rows, false)
    }

    pub(crate) fn for_decode(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        experts: u32,
        max_rows: usize,
        physical_half: bool,
    ) -> Result<Self> {
        Self::build(
            ctx,
            stream,
            experts,
            max_rows,
            physical_half,
            RouteHandles::new(stream)?,
        )
    }

    /// A `RouteOps` on the handles of its caller, which every `RouteOps` built with the same pair shares.
    pub(crate) fn with_handles(
        ctx: &Arc<CudaContext>,
        experts: u32,
        max_rows: usize,
        handles: &RouteHandles,
    ) -> Result<Self> {
        Self::build(
            ctx,
            &handles.stream,
            experts,
            max_rows,
            false,
            handles.clone(),
        )
    }

    fn build(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        experts: u32,
        max_rows: usize,
        physical_half: bool,
        handles: RouteHandles,
    ) -> Result<Self> {
        ensure!(
            (1..=1024).contains(&experts),
            "invalid route experts={experts}"
        );
        ensure!(
            max_rows > 0 && max_rows <= u32::MAX as usize,
            "invalid route capacity={max_rows}"
        );
        let module = cubin::module(ctx, "moe_route")?;
        let decode = cubin::bind(
            &module,
            "moe_route",
            if physical_half {
                "moe_route_decode_fp16"
            } else {
                "moe_route_decode_bf16"
            },
        )?;
        let [grid_x, grid_y, _] = crate::backend::gpu::max_grid_dim(ctx)?;
        let _ = grid_x;
        let info = crate::backend::gpu::device_info(ctx)?;
        #[cfg(feature = "cuda")]
        ensure!(
            max_rows <= grid_x as usize && experts.div_ceil(32) <= grid_x,
            "diffusion route exceeds device grid x limit"
        );
        let sms = u32::try_from(info.sms)?;
        let max_threads = info.max_threads;
        let shared_limit = info.shared_bytes;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let (logits_bf16, four_row_min) = {
            let one = cubin::bind(&module, "moe_route", "moe_route_logits_bf16")?;
            let four = cubin::bind(&module, "moe_route", "moe_route_logits_bf16_rows4")?;
            let resident = |f: &CudaFunction| -> Result<u32> {
                #[cfg(feature = "cuda")]
                {
                    Ok(f.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)?)
                }
                #[cfg(feature = "rocm")]
                {
                    Ok(u32::try_from(
                        f.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)?,
                    )?)
                }
            };
            let (direct, tiled) = (resident(&one)?, resident(&four)?);
            ensure!(
                direct > 0 && tiled > 0,
                "diffusion router has zero resident logit blocks"
            );
            let minimum = if 4 * tiled >= direct {
                let blocks = sms.max((sms * direct).div_ceil(4));
                (4 * ((blocks - 1) / experts.div_ceil(32)) + 1).max(4)
            } else {
                u32::MAX
            };
            ([one, four], minimum)
        };
        let threads = experts.div_ceil(32) * 32;
        ensure!(sms > 0, "route device has no SMs");
        ensure!(
            max_rows <= grid_y as usize,
            "route capacity exceeds device grid row limit"
        );
        ensure!(
            threads <= max_threads && threads <= u32::try_from(decode.max_threads_per_block()?)?,
            "route block exceeds device or function thread limit"
        );
        let shared_limit = u32::try_from(shared_limit)?;
        let static_shared = u32::try_from(decode.shared_size_bytes()?)?;
        for owners in [1, 2, 4, 8, 16, 32] {
            let shared = 16 * (owners * 65 + 64);
            ensure!(
                shared + static_shared <= shared_limit,
                "route shared memory exceeds device limit"
            );
            ensure!(
                decode.occupancy_max_active_blocks_per_multiprocessor(
                    threads,
                    shared as usize,
                    None
                )? > 0,
                "route has zero occupancy: threads={threads} owners={owners} shared={shared}"
            );
        }
        let launch = (1..=max_rows as u32)
            .map(|rows| {
                let target = sms.div_ceil(rows);
                let mut owners = 1;
                for q in [2, 4, 8, 16, 32] {
                    if experts.div_ceil(q) >= target {
                        owners = q;
                    }
                }
                (
                    owners,
                    LaunchConfig {
                        grid_dim: (experts.div_ceil(owners), rows, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: 16 * (owners * 65 + 64),
                    },
                )
            })
            .collect();
        Ok(Self {
            physical_half,
            decode,
            launch,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prescale: cubin::bind(&module, "moe_route", "moe_route_prescale_bf16")?,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            logits_bf16,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            four_row_min,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            topk_scale: cubin::bind(&module, "moe_route", "moe_route_topk_softmax_scale_f32")?,
            completed: stream.alloc_zeros(max_rows)?,
            experts,
            topk: cubin::bind(&module, "moe_route", "moe_route_topk")?,
            sigmoid_topk: cubin::bind(&module, "moe_route", "moe_route_topk_sigmoid")?,
            noaux_topk: cubin::bind(&module, "moe_route", "moe_route_topk_noaux")?,
            noaux_topk_f32: [
                cubin::bind(&module, "moe_route", "moe_route_topk_noaux_f32")?,
                cubin::bind(&module, "moe_route", "moe_route_topk_sqrtsoftplus_f32")?,
            ],
            stream: stream.clone(),
            handles,
            decode_fault: if physical_half {
                fp16_fault(ctx, &module, "MoE route decode")?
            } else {
                Fp16Fault::default()
            },
            // Only moe_route_decode_fp16 sets ff_fp16_store_fault; mask shares this module below sm_80.
            mask: cubin::bind(&module, "moe_route", "moe_route_mask")?,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn allocation_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        let lt = if self.handles.logits.is_some() {
            ROUTE_LOGITS_WORKSPACE_BYTES
        } else {
            0
        };
        #[cfg(not(feature = "cuda"))]
        let lt = 0;
        self.completed.len() * std::mem::size_of::<u32>() + lt
    }

    /// Affine-prescaled block router: weightless RMS x per-dimension scale
    /// x hidden^-0.5, BF16 logits GEMM, FP32 softmax top-k renormalised and
    /// scaled per expert. `prescaled` and `logits` are caller scratch.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn diffusion_topk(&self, stream: &Arc<CudaStream>, call: DiffusionRoute<'_>) -> Result<()> {
        ensure!(
            !self.physical_half,
            "diffusion router requires BF16 activations"
        );
        let DiffusionRoute {
            x,
            scale,
            proj,
            per_expert,
            prescaled,
            logits,
            ids,
            weights,
            rows,
            hidden,
            top_k,
            eps,
        } = call;
        let experts = self.experts as usize;
        let [activations, router, logit_count, assignments] =
            diffusion_route_counts(rows, hidden, experts, top_k, eps, self.launch.len())?;
        ensure!(
            x.len() >= activations
                && scale.len() == hidden
                && proj.len() == router
                && per_expert.len() == experts
                && prescaled.len() >= activations
                && logits.len() >= logit_count
                && ids.len() >= assignments
                && weights.len() >= assignments,
            "diffusion route extents mismatch rows={rows} hidden={hidden} experts={experts} top_k={top_k}"
        );
        let four_rows = rows as u32 >= self.four_row_min;
        let logit_rows = if four_rows {
            (rows as u32).div_ceil(4)
        } else {
            rows as u32
        };
        let root = (hidden as f64).powf(-0.5) as f32;
        let (lptr, _) = logits.device_ptr(stream);
        let (eptr, _) = per_expert.device_ptr(stream);
        let (iptr, _) = ids.device_ptr(stream);
        let (wptr, _) = weights.device_ptr(stream);
        let (xptr, _) = x.device_ptr(stream);
        let (sptr, _) = scale.device_ptr(stream);
        let (yptr, _) = prescaled.device_ptr(stream);
        unsafe {
            stream
                .launch_builder(&self.prescale)
                .arg(&xptr)
                .arg(&sptr)
                .arg(&yptr)
                .arg(&(rows as i32))
                .arg(&(hidden as i32))
                .arg(&eps)
                .arg(&root)
                .launch(grid(rows, 256))?;
            stream
                .launch_builder(&self.logits_bf16[usize::from(four_rows)])
                .arg(prescaled)
                .arg(proj)
                .arg(logits)
                .arg(&(rows as i32))
                .arg(&self.experts)
                .arg(&(hidden as i32))
                .launch(LaunchConfig {
                    grid_dim: (self.experts.div_ceil(32), logit_rows, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.topk_scale)
                .arg(&lptr)
                .arg(&eptr)
                .arg(&iptr)
                .arg(&wptr)
                .arg(&(rows as i32))
                .arg(&self.experts)
                .arg(&(top_k as i32))
                .launch(grid(rows, (experts.div_ceil(32) * 32) as u32))?;
        }
        Ok(())
    }

    /// One decode launch with row-local completion counters on the bound stream.
    pub fn route(
        &self,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<bf16, 2>,
        logits: &mut TensorMut<bf16, 2>,
        score: crate::model_spec::RouterScore,
    ) -> Result<()> {
        ensure!(
            x.shape[0] as usize <= self.launch.len(),
            "route rows exceed admitted capacity"
        );
        self.route_chunks(x, router, ids, weights, logits, score)
    }

    fn route_chunks(
        &self,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<bf16, 2>,
        logits: &mut TensorMut<bf16, 2>,
        score: crate::model_spec::RouterScore,
    ) -> Result<()> {
        let stream = &self.stream;
        let plan = validate(&x, &router, &ids.0, &weights.0)?;
        check_logits(&plan, &x, &router, &ids.0, &weights.0, &logits.0)?;
        ensure!(
            plan.experts == self.experts && plan.rows > 0,
            "route shape differs from construction: experts={} expected={} rows={}",
            plan.experts,
            self.experts,
            plan.rows
        );
        let score_mode = match score {
            crate::model_spec::RouterScore::Softmax => 0i32,
            crate::model_spec::RouterScore::Sigmoid => 1,
            crate::model_spec::RouterScore::SqrtSoftplus => {
                anyhow::bail!("sqrt-softplus requires the FP32 noaux entry")
            }
        };
        no_overlap(&x, &ids.0, "x", "ids")?;
        no_overlap(&router, &ids.0, "router", "ids")?;
        no_overlap(&x, &weights.0, "x", "weights")?;
        no_overlap(&router, &weights.0, "router", "weights")?;
        no_overlap(&ids.0, &weights.0, "ids", "weights")?;
        let (completed, _guard) = self.completed.device_ptr(stream);
        run_fp16_fault(&self.decode_fault, stream, || {
            for first in (0..plan.rows).step_by(self.launch.len()) {
                let rows = (plan.rows - first).min(self.launch.len() as u32);
                let (owners, launch) = self.launch[rows as usize - 1];
                let offset = u64::from(first);
                unsafe {
                    stream
                        .launch_builder(&self.decode)
                        .arg(&(x.ptr + offset * u64::from(plan.hidden) * 2))
                        .arg(&router.ptr)
                        .arg(&(logits.0.ptr + offset * u64::from(plan.experts) * 2))
                        .arg(&(ids.0.ptr + offset * u64::from(plan.top_k) * 4))
                        .arg(&(weights.0.ptr + offset * u64::from(plan.top_k) * 2))
                        .arg(&completed)
                        .arg(&rows)
                        .arg(&plan.experts)
                        .arg(&plan.hidden)
                        .arg(&plan.top_k)
                        .arg(&owners)
                        .arg(&score_mode)
                        .launch(launch)?;
                }
            }
            Ok(())
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn half_logits_f32(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        logits: &mut TensorMut<f32, 2>,
    ) -> Result<()> {
        self.logits_f32_with_operands(stream, x, router, logits, bs::cudaDataType_t::CUDA_R_16F)
    }

    pub fn workspace_bytes(&self) -> usize {
        self.completed.len() * size_of::<u32>()
    }

    /// Router logits with an FP32 output on the RouteOps cuBLAS handle:
    /// one cublasGemmEx with opA=T/opB=N, `router[H,E] * x[H,rows] ->
    /// logits[E,rows]` column-major (row-major `[rows, experts]`),
    /// CUBLAS_COMPUTE_32F with FP32 C (model definition Gate.forward
    /// linear(x.float(), weight.float())).
    pub fn logits_f32(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        logits: &mut TensorMut<f32, 2>,
    ) -> Result<()> {
        self.logits_f32_with_operands(
            stream,
            x,
            router,
            logits,
            #[cfg(feature = "cuda")]
            bs::cudaDataType_t::CUDA_R_16BF,
        )
    }

    fn logits_f32_with_operands(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        logits: &mut TensorMut<f32, 2>,
        #[cfg(feature = "cuda")] operand: bs::cudaDataType_t,
    ) -> Result<()> {
        let (rows, experts, hidden) = self.validate_logits(stream, x, router, logits)?;
        #[cfg(feature = "rocm")]
        unsafe {
            self.handles.blas.bf16_gemm(
                crate::backend::setup::LinearShape {
                    rows: rows as usize,
                    output: experts as usize,
                    input: hidden as usize,
                },
                [router.ptr, x.ptr, logits.0.ptr],
                [hidden as usize, hidden as usize, experts as usize],
                None,
                true,
            )?;
        }
        #[cfg(feature = "cuda")]
        {
            let alpha = 1f32;
            let beta = 0f32;
            unsafe {
                bs::cublasGemmEx(
                    *self.handles.blas.handle(),
                    bs::cublasOperation_t::CUBLAS_OP_T,
                    bs::cublasOperation_t::CUBLAS_OP_N,
                    experts as i32,
                    rows as i32,
                    hidden as i32,
                    (&alpha as *const f32).cast(),
                    router.ptr as *const core::ffi::c_void,
                    operand,
                    hidden as i32,
                    x.ptr as *const core::ffi::c_void,
                    operand,
                    hidden as i32,
                    (&beta as *const f32).cast(),
                    logits.0.ptr as *mut core::ffi::c_void,
                    bs::cudaDataType_t::CUDA_R_32F,
                    experts as i32,
                    bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
                .result()?;
            }
        }
        Ok(())
    }

    /// Prefill routing: logits = x·routerᵀ via one cuBLAS GEMM, then
    /// `moe_route_topk`. `logits` is the GEMM output buffer, [rows, experts]
    /// dense; it is not read after this call returns.
    pub fn route_prefill(
        &self,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<bf16, 2>,
        logits: &mut TensorMut<bf16, 2>,
        score: crate::model_spec::RouterScore,
    ) -> Result<()> {
        if self.physical_half {
            return self.route_chunks(x, router, ids, weights, logits, score);
        }
        let stream = &self.stream;
        let plan = validate(&x, &router, &ids.0, &weights.0)?;
        check_logits(&plan, &x, &router, &ids.0, &weights.0, &logits.0)?;
        self.logits_bf16(x, router, logits)?;
        self.topk(stream, &plan, logits, ids, weights, score)
    }

    pub fn logits_bf16(
        &self,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        logits: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let (rows, experts, hidden) = self.validate_logits(&self.stream, x, router, logits)?;
        ensure!(
            experts.is_multiple_of(2),
            "route prefill expert count {experts} must be even (cuBLAS BF16 ldc*2 must be a multiple of 4 bytes)"
        );
        ensure!(
            rows <= i32::MAX as u32 && experts <= i32::MAX as u32 && hidden <= i32::MAX as u32,
            "route prefill GEMM dimensions must fit i32: rows {rows}, experts {experts}, hidden {}",
            hidden
        );

        // opA=T/opB=N: router[H,E] * x[H,rows] -> logits[E,rows], column-major.
        // CUBLAS_COMPUTE_32F/CUBLAS_GEMM_DEFAULT; lda=ldb=H, ldc=E.
        #[cfg(feature = "cuda")]
        unsafe {
            let alpha = 1f32;
            let beta = 0f32;
            bs::cublasGemmEx(
                *self.handles.blas.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                experts as i32,
                rows as i32,
                hidden as i32,
                (&alpha as *const f32).cast(),
                router.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                hidden as i32,
                x.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                hidden as i32,
                (&beta as *const f32).cast(),
                logits.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                experts as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        #[cfg(feature = "rocm")]
        unsafe {
            self.handles.blas.bf16_gemm(
                crate::backend::setup::LinearShape {
                    rows: rows as usize,
                    output: experts as usize,
                    input: hidden as usize,
                },
                [router.ptr, x.ptr, logits.0.ptr],
                [hidden as usize, hidden as usize, experts as usize],
                None,
                false,
            )?;
        }
        Ok(())
    }

    fn validate_logits<T: Copy>(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        logits: &TensorMut<T, 2>,
    ) -> Result<(u32, u32, u32)> {
        ensure!(!self.physical_half, "router GEMM requires BF16 activations");
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe route logits stream is not the RouteOps construction stream (cuBLAS handle bound at construction)"
        );
        x.validate()?;
        router.validate()?;
        logits.0.validate()?;
        let (rows, hidden) = (x.shape[0], x.shape[1]);
        let experts = router.shape[0];
        ensure!(
            x.stride == [u64::from(hidden), 1] && router.stride == [u64::from(hidden), 1],
            "route logits require contiguous x and router rows: x {:?}/{:?}, router {:?}/{:?}",
            x.shape,
            x.stride,
            router.shape,
            router.stride
        );
        ensure!(
            router.shape[1] == hidden,
            "route logits hidden width mismatch: x {:?}, router {:?}",
            x.shape,
            router.shape
        );
        ensure!(
            logits.0.shape == [rows, experts] && logits.0.stride == [u64::from(experts), 1],
            "route logits must be a dense [rows, experts] view: shape {:?}, stride {:?}, expected [{rows}, {experts}]",
            logits.0.shape,
            logits.0.stride
        );
        no_overlap(&x, &logits.0, "x", "logits")?;
        no_overlap(&router, &logits.0, "router", "logits")?;
        ensure!(
            rows <= i32::MAX as u32 && experts <= i32::MAX as u32 && hidden <= i32::MAX as u32,
            "route logits GEMM dimensions must fit i32: rows {rows}, experts {experts}, hidden {hidden}"
        );
        Ok((rows, experts, hidden))
    }

    #[cfg(feature = "cuda")]
    pub fn prepare_logits_f32(&mut self, rows: u32, hidden: u32) -> Result<()> {
        ensure!(!self.physical_half, "Lt router requires BF16 activations");
        self.handles
            .prepare_logits_f32(rows as usize, self.experts as usize, hidden as usize)
    }

    #[cfg(feature = "cuda")]
    pub fn logits_f32_lt(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        router: Tensor<bf16, 2>,
        logits: &mut TensorMut<f32, 2>,
    ) -> Result<()> {
        self.validate_logits(stream, x, router, logits)?;
        self.handles
            .logits
            .as_ref()
            .context("Lt route logits were not prepared")?
            .matmul_f32(&router, &x, &logits.0)
    }

    pub fn topk_noaux<T: DeviceRepr + Copy + 'static>(
        &self,
        logits: Tensor<T, 2>,
        bias: Option<Tensor<f32, 2>>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<bf16, 2>,
        score: crate::model_spec::RouterScore,
        routed_scaling: f32,
    ) -> Result<()> {
        self.noaux(
            logits,
            bias,
            ids,
            weights,
            (&self.noaux_topk, score, routed_scaling),
        )
    }

    /// The same noaux selection writing FP32 routed weights (model definition
    /// Gate.forward FP32 scores applied by Expert.forward in FP32).
    pub fn topk_noaux_f32<T: DeviceRepr + Copy + 'static, const LITERAL_THREE: bool>(
        &self,
        logits: Tensor<T, 2>,
        bias: Option<Tensor<f32, 2>>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<f32, 2>,
        score: crate::model_spec::RouterScore,
        routed_scaling: f32,
    ) -> Result<()> {
        ensure!(
            !LITERAL_THREE
                || (TypeId::of::<T>() == TypeId::of::<f32>()
                    && ids.0.shape[1] == 3
                    && score == crate::model_spec::RouterScore::SqrtSoftplus
                    && bias.is_some()),
            "literal sqrtsoftplus selection requires F32 logits, bias and three routes"
        );
        self.noaux(
            logits,
            bias,
            ids,
            weights,
            (
                &self.noaux_topk_f32[usize::from(LITERAL_THREE)],
                score,
                routed_scaling,
            ),
        )
    }

    fn noaux<T, W>(
        &self,
        logits: Tensor<T, 2>,
        bias: Option<Tensor<f32, 2>>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<W, 2>,
        launch: (&CudaFunction, crate::model_spec::RouterScore, f32),
    ) -> Result<()>
    where
        T: DeviceRepr + Copy + 'static,
        W: DeviceRepr + Copy + 'static,
    {
        let (kernel, score, routed_scaling) = launch;
        let (rows, experts) = (logits.shape[0], logits.shape[1]);
        let top_k = ids.0.shape[1];
        logits.validate()?;
        ids.0.validate()?;
        weights.0.validate()?;
        ensure!(
            experts > 0 && experts <= 1024 && top_k > 0 && top_k <= 32 && top_k <= experts,
            "invalid noaux extents rows={rows} experts={experts} top_k={top_k}"
        );
        ensure!(
            ids.0.shape == [rows, top_k] && weights.0.shape == [rows, top_k],
            "noaux input/output shape mismatch"
        );
        ensure!(
            logits.stride == [u64::from(experts), 1]
                && ids.0.stride == [u64::from(top_k), 1]
                && weights.0.stride == ids.0.stride,
            "noaux requires dense logits and contiguous outputs"
        );
        ensure!(
            routed_scaling.is_finite() && routed_scaling > 0.0,
            "invalid routed scaling"
        );
        no_overlap(&logits, &ids.0, "logits", "ids")?;
        no_overlap(&logits, &weights.0, "logits", "weights")?;
        no_overlap(&ids.0, &weights.0, "ids", "weights")?;
        if TypeId::of::<T>() == TypeId::of::<bf16>() {
            ensure!(
                !self.physical_half,
                "BF16 sigmoid router cannot read FP16 logits"
            );
            ensure!(
                TypeId::of::<W>() == TypeId::of::<bf16>()
                    && top_k < experts
                    && bias.is_none()
                    && score == crate::model_spec::RouterScore::Sigmoid
                    && routed_scaling == 1.0,
                "BF16 sigmoid requires BF16 weights, zero bias, unit scaling and top_k below experts"
            );
            unsafe {
                self.stream
                    .launch_builder(&self.sigmoid_topk)
                    .arg(&logits.ptr)
                    .arg(&ids.0.ptr)
                    .arg(&weights.0.ptr)
                    .arg(&rows)
                    .arg(&experts)
                    .arg(&top_k)
                    .launch(grid(rows as usize, experts.div_ceil(32) * 32))?;
            }
            return Ok(());
        }
        if let Some(bias) = bias {
            bias.validate()?;
            ensure!(
                bias.shape == [rows, experts]
                    && bias.stride == logits.stride
                    && bias.ptr.is_multiple_of(4),
                "noaux bias must be an aligned dense [rows, experts] FP32 view"
            );
            no_overlap(&bias, &ids.0, "bias", "ids")?;
            no_overlap(&bias, &weights.0, "bias", "weights")?;
            no_overlap(&bias, &logits, "bias", "logits")?;
        }
        ensure!(
            TypeId::of::<T>() == TypeId::of::<f32>(),
            "noaux logits must be BF16 sigmoid or FP32"
        );
        let bias = bias.context("FP32 noaux requires an explicit bias input")?;
        let score_mode = match score {
            crate::model_spec::RouterScore::Sigmoid => 0,
            crate::model_spec::RouterScore::SqrtSoftplus => 1,
            crate::model_spec::RouterScore::Softmax => {
                anyhow::bail!("noaux_tc requires a pointwise score")
            }
        };
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&logits.ptr)
                .arg(&bias.ptr)
                .arg(&ids.0.ptr)
                .arg(&weights.0.ptr)
                .arg(&rows)
                .arg(&experts)
                .arg(&top_k)
                .arg(&score_mode)
                .arg(&routed_scaling)
                .launch(grid(rows as usize, experts.div_ceil(32) * 32))?;
        }
        Ok(())
    }

    fn topk(
        &self,
        stream: &Arc<CudaStream>,
        plan: &RoutePlan,
        logits: &TensorMut<bf16, 2>,
        ids: &mut TensorMut<i32, 2>,
        weights: &mut TensorMut<bf16, 2>,
        score: crate::model_spec::RouterScore,
    ) -> Result<()> {
        if score == crate::model_spec::RouterScore::Sigmoid {
            return self.topk_noaux(logits.0, None, ids, weights, score, 1.0);
        }
        let function = match score {
            crate::model_spec::RouterScore::Softmax => &self.topk,
            crate::model_spec::RouterScore::SqrtSoftplus => {
                anyhow::bail!("sqrt-softplus requires the FP32 noaux entry")
            }
            crate::model_spec::RouterScore::Sigmoid => unreachable!(),
        };
        unsafe {
            stream
                .launch_builder(function)
                .arg(&logits.0.ptr)
                .arg(&ids.0.ptr)
                .arg(&weights.0.ptr)
                .arg(&plan.rows)
                .arg(&plan.experts)
                .arg(&plan.top_k)
                .launch(grid(plan.rows as usize, plan.experts.div_ceil(32) * 32))?;
        }
        Ok(())
    }
}

fn check_logits(
    plan: &RoutePlan,
    x: &Tensor<bf16, 2>,
    router: &Tensor<bf16, 2>,
    ids: &Tensor<i32, 2>,
    weights: &Tensor<bf16, 2>,
    logits: &Tensor<bf16, 2>,
) -> Result<()> {
    logits.validate()?;
    let (rows, experts) = (plan.rows, plan.experts);
    ensure!(
        logits.shape == [rows, experts] && logits.stride == [u64::from(experts), 1],
        "route logits must be a dense [rows, experts] view: shape {:?}, stride {:?}, expected [{rows}, {experts}] with stride [{experts}, 1]",
        logits.shape,
        logits.stride
    );
    no_overlap(x, logits, "x", "logits")?;
    no_overlap(router, logits, "router", "logits")?;
    no_overlap(ids, logits, "ids", "logits")?;
    no_overlap(weights, logits, "weights", "logits")
}

pub(crate) struct RoutePlan {
    pub rows: u32,
    pub experts: u32,
    pub top_k: u32,
    pub hidden: u32,
}

pub(crate) fn validate(
    x: &Tensor<bf16, 2>,
    router: &Tensor<bf16, 2>,
    ids: &Tensor<i32, 2>,
    weights: &Tensor<bf16, 2>,
) -> Result<RoutePlan> {
    x.validate()?;
    router.validate()?;
    ids.validate()?;
    weights.validate()?;
    let (rows, hidden) = (x.shape[0], x.shape[1]);
    let (experts, top_k) = (router.shape[0], ids.shape[1]);
    ensure!(
        router.shape[1] == hidden,
        "route hidden width mismatch: x {:?}, router {:?}",
        x.shape,
        router.shape
    );
    ensure!(
        ids.shape == [rows, top_k] && weights.shape == [rows, top_k],
        "route ids/weights shape mismatch: ids {:?}, weights {:?}, expected [{rows}, {top_k}]",
        ids.shape,
        weights.shape
    );
    ensure!(
        x.stride == [u64::from(hidden), 1] && router.stride == [u64::from(hidden), 1],
        "route requires contiguous x and router rows: x stride {:?}, router stride {:?}, expected [{hidden}, 1]",
        x.stride,
        router.stride
    );
    ensure!(
        ids.stride == [u64::from(top_k), 1] && weights.stride == [u64::from(top_k), 1],
        "route requires contiguous ids and weights rows: ids stride {:?}, weights stride {:?}, expected [{top_k}, 1]",
        ids.stride,
        weights.stride
    );
    ensure!(
        hidden >= 8 && hidden.is_multiple_of(8),
        "route hidden width {hidden} must be a multiple of 8"
    );
    ensure!(experts <= 1024, "route expert count {experts} above 1024");
    ensure!(
        (1..=32).contains(&top_k),
        "route top_k {top_k} outside [1,32]"
    );
    ensure!(
        top_k < experts,
        "route top_k {top_k} must be below the expert count {experts}"
    );
    no_overlap(x, ids, "x", "ids")?;
    no_overlap(x, weights, "x", "weights")?;
    no_overlap(router, ids, "router", "ids")?;
    no_overlap(router, weights, "router", "weights")?;
    no_overlap(ids, weights, "ids", "weights")?;
    Ok(RoutePlan {
        rows,
        experts,
        top_k,
        hidden,
    })
}
