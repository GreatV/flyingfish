use super::{Plan, PlanAlgo, PlanOperands, bs, dense, drop_result, lt, sys};
use crate::backend::{
    cuda::Device,
    setup::{LinearShape, LtAlgorithm},
};
use anyhow::{Context, Result, ensure};
use cudarc::{
    cublas::CudaBlas,
    driver::{CudaSlice, CudaStream, DevicePtr, DevicePtrMut},
};
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::Arc};

const UP: LinearShape = LinearShape {
    rows: 64,
    input: 1024,
    output: 4096,
};
const FP32: sys::cudaDataType_t = sys::cudaDataType_t::CUDA_R_32F;

fn qualified(sm: u32, version: usize) -> &'static [LtAlgorithm] {
    match (sm, version) {
        (121, 130800) => &[LtAlgorithm {
            id: 16,
            tile: 0,
            split_k: 1,
            reduction: 0,
            swizzle: 0,
            custom: 0,
            stages: 0,
            inner: 0,
            cluster: 0,
        }],
        _ => &[],
    }
}

struct Handle(sys::cublasLtHandle_t);

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe {
            drop_result("destroy FP32 Lt handle", lt::destroy_handle(self.0));
        }
    }
}

pub(crate) struct Fp32Projection {
    plan: Plan,
    handle: Handle,
}

#[derive(Deserialize, Serialize)]
struct Selection {
    descriptor: serde_json::Value,
    medians_ms: Vec<(Option<LtAlgorithm>, f32)>,
    algorithm: Option<LtAlgorithm>,
}

fn fixed(handle: &Handle, algo: sys::cublasLtMatmulAlgo_t, rows: usize) -> Result<Plan> {
    let plan = Plan::build(
        handle.0,
        (rows, UP.output, UP.input, UP.input),
        0,
        None,
        PlanOperands {
            ab: FP32,
            c: FP32,
            device_alpha: false,
        },
        PlanAlgo::Fixed(algo),
    )?;
    ensure!(
        plan.workspace == 0,
        "qualified FP32 projection requires {} workspace bytes",
        plan.workspace
    );
    Ok(plan)
}

// All three pointers refer to live packed FP32 matrices on the handle's stream.
pub(crate) unsafe fn classic(
    blas: &CudaBlas,
    shape: LinearShape,
    [w, x, y]: [u64; 3],
    algo: bs::cublasGemmAlgo_t,
) -> Result<()> {
    let (n, m, k) = (shape.output as i32, shape.rows as i32, shape.input as i32);
    let (alpha, beta) = (1f32, 0f32);
    unsafe {
        bs::cublasGemmEx(
            *blas.handle(),
            bs::cublasOperation_t::CUBLAS_OP_T,
            bs::cublasOperation_t::CUBLAS_OP_N,
            n,
            m,
            k,
            (&raw const alpha).cast(),
            w as _,
            bs::cudaDataType_t::CUDA_R_32F,
            k,
            x as _,
            bs::cudaDataType_t::CUDA_R_32F,
            k,
            (&raw const beta).cast(),
            y as _,
            bs::cudaDataType_t::CUDA_R_32F,
            n,
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            algo,
        )
        .result()?;
    }
    Ok(())
}

unsafe fn launch(
    handle: &Handle,
    plan: &Plan,
    stream: &Arc<CudaStream>,
    [w, x, y]: [u64; 3],
) -> Result<()> {
    let (alpha, beta) = (1f32, 0f32);
    unsafe {
        lt::matmul(
            handle.0,
            plan.desc,
            (&raw const alpha).cast(),
            (&raw const beta).cast(),
            w as _,
            plan.a,
            x as _,
            plan.b,
            y as _,
            plan.c,
            y as _,
            plan.c,
            plan.algo.as_ref().context("missing FP32 Lt algorithm")?,
            std::ptr::null_mut(),
            0,
            stream.cu_stream() as _,
        )?;
    }
    Ok(())
}

fn checked_plan(handle: &Handle, tuple: LtAlgorithm) -> Result<Plan> {
    use sys::cublasLtMatmulAlgoCapAttributes_t as Cap;
    let algo = dense::restore_dense_algo(handle.0, FP32, tuple)?;
    let flags = dense::capability::<u64>(&algo, Cap::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS)?;
    ensure!(
        flags & 0x00ff_ff00 == 0x0008_0200,
        "FP32 projection input or accumulation precision flags {flags:#x}"
    );
    for attr in [
        Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES,
        Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
        Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES,
        Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES,
    ] {
        ensure!(
            dense::capability::<u32>(&algo, attr)? <= 256,
            "FP32 projection needs alignment above 256 bytes"
        );
    }
    fixed(handle, algo, UP.rows)
}

fn check_chunks(
    handle: &Handle,
    plan: &Plan,
    stream: &Arc<CudaStream>,
    weight: &CudaSlice<f32>,
    input: &CudaSlice<f32>,
    output: &mut CudaSlice<f32>,
) -> Result<()> {
    let read = |rows, offset, p: &Plan, out: &mut CudaSlice<f32>| -> Result<Vec<f32>> {
        let (w, _w) = weight.device_ptr(stream);
        let x = input.slice(offset * UP.input..(offset + rows) * UP.input);
        let (x, _x) = x.device_ptr(stream);
        let (y, write) = out.device_ptr_mut(stream);
        unsafe {
            launch(handle, p, stream, [w, x, y])?;
        }
        drop(write);
        Ok(stream.clone_dtoh(&out.slice(..rows * UP.output))?)
    };
    let full = read(64, 0, plan, output)?;
    ensure!(
        full.iter().all(|v| v.is_finite()) && full.iter().any(|&v| v != 0.),
        "FP32 qualification produced a nonfinite or empty signal"
    );
    let matches = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    ensure!(
        matches(&full, &read(64, 0, plan, output)?),
        "FP32 projection repeat differs"
    );
    let algo = plan.algo.context("missing FP32 chunk algorithm")?;
    for unit in [14, 16] {
        let chunk = fixed(handle, algo, unit)?;
        for i in 0..4 {
            let at = i * unit;
            ensure!(
                matches(
                    &full[at * UP.output..(at + unit) * UP.output],
                    &read(unit, at, &chunk, output)?
                ),
                "FP32 projection chunk differs at row {at}"
            );
        }
    }
    Ok(())
}

impl Fp32Projection {
    pub(crate) fn matches(shape: LinearShape) -> bool {
        shape == UP
    }

    pub(crate) fn bind<'a>(
        device: &Device,
        blas: &CudaBlas,
        weights: impl Iterator<Item = &'a CudaSlice<f32>>,
        model: &Path,
        runtime: Option<&Path>,
    ) -> Result<Option<Self>> {
        let sm = super::cubin::capability(&device.ctx)?;
        let version = device.key.cublaslt_version;
        let qualified = qualified(sm, version);
        if qualified.is_empty() {
            eprintln!(
                "{}",
                serde_json::json!({"fp32_projection":{"shape":UP,"sm":sm,"cublaslt":version,"binding":"classic_ALGO0","reason":"no_qualified_candidate","other_lane_shapes":"classic_ALGO0"}})
            );
            return Ok(None);
        }
        let weights: Vec<_> = weights.collect();
        let stream = &device.stream;
        ensure!(
            !weights.is_empty() && weights.iter().all(|w| w.len() == UP.input * UP.output),
            "FP32 projection weight geometry differs"
        );
        let handle = Handle(lt::create_handle()?);
        let mut plans = qualified
            .iter()
            .map(|&algo| checked_plan(&handle, algo))
            .collect::<Result<Vec<_>>>()?;
        let input = stream.clone_dtod(&weights[0].slice(..UP.rows * UP.input))?;
        let mut output = stream.alloc_zeros::<f32>(UP.rows * UP.output)?;
        for plan in &plans {
            check_chunks(&handle, plan, stream, weights[0], &input, &mut output)?;
        }
        let desc = serde_json::json!({"key":device.key,"sm":sm,"sms":device.info.sms,"shape":UP,"contract":"packed_TN_FP32_compute32F_alpha1_beta0","incumbent":"classic_ALGO0","alignment":256,"workspace":0,"qualified":qualified});
        let directory = crate::RunOptions::resolve_runtime_dir(runtime)?;
        let model = model.canonicalize()?;
        let directory = super::super::closure::runtime_dir(
            &directory,
            model.parent().context("missing .nemo parent")?,
            true,
        )?;
        let (choice, filled) = dense::cached_selection(
            &directory,
            "dense-fp32-v1",
            &desc,
            || {
                let (x, _x) = input.device_ptr(stream);
                let (y, _y) = output.device_ptr_mut(stream);
                let times = dense::trial_medians(stream, 1 + plans.len(), |round, i| {
                    // Both arms visit the same weights in different cyclic orders.
                    let samples = dense::TRIAL_SAMPLES;
                    let bank = (round + i * (samples / 2)) % samples;
                    let w = weights[bank * weights.len() / samples];
                    let (w, _w) = w.device_ptr(stream);
                    unsafe {
                        if i == 0 {
                            classic(blas, UP, [w, x, y], bs::cublasGemmAlgo_t::CUBLAS_GEMM_ALGO0)
                        } else {
                            launch(&handle, &plans[i - 1], stream, [w, x, y])
                        }
                    }
                })?;
                let medians_ms: Vec<_> = std::iter::once(None)
                    .chain(qualified.iter().copied().map(Some))
                    .zip(times)
                    .collect();
                let (index, _) = dense::measured_winner(&medians_ms)?;
                Ok(Selection {
                    algorithm: medians_ms[index].0,
                    descriptor: desc.clone(),
                    medians_ms,
                })
            },
            |entry: &Selection| {
                ensure!(
                    entry.descriptor == desc,
                    "FP32 dense cache descriptor differs"
                );
                ensure!(
                    entry
                        .medians_ms
                        .iter()
                        .map(|r| r.0)
                        .eq(std::iter::once(None).chain(qualified.iter().copied().map(Some))),
                    "FP32 dense cache qualified algorithms differ"
                );
                let (i, _) = dense::measured_winner(&entry.medians_ms)?;
                ensure!(
                    entry.medians_ms[i].0 == entry.algorithm,
                    "FP32 dense cache winner differs"
                );
                Ok(())
            },
        )?;
        let binding = choice.algorithm.map_or_else(
            || serde_json::json!("classic_ALGO0"),
            |a| serde_json::json!(a),
        );
        let reason = if choice.algorithm.is_some() {
            "qualified_challenger_met_margin"
        } else {
            "incumbent_within_margin"
        };
        eprintln!(
            "{}",
            serde_json::json!({"fp32_projection":{"shape":UP,"sm":sm,"cublaslt":version,"binding":binding,"reason":reason,"cache_fill":filled,"other_lane_shapes":"classic_ALGO0"}})
        );
        let Some(winner) = choice.algorithm else {
            return Ok(None);
        };
        let index = qualified
            .iter()
            .position(|&id| id == winner)
            .context("selected FP32 algorithm was not qualified")?;
        Ok(Some(Self {
            plan: plans.swap_remove(index),
            handle,
        }))
    }
    // Pointers are packed matrices of the qualified shape, on the bound stream.
    pub(crate) unsafe fn run(&self, stream: &Arc<CudaStream>, ptrs: [u64; 3]) -> Result<()> {
        ensure!(
            ptrs.iter().all(|ptr| ptr.is_multiple_of(256)),
            "FP32 projection pointer alignment below 256 bytes"
        );
        unsafe { launch(&self.handle, &self.plan, stream, ptrs) }
    }
}

#[test]
fn fp32_up_requires_the_qualified_device_and_library() {
    assert!(qualified(89, 130401).is_empty());
    assert!(qualified(89, 130800).is_empty());
    assert!(qualified(121, 130401).is_empty());
    let candidates = qualified(121, 130800);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].id, 16);
    assert_eq!(candidates[0].split_k, 1);
    assert!(Fp32Projection::matches(UP));
    assert!(!Fp32Projection::matches(LinearShape { rows: 56, ..UP }));
    assert!(!Fp32Projection::matches(LinearShape {
        rows: 64,
        input: 4096,
        output: 1024
    }));
}
