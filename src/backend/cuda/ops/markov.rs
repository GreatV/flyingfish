#[cfg(feature = "cuda")]
pub(in crate::backend::cuda) mod calibrate;
use crate::backend::Top4;
use crate::backend::cuda::Device;
use crate::backend::cuda::cubin;
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(i32)]
pub enum ScoreRounding {
    Bf16 = 0,
    F32 = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MarkovShape {
    pub rows: usize,
    pub vocab: usize,
    pub rank: usize,
    pub rounding: ScoreRounding,
}

impl MarkovShape {
    pub(in crate::backend::cuda) fn validate(self) -> Result<()> {
        ensure!(
            (1..=64).contains(&self.rows),
            "Markov block rows outside1..64"
        );
        ensure!(
            self.vocab >= 4 && self.vocab <= i32::MAX as usize,
            "Markov vocabulary outside kernel range"
        );
        ensure!(self.rank == 256, "Markov rank must be256");
        ensure!(
            self.rows.checked_mul(self.vocab).is_some()
                && self.vocab.checked_mul(self.rank).is_some(),
            "Markov shape overflow"
        );
        Ok(())
    }

    pub(in crate::backend::cuda) fn tiles(self) -> usize {
        self.vocab.div_ceil(256)
    }
}

pub struct Markov {
    stream: Arc<CudaStream>,
    first: Vec<CudaFunction>,
    second: CudaFunction,
    fp16_fault: crate::backend::cuda::ops::common::Fp16Fault,
    tokens: CudaSlice<u32>,
    rows: CudaSlice<i32>,
    partial_top: CudaSlice<f32>,
    partial_lse: CudaSlice<f32>,
    output: CudaSlice<u32>,
    shape: MarkovShape,
}

impl Markov {
    pub fn new(
        d: &Device,
        ops: &crate::backend::cuda::ops::common::Ops,
        dir: &std::path::Path,
        closure: &crate::backend::cuda::calibrate::closure::Closure,
        shape: MarkovShape,
    ) -> Result<Self> {
        shape.validate()?;
        let module = cubin::module(&d.ctx, "markov")?;
        let s = &d.stream;
        ensure!(
            d.info.shared_bytes >= 32768,
            "Markov v2 kernels require 32768 bytes static shared memory"
        );
        #[cfg(feature = "cuda")]
        let calibration =
            crate::backend::cuda::ops::markov::calibrate::load(d, ops, dir, closure, shape)?;
        #[cfg(feature = "cuda")]
        let (p1, p8) = (calibration.choice(1)?, calibration.choice(8)?);
        #[cfg(feature = "cuda")]
        let first = [p1.symbol(1), p8.symbol(8), "markov2_top4_phase1_p64"]
            .iter()
            .map(|name| module.load_function(name))
            .collect::<std::result::Result<_, _>>()?;
        #[cfg(feature = "cuda")]
        eprintln!(
            "{}",
            serde_json::json!({"markov_phase1_selection":{
                "p1": p1,
                "p8": p8,
                "p64": "markov2_top4_phase1_p64",
                "cached": calibration.cached(),
                "path": calibration.path()}})
        );
        #[cfg(feature = "rocm")]
        let first = {
            let _ = (ops, dir);
            d.ctx.require_wmma()?;
            closure.bind_fixed()?;
            let functions = [1, 8, 64]
                .into_iter()
                .map(|p| module.load_function(&format!("markov2_top4_phase1_p{p}")))
                .collect::<Result<Vec<_>>>()?;
            for function in &functions {
                ensure!(
                    function.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)? > 0,
                    "HIP Markov has zero occupancy"
                );
            }
            functions
        };
        Ok(Self {
            stream: s.clone(),
            first,
            second: module.load_function("markov2_top4_phase2")?,
            fp16_fault: crate::backend::cuda::ops::common::fp16_fault(&d.ctx, &module, "Markov")?,
            tokens: s.alloc_zeros(64)?,
            rows: s.alloc_zeros(64)?,
            partial_top: s.alloc_zeros(shape.tiles() * 64 * 8)?,
            partial_lse: s.alloc_zeros(shape.tiles() * 64 * 2)?,
            output: s.alloc_zeros(64 * 9)?,
            shape,
        })
    }

    pub fn distributions_batch(
        &mut self,
        base: &CudaSlice<bf16>,
        w1: &CudaSlice<bf16>,
        w2: &CudaSlice<bf16>,
        requests: &[(u8, u32)],
    ) -> Result<Vec<Top4>> {
        check_requests(requests, self.shape)?;
        let mut result = Vec::with_capacity(requests.len());
        for chunk in requests.chunks(64) {
            result.extend(self.run(base, w1, w2, chunk)?);
        }
        Ok(result)
    }

    pub fn run(
        &mut self,
        base: &CudaSlice<bf16>,
        w1: &CudaSlice<bf16>,
        w2: &CudaSlice<bf16>,
        requests: &[(u8, u32)],
    ) -> Result<Vec<Top4>> {
        let p = requests.len();
        ensure!(p > 0 && p <= 64, "Markov batch must have1..64 requests");
        check_requests(requests, self.shape)?;
        ensure!(
            base.len() == self.shape.rows * self.shape.vocab
                && w1.len() == self.shape.vocab * self.shape.rank
                && w2.len() == self.shape.vocab * self.shape.rank,
            "Markov native weight/base layout mismatch"
        );
        let (index, pt) = if p == 1 {
            (0, 1)
        } else if p <= 8 {
            (1, 8)
        } else {
            (2, 64)
        };
        let tokens: Vec<_> = requests.iter().map(|r| r.1).collect();
        let rows: Vec<_> = requests.iter().map(|r| r.0 as i32).collect();
        let s = &self.stream;
        s.memcpy_htod(&tokens, &mut self.tokens.slice_mut(..p))?;
        s.memcpy_htod(&rows, &mut self.rows.slice_mut(..p))?;
        crate::backend::cuda::ops::common::run_fp16_fault(&self.fp16_fault, s, || unsafe {
            super::markov::phase1_launch(
                s,
                &self.first[index],
                &Phase1State {
                    base,
                    w1,
                    w2,
                    tokens: &self.tokens,
                    rows: &self.rows,
                    partial_top: &self.partial_top,
                    partial_lse: &self.partial_lse,
                    p,
                    shape: self.shape,
                },
            )?;
            let mut output = self.output.slice_mut(..p * 9);
            let (mut top, mut floats) = output.split_at_mut(p * 4);
            let (mut logp, mut lse) = floats.split_at_mut(p * 4);
            s.launch_builder(&self.second)
                .arg(&self.partial_top)
                .arg(&self.partial_lse)
                .arg(&mut top)
                .arg(&mut logp)
                .arg(&mut lse)
                .arg(&(self.shape.vocab as i32))
                .arg(&(p as i32))
                .arg(&pt)
                .launch(LaunchConfig {
                    grid_dim: (p as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })?;
        let mut output = vec![0u32; p * 9];
        s.memcpy_dtoh(&self.output.slice(..p * 9), &mut output)?;
        s.synchronize()?;
        let top4 = (0..p)
            .map(|i| Top4 {
                tokens: std::array::from_fn(|j| output[i * 4 + j]),
                logp: std::array::from_fn(|j| f32::from_bits(output[p * 4 + i * 4 + j])),
                lse: f32::from_bits(output[p * 8 + i]),
                vocab: self.shape.vocab,
            })
            .collect::<Vec<_>>();
        for (i, top) in top4.iter().enumerate() {
            drop(top.distribution().with_context(|| {
                format!(
                    "Markov normalization request {:?}: top={:?} logp={:?} lse={} mass={}",
                    requests[i],
                    top.tokens,
                    top.logp,
                    top.lse,
                    top.logp.iter().map(|&v| (v as f64).exp()).sum::<f64>()
                )
            })?);
        }
        Ok(top4)
    }
}

pub(in crate::backend::cuda) struct Phase1State<'a> {
    pub base: &'a CudaSlice<bf16>,
    pub w1: &'a CudaSlice<bf16>,
    pub w2: &'a CudaSlice<bf16>,
    pub tokens: &'a CudaSlice<u32>,
    pub rows: &'a CudaSlice<i32>,
    pub partial_top: &'a CudaSlice<f32>,
    pub partial_lse: &'a CudaSlice<f32>,
    pub p: usize,
    pub shape: MarkovShape,
}

pub(in crate::backend::cuda) unsafe fn phase1_launch(
    s: &Arc<CudaStream>,
    function: &CudaFunction,
    state: &Phase1State<'_>,
) -> Result<()> {
    unsafe {
        s.launch_builder(function)
            .arg(state.base)
            .arg(state.w1)
            .arg(state.w2)
            .arg(state.tokens)
            .arg(state.rows)
            .arg(state.partial_top)
            .arg(state.partial_lse)
            .arg(&(state.shape.vocab as i32))
            .arg(&(state.shape.rank as i32))
            .arg(&(state.p as i32))
            .arg(&(state.shape.rounding as i32))
            .launch(LaunchConfig {
                grid_dim: (state.shape.tiles() as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(in crate::backend::cuda) fn phase1_bits(
    s: &Arc<CudaStream>,
    function: &CudaFunction,
    state: &Phase1State<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let live = state.shape.tiles() * state.p;
    ensure!(
        state.partial_top.len() == live * 8 && state.partial_lse.len() == live * 2,
        "Markov calibration output extent at P={}",
        state.p
    );
    unsafe {
        phase1_launch(s, function, state)?;
    }
    s.synchronize()?;
    let top = s.clone_dtoh(state.partial_top)?;
    let lse = s.clone_dtoh(state.partial_lse)?;
    validate_phase1_words(state.shape, state.p, &top, &lse)?;
    Ok((top, lse))
}

#[cfg(feature = "cuda")]
pub(in crate::backend::cuda) fn validate_phase1_words(
    shape: MarkovShape,
    p: usize,
    top: &[f32],
    lse: &[f32],
) -> Result<()> {
    let live = shape.tiles() * p;
    ensure!(
        p > 0 && top.len() == live * 8 && lse.len() == live * 2,
        "Markov partial shape mismatch"
    );
    for (row, (pairs, ml)) in top
        .as_chunks::<8>()
        .0
        .iter()
        .zip(lse.as_chunks::<2>().0)
        .enumerate()
    {
        let start = (row / p) * 256;
        let end = (start + 256).min(shape.vocab);
        ensure!(
            ml[0].is_finite() && ml[1].is_finite() && ml[1] > 0.0,
            "Markov unwritten or invalid LSE at row {row}"
        );
        for (rank, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
            let id = pair[1].to_bits();
            let valid = if rank < end - start {
                pair[0].is_finite() && (start..end).contains(&(id as usize))
            } else {
                pair[0] == f32::NEG_INFINITY && id == u32::MAX
            };
            ensure!(
                valid,
                "Markov unwritten or invalid top-4 at row {row}, rank {rank}"
            );
        }
    }
    Ok(())
}

fn check_requests(requests: &[(u8, u32)], shape: MarkovShape) -> Result<()> {
    ensure!(
        requests
            .iter()
            .all(|&(row, token)| usize::from(row) < shape.rows && (token as usize) < shape.vocab),
        "Markov request B row/token is invalid"
    );
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests;
