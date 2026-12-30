//! mHC hyper-connection mixing op: per-row mixer coefficients, the sinkhorn
//! combination matrix, the stream collapse and the residual update
//! (kernels/mhc/mhc.cu). Numerics per the DeepSeek-V4.1-Flash and GLM-5.3 model
//! definitions (publisher inference/model.py Block; modeling_glm5_next.py)
//! and mHC: Manifold-Constrained Hyper-Connections (arXiv 2512.24880); the
//! split/sinkhorn semantics are pinned by the black-box publisher fixtures.
pub mod hc;
#[cfg(feature = "cuda")]
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::dense_layout;
use crate::backend::gpu::contracts::no_overlap;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

/// Threads per mHC block.
const MHC_THREADS: u32 = 256;
/// Dynamic shared bytes one block may request below the 48 KB limit.
const MHC_SHARED_LIMIT: u64 = 48 * 1024 - 1024;

/// Rounding of the mHC update coefficients.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HcRounding {
    /// FP32 coefficients, FP32 accumulation, one BF16 rounding at the output.
    Fp32,
    /// FP32 residual sum, then FP32 post product addition and BF16 output.
    Fp32ResidualSum,
    /// 50e35cc0:1335-1337,1346-1348: post and comb rounded to BF16, BF16
    /// product, comb^T@residual with FP32 accumulation and one BF16 round,
    /// BF16 add.
    PostCombBf16,
}

impl HcRounding {
    /// Kernel argument of the update rounding mode.
    pub fn kernel_arg(self) -> i32 {
        match self {
            HcRounding::Fp32 | HcRounding::Fp32ResidualSum => 0,
            HcRounding::PostCombBf16 => 1,
        }
    }
}

/// Orientation of the combination-matrix application in the update.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HcCombOrientation {
    /// `out[j] = post[j]*x + sum_k comb[j,k]*residual[k]`: the stored row index
    /// selects the residual copy.
    Plain,
    /// `out[j] = post[j]*x + sum_k comb[k,j]*residual[k]`: the stored column index
    /// selects the residual copy (model.py Block.hc_post; the same application in
    /// the GLM-5.3 definition). The coefficients stay row-major `[j, k]`.
    Transposed,
}

impl HcCombOrientation {
    /// Kernel argument of the update comb orientation.
    pub fn kernel_arg(self) -> i32 {
        match self {
            HcCombOrientation::Plain => 0,
            HcCombOrientation::Transposed => 1,
        }
    }
}

/// Storage dtype of the fn projection weights.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HcFnDtype {
    /// F32 storage (DeepSeek-V4.1).
    F32,
    /// BF16 storage (GLM-5.3) with exact FP32 register upcast before the dot.
    Bf16,
}

/// fn projection view of one dtype: `[(2+mult)*mult, mult*hidden]` row-major.
#[derive(Clone, Copy, Debug)]
pub enum HcFnW {
    F32(Tensor<f32, 2>),
    Bf16(Tensor<bf16, 2>),
}

impl HcFnW {
    pub fn shape(&self) -> [u32; 2] {
        match self {
            HcFnW::F32(t) => t.shape,
            HcFnW::Bf16(t) => t.shape,
        }
    }
}

/// Mixer parameters of one mHC sublayer instance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HcParams {
    /// Number of hyper-connection streams.
    pub mult: u32,
    /// Hidden width of one stream.
    pub hidden: u32,
    /// Sinkhorn rounds; the first row softmax is followed by iters-1 rounds.
    pub iters: u32,
    /// Sinkhorn epsilon.
    pub eps: f32,
    /// Epsilon of the unweighted stream RMS.
    pub norm_eps: f32,
}

/// Mixer weights of one mHC sublayer instance.
pub struct HcWeights {
    /// `[(2+mult)*mult, mult*hidden]` row-major, F32 or BF16 storage.
    pub fn_w: HcFnW,
    /// `[(2+mult)*mult]` f32.
    pub base: Tensor<f32, 1>,
    /// `[3]` f32.
    pub scale: Tensor<f32, 1>,
}

/// Mixer coefficients of one mHC row batch.
pub struct HcMixes<'a> {
    /// `[rows, 1+(2+mult)*mult]` F32 reciprocal RMS and dot products.
    pub partials: Option<TensorMut<f32, 2>>,
    /// `[rows, mult]` f32.
    pub pre: &'a mut TensorMut<f32, 2>,
    /// `[rows, mult]` f32.
    pub post: &'a mut TensorMut<f32, 2>,
    /// `[rows, mult, mult]` f32, rows indexed `[j=out, k=in]`.
    pub comb: &'a mut TensorMut<f32, 3>,
}

/// Update coefficients of one mHC row batch.
pub struct HcUpdate {
    /// `[rows, mult]` f32.
    pub post: Tensor<f32, 2>,
    /// `[rows, mult, mult]` f32, rows indexed `[j=out, k=in]`.
    pub comb: Tensor<f32, 3>,
    pub rounding: HcRounding,
    pub orientation: HcCombOrientation,
}

/// Mixer rows: pre, post and the combination matrix.
pub fn mix_rows(mult: u32) -> u64 {
    u64::from(mult) * u64::from(mult) + 2 * u64::from(mult)
}

/// Validate the mixer parameters against the mixer weight extents.
pub fn validate_params(
    params: &HcParams,
    fn_rows: u32,
    fn_cols: u32,
    base_len: u32,
    scale_len: u32,
) -> Result<()> {
    ensure!(params.mult >= 2, "mHC mult {} is below 2", params.mult);
    ensure!(params.iters >= 1, "mHC iters {} is below 1", params.iters);
    ensure!(
        params.eps.is_finite() && params.eps > 0.0,
        "mHC eps {} is not positive",
        params.eps
    );
    ensure!(
        params.norm_eps.is_finite() && params.norm_eps > 0.0,
        "mHC norm_eps {} is not positive",
        params.norm_eps
    );
    let rows = mix_rows(params.mult);
    let cols = u64::from(params.mult) * u64::from(params.hidden);
    ensure!(rows <= u64::from(u32::MAX), "mHC fn rows {rows} exceed u32");
    ensure!(cols <= u64::from(u32::MAX), "mHC fn cols {cols} exceed u32");
    let (rows, cols) = (rows as u32, cols as u32);
    ensure!(fn_rows == rows, "mHC fn rows {fn_rows} != expected {rows}");
    ensure!(fn_cols == cols, "mHC fn cols {fn_cols} != expected {cols}");
    ensure!(
        base_len == rows,
        "mHC base len {base_len} != expected {rows}"
    );
    ensure!(scale_len == 3, "mHC scale len {scale_len} != expected 3");
    Ok(())
}

/// Dynamic shared bytes of one `mhc_mixes` block: the staged stream row, the
/// mixer outputs and the combination matrix scratch.
fn shared_bytes(params: &HcParams) -> u64 {
    let stream = u64::from(params.mult) * u64::from(params.hidden);
    let comb = u64::from(params.mult) * u64::from(params.mult);
    stream * 2 + (mix_rows(params.mult) + comb) * 4
}

fn require_dense<T: Copy, const R: usize>(tensor: &Tensor<T, R>, name: &str) -> Result<()> {
    tensor.validate()?;
    let (stride, _) = dense_layout(tensor.shape)?;
    ensure!(
        tensor.stride == stride,
        "mHC {name} must be dense: stride {:?} != {:?}",
        tensor.stride,
        stride
    );
    Ok(())
}

pub struct MhcOps {
    #[cfg(feature = "cuda")]
    module: Arc<CudaModule>,
    mixes_f32: CudaFunction,
    mixes_bf16: CudaFunction,
    partials_bf16: CudaFunction,
    finish: CudaFunction,
    prepare_f32: CudaFunction,
    finish_f32: CudaFunction,
    sms: u32,
    collapse: [CudaFunction; 2],
    update: [CudaFunction; 2],
    fp16_fault: Fp16Fault,
}

impl MhcOps {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = cubin::module(ctx, "mhc")?;
        #[cfg(feature = "cuda")]
        let sms = u32::try_from(ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)?;
        #[cfg(feature = "rocm")]
        let sms = u32::try_from(ctx.properties.compute_units)?;
        ensure!(sms > 0, "mHC device has no compute units");
        let fp16_fault = fp16_fault(ctx, &module, "mHC")?;
        Ok(Self {
            mixes_f32: module.load_function("mhc_mixes")?,
            mixes_bf16: module.load_function("mhc_mixes_bf16")?,
            partials_bf16: module.load_function("mhc_mixes_bf16_partials")?,
            finish: module.load_function("mhc_mixes_finish")?,
            prepare_f32: module.load_function("mhc_prepare_f32")?,
            finish_f32: module.load_function("mhc_finish_f32")?,
            sms,
            collapse: [
                module.load_function("mhc_collapse")?,
                module.load_function("mhc_collapse_separate_products")?,
            ],
            update: [
                module.load_function("mhc_update")?,
                module.load_function("mhc_update_residual_sum")?,
            ],
            #[cfg(feature = "cuda")]
            module,
            fp16_fault,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn module(&self) -> &Arc<CudaModule> {
        &self.module
    }

    pub(crate) fn prepare_f32(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 3>,
        params: &HcParams,
        output: (&mut TensorMut<f32, 2>, &mut TensorMut<f32, 1>),
    ) -> Result<()> {
        let (prepared, inverse) = output;
        let rows = x.shape[0];
        let width = params
            .mult
            .checked_mul(params.hidden)
            .context("mHC width overflow")?;
        require_dense(&x, "F32 source")?;
        require_dense(&prepared.0, "F32 prepared")?;
        require_dense(&inverse.0, "F32 inverse")?;
        ensure!(
            params.mult == 4
                && x.shape == [rows, 4, params.hidden]
                && prepared.0.shape == [rows, width]
                && inverse.0.shape == [rows]
                && rows == 5
                && params.hidden.is_multiple_of(4)
                && width <= i32::MAX as u32
                && params.norm_eps.is_finite()
                && params.norm_eps > 0.0,
            "mHC F32 preparation geometry"
        );
        no_overlap(&x, &prepared.0, "source", "prepared")?;
        no_overlap(&x, &inverse.0, "source", "inverse")?;
        no_overlap(&prepared.0, &inverse.0, "prepared", "inverse")?;
        let (mult, hidden, rows) = (
            i32::try_from(params.mult)?,
            i32::try_from(params.hidden)?,
            i32::try_from(rows)?,
        );
        unsafe {
            stream
                .launch_builder(&self.prepare_f32)
                .arg(&x.ptr)
                .arg(&prepared.0.ptr)
                .arg(&inverse.0.ptr)
                .arg(&mult)
                .arg(&hidden)
                .arg(&params.norm_eps)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (MHC_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub(crate) fn finish_f32(
        &self,
        stream: &Arc<CudaStream>,
        weights: &HcWeights,
        params: &HcParams,
        output: HcMixes<'_>,
    ) -> Result<()> {
        let HcMixes {
            partials,
            pre,
            post,
            comb,
        } = output;
        let partials = partials.context("mHC F32 partials missing")?;
        let rows = pre.0.shape[0];
        require_dense(&partials.0, "F32 partials")?;
        require_dense(&pre.0, "F32 pre")?;
        require_dense(&post.0, "F32 post")?;
        require_dense(&comb.0, "F32 comb")?;
        require_dense(&weights.base, "F32 base")?;
        require_dense(&weights.scale, "F32 scale")?;
        ensure!(
            params.mult == 4
                && rows > 0
                && params.iters > 0
                && params.eps.is_finite()
                && params.eps > 0.0
                && partials.0.shape == [rows, 25]
                && pre.0.shape == [rows, 4]
                && post.0.shape == [rows, 4]
                && comb.0.shape == [rows, 4, 4]
                && weights.base.shape == [24]
                && weights.scale.shape == [3],
            "mHC F32 finish geometry"
        );
        for out in [&pre.0, &post.0] {
            no_overlap(out, &partials.0, "output", "partials")?;
            no_overlap(out, &weights.base, "output", "base")?;
            no_overlap(out, &weights.scale, "output", "scale")?;
            no_overlap(out, &comb.0, "output", "comb")?;
        }
        no_overlap(&pre.0, &post.0, "pre", "post")?;
        no_overlap(&comb.0, &partials.0, "comb", "partials")?;
        no_overlap(&comb.0, &weights.base, "comb", "base")?;
        no_overlap(&comb.0, &weights.scale, "comb", "scale")?;
        let (mult, iters, rows) = (4i32, i32::try_from(params.iters)?, i32::try_from(rows)?);
        unsafe {
            stream
                .launch_builder(&self.finish_f32)
                .arg(&partials.0.ptr)
                .arg(&weights.base.ptr)
                .arg(&weights.scale.ptr)
                .arg(&mult)
                .arg(&iters)
                .arg(&params.eps)
                .arg(&pre.0.ptr)
                .arg(&post.0.ptr)
                .arg(&comb.0.ptr)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    /// Mixer coefficients of every row: pre, post and the combination matrix.
    /// The fn storage dtype of `weights` selects the kernel entry.
    pub fn mixes(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 3>,
        weights: &HcWeights,
        params: &HcParams,
        out: HcMixes<'_>,
    ) -> Result<()> {
        let HcMixes {
            partials,
            pre,
            post,
            comb,
        } = out;
        let [fn_rows, fn_cols] = weights.fn_w.shape();
        validate_params(
            params,
            fn_rows,
            fn_cols,
            weights.base.shape[0],
            weights.scale.shape[0],
        )?;
        let rows = x.shape[0];
        require_dense(&x, "stream")?;
        match &weights.fn_w {
            HcFnW::F32(t) => require_dense(t, "fn f32")?,
            HcFnW::Bf16(t) => require_dense(t, "fn bf16")?,
        }
        require_dense(&weights.base, "base")?;
        require_dense(&weights.scale, "scale")?;
        require_dense(&pre.0, "pre")?;
        require_dense(&post.0, "post")?;
        require_dense(&comb.0, "comb")?;
        ensure!(
            x.shape == [rows, params.mult, params.hidden],
            "mHC stream shape {:?} != expected [{rows}, {}, {}]",
            x.shape,
            params.mult,
            params.hidden
        );
        ensure!(
            pre.0.shape == [rows, params.mult],
            "mHC pre shape {:?} != expected [{rows}, {}]",
            pre.0.shape,
            params.mult
        );
        ensure!(
            post.0.shape == [rows, params.mult],
            "mHC post shape {:?} != expected [{rows}, {}]",
            post.0.shape,
            params.mult
        );
        ensure!(
            comb.0.shape == [rows, params.mult, params.mult],
            "mHC comb shape {:?} != expected [{rows}, {}, {}]",
            comb.0.shape,
            params.mult,
            params.mult
        );
        ensure!(
            params.hidden.is_multiple_of(8),
            "mHC hidden width {} must be a multiple of 8 for the staged stream row",
            params.hidden
        );
        let shared = shared_bytes(params);
        ensure!(
            shared <= MHC_SHARED_LIMIT,
            "mHC shared staging {shared} B exceeds the {MHC_SHARED_LIMIT} B limit (mult {}, hidden {})",
            params.mult,
            params.hidden
        );
        no_overlap(&x, &pre.0, "stream", "pre")?;
        no_overlap(&x, &post.0, "stream", "post")?;
        no_overlap(&x, &comb.0, "stream", "comb")?;
        match &weights.fn_w {
            HcFnW::F32(t) => {
                no_overlap(t, &pre.0, "fn f32", "pre")?;
                no_overlap(t, &post.0, "fn f32", "post")?;
                no_overlap(t, &comb.0, "fn f32", "comb")?;
            }
            HcFnW::Bf16(t) => {
                no_overlap(t, &pre.0, "fn bf16", "pre")?;
                no_overlap(t, &post.0, "fn bf16", "post")?;
                no_overlap(t, &comb.0, "fn bf16", "comb")?;
            }
        }
        no_overlap(&weights.base, &pre.0, "base", "pre")?;
        no_overlap(&weights.base, &post.0, "base", "post")?;
        no_overlap(&weights.base, &comb.0, "base", "comb")?;
        no_overlap(&weights.scale, &pre.0, "scale", "pre")?;
        no_overlap(&weights.scale, &post.0, "scale", "post")?;
        no_overlap(&weights.scale, &comb.0, "scale", "comb")?;
        no_overlap(&pre.0, &post.0, "pre", "post")?;
        no_overlap(&pre.0, &comb.0, "pre", "comb")?;
        no_overlap(&post.0, &comb.0, "post", "comb")?;
        if let Some(partials) = partials
            && rows < self.sms
        {
            return self.mixes_split(
                stream,
                x,
                weights,
                params,
                HcMixes {
                    partials: Some(partials),
                    pre,
                    post,
                    comb,
                },
            );
        }
        let (rows, mult, hidden) = (
            i32::try_from(rows)?,
            params.mult as i32,
            params.hidden as i32,
        );
        let (entry, fn_ptr) = match &weights.fn_w {
            HcFnW::F32(t) => (&self.mixes_f32, t.ptr),
            HcFnW::Bf16(t) => (&self.mixes_bf16, t.ptr),
        };
        unsafe {
            stream
                .launch_builder(entry)
                .arg(&x.ptr)
                .arg(&fn_ptr)
                .arg(&weights.base.ptr)
                .arg(&weights.scale.ptr)
                .arg(&mult)
                .arg(&hidden)
                .arg(&(params.iters as i32))
                .arg(&params.eps)
                .arg(&params.norm_eps)
                .arg(&pre.0.ptr)
                .arg(&post.0.ptr)
                .arg(&comb.0.ptr)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (MHC_THREADS, 1, 1),
                    shared_mem_bytes: shared as u32,
                })?;
        }
        Ok(())
    }

    fn mixes_split(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 3>,
        weights: &HcWeights,
        params: &HcParams,
        out: HcMixes<'_>,
    ) -> Result<()> {
        let HcMixes {
            partials,
            pre,
            post,
            comb,
        } = out;
        let partials = partials.context("split workspace is not bound")?;
        let HcFnW::Bf16(fn_w) = weights.fn_w else {
            anyhow::bail!("split mHC requires BF16 fn weights");
        };
        let rows = x.shape[0];
        let width = mix_rows(params.mult) as u32 + 1;
        require_dense(&partials.0, "partials")?;
        ensure!(
            partials.0.shape == [rows, width],
            "mHC partial workspace shape"
        );
        no_overlap(&partials.0, &x, "partials", "stream")?;
        no_overlap(&partials.0, &fn_w, "partials", "fn")?;
        no_overlap(&partials.0, &weights.base, "partials", "base")?;
        no_overlap(&partials.0, &weights.scale, "partials", "scale")?;
        no_overlap(&partials.0, &pre.0, "partials", "pre")?;
        no_overlap(&partials.0, &post.0, "partials", "post")?;
        no_overlap(&partials.0, &comb.0, "partials", "comb")?;
        let (rows, mult, hidden) = (
            i32::try_from(rows)?,
            params.mult as i32,
            params.hidden as i32,
        );
        unsafe {
            stream
                .launch_builder(&self.partials_bf16)
                .arg(&x.ptr)
                .arg(&fn_w.ptr)
                .arg(&mult)
                .arg(&hidden)
                .arg(&params.norm_eps)
                .arg(&partials.0.ptr)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, width, 1),
                    block_dim: (MHC_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.finish)
                .arg(&partials.0.ptr)
                .arg(&weights.base.ptr)
                .arg(&weights.scale.ptr)
                .arg(&mult)
                .arg(&(params.iters as i32))
                .arg(&params.eps)
                .arg(&pre.0.ptr)
                .arg(&post.0.ptr)
                .arg(&comb.0.ptr)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (MHC_THREADS, 1, 1),
                    shared_mem_bytes: ((mix_rows(params.mult) + u64::from(params.mult).pow(2)) * 4)
                        as u32,
                })?;
        }
        Ok(())
    }

    /// Collapse of the staged stream row with the pre coefficients.
    pub fn collapse(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 3>,
        pre: Tensor<f32, 2>,
        out: &mut TensorMut<bf16, 2>,
        separate_products: bool,
    ) -> Result<()> {
        let rows = x.shape[0];
        let (mult, hidden) = (x.shape[1], x.shape[2]);
        require_dense(&x, "stream")?;
        require_dense(&pre, "pre")?;
        require_dense(&out.0, "collapse")?;
        ensure!(
            pre.shape == [rows, mult],
            "mHC pre shape {:?} != expected [{rows}, {mult}]",
            pre.shape
        );
        ensure!(
            out.0.shape == [rows, hidden],
            "mHC collapse shape {:?} != expected [{rows}, {hidden}]",
            out.0.shape
        );
        no_overlap(&x, &out.0, "stream", "collapse")?;
        no_overlap(&pre, &out.0, "pre", "collapse")?;
        let (rows, mult, hidden) = (i32::try_from(rows)?, mult as i32, hidden as i32);
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.collapse[usize::from(separate_products)])
                .arg(&x.ptr)
                .arg(&pre.ptr)
                .arg(&mult)
                .arg(&hidden)
                .arg(&out.0.ptr)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (MHC_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    }

    /// Residual update of every row.
    pub fn update(
        &self,
        stream: &Arc<CudaStream>,
        sublayer_out: Tensor<bf16, 2>,
        residual: Tensor<bf16, 3>,
        coefficients: HcUpdate,
        out: &mut TensorMut<bf16, 3>,
    ) -> Result<()> {
        let HcUpdate {
            post,
            comb,
            rounding,
            orientation,
        } = coefficients;
        let rows = sublayer_out.shape[0];
        let hidden = sublayer_out.shape[1];
        let mult = post.shape[1];
        require_dense(&sublayer_out, "sublayer_out")?;
        require_dense(&residual, "residual")?;
        require_dense(&post, "post")?;
        require_dense(&comb, "comb")?;
        require_dense(&out.0, "update")?;
        ensure!(
            residual.shape == [rows, mult, hidden],
            "mHC residual shape {:?} != expected [{rows}, {mult}, {hidden}]",
            residual.shape
        );
        ensure!(
            post.shape == [rows, mult],
            "mHC post shape {:?} != expected [{rows}, {mult}]",
            post.shape
        );
        ensure!(
            comb.shape == [rows, mult, mult],
            "mHC comb shape {:?} != expected [{rows}, {mult}, {mult}]",
            comb.shape
        );
        ensure!(
            out.0.shape == [rows, mult, hidden],
            "mHC update shape {:?} != expected [{rows}, {mult}, {hidden}]",
            out.0.shape
        );
        no_overlap(&sublayer_out, &out.0, "sublayer_out", "update")?;
        let residual_ptr = if residual.ptr == out.0.ptr
            && mult == 4
            && rounding == HcRounding::Fp32
            && orientation == HcCombOrientation::Plain
        {
            0
        } else {
            no_overlap(&residual, &out.0, "residual", "update")?;
            residual.ptr
        };
        no_overlap(&post, &out.0, "post", "update")?;
        no_overlap(&comb, &out.0, "comb", "update")?;
        let (rows, mult, hidden) = (i32::try_from(rows)?, mult as i32, hidden as i32);
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.update[usize::from(rounding == HcRounding::Fp32ResidualSum)])
                .arg(&sublayer_out.ptr)
                .arg(&residual_ptr)
                .arg(&post.ptr)
                .arg(&comb.ptr)
                .arg(&mult)
                .arg(&hidden)
                .arg(&rounding.kernel_arg())
                .arg(&orientation.kernel_arg())
                .arg(&out.0.ptr)
                .arg(&rows)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (MHC_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
