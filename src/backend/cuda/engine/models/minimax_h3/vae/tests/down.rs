#[cfg(feature = "cuda")]
use super::super::*;

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) const VAE_SWIGLU_DOWN_DIM: usize =
    2048;
#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) const VAE_SWIGLU_DOWN_FFN: usize =
    8192;
#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) const VAE_SWIGLU_DOWN_GATE: usize =
    16_384;
#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) const VAE_SWIGLU_DOWN_FULL_ROWS:
    usize = 5391;
#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) const VAE_SWIGLU_DOWN_TAIL_ROWS:
    usize = 1797;

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) struct VaeDownWeights {
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) ff_in_w: Tensor<bf16, 2>,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) ff_in_b: Tensor<bf16, 1>,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) ff_out_w: Tensor<bf16, 2>,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) ff_out_b: Tensor<bf16, 1>,
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) struct VaeDownGate {
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) kernel_max_ulp: u32,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) kernel_ulp_gt1: usize,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) cublas_max_ulp: u32,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) cublas_ulp_gt1: usize,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) nonfinite: usize,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) control_diffs: Option<usize>,
}

#[cfg(all(feature = "cuda", test))]
// 2026-12-03: max_bf16_ulp <= 1 against the FP64 dot. Heuristic-0 cuBLASLt K order is not bit-stable across sm89.
const VAE_DOWN_FP64_MAX_BF16_ULP: u32 = 1;
#[cfg(all(feature = "cuda", test))]
// 2026-12-03: max_fp16_ulp <= 1 against the FP64 dot of the mode-3 fp16 values.
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) const VAE_DOWN_FP64_MAX_FP16_ULP:
    u32 = 1;

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_down_pattern(
    i: usize,
) -> bf16 {
    bf16::from_f32((((i.wrapping_mul(17).wrapping_add(5)) % 257) as i32 - 128) as f32 / 32.0)
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_down_matrix(
    s: &Arc<CudaStream>,
    buffer: &CudaSlice<bf16>,
    rows: usize,
    cols: usize,
) -> Result<Tensor<bf16, 2>> {
    view(
        buffer,
        s,
        0,
        [u32::try_from(rows)?, u32::try_from(cols)?],
        [u64::try_from(cols)?, 1],
    )
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_diff_count(
    s: &Arc<CudaStream>,
    y_ref: &CudaSlice<bf16>,
    y_got: &CudaSlice<bf16>,
) -> Result<(usize, usize)> {
    let left = s.clone_dtoh(y_ref)?;
    let right = s.clone_dtoh(y_got)?;
    ensure!(left.len() == right.len(), "vae_swiglu_down output length");
    let mut diffs = 0usize;
    let mut nonfinite = 0usize;
    for (a, b) in left.iter().zip(&right) {
        if !a.is_finite() || !b.is_finite() {
            nonfinite += 1;
        }
        if a.to_bits() != b.to_bits() {
            diffs += 1;
        }
    }
    Ok((diffs, nonfinite))
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_bf16_f64(h: bf16) -> f64 {
    f64::from(f32::from_bits(u32::from(h.to_bits()) << 16))
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_down_nearest_bf16(
    x: f64,
) -> u16 {
    bf16::from_f64(x).to_bits()
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_down_bf16_ulp_between(
    a: u16,
    b: u16,
) -> u32 {
    fn ord(h: u16) -> i32 {
        let mag = (h & 0x7fff) as i32;
        if (h & 0x8000) != 0 { -mag } else { mag }
    }
    ord(a).abs_diff(ord(b))
}

#[cfg(all(feature = "cuda", test))]
#[derive(Clone, Copy, Default)]
struct VaeDownUlp {
    max_ulp: u32,
    ulp_gt1: usize,
    nonfinite: usize,
}

#[cfg(all(feature = "cuda", test))]
impl VaeDownUlp {
    fn observe(&mut self, got: bf16, oracle: f64) {
        if !got.is_finite() || !oracle.is_finite() {
            self.nonfinite += 1;
        }
        let ulp = vae_down_bf16_ulp_between(got.to_bits(), vae_down_nearest_bf16(oracle));
        self.max_ulp = self.max_ulp.max(ulp);
        if ulp > 1 {
            self.ulp_gt1 += 1;
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            max_ulp: self.max_ulp.max(other.max_ulp),
            ulp_gt1: self.ulp_gt1 + other.ulp_gt1,
            nonfinite: self.nonfinite + other.nonfinite,
        }
    }
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownFp64Inputs<'a> {
    gated: &'a [bf16],
    weight: &'a [bf16],
    bias: &'a [bf16],
    kernel: &'a [bf16],
    cublas: &'a [bf16],
    rows: usize,
    n: usize,
    k: usize,
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_fp64_rows(
    inputs: &VaeDownFp64Inputs<'_>,
    r0: usize,
    r1: usize,
) -> (VaeDownUlp, VaeDownUlp) {
    let mut kernel = VaeDownUlp::default();
    let mut cublas = VaeDownUlp::default();
    let n = inputs.n;
    let k = inputs.k;
    for row in r0..r1 {
        let act = &inputs.gated[row * k..(row + 1) * k];
        let y_kernel = &inputs.kernel[row * n..(row + 1) * n];
        let y_cublas = &inputs.cublas[row * n..(row + 1) * n];
        for col in 0..n {
            let w = &inputs.weight[col * k..(col + 1) * k];
            let mut acc = vae_down_bf16_f64(inputs.bias[col]);
            for i in 0..k {
                acc += vae_down_bf16_f64(act[i]) * vae_down_bf16_f64(w[i]);
            }
            kernel.observe(y_kernel[col], acc);
            cublas.observe(y_cublas[col], acc);
        }
    }
    (kernel, cublas)
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_fp64_pair(inputs: &VaeDownFp64Inputs<'_>) -> Result<(VaeDownUlp, VaeDownUlp)> {
    let rows = inputs.rows;
    let n = inputs.n;
    let k = inputs.k;
    ensure!(
        inputs.gated.len() == rows * k
            && inputs.weight.len() == n * k
            && inputs.bias.len() == n
            && inputs.kernel.len() == rows * n
            && inputs.cublas.len() == rows * n,
        "vae swiglu down fp64 shape"
    );
    let threads = std::thread::available_parallelism()
        .map(|count| count.get().clamp(1, 8))
        .unwrap_or(1);
    let mut parts = Vec::with_capacity(threads);
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(threads);
        for t in 0..threads {
            let r0 = rows * t / threads;
            let r1 = rows * (t + 1) / threads;
            joins.push(scope.spawn(move || vae_down_fp64_rows(inputs, r0, r1)));
        }
        for join in joins {
            parts.push(join.join().expect("vae swiglu down fp64 row"));
        }
    });
    let (kernel, cublas) = parts.into_iter().fold(
        (VaeDownUlp::default(), VaeDownUlp::default()),
        |acc, item| (acc.0.merge(item.0), acc.1.merge(item.1)),
    );
    Ok((kernel, cublas))
}

#[cfg(all(feature = "cuda", test))]
struct VaeDownOracle<'a> {
    gated: &'a CudaSlice<bf16>,
    y_kernel: &'a CudaSlice<bf16>,
    y_cublas: &'a CudaSlice<bf16>,
    weight: u64,
    bias: u64,
    rows: usize,
    n: usize,
    k: usize,
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_score_fp64(
    s: &Arc<CudaStream>,
    oracle: VaeDownOracle<'_>,
) -> Result<(VaeDownUlp, VaeDownUlp)> {
    let gated = s.clone_dtoh(oracle.gated)?;
    let kernel = s.clone_dtoh(oracle.y_kernel)?;
    let cublas = s.clone_dtoh(oracle.y_cublas)?;
    let mut weight = vec![bf16::from_bits(0); oracle.n * oracle.k];
    let mut bias = vec![bf16::from_bits(0); oracle.n];
    unsafe {
        crate::backend::cuda::engine::copy::dtoh_async(&mut weight, oracle.weight, s)?;
        crate::backend::cuda::engine::copy::dtoh_async(&mut bias, oracle.bias, s)?;
    }
    s.synchronize()?;
    let inputs = VaeDownFp64Inputs {
        gated: &gated,
        weight: &weight,
        bias: &bias,
        kernel: &kernel,
        cublas: &cublas,
        rows: oracle.rows,
        n: oracle.n,
        k: oracle.k,
    };
    let (kernel_ulp, cublas_ulp) = vae_down_fp64_pair(&inputs)?;
    let rows = oracle.rows;
    let n = oracle.n;
    let k = oracle.k;
    let kernel_max_ulp = kernel_ulp.max_ulp;
    let kernel_ulp_gt1 = kernel_ulp.ulp_gt1;
    let cublas_max_ulp = cublas_ulp.max_ulp;
    let cublas_ulp_gt1 = cublas_ulp.ulp_gt1;
    let nonfinite = kernel_ulp.nonfinite + cublas_ulp.nonfinite;
    println!(
        "H3_VAE_SWIGLU_DOWN_FP64 rows={rows} n={n} k={k} kernel_max_ulp={kernel_max_ulp} kernel_ulp_gt1={kernel_ulp_gt1} cublas_max_ulp={cublas_max_ulp} cublas_ulp_gt1={cublas_ulp_gt1} nonfinite={nonfinite}"
    );
    Ok((kernel_ulp, cublas_ulp))
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_down_accept_fp64(
    gate: &VaeDownGate,
    rows: usize,
    label: &str,
) -> Result<()> {
    let kernel_max_ulp = gate.kernel_max_ulp;
    let kernel_ulp_gt1 = gate.kernel_ulp_gt1;
    let cublas_max_ulp = gate.cublas_max_ulp;
    let cublas_ulp_gt1 = gate.cublas_ulp_gt1;
    let nonfinite = gate.nonfinite;
    ensure!(
        nonfinite == 0
            && kernel_max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP
            && kernel_ulp_gt1 == 0
            && cublas_max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP
            && cublas_ulp_gt1 == 0,
        "{label} fp64 rows={rows} kernel_max_ulp={kernel_max_ulp} kernel_ulp_gt1={kernel_ulp_gt1} cublas_max_ulp={cublas_max_ulp} cublas_ulp_gt1={cublas_ulp_gt1} nonfinite={nonfinite}"
    );
    Ok(())
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_down_sibling_gate(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    weights: &VaeDownWeights,
    rows: usize,
    control: bool,
) -> Result<VaeDownGate> {
    let dim = usize::try_from(weights.ff_out_w.shape[0])?;
    let ffn = usize::try_from(weights.ff_out_w.shape[1])?;
    let gate = ffn.checked_mul(2).context("vae swiglu down gate width")?;
    let gate_u = u32::try_from(gate)?;
    let dim_u = u32::try_from(dim)?;
    let ffn_u = u32::try_from(ffn)?;
    ensure!(dim == 1024 && ffn == 4096, "vae swiglu down sibling shape");
    ensure!(
        weights.ff_in_w.shape == [gate_u, dim_u]
            && weights.ff_in_w.stride == [dim as u64, 1]
            && weights.ff_in_b.shape == [gate_u]
            && weights.ff_in_b.stride == [1]
            && weights.ff_out_w.stride == [ffn as u64, 1]
            && weights.ff_out_b.shape == [dim_u]
            && weights.ff_out_b.stride == [1],
        "vae swiglu down sibling weight layout"
    );
    let s = Arc::clone(blas.stream());
    let x = {
        let host: Vec<bf16> = (0..rows * dim).map(vae_down_pattern).collect();
        s.clone_htod(&host)?
    };
    let gu = s.alloc_zeros::<bf16>(rows * gate)?;
    let gated = s.alloc_zeros::<bf16>(rows * ffn)?;
    let y_ref = s.alloc_zeros::<bf16>(rows * dim)?;
    let rows_u = u32::try_from(rows)?;
    blas.prepare_biased(
        rows_u,
        gate_u,
        dim_u,
        weights.ff_in_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    blas.prepare_biased(
        rows_u,
        dim_u,
        ffn_u,
        weights.ff_out_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let x_view = vae_down_matrix(&s, &x, rows, dim)?;
    let mut gu_view = TensorMut(vae_down_matrix(&s, &gu, rows, gate)?);
    blas.linear_biased(
        weights.ff_in_w,
        weights.ff_in_b,
        x_view,
        &mut gu_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = i32::try_from(rows)?;
    let ffn_i = i32::try_from(ffn)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&ffn_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(rows, ffn, gu_ptr, gated_ptr)?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, ffn)?;
    let mut y_ref_view = TensorMut(vae_down_matrix(&s, &y_ref, rows, dim)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_ref_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let (ulp, _) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_ref,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: dim,
            k: ffn,
        },
    )?;
    let mut control_diffs = None;
    if control {
        let zero_w = s.alloc_zeros::<bf16>(dim * ffn)?;
        let y_ctrl = s.alloc_zeros::<bf16>(rows * dim)?;
        let zero_view = vae_down_matrix(&s, &zero_w, dim, ffn)?;
        let gated_view = vae_down_matrix(&s, &gated, rows, ffn)?;
        let mut y_view = TensorMut(vae_down_matrix(&s, &y_ctrl, rows, dim)?);
        blas.linear_biased(
            zero_view,
            weights.ff_out_b,
            gated_view,
            &mut y_view,
            LinearBiasMode::BeforeOutputRound,
        )?;
        let (zero_diffs, control_nonfinite) = vae_down_diff_count(&s, &y_ref, &y_ctrl)?;
        ensure!(
            control_nonfinite == 0 && zero_diffs > 0,
            "vae swiglu down zero-weight control diffs={zero_diffs} nonfinite={control_nonfinite}"
        );
        println!(
            "H3_VAE_SWIGLU_DOWN_SIBLING_GATE control=zero_weight rows={rows} diffs={zero_diffs} FAIL_AS_REQUIRED"
        );
        control_diffs = Some(zero_diffs);
    }
    Ok(VaeDownGate {
        kernel_max_ulp: ulp.max_ulp,
        kernel_ulp_gt1: ulp.ulp_gt1,
        cublas_max_ulp: ulp.max_ulp,
        cublas_ulp_gt1: ulp.ulp_gt1,
        nonfinite: ulp.nonfinite,
        control_diffs,
    })
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_swiglu_down_gate(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    weights: &VaeDownWeights,
    rows: usize,
    control: bool,
) -> Result<VaeDownGate> {
    ensure!(
        weights.ff_in_w.shape == [VAE_SWIGLU_DOWN_GATE as u32, VAE_SWIGLU_DOWN_DIM as u32]
            && weights.ff_in_w.stride == [VAE_SWIGLU_DOWN_DIM as u64, 1]
            && weights.ff_in_b.shape == [VAE_SWIGLU_DOWN_GATE as u32]
            && weights.ff_in_b.stride == [1]
            && weights.ff_out_w.shape == [VAE_SWIGLU_DOWN_DIM as u32, VAE_SWIGLU_DOWN_FFN as u32]
            && weights.ff_out_w.stride == [VAE_SWIGLU_DOWN_FFN as u64, 1]
            && weights.ff_out_b.shape == [VAE_SWIGLU_DOWN_DIM as u32]
            && weights.ff_out_b.stride == [1],
        "vae_swiglu_down weight layout"
    );
    let s = Arc::clone(blas.stream());
    let x = {
        let host: Vec<bf16> = (0..rows * VAE_SWIGLU_DOWN_DIM)
            .map(vae_down_pattern)
            .collect();
        s.clone_htod(&host)?
    };
    let gu = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_GATE)?;
    let gated = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_FFN)?;
    let y_ref = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_DIM)?;
    let rows_u = u32::try_from(rows)?;
    blas.prepare_biased(
        rows_u,
        VAE_SWIGLU_DOWN_GATE as u32,
        VAE_SWIGLU_DOWN_DIM as u32,
        weights.ff_in_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    blas.prepare_biased(
        rows_u,
        VAE_SWIGLU_DOWN_DIM as u32,
        VAE_SWIGLU_DOWN_FFN as u32,
        weights.ff_out_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let x_view = vae_down_matrix(&s, &x, rows, VAE_SWIGLU_DOWN_DIM)?;
    let mut gu_view = TensorMut(vae_down_matrix(&s, &gu, rows, VAE_SWIGLU_DOWN_GATE)?);
    blas.linear_biased(
        weights.ff_in_w,
        weights.ff_in_b,
        x_view,
        &mut gu_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = i32::try_from(rows)?;
    let ffn_i = i32::try_from(VAE_SWIGLU_DOWN_FFN)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&ffn_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(
                rows,
                VAE_SWIGLU_DOWN_FFN,
                gu_ptr,
                gated_ptr,
            )?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, VAE_SWIGLU_DOWN_FFN)?;
    let mut y_ref_view = TensorMut(vae_down_matrix(&s, &y_ref, rows, VAE_SWIGLU_DOWN_DIM)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_ref_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let (ulp, _) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_ref,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: VAE_SWIGLU_DOWN_DIM,
            k: VAE_SWIGLU_DOWN_FFN,
        },
    )?;
    let mut control_diffs = None;
    if control {
        control_diffs = Some(vae_down_skip_control(blas, swiglu, weights)?);
    }
    Ok(VaeDownGate {
        kernel_max_ulp: ulp.max_ulp,
        kernel_ulp_gt1: ulp.ulp_gt1,
        cublas_max_ulp: ulp.max_ulp,
        cublas_ulp_gt1: ulp.ulp_gt1,
        nonfinite: ulp.nonfinite,
        control_diffs,
    })
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_host_pair(g: bf16, u: bf16) -> (u16, u16) {
    let gv = g.to_f32();
    let uv = u.to_f32();
    let silu = uv / (1.0 + (-uv).exp());
    if !silu.is_finite() {
        return (0, 0);
    }
    let rounded = bf16::from_f32(bf16::from_f32(silu).to_f32() * gv);
    let skipped = bf16::from_f32(silu * gv);
    (rounded.to_bits(), skipped.to_bits())
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_bf16_ulp(value: f32) -> f32 {
    let exp = ((value.abs().to_bits() >> 23) & 0xff) as i32;
    2f32.powi(exp - 134)
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_skip_ratio(
    gu_row: &[bf16],
    gated_row: &[bf16],
    y_row: &[bf16],
    weight: &[bf16],
    skipped: &mut [bf16],
) -> f32 {
    let mut changed = Vec::new();
    for k in 0..VAE_SWIGLU_DOWN_FFN {
        let (rounded, skip_bits) = vae_down_host_pair(gu_row[k], gu_row[VAE_SWIGLU_DOWN_FFN + k]);
        if rounded != skip_bits && gated_row[k].to_bits() != skip_bits {
            skipped[k] = bf16::from_bits(skip_bits);
            changed.push((k, skipped[k].to_f32() - gated_row[k].to_f32()));
        } else {
            skipped[k] = gated_row[k];
        }
    }
    if changed.is_empty() {
        return 0.0;
    }
    let mut best = 0f32;
    for (n, y) in y_row.iter().enumerate() {
        let mut delta = 0f32;
        let base = n * VAE_SWIGLU_DOWN_FFN;
        for &(k, d) in &changed {
            delta += d * weight[base + k].to_f32();
        }
        let ratio = delta.abs() / vae_down_bf16_ulp(y.to_f32()).max(f32::MIN_POSITIVE);
        if ratio > best {
            best = ratio;
        }
        if best > 8.0 {
            break;
        }
    }
    best
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_skip_pick(
    s: &Arc<CudaStream>,
    gu: &CudaSlice<bf16>,
    gated: &CudaSlice<bf16>,
    y_fused: &CudaSlice<bf16>,
    weight: &[bf16],
    rows: usize,
) -> Result<(usize, Vec<bf16>, f32)> {
    let mut best_row = 0usize;
    let mut best_skipped = vec![bf16::from_bits(0); VAE_SWIGLU_DOWN_FFN];
    let mut best_ratio = 0f32;
    for row in 0..rows.min(8) {
        let gu_row =
            s.clone_dtoh(&gu.slice(row * VAE_SWIGLU_DOWN_GATE..(row + 1) * VAE_SWIGLU_DOWN_GATE))?;
        let gated_row =
            s.clone_dtoh(&gated.slice(row * VAE_SWIGLU_DOWN_FFN..(row + 1) * VAE_SWIGLU_DOWN_FFN))?;
        let y_row = s.clone_dtoh(
            &y_fused.slice(row * VAE_SWIGLU_DOWN_DIM..(row + 1) * VAE_SWIGLU_DOWN_DIM),
        )?;
        let mut skipped = gated_row.clone();
        let ratio = vae_down_skip_ratio(&gu_row, &gated_row, &y_row, weight, &mut skipped);
        if ratio > best_ratio {
            best_ratio = ratio;
            best_row = row;
            best_skipped = skipped;
        }
        if ratio > 8.0 {
            break;
        }
    }
    ensure!(
        best_ratio > 1.0,
        "vae_swiglu_down skip-round control best_ratio {best_ratio}"
    );
    Ok((best_row, best_skipped, best_ratio))
}

#[cfg(all(feature = "cuda", test))]
fn vae_down_skip_control(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    weights: &VaeDownWeights,
) -> Result<usize> {
    let rows = 1usize;
    let s = Arc::clone(blas.stream());
    let gu_host: Vec<bf16> = (0..VAE_SWIGLU_DOWN_GATE).map(vae_down_pattern).collect();
    let gu = s.clone_htod(&gu_host)?;
    let mut gated = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_FFN)?;
    let y_ref = s.alloc_zeros::<bf16>(VAE_SWIGLU_DOWN_DIM)?;
    blas.prepare_biased(
        1,
        VAE_SWIGLU_DOWN_DIM as u32,
        VAE_SWIGLU_DOWN_FFN as u32,
        weights.ff_out_b,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = 1i32;
    let ffn_i = i32::try_from(VAE_SWIGLU_DOWN_FFN)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&ffn_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(
                rows,
                VAE_SWIGLU_DOWN_FFN,
                gu_ptr,
                gated_ptr,
            )?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, VAE_SWIGLU_DOWN_FFN)?;
    let mut y_ref_view = TensorMut(vae_down_matrix(&s, &y_ref, rows, VAE_SWIGLU_DOWN_DIM)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_ref_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let (ulp, _) = vae_down_score_fp64(
        &s,
        VaeDownOracle {
            gated: &gated,
            y_kernel: &y_ref,
            y_cublas: &y_ref,
            weight: weights.ff_out_w.ptr,
            bias: weights.ff_out_b.ptr,
            rows,
            n: VAE_SWIGLU_DOWN_DIM,
            k: VAE_SWIGLU_DOWN_FFN,
        },
    )?;
    ensure!(
        ulp.nonfinite == 0 && ulp.max_ulp <= VAE_DOWN_FP64_MAX_BF16_ULP && ulp.ulp_gt1 == 0,
        "vae_swiglu_down skip-round setup max_ulp={} ulp_gt1={} nonfinite={}",
        ulp.max_ulp,
        ulp.ulp_gt1,
        ulp.nonfinite
    );
    let mut weight = vec![bf16::from_bits(0); VAE_SWIGLU_DOWN_DIM * VAE_SWIGLU_DOWN_FFN];
    unsafe {
        crate::backend::cuda::engine::copy::dtoh_async(&mut weight, weights.ff_out_w.ptr, &s)?;
    }
    s.synchronize()?;
    let (row, skipped, best_ratio) = vae_down_skip_pick(&s, &gu, &gated, &y_ref, &weight, rows)?;
    let start = row * VAE_SWIGLU_DOWN_FFN;
    s.memcpy_htod(
        &skipped,
        &mut gated.slice_mut(start..start + VAE_SWIGLU_DOWN_FFN),
    )?;
    let y_ctrl = s.alloc_zeros::<bf16>(rows * VAE_SWIGLU_DOWN_DIM)?;
    let gated_view = vae_down_matrix(&s, &gated, rows, VAE_SWIGLU_DOWN_FFN)?;
    let mut y_view = TensorMut(vae_down_matrix(&s, &y_ctrl, rows, VAE_SWIGLU_DOWN_DIM)?);
    blas.linear_biased(
        weights.ff_out_w,
        weights.ff_out_b,
        gated_view,
        &mut y_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let got = s.clone_dtoh(&y_ctrl)?;
    let reference = s.clone_dtoh(&y_ref)?;
    let row_range = row * VAE_SWIGLU_DOWN_DIM..(row + 1) * VAE_SWIGLU_DOWN_DIM;
    let mut hit = 0usize;
    let mut bleed = 0usize;
    for (i, (left, right)) in got.iter().zip(&reference).enumerate() {
        if left.to_bits() != right.to_bits() {
            if row_range.contains(&i) {
                hit += 1;
            } else {
                bleed += 1;
            }
        }
    }
    ensure!(
        hit > 0 && bleed == 0,
        "vae_swiglu_down skip-round control hit={hit} bleed={bleed} best_ratio={best_ratio} row={row}"
    );
    println!(
        "H3_VAE_SWIGLU_DOWN_GATE control=skip_round rows={rows} row={row} ratio={best_ratio:.3} diffs={hit} FAIL_AS_REQUIRED"
    );
    Ok(hit)
}

#[cfg(all(feature = "cuda", test))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) fn vae_f16_unfused(
    blas: &mut Blas,
    swiglu: &CudaFunction,
    rows: usize,
    n: usize,
    k: usize,
    parts: (&[bf16], &[bf16], &[bf16]),
) -> Result<Vec<bf16>> {
    let (gu, weight, bias) = parts;
    let gate = k.checked_mul(2).context("vae f16 gate")?;
    ensure!(
        rows > 0 && gu.len() == rows * gate && weight.len() == n * k && bias.len() == n,
        "vae f16 unfused shape"
    );
    let s = Arc::clone(blas.stream());
    let gu_d = s.clone_htod(gu)?;
    let weight_d = s.clone_htod(weight)?;
    let bias_d = s.clone_htod(bias)?;
    let gated = s.alloc_zeros::<bf16>(rows * k)?;
    let y = s.alloc_zeros::<bf16>(rows * n)?;
    let bias_view = view(&bias_d, &s, 0, [u32::try_from(n)?], [1])?;
    let weight_view = vae_down_matrix(&s, &weight_d, n, k)?;
    blas.prepare_biased(
        u32::try_from(rows)?,
        u32::try_from(n)?,
        u32::try_from(k)?,
        bias_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    let gu_ptr = pointer(&gu_d, &s);
    let gated_ptr = pointer(&gated, &s);
    let rows_i = i32::try_from(rows)?;
    let k_i = i32::try_from(k)?;
    unsafe {
        s.launch_builder(swiglu)
            .arg(&gu_ptr)
            .arg(&gated_ptr)
            .arg(&rows_i)
            .arg(&k_i)
            .arg(&3i32)
            .launch(ops::silu_mul_grid(rows, k, gu_ptr, gated_ptr)?)?;
    }
    let gated_view = vae_down_matrix(&s, &gated, rows, k)?;
    let mut y_view = TensorMut(vae_down_matrix(&s, &y, rows, n)?);
    blas.linear_biased(
        weight_view,
        bias_view,
        gated_view,
        &mut y_view,
        LinearBiasMode::BeforeOutputRound,
    )?;
    Ok(s.clone_dtoh(&y)?)
}

#[cfg(all(test, feature = "cuda"))]
pub(in crate::backend::cuda::engine::models::minimax_h3::vae) struct VaeDownFixture {
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) storage: Vec<CudaSlice<bf16>>,
    pub(in crate::backend::cuda::engine::models::minimax_h3::vae) weights: VaeDownWeights,
}
