//! Hopper sm_90a warp-specialized TMA + WGMMA MTP batched tree verification attention (D=128 & D=256, BF16).
use crate::backend::cuda::cubin;
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use crate::backend::tma::TensorMapElement;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub const TCMQA_SM90_D128_PHASE1: &str = "tcmqa_sm90_d128_phase1";
pub const TCMQA_SM90_D256_PHASE1: &str = "tcmqa_sm90_d256_phase1";
pub const TCMQA_SM90_PHASE2_MERGE: &str = "tcmqa_sm90_phase2_merge";
pub const TCMQA_SM90_D128_SMEM_BYTES: u32 = 82_688;
pub const TCMQA_SM90_D256_SMEM_BYTES: u32 = 164_608;
const MT: u32 = 64;
const PHASE1_THREADS: u32 = 256;
const MQ_MAX: usize = 64;

pub fn tcmqa_sm90_smem_bytes(head_dim: usize) -> Option<u32> {
    match head_dim {
        128 => Some(TCMQA_SM90_D128_SMEM_BYTES),
        256 => Some(TCMQA_SM90_D256_SMEM_BYTES),
        _ => None,
    }
}

pub fn tcmqa_sm90_eligible(sm: u32, head_dim: usize, optin_shared_bytes: usize) -> bool {
    let hopper = DeviceArchitecture::Cuda(sm).hopper(optin_shared_bytes);
    tcmqa_sm90_smem_bytes(head_dim).is_some_and(|smem| hopper.fits(smem as usize + 1024))
}

pub struct TcmqaSm90Dispatch<'a> {
    pub q: &'a CudaSlice<bf16>,
    pub k: &'a CudaSlice<bf16>,
    pub v: &'a CudaSlice<bf16>,
    pub anc: &'a CudaSlice<u64>,
    pub scratch: &'a mut CudaSlice<f32>,
    pub out: &'a mut CudaSlice<bf16>,
    pub prefix_len: usize,
    pub draft_len: usize,
    pub kv_capacity: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub q_tok_stride: usize,
    pub q_head_stride: usize,
    pub o_tok_stride: usize,
    pub o_head_stride: usize,
    pub chunk: usize,
    pub scale: f32,
}

pub struct TcmqaSm90 {
    ctx: Arc<CudaContext>,
    d128_phase1: CudaFunction,
    d256_phase1: CudaFunction,
    phase2_merge: CudaFunction,
    max_grid: [u32; 3],
}

impl TcmqaSm90 {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let sm = cubin::capability(ctx)?;
        let optin = super::optin_shared_bytes(ctx)?;
        ensure!(
            tcmqa_sm90_eligible(sm, 256, optin),
            "tcmqa_sm90 requires sm_90 and >={} B opt-in SMEM (got sm_{sm}, optin={optin})",
            TCMQA_SM90_D256_SMEM_BYTES as usize + 1024
        );
        let module = cubin::module(ctx, "tcmqa_sm90")?;
        let d128_phase1 = load_phase1(
            &module,
            TCMQA_SM90_D128_PHASE1,
            TCMQA_SM90_D128_SMEM_BYTES,
            168,
            optin,
        )?;
        let d256_phase1 = load_phase1(
            &module,
            TCMQA_SM90_D256_PHASE1,
            TCMQA_SM90_D256_SMEM_BYTES,
            232,
            optin,
        )?;
        let phase2_merge = module.load_function(TCMQA_SM90_PHASE2_MERGE)?;
        ensure!(
            phase2_merge.max_threads_per_block()? >= 256,
            "tcmqa_sm90_phase2_merge threads < 256"
        );
        let max_grid = super::max_grid_dim(ctx)?;
        Ok(Self {
            ctx: ctx.clone(),
            d128_phase1,
            d256_phase1,
            phase2_merge,
            max_grid,
        })
    }

    pub fn scratch_floats(
        kv_heads: usize,
        q_heads: usize,
        draft_len: usize,
        nchunks: usize,
        head_dim: usize,
    ) -> Result<usize> {
        ensure!(
            kv_heads > 0 && q_heads > 0 && q_heads.is_multiple_of(kv_heads),
            "invalid tcmqa_sm90 head geometry"
        );
        let gqa = q_heads / kv_heads;
        let parts = kv_heads
            .checked_mul(nchunks)
            .and_then(|v| v.checked_mul(gqa))
            .and_then(|v| v.checked_mul(draft_len))
            .context("tcmqa_sm90 scratch parts overflow")?;
        head_dim
            .checked_add(2)
            .and_then(|w| parts.checked_mul(w))
            .context("tcmqa_sm90 scratch floats overflow")
    }

    pub fn run(&self, stream: &Arc<CudaStream>, d: TcmqaSm90Dispatch<'_>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream.context(), &self.ctx)
                && Arc::ptr_eq(d.q.context(), &self.ctx)
                && Arc::ptr_eq(d.k.context(), &self.ctx)
                && Arc::ptr_eq(d.v.context(), &self.ctx)
                && Arc::ptr_eq(d.anc.context(), &self.ctx)
                && Arc::ptr_eq(d.scratch.context(), &self.ctx)
                && Arc::ptr_eq(d.out.context(), &self.ctx),
            "tcmqa_sm90 stream or buffer context mismatch"
        );
        let total_keys = d
            .prefix_len
            .checked_add(d.draft_len)
            .context("tcmqa_sm90 total_keys overflow")?;
        ensure!(
            matches!(d.head_dim, 128 | 256)
                && d.kv_heads > 0
                && d.q_heads > 0
                && d.q_heads.is_multiple_of(d.kv_heads)
                && d.draft_len >= 1
                && d.draft_len <= MQ_MAX
                && d.chunk >= 64
                && d.chunk.is_multiple_of(64)
                && total_keys <= d.kv_capacity
                && d.q_head_stride >= d.head_dim
                && d.o_head_stride >= d.head_dim
                && (d.draft_len == 1 || d.o_tok_stride >= d.head_dim)
                && (d.draft_len == 1
                    || d.q_heads == 1
                    || d.o_tok_stride >= d.q_heads.saturating_mul(d.o_head_stride)
                    || d.o_head_stride >= d.draft_len.saturating_mul(d.o_tok_stride))
                && d.q_tok_stride.is_multiple_of(8)
                && d.q_head_stride.is_multiple_of(8)
                && d.scale.is_finite()
                && d.scale > 0.0
                && d.anc.len() >= d.draft_len,
            "tcmqa_sm90 dispatch contract mismatch"
        );
        let kv_elems = d
            .kv_heads
            .checked_mul(d.kv_capacity)
            .and_then(|v| v.checked_mul(d.head_dim))
            .context("tcmqa_sm90 kv_elems overflow")?;
        let q_need = (d.draft_len - 1)
            .checked_mul(d.q_tok_stride)
            .and_then(|v| v.checked_add((d.q_heads - 1).checked_mul(d.q_head_stride)?))
            .and_then(|v| v.checked_add(d.head_dim))
            .context("tcmqa_sm90 q span overflow")?;
        let o_need = (d.draft_len - 1)
            .checked_mul(d.o_tok_stride)
            .and_then(|v| v.checked_add((d.q_heads - 1).checked_mul(d.o_head_stride)?))
            .and_then(|v| v.checked_add(d.head_dim))
            .context("tcmqa_sm90 out span overflow")?;
        ensure!(
            d.k.len() >= kv_elems
                && d.v.len() >= kv_elems
                && d.q.len() >= q_need
                && d.out.len() >= o_need,
            "tcmqa_sm90 buffer length mismatch"
        );
        let nchunks = total_keys.div_ceil(d.chunk);
        let gqa = d.q_heads / d.kv_heads;
        let pairs = gqa * d.draft_len;
        let need_scratch =
            Self::scratch_floats(d.kv_heads, d.q_heads, d.draft_len, nchunks, d.head_dim)?;
        ensure!(
            d.scratch.len() >= need_scratch,
            "tcmqa_sm90 scratch len {} < required {need_scratch}",
            d.scratch.len()
        );
        let (phase1, smem_bytes) = if d.head_dim == 128 {
            (&self.d128_phase1, TCMQA_SM90_D128_SMEM_BYTES)
        } else {
            (&self.d256_phase1, TCMQA_SM90_D256_SMEM_BYTES)
        };
        let p_tiles = u32::try_from(pairs.div_ceil(MT as usize))?;
        let nchunks_u = u32::try_from(nchunks)?;
        let hkv_u = u32::try_from(d.kv_heads)?;
        let eh_u = u32::try_from(d.draft_len * d.q_heads)?;
        ensure!(
            nchunks_u <= self.max_grid[0]
                && hkv_u <= self.max_grid[1]
                && p_tiles <= self.max_grid[2]
                && eh_u <= self.max_grid[0],
            "tcmqa_sm90 grid exceeds device limits"
        );

        let (q_ptr, _rq) = d.q.device_ptr(stream);
        let (k_ptr, _rk) = d.k.device_ptr(stream);
        let (v_ptr, _rv) = d.v.device_ptr(stream);
        let (anc_ptr, _ra) = d.anc.device_ptr(stream);
        let (scratch_ptr, _rs) = d.scratch.device_ptr_mut(stream);
        let (out_ptr, _ro) = d.out.device_ptr_mut(stream);
        ensure!(
            q_ptr != 0 && q_ptr.is_multiple_of(16),
            "tcmqa_sm90 Q base 0x{q_ptr:x} must be 16-byte aligned"
        );

        let tmap_k = TensorMapElement::Bf16.encode_3d(
            k_ptr,
            [d.head_dim, total_keys, d.kv_heads],
            [d.head_dim, d.kv_capacity * d.head_dim],
            [64, 64, 1],
        )?;
        let tmap_v = TensorMapElement::Bf16.encode_3d(
            v_ptr,
            [d.head_dim, total_keys, d.kv_heads],
            [d.head_dim, d.kv_capacity * d.head_dim],
            [64, 64, 1],
        )?;

        let nparts = d.kv_heads * nchunks * pairs;
        let p_m = scratch_ptr;
        let p_l = scratch_ptr + (nparts * std::mem::size_of::<f32>()) as u64;
        let p_o = scratch_ptr + (2 * nparts * std::mem::size_of::<f32>()) as u64;

        let _ = i32::try_from(
            total_keys
                .checked_add(d.chunk)
                .context("tcmqa_sm90 chunk extent overflow")?,
        )?;
        let l_i = i32::try_from(d.prefix_len)?;
        let m_i = i32::try_from(d.draft_len)?;
        let gqa_i = i32::try_from(gqa)?;
        let q_tok_i = i32::try_from(d.q_tok_stride)?;
        let q_head_i = i32::try_from(d.q_head_stride)?;
        let chunk_i = i32::try_from(d.chunk)?;
        let nchunks_i = i32::try_from(nchunks)?;
        let hq_i = i32::try_from(d.q_heads)?;
        let hd_i = i32::try_from(d.head_dim)?;
        let o_tok_i = i32::try_from(d.o_tok_stride)?;
        let o_head_i = i32::try_from(d.o_head_stride)?;

        unsafe {
            stream
                .launch_builder(phase1)
                .arg(&q_ptr)
                .arg(&tmap_k)
                .arg(&tmap_v)
                .arg(&p_m)
                .arg(&p_l)
                .arg(&p_o)
                .arg(&anc_ptr)
                .arg(&l_i)
                .arg(&m_i)
                .arg(&gqa_i)
                .arg(&q_tok_i)
                .arg(&q_head_i)
                .arg(&chunk_i)
                .arg(&nchunks_i)
                .arg(&d.scale)
                .launch(LaunchConfig {
                    grid_dim: (nchunks_u, hkv_u, p_tiles),
                    block_dim: (PHASE1_THREADS, 1, 1),
                    shared_mem_bytes: smem_bytes,
                })?;
            stream
                .launch_builder(&self.phase2_merge)
                .arg(&p_m)
                .arg(&p_l)
                .arg(&p_o)
                .arg(&out_ptr)
                .arg(&nchunks_i)
                .arg(&m_i)
                .arg(&hq_i)
                .arg(&gqa_i)
                .arg(&hd_i)
                .arg(&o_tok_i)
                .arg(&o_head_i)
                .launch(LaunchConfig {
                    grid_dim: (eh_u, 1, 1),
                    block_dim: (d.head_dim as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

fn load_phase1(
    module: &Arc<crate::backend::gpu::CudaModule>,
    symbol: &str,
    smem_bytes: u32,
    max_regs: i32,
    optin: usize,
) -> Result<CudaFunction> {
    use cudarc::driver::sys::CUfunction_attribute as F;
    let f = module
        .load_function(symbol)
        .with_context(|| format!("load {symbol}"))?;
    let regs = f.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
    let local = f.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
    let static_smem = usize::try_from(f.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?)?;
    let total_smem = static_smem
        .checked_next_multiple_of(1024)
        .and_then(|aligned| aligned.checked_add(smem_bytes as usize))
        .context("tcmqa_sm90 shared memory extent overflow")?;
    ensure!(
        local == 0 && regs <= max_regs && total_smem <= optin,
        "{symbol} resource limit: regs={regs} local={local} smem={total_smem} optin={optin}"
    );
    super::set_max_dynamic_shared_bytes(&f, smem_bytes)?;
    let ctas = f.occupancy_max_active_blocks_per_multiprocessor(
        PHASE1_THREADS,
        smem_bytes as usize,
        None,
    )?;
    ensure!(ctas >= 1, "{symbol} active_ctas={ctas}");
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OUT_MAX_TOL: f64 = 2.0e-2;
    const OUT_RMS_TOL: f64 = 3.0e-3;

    fn pattern(i: usize, ph: f64) -> bf16 {
        bf16::from_f32(((i as f64 * 0.618_033_988_749_894_9 + ph).sin() * 0.35) as f32)
    }

    fn build_branching_anc(m: usize) -> Vec<u64> {
        let mut anc = vec![0u64; m];
        for (tok, slot) in anc.iter_mut().enumerate() {
            let mut mask = 1u64 << tok;
            let mut cur = tok;
            while cur > 0 {
                let parent = (cur - 1) / 2;
                mask |= 1u64 << parent;
                cur = parent;
            }
            *slot = mask;
        }
        anc
    }

    struct TreeRefDims {
        prefix_len: usize,
        draft_len: usize,
        kv_capacity: usize,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f64,
    }

    fn reference_tree_attn_f64(
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        anc: &[u64],
        dims: &TreeRefDims,
    ) -> Vec<f64> {
        let gqa = dims.q_heads / dims.kv_heads;
        let total = dims.prefix_len + dims.draft_len;
        let mut out = vec![0.0f64; dims.draft_len * dims.q_heads * dims.head_dim];
        for (tok, &mask) in anc.iter().enumerate().take(dims.draft_len) {
            for qh in 0..dims.q_heads {
                let kv = qh / gqa;
                let q_off = (tok * dims.q_heads + qh) * dims.head_dim;
                let mut scores = vec![f64::NEG_INFINITY; total];
                let mut max_s = f64::NEG_INFINITY;
                for (pos, slot) in scores.iter_mut().enumerate().take(total) {
                    let vis = pos < dims.prefix_len || ((mask >> (pos - dims.prefix_len)) & 1) != 0;
                    if !vis {
                        continue;
                    }
                    let k_off = (kv * dims.kv_capacity + pos) * dims.head_dim;
                    let mut dot = 0.0f64;
                    for j in 0..dims.head_dim {
                        dot += f64::from(q[q_off + j].to_f32()) * f64::from(k[k_off + j].to_f32());
                    }
                    let s = dot * dims.scale;
                    *slot = s;
                    max_s = max_s.max(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    if s.is_finite() {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    } else {
                        *s = 0.0;
                    }
                }
                for j in 0..dims.head_dim {
                    let mut acc = 0.0f64;
                    for (pos, &w) in scores.iter().enumerate() {
                        if w != 0.0 {
                            let v_off = (kv * dims.kv_capacity + pos) * dims.head_dim;
                            acc += w * f64::from(v[v_off + j].to_f32());
                        }
                    }
                    out[q_off + j] = acc / sum;
                }
            }
        }
        out
    }

    fn cuobjdump_bin() -> std::path::PathBuf {
        if let Some(home) = std::env::var_os("CUDA_HOME") {
            let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
            if candidate.is_file() {
                return candidate;
            }
        }
        std::path::PathBuf::from("cuobjdump")
    }

    fn function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
        let marker = format!("Function : {name}\n");
        let start = dump.find(&marker)? + marker.len();
        let rest = &dump[start..];
        let end = rest.find("Function :").unwrap_or(rest.len());
        Some(&rest[..end])
    }

    fn function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
        let marker = format!("Function {function}:");
        let rest = dump
            .find(&marker)
            .map(|s| &dump[s + marker.len()..])
            .with_context(|| format!("{function} resources missing"))?;
        let end = rest.find("Function ").unwrap_or(rest.len());
        let block = &rest[..end];
        let field = |name: &str| -> Result<u32> {
            block
                .split_whitespace()
                .find_map(|w| w.strip_prefix(name)?.parse().ok())
                .with_context(|| format!("{function} missing {name}"))
        };
        Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
    }

    #[test]
    fn tcmqa_sm90_eligibility_and_tree_mask_contract() -> Result<()> {
        assert!(tcmqa_sm90_eligible(90, 128, 232_448));
        assert!(tcmqa_sm90_eligible(90, 256, 232_448));
        assert!(tcmqa_sm90_eligible(
            90,
            128,
            TCMQA_SM90_D128_SMEM_BYTES as usize + 1024
        ));
        assert!(!tcmqa_sm90_eligible(
            90,
            128,
            TCMQA_SM90_D128_SMEM_BYTES as usize
        ));
        assert!(!tcmqa_sm90_eligible(
            90,
            256,
            TCMQA_SM90_D256_SMEM_BYTES as usize
        ));
        assert!(!tcmqa_sm90_eligible(90, 64, 232_448));
        for sm in [75, 80, 86, 89, 120] {
            assert!(!tcmqa_sm90_eligible(sm, 128, 232_448));
            assert!(!tcmqa_sm90_eligible(sm, 256, 232_448));
        }
        // CPU tree-mask sensitivity control: enabling a non-ancestor bit shifts leaf output materially.
        let (l, m, cap, hq, hkv, d) = (16usize, 7usize, 32usize, 4usize, 2usize, 128usize);
        let q: Vec<bf16> = (0..m * hq * d).map(|i| pattern(i, 0.1)).collect();
        let k: Vec<bf16> = (0..hkv * cap * d).map(|i| pattern(i + 3, 0.2)).collect();
        let v: Vec<bf16> = (0..hkv * cap * d).map(|i| pattern(i + 7, 0.3)).collect();
        let anc = build_branching_anc(m);
        let dims = TreeRefDims {
            prefix_len: l,
            draft_len: m,
            kv_capacity: cap,
            q_heads: hq,
            kv_heads: hkv,
            head_dim: d,
            scale: (d as f64).powf(-0.5),
        };
        let base = reference_tree_attn_f64(&q, &k, &v, &anc, &dims);
        let mut anc_wrong = anc.clone();
        anc_wrong[6] ^= 1u64 << 3;
        let pert = reference_tree_attn_f64(&q, &k, &v, &anc_wrong, &dims);
        let diff = base
            .iter()
            .zip(&pert)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        ensure!(diff > 1e-3, "tree-mask control escaped: diff={diff:e}");
        Ok(())
    }

    #[test]
    fn tcmqa_sm90_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
        if cubin::arches().contains(&89) {
            ensure!(
                cubin::bytes("tcmqa_sm90", 89).is_none(),
                "tcmqa_sm90 unexpectedly present for sm_89"
            );
        }
        if !cubin::arches().contains(&90) {
            return Ok(());
        }
        let bytes = cubin::bytes("tcmqa_sm90", 90).context("tcmqa_sm90 sm_90 cubin missing")?;
        ensure!(&bytes[..4] == b"\x7fELF", "sm_90 cubin is not ELF");
        let path =
            std::env::temp_dir().join(format!("tcmqa-sm90-gate-{}.cubin", std::process::id()));
        std::fs::write(&path, bytes).context("write sm_90 cubin")?;
        let sass_out = std::process::Command::new(cuobjdump_bin())
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(cuobjdump_bin())
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(sass_out.status.success() && res_out.status.success());
        let sass_text = String::from_utf8_lossy(&sass_out.stdout);
        let res_text = String::from_utf8_lossy(&res_out.stdout);

        for (sym, want_g64, min_tma, max_reg) in [
            (TCMQA_SM90_D128_PHASE1, 16usize, 8usize, 168u32),
            (TCMQA_SM90_D256_PHASE1, 32usize, 16usize, 232u32),
        ] {
            let body = function_sass(&sass_text, sym)
                .with_context(|| format!("{sym} missing from SASS"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let g64 = ops
                .iter()
                .filter(|o| o.starts_with("HGMMA.64x64x16.F32.BF16"))
                .count();
            let tma = ops
                .iter()
                .filter(|&&o| o == "UTMALDG" || o.starts_with("UTMALDG."))
                .count();
            let maxreg = ops
                .iter()
                .filter(|o| o.starts_with("USETMAXREG.") || o.starts_with("SETMAXNREG."))
                .count();
            let wga = ops.iter().filter(|&&o| o == "WARPGROUP.ARRIVE").count();
            let wgd = ops
                .iter()
                .filter(|o| o.starts_with("WARPGROUP.DEPBAR"))
                .count();
            let fva = ops
                .iter()
                .filter(|o| o.starts_with("FENCE.VIEW.ASYNC"))
                .count();
            let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
            let ldgsts = ops.iter().filter(|o| o.starts_with("LDGSTS.")).count();
            let spills = ops
                .iter()
                .filter(|&&o| {
                    o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
                })
                .count();
            let (reg, stack, local) = function_resources(&res_text, sym)?;
            println!(
                "TCMQA_SM90_SASS fn={sym} G64={g64} TMA={tma} MAXREG={maxreg} WGA={wga} WGD={wgd} FVA={fva} LDSM={ldsm} LDGSTS={ldgsts} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                g64 == want_g64
                    && tma >= min_tma
                    && maxreg >= 2
                    && wga >= 2
                    && wgd >= 2
                    && fva >= 1
                    && ldsm == 0
                    && ldgsts == 0
                    && reg <= max_reg
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "{sym} SASS/resource gate failed"
            );
        }
        let (p2_reg, p2_stack, p2_local) = function_resources(&res_text, TCMQA_SM90_PHASE2_MERGE)?;
        ensure!(
            p2_reg <= 64 && p2_stack == 0 && p2_local == 0,
            "tcmqa_sm90_phase2_merge resource limit exceeded"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease; Hopper sm_90a D=128 & D=256 WGMMA+TMA tree verification F64 oracle & controls"]
    fn tcmqa_sm90_matches_oracle_and_controls_gpu() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let sm = cubin::capability(&ctx)?;
        let optin = super::super::optin_shared_bytes(&ctx)?;
        ensure!(
            tcmqa_sm90_eligible(sm, 256, optin),
            "RUNNER_FAIL tcmqa_sm90 gate requires sm_90 (got sm_{sm}, optin={optin})"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let ops = TcmqaSm90::new(&ctx)?;

        for (head_dim, q_heads, kv_heads, prefix_len, draft_len, chunk) in [
            (128usize, 16usize, 2usize, 197usize, 19usize, 128usize),
            (256usize, 24usize, 4usize, 149usize, 17usize, 128usize),
        ] {
            let kv_capacity = (prefix_len + draft_len).div_ceil(64) * 64;
            let nchunks = (prefix_len + draft_len).div_ceil(chunk);
            let scale_f64 = (head_dim as f64).powf(-0.5);
            let scale = scale_f64 as f32;

            let q_host: Vec<bf16> = (0..draft_len * q_heads * head_dim)
                .map(|i| pattern(i, 0.13))
                .collect();
            let k_host: Vec<bf16> = (0..kv_heads * kv_capacity * head_dim)
                .map(|i| pattern(i + 5, 0.29))
                .collect();
            let v_host: Vec<bf16> = (0..kv_heads * kv_capacity * head_dim)
                .map(|i| pattern(i + 11, 0.47))
                .collect();
            let anc_host = build_branching_anc(draft_len);

            let q_d = stream.clone_htod(&q_host)?;
            let k_d = stream.clone_htod(&k_host)?;
            let v_d = stream.clone_htod(&v_host)?;
            let anc_d = stream.clone_htod(&anc_host)?;
            let scratch_len =
                TcmqaSm90::scratch_floats(kv_heads, q_heads, draft_len, nchunks, head_dim)?;
            let mut scratch_d = stream.alloc_zeros::<f32>(scratch_len)?;
            let mut out_d = stream.alloc_zeros::<bf16>(draft_len * q_heads * head_dim)?;

            ops.run(
                &stream,
                TcmqaSm90Dispatch {
                    q: &q_d,
                    k: &k_d,
                    v: &v_d,
                    anc: &anc_d,
                    scratch: &mut scratch_d,
                    out: &mut out_d,
                    prefix_len,
                    draft_len,
                    kv_capacity,
                    q_heads,
                    kv_heads,
                    head_dim,
                    q_tok_stride: q_heads * head_dim,
                    q_head_stride: head_dim,
                    o_tok_stride: q_heads * head_dim,
                    o_head_stride: head_dim,
                    chunk,
                    scale,
                },
            )?;
            let got = stream.clone_dtoh(&out_d)?;
            let ref_dims = TreeRefDims {
                prefix_len,
                draft_len,
                kv_capacity,
                q_heads,
                kv_heads,
                head_dim,
                scale: scale_f64,
            };
            let want = reference_tree_attn_f64(&q_host, &k_host, &v_host, &anc_host, &ref_dims);
            let mut max_abs = 0.0f64;
            let mut sq = 0.0f64;
            for (g, &w) in got.iter().zip(&want) {
                let err = (f64::from(g.to_f32()) - w).abs();
                max_abs = max_abs.max(err);
                sq += err * err;
            }
            let rms = (sq / want.len() as f64).sqrt();
            println!(
                "TCMQA_SM90_GPU d={head_dim} hq={q_heads} hkv={kv_heads} L={prefix_len} M={draft_len} max_abs={max_abs:e} rms={rms:e}"
            );
            ensure!(
                max_abs <= OUT_MAX_TOL && rms <= OUT_RMS_TOL,
                "DEFECT tcmqa_sm90 d={head_dim} max_abs={max_abs:e} rms={rms:e}"
            );

            // Discriminating control: flip last 64-dim slab of V and verify output shifts.
            let mut v_flip = v_host.clone();
            let slab_start = head_dim - 64;
            for kv in 0..kv_heads {
                for pos in 0..(prefix_len + draft_len) {
                    for j in slab_start..head_dim {
                        let idx = (kv * kv_capacity + pos) * head_dim + j;
                        v_flip[idx] = bf16::from_f32(-v_flip[idx].to_f32());
                    }
                }
            }
            let v_flip_d = stream.clone_htod(&v_flip)?;
            ops.run(
                &stream,
                TcmqaSm90Dispatch {
                    q: &q_d,
                    k: &k_d,
                    v: &v_flip_d,
                    anc: &anc_d,
                    scratch: &mut scratch_d,
                    out: &mut out_d,
                    prefix_len,
                    draft_len,
                    kv_capacity,
                    q_heads,
                    kv_heads,
                    head_dim,
                    q_tok_stride: q_heads * head_dim,
                    q_head_stride: head_dim,
                    o_tok_stride: q_heads * head_dim,
                    o_head_stride: head_dim,
                    chunk,
                    scale,
                },
            )?;
            let got_flip = stream.clone_dtoh(&out_d)?;
            let diff = got
                .iter()
                .zip(&got_flip)
                .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                .fold(0.0f64, f64::max);
            ensure!(
                diff > 0.1,
                "RUNNER_FAIL tcmqa_sm90 last-slab flip control escaped for d={head_dim}: diff={diff:e}"
            );
        }
        Ok(())
    }
}
