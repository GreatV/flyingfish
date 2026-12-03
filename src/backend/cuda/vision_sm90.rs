//! Hopper sm_90a warp-specialized TMA + WGMMA ping-pong vision attention (HQ=16, D=72, BF16).
use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout, no_overlap};
use crate::backend::cuda::cubin;
use crate::backend::cuda::flash::encode_tma_3d_bf16;
use crate::backend::cuda::vision::{D, HQ};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

pub const VISION_ATTN_SM90_KERNEL: &str = "vision_attn_sm90_d72_wgmma";
pub const VISION_ATTN_SM90_SMEM_BYTES: u32 = 164_096;
const BQ: u32 = 128;
const THREADS: u32 = 384;

pub fn vision_attn_sm90_eligible(sm: u32, optin_shared_bytes: usize) -> bool {
    sm == 90 && optin_shared_bytes >= VISION_ATTN_SM90_SMEM_BYTES as usize + 1024
}

pub struct VisionAttnSm90Dispatch<'a> {
    pub q: Tensor<bf16, 3>,
    pub k: Tensor<bf16, 3>,
    pub v: Tensor<bf16, 3>,
    pub o: &'a mut TensorMut<bf16, 3>,
    pub cu_seqlens: Tensor<i32, 1>,
    pub k_bases: Tensor<i32, 1>,
    pub max_block_rows: u32,
}

pub struct VisionAttnSm90 {
    ctx: Arc<CudaContext>,
    kernel: CudaFunction,
    max_grid: [u32; 3],
}

impl VisionAttnSm90 {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let sm = cubin::capability(ctx)?;
        let optin = super::optin_shared_bytes(ctx)?;
        ensure!(
            vision_attn_sm90_eligible(sm, optin),
            "vision_attn_sm90 requires sm_90 and >={} B opt-in SMEM (got sm_{sm}, optin={optin})",
            VISION_ATTN_SM90_SMEM_BYTES as usize + 1024
        );
        let module = cubin::module(ctx, "vision_attn_sm90")?;
        let kernel = module.load_function(VISION_ATTN_SM90_KERNEL)?;
        let regs = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
        let local = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let static_smem =
            usize::try_from(kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?)?;
        let aligned_static = static_smem.next_multiple_of(1024);
        ensure!(
            aligned_static + VISION_ATTN_SM90_SMEM_BYTES as usize <= optin,
            "vision_attn_sm90 shared memory {} exceeds optin={optin}",
            aligned_static + VISION_ATTN_SM90_SMEM_BYTES as usize
        );
        super::set_max_dynamic_shared_bytes(&kernel, VISION_ATTN_SM90_SMEM_BYTES)?;
        let ctas = kernel.occupancy_max_active_blocks_per_multiprocessor(
            THREADS,
            VISION_ATTN_SM90_SMEM_BYTES as usize,
            None,
        )?;
        ensure!(
            kernel.max_threads_per_block()? >= THREADS as i32
                && local == 0
                && regs <= 168
                && ctas >= 1,
            "vision_attn_sm90 failed residency check: regs={regs} local={local} ctas={ctas}"
        );
        let max_grid = super::max_grid_dim(ctx)?;
        Ok(Self {
            ctx: ctx.clone(),
            kernel,
            max_grid,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>, input: VisionAttnSm90Dispatch<'_>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream.context(), &self.ctx),
            "vision_attn_sm90 stream context mismatch"
        );
        input.q.validate()?;
        input.k.validate()?;
        input.v.validate()?;
        input.cu_seqlens.validate()?;
        input.k_bases.validate()?;
        let o = input.o.read();
        o.validate()?;

        let [q_heads, rows, q_d] = input.q.shape;
        let [k_heads, krows, k_d] = input.k.shape;
        let nblocks_plus_1 = input.cu_seqlens.shape[0];
        ensure!(
            q_heads == HQ
                && k_heads == HQ
                && q_d == D
                && k_d == D
                && rows > 0
                && krows >= rows
                && input.v.shape == [HQ, krows, D]
                && o.shape == [rows, HQ, D]
                && input.q.stride == dense_layout(input.q.shape)?.0
                && input.k.stride == dense_layout(input.k.shape)?.0
                && input.v.stride == dense_layout(input.v.shape)?.0
                && o.stride == dense_layout(o.shape)?.0
                && nblocks_plus_1 >= 2
                && input.k_bases.shape == [nblocks_plus_1]
                && input.cu_seqlens.stride == [1]
                && input.k_bases.stride == [1]
                && input.max_block_rows > 0
                && input.max_block_rows <= rows,
            "vision_attn_sm90 input contract mismatch"
        );
        no_overlap(&input.q, &o, "q", "o")?;
        no_overlap(&input.k, &o, "k", "o")?;
        no_overlap(&input.v, &o, "v", "o")?;
        no_overlap(&input.cu_seqlens, &o, "cu_seqlens", "o")?;
        no_overlap(&input.k_bases, &o, "k_bases", "o")?;

        let nblocks = nblocks_plus_1 - 1;
        let q_tiles = input.max_block_rows.div_ceil(BQ);
        ensure!(
            q_tiles <= self.max_grid[0] && HQ <= self.max_grid[1] && nblocks <= self.max_grid[2],
            "vision_attn_sm90 grid ({q_tiles}, {HQ}, {nblocks}) exceeds device limits"
        );

        let d_usize = D as usize;
        let rows_usize = rows as usize;
        let krows_usize = krows as usize;
        let tmap_q = encode_tma_3d_bf16(
            input.q.ptr,
            [d_usize, rows_usize, HQ as usize],
            [d_usize, rows_usize * d_usize],
            [64, 64, 1],
        )?;
        let tmap_k = encode_tma_3d_bf16(
            input.k.ptr,
            [d_usize, krows_usize, HQ as usize],
            [d_usize, krows_usize * d_usize],
            [64, 128, 1],
        )?;
        let tmap_v = encode_tma_3d_bf16(
            input.v.ptr,
            [d_usize, krows_usize, HQ as usize],
            [d_usize, krows_usize * d_usize],
            [64, 128, 1],
        )?;
        let nblocks_i = i32::try_from(nblocks)?;
        let rows_i = i32::try_from(rows)?;
        let krows_i = i32::try_from(krows)?;
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&tmap_q)
                .arg(&tmap_k)
                .arg(&tmap_v)
                .arg(&o.ptr)
                .arg(&input.cu_seqlens.ptr)
                .arg(&input.k_bases.ptr)
                .arg(&nblocks_i)
                .arg(&rows_i)
                .arg(&krows_i)
                .launch(LaunchConfig {
                    grid_dim: (q_tiles, HQ, nblocks),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: VISION_ATTN_SM90_SMEM_BYTES,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::contracts::view;
    use anyhow::Context;

    const SCALE_F64: f64 = 0.117_851_130_197_757_93;
    const MAX_ABS_TOL: f64 = 2.0e-2;
    const RMS_TOL: f64 = 3.0e-3;

    fn pattern(seed: usize, phase: f64) -> f64 {
        (seed as f64 * 0.618_033_988_749_894_9 + phase).sin()
    }

    fn reference_vision_attn_f64(
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        cu: &[i32],
        kb: &[i32],
    ) -> Vec<f64> {
        let nblocks = cu.len() - 1;
        let rows = *cu.last().unwrap() as usize;
        let krows = *kb.last().unwrap() as usize;
        let hq = HQ as usize;
        let d = D as usize;
        let mut out = vec![0.0f64; rows * hq * d];
        for b in 0..nblocks {
            let qb = cu[b] as usize;
            let n = (cu[b + 1] - cu[b]) as usize;
            let kbase = kb[b] as usize;
            for h in 0..hq {
                for r in 0..n {
                    let q_off = (h * rows + qb + r) * d;
                    let mut scores = vec![0.0f64; n];
                    let mut max_s = f64::NEG_INFINITY;
                    for (c, slot) in scores.iter_mut().enumerate().take(n) {
                        let k_off = (h * krows + kbase + c) * d;
                        let mut dot = 0.0f64;
                        for j in 0..d {
                            dot +=
                                f64::from(q[q_off + j].to_f32()) * f64::from(k[k_off + j].to_f32());
                        }
                        let s = dot * SCALE_F64;
                        *slot = s;
                        max_s = max_s.max(s);
                    }
                    let mut sum = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum += *s;
                    }
                    let o_off = ((qb + r) * hq + h) * d;
                    for j in 0..d {
                        let mut acc = 0.0f64;
                        for (c, &w) in scores.iter().enumerate().take(n) {
                            let v_off = (h * krows + kbase + c) * d;
                            acc += w * f64::from(v[v_off + j].to_f32());
                        }
                        out[o_off + j] = acc / sum;
                    }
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
            .map(|start| &dump[start + marker.len()..])
            .with_context(|| format!("{function} resources missing"))?;
        let end = rest.find("Function ").unwrap_or(rest.len());
        let block = &rest[..end];
        let field = |name: &str| -> Result<u32> {
            block
                .split_whitespace()
                .find_map(|word| word.strip_prefix(name)?.parse().ok())
                .with_context(|| format!("{function} missing {name}"))
        };
        Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
    }

    #[test]
    fn vision_attn_sm90_eligibility_and_slab_contract() -> Result<()> {
        assert!(vision_attn_sm90_eligible(90, 232_448));
        assert!(vision_attn_sm90_eligible(
            90,
            VISION_ATTN_SM90_SMEM_BYTES as usize + 1024
        ));
        assert!(!vision_attn_sm90_eligible(
            90,
            VISION_ATTN_SM90_SMEM_BYTES as usize + 1023
        ));
        for sm in [75, 80, 86, 89, 120] {
            assert!(!vision_attn_sm90_eligible(sm, 232_448));
        }
        // D=72 BF16 row stride is 144 B (16B-aligned) and Slab 1 starts at element 64 (128B-aligned).
        assert_eq!((D * 2) % 16, 0);
        assert_eq!((64 * 2) % 16, 0);
        // Slab-1 sensitivity control on CPU oracle: perturbing d=64..71 shifts output materially.
        let cu = [0i32, 16, 28];
        let kb = [0i32, 64, 128];
        let rows = 28usize;
        let krows = 128usize;
        let q: Vec<bf16> = (0..HQ as usize * rows * D as usize)
            .map(|i| bf16::from_f32((pattern(i, 0.1) * 0.4) as f32))
            .collect();
        let k: Vec<bf16> = (0..HQ as usize * krows * D as usize)
            .map(|i| bf16::from_f32((pattern(i + 7, 0.2) * 0.4) as f32))
            .collect();
        let v: Vec<bf16> = (0..HQ as usize * krows * D as usize)
            .map(|i| bf16::from_f32((pattern(i + 13, 0.3) * 0.4) as f32))
            .collect();
        let base = reference_vision_attn_f64(&q, &k, &v, &cu, &kb);
        let mut v_pert = v.clone();
        for c in 0..krows {
            for j in 64..72 {
                v_pert[c * D as usize + j] = bf16::from_f32(-v_pert[c * D as usize + j].to_f32());
            }
        }
        let pert = reference_vision_attn_f64(&q, &k, &v_pert, &cu, &kb);
        let diff = base
            .iter()
            .zip(&pert)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        ensure!(diff > 0.1, "slab-1 perturbation control escaped: {diff:e}");
        Ok(())
    }

    #[test]
    fn vision_attn_sm90_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
        if cubin::arches().contains(&89) {
            ensure!(
                cubin::bytes("vision_attn_sm90", 89).is_none(),
                "vision_attn_sm90 unexpectedly present for sm_89"
            );
        }
        if !cubin::arches().contains(&90) {
            return Ok(());
        }
        let bytes =
            cubin::bytes("vision_attn_sm90", 90).context("vision_attn_sm90 sm_90 cubin missing")?;
        ensure!(&bytes[..4] == b"\x7fELF", "sm_90 cubin is not ELF");
        let path = std::env::temp_dir().join(format!(
            "vision-attn-sm90-gate-{}.cubin",
            std::process::id()
        ));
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
        let body = function_sass(&sass_text, VISION_ATTN_SM90_KERNEL)
            .context("vision_attn_sm90_d72_wgmma missing from SASS")?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let g128 = ops
            .iter()
            .filter(|o| o.starts_with("HGMMA.64x128x16.F32.BF16"))
            .count();
        let g64 = ops
            .iter()
            .filter(|o| o.starts_with("HGMMA.64x64x16.F32.BF16"))
            .count();
        let g8 = ops
            .iter()
            .filter(|o| o.starts_with("HGMMA.64x8x16.F32.BF16"))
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
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let ldgsts = ops.iter().filter(|o| o.starts_with("LDGSTS.")).count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = function_resources(&res_text, VISION_ATTN_SM90_KERNEL)?;
        println!(
            "VIS_SM90_SASS G128={g128} G64={g64} G8={g8} TMA={tma} MAXREG={maxreg} WGA={wga} WGD={wgd} LDSM={ldsm} LDGSTS={ldgsts} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            g128 == 5
                && g64 == 8
                && g8 == 8
                && tma >= 6
                && maxreg >= 2
                && wga >= 2
                && wgd >= 2
                && ldsm == 0
                && ldgsts == 0
                && reg <= 168
                && stack == 0
                && local == 0
                && spills == 0,
            "vision_attn_sm90 SASS/resource gate failed"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease; Hopper sm_90a D=72 WGMMA+TMA vision attention F64 oracle & controls"]
    fn vision_attn_sm90_matches_oracle_and_controls_gpu() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let sm = cubin::capability(&ctx)?;
        let optin = super::super::optin_shared_bytes(&ctx)?;
        ensure!(
            vision_attn_sm90_eligible(sm, optin),
            "RUNNER_FAIL vision_attn_sm90 gate requires sm_90 (got sm_{sm}, optin={optin})"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let ops = VisionAttnSm90::new(&ctx)?;

        // Multi-image cu_seqlens with non-multiple-of-128 & small tail blocks.
        let blocks = [197usize, 53, 321];
        let mut cu = vec![0i32];
        let mut kb = vec![0i32];
        for &n in &blocks {
            cu.push(cu.last().unwrap() + n as i32);
            kb.push(kb.last().unwrap() + n.div_ceil(64) as i32 * 64);
        }
        let rows = *cu.last().unwrap() as usize;
        let krows = *kb.last().unwrap() as usize;
        let max_block = *blocks.iter().max().unwrap() as u32;
        let hq = HQ as usize;
        let d = D as usize;

        let q_host: Vec<bf16> = (0..hq * rows * d)
            .map(|i| bf16::from_f32((pattern(i, 0.17) * 0.35) as f32))
            .collect();
        let mut k_host = vec![bf16::from_f32(10.0); hq * krows * d];
        let mut v_host = vec![bf16::from_f32(-10.0); hq * krows * d];
        for h in 0..hq {
            for (b, &n) in blocks.iter().enumerate() {
                let kbase = kb[b] as usize;
                for r in 0..n {
                    for j in 0..d {
                        let idx = (h * krows + kbase + r) * d + j;
                        k_host[idx] = bf16::from_f32((pattern(idx + 3, 0.23) * 0.35) as f32);
                        v_host[idx] = bf16::from_f32((pattern(idx + 9, 0.41) * 0.35) as f32);
                    }
                }
            }
        }

        let q_d = stream.clone_htod(&q_host)?;
        let k_d = stream.clone_htod(&k_host)?;
        let v_d = stream.clone_htod(&v_host)?;
        let cu_d = stream.clone_htod(&cu)?;
        let kb_d = stream.clone_htod(&kb)?;
        let o_d = stream.alloc_zeros::<bf16>(rows * hq * d)?;

        let mut o_v = TensorMut(view(
            &o_d,
            &stream,
            0,
            [rows as u32, HQ, D],
            [(hq * d) as u64, d as u64, 1],
        )?);
        ops.run(
            &stream,
            VisionAttnSm90Dispatch {
                q: view(
                    &q_d,
                    &stream,
                    0,
                    [HQ, rows as u32, D],
                    [(rows * d) as u64, d as u64, 1],
                )?,
                k: view(
                    &k_d,
                    &stream,
                    0,
                    [HQ, krows as u32, D],
                    [(krows * d) as u64, d as u64, 1],
                )?,
                v: view(
                    &v_d,
                    &stream,
                    0,
                    [HQ, krows as u32, D],
                    [(krows * d) as u64, d as u64, 1],
                )?,
                o: &mut o_v,
                cu_seqlens: view(&cu_d, &stream, 0, [cu.len() as u32], [1])?,
                k_bases: view(&kb_d, &stream, 0, [kb.len() as u32], [1])?,
                max_block_rows: max_block,
            },
        )?;
        let got = stream.clone_dtoh(&o_d)?;
        let want = reference_vision_attn_f64(&q_host, &k_host, &v_host, &cu, &kb);
        let mut max_abs = 0.0f64;
        let mut sq = 0.0f64;
        for (g, &w) in got.iter().zip(&want) {
            let err = (f64::from(g.to_f32()) - w).abs();
            max_abs = max_abs.max(err);
            sq += err * err;
        }
        let rms = (sq / want.len() as f64).sqrt();
        println!("VIS_SM90_GPU max_abs={max_abs:e} rms={rms:e}");
        ensure!(
            max_abs <= MAX_ABS_TOL && rms <= RMS_TOL,
            "DEFECT vision_attn_sm90 max_abs={max_abs:e} rms={rms:e}"
        );

        // Discriminating control: flip Slab 1 (d=64..71) of V and verify output shifts.
        let mut v_flip = v_host.clone();
        for h in 0..hq {
            for r in 0..krows {
                for j in 64..72 {
                    let idx = (h * krows + r) * d + j;
                    v_flip[idx] = bf16::from_f32(-v_flip[idx].to_f32());
                }
            }
        }
        let v_flip_d = stream.clone_htod(&v_flip)?;
        let mut o_v2 = TensorMut(view(
            &o_d,
            &stream,
            0,
            [rows as u32, HQ, D],
            [(hq * d) as u64, d as u64, 1],
        )?);
        ops.run(
            &stream,
            VisionAttnSm90Dispatch {
                q: view(
                    &q_d,
                    &stream,
                    0,
                    [HQ, rows as u32, D],
                    [(rows * d) as u64, d as u64, 1],
                )?,
                k: view(
                    &k_d,
                    &stream,
                    0,
                    [HQ, krows as u32, D],
                    [(krows * d) as u64, d as u64, 1],
                )?,
                v: view(
                    &v_flip_d,
                    &stream,
                    0,
                    [HQ, krows as u32, D],
                    [(krows * d) as u64, d as u64, 1],
                )?,
                o: &mut o_v2,
                cu_seqlens: view(&cu_d, &stream, 0, [cu.len() as u32], [1])?,
                k_bases: view(&kb_d, &stream, 0, [kb.len() as u32], [1])?,
                max_block_rows: max_block,
            },
        )?;
        let got_flip = stream.clone_dtoh(&o_d)?;
        let diff = got
            .iter()
            .zip(&got_flip)
            .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            diff > 0.1,
            "RUNNER_FAIL slab-1 flip control escaped: diff={diff:e}"
        );
        Ok(())
    }
}
