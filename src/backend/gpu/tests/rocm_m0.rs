use super::super::*;
use crate::backend::gpu::{DevicePtr, DevicePtrMut, PushKernelArg};

#[test]
#[ignore = "requires ROCm GPU; verifies H3 flow and modulate HSACO modules"]
fn m0_flow_and_modulate_kernels_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let (free, total) = d.ctx.mem_get_info()?;
    let used = d.memory_used()?;
    let workspace = d.workspace_budget(free, used, free, 0)?;
    ensure!(total >= free && workspace > 0);

    let flow =
        crate::backend::gpu::cubin::module(&d.ctx, "flow")?.load_function("euler_blend_f32")?;
    let modulate =
        crate::backend::gpu::cubin::module(&d.ctx, "modulate")?.load_function("row_modulate")?;
    let flow_regs = flow.registers_per_thread()?;
    let mod_regs = modulate.registers_per_thread()?;

    let mut x = d.stream.clone_htod(&[1.0f32, 2.0, -3.5, 4.25])?;
    let v = d.stream.clone_htod(&[0.5f32, -1.0, 2.0, 0.75])?;
    let (x_ptr, _xg) = x.device_ptr_mut(&d.stream);
    let (v_ptr, _vg) = v.device_ptr(&d.stream);
    let count = 4u64;
    let (s, r, q) = (2.0f32, 0.0f32, 1.0f32);
    unsafe {
        d.stream
            .launch_builder(&flow)
            .arg(&x_ptr)
            .arg(&v_ptr)
            .arg(&count)
            .arg(&s)
            .arg(&r)
            .arg(&q)
            .launch(crate::backend::gpu::LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    d.stream.synchronize()?;
    let out = d.stream.clone_dtoh(&x)?;
    ensure!(
        out == [2.0f32, 0.0, 0.5, 5.75],
        "euler_blend_f32 mismatch: {out:?}"
    );
    println!(
        "PASS m0_flow_and_modulate_kernels_gpu free={free} total={total} workspace={workspace} flow_regs={flow_regs} mod_regs={mod_regs}"
    );
    Ok(())
}

struct TempPaths(std::path::PathBuf, std::path::PathBuf);
impl Drop for TempPaths {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(&self.1);
    }
}

fn check_sample_rocm_arch(arch: &str) -> Result<()> {
    use crate::test_support::sass::{rocm_kernel_disasm, rocm_llvm_bin};
    let bytes = crate::backend::gpu::cubin::rocm_bytes("sample", arch)
        .with_context(|| format!("sample hsaco {arch}"))?;
    let pid = std::process::id();
    let files = TempPaths(
        std::env::temp_dir().join(format!("sample-res-{pid}-{arch}.hsaco")),
        std::env::temp_dir().join(format!("sample-res-{pid}-{arch}.elf")),
    );
    std::fs::write(&files.0, bytes).context("write sample hsaco")?;
    let unbundle = std::process::Command::new(rocm_llvm_bin("clang-offload-bundler"))
        .arg("--type=o")
        .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
        .arg(format!("--input={}", files.0.display()))
        .arg(format!("--output={}", files.1.display()))
        .arg("--unbundle")
        .output()
        .context("clang-offload-bundler")?;
    ensure!(
        unbundle.status.success(),
        "clang-offload-bundler {arch} failed: {}",
        String::from_utf8_lossy(&unbundle.stderr)
    );
    let disasm = std::process::Command::new(rocm_llvm_bin("llvm-objdump"))
        .arg("--disassemble")
        .arg(format!("--mcpu={arch}"))
        .arg(&files.1)
        .output()
        .context("llvm-objdump")?;
    let notes = std::process::Command::new(rocm_llvm_bin("llvm-readelf"))
        .arg("--notes")
        .arg(&files.1)
        .output()
        .context("llvm-readelf")?;
    ensure!(
        disasm.status.success() && notes.status.success(),
        "llvm-objdump/llvm-readelf {arch} failed"
    );
    let disasm_text = String::from_utf8_lossy(&disasm.stdout);
    let notes_text = String::from_utf8_lossy(&notes.stdout);
    let note_field = |name: &str, key: &str| -> Result<u32> {
        let block = notes_text
            .split("\n  - .")
            .find(|chunk| {
                chunk
                    .lines()
                    .any(|line| line.trim().strip_prefix(".name:").map(str::trim) == Some(name))
            })
            .with_context(|| format!("{arch} {name} missing from llvm-readelf --notes"))?;
        block
            .lines()
            .find_map(|line| {
                line.trim()
                    .strip_prefix(key)
                    .and_then(|rest| rest.trim().parse().ok())
            })
            .with_context(|| format!("{arch} {name} missing {key}"))
    };
    for (name, max_lds, min_vexp) in [
        ("categorical_sample_rows", 256u32, 0usize),
        ("softmax_rows_dual", 512u32, 16usize),
    ] {
        let body = rocm_kernel_disasm(&disasm_text, name)
            .with_context(|| format!("{arch} {name} missing from llvm-objdump"))?;
        let scratch = body.matches("scratch_load").count() + body.matches("scratch_store").count();
        let vexp = body.matches("v_exp_f32").count();
        let priv_bytes = note_field(name, ".private_segment_fixed_size:")?;
        let lds = note_field(name, ".group_segment_fixed_size:")?;
        let vgprs = note_field(name, ".vgpr_count:")?;
        let vspill = note_field(name, ".vgpr_spill_count:")?;
        let sspill = note_field(name, ".sgpr_spill_count:")?;
        println!(
            "SAMPLE_ROCM_ISA {arch} {name} VGPR={vgprs} LDS={lds} VEXP={vexp} PRIV={priv_bytes} VSPILL={vspill} SSPILL={sspill} SCRATCH={scratch}"
        );
        ensure!(
            priv_bytes == 0
                && vspill == 0
                && sspill == 0
                && scratch == 0
                && lds <= max_lds
                && vexp >= min_vexp,
            "{arch} {name} VGPR={vgprs} LDS={lds} (<= {max_lds}) VEXP={vexp} (>= {min_vexp}) PRIV={priv_bytes} VSPILL={vspill} SSPILL={sspill} SCRATCH={scratch}"
        );
    }
    Ok(())
}

fn check_rocm_gfx11_arches(
    arches: &[&str],
    mut check: impl FnMut(&str) -> Result<()>,
) -> Result<usize> {
    let gfx11: Vec<&str> = arches
        .iter()
        .copied()
        .filter(|arch| arch.starts_with("gfx11"))
        .collect();
    if gfx11.is_empty() {
        println!("SAMPLE_ROCM_ISA skipped: no gfx11 code object in {arches:?}");
        return Ok(0);
    }
    for arch in &gfx11 {
        check(arch)?;
    }
    Ok(gfx11.len())
}

#[test]
fn sample_rocm_hsaco_is_spill_free() -> Result<()> {
    assert_eq!(
        check_rocm_gfx11_arches(&["gfx1200"], |arch| {
            anyhow::bail!("unexpected non-gfx11 check for {arch}")
        })?,
        0
    );
    check_rocm_gfx11_arches(crate::backend::gpu::cubin::rocm_arches(), |arch| {
        check_sample_rocm_arch(arch)
    })?;
    Ok(())
}

#[test]
#[ignore = "requires ROCm GPU; verifies aligned and unaligned softmax_rows_dual parity on gfx11"]
fn sample_rocm_softmax_parity_gpu() -> Result<()> {
    use crate::backend::gpu::LaunchConfig;
    use half::bf16;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = Device::new(0)?;
    let sm_fn =
        crate::backend::gpu::cubin::module(&d.ctx, "sample")?.load_function("softmax_rows_dual")?;
    let (rows, vocab) = (3usize, 263usize);
    for unalign in [0usize, 1usize] {
        let mut logits = Vec::with_capacity(unalign + rows * vocab);
        logits.resize(unalign, 0.0f32);
        for i in 0..rows * vocab {
            let r = i / vocab;
            let c = i % vocab;
            let v = if r == 2 && c >= 100 {
                f32::NEG_INFINITY
            } else {
                1000.0f32 * unalign as f32 + (((i * 29 + 13) % 53) as f32 - 26.0) * 0.125
            };
            logits.push(v);
        }
        let d_in = d.stream.clone_htod(&logits)?;
        let mut d_p = d.stream.clone_htod(&vec![0.0f32; unalign + rows * vocab])?;
        let mut d_pb = d
            .stream
            .clone_htod(&vec![bf16::from_f32(0.0); unalign + rows * vocab])?;
        let (ri, vl) = (rows as i32, vocab as i64);
        {
            let in_v = d_in.slice(unalign..);
            let mut p_v = d_p.slice_mut(unalign..);
            let mut pb_v = d_pb.slice_mut(unalign..);
            let (ip, _ig) = in_v.device_ptr(&d.stream);
            let (pp, _pg) = p_v.device_ptr_mut(&d.stream);
            let (pbp, _pbg) = pb_v.device_ptr_mut(&d.stream);
            unsafe {
                d.stream
                    .launch_builder(&sm_fn)
                    .arg(&ip)
                    .arg(&pp)
                    .arg(&pbp)
                    .arg(&ri)
                    .arg(&vl)
                    .launch(LaunchConfig {
                        grid_dim: (rows as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        d.stream.synchronize()?;
        let got_p = d.stream.clone_dtoh(&d_p)?;
        let got_pb = d.stream.clone_dtoh(&d_pb)?;
        let mut max_err = 0.0f64;
        for r in 0..rows {
            let row = &logits[unalign + r * vocab..unalign + (r + 1) * vocab];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let denom: f64 = row
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        (f64::from(v) - f64::from(mx)).exp()
                    } else {
                        0.0
                    }
                })
                .sum();
            for (c, &v) in row.iter().enumerate() {
                let want = if v.is_finite() {
                    (f64::from(v) - f64::from(mx)).exp() / denom
                } else {
                    0.0
                };
                let p = got_p[unalign + r * vocab + c];
                let pb = got_pb[unalign + r * vocab + c].to_f32();
                max_err = max_err.max((f64::from(p) - want).abs());
                ensure!(
                    (f64::from(pb) - want).abs() < 2e-3,
                    "softmax_rocm unalign={unalign} bf16 mismatch at ({r},{c})"
                );
            }
        }
        ensure!(
            max_err < 1e-6,
            "softmax_rocm unalign={unalign} max_err={max_err}"
        );
        println!("SAMPLE_ROCM_SOFTMAX_PARITY unalign={unalign} max_err={max_err:e}");
    }
    Ok(())
}

#[test]
#[ignore = "requires ROCm GPU; verifies categorical_sample_rows parity and boundary cases on gfx11"]
fn sample_rocm_categorical_parity_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let d = Device::new(0)?;
    let s = &d.stream;
    let categorical = crate::backend::gpu::cubin::module(&d.ctx, "sample")?
        .load_function("categorical_sample_rows")?;
    let srows = 512usize;
    let svocab = 1024usize;
    let mut probs = vec![0.001f32 / (svocab - 1) as f32; srows * svocab];
    let mut peak = Vec::with_capacity(srows);
    for r in 0..srows {
        let at = (r * 37 + 11) % svocab;
        probs[r * svocab + at] = 0.999f32;
        peak.push(at as i32);
    }
    let d_probs = s.clone_htod(&probs)?;
    let d_pick = s.clone_htod(&vec![-1i32; srows])?;
    let d_rep = s.clone_htod(&vec![-1i32; srows])?;
    let mut d_hist = s.alloc_zeros::<i32>(svocab)?;
    let d_ctr = s.clone_htod(&[0u64])?;
    for (out, track) in [(&d_pick, 1i32), (&d_rep, 0i32)] {
        unsafe {
            s.launch_builder(&categorical)
                .arg(&d_probs)
                .arg(out)
                .arg(&(srows as i32))
                .arg(&(svocab as i64))
                .arg(&1234u64)
                .arg(&9u64)
                .arg(&d_ctr)
                .arg(&256i32)
                .arg(&mut d_hist)
                .arg(&track)
                .launch(crate::backend::gpu::ops::common::grid(srows, 256u32))?;
        }
    }
    let picks = s.clone_dtoh(&d_pick)?;
    let rep = s.clone_dtoh(&d_rep)?;
    let hist = s.clone_dtoh(&d_hist)?;
    let hits = picks.iter().zip(&peak).filter(|(a, b)| a == b).count();
    ensure!(
        hits * 200 >= srows * 199 && picks == rep && picks.iter().all(|&p| hist[p as usize] == 1)
    );
    let mut gap_row = vec![f32::from_bits(0x3a7f_4090); svocab];
    gap_row[svocab - 1] = f32::from_bits(0x3b7f_4024);
    let d_gap = s.clone_htod(&gap_row)?;
    let d_gap_pick = s.clone_htod(&[-1i32])?;
    for vt in [256u32, 1024u32] {
        unsafe {
            s.launch_builder(&categorical)
                .arg(&d_gap)
                .arg(&d_gap_pick)
                .arg(&1i32)
                .arg(&(svocab as i64))
                .arg(&0u64)
                .arg(&38471471u64)
                .arg(&d_ctr)
                .arg(&(vt as i32))
                .arg(&mut d_hist)
                .arg(&0i32)
                .launch(crate::backend::gpu::ops::common::grid(1, vt))?;
        }
        ensure!(
            s.clone_dtoh(&d_gap_pick)?[0] == 1023,
            "gap pick failed at vt={vt}"
        );
    }
    let odd_vocab = 263usize;
    let odd_rows = 8usize;
    let mut odd_host = vec![0.0f32; 1 + odd_rows * odd_vocab];
    for r in 0..odd_rows {
        for c in 0..odd_vocab {
            if c % 5 != 0 && c < 200 {
                odd_host[1 + r * odd_vocab + c] = 0.05f32 + 0.01f32 * ((r + c) % 7) as f32;
            }
        }
    }
    let d_odd = s.clone_htod(&odd_host)?;
    for vt in [32u32, 1024u32] {
        let d_oo = s.clone_htod(&vec![-1i32; odd_rows])?;
        let d_or = s.clone_htod(&vec![-1i32; odd_rows])?;
        for out in [&d_oo, &d_or] {
            unsafe {
                s.launch_builder(&categorical)
                    .arg(&d_odd.slice(1..))
                    .arg(out)
                    .arg(&(odd_rows as i32))
                    .arg(&(odd_vocab as i64))
                    .arg(&99u64)
                    .arg(&3u64)
                    .arg(&d_ctr)
                    .arg(&(vt as i32))
                    .arg(&mut d_hist)
                    .arg(&0i32)
                    .launch(crate::backend::gpu::ops::common::grid(odd_rows, vt))?;
            }
        }
        let pa = s.clone_dtoh(&d_oo)?;
        ensure!(pa == s.clone_dtoh(&d_or)?);
        ensure!(
            pa.iter()
                .all(|&p| (0..odd_vocab as i32).contains(&p) && p % 5 != 0 && p < 200)
        );
    }
    let mut zero_lane_row = vec![0.0f32; 1 + 32];
    zero_lane_row[1..].fill(0.1f32);
    zero_lane_row[1 + 13] = 0.0f32;
    let d_zero_row = s.clone_htod(&zero_lane_row)?;
    let d_zero_ctr = s.clone_htod(&[0u64])?;
    let d_zero_pick = s.clone_htod(&[-1i32])?;
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_zero_row.slice(1..))
            .arg(&d_zero_pick)
            .arg(&1i32)
            .arg(&32i64)
            .arg(&1035531u64)
            .arg(&0u64)
            .arg(&d_zero_ctr)
            .arg(&32i32)
            .arg(&mut d_hist)
            .arg(&0i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 32))?;
    }
    let zero_pick = s.clone_dtoh(&d_zero_pick)?[0];
    ensure!(
        zero_pick >= 0 && zero_pick != 13 && zero_lane_row[1 + zero_pick as usize] > 0.0f32,
        "categorical_sample_rows picked zero-mass lane {zero_pick} on Hillis-Steele boundary"
    );
    let mut zero_f4_row = vec![0.025f32; 128];
    zero_f4_row[52..56].fill(0.0f32);
    let d_zero_f4 = s.clone_htod(&zero_f4_row)?;
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_zero_f4)
            .arg(&d_zero_pick)
            .arg(&1i32)
            .arg(&128i64)
            .arg(&1035531u64)
            .arg(&0u64)
            .arg(&d_zero_ctr)
            .arg(&32i32)
            .arg(&mut d_hist)
            .arg(&0i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 32))?;
    }
    let zero_f4_pick = s.clone_dtoh(&d_zero_pick)?[0];
    ensure!(
        zero_f4_pick >= 0
            && !(52..56).contains(&zero_f4_pick)
            && zero_f4_row[zero_f4_pick as usize] > 0.0f32,
        "categorical_sample_rows picked zero float4 lane {zero_f4_pick}"
    );
    let mut two_warp = vec![0.0f32; 256];
    two_warp[..128].fill(0.1f32);
    let d_two_warp = s.clone_htod(&two_warp)?;
    for seed in 0..8u64 {
        unsafe {
            s.launch_builder(&categorical)
                .arg(&d_two_warp)
                .arg(&d_zero_pick)
                .arg(&1i32)
                .arg(&256i64)
                .arg(&seed)
                .arg(&0u64)
                .arg(&d_zero_ctr)
                .arg(&64i32)
                .arg(&mut d_hist)
                .arg(&0i32)
                .launch(crate::backend::gpu::ops::common::grid(1, 64))?;
        }
        let p2 = s.clone_dtoh(&d_zero_pick)?[0];
        ensure!(
            (0..128).contains(&p2) && two_warp[p2 as usize] > 0.0f32,
            "categorical_sample_rows entered zero trailing warp seed={seed} pick={p2}"
        );
    }
    println!(
        "SAMPLE_ROCM_CATEGORICAL_PARITY hits={hits}/{srows} gap_1023=ok odd_263=ok zero_lane_pick={zero_pick} zero_f4_pick={zero_f4_pick}"
    );
    Ok(())
}
