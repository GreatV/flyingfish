    #[cfg(feature = "cuda")]
    use crate::test_support::sass::cuobjdump_bin;

    #[cfg(feature = "cuda")]
    use crate::test_support::sass::function_sass;

    #[cfg(feature = "cuda")]
    #[test]
    fn convrot_product_sass_is_imma16832() -> Result<()> {
        let sms = crate::backend::cuda::cubin::arches();
        ensure!(!sms.is_empty(), "convrot cubin missing");
        for &sm in sms {
            let bytes = crate::backend::cuda::cubin::bytes("convrot", sm)
                .with_context(|| format!("convrot cubin sm_{sm}"))?;
            let path = std::env::temp_dir()
                .join(format!("convrot-product-{}-{sm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).context("convrot cubin")?;
            let output = std::process::Command::new(cuobjdump_bin())
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump")?;
            let resources = std::process::Command::new(cuobjdump_bin())
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump resources")?;
            let _ = std::fs::remove_file(&path);
            let text = String::from_utf8_lossy(&output.stdout);
            let err = String::from_utf8_lossy(&output.stderr);
            ensure!(
                output.status.success(),
                "cuobjdump sm_{sm} status {} {err}",
                output.status
            );
            let usage = String::from_utf8_lossy(&resources.stdout);
            let usage_err = String::from_utf8_lossy(&resources.stderr);
            ensure!(
                resources.status.success(),
                "cuobjdump resources sm_{sm} status {} {usage_err}",
                resources.status
            );
            let mut kernels = vec![
                ("convrot_product", 32, 54, 0, 2),
                ("convrot_product_n_fast_ldsm", 32, 6, 12, 2),
            ];
            let mut absent = Vec::new();
            if sm >= 80 {
                kernels.extend_from_slice(&[
                    ("convrot_product_m_fast_s2", 32, 6, 12, 6),
                    ("convrot_product_m_fast_s3", 32, 6, 12, 4),
                    ("convrot_product_m_fast_s4", 32, 6, 12, 4),
                ]);
                absent.push("convrot_product_m_fast");
                if matches!(sm, 120 | 121) {
                    // Peeled kt=0 + steady-state loop: 2*(32 IMMA, 12 LDSM, 1 BAR) and 3*3 @!PT LDS RZ cp.async placeholders.
                    kernels.push(("convrot_product_m_fast_one_barrier", 64, 9, 24, 2));
                } else {
                    absent.push("convrot_product_m_fast_one_barrier");
                }
            } else {
                absent.extend_from_slice(&[
                    "convrot_product_m_fast",
                    "convrot_product_m_fast_one_barrier",
                    "convrot_product_m_fast_s2",
                    "convrot_product_m_fast_s3",
                    "convrot_product_m_fast_s4",
                ]);
            }
            if sm >= 80 {
                kernels.extend_from_slice(&[
                    ("convrot_product_n_fast_swizzled", 32, 6, 12, 2),
                    ("convrot_product_n_fast_swizzled_s3", 32, 6, 12, 2),
                    ("convrot_product_n_fast_swizzled_s4", 32, 6, 12, 2),
                ]);
            } else if sm >= 75 {
                kernels.push(("convrot_product_n_fast_swizzled", 128, 6, 12, 2));
                absent.extend_from_slice(&[
                    "convrot_product_n_fast_swizzled_s3",
                    "convrot_product_n_fast_swizzled_s4",
                ]);
            }
            for name in absent {
                ensure!(
                    function_sass(&text, name).is_none(),
                    "sm_{sm} unexpectedly contains unreachable {name}"
                );
            }
            for (name, want_imma, want_lds, want_ldsm, want_bars) in kernels {
                let body = function_sass(&text, name)
                    .with_context(|| format!("{name} missing from cuobjdump"))?;
                let ops = sass_ops(body);
                let count = |op| ops.iter().filter(|&&code| code == op).count();
                let imma = count("IMMA.16832.S8.S8");
                let lds = count("LDS");
                let ldsm = count("LDSM.16.M88.4");
                let barriers = ops
                    .iter()
                    .filter(|code| code.starts_with("BAR.SYNC"))
                    .count();
                let spills = ops
                    .iter()
                    .filter(|code| {
                        **code == "STL"
                            || code.starts_with("STL.")
                            || **code == "LDL"
                            || code.starts_with("LDL.")
                    })
                    .count();
                let (reg, stack, local) = function_resources(&usage, name)
                    .with_context(|| format!("sm_{sm} {name} resources"))?;
                if sm < 80 {
                    if sm >= 75 {
                        let imma8816 = count("IMMA.8816.S8.S8");
                        let ldg = body.matches("LDG.E.CONSTANT").count();
                        let f2f_f16 = body.matches("F2F.F16.F32").count();
                        println!(
                            "CONVROT_PRODUCT_SASS sm_{sm} {name} IMMA8816={imma8816} LDS={lds} LDSM={ldsm} BAR={barriers} LDG={ldg} F2F_F16={f2f_f16} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
                        );
                        ensure!(
                            imma8816 == 128
                                && ldsm == want_ldsm
                                && barriers == want_bars
                                && ldg == 20
                                && f2f_f16 >= 1
                                && reg <= 124
                                && stack == 0
                                && local == 0
                                && spills == 0,
                            "sm_{sm} {name} IMMA8816={imma8816} LDS={lds} LDSM={ldsm} BAR={barriers} LDG={ldg} F2F_F16={f2f_f16} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
                        );
                    } else {
                        let trap = count("BPT.TRAP");
                        println!(
                            "CONVROT_PRODUCT_SASS sm_{sm} {name} IMMA={imma} TRAP={trap} REG={reg} STACK={stack} LOCAL={local}"
                        );
                        ensure!(
                            imma == 0 && trap >= 1 && reg <= 124 && stack == 0 && local == 0,
                            "sm_{sm} {name} IMMA={imma} TRAP={trap} REG={reg} STACK={stack} LOCAL={local}"
                        );
                    }
                    continue;
                }
                ensure!(
                    imma == want_imma
                        && lds == want_lds
                        && ldsm == want_ldsm
                        && barriers == want_bars,
                    "sm_{sm} {name} IMMA={imma} LDS={lds} LDSM={ldsm} BAR={barriers}"
                );
                if name == "convrot_product_m_fast_one_barrier" {
                    let scalar_lds = body
                        .lines()
                        .filter(|line| {
                            line.contains(" LDS ") && !line.contains("@!PT LDS RZ, [RZ]")
                        })
                        .count();
                    ensure!(
                        scalar_lds == 0,
                        "sm_{sm} {name} unexpected scalar LDS={scalar_lds}"
                    );
                }
                if name.starts_with("convrot_product_m_fast") {
                    ensure!(
                        body.contains("SR_CTAID.Z"),
                        "sm_{sm} {name} missing SR_CTAID.Z stripe index"
                    );
                }
                if name.starts_with("convrot_product_m_fast_s") {
                    let stg128 = count("STG.E.128");
                    let lds128 = count("LDS.128");
                    ensure!(
                        stg128 == 8 && lds128 == 8,
                        "sm_{sm} {name} STG128={stg128} LDS128={lds128}"
                    );
                }
                let ldg = body.matches("LDG.E.CONSTANT").count();
                ensure!(ldg == 20, "sm_{sm} {name} scale LDG.E.CONSTANT {ldg}");
                ensure!(
                    reg <= 124 && stack == 0 && local == 0 && spills == 0,
                    "sm_{sm} {name} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
                println!(
                    "CONVROT_PRODUCT_SASS sm_{sm} {name} IMMA={imma} LDS={lds} LDSM={ldsm} BAR={barriers} LDG={ldg} REG={reg} STACK={stack} LOCAL={local}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    use crate::test_support::sass::sass_ops;

    #[cfg(feature = "cuda")]
    #[test]
    fn convrot_fwht_sass_is_register_butterfly_and_spill_free() -> Result<()> {
        let sms = crate::backend::cuda::cubin::arches();
        ensure!(!sms.is_empty(), "convrot cubin missing");
        let kernels = [
            "convrot_fwht_quantize_1",
            "convrot_fwht_quantize_2",
            "convrot_fwht_quantize_4",
            "convrot_fwht_quantize_silu_1",
            "convrot_fwht_quantize_silu_2",
            "convrot_fwht_quantize_silu_4",
            "convrot_fwht_quantize_smem",
            "convrot_fwht_quantize_silu_smem",
        ];
        for &sm in sms {
            let bytes = crate::backend::cuda::cubin::bytes("convrot", sm)
                .with_context(|| format!("convrot cubin sm_{sm}"))?;
            let path = std::env::temp_dir()
                .join(format!("convrot-fwht-{}-{sm}.cubin", std::process::id()));
            std::fs::write(&path, bytes).context("convrot cubin")?;
            let output = std::process::Command::new(cuobjdump_bin())
                .arg("-sass")
                .arg(&path)
                .output()
                .context("cuobjdump")?;
            let resources = std::process::Command::new(cuobjdump_bin())
                .arg("-res-usage")
                .arg(&path)
                .output()
                .context("cuobjdump resources")?;
            let _ = std::fs::remove_file(&path);
            let text = String::from_utf8_lossy(&output.stdout);
            let err = String::from_utf8_lossy(&output.stderr);
            ensure!(
                output.status.success(),
                "cuobjdump sm_{sm} status {} {err}",
                output.status
            );
            let usage = String::from_utf8_lossy(&resources.stdout);
            let usage_err = String::from_utf8_lossy(&resources.stderr);
            ensure!(
                resources.status.success(),
                "cuobjdump resources sm_{sm} status {} {usage_err}",
                resources.status
            );
            for name in kernels {
                let body = function_sass(&text, name)
                    .with_context(|| format!("sm_{sm} {name} missing from cuobjdump"))?;
                let ops = sass_ops(body);
                let is_global_vec =
                    |op: &str, base: &str| op == base || op.strip_prefix(base) == Some(".SYS");
                let ldg128 = ops
                    .iter()
                    .filter(|op| is_global_vec(op, "LDG.E.128"))
                    .count();
                let stg64 = ops
                    .iter()
                    .filter(|op| is_global_vec(op, "STG.E.64"))
                    .count();
                let shfl = ops.iter().filter(|op| op.starts_with("SHFL")).count();
                let hmma = ops.iter().filter(|op| op.starts_with("HMMA")).count();
                let (reg, stack, local) = function_resources(&usage, name)
                    .with_context(|| format!("sm_{sm} {name} resources"))?;
                println!(
                    "CONVROT_FWHT_SASS sm_{sm} {name} LDG.E.128={ldg128} STG.E.64={stg64} SHFL={shfl} HMMA={hmma} REG={reg} STACK={stack} LOCAL={local}"
                );
                ensure!(
                    ldg128 >= 1 && stg64 >= 1 && shfl >= 1 && hmma == 0 && stack == 0 && local == 0,
                    "sm_{sm} {name} LDG.E.128={ldg128} STG.E.64={stg64} SHFL={shfl} HMMA={hmma} REG={reg} STACK={stack} LOCAL={local}"
                );
                if sm < 80 {
                    // sm_75 ptxas lowers cvt.f32.f16 to HADD2.F32 Rd, Rs.H{0|1}, -RZ.H0_H0.
                    let f16_load =
                        body.matches("HADD2.F32").count() + body.matches("F2F.F32.F16").count();
                    ensure!(
                        f16_load >= 8,
                        "sm_{sm} {name} missing FP16 load conversion HADD2.F32/F2F.F32.F16 ({f16_load})"
                    );
                }
            }
            for removed in [
                "convrot_hadamard_table",
                "convrot_group_dot",
                "convrot_group_dot_32",
                "convrot_group_dot_silu",
                "convrot_group_dot_silu_32",
                "convrot_quantize",
            ] {
                ensure!(
                    function_sass(&text, removed).is_none(),
                    "sm_{sm} obsolete kernel {removed} still present"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    use crate::test_support::sass::function_resources;

    #[cfg(feature = "rocm")]
    use crate::test_support::sass::rocm_llvm_bin;

    #[cfg(feature = "rocm")]
    use crate::test_support::sass::rocm_kernel_disasm;

    #[cfg(feature = "rocm")]
    fn rocm_kernel_metadata(notes: &str, name: &str) -> Result<(u32, u32)> {
        let block = notes
            .split("\n  - .")
            .find(|chunk| {
                chunk
                    .lines()
                    .any(|line| line.trim().strip_prefix(".name:").map(str::trim) == Some(name))
            })
            .with_context(|| format!("{name} missing from llvm-readelf --notes"))?;
        let field = |key: &str| -> Result<u32> {
            block
                .lines()
                .find_map(|line| {
                    line.trim()
                        .strip_prefix(key)
                        .and_then(|rest| rest.trim().parse().ok())
                })
                .with_context(|| format!("missing {key} for {name}"))
        };
        Ok((
            field(".vgpr_count:")?,
            field(".private_segment_fixed_size:")?,
        ))
    }

    #[cfg(feature = "rocm")]
    #[test]
    fn convrot_rocm_hsaco_is_wmma_and_spill_free() -> Result<()> {
        let arches: Vec<&str> = crate::backend::cuda::cubin::rocm_arches()
            .iter()
            .copied()
            .filter(|arch| arch.starts_with("gfx11"))
            .collect();
        ensure!(!arches.is_empty(), "convrot gfx11 hsaco missing");
        for arch in arches {
            let bytes = crate::backend::cuda::cubin::rocm_bytes("convrot", arch)
                .with_context(|| format!("convrot hsaco {arch}"))?;
            let pid = std::process::id();
            let hsaco = std::env::temp_dir().join(format!("convrot-{pid}-{arch}.hsaco"));
            let elf = std::env::temp_dir().join(format!("convrot-{pid}-{arch}.elf"));
            std::fs::write(&hsaco, bytes).context("write convrot hsaco")?;
            let unbundle = std::process::Command::new(rocm_llvm_bin("clang-offload-bundler"))
                .arg("--type=o")
                .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
                .arg(format!("--input={}", hsaco.display()))
                .arg(format!("--output={}", elf.display()))
                .arg("--unbundle")
                .output()
                .context("clang-offload-bundler")?;
            let _ = std::fs::remove_file(&hsaco);
            ensure!(
                unbundle.status.success(),
                "clang-offload-bundler {arch} failed: {}",
                String::from_utf8_lossy(&unbundle.stderr)
            );
            let disasm = std::process::Command::new(rocm_llvm_bin("llvm-objdump"))
                .arg("--disassemble")
                .arg(format!("--mcpu={arch}"))
                .arg(&elf)
                .output()
                .context("llvm-objdump")?;
            let notes = std::process::Command::new(rocm_llvm_bin("llvm-readelf"))
                .arg("--notes")
                .arg(&elf)
                .output()
                .context("llvm-readelf")?;
            let _ = std::fs::remove_file(&elf);
            ensure!(
                disasm.status.success() && notes.status.success(),
                "llvm-objdump/llvm-readelf {arch} failed"
            );
            let disasm_text = String::from_utf8_lossy(&disasm.stdout);
            let notes_text = String::from_utf8_lossy(&notes.stdout);
            for (name, max_vgprs) in [
                ("convrot_fwht_quantize_1", 96u32),
                ("convrot_fwht_quantize_2", 128),
                ("convrot_fwht_quantize_4", 160),
                ("convrot_fwht_quantize_silu_1", 96),
                ("convrot_fwht_quantize_silu_2", 128),
                ("convrot_fwht_quantize_silu_4", 160),
                ("convrot_fwht_quantize_smem", 96),
                ("convrot_fwht_quantize_silu_smem", 96),
            ] {
                let body = rocm_kernel_disasm(&disasm_text, name)
                    .with_context(|| format!("{arch} {name} missing from llvm-objdump"))?;
                let bf16 = body.matches("v_wmma_f32_16x16x16_bf16").count();
                let scratch =
                    body.matches("scratch_load").count() + body.matches("scratch_store").count();
                let (vgprs, priv_bytes) = rocm_kernel_metadata(&notes_text, name)?;
                println!(
                    "CONVROT_FWHT_ISA {arch} {name} BF16_WMMA={bf16} VGPR={vgprs} PRIV={priv_bytes} SCRATCH={scratch}"
                );
                ensure!(
                    bf16 == 0 && vgprs <= max_vgprs && priv_bytes == 0 && scratch == 0,
                    "{arch} {name} BF16_WMMA={bf16} VGPR={vgprs} PRIV={priv_bytes} SCRATCH={scratch}"
                );
            }
            for name in [
                "convrot_product",
                "convrot_product_m_fast",
                "convrot_product_n_fast_ldsm",
            ] {
                let body = rocm_kernel_disasm(&disasm_text, name)
                    .with_context(|| format!("{arch} {name} missing from llvm-objdump"))?;
                let iu8 = body.matches("v_wmma_i32_16x16x16_iu8").count();
                let ds_ld128 = body.matches("ds_load_b128").count();
                let barriers = body.matches("s_barrier").count();
                let scratch =
                    body.matches("scratch_load").count() + body.matches("scratch_store").count();
                let (vgprs, priv_bytes) = rocm_kernel_metadata(&notes_text, name)?;
                println!(
                    "CONVROT_PRODUCT_ISA {arch} {name} IU8_WMMA={iu8} DS_LD128={ds_ld128} BAR={barriers} VGPR={vgprs} PRIV={priv_bytes} SCRATCH={scratch}"
                );
                ensure!(
                    iu8 == 32
                        && ds_ld128 == 24
                        && barriers == 2
                        && vgprs <= 216
                        && priv_bytes == 0
                        && scratch == 0,
                    "{arch} {name} IU8_WMMA={iu8} DS_LD128={ds_ld128} BAR={barriers} VGPR={vgprs} PRIV={priv_bytes} SCRATCH={scratch}"
                );
            }
        }
        Ok(())
    }

