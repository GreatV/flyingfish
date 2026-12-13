use super::*;

#[test]
fn packing_pads_each_image_to_the_key_tile() {
    let packing = PatchPacking::build(&[
        PatchGrid { h: 64, w: 64 },
        PatchGrid { h: 10, w: 28 },
        PatchGrid { h: 16, w: 16 },
    ])
    .unwrap();
    // 4096 is tile-aligned; 280 pads to 320; 256 is tile-aligned.
    assert_eq!(packing.real_rows(), 4632);
    assert_eq!(packing.padded_rows(), 4672);
    assert_eq!(packing.images(), 3);
    assert_eq!(packing.grids().len(), 3);
    assert_eq!(packing.cu_seqlens(), [0, 4096, 4376, 4632]);
    assert_eq!(packing.k_bases(), [0, 4096, 4416, 4672]);
    for base in packing.k_bases() {
        assert_eq!(base % KT as i32, 0, "key base must be tile-aligned");
    }
    for (r, p) in [(6144, 6144), (4632, 4672)] {
        let plane = u64::from(r) * u64::from(HIDDEN) * 2;
        let padded = u64::from(p) * u64::from(HIDDEN) * 2;
        assert_eq!(attn_layout(r, p, true).unwrap(), (plane, plane + padded));
        assert_eq!(attn_layout(r, p, false).unwrap(), (0, padded));
    }
    assert!(attn_layout(65, 64, true).is_err());
    assert!(PatchPacking::build(&[]).is_err());
    assert!(PatchPacking::build(&[PatchGrid { h: 3, w: 4 }]).is_err());
}

#[test]
#[ignore = "requires a CUDA lease"]
fn vision_key_plane_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    use crate::backend::cuda::contracts::view;
    let device = Device::new(0)?;
    let s = &device.stream;
    let compact = cubin::module(&device.ctx, "vision_rope")?.load_function("vision_rope_kernel")?;
    for grids in [
        vec![PatchGrid { h: 96, w: 74 }],
        vec![PatchGrid { h: 4, w: 6 }, PatchGrid { h: 8, w: 8 }],
    ] {
        let packing = PatchPacking::build(&grids)?;
        let r = packing.real_rows();
        let p = packing.padded_rows();
        let n = (HQ * r * D) as usize;
        let np = (HQ * p * D) as usize;
        let values = |len: usize, mul: usize| {
            (0..len)
                .map(|i| {
                    let value = ((i * mul % 251) as f32 - 125.0) / 128.0;
                    if device.info.arch.fp16_stored_half() {
                        bf16::from_bits(half::f16::from_f32(value).to_bits())
                    } else {
                        bf16::from_f32(value)
                    }
                })
                .collect::<Vec<_>>()
        };
        let q = s.clone_htod(&values(n, 13))?;
        let k = s.clone_htod(&values(n, 19))?;
        let v = s.clone_htod(&values(np, 23))?;
        let mut o = s.alloc_zeros::<bf16>(n)?;
        let bind = |input_q: &CudaSlice<bf16>| -> Result<_> {
            Ok(VisionAttnBindings {
                q_in: view(
                    input_q,
                    s,
                    0,
                    [HQ, r, D],
                    [u64::from(r * D), u64::from(D), 1],
                )?,
                k_in: view(&k, s, 0, [HQ, r, D], [u64::from(r * D), u64::from(D), 1])?,
                v: view(&v, s, 0, [HQ, p, D], [u64::from(p * D), u64::from(D), 1])?,
                o: TensorMut(view(
                    &o,
                    s,
                    0,
                    [r, HQ, D],
                    [u64::from(HQ * D), u64::from(D), 1],
                )?),
            })
        };
        let plan = VisionAttnOps::prepare(&device, &VisionSpec::q38(), &packing, bind(&q)?)?;
        let guard = bf16::from_bits(0x5aa5);
        let words = plan.scratch_bytes as usize / 2;
        let scratch = s.clone_htod(&vec![guard; words + 128])?;
        let (ptr, _hold) = scratch.device_ptr(s);
        VisionAttnOps::run(
            &plan,
            s,
            Scratch {
                ptr,
                bytes: plan.scratch_bytes,
            },
        )?;
        let actual = s.clone_dtoh(&o)?;
        assert!(actual.windows(2).any(|w| w[0].to_bits() != w[1].to_bits()));
        assert!(actual.iter().all(|word| {
            if device.info.arch.fp16_stored_half() {
                half::f16::from_bits(word.to_bits()).is_finite()
            } else {
                word.is_finite()
            }
        }));
        assert!(
            VisionAttnOps::run(
                &plan,
                s,
                Scratch {
                    ptr,
                    bytes: plan.scratch_bytes - 1
                }
            )
            .is_err()
        );
        let contents = s.clone_dtoh(&scratch)?;
        ensure!(
            contents[words..]
                .iter()
                .all(|x| x.to_bits() == guard.to_bits()),
            "attention scratch overrun"
        );
        let mut rq = s.alloc_zeros::<bf16>(n)?;
        let mut rk = s.alloc_zeros::<bf16>(n)?;
        unsafe {
            s.launch_builder(&compact)
                .arg(&q)
                .arg(&k)
                .arg(&mut rq)
                .arg(&mut rk)
                .arg(&plan.cu)
                .arg(&plan.grid_h)
                .arg(&plan.grid_w)
                .arg(&(packing.images() as i32))
                .arg(&(r as i32))
                .launch(plan.rope_cfg)?;
        }
        let rotated_q = s.clone_dtoh(&rq)?;
        ensure!(
            contents[..n]
                .iter()
                .zip(&rotated_q)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "compact Q differs"
        );
        let rotated = s.clone_dtoh(&rk)?;
        let mut padded = vec![guard; np];
        for h in 0..HQ as usize {
            for (image, w) in packing.cu_seqlens().windows(2).enumerate() {
                let first = (h * r as usize + w[0] as usize) * D as usize;
                let dst = (h * p as usize + packing.k_bases()[image] as usize) * D as usize;
                let width = (w[1] - w[0]) as usize * D as usize;
                padded[dst..dst + width].copy_from_slice(&rotated[first..first + width]);
            }
        }
        let offset = plan.off_k_pad as usize / 2;
        ensure!(
            contents[offset..offset + np]
                .iter()
                .zip(&padded)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "padded K or guard words differ"
        );
        let independent = VisionAttnOps::prepare(
            &device,
            &VisionSpec {
                rope: false,
                ..VisionSpec::q38()
            },
            &packing,
            bind(&rq)?,
        )?;
        let reference_k = s.clone_htod(&padded)?;
        let (ptr, _hold) = reference_k.device_ptr(s);
        VisionAttnOps::run(
            &independent,
            s,
            Scratch {
                ptr,
                bytes: (np * 2) as u64,
            },
        )?;
        ensure!(
            s.clone_dtoh(&o)?
                .iter()
                .zip(&actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "padded attention output differs"
        );
        if packing.images() > 1 {
            let mut invalid = packing.clone();
            invalid.k_bases[1] -= 1;
            assert!(
                VisionAttnOps::prepare(&device, &VisionSpec::q38(), &invalid, bind(&q)?).is_err()
            );
        }
        if r != p {
            for invalid_ptr in [plan.bindings.q_in.ptr, ptr + 2] {
                let bad = Scratch {
                    ptr: invalid_ptr,
                    bytes: plan.scratch_bytes,
                };
                assert!(VisionAttnOps::run(&plan, s, bad).is_err());
            }
        }
        s.memset_zeros(&mut o)?;
        device.finish_upload()?;
        let replay = s.clone_htod(&vec![guard; words + 128])?;
        let replay_ptr = replay.device_ptr(s).0;
        let graph = crate::backend::cuda::testing::capture(s, || {
            VisionAttnOps::run(
                &plan,
                s,
                Scratch {
                    ptr: replay_ptr,
                    bytes: plan.scratch_bytes,
                },
            )
        })?;
        graph.launch()?;
        let graph_words = s.clone_dtoh(&replay)?;
        ensure!(
            graph_words
                .iter()
                .zip(&contents)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "captured workspace differs"
        );
        ensure!(
            s.clone_dtoh(&o)?
                .iter()
                .zip(&actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "captured attention differs"
        );
        println!(
            "VISION_PADDED_KEY_PASS rows={r} padded={p} images={} scratch={} eager_graph_word_diffs=0",
            packing.images(),
            plan.scratch_bytes
        );
    }
    Ok(())
}

#[test]
fn vision_spec_and_merger_validation_reject_overflow_non_dense_and_overlaps() -> Result<()> {
    assert_eq!(
        VisionMergerOps::workspace(&VisionSpec::q38(), 4096)?.bytes,
        2 * 4096 * 1152 * 2
    );
    assert!(VisionMergerOps::workspace(&VisionSpec::q38(), 4095).is_err());
    assert!(
        VisionSpec {
            hidden: 0x4000_0001,
            merge: 2,
            merger_fc1: 4,
            ..VisionSpec::q38()
        }
        .validate()
        .is_err()
    );
    assert!(
        VisionSpec {
            hidden: 1,
            merge: 65_537,
            merger_fc1: 131_073,
            rope: false,
            ..VisionSpec::q38()
        }
        .validate()
        .is_err()
    );
    assert!(
        VisionSpec {
            merge: 4,
            merger_fc1: HIDDEN * 16,
            rope: true,
            ..VisionSpec::q38()
        }
        .validate()
        .is_err()
    );
    VisionSpec {
        merge: 4,
        merger_fc1: HIDDEN * 16,
        rope: false,
        ..VisionSpec::q38()
    }
    .validate()?;

    let huge_spec = VisionSpec {
        hidden: 3_037_000_500,
        merge: 1,
        merger_fc1: 3_037_000_500,
        rope: false,
        ..VisionSpec::q38()
    };
    assert!(VisionMergerOps::workspace(&huge_spec, 3_037_000_500).is_err());
    assert!(VisionMergerOps::workspace(&VisionSpec::q38(), 0x8000_0000).is_err());
    let grouped = VisionSpec {
        merger_norm: MergerNorm::Grouped,
        ..VisionSpec::q38()
    };
    assert!(VisionMergerOps::workspace(&grouped, 0x8000_0000).is_ok());

    // Disjoint synthetic bindings & scratch: 4 rows, hidden=1152, fc1=4608, fc2=5120.
    let spec = VisionSpec::q38();
    let rows = 4u32;
    let tokens = 1u32;
    let mut next = 1u64 << 32;
    let mut alloc = |bytes: u64| -> u64 {
        let ptr = next;
        next += bytes.div_ceil(WS_ALIGN) * WS_ALIGN;
        ptr
    };
    let t2 = |ptr: u64, r: u32, c: u32| -> Result<Tensor<bf16, 2>> {
        let span = u64::from(r) * u64::from(c) * 2;
        unsafe { Tensor::new(ptr, [r, c], [u64::from(c), 1], span) }
    };
    let t1 = |ptr: u64, n: u32| -> Result<Tensor<bf16, 1>> {
        unsafe { Tensor::new(ptr, [n], [1], u64::from(n) * 2) }
    };
    let x_ptr = alloc(u64::from(rows) * u64::from(spec.hidden) * 2);
    let nw_ptr = alloc(u64::from(spec.hidden) * 2);
    let nb_ptr = alloc(u64::from(spec.hidden) * 2);
    let fc1_w_ptr = alloc(u64::from(spec.merger_fc1) * u64::from(spec.merger_fc1) * 2);
    let fc1_b_ptr = alloc(u64::from(spec.merger_fc1) * 2);
    let fc2_w_ptr = alloc(u64::from(spec.merger_fc2) * u64::from(spec.merger_fc1) * 2);
    let fc2_b_ptr = alloc(u64::from(spec.merger_fc2) * 2);
    let out_ptr = alloc(u64::from(tokens) * u64::from(spec.merger_fc2) * 2);
    let scratch_bytes = VisionMergerOps::workspace(&spec, rows)?.bytes;
    let scratch_ptr = alloc(scratch_bytes);

    let make = || -> Result<VisionMergerBindings> {
        Ok(VisionMergerBindings {
            x: t2(x_ptr, rows, spec.hidden)?,
            norm_w: t1(nw_ptr, spec.hidden)?,
            norm_b: t1(nb_ptr, spec.hidden)?,
            fc1_w: t2(fc1_w_ptr, spec.merger_fc1, spec.merger_fc1)?,
            fc1_b: t1(fc1_b_ptr, spec.merger_fc1)?,
            fc2_w: t2(fc2_w_ptr, spec.merger_fc2, spec.merger_fc1)?,
            fc2_b: t1(fc2_b_ptr, spec.merger_fc2)?,
            out: TensorMut(t2(out_ptr, tokens, spec.merger_fc2)?),
        })
    };
    let valid = make()?;
    assert_eq!(validate_merger_bindings(&spec, &valid)?, (rows, tokens));
    validate_merger_scratch(
        &valid,
        &Scratch {
            ptr: scratch_ptr,
            bytes: scratch_bytes,
        },
        scratch_bytes,
    )?;

    // Non-dense norm_w, norm_b, and out are rejected at prepare.
    let mut bad_nw = make()?;
    bad_nw.norm_w = unsafe { Tensor::new(nw_ptr, [spec.hidden], [2], u64::from(spec.hidden) * 4)? };
    assert!(validate_merger_bindings(&spec, &bad_nw).is_err());
    let mut bad_nb = make()?;
    bad_nb.norm_b = unsafe { Tensor::new(nb_ptr, [spec.hidden], [2], u64::from(spec.hidden) * 4)? };
    assert!(validate_merger_bindings(&spec, &bad_nb).is_err());
    let mut bad_out_stride = make()?;
    bad_out_stride.out = TensorMut(unsafe {
        Tensor::new(
            out_ptr,
            [tokens, spec.merger_fc2],
            [u64::from(spec.merger_fc2) + 8, 1],
            u64::from(spec.merger_fc2 + 8) * 2,
        )?
    });
    assert!(validate_merger_bindings(&spec, &bad_out_stride).is_err());

    // out overlapping each binding is rejected.
    for alias in [
        x_ptr, nw_ptr, nb_ptr, fc1_w_ptr, fc1_b_ptr, fc2_w_ptr, fc2_b_ptr,
    ] {
        let mut aliased = make()?;
        aliased.out = TensorMut(t2(alias, tokens, spec.merger_fc2)?);
        assert!(validate_merger_bindings(&spec, &aliased).is_err());
    }

    // scratch overlapping fc1_w, fc2_w, or out is rejected.
    for bad_scratch in [fc1_w_ptr, fc2_w_ptr, out_ptr] {
        assert!(
            validate_merger_scratch(
                &valid,
                &Scratch {
                    ptr: bad_scratch,
                    bytes: scratch_bytes,
                },
                scratch_bytes,
            )
            .is_err()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA lease"]
fn vision_attn_and_rope_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    use crate::backend::cuda::contracts::view;
    let device = Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    device.finish_upload()?;
    let s = &device.stream;
    let pack = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }])?;
    let (r, p) = (packing.real_rows(), packing.padded_rows());
    let n = (HQ * r * D) as usize;
    let np = (HQ * p * D) as usize;
    let run_case = |rope: bool,
                    q_word: bf16,
                    row3_pair: Option<(bf16, bf16)>,
                    v_word: bf16,
                    graph: bool|
     -> Result<()> {
        let mut q_host = vec![pack(0.0); n];
        if let Some((q0, q1)) = row3_pair {
            let base = (3 * D) as usize;
            q_host[base] = q0;
            q_host[base + (D as usize / 2)] = q1;
        } else {
            q_host[0] = q_word;
        }
        let q = s.clone_htod(&q_host)?;
        let k = s.clone_htod(&q_host)?;
        let v = s.clone_htod(&vec![v_word; np])?;
        let o = s.alloc_zeros::<bf16>(n)?;
        let bindings = VisionAttnBindings {
            q_in: view(&q, s, 0, [HQ, r, D], [u64::from(r * D), u64::from(D), 1])?,
            k_in: view(&k, s, 0, [HQ, r, D], [u64::from(r * D), u64::from(D), 1])?,
            v: view(&v, s, 0, [HQ, p, D], [u64::from(p * D), u64::from(D), 1])?,
            o: TensorMut(view(
                &o,
                s,
                0,
                [r, HQ, D],
                [u64::from(HQ * D), u64::from(D), 1],
            )?),
        };
        let spec = VisionSpec {
            rope,
            ..VisionSpec::q38()
        };
        let plan = VisionAttnOps::prepare(&device, &spec, &packing, bindings)?;
        let scratch_buf = s.alloc_zeros::<u8>(plan.scratch_bytes as usize)?;
        let scratch = Scratch {
            ptr: scratch_buf.device_ptr(s).0,
            bytes: plan.scratch_bytes,
        };
        if graph {
            crate::backend::cuda::testing::capture(s, || VisionAttnOps::run(&plan, s, scratch))?
                .launch()?;
        } else {
            VisionAttnOps::run(&plan, s, scratch)?;
        }
        Ok(())
    };
    run_case(false, pack(65504.0), None, pack(65504.0), false)?;
    run_case(true, pack(65504.0), None, pack(65504.0), true)?;
    for graph in [false, true] {
        let rope_err = run_case(
            true,
            pack(0.0),
            Some((pack(65504.0), pack(-65504.0))),
            pack(1.0),
            graph,
        )
        .expect_err("vision RoPE overflow escaped");
        ensure!(
            format!("{rope_err:#}")
                .contains("vision RoPE FP16 output is non-finite or above 65504"),
            "unexpected vision RoPE fault graph={graph}: {rope_err:#}"
        );
        run_case(true, pack(65504.0), None, pack(65504.0), graph)?;
        for bad_v in [0x7e00u16, 0x7c00u16, 0xfc00u16] {
            let attn_err = run_case(false, pack(1.0), None, bf16::from_bits(bad_v), graph)
                .expect_err("vision attention nonfinite escaped");
            ensure!(
                format!("{attn_err:#}")
                    .contains("vision attention FP16 output is non-finite or above 65504"),
                "unexpected vision attention fault {bad_v:#x} graph={graph}: {attn_err:#}"
            );
            run_case(false, pack(65504.0), None, pack(65504.0), graph)?;
        }
    }
    Ok(())
}
