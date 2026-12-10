use super::*;

fn spec() -> Result<ModelSpec> {
    ModelSpec::deepseek_v41(
        &serde_json::from_str(include_str!(
            "../../../../../../../tests/data/deepseek41-flash-config.json"
        ))?,
        &serde_json::Value::Null,
    )
}

#[test]
#[ignore = "requires a CUDA or HIP device"]
fn dsa_selection_schedule_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let spec = spec()?;
    let owners = crate::backend::cuda::engine::mixer_state::latent_owners(&spec)?;
    let candidate = spec
        .deepseek_v41
        .as_ref()
        .unwrap()
        .candidate_source_layer_id as usize;
    let mut state = LatentCompressedState::new(&spec, 136, 1, s)?;
    let meta = s.clone_htod(&[2i32, 1, 3, 136, 1, 0, 0, 0])?;
    let seq = SeqRef {
        ptr: meta.device_ptr(s).0,
    };
    s.memcpy_htod(&[7u32], &mut state.generation)?;
    for kv in &mut state.kv {
        s.memcpy_htod(
            &[kv.owner as u32, 7, 3, 3 / kv.ratio as u32],
            &mut kv.ticket,
        )?;
    }
    let function = crate::backend::cuda::engine::cubin::module(&device.ctx, "latent_compress")?
        .load_function("latent_selection_ticket")?;
    let mut phases = Vec::new();
    let mut count = 0usize;
    for (layer, item) in owners.into_iter().enumerate() {
        let Some(owner) = item else { continue };
        let kv = state.kv.iter().find(|v| v.owner == owner.kv).unwrap();
        let index = state.index.iter().find(|v| v.owner == owner.index).unwrap();
        let source = layer == owner.index;
        let internal = (source && layer >= candidate).then(|| Ticket {
            sequence: seq,
            generation: state.generation.device_ptr(s).0,
            kv: kv.ticket.device_ptr(s).0,
            index: state.candidate_ticket.device_ptr(s).0,
            owners: LatentOwners {
                index: candidate,
                ..owner
            },
        });
        count += 1 + usize::from(source) + usize::from(internal.is_some());
        phases.push((
            Ticket {
                sequence: seq,
                generation: state.generation.device_ptr(s).0,
                kv: kv.ticket.device_ptr(s).0,
                index: index.ticket.device_ptr(s).0,
                owners: owner,
            },
            source,
            internal,
            layer == candidate,
        ));
    }
    assert_eq!(count, 51);
    let run = || -> Result<()> {
        for (ticket, source, internal, publish) in &phases {
            ticket.select(
                s,
                &function,
                source.then(|| {
                    || -> Result<()> {
                        if let Some(candidate) = internal {
                            candidate.run(s, &function, i32::from(*publish))?;
                        }
                        Ok(())
                    }
                }),
            )?;
        }
        Ok(())
    };
    run()?;
    for index in &state.index {
        let kv = phases
            .iter()
            .find(|p| p.0.owners.index == index.owner)
            .unwrap()
            .0
            .owners
            .kv;
        assert_eq!(
            s.clone_dtoh(&index.ticket)?,
            [index.owner as u32, kv as u32, 7, 2, 3]
        );
    }
    let graph = crate::backend::cuda::moe::testing::capture(s, run)?;
    for index in &mut state.index {
        s.memset_zeros(&mut index.ticket)?;
    }
    graph.launch()?;
    for index in &state.index {
        let words = s.clone_dtoh(&index.ticket)?;
        assert_eq!(words[0], index.owner as u32);
        assert_eq!(&words[2..], &[7, 2, 3]);
    }
    println!("PASS DSA selection schedule eager={count} graph={count}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "device validation runs in separate processes"]
fn dsa_selection_stale_tickets_gpu() -> Result<()> {
    if let Ok(kind) = std::env::var("D1_DSA_CONTROL") {
        ensure!(
            std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        return trap_control(&kind);
    }
    for (kind, launch_failed_only) in [
        ("wrong-kv-owner", false),
        ("wrong-index-owner", false),
        ("stale-prefix", false),
        ("stale-generation", false),
        ("stale-cursor", true),
    ] {
        let child = std::process::Command::new(std::env::current_exe()?)
            .args([
                concat!(module_path!(), "::dsa_selection_stale_tickets_gpu")
                    .split_once("::")
                    .expect("test crate module")
                    .1,
                "--exact",
                "--include-ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("D1_DSA_CONTROL", kind)
            .env("FF_DS41_GPU_WINDOW", "granted")
            .output()?;
        let output = format!(
            "{}{}",
            String::from_utf8_lossy(&child.stdout),
            String::from_utf8_lossy(&child.stderr)
        );
        println!("DSA_CONTROL {kind} rc={:?}\n{output}", child.status.code());
        let trapped = output.contains("CUDA_ERROR_LAUNCH_FAILED")
            || (!launch_failed_only && output.contains("CUDA_ERROR_ILLEGAL_INSTRUCTION"));
        ensure!(
            !child.status.success() && output.contains("DSA_CONTROL_ARMED") && trapped,
            "DSA stale ticket control {kind} escaped: {output}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn trap_control(kind: &str) -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let spec = spec()?;
    let mut state = LatentCompressedState::new(&spec, 136, 1, s)?;
    let mut meta = s.clone_htod(&[2i32, 1, 3, 136, 1, 0, 0, 0])?;
    let seq = SeqRef {
        ptr: meta.device_ptr(s).0,
    };
    let module = crate::backend::cuda::engine::cubin::module(&device.ctx, "latent_compress")?;
    let kv = &mut state.kv[0];
    s.memcpy_htod(&[2, 1, 3, 1], &mut kv.ticket)?;
    s.memcpy_htod(&[1], &mut kv.count)?;
    s.memcpy_htod(&[3], &mut kv.cursor)?;
    let index = &mut state.index[0];
    s.memcpy_htod(&[2, 2, 1, 2, 3], &mut index.ticket)?;
    println!("DSA_CONTROL_ARMED kind={kind}");
    if kind == "stale-cursor" {
        s.memcpy_htod(&[2, 1, 2, 1], &mut kv.ticket)?;
        s.memcpy_htod(&[2, 1, 3, 136, 1, 0, 0, 0], &mut meta)?;
        let scratch = Scratch::new(
            s,
            1,
            136,
            &crate::model_spec::DeepseekSelectionShape::IMPLEMENTED,
        )?;
        let frequencies = s.clone_htod(&[1.0f32; 32])?;
        let p = Publication {
            sequence: seq,
            generation: state.generation.device_ptr(s).0,
            ticket: kv.ticket.device_ptr(s).0,
            cursor: kv.cursor.device_ptr(s).0,
            count: kv.count.device_ptr(s).0,
            groups: scratch.group_meta.device_ptr(s).0,
            frequencies: frequencies.device_ptr(s).0,
            angles: scratch.group_angles.device_ptr(s).0,
            payload: [0; 4],
            cache: [0; 4],
            owner: 2,
            ratio: 2,
            rows: 1,
            capacity: 68,
        };
        p.begin(s, &module.load_function("latent_publication_begin")?)?;
    } else {
        let owners = match kind {
            "wrong-kv-owner" => LatentOwners {
                kv: 8,
                index: 2,
                ratio: 2,
            },
            "wrong-index-owner" => LatentOwners {
                kv: 2,
                index: 8,
                ratio: 2,
            },
            "stale-prefix" => {
                s.memcpy_htod(&[2, 2, 1, 1, 3], &mut index.ticket)?;
                LatentOwners {
                    kv: 2,
                    index: 2,
                    ratio: 2,
                }
            }
            "stale-generation" => {
                s.memcpy_htod(&[2], &mut state.generation)?;
                LatentOwners {
                    kv: 2,
                    index: 2,
                    ratio: 2,
                }
            }
            _ => anyhow::bail!("unknown DSA control"),
        };
        Ticket {
            sequence: seq,
            generation: state.generation.device_ptr(s).0,
            kv: kv.ticket.device_ptr(s).0,
            index: index.ticket.device_ptr(s).0,
            owners,
        }
        .run(s, &module.load_function("latent_selection_ticket")?, 0)?;
    }
    s.synchronize()?;
    anyhow::bail!("DSA control escaped device validation")
}

#[test]
#[ignore = "requires a CUDA or HIP device"]
fn dsa_score_phase_strides_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    for columns in [16383u32, 16384, 16385] {
        let a = Scratch::new(
            s,
            2,
            columns as usize,
            &crate::model_spec::DeepseekSelectionShape::IMPLEMENTED,
        )?;
        assert_eq!(a.scores.len(), 2 * columns.max(16384) as usize);
        assert_eq!(a.positions.len(), a.scores.len());
        let full = a.score_views(s, 2, columns)?;
        let restricted = a.score_views(s, 2, 16384)?;
        assert_eq!(full.scores.ptr, restricted.scores.ptr);
        assert_eq!(full.ids.ptr, restricted.ids.ptr);
        let mut phases = Vec::new();
        for (phase, views) in [full, restricted].into_iter().enumerate() {
            let cols = views.scores.shape[1] as usize;
            let scores: Vec<_> = (0..2 * cols)
                .map(|i| {
                    if i < cols {
                        -(i as f32)
                    } else {
                        (i - cols) as f32 * 3.
                    }
                })
                .collect();
            let ids: Vec<_> = (0..2 * cols)
                .map(|i| (phase * 100_000 + i) as i32)
                .collect();
            let values = s.clone_htod(&scores)?;
            let positions = s.clone_htod(&ids)?;
            let selected = s.alloc_zeros::<f32>(8)?;
            let selected_ids = s.alloc_zeros::<i32>(8)?;
            let margins = s.alloc_zeros::<f32>(2)?;
            let out = DsaTopKOutput {
                scores: TensorMut(dense(&selected, s, [2, 4])?),
                ids: TensorMut(dense(&selected_ids, s, [2, 4])?),
                margins: TensorMut(dense(&margins, s, [2])?),
            };
            let plan = DsaSelectionPlan::new(&device.ctx, 2, cols as u32, 4)?;
            phases.push((
                views,
                values,
                positions,
                out,
                selected,
                selected_ids,
                margins,
                plan,
            ));
        }
        device.finish_upload()?;
        let run = || -> Result<()> {
            for (views, values, positions, out, _, _, _, plan) in &phases {
                let bytes = values.len() * 4;
                unsafe {
                    crate::backend::cuda::engine::copy::dtod_raw(
                        views.scores.ptr,
                        values.device_ptr(s).0,
                        bytes,
                        s,
                    )?;
                    crate::backend::cuda::engine::copy::dtod_raw(
                        views.ids.ptr,
                        positions.device_ptr(s).0,
                        bytes,
                        s,
                    )?;
                }
                plan.select_scores(views, out, s)?;
            }
            Ok(())
        };
        let graph = crate::backend::cuda::moe::testing::capture(s, run)?;
        for replay in [false, true] {
            if replay {
                graph.launch()?;
            } else {
                run()?;
            }
            for (phase, (views, _, _, _, values, ids, margins, _)) in phases.iter().enumerate() {
                let cols = views.scores.shape[1] as usize;
                let base = phase * 100_000;
                let want: Vec<_> = (0..4)
                    .chain((2 * cols - 4..2 * cols).rev())
                    .map(|i| (base + i) as i32)
                    .collect();
                assert_eq!(s.clone_dtoh(ids)?, want);
                let want_scores: Vec<_> = (0..4)
                    .map(|j| -(j as f32))
                    .chain((0..4).map(|j| 3. * (cols - 1 - j) as f32))
                    .collect();
                assert_eq!(s.clone_dtoh(values)?, want_scores);
                assert_eq!(s.clone_dtoh(margins)?, [1., 3.]);
            }
        }
    }
    Ok(())
}
