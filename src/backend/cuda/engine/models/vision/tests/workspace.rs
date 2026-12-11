use super::super::*;
use crate::backend::cuda::engine::closure::Closure;
use crate::backend::cuda::engine::copy;
use crate::backend::cuda::moe::testing::capture;
use std::{path::Path, rc::Rc, time::Instant};

fn synthetic_tower(device: &Device, split: bool) -> Result<LayerNormTower> {
    let s = &device.stream;
    let model = if split {
        ModelSpec::minicpm(
            &serde_json::from_str(include_str!(
                "../../../../../../../tests/data/minicpm-config.json"
            ))?,
            &serde_json::json!({"eos_token_id":[248044,248046]}),
        )?
    } else {
        ModelSpec::qwen(
            &serde_json::from_str(include_str!(
                "../../../../../../../tests/data/q38-config.json"
            ))?,
            &serde_json::Value::Null,
        )?
    };
    let mut geometry = VisionGeometry::from_model(&model)?;
    geometry.insert_layer = split.then_some(0);
    geometry.deepstack = None;
    let h = geometry.hidden();
    let m = geometry.mlp;
    let g = geometry.spec.merger_fc1;
    let affine = |n: u32| -> Result<AffineWeights> {
        Ok(AffineWeights {
            weight: s.clone_htod(&vec![bf16::ONE; n as usize])?,
            bias: s.alloc_zeros(n as usize)?,
        })
    };
    let linear = |output: u32, input: u32, shift: usize| -> Result<BiasedWeight> {
        let mut elements = vec![bf16::ZERO; output as usize * input as usize];
        for (r, row) in elements.chunks_exact_mut(input as usize).enumerate() {
            row[(r * 17 + shift) % input as usize] = bf16::from_f32(0.25 + (r % 7) as f32 / 16.0);
        }
        Ok(BiasedWeight {
            weight: s.clone_htod(&elements)?,
            bias: s.alloc_zeros(output as usize)?,
            shape: [output, input],
            f32_bias: None,
            bias_mode: LinearBiasMode::BeforeOutputRound,
        })
    };
    let mut blocks = Vec::new();
    for i in 0..=usize::from(split) {
        let qkv = if split {
            QkvWeights::Split(Box::new(QkvSplit {
                q: linear(h, h, 1)?,
                k: linear(h, h, 7)?,
                v: linear(h, h, 13)?,
            }))
        } else {
            QkvWeights::Fused(linear(3 * h, h, 11)?)
        };
        blocks.push(BlockWeights {
            norm1: affine(h)?,
            norm2: affine(h)?,
            qkv,
            projection: linear(h, h, 17)?,
            fc1: linear(m, h, i + 3)?,
            fc2: linear(h, m, i + 5)?,
        });
    }
    let window = if split {
        Some(WindowMergerWeights {
            q: linear(h, h, 2)?,
            k: linear(h, h, 3)?,
            v: linear(h, h, 5)?,
            projection: linear(h, h, 11)?,
            norm1: affine(h)?,
            pre_norm: affine(g)?,
            fc1: linear(4 * m, g, 23)?,
            fc2: linear(h, 4 * m, 29)?,
        })
    } else {
        None
    };
    let weights = VisionWeights {
        patch: linear(h, geometry.patch, 1)?,
        position: s.alloc_zeros(if split { 4900 } else { 2304 } * h as usize)?,
        post_norm: None,
        blocks,
        window,
        merger: MergerWeights {
            norm: affine(if split { g } else { h })?,
            fc1: linear(g, g, 1)?,
            fc2: linear(geometry.output(), g, 1)?,
        },
        deepstack: Vec::new(),
    };
    Ok(LayerNormTower {
        model,
        geometry,
        weights,
        io: Arc::new(VisionIo::new(device, geometry.output())?),
        common: CommonOpsRef::new(&device.ctx)?,
    })
}

fn prepare(
    tower: &LayerNormTower,
    device: &Device,
    blas: &mut Blas,
    grids: &[ImageGrid],
    reserve: usize,
) -> Result<LayerNormRequest> {
    let vision = tower.model.vision.as_ref().unwrap();
    let mut ids = Vec::new();
    let mut modalities = Vec::new();
    let mut rows = 0;
    for grid in grids {
        let n = grid.feature_rows(vision.merge)?;
        ids.push(vision.start_token);
        modalities.push(0);
        ids.extend(std::iter::repeat_n(vision.image_token, n));
        modalities.extend(std::iter::repeat_n(1, n));
        ids.push(vision.end_token);
        modalities.push(0);
        rows += grid.patch_rows()?;
    }
    let pixels = vec![0.0; rows * tower.geometry.patch as usize];
    let input = MultimodalInput {
        audio: &[],
        grids,
        pixel_values: &pixels,
        input_ids: &ids,
        modality_ids: &modalities,
    };
    tower.prepare(
        device,
        blas,
        &input,
        input.validate(&tower.model, ids.len())?,
        reserve,
        false,
    )
}

fn read_words(s: &CudaStream, ptr: u64, n: usize) -> Result<Vec<u16>> {
    let mut values = vec![0u16; n];
    unsafe {
        copy::dtoh_async(&mut values, ptr, s)?;
    }
    s.synchronize()?;
    Ok(values)
}

#[test]
#[ignore = "requires a vision GPU window"]
fn vision_projection_workspace_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let out = std::env::var("FF_Q38_VISION_OUTPUT_DIR")?;
    let grids = [
        ImageGrid { t: 1, h: 4, w: 4 },
        ImageGrid { t: 1, h: 8, w: 4 },
    ];
    for split in [false, true] {
        let tower = synthetic_tower(&device, split)?;
        let geom = tower.geometry;
        let closure = Rc::new(Closure::new(false, "vision projection workspace".into()));
        let mut blas = tests::test_blas(&device, Path::new(&out), closure.clone())?;
        closure.freeze_fixed()?;
        closure.ready(Instant::now())?;
        if !split {
            let grids = [ImageGrid { t: 1, h: 96, w: 74 }];
            let bytes = tower_bytes(&geom, &VisionPackings::new(&geom, &grids)?, false)?.0;
            let reserved = 4096;
            assert!(check_vision_budget(bytes, bytes + reserved, reserved).is_ok());
            assert!(check_vision_budget(bytes, bytes + reserved - 1, reserved).is_err());
            let large = prepare(&tower, &device, &mut blas, &grids, 0)?;
            assert_eq!(large.projections.num_bytes(), 61_151_232);
            drop(large);
        }
        let request = prepare(&tower, &device, &mut blas, &grids, 0)?;
        let h = geom.hidden() as usize;
        let raw_rows = request.packing.real_rows() as usize;
        let separate = s.alloc_zeros::<bf16>(3 * raw_rows * h)?;
        let poison = s.clone_htod(&vec![bf16::from_f32(17.0); request.projections.len()])?;
        assert!(split_projection_views(&separate, s, raw_rows as u32 + 1, geom.hidden()).is_err());
        assert!(split_projection_views(&separate, s, 4, 7).is_err());
        let initial = s.clone_htod(
            &(0..raw_rows * h)
                .map(|i| bf16::from_f32(((i * 31 + i / 113) % 257) as f32 / 64.0 - 2.0))
                .collect::<Vec<_>>(),
        )?;
        device.finish_upload()?;
        let scratch_ptr = request.scratch.device_ptr(s).0;
        let scratch = || Scratch {
            ptr: scratch_ptr,
            bytes: request.scratch.num_bytes() as u64,
        };
        for phase in 0..if split { 3 } else { 1 } {
            let down = request.down.as_ref();
            let (packing, attn, hidden) = match phase {
                0 => (&request.packing, &request.attention, &request.prefix.hidden),
                1 => {
                    let d = down.unwrap();
                    (&d.window_packing, &d.window, &d.hidden)
                }
                _ => {
                    let d = down.unwrap();
                    (&d.packing, &d.attention, &d.hidden)
                }
            };
            let rows = packing.real_rows();
            let padded = packing.padded_rows();
            let stage = BlockStage {
                rows,
                padded,
                packing,
                attention: attn,
                hidden,
            };
            let mut expected = None;
            let mut reference_trace = None;
            for (shared, graph) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut buffers = request.block_buffers();
                if !shared {
                    buffers.qkv = &separate;
                }
                let input = if phase == 1 {
                    &request.prefix.hidden
                } else {
                    hidden
                };
                let input_ptr = input.device_ptr(s).0;
                let initial_ptr = initial.device_ptr(s).0;
                let launch = |trace: &mut Option<&mut crate::format::trace::Trace>| -> Result<()> {
                    unsafe {
                        copy::dtod_raw(input_ptr, initial_ptr, input.num_bytes(), s)?;
                    }
                    if phase == 1 {
                        tower.run_insert(s, &blas, &request, &buffers, scratch())
                    } else {
                        let index = usize::from(phase == 2);
                        tower.run_block(
                            s,
                            &blas,
                            BlockRun {
                                stage: &stage,
                                buffers: &buffers,
                                scratch: scratch(),
                                block: &tower.weights.blocks[index],
                                index,
                            },
                            trace,
                        )
                    }
                };
                let mut trace = crate::format::trace::Trace::default();
                if graph {
                    capture(s, || launch(&mut None))?.launch()?;
                } else {
                    launch(&mut Some(&mut trace))?;
                }
                let k_ptr = if split {
                    attn.padded_key_ptr(&scratch())
                } else {
                    request.k.device_ptr(s).0
                };
                let packed = || -> Result<_> {
                    let mut words = Vec::new();
                    for (ptr, extent) in [
                        (request.q.device_ptr(s).0, rows),
                        (k_ptr, if split { padded } else { rows }),
                        (request.v.device_ptr(s).0, padded),
                    ] {
                        let plane = read_words(s, ptr, extent as usize * h)?;
                        let mut active = Vec::new();
                        for head in 0..geom.spec.hq as usize {
                            for (seg, real) in packing.cu_seqlens().windows(2).enumerate() {
                                let first = if extent == rows {
                                    real[0]
                                } else {
                                    packing.k_bases()[seg]
                                };
                                let begin = (head * extent as usize + first as usize)
                                    * geom.spec.d as usize;
                                let n = (real[1] - real[0]) as usize * geom.spec.d as usize;
                                active.extend_from_slice(&plane[begin..begin + n]);
                            }
                        }
                        words.push(active);
                    }
                    Ok(words)
                };
                let mut actual = packed()?;
                let mlp = read_words(
                    s,
                    buffers.mlp.device_ptr(s).0,
                    rows as usize * geom.mlp as usize,
                )?;
                actual.push(mlp);
                actual.push(read_words(s, hidden.device_ptr(s).0, hidden.len())?);
                for words in &actual {
                    ensure!(
                        words.iter().all(|&x| bf16::from_bits(x).is_finite())
                            && words.windows(2).any(|w| w[0] != w[1]),
                        "undiscriminating phase={phase}"
                    );
                }
                if let Some(reference) = &expected {
                    ensure!(
                        &actual == reference,
                        "workspace output mismatch phase={phase} shared={shared} graph={graph}"
                    );
                } else {
                    expected = Some(actual.clone());
                }
                if !graph && phase != 1 {
                    let taps = trace
                        .names()
                        .into_iter()
                        .map(|name| Ok((name.to_owned(), trace.values(name)?)))
                        .collect::<Result<Vec<_>>>()?;
                    assert!(!taps.is_empty());
                    if let Some(baseline) = &reference_trace {
                        ensure!(&taps == baseline, "shared workspace changed trace taps");
                    } else {
                        reference_trace = Some(taps);
                    }
                }
                if shared {
                    unsafe {
                        copy::dtod_raw(
                            buffers.qkv.device_ptr(s).0,
                            poison.device_ptr(s).0,
                            request.projections.num_bytes(),
                            s,
                        )?;
                    }
                    ensure!(
                        packed()? == actual[..3],
                        "post-pack overwrite changed packed values"
                    );
                    let q = stage_view(&request.q, s, [geom.spec.hq, rows, geom.spec.d])?;
                    let v = stage_view(&request.v, s, [geom.spec.hq, padded, geom.spec.d])?;
                    if split {
                        tower.pack_split_stage(
                            s,
                            SplitStage {
                                inputs: split_projection_views(
                                    buffers.qkv,
                                    s,
                                    rows,
                                    geom.hidden(),
                                )?,
                                packing,
                                rows,
                                padded,
                                q: &q,
                                k_out: k_ptr,
                                v: &v,
                            },
                            &geom.spec,
                        )?;
                    } else {
                        let k = stage_view(&request.k, s, [geom.spec.hq, rows, geom.spec.d])?;
                        let qkv = stage_view(buffers.qkv, s, [rows, 3 * geom.hidden()])?;
                        tower.io.pack_fused(
                            s,
                            &qkv,
                            [&q, &k, &v],
                            packing.cu_seqlens().windows(2).enumerate().map(|(i, r)| {
                                [
                                    r[0] as u32,
                                    packing.k_bases()[i] as u32,
                                    (r[1] - r[0]) as u32,
                                ]
                            }),
                        )?;
                    }
                    ensure!(
                        packed()?.iter().zip(&actual).all(|(a, b)| a != b),
                        "pre-pack overwrite survived"
                    );
                }
                println!(
                    "VISION_WORKSPACE_PASS split={split} phase={phase} rows={rows} padded={padded} shared={shared} graph={graph} tensors=5 word_diffs=0"
                );
            }
        }
    }
    Ok(())
}
