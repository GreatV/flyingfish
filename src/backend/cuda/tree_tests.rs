use super::{Device, EmbedOut, Kv, State};
use crate::backend::gpu::CudaSlice;
use crate::config::Config;
use crate::tree::Tree;
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use half::bf16;
use std::path::PathBuf;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA, a MiniCPM configuration and compute_75 PTX for cross-device replay"]
fn tree_rope_physical_half_words_and_overflow() -> Result<()> {
    let config = Config::read(&PathBuf::from(std::env::var("FF_SMALL_OPS_MODEL")?))?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let native_fp16 = device.info.arch.fp16_stored_half();
    let budget = 8usize;
    let capacity = 10usize;
    let mut kv = Vec::new();
    for _ in 0..42 {
        kv.push(Kv {
            compact: None,
            k: s.alloc_zeros(capacity * 256)?,
            v: s.alloc_zeros(capacity * 256)?,
        });
    }
    let tree = Tree::edges(&[0], &[-1], 1, capacity)?;
    let mut qkv = s.alloc_zeros(budget * 2560)?;
    device.finish_upload()?;
    for virtual_75 in [false, true]
        .into_iter()
        .take(if native_fp16 { 1 } else { 2 })
    {
        let mut state = State::new(&device, &config, &kv, capacity, budget)?;
        if virtual_75 {
            let ptx = std::fs::read_to_string(std::env::var("FF_TREE_ROPE_SM75_PTX")?)?;
            let module = device.ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx))?;
            state.kernels.rope_kv = module.load_function("tree_rope_kv")?;
            state.rope_fault = Some(s.alloc_zeros(1)?);
        }
        let fp16 = native_fp16 || virtual_75;
        let encode = |v: f32| {
            if fp16 {
                half::f16::from_f32(v).to_bits()
            } else {
                bf16::from_f32(v).to_bits()
            }
        };
        let round = |v: f32| {
            if fp16 {
                half::f16::from_f32(v).to_f32()
            } else {
                bf16::from_f32(v).to_f32()
            }
        };
        let (c, sn) = (round(1.0f32.cos()), round(1.0f32.sin()));
        let expected = [
            encode(round(c) - round(0.5 * sn)),
            encode(round(0.5 * c) + round(sn)),
        ];
        if fp16 {
            ensure!(expected == [0x2fac, 0x3c72], "T4 RoPE scalar control");
        }
        state.load(&tree)?;
        let cache = &mut kv[0];
        s.synchronize()?;
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let launched = state.rope_kv(&mut qkv, &mut cache.k, &mut cache.v);
        let captured = s.end_capture(sys::CUgraphInstantiate_flags(0));
        launched?;
        let graph = captured?.context("empty tree rotation graph")?;
        graph.upload()?;
        let mut preserved_then_reset = [false; 2];
        for fault in [0, 1, 2, 0].into_iter().take(if fp16 { 4 } else { 1 }) {
            state.load(&tree)?;
            s.memcpy_htod(&[1i32], &mut state.prefix)?;
            s.memcpy_htod(&[1i32], &mut state.positions.slice_mut(..1))?;
            let mut input = vec![bf16::from_bits(encode(7.0)); budget * 2560];
            for head in 0..20 {
                input[head * 128] = bf16::from_bits(encode(1.0));
                input[head * 128 + 64] = bf16::from_bits(encode(0.5));
            }
            if fault == 1 {
                input[0] = bf16::from_bits(encode(65504.0));
                input[64] = input[0];
            } else if fault == 2 {
                input[18 * 128] = bf16::from_bits(0x7e00);
            }
            s.memcpy_htod(&input, &mut qkv)?;
            graph.launch()?;
            if fault != 0 {
                let error = state
                    .check_rope()
                    .expect_err("nonfinite tree RoPE accepted");
                ensure!(
                    error.to_string().contains(&format!("flags={fault}")),
                    "unexpected RoPE fault {error}"
                );
                if fault == 1 {
                    let invalid = Tree::edges(&[state.vocab as u32], &[-1], 1, capacity)?;
                    ensure!(state.load(&invalid).is_err(), "invalid tree token accepted");
                    assert_eq!(state.tree.as_ref().unwrap().nodes(), tree.nodes());
                    preserved_then_reset[0] = state
                        .check_rope()
                        .is_err_and(|latched| latched.to_string() == error.to_string());
                } else {
                    state.reset_setup()?;
                    preserved_then_reset[1] = state.check_rope().is_ok();
                }
                continue;
            }
            state.check_rope()?;
            let output = s.clone_dtoh(&qkv)?;
            let k = s.clone_dtoh(&cache.k)?;
            let v = s.clone_dtoh(&cache.v)?;
            for head in 0..18 {
                let start = head * 128;
                ensure!(
                    [output[start].to_bits(), output[start + 64].to_bits()] == expected,
                    "incorrect Q/K pair"
                );
                if head >= 16 {
                    let at = ((head - 16) * capacity + 1) * 128;
                    ensure!(
                        [k[at].to_bits(), k[at + 64].to_bits()] == expected,
                        "incorrect K cache pair"
                    );
                }
            }
            for head in 0..2 {
                let at = (head * capacity + 1) * 128;
                ensure!(
                    v[at..at + 128] == input[(head + 18) * 128..(head + 19) * 128],
                    "V copy differs"
                );
            }
            ensure!(
                output[2560..].iter().all(|v| v.to_bits() == 0),
                "tree padding differs"
            );
        }
        if fp16 {
            assert_eq!(preserved_then_reset, [true; 2], "tree fault lifecycle");
        }
    }
    Ok(())
}

/// A graph captured with a narrow tree replays a wider tree bit for bit against eager.
#[test]
#[ignore = "requires a reserved GPU window and FF_SMALL_OPS_MODEL (a model directory)"]
fn tree_prepare_embed_norm_replay_serves_wider_tree() -> Result<()> {
    let model =
        PathBuf::from(std::env::var("FF_SMALL_OPS_MODEL").context("FF_SMALL_OPS_MODEL missing")?);
    let mut config = Config::read(&model)?;
    config.vocab_size = 64;
    let d = Device::new(0)?;
    let capacity = 4096;
    let budget = 16;
    let hidden = config.hidden_size;
    let qkv_dim = config.qkv_dim();
    let kv_dim = config.kv_dim();
    let s = &d.stream;

    let mut kv: Vec<Kv> = Vec::with_capacity(config.num_hidden_layers);
    for _ in 0..config.num_hidden_layers {
        kv.push(Kv {
            compact: None,
            k: s.alloc_zeros(capacity * kv_dim)?,
            v: s.alloc_zeros(capacity * kv_dim)?,
        });
    }
    let mut state = State::new(&d, &config, &kv, capacity, budget)?;
    // Same prologue the engine runs before every step: drain uploads and stop event tracking.
    d.finish_upload()?;

    // Deterministic non-zero inputs and a sentinel the segment must overwrite.
    let pattern = |n: usize, seed: u16| -> Vec<bf16> {
        (0..n)
            .map(|i| bf16::from_bits(0x3f00 | (((i as u16).wrapping_mul(seed)) & 0x3f) ^ 0x15))
            .collect()
    };
    let sentinel = |n: usize| -> Vec<bf16> { vec![bf16::from_bits(0x3f80); n] };
    let d_table = d
        .upload
        .clone_htod(&pattern(config.vocab_size * hidden, 7))?;
    d.upload.synchronize()?;
    let d_weight = s.clone_htod(&pattern(hidden, 3))?;
    let d_weight = crate::backend::cuda::contracts::view(&d_weight, s, 0, [hidden as u32], [1])?;
    let mut x = s.alloc_zeros(budget * hidden)?;
    let mut y = s.alloc_zeros(budget * hidden)?;
    let mut ids = s.alloc_zeros::<u32>(budget)?;
    let mut qkv = s.alloc_zeros(budget * qkv_dim)?;
    let mut prefix = s.alloc_zeros::<i32>(1)?;

    let reset = |x: &mut CudaSlice<bf16>,
                 y: &mut CudaSlice<bf16>,
                 ids: &mut CudaSlice<u32>,
                 qkv: &mut CudaSlice<bf16>,
                 kv: &mut [Kv]|
     -> Result<()> {
        s.memcpy_htod(&sentinel(budget * hidden), x)?;
        s.memcpy_htod(&sentinel(budget * hidden), y)?;
        // qkv gets a pattern, not the sentinel: the V heads are copied through unchanged.
        s.memcpy_htod(&pattern(budget * qkv_dim, 5), qkv)?;
        s.memcpy_htod(&vec![u32::MAX; budget], ids)?;
        for layer in kv.iter_mut() {
            s.memcpy_htod(&sentinel(capacity * kv_dim), &mut layer.k)?;
            s.memcpy_htod(&sentinel(capacity * kv_dim), &mut layer.v)?;
        }
        s.synchronize()?;
        Ok(())
    };

    let prepare = |state: &State,
                   prefix: &mut CudaSlice<i32>,
                   ids: &mut CudaSlice<u32>,
                   x: &mut CudaSlice<bf16>,
                   y: &mut CudaSlice<bf16>,
                   qkv: &mut CudaSlice<bf16>,
                   kv: &mut [Kv]|
     -> Result<()> {
        state.prepare_embed_norm(prefix, &d_table, &d_weight, EmbedOut { ids, x, y }, &config)?;
        let layer = &mut kv[0];
        state.rope_kv(qkv, &mut layer.k, &mut layer.v)
    };

    let wide = |v: &[bf16]| -> Vec<u32> { v.iter().map(|x| x.to_bits() as u32).collect() };
    let wide_u32 = |v: &[u32]| v.to_vec();
    let wide_i32 = |v: &[i32]| v.iter().map(|x| *x as u32).collect();

    let small_tokens: Vec<u32> = vec![11, 22, 33];
    let small_parents: Vec<i32> = vec![-1, 0, 0];
    let mut big_tokens: Vec<u32> = (0..budget as u32).map(|i| 7 + i * 3).collect();
    big_tokens[budget - 1] = (config.vocab_size - 1) as u32;
    let big_parents: Vec<i32> = vec![-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10];

    // Capture with the narrow tree loaded; the launch geometry is frozen here.
    let small = Tree::edges(&small_tokens, &small_parents, 100, capacity)?;
    state.load(&small)?;
    let short = s.alloc_zeros::<bf16>(config.vocab_size * hidden - 1)?;
    let strided = s.alloc_zeros::<bf16>(2 * hidden)?;
    let strided = crate::backend::cuda::contracts::view(&strided, s, 0, [hidden as u32], [2])?;
    for (table, weight) in [(&short, &d_weight), (&d_table, &strided)] {
        ensure!(
            state
                .prepare_embed_norm(
                    &prefix,
                    table,
                    weight,
                    EmbedOut {
                        ids: &mut ids,
                        x: &mut x,
                        y: &mut y
                    },
                    &config
                )
                .is_err(),
            "invalid tree embedding span accepted"
        );
    }
    s.memcpy_htod(&[small.prefix() as i32], &mut prefix)?;
    s.synchronize()?;
    reset(&mut x, &mut y, &mut ids, &mut qkv, &mut kv)?;
    // Warm eagerly before capture, as the engine does before capturing a verify graph.
    prepare(
        &state,
        &mut prefix,
        &mut ids,
        &mut x,
        &mut y,
        &mut qkv,
        &mut kv,
    )?;
    s.synchronize()?;
    reset(&mut x, &mut y, &mut ids, &mut qkv, &mut kv)?;
    s.synchronize()?;
    #[cfg(feature = "cuda")]
    s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    #[cfg(feature = "rocm")]
    let capture = s.begin_capture()?;
    let launched = prepare(
        &state,
        &mut prefix,
        &mut ids,
        &mut x,
        &mut y,
        &mut qkv,
        &mut kv,
    );
    #[cfg(feature = "cuda")]
    let captured = s.end_capture(sys::CUgraphInstantiate_flags(0));
    #[cfg(feature = "rocm")]
    let captured = capture.finish().map(Some);
    launched?;
    let graph = captured?.context("empty tree segment graph")?;
    graph.upload()?;
    s.synchronize()?;

    // Same width: the captured graph must equal the eager result.
    reset(&mut x, &mut y, &mut ids, &mut qkv, &mut kv)?;
    graph.launch()?;
    s.synchronize().context("same-width graph replay")?;
    let narrow = (wide(&s.clone_dtoh(&x)?), wide(&s.clone_dtoh(&y)?));
    reset(&mut x, &mut y, &mut ids, &mut qkv, &mut kv)?;
    prepare(
        &state,
        &mut prefix,
        &mut ids,
        &mut x,
        &mut y,
        &mut qkv,
        &mut kv,
    )?;
    s.synchronize()?;
    ensure!(
        narrow.0 == wide(&s.clone_dtoh(&x)?) && narrow.1 == wide(&s.clone_dtoh(&y)?),
        "same-width graph replay diverges from eager"
    );

    // Widen the tree in the same buffers and replay; a grid sized from the captured rows traps here.
    let big = Tree::edges(&big_tokens, &big_parents, 200, capacity)?;
    state.load(&big)?;
    s.memcpy_htod(&[big.prefix() as i32], &mut prefix)?;
    s.synchronize()?;
    reset(&mut x, &mut y, &mut ids, &mut qkv, &mut kv)?;
    graph.launch().context("wider-tree graph launch")?;
    s.synchronize().context("wider-tree graph replay")?;
    let replayed = [
        wide(&s.clone_dtoh(&x)?),
        wide(&s.clone_dtoh(&y)?),
        wide_u32(&s.clone_dtoh(&ids)?),
        wide_i32(&s.clone_dtoh(state.positions())?),
        wide_i32(&s.clone_dtoh(state.slots())?),
        wide_i32(&s.clone_dtoh(state.prefix())?),
        wide(&s.clone_dtoh(&qkv)?),
        wide(&s.clone_dtoh(&kv[0].k)?),
        wide(&s.clone_dtoh(&kv[0].v)?),
    ];

    reset(&mut x, &mut y, &mut ids, &mut qkv, &mut kv)?;
    prepare(
        &state,
        &mut prefix,
        &mut ids,
        &mut x,
        &mut y,
        &mut qkv,
        &mut kv,
    )?;
    s.synchronize()?;
    let eager = [
        wide(&s.clone_dtoh(&x)?),
        wide(&s.clone_dtoh(&y)?),
        wide_u32(&s.clone_dtoh(&ids)?),
        wide_i32(&s.clone_dtoh(state.positions())?),
        wide_i32(&s.clone_dtoh(state.slots())?),
        wide_i32(&s.clone_dtoh(state.prefix())?),
        wide(&s.clone_dtoh(&qkv)?),
        wide(&s.clone_dtoh(&kv[0].k)?),
        wide(&s.clone_dtoh(&kv[0].v)?),
    ];

    // The wider tree must have written its rows; cache slot = (kv_head * capacity + position) * head_dim + d.
    let sentinel_word = u32::from(bf16::from_bits(0x3f80).to_bits());
    let rewritten = |got: &[u32], from: usize, len: usize| -> usize {
        got[from..from + len]
            .iter()
            .filter(|v| **v != sentinel_word)
            .count()
    };
    let window = budget * config.head_dim;
    let head0 = big.prefix() * config.head_dim;
    let head1 = (capacity + big.prefix()) * config.head_dim;
    let rewritten_rows = [
        (
            "x",
            rewritten(&replayed[0], 0, budget * hidden),
            budget * hidden,
        ),
        (
            "y",
            rewritten(&replayed[1], 0, budget * hidden),
            budget * hidden,
        ),
        (
            "qkv",
            rewritten(&replayed[6], 0, budget * qkv_dim),
            budget * qkv_dim,
        ),
        (
            "k",
            rewritten(&replayed[7], head0, window) + rewritten(&replayed[7], head1, window),
            2 * window,
        ),
        (
            "v",
            rewritten(&replayed[8], head0, window) + rewritten(&replayed[8], head1, window),
            2 * window,
        ),
    ];
    for (name, count, elements) in rewritten_rows {
        println!(
            "{}",
            serde_json::json!({"tree_segment_replay": {
                "phase": "rewritten",
                "output": name,
                "non_sentinel_elements": count,
                "of": elements
            }})
        );
        ensure!(count > 0, "wider-tree replay left {name} untouched");
    }
    let ids_changed = replayed[2]
        .iter()
        .zip(&big_tokens)
        .filter(|(a, b)| **a != **b)
        .count();
    let slots: Vec<i32> = (0..budget)
        .map(|r| big.prefix() as i32 + r as i32)
        .collect();
    ensure!(
        replayed[4] == wide_i32(&slots) && replayed[5] == wide_i32(&[big.prefix() as i32]),
        "capture slots or snapshot do not follow the wider tree prefix"
    );
    ensure!(
        ids_changed == 0 && replayed[2] == wide_u32(&big_tokens),
        "capture ids do not follow the wider tree tokens"
    );

    let names = [
        "x",
        "y",
        "ids",
        "positions",
        "slots",
        "snapshot",
        "qkv",
        "k",
        "v",
    ];
    let mut diffs = 0usize;
    for ((name, got), want) in names.iter().zip(replayed.iter()).zip(eager.iter()) {
        let differing = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        diffs += differing;
        println!(
            "{}",
            serde_json::json!({"tree_segment_replay": {
                "output": name,
                "replay_vs_eager_differing": differing,
                "pass": differing == 0
            }})
        );
    }
    println!(
        "{}",
        serde_json::json!({"tree_segment_replay": {
            "captured_rows": small.nodes().len(),
            "replayed_rows": big.nodes().len(),
            "budget": budget,
            "pass": diffs == 0
        }})
    );
    ensure!(diffs == 0, "wider-tree graph replay diverged from eager");
    let mut predictions = vec![0; budget];
    for (parent, child) in [(0, 2), (2, 7), (7, 12)] {
        predictions[parent] = big_tokens[child];
    }
    let commit = big.select(&predictions, 8, &[])?;
    state.load_commit(&commit)?;
    assert_eq!(s.clone_dtoh(&state.path.slice(..4))?, [0, 2, 7, 12]);
    assert_eq!(s.clone_dtoh(&state.logits_row)?, [12]);
    Ok(())
}

#[test]
#[ignore = "requires a reserved GPU window and FF_SMALL_OPS_MODEL"]
fn tree_compact_commit_matches_source_rows() -> Result<()> {
    let config = Config::read(&PathBuf::from(std::env::var("FF_SMALL_OPS_MODEL")?))?;
    let device = Device::new(0)?;
    let s = &device.stream;
    device.finish_upload()?;
    let word =
        |index: usize, salt: usize| bf16::from_bits((1 + (index * 29 + salt * 113) % 30011) as u16);
    for budget in [8usize, 16, 32, 64] {
        let capacity = budget + 4;
        let prefix = 2;
        let mut kv = Vec::new();
        for _ in 0..42 {
            kv.push(Kv {
                compact: None,
                k: s.alloc_zeros(capacity * 256)?,
                v: s.alloc_zeros(capacity * 256)?,
            });
        }
        let mut state = State::new(&device, &config, &kv, capacity, budget)?;
        ensure!(
            state.compact.len() == 8 * 42 * 512 && state.hidden.len() == 8 * 10240,
            "compact allocation differs from maximum path"
        );
        let input: Vec<_> = (0..budget * 10240).map(|i| word(i, 97)).collect();
        let hidden = s.clone_htod(&input)?;
        let tokens: Vec<u32> = (1..=budget as u32).collect();
        let path = [0, 1, 2, 3, 4, 5, 6, budget - 1];
        let mut parents = vec![0; budget];
        let mut predictions = vec![0; budget];
        parents[0] = -1;
        for edge in path.windows(2) {
            parents[edge[1]] = edge[0] as i32;
            predictions[edge[0]] = tokens[edge[1]];
        }
        let tree = Tree::edges(&tokens, &parents, prefix, capacity)?;
        state.load(&tree)?;
        s.memcpy_htod(&[prefix as i32], &mut state.prefix)?;
        state.load_commit(&tree.select(&predictions, 1, &[])?)?;
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let launched = state
            .gather_path(&kv, &hidden)
            .and_then(|()| state.scatter(&mut kv));
        #[cfg(feature = "cuda")]
        let captured = s.end_capture(sys::CUgraphInstantiate_flags(0));
        #[cfg(feature = "rocm")]
        let captured = capture.finish().map(Some);
        launched?;
        let graph = captured?.context("empty commit graph")?;
        graph.upload()?;
        for (take, replay) in [(1, false), (1, true), (8, true), (8, false)] {
            state.load_commit(&tree.select(&predictions, take, &[])?)?;
            s.memset_zeros(&mut state.hidden)?;
            s.memset_zeros(&mut state.compact)?;
            for (layer, cache) in kv.iter_mut().enumerate() {
                for (kind, buffer) in [&mut cache.k, &mut cache.v].into_iter().enumerate() {
                    let src: Vec<_> = (0..capacity * 256)
                        .map(|i| word(i, layer * 2 + kind))
                        .collect();
                    s.memcpy_htod(&src, buffer)?;
                }
            }
            if replay {
                graph.launch()?;
            } else {
                state.gather_path(&kv, &hidden)?;
                state.scatter(&mut kv)?;
            }
            let packed = s.clone_dtoh(&state.hidden)?;
            for (row, data) in packed.as_chunks::<10240>().0.iter().enumerate() {
                if row < take {
                    ensure!(
                        data == &input[path[row] * 10240..(path[row] + 1) * 10240],
                        "hidden tap differs at {row}"
                    );
                } else {
                    ensure!(
                        data.iter().all(|x| x.to_bits() == 0),
                        "hidden guard overwritten"
                    );
                }
            }
            let compact = s.clone_dtoh(&state.compact)?;
            ensure!(
                compact[take * 42 * 512..].iter().all(|x| x.to_bits() == 0),
                "compact guard overwritten"
            );
            for (layer, cache) in kv.iter().enumerate() {
                for (kind, buffer) in [&cache.k, &cache.v].into_iter().enumerate() {
                    let data = s.clone_dtoh(buffer)?;
                    for (i, value) in data.into_iter().enumerate() {
                        let slot = (i / 128) % capacity;
                        let src = if (prefix..prefix + take).contains(&slot) {
                            i - slot * 128 + (prefix + path[slot - prefix]) * 128
                        } else {
                            i
                        };
                        ensure!(
                            value == word(src, layer * 2 + kind),
                            "KV row/guard mismatch at layer {layer} kind {kind} element {i}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
