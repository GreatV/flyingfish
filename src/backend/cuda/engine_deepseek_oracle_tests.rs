#[test]
fn deepseek_mixer_geometry_and_rope_derive_from_the_config() {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))
    .unwrap();
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null).unwrap();
    let ds = spec.deepseek_v41.as_ref().unwrap();
    let geometry = MixerGeometry::new(&spec).unwrap();
    // Derived dims against the manifest (config.json text_config): heads
    // 64, head_dim 512, qk_rope_head_dim 64, q_lora_rank 1280,
    // o_lora_rank 1024, o_groups 8, sliding_window 128, hidden 5120.
    assert_eq!(
        (
            geometry.hidden,
            geometry.heads,
            geometry.head_dim,
            geometry.window,
            geometry.rotary,
            geometry.q_lora,
            geometry.o_rank,
            geometry.o_groups,
            geometry.o_in
        ),
        (5120, 64, 512, 128, 64, 1280, 1024, 8, 4096)
    );
    let q_width = geometry.heads * geometry.head_dim;
    // Stored layouts: wq_a [q_lora, hidden], wq_b [q_width, q_lora], wkv
    // [head_dim, hidden], attn_sink [heads] f32, wo_a
    // [o_groups*o_rank, q_width/o_groups] E4M3 codes with one E8M0 scale
    // per 32x32 block, wo_b [hidden, o_groups*o_rank] bf16.
    assert_eq!((geometry.q_lora, geometry.hidden), (1280, 5120));
    assert_eq!((q_width, geometry.q_lora), (32768, 1280));
    assert_eq!(geometry.head_dim, 512);
    assert_eq!(
        (
            geometry.o_groups * geometry.o_rank,
            q_width / geometry.o_groups
        ),
        (8192, 4096)
    );
    assert_eq!(
        (
            geometry.o_groups * geometry.o_rank / 32,
            q_width / geometry.o_groups / 32
        ),
        (256, 128)
    );
    // Ring extents: [window, head_dim] codes, [window, head_dim/32]
    // scales.
    assert_eq!((geometry.window, geometry.head_dim), (128, 512));
    assert_eq!(geometry.head_dim / 32, 16);
    // Layer kinds: layer 0 is ratio 0 (plain rope_theta 10000), the
    // compressed kinds rotate with compress_rope_theta 160000 and the
    // YaRN ramp (factor 16 over the 65536 original context).
    assert_eq!(ds.compress_ratios[0], 0);
    assert_eq!(ds.compress_ratios[2], 2);
    assert_eq!(ds.compress_ratios[40], 0);
    assert_eq!(spec.rope_theta, 10000.0);
    assert_eq!(ds.compress_rope_theta, 160000.0);
    assert_eq!(ds.rope_factor, 16.0);
    assert_eq!(ds.original_max_position, 65536);
    assert_eq!((ds.beta_fast, ds.beta_slow), (32, 1));
    let plain = rotary_inv_freq(&spec, ds, 0).unwrap();
    let yarn = rotary_inv_freq(&spec, ds, 2).unwrap();
    assert_eq!(plain.len(), spec.rotary_dim as usize / 2);
    assert_eq!(yarn.len(), plain.len());
    assert_eq!(plain[0], 1.0);
    assert!((plain[31] - 1.0f32 / 10000.0f32.powf(62.0 / 64.0)).abs() < 1e-9);
    for (i, freq) in yarn.iter().enumerate() {
        let base = 1.0f32 / 160000.0f32.powf(2.0 * i as f32 / 64.0);
        assert!(
            *freq >= base / 16.0 * (1.0 - 1e-6) && *freq <= base * (1.0 + 1e-6),
            "yarn freq {i} = {} outside [base/16, base] = [{}, {}]",
            freq,
            base / 16.0,
            base
        );
    }
}

// Production shapes (config.json text_config): heads 64, head_dim 512,
// window 128, q_lora 1280, o_rank 1024, o_groups 8, hidden 5120.
const MIX_HIDDEN: usize = 5120;
const MIX_HEADS: usize = 64;
const MIX_HEAD_DIM: usize = 512;
const MIX_WINDOW: usize = 128;
const MIX_LORA: usize = 1280;
const MIX_O_RANK: usize = 1024;
const MIX_O_GROUPS: usize = 8;
const MIX_O_IN: usize = 4096;
const MIX_Q_WIDTH: usize = MIX_HEADS * MIX_HEAD_DIM;
const MIX_ROWS: usize = 3;
// 131 is prime, so the position period is coprime with the window 128 and
// the final rows straddle the ring wrap.
const MIX_SEED_STEPS: usize = 131;

/// BF16 ULP distance of two outputs; 1 is the accepted BF16 rounding step.
const MIX_ULP_TOL: u32 = 1;
/// wq_a/wkv FP32 dot: depth 15 over Σ|w·x| ≤ 5120·0.75·0.015 = 57.6 gives
/// 15·2^-24·57.6 = 5.2e-4; the RMS amplifies by rstd ≤ 5 and |w| ≤ 1.1
/// (both asserted in the fixture) → 2.9e-3.
const MIX_NORM_ABS_TOL: f64 = 4e-3;
/// wq_b FP32 dot from the matched q_norm input: 13·2^-24·Σ|q_norm·w| ≤
/// 13·2^-24·1280·6·0.02 = 1.2e-4, plus the FP32 cos/sin at angle ≤ 133
/// (argument rounding ≤ 8e-6 rad, |q| ≤ 8) → 2.4e-4.
const MIX_Q_ABS_TOL: f64 = 3e-4;
/// Score dot 12·2^-24·Σ|q·k| ≤ 12·2^-24·512·3·4 = 4.4e-3, ×512^-0.5 =
/// 1.9e-4 score error; the softmax weights shift by ≤ 4 score errors over
/// values ≤ 4 → 3.1e-3, plus the inverse rope 2.4e-5.
const MIX_O_ABS_TOL: f64 = 4e-3;
/// Group dot: 13·2^-24·Σ|o·w| ≤ 13·2^-24·4096·4·1.5 = 1.9e-2.
const MIX_GROUP_ABS_TOL: f64 = 3e-2;
/// wo_b FP32 dot from the matched group input: 13·2^-24·Σ|g·w| ≤
/// 13·2^-24·8192·600·0.0015 = 5.7e-3.
const MIX_OUT_ABS_TOL: f64 = 8e-3;

/// E8M0FN scale: the value is 2^(code - 127); 0xff is NaN.
fn mix_e8m0(code: u8) -> f64 {
    if code == 0xff {
        return f64::NAN;
    }
    f64::from_bits(((i64::from(code) - 127 + 1023) as u64) << 52)
}

/// ceil(log2(v)) of a positive normal float, from its bit pattern (the
/// device rule in q38_contract.cuh).
fn mix_log2_ceil(v: f32) -> i32 {
    let bits = v.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    exponent + i32::from((bits & 0x7f_ffff) != 0)
}

/// Host mirror of the shared quantization rule (model definition
/// kernel.py act_quant, block 32, scale_fmt ue8m0): amax over 32 floored
/// at 1e-4, E8M0 scale 2^ceil(log2(amax/448)), E4M3-RNE codes.
fn mix_quant32(vals: &[bf16]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut codes = Vec::with_capacity(vals.len());
    let mut scales = Vec::with_capacity(vals.len() / 32);
    for group in vals.chunks(32) {
        let mut amax = 0.0f32;
        for v in group {
            amax = amax.max(f32::from(*v).abs());
        }
        amax = amax.max(1e-4f32);
        let exponent = mix_log2_ceil(amax * (1.0f32 / 448.0f32));
        let scale = f32::from_bits(u32::try_from(exponent + 127)? << 23);
        for v in group {
            codes.push(crate::fp8::encode_e4m3(
                (f32::from(*v) / scale).clamp(-448.0, 448.0),
            ));
        }
        scales.push(u8::try_from(exponent + 127)?);
    }
    Ok((codes, scales))
}

// Decoded prepared activations: the E4M3 code times its E8M0 scale,
// exactly representable.
fn mix_decoded_acts(vals: &[bf16]) -> Result<Vec<bf16>> {
    let (codes, scales) = mix_quant32(vals)?;
    Ok(codes
        .iter()
        .enumerate()
        .map(|(i, code)| {
            let scale = f32::from_bits(u32::from(scales[i / 32]) << 23);
            bf16::from_f32(crate::fp8::decode_e4m3(*code) * scale)
        })
        .collect())
}

fn mix_rms(vals: &[bf16], weight: &[bf16]) -> Vec<bf16> {
    let sum: f64 = vals
        .iter()
        .map(|v| f64::from(v.to_f32()) * f64::from(v.to_f32()))
        .sum();
    let rstd = 1.0 / (sum / vals.len() as f64 + 1e-20).sqrt();
    vals.iter()
        .zip(weight)
        .map(|(v, w)| bf16::from_f64(f64::from(v.to_f32()) * rstd * f64::from(w.to_f32())))
        .collect()
}

fn mix_rope_tail(vals: &mut [bf16], width: usize, inv_freq: &[f32], position: usize) {
    let start = width - 2 * inv_freq.len();
    for vector in 0..vals.len() / width {
        for (i, freq) in inv_freq.iter().enumerate() {
            let angle = position as f64 * f64::from(*freq);
            let (c, s) = (angle.cos(), angle.sin());
            let base = vector * width + start + 2 * i;
            let a = f64::from(vals[base].to_f32());
            let b = f64::from(vals[base + 1].to_f32());
            vals[base] = bf16::from_f64(a * c - b * s);
            vals[base + 1] = bf16::from_f64(a * s + b * c);
        }
    }
}

/// FP64 dot of a BF16 weight row into a BF16 input, rounded once to BF16
/// (the model definition Linear).
// Decodes one synthetic projection to exact BF16 grids (every E4M3 code
// times its E8M0 scale is exactly representable; ERRATUM
// 2026-10-27T17:08:12Z).
fn mix_fp8_weights(projection: &Fp8Fixture, n: usize, k: usize) -> Vec<bf16> {
    (0..n * k)
        .map(|i| {
            let scale = f64::from(f32::from_bits(
                u32::from(projection.scales[i / k / 32 * k.div_ceil(32) + (i % k) / 32]) << 23,
            ));
            bf16::from_f32(crate::fp8::decode_e4m3(projection.codes[i]) * scale as f32)
        })
        .collect()
}

/// FP64 dot of a BF16 weight row into a BF16 input, rounded once to BF16
/// (the model definition Linear).
fn mix_linear(weights: &[bf16], input: &[bf16], rows: usize, cols: usize) -> Vec<bf16> {
    (0..rows)
        .map(|r| {
            let row = &weights[r * cols..(r + 1) * cols];
            let acc: f64 = row
                .iter()
                .zip(input)
                .map(|(w, v)| f64::from(w.to_f32()) * f64::from(v.to_f32()))
                .sum();
            bf16::from_f64(acc)
        })
        .collect()
}

struct MixFixture {
    wq_a: Fp8Fixture,
    q_norm: Vec<bf16>,
    wq_b: Fp8Fixture,
    wkv: Fp8Fixture,
    kv_norm: Vec<bf16>,
    sink: Vec<f32>,
    wo_a_codes: Vec<u8>,
    wo_a_scales: Vec<u8>,
    wo_b: Fp8Fixture,
}

/// One projection's synthetic native storage: `[n, k]` E4M3 codes with
/// `[ceil(n/32), ceil(k/32)]` E8M0 scales (code magnitudes <= 3.0).
struct Fp8Fixture {
    codes: Vec<u8>,
    scales: Vec<u8>,
}

fn mix_fp8_fixture(n: usize, k: usize, seed: usize, base: u8) -> Fp8Fixture {
    const W_CODES: [u8; 12] = [
        0x00, 0x08, 0x10, 0x20, 0x30, 0x38, 0x3c, 0x80, 0x90, 0xb0, 0xc0, 0x44,
    ];
    Fp8Fixture {
        codes: (0..n * k)
            .map(|i| W_CODES[(i / k * 29 + i % k * 7 + seed) % W_CODES.len()])
            .collect(),
        scales: (0..n.div_ceil(32) * k.div_ceil(32))
            .map(|i| base + (i % 3) as u8)
            .collect(),
    }
}

fn mix_fixture(seed: usize) -> MixFixture {
    // E4M3 codes with magnitude <= 3.0, signs included.
    const W_CODES: [u8; 12] = [
        0x00, 0x08, 0x10, 0x20, 0x30, 0x38, 0x3c, 0x80, 0x90, 0xb0, 0xc0, 0x44,
    ];
    MixFixture {
        wq_a: mix_fp8_fixture(MIX_LORA, MIX_HIDDEN, seed * 29, 122),
        q_norm: (0..MIX_LORA)
            .map(|i| bf16::from_f32(1.0 + (pattern(seed * 13 + i, 2.1) * 0.1) as f32))
            .collect(),
        wq_b: mix_fp8_fixture(MIX_Q_WIDTH, MIX_LORA, seed * 37, 119),
        wkv: mix_fp8_fixture(MIX_HEAD_DIM, MIX_HIDDEN, seed * 41, 122),
        kv_norm: (0..MIX_HEAD_DIM)
            .map(|i| bf16::from_f32(1.0 + (pattern(seed * 7 + i, 4.3) * 0.1) as f32))
            .collect(),
        sink: (0..MIX_HEADS)
            .map(|h| (pattern(seed * 11 + h, 5.1) * 2.0) as f32)
            .collect(),
        wo_a_codes: (0..MIX_O_GROUPS * MIX_O_RANK * MIX_O_IN)
            .map(|i| W_CODES[(i / MIX_O_IN * 29 + i % MIX_O_IN * 7) % W_CODES.len()])
            .collect(),
        wo_a_scales: (0..MIX_O_GROUPS * MIX_O_RANK / 32 * MIX_O_IN / 32)
            .map(|i| 122 + (i % 3) as u8)
            .collect(),
        wo_b: mix_fp8_fixture(MIX_HIDDEN, MIX_O_GROUPS * MIX_O_RANK, seed * 43, 115),
    }
}

fn mix_x(seed: usize, position: usize) -> Vec<bf16> {
    (0..MIX_HIDDEN)
        .map(|i| bf16::from_f32((pattern(seed * 31 + position * 101 + i, 0.7) * 0.75) as f32))
        .collect()
}

fn mix_bytes(values: &[bf16]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect()
}

fn mix_check(label: &str, got: &[bf16], want: &[bf16], abs_tol: f64) -> Result<usize> {
    ensure!(
        got.len() == want.len(),
        "Runner FAIL {label}: length mismatch {} vs {}",
        got.len(),
        want.len()
    );
    let mut abs_branch = 0usize;
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        let (distance, abs, _) =
            crate::verify::bf16_ulp_max(&format!("{label}[{index}]"), &[*g], &[*w], None)?;
        let distance = u32::from(distance);
        ensure!(
            distance <= MIX_ULP_TOL || abs <= abs_tol,
            "{label} element {index}: bf16 ulp distance {distance} abs {abs} (got {g}, want {w})"
        );
        if distance > 1 {
            abs_branch += 1;
        }
    }
    Ok(abs_branch)
}

/// The E4M3 grid step at a decoded value (3 mantissa bits).
fn mix_e4m3_step(value: f64) -> f64 {
    if value == 0.0 {
        return (1.0 / 512.0) * 2f64.powi(-127 + 9);
    }
    let exponent = value.abs().log2().floor() as i32;
    2f64.powi(exponent - 3)
}

// GPU gate: run in a granted window with FF_DS41_GPU_WINDOW=granted via
//   cargo test deepseek_layer0_mixer_matches_oracle --lib -- --exact --ignored --test-threads=1
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_DS41_GPU_WINDOW=granted"]
fn deepseek_layer0_mixer_matches_oracle() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null)?;
    let ds = spec
        .deepseek_v41
        .as_ref()
        .context("DeepSeek-V4.1 geometry missing")?;
    ensure!(ds.compress_ratios[0] == 0, "layer 0 is not a ratio-0 layer");
    let inv_freq = rotary_inv_freq(&spec, ds, 0)?;
    let fixture = mix_fixture(5);
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new_with_swiglu_rounding(&device.ctx, spec.swiglu_rounding())?;
    let closure = Rc::new(crate::backend::cuda::closure::Closure::new(
        false,
        "deepseek mixer gate".into(),
    ));
    let runtime_dir =
        std::env::temp_dir().join(format!("flyingfish-deepseek-mixer-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    #[cfg(feature = "cuda")]
    let mut blas = Blas::new(&device, &ops, &runtime_dir, closure.clone())?;
    #[cfg(feature = "rocm")]
    let mut blas = Blas::new(device.stream.clone())?;
    blas.bind_invariant(&device.ctx, MIX_ROWS)?;
    blas.enable_fp8(&device.ctx)?;
    let mut state =
        crate::backend::cuda::state::StateStore::new(&spec, MIX_SEED_STEPS + MIX_ROWS + 8, s)?;
    state.set_sequence(s, 0, MIX_ROWS as u32, MIX_ROWS as u32)?;
    let work = Work::new(s, &spec, MIX_ROWS)?;
    let mut mixer = DeepseekMixer::new(&device.ctx, s, &spec, 1, MIX_ROWS)?;
    mixer.bind_layer(
        0,
        MixerWeights {
            wq_a: Fp8Projection {
                codes: testing::upload_device(&device, fixture.wq_a.codes.clone())?,
                scale: testing::upload_device(&device, fixture.wq_a.scales.clone())?,
            },
            q_norm: testing::upload_device(&device, mix_bytes(&fixture.q_norm))?,
            wq_b: Fp8Projection {
                codes: testing::upload_device(&device, fixture.wq_b.codes.clone())?,
                scale: testing::upload_device(&device, fixture.wq_b.scales.clone())?,
            },
            wkv: Fp8Projection {
                codes: testing::upload_device(&device, fixture.wkv.codes.clone())?,
                scale: testing::upload_device(&device, fixture.wkv.scales.clone())?,
            },
            kv_norm: testing::upload_device(&device, mix_bytes(&fixture.kv_norm))?,
            attn_sink: testing::upload(
                &device.upload,
                fixture
                    .sink
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            wo_a: testing::upload_device(&device, fixture.wo_a_codes.clone())?,
            wo_a_scale: testing::upload_device(&device, fixture.wo_a_scales.clone())?,
            wo_b: Fp8Projection {
                codes: testing::upload_device(&device, fixture.wo_b.codes.clone())?,
                scale: testing::upload_device(&device, fixture.wo_b.scales.clone())?,
            },
        },
    )?;
    let mut engine = Engine {
        capture_fail_after_layer: None,
        capture_fail_stage: None,
        flint_window_capture: None,
        hc: None,
        glm_dsa: None,
        deepseek_mixer: Some(mixer),
        deepseek_ffn: None,
        deepseek_engram: None,
        qwen: None,
        recurrent: None,
        #[cfg(feature = "cuda")]
        diffusion: None,
        moe: None,
        moe_slots: None,
        moe_prefill: None,
        moe_test_ffn: None,
        flint_legacy_overflow_prefill: false,
        flint_frozen_decode_length: false,
        #[cfg(feature = "cuda")]
        mtp: None,
        #[cfg(feature = "cuda")]
        mtp_state: None,
        #[cfg(feature = "cuda")]
        mtp_epoch: 0,
        images: None,
        weights: Weights {
            embed: Some(testing::upload_device(
                &device,
                vec![bf16::ZERO; 8 * MIX_HIDDEN],
            )?),
            layers: Vec::new(),
            norm: None,
            head: s.alloc_zeros(1)?,
            bytes: 0,
        },
        catalog: None,
        #[cfg(feature = "cuda")]
        dense_graphs: Vec::new(),
        state,
        capture_checkpoint: None,
        work,
        ops,
        blas,
        flash: None,
        decode: None,
        logits_f32: None,
        qwen_device_prefix: false,
        forward_rows: (1..=MIX_ROWS).collect(),
        graphs: Vec::new(),
        closure,
        graph: None,
        poisoned: false,
        spec_budget: Default::default(),
        spec_graph: false,
        tree_builder: TreeBuilder::Waves,
        compare_builders: false,
        profile_rounds: false,
        runtime: runtime_dir.clone(),
        spec: None,
        hidden_capture: None,
        device: device.clone(),
        config: spec.config(),
        model_spec: spec.clone(),
        capacity: MIX_SEED_STEPS + MIX_ROWS + 8,
        chunk: MIX_ROWS,
        workspace_rows: MIX_ROWS,
        trace_layer: 0,
        position: 0,
        #[cfg(feature = "cuda")]
        prefix_identity: None,
        #[cfg(feature = "cuda")]
        prefix_identity_load_ms: 0.0,
        logits_cache: PrefixLogitsCache::default(),
        committed_prefix_ids: Vec::new(),
        pending_token: None,
        resident_ids_len: 0,
        last_input_kind: None,
        #[cfg(all(test, feature = "cuda"))]
        diffusion_single_step: false,
        #[cfg(all(test, feature = "cuda"))]
        diffusion_forced_draws: None,
    };
    device.finish_upload()?;
    // Seed the ring past the wrap: positions 0..130 written one row per
    // step, then the final rows 131..133 decode across the wrap.
    for position in 0..MIX_SEED_STEPS {
        let x = mix_x(5, position);
        s.memcpy_htod(&x, &mut engine.work.n.slice_mut(..MIX_HIDDEN))?;
        engine.position = position;
        engine
            .state
            .set_sequence(s, position as u32, 1, MIX_ROWS as u32)?;
        engine.run_mixer(
            crate::model_spec::Mixer::FullAttention,
            0,
            Step {
                rows: 1,
                input: Input::Ids,
                head: Head::None,
                mask: Mask::Causal,
            },
            &mut None,
        )?;
    }
    let seed_ring = engine.state.latent_ring(0)?;
    let seed_ring_codes: Vec<u8> = s.clone_dtoh(&seed_ring.codes)?;
    let seed_ring_scales: Vec<u8> = s.clone_dtoh(&seed_ring.scales)?;
    let final_x: Vec<bf16> = (0..MIX_ROWS)
        .flat_map(|row| mix_x(5, MIX_SEED_STEPS + row))
        .collect();
    s.memcpy_htod(
        &final_x,
        &mut engine.work.n.slice_mut(..MIX_ROWS * MIX_HIDDEN),
    )?;
    engine.position = MIX_SEED_STEPS;
    engine
        .state
        .set_sequence(s, MIX_SEED_STEPS as u32, MIX_ROWS as u32, MIX_ROWS as u32)?;
    engine.run_mixer(
        crate::model_spec::Mixer::FullAttention,
        0,
        Step {
            rows: MIX_ROWS,
            input: Input::Ids,
            head: Head::None,
            mask: Mask::Causal,
        },
        &mut None,
    )?;
    s.synchronize()?;
    let qkv: Vec<bf16> = s.clone_dtoh(
        &engine
            .work
            .qkv
            .slice(..MIX_ROWS * (MIX_Q_WIDTH + MIX_HEAD_DIM)),
    )?;
    let out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..MIX_ROWS * MIX_HIDDEN))?;
    let mixer_ref = engine.deepseek_mixer.as_ref().unwrap();
    let o: Vec<bf16> = s.clone_dtoh(&mixer_ref.o.slice(..MIX_ROWS * MIX_Q_WIDTH))?;
    let groups: Vec<bf16> = s.clone_dtoh(
        &mixer_ref
            .groups
            .slice(..MIX_ROWS * MIX_O_GROUPS * MIX_O_RANK),
    )?;
    let ring = engine.state.latent_ring(0)?;
    let ring_codes: Vec<u8> = s.clone_dtoh(&ring.codes)?;
    let ring_scales: Vec<u8> = s.clone_dtoh(&ring.scales)?;

    // Oracle: q_lora -> q_norm (the pulled buffer is post-norm).
    let mut oracle_q_norm: Vec<Vec<bf16>> = Vec::with_capacity(MIX_ROWS);
    let mut max_lora = 0.0f64;
    for row in 0..MIX_ROWS {
        let x = &final_x[row * MIX_HIDDEN..(row + 1) * MIX_HIDDEN];
        let quant_x: Vec<bf16> = mix_decoded_acts(x)?;
        let lora = mix_linear(
            &mix_fp8_weights(&fixture.wq_a, MIX_LORA, MIX_HIDDEN),
            &quant_x,
            MIX_LORA,
            MIX_HIDDEN,
        );
        max_lora = max_lora.max(
            lora.iter()
                .map(|v| f64::from(v.to_f32()).abs())
                .fold(0.0f64, f64::max),
        );
        let sumsq: f64 = lora
            .iter()
            .map(|v| f64::from(v.to_f32()) * f64::from(v.to_f32()))
            .sum();
        let rms = (sumsq / MIX_LORA as f64).sqrt();
        ensure!(
            rms >= 0.2,
            "fixture q_lora rms {rms} is below the frozen tolerance floor (rstd <= 5)"
        );
        oracle_q_norm.push(mix_rms(&lora, &fixture.q_norm));
    }
    ensure!(
        max_lora <= 24.0,
        "fixture wq_a output {max_lora} exceeds the frozen tolerance amplitudes"
    );
    let max_qn = oracle_q_norm
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| f64::from(v.to_f32()).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        max_qn <= 6.0,
        "fixture q_norm magnitude {max_qn} exceeds the frozen tolerance amplitudes"
    );
    let q_lora_device: Vec<bf16> = s.clone_dtoh(&mixer_ref.q_lora.slice(..MIX_ROWS * MIX_LORA))?;
    for row in 0..MIX_ROWS {
        mix_check(
            "q_norm",
            &q_lora_device[row * MIX_LORA..(row + 1) * MIX_LORA],
            &oracle_q_norm[row],
            MIX_NORM_ABS_TOL,
        )?;
    }
    // q: wq_b + rope from the matched q_norm input (the device's own).
    let mut oracle_q: Vec<Vec<bf16>> = Vec::with_capacity(MIX_ROWS);
    for row in 0..MIX_ROWS {
        let quant_lora: Vec<bf16> =
            mix_decoded_acts(&q_lora_device[row * MIX_LORA..(row + 1) * MIX_LORA])?;
        let mut q = mix_linear(
            &mix_fp8_weights(&fixture.wq_b, MIX_Q_WIDTH, MIX_LORA),
            &quant_lora,
            MIX_Q_WIDTH,
            MIX_LORA,
        );
        mix_rope_tail(&mut q, MIX_HEAD_DIM, &inv_freq, MIX_SEED_STEPS + row);
        oracle_q.push(q);
    }
    let max_q = oracle_q
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| f64::from(v.to_f32()).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        max_q <= 8.0,
        "fixture q magnitude {max_q} exceeds the frozen tolerance amplitudes"
    );
    for row in 0..MIX_ROWS {
        mix_check(
            "q post-rope",
            &qkv[row * MIX_Q_WIDTH..(row + 1) * MIX_Q_WIDTH],
            &oracle_q[row],
            MIX_Q_ABS_TOL,
        )?;
    }
    // kv path: wkv -> kv_norm -> rope -> ring quantization, from x
    // directly; the ring check below gates the pre-quant kv values.
    let mut oracle_ring: Vec<(Vec<u8>, Vec<u8>)> =
        (0..MIX_WINDOW).map(|_| (Vec::new(), Vec::new())).collect();
    let mut max_kv = 0.0f64;
    for position in 0..MIX_SEED_STEPS + MIX_ROWS {
        let x = if position < MIX_SEED_STEPS {
            mix_x(5, position)
        } else {
            final_x[(position - MIX_SEED_STEPS) * MIX_HIDDEN
                ..(position - MIX_SEED_STEPS + 1) * MIX_HIDDEN]
                .to_vec()
        };
        let quant_kv_x: Vec<bf16> = mix_decoded_acts(&x)?;
        let kv = mix_linear(
            &mix_fp8_weights(&fixture.wkv, MIX_HEAD_DIM, MIX_HIDDEN),
            &quant_kv_x,
            MIX_HEAD_DIM,
            MIX_HIDDEN,
        );
        let mut kv = mix_rms(&kv, &fixture.kv_norm);
        mix_rope_tail(&mut kv, MIX_HEAD_DIM, &inv_freq, position);
        max_kv = max_kv.max(
            kv.iter()
                .map(|v| f64::from(v.to_f32()).abs())
                .fold(0.0f64, f64::max),
        );
        let (codes, scales) = mix_quant32(&kv)?;
        oracle_ring[position % MIX_WINDOW] = (codes, scales);
    }
    ensure!(
        max_kv <= 4.0,
        "fixture kv magnitude {max_kv} exceeds the frozen tolerance amplitudes"
    );
    let max_k = oracle_ring
        .iter()
        .flat_map(|(codes, scales)| {
            codes.iter().enumerate().map(move |(d, code)| {
                f64::from(crate::fp8::decode_e4m3(*code)) * mix_e8m0(scales[d / 32])
            })
        })
        .map(|v| v.abs())
        .fold(0.0f64, f64::max);
    ensure!(
        max_k <= 4.0,
        "fixture ring value {max_k} exceeds the frozen tolerance amplitudes"
    );
    let nblocks = MIX_HEAD_DIM / 32;
    // One E4M3 grid step at the decoded value (the device and oracle may
    // straddle one rounding boundary where the pre-quant BF16 kv differs
    // by one ulp) plus one BF16 ulp at the asserted |kv| <= 4.
    for slot in 0..MIX_WINDOW {
        let (want_codes, want_scales) = &oracle_ring[slot];
        ensure!(
            !want_codes.is_empty(),
            "oracle ring slot {slot} was never written"
        );
        for d in 0..MIX_HEAD_DIM {
            let got = f64::from(crate::fp8::decode_e4m3(ring_codes[slot * MIX_HEAD_DIM + d]))
                * mix_e8m0(ring_scales[slot * nblocks + d / 32]);
            let want =
                f64::from(crate::fp8::decode_e4m3(want_codes[d])) * mix_e8m0(want_scales[d / 32]);
            ensure!(
                (got - want).abs() <= mix_e4m3_step(want) + 0.032,
                "ring slot {slot} dim {d} decodes to {got}; the oracle quantization gives {want}"
            );
        }
    }
    // Attention over the matched device q and ring (checked post-rope
    // above), sink and inverse rope from the FP64 table.
    let mut oracle_o: Vec<Vec<bf16>> = Vec::with_capacity(MIX_ROWS);
    for row in 0..MIX_ROWS {
        let position = MIX_SEED_STEPS + row;
        let count = (position + 1).min(MIX_WINDOW);
        let oldest = position + 1 - count;
        // The mixer writes q rows as one dense block, then the kv rows.
        let q_dev = &qkv[row * MIX_Q_WIDTH..(row + 1) * MIX_Q_WIDTH];
        let mut o = vec![bf16::ZERO; MIX_Q_WIDTH];
        for head in 0..MIX_HEADS {
            let q = &q_dev[head * MIX_HEAD_DIM..(head + 1) * MIX_HEAD_DIM];
            // Device ring as of this row: the seed-phase pull plus this
            // step's decode writes (later rows overwrite the oldest slots
            // that earlier rows still attend over, the wrap).
            let mut snap: Vec<(Vec<u8>, Vec<u8>)> = (0..MIX_WINDOW)
                .map(|slot| {
                    (
                        seed_ring_codes[slot * MIX_HEAD_DIM..(slot + 1) * MIX_HEAD_DIM].to_vec(),
                        seed_ring_scales[slot * nblocks..(slot + 1) * nblocks].to_vec(),
                    )
                })
                .collect();
            for r in 0..=row {
                let slot = (MIX_SEED_STEPS + r) % MIX_WINDOW;
                snap[slot] = (
                    ring_codes[slot * MIX_HEAD_DIM..(slot + 1) * MIX_HEAD_DIM].to_vec(),
                    ring_scales[slot * nblocks..(slot + 1) * nblocks].to_vec(),
                );
            }
            let slot = |p: usize| p % MIX_WINDOW;
            let mut scores = Vec::with_capacity(count);
            for p in oldest..=position {
                let (codes, scales) = &snap[slot(p)];
                let mut dot = 0.0f64;
                for d in 0..MIX_HEAD_DIM {
                    dot += f64::from(q[d].to_f32())
                        * f64::from(crate::fp8::decode_e4m3(codes[d]))
                        * mix_e8m0(scales[d / 32]);
                }
                scores.push(dot * (MIX_HEAD_DIM as f64).powf(-0.5));
            }
            let sink = f64::from(fixture.sink[head]);
            let max = scores.iter().copied().fold(sink, f64::max);
            let mut denom = (sink - max).exp();
            for score in &scores {
                denom += (score - max).exp();
            }
            let mut acc = vec![0.0f64; MIX_HEAD_DIM];
            for (i, score) in scores.iter().enumerate() {
                let weight = (score - max).exp() / denom;
                let p = oldest + i;
                let (codes, scales) = &snap[slot(p)];
                for d in 0..MIX_HEAD_DIM {
                    acc[d] += weight
                        * f64::from(crate::fp8::decode_e4m3(codes[d]))
                        * mix_e8m0(scales[d / 32]);
                }
            }
            let tail = MIX_HEAD_DIM - 2 * inv_freq.len();
            for i in 0..inv_freq.len() {
                let angle = position as f64 * f64::from(inv_freq[i]);
                let (c, s) = (angle.cos(), angle.sin());
                let a = acc[tail + 2 * i];
                let b = acc[tail + 2 * i + 1];
                acc[tail + 2 * i] = a * c + b * s;
                acc[tail + 2 * i + 1] = -a * s + b * c;
            }
            for (d, value) in acc.iter().enumerate() {
                o[head * MIX_HEAD_DIM + d] = bf16::from_f64(*value);
            }
        }
        oracle_o.push(o);
    }
    let max_o = oracle_o
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| f64::from(v.to_f32()).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        max_o <= 4.0,
        "fixture attention output {max_o} exceeds the frozen tolerance amplitudes"
    );
    for row in 0..MIX_ROWS {
        mix_check(
            "attention output",
            &o[row * MIX_Q_WIDTH..(row + 1) * MIX_Q_WIDTH],
            &oracle_o[row],
            MIX_O_ABS_TOL,
        )?;
    }
    // Group projection of the matched device o (identical quantization
    // inputs on both sides), then wo_b of the matched device groups.
    let mut oracle_group_bf16: Vec<Vec<bf16>> = Vec::with_capacity(MIX_ROWS);
    for row in 0..MIX_ROWS {
        let o_row = &o[row * MIX_Q_WIDTH..(row + 1) * MIX_Q_WIDTH];
        let (codes, scales) = mix_quant32(o_row)?;
        let mut projection = vec![0.0f64; MIX_O_GROUPS * MIX_O_RANK];
        for (col, out) in projection.iter_mut().enumerate() {
            let group = col / MIX_O_RANK;
            let mut acc = 0.0f64;
            for block in 0..MIX_O_IN / 32 {
                let scale = mix_e8m0(scales[group * (MIX_O_IN / 32) + block])
                    * mix_e8m0(fixture.wo_a_scales[col / 32 * (MIX_O_IN / 32) + block]);
                let mut sum = 0.0f64;
                for j in 0..32 {
                    let d = block * 32 + j;
                    sum += f64::from(crate::fp8::decode_e4m3(codes[group * MIX_O_IN + d]))
                        * f64::from(crate::fp8::decode_e4m3(
                            fixture.wo_a_codes[col * MIX_O_IN + d],
                        ));
                }
                acc += sum * scale;
            }
            *out = acc;
        }
        let max = projection.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        ensure!(
            max <= 600.0,
            "fixture group projection {max} exceeds the frozen tolerance amplitudes"
        );
        oracle_group_bf16.push(projection.iter().map(|v| bf16::from_f64(*v)).collect());
    }
    for row in 0..MIX_ROWS {
        mix_check(
            "group projection",
            &groups[row * MIX_O_GROUPS * MIX_O_RANK..(row + 1) * MIX_O_GROUPS * MIX_O_RANK],
            &oracle_group_bf16[row],
            MIX_GROUP_ABS_TOL,
        )?;
    }
    let mut oracle_out: Vec<Vec<bf16>> = Vec::with_capacity(MIX_ROWS);
    for row in 0..MIX_ROWS {
        let input = &groups[row * MIX_O_GROUPS * MIX_O_RANK..(row + 1) * MIX_O_GROUPS * MIX_O_RANK];
        let quant_input: Vec<bf16> = mix_decoded_acts(input)?;
        oracle_out.push(mix_linear(
            &mix_fp8_weights(&fixture.wo_b, MIX_HIDDEN, MIX_O_GROUPS * MIX_O_RANK),
            &quant_input,
            MIX_HIDDEN,
            MIX_O_GROUPS * MIX_O_RANK,
        ));
    }
    let max_out = oracle_out
        .iter()
        .flat_map(|row| row.iter())
        .map(|v| f64::from(v.to_f32()).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        max_out <= 32.0,
        "fixture mixer output {max_out} exceeds the frozen tolerance amplitudes"
    );
    for row in 0..MIX_ROWS {
        mix_check(
            "mixer output",
            &out[row * MIX_HIDDEN..(row + 1) * MIX_HIDDEN],
            &oracle_out[row],
            MIX_OUT_ABS_TOL,
        )?;
    }

    // Planted wrong-slot control: a foreign row lands in one visible ring
    // slot (the wrong-slot-write failure mode), re-run the final row's
    // step (its own slot is rewritten identically) and require the output
    // to move beyond the mixer-output tolerance. A two-row swap cancels
    // under near-uniform weights; a large planted row does not.
    {
        let (mut codes_host, mut scales_host) = {
            let ring = engine.state.latent_ring(0)?;
            (s.clone_dtoh(&ring.codes)?, s.clone_dtoh(&ring.scales)?)
        };
        for d in 0..MIX_HEAD_DIM {
            codes_host[10 * MIX_HEAD_DIM + d] = 0x7Eu8;
        }
        for block in 0..nblocks {
            scales_host[10 * nblocks + block] = 0x89u8;
        }
        let ring = engine.state.latent_ring_mut(0)?;
        s.memcpy_htod(&codes_host, &mut ring.codes)?;
        s.memcpy_htod(&scales_host, &mut ring.scales)?;
    }
    let x = mix_x(5, MIX_SEED_STEPS);
    s.memcpy_htod(&x, &mut engine.work.n.slice_mut(..MIX_HIDDEN))?;
    engine.position = MIX_SEED_STEPS;
    engine
        .state
        .set_sequence(s, MIX_SEED_STEPS as u32, 1, MIX_ROWS as u32)?;
    engine.run_mixer(
        crate::model_spec::Mixer::FullAttention,
        0,
        Step {
            rows: 1,
            input: Input::Ids,
            head: Head::None,
            mask: Mask::Causal,
        },
        &mut None,
    )?;
    s.synchronize()?;
    let control: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..MIX_HIDDEN))?;
    let mut caught = 0usize;
    for h in 0..MIX_HIDDEN {
        let (distance, abs, _) = crate::verify::bf16_ulp_max(
            &format!("deepseek.mix.wrong_slot[{h}]"),
            &[control[h]],
            &[out[h]],
            None,
        )?;
        if u32::from(distance) > MIX_ULP_TOL && abs > MIX_OUT_ABS_TOL {
            caught += 1;
        }
    }
    ensure!(
        caught > 0,
        "planted wrong-slot ring control escaped ({caught} of {MIX_HIDDEN} elements beyond tolerance)"
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&runtime_dir);
    Ok(())
}

/// The dense load partitions the manifest Text scope exactly: the
/// per-layer mHC/mixer/FFN-shared/router tensors are resident (the four
/// BF16-consumed projections dequantize from E4M3/E8M0), and the routed
/// experts, sparse-attention, engram, image-token and bias_vl tensors
/// stay deferred with their unbound runtimes.
#[test]
fn deepseek_dense_load_partitions_the_manifest_text_scope() {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))
    .unwrap();
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null).unwrap();
    let mut expected = std::collections::BTreeMap::new();
    crate::checkpoint::MappedCheckpoint::deepseek_v41_entries(&spec, &mut expected).unwrap();
    let mut counts = std::collections::BTreeMap::new();
    for (name, (_, _, scope)) in &expected {
        if *scope != crate::checkpoint::TensorScope::Text {
            continue;
        }
        *counts.entry(dense_load(name)).or_insert(0usize) += 1;
    }
    let count = |class: DenseLoad| counts.get(&class).copied().unwrap_or(0);
    // 29 resident tensors x 40 layers + embed/head/norm (the four
    // projection code/scale pairs are resident natively); 2304 expert
    // tensors per layer plus 98 sparse/engram/bias_vl/image deferrals.
    assert_eq!(count(DenseLoad::Resident), 29 * 40 + 3 + 8 + 43);
    assert_eq!(count(DenseLoad::Deferred), 2304 * 40 + 98 - 8 - 43);
    let mut layer0 = std::collections::BTreeMap::new();
    for name in expected.keys() {
        if name.starts_with("layers.0.") {
            *layer0.entry(dense_load(name)).or_insert(0usize) += 1;
        }
    }
    assert_eq!(
        (
            layer0.get(&DenseLoad::Resident),
            layer0.get(&DenseLoad::Deferred)
        ),
        (Some(&29), Some(&(2304 + 1)))
    );
    // Names to weights: every bound-runtime family of every layer lands
    // in a loaded class, and the globals classify.
    for layer in 0..40 {
        let p = format!("layers.{layer}");
        for name in [
            format!("{p}.hc_attn_fn"),
            format!("{p}.hc_ffn_base"),
            format!("{p}.hc_attn_scale"),
            format!("{p}.attn.q_norm.weight"),
            format!("{p}.attn.kv_norm.weight"),
            format!("{p}.attn.attn_sink"),
            format!("{p}.attn.wo_a.weight"),
            format!("{p}.attn.wo_a.scale"),
            format!("{p}.attn_norm.weight"),
            format!("{p}.ffn_norm.weight"),
            format!("{p}.ffn.gate.weight"),
            format!("{p}.ffn.gate.bias"),
            format!("{p}.ffn.shared_experts.w1.weight"),
            format!("{p}.ffn.shared_experts.w1.scale"),
        ] {
            assert_eq!(dense_load(&name), DenseLoad::Resident, "{name}");
        }
        for role in ["wq_a", "wq_b", "wkv", "wo_b"] {
            assert_eq!(
                dense_load(&format!("{p}.attn.{role}.weight")),
                DenseLoad::Resident
            );
            assert_eq!(
                dense_load(&format!("{p}.attn.{role}.scale")),
                DenseLoad::Resident
            );
        }
        assert_eq!(
            dense_load(&format!("{p}.ffn.gate.bias_vl")),
            DenseLoad::Deferred
        );
    }
    for name in ["embed.weight", "head.weight", "norm.weight"] {
        assert_eq!(dense_load(name), DenseLoad::Resident);
    }
    for name in ["image_start", "image_end", "image_newline"] {
        assert_eq!(dense_load(name), DenseLoad::Deferred);
    }
    // Geometry vs the manifest: the resident projection codes carry the
    // MixerGeometry extents and the resident FFN tensors carry the
    // FfnGeometry extents.
    let mix = MixerGeometry::new(&spec).unwrap();
    let ffng = FfnGeometry::new(&spec).unwrap();
    let shape_of = |name: &str| expected.get(name).unwrap().1.clone();
    for (role, n, k) in [
        ("wq_a", mix.q_lora, mix.hidden),
        ("wq_b", mix.heads * mix.head_dim, mix.q_lora),
        ("wkv", mix.head_dim, mix.hidden),
        ("wo_b", mix.hidden, mix.o_groups * mix.o_rank),
    ] {
        assert_eq!(
            shape_of(&format!("layers.0.attn.{role}.weight")),
            vec![n, k],
            "{role}"
        );
    }
    let experts = ffng.experts;
    for (name, shape) in [
        ("layers.0.ffn.gate.weight", vec![experts, ffng.hidden]),
        ("layers.0.ffn.gate.bias", vec![experts]),
        (
            "layers.0.ffn.shared_experts.w1.weight",
            vec![ffng.shared_intermediate, ffng.hidden],
        ),
        (
            "layers.0.ffn.shared_experts.w2.weight",
            vec![ffng.hidden, ffng.shared_intermediate],
        ),
        ("layers.0.attn_norm.weight", vec![ffng.hidden]),
    ] {
        assert_eq!(shape_of(name), shape, "{name}");
    }
}

#[test]
fn deepseek_ffn_geometry_derives_from_the_config() {
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))
    .unwrap();
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null).unwrap();
    let g = FfnGeometry::new(&spec).unwrap();
    // Derived dims against the manifest (config.json text_config): 384
    // routed experts, top-6, moe_intermediate_size 2304, one shared
    // expert (shared intermediate 2304), hidden 5120, SwiGLU limit 10,
    // routed scaling 1.5, sqrt-softplus score.
    assert_eq!(
        (
            g.hidden,
            g.experts,
            g.top_k,
            g.expert_intermediate,
            g.shared_intermediate
        ),
        (5120, 384, 6, 2304, 2304)
    );
    assert_eq!((g.limit, g.routed_scaling), (10.0, 1.5));
    assert_eq!(g.score, RouterScore::SqrtSoftplus);
    // Stored layouts: gate.weight [384,5120] bf16, gate.bias [384] f32,
    // norms [5120] bf16; shared expert E4M3 codes with [72,160]/[160,72]
    // E8M0 block-scale grids; routed experts E2M1 codes packed two per
    // byte with one E8M0 scale per 32 elements of each row.
    assert_eq!(
        g.ffn_weight_extents(),
        [
            ("gate_weight", 2 * 384 * 5120),
            ("gate_bias", 4 * 384),
            ("norm", 2 * 5120),
            ("post_norm", 2 * 5120),
            ("shared_gate_codes", 2304 * 5120),
            ("shared_gate_scales", 72 * 160),
            ("shared_up_codes", 2304 * 5120),
            ("shared_up_scales", 72 * 160),
            ("shared_down_codes", 5120 * 2304),
            ("shared_down_scales", 160 * 72),
        ]
    );
    assert_eq!(
        g.routed_weight_extents(),
        [
            ("gate_codes", 2304 * 2560),
            ("gate_scales", 2304 * 160),
            ("up_codes", 2304 * 2560),
            ("up_scales", 2304 * 160),
            ("down_codes", 5120 * 1152),
            ("down_scales", 5120 * 72),
        ]
    );
    let mut bad = spec.clone();
    bad.moe.as_mut().unwrap().score = RouterScore::Softmax;
    let error = FfnGeometry::new(&bad).unwrap_err().to_string();
    assert!(
        error.contains("sqrt-softplus"),
        "geometry error {error:?} does not name the score"
    );
    let mut bad = spec.clone();
    bad.deepseek_v41.as_mut().unwrap().swiglu_limit = 0.0;
    let error = FfnGeometry::new(&bad).unwrap_err().to_string();
    assert!(
        error.contains("SwiGLU limit"),
        "geometry error {error:?} does not name the limit"
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn backbone_router_checked_half_gpu() -> Result<()> {
    let config = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let spec = ModelSpec::deepseek_v41(&config, &serde_json::Value::Null)?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let mut ffn = DeepseekFfn::new(&device.ctx, s, &spec, 1, 17)?;
    let (experts, h) = (ffn.geometry.experts, ffn.geometry.hidden);
    assert_eq!((experts, h), (384, 5120));
    let extent = ffn.geometry.ffn_weight_extents();
    let blank = |i: usize| s.alloc_zeros(extent[i].1);
    let mut codes = vec![bf16::ZERO; experts * h];
    let coeff = |e: usize| if e < 8 { e as f32 - 4.0 } else { -16.0 };
    for e in 0..experts {
        codes[e * h] = bf16::from_f32(coeff(e));
    }
    codes[7 * h + 1] = bf16::from_f32(256.);
    let mut bias = vec![0f32; experts];
    bias[0] = 64.;
    let mut gate_weight = s.clone_htod(&mix_bytes(&codes))?;
    let mut cast = half_input::CheckedHalfInput::new(&device.ctx, s, 17 * h)?;
    let name = "layers.0.ffn.gate.weight";
    for invalid in [65536., f32::NAN, f32::NEG_INFINITY] {
        let original = mix_bytes(&[bf16::from_f32(1.), bf16::from_f32(invalid)]);
        let mut invalid_weight = s.clone_htod(&original)?;
        let message = cast
            .weight(s, name, &mut invalid_weight)
            .unwrap_err()
            .to_string();
        assert!(message.contains(name));
        assert_eq!(s.clone_dtoh(&invalid_weight)?, original);
    }
    let edge = [
        bf16::ZERO,
        bf16::NEG_ZERO,
        bf16::from_f32(65280.),
        bf16::from_bits((102 << 7) | 64),
    ];
    let source = s.clone_htod(&edge)?;
    let mut weight_edge = s.clone_htod(&mix_bytes(&edge))?;
    cast.weight(s, name, &mut weight_edge)?;
    let bytes = s.clone_dtoh(&weight_edge)?;
    let words: Vec<_> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|w| u16::from_le_bytes(*w))
        .collect();
    assert_eq!(words, [0, 0x8000, half::f16::from_f32(65280.).to_bits(), 0]);
    cast.activation(s, &source, 0, edge.len())?;
    cast.check(s, "DeepSeek router activation")?;
    let activation = s.clone_dtoh(&cast.input.slice(..edge.len()))?;
    assert_eq!(
        activation.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0, 0x8000, half::f16::from_f32(65280.).to_bits(), 1]
    );
    cast.weight(s, name, &mut gate_weight)?;
    ffn.bind_layer(
        s,
        0,
        FfnWeights {
            gate_weight,
            gate_bias: s.clone_htod(
                &bias
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            norm: blank(2)?,
            post_norm: blank(3)?,
            shared_gate_codes: blank(4)?,
            shared_gate_scales: blank(5)?,
            shared_up_codes: blank(6)?,
            shared_up_scales: blank(7)?,
            shared_down_codes: blank(8)?,
            shared_down_scales: blank(9)?,
        },
    )?;
    ffn.half_router = Some(cast);
    let mut src = vec![bf16::ZERO; 17 * h];
    for r in 0..17 {
        src[r * h] = bf16::from_f32((r % 3 + 1) as f32);
        src[r * h + 1] = bf16::from_f32(512.);
    }
    let x = s.clone_htod(&src)?;
    for (rows, chunk) in [(1, 1), (4, 4), (17, 17), (17, 1)] {
        ffn.route_only(s, rows, &x, 0, chunk)?;
        let logits = s.clone_dtoh(&ffn.logits.slice(..rows * experts))?;
        let ids = s.clone_dtoh(&ffn.ids.slice(..rows * 6))?;
        let weights = s.clone_dtoh(&ffn.route_weights.slice(..rows * 6))?;
        for r in 0..rows {
            let expected: Vec<f32> = (0..experts)
                .map(|e| coeff(e) * src[r * h].to_f32() + if e == 7 { 131072. } else { 0. })
                .collect();
            assert_eq!(&logits[r * experts..(r + 1) * experts], &expected);
            let (want_ids, want_weights) = crate::backend::cuda::moe::reference::noaux_tc_route(
                &expected,
                &bias,
                6,
                RouterScore::SqrtSoftplus,
                1.5,
            )?;
            assert_eq!(&ids[r * 6..(r + 1) * 6], &want_ids);
            for (got, want) in weights[r * 6..(r + 1) * 6].iter().zip(want_weights) {
                assert!((got - want).abs() <= 2e-6);
            }
        }
    }
    let mut changing = s.clone_htod(&src)?;
    for (index, invalid) in [65536., -65536., f32::INFINITY, f32::NAN]
        .into_iter()
        .enumerate()
    {
        ffn.tiered = index % 2 == 0;
        s.memcpy_htod(&[bf16::from_f32(invalid)], &mut changing.slice_mut(..1))?;
        let error = ffn
            .route_only(s, 1, &changing, 0, 1)
            .unwrap_err()
            .to_string();
        assert!(error.contains("DeepSeek router activation"));
        ffn.route_only(s, 1, &x, 0, 1)?;
    }
    assert!(ffn.route_only(s, 1, &changing, usize::MAX, 1).is_err());
    ffn.tiered = false;
    let graph =
        super::super::moe::graphs::record_stream(s, || ffn.route_only(s, 1, &changing, 0, 1))?;
    graph.upload()?;
    for value in [1., f32::NEG_INFINITY, 1.] {
        s.memcpy_htod(&[bf16::from_f32(value)], &mut changing.slice_mut(..1))?;
        graph.launch()?;
        let cast = ffn
            .half_router
            .as_mut()
            .context("missing router conversion")?;
        let checked = cast.check(s, "DeepSeek router activation");
        if value.is_finite() {
            checked?;
            assert_eq!(s.clone_dtoh(&ffn.logits.slice(7..8))?[0], 131075.);
        } else {
            assert!(
                checked
                    .unwrap_err()
                    .to_string()
                    .contains("DeepSeek router activation")
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn tier_route_receipt_reuses_live_spans_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut receipt = RouteReadback::new(s, 17, 6)?;
    let addresses = receipt.destinations;
    let ids = (0..102).map(|i| (i * 37 + 3) % 384).collect::<Vec<i32>>();
    let mut weights = (0..102).map(|i| (i as f32 + 1.) / 128.).collect::<Vec<_>>();
    let dev_ids = s.clone_htod(&ids)?;
    let mut dev_weights = s.clone_htod(&weights)?;
    for (i, rows) in [1, 4, 17, 1].into_iter().enumerate() {
        if i == 3 {
            weights[0] = 0.9375;
            s.memcpy_htod(&weights, &mut dev_weights)?;
        }
        let count = rows * 6;
        let (actual_ids, actual_weights) = receipt.read(s, &dev_ids, &dev_weights, count)?;
        assert_eq!(actual_ids, &ids[..count]);
        assert_eq!(actual_weights, &weights[..count]);
        assert_eq!(receipt.destinations, addresses);
    }
    assert!(receipt.read(s, &dev_ids, &dev_weights, 103).is_err());
    Ok(())
}

#[test]
fn deepseek_router_weights_follow_the_unbiased_score() -> Result<()> {
    use crate::backend::cuda::moe::reference::noaux_tc_route;
    let logits = [0.25f32, -1.5, 2.0, 0.0, -0.5, 3.0, 1.25, -2.0];
    let score = |logit: f64| (logit.max(0.0) + (-logit.abs()).exp().ln_1p()).sqrt();
    let scores: Vec<f64> = logits.iter().map(|&v| score(f64::from(v))).collect();
    let flat = [0.1f32; 8];
    let (ids, weights) = noaux_tc_route(&logits, &flat, 3, RouterScore::SqrtSoftplus, 1.5)?;
    // Top-3 biased scores descend 5, 2, 6; ties (none here) pick lower ids.
    assert_eq!(ids, vec![5, 2, 6]);
    let selected: Vec<f64> = ids.iter().map(|&id| scores[id as usize]).collect();
    let sum: f64 = selected.iter().sum::<f64>() + 1e-20;
    for (k, &weight) in weights.iter().enumerate() {
        let want = 1.5 * selected[k] / sum;
        assert!(
            (f64::from(weight) - want).abs() <= 1e-6,
            "router weight {k} {weight} != {want}"
        );
    }
    // Positive scores normalize to the routed scaling.
    let total: f32 = weights.iter().sum();
    assert!((total - 1.5).abs() <= 1e-4, "weights sum to {total}");
    // The bias steers selection only: a high bias pulls expert 0 in and
    // its weight still comes from expert 0's unbiased score.
    let mut steered = flat;
    steered[0] = 5.0;
    let (ids2, weights2) = noaux_tc_route(&logits, &steered, 3, RouterScore::SqrtSoftplus, 1.5)?;
    assert_eq!(ids2[0], 0);
    let sum2 = scores[0] + scores[5] + scores[2] + 1e-20;
    assert!(
        (f64::from(weights2[0]) - 1.5 * scores[0] / sum2).abs() <= 1e-6,
        "steered weight {} uses the biased score",
        weights2[0]
    );
    // Exact ties select the lower expert id.
    let tied = [1.0f32, 1.0, -3.0, -3.0, -3.0, -3.0, -3.0, -3.0];
    let (ids3, weights3) = noaux_tc_route(&tied, &flat, 2, RouterScore::SqrtSoftplus, 1.5)?;
    assert_eq!(ids3, vec![0, 1]);
    assert_eq!(weights3[0].to_bits(), weights3[1].to_bits());
    Ok(())
}

/// The two consumers of the shared clamped-SwiGLU arm: DeepSeek-V4.1 and
/// GLM-5.3, each with its spec-driven limit.
fn clamped_swiglu_specs() -> Result<Vec<crate::model_spec::ModelSpec>> {
    let deepseek: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let glm: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/data/glm53-flash-config.json"))?;
    Ok(vec![
        crate::model_spec::ModelSpec::deepseek_v41(&deepseek, &serde_json::Value::Null)?,
        crate::model_spec::ModelSpec::glm5_next(
            &glm,
            &serde_json::json!({"eos_token_id":[154820,154827,154829]}),
        )?,
    ])
}

// GPU gate: run in a granted window with FF_DS41_GPU_WINDOW=granted via
//   cargo test deepseek_clamped_swiglu_matches_oracle --lib -- --exact --ignored --test-threads=1
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_DS41_GPU_WINDOW=granted"]
fn deepseek_clamped_swiglu_matches_oracle() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    const ROWS: usize = 3;
    const WIDTH: usize = 5120;
    // |gate|, |up| <= 1.25*limit asserted; the FP32 silu and product
    // differ from the FP64 oracle by <= 3*2^-23*silu(1.25L)*1.25L =
    // 6.5e-4 at L = 10; 1e-3 covers it 1.5x.
    const SWIGLU_ABS_TOL: f64 = 1e-3;
    let device = Device::new(0)?;
    let s = &device.stream;
    for (spec_index, spec) in clamped_swiglu_specs()?.into_iter().enumerate() {
        ensure!(
            spec.swiglu_rounding() == crate::model_spec::SwigluRounding::ClampedTwice,
            "spec {spec_index} does not select ClampedTwice"
        );
        let limit = spec.swiglu_limit();
        let common = crate::backend::cuda::ops::CommonOpsRef::new_with_swiglu_rounding(
            &device.ctx,
            spec.swiglu_rounding(),
            limit,
        )?;
        // 1.25·limit after the pattern's 0.75 factor, straddling the
        // clamp on both branches.
        let amp = 1.25 * f64::from(limit) / 0.75;
        let gate: Vec<bf16> = (0..ROWS * WIDTH)
            .map(|i| bf16::from_f32((pattern(spec_index * 101 + i, 1.7) * amp) as f32))
            .collect();
        let up: Vec<bf16> = (0..ROWS * WIDTH)
            .map(|i| bf16::from_f32((pattern(spec_index * 211 + i, 3.1) * amp) as f32))
            .collect();
        ensure!(
            f64::from(limit) > 0.0 && amp > f64::from(limit),
            "fixture amplitude {amp} does not straddle the limit {limit}"
        );
        let value = |v: bf16| f64::from(v.to_f32());
        ensure!(
            gate.iter().any(|&v| value(v) > f64::from(limit))
                && gate.iter().any(|&v| value(v) < -f64::from(limit))
                && up.iter().any(|&v| value(v) > f64::from(limit))
                && up.iter().any(|&v| value(v) < -f64::from(limit)),
            "fixture never exceeds the clamp on some branch"
        );
        let meta = s.clone_htod(&[0i32, ROWS as i32, ROWS as i32, ROWS as i32, 1, 0, 0, 0])?;
        let (meta_ptr, _guard) = meta.device_ptr(s);
        let domain = RowDomain {
            meta: SeqRef { ptr: meta_ptr },
            row_base: 0,
            row_capacity: ROWS as u32,
        };
        let gb = testing::upload_device(&device, mix_bytes(&gate))?;
        let ub = testing::upload_device(&device, mix_bytes(&up))?;
        let mut yb = testing::zeros::<u8>(s, ROWS * WIDTH * 2)?;
        device.finish_upload()?;
        let dense3 = |slice: &crate::backend::gpu::CudaSlice<u8>| -> Result<Tensor<bf16, 3>> {
            weight_view::<bf16, 3>(slice, s, [ROWS as u32, 1, WIDTH as u32], "swiglu input")
        };
        common.gate.swiglu(
            s,
            domain,
            dense3(&gb)?,
            dense3(&ub)?,
            &mut TensorMut(dense3(&mut yb)?),
        )?;
        let yb_bytes: Vec<u8> = s.clone_dtoh(&yb)?;
        let got: Vec<bf16> = (0..yb_bytes.len())
            .step_by(2)
            .map(|i| {
                bf16::from_bits(u16::from_le_bytes(
                    yb_bytes[i..i + 2].try_into().expect("bf16 bytes"),
                ))
            })
            .collect();
        let silu = |x: f64| x / (1.0 + (-x).exp());
        let limit64 = f64::from(limit);
        let mut clamp_caught = 0usize;
        for i in 0..ROWS * WIDTH {
            let g = value(gate[i]);
            let u = value(up[i]);
            let want = bf16::from_f32(
                bf16::from_f64(silu(g.min(limit64))).to_f32() * u.clamp(-limit64, limit64) as f32,
            );
            let unclamped = bf16::from_f64(silu(g) * u);
            let (distance, abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.swiglu.s{spec_index}[{i}]"),
                &[got[i]],
                &[want],
                None,
            )?;
            ensure!(
                u32::from(distance) <= MIX_ULP_TOL || abs <= SWIGLU_ABS_TOL,
                "clamped swiglu spec {spec_index} element {i}: ulp {distance} abs {abs} (got {}, want {})",
                got[i],
                want
            );
            let (gap, gap_abs, _) = crate::verify::bf16_ulp_max(
                &format!("deepseek.swiglu.unclamped.s{spec_index}[{i}]"),
                &[want],
                &[unclamped],
                None,
            )?;
            if u32::from(gap) > MIX_ULP_TOL && gap_abs > SWIGLU_ABS_TOL {
                clamp_caught += 1;
            }
        }
        ensure!(
            clamp_caught > 0,
            "planted unclamped control escaped ({clamp_caught} of {} elements beyond tolerance)",
            ROWS * WIDTH
        );
    }
    Ok(())
}

// Production shapes (config.json text_config): hidden 5120, 384 experts,
// top-6, expert/shared intermediate 2304, SwiGLU limit 10, routed
// scaling 1.5.
const FF_HIDDEN: usize = 5120;
const FF_EXPERTS: usize = 384;
const FF_TOP_K: usize = 6;
const FF_INTER: usize = 2304;
/// The six bound routed experts; the bias steers every row's top-6 here.
const FF_BOUND: [usize; 6] = [17, 83, 149, 215, 301, 370];
const FF_ROWS: usize = 3;
/// 131 is prime, so the mutant step's position never repeats a fixture phase.
const FF_SEED_STEPS: usize = 131;
/// The router bias gap: bound experts +12, the rest -12. The oracle
/// asserts |logit| <= 12 (scores <= 3.5), so the 6th/7th biased-score
/// margin is at least 24 - 2*3.5 = 17; the gate asserts >= 1.0 against
/// the FP32 route noise 0.5*3e-4 = 1.5e-4.
const FF_BIAS: f32 = 12.0;
/// PostNorm FP32 rsqrt/multiply vs FP64: rstd <= 5 (rms >= 0.2 asserted)
/// and |w| <= 1.1 (asserted) over |x| <= 0.75 (fixture) give 15*2^-24*5*
/// 1.1*0.75 = 1.5e-3; 4e-3 covers it 2.7x.
const FF_NORM_ABS_TOL: f64 = 4e-3;
/// Router logits: the FP32 GEMV differs from the FP64 dot by
/// 15*2^-24*sum|w*n| <= 15*2^-24*180 = 1.6e-4 (budget asserted); 3e-4.
const FF_LOGITS_ABS_TOL: f64 = 3e-4;
/// Route weights: Delta logit <= 3e-4, sqrt-softplus slope <= 0.5 gives
/// Delta s/s <= 1.5e-4 (relative 1/2 below 0, s >= 0.83 above), so
/// Delta weight <= 1.5*2*1.5e-4 = 4.5e-4; 1e-3 covers it 2.2x.
const FF_ROUTE_W_ABS_TOL: f64 = 1e-3;
/// One BF16-ulp flip of a gate/up dot matters only below the clamp
/// (<= ulp(10) = 0.0625), moves the hidden state <= 1.3 and crosses at
/// most one E4M3 step (<= 8 at |state| <= 101 asserted), so the down dot
/// moves <= 8*6*2^-6 = 0.75 per flip; the FP32 down chunks add
/// 8*2^-24*4.2e4 = 0.020 (B_down asserted) -> 0.77; 1.0.
const FF_EXPERT_ABS_TOL: f64 = 1.0;
/// Six contributions and the shared row within FF_EXPERT_ABS_TOL each,
/// plus the FP32 combine 7*2^-24*7000 = 2.9e-3 (sum|v| <= 7*1000 asserted):
/// 7.1 -> 8.0.
const FF_FINAL_ABS_TOL: f64 = 8.0;

/// Host mirror of the shared act_quant rule over f32 values: amax per 32
/// floored at 1e-4, E8M0 scale 2^ceil(log2(amax/448)), E4M3-RNE codes.
fn ffn_quant32(values: &[f32]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / 32);
    for group in values.chunks(32) {
        let mut amax = 0.0f32;
        for &v in group {
            amax = amax.max(v.abs());
        }
        amax = amax.max(1e-4f32);
        let exponent = mix_log2_ceil(amax * (1.0f32 / 448.0f32));
        let scale = f32::from_bits(u32::try_from(exponent + 127)? << 23);
        for &v in group {
            codes.push(crate::fp8::encode_e4m3(
                ((v as f64 / scale as f64) as f32).clamp(-448.0, 448.0),
            ));
        }
        scales.push(u8::try_from(exponent + 127)?);
    }
    Ok((codes, scales))
}

/// E2M1 magnitudes by nibble: sign, two exponent bits, one mantissa bit.
const FF_E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The nibble of the logical element k of row j (the w4a8 fixture idiom:
/// no period shared with the 32-element scale block).
fn ff_nibble(row: usize, k: usize) -> u8 {
    let mut hash = (k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (row as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    hash ^= hash >> 32;
    (hash % 16) as u8
}

fn ff_packed(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let mut codes = vec![0u8; rows * cols / 2];
    for row in 0..rows {
        for i in 0..cols / 2 {
            let k = 2 * i;
            codes[row * cols / 2 + i] =
                ff_nibble(row + seed, k) | (ff_nibble(row + seed, k + 1) << 4);
        }
    }
    codes
}

/// E8M0 scale codes: `base + (row*a + block*b) % 4`.
fn ff_scales(rows: usize, blocks: usize, seed: usize, base: u8, a: usize, b: usize) -> Vec<u8> {
    (0..rows)
        .flat_map(|row| {
            (0..blocks).map(move |block| base + ((row * a + block * b + seed) % 4) as u8)
        })
        .collect()
}

/// The E2M1 weight of the logical element k of row j (element 2i in the
/// low nibble of byte i).
fn ff_weight(codes: &[u8], row_bytes: usize, row: usize, k: usize) -> f64 {
    let byte = codes[row * row_bytes + k / 2];
    let nibble = if k.is_multiple_of(2) {
        byte & 0x0F
    } else {
        byte >> 4
    };
    FF_E2M1[nibble as usize]
}

struct FfnFixture {
    gate_weight: Vec<bf16>,
    gate_bias: Vec<f32>,
    norm: Vec<bf16>,
    post_norm: Vec<bf16>,
    routed: Vec<ExpertBytes>,
    shared: ExpertBytes,
}

/// w1 codes/scales then w3 codes/scales, then w2 codes/scales.
type ExpertBytes = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

fn ffn_fixture() -> FfnFixture {
    let mut gate_bias = vec![-FF_BIAS; FF_EXPERTS];
    for &id in &FF_BOUND {
        gate_bias[id] = FF_BIAS;
    }
    // Shared-expert E4M3 codes from |decoded| <= 3.
    let e4m3 = |n: usize, phase: f64| -> Vec<u8> {
        (0..n)
            .map(|i| crate::fp8::encode_e4m3((pattern(37 + i, phase) * 3.0) as f32))
            .collect()
    };
    let blocks_h = FF_HIDDEN / 32;
    let blocks_i = FF_INTER / 32;
    FfnFixture {
        gate_weight: (0..FF_EXPERTS * FF_HIDDEN)
            .map(|i| bf16::from_f32((pattern(41 + i, 0.5) * 0.008) as f32))
            .collect(),
        gate_bias,
        norm: (0..FF_HIDDEN)
            .map(|i| bf16::from_f32(1.0 + (pattern(43 + i, 2.1) * 0.1) as f32))
            .collect(),
        post_norm: (0..FF_HIDDEN)
            .map(|i| bf16::from_f32(1.0 + (pattern(47 + i, 4.3) * 0.1) as f32))
            .collect(),
        routed: FF_BOUND
            .iter()
            .map(|&id| {
                (
                    ff_packed(FF_INTER, FF_HIDDEN, id),
                    ff_scales(FF_INTER, blocks_h, id, 120, 3, 5),
                    ff_packed(FF_INTER, FF_HIDDEN, id + 3),
                    ff_scales(FF_INTER, blocks_h, id + 3, 120, 3, 5),
                    ff_packed(FF_HIDDEN, FF_INTER, id + 5),
                    ff_scales(FF_HIDDEN, blocks_i, id + 5, 112, 7, 3),
                )
            })
            .collect(),
        shared: (
            e4m3(FF_INTER * FF_HIDDEN, 1.3),
            ff_scales(FF_INTER.div_ceil(32), blocks_h, 1, 120, 3, 5),
            e4m3(FF_INTER * FF_HIDDEN, 5.7),
            ff_scales(FF_INTER.div_ceil(32), blocks_h, 2, 120, 3, 5),
            e4m3(FF_HIDDEN * FF_INTER, 2.9),
            ff_scales(FF_HIDDEN.div_ceil(32), blocks_i, 3, 112, 7, 3),
        ),
    }
}

fn ffn_x(seed: usize, rows: usize) -> Vec<bf16> {
    (0..rows * FF_HIDDEN)
        .map(|i| bf16::from_f32((pattern(seed * 31 + i, 0.7) * 0.75) as f32))
        .collect()
}

// GPU gate: run in a granted window with FF_DS41_GPU_WINDOW=granted via
//   cargo test deepseek_layer0_ffn_matches_oracle --lib -- --exact --ignored --test-threads=1
#[test]
#[ignore = "requires coordinator-granted GPU window; FF_DS41_GPU_WINDOW=granted"]
fn deepseek_layer0_ffn_matches_oracle() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let spec = crate::model_spec::ModelSpec::deepseek_v41(&root, &serde_json::Value::Null)?;
    let limit = spec.swiglu_limit();
    let routed_scaling = f64::from(
        spec.deepseek_v41
            .as_ref()
            .context("DeepSeek-V4.1 geometry missing")?
            .routed_scaling_factor,
    );
    ensure!(
        (routed_scaling - 1.5).abs() < 1e-6,
        "fixture routed scaling {routed_scaling} is not 1.5"
    );
    let fixture = ffn_fixture();
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new_with_swiglu_rounding(&device.ctx, spec.swiglu_rounding())?;
    let closure = Rc::new(crate::backend::cuda::closure::Closure::new(
        false,
        "deepseek ffn gate".into(),
    ));
    let runtime_dir =
        std::env::temp_dir().join(format!("flyingfish-deepseek-ffn-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    #[cfg(feature = "cuda")]
    let mut blas = Blas::new(&device, &ops, &runtime_dir, closure.clone())?;
    #[cfg(feature = "rocm")]
    let mut blas = Blas::new(device.stream.clone())?;
    blas.enable_fp8(&device.ctx)?;
    let state = crate::backend::cuda::state::StateStore::new(&spec, FF_ROWS + 8, s)?;
    let work = Work::new(s, &spec, FF_ROWS)?;
    let mut ffn = DeepseekFfn::new(&device.ctx, s, &spec, 1, FF_ROWS)?;
    let upload = |bytes: Vec<u8>| testing::upload_device(&device, bytes);
    let (sg, sgs, ug, ugs, dg, dgs) = &fixture.shared;
    ffn.bind_layer(
        s,
        0,
        FfnWeights {
            gate_weight: upload(mix_bytes(&fixture.gate_weight))?,
            gate_bias: upload(
                fixture
                    .gate_bias
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?,
            norm: upload(mix_bytes(&fixture.norm))?,
            post_norm: upload(mix_bytes(&fixture.post_norm))?,
            shared_gate_codes: upload(sg.clone())?,
            shared_gate_scales: upload(sgs.clone())?,
            shared_up_codes: upload(ug.clone())?,
            shared_up_scales: upload(ugs.clone())?,
            shared_down_codes: upload(dg.clone())?,
            shared_down_scales: upload(dgs.clone())?,
        },
    )?;
    for (slot, &id) in FF_BOUND.iter().enumerate() {
        let (gc, gs, uc, us, dc, ds) = &fixture.routed[slot];
        ffn.bind_routed(
            0,
            id,
            RoutedExpertWeights {
                gate_codes: upload(gc.clone())?,
                gate_scales: upload(gs.clone())?,
                up_codes: upload(uc.clone())?,
                up_scales: upload(us.clone())?,
                down_codes: upload(dc.clone())?,
                down_scales: upload(ds.clone())?,
            },
        )?;
    }
    ffn.finish_routed(s)?;
    ffn.prefill = ffn.prefill_plans(s, blas.fp8_ops()?, &ffn.shared_out, FF_ROWS)?;
    let mut engine = Engine {
        capture_fail_after_layer: None,
        capture_fail_stage: None,
        flint_window_capture: None,
        hc: None,
        glm_dsa: None,
        deepseek_mixer: None,
        deepseek_ffn: Some(ffn),
        deepseek_engram: None,
        qwen: None,
        recurrent: None,
        #[cfg(feature = "cuda")]
        diffusion: None,
        moe: None,
        moe_slots: None,
        moe_prefill: None,
        moe_test_ffn: None,
        flint_legacy_overflow_prefill: false,
        flint_frozen_decode_length: false,
        #[cfg(feature = "cuda")]
        mtp: None,
        #[cfg(feature = "cuda")]
        mtp_state: None,
        #[cfg(feature = "cuda")]
        mtp_epoch: 0,
        images: None,
        weights: Weights {
            embed: Some(testing::upload_device(
                &device,
                vec![bf16::ZERO; 8 * FF_HIDDEN],
            )?),
            layers: Vec::new(),
            norm: None,
            head: s.alloc_zeros(1)?,
            bytes: 0,
        },
        catalog: None,
        #[cfg(feature = "cuda")]
        dense_graphs: Vec::new(),
        state,
        capture_checkpoint: None,
        work,
        ops,
        blas,
        flash: None,
        decode: None,
        logits_f32: None,
        qwen_device_prefix: false,
        forward_rows: (1..=FF_ROWS).collect(),
        graphs: Vec::new(),
        closure,
        graph: None,
        poisoned: false,
        spec_budget: Default::default(),
        spec_graph: false,
        tree_builder: TreeBuilder::Waves,
        compare_builders: false,
        profile_rounds: false,
        runtime: runtime_dir.clone(),
        spec: None,
        hidden_capture: None,
        device: device.clone(),
        config: spec.config(),
        model_spec: spec.clone(),
        capacity: FF_SEED_STEPS + FF_ROWS,
        chunk: FF_ROWS,
        workspace_rows: FF_ROWS,
        trace_layer: 0,
        position: 0,
        #[cfg(feature = "cuda")]
        prefix_identity: None,
        #[cfg(feature = "cuda")]
        prefix_identity_load_ms: 0.0,
        logits_cache: PrefixLogitsCache::default(),
        committed_prefix_ids: Vec::new(),
        pending_token: None,
        resident_ids_len: 0,
        last_input_kind: None,
        #[cfg(all(test, feature = "cuda"))]
        diffusion_single_step: false,
        #[cfg(all(test, feature = "cuda"))]
        diffusion_forced_draws: None,
    };
    device.finish_upload()?;
    // The production run dispatches on device (no routing data crosses to
    // host); this setup-time pull checks the dispatch tables the kernels
    // read: every bound id holds a valid slot with six non-null
    // addresses, every unbound id holds zero, and no two bound experts
    // share a slot address.
    {
        let ffn_ref = engine.deepseek_ffn.as_ref().unwrap();
        let (slots, valid) = ffn_ref.routed_slots(0)?;
        let valid_host: Vec<u32> = s.clone_dtoh(valid)?;
        ensure!(
            valid_host.len() == FF_EXPERTS,
            "dispatch valid mask holds {} of {} entries",
            valid_host.len(),
            FF_EXPERTS
        );
        ensure!(
            FF_BOUND.iter().all(|&id| valid_host[id] == 1),
            "a bound routed expert holds no dispatch slot"
        );
        ensure!(
            (0..FF_EXPERTS)
                .filter(|id| !FF_BOUND.contains(id))
                .all(|id| valid_host[id] == 0),
            "an unbound routed expert holds a dispatch slot"
        );
        let slots_host: Vec<u64> = s.clone_dtoh(slots)?;
        ensure!(
            FF_BOUND
                .iter()
                .all(|&id| (0..6).all(|field| slots_host[id * 6 + field] != 0)),
            "a bound routed expert holds a null dispatch address"
        );
        let gate_codes: Vec<u64> = FF_BOUND.iter().map(|&id| slots_host[id * 6]).collect();
        ensure!(
            gate_codes
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                == FF_BOUND.len(),
            "two bound routed experts share one dispatch slot address"
        );
    }
    let swiglu = |gate: f32, up: f32| {
        let g = gate.min(limit);
        (g / (1.0 + (-g).exp())) * up.clamp(-limit, limit)
    };
    let score_fn = |logit: f64| (logit.max(0.0) + (-logit.abs()).exp().ln_1p()).sqrt();
    let mut flip_sq_total = 0.0f64;
    let mut main_sq_total = 0.0f64;
    let mut control_elements = 0usize;
    let mut final_out: Vec<bf16> = Vec::new();
    let mut final_main_sq = 0.0f64;
    for pass in 0..2u32 {
        let rows = if pass == 0 { 1 } else { FF_ROWS };
        let step = Step {
            rows,
            input: Input::Ids,
            head: Head::None,
            mask: Mask::Causal,
        };
        engine.check_step(step)?;
        engine
            .state
            .set_sequence(s, 0, rows as u32, FF_ROWS as u32)?;
        let x_res = ffn_x(5 + pass as usize, rows);
        s.memcpy_htod(&x_res, &mut engine.work.x.slice_mut(..rows * FF_HIDDEN))?;
        // Norm arm (checked on the first pass): plain RMS on x.
        if pass == 0 {
            engine.deepseek_operator(Operator::Norm, 0, step)?;
            let n: Vec<bf16> = s.clone_dtoh(&engine.work.n.slice(..rows * FF_HIDDEN))?;
            let lora: Vec<f64> = x_res.iter().map(|v| f64::from(v.to_f32())).collect();
            let sumsq: f64 = lora.iter().map(|v| v * v).sum();
            let rms = (sumsq / lora.len() as f64).sqrt();
            ensure!(
                rms >= 0.2,
                "fixture x rms {rms} is below the frozen tolerance floor (rstd <= 5)"
            );
            let rstd = 1.0 / (sumsq / lora.len() as f64 + f64::from(spec.rms_eps)).sqrt();
            let max_weight = fixture
                .norm
                .iter()
                .map(|w| f64::from(w.to_f32()).abs())
                .fold(0.0f64, f64::max);
            ensure!(
                max_weight <= 1.1,
                "fixture norm weight {max_weight} exceeds the frozen tolerance amplitudes"
            );
            for (i, got) in n.iter().enumerate() {
                let want = bf16::from_f64(lora[i] * rstd * f64::from(fixture.norm[i].to_f32()));
                let (distance, abs, _) = crate::verify::bf16_ulp_max(
                    &format!("deepseek.ffn.norm[{i}]"),
                    &[*got],
                    &[want],
                    None,
                )?;
                ensure!(
                    u32::from(distance) <= MIX_ULP_TOL || abs <= FF_NORM_ABS_TOL,
                    "norm element {i}: ulp {distance} abs {abs}"
                );
            }
        }
        // PostNorm: plain RMS on x into the FFN input.
        engine.deepseek_operator(Operator::PostNorm, 0, step)?;
        let n_dev: Vec<bf16> = s.clone_dtoh(&engine.work.n.slice(..rows * FF_HIDDEN))?;
        let mut max_n = 0.0f64;
        let mut oracle_post: Vec<Vec<bf16>> = Vec::with_capacity(rows);
        for row in 0..rows {
            let x = &x_res[row * FF_HIDDEN..(row + 1) * FF_HIDDEN];
            let values: Vec<f64> = x.iter().map(|v| f64::from(v.to_f32())).collect();
            let sumsq: f64 = values.iter().map(|v| v * v).sum();
            ensure!(
                (sumsq / values.len() as f64).sqrt() >= 0.2,
                "fixture x rms is below the frozen tolerance floor"
            );
            let rstd = 1.0 / (sumsq / values.len() as f64 + f64::from(spec.rms_eps)).sqrt();
            oracle_post.push(
                values
                    .iter()
                    .zip(&fixture.post_norm)
                    .map(|(&v, w)| bf16::from_f64(v * rstd * f64::from(w.to_f32())))
                    .collect(),
            );
            max_n = max_n.max(
                oracle_post[row]
                    .iter()
                    .map(|v| f64::from(v.to_f32()).abs())
                    .fold(0.0f64, f64::max),
            );
        }
        ensure!(
            max_n <= 4.2,
            "fixture normed input {max_n} exceeds the frozen router budget 4.2"
        );
        for row in 0..rows {
            mix_check(
                "post_norm",
                &n_dev[row * FF_HIDDEN..(row + 1) * FF_HIDDEN],
                &oracle_post[row],
                FF_NORM_ABS_TOL,
            )?;
        }
        // The FFN consumes the device's own normed rows.
        engine.run_ffn(0, step, &mut None)?;
        s.synchronize()?;
        let ffn_ref = engine.deepseek_ffn.as_ref().unwrap();
        let stage = ffn_ref.stage_buffers();
        let (logits_d, ids_d, weights_d, contributions_d, shared_d) = (
            stage.logits,
            stage.ids,
            stage.route_weights,
            stage.contributions,
            stage.shared_out,
        );
        let logits_dev: Vec<f32> = s.clone_dtoh(&logits_d.slice(..rows * FF_EXPERTS))?;
        let ids_dev: Vec<i32> = s.clone_dtoh(&ids_d.slice(..rows * FF_TOP_K))?;
        let weights_dev: Vec<f32> = s.clone_dtoh(&weights_d.slice(..rows * FF_TOP_K))?;
        // Router oracle over the device normed rows.
        let mut sum_budget = 0.0f64;
        let mut oracle_logits: Vec<Vec<f64>> = Vec::with_capacity(rows);
        for row in 0..rows {
            let n = &n_dev[row * FF_HIDDEN..(row + 1) * FF_HIDDEN];
            let mut row_logits = Vec::with_capacity(FF_EXPERTS);
            let mut row_abs = 0.0f64;
            for e in 0..FF_EXPERTS {
                let weight = &fixture.gate_weight[e * FF_HIDDEN..(e + 1) * FF_HIDDEN];
                let mut dot = 0.0f64;
                let mut abs = 0.0f64;
                for (w, v) in weight.iter().zip(n) {
                    let term = f64::from(w.to_f32()) * f64::from(v.to_f32());
                    dot += term;
                    abs += term.abs();
                }
                row_abs = row_abs.max(abs);
                row_logits.push(dot);
            }
            sum_budget = sum_budget.max(row_abs);
            oracle_logits.push(row_logits);
        }
        ensure!(
            sum_budget <= 180.0,
            "fixture router dot budget {sum_budget} exceeds the frozen 180"
        );
        let max_logit = oracle_logits
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        ensure!(
            max_logit <= 24.0,
            "fixture router logit {max_logit} exceeds the frozen margin budget 24"
        );
        for row in 0..rows {
            for e in 0..FF_EXPERTS {
                let got = f64::from(logits_dev[row * FF_EXPERTS + e]);
                ensure!(
                    (got - oracle_logits[row][e]).abs() <= FF_LOGITS_ABS_TOL,
                    "logits row {row} expert {e}: {got:e} != {:e}",
                    oracle_logits[row][e]
                );
            }
        }
        // Route: biased selection, unbiased weights, norm over 6, x1.5.
        let mut margin = f64::INFINITY;
        let mut min_weight = 1.0f64;
        let mut oracle_weight: Vec<[f64; FF_EXPERTS]> = Vec::new();
        for logits in &oracle_logits {
            let scores: Vec<f64> = logits.iter().map(|&l| score_fn(l)).collect();
            let mut biased: Vec<(f64, usize)> = scores
                .iter()
                .enumerate()
                .map(|(e, &s)| (s + f64::from(fixture.gate_bias[e]), e))
                .collect();
            biased.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            margin = margin.min(biased[5].0 - biased[6].0);
            let selected = &biased[..FF_TOP_K];
            let sum: f64 = selected.iter().map(|&(_, e)| scores[e]).sum::<f64>() + 1e-20;
            let mut row_weight = [0.0f64; FF_EXPERTS];
            for &(_, e) in selected {
                // noaux_tc: the weight uses the unbiased score (model
                // definition); the bias selects only.
                row_weight[e] = routed_scaling * scores[e] / sum;
                min_weight = min_weight.min(row_weight[e]);
            }
            oracle_weight.push(row_weight);
        }
        ensure!(
            margin >= 1.0,
            "fixture top-6 margin {margin} is below the frozen detection threshold"
        );
        ensure!(
            min_weight.is_finite() && min_weight > 0.0,
            "fixture routed weight {min_weight} is not positive and finite"
        );
        for row in 0..rows {
            let mut got: Vec<usize> = (0..FF_TOP_K)
                .map(|k| ids_dev[row * FF_TOP_K + k] as usize)
                .collect();
            got.sort_unstable();
            let mut want: Vec<usize> = (0..FF_EXPERTS)
                .filter(|&e| oracle_weight[row][e] > 0.0)
                .collect();
            want.sort_unstable();
            ensure!(
                got == want && got.iter().all(|id| FF_BOUND.contains(id)),
                "route row {row} selected {got:?}; the oracle selects {want:?}"
            );
            for k in 0..FF_TOP_K {
                let id = ids_dev[row * FF_TOP_K + k] as usize;
                let got = weights_dev[row * FF_TOP_K + k];
                let want = oracle_weight[row][id] as f32;
                ensure!(
                    (f64::from(got) - f64::from(want)).abs() <= FF_ROUTE_W_ABS_TOL,
                    "route weight row {row} expert {id}: abs {}",
                    (f64::from(got) - f64::from(want)).abs()
                );
            }
        }
        // Experts and shared expert against the FP64 oracle, from the
        // device's own route outputs and normed rows.
        let mut max_gate = 0.0f32;
        let mut max_state = 0.0f32;
        let mut max_b_down = 0.0f64;
        let mut max_contribution = 0.0f64;
        let mut oracle_final: Vec<Vec<f64>> = Vec::with_capacity(rows);
        for row in 0..rows {
            let n = &n_dev[row * FF_HIDDEN..(row + 1) * FF_HIDDEN];
            let x_f32: Vec<f32> = n.iter().map(|v| v.to_f32()).collect();
            let (xc, xs) = ffn_quant32(&x_f32)?;
            let blocks_h = FF_HIDDEN / 32;
            let blocks_i = FF_INTER / 32;
            let mut before: Vec<Vec<f64>> = Vec::with_capacity(FF_TOP_K + 1);
            let mut after: Vec<Vec<f64>> = Vec::with_capacity(FF_TOP_K + 1);
            for k in 0..FF_TOP_K {
                let id = ids_dev[row * FF_TOP_K + k] as usize;
                let rw = weights_dev[row * FF_TOP_K + k];
                let slot = FF_BOUND.iter().position(|&b| b == id).unwrap();
                let (gc, gs, uc, us, dc, ds) = &fixture.routed[slot];
                // Gate/up dots in code units, then clamped SwiGLU.
                let mut state = vec![0.0f32; FF_INTER];
                for j in 0..FF_INTER {
                    let mut gate = 0.0f64;
                    let mut up = 0.0f64;
                    for b in 0..blocks_h {
                        let act = mix_e8m0(xs[b]);
                        let wscale = mix_e8m0(gs[j * blocks_h + b]);
                        let uscale = mix_e8m0(us[j * blocks_h + b]);
                        let mut gate_block = 0.0f64;
                        let mut up_block = 0.0f64;
                        for t in 0..32 {
                            let a = f64::from(crate::fp8::decode_e4m3(xc[b * 32 + t]));
                            let index = b * 32 + t;
                            gate_block += a * ff_weight(gc, FF_HIDDEN / 2, j, index);
                            up_block += a * ff_weight(uc, FF_HIDDEN / 2, j, index);
                        }
                        gate += gate_block * act * wscale;
                        up += up_block * act * uscale;
                    }
                    let g = bf16::from_f64(gate).to_f32();
                    let u = bf16::from_f64(up).to_f32();
                    max_gate = max_gate.max(g.abs()).max(u.abs());
                    state[j] = swiglu(g, u);
                }
                max_state = max_state.max(state.iter().map(|v| v.abs()).fold(0.0f32, f32::max));
                // Routed weight BEFORE the down-input quantization.
                let scaled: Vec<f32> = state
                    .iter()
                    .map(|&v| bf16::from_f32(v * rw).to_f32())
                    .collect();
                let (bc, bs) = ffn_quant32(&scaled)?;
                let mut out = vec![0.0f64; FF_HIDDEN];
                let mut b_down = 0.0f64;
                for d in 0..FF_HIDDEN {
                    let mut acc = 0.0f64;
                    for b in 0..blocks_i {
                        let act = mix_e8m0(bs[b]);
                        let wscale = mix_e8m0(ds[d * blocks_i + b]);
                        let mut block = 0.0f64;
                        for t in 0..32 {
                            let a = f64::from(crate::fp8::decode_e4m3(bc[b * 32 + t]));
                            let term = a * ff_weight(dc, FF_INTER / 2, d, b * 32 + t);
                            block += term;
                            b_down += act * wscale * term.abs();
                        }
                        acc += block * act * wscale;
                    }
                    out[d] = f64::from(bf16::from_f64(acc).to_f32());
                }
                max_b_down = max_b_down.max(b_down);
                max_contribution =
                    max_contribution.max(out.iter().map(|v| v.abs()).fold(0.0f64, f64::max));
                // Control: the same expert with the routed weight applied
                // AFTER the down-input quantization.
                let unweighted: Vec<_> =
                    state.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
                let (ac, asx) = ffn_quant32(&unweighted)?;
                let mut out_after = vec![0.0f64; FF_HIDDEN];
                for d in 0..FF_HIDDEN {
                    let mut acc = 0.0f64;
                    for b in 0..blocks_i {
                        let act = mix_e8m0(asx[b]);
                        let wscale = mix_e8m0(ds[d * blocks_i + b]);
                        let mut block = 0.0f64;
                        for t in 0..32 {
                            let a = f64::from(crate::fp8::decode_e4m3(ac[b * 32 + t]));
                            block += a * ff_weight(dc, FF_INTER / 2, d, b * 32 + t);
                        }
                        acc += block * act * wscale;
                    }
                    out_after[d] =
                        f64::from(bf16::from_f32(bf16::from_f64(acc).to_f32() * rw).to_f32());
                }
                before.push(out);
                after.push(out_after);
                let got = s.clone_dtoh(&contributions_d.slice(
                    (row * FF_TOP_K + k) * FF_HIDDEN..(row * FF_TOP_K + k + 1) * FF_HIDDEN,
                ))?;
                mix_check(
                    "routed contribution",
                    &got,
                    &before[k]
                        .iter()
                        .map(|&v| bf16::from_f64(v))
                        .collect::<Vec<_>>(),
                    FF_EXPERT_ABS_TOL,
                )?;
                // Boundary control: the same expert with the routed
                // weight applied AFTER the down-input quantization. The
                // E4M3 grids decorrelate (the before path rounds
                // bf16(state*rw) onto the amax(state*rw) scale, the after
                // path rounds state onto the amax(state) scale): an
                // RMS gap of ~4% of the contribution scale against the
                // 2e-2 FP32 chunk noise.
                // Self-calibrating control: the aggregate flip RMS
                // across every expert must sit four times above the
                // aggregate main-residual RMS; a single expert's flip can
                // be sub-BF16-ulp when its routed weight is small.
                let mut gap_sq = 0.0f64;
                for h in 0..FF_HIDDEN {
                    let gap = (f64::from(got[h].to_f32()) - after[k][h]).abs();
                    gap_sq += gap * gap;
                }
                let mut main_sq = 0.0f64;
                for h in 0..FF_HIDDEN {
                    let residual = f64::from(got[h].to_f32()) - before[k][h];
                    main_sq += residual * residual;
                }
                flip_sq_total += gap_sq;
                main_sq_total += main_sq;
                control_elements += FF_HIDDEN;
            }
            // Shared expert (E4M3 codes, 32x32 E8M0 weight blocks), no
            // routed weight: before and after coincide.
            let (sg, sgs, ug, ugs, dg, dgs) = &fixture.shared;
            let mut state = vec![0.0f32; FF_INTER];
            for j in 0..FF_INTER {
                let mut gate = 0.0f64;
                let mut up = 0.0f64;
                for b in 0..FF_HIDDEN / 32 {
                    let act = mix_e8m0(xs[b]);
                    let wscale = mix_e8m0(sgs[(j / 32) * blocks_h + b]);
                    let uscale = mix_e8m0(ugs[(j / 32) * blocks_h + b]);
                    let mut gate_block = 0.0f64;
                    let mut up_block = 0.0f64;
                    for t in 0..32 {
                        let a = f64::from(crate::fp8::decode_e4m3(xc[b * 32 + t]));
                        let index = b * 32 + t;
                        gate_block +=
                            a * f64::from(crate::fp8::decode_e4m3(sg[j * FF_HIDDEN + index]));
                        up_block +=
                            a * f64::from(crate::fp8::decode_e4m3(ug[j * FF_HIDDEN + index]));
                    }
                    gate += gate_block * act * wscale;
                    up += up_block * act * uscale;
                }
                let g = bf16::from_f64(gate).to_f32();
                let u = bf16::from_f64(up).to_f32();
                max_gate = max_gate.max(g.abs()).max(u.abs());
                state[j] = bf16::from_f32(swiglu(g, u)).to_f32();
            }
            let (bc, bs) = ffn_quant32(&state)?;
            let mut out = vec![0.0f64; FF_HIDDEN];
            for d in 0..FF_HIDDEN {
                let mut acc = 0.0f64;
                for b in 0..FF_INTER / 32 {
                    let act = mix_e8m0(bs[b]);
                    let wscale = mix_e8m0(dgs[(d / 32) * blocks_i + b]);
                    let mut block = 0.0f64;
                    for t in 0..32 {
                        let a = f64::from(crate::fp8::decode_e4m3(bc[b * 32 + t]));
                        block +=
                            a * f64::from(crate::fp8::decode_e4m3(dg[d * FF_INTER + b * 32 + t]));
                    }
                    acc += block * act * wscale;
                }
                out[d] = f64::from(bf16::from_f64(acc).to_f32());
            }
            max_contribution =
                max_contribution.max(out.iter().map(|v| v.abs()).fold(0.0f64, f64::max));
            mix_check(
                "shared contribution",
                &s.clone_dtoh(&shared_d.slice(row * FF_HIDDEN..(row + 1) * FF_HIDDEN))?,
                &out.iter().map(|&v| bf16::from_f64(v)).collect::<Vec<_>>(),
                FF_EXPERT_ABS_TOL,
            )?;
            before.push(out.clone());
            oracle_final.push(
                (0..FF_HIDDEN)
                    .map(|h| before.iter().map(|term| term[h]).sum::<f64>())
                    .collect(),
            );
        }
        ensure!(
            max_gate <= 400.0,
            "fixture gate/up dot {max_gate} exceeds the frozen budget 400"
        );
        ensure!(
            max_gate > limit,
            "fixture gate/up dots never exceed the clamp limit"
        );
        ensure!(
            max_state <= 101.0,
            "fixture hidden state {max_state} exceeds the frozen budget 101"
        );
        ensure!(
            max_b_down <= 4.2e4,
            "fixture down dot envelope {max_b_down} exceeds the frozen budget 4.2e4"
        );
        ensure!(
            max_contribution <= 200.0,
            "fixture contribution {max_contribution} exceeds the frozen budget 200"
        );
        let sum_abs: f64 = oracle_final
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.abs())
            .sum();
        ensure!(
            sum_abs <= 7000.0 * rows as f64,
            "fixture combine envelope {sum_abs} exceeds the frozen budget 7000 per row"
        );
        // Final combine: FP32 accumulation of the six contributions and
        // the shared row, one BF16 round.
        let out_dev: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..rows * FF_HIDDEN))?;
        if rows == FF_ROWS {
            final_out = out_dev.clone();
            let mut sq = 0.0f64;
            for row in 0..rows {
                for h in 0..FF_HIDDEN {
                    let residual =
                        f64::from(out_dev[row * FF_HIDDEN + h].to_f32()) - oracle_final[row][h];
                    sq += residual * residual;
                }
            }
            final_main_sq = sq;
        }
        for row in 0..rows {
            for h in 0..FF_HIDDEN {
                let got = out_dev[row * FF_HIDDEN + h];
                let want = bf16::from_f64(oracle_final[row][h]);
                let (distance, abs, _) = crate::verify::bf16_ulp_max(
                    &format!("deepseek.ffn.out.r{row}.h{h}"),
                    &[got],
                    &[want],
                    None,
                )?;
                ensure!(
                    u32::from(distance) <= MIX_ULP_TOL || abs <= FF_FINAL_ABS_TOL,
                    "ffn output row {row} dim {h}: ulp {distance} abs {abs} (got {got}, want {want})"
                );
            }
        }
    }
    // Planted off-by-one routing mutant: expert FF_BOUND[i] launches
    // with FF_BOUND[(i+1)%6] weights; the distinct coprime-period
    // fixtures make every pairing wrong, so the output must move beyond
    // the final tolerance.
    {
        let ffn_mut = engine.deepseek_ffn.as_mut().unwrap();
        for (slot, &id) in FF_BOUND.iter().enumerate() {
            let next = &fixture.routed[(slot + 1) % FF_BOUND.len()];
            let (gc, gs, uc, us, dc, ds) = (
                upload(next.0.clone())?,
                upload(next.1.clone())?,
                upload(next.2.clone())?,
                upload(next.3.clone())?,
                upload(next.4.clone())?,
                upload(next.5.clone())?,
            );
            ffn_mut.bind_routed(
                0,
                id,
                RoutedExpertWeights {
                    gate_codes: gc,
                    gate_scales: gs,
                    up_codes: uc,
                    up_scales: us,
                    down_codes: dc,
                    down_scales: ds,
                },
            )?;
        }
        ffn_mut.finish_routed(s)?;
    }
    let mutant_x: Vec<bf16> = (0..FF_ROWS)
        .flat_map(|row| mix_x(7, FF_SEED_STEPS + row))
        .collect();
    s.memcpy_htod(
        &mutant_x,
        &mut engine.work.x.slice_mut(..FF_ROWS * FF_HIDDEN),
    )?;
    let save_position = engine.position;
    engine.position = FF_SEED_STEPS;
    let step = Step {
        rows: FF_ROWS,
        input: Input::Ids,
        head: Head::None,
        mask: Mask::Causal,
    };
    engine.check_step(step)?;
    engine.deepseek_operator(crate::backend::Operator::Norm, 0, step)?;
    let Engine {
        deepseek_ffn,
        device,
        work,
        ..
    } = &mut engine;
    deepseek_ffn.as_mut().unwrap().run(
        &device.stream,
        step.rows,
        &work.n,
        &mut work.out,
        0,
        Accumulator::Fp32,
    )?;
    engine.position = save_position;
    let mutant_out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..FF_ROWS * FF_HIDDEN))?;
    // Self-calibrating: the off-by-one pairing moves the output by many
    // times the main comparison's own residual (the elementwise tolerance
    // is coarser than one flipped expert pairing by construction).
    let mut mutant_sq = 0.0f64;
    for i in 0..FF_ROWS * FF_HIDDEN {
        let delta = f64::from(mutant_out[i].to_f32()) - f64::from(final_out[i].to_f32());
        mutant_sq += delta * delta;
    }
    let elements = (FF_ROWS * FF_HIDDEN) as f64;
    let mutant_rms = (mutant_sq / elements).sqrt();
    let main_rms = (final_main_sq / elements).sqrt();
    ensure!(
        mutant_rms >= 4.0 * main_rms.max(1e-9),
        "planted off-by-one routing control escaped: mutant RMS {mutant_rms} vs main residual RMS {main_rms}"
    );
    let flip_rms = (flip_sq_total / control_elements as f64).sqrt();
    let main_rms = (main_sq_total / control_elements as f64).sqrt();
    ensure!(
        flip_rms >= 4.0 * main_rms.max(1e-9),
        "routed-weight boundary control escaped: the after-quant oracle sits {flip_rms} RMS from the device, only {:.2}x the main residual RMS {main_rms}",
        flip_rms / main_rms.max(1e-9)
    );
    eprintln!("ROUTED_WEIGHT_BOUNDARY_PASS after_quant_rms={flip_rms} main_rms={main_rms}");
    // Both accumulator boundaries are live: the BF16-routed-sum mode
    // rounds the routed sum once more before the shared join, so every
    // element sits within two BF16 roundings of the FP32 mode. The arm
    // runs after the off-by-one rebind, so the comparison baseline is
    // the mutant output.
    {
        let Engine {
            deepseek_ffn,
            device,
            work,
            ..
        } = &mut engine;
        deepseek_ffn.as_mut().unwrap().run(
            &device.stream,
            FF_ROWS,
            &work.n,
            &mut work.out,
            0,
            Accumulator::Bf16,
        )?;
    }
    let bf16_out: Vec<bf16> = s.clone_dtoh(&engine.work.out.slice(..FF_ROWS * FF_HIDDEN))?;
    // The BF16 boundary adds one rounding of the routed sum (magnitude
    // per element = sum_k contributions) and one of the output; the
    // The boundary difference is the two extra BF16 roundings of the
    // routed sum and the shared join; it must be visible (the arm is
    // live) yet stay an order below the output scale.
    let mut boundary_sq = 0.0f64;
    let mut output_sq = 0.0f64;
    for i in 0..FF_ROWS * FF_HIDDEN {
        let delta = f64::from(bf16_out[i].to_f32()) - f64::from(mutant_out[i].to_f32());
        boundary_sq += delta * delta;
        output_sq += f64::from(mutant_out[i].to_f32()) * f64::from(mutant_out[i].to_f32());
    }
    let elements = (FF_ROWS * FF_HIDDEN) as f64;
    let boundary_rms = (boundary_sq / elements).sqrt();
    let output_rms = (output_sq / elements).sqrt();
    ensure!(
        boundary_rms >= 1e-6,
        "BF16 accumulator boundary arm produced identical outputs"
    );
    ensure!(
        boundary_rms <= 0.1 * output_rms,
        "BF16 accumulator boundary diverges: RMS {boundary_rms} vs output RMS {output_rms}"
    );
    let ffn = engine.deepseek_ffn.as_mut().context("missing FFN")?;
    ffn.layers[0]
        .as_mut()
        .context("missing layer")?
        .weights
        .shared_down_scales = s.alloc_zeros(1)?;
    let sentinel = bf16::from_f32(-157.);
    s.memcpy_htod(&[sentinel], &mut ffn.contributions.slice_mut(..1))?;
    let err = ffn
        .contribute::<true, false>(
            s,
            FF_ROWS,
            (&engine.work.n, &mut engine.work.out),
            0,
            Accumulator::Bf16,
            None,
        )
        .unwrap_err();
    ensure!(
        err.to_string().contains("shared down_scales"),
        "wrong extent rejected: {err}"
    );
    ensure!(
        s.clone_dtoh(&ffn.contributions.slice(..1))? == [sentinel],
        "routed dispatch preceded shared extent validation"
    );
    drop(engine);
    let _ = std::fs::remove_dir_all(&runtime_dir);
    Ok(())
}
