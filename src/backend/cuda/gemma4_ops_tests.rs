//! Gemma 4 per-operation GPU gates against fixtures written by the model definition.
//! Fixture directory: FF_GEMMA4_FIXTURES.
use super::{Device, cubin, ops::flat};
use crate::backend::gpu::{LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::SafeTensors;
use std::collections::BTreeMap;

/// Frozen before any candidate run (gemma/reports/agy.md, PLAN G4-S2a §4).
const MAX_ULP: u32 = 1;
const BIT_EQUAL_MIN: f64 = 0.999;
const MUTANT_ULP: u32 = 4;
const MUTANT_FRACTION: f64 = 0.01;

type Fixture = BTreeMap<String, (Vec<usize>, Vec<bf16>)>;

#[test]
#[ignore = "requires a GPU"]
fn shared_kv_preparation_matches_independent_raw_projection_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "rope")?;
    let independent = module.load_function("qknorm_rope_table_kv")?;
    let shared = module.load_function("qknorm_rope_table_shared_kv")?;
    let mut cases = 0;
    for (hq, hkv) in [(16usize, 1usize), (16, 2), (32, 4)] {
        for d in [256usize, 512] {
            for rows in [1usize, 17, 1032] {
                let capacity = rows + 35;
                let q_width = hq * d;
                let kv_width = hkv * d;
                let raw: Vec<_> = (0..rows * (q_width + kv_width))
                    .map(|i| bf16::from_f32(((i * 37 % 1009) as f32 - 504.0) / 128.0))
                    .collect();
                let mut copied = raw.clone();
                copied.extend_from_slice(&raw[rows * q_width..]);
                let norms: Vec<_> = (0..d)
                    .map(|i| bf16::from_f32(0.25 + (i * 17 % 101) as f32 / 32.0))
                    .collect();
                let norms = s.clone_htod(&norms)?;
                let rope = crate::model_spec::RopeSpec {
                    theta: if d == 512 { 1_000_000.0 } else { 10_000.0 },
                    pairs: if d == 512 { 64 } else { 128 },
                    pair_stride: d as u32 / 2,
                    denominator: d as u32,
                };
                let table = s.clone_htod(&rope.table(d as u32, capacity)?)?;
                let start = s.clone_htod(&[13i32])?;
                let run = |shared_input: bool| -> Result<_> {
                    let mut qkv = s.clone_htod(if shared_input { &raw } else { &copied })?;
                    let poison = vec![bf16::from_f32(-71.0); hkv * capacity * d];
                    let mut k = s.clone_htod(&poison)?;
                    let mut v = s.clone_htod(&poison)?;
                    unsafe {
                        s.launch_builder(if shared_input { &shared } else { &independent })
                            .arg(&mut qkv)
                            .arg(&mut k)
                            .arg(&mut v)
                            .arg(&norms)
                            .arg(&norms)
                            .arg(&table)
                            .arg(&start)
                            .arg(&-1i32)
                            .arg(&(rows as i32))
                            .arg(&(hq as i32))
                            .arg(&(hkv as i32))
                            .arg(&(d as i32))
                            .arg(&(capacity as i32))
                            .arg(&0i32)
                            .arg(&1e-6f32)
                            .arg(&(q_width as u64))
                            .arg(&((rows * q_width) as u64))
                            .arg(&(kv_width as u64))
                            .arg(&((rows * (q_width + kv_width)) as u64))
                            .arg(&(kv_width as u64))
                            .launch(LaunchConfig {
                                grid_dim: (
                                    (rows * (hq + if shared_input { hkv } else { 2 * hkv })) as u32,
                                    1,
                                    1,
                                ),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    Ok((
                        s.clone_dtoh(&qkv.slice(..raw.len()))?,
                        s.clone_dtoh(&k)?,
                        s.clone_dtoh(&v)?,
                    ))
                };
                let expected = run(false)?;
                let actual = run(true)?;
                let repeat = run(true)?;
                ensure!(
                    actual == expected && repeat == actual,
                    "shared KV differs rows={rows} hq={hq} hkv={hkv} d={d}"
                );
                ensure!(
                    actual.1 != actual.2,
                    "normalized/rotated K-as-V control undetected"
                );
                for head in 0..hkv {
                    for position in (0..13).chain(13 + rows..capacity) {
                        let begin = (head * capacity + position) * d;
                        ensure!(
                            actual.1[begin..begin + d]
                                .iter()
                                .chain(&actual.2[begin..begin + d])
                                .all(|x| *x == bf16::from_f32(-71.0)),
                            "cache guard overwritten"
                        );
                    }
                }
                println!(
                    "SHARED_KV_PREP rows={rows} hq={hq} hkv={hkv} d={d} bit_mismatches=0 repeat_mismatches=0 wrong_value_control=detected guards=PASS"
                );
                cases += 1;
            }
        }
    }
    println!("PASS shared_kv_preparation cells={cases} defects=0");
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn per_layer_kv_state_and_checkpoint_preserve_heads_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    for (text, bytes) in [
        (
            include_str!("../../../tests/data/gemma4-12b-config.json"),
            369_098_752usize,
        ),
        (
            include_str!("../../../tests/data/gemma4-31b-config.json"),
            1_006_632_960,
        ),
    ] {
        let spec = crate::model_spec::ModelSpec::gemma4(
            &serde_json::from_str(text)?,
            &serde_json::Value::Null,
        )?;
        let mut state = super::state::StateStore::new(&spec, 2048, s)?;
        ensure!(
            state.bytes() == bytes + 32,
            "per-layer state byte accounting"
        );
        state.set_sequence(s, 1022, 8, 8)?;
        let mut token = s.clone_htod(&[17u32])?;
        for (index, kv) in state.kv.iter_mut().enumerate() {
            let g = spec.layers[index].geometry.context("layer geometry")?;
            let heads = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let dim = g.head_dim as usize;
            let capacity = spec.layers[index]
                .sliding_window
                .map_or(2048, |w| w as usize);
            ensure!(
                kv.k.len() == heads * capacity * dim && kv.v.len() == kv.k.len(),
                "layer {index} allocation"
            );
            for head in 0..heads {
                for row in 0..8 {
                    let offset = (head * capacity + (1022 + row) % capacity) * dim;
                    let values: Vec<_> = (0..dim)
                        .map(|d| {
                            bf16::from_f32(
                                ((index * 17 + head * 41 + row * 29 + d * 7) % 1013) as f32 / 64.0,
                            )
                        })
                        .collect();
                    s.memcpy_htod(&values, &mut kv.k.slice_mut(offset..offset + dim))?;
                    s.memcpy_htod(&values, &mut kv.v.slice_mut(offset..offset + dim))?;
                }
            }
        }
        let mut checkpoint = super::state::StateCheckpoint::new(&state, &spec, 8, s)?;
        checkpoint.save(&state, &token, 1022, s, None)?;
        let mut wrong = spec.clone();
        for layer in &mut wrong.layers {
            layer.geometry.as_mut().context("layer geometry")?.kv_heads = None;
        }
        let mut wrong_checkpoint = super::state::StateCheckpoint::new(&state, &wrong, 8, s)?;
        ensure!(
            wrong_checkpoint
                .save(&state, &token, 1022, s, None)
                .is_err(),
            "model-wide KV-head control undetected"
        );
        for kv in &mut state.kv {
            s.memset_zeros(&mut kv.k)?;
            s.memset_zeros(&mut kv.v)?;
        }
        checkpoint.restore(&mut state, &mut token, s)?;
        for (index, kv) in state.kv.iter().enumerate() {
            let g = spec.layers[index].geometry.context("layer geometry")?;
            let heads = g.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let dim = g.head_dim as usize;
            let capacity = spec.layers[index]
                .sliding_window
                .map_or(2048, |w| w as usize);
            for head in 0..heads {
                for row in 0..8 {
                    let offset = (head * capacity + (1022 + row) % capacity) * dim;
                    let expected: Vec<_> = (0..dim)
                        .map(|d| {
                            bf16::from_f32(
                                ((index * 17 + head * 41 + row * 29 + d * 7) % 1013) as f32 / 64.0,
                            )
                        })
                        .collect();
                    ensure!(
                        s.clone_dtoh(&kv.k.slice(offset..offset + dim))? == expected
                            && s.clone_dtoh(&kv.v.slice(offset..offset + dim))? == expected,
                        "snapshot head/row mismatch"
                    );
                }
            }
        }
        println!(
            "PASS per_layer_kv_state hidden={} cache_bytes={bytes} checkpoint_bits=0 wrong_heads_control=detected",
            spec.hidden
        );
    }
    Ok(())
}

fn load_fixture(path: &std::path::Path) -> Result<Fixture> {
    let bytes = std::fs::read(path)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    tensors
        .iter()
        .map(|(name, view)| {
            ensure!(
                view.dtype() == safetensors::Dtype::BF16,
                "{name} is not BF16"
            );
            let values = view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b))
                .collect();
            Ok((name.to_owned(), (view.shape().to_vec(), values)))
        })
        .collect()
}

fn fixture(file: &str) -> Result<Fixture> {
    let dir = std::env::var_os("FF_GEMMA4_FIXTURES").context("FF_GEMMA4_FIXTURES missing")?;
    load_fixture(&std::path::Path::new(&dir).join(file))
}

fn bf16_ulp(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        2f32.powi(v.abs().log2().floor() as i32 - 7)
    }
}

fn ordered(x: bf16) -> i32 {
    let bits = i32::from(x.to_bits());
    if bits & 0x8000 != 0 {
        -(bits & 0x7fff)
    } else {
        bits
    }
}

struct Stats {
    elements: usize,
    max_ulp: u32,
    bit_equal: usize,
    strict_equal: usize,
    beyond_mutant: usize,
    exempt: usize,
    worst: Option<(usize, f32, f32)>,
}

impl Stats {
    fn new(candidate: &[bf16], reference: &[bf16]) -> Result<Self> {
        Self::with_floor(candidate, reference, None)
    }

    /// An element within `floor[i]` of the reference counts as matching.
    fn with_floor(candidate: &[bf16], reference: &[bf16], floor: Option<&[f32]>) -> Result<Self> {
        ensure!(
            candidate.len() == reference.len() && !candidate.is_empty(),
            "RUNNER_FAIL candidate and reference extents differ"
        );
        ensure!(
            candidate
                .iter()
                .chain(reference)
                .all(|x| x.to_f32().is_finite()),
            "RUNNER_FAIL non-finite value"
        );
        let mut stats = Self {
            elements: candidate.len(),
            max_ulp: 0,
            bit_equal: 0,
            strict_equal: 0,
            beyond_mutant: 0,
            exempt: 0,
            worst: None,
        };
        for (i, (c, r)) in candidate.iter().zip(reference).enumerate() {
            let ulp = ordered(*c).abs_diff(ordered(*r));
            let within = floor.is_some_and(|f| (c.to_f32() - r.to_f32()).abs() <= f[i]);
            stats.exempt += usize::from(within && ulp > 0);
            if !within {
                if ulp > stats.max_ulp {
                    stats.worst = Some((i, c.to_f32(), r.to_f32()));
                }
                stats.max_ulp = stats.max_ulp.max(ulp);
                stats.beyond_mutant += usize::from(ulp > MUTANT_ULP);
            }
            stats.bit_equal += usize::from(ulp == 0 || within);
            stats.strict_equal += usize::from(ulp == 0);
        }
        Ok(stats)
    }

    fn passes(&self) -> bool {
        self.max_ulp <= MAX_ULP && self.bit_equal as f64 / self.elements as f64 >= BIT_EQUAL_MIN
    }

    fn is_detected_mutant(&self) -> bool {
        self.beyond_mutant as f64 / self.elements as f64 >= MUTANT_FRACTION
    }

    fn line(&self, name: &str) -> String {
        format!(
            "{name} elements={} max_ulp={} worst={:?} bit_equal={:.6} strict_equal={} strict_fraction={:.6} exempt_within_floor={} exempt_fraction={:.6} beyond_{}ulp={:.6}",
            self.elements,
            self.max_ulp,
            self.worst,
            self.bit_equal as f64 / self.elements as f64,
            self.strict_equal,
            self.strict_equal as f64 / self.elements as f64,
            self.exempt,
            self.exempt as f64 / self.elements as f64,
            MUTANT_ULP,
            self.beyond_mutant as f64 / self.elements as f64
        )
    }
}

fn tensor<'a>(fixture: &'a Fixture, name: &str) -> Result<&'a [bf16]> {
    Ok(&fixture
        .get(name)
        .with_context(|| format!("fixture tensor {name} missing"))?
        .1)
}

/// Reference values keep their stored dtype. F32 tensors are the FP32 oracle and are
/// never rounded; BF16 tensors widen to F32 exactly.
enum ReferenceValues {
    Bf16(Vec<bf16>),
    F32(Vec<f32>),
}

impl ReferenceValues {
    fn as_bf16(&self) -> Option<&[bf16]> {
        match self {
            Self::Bf16(values) => Some(values),
            Self::F32(_) => None,
        }
    }

    fn as_f32(&self) -> Vec<f32> {
        match self {
            Self::Bf16(values) => values.iter().map(|value| value.to_f32()).collect(),
            Self::F32(values) => values.clone(),
        }
    }
}

type ReferenceFixture = BTreeMap<String, (Vec<usize>, ReferenceValues)>;

fn audio_output_matches(
    device: &Device,
    output: &crate::backend::gpu::CudaSlice<bf16>,
    expected: &[f32],
    bound: &serde_json::Value,
) -> Result<bool> {
    let host = device.stream.clone_dtoh(output)?;
    ensure!(
        host.len() == expected.len() + 32
            && host[expected.len()..].iter().all(|v| v.to_bits() == 0x7fc1),
        "RUNNER_FAIL audio output guard overwritten"
    );
    vision_distance(
        &host[..expected.len()]
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<_>>(),
        expected,
        bound,
    )
}

#[test]
#[ignore = "requires frozen cross-device audio operator fixtures and a GPU window"]
fn audio_operators_match_definition_gpu() -> Result<()> {
    let directory = std::path::PathBuf::from(
        std::env::var_os("FF_GEMMA4_FIXTURES").context("fixtures missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("AUDIO_FROZEN.json"))?)?;
    ensure!(
        frozen["status"] == "FROZEN" && frozen["candidate_observations"] == 0,
        "RUNNER_FAIL audio reference freeze missing"
    );
    let device = Device::new(0)?;
    let stream = &device.stream;
    let pointwise = cubin::module(&device.ctx, "vision_ops")?;
    let patch = pointwise.load_function("masked_strided_patch_bf16")?;
    let activation = pointwise.load_function("activation_bf16")?;
    let conv = pointwise.load_function("causal_depthwise_conv_bf16")?;
    let branch =
        cubin::module(&device.ctx, "q38_common")?.load_function("rms_scaled_branch_add")?;
    let attention =
        cubin::module(&device.ctx, "attention")?.load_function("relative_window_attention_d128")?;
    let mut cells = 0;
    let mut defects = 0;
    for (name, cell) in frozen["cells"].as_object().context("audio cells")? {
        let fixture = load_reference(&directory.join(format!("{name}.safetensors")))?;
        if name == "audio-relative-table" {
            let actual = super::engine::audio_runtime::relative_positions(13, 1024)?
                .into_iter()
                .map(bf16::to_f32)
                .collect::<Vec<_>>();
            let expected = reference(&fixture, "positions")?.as_f32();
            let pass = vision_distance(&actual, &expected, &cell["bounds"]["positions"])?;
            let wrong = (0..13)
                .flat_map(|row| {
                    (0..1024).map(move |d| {
                        let exponent = (d % 512) as f32 * -(10000_f64.ln() / 511.0) as f32;
                        let phase = (12 - row) as f32 * exponent.exp();
                        bf16::from_f32(if d < 512 { phase.sin() } else { phase.cos() }).to_f32()
                    })
                })
                .collect::<Vec<_>>();
            let detected = !vision_distance(&wrong, &expected, &cell["bounds"]["positions"])?;
            cells += 2;
            defects += usize::from(!pass) + usize::from(!detected);
            println!(
                "{} audio_relative_table elements=13312 old_fp32_control={detected}",
                if pass && detected { "PASS" } else { "DEFECT" }
            );
            continue;
        }
        let upload =
            |name: &str| -> Result<_> { Ok(stream.clone_htod(reference_bf16(&fixture, name)?)?) };
        let output = |count: usize| -> Result<_> {
            Ok(stream.clone_htod(&vec![bf16::from_bits(0x7fc1); count + 32])?)
        };
        let compare =
            |key: &str, out: &crate::backend::gpu::CudaSlice<bf16>, mutant: bool| -> Result<bool> {
                let pass = audio_output_matches(
                    &device,
                    out,
                    &reference(&fixture, key)?.as_f32(),
                    &cell["bounds"][key],
                )?;
                println!(
                    "AUDIO_OP {name} {key} mutant={mutant} {}",
                    if pass != mutant { "PASS" } else { "DEFECT" }
                );
                Ok(pass != mutant)
            };
        let mask_host = reference_bf16(&fixture, "mask")?
            .iter()
            .map(|v| u8::from(v.to_f32() != 0.0))
            .collect::<Vec<_>>();
        let mask = stream.clone_htod(&mask_host)?;
        let x = upload("x")?;
        if name.starts_with("audio-patch-") {
            let [time, frequency, channels] = <[usize; 3]>::try_from(fixture["x"].0.clone())
                .map_err(|_| anyhow::anyhow!("patch shape"))?;
            let out_h = time.div_ceil(2) as u32;
            let count = out_h as usize * frequency.div_ceil(2) * channels * 9;
            let out = output(count)?;
            let run = |mask: &crate::backend::gpu::CudaSlice<u8>| -> Result<()> {
                unsafe {
                    stream
                        .launch_builder(&patch)
                        .arg(&x)
                        .arg(mask)
                        .arg(&out)
                        .arg(&(time as u32))
                        .arg(&(frequency as u32))
                        .arg(&(channels as u32))
                        .arg(&3u32)
                        .arg(&3u32)
                        .arg(&2u32)
                        .arg(&2u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&1u32)
                        .arg(&0u32)
                        .arg(&out_h)
                        .launch(flat(count))?;
                }
                Ok(())
            };
            run(&mask)?;
            defects += usize::from(!compare("patches", &out, false)?);
            cells += 1;
            run(&stream.clone_htod(&vec![1u8; time])?)?;
            defects += usize::from(!compare("patches", &out, true)?);
            cells += 1;
            continue;
        }
        let rows = u32::try_from(cell["rows"].as_u64().context("audio rows")?)?;
        let count = rows as usize * 1024;
        for (key, input_key, width, n, mode) in [
            ("relu", "x", 1024u32, rows, 0i32),
            ("silu", "x", 1024, rows, 1),
            ("glu", "gate", 1024, rows, 2),
            ("softplus", "scale", 128, 1, 3),
        ] {
            let input = upload(input_key)?;
            let out = output(n as usize * width as usize)?;
            unsafe {
                stream
                    .launch_builder(&activation)
                    .arg(&input)
                    .arg(&out)
                    .arg(&n)
                    .arg(&width)
                    .arg(&mode)
                    .launch(flat(n as usize * width as usize))?;
            }
            defects += usize::from(!compare(key, &out, false)?);
            cells += 1;
            if key == "glu" {
                let mut swapped = reference_bf16(&fixture, "gate")?.to_vec();
                for row in swapped.as_chunks_mut::<2048>().0 {
                    row.rotate_left(1024);
                }
                let input = stream.clone_htod(&swapped)?;
                unsafe {
                    stream
                        .launch_builder(&activation)
                        .arg(&input)
                        .arg(&out)
                        .arg(&n)
                        .arg(&width)
                        .arg(&mode)
                        .launch(flat(n as usize * width as usize))?;
                }
                defects += usize::from(!compare(key, &out, true)?);
                cells += 1;
            }
        }
        let weight = upload("conv_weight")?;
        let out = output(count)?;
        let run_conv = |input: &crate::backend::gpu::CudaSlice<bf16>| -> Result<()> {
            unsafe {
                stream
                    .launch_builder(&conv)
                    .arg(input)
                    .arg(&weight)
                    .arg(&out)
                    .arg(&rows)
                    .arg(&1024u32)
                    .arg(&5u32)
                    .launch(flat(count))?;
            }
            Ok(())
        };
        run_conv(&x)?;
        defects += usize::from(!compare("conv", &out, false)?);
        cells += 1;
        if rows > 1 {
            let mut wrong = reference_bf16(&fixture, "x")?.to_vec();
            wrong.rotate_right(1024);
            run_conv(&stream.clone_htod(&wrong)?)?;
            defects += usize::from(!compare("conv", &out, true)?);
            cells += 1;
        }
        let b = upload("branch")?;
        let w = upload("weight")?;
        for mutant in [false, true] {
            let mut host = reference_bf16(&fixture, "x")?
                .iter()
                .map(|v| {
                    if mutant {
                        bf16::from_f32(v.to_f32() * 0.5)
                    } else {
                        *v
                    }
                })
                .collect::<Vec<_>>();
            host.extend([bf16::from_bits(0x7fc1); 32]);
            let out = stream.clone_htod(&host)?;
            unsafe {
                stream
                    .launch_builder(&branch)
                    .arg(&out)
                    .arg(&b)
                    .arg(&w)
                    .arg(&1024u32)
                    .arg(&1e-6f32)
                    .arg(&1e10f32)
                    .arg(&0.5f32)
                    .launch(super::ops::grid(rows as usize, 256))?;
            }
            defects += usize::from(!compare("branch_out", &out, mutant)?);
            cells += 1;
        }
        let q = upload("q")?;
        let k = upload("k")?;
        let v = upload("v")?;
        let relative = upload("relative")?;
        let scale = upload("scale")?;
        let softplus = stream.alloc_zeros::<bf16>(128)?;
        unsafe {
            stream
                .launch_builder(&activation)
                .arg(&scale)
                .arg(&softplus)
                .arg(&1u32)
                .arg(&128u32)
                .arg(&3i32)
                .launch(flat(128))?;
        }
        let out = output(count)?;
        let q_scale = (128f64.powf(-0.5) / 2f64.ln()) as f32;
        let k_scale = ((1.0 + std::f64::consts::E).ln() / 2f64.ln()) as f32;
        for left in [13u32, 14] {
            if left == 14 && rows < 13 {
                continue;
            }
            unsafe {
                stream
                    .launch_builder(&attention)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&relative)
                    .arg(&softplus)
                    .arg(&mask)
                    .arg(&out)
                    .arg(&rows)
                    .arg(&8u32)
                    .arg(&12u32)
                    .arg(&left)
                    .arg(&q_scale)
                    .arg(&k_scale)
                    .arg(&50.0f32)
                    .arg(&-1e9f32)
                    .launch(LaunchConfig {
                        grid_dim: (rows, 8, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            defects += usize::from(!compare("attention", &out, left == 14)?);
            cells += 1;
        }
    }
    println!(
        "AUDIO_OPS {} cells={cells} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "audio operator defects={defects}");
    Ok(())
}

fn load_reference(path: &std::path::Path) -> Result<ReferenceFixture> {
    let bytes = std::fs::read(path)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    tensors
        .iter()
        .map(|(name, view)| {
            let values = match view.dtype() {
                safetensors::Dtype::BF16 => ReferenceValues::Bf16(
                    view.data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| bf16::from_le_bytes(*b))
                        .collect(),
                ),
                safetensors::Dtype::F32 => ReferenceValues::F32(
                    view.data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect(),
                ),
                dtype => anyhow::bail!("reference tensor {name} has unsupported dtype {dtype:?}"),
            };
            Ok((name.to_owned(), (view.shape().to_vec(), values)))
        })
        .collect()
}

fn reference_fixture(file: &str) -> Result<ReferenceFixture> {
    let dir = std::env::var_os("FF_GEMMA4_FIXTURES").context("FF_GEMMA4_FIXTURES missing")?;
    load_reference(&std::path::Path::new(&dir).join(file))
}

fn reference<'a>(fixture: &'a ReferenceFixture, name: &str) -> Result<&'a ReferenceValues> {
    Ok(&fixture
        .get(name)
        .with_context(|| format!("reference tensor {name} missing"))?
        .1)
}

fn reference_bf16<'a>(fixture: &'a ReferenceFixture, name: &str) -> Result<&'a [bf16]> {
    reference(fixture, name)?
        .as_bf16()
        .with_context(|| format!("reference tensor {name} is not BF16"))
}

struct VisionFixture<'a> {
    device: &'a Device,
    values: ReferenceFixture,
    height: u32,
    width: u32,
    defects: usize,
}

impl VisionFixture<'_> {
    fn upload(&self, name: &str) -> Result<crate::backend::gpu::CudaSlice<bf16>> {
        Ok(self
            .device
            .stream
            .clone_htod(reference_bf16(&self.values, name)?)?)
    }

    fn compare(
        &mut self,
        name: &str,
        output: &crate::backend::gpu::CudaSlice<bf16>,
        control: bool,
    ) -> Result<()> {
        let actual = self.device.stream.clone_dtoh(output)?;
        let expected = reference_bf16(&self.values, name)?;
        ensure!(
            actual.len() == expected.len() && actual.iter().all(|v| v.is_finite()),
            "RUNNER_FAIL vision output shape or finiteness: {name}"
        );
        let differences = actual
            .iter()
            .zip(expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let pass = if control {
            differences > 0
        } else {
            differences == 0
        };
        self.defects += usize::from(!pass);
        println!(
            "{} vision_op {name} grid={}x{} control={control} bit_mismatches={differences}",
            if pass { "PASS" } else { "DEFECT" },
            self.height,
            self.width
        );
        Ok(())
    }

    fn pointwise(&mut self) -> Result<()> {
        let s = &self.device.stream;
        let module = cubin::module(&self.device.ctx, "vision_ops")?;
        let cast = module.load_function("vision_affine_cast_bf16")?;
        let clamp = module.load_function("vision_clamp_bf16")?;
        let position = module.load_function("vision_axis_position_add_bf16")?;
        let pixels = s.clone_htod(&reference(&self.values, "pixels")?.as_f32())?;
        let scaled = self.upload("scaled")?;
        let table = self.upload("table")?;
        let mut wrong_table = reference_bf16(&self.values, "table")?.to_vec();
        let half = wrong_table.len() / 2;
        wrong_table.rotate_left(half);
        let wrong_table = s.clone_htod(&wrong_table)?;
        let hidden = u32::try_from(self.values["scaled"].0[1])?;
        let positions = u32::try_from(self.values["table"].0[1])?;
        let count = u64::from(self.height) * u64::from(self.width) * u64::from(hidden);
        ensure!(
            pixels.len() == count as usize
                && scaled.len() == pixels.len()
                && table.len() == 2 * positions as usize * hidden as usize,
            "RUNNER_FAIL pointwise fixture extents"
        );
        let source_table = reference_bf16(&self.values, "table")?;
        let mut interleaved = vec![bf16::ZERO; source_table.len()];
        for axis in 0..2 {
            for position in 0..positions as usize {
                for channel in 0..hidden as usize {
                    interleaved[(position * 2 + axis) * hidden as usize + channel] = source_table
                        [(axis * positions as usize + position) * hidden as usize + channel];
                }
            }
        }
        let interleaved = s.clone_htod(&interleaved)?;
        let mut output = s.alloc_zeros::<bf16>(count as usize)?;
        for control in [false, true] {
            let (shift, scale) = if control {
                (0.0f32, 1.0f32)
            } else {
                (-0.5, 2.0)
            };
            unsafe {
                s.launch_builder(&cast)
                    .arg(&pixels)
                    .arg(&mut output)
                    .arg(&count)
                    .arg(&shift)
                    .arg(&scale)
                    .launch(flat(count as usize))?;
            }
            self.compare("scaled", &output, control)?;
            let lower = if control {
                s.clone_htod(&[bf16::from_f32(-2.0)])?
            } else {
                self.upload("lower")?
            };
            let upper = if control {
                s.clone_htod(&[bf16::from_f32(2.0)])?
            } else {
                self.upload("upper")?
            };
            unsafe {
                s.launch_builder(&clamp)
                    .arg(&scaled)
                    .arg(&mut output)
                    .arg(&count)
                    .arg(&lower)
                    .arg(&upper)
                    .launch(flat(count as usize))?;
            }
            self.compare("clamped", &output, control)?;
            unsafe {
                s.launch_builder(&position)
                    .arg(&scaled)
                    .arg(if control { &wrong_table } else { &table })
                    .arg(&mut output)
                    .arg(&self.height)
                    .arg(&self.width)
                    .arg(&hidden)
                    .arg(&positions)
                    .arg(&(u64::from(positions) * u64::from(hidden)))
                    .arg(&u64::from(hidden))
                    .launch(flat(count as usize))?;
            }
            self.compare("positioned", &output, control)?;
            if !control {
                unsafe {
                    s.launch_builder(&position)
                        .arg(&scaled)
                        .arg(&interleaved)
                        .arg(&mut output)
                        .arg(&self.height)
                        .arg(&self.width)
                        .arg(&hidden)
                        .arg(&positions)
                        .arg(&u64::from(hidden))
                        .arg(&(2 * u64::from(hidden)))
                        .launch(flat(count as usize))?;
                }
                self.compare("positioned", &output, false)?;
            }
        }
        Ok(())
    }

    fn pool(&mut self) -> Result<()> {
        let s = &self.device.stream;
        let module = cubin::module(&self.device.ctx, "vision_ops")?;
        let pool = module.load_function("vision_spatial_mean_scale_bf16")?;
        let input = self.upload("pool_input")?;
        let bias = self.upload("bias")?;
        let multiplier = self.upload("multiplier")?;
        let hidden = u32::try_from(self.values["pool_input"].0[1])?;
        let count = u64::from(self.height) * u64::from(self.width) * u64::from(hidden) / 9;
        let mut output = s.alloc_zeros::<bf16>(count as usize)?;
        ensure!(
            input.len() == 9 * count as usize
                && bias.len() == hidden as usize
                && multiplier.len() == bias.len(),
            "RUNNER_FAIL pooling fixture extents"
        );
        let scale = f64::from(hidden).sqrt() as f32;
        let original = reference_bf16(&self.values, "pool_input")?;
        let mut transposed = vec![bf16::ZERO; original.len()];
        for y in 0..self.height as usize {
            for x in 0..self.width as usize {
                let source = (y * self.width as usize + x) * hidden as usize;
                let target = (x * self.height as usize + y) * hidden as usize;
                transposed[target..target + hidden as usize]
                    .copy_from_slice(&original[source..source + hidden as usize]);
            }
        }
        let transposed = s.clone_htod(&transposed)?;
        for control in [false, true] {
            let (h, w) = if control {
                (self.width, self.height)
            } else {
                (self.height, self.width)
            };
            let input = if control { &transposed } else { &input };
            unsafe {
                s.launch_builder(&pool)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&0u64)
                    .arg(&0u64)
                    .arg(&h)
                    .arg(&w)
                    .arg(&hidden)
                    .arg(&3u32)
                    .arg(&scale)
                    .launch(flat(count as usize))?;
            }
            self.compare("pooled", &output, control)?;
            unsafe {
                s.launch_builder(&pool)
                    .arg(input)
                    .arg(&mut output)
                    .arg(&bias)
                    .arg(&multiplier)
                    .arg(&h)
                    .arg(&w)
                    .arg(&hidden)
                    .arg(&3u32)
                    .arg(&scale)
                    .launch(flat(count as usize))?;
            }
            self.compare("standardized", &output, control)?;
        }
        Ok(())
    }

    fn rope(&mut self) -> Result<()> {
        let s = &self.device.stream;
        let module = cubin::module(&self.device.ctx, "vision_rope")?;
        let rope = module.load_function("vision_axial_rope_prepare_bf16")?;
        let q = self.upload("q")?;
        let k = self.upload("k")?;
        let v = self.upload("v")?;
        let rows = self.height * self.width;
        let heads = u32::try_from(self.values["q"].0[1])?;
        let dim = u32::try_from(self.values["q"].0[2])?;
        let mut q_out = s.alloc_zeros::<bf16>(q.len())?;
        let mut k_out = s.alloc_zeros::<bf16>(k.len())?;
        let mut v_out = s.alloc_zeros::<bf16>(v.len())?;
        ensure!(
            q.len() == rows as usize * heads as usize * dim as usize
                && q.len() == k.len()
                && q.len() == v.len(),
            "RUNNER_FAIL rotary fixture extents"
        );
        for control in [false, true] {
            let mut table = reference_bf16(&self.values, "angles")?.to_vec();
            ensure!(
                table.len() == rows as usize * dim as usize,
                "RUNNER_FAIL rotary table extent"
            );
            if control {
                for row in table.chunks_exact_mut(dim as usize) {
                    row.rotate_left(dim as usize / 2);
                }
            }
            let table = s.clone_htod(&table)?;
            unsafe {
                s.launch_builder(&rope)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&table)
                    .arg(&mut q_out)
                    .arg(&mut k_out)
                    .arg(&mut v_out)
                    .arg(&rows)
                    .arg(&heads)
                    .arg(&dim)
                    .launch(flat(q.len()))?;
            }
            self.compare("rotated_q", &q_out, control)?;
            self.compare("rotated_k", &k_out, control)?;
            self.compare("transposed_v", &v_out, false)?;
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires a GPU and frozen FF_GEMMA4_FIXTURES vision operator references"]
fn axial_vision_pointwise_pool_rope_gpu() -> Result<()> {
    let directory = std::path::PathBuf::from(
        std::env::var_os("FF_GEMMA4_FIXTURES").context("FF_GEMMA4_FIXTURES missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("VISION_FROZEN.json"))?)?;
    ensure!(
        frozen["status"] == "FROZEN"
            && frozen["max_bit_mismatches"] == 0
            && frozen["reference_devices"] == serde_json::json!(["cpu", "sm89", "sm86"]),
        "RUNNER_FAIL vision operator reference freeze missing"
    );
    let device = Device::new(0)?;
    let mut defects = 0;
    for (height, width) in [(9, 15), (48, 48), (42, 60)] {
        let name = format!("vision-ops-{height}x{width}");
        ensure!(
            frozen["cells"][&name]["cross_device_mismatches"] == 0,
            "RUNNER_FAIL vision reference cross-device noise differs"
        );
        let mut cell = VisionFixture {
            device: &device,
            values: load_reference(&directory.join(format!("{name}.safetensors")))?,
            height,
            width,
            defects: 0,
        };
        cell.pointwise()?;
        cell.pool()?;
        cell.rope()?;
        defects += cell.defects;
    }
    println!(
        "{} axial_vision_pointwise_pool_rope_gpu cells=3 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "DEFECT axial vision operations");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU and frozen FF_GEMMA4_FIXTURES attention references"]
fn media_prefill_attention_gpu() -> Result<()> {
    use super::flash::{Flash, Query, Score, Shape};
    let directory = std::path::PathBuf::from(
        std::env::var_os("FF_GEMMA4_FIXTURES").context("FF_GEMMA4_FIXTURES missing")?,
    );
    let limits: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("ATTENTION_FROZEN.json"))?)?;
    ensure!(
        limits["status"] == "FROZEN"
            && limits["reference_devices"] == serde_json::json!(["sm89", "sm86"]),
        "RUNNER_FAIL attention reference freeze missing"
    );
    let device = Device::new(0)?;
    // SAFETY: all allocations, copies and launches use this test's single stream.
    unsafe {
        device.ctx.disable_event_tracking();
    }
    let stream = &device.stream;
    let cells = limits["cells"]
        .as_object()
        .context("attention cells missing")?;
    ensure!(!cells.is_empty(), "RUNNER_FAIL empty attention cells");
    let mut defects = 0;
    for (name, bound) in cells {
        let fixture = load_reference(&directory.join(format!("{name}.safetensors")))?;
        let integer = |key: &str| -> Result<usize> {
            usize::try_from(
                bound[key]
                    .as_u64()
                    .with_context(|| format!("attention {key} missing"))?,
            )
            .context("attention dimension exceeds host index")
        };
        let rows = integer("rows")?;
        let heads = integer("heads")?;
        let kv_heads = integer("kv_heads")?;
        let dim = integer("dim")?;
        let start = integer("start")?;
        let origin = integer("origin")?;
        let capacity = integer("capacity")?;
        let pitch = integer("pitch")?;
        let keys = integer("keys")?;
        let block_mode = match bound["mode"].as_str() {
            Some("blocks") => true,
            Some("bidirectional") => false,
            _ => anyhow::bail!("RUNNER_FAIL unknown media attention mask"),
        };
        let window_left = if bound["window_left"].is_null() {
            None
        } else {
            Some(integer("window_left")?)
        };
        ensure!(
            !block_mode || (dim == 256 && window_left.is_some()),
            "RUNNER_FAIL image-block attention requires sliding D256 cells"
        );
        let max_limit = bound["output_max"].as_f64().context("max limit")?;
        let rmse_limit = bound["output_rmse"].as_f64().context("RMSE limit")?;
        ensure!(
            max_limit.is_finite() && max_limit > 0.0 && rmse_limit.is_finite() && rmse_limit > 0.0,
            "RUNNER_FAIL attention limits"
        );
        let q = stream.clone_htod(reference_bf16(&fixture, "q")?)?;
        let k = stream.clone_htod(reference_bf16(&fixture, "k")?)?;
        let v = stream.clone_htod(reference_bf16(&fixture, "v")?)?;
        let control_k = if dim == 72 {
            Some(stream.clone_htod(reference_bf16(&fixture, "control_k")?)?)
        } else {
            None
        };
        let blocks = if block_mode {
            let length = origin
                .checked_add(capacity)
                .context("block metadata overflow")?;
            let mut values = Vec::with_capacity(2 * length);
            for index in 0..length {
                let end = u32::try_from(index + 1)?;
                values.extend([end, end]);
            }
            let spans: Vec<[usize; 2]> = serde_json::from_value(bound["block_spans"].clone())?;
            ensure!(!spans.is_empty(), "RUNNER_FAIL empty block spans");
            for [start, end] in spans {
                ensure!(
                    start < end && end <= length,
                    "RUNNER_FAIL block span outside metadata"
                );
                for row in start..end {
                    values[2 * row..2 * row + 2]
                        .copy_from_slice(&[u32::try_from(start)?, u32::try_from(end)?]);
                }
            }
            Some(stream.clone_htod(&values)?)
        } else {
            None
        };
        let expected = reference(&fixture, "oracle")?.as_f32();
        let count = rows * heads * dim;
        ensure!(
            fixture["q"].0 == [rows, pitch]
                && fixture["k"].0 == [kv_heads, capacity, dim]
                && fixture["v"].0 == fixture["k"].0
                && fixture["oracle"].0 == [rows, heads, dim]
                && expected.len() == count,
            "RUNNER_FAIL attention fixture extents"
        );
        let mut out = stream.clone_htod(&vec![bf16::from_bits(0x7fc1); count + 32])?;
        let run =
            |op: &mut Flash, out: &mut crate::backend::gpu::CudaSlice<bf16>, control: bool| {
                op.run_masked(Query {
                    q: &q,
                    q_row_stride: pitch,
                    k: if control {
                        control_k.as_ref().unwrap_or(&k)
                    } else {
                        &k
                    },
                    v: &v,
                    out,
                    shape: Shape {
                        rows,
                        start,
                        capacity,
                        q_heads: heads,
                        kv_heads,
                        head_dim: dim,
                        causal: block_mode,
                        window_left,
                    },
                    keys,
                    prefix: None,
                    image_blocks: if control {
                        None
                    } else {
                        blocks.as_ref().map(|b| (b, origin))
                    },
                })
            };
        for control in [false, true] {
            let mut op = Flash::new_with_score(
                stream.clone(),
                rows,
                heads,
                kv_heads,
                dim,
                Score {
                    scale: if control && !block_mode && dim != 72 {
                        0.125
                    } else {
                        1.0
                    },
                    window_left,
                    window_right: None,
                },
                capacity,
            )?;
            run(&mut op, &mut out, control)?;
            let actual = stream.clone_dtoh(&out)?;
            let (maximum, rmse) = crate::verify::max_abs_rmse(
                &format!("gemma4.media_attention.{name}"),
                &actual[..count],
                &expected,
            )?;
            let within = maximum <= max_limit && rmse <= rmse_limit;
            let guard = actual[count..].iter().all(|v| v.to_bits() == 0x7fc1);
            let pass = within != control && guard;
            defects += usize::from(!pass);
            println!(
                "{} media_attention name={name} control={control} max={maximum:e} rmse={rmse:e} limits={max_limit:e}/{rmse_limit:e} guard={guard}",
                if pass { "PASS" } else { "DEFECT" }
            );
            if !control {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                run(&mut op, &mut out, control)?;
                let graph = stream
                    .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                    .context("attention graph missing")?;
                graph.launch()?;
                let captured = stream.clone_dtoh(&out)?;
                let bits = captured
                    .iter()
                    .zip(&actual)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                defects += usize::from(bits != 0);
                println!(
                    "{} media_attention name={name} graph_eager_bits={bits}",
                    if bits == 0 { "PASS" } else { "DEFECT" }
                );
            }
        }
    }
    println!(
        "{} media_prefill_attention_gpu cells={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        cells.len()
    );
    ensure!(defects == 0, "DEFECT media prefill attention");
    Ok(())
}

include!("gemma4_ops_tests_core.rs");
include!("gemma4_ops_tests_oracle.rs");
include!("gemma4_ops_tests_model.rs");
include!("gemma4_ops_tests_decode.rs");
