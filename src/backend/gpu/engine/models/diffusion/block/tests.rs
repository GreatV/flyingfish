use super::*;
use crate::backend::gpu::ops::moe::prefill::MoePrefillContribute;
use crate::backend::gpu::ops::moe::prefill::MoePrefillFinish;
use crate::backend::gpu::ops::moe::prefill::PrefillOps;
use crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary;
use crate::backend::gpu::ops::moe::reference::CloverMoeFixture;
use crate::backend::gpu::ops::moe::route::BlockRouteBindings;
use crate::backend::gpu::ops::moe::route::BlockRoutePlan;
use crate::backend::gpu::ops::moe::route::RouteOps;
use crate::model_spec::{ExpertFormat, RoutedWeightBoundary, SwigluRounding};
use anyhow::Context;
use std::collections::BTreeMap;

fn clover_test_rope() -> Result<crate::model_spec::RopeSpec> {
    let config: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/data/clover_config.json"
    ))?;
    Ok(crate::model_spec::RopeSpec {
        theta: config["rope_parameters"]["rope_theta"]
            .as_f64()
            .context("Clover theta")? as f32,
        pairs: 32,
        pair_stride: 32,
        denominator: 64,
    })
}

#[test]
fn clover_rotary_storage_words() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    let rope = clover_test_rope()?;
    let published = rope.table(64, 96)?;
    assert_eq!(published[0].to_bits(), 0x3f80);
    assert_eq!(half::f16::from_bits(published[0].to_bits()).to_f32(), 1.875);
    for sm in [75, 89] {
        let physical = rotary_table(&DeviceArchitecture::Cuda(sm), &rope, 96)?;
        assert_eq!(physical.len(), published.len());
        for (actual, reference) in physical.iter().zip(&published) {
            let bits = if sm == 75 {
                half::f16::from_f32(reference.to_f32()).to_bits()
            } else {
                reference.to_bits()
            };
            assert_eq!(actual.to_bits(), bits, "sm_{sm}");
        }
    }
    let (elements, meta) = block_sequence_meta(32, 16)?;
    assert!(elements == 512 && meta[3] >= meta[2] && meta[3] > 0);
    assert!(block_sequence_meta(32, (i32::MAX as u32 / 32) + 1).is_err());
    assert!(block_sequence_meta(0, 2048).is_err() && block_sequence_meta(33, 2048).is_err());
    assert!(!causal_tail_action(5, 32)? && !causal_tail_action(5, 5)? && causal_tail_action(5, 3)?);
    assert!(
        causal_tail_action(0, 0).is_err() && resolve_tail_plan(Some(&(7, 99)), 5, "GDN").is_err()
    );
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/data/clover_config.json"
    ))?;
    let generation: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/data/clover_generation_config.json"
    ))?;
    let mut spec = crate::model_spec::ModelSpec::clover(&root, &generation)?;
    validate_clover_block_geometry(&spec)?;
    spec.hidden = 1024;
    assert!(validate_clover_block_geometry(&spec).is_err());
    assert_eq!(residual_launch_items(32 * 2048), 8192);
    assert_eq!(residual_launch_items(15), 15);
    let init = block_moe_generation_init();
    assert!(init.len() == 256 && init.iter().all(|&g| g != 0));
    Ok(())
}

#[test]
#[ignore = "requires a CUDA lease"]
fn clover_rotary_physical_half_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let rope = clover_test_rope()?;
    let published = rope.table(64, 96)?;
    let table = s.clone_htod(&rotary_table(&device.info.arch, &rope, 96)?)?;
    let encode = |v: f32| {
        if device.info.arch.fp16_stored_half() {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let sentinel = encode(-11.0);
    for (start, rows) in [(0u32, 1u32), (64, 32)] {
        let input = |nheads: u32| {
            (0..rows * nheads * 256)
                .map(|i| {
                    let dim = i % 256;
                    let value = match dim {
                        0..32 => 1.0,
                        32..64 => 0.0,
                        _ => (i % 31) as f32 - 15.0,
                    };
                    encode(value)
                })
                .collect::<Vec<_>>()
        };
        let q_host = input(16);
        let k_host = input(2);
        let v_host: Vec<_> = (0..k_host.len())
            .map(|i| encode((i % 61) as f32 - 30.0))
            .collect();
        let q = s.clone_htod(&q_host)?;
        let key = s.clone_htod(&k_host)?;
        let value = s.clone_htod(&v_host)?;
        let blank = vec![sentinel; 2 * 96 * 256];
        let k = s.clone_htod(&blank)?;
        let v = s.clone_htod(&blank)?;
        ops.rotary_prefix_kv(
            s,
            RotaryPrefixKv {
                q: TensorMut(heads(&q, s, rows, 16, 256)?),
                key: heads(&key, s, rows, 2, 256)?,
                value: heads(&value, s, rows, 2, 256)?,
                k: TensorMut(heads(&k, s, 2, 96, 256)?),
                v: TensorMut(heads(&v, s, 2, 96, 256)?),
                table: dense(&table, s, 96, 64)?,
                start,
            },
        )?;
        let mut want_q = q_host;
        let mut want_k = blank.clone();
        let mut want_v = blank;
        for row in 0..rows as usize {
            let pos = start as usize + row;
            for head in 0..16 {
                let qrow = (row * 16 + head) * 256;
                for d in 0..64 {
                    let coefficient = encode(published[pos * 64 + d].to_f32());
                    want_q[qrow + d] = coefficient;
                }
                if head < 2 {
                    let src = (row * 2 + head) * 256;
                    let dst = (head * 96 + pos) * 256;
                    want_k[dst..dst + 64].copy_from_slice(&want_q[qrow..qrow + 64]);
                    want_k[dst + 64..dst + 256].copy_from_slice(&k_host[src + 64..src + 256]);
                    want_v[dst..dst + 256].copy_from_slice(&v_host[src..src + 256]);
                }
            }
        }
        for (actual, want) in [(&q, want_q), (&k, want_k), (&v, want_v)] {
            let got = s.clone_dtoh(actual)?;
            ensure!(
                got.iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Clover rotary words at prefix {start}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU window; frozen Clover generation references and published checkpoint"]
fn clover_generation_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let reference = std::path::PathBuf::from(
        std::env::var_os("FF_CLOVER_REFERENCE").context("FF_CLOVER_REFERENCE missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(reference.join("FROZEN.json"))?)?;
    ensure!(
        frozen["revision"] == "4b0402b65e523d0183a14c431955438714cb16ff"
            && frozen["keys"] == 813
            && frozen["candidate_observations"] == 0
            && frozen["r2_changed"] == false
            && frozen["structural_tolerance"] == 0,
        "Runner FAIL generation freeze identity"
    );
    let cases = frozen["cases"]
        .as_array()
        .context("Runner FAIL generation cases")?;
    ensure!(cases.len() == 2, "Runner FAIL generation case coverage");
    let output = std::path::PathBuf::from(
        std::env::var_os("FF_CLOVER_CAPTURE").context("FF_CLOVER_CAPTURE missing")?,
    );
    std::fs::create_dir(&output)?;
    let directory =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime = std::env::temp_dir().join(format!(
        "flyingfish-clover-generation-{}",
        std::process::id()
    ));
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(runtime.clone()),
        prefix_cache: false,
        device_budget_gib: Some(14),
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    let mut model = crate::generate::model::Model::load(&directory, 0, 97, None, settings)?;
    ensure!(
        !model.graph_decode(),
        "Clover DEFECT canvas graph capability"
    );
    let mut results = Vec::new();
    let mut defects = 0usize;
    cudarc::driver::profiler_start()?;
    for (request, index) in [0usize, 1, 0].into_iter().enumerate() {
        let case = &cases[index];
        model.reset()?;
        ensure!(
            model.position() == 0,
            "Clover DEFECT request reset position"
        );
        let prompt: Vec<u32> = case["prompt"]
            .as_array()
            .context("Runner FAIL prompt IDs")?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .context("Runner FAIL prompt ID")
            })
            .collect::<Result<_>>()?;
        let maximum = case["maximum"]
            .as_u64()
            .context("Runner FAIL response maximum")? as usize;
        let mut callback = Vec::new();
        let result = crate::generate::model::generate_plain(
            &mut model,
            &prompt,
            maximum,
            false,
            false,
            None,
            &mut |id| {
                callback.push(id);
                true
            },
        );
        match result {
            Ok(result) => {
                defects += usize::from(
                    result.ids != callback || result.ids.is_empty() || result.ids.len() > maximum,
                );
                defects += usize::from(
                    result.ids.len() < maximum
                        && !model
                            .config
                            .eos_token_id
                            .contains(result.ids.last().unwrap()),
                );
                defects += usize::from(model.decode(false, None).is_ok());
                let path = output.join(format!("request{request}"));
                let captured: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(path.join("capture.json"))?)?;
                let calls = captured["calls"]
                    .as_array()
                    .context("Runner FAIL native calls")?;
                let commits: Vec<_> = calls.iter().filter_map(|call| call.get("commit")).collect();
                let returned: Vec<u32> = commits
                    .iter()
                    .flat_map(|commit| {
                        commit["returned"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|id| id.as_u64().unwrap() as u32)
                    })
                    .collect();
                let causal: Vec<_> = calls
                    .iter()
                    .filter(|call| call["preview"] == false)
                    .collect();
                let last = causal
                    .last()
                    .context("Runner FAIL absent native causal pass")?;
                let committed_position =
                    last["prefix"].as_u64().unwrap() + last["rows"].as_u64().unwrap();
                let structural = returned == result.ids
                    && model.position() == committed_position as usize
                    && calls.last().is_some_and(|call| {
                        call["preview"] == true && call["commit"]["terminal"] == true
                    })
                    && captured["preview_commit_control"] == true
                    && captured["defects"].as_array().is_some_and(Vec::is_empty);
                defects += usize::from(!structural);
                std::fs::write(
                    path.join("result.json"),
                    serde_json::to_vec_pretty(&serde_json::json!({
                    "mode":"native","case":case["tag"],"prompt":prompt,"maximum":maximum,"response":result.ids,
                    "position":model.position(),"structural":structural}))?,
                )?;
                println!(
                    "CLOVER_GENERATION_NATIVE {} request={request} case={} returned={} position={} previews={} causal_passes={} terminal_replay=false control={}",
                    if structural { "PASS" } else { "DEFECT" },
                    case["tag"],
                    result.ids.len(),
                    model.position(),
                    calls.iter().filter(|call| call["preview"] == true).count(),
                    causal.len(),
                    captured["preview_commit_control"]
                );
                results.push(result.ids);
            }
            Err(error) => {
                let text = format!("{error:#}");
                ensure!(
                    text.starts_with("Clover "),
                    "Runner FAIL generation execution: {text}"
                );
                defects += 1;
                println!("CLOVER_GENERATION_NATIVE DEFECT request={request} error={text}");
                results.push(Vec::new());
            }
        }
    }
    defects += usize::from(results[0] != results[2]);
    defects += model.validate_canvas_reference(&reference)?;
    cudarc::driver::profiler_stop()?;
    drop(model);
    if runtime.exists() {
        std::fs::remove_dir_all(runtime)?;
    }
    println!(
        "CLOVER_GENERATION_DRIVER {} requests=3 cases=2 defects={defects} numerical_witness=pending_oracle r2_changed=false",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "Clover generation driver defects={defects}");
    Ok(())
}

struct LayerWeights {
    values: BTreeMap<String, CudaSlice<bf16>>,
    shapes: BTreeMap<String, Vec<usize>>,
}

impl LayerWeights {
    fn load(device: &Device, fixture: &CloverMoeFixture, layer: usize) -> Result<Self> {
        let prefix = format!("layer{layer}.weight.");
        let archive = fixture.archive()?;
        let mut values = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        for name in archive
            .names()
            .iter()
            .filter(|name| name.starts_with(&prefix))
        {
            let key = name.strip_prefix(&prefix).unwrap().to_owned();
            shapes.insert(key.clone(), archive.tensor(name)?.shape().to_vec());
            values.insert(key, device.stream.clone_htod(&fixture.bf16(name)?)?);
        }
        Ok(Self { values, shapes })
    }

    fn matrix(&self, s: &Arc<CudaStream>, name: &str) -> Result<Tensor<bf16, 2>> {
        let shape = self
            .shapes
            .get(name)
            .context("Runner FAIL missing weight")?;
        ensure!(shape.len() >= 2, "Runner FAIL matrix weight rank");
        dense(
            &self.values[name],
            s,
            shape[0] as u32,
            shape[1..].iter().product::<usize>() as u32,
        )
    }

    fn vector(&self, s: &Arc<CudaStream>, name: &str) -> Result<Tensor<bf16, 1>> {
        let b = self
            .values
            .get(name)
            .context("Runner FAIL missing vector")?;
        view(b, s, 0, [b.len() as u32], [1])
    }
}

struct LayerMoe {
    ops: PrefillOps,
    router: RouteOps,
    plans: [BlockRoutePlan; 2],
    logits: CudaSlice<bf16>,
    ids: CudaSlice<i32>,
    weights: CudaSlice<f32>,
    done: CudaSlice<u32>,
    active: CudaSlice<u32>,
    generations: CudaSlice<u64>,
    gu: CudaSlice<u64>,
    dn: CudaSlice<u64>,
    live: CudaSlice<u32>,
    gu_host: Vec<u64>,
    dn_host: Vec<u64>,
    contributions: CudaSlice<bf16>,
    scratch: CudaSlice<u8>,
    _route_scratch: CudaSlice<u8>,
    _valid: CudaSlice<i32>,
    _allowed: CudaSlice<u32>,
    _experts: Vec<CudaSlice<bf16>>,
}

impl LayerMoe {
    fn new(device: &Device, fixture: &CloverMoeFixture, case: &serde_json::Value) -> Result<Self> {
        let s = &device.stream;
        let layer = case["layer"].as_u64().unwrap();
        let mut gu_host = vec![0u64; 256];
        let mut dn_host = gu_host.clone();
        let mut live = vec![0u32; 256];
        let mut experts = Vec::new();
        for expert in case["available_experts"].as_array().unwrap() {
            let e = expert.as_u64().unwrap() as usize;
            let gu =
                s.clone_htod(&fixture.bf16(&format!("layer{layer}.expert{e}.gate_up_proj"))?)?;
            let dn = s.clone_htod(&fixture.bf16(&format!("layer{layer}.expert{e}.down_proj"))?)?;
            ensure!(
                gu.len() == 1024 * 2048 && dn.len() == 2048 * 512,
                "Runner FAIL expert shape"
            );
            gu_host[e] = gu.device_ptr(s).0;
            dn_host[e] = dn.device_ptr(s).0;
            live[e] = 1;
            experts.extend([gu, dn]);
        }
        let logits = s.alloc_zeros(32 * 256)?;
        let ids = s.alloc_zeros(32 * 8)?;
        let weights = s.alloc_zeros(32 * 8)?;
        let allowed = s.alloc_zeros(256)?;
        let valid = s.clone_htod(&[1i32; 32])?;
        let route_scratch = s.alloc_zeros::<u8>(32 * 256 * 4)?;
        let bind = |top_p| {
            BlockRoutePlan::prepare(
                &device.ctx,
                BlockRouteBindings {
                    logits: dense(&logits, s, 32, 256)?,
                    ids: TensorMut(dense(&ids, s, 32, 8)?),
                    weights: TensorMut(dense(&weights, s, 32, 8)?),
                    valid: view(&valid, s, 0, [32], [1])?,
                    allowed: TensorMut(view(&allowed, s, 0, [256], [1])?),
                },
                Scratch {
                    ptr: route_scratch.device_ptr(s).0,
                    bytes: route_scratch.len() as u64,
                },
                top_p,
            )
        };
        let plans = [bind(Some(0.9))?, bind(None)?];
        let bytes = prefill_scratch_bytes_mixed_with_boundary(
            32,
            32,
            8,
            256,
            2048,
            (512, 512),
            (None, RoutedWeightBoundary::BeforeContributionBf16),
        )?;
        Ok(Self {
            ops: PrefillOps::new_with_boundaries(
                &device.ctx,
                s,
                ExpertFormat::Bf16,
                SwigluRounding::Once,
                RoutedWeightBoundary::BeforeContributionBf16,
            )?,
            router: RouteOps::new(&device.ctx, s, 256, 32)?,
            plans,
            logits,
            ids,
            weights,
            done: s.alloc_zeros(256)?,
            active: s.clone_htod(&[1u32; 256])?,
            generations: s.clone_htod(&[1u64; 256])?,
            gu: s.clone_htod(&gu_host)?,
            dn: s.clone_htod(&dn_host)?,
            live: s.clone_htod(&live)?,
            gu_host,
            dn_host,
            contributions: s.alloc_zeros(256 * 2048)?,
            scratch: s.alloc_zeros(bytes as usize)?,
            _route_scratch: route_scratch,
            _valid: valid,
            _allowed: allowed,
            _experts: experts,
        })
    }

    fn run(
        &mut self,
        device: &Device,
        w: &LayerWeights,
        x: &CudaSlice<bf16>,
        y: &mut CudaSlice<bf16>,
        preview: bool,
    ) -> Result<()> {
        let s = &device.stream;
        let x = dense(x, s, 32, 2048)?;
        self.router.logits_bf16(
            x,
            w.matrix(s, "mlp.gate.weight")?,
            &mut TensorMut(dense(&self.logits, s, 32, 256)?),
        )?;
        self.plans[usize::from(!preview)].run(s)?;
        let ids = s.clone_dtoh(&self.ids)?;
        ensure!(
            ids.iter()
                .all(|&i| (0..256).contains(&i) && self.gu_host[i as usize] != 0),
            "Runner FAIL native route selected an expert absent from the reference fixture"
        );
        s.memset_zeros(&mut self.done)?;
        let scratch = Scratch {
            ptr: self.scratch.device_ptr(s).0,
            bytes: self.scratch.len() as u64,
        };
        let ids = dense(&self.ids, s, 32, 8)?;
        let active = dense(&self.active, s, 32, 8)?;
        let contribution = heads(&self.contributions, s, 32, 8, 2048)?;
        let shared_gate = w.matrix(s, "mlp.shared_expert.gate_proj.weight")?;
        let shared_up = w.matrix(s, "mlp.shared_expert.up_proj.weight")?;
        let shared_down = w.matrix(s, "mlp.shared_expert.down_proj.weight")?;
        let shared_expert_gate = Some(w.vector(s, "mlp.shared_expert_gate.weight")?);
        self.ops.prefill_contribute(
            s,
            MoePrefillContribute {
                mask_from_slots: false,
                expert_inter: 512,
                wave: Some((0, 0, 256)),
                wait_copy: None,
                reader_event: None,
                cpu_arithmetic: &[true; 256],
                fp8_slot: None,
                x,
                ids,
                weights: dense(&self.weights, s, 32, 8)?,
                active,
                assignment_gen: Some(dense(&self.generations, s, 32, 8)?),
                slots_gate_up: view(&self.gu, s, 0, [256], [1])?,
                slots_down: view(&self.dn, s, 0, [256], [1])?,
                slot_valid: view(&self.live, s, 0, [256], [1])?,
                slot_generation: view(&self.generations, s, 0, [256], [1])?,
                slots_gate_up_host: &self.gu_host,
                slots_down_host: &self.dn_host,
                shared_gate,
                shared_up,
                shared_down,
                shared_expert_gate,
                contributions: contribution,
                done: TensorMut(dense(&self.done, s, 32, 8)?),
            },
            &scratch,
        )?;
        self.ops.prefill_finish(
            s,
            MoePrefillFinish {
                expert_inter: 512,
                x,
                ids,
                final_active: active,
                contributions: contribution,
                done: dense(&self.done, s, 32, 8)?,
                experts: 256,
                shared_gate,
                shared_up,
                shared_down,
                shared_expert_gate,
                y: TensorMut(dense(y, s, 32, 2048)?),
            },
            &scratch,
        )
    }
}

fn layer_block(
    device: &Device,
    blas: &Blas,
    w: &LayerWeights,
    fixture: &CloverMoeFixture,
    case: &serde_json::Value,
    table: &CudaSlice<bf16>,
) -> Result<PreNormBlock> {
    let s = &device.stream;
    let tag = case["tag"].as_str().unwrap();
    let mixer = if w.values.contains_key("linear_attn.in_proj_qkv.weight") {
        let config = serde_json::from_str(include_str!(
            "../../../../../../../tests/data/clover_config.json"
        ))?;
        let spec = crate::model_spec::ModelSpec::clover(
            &config,
            &serde_json::json!({"eos_token_id":248044}),
        )?;
        let state = s.clone_htod(&transpose_state(
            &fixture.values(&format!("{tag}.cache.ssm"))?,
        ))?;
        let history = s.clone_htod(&fixture.values(&format!("{tag}.cache.conv"))?)?;
        let m = |suffix: &str| w.matrix(s, &format!("linear_attn.{suffix}"));
        let v = |suffix: &str| w.vector(s, &format!("linear_attn.{suffix}"));
        BlockMixer::Gdn(Box::new(GdnBlockMixer::prepare(
            device,
            blas,
            32,
            GdnBlockWeights {
                spec: GdnSpec::from_model(&spec)?,
                qkv: m("in_proj_qkv.weight")?,
                a: m("in_proj_a.weight")?,
                b: m("in_proj_b.weight")?,
                z: m("in_proj_z.weight")?,
                output: m("out_proj.weight")?,
                conv: m("conv1d.weight")?,
                right: m("conv_right_weight")?,
                decay: [v("A_log")?, v("dt_bias")?],
                softmax: [
                    v("bd_softmax_logit_scale")?,
                    v("bd_softmax_history_bias")?,
                    v("bd_softmax_history_c")?,
                ],
                norm: v("norm.weight")?,
            },
            state,
            history,
        )?))
    } else {
        let prefix = case["prefix"].as_u64().unwrap() as usize;
        let cache = |name| -> Result<_> {
            let input = fixture.bf16(&format!("{tag}.cache.{name}"))?;
            let mut full = vec![bf16::from_f32(-97.0); 2 * 96 * 256];
            for h in 0..2 {
                full[h * 96 * 256..h * 96 * 256 + prefix * 256]
                    .copy_from_slice(&input[h * prefix * 256..(h + 1) * prefix * 256]);
            }
            Ok(s.clone_htod(&full)?)
        };
        let m = |suffix: &str| w.matrix(s, &format!("self_attn.{suffix}.weight"));
        BlockMixer::Attention(Box::new(AttentionBlockMixer::prepare(
            device,
            blas,
            32,
            AttentionBlockWeights {
                q_gate: m("q_proj")?,
                k: m("k_proj")?,
                v: m("v_proj")?,
                output: m("o_proj")?,
                q_norm: w.vector(s, "self_attn.q_norm.weight")?,
                k_norm: w.vector(s, "self_attn.k_norm.weight")?,
                table: dense(table, s, 96, 64)?,
                heads: 16,
                kv_heads: 2,
                dim: 256,
            },
            cache("key")?,
            cache("value")?,
        )?))
    };
    PreNormBlock::prepare(
        device,
        32,
        [
            w.vector(s, "input_layernorm.weight")?,
            w.vector(s, "post_attention_layernorm.weight")?,
        ],
        mixer,
        1e-6,
        case["prefix"].as_u64().unwrap() as u32,
    )
}

fn score(
    fixture: &CloverMoeFixture,
    case: &serde_json::Value,
    name: &str,
    values: &[f32],
) -> Result<bool> {
    let tag = case["tag"].as_str().unwrap();
    let reference = fixture.values(&format!("{tag}.fp.{name}"))?;
    let (maximum, _) =
        crate::numerics::verify::max_abs_rmse(&format!("{tag}.{name}"), values, &reference)?;
    let (mut squared, mut norm) = (0.0f64, 0.0f64);
    for (&value, &expected) in values.iter().zip(&reference) {
        let delta = f64::from(value) - f64::from(expected);
        squared += delta * delta;
        norm += f64::from(expected).powi(2);
    }
    let relative = (squared / norm.max(1e-60)).sqrt();
    let bound = &case["bounds"][name];
    let pass = maximum
        <= bound["max_abs"]
            .as_f64()
            .context("Runner FAIL frozen max bound")?
        && relative
            <= bound["relative_l2"]
                .as_f64()
                .context("Runner FAIL frozen L2 bound")?;
    println!(
        "CLOVER_LAYER {} tag={tag} metric={name} max_abs={maximum:.9e} relative_l2={relative:.9e} bound={bound}",
        if pass { "PASS" } else { "DEFECT" }
    );
    if !pass {
        let narrow = fixture.values(&format!("{tag}.bf.{name}"))?;
        ensure!(
            narrow.len() == values.len(),
            "Runner FAIL narrow reference shape"
        );
        let index = values
            .iter()
            .zip(&reference)
            .enumerate()
            .max_by(|(_, (a, b)), (_, (c, d))| {
                (f64::from(**a) - f64::from(**b))
                    .abs()
                    .total_cmp(&(f64::from(**c) - f64::from(**d)).abs())
            })
            .context("Runner FAIL empty reference")?
            .0;
        println!(
            "CLOVER_LAYER_EXTREMUM tag={tag} metric={name} index={index} candidate={} bf16_reference={} fp32_reference={}",
            values[index], narrow[index], reference[index]
        );
    }
    Ok(pass)
}

fn full_layer(layer: usize) -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let fixture = CloverMoeFixture::open_named("layers.safetensors")?;
    ensure!(
        fixture.table["cross_device"].is_string(),
        "Runner FAIL layer thresholds lack cross-device qualification"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new_with_swiglu_rounding(&device.ctx, SwigluRounding::Once)?;
    let runtime =
        std::env::temp_dir().join(format!("flyingfish-clover-layer-{}", std::process::id()));
    let closure = std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
        false,
        "clover_layer_gate".into(),
    ));
    let blas = Blas::new(&device, &ops, &runtime, closure)?;
    let weights = LayerWeights::load(&device, &fixture, layer)?;
    let table = s.clone_htod(&rotary_table(&device.info.arch, &clover_test_rope()?, 96)?)?;
    let cases: Vec<_> = fixture.table["layer_cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["layer"] == layer)
        .collect();
    ensure!(cases.len() == 4, "Runner FAIL two-block layer cases");
    let mut block = layer_block(&device, &blas, &weights, &fixture, cases[0], &table)?;
    let mut moe = LayerMoe::new(&device, &fixture, cases[0])?;
    let mut defects = 0;
    for case in &cases {
        let tag = case["tag"].as_str().unwrap();
        let preview = case["preview"].as_bool().unwrap();
        let prefix = case["prefix"].as_u64().unwrap() as usize;
        ensure!(
            block.prefix as usize == prefix,
            "Runner FAIL native block prefix"
        );
        let before = cache_values(&block, s, prefix)?;
        let mut x = s.clone_htod(&fixture.bf16(&format!("{tag}.x"))?)?;
        block.run(
            &device,
            &blas,
            &ops,
            &mut x,
            (32, preview),
            |input, output| moe.run(&device, &weights, input, output, preview),
        )?;
        for (name, buffer) in block
            .boundaries()
            .into_iter()
            .chain([("output", &x), ("route_logits", &moe.logits)])
        {
            let values: Vec<_> = s.clone_dtoh(buffer)?.iter().map(|v| v.to_f32()).collect();
            defects += usize::from(!score(&fixture, case, name, &values)?);
        }
        let after = cache_values(&block, s, prefix + 32)?;
        for (name, values) in &after {
            defects += usize::from(!score(&fixture, case, name, values)?);
        }
        if preview {
            let untouched =
                cache_values(&block, s, prefix)? == before && block.prefix as usize == prefix;
            defects += usize::from(!untouched);
            println!("CLOVER_LAYER_CACHE tag={tag} preview_committed_unchanged={untouched}");
        } else {
            defects += usize::from(block.prefix as usize != prefix + 32);
        }
        let ids = s.clone_dtoh(&moe.ids)?;
        let native_weights = s.clone_dtoh(&moe.weights)?;
        let expected = fixture.values(&format!("{tag}.bf.ids"))?;
        let changed = ids
            .iter()
            .zip(expected)
            .filter(|(a, b)| **a != *b as i32)
            .count();
        let unique: std::collections::BTreeSet<_> = ids.iter().copied().collect();
        println!(
            "CLOVER_LAYER_ROUTES tag={tag} ids_changed={changed} U={} zero_fillers={} reference_top8_gap={} reference_ties={}",
            unique.len(),
            native_weights.iter().filter(|&&w| w == 0.0).count(),
            case["route_gap_min"],
            case["route_ties"]
        );
    }
    let mut dropped = layer_block(&device, &blas, &weights, &fixture, cases[0], &table)?;
    dropped.prefix = 39;
    if let BlockMixer::Attention(m) = &mut dropped.mixer {
        for cache in [&mut m.k, &mut m.v] {
            for h in 0..2 {
                s.memset_zeros(&mut cache.slice_mut((h * 96 + 7) * 256..(h * 96 + 39) * 256))?;
            }
        }
    }
    let tag = cases[2]["tag"].as_str().unwrap();
    let mut x = s.clone_htod(&fixture.bf16(&format!("{tag}.x"))?)?;
    dropped.run(&device, &blas, &ops, &mut x, (32, true), |_, output| {
        Ok(s.memset_zeros(output)?)
    })?;
    println!("CLOVER_LAYER_CONTROL_BEGIN layer={layer} mutation=drop_first_commit");
    let control_state = cache_values(&dropped, s, 71)?;
    let mut control = false;
    for (name, values) in control_state {
        control |= !score(&fixture, cases[2], &name, &values)?;
    }
    println!("CLOVER_LAYER_CONTROL_END layer={layer} detected={control}");
    defects += usize::from(!control);
    println!(
        "CLOVER_LAYER {} layer={layer} cases=4 carried_blocks=2 cache_drop_control={control} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    if runtime.exists() {
        std::fs::remove_dir_all(runtime)?;
    }
    ensure!(defects == 0, "Clover full-layer defects={defects}");
    Ok(())
}

#[test]
#[ignore = "GPU window; frozen full-layer Clover reference required"]
fn clover_gdn_full_layer_gpu() -> Result<()> {
    for layer in [0, 3] {
        full_layer(layer)?;
    }
    Ok(())
}

fn restore_full_cache(
    block: &mut PreNormBlock,
    s: &Arc<CudaStream>,
    values: &BTreeMap<String, Vec<f32>>,
) -> Result<()> {
    let read = |name: &str| values.get(name).context("Runner FAIL cache tensor missing");
    match &mut block.mixer {
        BlockMixer::Gdn(m) => {
            s.memcpy_htod(&transpose_state(read("state_ssm")?), &mut m.state)?;
            s.memcpy_htod(read("state_conv")?, &mut m.history)?;
        }
        BlockMixer::Attention(m) => {
            let heads = m.kv_heads as usize;
            let dim = m.dim as usize;
            let capacity = m.k.len() / (heads * dim);
            for (name, buffer) in [("state_key", &mut m.k), ("state_value", &mut m.v)] {
                let source = read(name)?;
                ensure!(
                    source.len().is_multiple_of(heads * dim),
                    "Runner FAIL cache geometry"
                );
                let width = source.len() / heads;
                ensure!(width <= capacity * dim, "Runner FAIL cache capacity");
                for head in 0..heads {
                    let begin = head * capacity * dim;
                    let words: Vec<_> = source[head * width..(head + 1) * width]
                        .iter()
                        .copied()
                        .map(bf16::from_f32)
                        .collect();
                    s.memcpy_htod(&words, &mut buffer.slice_mut(begin..begin + width))?;
                }
            }
        }
    }
    Ok(())
}

fn track_full(
    fixture: &CloverMoeFixture,
    case: &serde_json::Value,
    name: &str,
    actual: &[f32],
    scored: bool,
) -> Result<bool> {
    let tag = case["tag"].as_str().context("Runner FAIL tracking tag")?;
    for arm in ["bf", "fp"] {
        let reference = fixture.values(&format!("{tag}.{arm}.{name}"))?;
        let (maximum, _) = crate::numerics::verify::max_abs_rmse(
            &format!("{tag}.{arm}.{name}"),
            actual,
            &reference,
        )?;
        let (mut squared, mut norm) = (0.0f64, 0.0f64);
        for (&a, &b) in actual.iter().zip(&reference) {
            let delta = f64::from(a) - f64::from(b);
            squared += delta * delta;
            norm += f64::from(b).powi(2);
        }
        println!(
            "CLOVER_FULL_TRACK tag={tag} metric={name} reference={arm} max_abs={maximum:.9e} relative_l2={:.9e}",
            (squared / norm.max(1e-60)).sqrt()
        );
    }
    if scored && fixture.table["acceptance"] == "frozen_union_r2" {
        score(fixture, case, name, actual)
    } else {
        Ok(true)
    }
}

// 2026-10-31 17:33:15Z: native logits witness exact oracle IDs; weight pairs retain shared IDs.
fn paired_weight_ids(actual: &[i32], reference: &[i32], logits: &[f32]) -> Option<Vec<(i32, i32)>> {
    if actual.is_empty()
        || actual.len() != reference.len()
        || actual
            .iter()
            .chain(reference)
            .any(|&id| id < 0 || !logits.get(id as usize).is_some_and(|v| v.is_finite()))
    {
        return None;
    }
    let mut actual = actual.to_vec();
    let mut reference = reference.to_vec();
    actual.sort_unstable();
    reference.sort_unstable();
    if actual
        .windows(2)
        .chain(reference.windows(2))
        .any(|v| v[0] == v[1])
    {
        return None;
    }
    let mut pairs: Vec<_> = actual
        .iter()
        .filter(|id| reference.contains(id))
        .map(|&id| (id, id))
        .collect();
    let mut native_only: Vec<_> = actual
        .iter()
        .filter(|id| !reference.contains(id))
        .copied()
        .collect();
    let mut reference_only: Vec<_> = reference
        .iter()
        .filter(|id| !actual.contains(id))
        .copied()
        .collect();
    let order = |a: &i32, b: &i32| {
        logits[*a as usize]
            .total_cmp(&logits[*b as usize])
            .then(a.cmp(b))
    };
    native_only.sort_by(order);
    reference_only.sort_by(order);
    for (a, b) in native_only.into_iter().zip(reference_only) {
        pairs.push((a, b));
    }
    Some(pairs)
}

// 2026-10-31: accumulated routes are diagnostics; matched-input weights use paired expert identities.
fn score_full_routes(
    moe: &BlockMoe,
    s: &Arc<CudaStream>,
    fixture: &CloverMoeFixture,
    case: &serde_json::Value,
) -> Result<bool> {
    let tag = case["tag"]
        .as_str()
        .context("Runner FAIL route score tag")?;
    let ids = s.clone_dtoh(&moe.ids)?;
    let weights = s.clone_dtoh(&moe.weights)?;
    let reference_ids = fixture.values(&format!("{tag}.bf.ids"))?;
    let reference_weights = fixture.values(&format!("{tag}.bf.weights"))?;
    let logits = fixture.values(&format!("{tag}.bf.route_logits"))?;
    let native_logits = s.clone_dtoh(&moe.logits)?;
    let allowed = s.clone_dtoh(&moe._allowed)?;
    ensure!(
        ids.len() == 32 * 8
            && weights.len() == ids.len()
            && reference_ids.len() == ids.len()
            && reference_weights.len() == ids.len()
            && logits.len() == 32 * 256
            && native_logits.len() == logits.len()
            && allowed.len() == 256
            && allowed.iter().all(|&v| v <= 1),
        "Runner FAIL matched route shape"
    );
    let margin_bound = case["bounds"]["route_logits"]["max_abs"]
        .as_f64()
        .context("Runner FAIL router bound")?;
    let bound = &case["bounds"]["weights"];
    let (logit_error, _) = crate::numerics::verify::max_abs_rmse(
        &format!("{tag}.route_logits"),
        &native_logits,
        &logits,
    )?;
    let (mut maximum, mut squared, mut norm) = (0.0f64, 0.0f64, 0.0f64);
    let (mut id_bad, mut tie_exempt, mut changed) = (0, 0, 0);
    for row in 0..32 {
        let mut ranking = logits[row * 256..(row + 1) * 256].to_vec();
        ranking.sort_by(|a, b| b.total_cmp(a));
        let gap = f64::from(ranking[7]) - f64::from(ranking[8]);
        let exempt = gap < margin_bound;
        tie_exempt += usize::from(exempt);
        let mut actual = [0.0f64; 256];
        let mut expected = [0.0f64; 256];
        let mut selected = Vec::with_capacity(8);
        let mut reference_selected = Vec::with_capacity(8);
        for slot in row * 8..(row + 1) * 8 {
            ensure!(
                (0..256).contains(&ids[slot])
                    && (0.0..256.0).contains(&reference_ids[slot])
                    && weights[slot].is_finite()
                    && reference_weights[slot].is_finite(),
                "Runner FAIL matched route values"
            );
            let differs = ids[slot] != reference_ids[slot] as i32;
            changed += usize::from(differs);
            selected.push(ids[slot]);
            reference_selected.push(reference_ids[slot] as i32);
            actual[ids[slot] as usize] = f64::from(weights[slot]);
            expected[reference_ids[slot] as usize] = f64::from(reference_weights[slot]);
        }
        let row_logits = &logits[row * 256..(row + 1) * 256];
        let Some(pairs) = paired_weight_ids(&selected, &reference_selected, row_logits) else {
            id_bad += 1;
            println!(
                "CLOVER_FULL_ROUTE_SET_DEFECT tag={tag} row={row} native={selected:?} reference={reference_selected:?} margin={gap} native_weights={:?} reference_weights={:?}",
                &weights[row * 8..(row + 1) * 8],
                &reference_weights[row * 8..(row + 1) * 8]
            );
            continue;
        };
        for (native, reference) in pairs {
            let (a, b) = (actual[native as usize], expected[reference as usize]);
            ensure!(
                a.is_finite() && b.is_finite(),
                "Runner FAIL {tag}.weights: non-finite native[{native}]={a} reference[{reference}]={b}"
            );
            if native != reference {
                let difference = f64::from(row_logits[reference as usize])
                    - f64::from(row_logits[native as usize]);
                println!(
                    "CLOVER_FULL_ROUTE_PAIR tag={tag} row={row} native_only={native} reference_only={reference} native_weight={a:.9e} reference_weight={b:.9e} reference_logit_difference={difference:.9e} id_acceptance=oracle_witness"
                );
            }
            maximum = maximum.max((a - b).abs());
            squared += (a - b).powi(2);
            norm += b * b;
        }
    }
    let relative = (squared / norm.max(1e-60)).sqrt();
    let pass = id_bad == 0
        && logit_error <= margin_bound
        && maximum
            <= bound["max_abs"]
                .as_f64()
                .context("Runner FAIL route max bound")?
        && relative
            <= bound["relative_l2"]
                .as_f64()
                .context("Runner FAIL route L2 bound")?;
    let frozen = fixture.table["acceptance"] == "frozen_union_r2";
    let verdict = if !frozen {
        "TRACK"
    } else if pass {
        "PASS"
    } else {
        "DEFECT"
    };
    println!(
        "CLOVER_FULL_MATCHED_ROUTE_WEIGHTS {verdict} tag={tag} invalid_id_rows={id_bad} changed_slots={changed} raw_margin_rows={tie_exempt} logit_max_abs={logit_error:.9e} logit_bound={margin_bound} weights_id_aligned=true substitutions_paired_by_reference_logits=true max_abs={maximum:.9e} relative_l2={relative:.9e} bound={bound} id_acceptance=pending_oracle_witness"
    );
    Ok(!frozen || pass)
}

fn localize_full_layer(
    model: &mut BlockForward,
    device: &Device,
    fixture: &CloverMoeFixture,
    case: &serde_json::Value,
) -> Result<bool> {
    let layer = case["layer"].as_u64().context("Runner FAIL layer index")? as usize;
    let phase = case["phase"].as_str().context("Runner FAIL phase")?;
    let prefix = case["prefix"].as_u64().context("Runner FAIL prefix")? as u32;
    let preview = case["preview"].as_bool().context("Runner FAIL preview")?;
    let _ = case["tag"].as_str().context("Runner FAIL case tag")?;
    let s = &device.stream;
    let block = &mut model.layers[layer];
    let saved = cache_values(block, s, (prefix + 32) as usize)?;
    let saved_prefix = block.prefix;
    let reference_cache = saved
        .iter()
        .map(|(name, values)| {
            let data = if prefix == 0 {
                vec![0.0; values.len()]
            } else {
                fixture.values(&format!("prefill.layer{layer}.bf.{name}"))?
            };
            Ok((name.clone(), data))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    restore_full_cache(block, s, &reference_cache)?;
    block.prefix = prefix;
    let input_name = if layer == 0 {
        format!("{phase}.input")
    } else {
        format!("{phase}.layer{}.bf.output", layer - 1)
    };
    let mut input = s.clone_htod(&fixture.bf16(&input_name)?)?;
    block.run(
        device,
        &model.blas,
        &model.ops,
        &mut input,
        (32, preview),
        |x, y| {
            model.moe.run(
                device,
                &model.moe_weights[layer],
                &mut model.experts,
                layer as u32,
                (x, y),
                (32, preview),
            )
        },
    )?;
    let route_pass = score_full_routes(&model.moe, s, fixture, case)?;
    restore_full_cache(block, s, &saved)?;
    block.prefix = saved_prefix;
    ensure!(
        cache_values(block, s, (prefix + 32) as usize)? == saved,
        "Runner FAIL localization cache restoration"
    );
    Ok(route_pass)
}

#[test]
#[ignore = "GPU window; published weights and frozen full-model reference required"]
fn clover_full_model_tiers_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let fixture = CloverMoeFixture::open_named("full.safetensors")?;
    ensure!(
        fixture.table["consumed_keys"] == 813,
        "Runner FAIL incomplete model reference"
    );
    ensure!(
        fixture.table["allow_bf16_reduced_precision_reduction"] == false
            && matches!(
                fixture.table["acceptance"].as_str(),
                Some("reference_only" | "frozen_union_r2")
            ),
        "Runner FAIL full reference accumulation/acceptance contract"
    );
    let cases = fixture.table["full_cases"]
        .as_array()
        .context("Runner FAIL full cases missing")?;
    let heads = fixture.table["head_cases"]
        .as_array()
        .context("Runner FAIL head cases missing")?;
    ensure!(
        cases.len() == 120 && heads.len() == 3,
        "Runner FAIL full phase coverage"
    );
    let directory =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime =
        std::env::temp_dir().join(format!("flyingfish-clover-full-{}", std::process::id()));
    let device = Device::new(0)?;
    let s = &device.stream;
    let free_at_entry = super::super::load::PlanSense::free_bytes(&device)?;
    let mut model = BlockForward::load(
        &device,
        &directory,
        &runtime,
        4096,
        free_at_entry,
        Some(14 << 30),
    )?;
    model.experts.verify_tiers(s)?;
    let mut defects = 0usize;
    let mut cache_control = false;
    for (phase, prefix, preview) in [
        ("prefill", 0usize, false),
        ("preview", 32, true),
        ("commit", 32, false),
    ] {
        let tokens: Vec<u32> = fixture
            .values(&format!("{phase}.tokens"))?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let before = model
            .layers
            .iter()
            .map(|block| cache_values(block, s, prefix))
            .collect::<Result<Vec<_>>>()?;
        let mut totals = [0u64; 5];
        let mut localize = Vec::new();
        cudarc::driver::profiler_start()?;
        model.forward(&device, &tokens, preview, |index, block, moe, output| {
            let tag = format!("{phase}.layer{index}");
            let case = cases.iter().find(|case| case["tag"] == tag).context("Runner FAIL missing layer phase")?;
            for (name, buffer) in [("output", output), ("route_logits", &moe.logits)] {
                let values: Vec<_> = s.clone_dtoh(buffer)?.into_iter().map(|v| v.to_f32()).collect();
                defects += usize::from(!track_full(&fixture, case, name, &values, true)?);
            }
            let route_weights = s.clone_dtoh(&moe.weights)?;
            ensure!(route_weights.iter().all(|v| v.is_finite()), "Runner FAIL nonfinite accumulated weights");
            track_full(&fixture, case, "weights", &route_weights, false)?;
            let ids = s.clone_dtoh(&moe.ids)?;
            let expected = fixture.values(&format!("{tag}.bf.ids"))?;
            let changed = ids.iter().zip(expected).filter(|(a, b)| **a != *b as i32).count();
            let complete = s.clone_dtoh(&moe.done)?.iter().all(|&v| v == 1);
            defects += usize::from(!complete);
            println!("CLOVER_FULL_ROUTES tag={tag} ids_changed={changed} reference_top8_gap={} reference_ties={} complete={complete} U={} resident={} host_h2d_bytes={} disk_h2d_bytes={} cohorts={}", case["route_gap_min"], case["route_ties"], moe.counts[0], moe.counts[1], moe.counts[2], moe.counts[3], moe.counts[4]);
            for (name, values) in cache_values(block, s, prefix + 32)? {
                defects += usize::from(!track_full(&fixture, case, &name, &values, true)?);
            }
            let expected_prefix = if preview { prefix } else { prefix + 32 };
            let cache_ok = block.prefix as usize == expected_prefix
                && (!preview || cache_values(block, s, prefix)? == before[index]);
            defects += usize::from(!cache_ok);
            println!("CLOVER_FULL_CACHE tag={tag} prefix={} preview={preview} exact_committed_boundary={cache_ok}", block.prefix);
            for (total, count) in totals.iter_mut().zip(moe.counts) {
                *total += count;
            }
            localize.push(case);
            Ok(())
        })?;
        s.synchronize()?;
        cudarc::driver::profiler_stop()?;
        let case = heads
            .iter()
            .find(|case| case["phase"] == phase)
            .context("Runner FAIL missing head phase")?;
        let logits: Vec<_> = s
            .clone_dtoh(&model.logits)?
            .into_iter()
            .map(|v| v.to_f32())
            .collect();
        defects += usize::from(!track_full(&fixture, case, "output", &logits, true)?);
        println!(
            "CLOVER_FULL_COUNTS phase={phase} layers=40 U_sum={} resident_sum={} host_h2d_bytes={} disk_h2d_bytes={} cohorts={} route_d2h_bytes={}",
            totals[0],
            totals[1],
            totals[2],
            totals[3],
            totals[4],
            40 * 32 * 8 * 4
        );
        defects += usize::from(totals[1..4].contains(&0));
        if phase == "prefill" {
            let BlockMixer::Gdn(mixer) = &mut model.layers[0].mixer else {
                anyhow::bail!("Runner FAIL first mixer is not GDN");
            };
            let saved = s.clone_dtoh(&mixer.state)?;
            s.memset_zeros(&mut mixer.state)?;
            let case = cases
                .iter()
                .find(|case| case["tag"] == "prefill.layer0")
                .unwrap();
            let changed = cache_values(&model.layers[0], s, 32)?;
            println!("CLOVER_FULL_CONTROL_BEGIN mutation=drop_committed_ssm");
            cache_control = !score(&fixture, case, "state_ssm", &changed["state_ssm"])?;
            println!("CLOVER_FULL_CONTROL_END detected={cache_control}");
            let BlockMixer::Gdn(mixer) = &mut model.layers[0].mixer else {
                unreachable!()
            };
            s.memcpy_htod(&saved, &mut mixer.state)?;
            ensure!(
                s.clone_dtoh(&mixer.state)? == saved,
                "Runner FAIL control restoration"
            );
        }
        for case in localize {
            defects += usize::from(!localize_full_layer(&mut model, &device, &fixture, case)?);
        }
    }
    s.synchronize()?;
    drop(model);
    if runtime.exists() {
        std::fs::remove_dir_all(runtime)?;
    }
    defects += usize::from(!cache_control);
    println!(
        "CLOVER_FULL_NATIVE_RESULT {}",
        serde_json::json!({"layers":40,"phases":3,"native_defects":defects,
            "cache_control":cache_control,"acceptance":fixture.table["acceptance"],
            "route_ids":"pending_oracle_witness"})
    );
    println!(
        "CLOVER_FULL {} layers=40 phases=3 forced_storage_tiers=3 cache_control={cache_control} defects={defects}",
        if defects != 0 {
            "DEFECT"
        } else if fixture.table["acceptance"] == "reference_only" {
            "TRACK"
        } else {
            "PENDING_ROUTE_ORACLE"
        }
    );
    ensure!(defects == 0, "Clover full-model defects={defects}");
    Ok(())
}

#[test]
#[ignore = "GPU setup window; real Clover checkpoint headers required"]
fn clover_model_residency_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let path = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&path)?;
    let checkpoint = crate::format::checkpoint::MappedCheckpoint::open(&path)?;
    let manifest = checkpoint.manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
    let device = Device::new(0)?;
    let free_at_entry = super::super::load::PlanSense::free_bytes(&device)?;
    for capacity in [4096, spec.max_position] {
        let sense = super::super::load::PlanSense::sense(&device, free_at_entry, None)?;
        let plan = PreNormBlock::model_residency(&device, &spec, &manifest, capacity, &sense)?;
        let (free, _) = device.ctx.mem_get_info()?;
        let host = crate::backend::setup::host_memory(std::path::Path::new("/"))?;
        let slot = plan.experts.slot_bytes();
        let dense_device = plan.dense.resident_bytes as u64 + 2 * plan.dense.slot_bytes as u64;
        let device_bytes =
            plan.device_fixed_bytes + dense_device + u64::from(plan.experts.slots_total()) * slot;
        let host_bytes = plan.host_fixed_bytes
            + plan.dense.host_bytes as u64
            + u64::from(plan.experts.host_blocks + plan.experts.spare_blocks) * slot;
        let unique = plan.global_dense_bytes
            + plan.dense.resident_bytes as u64
            + plan.dense.host_bytes as u64
            + plan.dense.disk_bytes as u64
            + u64::from(plan.experts.slots_total() + plan.experts.host_blocks) * slot
            + plan.experts.disk_bytes;
        ensure!(
            device_bytes <= free as u64
                && host_bytes <= host
                && unique == manifest.resident_bytes as u64,
            "Runner FAIL model residency capacity/conservation"
        );
        ensure!(
            plan.experts.span_rows == 32 && plan.experts.wave_rows == 32,
            "block residency reduced full-block routing rows"
        );
        println!(
            "CLOVER_RESIDENCY PASS capacity={capacity} device_bytes={device_bytes} host_bytes={host_bytes} unique_bytes={unique} full_route_rows=32"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA sm75 hardware"]
fn gdn_block_mixer_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    device.finish_upload()?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let common = CommonOpsRef::new(&device.ctx)?;
    let runtime = crate::test_support::TempDir::new("ff-gdn-block-fault")?;
    let closure = std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
        false,
        "gdn_block_mixer_fp16_fault".into(),
    ));
    let blas = Blas::new(&device, &ops, runtime.path(), closure)?;
    let word = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
    let spec = GdnSpec {
        hk: 16,
        hv: 32,
        ..GdnSpec::q38()
    };
    let rows = 32u32;
    let hidden = 128u32;
    let channels = spec.conv_dim()? as usize;
    let width = (spec.hv * 128) as usize;
    let mut qkv_host = vec![word(0.0); channels * hidden as usize];
    qkv_host[1] = word(1.0);
    qkv_host[2048 * hidden as usize + 1] = word(1.0);
    qkv_host[4096 * hidden as usize] = word(1.0);
    let qkv_w = s.clone_htod(&qkv_host)?;
    let zero_gate_w = s.alloc_zeros::<bf16>(spec.hv as usize * hidden as usize)?;
    let mut z_host = vec![word(0.0); width * hidden as usize];
    z_host[2] = word(1.0);
    let z_w = s.clone_htod(&z_host)?;
    let mut out_host = vec![word(0.0); hidden as usize * width];
    out_host[0] = word(1.0);
    let out_w = s.clone_htod(&out_host)?;
    let mut conv_host = vec![bf16::ZERO; channels * 4];
    conv_host[4096 * 4 + 2] = bf16::from_f32(2.0);
    for c in 0..channels {
        conv_host[c * 4 + 3] = bf16::ONE;
    }
    let conv_w = s.clone_htod(&conv_host)?;
    let right_w = s.alloc_zeros::<bf16>(channels * 3)?;
    let a_log = s.clone_htod(&vec![bf16::from_f32(-10.0); spec.hv as usize])?;
    let dt_bias = s.alloc_zeros::<bf16>(spec.hv as usize)?;
    let softmax_one = s.clone_htod(&vec![bf16::ONE; spec.hv as usize])?;
    let norm_one = s.clone_htod(&[bf16::ONE; 128])?;
    let mut mixer = GdnBlockMixer::prepare(
        &device,
        &blas,
        rows,
        GdnBlockWeights {
            spec,
            qkv: dense(&qkv_w, s, channels as u32, hidden)?,
            a: dense(&zero_gate_w, s, spec.hv, hidden)?,
            b: dense(&zero_gate_w, s, spec.hv, hidden)?,
            z: dense(&z_w, s, width as u32, hidden)?,
            output: dense(&out_w, s, hidden, width as u32)?,
            conv: dense(&conv_w, s, channels as u32, 4)?,
            right: dense(&right_w, s, channels as u32, 3)?,
            decay: [
                view(&a_log, s, 0, [spec.hv], [1])?,
                view(&dt_bias, s, 0, [spec.hv], [1])?,
            ],
            softmax: [
                view(&softmax_one, s, 0, [spec.hv], [1])?,
                view(&softmax_one, s, 0, [spec.hv], [1])?,
                view(&softmax_one, s, 0, [spec.hv], [1])?,
            ],
            norm: view(&norm_one, s, 0, [128], [1])?,
        },
        s.alloc_zeros(spec.hv as usize * 128 * 128)?,
        s.alloc_zeros(channels * 3)?,
    )?;
    let (_, meta_words) = block_sequence_meta(rows, hidden)?;
    let meta = s.clone_htod(&meta_words)?;
    let domain = RowDomain {
        meta: SeqRef {
            ptr: meta.device_ptr(s).0,
        },
        row_base: 0,
        row_capacity: rows,
    };
    let mut input_buf = s.alloc_zeros::<bf16>(rows as usize * hidden as usize)?;
    let mut run_case = |mixer: &mut GdnBlockMixer,
                        hist_v: f32,
                        state_v: f32,
                        x0: f32,
                        x1: f32,
                        z_in: f32,
                        preview: bool,
                        graph: bool|
     -> Result<()> {
        s.memset_zeros(&mut mixer.history)?;
        s.memset_zeros(&mut mixer.state)?;
        if hist_v != 0.0 {
            s.memcpy_htod(
                &[hist_v],
                &mut mixer.history.slice_mut(4096 * 3 + 2..4096 * 3 + 3),
            )?;
        }
        if state_v != 0.0 {
            s.memcpy_htod(&[state_v], &mut mixer.state.slice_mut(0..1))?;
        }
        let mut x_host = vec![word(0.0); rows as usize * hidden as usize];
        for r in 0..rows as usize {
            x_host[r * hidden as usize] = word(x0);
            x_host[r * hidden as usize + 1] = word(x1);
            x_host[r * hidden as usize + 2] = word(z_in);
        }
        s.memcpy_htod(&x_host, &mut input_buf)?;
        let ctx = BlockContext {
            stream: s,
            blas: &blas,
            common: &common,
            ops: &ops,
            domain,
            eps: 1e-6,
        };
        let input = dense(&input_buf, s, rows, hidden)?;
        if graph {
            s.synchronize()?;
            crate::backend::gpu::testing::capture(s, || mixer.run(&ctx, input, preview))?
                .launch()?;
        } else {
            let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                device.info.arch.fp16_stored_half(),
                s,
            )?;
            mixer.run(&ctx, input, preview)?;
            batch.finish()?;
        }
        Ok(())
    };
    let mut failures = Vec::new();
    for preview in [true, false] {
        for graph in [false, true] {
            run_case(&mut mixer, 0.0, 0.0, 1.0, 1.0, 0.0, preview, graph)?;
            for (label, expected_msg, hist_v, state_v, x0, x1, z_in) in [
                (
                    "conv",
                    "GDN block conv FP16 output is non-finite or above 65504",
                    65000.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ),
                (
                    "core",
                    "GDN block core FP16 output is non-finite or above 65504",
                    0.0,
                    40_000_000.0,
                    0.0,
                    1.0,
                    0.0,
                ),
                (
                    "gated_norm",
                    "GDN block gated norm FP16 output is non-finite or above 65504",
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    32000.0,
                ),
            ] {
                match run_case(&mut mixer, hist_v, state_v, x0, x1, z_in, preview, graph) {
                    Ok(()) => failures.push(format!(
                        "{label} preview={preview} graph={graph}: overflow/nonfinite escaped"
                    )),
                    Err(err) => {
                        let msg = format!("{err:#}");
                        if !msg.contains(expected_msg) {
                            failures.push(format!(
                                "{label} preview={preview} graph={graph}: unexpected fault {msg}"
                            ));
                        }
                    }
                }
                run_case(&mut mixer, 0.0, 0.0, 1.0, 1.0, 0.0, preview, graph)?;
            }
        }
    }
    ensure!(
        failures.is_empty(),
        "GdnBlockMixer fault control defects:\n{}",
        failures.join("\n")
    );
    Ok(())
}
