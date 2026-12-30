//! Clover and DiffusionGemma canvas loading and policy validation.
use super::super::super::*;
#[cfg(test)]
use super::CloverCapture;
#[cfg(all(test, feature = "cuda"))]
use super::CloverPolicyStep;
use super::{
    CloverState, DISK_MARK, ExpertHost, GemmaState, HOST_MARK, Program, Runtime, STAGING_SLOTS,
};
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::moe::RouteOps;
use crate::backend::gpu::weights::DiffusionWeights;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::collections::VecDeque;

/// One dense linear of the canvas path: the weight's `[output, input]` extent, and whether the weight
/// is read in its stored order `[input, output]`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DenseLinear {
    pub output: usize,
    pub input: usize,
    pub stored: bool,
}

/// The dense linears of the canvas path beside the largest attention projection widths of the model.
pub(super) struct DenseLinears {
    pub linears: Vec<DenseLinear>,
    pub qkv_width: usize,
    pub q_width: usize,
    pub kv_width: usize,
}

impl DenseLinears {
    pub(super) fn read(spec: &crate::model_spec::ModelSpec) -> Result<Self> {
        let hidden = spec.hidden as usize;
        let vocab = spec.vocab as usize;
        let mut linears = Vec::new();
        let mut push = |output: usize, input: usize, stored: bool| {
            let linear = DenseLinear {
                output,
                input,
                stored,
            };
            if !linears.contains(&linear) {
                linears.push(linear);
            }
        };
        // Per-layer projection widths: sliding packs q|k|v, full packs q|k.
        let (mut qkv_width, mut q_width, mut kv_width) = (0usize, 0usize, 0usize);
        for layer in &spec.layers {
            let geometry = layer.geometry.context("layer geometry missing")?;
            let kvh = geometry.kv_heads.unwrap_or(spec.kv_heads) as usize;
            let width = geometry.head_dim as usize;
            let qkv = spec.q_heads as usize * width
                + kvh * width * (1 + usize::from(layer.sliding_window.is_some()));
            let intermediate = geometry.intermediate as usize;
            qkv_width = qkv_width.max(qkv);
            q_width = q_width.max(spec.q_heads as usize * width);
            kv_width = kv_width.max(kvh * width);
            push(qkv, hidden, false);
            push(hidden, spec.q_heads as usize * width, false);
            push(2 * intermediate, hidden, false);
            push(hidden, intermediate, false);
        }
        push(vocab, hidden, false);
        push(hidden, vocab, true);
        Ok(Self {
            linears,
            qkv_width,
            q_width,
            kv_width,
        })
    }
}

/// Binds a fixed Lt plan of every dense linear for every row count up to `canvas`.
pub(super) fn prepare_dense_linears(
    blas: &Blas,
    spec: &crate::model_spec::ModelSpec,
    canvas: usize,
) -> Result<()> {
    for linear in &DenseLinears::read(spec)?.linears {
        for rows in 1..=canvas {
            let (rows, output, input) = (rows as u32, linear.output as u32, linear.input as u32);
            if linear.stored {
                blas.prepare_fixed_stored_weight(rows, output, input)?;
            } else {
                blas.prepare_fixed_b_ld(rows, output, input, input)?;
            }
        }
    }
    Ok(())
}

pub(super) fn check_diffusion_gemma_arch(
    arch: &crate::backend::setup::DeviceArchitecture,
) -> Result<()> {
    ensure!(
        !arch.fp16_stored_half(),
        "DiffusionGemma requires native BF16 (sm80+); {arch} uses FP16 half storage"
    );
    Ok(())
}

/// The live and the reserved bytes of the default memory pool at one point of a load, for the plan's account.
#[cfg(all(test, feature = "cuda"))]
#[derive(Clone, Copy)]
pub(super) struct PoolBytes {
    pub used: u64,
    pub reserved: u64,
}

#[cfg(all(test, feature = "cuda"))]
impl PoolBytes {
    pub fn read(device: &Device) -> Result<Self> {
        use cudarc::driver::sys::{self, CUmemPool_attribute as A};
        let mut pool = std::ptr::null_mut();
        let (mut used, mut reserved) = (0u64, 0u64);
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, device.ctx.cu_device()).result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut used as *mut u64).cast(),
            )
            .result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                A::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved as *mut u64).cast(),
            )
            .result()?;
        }
        Ok(Self { used, reserved })
    }
}

/// The device as a load senses it for its plan, after everything the load places before the plan.
#[derive(Clone, Copy)]
pub(super) struct PlanSense {
    /// Device bytes free at the sensing.
    pub free: u64,
    /// Device bytes in total.
    pub total: u64,
    /// Device bytes the load placed before the sensing.
    pub placed: u64,
    /// Device bytes the tiers may take: the free bytes, or a declared budget with the placed bytes
    /// counted against it.
    pub budget: u64,
    /// The memory pool's counters at the sensing.
    #[cfg(all(test, feature = "cuda"))]
    pub pool: PoolBytes,
}

impl PlanSense {
    /// Device bytes free once everything the load enqueued so far has run.
    pub fn free_bytes(device: &Device) -> Result<u64> {
        device.upload.synchronize()?;
        device.stream.synchronize()?;
        let (free, _) = device.ctx.mem_get_info()?;
        Ok(free as u64)
    }

    /// `free_at_entry` are the device bytes free when the load began and `declared_bytes` the budget
    /// its settings declare.
    pub fn sense(device: &Device, free_at_entry: u64, declared_bytes: Option<u64>) -> Result<Self> {
        let free = Self::free_bytes(device)?;
        let (_, total) = device.ctx.mem_get_info()?;
        let placed = free_at_entry.saturating_sub(free);
        let budget = declared_bytes
            .map_or(free, |bytes| bytes.saturating_sub(placed))
            .min(free);
        Ok(Self {
            free,
            total: total as u64,
            placed,
            budget,
            #[cfg(all(test, feature = "cuda"))]
            pool: PoolBytes::read(device)?,
        })
    }

    /// The plan's device bytes: those sensed before it and the expert slots and staging slots it
    /// assigned.
    pub fn counted(self, residency: &crate::experts::plan::BlockResidency) -> Result<u64> {
        self.placed
            .checked_add(residency.experts.tier_bytes())
            .context("canvas plan device bytes overflow")
    }
}

#[cfg(feature = "cuda")]
fn pinned_plan(
    device: &Device,
    spec: &crate::model_spec::ModelSpec,
    manifest: &crate::format::checkpoint::TensorManifest,
    resources: crate::experts::plan::BlockResources,
    base: &crate::experts::plan::BlockResidency,
) -> Result<Option<(crate::experts::plan::BlockResidency, u64)>> {
    use crate::experts::plan::{BlockResidency, BlockResources};
    let experts = &base.experts;
    if device.info.arch != crate::backend::setup::DeviceArchitecture::Cuda(89)
        || experts.host_blocks == 0
        || experts.disk_bytes != 0
    {
        return Ok(None);
    }
    let page = device.allocation_granularity()?;
    let unified = device.unified_pool()?;
    let segment = crate::backend::gpu::ops::sparse::pool_segment(device)? as u64;
    let slot = experts.slot_bytes();
    let staging = u64::from(experts.prefill_staging_slots) * slot;
    let down = staging / 3;
    let staging_reserved = ((2 * down).div_ceil(segment) + down.div_ceil(segment)) * segment;
    let minimum = u64::from(base.minimum_cohort) * experts.slots_per_layer.len() as u64;
    let cost = |blocks: u32| {
        let bytes = (u64::from(blocks) * slot) as usize;
        crate::generate::prefill::pinned_mapping_bytes(1, bytes, page, unified) as u64
    };
    let mut registration = cost(experts.host_blocks);
    loop {
        let free = resources
            .device_free_bytes
            .saturating_sub(registration + staging_reserved);
        let budget = free / segment * segment + staging;
        if budget < minimum * slot + staging {
            return Ok(None);
        }
        let plan = BlockResidency::new(
            spec,
            manifest,
            BlockResources {
                device_free_bytes: budget,
                ..resources
            },
        )?;
        if plan.experts.disk_bytes != 0
            || plan.dense.host_bytes != 0
            || plan.dense.disk_bytes != 0
            || plan.experts.prefill_staging_slots != experts.prefill_staging_slots
        {
            return Ok(None);
        }
        // Every displaced slot adds one registered block.
        let needed = cost(plan.experts.host_blocks);
        if needed <= registration {
            return Ok(Some((plan, registration)));
        }
        registration = needed;
    }
}

/// The linear-algebra setup of the canvas engine and the facts its constructor needs.
struct CanvasSetup {
    capacity: usize,
    started: std::time::Instant,
    runtime_dir: std::path::PathBuf,
    ops: crate::backend::gpu::ops::common::Ops,
    closure: std::rc::Rc<crate::backend::gpu::calibrate::closure::Closure>,
    blas: Blas,
}

impl CanvasSetup {
    fn new(
        device: &Device,
        model_spec: &crate::model_spec::ModelSpec,
        canvas: usize,
        capacity: usize,
        started: std::time::Instant,
        runtime_dir: std::path::PathBuf,
    ) -> Result<Self> {
        let ops = crate::backend::gpu::ops::common::Ops::new_with_swiglu_rounding(
            &device.ctx,
            model_spec.swiglu_rounding(),
        )?;
        let closure = std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "Canvas setup".into(),
        ));
        #[cfg(feature = "cuda")]
        let mut blas = Blas::new(device, &ops, &runtime_dir, closure.clone())?;
        #[cfg(feature = "rocm")]
        let mut blas = {
            let mut blas = Blas::new(device.stream.clone())?;
            blas.set_runtime(&runtime_dir);
            blas
        };
        blas.bind_invariant(&device.ctx, 1)?;
        if model_spec.architecture != crate::model_spec::Architecture::Clover {
            prepare_dense_linears(&blas, model_spec, canvas)?;
        }
        Ok(Self {
            capacity,
            started,
            runtime_dir,
            ops,
            closure,
            blas,
        })
    }
}

impl Engine {
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn validate_canvas_reference(
        &mut self,
        reference: &std::path::Path,
    ) -> Result<usize> {
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference.join("FROZEN.json"))?)?;
        let data = std::fs::read(reference.join("inputs.safetensors"))?;
        let inputs = safetensors::SafeTensors::deserialize(&data)?;
        let integers = |name: &str| -> Result<Vec<i32>> {
            let value = inputs.tensor(name)?;
            ensure!(
                value.dtype() == safetensors::Dtype::I32,
                "Runner FAIL canonical input dtype"
            );
            Ok(value
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_le_bytes(*v))
                .collect())
        };
        let mut defects = 0;
        for case in frozen["cases"]
            .as_array()
            .context("Runner FAIL canonical cases")?
        {
            self.reset()?;
            self.generation_request(case["maximum"].as_u64().unwrap() as usize, false, false)?;
            let rows = case["prompt"].as_array().unwrap().len() % 32;
            let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
            let Program::Clover(state) = &mut runtime.program else {
                anyhow::bail!("Runner FAIL canonical payload");
            };
            state
                .forward
                .prepare_causal_rows(&self.device, if rows == 0 { 32 } else { rows as u32 })?;
            for call in frozen["calls"]
                .as_array()
                .context("Runner FAIL canonical calls")?
                .iter()
                .filter(|call| call["case"] == case["tag"])
            {
                let key = call["key"].as_str().unwrap();
                let tokens = integers(&format!("{key}.tokens"))?;
                if call["preview"] == false {
                    let tokens: Vec<_> = tokens.into_iter().map(|id| id as u32).collect();
                    for chunk in tokens.chunks(32) {
                        self.diffusion_encoder_chunk(chunk)?;
                    }
                } else {
                    let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
                    runtime.produced = call["length"].as_u64().unwrap() as usize;
                    let Program::Clover(state) = &mut runtime.program else {
                        unreachable!();
                    };
                    self.device
                        .stream
                        .memcpy_htod(&tokens, &mut state.sampler.block)?;
                    self.canvas_forward()?;
                    self.capture_clover("raw", None)?;
                }
            }
            let runtime = self.diffusion.as_ref().context("canvas runtime missing")?;
            let Program::Clover(state) = &runtime.program else {
                unreachable!();
            };
            let capture = state
                .capture
                .as_ref()
                .context("Runner FAIL canonical capture missing")?;
            defects += capture.defects.len() + usize::from(!capture.control);
            std::fs::write(
                capture.directory().join("result.json"),
                serde_json::to_vec_pretty(&serde_json::json!({
                "mode":"canonical","case":case["tag"],"prompt":case["prompt"],"position":self.position}))?,
            )?;
            println!(
                "CLOVER_GENERATION_CANONICAL case={} calls={} cache_defects={} control={}",
                case["tag"],
                capture.calls.len(),
                capture.defects.len(),
                capture.control
            );
        }
        defects += self.validate_clover_policy()?;
        let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
        let saved = (
            runtime.prefix,
            runtime.terminal,
            std::mem::take(&mut runtime.pending),
        );
        runtime.prefix = self.capacity;
        runtime.terminal = false;
        runtime.pending.extend([17, 19]);
        let first = self.decode_diffusion(false);
        let second = self.decode_diffusion(false);
        let exhausted = self.decode_diffusion(false);
        let valid =
            first.is_ok_and(|id| id == 17) && second.is_ok_and(|id| id == 19) && exhausted.is_err();
        let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
        (runtime.prefix, runtime.terminal, runtime.pending) = saved;
        defects += usize::from(!valid);
        println!(
            "CLOVER_CANVAS_QUEUE_BOUNDARY {} returned=2 exhausted_capacity_rejected={}",
            if valid { "PASS" } else { "DEFECT" },
            exhausted.is_err()
        );
        Ok(defects)
    }

    #[cfg(all(test, feature = "cuda"))]
    fn validate_clover_policy(&mut self) -> Result<usize> {
        use crate::backend::gpu::ops::sample::tests::expected_fill;
        use crate::backend::gpu::ops::sample::tests::histogram;
        use crate::backend::gpu::ops::sample::tests::integer_values;
        use crate::backend::gpu::ops::sample::tests::restore;
        let fixture = crate::backend::gpu::ops::moe::reference::CloverMoeFixture::open_named(
            "sampling.safetensors",
        )?;
        ensure!(
            fixture.table["bounds"]
                == serde_json::json!({"logit_bits":0,"ids":0,"pending":0,"counts":0,"returned":0}),
            "Runner FAIL fixed policy bounds"
        );
        let mut defects = 0;
        let raw = fixture.values("raw")?;
        for case in fixture.table["penalty_cases"]
            .as_array()
            .context("Runner FAIL penalty cases")?
        {
            self.reset()?;
            let tag = case["tag"].as_str().unwrap();
            let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
            let Program::Clover(state) = &mut runtime.program else {
                unreachable!();
            };
            restore(&mut state.sampler, &fixture, case, &serde_json::Value::Null)?;
            self.device.stream.memcpy_htod(&raw, &mut state.logits)?;
            self.canvas_sample(1)?;
            let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
            let Program::Clover(state) = &mut runtime.program else {
                unreachable!();
            };
            let mut expected = raw.clone();
            for (index, value) in integer_values(&fixture, &format!("{tag}.patch_ids"))?
                .into_iter()
                .zip(fixture.values(&format!("{tag}.patch_values"))?)
            {
                expected[index as usize] = value;
            }
            let (block, pending) = expected_fill(&fixture, tag)?;
            let s = &self.device.stream;
            let valid = s
                .clone_dtoh(&state.logits)?
                .iter()
                .map(|v| v.to_bits())
                .eq(expected.iter().map(|v| v.to_bits()))
                && s.clone_dtoh(&state.sampler.picks)?
                    == integer_values(&fixture, &format!("{tag}.picks"))?
                && s.clone_dtoh(&state.sampler.block)? == block
                && s.clone_dtoh(&state.sampler.pending)? == pending
                && s.clone_dtoh(&state.sampler.counts)?
                    == histogram(
                        &fixture,
                        &format!("{tag}.counts"),
                        self.model_spec.vocab as usize,
                    )?;
            defects += usize::from(!valid);
            println!(
                "CLOVER_DRIVER_PENALTY {} tag={tag} logit_bits_exact={valid}",
                if valid { "PASS" } else { "DEFECT" }
            );
        }
        for case in fixture.table["policy_cases"]
            .as_array()
            .context("Runner FAIL policy cases")?
        {
            self.reset()?;
            let tag = case["tag"].as_str().unwrap();
            let maximum = case["maximum"].as_u64().unwrap() as usize;
            self.generation_request(maximum, false, false)?;
            let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
            let Program::Clover(state) = &mut runtime.program else {
                unreachable!();
            };
            state.forward.prepare_causal_rows(&self.device, 3)?;
            let literal_mask =
                self.device
                    .stream
                    .clone_dtoh(&state.sampler.block.slice(..1))?[0] as u32;
            self.diffusion_encoder_chunk(&[literal_mask, 17, 17])?;
            let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
            let Program::Clover(state) = &mut runtime.program else {
                unreachable!();
            };
            let capture = state.capture.take();
            let mut steps = VecDeque::new();
            for event in case["events"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|event| event["kind"] == "fill")
            {
                let key = event["key"].as_str().unwrap();
                steps.push_back(CloverPolicyStep {
                    picks: integer_values(&fixture, &format!("{key}.picks"))?,
                    confidence: fixture.values(&format!("{key}.confidence"))?,
                    block: integer_values(&fixture, &format!("{key}.block"))?,
                    pending: integer_values(&fixture, &format!("{key}.pending"))?
                        .into_iter()
                        .map(|v| v as u8)
                        .collect(),
                });
            }
            state.policy = Some(steps);
            let mut returned = Vec::new();
            let result: Result<()> = (|| {
                loop {
                    self.canvas_step_forced(None, None)?;
                    let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
                    returned.extend(runtime.pending.drain(..));
                    if runtime.terminal {
                        break;
                    }
                }
                Ok(())
            })();
            let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
            let Program::Clover(state) = &mut runtime.program else {
                unreachable!();
            };
            state.capture = capture;
            let exhausted = state.policy.take().unwrap().is_empty();
            let last = case["events"].as_array().unwrap().last().unwrap();
            let counts = histogram(
                &fixture,
                &format!("{}.counts", last["key"].as_str().unwrap()),
                self.model_spec.vocab as usize,
            )?;
            let expected: Vec<_> = integer_values(&fixture, &format!("{tag}.returned"))?
                .into_iter()
                .map(|v| v as u32)
                .collect();
            let valid = result.is_ok()
                && exhausted
                && returned == expected
                && self.device.stream.clone_dtoh(&state.sampler.counts)? == counts
                && self.position == 3 + 32 * (maximum.div_ceil(32) - 1);
            defects += usize::from(!valid);
            println!(
                "CLOVER_DRIVER_POLICY {} tag={tag} returned={} position={} error={:?}",
                if valid { "PASS" } else { "DEFECT" },
                returned.len(),
                self.position,
                result.err()
            );
        }
        Ok(defects)
    }

    #[cfg(test)]
    pub(super) fn capture_clover(&mut self, phase: &str, host: Option<&[u32]>) -> Result<()> {
        use safetensors::Dtype;
        let runtime = self.diffusion.as_mut().context("canvas runtime missing")?;
        let Program::Clover(state) = &mut runtime.program else {
            return Ok(());
        };
        let Some(capture) = &mut state.capture else {
            return Ok(());
        };
        let s = &self.device.stream;
        let bytes = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let integers = |values: &[i32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        match phase {
            "causal" => {
                let tokens: Vec<i32> = match host {
                    Some(ids) => ids.iter().map(|&v| v as i32).collect(),
                    None => s.clone_dtoh(&state.sampler.block)?,
                };
                let rows = tokens.len();
                let image = state.forward.committed_image(&self.device)?;
                capture.committed = image
                    .iter()
                    .map(|cache| {
                        cache
                            .iter()
                            .map(|(name, values)| {
                                (name.clone(), values.iter().map(|v| v.to_bits()).collect())
                            })
                            .collect()
                    })
                    .collect();
                let mut tensors = vec![(
                    "tokens".to_owned(),
                    vec![1, rows],
                    integers(&tokens),
                    Dtype::I32,
                )];
                for (index, cache) in image.iter().enumerate() {
                    for (name, values) in cache {
                        ensure!(
                            values.iter().all(|v| v.is_finite()),
                            "Runner FAIL nonfinite Clover cache"
                        );
                        let (name, shape) = match name.as_str() {
                            "state_ssm" => ("ssm", vec![1, 32, 128, 128]),
                            "state_conv" => ("conv", vec![1, 8192, 3]),
                            "state_key" => ("key", vec![1, 2, runtime.prefix, 256]),
                            "state_value" => ("value", vec![1, 2, runtime.prefix, 256]),
                            _ => anyhow::bail!("Runner FAIL unknown Clover cache field"),
                        };
                        tensors.push((
                            format!("cache.layer{index}.{name}"),
                            shape,
                            bytes(values),
                            Dtype::F32,
                        ));
                    }
                }
                let key = format!("call{:04}", capture.calls.len());
                capture.save(
                    &format!("{key}.safetensors"),
                    tensors.iter().map(|(n, shape, data, dtype)| {
                        (n.as_str(), shape.clone(), data.clone(), *dtype)
                    }),
                )?;
                capture
                    .calls
                    .push(serde_json::json!({"key":key,"preview":false,
                    "prefix":runtime.prefix - rows,"rows":rows,"tier_counts":state.forward.counts}));
            }
            "raw" => {
                let image = state.forward.committed_image(&self.device)?;
                let image: Vec<std::collections::BTreeMap<String, Vec<u32>>> = image
                    .iter()
                    .map(|cache| {
                        cache
                            .iter()
                            .map(|(name, values)| {
                                (name.clone(), values.iter().map(|v| v.to_bits()).collect())
                            })
                            .collect()
                    })
                    .collect();
                let unchanged = image == capture.committed;
                if !unchanged {
                    capture
                        .defects
                        .push("preview changed committed state".into());
                }
                if !capture.control_attempted {
                    capture.control_attempted = true;
                    capture.control = state.forward.preview_commit_control(&self.device)?;
                    if !capture.control {
                        capture
                            .defects
                            .push("preview commit control escaped".into());
                    }
                }
                let key = format!("call{:04}", capture.calls.len());
                let tokens = s.clone_dtoh(&state.sampler.block)?;
                let logits = s.clone_dtoh(&state.forward.logits)?;
                let upcast = s.clone_dtoh(&state.logits)?;
                ensure!(
                    crate::format::tensors::bf16_finite(&logits)
                        && upcast.iter().all(|v| v.is_finite()),
                    "Runner FAIL nonfinite Clover logits"
                );
                let upcast_exact = upcast
                    .iter()
                    .zip(&logits)
                    .all(|(a, b)| a.to_bits() == b.to_f32().to_bits());
                if !upcast_exact {
                    capture.defects.push("BF16 upcast differs".into());
                }
                capture.save(
                    &format!("{key}.safetensors"),
                    [
                        ("tokens", vec![1, 32], integers(&tokens), Dtype::I32),
                        (
                            "logits",
                            vec![32, self.model_spec.vocab as usize],
                            logits.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            Dtype::BF16,
                        ),
                    ],
                )?;
                capture.calls.push(
                    serde_json::json!({"key":key,"preview":true,"prefix":runtime.prefix,"rows":32,
                    "length":runtime.produced,"committed_unchanged":unchanged,"tier_counts":state.forward.counts,"upcast_exact":upcast_exact}),
                );
            }
            "fill" => {
                let call = capture
                    .calls
                    .last()
                    .context("Runner FAIL fill without preview")?;
                let key = call["key"].as_str().context("Runner FAIL capture key")?;
                let picks = s.clone_dtoh(&state.sampler.picks)?;
                let probabilities = s.clone_dtoh(&state.sampler.probabilities)?;
                let confidence: Vec<_> = picks
                    .iter()
                    .enumerate()
                    .map(|(row, &id)| {
                        probabilities[row * self.model_spec.vocab as usize + id as usize]
                    })
                    .collect();
                let logits = s.clone_dtoh(&state.logits)?;
                let raw = s.clone_dtoh(&state.forward.logits)?;
                let mut indices = Vec::new();
                let mut values = Vec::new();
                for (index, (&value, original)) in logits.iter().zip(raw).enumerate() {
                    if value.to_bits() != original.to_f32().to_bits() {
                        indices.push(i32::try_from(index)?);
                        values.push(value);
                    }
                }
                capture.save(
                    &format!("{key}.policy.safetensors"),
                    [
                        (
                            "penalty_indices",
                            vec![indices.len()],
                            integers(&indices),
                            Dtype::I32,
                        ),
                        (
                            "penalty_values",
                            vec![values.len()],
                            bytes(&values),
                            Dtype::F32,
                        ),
                        ("picks", vec![32], integers(&picks), Dtype::I32),
                        ("confidence", vec![32], bytes(&confidence), Dtype::F32),
                    ],
                )?;
                let block = s.clone_dtoh(&state.sampler.block)?;
                let pending: Vec<_> = s
                    .clone_dtoh(&state.sampler.pending)?
                    .into_iter()
                    .map(i32::from)
                    .collect();
                let counts = s.clone_dtoh(&state.sampler.counts)?;
                let control = s.clone_dtoh(&state.sampler.state)?;
                let count_bytes = counts.iter().flat_map(|v| v.to_le_bytes()).collect();
                capture.save(
                    &format!("{key}.fill.safetensors"),
                    [
                        ("block", vec![1, 32], integers(&block), Dtype::I32),
                        ("pending", vec![1, 32], integers(&pending), Dtype::I32),
                        ("counts", vec![counts.len()], count_bytes, Dtype::U32),
                    ],
                )?;
                capture.calls.last_mut().unwrap()["state"] = serde_json::json!(control);
            }
            "commit" => {
                let control = s.clone_dtoh(&state.sampler.state)?;
                let returned = s.clone_dtoh(&state.sampler.block.slice(..control[1] as usize))?;
                let call = capture
                    .calls
                    .last_mut()
                    .context("Runner FAIL commit without preview")?;
                call["commit"] = serde_json::json!({"state":control,"returned":returned,
                    "produced":runtime.produced,"terminal":runtime.terminal});
            }
            _ => anyhow::bail!("Runner FAIL unknown Clover capture phase"),
        }
        capture.metadata()
    }

    pub(crate) fn generation_request(
        &mut self,
        count: usize,
        ignore_eos: bool,
        graph: bool,
    ) -> Result<()> {
        if self.diffusion.is_some() {
            ensure!(!graph, "canvas graph execution is not bound");
        }
        if let Some(runtime) = &mut self.diffusion
            && let Program::Clover(_) = &runtime.program
        {
            ensure!(
                count > 0 && count <= self.model_spec.max_position as usize,
                "Clover response limit outside model capacity"
            );
            ensure!(
                !ignore_eos,
                "Clover generation requires the published EOS policy"
            );
            ensure!(
                self.position == 0 && runtime.limit.is_none(),
                "Clover generation requires reset"
            );
            runtime.limit = Some(count);
            runtime.produced = 0;
            runtime.terminal = false;
            #[cfg(test)]
            if let Program::Clover(state) = &mut runtime.program
                && let Some(capture) = &mut state.capture
            {
                capture.request += 1;
                capture.calls.clear();
                capture.committed.clear();
                capture.control = false;
                capture.control_attempted = false;
                capture.defects.clear();
                std::fs::create_dir(capture.directory())?;
            }
        }
        if let Some(runtime) = &mut self.diffusion
            && let Program::Gemma(state) = &mut runtime.program
        {
            state.ignore_eos = ignore_eos;
            state.requested = count;
            // Necessary condition at request time (the prompt length is only
            // known at prefill, which carries the full extent check).
            let canvas = self.diffusion_canvas()?;
            let canvases = count.div_ceil(canvas);
            let span = canvases
                .checked_mul(canvas)
                .context("canvas extent overflow")?;
            ensure!(
                span <= self.capacity,
                "requested canvases exceed KV capacity {} ({} x {} canvas)",
                self.capacity,
                canvases,
                canvas
            );
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn load_clover(
        dir: &std::path::Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        mut settings: Settings,
        model_spec: crate::model_spec::ModelSpec,
    ) -> Result<Self> {
        let runtime_dir = settings
            .runtime_dir
            .take()
            .context("Clover setup requires Settings.runtime_dir")?;
        let started = std::time::Instant::now();
        ensure!(
            requested_chunk.is_none_or(|n| n == 32),
            "Clover causal chunk must be 32"
        );
        ensure!(
            capacity >= 32 && capacity <= model_spec.max_position as usize,
            "Clover capacity outside model bounds"
        );
        ensure!(
            settings.draft_model.is_none() && !settings.prefix_cache,
            "Clover draft and prefix-cache execution are not bound"
        );
        ensure!(
            settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "Clover KV storage requires BF16"
        );
        let device = Device::new(ordinal)?;
        let free_at_entry = PlanSense::free_bytes(&device)?;
        let work = super::Work::new(&device.stream, &model_spec, 1)?;
        let state = crate::backend::gpu::engine::mixer_state::StateStore::empty(capacity)?;
        let policy = crate::model_spec::BlockGeneration::read(dir)?;
        let sampler = crate::backend::gpu::ops::sample::BlockSampler::prepare(&device, policy)?;
        let logits = device.stream.alloc_zeros(32 * model_spec.vocab as usize)?;
        let upcast =
            cubin::module(&device.ctx, "vision_ops")?.load_function("vision_upcast_f32")?;
        let setup = CanvasSetup::new(
            &device,
            &model_spec,
            32,
            capacity,
            started,
            runtime_dir.clone(),
        )?;
        let forward = crate::backend::gpu::engine::models::diffusion::block::BlockForward::load(
            &device,
            dir,
            &runtime_dir,
            u32::try_from(capacity)?,
            free_at_entry,
            settings.device_budget_gib.map(|n| n << 30),
        )?;
        let runtime = Runtime {
            #[cfg(all(test, feature = "cuda"))]
            plan_device_bytes: forward.plan_device_bytes,
            #[cfg(all(test, feature = "cuda"))]
            free_after_plan: forward.free_after_plan,
            // The expert slots and their staging, one allocation.
            #[cfg(all(test, feature = "cuda"))]
            plan_allocation_bytes: forward.plan_allocation_bytes.clone(),
            #[cfg(all(test, feature = "cuda"))]
            pinned_host_bytes: forward.pinned_host_bytes,
            #[cfg(all(test, feature = "cuda"))]
            pool_at_sensing: forward.pool_at_sensing,
            #[cfg(all(test, feature = "cuda"))]
            pool_after_plan: forward.pool_after_plan,
            program: Program::Clover(Box::new(CloverState {
                forward,
                sampler,
                logits,
                upcast,
                #[cfg(test)]
                capture: std::env::var_os("FF_CLOVER_CAPTURE").map(|root| CloverCapture {
                    root: root.into(),
                    request: 0,
                    calls: Vec::new(),
                    committed: Vec::new(),
                    control: false,
                    control_attempted: false,
                    defects: Vec::new(),
                }),
                #[cfg(test)]
                policy: None,
            })),
            prefix: 0,
            pending: VecDeque::new(),
            canvas: 32,
            limit: None,
            produced: 0,
            terminal: false,
        };
        Self::from_canvas(device, model_spec, settings, setup, runtime, state, work)
    }

    fn from_canvas(
        device: Device,
        model_spec: crate::model_spec::ModelSpec,
        settings: Settings,
        setup: CanvasSetup,
        runtime: Runtime,
        state: crate::backend::gpu::engine::mixer_state::StateStore,
        work: super::Work,
    ) -> Result<Self> {
        let CanvasSetup {
            capacity,
            started,
            runtime_dir,
            ops,
            closure,
            blas,
        } = setup;
        let canvas = runtime.canvas;
        let config = model_spec.config();
        let s = &device.stream;
        let mut engine = Self {
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            #[cfg(test)]
            moe_test_ffn: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            qwen_device_prefix: false,
            forward_rows: (1..=canvas).collect(),
            graphs: Vec::new(),
            closure,
            graph: None,
            poisoned: false,
            spec_budget: settings.spec_budget,
            spec_graph: settings.spec_graph,
            tree_builder: settings.tree_builder,
            compare_builders: false,
            profile_rounds: false,
            runtime: runtime_dir,
            spec: None,
            hidden_capture: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: None,
            diffusion: Some(runtime),
            hc: None,
            glm_dsa: None,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            native_route: None,
            flint_frozen_decode_length: false,
            #[cfg(feature = "cuda")]
            mtp: None,
            #[cfg(feature = "cuda")]
            mtp_state: None,
            #[cfg(feature = "cuda")]
            mtp_epoch: 0,
            images: None,
            weights: crate::backend::gpu::weights::Weights {
                embed: None,
                layers: Vec::new(),
                norm: None,
                head: s.alloc_zeros::<bf16>(0)?,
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
            device,
            config,
            model_spec,
            capacity,
            chunk: canvas,
            workspace_rows: canvas,
            trace_layer: 0,
            position: 0,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            prefix_identity_load_ms: 0.0,
            logits_cache: Default::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(test)]
            diffusion_single_step: false,
            #[cfg(test)]
            diffusion_forced_draws: None,
        };
        engine.closure.freeze_fixed()?;
        engine.reset()?;
        engine.closure.ready(started)?;
        Ok(engine)
    }

    pub(in crate::backend::gpu::engine) fn load_diffusion(
        dir: &std::path::Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        mut settings: Settings,
        model_spec: crate::model_spec::ModelSpec,
    ) -> Result<Self> {
        if model_spec.architecture == crate::model_spec::Architecture::Clover {
            return Self::load_clover(
                dir,
                ordinal,
                capacity,
                requested_chunk,
                settings,
                model_spec,
            );
        }
        let runtime_dir = settings
            .runtime_dir
            .take()
            .context("DiffusionGemma setup requires Settings.runtime_dir")?;
        let started = std::time::Instant::now();
        let canvas = model_spec
            .canvas_length
            .context("DiffusionGemma canvas length missing")? as usize;
        ensure!(
            requested_chunk.is_none_or(|n| n == canvas),
            "DiffusionGemma commit chunk is the canvas length {canvas}"
        );
        ensure!(
            canvas < capacity && capacity <= model_spec.max_position as usize,
            "DiffusionGemma capacity must cover one canvas beyond the prompt"
        );
        ensure!(
            settings.draft_model.is_none() && !settings.prefix_cache,
            "DiffusionGemma does not support draft or prefix-cache execution"
        );
        let diffusion_cfg = model_spec
            .diffusion
            .clone()
            .context("DiffusionGemma sampler schedule missing")?;
        let device = Device::new(ordinal)?;
        check_diffusion_gemma_arch(&device.info.arch)?;
        let s = &device.stream;
        let free_at_entry = PlanSense::free_bytes(&device)?;
        let mapped = crate::format::checkpoint::MappedCheckpoint::open(dir)?;
        let manifest =
            mapped.manifest(&model_spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        let hidden = model_spec.hidden as usize;
        let vocab = model_spec.vocab as usize;
        let moe = model_spec
            .moe
            .as_ref()
            .context("DiffusionGemma MoE missing")?;
        let expert_inter = moe.expert_intermediate as usize;
        let weights = DiffusionWeights::load(dir, &model_spec, &device)?;
        let ring = model_spec
            .layers
            .iter()
            .filter_map(|l| l.sliding_window)
            .map(|window| window as usize + canvas - 1)
            .max()
            .context("sliding window missing")?;
        let DenseLinears {
            qkv_width,
            q_width,
            kv_width,
            ..
        } = DenseLinears::read(&model_spec)?;
        let mut tables = Vec::new();
        for full in [false, true] {
            let geometry = model_spec
                .layers
                .iter()
                .find_map(|l| l.geometry.filter(|g| (g.head_dim == 512) == full))
                .context("per-layer rope geometry missing")?;
            tables.push(s.clone_htod(&geometry.rope.table(geometry.head_dim, capacity)?)?);
        }
        let rope_tables: [CudaSlice<bf16>; 2] = tables
            .try_into()
            .map_err(|_| anyhow::anyhow!("two rope tables required"))?;
        let flash_sliding_canvas = Flash::new_with_score(
            s.clone(),
            canvas,
            model_spec.q_heads as usize,
            model_spec.kv_heads as usize,
            256,
            crate::backend::gpu::ops::attention::flash::Score::from_tokens(1.0, None)?,
            ring,
        )?;
        let flash_sliding_commit = Flash::new_with_score(
            s.clone(),
            canvas,
            model_spec.q_heads as usize,
            model_spec.kv_heads as usize,
            256,
            // from_tokens takes window TOKENS (minus one inside); the commit window
            // in left-inclusive tokens is the sliding_window itself.
            crate::backend::gpu::ops::attention::flash::Score::from_tokens(
                1.0,
                Some(ring - canvas + 1),
            )?,
            ring + canvas,
        )?;
        let flash_full = Flash::new_with_score(
            s.clone(),
            canvas,
            model_spec.q_heads as usize,
            2,
            512,
            crate::backend::gpu::ops::attention::flash::Score::from_tokens(1.0, None)?,
            capacity,
        )?;
        let rope = cubin::module(&device.ctx, "rope")?;
        let route_ops = RouteOps::new(&device.ctx, s, moe.experts, canvas)?;
        let scratch_bytes =
            crate::backend::gpu::ops::moe::prefill::prefill_scratch_bytes_mixed_with_boundary(
                canvas,
                canvas,
                moe.experts_per_tok as usize,
                moe.experts as usize,
                hidden,
                (expert_inter, expert_inter),
                (
                    None,
                    crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
                ),
            )?;
        let moe_scratch = s.alloc_zeros::<u8>(scratch_bytes as usize)?;
        let moe_ops = crate::backend::gpu::ops::moe::PrefillOps::new_with_boundaries(
            &device.ctx,
            s,
            crate::model_spec::ExpertFormat::Bf16,
            crate::model_spec::SwigluRounding::GeluTwice,
            crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
        )?;

        let common = CommonOpsRef::new(&device.ctx)?;
        let act = cubin::module(&device.ctx, "act")?;
        let sample = cubin::module(&device.ctx, "sample")?;
        let embed = cubin::module(&device.ctx, "embed")?;

        let ones = vec![1u8; canvas];
        let prev = vec![-1i32; canvas];
        let intermediate = model_spec.intermediate as usize;
        let read_scalar = |slice: &CudaSlice<bf16>| -> Result<f32> {
            let host = s.clone_dtoh(&slice.slice(..1))?;
            Ok(host[0].to_f32())
        };
        let mut decoder_scalars_host = Vec::with_capacity(model_spec.layers.len());
        let mut encoder_scalars_host = Vec::with_capacity(model_spec.layers.len());
        for i in 0..model_spec.layers.len() {
            decoder_scalars_host.push(read_scalar(&weights.layers[i].layer_scalar)?);
            encoder_scalars_host.push(read_scalar(&weights.encoder_scalars[i])?);
        }
        let mut runtime = GemmaState {
            weights,
            rope_tables,
            flash_sliding_canvas,
            flash_sliding_commit,
            flash_full,
            route: route_ops,
            moe: moe_ops,
            rope_sliding: rope.load_function("qknorm_rope_table_kv")?,
            rope_shared: rope.load_function("qknorm_rope_table_shared_kv")?,
            softcap_f32: act.load_function("softcap_cast_f32")?,
            residual_scale: act.load_function("residual_scale")?,
            #[cfg(test)]
            softmax: sample.load_function("softmax_rows_dual")?,
            accept_scatter: sample.load_function("canvas_accept_scatter")?,
            scaled_embed: embed.load_function("embed_scale_broadcast")?,
            #[cfg(test)]
            temperature: sample.load_function("temperature_scale_f32")?,
            #[cfg(test)]
            entropy: sample.load_function("row_entropy_f32")?,
            accept: sample.load_function("entropy_bound_accept")?,
            philox: sample.load_function("philox_uniform_ids")?,
            stop: sample.load_function("canvas_stability_stop")?,
            #[cfg(test)]
            argmax: sample.load_function("argmax_rows_f32")?,
            fused_head_stats: sample.load_function("fused_head_stats_entropy_argmax")?,
            fused_head_soft_sample: sample.load_function("fused_head_soft_sample_bf16")?,
            common,
            unit: s.clone_htod(&vec![bf16::ONE; hidden])?,
            ones: s.clone_htod(&ones)?,
            meta: s.clone_htod(&[
                0i32,
                canvas as i32,
                canvas as i32,
                canvas as i32,
                1,
                0,
                0,
                0,
            ])?,
            x: s.alloc_zeros(canvas * hidden)?,
            x2: s.alloc_zeros(canvas * hidden)?,
            n: s.alloc_zeros(canvas * hidden)?,
            qkv: s.alloc_zeros(canvas * qkv_width)?,
            attn: s.alloc_zeros(canvas * q_width)?,
            o: s.alloc_zeros(canvas * hidden)?,
            norm_sum: s.alloc_zeros(canvas * hidden)?,
            dense_gu: s.alloc_zeros(canvas * 2 * intermediate)?,
            dense_act: s.alloc_zeros(canvas * intermediate)?,
            dense_out: s.alloc_zeros(canvas * hidden)?,
            x_dense: s.alloc_zeros(canvas * hidden)?,
            x_experts: s.alloc_zeros(canvas * hidden)?,
            dense_normed: s.alloc_zeros(canvas * hidden)?,
            routed_normed: s.alloc_zeros(canvas * hidden)?,
            summed: s.alloc_zeros(canvas * hidden)?,
            prescale_out: s.alloc_zeros(canvas * hidden)?,
            route_logits: s.alloc_zeros(canvas * moe.experts as usize)?,
            route_ids: s.alloc_zeros(canvas * moe.experts_per_tok as usize)?,
            route_weights: s.alloc_zeros(canvas * moe.experts_per_tok as usize)?,
            routed: s.alloc_zeros(canvas * hidden)?,
            cohort_scratch: moe_scratch,
            mapped: None,
            expert_gpu_slots: s.alloc_zeros(0)?,
            expert_host: ExpertHost::Pageable(Vec::new()),
            expert_disk: Vec::new(),
            expert_tier: Vec::new(),
            slot_generation: s.clone_htod(&vec![0u64; moe.experts as usize])?,
            route_active: s.clone_htod(&vec![1u32; canvas * moe.experts_per_tok as usize])?,
            route_gen: s.clone_htod(&vec![0u64; canvas * moe.experts_per_tok as usize])?,
            staging_gu: s.alloc_zeros(0)?,
            staging_dn: s.alloc_zeros(0)?,
            wave_slots_gu: s.clone_htod(&vec![0u64; moe.experts as usize])?,
            wave_slots_dn: s.clone_htod(&vec![0u64; moe.experts as usize])?,
            wave_valid: s.clone_htod(&vec![0u32; moe.experts as usize])?,
            wave_active: s.alloc_zeros(canvas * moe.experts_per_tok as usize)?,
            shared_dummy_gate: s.alloc_zeros(expert_inter * hidden)?,
            shared_dummy_down: s.alloc_zeros(hidden * expert_inter)?,
            contributions: s.alloc_zeros(canvas * moe.experts_per_tok as usize * hidden)?,
            route_done: s.alloc_zeros(canvas * moe.experts_per_tok as usize)?,
            head_bf16: s.alloc_zeros(canvas * vocab)?,
            head_bf16_valid: false,
            row_max: s.alloc_zeros(canvas)?,
            row_z: s.alloc_zeros(canvas)?,
            #[cfg(test)]
            logits: s.alloc_zeros(canvas * vocab)?,
            #[cfg(test)]
            processed: s.alloc_zeros(canvas * vocab)?,
            #[cfg(test)]
            probs: s.alloc_zeros(canvas * vocab)?,
            categorical_counter: s.alloc_zeros(1)?,
            soft: s.alloc_zeros(canvas * vocab)?,
            sc_pre: s.alloc_zeros(canvas * hidden)?,
            sc_emb: s.alloc_zeros(canvas * hidden)?,
            sc_act: s.alloc_zeros(canvas * intermediate)?,
            sc_down: s.alloc_zeros(canvas * hidden)?,
            sc_summed: s.alloc_zeros(canvas * hidden)?,
            sc_post: s.alloc_zeros(canvas * hidden)?,
            embed_x: s.alloc_zeros(canvas * hidden)?,
            entropies: s.alloc_zeros(canvas)?,
            accept_mask: s.clone_htod(&vec![0u8; canvas])?,
            argmax_cur: s.clone_htod(&prev)?,
            argmax_prev: s.clone_htod(&prev)?,
            picks: s.alloc_zeros(canvas)?,
            renoise: s.alloc_zeros(canvas)?,
            canvas_ids: s.alloc_zeros(canvas)?,
            commit_ids: s.alloc_zeros(canvas)?,
            stop_flag: s.alloc_zeros(1)?,
            stage_k: s.alloc_zeros(kv_width * (ring + canvas))?,
            stage_v: s.alloc_zeros(kv_width * (ring + canvas))?,
            zero: s.alloc_zeros(canvas * hidden)?,
            position: s.clone_htod(&[0i32])?,
            decoder_scalars_host,
            encoder_scalars_host,
            denoise_steps: diffusion_cfg.denoise_steps,
            t_min: diffusion_cfg.t_min,
            t_max: diffusion_cfg.t_max,
            entropy_bound: diffusion_cfg.entropy_bound,
            confidence: diffusion_cfg.confidence,
            pad: diffusion_cfg.pad,
            ignore_eos: false,
            requested: 0,
            #[cfg(test)]
            tap_capture: None,
            #[cfg(test)]
            route_taps: None,
            seed: 0,
            draws: 0,
        };
        let _ = &runtime.rope_tables;
        let state =
            crate::backend::gpu::engine::mixer_state::StateStore::new(&model_spec, capacity, s)?;
        let work = super::Work::new(s, &model_spec, canvas)?;
        let setup = CanvasSetup::new(&device, &model_spec, canvas, capacity, started, runtime_dir)?;
        let sense = PlanSense::sense(
            &device,
            free_at_entry,
            settings.device_budget_gib.map(|gib| gib << 30),
        )?;
        let workspace_bytes = runtime
            .workspace_bytes()?
            .checked_add(state.bytes() as u64)
            .and_then(|n| n.checked_add(work.bytes() as u64))
            .and_then(|n| {
                n.checked_add(
                    crate::backend::gpu::ops::blas::Blas::initial_lt_workspace_bytes(
                        &device.info.arch,
                    ) as u64,
                )
            })
            .context("canvas fixed workspace bytes overflow")?;
        // Shared model-tier planner: per-expert GPU slots, a cgroup-bounded
        // host tier and the disk remainder, from the counted budget.
        let resources = crate::experts::plan::BlockResources {
            device_free_bytes: sense.budget,
            device_placed_bytes: sense.placed,
            host_available_bytes: crate::backend::setup::host_memory(std::path::Path::new("/"))?,
            device_work_bytes: workspace_bytes,
            host_work_bytes: 256 << 20,
            compute_units: u32::try_from(device.info.sms)?,
            copy_engines: 2,
            rows: canvas as u32,
            staging_slots_max: STAGING_SLOTS as u32,
        };
        let residency =
            crate::experts::plan::BlockResidency::new(&model_spec, &manifest, resources)?;
        ensure!(
            residency.dense.host_bytes == 0 && residency.dense.disk_bytes == 0,
            "DiffusionGemma forward requires the derived dense-resident placement"
        );
        println!(
            "DIFFUSION_WORKSPACE fixed_bytes={workspace_bytes} placed_bytes={} staging_slots={} budget_bytes={}",
            sense.placed, residency.experts.prefill_staging_slots, sense.budget
        );
        #[cfg(feature = "cuda")]
        let (residency, mut expert_host, registration_bytes) = if let Some((plan, bound)) =
            pinned_plan(
                &device,
                &model_spec,
                &manifest,
                crate::experts::plan::BlockResources {
                    // History, ranking, moves and slot validation use at most 64 bytes per expert.
                    host_work_bytes: resources.host_work_bytes
                        + if runtime.denoise_steps == 48 {
                            64 * u64::from(moe.experts) * model_spec.layers.len() as u64
                        } else {
                            0
                        },
                    ..resources
                },
                &residency,
            )? {
            let bytes = u64::from(plan.experts.host_blocks) * plan.experts.slot_bytes();
            let arena = crate::backend::gpu::copy::pinned_zeros::<bf16>(
                &device.ctx,
                usize::try_from(bytes / 2)?,
            )
            .with_context(|| format!("DiffusionGemma pinning {bytes} expert bytes"))?;
            let debit = sense.free.saturating_sub(PlanSense::free_bytes(&device)?);
            ensure!(
                debit <= bound,
                "DiffusionGemma registration took {debit} device bytes, priced {bound}"
            );
            println!(
                "DIFFUSION_PIN host_bytes={bytes} registration_bytes={debit} priced_bytes={bound} displaced_slots={}",
                residency.experts.slots_total() - plan.experts.slots_total()
            );
            (
                plan,
                ExpertHost::Pinned {
                    arena,
                    compute: Arc::clone(s),
                    prefetch: None,
                },
                debit,
            )
        } else {
            (residency, ExpertHost::Pageable(Vec::new()), 0)
        };
        #[cfg(not(feature = "cuda"))]
        let (mut expert_host, registration_bytes) = (ExpertHost::Pageable(Vec::new()), 0);
        let slots_per_layer = residency.experts.slots_per_layer.clone();
        let host_blocks = residency.experts.host_blocks;
        let slot_elems = 2 * expert_inter * hidden + hidden * expert_inter;
        let slots_total: u32 = slots_per_layer.iter().sum();
        let mut expert_gpu_slots = s.alloc_zeros::<bf16>(slots_total as usize * slot_elems)?;
        let free_after_slots = PlanSense::free_bytes(&device)?;
        let (gpu_base, _) = expert_gpu_slots.device_ptr(s);
        let mut expert_slot_prefix = Vec::with_capacity(slots_per_layer.len() + 1);
        let mut running = 0u32;
        expert_slot_prefix.push(0);
        for slots in &slots_per_layer {
            running += slots;
            expert_slot_prefix.push(running);
        }
        mapped.typed_headers()?;
        // One fused expert tensor spans every expert of the layer; each tier
        // source slices its own expert out of the mapping. gate_up holds
        // experts x [2*inter, hidden]; down holds experts x [hidden, inter].
        let gu_span = 2 * expert_inter * hidden * 2;
        let dn_span = hidden * expert_inter * 2;
        let expert_tensor = |name: &str| -> Result<(*const u8, usize)> {
            let entry = manifest
                .entries
                .get(name)
                .with_context(|| format!("expert tensor {name} missing from the manifest"))?;
            let data = mapped.tensor_in_shard(&entry.shard, name)?.data();
            let (pointer, length) = (data.as_ptr(), data.len());
            ensure!(
                length == moe.experts as usize * gu_span
                    || length == moe.experts as usize * dn_span,
                "expert tensor byte count mismatch for {name}: {length}"
            );
            Ok((pointer, length))
        };
        let mut expert_disk = Vec::new();
        // Per-(layer, expert) tier: the GPU slot index, HOST_MARK plus the
        // arena index, or DISK_MARK plus the disk-record index.
        let mut expert_tier = Vec::with_capacity(moe.experts as usize * model_spec.layers.len());
        let mut host_used = 0u32;
        let mut slot_fill = 0u32;
        for (layer, slots) in slots_per_layer.iter().enumerate() {
            for e in 0..moe.experts as usize {
                let name_gu = format!("model.decoder.layers.{layer}.experts.gate_up_proj");
                let name_dn = format!("model.decoder.layers.{layer}.experts.down_proj");
                let (gu_ptr, _gu_len) = expert_tensor(&name_gu)?;
                let (dn_ptr, _dn_len) = expert_tensor(&name_dn)?;
                let gu_ptr = gu_ptr as usize + e * gu_span;
                let dn_ptr = dn_ptr as usize + e * dn_span;
                let gu_ptr = gu_ptr as *const u8;
                let dn_ptr = dn_ptr as *const u8;
                let (gu_len, dn_len) = (gu_span, dn_span);
                if (e as u32) < *slots {
                    expert_tier.push(slot_fill);
                    let offset = slot_fill as usize * slot_elems;
                    // Slot layout: gate_up bytes then down bytes.
                    unsafe {
                        let gu_slice =
                            std::slice::from_raw_parts(gu_ptr as *const bf16, gu_len / 2);
                        let dn_slice =
                            std::slice::from_raw_parts(dn_ptr as *const bf16, dn_len / 2);
                        s.memcpy_htod(
                            gu_slice,
                            &mut expert_gpu_slots.slice_mut(offset..offset + gu_len / 2),
                        )?;
                        s.memcpy_htod(
                            dn_slice,
                            &mut expert_gpu_slots
                                .slice_mut(offset + gu_len / 2..offset + slot_elems),
                        )?;
                    }
                    slot_fill += 1;
                } else if host_used < host_blocks {
                    expert_tier.push(HOST_MARK | host_used);
                    let gu =
                        unsafe { std::slice::from_raw_parts(gu_ptr.cast::<bf16>(), gu_len / 2) };
                    let dn =
                        unsafe { std::slice::from_raw_parts(dn_ptr.cast::<bf16>(), dn_len / 2) };
                    match &mut expert_host {
                        #[cfg(feature = "cuda")]
                        ExpertHost::Pinned { arena, .. } => {
                            let arena = arena.as_mut_slice()?;
                            let start = host_used as usize * slot_elems;
                            arena[start..start + gu.len()].copy_from_slice(gu);
                            arena[start + gu.len()..start + slot_elems].copy_from_slice(dn);
                        }
                        ExpertHost::Pageable(blocks) => {
                            let mut block = Vec::with_capacity(slot_elems);
                            block.extend_from_slice(gu);
                            block.extend_from_slice(dn);
                            blocks.push(block);
                        }
                    }
                    host_used += 1;
                } else {
                    expert_tier.push(DISK_MARK | (expert_disk.len() as u32));
                    expert_disk.push((gu_ptr, gu_len, dn_ptr, dn_len));
                }
            }
        }
        ensure!(
            slot_fill == slots_total
                && host_used == host_blocks
                && expert_disk.len()
                    == moe.experts as usize * model_spec.layers.len()
                        - slots_total as usize
                        - host_blocks as usize,
            "DiffusionGemma tier assignment lost experts: slots={slot_fill}/{slots_total} host={host_used}/{host_blocks} disk={}",
            expert_disk.len()
        );
        println!(
            "DIFFUSION_TIER_PLAN slots_total={slots_total} slots_per_layer_max={} host_blocks={host_blocks} disk_experts={} slot_bytes={} dense_resident={} dense_host={} dense_disk={}",
            slots_per_layer.iter().copied().max().unwrap_or(0),
            expert_disk.len(),
            residency.experts.slot_bytes(),
            residency.dense.resident_bytes,
            residency.dense.host_bytes,
            residency.dense.disk_bytes,
        );
        let _ = gpu_base;
        runtime.mapped = Some(mapped);
        runtime.expert_gpu_slots = expert_gpu_slots;
        runtime.expert_host = expert_host;
        runtime.expert_disk = expert_disk;
        runtime.expert_tier = expert_tier;
        let staging = residency.experts.prefill_staging_slots as usize;
        runtime.staging_gu = s.alloc_zeros(staging * 2 * expert_inter * hidden)?;
        runtime.staging_dn = s.alloc_zeros(staging * hidden * expert_inter)?;
        let free_after_staging = PlanSense::free_bytes(&device)?;
        #[cfg(feature = "cuda")]
        let (free_after_staging, registration_bytes) =
            if let ExpertHost::Pinned { prefetch, .. } = &mut runtime.expert_host
                && staging == STAGING_SLOTS
                && !Arc::ptr_eq(s, &device.upload)
            {
                let mut copy = super::ExpertPrefetch::new(&device)
                    .context("DiffusionGemma expert prefetch events")?;
                if runtime.denoise_steps == 48 && slots_per_layer.iter().all(|&n| n < moe.experts) {
                    copy.minimum = residency.minimum_cohort as usize;
                    copy.history.resize(runtime.expert_tier.len(), (0, 0));
                }
                *prefetch = Some(copy);
                let free = PlanSense::free_bytes(&device)?;
                let event_bytes = free_after_staging.saturating_sub(free);
                let overhead = registration_bytes
                    .checked_add(event_bytes)
                    .context("DiffusionGemma expert setup bytes overflow")?;
                ensure!(
                    residency.experts.tier_bytes().saturating_add(overhead) <= sense.budget,
                    "DiffusionGemma expert prefetch events exceed device budget"
                );
                println!(
                    "DIFFUSION_PREFETCH banks=2 slots_per_bank={} event_bytes={event_bytes}",
                    staging / 2
                );
                (free, overhead)
            } else {
                (free_after_staging, registration_bytes)
            };
        #[cfg(all(test, feature = "cuda"))]
        let pool_after_staging = PoolBytes::read(&device)?;
        // The expert slots and the two staging buffers.
        #[cfg(all(test, feature = "cuda"))]
        let plan_allocation_bytes = [
            slots_total as usize * slot_elems,
            staging * 2 * expert_inter * hidden,
            staging * hidden * expert_inter,
        ]
        .map(|elements| u64::try_from(elements * std::mem::size_of::<bf16>()))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .context("canvas plan allocation bytes overflow")?;
        let plan_device_bytes = sense
            .counted(&residency)?
            .checked_add(registration_bytes)
            .context("DiffusionGemma device registration accounting overflow")?;
        #[cfg(all(test, feature = "cuda"))]
        let pinned_host_bytes = match &runtime.expert_host {
            ExpertHost::Pageable(_) => 0,
            ExpertHost::Pinned { arena, .. } => (arena.len() * size_of::<bf16>()) as u64,
        };
        println!(
            "DIFFUSION_PLAN_TIERS free_after_slots={free_after_slots} free_after_staging={free_after_staging} counted={plan_device_bytes}"
        );
        let runtime = Runtime {
            program: Program::Gemma(Box::new(runtime)),
            prefix: 0,
            pending: VecDeque::new(),
            canvas,
            limit: None,
            produced: 0,
            terminal: false,
            #[cfg(all(test, feature = "cuda"))]
            plan_device_bytes,
            #[cfg(all(test, feature = "cuda"))]
            free_after_plan: free_after_staging,
            #[cfg(all(test, feature = "cuda"))]
            plan_allocation_bytes,
            #[cfg(all(test, feature = "cuda"))]
            pinned_host_bytes,
            #[cfg(all(test, feature = "cuda"))]
            pool_at_sensing: sense.pool,
            #[cfg(all(test, feature = "cuda"))]
            pool_after_plan: pool_after_staging,
        };
        Self::from_canvas(device, model_spec, settings, setup, runtime, state, work)
    }
}
