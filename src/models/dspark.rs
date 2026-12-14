use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Deserialize)]
pub struct DraftConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub dtype: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
    pub markov_rank: usize,
    pub markov_head_type: String,
    pub projector_type: String,
    pub rope_parameters: Rope,
    #[serde(skip)]
    pub staged: Option<Staged>,
}

#[derive(Clone, Debug)]
pub struct Staged {
    pub geometry: crate::model_spec::DeepseekV41Config,
    pub catalogue: std::sync::Arc<crate::experts::catalogue::ExpertCatalogue>,
    pub resident_weight_bytes: u64,
    pub round_weight_bytes: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rope {
    pub rope_theta: f32,
    pub rope_type: String,
    pub rope_dim: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct Rules {
    pub h_mean: f64,
    pub h_rel: f64,
    pub b_mean: f64,
    pub s_mean: f64,
    pub kv_rel: f64,
    pub margin: f64,
}

impl Rules {
    pub fn read(path: &Path) -> Result<Self> {
        let table: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let gates = table.get("gates").context("DSpark gates missing")?;
        let number = |name: &str| -> Result<f64> {
            gates
                .get(name)
                .and_then(serde_json::Value::as_f64)
                .with_context(|| format!("DSpark {name} numeric gate missing"))
        };
        let embedded = |name: &str, marker: &str| -> Result<f64> {
            let text = gates
                .get(name)
                .and_then(serde_json::Value::as_str)
                .with_context(|| format!("DSpark {name} gate description missing"))?;
            text.split_once(marker)
                .with_context(|| format!("DSpark {name} lacks {marker}"))?
                .1
                .split([' ', ';', ')', ','])
                .next()
                .context("DSpark gate number missing")?
                .parse()
                .with_context(|| format!("DSpark {name} invalid numeric gate"))
        };
        let rules = Self {
            h_mean: number("H_mean_abs")?,
            h_rel: number("H_rel_rmse")?,
            b_mean: number("B_mean_abs")?,
            s_mean: number("s_mean_abs")?,
            kv_rel: embedded("kv_inject", "rel_rmse <= ")?,
            margin: embedded("proposals", "top1-top2 < ")?,
        };
        ensure!(
            [
                rules.h_mean,
                rules.h_rel,
                rules.b_mean,
                rules.s_mean,
                rules.kv_rel,
                rules.margin
            ]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0),
            "invalid DSpark numeric gate"
        );
        Ok(rules)
    }
}

pub const MIN_MOE_VERIFY_ROWS: usize = 2;
pub const MAX_MOE_VERIFY_ROWS: usize = 8;
pub const MOE_VERIFY_CONFIDENCE_TAU: f32 = 0.80;

/// Per-request speculative verification width cap and cumulative survival floor.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifyCostSchedule {
    pub max_rows: usize,
    pub step_tau: f32,
    pub min_survival: [f32; MAX_MOE_VERIFY_ROWS],
}

fn next_occupancy(previous: f64, probability: f64) -> f64 {
    previous + (1.0 - previous) * probability
}

impl VerifyCostSchedule {
    pub const UNCONSTRAINED: Self = Self {
        max_rows: MAX_MOE_VERIFY_ROWS,
        step_tau: MOE_VERIFY_CONFIDENCE_TAU,
        min_survival: [0.0; MAX_MOE_VERIFY_ROWS],
    };

    pub fn derive(
        draft: &DraftConfig,
        target: (&crate::model_spec::ModelSpec, u64),
        residency: (
            &crate::experts::plan::Capacity,
            crate::experts::plan::Admission,
            &crate::experts::plan::ServiceTable,
            u32,
        ),
        hardware: ([f64; 4], [u64; 2]),
        peer_transfers: &[(u64, f64, f64)],
        frequency: &[Vec<f64>],
    ) -> Result<Self> {
        let (target, non_expert_decode_bytes) = target;
        ensure!(
            non_expert_decode_bytes > 0,
            "non-expert decode tensor bytes must be positive"
        );
        let max_verify_rows = draft.target_rows(target)?;
        let geometry = crate::experts::catalogue::ExpertGeometry::from_model(target)?;
        let (capacity, admission, service, copy_engines) = residency;
        let ([gpu0_mem_bps, peer_mem_bps, h2d_bps, d2h_bps], [gpu0_l2_bytes, peer_l2_bytes]) =
            hardware;
        ensure!(
            gpu0_mem_bps.is_finite()
                && gpu0_mem_bps > 0.0
                && h2d_bps.is_finite()
                && h2d_bps > 0.0
                && d2h_bps.is_finite()
                && d2h_bps > 0.0
                && copy_engines > 0,
            "invalid verify cost bandwidths={:?} copy_engines={copy_engines}",
            hardware.0
        );
        ensure!(
            capacity.gpu0_layers <= geometry.layers
                && capacity.slots_per_layer.len() == geometry.layers as usize,
            "verify schedule capacity layers={} gpu0_layers={} expected={}",
            capacity.slots_per_layer.len(),
            capacity.gpu0_layers,
            geometry.layers
        );
        let expected = crate::experts::catalogue::ExpertLayout::new(
            target
                .expert_format
                .context("verify target has no expert format")?,
            &geometry,
        )?;
        ensure!(
            capacity.layout == expected,
            "verify capacity expert layout differs from target"
        );
        if capacity.gpu0_layers < geometry.layers {
            ensure!(
                capacity.slots_per_layer[capacity.gpu0_layers as usize..]
                    .iter()
                    .all(|&slots| slots == geometry.experts),
                "verify peer expert layer is partially resident"
            );
            ensure!(
                peer_mem_bps.is_finite() && peer_mem_bps > 0.0,
                "invalid peer memory bandwidth={peer_mem_bps}"
            );
        }
        let resident = crate::experts::plan::initial_residency(
            frequency,
            &capacity.slots_per_layer,
            &geometry,
        )?;
        let experts = geometry.experts as usize;
        let top_k = f64::from(geometry.top_k);
        let uniform_p = top_k / f64::from(geometry.experts);
        let mut probs = Vec::with_capacity(geometry.layers as usize);
        let mut is_resident = Vec::with_capacity(geometry.layers as usize);
        for layer in 0..geometry.layers as usize {
            let mut flags = vec![false; experts];
            for &expert in &resident[layer] {
                flags[expert as usize] = true;
            }
            let scale = frequency[layer].iter().copied().fold(0.0, f64::max);
            let row = if scale > 0.0 {
                let total: f64 = frequency[layer].iter().map(|&count| count / scale).sum();
                frequency[layer]
                    .iter()
                    .map(|&count| (((count / scale) * top_k / total).min(1.0), 0.0))
                    .collect::<Vec<_>>()
            } else {
                vec![(uniform_p, 0.0); experts]
            };
            probs.push(row);
            is_resident.push(flags);
        }
        let d_est = draft.round_weight_bytes()? as f64 / gpu0_mem_bps;
        let delta_i_rej = draft.rejection_replay_bytes(target)? as f64 / gpu0_mem_bps;
        let t_non_expert = non_expert_decode_bytes as f64 / gpu0_mem_bps;
        let slot_bytes = capacity.slot_bytes();
        let proj_bytes = capacity.layout.projection_bytes();
        let workers = service.worker_count()?;
        let max_service_rows = f64::from(service.max_rows());
        let hard_cap = admission.hard_cap(slot_bytes)?;
        let backed = capacity.host_backed(&geometry);
        let t_h2d = slot_bytes as f64 / h2d_bps;
        let t_d2h = slot_bytes as f64 / d2h_bps;
        // Unbacked slot replacement waits on victim D2H before H2D into the same slot.
        let t_swap_one = if backed { t_h2d } else { t_h2d + t_d2h };
        let t_cpu1 = service.estimate_seconds(1.0, 1.0, workers)?;
        let t_gpu1 = slot_bytes as f64 / gpu0_mem_bps;
        let gpu0_layers = capacity.gpu0_layers as usize;
        let mut non_resident_probs = Vec::new();
        let mut m1_total = 0.0;
        for layer in 0..gpu0_layers {
            for expert in 0..experts {
                if !is_resident[layer][expert] {
                    let p = probs[layer][expert].0;
                    non_resident_probs.push((p, layer, expert));
                    m1_total += p;
                }
            }
        }
        non_resident_probs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let queue_wait = if hard_cap > 0 {
            (m1_total / f64::from(hard_cap)).max(1.0)
        } else {
            0.0
        };
        let per_miss_deferral =
            (t_cpu1 - t_gpu1).max(0.0) + if backed { 0.0 } else { queue_wait * t_d2h };
        let mut v_est = vec![0.0; max_verify_rows + 1];
        let mut delta_c_cap = 0.0;
        for (k, v_slot) in v_est.iter_mut().enumerate().skip(1) {
            let k_f64 = k as f64;
            let mut c_moe_gpu0 = 0.0;
            let mut m_total = 0.0;
            for layer in 0..gpu0_layers {
                let mut u_l = 0.0;
                let mut m_l = 0.0;
                let mut m_l_1 = 0.0;
                for (expert, (p, occupied)) in probs[layer].iter_mut().enumerate() {
                    let p = *p;
                    let active = next_occupancy(*occupied, p);
                    *occupied = active;
                    u_l += active;
                    if !is_resident[layer][expert] {
                        m_l += active;
                        m_l_1 += p;
                    }
                }
                let h_l = (u_l - m_l).max(0.0);
                let h_choices = k_f64 * (top_k - m_l_1).max(0.0);
                let t_gpu =
                    moe_dram_bytes(h_l, h_choices, proj_bytes, gpu0_l2_bytes) / gpu0_mem_bps;
                m_total += m_l;
                let t_cpu = if m_l > 0.0 {
                    let r_bar = (k_f64 * m_l_1 / m_l).clamp(1.0, k_f64.min(max_service_rows));
                    service.estimate_seconds(r_bar, m_l, workers)?
                } else {
                    0.0
                };
                c_moe_gpu0 += t_gpu.max(t_cpu);
            }
            let mut c_peer = 0.0;
            if gpu0_layers < geometry.layers as usize {
                let peer_layout = crate::experts::plan::PeerSendLayout::for_rows(
                    k,
                    geometry.hidden as usize,
                    geometry.top_k as usize,
                )?;
                let bounce = crate::experts::plan::peer_bounce_seconds(
                    peer_transfers,
                    peer_layout.send_bytes as u64,
                    peer_layout.recv_bytes as u64,
                )?;
                for probs_layer in &mut probs[gpu0_layers..] {
                    let u_l: f64 = probs_layer
                        .iter_mut()
                        .map(|(p, occupied)| {
                            *occupied = next_occupancy(*occupied, *p);
                            *occupied
                        })
                        .sum();
                    let peer_bytes = moe_dram_bytes(u_l, k_f64 * top_k, proj_bytes, peer_l2_bytes);
                    c_peer += peer_bytes / peer_mem_bps + bounce;
                }
            }
            let overlap = if k == 1 { 0.0 } else { d_est };
            let c_swap = (m_total.min(f64::from(hard_cap)) * t_swap_one - overlap).max(0.0);
            if k >= 2 && hard_cap > 0 {
                let cap_1 = f64::from(hard_cap);
                let cap_k = k_f64 * cap_1;
                let mut cum = 0.0;
                for &(p, layer, expert) in &non_resident_probs {
                    let next = cum + probs[layer][expert].1;
                    let truncated = (next.min(cap_k) - cum.max(cap_1)).max(0.0);
                    delta_c_cap += truncated * p * per_miss_deferral;
                    cum = next;
                    if cum >= cap_k {
                        break;
                    }
                }
            }
            *v_slot = t_non_expert + c_moe_gpu0 + c_peer + c_swap + delta_c_cap;
        }
        let mut k_max = MIN_MOE_VERIFY_ROWS;
        let mut best_full_accept =
            (d_est + v_est[MIN_MOE_VERIFY_ROWS]) / (MIN_MOE_VERIFY_ROWS as f64);
        for (k, &v_k) in v_est.iter().enumerate().skip(MIN_MOE_VERIFY_ROWS + 1) {
            let full_accept = (d_est + v_k) / (k as f64);
            if full_accept < best_full_accept {
                best_full_accept = full_accept;
                k_max = k;
            }
        }
        let r_ref = v_est[1];
        ensure!(
            r_ref.is_finite() && r_ref > 0.0,
            "invalid verify reference token time={r_ref}"
        );
        let mut min_survival = [0.0f32; MAX_MOE_VERIFY_ROWS];
        for k in (MIN_MOE_VERIFY_ROWS + 1)..=k_max {
            let marginal = (v_est[k] - v_est[k - 1]).max(0.0) + delta_i_rej;
            min_survival[k - 1] = (marginal / (r_ref + delta_i_rej)).clamp(0.0, 1.0) as f32;
        }
        for slot in &mut min_survival[k_max..MAX_MOE_VERIFY_ROWS] {
            *slot = 1.0;
        }
        Ok(Self {
            max_rows: k_max,
            step_tau: MOE_VERIFY_CONFIDENCE_TAU,
            min_survival,
        })
    }
}

fn moe_dram_bytes(distinct: f64, total_choices: f64, proj_bytes: (u64, u64), l2_bytes: u64) -> f64 {
    if distinct <= 0.0 {
        return 0.0;
    }
    let repeats = (total_choices - distinct).max(0.0);
    let l2 = l2_bytes as f64;
    let (gate_up_bytes, down_bytes) = (proj_bytes.0 as f64, proj_bytes.1 as f64);
    let hit = |bytes: f64| -> f64 {
        let working_set = distinct * bytes;
        if working_set <= 0.0 {
            0.0
        } else {
            (l2 / working_set).clamp(0.0, 1.0)
        }
    };
    (distinct + repeats * (1.0 - hit(gate_up_bytes))) * gate_up_bytes
        + (distinct + repeats * (1.0 - hit(down_bytes))) * down_bytes
}

impl DraftConfig {
    pub fn in_checkpoint(
        target: &crate::model_spec::ModelSpec,
        manifest: &crate::format::checkpoint::TensorManifest,
    ) -> Result<Self> {
        use crate::format::checkpoint::TensorScope;
        ensure!(
            target.architecture == crate::model_spec::Architecture::DeepseekV41,
            "in-checkpoint DSpark requires DeepSeek-V4.1"
        );
        let ds = target
            .deepseek_v41
            .as_ref()
            .context("DSpark geometry missing")?;
        let moe = target
            .moe
            .as_ref()
            .context("DSpark expert format missing")?;
        ensure!(
            ds.nextn_layers == 3
                && ds.dspark_block_size == 5
                && ds.dspark_markov_rank == 256
                && ds.dspark_experts == 128
                && ds.dspark_experts_per_tok == 3
                && ds.compress_ratios.get(ds.num_hidden_layers as usize..)
                    == Some([0, 0, 0].as_slice()),
            "unsupported in-checkpoint DSpark geometry"
        );
        let target_layer_ids: Vec<_> = ds
            .dspark_target_layer_ids
            .iter()
            .map(|&id| id as usize)
            .collect();
        check_capture_layers(&target_layer_ids, ds.num_hidden_layers as usize, 3)?;
        let mut resident_weight_bytes = 0u64;
        let mut round_weight_bytes = 0u64;
        for (name, entry) in &manifest.entries {
            if entry.scope != TensorScope::Mtp
                || name.contains(".ffn.experts.")
                || name.ends_with(".ffn.gate.bias_vl")
            {
                continue;
            }
            let bytes = u64::try_from(entry.bytes)?;
            resident_weight_bytes = resident_weight_bytes
                .checked_add(bytes)
                .context("DSpark resident weight bytes overflow")?;
            if !name.ends_with(".markov_head.embed.weight") {
                let reads = if name.ends_with(".markov_head.head.weight") {
                    u64::from(ds.dspark_block_size)
                } else {
                    1
                };
                round_weight_bytes = bytes
                    .checked_mul(reads)
                    .and_then(|n| round_weight_bytes.checked_add(n))
                    .context("DSpark round weight bytes overflow")?;
            }
        }
        ensure!(
            resident_weight_bytes > 0,
            "manifest has no DSpark nonexpert weights"
        );
        let catalogue = std::sync::Arc::new(
            crate::experts::catalogue::ExpertCatalogue::from_draft_manifest(manifest, target)?,
        );
        let selections = u64::from(ds.nextn_layers)
            * u64::from(ds.dspark_block_size)
            * u64::from(ds.dspark_experts_per_tok);
        let head = manifest
            .entries
            .get("head.weight")
            .context("DSpark shared full head missing")?;
        let lookups =
            u64::from(ds.dspark_block_size) * u64::from(target.hidden + ds.dspark_markov_rank) * 2;
        round_weight_bytes = catalogue
            .slot_bytes()
            .checked_mul(selections)
            .and_then(|n| n.checked_add(round_weight_bytes))
            .and_then(|n| n.checked_add(head.bytes as u64))
            .and_then(|n| n.checked_add(lookups))
            .context("DSpark native round weight bytes overflow")?;
        Ok(Self {
            model_type: "deepseek_v41".into(),
            architectures: vec!["DeepseekV41ForCausalLM".into()],
            dtype: "bfloat16".into(),
            hidden_size: target.hidden as usize,
            intermediate_size: moe.expert_intermediate as usize,
            num_hidden_layers: ds.nextn_layers as usize,
            num_attention_heads: target.q_heads as usize,
            num_key_value_heads: target.kv_heads as usize,
            head_dim: target.head_dim as usize,
            vocab_size: target.vocab as usize,
            draft_vocab_size: target.vocab as usize,
            rms_norm_eps: target.rms_eps,
            block_size: ds.dspark_block_size as usize,
            mask_token_id: ds.dspark_noise_token_id,
            target_layer_ids,
            num_target_layers: ds.num_hidden_layers as usize,
            markov_rank: ds.dspark_markov_rank as usize,
            markov_head_type: "vanilla".into(),
            projector_type: "dspark".into(),
            rope_parameters: Rope {
                rope_theta: target.rope_theta,
                rope_type: "default".into(),
                rope_dim: Some(target.rotary_dim as usize),
            },
            staged: Some(Staged {
                geometry: ds.clone(),
                catalogue,
                resident_weight_bytes,
                round_weight_bytes,
            }),
        })
    }
    pub fn verify_rows(&self) -> Result<usize> {
        if self.staged.is_some() {
            return Ok(4);
        }
        self.block_size
            .checked_add(1)
            .context("DSpark block_size+1 overflow")
    }
    #[cfg(any(feature = "cuda", feature = "rocm", test))]
    pub(crate) fn proposal_range(&self, verify_rows: usize) -> Result<std::ops::Range<usize>> {
        ensure!(
            verify_rows > 0 && verify_rows - 1 <= self.block_size,
            "invalid DSpark verify_rows={verify_rows} for draft block_size={}",
            self.block_size
        );
        Ok(1..verify_rows)
    }
    pub fn target_rows(&self, spec: &crate::model_spec::ModelSpec) -> Result<usize> {
        let rows = self.verify_rows()?;
        if self.staged.is_some() {
            ensure!(
                spec.architecture == crate::model_spec::Architecture::DeepseekV41
                    && self.hidden_size == spec.hidden as usize
                    && self.vocab_size == spec.vocab as usize,
                "staged DSpark target geometry mismatch"
            );
            return Ok(rows);
        }
        ensure!(
            spec.moe.is_some()
                && self.head_dim == 256
                && self.num_attention_heads == 8
                && self.num_key_value_heads == 2,
            "DSpark target architecture={:?} draft attention={}/{}/{} requires MoE with 8/2/256 draft heads",
            spec.architecture,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim
        );
        ensure!(
            (MIN_MOE_VERIFY_ROWS..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&rows),
            "DSpark block_size={} verify_rows={rows} exceeds skinny and routed arithmetic bound={}",
            self.block_size,
            crate::plan::linear::MAX_SKINNY_ROWS
        );
        Ok(rows.min(MAX_MOE_VERIFY_ROWS))
    }
    #[cfg(any(feature = "cuda", feature = "rocm", test))]
    pub(crate) fn target_state_bytes(&self, spec: &crate::model_spec::ModelSpec) -> Result<usize> {
        let rows = self.target_rows(spec)?;
        let layers = spec
            .layers
            .iter()
            .filter(|layer| layer.mixer == crate::model_spec::Mixer::Gdn)
            .count();
        let replay_inputs = if layers == 0 {
            0
        } else {
            usize::try_from(
                crate::plan::op_contract::GdnSpec::from_model(spec)?.input_row_bytes()?,
            )?
            .checked_mul(layers)
            .and_then(|n| n.checked_mul(rows - 1))
            .context("DSpark GDN replay input overflow")?
        };
        crate::generate::mtp::checkpoint_bytes(spec, rows)?
            .checked_add(replay_inputs)
            .context("DSpark target transaction byte overflow")
    }
    pub fn capture_width(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }
    pub fn workspace_row_bytes(&self) -> Result<usize> {
        let kv = self
            .num_key_value_heads
            .checked_mul(self.head_dim)
            .and_then(|n| n.checked_mul(5))
            .context("DSpark KV workspace row overflow")?;
        self.hidden_size
            .checked_mul(2)
            .and_then(|n| n.checked_add(kv))
            .and_then(|n| n.checked_mul(size_of::<half::bf16>()))
            .context("DSpark workspace row bytes overflow")
    }
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    pub fn qkv_dim(&self) -> usize {
        (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim
    }
    pub fn round_weight_bytes(&self) -> Result<u64> {
        if let Some(staged) = &self.staged {
            return Ok(staged.round_weight_bytes);
        }
        let hidden = u64::try_from(self.hidden_size)?;
        let inter = u64::try_from(self.intermediate_size)?;
        let layers = u64::try_from(self.num_hidden_layers)?;
        let q_dim = u64::try_from(
            self.num_attention_heads
                .checked_mul(self.head_dim)
                .context("DSpark query width overflow")?,
        )?;
        let kv_dim = u64::try_from(self.kv_dim())?;
        let head_dim = u64::try_from(self.head_dim)?;
        let vocab = u64::try_from(self.vocab_size)?;
        let rank = u64::try_from(self.markov_rank)?;
        let capture = u64::try_from(self.capture_width())?;
        let block_rows = u64::try_from(self.block_size)?;
        let inject_elems = capture
            .checked_mul(hidden)
            .and_then(|n| n.checked_add(hidden))
            .and_then(|n| {
                let per_layer = kv_dim
                    .checked_mul(2)
                    .and_then(|kv2| kv2.checked_mul(hidden))
                    .and_then(|kv_proj| kv_proj.checked_add(head_dim))?;
                layers
                    .checked_mul(per_layer)
                    .and_then(|all| n.checked_add(all))
            })
            .context("DSpark inject weight element overflow")?;
        let layer_elems = u64::try_from(self.qkv_dim())?
            .checked_mul(hidden)
            .and_then(|qkv| q_dim.checked_mul(hidden).and_then(|o| qkv.checked_add(o)))
            .and_then(|attn| {
                inter
                    .checked_mul(3)
                    .and_then(|ffn_w| ffn_w.checked_mul(hidden))
                    .and_then(|ffn| attn.checked_add(ffn))
            })
            .and_then(|body| {
                hidden
                    .checked_mul(2)
                    .and_then(|hn| head_dim.checked_mul(2).and_then(|qn| hn.checked_add(qn)))
                    .and_then(|norms| body.checked_add(norms))
            })
            .context("DSpark block layer element overflow")?;
        let head_elems = vocab
            .checked_mul(hidden)
            .and_then(|lm| lm.checked_add(hidden))
            .context("DSpark lm_head element overflow")?;
        let markov_step = vocab
            .checked_mul(rank)
            .and_then(|w2| w2.checked_add(rank))
            .context("DSpark Markov step element overflow")?;
        let markov_elems = block_rows
            .checked_mul(markov_step)
            .and_then(|all| {
                hidden
                    .checked_add(rank)
                    .and_then(|conf| all.checked_add(conf))
            })
            .context("DSpark Markov total element overflow")?;
        layers
            .checked_mul(layer_elems)
            .and_then(|body| body.checked_add(inject_elems))
            .and_then(|n| n.checked_add(head_elems))
            .and_then(|n| n.checked_add(markov_elems))
            .and_then(|elems| elems.checked_mul(2))
            .context("DSpark round weight byte overflow")
    }
    pub fn rejection_replay_bytes(&self, spec: &crate::model_spec::ModelSpec) -> Result<u64> {
        let gdn_layers = u64::try_from(
            spec.layers
                .iter()
                .filter(|layer| layer.mixer == crate::model_spec::Mixer::Gdn)
                .count(),
        )?;
        let gdn_bytes = if gdn_layers > 0 {
            let gdn = crate::plan::op_contract::GdnSpec::from_model(spec)?;
            let input_row = gdn.input_row_bytes()?;
            gdn.image_bytes()?
                .checked_mul(4)
                .and_then(|state| state.checked_add(input_row))
                .and_then(|per_layer| per_layer.checked_mul(gdn_layers))
                .context("DSpark GDN rejection replay overflow")?
        } else {
            0
        };
        let attn_layers = u64::try_from(
            spec.layers
                .iter()
                .filter(|layer| layer.mixer == crate::model_spec::Mixer::FullAttention)
                .count(),
        )?;
        let target_kv_row = u64::from(spec.kv_heads)
            .checked_mul(u64::from(spec.head_dim))
            .and_then(|elems| elems.checked_mul(4))
            .and_then(|row| row.checked_mul(attn_layers))
            .context("DSpark target KV rollback byte overflow")?;
        let draft_layers = u64::try_from(self.num_hidden_layers)?;
        let draft_kv_row = u64::try_from(self.kv_dim())?
            .checked_mul(4)
            .and_then(|row| row.checked_mul(draft_layers))
            .context("DSpark draft KV rollback byte overflow")?;
        let target_kv_x2 = target_kv_row
            .checked_mul(2)
            .context("target KV rollback x2")?;
        let draft_kv_x2 = draft_kv_row
            .checked_mul(2)
            .context("draft KV rollback x2")?;
        gdn_bytes
            .checked_add(target_kv_x2)
            .and_then(|n| n.checked_add(draft_kv_x2))
            .context("DSpark rejection replay byte overflow")
    }
    pub fn read(path: &Path, target: &Config) -> Result<Self> {
        let value = read_config(path)?;
        if value.get("model_type").and_then(serde_json::Value::as_str) == Some("deepseek_v41") {
            let spec = crate::model_spec::ModelSpec::read(path)?;
            ensure!(
                spec.hidden as usize == target.hidden_size
                    && spec.vocab as usize == target.vocab_size
                    && spec.layers.len() == target.num_hidden_layers,
                "DSpark/target geometry mismatch"
            );
            let mapped = crate::format::checkpoint::MappedCheckpoint::open(path)?;
            let manifest =
                mapped.manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
            return Self::in_checkpoint(&spec, &manifest);
        }
        let c: Self = serde_json::from_value(value)?;
        ensure!(
            c.model_type == "qwen3" && c.architectures == ["Qwen3DSparkModel"],
            "unsupported DSpark architecture"
        );
        ensure!(c.dtype == "bfloat16", "DSpark dtype must be bfloat16");
        ensure!(
            c.hidden_size == target.hidden_size,
            "DSpark/target hidden_size mismatch"
        );
        ensure!(
            matches!(
                (c.num_attention_heads, c.num_key_value_heads, c.head_dim),
                (16, 2, 128) | (8, 2, 256)
            ) && c.num_attention_heads.checked_mul(c.head_dim) == Some(c.hidden_size),
            "unsupported DSpark attention geometry"
        );
        ensure!(
            c.intermediate_size > 0 && c.intermediate_size.is_multiple_of(256),
            "unsupported DSpark intermediate_size"
        );
        ensure!(
            c.vocab_size == target.vocab_size,
            "DSpark shared vocabulary mismatch"
        );
        ensure!(
            c.draft_vocab_size == c.vocab_size,
            "DSpark draft_vocab_size differs from vocab_size"
        );
        ensure!(
            c.num_hidden_layers == 5 && c.markov_rank == 256,
            "DSpark requires five layers and Markov rank256"
        );
        let row_limit = if c.head_dim == 128 { 8 } else { 64 };
        ensure!(
            (1..=row_limit).contains(&c.block_size),
            "DSpark block_size exceeds its attention geometry row limit {row_limit}"
        );
        ensure!(
            c.block_size.checked_mul(c.vocab_size).is_some()
                && c.vocab_size <= i32::MAX as usize
                && c.capture_width().checked_mul(c.hidden_size).is_some(),
            "DSpark tensor extent overflow"
        );
        ensure!(
            c.num_target_layers == target.num_hidden_layers,
            "invalid target hidden capture layers"
        );
        check_capture_layers(&c.target_layer_ids, target.num_hidden_layers, 5)?;
        ensure!(
            (c.mask_token_id as usize) < target.vocab_size
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0,
            "invalid DSpark mask token or RMSNorm epsilon"
        );
        ensure!(
            c.projector_type == "dspark" && c.markov_head_type == "vanilla",
            "unsupported DSpark projector or Markov head"
        );
        ensure!(
            c.rope_parameters.rope_type == "default"
                && c.rope_parameters.rope_theta.is_finite()
                && c.rope_parameters.rope_theta > 0.0
                && c.rope_parameters.rope_dim.unwrap_or(c.head_dim) == c.head_dim,
            "DSpark requires default full-head rotary geometry"
        );
        if c.head_dim == 256 {
            crate::plan::op_contract::FullAttentionSpec {
                hq: c.num_attention_heads as u32,
                hkv: c.num_key_value_heads as u32,
                d: c.head_dim as u32,
                scale: (c.head_dim as f32).sqrt().recip(),
                rms_eps: c.rms_norm_eps,
                rope_theta: c.rope_parameters.rope_theta,
                rotary_dim: c.head_dim as u32,
                round_partial_rope: false,
            }
            .validate()
            .context("unsupported DSpark full-attention parameters")?;
        }
        Ok(c)
    }
}

fn read_config(path: &Path) -> Result<serde_json::Value> {
    let path = path.join("config.json");
    let mut value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("read draft config {}", path.display()))?,
    )?;
    if let Some(nested) = value.get("dflash_config").cloned() {
        let fields = nested.as_object().context("invalid DSpark dflash_config")?;
        for name in fields.keys() {
            ensure!(
                matches!(
                    name.as_str(),
                    "target_layer_ids"
                        | "mask_token_id"
                        | "markov_rank"
                        | "markov_head_type"
                        | "projector_type"
                        | "attention_mode"
                        | "enable_confidence_head"
                        | "confidence_head_with_markov"
                        | "confidence_head_alpha"
                ),
                "unknown DSpark dflash_config field {name}"
            );
        }
        let root = value.as_object_mut().context("invalid DSpark config")?;
        for name in [
            "target_layer_ids",
            "mask_token_id",
            "markov_rank",
            "markov_head_type",
            "projector_type",
            "attention_mode",
            "enable_confidence_head",
            "confidence_head_with_markov",
            "confidence_head_alpha",
        ] {
            if let Some(field) = fields.get(name) {
                if let Some(existing) = root.get(name) {
                    ensure!(
                        name != "target_layer_ids" && existing == field,
                        "ambiguous DSpark config field {name}"
                    );
                }
                root.insert(name.into(), field.clone());
            }
        }
    }
    for (name, expected) in [
        ("attention_mode", serde_json::json!("gqa")),
        ("enable_confidence_head", serde_json::json!(true)),
        ("confidence_head_with_markov", serde_json::json!(true)),
        ("attention_bias", serde_json::json!(false)),
        ("mlp_bias", serde_json::json!(false)),
        ("hidden_act", serde_json::json!("silu")),
        ("sliding_window", serde_json::Value::Null),
        ("use_sliding_window", serde_json::json!(false)),
        ("tie_word_embeddings", serde_json::json!(false)),
    ] {
        if let Some(actual) = value.get(name) {
            ensure!(*actual == expected, "unsupported DSpark {name}");
        }
    }
    if let Some(alpha) = value.get("confidence_head_alpha") {
        ensure!(
            alpha.as_f64() == Some(1.0),
            "unsupported DSpark confidence_head_alpha"
        );
    }
    if let Some(types) = value.get("layer_types") {
        ensure!(
            types.as_array().is_some_and(|types| {
                value["num_hidden_layers"].as_u64() == Some(types.len() as u64)
                    && types.iter().all(|kind| kind == "full_attention")
            }),
            "unsupported DSpark layer_types"
        );
    }
    if let Some(rope) = value.get("rope_parameters") {
        serde_json::from_value::<Rope>(rope.clone()).context("invalid DSpark rope_parameters")?;
    }
    Ok(value)
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn read_capture_layers(path: &Path, target: &Config) -> Result<Vec<usize>> {
    let value = read_config(path)?;
    ensure!(
        value["architectures"] == serde_json::json!(["Qwen3DSparkModel"]),
        "unsupported capture draft architecture"
    );
    for (name, expected) in [
        ("hidden_size", target.hidden_size),
        ("vocab_size", target.vocab_size),
        ("num_target_layers", target.num_hidden_layers),
    ] {
        ensure!(
            value[name].as_u64() == Some(u64::try_from(expected)?),
            "capture draft/target {name} mismatch"
        );
    }
    let ids: Vec<usize> = serde_json::from_value(
        value
            .get("target_layer_ids")
            .context("DSpark target_layer_ids missing")?
            .clone(),
    )?;
    check_capture_layers(&ids, target.num_hidden_layers, 5)?;
    Ok(ids)
}

fn check_capture_layers(ids: &[usize], target_layers: usize, expected: usize) -> Result<()> {
    ensure!(
        ids.len() == expected && ids.iter().all(|&i| i < target_layers),
        "invalid target hidden capture layers"
    );
    for (index, &id) in ids.iter().enumerate() {
        ensure!(
            !ids[..index].contains(&id),
            "duplicate target hidden capture layer {id}"
        );
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Accept {
    pub proposals: usize,
    pub bonus: u32,
}

pub fn select_verify_rows(
    confidences: &[f32],
    min_rows: usize,
    schedule: &VerifyCostSchedule,
) -> Result<usize> {
    ensure!(
        min_rows >= MIN_MOE_VERIFY_ROWS
            && min_rows <= schedule.max_rows
            && schedule.max_rows <= MAX_MOE_VERIFY_ROWS
            && schedule.max_rows <= confidences.len() + 1
            && schedule.step_tau.is_finite()
            && (0.0..=1.0).contains(&schedule.step_tau)
            && schedule
                .min_survival
                .iter()
                .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            && confidences.iter().all(|v| (0.0..=1.0).contains(v)),
        "invalid DSpark verify row selection min_rows={min_rows} max_rows={} confidences={} step_tau={}",
        schedule.max_rows,
        confidences.len(),
        schedule.step_tau
    );
    let mut rows = 1usize;
    let mut survival = 1.0f32;
    for (idx, &c) in confidences.iter().take(schedule.max_rows - 1).enumerate() {
        let next_rows = idx + 2;
        survival *= c;
        if c < schedule.step_tau || survival < schedule.min_survival[next_rows - 1] {
            break;
        }
        rows = next_rows;
    }
    Ok(rows.max(min_rows))
}

pub fn accept(proposals: &[u32], predictions: &[u32]) -> Result<Accept> {
    ensure!(
        predictions.len() == proposals.len() + 1,
        "verification must contain anchor plus proposals"
    );
    let matched = proposals
        .iter()
        .zip(predictions)
        .take_while(|(p, t)| p == t)
        .count();
    Ok(Accept {
        proposals: matched,
        bonus: predictions[matched],
    })
}

#[cfg(test)]
mod tests;

#[derive(Debug, serde::Serialize)]
pub struct Round {
    pub logits_rows: Vec<usize>,
    pub proposals: Vec<u32>,
    pub predictions: Vec<u32>,
    pub accepted: usize,
    pub committed: usize,
    pub output: Vec<u32>,
    pub position: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub inject_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree: Option<TreeTiming>,
}

#[derive(Debug, serde::Serialize)]
pub struct TreeTiming {
    pub builder: crate::backend::TreeBuilder,
    pub base_ms: f64,
    pub build_ms: f64,
    pub waves: usize,
    pub requests: usize,
    pub used_requests: usize,
    pub batch_sizes: Vec<usize>,
    pub compared_serial: bool,
}
