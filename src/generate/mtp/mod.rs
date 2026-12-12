//! Q38 MTP row, identity and allocation contracts, independent of CUDA execution.
use crate::model_spec::Architecture;
use crate::model_spec::ModelSpec;
use crate::plan::op_contract::AttentionWorkspace;
use crate::plan::op_contract::ExecutionPhase;
use crate::plan::work_layout::RowWorkSpec;
use anyhow::{Context, Result, ensure};

pub mod batched;
pub mod transaction;

pub(crate) const MAX_VERIFY_ROWS: usize = 5;

/// Target verification used for a complete MTP request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum VerifyPolicy {
    #[default]
    Batched,
}

pub fn check_request(prompt: usize, count: usize, capacity: usize) -> Result<()> {
    ensure!(
        prompt > 0 && count > 0 && prompt.checked_add(count).is_some_and(|n| n <= capacity),
        "MTP request needs a nonempty prompt, positive output count and a reserved next-token slot"
    );
    Ok(())
}

/// Token publication times exclude model setup and graph capture.
pub struct Output {
    pub ids: Vec<u32>,
    pub load_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MtpOptions {
    pub depth: usize,
    pub hidden_tap: MtpHiddenTap,
    pub recurrent_tap: MtpRecurrentTap,
    pub graph: bool,
}
impl MtpOptions {
    pub fn validate(self) -> Result<()> {
        self.verify_rows(None).map(|_| ())
    }

    pub(crate) fn verify_rows(self, chunk: Option<usize>) -> Result<usize> {
        ensure!(
            (1..MAX_VERIFY_ROWS).contains(&self.depth),
            "MTP chain depth must be 1..=4"
        );
        let rows = self.depth + 1;
        if let Some(chunk) = chunk {
            ensure!(
                chunk >= rows,
                "MTP chunk {chunk} cannot fit {rows} verification rows for depth {}",
                self.depth
            );
        }
        Ok(rows)
    }
}

pub const HIDDEN: usize = 5120;
pub const VOCAB: usize = 248320;
pub const WEIGHT_BYTES: usize = 477_199_744;
pub const PROBE_WEIGHT_BYTES: usize = WEIGHT_BYTES + 2 * VOCAB * HIDDEN * 2;
pub const ARENA_BYTES: usize = 744_488_960;
pub const KV_ROW_BYTES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MtpHiddenTap {
    PreFinalNorm,
    PostFinalNorm,
}
impl MtpHiddenTap {
    pub fn fixture_key(self) -> &'static str {
        match self {
            Self::PreFinalNorm => "target.head_input.prenorm",
            Self::PostFinalNorm => "target.head_input.postnorm",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MtpRecurrentTap {
    PreMtpNorm,
    PostMtpNorm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpPlan {
    pub hidden_tap: MtpHiddenTap,
    pub recurrent_tap: MtpRecurrentTap,
    pub max_rows: usize,
    pub capacity: usize,
    pub phase: ExecutionPhase,
}
impl MtpPlan {
    pub const CONTRACT: &'static str = "q38-mtp-v1-emb-hidden-rope-j-slot-jminus1-rms1plusw";
    pub fn validate(&self, spec: &ModelSpec) -> Result<()> {
        ensure!(
            spec.architecture == Architecture::Qwen35Text
                && spec.hidden as usize == HIDDEN
                && spec.vocab as usize == VOCAB
                && spec.intermediate == 17408
                && spec.q_heads == 24
                && spec.kv_heads == 4
                && spec.head_dim == 256
                && spec.q_width == 6144
                && spec.rotary_dim == 64
                && spec.rms_eps == 1e-6
                && spec.rope_theta == 1e7,
            "MTP requires Q38 geometry"
        );
        ensure!(
            self.capacity >= 32
                && self.capacity <= spec.max_position as usize
                && self.capacity < i32::MAX as usize,
            "invalid MTP capacity/absolute position range"
        );
        ensure!(
            self.max_rows > 0
                && self.max_rows <= self.capacity
                && (self.phase != ExecutionPhase::Decode || self.max_rows == 1),
            "invalid MTP rows/phase"
        );
        Ok(())
    }
    pub fn check_rows(&self, prefix: usize, rows: usize) -> Result<()> {
        ensure!(
            rows > 0
                && rows <= self.max_rows
                && prefix
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.capacity),
            "MTP write exceeds plan/cache capacity"
        );
        Ok(())
    }
    pub fn check_absolute_rows(
        &self,
        prefix: usize,
        rows: usize,
        max_position: usize,
    ) -> Result<()> {
        self.check_rows(prefix, rows)?;
        ensure!(
            prefix
                .checked_add(rows)
                .is_some_and(|last| last < max_position),
            "MTP shifted absolute position exceeds model limit"
        );
        Ok(())
    }
    pub fn key_chunk(&self) -> u32 {
        256.min(u32::try_from(self.capacity / 32 * 32).unwrap_or(u32::MAX))
    }
    pub fn memory(&self, spec: &ModelSpec) -> Result<MtpMemory> {
        self.memory_with_head_rows(spec, self.max_rows)
    }
    pub fn memory_with_head_rows(&self, spec: &ModelSpec, head_rows: usize) -> Result<MtpMemory> {
        self.validate(spec)?;
        ensure!(
            head_rows > 0 && head_rows <= self.max_rows,
            "invalid MTP head capacity"
        );
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .context("MTP memory multiplication overflow")
        };
        let rows = self.max_rows;
        let kv = mul(self.capacity, KV_ROW_BYTES)?;
        let row_work = mul(rows, runtime_row_bytes(spec)?)?;
        // Work includes one logits row plus token/position/length. Extra storage
        // holds concat, embedding, incoming hidden, all-row head and positions.
        let extra = mul(head_rows, VOCAB * 2)?;
        let fixed = VOCAB * 2 + 12 + 64 * 8 + 32 + 8;
        let scratch = scratch_bytes(self.capacity, rows)?;
        let blas = 4 * 1024 * 1024;
        let total = [
            PROBE_WEIGHT_BYTES,
            ARENA_BYTES,
            kv,
            row_work,
            extra,
            fixed,
            scratch,
            blas,
        ]
        .into_iter()
        .try_fold(0usize, |a, b| {
            a.checked_add(b).context("MTP total memory overflow")
        })?;
        Ok(MtpMemory {
            weights: PROBE_WEIGHT_BYTES,
            arena: ARENA_BYTES,
            kv,
            work: row_work + extra + fixed,
            scratch,
            blas,
            total,
        })
    }
}

fn runtime_row_bytes(spec: &ModelSpec) -> Result<usize> {
    RowWorkSpec::new(spec)?
        .row_bytes()?
        .checked_add(4 * HIDDEN * 2 + 3 * 4 + 24 * 4)
        .context("MTP runtime row bytes overflow")
}
fn scratch_bytes(capacity: usize, rows: usize) -> Result<usize> {
    ensure!(capacity >= 32, "MTP scratch capacity below 32");
    let cap_u32 = u32::try_from(capacity).context("MTP scratch capacity exceeds u32")?;
    let prep = rows
        .checked_mul(2048)
        .and_then(|n| n.checked_add(255))
        .context("MTP scratch overflow")?
        & !255;
    let repair = usize::try_from(
        AttentionWorkspace::new(
            &crate::plan::op_contract::FullAttentionSpec::q38(),
            rows.min(4) as u32,
            cap_u32,
            256.min(cap_u32 / 32 * 32),
        )?
        .bytes,
    )?;
    Ok(prep.max(repair))
}
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) struct AttachmentBudget {
    pub fixed_bytes: usize,
    pub row_bytes: usize,
    capacity: usize,
}
#[cfg(any(feature = "cuda", feature = "rocm", test))]
impl AttachmentBudget {
    pub fn new(spec: &ModelSpec, capacity: usize) -> Result<Self> {
        let row_bytes = runtime_row_bytes(spec)?
            .checked_add(2 * HIDDEN * 2)
            .context("MTP bootstrap row overflow")?;
        let scratch = scratch_bytes(capacity, 1)?;
        let fixed_bytes = attachment_bytes(spec, capacity, 1, true)?
            .checked_sub(row_bytes)
            .and_then(|n| n.checked_sub(scratch))
            .context("MTP fixed budget underflow")?;
        Ok(Self {
            fixed_bytes,
            row_bytes,
            capacity,
        })
    }
    pub fn workspace(&self, rows: usize) -> Result<usize> {
        scratch_bytes(self.capacity, rows)
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn checkpoint_bytes(spec: &ModelSpec, rows: usize) -> Result<usize> {
    use crate::model_spec::Mixer;
    use crate::plan::op_contract::GdnSpec;
    ensure!(rows > 0, "empty checkpoint window");
    if spec.architecture == Architecture::DeepseekV41 {
        let ds = spec
            .deepseek_v41
            .as_ref()
            .context("latent journal model geometry")?;
        ensure!(
            spec.head_dim == 512 && rows <= ds.window_size as usize,
            "latent journal ring geometry"
        );
        let mut bytes = 36usize;
        for _ in &spec.layers {
            bytes = rows
                .checked_mul(528)
                .and_then(|n| bytes.checked_add(n))
                .context("latent ring journal bytes overflow")?;
        }
        for &owner in &ds.kv_source_layer_ids {
            if owner as usize >= spec.layers.len() {
                continue;
            }
            let ratio =
                usize::from(*ds.compress_ratios.get(owner as usize).with_context(|| {
                    format!("missing compress ratio for KV owner layer {owner}")
                })?);
            if ratio == 0 {
                continue;
            }
            bytes = rows
                .div_ceil(ratio)
                .checked_mul(356)
                .and_then(|n| n.checked_add(8192 + 24))
                .and_then(|n| bytes.checked_add(n))
                .context("compressed journal bytes overflow")?;
        }
        for &owner in &ds.index_source_layer_ids {
            if owner as usize >= spec.layers.len() {
                continue;
            }
            let ratio = *ds
                .compress_ratios
                .get(owner as usize)
                .with_context(|| format!("missing compress ratio for index owner layer {owner}"))?;
            if ratio == 0 {
                continue;
            }
            bytes = rows
                .checked_mul(ds.selection.index_topk as usize)
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_add(20))
                .and_then(|n| bytes.checked_add(n))
                .context("selection journal bytes overflow")?;
        }
        return rows
            .checked_mul(ds.selection.candidate_topk_blocks as usize)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(24))
            .and_then(|n| bytes.checked_add(n))
            .context("candidate journal bytes overflow");
    }
    let kv = rows
        .checked_mul(spec.kv_heads as usize)
        .and_then(|n| n.checked_mul(spec.head_dim as usize))
        .and_then(|n| n.checked_mul(4))
        .context("checkpoint KV overflow")?;
    let gdn = if spec.layers.iter().any(|l| l.mixer == Mixer::Gdn) {
        let g = GdnSpec::from_model(spec)?;
        usize::try_from(g.image_bytes()?)?
    } else {
        0
    };
    let mut bytes: usize = if spec.gdn.is_some() { 36 } else { 4 };
    for layer in &spec.layers {
        bytes = bytes
            .checked_add(match layer.mixer {
                Mixer::FullAttention => kv,
                Mixer::Gdn => gdn,
            })
            .context("checkpoint byte count overflow")?;
    }
    Ok(bytes)
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn component_spec(spec: &ModelSpec) -> Result<ModelSpec> {
    let mut component = spec.clone();
    let ffn = if spec.moe.is_some() {
        crate::model_spec::FfnKind::Moe
    } else {
        crate::model_spec::FfnKind::Dense
    };
    component.layers = vec![crate::model_spec::LayerPlan {
        geometry: None,
        mixer: crate::model_spec::Mixer::FullAttention,
        state_index: 0,
        rope: true,
        sliding_window: None,
        ffn,
    }];
    if spec.architecture == crate::model_spec::Architecture::Glm5Next {
        component.gdn = None;
    }
    Ok(component)
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn snapshot_bytes_for_rows(spec: &ModelSpec, verify_rows: usize) -> Result<usize> {
    ensure!(
        (2..=MAX_VERIFY_ROWS).contains(&verify_rows),
        "invalid MTP snapshot verify_rows={verify_rows}"
    );
    let layers = spec
        .layers
        .iter()
        .filter(|l| l.mixer == crate::model_spec::Mixer::Gdn)
        .count();
    if layers == 0 {
        return Ok(0);
    }
    let g = crate::plan::op_contract::GdnSpec::from_model(spec)?;
    usize::try_from(
        g.image_bytes()?
            .checked_mul((verify_rows - 1) as u64)
            .context("snapshot byte overflow")?,
    )?
    .checked_mul(layers)
    .context("snapshot layer byte overflow")
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn snapshot_bytes(spec: &ModelSpec) -> Result<usize> {
    snapshot_bytes_for_rows(spec, MAX_VERIFY_ROWS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(any(feature = "cuda", test))]
pub(crate) struct GlmMtpCommitPlan {
    pub accepted: usize,
    pub consumed: usize,
    pub next_position: usize,
    pub dsa_committed_keys: usize,
    pub select_prefix_rows: Option<usize>,
    pub replay_target_passes: usize,
    pub commit_mtp_row0: bool,
    pub carry_verify_row1_hidden: bool,
    pub next_pending_token: u32,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn glm_mtp_commit_plan(
    start_pos: usize,
    draft_token: u32,
    v0: u32,
    v1: u32,
    terminal_v0: bool,
) -> GlmMtpCommitPlan {
    if draft_token == v0 && !terminal_v0 {
        GlmMtpCommitPlan {
            accepted: 1,
            consumed: 2,
            next_position: start_pos + 2,
            dsa_committed_keys: start_pos + 2,
            select_prefix_rows: None,
            replay_target_passes: 0,
            commit_mtp_row0: true,
            carry_verify_row1_hidden: true,
            next_pending_token: v1,
        }
    } else {
        GlmMtpCommitPlan {
            accepted: 0,
            consumed: 1,
            next_position: start_pos + 1,
            dsa_committed_keys: start_pos + 1,
            select_prefix_rows: Some(1),
            replay_target_passes: 0,
            commit_mtp_row0: false,
            carry_verify_row1_hidden: false,
            next_pending_token: v0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(any(feature = "cuda", test))]
pub(crate) struct GlmMtpDsaTruncation {
    pub restore_slots: Vec<usize>,
    pub incomplete_pool: Option<usize>,
    pub restore_pools: Vec<usize>,
    pub meta: crate::plan::op_contract::DsaMeta,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn glm_mtp_dense_indices(position: usize) -> Option<Vec<i32>> {
    let width = crate::plan::op_contract::DsaSpec::glm53().selected_width() as usize;
    if position >= width {
        return None;
    }
    let mut indices = vec![-1; width];
    for (i, item) in indices.iter_mut().take(position + 1).enumerate() {
        *item = i as i32;
    }
    Some(indices)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn glm_mtp_dsa_truncation(
    spec: crate::plan::op_contract::DsaSpec,
    capacity: usize,
    prefix: usize,
    active_rows: usize,
    accepted: usize,
) -> Result<GlmMtpDsaTruncation> {
    spec.validate()?;
    let cap_u32 = u32::try_from(capacity)?;
    ensure!(
        accepted > 0
            && accepted < active_rows
            && prefix
                .checked_add(active_rows)
                .is_some_and(|end| end <= capacity),
        "invalid DSA prefix truncation prefix={prefix} active_rows={active_rows} accepted={accepted} capacity={capacity}"
    );
    let pool_size = spec.pool as usize;
    let pool_cap = spec.pool_capacity(cap_u32) as usize;
    ensure!(
        pool_size > 0 && pool_cap > 0,
        "invalid DSA pool geometry pool={pool_size} pool_cap={pool_cap}"
    );
    let restore_slots = (accepted..active_rows)
        .map(|row| (prefix + row) % capacity)
        .collect();
    let new_keys = prefix + accepted;
    let verified_keys = prefix + active_rows;
    let incomplete_pool =
        (!new_keys.is_multiple_of(pool_size)).then_some((new_keys / pool_size) % pool_cap);
    let restore_pools = (new_keys.div_ceil(pool_size)..verified_keys.div_ceil(pool_size))
        .map(|p| p % pool_cap)
        .collect();
    let meta = crate::plan::op_contract::DsaMeta {
        prefix: i32::try_from(prefix)?,
        valid_rows: i32::try_from(accepted)?,
        key_count: i32::try_from(new_keys)?,
        capacity: i32::try_from(capacity)?,
        first_key: 0,
        reserved: [0; 3],
    };
    meta.validate(cap_u32)?;
    Ok(GlmMtpDsaTruncation {
        restore_slots,
        incomplete_pool,
        restore_pools,
        meta,
    })
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn glm_mtp_break_even_alpha(
    b_draft: u64,
    mean_b_verify: f64,
    b_step1: u64,
    replay_on_reject: bool,
) -> f64 {
    if replay_on_reject {
        (b_draft as f64 + mean_b_verify) / (2.0 * b_step1 as f64)
    } else {
        (b_draft as f64 + mean_b_verify) / b_step1 as f64 - 1.0
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn glm_attachment_bytes(
    spec: &ModelSpec,
    capacity: usize,
    verify_rows: usize,
) -> Result<usize> {
    ensure!(
        spec.architecture == Architecture::Glm5Next,
        "GLM MTP attachment requires Glm5Next"
    );
    let dsa = crate::plan::op_contract::DsaSpec::from_model(spec)?;
    let gdn = crate::plan::op_contract::GdnSpec::from_model(spec)?;
    let moe = spec.moe.context("GLM MoE specification missing")?;
    let h = spec.hidden as usize;
    let vocab = spec.vocab as usize;
    let inter = moe.expert_intermediate as usize;
    let experts = moe.experts as usize;
    let top_k = moe.experts_per_tok as usize;
    let dsa_bytes = usize::try_from(dsa.state_bytes(u32::try_from(capacity)?)?)?;
    let gdn_bytes = usize::try_from(gdn.image_bytes()?)?;
    let gdn_layers = spec
        .layers
        .iter()
        .filter(|l| l.mixer == crate::model_spec::Mixer::Gdn)
        .count();
    let dsa_layers = spec.layers.len() - gdn_layers;
    let mul = |a: usize, b: usize| a.checked_mul(b).context("GLM MTP attachment byte overflow");
    let add = |a: usize, b: usize| a.checked_add(b).context("GLM MTP attachment byte overflow");
    let sum_all =
        |items: &[usize]| -> Result<usize> { items.iter().copied().try_fold(0usize, add) };
    let h_blocks = h.div_ceil(128);
    let inter_blocks = inter.div_ceil(128);
    let expert_proj_bytes = add(mul(inter, h)?, mul(mul(inter_blocks, h_blocks)?, 4)?)?;
    let runtime_weights_bf16 = sum_all(&[
        mul(5, h)?,
        mul(h, mul(2, h)?)?,
        mul(512, h)?,
        512,
        32768 * 512,
        mul(1536, h)?,
        1536,
        16384 * 1536,
        mul(h, 16384)?,
        mul(experts, h)?,
        4096 * 1536,
        mul(256, h)?,
        mul(32, h)?,
        2 * 128,
        4 * 128,
    ])?;
    let runtime_weights = sum_all(&[
        mul(runtime_weights_bf16, 2)?,
        mul(experts, 4)?,
        mul(3, expert_proj_bytes)?,
        mul(experts, 6 * 8)?,
        mul(experts, 4)?,
        mul(mul(top_k, 3)?, expert_proj_bytes)?,
    ])?;
    // The codes and scales of the shared down projection: the gate and the up projection of the shared
    // experts run on the codes and the scales of the plan, which native_moe_buffers counts.
    let native_moe_shared = add(inter, mul(inter_blocks, 4)?)?;
    // The buffers of the native plan for one row. The contributions are one buffer of top_k rows.
    let native_moe_buffers = sum_all(&[
        mul(experts, 4)?,
        mul(mul(2, top_k)?, 4)?,
        h,
        mul(h_blocks, 4)?,
        mul(mul(mul(3, top_k)?, inter)?, 2)?,
        mul(top_k, inter)?,
        mul(mul(top_k, inter_blocks)?, 4)?,
        mul(mul(top_k, h)?, 2)?,
        mul(mul(3, inter)?, 2)?,
        mul(h, 2)?,
        mul(mul(2, top_k)?, 4)?,
        2 * 8 * 4,
        4,
        4 * 1024 * 1024,
    ])?;
    let runtime_scratch = sum_all(&[
        mul(
            sum_all(&[mul(9, h)?, mul(2, h)?, 2 * 512, 2 * 1536, 2 * 16384])?,
            2,
        )?,
        mul(vocab, 4)?,
        2051 * 4,
        (4096 + 2 * 128 + 32 + 257) * 2,
        (2 * 512 + 1) * 4,
    ])?;
    let checkpoint_total = add(
        add(mul(gdn_layers, gdn_bytes)?, mul(dsa_layers, dsa_bytes)?)?,
        36,
    )?;
    let head_buf = add(mul(add(mul(4, h)?, vocab)?, 2)?, 8)?;
    sum_all(&[
        runtime_weights,
        native_moe_shared,
        native_moe_buffers,
        runtime_scratch,
        dsa_bytes,
        checkpoint_total,
        add(dsa_bytes, 4)?,
        snapshot_bytes_for_rows(spec, verify_rows)?,
        mul(mul(verify_rows, vocab)?, 4)?,
        head_buf,
    ])
}

/// Device bytes of one row of the GLM draft layer's prefill buffers: an id and eleven BF16
/// buffers, five of the hidden width, one of the double, two of the latent's, two of the index's
/// and the packed index row.
#[cfg(any(feature = "cuda", test))]
pub(crate) const GLM_PREFILL_ROW_BYTES: usize =
    std::mem::size_of::<u32>() + 2 * (7 * 4096 + 2 * 512 + 2 * 128 + 257);

/// The budget of the GLM MTP attachment where `spare` device bytes remain beyond its other
/// bytes and the BLAS handles: the rows of one batch of the draft layer's prefill, the prefill
/// chunk bounded by the capacity or fewer when the rows of `row_bytes` each must fit the spare
/// bytes, one row at least; and the bytes the attachment's allocation equals, `base_needed` and
/// the rows'.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn glm_prefill_budget(
    chunk: usize,
    capacity: usize,
    spare: usize,
    base_needed: usize,
    row_bytes: usize,
) -> Result<(usize, usize)> {
    ensure!(
        spare >= row_bytes,
        "GLM MTP attachment leaves {spare} bytes for the draft layer's prefill rows, fewer than the {row_bytes} of one row"
    );
    let rows = chunk.min(capacity).max(1).min(spare / row_bytes);
    let needed = base_needed
        .checked_add(rows * row_bytes)
        .context("GLM MTP attachment byte overflow")?;
    Ok((rows, needed))
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn batch_bytes(spec: &ModelSpec) -> Result<usize> {
    checkpoint_bytes(spec, 5)?
        .checked_add(snapshot_bytes(spec)?)
        .and_then(|n| n.checked_add((5 * VOCAB + 6 * HIDDEN) * 2 + 60))
        .context("MTP batch buffer overflow")
}

/// Additional resident and workspace bytes, excluding the Engine's shared BLAS.
/// The ordinary workspace planner applies its existing reserve to this total.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn attachment_bytes(
    spec: &ModelSpec,
    capacity: usize,
    rows: usize,
    batched: bool,
) -> Result<usize> {
    let plan = MtpPlan {
        hidden_tap: MtpHiddenTap::PostFinalNorm,
        recurrent_tap: MtpRecurrentTap::PostMtpNorm,
        max_rows: rows,
        capacity,
        phase: ExecutionPhase::Prefill,
    };
    let memory = plan.memory_with_head_rows(spec, 1)?;
    let bootstrap = rows
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .and_then(|n| n.checked_mul(HIDDEN * 2))
        .context("MTP bootstrap buffer overflow")?;
    [
        memory.total - memory.weights - memory.blas,
        WEIGHT_BYTES,
        checkpoint_bytes(spec, 5)?,
        checkpoint_bytes(&component_spec(spec)?, 5)?,
        bootstrap,
        (4 * HIDDEN + VOCAB) * 2 + 8,
        if batched { batch_bytes(spec)? } else { 0 },
    ]
    .into_iter()
    .try_fold(0usize, |sum, n| {
        sum.checked_add(n).context("MTP attachment byte overflow")
    })
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct MtpMemory {
    pub weights: usize,
    pub arena: usize,
    pub kv: usize,
    pub work: usize,
    pub scratch: usize,
    pub blas: usize,
    pub total: usize,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpRow {
    pub hidden_row: usize,
    pub token: u32,
    pub position: i32,
    pub slot: usize,
}
#[cfg(test)]
pub fn teacher_forced_rows(sequence: &[u32]) -> Result<Vec<MtpRow>> {
    ensure!(
        sequence.len() >= 2 && sequence.len() <= i32::MAX as usize,
        "MTP fixture needs at least two tokens within the position range"
    );
    ensure!(
        sequence.iter().all(|&t| (t as usize) < VOCAB),
        "MTP token outside vocabulary"
    );
    Ok(sequence
        .iter()
        .copied()
        .enumerate()
        .skip(1)
        .map(|(j, token)| MtpRow {
            hidden_row: j - 1,
            token,
            position: j as i32,
            slot: j - 1,
        })
        .collect())
}

#[cfg(test)]
mod tests;
