use super::*;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::linear::Fp8ScaleRef;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::ops::moe::decode::NativeMoeGeometry;
use crate::backend::gpu::ops::moe::decode::NativeMoeWeights;
use crate::model_spec::ModelSpec;
use crate::numerics::fp8::Fp8BlockScale;
use crate::numerics::fp8::Fp8ScaleLayout;
use std::path::Path;

pub(super) fn load_optional_bf16(
    checkpoint: &crate::format::checkpoint::MappedCheckpoint,
    name: &str,
) -> Result<Option<Vec<bf16>>> {
    if !checkpoint.contains(name) {
        return Ok(None);
    }
    let t = checkpoint
        .tensor(name)
        .with_context(|| format!("load {name}"))?;
    ensure!(
        t.dtype() == safetensors::Dtype::BF16,
        "{name}: expected BF16"
    );
    let (chunks, remainder) = t.data().as_chunks::<2>();
    ensure!(remainder.is_empty(), "{name}: odd BF16 byte length");
    let values: Vec<bf16> = chunks
        .iter()
        .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
        .collect();
    ensure!(
        crate::format::tensors::bf16_finite(&values),
        "{name}: non-finite BF16 weight"
    );
    Ok(Some(values))
}

impl GlmMtpRuntime {
    pub(crate) fn load(
        model_dir: &Path,
        device: &Device,
        route: &crate::backend::gpu::ops::moe::route::RouteHandles,
        standalone_weights: bool,
        capacity: usize,
        spec: &ModelSpec,
        prefill_rows: usize,
    ) -> Result<Self> {
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "GLM MTP requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        ensure!(
            prefill_rows > 0 && prefill_rows <= capacity,
            "GLM MTP prefill rows {prefill_rows} outside capacity {capacity}"
        );
        let capacity = u32::try_from(capacity).context("GLM MTP capacity")?;
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let stream = &device.stream;

        let norm_mod = cubin::module(&device.ctx, "norm")?;
        let rms_norm = norm_mod.load_function("rms_norm")?;

        let mtp_mod = cubin::module(&device.ctx, "glm_mtp")?;
        let concat_eh = mtp_mod.load_function("glm_mtp_concat_eh")?;
        let add = mtp_mod.load_function("glm_mtp_add")?;

        let checkpoint =
            crate::format::checkpoint::MappedCheckpoint::open_component(model_dir, "model")?;
        checkpoint.typed_headers()?;
        let get_st_bf16 = |name: &str| -> Result<Vec<bf16>> {
            let t = checkpoint.tensor(name)?;
            ensure!(
                t.dtype() == safetensors::Dtype::BF16,
                "{name}: expected BF16"
            );
            Ok(t.data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
                .collect())
        };
        let get_st_f32 = |name: &str| -> Result<Vec<f32>> {
            let t = checkpoint.tensor(name)?;
            ensure!(t.dtype() == safetensors::Dtype::F32, "{name}: expected F32");
            Ok(t.data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let get_st_slice_info = |name: &str| -> Result<GlmMtpSliceInfo> {
            let t = checkpoint.tensor(name)?;
            Ok(GlmMtpSliceInfo {
                address: t.data().as_ptr() as usize,
                len: t.data().len(),
            })
        };
        let slice_u8_init = |info: GlmMtpSliceInfo| -> &[u8] {
            // The immutable mapped range is owned by checkpoint.
            unsafe { std::slice::from_raw_parts(info.address as *const u8, info.len) }
        };

        let (routed_scaling_factor, swiglu_limit, rms_eps) = spec.glm_mtp_constants()?;

        let dsa_spec = DsaSpec::glm53();
        let dsa_plan = DsaPlan::new(&device.ctx, &device.info, dsa_spec, capacity, 1)?;
        let _standalone_dsa = if standalone_weights {
            Some(DsaState::new(dsa_spec, capacity, stream)?)
        } else {
            None
        };
        let kv_rows = GlmMtpKvRows::new(&device.ctx, &device.info, capacity, prefill_rows, stream)?;

        let enorm_w =
            stream.clone_htod(&get_st_bf16("model.language_model.layers.45.enorm.weight")?)?;
        let hnorm_w =
            stream.clone_htod(&get_st_bf16("model.language_model.layers.45.hnorm.weight")?)?;
        let eh_proj_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.eh_proj.weight",
        )?)?;
        let input_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.input_layernorm.weight",
        )?)?;

        let q_a_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.q_a_proj.weight",
            )?),
            &get_st_f32("model.language_model.layers.45.self_attn.q_a_proj.weight_scale_inv")?,
            1536,
            4096,
        ))?;
        let q_a_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.self_attn.q_a_layernorm.weight",
        )?)?;
        let q_b_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.q_b_proj.weight",
            )?),
            &get_st_f32("model.language_model.layers.45.self_attn.q_b_proj.weight_scale_inv")?,
            16384,
            1536,
        ))?;

        let kv_a_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa.weight",
            )?),
            &get_st_f32(
                "model.language_model.layers.45.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            )?,
            512,
            4096,
        ))?;
        let kv_a_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.self_attn.kv_a_layernorm.weight",
        )?)?;
        let kv_b_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.self_attn.kv_b_proj.weight",
        )?)?;

        let o_w = stream.clone_htod(&dequant_fp8_block_f32_host(
            slice_u8_init(get_st_slice_info(
                "model.language_model.layers.45.self_attn.o_proj.weight",
            )?),
            &get_st_f32("model.language_model.layers.45.self_attn.o_proj.weight_scale_inv")?,
            4096,
            16384,
        ))?;
        let post_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.post_attention_layernorm.weight",
        )?)?;

        let router_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.mlp.gate.weight",
        )?)?;
        let router_b = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.gate.e_score_correction_bias",
        )?)?;

        let sh_gate_codes = stream.clone_htod(slice_u8_init(get_st_slice_info(
            "model.language_model.layers.45.mlp.shared_experts.gate_proj.weight",
        )?))?;
        let sh_gate_scales = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.shared_experts.gate_proj.weight_scale_inv",
        )?)?;
        let sh_up_codes = stream.clone_htod(slice_u8_init(get_st_slice_info(
            "model.language_model.layers.45.mlp.shared_experts.up_proj.weight",
        )?))?;
        let sh_up_scales = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.shared_experts.up_proj.weight_scale_inv",
        )?)?;
        let sh_down_codes = stream.clone_htod(slice_u8_init(get_st_slice_info(
            "model.language_model.layers.45.mlp.shared_experts.down_proj.weight",
        )?))?;
        let sh_down_scales = stream.clone_htod(&get_st_f32(
            "model.language_model.layers.45.mlp.shared_experts.down_proj.weight_scale_inv",
        )?)?;

        let mut experts = Vec::with_capacity(288);
        for i in 0..288 {
            let gate_codes = get_st_slice_info(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.gate_proj.weight"
            ))?;
            let gate_scales = get_st_f32(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.gate_proj.weight_scale_inv"
            ))?;
            let up_codes = get_st_slice_info(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.up_proj.weight"
            ))?;
            let up_scales = get_st_f32(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.up_proj.weight_scale_inv"
            ))?;
            let down_codes = get_st_slice_info(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.down_proj.weight"
            ))?;
            let down_scales = get_st_f32(&format!(
                "model.language_model.layers.45.mlp.experts.{i}.down_proj.weight_scale_inv"
            ))?;
            experts.push(GlmMtpExpertHost {
                gate_codes,
                gate_scales,
                up_codes,
                up_scales,
                down_codes,
                down_scales,
            });
        }

        let mut slot_gate_codes = Vec::with_capacity(8);
        let mut slot_gate_scales = Vec::with_capacity(8);
        let mut slot_up_codes = Vec::with_capacity(8);
        let mut slot_up_scales = Vec::with_capacity(8);
        let mut slot_down_codes = Vec::with_capacity(8);
        let mut slot_down_scales = Vec::with_capacity(8);
        for _ in 0..8 {
            slot_gate_codes.push(stream.alloc_zeros::<u8>(2048 * 4096)?);
            slot_gate_scales.push(stream.alloc_zeros::<f32>(16 * 32)?);
            slot_up_codes.push(stream.alloc_zeros::<u8>(2048 * 4096)?);
            slot_up_scales.push(stream.alloc_zeros::<f32>(16 * 32)?);
            slot_down_codes.push(stream.alloc_zeros::<u8>(4096 * 2048)?);
            slot_down_scales.push(stream.alloc_zeros::<f32>(32 * 16)?);
        }

        let mut slots_host = vec![0u64; 288 * 6];
        let mut valid_host = vec![0u32; 288];

        for k in 0..8 {
            let exp = &experts[k];
            stream.memcpy_htod(slice_u8_init(exp.gate_codes), &mut slot_gate_codes[k])?;
            stream.memcpy_htod(&exp.gate_scales, &mut slot_gate_scales[k])?;
            stream.memcpy_htod(slice_u8_init(exp.up_codes), &mut slot_up_codes[k])?;
            stream.memcpy_htod(&exp.up_scales, &mut slot_up_scales[k])?;
            stream.memcpy_htod(slice_u8_init(exp.down_codes), &mut slot_down_codes[k])?;
            stream.memcpy_htod(&exp.down_scales, &mut slot_down_scales[k])?;

            let (gc_ptr, _) = slot_gate_codes[k].device_ptr(stream);
            let (gs_ptr, _) = slot_gate_scales[k].device_ptr(stream);
            let (uc_ptr, _) = slot_up_codes[k].device_ptr(stream);
            let (us_ptr, _) = slot_up_scales[k].device_ptr(stream);
            let (dc_ptr, _) = slot_down_codes[k].device_ptr(stream);
            let (ds_ptr, _) = slot_down_scales[k].device_ptr(stream);

            slots_host[k * 6] = gc_ptr;
            slots_host[k * 6 + 1] = gs_ptr;
            slots_host[k * 6 + 2] = uc_ptr;
            slots_host[k * 6 + 3] = us_ptr;
            slots_host[k * 6 + 4] = dc_ptr;
            slots_host[k * 6 + 5] = ds_ptr;
            valid_host[k] = 1;
        }

        let slots_buf = stream.clone_htod(&slots_host)?;
        let valid_buf = stream.clone_htod(&valid_host)?;

        let router_tensor = unsafe {
            Tensor::new(
                router_w.device_ptr(stream).0,
                [288, 4096],
                [4096, 1],
                288 * 4096 * 2,
            )?
        };
        let bias_tensor =
            unsafe { Tensor::new(router_b.device_ptr(stream).0, [1, 288], [288, 1], 288 * 4)? };
        let slots_tensor = unsafe {
            Tensor::new(
                slots_buf.device_ptr(stream).0,
                [288, 6],
                [6, 1],
                288 * 6 * 8,
            )?
        };
        let valid_tensor =
            unsafe { Tensor::new(valid_buf.device_ptr(stream).0, [288], [1], 288 * 4)? };

        let shared_gate = LinearWeightRef::Fp8 {
            codes: unsafe {
                Tensor::new(
                    sh_gate_codes.device_ptr(stream).0,
                    [2048, 4096],
                    [4096, 1],
                    2048 * 4096,
                )?
            },
            scale: Fp8ScaleRef::F32(unsafe {
                Tensor::new(
                    sh_gate_scales.device_ptr(stream).0,
                    [16, 32],
                    [32, 1],
                    16 * 32 * 4,
                )?
            }),
            layout: Fp8ScaleLayout::Block(
                Fp8BlockScale::new([128, 128], safetensors::Dtype::F32).unwrap(),
            ),
        };
        let shared_up = LinearWeightRef::Fp8 {
            codes: unsafe {
                Tensor::new(
                    sh_up_codes.device_ptr(stream).0,
                    [2048, 4096],
                    [4096, 1],
                    2048 * 4096,
                )?
            },
            scale: Fp8ScaleRef::F32(unsafe {
                Tensor::new(
                    sh_up_scales.device_ptr(stream).0,
                    [16, 32],
                    [32, 1],
                    16 * 32 * 4,
                )?
            }),
            layout: Fp8ScaleLayout::Block(
                Fp8BlockScale::new([128, 128], safetensors::Dtype::F32).unwrap(),
            ),
        };
        let shared_down = LinearWeightRef::Fp8 {
            codes: unsafe {
                Tensor::new(
                    sh_down_codes.device_ptr(stream).0,
                    [4096, 2048],
                    [2048, 1],
                    4096 * 2048,
                )?
            },
            scale: Fp8ScaleRef::F32(unsafe {
                Tensor::new(
                    sh_down_scales.device_ptr(stream).0,
                    [32, 16],
                    [16, 1],
                    32 * 16 * 4,
                )?
            }),
            layout: Fp8ScaleLayout::Block(
                Fp8BlockScale::new([128, 128], safetensors::Dtype::F32).unwrap(),
            ),
        };

        let geometry = NativeMoeGeometry {
            hidden: 4096,
            intermediate: 2048,
            experts: 288,
            top_k: 8,
            scaling: routed_scaling_factor,
            limit: swiglu_limit,
        };
        let weights = NativeMoeWeights {
            router: router_tensor,
            bias: bias_tensor,
            slots: slots_tensor,
            valid: valid_tensor,
            shared: [shared_gate, shared_up, shared_down],
        };
        let native_moe = NativeMoe::new(&device.ctx, stream, geometry, weights, 1, route)?;

        let head_norm_w = stream.clone_htod(&get_st_bf16(
            "model.language_model.layers.45.shared_head.norm.weight",
        )?)?;

        let _standalone_embed = if standalone_weights {
            load_optional_bf16(&checkpoint, "model.language_model.embed_tokens.weight")?
                .map(|v| {
                    stream
                        .clone_htod(&v)
                        .context("upload model.language_model.embed_tokens.weight")
                })
                .transpose()?
        } else {
            None
        };
        let standalone_head = if standalone_weights {
            load_optional_bf16(&checkpoint, "lm_head.weight")?
                .map(|v| stream.clone_htod(&v).context("upload lm_head.weight"))
                .transpose()?
        } else {
            None
        };

        let load_index = |suffix: &str| -> Result<CudaSlice<bf16>> {
            Ok(stream.clone_htod(&get_st_bf16(&format!(
                "model.language_model.layers.45.self_attn.indexer.{suffix}"
            ))?)?)
        };
        let index_wq = load_index("wq_b.weight")?;
        let index_wk = load_index("wk.weight")?;
        let index_gate = load_index("index_kpool_compress_gate")?;
        let index_weights = load_index("weights_proj.weight")?;
        let index_norm_w = load_index("k_norm.weight")?;
        let index_norm_b = load_index("k_norm.bias")?;
        let index_ape = load_index("index_kpool_compress_ape")?;
        Ok(Self {
            stream: stream.clone(),
            rms_norm,
            concat_eh,
            add,
            dsa_plan,
            native_moe,
            enorm_w,
            hnorm_w,
            eh_proj_w,
            input_norm_w,
            kv_a_w,
            kv_a_norm_w,
            kv_b_w,
            q_a_w,
            q_a_norm_w,
            q_b_w,
            o_w,
            post_norm_w,
            _router_w: router_w,
            _router_b: router_b,
            _sh_gate_codes: sh_gate_codes,
            _sh_gate_scales: sh_gate_scales,
            _sh_up_codes: sh_up_codes,
            _sh_up_scales: sh_up_scales,
            _sh_down_codes: sh_down_codes,
            _sh_down_scales: sh_down_scales,
            slots_buf,
            valid_buf,
            slots_host,
            valid_host,
            slot_gate_codes,
            slot_gate_scales,
            slot_up_codes,
            slot_up_scales,
            slot_down_codes,
            slot_down_scales,
            staged_slots: [
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
                Some(6),
                Some(7),
            ],
            experts,
            _checkpoint: checkpoint,
            head_norm_w,
            _standalone_embed,
            standalone_head,
            token_embed_buf: stream.alloc_zeros::<bf16>(4096)?,
            enorm_buf: stream.alloc_zeros::<bf16>(4096)?,
            target_hidden_buf: stream.alloc_zeros::<bf16>(4096)?,
            hnorm_buf: stream.alloc_zeros::<bf16>(4096)?,
            eh_buf: stream.alloc_zeros::<bf16>(8192)?,
            x_buf: stream.alloc_zeros::<bf16>(4096)?,
            x_norm_buf: stream.alloc_zeros::<bf16>(4096)?,
            kv_a_buf: stream.alloc_zeros::<bf16>(512)?,
            kv_latent_buf: stream.alloc_zeros::<bf16>(512)?,
            q_a_buf: stream.alloc_zeros::<bf16>(1536)?,
            q_a_norm_buf: stream.alloc_zeros::<bf16>(1536)?,
            q_b_buf: stream.alloc_zeros::<bf16>(16384)?,
            attn_out_buf: stream.alloc_zeros::<bf16>(16384)?,
            o_buf: stream.alloc_zeros::<bf16>(4096)?,
            moe_out_buf: stream.alloc_zeros::<bf16>(4096)?,
            head_norm_buf: stream.alloc_zeros::<bf16>(4096)?,
            logits_buf: stream.alloc_zeros::<f32>(154880)?,
            decisions: GlmMtpLogits::new(device, 154880, &device.info.arch)?,
            index_norm: CommonOpsRef::new(&device.ctx)?.norm,
            index_wq,
            index_wk,
            index_gate,
            index_weights,
            index_norm_w,
            index_norm_b,
            index_ape,
            index_q: stream.alloc_zeros(32 * 128)?,
            index_k: stream.alloc_zeros(128)?,
            index_g: stream.alloc_zeros(128)?,
            index_head_weights: stream.alloc_zeros(32)?,
            index_outputs: GlmDsaOutputs::new(1, stream)?,
            last_staged_experts: 0,
            rms_eps,
            kv_rows,
            _standalone_dsa,
        })
    }
}
