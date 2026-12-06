use super::*;
use anyhow::Result;

fn count_dot_precisions(mlir: &str) -> (usize, usize) {
    let mut f32_highest = 0usize;
    let mut bf16_default = 0usize;
    for line in mlir.lines() {
        if !line.contains("stablehlo.dot_general") {
            continue;
        }
        if line.contains("precision = [HIGHEST, HIGHEST]") {
            f32_highest += 1;
        } else if line.contains("precision = [DEFAULT, DEFAULT]") {
            bf16_default += 1;
        }
    }
    (f32_highest, bf16_default)
}

#[test]
fn emits_tiled_causal_gqa_qwen3_vl_and_refiner_and_fused_qkv_dit() -> Result<()> {
    // 1. Qwen3-VL causal Q+K-tiled native GQA with fused QKV & gate+up (6 BF16 dots vs 9).
    let qwen_causal = emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
        rows: 2044,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        kv_head_chunk: 2,
        q_tile: 256,
        k_tile: 256,
        rms_norm_eps: 1e-6,
        causal: true,
    })?;
    assert_eq!(count_dot_precisions(&qwen_causal), (0, 6));
    assert!(qwen_causal.contains("%wqkv: tensor<10240x5120xbf16>"));
    assert!(qwen_causal.contains("%wgate_up: tensor<51200x5120xbf16>"));
    assert!(qwen_causal.contains("tensor<2x8x256x256xf32>"));
    assert!(qwen_causal.contains("%ik_causal_lim = stablehlo.divide"));
    assert!(!qwen_causal.contains("%k_rep") && !qwen_causal.contains("%v_rep"));
    assert!(qwen_causal.contains("limit_indices = array<i64: 2, 8, 2044, 128>"));

    // kv_head_chunk == kv_heads omits outer head loop; non-causal omits %ik_causal_lim.
    let qwen_single = emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
        rows: 512,
        hidden: 5120,
        heads: 64,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 25600,
        kv_head_chunk: 8,
        q_tile: 256,
        k_tile: 256,
        rms_norm_eps: 1e-6,
        causal: false,
    })?;
    assert!(!qwen_single.contains("%attn_while"));
    assert!(!qwen_single.contains("%ik_causal_lim"));

    // 2. DiT token refiner Q+K-tiled with fused QKV and online LoRA (16 BF16 dots vs 20).
    let ref_tiled = emit_h3_dit_refiner_block_tiled(&DitRefinerTiledHloSpec {
        rows: 2044,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 512,
        lora_rank: 128,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_eq!(count_dot_precisions(&ref_tiled), (0, 16));
    assert!(ref_tiled.contains("%wqkv: tensor<21504x5376xbf16>"));
    assert!(ref_tiled.contains("%wqkv_a: tensor<384x5376xbf16>"));
    assert!(ref_tiled.contains("tensor<2x1x256x512xf32>"));

    // 3. Fused-QKV H3 Video DiT block targeting v6e (q_tile=1024, k_tile=2048, hc=1).
    let dit_v6 = emit_h3_dit_block_fused_qkv(&DitBlockHloSpec {
        rows: 40_045,
        hidden: 5376,
        heads: 56,
        head_dim: 128,
        ffn: 14336,
        rotary_dim: 96,
        head_chunk: 1,
        q_tile: 1024,
        k_tile: 2048,
        ffn_chunk: 8192,
        repeat_ffn_input: false,
        lora_rank: 128,
        mask_last_key_tile: false,
        adaln_pairs: 25,
        norm_eps: 1e-5,
        qk_norm_eps: 1e-5,
    })?;
    assert_eq!(count_dot_precisions(&dit_v6), (0, 16));
    assert_eq!(dit_v6.matches("\"stablehlo.gather\"").count(), 1);
    assert!(dit_v6.contains("%wqkv: tensor<21504x5376xbf16>"));
    assert!(dit_v6.contains("%wqkv_a: tensor<384x5376xbf16>"));
    assert!(dit_v6.contains("tensor<1x1x1024x2048xf32>"));
    assert!(dit_v6.contains("limit_indices = array<i64: 1, 1, 40045, 128>"));

    // Invalid specs error explicitly.
    assert!(
        emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
            rows: 256,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            kv_head_chunk: 3,
            q_tile: 128,
            k_tile: 128,
            rms_norm_eps: 1e-6,
            causal: true,
        })
        .is_err()
    );
    assert!(
        emit_h3_dit_block_fused_qkv(&DitBlockHloSpec {
            rows: 40_045,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 1,
            q_tile: 1024,
            k_tile: 0,
            ffn_chunk: 8192,
            repeat_ffn_input: false,
            lora_rank: 0,
            mask_last_key_tile: false,
            adaln_pairs: 25,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })
        .is_err()
    );
    Ok(())
}
