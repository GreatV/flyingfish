use super::read_thinker;
use crate::model_spec::ModelSpec;
use crate::sophon::published_config::THINKER_CONFIG;
use serde_json::{Value, json};

#[test]
fn duplex_arm_reads_rope_parameters_and_qwen3_vl_rejects_it() {
    let root: Value = serde_json::from_str(THINKER_CONFIG).unwrap();
    let arm = read_thinker(&root).unwrap();
    assert_eq!(arm.hidden, 5120);
    assert_eq!(arm.layers, 64);
    assert_eq!(arm.heads, 64);
    assert_eq!(arm.kv_heads, 8);
    assert_eq!(arm.head_dim, 128);
    assert_eq!(arm.mrope_section, [24, 20, 20]);
    assert!(arm.mrope_interleaved);
    assert_eq!(arm.rope_theta, 5_000_000.0);
    assert_eq!(arm.vision_depth, 27);
    assert_eq!(arm.vision_hidden, 1152);
    assert_eq!(arm.vision_out, 5120);
    assert_eq!(arm.vision_rope_theta, 10_000.0);
    assert!(ModelSpec::qwen3_vl(&root).is_err());
}

#[test]
fn rope_scaling_and_qwen3vl_architecture_are_rejected() {
    let root: Value = serde_json::from_str(THINKER_CONFIG).unwrap();
    let mut scaled = root.clone();
    let text = scaled
        .get_mut("text_config")
        .unwrap()
        .as_object_mut()
        .unwrap();
    let rope = text.remove("rope_parameters").unwrap();
    text.insert("rope_scaling".into(), rope);
    assert!(read_thinker(&scaled).is_err());
    let mut named = root;
    named["architectures"] = json!(["Qwen3VLForConditionalGeneration"]);
    assert!(read_thinker(&named).is_err());
    assert!(ModelSpec::qwen3_vl(&named).is_err());
}
