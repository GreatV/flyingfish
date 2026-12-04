use super::*;
use crate::checkpoint::tar_archive;
use anyhow::Context;

#[test]
fn unigram_decodes_published_vocabulary_form() -> Result<()> {
    let tokenizer = unigram("<unk>\t0.0\n▁hello\t-1.0\n▁world\t-2.0\n▁again\t-3.0")?;
    assert_eq!(
        crate::tokenizer::decode_with(&tokenizer, &[1, 2])?,
        "hello world"
    );
    assert_eq!(
        crate::tokenizer::decode_with(&tokenizer, &[3, 1])?,
        "again hello"
    );
    assert!(unigram("<unk>\tNaN").is_err());
    Ok(())
}

const CONFIG: &str = "\
token_init_method: constant
sample_rate: 16000
preprocessor:
  sample_rate: 16000
  normalize: NA
  window_size: 0.025
  window_stride: 0.01
  features: 128
  n_fft: 512
  frame_splicing: 1
  dither: 1.0e-05
  pad_to: 0
encoder:
  feat_in: 128
  n_layers: 17
  d_model: 512
  use_bias: false
  subsampling: dw_striding
  subsampling_factor: 8
  subsampling_conv_channels: 256
  causal_downsampling: true
  ff_expansion_factor: 4
  self_attention_model: rel_pos
  n_heads: 8
  att_context_size:
  - 70
  - 1
  att_context_style: chunked_limited
  xscaling: false
  pos_emb_max_len: 5000
  conv_kernel_size: 9
  conv_norm_type: layer_norm
  conv_context_size: causal
decoder:
  vocab_size: 1026
  blank_as_pad: true
  prednet:
    pred_hidden: 640
    pred_rnn_layers: 1
joint:
  num_classes: 1026
  jointnet:
    joint_hidden: 640
    activation: relu
    encoder_hidden: 512
    pred_hidden: 640
";

fn config_nemo(yaml: &str) -> Result<std::path::PathBuf> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "ff-eou-{}-{}.nemo",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(
        &path,
        tar_archive(&[("model_config.yaml", yaml.as_bytes())]),
    )?;
    Ok(path)
}

#[test]
fn eou_spec_reads_a_valid_config() -> Result<()> {
    let path = config_nemo(CONFIG)?;
    let spec = EouSpec::read(&path)?;
    std::fs::remove_file(&path)?;
    spec.validate()?;
    ensure!(
        spec.att_left == 70 && spec.att_right == 1 && spec.vocab_size == 1026,
        "eou spec values"
    );
    println!("PASS eou_spec_yaml layers=17 att=[70,1] vocab=1026");
    Ok(())
}

#[test]
fn eou_spec_rejects_config_mutations() -> Result<()> {
    for (label, yaml) in [
        (
            "alias",
            CONFIG.replace("sample_rate: 16000", "sample_rate: *ref"),
        ),
        ("anchor", CONFIG.replace("n_heads: 8", "n_heads: &eight 8")),
        ("tag", CONFIG.replace("pad_to: 0", "pad_to: !!int 0")),
        ("document marker", format!("---\n{CONFIG}")),
        ("tab", CONFIG.replace("  features: 128", "\tfeatures: 128")),
        (
            "duplicate key",
            CONFIG.replace(
                "sample_rate: 16000\n",
                "sample_rate: 16000\nsample_rate: 16001\n",
            ),
        ),
        ("missing key", CONFIG.replace("  n_layers: 17\n", "")),
        (
            "wrong type",
            CONFIG.replace("n_layers: 17", "n_layers: seventeen"),
        ),
        (
            "flow mapping",
            CONFIG.replace(
                "pred_hidden: 640\n    pred_rnn_layers: 1",
                "pred_hidden: 640",
            ),
        ),
    ] {
        let path = config_nemo(&yaml)?;
        let error = EouSpec::read(&path)
            .err()
            .with_context(|| label.to_owned())?;
        std::fs::remove_file(&path)?;
        ensure!(
            !error.to_string().is_empty(),
            "eou yaml mutation {label} produced no error"
        );
    }
    println!(
        "PASS eou_spec_yaml_rejects alias=true anchor=true tag=true document_marker=true tab=true duplicate_key=true missing_key=true wrong_type=true"
    );
    Ok(())
}

#[test]
#[ignore = "published parakeet_realtime_eou_120m-v1 archive; set FF_EOU_NEMO"]
fn eou_spec_matches_the_published_config() -> Result<()> {
    let nemo = std::env::var("FF_EOU_NEMO").context("FF_EOU_NEMO missing")?;
    let spec = EouSpec::read(std::path::Path::new(&nemo))?;
    spec.validate()?;
    println!(
        "PASS eou_spec_published layers={} d_model={} att=[{},{}] vocab={} classes={}",
        spec.n_layers,
        spec.d_model,
        spec.att_left,
        spec.att_right,
        spec.vocab_size,
        spec.num_classes
    );
    Ok(())
}
