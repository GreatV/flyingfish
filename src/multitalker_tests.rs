use super::*;
use crate::checkpoint::tar_archive;
use anyhow::Context;

const CONFIG_HEAD: &str = "sample_rate: 16000
freeze_diar: true
model_defaults:
  enc_hidden: 1024
  pred_hidden: 640
  joint_hidden: 640
  num_speakers: 4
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
  n_layers: 24
  d_model: 1024
  use_bias: false
  subsampling: dw_striding
  subsampling_factor: 8
  subsampling_conv_channels: 256
  causal_downsampling: true
  ff_expansion_factor: 4
  self_attention_model: rel_pos
  n_heads: 8
";

const CONFIG_TAIL: &str = "  att_context_style: chunked_limited
  xscaling: false
  untie_biases: true
  pos_emb_max_len: 5000
  conv_kernel_size: 9
  conv_norm_type: layer_norm
  conv_context_size: causal
decoder:
  blank_as_pad: true
  prednet:
    pred_hidden: 640
    pred_rnn_layers: 2
  vocab_size: 1024
joint:
  num_classes: 1024
  jointnet:
    joint_hidden: 640
    activation: relu
    encoder_hidden: 1024
    pred_hidden: 640
decoding:
  strategy: greedy_batch
  greedy:
    max_symbols: 10
spk_kernel_type: ff
spk_kernel_layers:
- 0
add_bg_spk_kernel: true
";

fn config_nemo(att: &str) -> Result<std::path::PathBuf> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "ff-multitalker-{}-{}.nemo",
        std::process::id(),
        COUNT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(
        &path,
        tar_archive(&[(
            "model_config.yaml",
            format!("{CONFIG_HEAD}  att_context_size:\n{att}{CONFIG_TAIL}").as_bytes(),
        )]),
    )?;
    Ok(path)
}

const PUBLISHED: &str = "  - - 70
    - 13
  - - 70
    - 6
  - - 70
    - 1
  - - 70
    - 0
";

#[test]
fn multitalker_spec_reads_the_published_context_modes() -> Result<()> {
    let path = config_nemo(PUBLISHED)?;
    let spec = MultitalkerSpec::read(&path)?;
    std::fs::remove_file(&path)?;
    spec.validate()?;
    ensure!(
        spec.att_left == 70
            && spec.att_right == 13
            && spec.att_context_modes == 4
            && spec.spk_kernel_layers == [0]
            && spec.num_speakers == 4,
        "multitalker spec fields"
    );
    let conformer = spec.conformer();
    ensure!(
        conformer.chunk_size == 14 && conformer.left_chunks == 5 && conformer.layers == 24,
        "multitalker conformer mapping"
    );
    println!("PASS multitalker_spec att=[70,13] modes=4 chunk=14 left=5");
    Ok(())
}

#[test]
fn multitalker_spec_rejects_a_left_context_that_breaks_chunking() -> Result<()> {
    let broken = "  - - 71
    - 13
";
    let path = config_nemo(broken)?;
    let error = MultitalkerSpec::read(&path)
        .err()
        .context("spec read must fail")?;
    std::fs::remove_file(&path)?;
    ensure!(
        error.to_string().contains("left % (right + 1)"),
        "chunked_limited violation must be named, got: {error}"
    );
    println!("PASS multitalker_spec_rejects left=71 right=13");
    Ok(())
}

#[test]
fn multitalker_spec_rejects_mixed_left_contexts() -> Result<()> {
    let broken = "  - - 70
    - 13
  - - 56
    - 6
";
    let path = config_nemo(broken)?;
    let error = MultitalkerSpec::read(&path)
        .err()
        .context("spec read must fail")?;
    std::fs::remove_file(&path)?;
    ensure!(
        error.to_string().contains("left contexts differ"),
        "mixed left contexts must be named, got: {error}"
    );
    println!("PASS multitalker_spec_rejects mixed left contexts");
    Ok(())
}
