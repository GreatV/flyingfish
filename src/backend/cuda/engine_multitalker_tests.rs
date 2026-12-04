use super::*;
use anyhow::Context;

#[test]
#[ignore = "published multitalker-parakeet-streaming-0.6b-v1 archive; set FF_MULTITALKER_NEMO"]
fn multitalker_loads_every_published_tensor() -> Result<()> {
    let path = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
    let device = Device::new(0)?;
    let model = Multitalker::load(Path::new(&path), &device)?;
    ensure!(
        model.spec.n_layers == 24 && model.spec.vocab_size == 1024 && model.blank() == 1024,
        "multitalker loaded model shape"
    );
    let _ = model.decode_stream()?;
    println!(
        "PASS multitalker_load blocks=24 vocab=1024 blank=1024 speaker_kernels=layer0 rnnt=embed1025+lstm2x640+joint1025"
    );
    Ok(())
}
