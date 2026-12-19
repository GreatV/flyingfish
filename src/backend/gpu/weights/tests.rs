use super::*;
use crate::test_support::TempDir;
use half::bf16;
use sha2::{Digest, Sha256};

fn test_entry(
    shard: &str,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: usize,
    layer: Option<u32>,
    role: &str,
) -> TensorEntry {
    TensorEntry {
        dtype,
        bytes,
        shape,
        shard: shard.into(),
        load: true,
        data_start: 0,
        data_offsets: [0, bytes as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

fn physical_half_word(fp16: bool, v: f32) -> u16 {
    if fp16 {
        half::f16::from_f32(v).to_bits()
    } else {
        bf16::from_f32(v).to_bits()
    }
}

fn make_q4_blocks(blocks: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    let scales = [0x3c00u16, 0x3800, 0xbc00, 0x4000];
    let mut raw = vec![0u8; blocks * 18];
    let mut f32_ref = vec![0.0f32; blocks * 32];
    for b in 0..blocks {
        let sb = scales[(b + seed) % scales.len()];
        let d = half::f16::from_bits(sb).to_f32();
        raw[b * 18..b * 18 + 2].copy_from_slice(&sb.to_le_bytes());
        for j in 0..16 {
            let lo = ((j * 3 + b + seed) % 16) as u8;
            let hi = ((j * 5 + b * 2 + seed) % 16) as u8;
            raw[b * 18 + 2 + j] = lo | (hi << 4);
            f32_ref[b * 32 + j] = f32::from(i16::from(lo) - 8) * d;
            f32_ref[b * 32 + 16 + j] = f32::from(i16::from(hi) - 8) * d;
        }
    }
    (raw, f32_ref)
}

mod dense;

mod streaming;

mod experts_upload;
use dense::*;

mod fused_order;

#[cfg(feature = "cuda")]
use super::{PublishedUpload, published_words};
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::common::FiniteWords;

/// The word view of published bytes: a length that is not a whole number of words and an address that is not
/// aligned for the word are refused by tensor name.
#[cfg(feature = "cuda")]
#[test]
fn published_words_refuse_a_partial_or_unaligned_word() -> Result<()> {
    let words = [1u16, 0x3c00, 0xbc00, 0x7bff];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let view = published_words::<half::f16>("blocks.0.weight", &bytes).unwrap();
    ensure!(
        view.iter().map(|v| v.to_bits()).eq(words),
        "F16 words changed"
    );
    let partial = published_words::<f32>("blocks.0.weight", &bytes[..7]).unwrap_err();
    ensure!(
        format!("{partial:#}").contains("blocks.0.weight"),
        "no tensor name: {partial:#}"
    );
    let carrier = [0u8; 16];
    let offset = usize::from((carrier.as_ptr() as usize).is_multiple_of(4));
    let skewed =
        published_words::<f32>("blocks.0.weight", &carrier[offset..offset + 8]).unwrap_err();
    ensure!(
        format!("{skewed:#}").contains("blocks.0.weight"),
        "no tensor name: {skewed:#}"
    );
    Ok(())
}

/// `words` as the bytes a checkpoint stores.
#[cfg(feature = "cuda")]
fn published_bytes<T>(words: &[T]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(size_of_val(words));
    for value in words {
        // SAFETY: the word types are bits without padding.
        bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>())
        });
    }
    bytes
}

/// `words` through `PublishedUpload`; `nonfinite` is the host pass it hands a set flag to.
#[cfg(feature = "cuda")]
fn published_round_trip<T>(
    d: &Device,
    name: &str,
    words: &[T],
    nonfinite: impl FnOnce() -> Result<()>,
) -> Result<CudaSlice<T>>
where
    T: FiniteWords + Copy + PartialEq,
{
    let mut upload = PublishedUpload::new(d)?;
    let uploaded = upload.upload::<T>(name, &published_bytes(words))?;
    upload.finish(nonfinite)?;
    Ok(uploaded)
}

/// Weights uploaded as published equal the host path at word counts around the page and the segment sizes for
/// F16 and F32 words and, where the device stores BF16, for BF16 words; where the device stores BF16 as F16
/// words a BF16 tensor is refused by name. A value that is not finite names its tensor, also with a finite
/// tensor after it.
#[cfg(feature = "cuda")]
#[ignore = "GPU; FF_WEIGHTS_GPU_WINDOW=granted"]
#[test]
fn published_upload_matches_the_host_path_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let bf16_stored = !d.info.arch.fp16_stored_half();
    let counts = [1usize, 3, 2047, 2048, 2049, 262_145, (16 << 20) + 3];
    macro_rules! check_type {
        ($t:ty, $label:expr, $word:expr, $nonfinite:expr) => {{
            for count in counts {
                let words: Vec<$t> = (0..count).map($word).collect();
                let host = d.stream.clone_htod(&words)?;
                let published = published_round_trip(&d, "blocks.0.weight", &words, || {
                    anyhow::bail!("nonfinite weight: blocks.0.weight")
                })?;
                let published = d.stream.clone_dtoh(&published)?;
                let host = d.stream.clone_dtoh(&host)?;
                ensure!(
                    published == host,
                    "{} words differ from the host path at {count}",
                    $label
                );
            }
            let mut words: Vec<$t> = (0..4099).map($word).collect();
            for index in [37usize, 4098] {
                words[index] = $nonfinite;
                let error = published_round_trip(&d, "blocks.0.to_subdiv.weight", &words, || {
                    anyhow::bail!("nonfinite weight: blocks.0.to_subdiv.weight")
                })
                .expect_err("a value that is not finite passed the scan");
                words[index] = $word(index);
                ensure!(
                    format!("{error:#}").contains("blocks.0.to_subdiv.weight"),
                    "{}: no tensor name: {error:#}",
                    $label
                );
            }
        }};
    }
    check_type!(
        half::f16,
        "F16",
        |i: usize| half::f16::from_bits((i * 37 % 0x7bff + 1) as u16),
        half::f16::NAN
    );
    if bf16_stored {
        check_type!(
            bf16,
            "BF16",
            |i: usize| bf16::from_bits(
                ((i * 37 + 1) % 0x7f80 + usize::from(i.is_multiple_of(3)) * 0x8000) as u16
            ),
            bf16::NAN
        );
    } else {
        let words = [bf16::from_bits(0x3f80); 4];
        let error = published_round_trip(&d, "blocks.0.weight", &words[..], || {
            anyhow::bail!("nonfinite weight: blocks.0.weight")
        })
        .expect_err("BF16 words were uploaded as published on a device that stores BF16 as F16");
        ensure!(
            format!("{error:#}").contains("blocks.0.weight"),
            "no tensor name: {error:#}"
        );
    }
    check_type!(
        f32,
        "F32",
        |i: usize| f32::from_bits((i as u32).wrapping_mul(2_654_435_761) & 0x3fff_ffff),
        f32::NAN
    );
    let mut words: Vec<half::f16> = (0..64)
        .map(|i| half::f16::from_bits((i * 37 + 1) as u16))
        .collect();
    let mut upload = PublishedUpload::new(&d)?;
    words[5] = half::f16::NAN;
    upload.upload::<half::f16>("blocks.0.weight", &published_bytes(&words))?;
    words[5] = half::f16::from_bits(1);
    upload.upload::<half::f16>("blocks.1.weight", &published_bytes(&words))?;
    let error = upload
        .finish(|| anyhow::bail!("nonfinite weight: blocks.0.weight"))
        .expect_err("the flag did not stay set over a finite tensor");
    ensure!(
        format!("{error:#}").contains("blocks.0.weight"),
        "no tensor name: {error:#}"
    );
    println!(
        "PASS WEIGHTS_PUBLISHED_UPLOAD counts={} word_types={}",
        counts.len(),
        if bf16_stored { 3 } else { 2 }
    );
    Ok(())
}
