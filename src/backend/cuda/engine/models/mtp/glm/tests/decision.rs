use super::super::*;
use crate::backend::cuda::engine::Engine;
use crate::backend::cuda::engine::profile::Range;
use crate::backend::setup::DeviceArchitecture;

#[test]
#[ignore = "requires CUDA GPU"]
fn glm_mtp_compact_cache_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let vocab = 154880;
    let mut values: Vec<f32> = (0..2 * vocab)
        .map(|i| ((i * 37 % 197) as f32 - 98.0) / 64.0)
        .collect();
    let controls = [
        1.0,
        1.0009766,
        -0.0,
        f32::from_bits(0x3f80_8000),
        -65504.0,
        f32::from_bits(0x3380_0000),
    ];
    for (row, data) in values.chunks_exact_mut(vocab).enumerate() {
        data[..controls.len()].copy_from_slice(&controls);
        data[31] = -3.0;
        data[4099] = if row == 0 { -5.0 } else { 65504.0 };
        data[vocab - 1] = if row == 0 { 17.0 } else { 21.0 };
    }
    values[31] = 17.0;
    let verify = stream.clone_htod(&values)?;
    let oracle: Vec<_> = values
        .chunks_exact(vocab)
        .map(|row| crate::numerics::verify::top_two("GLM decision fixture", row))
        .collect::<Result<_>>()?;
    let ids = [oracle[0].0, oracle[1].0];
    assert_eq!(ids, [31, 4099]);
    let margins = [
        (oracle[0].1 as f32).to_bits(),
        (oracle[1].1 as f32).to_bits(),
    ];
    for sm in [75, 89] {
        if sm >= 80 && device.info.arch.fp16_stored_half() {
            continue;
        }
        let arch = DeviceArchitecture::Cuda(sm);
        let fp16 = arch.fp16_stored_half();
        let mut op = GlmMtpLogits::new(&device, vocab, &arch)?;
        let mut cache = stream.alloc_zeros::<bf16>(vocab)?;
        for (proposal, terminal, selected) in [
            (ids[0], false, 1),
            (ids[0] + 1, false, 0),
            (ids[0], true, 0),
        ] {
            let mut draft = vec![-3.0f32; vocab];
            draft[proposal as usize] = 1.0;
            draft[vocab - 1] = 1.0;
            let draft = stream.clone_htod(&draft)?;
            stream.synchronize()?;
            {
                let _range = Range::new(
                    true,
                    if fp16 {
                        c"glm.compact.fp16"
                    } else {
                        c"glm.compact.bf16"
                    },
                );
                let candidate = op.draft(stream, &draft)?;
                assert_eq!(candidate, proposal);
                let eos = if terminal { &ids[..1] } else { &[] };
                let (plan, top, margin) = op.verify_and_cache(
                    stream,
                    &verify,
                    &mut cache.slice_mut(..),
                    5,
                    candidate,
                    eos,
                )?;
                assert_eq!(plan.accepted, selected);
                assert_eq!(plan.consumed, selected + 1);
                assert_eq!(plan.next_pending_token, ids[selected]);
                assert_eq!(top, ids);
                assert_eq!(margin.map(f32::to_bits), margins);
                let (a, b) = op.diagnostic_rows(stream, &verify, false)?;
                assert!(a.is_empty() && b.is_empty());
                stream.synchronize()?;
            }
            let reference = &values[selected * vocab..(selected + 1) * vocab];
            let raw = stream.clone_dtoh(&cache)?;
            let decoded = Engine::read_cached_logits(stream, &cache.slice(..), &arch, None)?;
            for ((&x, word), &y) in reference.iter().zip(&raw).zip(&decoded) {
                let expected = if fp16 {
                    half::f16::from_f32(x).to_bits()
                } else {
                    bf16::from_f32(x).to_bits()
                };
                let y_ref = if fp16 {
                    half::f16::from_bits(expected).to_f32()
                } else {
                    bf16::from_bits(expected).to_f32()
                };
                assert_eq!(word.to_bits(), expected);
                assert_eq!(y.to_bits(), y_ref.to_bits());
            }
            assert_eq!(raw[0].to_bits(), if fp16 { 0x3c00 } else { 0x3f80 });
            assert_ne!(
                half::f16::from_bits(raw[0].to_bits()).to_f32(),
                raw[0].to_f32()
            );
        }
        {
            let _range = Range::new(true, c"glm.diagnostic.rows");
            let (a, b) = op.diagnostic_rows(stream, &verify, true)?;
            assert_eq!(a, values[..vocab]);
            assert_eq!(b, values[vocab..]);
        }

        let midpoint = if fp16 {
            65520.0f32
        } else {
            f32::from_bits(0x7f7f8000)
        };
        let last_finite = f32::from_bits(midpoint.to_bits() - 1);
        for selected in 0..2 {
            let mut inputs = values.clone();
            inputs[selected * vocab] = -last_finite;
            inputs[selected * vocab + 1] = last_finite;
            inputs[(1 - selected) * vocab] = -midpoint;
            let v0 = crate::numerics::verify::top_two("GLM range fixture", &inputs[..vocab])?.0;
            let proposal = if selected == 1 { v0 } else { v0 + 1 };
            let rows = stream.clone_htod(&inputs)?;
            let (plan, _, _) =
                op.verify_and_cache(stream, &rows, &mut cache.slice_mut(..), 5, proposal, &[])?;
            assert_eq!(plan.accepted, selected);
            let decoded = Engine::read_cached_logits(stream, &cache.slice(..), &arch, None)?;
            assert!(decoded[0].is_finite() && decoded[1].is_finite());
            assert_eq!(decoded[0], -decoded[1]);
            let before = stream.clone_dtoh(&cache)?;
            for bad in [
                -midpoint,
                midpoint,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                inputs[selected * vocab] = bad;
                let rows = stream.clone_htod(&inputs)?;
                let proposal = if selected == 1 { v0 } else { u32::MAX };
                assert!(
                    op.verify_and_cache(stream, &rows, &mut cache.slice_mut(..), 5, proposal, &[])
                        .is_err()
                );
                assert_eq!(before, stream.clone_dtoh(&cache)?);
            }
            inputs[selected * vocab] = -last_finite;
            inputs[(1 - selected) * vocab] = f32::NAN;
            let rows = stream.clone_htod(&inputs)?;
            assert!(
                op.verify_and_cache(stream, &rows, &mut cache.slice_mut(..), 5, proposal, &[])
                    .is_err()
            );
            assert_eq!(before, stream.clone_dtoh(&cache)?);
        }
        let mut bad_draft = vec![0.0f32; vocab];
        bad_draft[vocab - 1] = f32::NEG_INFINITY;
        let bad_draft = stream.clone_htod(&bad_draft)?;
        assert!(op.draft(stream, &bad_draft).is_err());
        println!(
            "PASS GLM MTP cache sm_{sm} storage, exact accept/reject/EOS physical words and public F32 reads, finite and overflow controls"
        );
    }
    Ok(())
}
