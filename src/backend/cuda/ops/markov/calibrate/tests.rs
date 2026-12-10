use super::super::super::super::ops::markov::Phase1State;
use super::super::super::super::ops::markov::ScoreRounding;
use super::super::super::super::ops::markov::phase1_bits;
use super::super::super::super::ops::markov::validate_phase1_words;
use super::*;

#[test]
fn markov_phase1_skipped_write() -> Result<()> {
    let shape = MarkovShape {
        rows: 1,
        vocab: 257,
        rank: 256,
        rounding: ScoreRounding::Bf16,
    };
    let mut top = Vec::new();
    for (score, id) in [
        (3.0, 3),
        (2.0, 2),
        (1.0, 1),
        (0.0, 0),
        (2.0, 256),
        (f32::NEG_INFINITY, u32::MAX),
        (f32::NEG_INFINITY, u32::MAX),
        (f32::NEG_INFINITY, u32::MAX),
    ] {
        top.extend([score, f32::from_bits(id)]);
    }
    let lse = [3.0, 1.5, 2.0, 1.0];
    validate_phase1_words(shape, 1, &top, &lse)?;
    for poison in [0x7fc0_0001, 0x7fc0_0002] {
        for i in 0..top.len() + lse.len() {
            let mut scores = top.clone();
            let mut sums = lse;
            if i < top.len() {
                scores[i] = f32::from_bits(poison);
            } else {
                sums[i - top.len()] = f32::from_bits(poison);
            }
            assert!(
                validate_phase1_words(shape, 1, &scores, &sums).is_err(),
                "skipped field {i}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn markov_partial_publication_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let s = &d.stream;
    let module = cubin::module(&d.ctx, "markov")?;
    for vocab in [259, 130560] {
        let shape = MarkovShape {
            rows: 8,
            vocab,
            rank: 256,
            rounding: ScoreRounding::Bf16,
        };
        let base = seeded_input(&d, shape.rows * vocab, 11)?;
        let w1 = seeded_input(&d, vocab * 256, 12)?;
        let w2 = seeded_input(&d, vocab * 256, 13)?;
        for p in [1, 8, 64] {
            let tokens = s.clone_htod(
                &(0..p)
                    .map(|i| ((1000 + 7 * i) % vocab) as u32)
                    .collect::<Vec<_>>(),
            )?;
            let rows =
                s.clone_htod(&(0..p).map(|i| (i % shape.rows) as i32).collect::<Vec<_>>())?;
            let (top, lse) = poisoned_partials(&d, shape.tiles() * p, 0x7fc0_0001)?;
            let state = Phase1State {
                base: &base,
                w1: &w1,
                w2: &w2,
                tokens: &tokens,
                rows: &rows,
                partial_top: &top,
                partial_lse: &lse,
                p,
                shape,
            };
            if p == 64 {
                phase1_bits(s, &module.load_function("markov2_top4_phase1_p64")?, &state)?;
            } else {
                let functions = [
                    (Body::F1, module.load_function(Body::F1.symbol(p))?),
                    (Body::PreF1, module.load_function(Body::PreF1.symbol(p))?),
                ];
                compare_phase1_bodies(&d, &state, &functions)?;
            }
        }
    }
    println!("PASS markov_partial_publication vocab=259,130560 p=1,8,64");
    Ok(())
}
