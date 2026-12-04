use super::*;
fn tree() -> Tree {
    Tree::edges(&[10, 20, 30, 21, 31], &[-1, 0, 0, 1, 2], 100, 105).unwrap()
}
#[test]
fn siblings_can_exchange_rows_without_changing_output() {
    let a = tree().select(&[20, 21, 31, 99, 98], 8, &[]).unwrap();
    let b = Tree::edges(&[10, 30, 20, 31, 21], &[-1, 0, 0, 1, 2], 100, 105)
        .unwrap()
        .select(&[20, 31, 21, 98, 99], 8, &[])
        .unwrap();
    assert_eq!(a.output, vec![20, 21, 99]);
    assert_eq!(a.output, b.output);
    assert_eq!(a.position, b.position);
    assert_eq!(a.rows, vec![0, 1, 3]);
    assert_eq!(b.rows, vec![0, 2, 4]);
}
#[test]
fn changing_an_ancestor_changes_descendant_context() {
    let a = tree();
    let b = Tree::edges(&[10, 20, 30, 21, 31], &[-1, 0, 0, 2, 2], 100, 105).unwrap();
    let values = [1, 2, 4, 8, 16];
    let sum = |t: &Tree| {
        values
            .iter()
            .enumerate()
            .filter(|(i, _)| t.nodes()[3].anc & (1u64 << i) != 0)
            .map(|(_, v)| v)
            .sum::<i32>()
    };
    assert_eq!(sum(&a), 11);
    assert_eq!(sum(&b), 13);
    assert_eq!(a.nodes()[3].position, b.nodes()[3].position);
}
#[test]
fn rejection_commits_root_and_leaves_prediction_pending() {
    let c = tree().select(&[42, 21, 31, 99, 98], 8, &[]).unwrap();
    assert_eq!(c.output, vec![42]);
    assert_eq!(c.rows, vec![0]);
    assert_eq!(c.matched, 0);
    assert_eq!(c.next, 42);
    assert_eq!(c.logits_row, 0);
    assert_eq!(c.position, 101);
}
#[test]
fn leaf_acceptance_keeps_bonus_out_of_kv() {
    let c = tree().select(&[20, 21, 31, 99, 98], 8, &[]).unwrap();
    assert_eq!(c.matched, 2);
    assert_eq!(c.rows, vec![0, 1, 3]);
    assert_eq!(c.next, 99);
    assert_eq!(c.logits_row, 3);
    assert_eq!(c.position, 103);
}
#[test]
fn eos_and_limit_leave_last_emitted_token_pending() {
    let t = tree();
    let p = [20, 21, 31, 99, 98];
    let c = t.select(&p, 8, &[21]).unwrap();
    assert_eq!(c.output, vec![20, 21]);
    assert_eq!(c.rows, vec![0, 1]);
    assert_eq!(c.next, 21);
    assert_eq!(c.logits_row, 1);
    let c = t.select(&p, 1, &[]).unwrap();
    assert_eq!(c.output, vec![20]);
    assert_eq!(c.rows, vec![0]);
    assert_eq!(c.next, 20);
    assert_eq!(c.position, 101);
    let c = t.select(&p, 8, &[20]).unwrap();
    assert_eq!(c.rows, vec![0]);
    assert_eq!(c.output, vec![20]);
    assert!(t.select(&p, 0, &[]).is_err());
}
#[test]
fn masks_cover_only_parent_path_and_self() {
    let t = tree();
    assert_eq!(t.nodes()[3].anc, 0b01011);
    assert_eq!(t.nodes()[4].anc, 0b10101);
    assert_eq!(t.nodes()[1].position, 101);
    assert_eq!(t.nodes()[2].position, 101);
    assert_eq!(t.nodes()[4].position, 102);
}
#[test]
fn row_63_uses_high_bit_without_shift_overflow() {
    let tokens: Vec<_> = (0..64).collect();
    let parents: Vec<_> = (0..64).map(|i| i - 1).collect();
    let t = Tree::edges(&tokens, &parents, 0, 64).unwrap();
    assert_eq!(t.nodes()[63].anc, u64::MAX);
}
#[test]
fn capacity_and_topology_errors_are_explicit() {
    assert!(Tree::edges(&[1, 2], &[-1, 0], 9, 10).is_err());
    assert!(Tree::edges(&[1], &[-1], 10, 10).is_err());
    assert!(Tree::edges(&[1], &[-1], usize::MAX, usize::MAX).is_err());
    assert!(Tree::edges(&[1, 2], &[-1, -1], 0, 2).is_err());
    assert!(Tree::edges(&[1, 2], &[-1, 1], 0, 2).is_err());
    assert!(Tree::edges(&[1, 2, 2], &[-1, 0, 0], 0, 3).is_err());
    assert!(Tree::edges(&[], &[], 0, 0).is_err());
    assert!(tree().select(&[1], 1, &[]).is_err());
    let t = Tree::edges(&[1, 2], &[-1, 0], 8, 10).unwrap();
    assert_eq!(t.select(&[2, 3], 2, &[]).unwrap().position, 10);
}
#[test]
fn best_first_uses_path_probability_and_parent_conditioning() {
    let mut calls = Vec::new();
    let t = Tree::best_first(3, 10, 15, 5, 3, |depth, parent| {
        calls.push((depth, parent));
        Distribution::logits(
            if parent == 3 {
                &[1.0, 0.0, -9.0]
            } else if parent == 0 {
                &[-9.0, 0.0, 2.0]
            } else {
                &[0.0, 0.0, 0.0]
            },
            2,
        )
    })
    .unwrap();
    assert_eq!(t.nodes()[1].token, 0);
    assert_eq!(t.nodes()[1].parent, 0);
    assert_eq!(t.nodes()[2].token, 2);
    assert_eq!(t.nodes()[2].parent, 1);
    assert!(calls.contains(&(1, 0)));
    assert!(calls.contains(&(2, 2)));
    for n in t.nodes().iter().skip(1) {
        assert!(n.logp <= t.nodes()[n.parent as usize].logp);
    }
}
#[test]
fn distribution_is_normalized_over_full_vocabulary() {
    let d = Distribution::logits(&[0., 0., 0., 0.], 2).unwrap();
    assert_eq!(d.choices()[0].token, 0);
    assert_eq!(d.choices()[1].token, 1);
    assert!(
        (d.choices()[0].logp.exp() - 0.25).abs() <= 0.25 * (f32_mass_bound(4, 4f64.ln()) - 1.0)
    );
    assert!(Distribution::logits(&[f32::NAN], 1).is_err());
    assert!(Distribution::logits(&[f32::INFINITY], 1).is_err());
    assert!(Distribution::logits(&[f32::NEG_INFINITY], 1).is_err());
    assert!(Distribution::logits(&[0.], 0).is_err());
}
#[test]
fn gpu_top_candidates_keep_full_vocabulary_probabilities() {
    let d = Distribution::top(
        vec![
            Choice {
                token: 2,
                logp: 0.2f64.ln(),
            },
            Choice {
                token: 1,
                logp: 0.3f64.ln(),
            },
        ],
        64,
    )
    .unwrap();
    assert_eq!(d.choices()[0].token, 1);
    assert_eq!(d.choices()[0].logp, 0.3f64.ln());
    assert!(Distribution::top(vec![], 64).is_err());
    let packet = |ids: [u32; 4], logs: [f64; 4]| {
        ids.into_iter()
            .zip(logs)
            .map(|(token, logp)| Choice { token, logp })
            .collect()
    };
    let tied = [0.25f64.ln(); 4];
    let valid = Distribution::top(packet([63, 2, 1, 3], tied), 64).unwrap();
    assert_eq!(valid.choices()[3].token, 63);
    assert!(Distribution::top(packet([64, 2, 1, 3], tied), 64).is_err());
    assert!(Distribution::top(packet([1, 2, 3, 4], [-1e8, 0.0, -1e8, 0.0]), 64).is_err());
    let half = 0.5f64.ln();
    assert!(Distribution::top(packet([1, 2, 3, 4], [-1e8, half, -1e8, half]), 64).is_ok());
    assert!(
        Distribution::top(
            vec![
                Choice {
                    token: 1,
                    logp: 0.0
                },
                Choice {
                    token: 2,
                    logp: 0.0
                }
            ],
            64
        )
        .is_err()
    );
    assert!(
        Distribution::top(
            vec![
                Choice {
                    token: 1,
                    logp: -1.0
                },
                Choice {
                    token: 1,
                    logp: -1.0
                }
            ],
            64
        )
        .is_err()
    );
    assert!(
        Distribution::top(
            vec![Choice {
                token: 1,
                logp: f64::NAN
            }],
            64
        )
        .is_err()
    );
}

#[test]
fn full_walk_keeps_the_leaf_bonus_separate_from_commit_limits() {
    let t = tree();
    let p = [20, 21, 31, 99, 98];
    assert_eq!(
        t.walk(&p).unwrap(),
        Walk {
            rows: vec![0, 1, 3],
            bonus: 99
        }
    );
    assert_eq!(t.select(&p, 1, &[]).unwrap().next, 20);
}
#[test]
fn late_children_preserve_the_verified_path_and_bonus() -> Result<()> {
    let tokens: Vec<_> = (10..74).collect();
    let mut parents = vec![0; 64];
    parents[0] = -1;
    for (row, parent) in parents.iter_mut().enumerate().skip(58) {
        *parent = row as i32 - 1;
    }
    let tree = Tree::edges(&tokens, &parents, 10, 74)?;
    let mut predictions = vec![0; 64];
    let empty = tree.walk(&predictions)?;
    assert_eq!((empty.rows.as_slice(), empty.bonus), (&[0][..], 0));
    predictions[0] = tokens[57];
    predictions[57..63].copy_from_slice(&tokens[58..64]);
    predictions[63] = 97;
    let full_scan = |skip: usize| {
        let mut rows = vec![0];
        let mut probes = 0;
        loop {
            let row = *rows.last().unwrap();
            let bonus = predictions[row];
            let child = tree.nodes().iter().enumerate().skip(skip).find(|(_, n)| {
                probes += 1;
                n.parent == row as i32 && n.token == bonus
            });
            match child {
                Some((child, _)) => rows.push(child),
                None => return (Walk { rows, bonus }, probes),
            }
        }
    };
    let (reference, probes) = full_scan(0);
    assert_eq!(probes, 491);
    assert_eq!(reference.rows, [0, 57, 58, 59, 60, 61, 62, 63]);
    assert_ne!(full_scan(58).0, reference);
    assert_eq!(tree.walk(&predictions)?, reference);
    let commit = tree.select(&predictions, 8, &[])?;
    assert_eq!(commit.rows, reference.rows);
    assert_eq!((commit.next, commit.logits_row), (97, 63));
    assert_eq!(tree.nodes()[63].anc >> 63, 1);
    assert_eq!(tree.select(&predictions, 1, &[])?.rows, [0]);
    let eos = tree.select(&predictions, 8, &[tokens[59]])?;
    assert_eq!(eos.rows, [0, 57, 58]);
    let split = Tree::edges(&[7, 11, 19, 23, 29], &[-1, 0, 0, 1, 2], 10, 15)?;
    assert_eq!(split.walk(&[19, 23, 29, 5, 31])?.rows, [0, 2, 4]);
    Ok(())
}

#[test]
fn stale_cursor_cannot_publish_a_commit() {
    let t = tree();
    let p = [20, 21, 31, 99, 98];
    let plan = t.select(&p, 8, &[]).unwrap();
    for state in [
        Cursor {
            position: 101,
            token: 10,
        },
        Cursor {
            position: 100,
            token: 11,
        },
    ] {
        let mut cursor = state;
        assert!(t.finish(&plan, &p, &[], &mut cursor).is_err());
        assert_eq!(cursor, state);
    }
}
#[test]
fn corrupt_commit_does_not_change_the_cursor() {
    let t = tree();
    let p = [20, 21, 31, 99, 98];
    let plan = t.select(&p, 8, &[]).unwrap();
    let mut bad = plan.clone();
    bad.rows = vec![0, 2, 4];
    let mut cursor = Cursor {
        position: 100,
        token: 10,
    };
    let original = cursor;
    assert!(t.finish(&bad, &p, &[], &mut cursor).is_err());
    assert_eq!(cursor, original);
    let mut bad = plan.clone();
    bad.position = 106;
    assert!(t.finish(&bad, &p, &[], &mut cursor).is_err());
    assert_eq!(cursor, original);
    let mut bad = plan;
    bad.next = 42;
    assert!(t.finish(&bad, &p, &[], &mut cursor).is_err());
    assert_eq!(cursor, original);
}
#[test]
fn finish_commits_inputs_and_keeps_last_output_pending() {
    let t = tree();
    let p = [20, 21, 31, 99, 98];
    let mut cursor = Cursor {
        position: 100,
        token: 10,
    };
    let c = t.select(&p, 8, &[21]).unwrap();
    t.finish(&c, &p, &[21], &mut cursor).unwrap();
    assert_eq!(c.rows, vec![0, 1]);
    assert_eq!(
        cursor,
        Cursor {
            position: 102,
            token: 21
        }
    );
    assert!(t.finish(&c, &p, &[21], &mut cursor).is_err());
}

#[test]
fn checking_a_commit_does_not_publish_the_pending_token() {
    let t = tree();
    let p = [20, 21, 31, 99, 98];
    let plan = t.select(&p, 8, &[]).unwrap();
    let cursor = Cursor {
        position: 100,
        token: 10,
    };
    t.check_commit(&plan, &p, &[], &cursor).unwrap();
    assert_eq!(
        cursor,
        Cursor {
            position: 100,
            token: 10
        }
    );
    let mut bad = plan;
    bad.rows = vec![0, 2, 4];
    assert!(t.check_commit(&bad, &p, &[], &cursor).is_err());
}

#[test]
fn best_first_children_are_a_rank_prefix_for_all_budgets() {
    for seed in 0u32..16 {
        for branches in [4, 8] {
            for budget in [16, 32, 64] {
                let scores = |depth: u8, parent: u32| -> Result<Distribution> {
                    let logits: Vec<f32> = (0u32..23)
                        .map(|token| {
                            let value = seed
                                .wrapping_mul(747796405)
                                .wrapping_add(parent.wrapping_mul(2891336453))
                                .wrapping_add(token.wrapping_mul(277803737))
                                .wrapping_add(u32::from(depth) * 103);
                            (value % 16384) as f32 / 2048.0
                        })
                        .collect();
                    Distribution::logits(&logits, branches)
                };
                let t = Tree::best_first(22, 0, budget, budget, 7, scores).unwrap();
                let (wave, stats) = Tree::best_first_waves(22, 0, budget, budget, 7, |requests| {
                    requests
                        .iter()
                        .map(|&(depth, token)| scores(depth, token))
                        .collect()
                })
                .unwrap();
                assert_eq!(
                    wave.nodes(),
                    t.nodes(),
                    "seed={seed} branches={branches} budget={budget}"
                );
                assert!(stats.waves <= 7);
                assert!(stats.batch_sizes.iter().all(|&n| n > 0 && n < budget));
                assert_eq!(stats.requests, stats.batch_sizes.iter().sum::<usize>());
                assert!(stats.used_requests <= stats.requests);
                assert_eq!(t.nodes().len(), budget);
                for (index, parent) in t.nodes().iter().enumerate() {
                    let children: Vec<u32> = t
                        .nodes()
                        .iter()
                        .filter(|n| n.parent == index as i32)
                        .map(|n| n.token)
                        .collect();
                    if children.is_empty() {
                        continue;
                    }
                    let candidates = scores(parent.depth, parent.token).unwrap();
                    let expected: Vec<u32> = candidates
                        .choices()
                        .iter()
                        .take(children.len())
                        .map(|c| c.token)
                        .collect();
                    assert_eq!(
                        children, expected,
                        "seed={seed} budget={budget} parent={index}"
                    );
                }
            }
        }
    }
}
#[test]
fn tied_scores_keep_a_deterministic_rank_prefix() {
    let t = Tree::best_first(9, 0, 64, 64, 7, |_, _| Distribution::logits(&[0.0; 16], 8)).unwrap();
    for (index, _) in t.nodes().iter().enumerate() {
        let children: Vec<u32> = t
            .nodes()
            .iter()
            .filter(|n| n.parent == index as i32)
            .map(|n| n.token)
            .collect();
        assert_eq!(children, (0..children.len() as u32).collect::<Vec<_>>());
    }
    let (wave, _) = Tree::best_first_waves(9, 0, 64, 64, 7, |requests| {
        requests
            .iter()
            .map(|_| Distribution::logits(&[0.0; 16], 8))
            .collect()
    })
    .unwrap();
    assert_eq!(wave.nodes(), t.nodes());
}

#[test]
fn wave_batch_extent_and_capacity_errors_are_explicit() {
    assert!(Tree::best_first_waves(0, 0, 16, 16, 7, |_| Ok(Vec::new())).is_err());
    assert!(
        Tree::best_first_waves(0, 1, 16, 16, 7, |_| {
            panic!("capacity must be checked before requests")
        })
        .is_err()
    );
    assert!(
        Tree::best_first_waves(0, 0, 16, 16, 0, |_| {
            panic!("depth must be checked before requests")
        })
        .is_err()
    );
}

#[test]
fn depth_waves_preserve_a_deep_first_multibranch_tree() {
    let scores = |_: u8, token: u32| {
        Distribution::top(
            vec![
                Choice {
                    token: token * 2 + 1,
                    logp: 0.9f64.ln(),
                },
                Choice {
                    token: token * 2 + 2,
                    logp: 0.1f64.ln(),
                },
            ],
            255,
        )
    };
    let mut serial_requests = 0;
    let serial = Tree::best_first(0, 100, 116, 16, 7, |row, token| {
        serial_requests += 1;
        scores(row, token)
    })
    .unwrap();
    let (wave, stats) = Tree::best_first_waves(0, 100, 116, 16, 7, |requests| {
        requests
            .iter()
            .map(|&(row, token)| scores(row, token))
            .collect()
    })
    .unwrap();
    assert_eq!(wave.nodes(), serial.nodes());
    assert!(serial_requests > 7);
    assert_eq!(stats.waves, 7);
}

#[test]
fn wave_ties_use_final_parent_order_instead_of_arena_order() {
    let scores = |depth: u8, token: u32| {
        let choices = match (depth, token) {
            (0, 0) => vec![(1, -1.0), (2, -2.0)],
            (1, 1) => vec![(3, -3.0)],
            (1, 2) => vec![(4, -1.0)],
            (2, 3) => vec![(5, -1.0)],
            (2, 4) => vec![(6, -2.0)],
            _ => vec![(token + 10, -2.0)],
        };
        Distribution::top(
            choices
                .into_iter()
                .map(|(token, logp)| Choice { token, logp })
                .collect(),
            64,
        )
    };
    let serial = Tree::best_first(0, 0, 7, 7, 7, scores).unwrap();
    let (wave, _) = Tree::best_first_waves(0, 0, 7, 7, 7, |requests| {
        requests
            .iter()
            .map(|&(row, token)| scores(row, token))
            .collect()
    })
    .unwrap();
    assert_eq!(
        serial.nodes().iter().map(|n| n.token).collect::<Vec<_>>(),
        [0, 1, 2, 4, 3, 6, 5]
    );
    assert_eq!(wave.nodes(), serial.nodes());
}

#[test]
fn wide_finite_logits_normalize_in_f64_without_underflow_error() {
    let d = Distribution::logits(&[1e38, -1e38, 1e38 - 1.0], 2).unwrap();
    assert_eq!(d.choices()[0].token, 0);
    assert_eq!(d.choices()[1].token, 2);
    assert!(
        d.choices()
            .iter()
            .all(|c| c.logp.is_finite() && c.logp <= 0.0)
    );
    let wide_two = Distribution::logits(&[1e38, -1e38], 2).unwrap();
    assert_eq!(wide_two.choices().len(), 2);
    assert!(wide_two.choices()[1].logp.is_finite());
}
