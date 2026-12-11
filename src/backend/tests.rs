use super::*;

#[test]
fn tree_budget_limits_rows_depth_roots_and_physical_slots() {
    let parents = [-1, 0, 0, 1];
    let positions = [100, 101, 101, 102];
    let step = Step {
        rows: 4,
        input: Input::Ids,
        head: Head::All,
        mask: Mask::Tree {
            parents: &parents,
            positions: &positions,
        },
    };
    assert!(SpecBudget::Tree16.check_tree(step, 100, 104).is_ok());
    assert!(SpecBudget::Chain.check_tree(step, 100, 104).is_err());
    assert!(SpecBudget::Tree16.check_tree(step, 100, 103).is_err());
    let roots = [-1, 0, -1, 1];
    assert!(
        SpecBudget::Tree16
            .check_tree(
                Step {
                    mask: Mask::Tree {
                        parents: &roots,
                        positions: &positions
                    },
                    ..step
                },
                100,
                104
            )
            .is_err()
    );
    let chain: Vec<_> = (0..9).map(|i| i - 1).collect();
    let deep: Vec<_> = (100..109).collect();
    assert!(
        SpecBudget::Tree16
            .check_tree(
                Step {
                    rows: 9,
                    mask: Mask::Tree {
                        parents: &chain,
                        positions: &deep
                    },
                    ..step
                },
                100,
                128
            )
            .is_err()
    );
    assert_eq!(SpecBudget::Tree64.workspace_rows(8), 64);
    assert_eq!(SpecBudget::Tree64.workspace_rows(64), 64);
    assert_eq!(SpecBudget::Tree64.workspace_rows(256), 256);
    assert_eq!(SpecBudget::Chain.workspace_rows(8), 8);
}

#[test]
fn verification_accepts_128_rows_and_rejects_cycles() {
    let parents: Vec<i32> = (0..128).map(|i| i - 1).collect();
    let positions: Vec<usize> = (0..128).collect();
    let step = Step {
        rows: 128,
        input: Input::Ids,
        head: Head::All,
        mask: Mask::Tree {
            parents: &parents,
            positions: &positions,
        },
    };
    let declared = std::collections::BTreeSet::from([128]);
    assert!(step.check(128, 128, &declared).is_ok());
    assert!(step.check(127, 128, &declared).is_err());
    let mut invalid = parents.clone();
    invalid[64] = 64;
    assert!(
        Step {
            mask: Mask::Tree {
                parents: &invalid,
                positions: &positions
            },
            ..step
        }
        .check(128, 128, &declared)
        .is_err()
    );
}
