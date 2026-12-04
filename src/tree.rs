use anyhow::{Result, ensure};
use std::{cmp::Ordering, collections::BinaryHeap};

pub const MAX_ROWS: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub token: u32,
    pub logp: f64,
}

#[derive(Clone, Debug)]
pub struct Distribution {
    choices: Vec<Choice>,
}

/// Upper bound on the summed probability of f32 log-probabilities normalized by an f32
/// logsumexp over `vocab` logits: exp(2u·max|logp| + (vocab + 1 + 3·ln vocab)·u), u = 2^-24.
pub fn f32_mass_bound(vocab: usize, max_abs_logp: f64) -> f64 {
    let u = f64::from(f32::EPSILON) / 2.0;
    let n = vocab as f64;
    (2.0 * u * max_abs_logp + (n + 1.0 + 3.0 * n.ln()) * u).exp()
}

#[derive(Clone, Copy)]
struct WorstTop {
    score: f32,
    token: u32,
}

impl PartialEq for WorstTop {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for WorstTop {}
impl PartialOrd for WorstTop {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for WorstTop {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.token.cmp(&other.token))
    }
}

impl Distribution {
    pub fn logits(logits: &[f32], branches: usize) -> Result<Self> {
        ensure!(
            !logits.is_empty() && logits.len() <= u32::MAX as usize,
            "invalid vocabulary size"
        );
        ensure!(
            branches > 0 && branches <= logits.len(),
            "invalid branch count"
        );
        let mut max = f32::NEG_INFINITY;
        for &v in logits {
            ensure!(
                v.is_finite() || v == f32::NEG_INFINITY,
                "nonfinite draft logits"
            );
            if v > max {
                max = v;
            }
        }
        ensure!(max.is_finite(), "draft distribution has no finite logits");
        let max_f64 = f64::from(max);
        let mut total = 0.0f64;
        let mut heap: BinaryHeap<WorstTop> = BinaryHeap::with_capacity(branches);
        for (token, &v) in logits.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            total += (f64::from(v) - max_f64).exp();
            let score = if v == 0.0 { 0.0 } else { v };
            let entry = WorstTop {
                score,
                token: token as u32,
            };
            if heap.len() < branches {
                heap.push(entry);
            } else if let Some(mut worst) = heap.peek_mut()
                && score > worst.score
            {
                *worst = entry;
            }
        }
        ensure!(
            total.is_finite() && total > 0.0,
            "invalid draft normalization"
        );
        let logz = total.ln();
        let choices: Vec<Choice> = heap
            .into_iter()
            .map(|entry| Choice {
                token: entry.token,
                logp: (f64::from(entry.score) - max_f64) - logz,
            })
            .collect();
        Self::top(choices, logits.len())
    }

    pub fn top(mut choices: Vec<Choice>, vocab: usize) -> Result<Self> {
        ensure!(!choices.is_empty(), "draft top candidates are empty");
        ensure!(
            choices.iter().all(|c| c.logp.is_finite() && c.logp <= 0.0),
            "invalid full-vocabulary normalized log probability"
        );
        ensure!(
            vocab >= choices.len(),
            "draft top candidates exceed the vocabulary"
        );
        ensure!(
            choices.iter().all(|c| (c.token as usize) < vocab),
            "draft top candidate token exceeds the vocabulary"
        );
        choices.sort_by(|a, b| b.logp.total_cmp(&a.logp).then(a.token.cmp(&b.token)));
        let mut mass = 0.0;
        for choice in &choices {
            mass += choice.logp.exp();
            let bound = f32_mass_bound(vocab, -choice.logp);
            ensure!(
                mass <= bound,
                "draft top candidate prefix mass {mass} exceeds the f32 normalization bound {bound}"
            );
        }
        for (i, c) in choices.iter().enumerate() {
            ensure!(
                !choices[..i].iter().any(|v| v.token == c.token),
                "duplicate draft top candidate"
            );
        }
        Ok(Self { choices })
    }

    pub fn choices(&self) -> &[Choice] {
        &self.choices
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub token: u32,
    pub parent: i32,
    pub depth: u8,
    pub position: usize,
    pub anc: u64,
    pub logp: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    nodes: Vec<Node>,
    prefix: usize,
    capacity: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WaveStats {
    pub waves: usize,
    pub requests: usize,
    pub batch_sizes: Vec<usize>,
    pub used_requests: usize,
}

struct Candidate {
    token: u32,
    parent: Option<usize>,
    depth: u8,
    logp: f64,
}

impl Candidate {
    fn order(nodes: &[Self], a: usize, b: usize) -> Ordering {
        if a == b {
            return Ordering::Equal;
        }
        let left = &nodes[a];
        let right = &nodes[b];
        left.logp
            .total_cmp(&right.logp)
            .then_with(|| right.depth.cmp(&left.depth))
            .then_with(|| match (left.parent, right.parent) {
                (Some(a), Some(b)) => Self::order(nodes, a, b),
                _ => Ordering::Equal,
            })
            .then_with(|| right.token.cmp(&left.token))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Walk {
    pub rows: Vec<usize>,
    pub bonus: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cursor {
    pub position: usize,
    pub token: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commit {
    pub matched: usize,
    pub output: Vec<u32>,
    pub rows: Vec<usize>,
    pub logits_row: usize,
    pub next: u32,
    pub position: usize,
}

#[derive(Clone, Debug)]
struct Pending {
    parent: usize,
    depth: u8,
    token: u32,
    logp: f64,
}

impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Pending {}
impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Pending {
    fn cmp(&self, other: &Self) -> Ordering {
        self.logp
            .total_cmp(&other.logp)
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.parent.cmp(&self.parent))
            .then_with(|| other.token.cmp(&self.token))
    }
}

impl Tree {
    fn extent(prefix: usize, capacity: usize, rows: usize) -> Result<()> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "tree requires 1..=64 rows including anchor"
        );
        ensure!(
            prefix
                .checked_add(rows)
                .is_some_and(|n| n <= capacity && n <= i32::MAX as usize),
            "tree temporary KV extent exceeds capacity or device position range"
        );
        Ok(())
    }

    pub fn edges(tokens: &[u32], parents: &[i32], prefix: usize, capacity: usize) -> Result<Self> {
        ensure!(
            tokens.len() == parents.len(),
            "tree token/parent extent mismatch"
        );
        Self::extent(prefix, capacity, tokens.len())?;
        ensure!(parents[0] == -1, "tree root must have parent -1");
        let mut nodes = Vec::with_capacity(tokens.len());
        nodes.push(Node {
            token: tokens[0],
            parent: -1,
            depth: 0,
            position: prefix,
            anc: 1,
            logp: 0.0,
        });
        let mut tree = Self {
            nodes,
            prefix,
            capacity,
        };
        for row in 1..tokens.len() {
            ensure!(
                parents[row] >= 0 && (parents[row] as usize) < row,
                "tree parents must precede their children"
            );
            tree.push(parents[row] as usize, tokens[row], 0.0)?;
        }
        Ok(tree)
    }

    fn push(&mut self, parent: usize, token: u32, logp: f64) -> Result<()> {
        ensure!(
            self.nodes.len() < MAX_ROWS && parent < self.nodes.len(),
            "invalid tree insertion"
        );
        ensure!(
            logp.is_finite() && logp <= 0.0,
            "invalid cumulative log probability"
        );
        ensure!(
            !self
                .nodes
                .iter()
                .any(|n| n.parent == parent as i32 && n.token == token),
            "duplicate token among siblings"
        );
        let row = self.nodes.len();
        Self::extent(self.prefix, self.capacity, row + 1)?;
        let p = &self.nodes[parent];
        let depth = p
            .depth
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("tree depth overflow"))?;
        let position = self
            .prefix
            .checked_add(usize::from(depth))
            .ok_or_else(|| anyhow::anyhow!("tree position overflow"))?;
        self.nodes.push(Node {
            token,
            parent: parent as i32,
            depth,
            position,
            anc: p.anc | (1u64 << row),
            logp,
        });
        Ok(())
    }

    pub fn best_first<F>(
        anchor: u32,
        prefix: usize,
        capacity: usize,
        budget: usize,
        depth: u8,
        mut distribution: F,
    ) -> Result<Self>
    where
        F: FnMut(u8, u32) -> Result<Distribution>,
    {
        Self::extent(prefix, capacity, budget)?;
        ensure!((1..=7).contains(&depth), "DSpark tree depth must be 1..=7");
        let mut tree = Self::edges(&[anchor], &[-1], prefix, capacity)?;
        let mut heap = BinaryHeap::new();
        if budget > 1 {
            tree.expand(0, &mut heap, &mut distribution)?;
        }
        while tree.nodes.len() < budget {
            let Some(p) = heap.pop() else { break };
            let row = tree.nodes.len();
            tree.push(p.parent, p.token, p.logp)?;
            if p.depth < depth && tree.nodes.len() < budget {
                tree.expand(row, &mut heap, &mut distribution)?;
            }
        }
        Ok(tree)
    }

    pub fn best_first_waves<F>(
        anchor: u32,
        prefix: usize,
        capacity: usize,
        budget: usize,
        depth: u8,
        mut batch: F,
    ) -> Result<(Self, WaveStats)>
    where
        F: FnMut(&[(u8, u32)]) -> Result<Vec<Distribution>>,
    {
        Self::extent(prefix, capacity, budget)?;
        ensure!((1..=7).contains(&depth), "DSpark tree depth must be 1..=7");
        let mut nodes = Vec::with_capacity(budget.saturating_mul(2));
        nodes.push(Candidate {
            token: anchor,
            parent: None,
            depth: 0,
            logp: 0.0,
        });
        let mut active = Vec::with_capacity(budget.saturating_mul(2));
        active.push(0usize);
        let mut stats = WaveStats {
            batch_sizes: Vec::with_capacity(usize::from(depth)),
            ..WaveStats::default()
        };
        let mut eligible = [0usize; MAX_ROWS];
        let mut req_slot = [0usize; MAX_ROWS];
        let mut requests: Vec<(u8, u32)> = Vec::with_capacity(budget.saturating_sub(1));
        for level in 0..depth {
            let mut eligible_len = 0usize;
            requests.clear();
            for &i in active.iter().take(budget - 1) {
                if nodes[i].depth == level {
                    let key = (level, nodes[i].token);
                    let slot = requests
                        .iter()
                        .position(|&existing| existing == key)
                        .unwrap_or_else(|| {
                            let s = requests.len();
                            requests.push(key);
                            s
                        });
                    eligible[eligible_len] = i;
                    req_slot[eligible_len] = slot;
                    eligible_len += 1;
                }
            }
            if eligible_len == 0 {
                break;
            }
            let distributions = batch(&requests)?;
            ensure!(
                distributions.len() == requests.len(),
                "tree batch returned {} distributions for {} ordered requests",
                distributions.len(),
                requests.len()
            );
            stats.waves += 1;
            stats.requests += requests.len();
            stats.batch_sizes.push(requests.len());
            for (&parent, &slot) in eligible[..eligible_len]
                .iter()
                .zip(&req_slot[..eligible_len])
            {
                let d = &distributions[slot];
                for choice in d.choices() {
                    let logp = nodes[parent].logp + choice.logp;
                    ensure!(
                        logp.is_finite() && logp <= nodes[parent].logp,
                        "invalid draft path probability"
                    );
                    active.push(nodes.len());
                    nodes.push(Candidate {
                        token: choice.token,
                        parent: Some(parent),
                        depth: level + 1,
                        logp,
                    });
                }
            }
            active.sort_by(|&a, &b| Candidate::order(&nodes, b, a));
            active.truncate(budget);
        }
        let mut rows = vec![None; nodes.len()];
        let mut tokens = [0u32; MAX_ROWS];
        let mut parents = [0i32; MAX_ROWS];
        let mut used = [(0u8, 0u32); MAX_ROWS];
        let mut used_len = 0usize;
        for (row, &i) in active.iter().enumerate() {
            rows[i] = Some(row);
            tokens[row] = nodes[i].token;
            parents[row] = match nodes[i].parent {
                Some(parent) => rows[parent]
                    .ok_or_else(|| anyhow::anyhow!("tree wave selection lost an ancestor"))?
                    as i32,
                None => -1,
            };
            if row < budget - 1 && nodes[i].depth < depth {
                let key = (nodes[i].depth, nodes[i].token);
                if !used[..used_len].contains(&key) {
                    used[used_len] = key;
                    used_len += 1;
                }
            }
        }
        stats.used_requests = used_len;
        let len = active.len();
        let mut tree = Self::edges(&tokens[..len], &parents[..len], prefix, capacity)?;
        for (node, &i) in tree.nodes.iter_mut().zip(&active) {
            node.logp = nodes[i].logp;
        }
        Ok((tree, stats))
    }

    fn expand<F>(
        &self,
        parent: usize,
        heap: &mut BinaryHeap<Pending>,
        distribution: &mut F,
    ) -> Result<()>
    where
        F: FnMut(u8, u32) -> Result<Distribution>,
    {
        let p = &self.nodes[parent];
        let d = distribution(p.depth, p.token)?;
        for c in d.choices {
            let logp = p.logp + c.logp;
            ensure!(
                logp.is_finite() && logp <= p.logp,
                "invalid draft path probability"
            );
            heap.push(Pending {
                parent,
                depth: p.depth + 1,
                token: c.token,
                logp,
            });
        }
        Ok(())
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn prefix(&self) -> usize {
        self.prefix
    }

    pub fn walk(&self, predictions: &[u32]) -> Result<Walk> {
        ensure!(
            predictions.len() == self.nodes.len(),
            "tree prediction extent mismatch"
        );
        let mut rows = vec![0];
        let mut row = 0;
        for (i, node) in self.nodes.iter().enumerate().skip(1) {
            if node.parent == row as i32 && node.token == predictions[row] {
                rows.push(i);
                row = i;
            }
        }
        Ok(Walk {
            rows,
            bonus: predictions[row],
        })
    }

    pub fn select(&self, predictions: &[u32], limit: usize, eos: &[u32]) -> Result<Commit> {
        ensure!(limit > 0, "tree output limit must be positive");
        let mut walk = self.walk(predictions)?;
        let mut output: Vec<u32> = walk.rows[1..]
            .iter()
            .map(|&i| self.nodes[i].token)
            .collect();
        output.push(walk.bonus);
        let matched = walk.rows.len() - 1;
        let end = eos
            .iter()
            .filter_map(|token| output.iter().position(|v| v == token))
            .min()
            .map_or(output.len(), |i| i + 1);
        output.truncate(limit.min(end));
        walk.rows.truncate(output.len());
        let rows = walk.rows;
        let next = *output.last().expect("positive output limit");
        let logits_row = *rows.last().expect("root is committed");
        let position = self
            .prefix
            .checked_add(output.len())
            .ok_or_else(|| anyhow::anyhow!("tree commit position overflow"))?;
        ensure!(position <= self.capacity, "tree commit exceeds capacity");
        Ok(Commit {
            matched,
            output,
            rows,
            logits_row,
            next,
            position,
        })
    }

    pub fn check_commit(
        &self,
        plan: &Commit,
        predictions: &[u32],
        eos: &[u32],
        cursor: &Cursor,
    ) -> Result<()> {
        ensure!(
            cursor.position == self.prefix && cursor.token == self.nodes[0].token,
            "tree transaction cursor is stale"
        );
        let expected = self.select(predictions, plan.output.len(), eos)?;
        ensure!(
            *plan == expected,
            "tree transaction commit plan is inconsistent"
        );
        Ok(())
    }

    /// KV and hidden work must complete before the caller publishes this logical cursor.
    pub fn finish(
        &self,
        plan: &Commit,
        predictions: &[u32],
        eos: &[u32],
        cursor: &mut Cursor,
    ) -> Result<()> {
        self.check_commit(plan, predictions, eos, cursor)?;
        *cursor = Cursor {
            position: plan.position,
            token: plan.next,
        };
        Ok(())
    }
}

#[cfg(test)]
#[path = "tree_tests.rs"]
mod tests;
