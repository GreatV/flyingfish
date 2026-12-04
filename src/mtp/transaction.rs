//! Verify with ordinary decode, restore, then replay before publication.
use super::MtpOptions;
use anyhow::{Result, ensure};

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    AfterDraft(usize),
    AfterVerify(usize),
    AfterRestore,
    AfterCanonical(usize),
    AfterReplay(usize),
    BeforePublish,
}

/// The Engine owns both state stores and the preallocated checkpoint. No token
/// escapes through this interface; only a completed round returns new tokens.
pub trait Backend {
    fn position(&self) -> usize;
    /// Number of positions that can be consumed while retaining legal next-step metadata.
    fn capacity(&self) -> usize;
    fn pending(&self) -> Result<u32>;
    fn save(&mut self, rows: usize) -> Result<()>;
    fn restore(&mut self, replay: bool) -> Result<()>;
    fn poison(&mut self);
    fn draft(&mut self, input: u32, depth: usize) -> Result<u32>;
    fn target_decode(&mut self, input: u32) -> Result<u32>;
    fn canonical_row(&mut self, input: u32) -> Result<()>;
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Round {
    pub tokens: Vec<u32>,
    pub proposals: Vec<u32>,
    pub matched: usize,
    pub accepted: usize,
    pub consumed: usize,
}

#[cfg(test)]
fn inject(fault: Option<Fault>, point: Fault) -> Result<()> {
    ensure!(fault != Some(point), "injected MTP failure at {point:?}");
    Ok(())
}

pub fn run<B: Backend>(
    backend: &mut B,
    options: MtpOptions,
    remaining: usize,
    eos: &[u32],
    #[cfg(test)] fault: Option<Fault>,
) -> Result<Round> {
    options.validate()?;
    let anchor = backend.pending()?;
    ensure!(
        backend.position() <= backend.capacity(),
        "MTP position exceeds capacity"
    );
    if remaining == 0 || eos.contains(&anchor) || backend.position() == backend.capacity() {
        return Ok(Round::default());
    }
    let available = backend.capacity() - backend.position();
    let k = options.depth.min(remaining - 1).min(available - 1);
    if let Err(error) = backend.save(k + 1) {
        backend.poison();
        return Err(error.context("MTP checkpoint save failed"));
    }
    let result = (|| -> Result<Round> {
        if k == 0 {
            backend.canonical_row(anchor)?;
            #[cfg(test)]
            inject(fault, Fault::AfterCanonical(0))?;
            let pending = backend.target_decode(anchor)?;
            #[cfg(test)]
            inject(fault, Fault::AfterReplay(0))?;
            #[cfg(test)]
            inject(fault, Fault::BeforePublish)?;
            return Ok(Round {
                tokens: vec![pending],
                consumed: 1,
                ..Round::default()
            });
        }
        let mut proposals = Vec::with_capacity(k);
        let mut input = anchor;
        for depth in 0..k {
            input = backend.draft(input, depth)?;
            proposals.push(input);
            #[cfg(test)]
            inject(fault, Fault::AfterDraft(depth))?;
        }
        let mut matched = 0;
        for row in 0..k {
            let input = if row == 0 { anchor } else { proposals[row - 1] };
            let expected = backend.target_decode(input)?;
            #[cfg(test)]
            inject(fault, Fault::AfterVerify(row))?;
            if expected != proposals[row] {
                break;
            }
            matched += 1;
        }
        let accepted = proposals[..matched]
            .iter()
            .position(|t| eos.contains(t))
            .unwrap_or(matched);
        backend.restore(true)?;
        #[cfg(test)]
        inject(fault, Fault::AfterRestore)?;
        let mut pending = anchor;
        for row in 0..=accepted {
            let input = if row == 0 { anchor } else { proposals[row - 1] };
            backend.canonical_row(input)?;
            #[cfg(test)]
            inject(fault, Fault::AfterCanonical(row))?;
            pending = backend.target_decode(input)?;
            if row < accepted {
                ensure!(
                    pending == proposals[row],
                    "M2a verify/replay greedy mismatch at row {row}"
                );
            }
            #[cfg(test)]
            inject(fault, Fault::AfterReplay(row))?;
        }
        let mut tokens = Vec::with_capacity(accepted + 1);
        tokens.extend_from_slice(&proposals[..accepted]);
        tokens.push(pending);
        ensure!(
            tokens.len() <= remaining && tokens.len() == accepted + 1,
            "MTP output accounting mismatch"
        );
        #[cfg(test)]
        inject(fault, Fault::BeforePublish)?;
        Ok(Round {
            tokens,
            proposals,
            matched,
            accepted,
            consumed: accepted + 1,
        })
    })();
    match result {
        Ok(round) => Ok(round),
        Err(error) => {
            if let Err(restore) = backend.restore(false) {
                backend.poison();
                return Err(restore.context(format!("MTP rollback failed after: {error:#}")));
            }
            Err(error)
        }
    }
}

#[cfg(test)]
#[path = "transaction_tests.rs"]
mod tests;
