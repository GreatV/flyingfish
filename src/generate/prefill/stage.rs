use super::{DensePlacement, pinned_host_overhead, spread_streamed};
use anyhow::{Context, Result, ensure};

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy)]
pub(crate) struct DenseStage<'a> {
    pub device: &'a [usize],
    pub source: &'a [usize],
    pub visits: usize,
    pub load_scratch: usize,
    pub device_staging: usize,
    pub fill_largest: &'a [usize],
    pub fill_workers: usize,
    pub resident_preload_bytes: usize,
    /// Lower bound on the compute of one layer in seconds. The fill of a streamed layer hides
    /// behind the compute of the layers before it; 0 hides nothing.
    pub compute_floor: f64,
    /// Per-layer read cost score (confirmed slow strata); empty or all-equal keeps today's spread.
    pub read_cost: &'a [u32],
    pub in_place: bool,
}

/// Reader counts a disk supply takes, ascending: the calibration measures every count and a
/// placement prices every count of the first stage.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const READER_COUNTS: [usize; 4] = [1, 2, 4, 8];
/// Of the reader counts priced within this fraction of the least price, the fewest readers win.
#[cfg(any(feature = "cuda", feature = "rocm"))]
const READER_MARGIN: f64 = 0.05;

/// Host bytes a disk supply holds while `disk_layers` of a plan stay on disk: one slot of
/// `slot_bytes` and one `scratch` buffer per worker, `workers` at most and never more than
/// the disk layers, which is the slot count the supply spawns.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn supply_reserve(
    (slot_bytes, scratch, disk_layers, workers): (usize, usize, usize, usize),
) -> Result<usize> {
    slot_bytes
        .checked_add(scratch)
        .and_then(|per_worker| workers.min(disk_layers).checked_mul(per_worker))
        .context("dense supply reserve overflow")
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl DenseStage<'_> {
    /// One shared pair replaces the smaller pair's rounded payload. Both tiers keep their mapping pages.
    pub(crate) fn shared_upload(
        stages: [Self; 3],
        first: &DensePlacement,
        second: &DensePlacement,
        page: usize,
    ) -> Result<(usize, usize)> {
        #[cfg(test)]
        if crate::backend::gpu::weights::IN_PLACE_ON_TWO_POOLS
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return Ok((0, 0));
        }
        for (stage, plan) in stages.iter().zip([first, second]) {
            if stage.device_staging != 0
                || stage.device != stage.source
                || plan.slots.iter().flatten().take(4).count() < 4
            {
                return Ok((0, 0));
            }
        }
        let smaller = first.slot_bytes.min(second.slot_bytes);
        let saved = smaller
            .div_ceil(page)
            .checked_mul(page)
            .and_then(|n| n.checked_mul(2))
            .context("shared upload charge overflow")?;
        Ok((first.slot_bytes.max(second.slot_bytes), saved))
    }

    pub(crate) fn minimum_device_bytes(self, page: usize) -> Result<usize> {
        self.choices(usize::MAX, page)?
            .into_iter()
            .map(|(bytes, _)| bytes)
            .min()
            .context("resident stage has no legal device tier")
    }

    /// The least pool bytes a one-pool placement of the stage holds beyond its device tier: over
    /// the stage's candidates the least of its device bytes, its supply reserve at `readers` and
    /// the pinned-page metadata of its ring, less the tier. The optional decoder preload ring is
    /// omitted because `try_price_dense_stages` accepts placements with `keeps_preload_ring = false`.
    pub(super) fn pooled_tier(self, (readers, page): (usize, usize)) -> Result<usize> {
        let tier = self.minimum_device_bytes(page)?;
        self.choices(usize::MAX, page)?
            .into_iter()
            .map(|(device, plan)| {
                let disk_layers = plan.slots.iter().flatten().count();
                let ring_slot = plan.slot_bytes.max(self.device_staging);
                let reserve = supply_reserve((ring_slot, self.load_scratch, disk_layers, readers))?;
                let ring = readers
                    .min(disk_layers)
                    .checked_mul(ring_slot)
                    .context("resident supply ring overflow")?;
                Ok((device + reserve + pinned_host_overhead(ring)).saturating_sub(tier))
            })
            .try_fold(usize::MAX, |least, held| held.map(|held| least.min(held)))
    }

    pub(super) fn choices(self, limit: usize, page: usize) -> Result<Vec<(usize, DensePlacement)>> {
        ensure!(
            !self.device.is_empty()
                && self.source.len() == self.device.len()
                && (self.read_cost.is_empty() || self.read_cost.len() == self.device.len())
                && self.visits > 0
                && self.compute_floor.is_finite()
                && self.compute_floor >= 0.0
                && self.device.iter().chain(self.source).all(|&n| n > 0),
            "invalid resident stage extent"
        );
        let keys: Vec<_> = (0..self.device.len())
            .map(|i| (self.device[i], self.cost(i)))
            .collect();
        let mut order: Vec<_> = (0..self.device.len()).collect();
        order.sort_by_key(|&index| std::cmp::Reverse(keys[index]));
        let mut out = Vec::new();
        let mut resident_bytes = 0usize;
        let mut resident_device = 0usize;
        let charge = |bytes: usize| {
            bytes
                .div_ceil(page)
                .checked_mul(page)
                .context("resident stage device allocation overflow")
        };
        for first in 0..=order.len() {
            let streamed = spread_streamed(&keys, &order[first..]);
            let slot_bytes = streamed
                .iter()
                .map(|&index| self.device[index])
                .max()
                .unwrap_or(0);
            let slots = charge(slot_bytes)?
                .checked_add(if streamed.is_empty() { 0 } else { page })
                .and_then(|n| n.checked_mul(2))
                .context("resident upload and mapping slots overflow")?;
            let staging = if streamed.is_empty() {
                0
            } else {
                charge(self.device_staging)?
            };
            let device = slots
                .checked_add(staging)
                .and_then(|bytes| bytes.checked_add(resident_device))
                .context("resident stage device extent overflow")?;
            if device <= limit {
                let mut slots = vec![None; order.len()];
                let mut slot = 0;
                let mut disk_bytes = 0usize;
                for (index, bytes) in self.source.iter().enumerate() {
                    if streamed.contains(&index) {
                        slots[index] = Some(slot % 2);
                        slot += 1;
                        disk_bytes = disk_bytes
                            .checked_add(*bytes)
                            .context("resident disk extent overflow")?;
                    }
                }
                out.push((
                    device,
                    DensePlacement {
                        host: vec![false; slots.len()],
                        slots,
                        slot_bytes,
                        resident_bytes,
                        host_bytes: 0,
                        disk_bytes,
                    },
                ));
            }
            if let Some(&index) = order.get(first) {
                resident_bytes = resident_bytes
                    .checked_add(self.device[index])
                    .context("resident stage weight extent overflow")?;
                resident_device = resident_device
                    .checked_add(charge(self.device[index])?)
                    .context("resident stage device allocation overflow")?;
            }
        }
        Ok(out)
    }

    /// Seconds over the visits that the stream waits on weights: the end of the last layer's
    /// compute less the compute itself, every layer computing for `compute`. An upload waits for
    /// its read, for the upload before it and for the compute that frees its device slot.
    /// Uploaded layers with concurrent readers at `workers > 1` are approximated as one FIFO pipe at aggregate `disk`.
    pub(crate) fn price(
        self,
        plan: &DensePlacement,
        (pcie, disk): (f64, f64),
        compute: f64,
        workers: usize,
    ) -> f64 {
        if self.in_place {
            return self.in_place_price(plan, disk, compute, workers);
        }
        let mut read_at = 0.0f64;
        let mut upload_at = 0.0f64;
        let mut compute_at = 0.0f64;
        let mut compute_sum = 0.0f64;
        let disk_layers = plan
            .slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, host)| slot.is_some() && !**host)
            .count();
        let mut reusable = vec![0.0f64; workers.min(disk_layers)];
        let mut idle_at = [0.0f64; 2];
        let mut next = 0;
        for (layer, slot) in plan.slots.iter().enumerate() {
            let Some(slot) = *slot else {
                compute_at += compute;
                compute_sum += compute;
                continue;
            };
            let bytes = self.source[layer] as f64;
            if !plan.host[layer] {
                read_at = read_at.max(reusable[next]) + bytes / disk;
            }
            upload_at = upload_at.max(read_at).max(idle_at[slot]) + bytes / pcie;
            if !plan.host[layer] {
                reusable[next] = upload_at;
                next = (next + 1) % reusable.len();
            }
            compute_at = compute_at.max(upload_at) + compute;
            idle_at[slot] = compute_at;
            compute_sum += compute;
        }
        (compute_at - compute_sum).max(0.0) * self.visits as f64
    }

    fn in_place_price(self, plan: &DensePlacement, disk: f64, compute: f64, workers: usize) -> f64 {
        if compute == 0.0 || plan.disk_bytes == 0 {
            return plan.disk_bytes as f64 / disk * self.visits as f64;
        }
        let layers = plan.slots.iter().flatten().count();
        let mut reads = (0..self.visits)
            .flat_map(|_| plan.slots.iter().zip(self.source))
            .filter_map(|(slot, &bytes)| slot.map(|_| bytes as f64 / disk));
        let mut pending: std::collections::VecDeque<_> =
            reads.by_ref().take(workers.min(layers)).collect();
        let mut wait = 0.0;
        for slot in (0..self.visits).flat_map(|_| &plan.slots) {
            // Each active read receives the same service until the demanded read completes.
            if slot.is_some() {
                let demand = pending
                    .pop_front()
                    .expect("each disk layer has an issued read");
                wait += demand;
                for other in &mut pending {
                    wait += other.min(demand);
                    *other = (*other - demand).max(0.0);
                }
            }
            let mut left = compute;
            while left > 0.0 {
                let active = pending.iter().filter(|&&s| s > 0.0);
                let count = active.clone().count() as f64;
                if count == 0.0 {
                    break;
                }
                let next = active.copied().fold(f64::INFINITY, f64::min);
                let share = (left / count).min(next);
                for other in &mut pending {
                    *other = (*other - share).max(0.0);
                }
                left -= next * count;
            }
            // The in-place slot stays bound through the layer's compute.
            if slot.is_some()
                && let Some(read) = reads.next()
            {
                pending.push_back(read);
            }
        }
        wait
    }

    fn pin(self, plan: &mut DensePlacement, layer: usize) {
        let bytes = self.source[layer];
        plan.host[layer] = true;
        plan.host_bytes += bytes;
        plan.disk_bytes -= bytes;
    }

    fn cost(self, index: usize) -> u32 {
        self.read_cost.get(index).copied().unwrap_or(0)
    }

    fn pin_order(self, len: usize) -> Vec<usize> {
        let mut order: Vec<_> = (0..len).collect();
        order.sort_by_key(|&layer| std::cmp::Reverse(self.cost(layer)));
        order
    }

    fn spread_pins(self, plan: &mut DensePlacement) {
        let key = |i: usize| (self.cost(i), self.source[i], self.fill_largest.get(i));
        let mut streamed: Vec<_> = (0..plan.slots.len())
            .filter(|&i| plan.slots[i].is_some())
            .collect();
        streamed.sort_by_key(|&i| key(i));
        for group in streamed.chunk_by(|&a, &b| key(a) == key(b)) {
            let count = group.iter().filter(|&&i| plan.host[i]).count();
            let mut phase = 0;
            for &i in group {
                plan.host[i] = phase < count;
                phase = (phase + group.len() - count) % group.len();
            }
        }
    }

    pub(crate) fn price_pins(
        self,
        plan: &DensePlacement,
        rates: (f64, f64),
        workers: usize,
    ) -> (f64, Option<DensePlacement>) {
        let price = |p| self.price(p, rates, self.compute_floor, workers);
        let original = price(plan);
        if self.compute_floor > 0.0 && plan.host_bytes > 0 && plan.disk_bytes > 0 {
            let mut spread = plan.clone();
            self.spread_pins(&mut spread);
            let seconds = price(&spread);
            if seconds < original {
                return (seconds, Some(spread));
            }
        }
        (original, None)
    }

    /// `workers` is the reader count of the stage's own supply: its reserve is charged for it.
    fn host_options(
        self,
        plan: &DensePlacement,
        rates: (f64, f64),
        (workers, interleave): (usize, bool),
    ) -> Result<HostOptions> {
        ensure!(
            self.fill_largest.is_empty() || self.fill_largest.len() == self.source.len(),
            "dense stage fill tensor count differs from layer count"
        );
        let disk_layers = plan.slots.iter().flatten().count();
        let ring_slot = plan.slot_bytes.max(self.device_staging);
        let reserve = |pinned: usize| {
            supply_reserve((ring_slot, self.load_scratch, disk_layers - pinned, workers))
        };
        let full = reserve(0)?;
        let mut plan = plan.clone();
        let mut choices = vec![HostChoice {
            held: full,
            reserve: full,
            fill_bounce: 0,
            layers: 0,
            spread: false,
            seconds: self.price(&plan, rates, self.compute_floor, workers),
        }];
        let mut layers = 0;
        let mut max_fill_tensor = 0usize;
        for layer in self.pin_order(plan.slots.len()) {
            if self.in_place {
                break;
            }
            if plan.slots[layer].is_some() {
                self.pin(&mut plan, layer);
                layers += 1;
                max_fill_tensor =
                    max_fill_tensor.max(self.fill_largest.get(layer).copied().unwrap_or(0));
                let fill_bounce = self
                    .fill_workers
                    .checked_mul(max_fill_tensor)
                    .context("resident fill bounce overflow")?;
                let reserve = reserve(layers)?;
                let (seconds, spread) = if interleave {
                    self.price_pins(&plan, rates, workers)
                } else {
                    (self.price(&plan, rates, self.compute_floor, workers), None)
                };
                choices.push(HostChoice {
                    held: plan
                        .host_bytes
                        .checked_add(reserve)
                        .context("resident host tier extent overflow")?,
                    reserve,
                    fill_bounce,
                    layers,
                    spread: spread.is_some(),
                    seconds,
                });
            }
        }
        // A choice that another matches on seconds, held bytes, fill bounce and pinned layers,
        // with one of them lower, leaves the set; the pinned layers are the device mapping pages
        // it needs.
        let dominated = |index: usize| {
            let choice = &choices[index];
            choices.iter().enumerate().any(|(other, rival)| {
                other != index
                    && rival.seconds <= choice.seconds
                    && rival.held <= choice.held
                    && rival.fill_bounce <= choice.fill_bounce
                    && rival.layers <= choice.layers
                    && (rival.seconds < choice.seconds
                        || rival.held < choice.held
                        || rival.fill_bounce < choice.fill_bounce
                        || rival.layers < choice.layers)
            })
        };
        let keep: Vec<_> = (0..choices.len()).map(|index| !dominated(index)).collect();
        let choices: Vec<_> = choices
            .into_iter()
            .zip(keep)
            .filter_map(|(choice, keep)| keep.then_some(choice))
            .collect();
        Ok(HostOptions {
            tail: choices.partition_point(|choice| choice.reserve == full),
            least: choices.iter().map(|choice| choice.held).min().unwrap_or(0),
            choices,
        })
    }

    pub(super) fn pin_layers(self, plan: &DensePlacement, count: usize) -> DensePlacement {
        let mut plan = plan.clone();
        let mut remaining = count;
        for layer in self.pin_order(plan.slots.len()) {
            if remaining > 0 && plan.slots[layer].is_some() {
                self.pin(&mut plan, layer);
                remaining -= 1;
            }
        }
        plan
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
struct HostChoice {
    /// Host bytes the choice holds: its pinned tiers and its supply.
    held: usize,
    reserve: usize,
    fill_bounce: usize,
    layers: usize,
    spread: bool,
    seconds: f64,
}

/// The host choices of one stage beside one base placement, in recorded order: seconds fall
/// with every later choice, and no choice is matched by another on seconds, held bytes and
/// pinned layers with one of them lower. The leading run holds every ring worker's reserve;
/// the tail holds fewer once pinning leaves the stage fewer disk layers than ring workers.
#[cfg(any(feature = "cuda", feature = "rocm"))]
struct HostOptions {
    choices: Vec<HostChoice>,
    tail: usize,
    least: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl HostOptions {
    /// The choices holding at most `room` host bytes, from the most pinned to the least: a tie
    /// in seconds goes to the choice that pins the most and holds the least among those that fit.
    fn fitting(&self, room: usize) -> impl Iterator<Item = &HostChoice> + '_ {
        self.choices
            .iter()
            .rev()
            .filter(move |choice| choice.held <= room)
    }

    /// The last choice holding at most `room` host bytes with at most `mappings` host mappings.
    fn last_fitting(&self, room: usize, mappings: usize) -> Option<&HostChoice> {
        let fits = |choice: &HostChoice| choice.held <= room && choice.layers <= mappings;
        let lead = self.choices[..self.tail].partition_point(|choice| fits(choice));
        let mut last = lead.checked_sub(1);
        for index in self.tail..self.choices.len() {
            if fits(&self.choices[index]) {
                last = Some(index);
            }
        }
        last.map(|index| &self.choices[index])
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct PricedDense {
    pub plans: [DensePlacement; 3],
    pub device_bytes: [usize; 3],
    /// Weight seconds of the placed plans per stage: with no compute to hide behind, and as priced.
    pub fill_seconds: [f64; 3],
    pub exposed_seconds: [f64; 3],
    pub decoder_resident_seconds: Option<f64>,
    pub decoder_streamed_seconds: Option<f64>,
    pub keeps_preload_ring: bool,
    /// Readers each stage's supply spawns.
    pub stage_workers: [usize; 3],
    /// The transfer rates the placement was priced at.
    pub rates: StageRates,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl PricedDense {
    pub(crate) fn improves(
        &self,
        original: &Self,
        visits: [usize; 3],
        original_decoder: usize,
        group_seconds: f64,
    ) -> Result<bool> {
        let bytes = |p: &Self, decoder| {
            p.plans
                .iter()
                .zip([visits[0], visits[1], decoder])
                .try_fold(0u128, |sum, (plan, n)| {
                    sum.checked_add(plan.disk_bytes as u128 * n as u128)
                        .context("dense session disk bytes overflow")
                })
        };
        Ok(self.keeps_preload_ring == original.keeps_preload_ring
            && self.seconds() + visits[2] as f64 * group_seconds
                < original.seconds() + original_decoder as f64 * group_seconds
            && bytes(self, visits[2])? <= bytes(original, original_decoder)?)
    }

    /// The placement's price: the three stages' weight seconds a request with the decoder's
    /// dispatch, at the better decoder tier.
    pub(crate) fn seconds(&self) -> f64 {
        self.decoder_resident_seconds
            .into_iter()
            .chain(self.decoder_streamed_seconds)
            .min_by(f64::total_cmp)
            .expect("a recorded placement priced a decoder tier")
    }
}

/// The price at one reader count of the first stage: its read rate, and the placement's price
/// at that count and whether that placement keeps the decoder's preload ring, `None` where no
/// placement fits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct ReaderPrice {
    pub workers: usize,
    pub rate: f64,
    pub seconds: Option<f64>,
    pub ring: Option<bool>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Default)]
struct BestDense {
    best: Option<(f64, [DensePlacement; 3], [usize; 3])>,
    decoder_resident_seconds: Option<f64>,
    decoder_streamed_seconds: Option<f64>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl BestDense {
    fn record(
        &mut self,
        stages: [DenseStage<'_>; 3],
        base: [&DensePlacement; 3],
        device_base: [usize; 3],
        chosen: [&HostChoice; 3],
        (decoder_dispatch, device_page): (f64, usize),
    ) {
        let seconds = chosen[0].seconds + chosen[1].seconds + chosen[2].seconds + decoder_dispatch;
        let alternative = if base[2].slot_bytes == 0 {
            &mut self.decoder_resident_seconds
        } else {
            &mut self.decoder_streamed_seconds
        };
        if alternative.is_none_or(|other| seconds < other) {
            *alternative = Some(seconds);
        }
        if self
            .best
            .as_ref()
            .is_none_or(|(previous, _, _)| seconds < *previous)
        {
            self.best = Some((
                seconds,
                std::array::from_fn(|i| {
                    let mut plan = stages[i].pin_layers(base[i], chosen[i].layers);
                    if chosen[i].spread {
                        stages[i].spread_pins(&mut plan);
                    }
                    plan
                }),
                [
                    device_base[0] + chosen[0].layers * device_page,
                    device_base[1] + chosen[1].layers * device_page,
                    device_base[2] + chosen[2].layers * device_page,
                ],
            ));
        }
    }

    fn finish(
        self,
        stages: [DenseStage<'_>; 3],
        rates: StageRates,
        (keeps_preload_ring, stage_workers): (bool, [usize; 3]),
    ) -> Option<PricedDense> {
        let rate = |stage: usize| (rates.pcie, rates.disk[stage]);
        self.best.map(|(_, plans, device_bytes)| PricedDense {
            fill_seconds: std::array::from_fn(|stage| {
                stages[stage].price(&plans[stage], rate(stage), 0.0, stage_workers[stage])
            }),
            exposed_seconds: std::array::from_fn(|stage| {
                stages[stage].price(
                    &plans[stage],
                    rate(stage),
                    stages[stage].compute_floor,
                    stage_workers[stage],
                )
            }),
            plans,
            device_bytes,
            decoder_resident_seconds: self.decoder_resident_seconds,
            decoder_streamed_seconds: self.decoder_streamed_seconds,
            keeps_preload_ring,
            stage_workers,
            rates,
        })
    }
}

/// Transfer rates of the priced stages: the pinned upload rate, each stage's own aggregate read
/// rate over the files it reads, and the first stage's at every count of [`READER_COUNTS`].
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy)]
pub(crate) struct StageRates {
    pub pcie: f64,
    pub disk: [f64; 3],
    pub readers: [f64; 4],
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl From<(f64, f64)> for StageRates {
    /// One read rate for every stage, at every reader count.
    fn from((pcie, disk): (f64, f64)) -> Self {
        Self {
            pcie,
            disk: [disk; 3],
            readers: [disk; 4],
        }
    }
}

/// The priced placement with every stage's supply at `ring_workers` readers, a placement that
/// fits or an error.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn price_dense_stages(
    stages: [DenseStage<'_>; 3],
    (device_limit, host_limit, device_page): (usize, usize, usize),
    rates: impl Into<StageRates>,
    ring_workers: usize,
) -> Result<PricedDense> {
    try_price_dense_stages(
        false,
        stages,
        (device_limit, host_limit, device_page),
        rates.into(),
        0.0,
        [ring_workers; 3],
        false,
    )?
    .with_context(|| {
        format!(
            "resident slots and weights cannot fit device={device_limit} host={host_limit} bytes"
        )
    })
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn try_price_dense_stages(
    share: bool,
    stages: [DenseStage<'_>; 3],
    limits: (usize, usize, usize),
    rates: impl Into<StageRates>,
    dispatch: f64,
    workers: [usize; 3],
    pooled: bool,
) -> Result<Option<PricedDense>> {
    let order = (share, true);
    price_order(order, stages, limits, rates, dispatch, workers, pooled)
}

/// The priced placement whose supplies spawn `stage_workers` readers, one count a stage:
/// `None` where no placement fits. On one pool of host and device (`one_pool`) no stage pins a
/// layer: each supply's reserve, the pinned-page metadata of its ring and the decoder's preload
/// ring are held out of `device_limit`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn price_order(
    (share_upload, interleave): (bool, bool),
    stages: [DenseStage<'_>; 3],
    (device_limit, host_limit, device_page): (usize, usize, usize),
    rates: impl Into<StageRates>,
    decoder_stream_layer_seconds: f64,
    stage_workers: [usize; 3],
    one_pool: bool,
) -> Result<Option<PricedDense>> {
    let rates = rates.into();
    let rate = |stage: usize| (rates.pcie, rates.disk[stage]);
    ensure!(
        [rates.pcie, rates.disk[0], rates.disk[1], rates.disk[2]]
            .into_iter()
            .all(|n| n.is_finite() && n > 0.0),
        "invalid resident placement transfer rates"
    );
    ensure!(
        stage_workers.into_iter().all(|workers| workers > 0),
        "dense supply worker counts {stage_workers:?}"
    );
    ensure!(device_page > 0, "invalid resident device page size");
    let choices = [
        stages[0].choices(device_limit, device_page)?,
        stages[1].choices(device_limit, device_page)?,
        stages[2].choices(device_limit, device_page)?,
    ];
    let decoder_dispatch: Vec<_> = choices[2]
        .iter()
        .map(|(_, plan)| {
            decoder_stream_layer_seconds
                * (stages[2].visits * plan.slots.iter().flatten().count()) as f64
        })
        .collect();
    let options = [
        choices[0]
            .iter()
            .map(|(_, plan)| stages[0].host_options(plan, rate(0), (stage_workers[0], interleave)))
            .collect::<Result<Vec<_>>>()?,
        choices[1]
            .iter()
            .map(|(_, plan)| stages[1].host_options(plan, rate(1), (stage_workers[1], interleave)))
            .collect::<Result<Vec<_>>>()?,
        choices[2]
            .iter()
            .map(|(_, plan)| stages[2].host_options(plan, rate(2), (stage_workers[2], interleave)))
            .collect::<Result<Vec<_>>>()?,
    ];
    let mut with_ring = BestDense::default();
    let mut fallback = BestDense::default();
    if one_pool {
        for (i, (d0, c0)) in choices[0].iter().enumerate() {
            for (j, (d1, c1)) in choices[1].iter().enumerate() {
                for (k, (d2, c2)) in choices[2].iter().enumerate() {
                    // A stage's first choice pins no layer and holds its whole supply reserve
                    // and the pinned-page metadata of its ring.
                    let held = [&options[0][i], &options[1][j], &options[2][k]]
                        .map(|stage| stage.choices[0].held);
                    let pinned = [(c0, 0), (c1, 1), (c2, 2)].into_iter().try_fold(
                        0usize,
                        |pinned, (plan, stage)| {
                            let ring_slot = plan.slot_bytes.max(stages[stage].device_staging);
                            let readers =
                                stage_workers[stage].min(plan.slots.iter().flatten().count());
                            pinned
                                .checked_add(
                                    ring_slot
                                        .checked_mul(readers)
                                        .context("resident supply ring overflow")?,
                                )
                                .context("resident pinned ring overflow")
                        },
                    )?;
                    let supply = held
                        .into_iter()
                        .try_fold(pinned_host_overhead(pinned), usize::checked_add)
                        .context("resident pooled supply extent overflow")?;
                    let Some(host_room) = host_limit.checked_sub(supply) else {
                        continue;
                    };
                    let Some(room) = device_limit
                        .checked_sub(*d0)
                        .and_then(|n| n.checked_sub(*d1))
                        .and_then(|n| n.checked_sub(*d2))
                        .and_then(|n| n.checked_sub(supply))
                    else {
                        continue;
                    };
                    let preload_bytes = if c2.resident_bytes > 0 {
                        stages[2].resident_preload_bytes
                    } else {
                        0
                    };
                    let chosen = [
                        &options[0][i].choices[0],
                        &options[1][j].choices[0],
                        &options[2][k].choices[0],
                    ];
                    if room.min(host_room) >= preload_bytes {
                        with_ring.record(
                            stages,
                            [c0, c1, c2],
                            [*d0, *d1, *d2],
                            chosen,
                            (decoder_dispatch[k], device_page),
                        );
                    } else if with_ring.best.is_none() {
                        fallback.record(
                            stages,
                            [c0, c1, c2],
                            [*d0, *d1, *d2],
                            chosen,
                            (decoder_dispatch[k], device_page),
                        );
                    }
                }
            }
        }
        return Ok(if with_ring.best.is_some() {
            with_ring.finish(stages, rates, (true, stage_workers))
        } else {
            fallback.finish(stages, rates, (false, stage_workers))
        });
    }
    for (i, (d0, c0)) in choices[0].iter().enumerate() {
        for (j, (d1, c1)) in choices[1].iter().enumerate() {
            let saved = if share_upload {
                DenseStage::shared_upload(stages, c0, c1, device_page)?.1
            } else {
                0
            };
            let second_device = d1
                .checked_sub(saved)
                .context("shared upload exceeds second tier")?;
            for (k, (d2, c2)) in choices[2].iter().enumerate() {
                let Some(mapping_capacity) = d0
                    .checked_add(second_device)
                    .and_then(|n| n.checked_add(*d2))
                    .and_then(|n| device_limit.checked_sub(n))
                    .map(|room| room / device_page)
                else {
                    continue;
                };
                let (firsts, seconds, decoder) = (&options[0][i], &options[1][j], &options[2][k]);
                let Some(room) = host_limit
                    .checked_sub(seconds.least)
                    .and_then(|n| n.checked_sub(decoder.least))
                else {
                    continue;
                };
                let preload_bytes = if c2.resident_bytes > 0 {
                    stages[2].resident_preload_bytes
                } else {
                    0
                };
                for first in firsts.fitting(room) {
                    let Some(mappings) = mapping_capacity.checked_sub(first.layers) else {
                        continue;
                    };
                    let room = host_limit - first.held - decoder.least;
                    for second in seconds.fitting(room) {
                        let Some(mappings) = mappings.checked_sub(second.layers) else {
                            continue;
                        };
                        let room = host_limit - first.held - second.held;
                        let coexisting = first
                            .fill_bounce
                            .checked_add(second.fill_bounce)
                            .and_then(|n| n.checked_add(preload_bytes))
                            .context("resident preload coexisting host bytes overflow")?;
                        if let Some(ring_room) = room.checked_sub(coexisting)
                            && let Some(last) = decoder.last_fitting(ring_room, mappings)
                        {
                            with_ring.record(
                                stages,
                                [c0, c1, c2],
                                [*d0, second_device, *d2],
                                [first, second, last],
                                (decoder_dispatch[k], device_page),
                            );
                        }
                        if with_ring.best.is_none()
                            && let Some(last) = decoder.last_fitting(room, mappings)
                        {
                            fallback.record(
                                stages,
                                [c0, c1, c2],
                                [*d0, second_device, *d2],
                                [first, second, last],
                                (decoder_dispatch[k], device_page),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(if with_ring.best.is_some() {
        with_ring.finish(stages, rates, (true, stage_workers))
    } else {
        fallback.finish(stages, rates, (false, stage_workers))
    })
}

/// The least priced placement over the first stage's reader counts, the second and the third
/// stage at `other_workers`: `rates.readers` holds the first stage's read rate at every count of
/// [`READER_COUNTS`]. Of two counts whose placements differ in keeping the decoder's preload
/// ring the one that keeps it comes first; then the least price wins, and a count priced within
/// [`READER_MARGIN`] of the least takes fewer readers. Returns with the placement the price at
/// every count, `None` where none fits.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn try_price_reader_counts(
    share: bool,
    stages: [DenseStage<'_>; 3],
    limits: (usize, usize, usize),
    rates: StageRates,
    dispatch: f64,
    workers: [usize; 2],
    one_pool: bool,
) -> Result<Option<(PricedDense, [ReaderPrice; 4])>> {
    let solve = |spread| {
        let order = (share, spread);
        price_reader_order(order, stages, limits, rates, dispatch, workers, one_pool)
    };
    let Some(original) = solve(false)? else {
        return Ok(None);
    };
    if !one_pool && stages.iter().any(|s| s.compute_floor > 0.0) {
        let candidate = solve(true)?.context("interleaved placement lost the original plan")?;
        let visits = stages.map(|s| s.visits);
        if candidate.0.improves(&original.0, visits, visits[2], 0.0)? {
            return Ok(Some(candidate));
        }
    }
    Ok(Some(original))
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn price_reader_order(
    order: (bool, bool),
    stages: [DenseStage<'_>; 3],
    limits: (usize, usize, usize),
    rates: StageRates,
    decoder_stream_layer_seconds: f64,
    other_workers: [usize; 2],
    one_pool: bool,
) -> Result<Option<(PricedDense, [ReaderPrice; 4])>> {
    ensure!(
        rates
            .readers
            .iter()
            .all(|rate| rate.is_finite() && *rate > 0.0),
        "invalid first stage reader rates {:?}",
        rates.readers
    );
    let mut solved: [Option<PricedDense>; 4] = [const { None }; 4];
    for (index, solved) in solved.iter_mut().enumerate() {
        let count = READER_COUNTS[index];
        *solved = price_order(
            order,
            stages,
            limits,
            StageRates {
                pcie: rates.pcie,
                disk: [rates.readers[index], rates.disk[1], rates.disk[2]],
                readers: rates.readers,
            },
            decoder_stream_layer_seconds,
            [count, other_workers[0], other_workers[1]],
            one_pool,
        )?;
    }
    let ring = solved
        .iter()
        .flatten()
        .any(|priced| priced.keeps_preload_ring);
    let keeps = |priced: &&PricedDense| priced.keeps_preload_ring == ring;
    let Some(least) = solved
        .iter()
        .flatten()
        .filter(keeps)
        .map(PricedDense::seconds)
        .min_by(f64::total_cmp)
    else {
        return Ok(None);
    };
    let within = least * (1.0 + READER_MARGIN);
    let prices = std::array::from_fn(|index| ReaderPrice {
        workers: READER_COUNTS[index],
        rate: rates.readers[index],
        seconds: solved[index].as_ref().map(PricedDense::seconds),
        ring: solved[index]
            .as_ref()
            .map(|priced| priced.keeps_preload_ring),
    });
    let (priced, _) = solved
        .into_iter()
        .zip(prices)
        .filter_map(|(solved, price)| solved.map(|priced| (priced, price)))
        .find(|(_, price)| {
            price.ring == Some(ring) && price.seconds.is_some_and(|seconds| seconds <= within)
        })
        .expect("the least priced placement keeps the ring flag and lies within its own margin");
    Ok(Some((priced, prices)))
}

/// The device mapping pages of the supplies' host slots: a supply spawns one pinned host slot a
/// reader, never more than its stage's layers, and a pinned buffer takes a device mapping page.
/// The first stage is taken at its greatest count of [`READER_COUNTS`]. A resident session holds
/// these bytes above the floors its workspaces are chosen within and out of the device limit its
/// placement is priced in.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn supply_mapping_bytes(
    stages: [DenseStage<'_>; 3],
    other_workers: [usize; 2],
    device_page: usize,
) -> Result<usize> {
    let counts = [
        READER_COUNTS[READER_COUNTS.len() - 1],
        other_workers[0],
        other_workers[1],
    ];
    stages
        .iter()
        .zip(counts)
        .try_fold(0usize, |slots, (stage, count)| {
            slots
                .checked_add(count.min(stage.source.len()))
                .context("resident supply slot count overflow")
        })?
        .checked_mul(device_page)
        .context("resident supply mapping bytes overflow")
}

/// The pooled tiers of a resident session's stages on one pool: the first stage at its least
/// reader count of [`READER_COUNTS`], the other two at `other_workers`. A resident session
/// includes them in the floors its workspaces are chosen within.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn pooled_supply_reserve(
    stages: [DenseStage<'_>; 3],
    (other_workers, device_page): ([usize; 2], usize),
) -> Result<usize> {
    let counts = [READER_COUNTS[0], other_workers[0], other_workers[1]];
    stages
        .iter()
        .zip(counts)
        .try_fold(0usize, |bytes, (stage, readers)| {
            bytes
                .checked_add(stage.pooled_tier((readers, device_page))?)
                .context("resident pooled supply reserve overflow")
        })
}

/// The device bytes a resident session holds before its workspaces are chosen: `base`, the
/// stages' tier floors and the supplies' mapping pages.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn stage_floors(
    share_upload: bool,
    stages: [DenseStage<'_>; 3],
    (base, supply_mapping, device_page): (usize, usize, usize),
) -> Result<usize> {
    let (base, remaining) = if share_upload {
        let first = stages[0].choices(usize::MAX, device_page)?;
        let second = stages[1].choices(usize::MAX, device_page)?;
        let mut least = usize::MAX;
        for (a, x) in &first {
            for (b, y) in &second {
                let (_, saved) = DenseStage::shared_upload(stages, x, y, device_page)?;
                let sum = b
                    .checked_sub(saved)
                    .and_then(|n| n.checked_add(*a))
                    .context("shared tier floor overflow")?;
                least = least.min(sum);
            }
        }
        (
            base.checked_add(least)
                .context("shared image floor overflow")?,
            &stages[2..],
        )
    } else {
        (base, &stages[..])
    };
    remaining
        .iter()
        .try_fold(base, |bytes, stage| {
            bytes
                .checked_add(stage.minimum_device_bytes(device_page)?)
                .context("resident tier floor overflow")
        })?
        .checked_add(supply_mapping)
        .context("resident supply mapping floor overflow")
}
