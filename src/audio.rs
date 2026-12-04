//! Shared radix-2 FFT and log-mel feature extraction.
use anyhow::{Context, Result, ensure};

pub struct Radix2Fft {
    size: usize,
    pair_sources: Vec<usize>,
    twiddles: Vec<[f64; 2]>,
}

impl Radix2Fft {
    pub fn new(size: usize) -> Result<Self> {
        ensure!(
            size >= 2 && size.is_power_of_two(),
            "FFT size must be a power of two of at least two"
        );
        let bits = size.trailing_zeros();
        let pair_sources = (0..size)
            .step_by(2)
            .map(|index| index.reverse_bits() >> (usize::BITS - bits))
            .collect();
        let twiddles = (0..size / 2)
            .map(|index| {
                let angle = -2.0 * std::f64::consts::PI * index as f64 / size as f64;
                [angle.cos(), angle.sin()]
            })
            .collect();
        Ok(Self {
            size,
            pair_sources,
            twiddles,
        })
    }

    /// Input is `[size]` real samples; output is interleaved `[size,2]` complex values.
    pub fn run(&self, input: &[f32], output: &mut [f32]) -> Result<()> {
        ensure!(
            output.len() == 2 * self.size,
            "FFT input/output shape or finite-value mismatch"
        );
        let mut scratch = vec![[0.0f64; 2]; self.size];
        self.transform(input, &mut scratch)?;
        for (pair, bin) in output.as_chunks_mut::<2>().0.iter_mut().zip(scratch) {
            *pair = bin.map(|value| value as f32);
        }
        ensure!(
            output.iter().all(|value| value.is_finite()),
            "FFT produced a non-finite value"
        );
        Ok(())
    }

    fn transform(&self, input: &[f32], spectrum: &mut [[f64; 2]]) -> Result<()> {
        ensure!(
            input.len() == self.size
                && spectrum.len() == self.size
                && input.iter().all(|value| value.is_finite()),
            "FFT input/output shape or finite-value mismatch"
        );
        // Reversing the odd index sets the high bit of its even partner's source.
        let half = self.size / 2;
        for (pair, &source) in spectrum
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&self.pair_sources)
        {
            let ur = f64::from(input[source]);
            let xr = f64::from(input[source + half]);
            pair[0] = [ur + xr, 0.0];
            pair[1] = [ur - xr, 0.0];
        }
        let mut span = 4;
        while span <= self.size {
            let half = span / 2;
            let stride = self.size / span;
            for base in (0..self.size).step_by(span) {
                for offset in 0..half {
                    let even = base + offset;
                    let odd = even + half;
                    let [wr, wi] = self.twiddles[offset * stride];
                    let [xr, xi] = spectrum[odd];
                    let vr = wr.mul_add(xr, -wi * xi);
                    let vi = wr.mul_add(xi, wi * xr);
                    let [ur, ui] = spectrum[even];
                    spectrum[even] = [ur + vr, ui + vi];
                    spectrum[odd] = [ur - vr, ui - vi];
                }
            }
            span *= 2;
        }
        Ok(())
    }
}

fn write_one_sided_power(spectrum: &[[f64; 2]], power: &mut [f32]) -> Result<()> {
    let (active, mirrored) = spectrum.split_at(power.len());
    let mut finite = true;
    for (bin, p) in active.iter().zip(power) {
        let [re, im] = bin.map(|value| value as f32);
        finite &= re.is_finite() & im.is_finite();
        let magnitude = (re * re + im * im).sqrt();
        *p = magnitude * magnitude;
    }
    ensure!(
        finite && mirrored.iter().flatten().all(|&x| (x as f32).is_finite()),
        "FFT produced a non-finite value"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct LogMelConfig {
    pub sampling_rate: u32,
    pub n_fft: u32,
    pub win_length: u32,
    pub hop_length: u32,
    pub mel_bins: u32,
    pub preemphasis: f32,
    pub log_guard: f32,
    pub norm_eps: f32,
}

impl LogMelConfig {
    pub(crate) fn from_nemo_windows(
        sampling_rate: u32,
        n_fft: u32,
        window_size: f64,
        window_stride: f64,
        mel_bins: u32,
    ) -> Self {
        Self {
            sampling_rate,
            n_fft,
            win_length: (window_size * f64::from(sampling_rate)) as u32,
            hop_length: (window_stride * f64::from(sampling_rate)) as u32,
            mel_bins,
            preemphasis: 0.97,
            log_guard: 2.0f32.powi(-24),
            norm_eps: 1e-5,
        }
    }
}

pub struct LogMel {
    config: LogMelConfig,
    fft: Radix2Fft,
    window: Vec<f32>,
    filters: Vec<f32>,
    /// Contiguous nonzero `[start, end)` frequency-bin span per mel band.
    mel_spans: Vec<(usize, usize)>,
}

pub struct LogMelBatch {
    pub frames: usize,
    pub mel_bins: usize,
    /// `[batch, frames, mel_bins]` F32 values.
    pub features: Vec<f32>,
    /// `[batch, frames]` valid-frame flags.
    pub mask: Vec<bool>,
}

fn validate_config(config: &LogMelConfig, check_win_length: bool) -> Result<()> {
    let n_fft = config.n_fft as usize;
    let win_length = config.win_length as usize;
    ensure!(
        config.sampling_rate > 0
            && config.hop_length > 0
            && config.mel_bins > 0
            && (!check_win_length || (win_length > 1 && win_length <= n_fft))
            && config.preemphasis.is_finite()
            && config.log_guard.is_finite()
            && config.log_guard > 0.0
            && config.norm_eps.is_finite()
            && config.norm_eps > 0.0,
        "invalid log-mel geometry or constants"
    );
    Ok(())
}

fn compute_mel_spans(filters: &[f32], mel_bins: usize, bins: usize) -> Vec<(usize, usize)> {
    (0..mel_bins)
        .map(|mel| {
            let row = &filters[mel * bins..(mel + 1) * bins];
            match row.iter().position(|&w| w != 0.0) {
                Some(first) => {
                    let last = row.iter().rposition(|&w| w != 0.0).unwrap_or(first);
                    (first, last + 1)
                }
                None => (0, 0),
            }
        })
        .collect()
}

fn preemphasize(waveform: &[f32], preemphasis: f32, extra_zero_pad: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(waveform.len() + extra_zero_pad);
    out.push(waveform[0]);
    for index in 1..waveform.len() {
        out.push(waveform[index] - preemphasis * waveform[index - 1]);
    }
    if extra_zero_pad > 0 {
        out.resize(out.len() + extra_zero_pad, 0.0);
    }
    out
}

fn normalize_valid_unit_stride(
    batch_features: &mut [f32],
    valid: usize,
    mel_bins: usize,
    norm_eps: f32,
) {
    let active = &mut batch_features[..valid * mel_bins];
    let mut mean = vec![0.0f32; mel_bins];
    for row in active.chunks_exact(mel_bins) {
        for (m, &x) in mean.iter_mut().zip(row) {
            *m += x;
        }
    }
    let valid_f = valid as f32;
    for m in &mut mean {
        *m /= valid_f;
    }
    let mut variance = vec![0.0f32; mel_bins];
    for row in active.chunks_exact(mel_bins) {
        for ((v, &x), &m) in variance.iter_mut().zip(row).zip(&mean) {
            let delta = x - m;
            *v = delta.mul_add(delta, *v);
        }
    }
    let inv_dof = (valid - 1) as f32;
    let denom: Vec<f32> = variance
        .into_iter()
        .map(|v| (v / inv_dof).sqrt() + norm_eps)
        .collect();
    for row in active.chunks_exact_mut(mel_bins) {
        for ((x, &m), &d) in row.iter_mut().zip(&mean).zip(&denom) {
            *x = (*x - m) / d;
        }
    }
}

impl LogMel {
    pub fn new(config: LogMelConfig) -> Result<Self> {
        validate_config(&config, true)?;
        let n_fft = config.n_fft as usize;
        let win_length = config.win_length as usize;
        let fft = Radix2Fft::new(n_fft)?;
        let mut window = vec![0.0; n_fft];
        let first = (n_fft - win_length) / 2;
        let step = ((std::f64::consts::PI * 2.0) / (win_length - 1) as f64) as f32;
        for index in 0..win_length {
            let angle = index as f32 * step;
            window[first + index] = -0.5 * angle.cos() + 0.5;
        }
        let bins = n_fft / 2 + 1;
        let mel_bins = config.mel_bins as usize;
        let hz_to_mel = |hz: f64| {
            if hz < 1000.0 {
                hz / (200.0 / 3.0)
            } else {
                15.0 + (hz / 1000.0).ln() / (6.4f64.ln() / 27.0)
            }
        };
        let low = hz_to_mel(0.0);
        let high = hz_to_mel(f64::from(config.sampling_rate) / 2.0);
        let mel_to_hz = |mel: f64| {
            if mel < 15.0 {
                mel * (200.0 / 3.0)
            } else {
                1000.0 * ((mel - 15.0) * (6.4f64.ln() / 27.0)).exp()
            }
        };
        let mel: Vec<f64> = (0..mel_bins + 2)
            .map(|index| mel_to_hz(low + (high - low) * index as f64 / (mel_bins + 1) as f64))
            .collect();
        let mut filters = vec![0.0; mel_bins * bins];
        for band in 0..mel_bins {
            let lower_width = mel[band + 1] - mel[band];
            let upper_width = mel[band + 2] - mel[band + 1];
            let normalization = (2.0 / (mel[band + 2] - mel[band])) as f32;
            for bin in 0..bins {
                let hz = bin as f64 * f64::from(config.sampling_rate) / n_fft as f64;
                let lower = (hz - mel[band]) / lower_width;
                let upper = (mel[band + 2] - hz) / upper_width;
                let triangle = lower.min(upper).max(0.0) as f32;
                filters[band * bins + bin] = triangle * normalization;
            }
        }
        ensure!(
            filters.iter().all(|v| v.is_finite()),
            "mel filterbank produced a non-finite weight"
        );
        let mel_spans = compute_mel_spans(&filters, mel_bins, bins);
        Ok(Self {
            config,
            fft,
            window,
            filters,
            mel_spans,
        })
    }

    /// Builds the frontend from the published `preprocessor.featurizer` tensors:
    /// a `[win_length]` window centered into the n_fft frame and a
    /// `[mel_bins, n_fft/2+1]` filterbank.
    pub fn with_filterbank(
        config: LogMelConfig,
        window: Vec<f32>,
        filters: Vec<f32>,
    ) -> Result<Self> {
        validate_config(&config, false)?;
        let n_fft = config.n_fft as usize;
        let bins = n_fft / 2 + 1;
        let mel_bins = config.mel_bins as usize;
        ensure!(
            window.len() >= 2 && window.len() <= n_fft && window.iter().all(|v| v.is_finite()),
            "published window length {}",
            window.len()
        );
        ensure!(
            filters.len() == mel_bins * bins && filters.iter().all(|v| v.is_finite()),
            "published filterbank length {}",
            filters.len()
        );
        let fft = Radix2Fft::new(n_fft)?;
        let mut padded = vec![0.0; n_fft];
        let first = (n_fft - window.len()) / 2;
        padded[first..first + window.len()].copy_from_slice(&window);
        let mel_spans = compute_mel_spans(&filters, mel_bins, bins);
        Ok(Self {
            config,
            fft,
            window: padded,
            filters,
            mel_spans,
        })
    }

    fn compute_frames_into(
        &self,
        emphasized: &[f32],
        valid: usize,
        pad_left: usize,
        out_valid: &mut [f32],
    ) -> Result<()> {
        let n_fft = self.config.n_fft as usize;
        let hop = self.config.hop_length as usize;
        let mel_bins = self.config.mel_bins as usize;
        let bins = n_fft / 2 + 1;

        let run_range = |start_time: usize, dst_slice: &mut [f32]| -> Result<()> {
            let mut frame = vec![0.0f32; n_fft];
            let mut fft_scratch = vec![[0.0f64; 2]; n_fft];
            let mut power = vec![0.0f32; bins];
            for (local_t, out_row) in dst_slice.chunks_exact_mut(mel_bins).enumerate() {
                let time = start_time + local_t;
                let base = time * hop;
                if base >= pad_left && base - pad_left + n_fft <= emphasized.len() {
                    let src = &emphasized[base - pad_left..base - pad_left + n_fft];
                    for ((dst, &s), &w) in frame.iter_mut().zip(src).zip(&self.window) {
                        *dst = s * w;
                    }
                } else {
                    for (index, value) in frame.iter_mut().enumerate() {
                        let sample = (base + index).checked_sub(pad_left);
                        let s = sample
                            .and_then(|pos| emphasized.get(pos).copied())
                            .unwrap_or(0.0);
                        *value = s * self.window[index];
                    }
                }
                self.fft.transform(&frame, &mut fft_scratch)?;
                write_one_sided_power(&fft_scratch, &mut power)?;
                for (mel, dst_val) in out_row.iter_mut().enumerate() {
                    let (lo, hi) = self.mel_spans[mel];
                    let mut value = 0.0f32;
                    for (&weight, &p) in self.filters[mel * bins + lo..mel * bins + hi]
                        .iter()
                        .zip(&power[lo..hi])
                    {
                        value = weight.mul_add(p, value);
                    }
                    *dst_val = (value + self.config.log_guard).ln();
                }
            }
            Ok(())
        };

        let workers = if valid >= 256 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(8)
                .min(valid)
        } else {
            1
        };
        if workers <= 1 {
            return run_range(0, out_valid);
        }
        let frames_per = valid.div_ceil(workers);
        let mut results: Vec<Option<Result<()>>> = (0..workers).map(|_| None).collect();
        std::thread::scope(|scope| {
            for ((chunk_idx, dst_chunk), slot) in out_valid
                .chunks_mut(frames_per * mel_bins)
                .enumerate()
                .zip(results.iter_mut())
            {
                let start_time = chunk_idx * frames_per;
                scope.spawn(move || {
                    *slot = Some(run_range(start_time, dst_chunk));
                });
            }
        });
        for slot in results.into_iter().flatten() {
            slot?;
        }
        Ok(())
    }

    pub fn extract(
        &self,
        waveforms: &[&[f32]],
        normalize: bool,
        center: bool,
        last: bool,
    ) -> Result<LogMelBatch> {
        ensure!(!last || !center, "last-chunk pad requires center false");
        if !center {
            return self.extract_edge(waveforms, normalize, last);
        }
        ensure!(!waveforms.is_empty(), "empty audio batch");
        for waveform in waveforms {
            ensure!(
                waveform.len() >= 2 * self.config.hop_length as usize
                    && waveform.iter().all(|value| value.is_finite()),
                "audio needs at least two valid frames and finite samples"
            );
        }
        let longest = waveforms
            .iter()
            .map(|waveform| waveform.len())
            .max()
            .context("audio batch has no maximum length")?;
        let frames = longest / self.config.hop_length as usize + 1;
        let mel_bins = self.config.mel_bins as usize;
        let pad_left = self.config.n_fft as usize / 2;
        let feature_count = waveforms
            .len()
            .checked_mul(frames)
            .and_then(|count| count.checked_mul(mel_bins))
            .context("log-mel output size overflow")?;
        let mut features = vec![0.0; feature_count];
        let mut mask = vec![false; waveforms.len() * frames];
        for (batch, waveform) in waveforms.iter().enumerate() {
            let valid = waveform.len() / self.config.hop_length as usize;
            let emphasized = preemphasize(waveform, self.config.preemphasis, 0);
            let batch_slice =
                &mut features[batch * frames * mel_bins..(batch + 1) * frames * mel_bins];
            self.compute_frames_into(
                &emphasized,
                valid,
                pad_left,
                &mut batch_slice[..valid * mel_bins],
            )?;
            if normalize {
                normalize_valid_unit_stride(batch_slice, valid, mel_bins, self.config.norm_eps);
            }
            batch_slice[valid * mel_bins..].fill(0.0);
            mask[batch * frames..batch * frames + valid].fill(true);
        }
        ensure!(
            features.iter().all(|value| value.is_finite()),
            "log-mel produced a non-finite value"
        );
        Ok(LogMelBatch {
            frames,
            mel_bins,
            features,
            mask,
        })
    }

    fn extract_edge(
        &self,
        waveforms: &[&[f32]],
        normalize: bool,
        last: bool,
    ) -> Result<LogMelBatch> {
        ensure!(!waveforms.is_empty(), "empty audio batch");
        let n_fft = self.config.n_fft as usize;
        let hop = self.config.hop_length as usize;
        if last {
            ensure!(hop < n_fft / 2, "last-chunk pad is empty");
        }
        let tail_pad = if last { n_fft / 2 - hop } else { 0 };
        let mut prepared = Vec::with_capacity(waveforms.len());
        for waveform in waveforms {
            ensure!(
                waveform.len() >= n_fft && waveform.iter().all(|value| value.is_finite()),
                "center-false waveform length {} is shorter than n_fft {n_fft}",
                waveform.len()
            );
            let samples = preemphasize(waveform, self.config.preemphasis, tail_pad);
            let valid = (samples.len() - n_fft) / hop + 1;
            ensure!(valid > 0, "center-false waveform produced no frames");
            if normalize {
                ensure!(valid >= 2, "normalized center-false audio needs two frames");
            }
            prepared.push((samples, valid));
        }
        let frames = prepared
            .iter()
            .map(|(_, valid)| *valid)
            .max()
            .context("audio batch has no maximum length")?;
        let mel_bins = self.config.mel_bins as usize;
        let feature_count = waveforms
            .len()
            .checked_mul(frames)
            .and_then(|count| count.checked_mul(mel_bins))
            .context("log-mel output size overflow")?;
        let mut features = vec![0.0; feature_count];
        let mut mask = vec![false; waveforms.len() * frames];
        for (batch, (samples, valid)) in prepared.iter().enumerate() {
            let valid = *valid;
            let batch_slice =
                &mut features[batch * frames * mel_bins..(batch + 1) * frames * mel_bins];
            self.compute_frames_into(samples, valid, 0, &mut batch_slice[..valid * mel_bins])?;
            if normalize {
                normalize_valid_unit_stride(batch_slice, valid, mel_bins, self.config.norm_eps);
            }
            batch_slice[valid * mel_bins..].fill(0.0);
            mask[batch * frames..batch * frames + valid].fill(true);
        }
        ensure!(
            features.iter().all(|value| value.is_finite()),
            "log-mel produced a non-finite value"
        );
        Ok(LogMelBatch {
            frames,
            mel_bins,
            features,
            mask,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix2_fft_matches_direct_transform() -> Result<()> {
        let fft = Radix2Fft::new(16)?;
        let input: Vec<f32> = (0..16)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 64.0)
            .collect();
        let mut output = vec![0.0; 32];
        fft.run(&input, &mut output)?;
        for k in 0..16 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, &value) in input.iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * (k * n) as f64 / 16.0;
                re += f64::from(value) * angle.cos();
                im += f64::from(value) * angle.sin();
            }
            ensure!(
                (f64::from(output[2 * k]) - re).abs() < 2e-5
                    && (f64::from(output[2 * k + 1]) - im).abs() < 2e-5,
                "FFT bin {k} differs from direct transform"
            );
        }
        let two = Radix2Fft::new(2)?;
        let mut pair = [0.0; 4];
        two.run(&[-0.0, 0.0], &mut pair)?;
        assert_eq!(pair.map(f32::to_bits), [0, 0, (-0.0f32).to_bits(), 0]);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(two.run(&[1.0, invalid], &mut pair).is_err());
        }
        assert!(two.run(&[f32::MAX, f32::MAX], &mut pair).is_err());

        let mut impulses = [0.0; 512];
        impulses[0] = 1.0;
        impulses[256] = -2.0;
        let mut bins = [0.0; 1024];
        Radix2Fft::new(512)?.run(&impulses, &mut bins)?;
        for (k, &[re, im]) in bins.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(re, if k % 2 == 0 { -1.0 } else { 3.0 });
            assert_eq!(im, 0.0);
        }
        ensure!(
            Radix2Fft::new(1).is_err() && Radix2Fft::new(15).is_err(),
            "invalid FFT size accepted"
        );
        Ok(())
    }

    #[test]
    fn one_sided_power_matches_full_fft() -> Result<()> {
        for n in [2, 16, 512] {
            let fft = Radix2Fft::new(n)?;
            let input: Vec<_> = (0..n)
                .map(|i| (((i * 37 + 11) % 101) as f32 - 40.0) / 64.0)
                .collect();
            let mut interleaved = vec![0.0; 2 * n];
            fft.run(&input, &mut interleaved)?;
            let expected: Vec<_> = interleaved.as_chunks::<2>().0[..n / 2 + 1]
                .iter()
                .map(|&[re, im]| {
                    let magnitude = (re * re + im * im).sqrt();
                    (magnitude * magnitude).to_bits()
                })
                .collect();
            let mut spectrum = vec![[0.0; 2]; n];
            fft.transform(&input, &mut spectrum)?;
            let mut power = vec![0.0; n / 2 + 1];
            write_one_sided_power(&spectrum, &mut power)?;
            assert!(
                power
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().copied())
            );
            spectrum.rotate_left(1);
            write_one_sided_power(&spectrum, &mut power)?;
            assert!(power.iter().map(|x| x.to_bits()).ne(expected));
        }

        let mut bins = [[-0.0, 0.0]; 4];
        let mut power = [1.0; 3];
        write_one_sided_power(&bins, &mut power)?;
        assert_eq!(power.map(f32::to_bits), [0; 3]);
        for index in [0, 2, 3] {
            for invalid in [f64::NAN, f64::INFINITY, f64::from(f32::MAX) * 2.0] {
                bins[index][1] = invalid;
                assert!(write_one_sided_power(&bins, &mut power).is_err());
                bins[index][1] = 0.0;
            }
        }
        Ok(())
    }

    #[test]
    fn unnormalized_log_mel_keeps_the_frame_mean() -> Result<()> {
        let mel = LogMel::new(LogMelConfig {
            sampling_rate: 16000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            mel_bins: 128,
            preemphasis: 0.97,
            log_guard: 2.0f32.powi(-24),
            norm_eps: 1e-5,
        })?;
        let wave: Vec<f32> = (0..2560)
            .map(|index| {
                let centered = ((index * 73 + 19) % 257) as f32;
                let integer = (centered - 128.0) / 128.0;
                let tone = (2.0 * std::f64::consts::PI * index as f64 / 251.0).sin() as f32 * 0.25;
                integer + tone
            })
            .collect();
        let normalized = mel.extract(&[&wave], true, true, false)?;
        let logged = mel.extract(&[&wave], false, true, false)?;
        ensure!(
            normalized.frames == 17 && logged.frames == 17,
            "frame count"
        );
        ensure!(
            logged.mask.iter().filter(|flag| **flag).count() == 16,
            "valid frame count"
        );
        let mut logged_mean = 0.0f32;
        let mut normalized_mean = 0.0f32;
        for time in 0..16 {
            logged_mean += logged.features[time * 128];
            normalized_mean += normalized.features[time * 128];
            ensure!(
                logged.features[time * 128].is_finite(),
                "non-finite log mel"
            );
        }
        logged_mean /= 16.0;
        normalized_mean /= 16.0;
        let edge = mel.extract(&[&vec![0.1; 5520]], false, false, false)?;
        let tail = mel.extract(&[&vec![0.1; 2000]], false, false, true)?;
        let first = mel.extract(&[&vec![0.1; 4040]], false, true, false)?;
        ensure!(
            edge.frames == 32
                && edge.mask.iter().all(|value| *value)
                && tail.frames == 10
                && tail.mask.iter().all(|value| *value)
                && first.frames == 26
                && first.mask.iter().filter(|value| **value).count() == 25
                && mel
                    .extract(&[&vec![0.1; 100]], false, false, false)
                    .is_err()
                && mel.extract(&[&vec![0.1; 4040]], false, true, true).is_err(),
            "streaming log-mel frame counts changed"
        );
        ensure!(
            logged_mean.abs() > 1e-3 && normalized_mean.abs() < 1e-5,
            "normalize flag did not change the frame mean: log={logged_mean} normalized={normalized_mean}"
        );
        ensure!(
            logged.features[16 * 128..]
                .iter()
                .all(|value| *value == 0.0),
            "masked log-mel frame was not zeroed"
        );
        Ok(())
    }

    #[test]
    fn with_filterbank_validates_config_and_50pct_overlap_and_sparse_parallel_is_bit_exact()
    -> Result<()> {
        let base_cfg = LogMelConfig {
            sampling_rate: 16000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            mel_bins: 128,
            preemphasis: 0.97,
            log_guard: 2.0f32.powi(-24),
            norm_eps: 1e-5,
        };
        let win = vec![1.0f32; 400];
        let fb = vec![0.01f32; 128 * 257];
        assert!(
            LogMel::with_filterbank(
                LogMelConfig {
                    hop_length: 0,
                    ..base_cfg
                },
                win.clone(),
                fb.clone()
            )
            .is_err()
        );
        assert!(
            LogMel::with_filterbank(
                LogMelConfig {
                    log_guard: 0.0,
                    ..base_cfg
                },
                win.clone(),
                fb.clone()
            )
            .is_err()
        );
        assert!(
            LogMel::with_filterbank(
                LogMelConfig {
                    norm_eps: 0.0,
                    ..base_cfg
                },
                win,
                fb
            )
            .is_err()
        );

        // 50%-overlap STFT (n_fft=512, hop=256) must succeed when last=false and error when last=true.
        let half_overlap = LogMel::new(LogMelConfig {
            hop_length: 256,
            ..base_cfg
        })?;
        let wave50 = vec![0.25f32; 2048];
        let ok50 = half_overlap.extract(&[&wave50], true, false, false)?;
        assert_eq!(ok50.frames, 7);
        assert!(
            half_overlap
                .extract(&[&wave50], false, false, true)
                .is_err()
        );

        // Parallel (>256 frames) sparse-mel extraction must match direct dense serial definition bit-for-bit.
        let mel = LogMel::new(base_cfg)?;
        let long_wave: Vec<f32> = (0..48_000)
            .map(|i| (((i * 53 + 17) % 251) as f32 - 125.0) / 128.0)
            .collect();
        let batch = mel.extract(&[&long_wave], true, true, false)?;
        assert_eq!(batch.frames, 301);
        // Spot-check frame 0 and frame 299 against direct dense filterbank + Radix2Fft::run.
        let emph = preemphasize(&long_wave, base_cfg.preemphasis, 0);
        let unnorm = mel.extract(&[&long_wave], false, true, false)?;
        for check_t in [0usize, 150, 299] {
            let mut f = vec![0.0f32; 512];
            for (idx, dst) in f.iter_mut().enumerate() {
                let s = (check_t * 160 + idx)
                    .checked_sub(256)
                    .and_then(|p| emph.get(p).copied())
                    .unwrap_or(0.0);
                *dst = s * mel.window[idx];
            }
            let mut spec = vec![0.0f32; 1024];
            mel.fft.run(&f, &mut spec)?;
            let mut pwr = vec![0.0f32; 257];
            for (b, slot) in pwr.iter_mut().enumerate() {
                let m = (spec[2 * b] * spec[2 * b] + spec[2 * b + 1] * spec[2 * b + 1]).sqrt();
                *slot = m * m;
            }
            for m in 0..128 {
                let mut acc = 0.0f32;
                for (&w, &p) in mel.filters[m * 257..(m + 1) * 257].iter().zip(&pwr) {
                    acc = w.mul_add(p, acc);
                }
                let want = (acc + base_cfg.log_guard).ln();
                let got = unnorm.features[check_t * 128 + m];
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "bit mismatch t={check_t} m={m}"
                );
            }
        }
        Ok(())
    }
}
