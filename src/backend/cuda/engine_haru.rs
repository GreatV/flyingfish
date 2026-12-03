//! Haru's frame loop in the engine: the publisher's `DuplexSession` at temperature 0 over the dense
//! backbone. The codec, the projectors, the head, the two audio streams, the draws and the text
//! decision stay on the device; what crosses to the host is the frame's PCM in, its audio, its
//! token and the DRY table out. The user's side of a frame and the model's side are each one
//! captured graph when the engine holds its decode step's graph, whole or in segments.

use super::Engine;
use crate::backend::cuda::{
    Device,
    blas::Blas,
    closure::Closure,
    cubin,
    haru_audio::HaruAudio,
    haru_codec::HaruCodec,
    ops::{Ops, flat},
};
use crate::backend::gpu::{
    CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, PushKernelArg,
};
use crate::haru::{DryRule, DryState, HaruConfig, TextStream};
use anyhow::{Context, Result, anyhow, ensure};
use cudarc::driver::{CudaView, CudaViewMut};
use half::bf16;
use std::collections::BTreeSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

/// The publisher keeps the last 180 s of a voice reference: 1350 frames of 133 ms.
const REFERENCE_FRAMES: usize = 1350;
/// The frames of digital silence the publisher encodes for its silence latent.
const SILENCE_FRAMES: usize = 16;
pub const SPAN: usize = 512;

/// The prompt of a Haru conversation: the publisher's system prompt, voice reference and options.
#[derive(Clone, Copy, Debug)]
pub struct HaruPrompt<'a> {
    /// The system prompt's text: the publisher wraps it in a ChatML system turn.
    pub card: &'a str,
    /// The voice reference: mono F32 at the model's sample rate, at most 180 s.
    pub reference: &'a [f32],
    /// The audio guidance, from 1 to 2.
    pub guidance: f32,
    /// The model opens the conversation.
    pub speak_first: bool,
    /// The seed of the session's draws.
    pub seed: u64,
}

/// One frame of the model: the publisher's `Frame`.
#[derive(Clone, Debug, PartialEq)]
pub struct HaruFrame {
    /// The frame's audio, F32 in [-1, 1], the frame's samples.
    pub audio: Vec<f32>,
    pub token: u32,
    /// The frame's new text, empty when it has none.
    pub text: String,
    /// The decided logit over the next one, after the penalties.
    pub margin: f32,
}

/// The prompt's rows.
pub(crate) struct Prompt {
    pub(crate) tokens: Vec<u32>,
}

/// The publisher's layout of a prompt: where the card's rows end, the reference's rows, the
/// opening turn's rows, and the room tone, the reference's quietest whole frame or the silence
/// latent when the reference holds no whole frame.
#[derive(Clone, Copy)]
struct PromptShape {
    card: usize,
    frames: usize,
    grid: usize,
    total: usize,
    room: usize,
    room_is_silence: bool,
}

impl PromptShape {
    const NONE: Self = Self {
        card: 0,
        frames: 0,
        grid: 0,
        total: 0,
        room: 0,
        room_is_silence: false,
    };

    /// Both streams' latents of the prefill span `first .. first + rows`, the model's `rows_of`
    /// rows and then the user's: the model's a reference's row, or the room tone's on the
    /// opening turn's rows; the user's the silence latent on those rows; zeros elsewhere.
    fn latents(
        self,
        first: usize,
        rows: usize,
        rows_of: usize,
        latent: usize,
        reference: &[bf16],
        silence: &[bf16],
    ) -> Vec<bf16> {
        let mut latents = vec![bf16::ZERO; 2 * rows_of * latent];
        for row in first..first + rows {
            let index = (row - first) * latent;
            if row >= self.card {
                let tone = row >= self.card + self.frames;
                let (source, start) = if tone && self.room_is_silence {
                    (silence, 0)
                } else if tone {
                    (reference, self.room * latent)
                } else {
                    (reference, (row - self.card) * latent)
                };
                latents[index..index + latent].copy_from_slice(&source[start..start + latent]);
            }
            if row + self.grid >= self.total {
                latents[rows_of * latent + index..rows_of * latent + index + latent]
                    .copy_from_slice(silence);
            }
        }
        latents
    }

    /// The streams' masks of the span `first .. first + rows`: the model's carries audio from
    /// the card's end, the user's on the opening turn's rows.
    fn masks(self, first: usize, rows: usize) -> (Vec<i32>, Vec<i32>) {
        (
            (first..first + rows)
                .map(|row| i32::from(row >= self.card))
                .collect(),
            (first..first + rows)
                .map(|row| i32::from(row + self.grid >= self.total))
                .collect(),
        )
    }
}

/// One conversation's Haru side: the codec bound for a frame, the head bound for a row, the
/// projectors bound for a row and for every prefill bucket, the decision kernels, the two audio
/// streams, and the state the publisher's session keeps, on the device.
pub struct Session {
    codec: HaruCodec,
    audio: HaruAudio,
    decide: CudaFunction,
    penalize: CudaFunction,
    second: CudaFunction,
    cast: CudaFunction,
    normal: CudaFunction,
    stream: Arc<CudaStream>,
    vocab: usize,
    hidden: usize,
    latent_dim: usize,
    frame_samples: usize,
    pad: u32,
    eop: u32,
    /// The tokens that never enter the DRY history: PAD, EOP and the end-of-text token.
    silent: Vec<u32>,
    /// The same tokens on the device: -inf on the frame a `speak_first` prompt forces text.
    banned: CudaSlice<i32>,
    /// The PAD and the EOP rows of the tied output table.
    pad_row: CudaSlice<bf16>,
    eop_row: CudaSlice<bf16>,
    /// The frame's F32 logits row after the penalties, and its second greatest value as its key.
    row: CudaSlice<f32>,
    second_value: CudaSlice<u32>,
    /// The DRY table of the frame: each token and the value subtracted from its logit.
    ids: CudaSlice<i32>,
    values: CudaSlice<f32>,
    /// The table's entry count and the count of the bans, as the penalty kernel reads them.
    control: CudaSlice<i32>,
    /// The two streams the embed operator adds to the token embeddings: the model's
    /// `stream_rows` rows, then the user's, `hidden` values a row.
    streams: CudaSlice<bf16>,
    /// Both streams' latents of a prefill span: the model's `stream_rows` rows, then the user's.
    span_latents: CudaSlice<bf16>,
    stream_rows: usize,
    /// The row a prefill span's embed reads next; a decode step reads row 0.
    stream_row: usize,
    /// The user's frame: its PCM in F32, the encoder's input in BF16, the mean, the sampled
    /// latent, and the draws of that sample (a scale, then the noise).
    pcm: CudaSlice<f32>,
    encoder_input: CudaSlice<bf16>,
    user_mean: CudaSlice<bf16>,
    user_sample: CudaSlice<bf16>,
    sample_draws: CudaSlice<bf16>,
    /// The prompt's sampled reference, a row a frame, on the device and on the host.
    reference: CudaSlice<bf16>,
    reference_host: Vec<bf16>,
    /// The publisher's silence latent, of a `speak_first` prompt, on the device and on the host.
    silence: CudaSlice<bf16>,
    silence_host: Vec<bf16>,
    /// The head's latent cast for the decoder, and the frame's audio in BF16.
    decoded: CudaSlice<bf16>,
    frame_audio: CudaSlice<bf16>,
    /// The prompt's layout: the card's rows, the reference's, the opening turn's, the room tone.
    prompt: PromptShape,
    tokenizer: Arc<tokenizers::Tokenizer>,
    dry: DryState,
    text: TextStream,
    /// The frames a `speak_first` prompt bans the silent tokens for.
    force_text: usize,
    seed: u64,
    /// The Philox stream of the next draw.
    draws: u64,
    /// The frame's two graphs, held when the engine holds its decode step's graph: the
    /// user's side from the resident PCM and draws, the model's side from the step's logits and
    /// the head's noise in its slot.
    user_graph: Option<CudaGraph>,
    model_graph: Option<CudaGraph>,
    /// A gate's read: the reference's frames' means.
    #[cfg(test)]
    means: CudaSlice<bf16>,
    /// A gate's count of the calls since its last read: the encoder, the decoder, the model's
    /// projector, the user's projector and the head.
    #[cfg(test)]
    calls: [usize; 5],
    /// A gate's plant: every frame's user latent is the silence latent.
    #[cfg(test)]
    silent_user: bool,
    /// A gate's read: the projectors' rows of the prompt before the mask, each stream's.
    #[cfg(test)]
    outputs: (Vec<bf16>, Vec<bf16>),
}

#[cfg(test)]
fn floats(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

/// `out` takes its values as normal draws in BF16 from one Philox stream: the publisher's
/// `randn` in the model's dtype.
fn philox(
    normal: &CudaFunction,
    stream: &Arc<CudaStream>,
    seed: u64,
    counter: u64,
    out: &mut CudaViewMut<'_, bf16>,
) -> Result<()> {
    let count = out.len();
    ensure!(count > 0, "a draw holds one value at least");
    unsafe {
        stream
            .launch_builder(normal)
            .arg(&seed)
            .arg(&counter)
            .arg(out)
            .arg(&i64::try_from(count)?)
            .launch(flat(count.div_ceil(4)))?;
    }
    Ok(())
}

/// `body` runs once eager, the warm-up of its kernels and libraries, then is captured: a graph a
/// frame replays.
fn capture(
    closure: &Rc<Closure>,
    stream: &Arc<CudaStream>,
    mut body: impl FnMut() -> Result<()>,
) -> Result<CudaGraph> {
    body()?;
    stream.synchronize()?;
    closure.capture()?;
    stream.begin_capture(
        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )?;
    let ran = body();
    let captured = crate::backend::cuda::skinny_fault::end_capture(
        stream.clone(),
        cudarc::driver::sys::CUgraphInstantiate_flags(0),
    );
    ran?;
    let graph = captured?.context("the Haru frame graph is empty")?;
    graph.upload()?;
    Ok(graph)
}

/// The text decision over a step's rows, launched: the F32 row of its BF16 logits with the PAD
/// and EOP cells in F32, the DRY penalties of the armed table and the bans, then the token into
/// the engine's token cell and the row's second greatest value.
fn decide(
    session: &mut Session,
    logits: &CudaSlice<bf16>,
    ops: &Ops,
    token: &mut CudaSlice<u32>,
) -> Result<()> {
    let stream = session.stream.clone();
    let (vocab, hidden) = (session.vocab, session.hidden);
    let (pad, eop) = (session.pad as i32, session.eop as i32);
    unsafe {
        stream
            .launch_builder(&session.decide)
            .arg(logits)
            .arg(session.audio.hidden_slot())
            .arg(&session.pad_row)
            .arg(&session.eop_row)
            .arg(&session.row)
            .arg(&(vocab as i32))
            .arg(&(hidden as i32))
            .arg(&pad)
            .arg(&eop)
            .launch(flat(vocab))?;
        stream
            .launch_builder(&session.penalize)
            .arg(&session.row)
            .arg(&session.ids)
            .arg(&session.values)
            .arg(&session.control)
            .arg(&session.banned)
            .arg(&(vocab as i32))
            .launch(flat(1))?;
        ops.argmax_f32(&stream, &session.row, token)?;
        stream.memset_zeros(&mut session.second_value)?;
        stream
            .launch_builder(&session.second)
            .arg(&session.row)
            .arg(&(vocab as i32))
            .arg(&*token)
            .arg(&session.second_value)
            .launch(flat(vocab))?;
    }
    Ok(())
}

/// Checks that a decided token id lies within `vocab` before indexing `session.row`.
fn decision_token_index(token: u32, vocab: usize) -> Result<usize> {
    let index = token as usize;
    ensure!(
        index < vocab,
        "the decided token {token} lies outside the vocabulary of {vocab}"
    );
    Ok(index)
}

/// The distinct prefill bucket sizes above 1 for spans of `1..=stream_rows` rows.
fn prefill_span_buckets(stream_rows: usize) -> Result<Vec<usize>> {
    let capacity = u32::try_from(stream_rows)?;
    Ok((1..=capacity)
        .map(|rows| super::bucketed_prefill_rows(rows, capacity))
        .collect::<Result<BTreeSet<_>>>()?
        .into_iter()
        .filter(|&rows| rows > 1)
        .map(|rows| rows as usize)
        .collect())
}

/// The decision read back: the token and its margin, the decided logit over the row's second
/// greatest value.
fn decision(
    session: &Session,
    stream: &Arc<CudaStream>,
    token: &CudaSlice<u32>,
) -> Result<(u32, f32)> {
    let token = stream.clone_dtoh(token)?[0];
    let index = decision_token_index(token, session.vocab)?;
    let key = stream.clone_dtoh(&session.second_value)?[0];
    let second = if key >= 0x8000_0000 {
        f32::from_bits(key & 0x7fff_ffff)
    } else {
        f32::from_bits(!key)
    };
    let top = stream.clone_dtoh(&session.row.slice(index..index + 1))?[0];
    Ok((token, top - second))
}

impl Session {
    /// The session of the Haru checkpoint `dir`: the codec bound for one frame, the head for one
    /// row, and the projectors for one row and for each distinct prefill bucket of `1..=stream_rows`
    /// rows.
    fn load(
        dir: &Path,
        device: &Device,
        ops: &Ops,
        runtime: &Path,
        closure: Rc<Closure>,
        stream_rows: usize,
    ) -> Result<Self> {
        ensure!(stream_rows > 0, "Haru's streams hold one row at least");
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "a Haru session is published in BF16, which this device does not store"
        );
        let config = HaruConfig::read(dir)?;
        let blas = |part: &str| -> Result<Blas> {
            let dir = runtime.join(part);
            std::fs::create_dir_all(&dir)?;
            Blas::new(device, ops, &dir, closure.clone())
        };
        let frame_samples = usize::try_from(config.codec.frame_samples())?;
        let latent_dim = usize::try_from(config.latent_dim)?;
        let hidden = usize::try_from(config.lm.hidden)?;
        let vocab = usize::try_from(config.lm.vocab)?;
        let codec = HaruCodec::load(dir, &config, device, blas("haru-codec")?, frame_samples)?;
        let spans = prefill_span_buckets(stream_rows)?;
        let mut audio = HaruAudio::load(dir, &config, device, blas("haru-audio")?, 1, &spans)?;
        audio.set_guidance(&[1.5])?;
        #[cfg(test)]
        audio.tape_on();
        let module = cubin::module(&device.ctx, "q38_common")?;
        let decide = module.load_function("haru_decide_f32")?;
        let penalize = module.load_function("haru_penalize_f32")?;
        let second = module.load_function("haru_second_f32")?;
        let cast = module.load_function("haru_cast_f32_bf16")?;
        let normal = cubin::module(&device.ctx, "sample")?.load_function("philox_normal_bf16")?;
        let stream = device.stream.clone();
        let silent = config.silent_tokens();
        let banned: Vec<i32> = silent
            .iter()
            .map(|token| i32::try_from(*token))
            .collect::<std::result::Result<Vec<_>, std::num::TryFromIntError>>(
        )?;
        let table = DryRule::PUBLISHED.history_size();
        let tokenizer = Arc::new(crate::tokenizer::load(dir)?);
        let slot = |values: usize| stream.alloc_zeros::<bf16>(values);
        Ok(Self {
            pad: config.pad_token_id,
            eop: config.eop_token_id,
            silent: silent.clone(),
            banned: stream.clone_htod(&banned)?,
            pad_row: slot(hidden)?,
            eop_row: slot(hidden)?,
            row: stream.alloc_zeros::<f32>(vocab)?,
            second_value: stream.alloc_zeros::<u32>(1)?,
            ids: stream.alloc_zeros::<i32>(table)?,
            values: stream.alloc_zeros::<f32>(table)?,
            control: stream.alloc_zeros::<i32>(2)?,
            streams: slot(2 * stream_rows * hidden)?,
            span_latents: slot(2 * stream_rows * latent_dim)?,
            stream_rows,
            stream_row: 0,
            pcm: stream.alloc_zeros::<f32>(frame_samples)?,
            encoder_input: slot(frame_samples)?,
            user_mean: slot(latent_dim)?,
            user_sample: slot(latent_dim)?,
            sample_draws: slot(1 + latent_dim)?,
            reference: slot(latent_dim)?,
            reference_host: Vec::new(),
            silence: slot(latent_dim)?,
            silence_host: Vec::new(),
            decoded: slot(latent_dim)?,
            frame_audio: slot(frame_samples)?,
            prompt: PromptShape::NONE,
            tokenizer: tokenizer.clone(),
            dry: DryState::new(DryRule::PUBLISHED, silent),
            text: TextStream::new(tokenizer, [config.pad_token_id, config.eop_token_id]),
            force_text: 0,
            seed: 0,
            draws: 0,
            user_graph: None,
            model_graph: None,
            #[cfg(test)]
            means: slot(latent_dim)?,
            #[cfg(test)]
            calls: [0; 5],
            #[cfg(test)]
            silent_user: false,
            #[cfg(test)]
            outputs: (Vec::new(), Vec::new()),
            codec,
            audio,
            decide,
            penalize,
            second,
            cast,
            normal,
            stream: device.stream.clone(),
            vocab,
            hidden,
            latent_dim,
            frame_samples,
        })
    }

    /// The PAD and the EOP rows of the tied output table, as the decision reads them.
    fn take_table_rows(&mut self, table: &CudaSlice<bf16>) -> Result<()> {
        let (hidden, vocab) = (self.hidden, self.vocab);
        ensure!(
            table.len() == vocab * hidden,
            "the output table holds {} values, not {vocab} rows of {hidden}",
            table.len()
        );
        let stream = self.stream.clone();
        let row = |index: usize| -> Result<Vec<bf16>> {
            Ok(stream.clone_dtoh(&table.slice(index * hidden..(index + 1) * hidden))?)
        };
        let pad = row(self.pad as usize)?;
        let eop = row(self.eop as usize)?;
        self.pad_row = stream.clone_htod(&pad)?;
        self.eop_row = stream.clone_htod(&eop)?;
        Ok(())
    }

    /// A whole clip from a clear codec, a frame at a time, into `means`: the means of its
    /// frames, the last zero-padded.
    fn clip_into(
        codec: &mut HaruCodec,
        frame_samples: usize,
        latent_dim: usize,
        pcm: &[f32],
        means: &mut CudaViewMut<'_, bf16>,
    ) -> Result<()> {
        let frames = pcm.len().div_ceil(frame_samples);
        ensure!(
            frames > 0 && means.len() == frames * latent_dim,
            "a clip of {frames} frames holds {} mean values, not {}",
            frames * latent_dim,
            means.len()
        );
        codec.reset()?;
        for index in 0..frames {
            let first = index * frame_samples;
            let end = (first + frame_samples).min(pcm.len());
            let mut mean = means.slice_mut(index * latent_dim..(index + 1) * latent_dim);
            if end - first < frame_samples {
                codec.encode_tail_into(&pcm[first..end], &mut mean)?;
            } else {
                codec.encode_into(&pcm[first..end], &mut mean)?;
            }
        }
        Ok(())
    }

    /// The publisher's `build_prompt`: the reference encoded from a clear codec and sampled with
    /// one draw, the card's tokens, and with `speak_first` the silence latent. The rows' streams
    /// are written a span at a time by [`Session::span`].
    fn start_prompt(&mut self, prompt: &HaruPrompt<'_>, draws: Option<&[bf16]>) -> Result<Prompt> {
        ensure!(
            !prompt.reference.is_empty(),
            "a Haru prompt carries a voice reference"
        );
        ensure!(
            (1.0..=2.0).contains(&prompt.guidance),
            "Haru's audio guidance {} lies outside 1 to 2",
            prompt.guidance
        );
        let (frame_samples, latent) = (self.frame_samples, self.latent_dim);
        let keep = (REFERENCE_FRAMES * frame_samples).min(prompt.reference.len());
        let reference = &prompt.reference[prompt.reference.len() - keep..];
        let frames = reference.len().div_ceil(frame_samples);
        let speak_first = prompt.speak_first;
        let grid = usize::from(speak_first) * 2;
        self.seed = prompt.seed;
        self.draws = 0;
        #[cfg(test)]
        {
            self.calls = [0; 5];
            self.outputs = (Vec::new(), Vec::new());
        }
        if speak_first {
            let silence = self.stream.alloc_zeros::<bf16>(SILENCE_FRAMES * latent)?;
            let mut silence = silence;
            Self::clip_into(
                &mut self.codec,
                frame_samples,
                latent,
                &vec![0.0; SILENCE_FRAMES * frame_samples],
                &mut silence.slice_mut(..),
            )?;
            #[cfg(test)]
            {
                self.calls[0] += SILENCE_FRAMES;
            }
            let last = (SILENCE_FRAMES - 1) * latent;
            self.stream
                .memcpy_dtod(&silence.slice(last..), &mut self.silence.slice_mut(..))?;
            self.silence_host = self.stream.clone_dtoh(&self.silence)?;
        }
        let mut means = self.stream.alloc_zeros::<bf16>(frames * latent)?;
        Self::clip_into(
            &mut self.codec,
            frame_samples,
            latent,
            reference,
            &mut means.slice_mut(..),
        )?;
        #[cfg(test)]
        {
            self.calls[0] += frames;
        }
        let sample_draws = self.stream.alloc_zeros::<bf16>(1 + frames * latent)?;
        let mut sample_draws = sample_draws;
        match draws {
            Some(values) => {
                ensure!(
                    values.len() == 1 + frames * latent,
                    "the reference's draws are a scale and {} normals, not {} values",
                    frames * latent,
                    values.len()
                );
                self.stream
                    .memcpy_htod(values, &mut sample_draws.slice_mut(..))?;
            }
            None => {
                let (seed, counter) = (self.seed, self.draws);
                self.draws += 1;
                philox(
                    &self.normal,
                    &self.stream,
                    seed,
                    counter,
                    &mut sample_draws.slice_mut(..),
                )?;
            }
        }
        self.reference = self.stream.alloc_zeros::<bf16>(frames * latent)?;
        {
            let (scale, noise) = (sample_draws.slice(0..1), sample_draws.slice(1..));
            let mut sampled = self.reference.slice_mut(..);
            self.codec
                .sample_into(&means.slice(..), &scale, &noise, &mut sampled)?;
        }
        self.reference_host = self.stream.clone_dtoh(&self.reference)?;
        #[cfg(test)]
        {
            self.means = means;
        }
        // The room tone: the reference's quietest whole frame by its mean square in F32.
        let room_is_silence = reference.len() < frame_samples;
        let room = if room_is_silence {
            0
        } else {
            let energy = |frame: usize| -> f32 {
                let first = frame * frame_samples;
                reference[first..first + frame_samples]
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    / frame_samples as f32
            };
            (0..reference.len() / frame_samples)
                .min_by(|&a, &b| energy(a).total_cmp(&energy(b)))
                .context("a whole frame")?
        };
        let text = format!("<|im_start|>system\n{}<|im_end|>\n", prompt.card);
        let card = self
            .tokenizer
            .encode(text.as_str(), false)
            .map_err(|error| anyhow!("tokenizer encode: {error}"))?
            .get_ids()
            .to_vec();
        let (pad, eop) = (self.pad, self.eop);
        let mut tokens = card.clone();
        tokens.extend(std::iter::repeat_n(pad, frames - 1));
        tokens.push(eop);
        tokens.extend(std::iter::repeat_n(pad, grid / 2));
        tokens.extend(std::iter::repeat_n(eop, grid / 2));
        self.prompt = PromptShape {
            card: card.len(),
            frames,
            grid,
            total: tokens.len(),
            room,
            room_is_silence,
        };
        let silent = self.silent.clone();
        let tokenizer = self.tokenizer.clone();
        self.audio.set_guidance(&[prompt.guidance])?;
        self.force_text = usize::from(speak_first);
        self.dry = DryState::new(DryRule::PUBLISHED, silent);
        self.text = TextStream::new(tokenizer, [pad, eop]);
        self.codec.reset()?;
        Ok(Prompt { tokens })
    }

    /// The streams of the prompt's rows `first .. first + rows` into the buffers from row 0,
    /// for the prefill span that embeds them: the span's bucket of rows through both projectors
    /// in one call, a row's latents the publisher's, then the publisher's masks.
    fn span(&mut self, first: usize, rows: usize) -> Result<()> {
        let hidden = self.hidden;
        let bound_rows = self.stream_rows;
        ensure!(
            rows > 0 && first + rows <= self.prompt.total && rows <= bound_rows,
            "the prompt's span {first} + {rows} lies outside its {} rows or the streams' {bound_rows} rows",
            self.prompt.total
        );
        let bound = usize::try_from(super::bucketed_prefill_rows(
            u32::try_from(rows)?,
            u32::try_from(bound_rows)?,
        )?)?;
        let latents = self.prompt.latents(
            first,
            rows,
            bound_rows,
            self.latent_dim,
            &self.reference_host,
            &self.silence_host,
        );
        self.stream.memcpy_htod(&latents, &mut self.span_latents)?;
        let source = self.span_latents.device_ptr(&self.stream).0;
        self.audio.scale_span(source)?;
        let out = self.streams.device_ptr(&self.stream).0;
        self.audio.project(bound, out)?;
        #[cfg(test)]
        {
            self.calls[2] += 1;
            self.calls[3] += 1;
            let read = |first: usize| -> Result<Vec<bf16>> {
                Ok(self
                    .stream
                    .clone_dtoh(&self.streams.slice(first..first + rows * hidden))?)
            };
            let (model, user) = (read(0)?, read(bound_rows * hidden)?);
            self.outputs.0.extend(model);
            self.outputs.1.extend(user);
        }
        // The model's stream is zero before the card ends, the user's outside the prompt's grid.
        let (model_mask, user_mask) = self.prompt.masks(first, rows);
        let (model_zero, user_zero) = (model_mask.contains(&0), user_mask.contains(&0));
        if model_zero || user_zero {
            self.audio.set_masks(&model_mask, &user_mask, rows)?;
            if model_zero {
                self.audio.mask(out, rows, hidden, 0)?;
            }
            if user_zero {
                let user = out + (bound_rows * hidden * size_of::<bf16>()) as u64;
                self.audio.mask(user, rows, hidden, 1)?;
            }
        }
        self.stream_row = 0;
        Ok(())
    }

    /// The frame's DRY table and its counts onto the device: the host's copies, made before the
    /// frame's work is launched.
    fn arm(&mut self) -> Result<()> {
        let penalties = self.dry.penalties().to_vec();
        ensure!(
            penalties.len() <= self.ids.len(),
            "the DRY table holds {} tokens, more than the history's {}",
            penalties.len(),
            self.ids.len()
        );
        let count = i32::try_from(penalties.len())?;
        if count > 0 {
            let ids: Vec<i32> = penalties
                .iter()
                .map(|&(id, _)| i32::try_from(id))
                .collect::<std::result::Result<Vec<_>, std::num::TryFromIntError>>(
            )?;
            let values: Vec<f32> = penalties.iter().map(|&(_, value)| value).collect();
            self.stream
                .memcpy_htod(&ids, &mut self.ids.slice_mut(..penalties.len()))?;
            self.stream
                .memcpy_htod(&values, &mut self.values.slice_mut(..penalties.len()))?;
        }
        let bans = if self.force_text > 0 {
            i32::try_from(self.silent.len())?
        } else {
            0
        };
        Ok(self.stream.memcpy_htod(&[count, bans], &mut self.control)?)
    }

    /// The user's draws of the frame from the session's Philox stream: a scale, then the noise.
    fn draw_user(&mut self) -> Result<()> {
        let (seed, counter) = (self.seed, self.draws);
        self.draws += 1;
        let mut draws = self.sample_draws.slice_mut(..);
        philox(&self.normal, &self.stream, seed, counter, &mut draws)
    }

    /// The head's noise of the frame from the session's Philox stream.
    fn draw_head(&mut self) -> Result<()> {
        let (seed, counter) = (self.seed, self.draws);
        self.draws += 1;
        let noise = self.audio.noise_slot();
        let mut noise = noise.slice_mut(..);
        philox(&self.normal, &self.stream, seed, counter, &mut noise)
    }

    /// The user's frame's PCM onto the device: `frame_samples` samples in F32.
    fn set_pcm(&mut self, user_pcm: &[f32]) -> Result<()> {
        ensure!(
            user_pcm.len() == self.frame_samples,
            "a user frame is {} samples, not {}",
            self.frame_samples,
            user_pcm.len()
        );
        Ok(self.stream.memcpy_htod(user_pcm, &mut self.pcm)?)
    }

    /// The user's draws of the frame onto the device: a scale, then `latent_dim` normals.
    fn set_draws(&mut self, values: &[bf16]) -> Result<()> {
        ensure!(
            values.len() == 1 + self.latent_dim,
            "a user frame's draws are a scale and {} normals, not {} values",
            self.latent_dim,
            values.len()
        );
        Ok(self.stream.memcpy_htod(values, &mut self.sample_draws)?)
    }

    /// The head's noise of the frame onto the device: `latent_dim` normals.
    fn set_noise(&mut self, values: &[bf16]) -> Result<()> {
        ensure!(
            values.len() == self.latent_dim,
            "the head's noise is {} normals, not {} values",
            self.latent_dim,
            values.len()
        );
        Ok(self.stream.memcpy_htod(values, self.audio.noise_slot())?)
    }

    /// The user's stream takes the silence latent at every frame: a gate's plant.
    #[cfg(test)]
    fn silent_user(&self) -> bool {
        self.silent_user
    }

    #[cfg(not(test))]
    fn silent_user(&self) -> bool {
        false
    }

    /// Whether both frame graphs are held.
    fn captured(&self) -> bool {
        self.user_graph.is_some() && self.model_graph.is_some()
    }

    /// The user's side of a frame from the resident PCM and draws, the session's graph or
    /// launched: the cast, the encoder, the sample, and both streams over row 0 of the buffers.
    fn user_side(&mut self, captured: bool) -> Result<()> {
        if captured && let Some(graph) = &self.user_graph {
            return graph.launch();
        }
        let count = i64::try_from(self.frame_samples)?;
        unsafe {
            self.stream
                .launch_builder(&self.cast)
                .arg(&self.pcm)
                .arg(&self.encoder_input)
                .arg(&count)
                .launch(flat(self.frame_samples))?;
        }
        {
            let (input, mut mean) = (self.encoder_input.slice(..), self.user_mean.slice_mut(..));
            self.codec.encode_device(&input, &mut mean)?;
        }
        {
            let (scale, noise) = (self.sample_draws.slice(0..1), self.sample_draws.slice(1..));
            let mut sample = self.user_sample.slice_mut(..);
            self.codec
                .sample_into(&self.user_mean.slice(..), &scale, &noise, &mut sample)?;
        }
        let unscaled = self.audio.unscaled_values().device_ptr(&self.stream).0;
        self.audio.scale_f32(1, unscaled, 0)?;
        let user = if self.silent_user() {
            self.silence.device_ptr(&self.stream).0
        } else {
            self.user_sample.device_ptr(&self.stream).0
        };
        self.audio.scale_half(1, user, 1)?;
        let out = self.streams.device_ptr(&self.stream).0;
        self.audio.project(1, out)?;
        #[cfg(test)]
        {
            self.calls[0] += 1;
            self.calls[2] += 1;
            self.calls[3] += 1;
        }
        Ok(())
    }

    /// The model's side of a frame after a dense step, the session's graph or launched: the
    /// decision over the step's logits, the head over the copied norm row with the noise in its
    /// slot, and the decoder.
    fn model_side(
        &mut self,
        captured: bool,
        logits: &CudaSlice<bf16>,
        ops: &Ops,
        token: &mut CudaSlice<u32>,
    ) -> Result<()> {
        if captured && let Some(graph) = &self.model_graph {
            return graph.launch();
        }
        decide(self, logits, ops, token)?;
        self.audio.head()?;
        self.audio.unscale_sample()?;
        unsafe {
            self.stream
                .launch_builder(&self.cast)
                .arg(self.audio.unscaled_values())
                .arg(&self.decoded)
                .arg(&i64::try_from(self.latent_dim)?)
                .launch(flat(self.latent_dim))?;
        }
        {
            let (decoded, mut audio) = (self.decoded.slice(..), self.frame_audio.slice_mut(..));
            self.codec.decode_into(&decoded, &mut audio)?;
        }
        #[cfg(test)]
        {
            self.calls[1] += 1;
            self.calls[4] += 1;
        }
        Ok(())
    }

    /// The decision read back, with the frame's audio in F32, clamped.
    fn frame_out(&mut self, token: &CudaSlice<u32>) -> Result<(u32, f32, Vec<f32>)> {
        let (token, margin) = decision(self, &self.stream, token)?;
        ensure!(
            token < self.vocab as u32 && margin.is_finite(),
            "the frame's token {} or margin {margin} is outside the vocabulary",
            token
        );
        let audio = self.stream.clone_dtoh(&self.frame_audio)?;
        ensure!(
            audio.iter().all(|value| value.to_f32().is_finite()),
            "the frame's audio holds a value that is not finite"
        );
        Ok((
            token,
            margin,
            audio
                .iter()
                .map(|value| value.to_f32().clamp(-1.0, 1.0))
                .collect(),
        ))
    }

    /// The frame's token enters the text stream and the DRY history. Returns the frame's text.
    fn take(&mut self, token: u32) -> Result<String> {
        let text = self.text.push(token)?;
        self.dry.update(token);
        self.force_text = self.force_text.saturating_sub(1);
        Ok(text)
    }

    /// Adds the streams to `x`, the embed operator's token embeddings of `rows` rows: the
    /// span's rows from `stream_row` for a prefill, row 0 for a decode step. The model's stream
    /// first, as the publisher sums them.
    pub(super) fn add_streams(
        &mut self,
        residual: &CudaFunction,
        x: &mut CudaViewMut<'_, bf16>,
        rows: usize,
        decode: bool,
    ) -> Result<()> {
        let hidden = self.hidden;
        ensure!(
            x.len() == rows * hidden,
            "the embed wrote {} values for {rows} rows of {hidden}",
            x.len()
        );
        let first = if decode {
            0
        } else {
            let first = self.stream_row;
            self.stream_row += rows;
            first
        };
        ensure!(
            first + rows <= self.stream_rows,
            "Haru's streams hold {} rows, not {rows} from row {first}",
            self.stream_rows
        );
        let (skip, count) = (first * hidden, i32::try_from(rows * hidden)?);
        unsafe {
            for stream in [skip, self.stream_rows * hidden + skip] {
                self.stream
                    .launch_builder(residual)
                    .arg(&mut *x)
                    .arg(&self.streams.slice(stream..stream + rows * hidden))
                    .arg(&count)
                    .launch(flat(rows * hidden))?;
            }
        }
        Ok(())
    }

    /// The head operator's last row of the final norm, for the decision and the head.
    pub(super) fn take_norm_row(&mut self, norm: &CudaView<'_, bf16>) -> Result<()> {
        self.audio.set_hidden(norm)
    }
}

/// The prompt's rows through the engine's session; `None` draws stand for the session's own.
fn start_prompt(
    engine: &mut Engine,
    prompt: &HaruPrompt<'_>,
    draws: Option<&[bf16]>,
) -> Result<Prompt> {
    engine.haru_session_mut()?.start_prompt(prompt, draws)
}

impl Engine {
    /// The Haru session, for the loop's steps.
    fn haru_session_mut(&mut self) -> Result<&mut Session> {
        self.qwen
            .as_mut()
            .context("the dense Qwen runtime is missing")?
            .haru
            .as_mut()
            .context("the Haru session is not loaded")
    }

    /// Whether the engine holds its decode step's graph and the session both frame graphs.
    fn frame_captured(&self) -> bool {
        self.has_graph(super::Graph::Decode)
            && self
                .qwen
                .as_ref()
                .is_some_and(|q| q.haru.as_ref().is_some_and(Session::captured))
    }

    /// The Haru session of the checkpoint `dir`, bound inside the load: its plans before the
    /// choices freeze, so the decode step's graph captures with the audio streams.
    pub(super) fn bind_haru_session(&mut self, dir: &Path) -> Result<()> {
        let runtime = self
            .qwen
            .as_mut()
            .context("the dense Qwen runtime is missing")?;
        ensure!(runtime.haru.is_none(), "the Haru session is already bound");
        let mut session = Session::load(
            dir,
            &self.device,
            &self.ops,
            &self.runtime,
            self.closure.clone(),
            self.chunk,
        )?;
        session.take_table_rows(self.weights.embedding())?;
        runtime.haru = Some(session);
        Ok(())
    }

    /// The session's two frame graphs, when the engine holds a Haru session and its decode
    /// step's graph. Each body runs once eager on the load's state, then is captured; the
    /// warm-up's decided token makes room for the load's again.
    pub(super) fn capture_haru_frames(&mut self) -> Result<()> {
        let bound = self.qwen.as_ref().is_some_and(|q| q.haru.is_some());
        if !bound || !self.has_graph(super::Graph::Decode) {
            return Ok(());
        }
        let stream = self.device.stream.clone();
        {
            let session = self
                .qwen
                .as_mut()
                .context("the dense Qwen runtime is missing")?
                .haru
                .as_mut()
                .context("the Haru session is not loaded")?;
            let work = &mut self.work;
            let user = capture(&self.closure, &stream, || session.user_side(false))?;
            let model = capture(&self.closure, &stream, || {
                session.model_side(false, &work.logits, &self.ops, &mut work.token)
            })?;
            stream.synchronize()?;
            session.user_graph = Some(user);
            session.model_graph = Some(model);
            #[cfg(test)]
            {
                session.calls = [0; 5];
            }
        }
        self.set_token(0)
    }

    /// The streams of the prompt's rows `first .. first + rows`, for the span's prefill.
    fn haru_prompt_span(&mut self, first: usize, rows: usize) -> Result<()> {
        self.haru_session_mut()?.span(first, rows)
    }

    /// The user's side of a frame: the decision's table and the draws onto the device first,
    /// the host's copies before any of the frame's work is launched, then the body.
    fn haru_frame_step(
        &mut self,
        user_pcm: &[f32],
        draws: Option<&[bf16]>,
        captured: bool,
    ) -> Result<()> {
        let captured = captured && self.frame_captured();
        let session = self.haru_session_mut()?;
        session.arm()?;
        match draws {
            Some(values) => session.set_draws(values)?,
            None => session.draw_user()?,
        }
        session.set_pcm(user_pcm)?;
        session.user_side(captured)
    }

    /// The model's side of the frame after a dense step: the decision, the head with `noise`
    /// (the session's draw when none), the decoder, then the decision read back. Returns the
    /// token, its margin and the audio.
    fn haru_model_step(
        &mut self,
        noise: Option<&[bf16]>,
        captured: bool,
    ) -> Result<(u32, f32, Vec<f32>)> {
        let captured = captured && self.frame_captured();
        let session = self
            .qwen
            .as_mut()
            .context("the dense Qwen runtime is missing")?
            .haru
            .as_mut()
            .context("the Haru session is not loaded")?;
        let work = &mut self.work;
        match noise {
            Some(values) => session.set_noise(values)?,
            None => session.draw_head()?,
        }
        session.model_side(captured, &work.logits, &self.ops, &mut work.token)?;
        session.frame_out(&work.token)
    }

    /// Starts a Haru conversation: the publisher's prompt in its spans, then frame 0, the model
    /// side captured when `captured`.
    fn haru_start_as(&mut self, prompt: &HaruPrompt<'_>, captured: bool) -> Result<HaruFrame> {
        let rows = start_prompt(self, prompt, None)?;
        self.reset()?;
        let span = SPAN.min(self.chunk);
        for (index, rows) in rows.tokens.chunks(span).enumerate() {
            self.haru_prompt_span(index * span, rows.len())?;
            self.prefill(rows, None)?;
        }
        {
            let session = self.haru_session_mut()?;
            session.arm()?;
        }
        self.haru_frame_of(captured)
    }

    /// One frame of a Haru conversation: the frame's two sides captured when `sides` is set,
    /// the decode step when `dense` is.
    fn haru_step_parts(&mut self, user_pcm: &[f32], sides: bool, dense: bool) -> Result<HaruFrame> {
        self.haru_frame_step(user_pcm, None, sides)?;
        self.decode(dense, None)?;
        self.haru_frame_of(sides)
    }

    /// The model's side of the frame whose dense step ran, on the engine's own draws, then the
    /// token into the engine's token cell, the text stream and the DRY history.
    fn haru_frame_of(&mut self, captured: bool) -> Result<HaruFrame> {
        let (token, margin, audio) = self.haru_model_step(None, captured)?;
        let text = self.haru_session_mut()?.take(token)?;
        // The decided token is already in the engine's token cell: the argmax wrote it.
        self.pending_token = Some(token);
        Ok(HaruFrame {
            audio,
            token,
            text,
            margin,
        })
    }

    /// Starts a Haru conversation: the publisher's prompt in its spans, then frame 0. The engine
    /// holds the checkpoint of a Haru model with its session (`Engine::load_haru`).
    pub fn haru_start(&mut self, prompt: &HaruPrompt<'_>) -> Result<HaruFrame> {
        self.haru_start_as(prompt, self.frame_captured())
    }

    /// One frame of a Haru conversation: `user_pcm` in, the next model frame out. The user's
    /// side, the decode step and the model's side run captured when the engine holds its decode
    /// graph, else launched.
    pub fn haru_step(&mut self, user_pcm: &[f32]) -> Result<HaruFrame> {
        self.haru_step_parts(user_pcm, self.frame_captured(), self.frame_captured())
    }
}

/// A gate's handles on the frame loop: the reference's draws and latents in, the cells out.
#[cfg(all(test, feature = "cuda"))]
pub(crate) mod gates {
    use super::*;

    /// The prompt's cells, read back.
    #[derive(Debug)]
    pub(crate) struct PromptReads {
        /// The reference's means and its sampled latents, a row a frame.
        pub means: Vec<f32>,
        pub sample: Vec<f32>,
        /// The projectors' rows of the prompt before the mask, each stream's.
        pub model_output: Vec<f32>,
        pub user_output: Vec<f32>,
        pub room: Option<Vec<f32>>,
        pub silence: Option<Vec<f32>>,
    }

    /// A frame's user side, read back.
    #[derive(Debug)]
    pub(crate) struct FrameReads {
        pub mean: Vec<f32>,
        pub sample: Vec<f32>,
        /// Row 0 of each stream.
        pub model_y: Vec<f32>,
        pub user_y: Vec<f32>,
    }

    /// The frame's cells after a dense step.
    #[derive(Debug)]
    pub(crate) struct Emission {
        pub hidden: Vec<f32>,
        /// The step's logits row before the penalties.
        pub logits: Vec<f32>,
        /// The F32 row after the DRY penalties, the PAD and EOP cells and the bans.
        pub row: Vec<f32>,
        pub token: u32,
        pub margin: f32,
        pub sample: Vec<f32>,
        pub latent: Vec<f32>,
        pub audio: Vec<f32>,
    }

    impl Engine {
        /// The prompt's rows; the session takes the prompt's state over `draws`, the reference
        /// sample's.
        pub(crate) fn haru_prompt(
            &mut self,
            prompt: &HaruPrompt<'_>,
            draws: &[bf16],
        ) -> Result<Prompt> {
            start_prompt(self, prompt, Some(draws))
        }

        /// The streams of the prompt's rows `first .. first + rows`, for the span's prefill.
        pub(crate) fn haru_span(&mut self, first: usize, rows: usize) -> Result<()> {
            Engine::haru_prompt_span(self, first, rows)
        }

        /// The prompt's cells, read back once every span ran.
        pub(crate) fn haru_prompt_reads(&mut self) -> Result<PromptReads> {
            let session = self
                .qwen
                .as_mut()
                .context("the dense Qwen runtime is missing")?
                .haru
                .as_mut()
                .context("the Haru session is not loaded")?;
            let stream = &self.device.stream;
            let read = |values: &CudaSlice<bf16>| -> Result<Vec<f32>> {
                Ok(floats(&stream.clone_dtoh(values)?))
            };
            let row = |sample: &CudaSlice<bf16>, index: usize| -> Result<Vec<f32>> {
                let latent = session.latent_dim;
                Ok(floats(&stream.clone_dtoh(
                    &sample.slice(index * latent..(index + 1) * latent),
                )?))
            };
            let room = (session.prompt.grid == 2)
                .then(|| {
                    if session.prompt.room_is_silence {
                        row(&session.silence, 0)
                    } else {
                        row(&session.reference, session.prompt.room)
                    }
                })
                .transpose()?;
            let model_output = floats(&std::mem::take(&mut session.outputs.0));
            let user_output = floats(&std::mem::take(&mut session.outputs.1));
            let means = read(&session.means)?;
            let sample = read(&session.reference)?;
            let silence = (session.prompt.grid == 2)
                .then(|| read(&session.silence))
                .transpose()?;
            Ok(PromptReads {
                means,
                sample,
                model_output,
                user_output,
                room,
                silence,
            })
        }

        /// The user's side of a frame over `user_pcm` with `draws` (the session's own when
        /// none): the session's graph when `captured` and held, else launched.
        pub(crate) fn haru_frame_side(
            &mut self,
            user_pcm: &[f32],
            draws: Option<&[bf16]>,
            captured: bool,
        ) -> Result<()> {
            Engine::haru_frame_step(self, user_pcm, draws, captured)
        }

        /// The user's side's cells, read back.
        pub(crate) fn haru_frame_cells(&mut self) -> Result<FrameReads> {
            let session = self
                .qwen
                .as_ref()
                .context("the dense Qwen runtime is missing")?
                .haru
                .as_ref()
                .context("the Haru session is not loaded")?;
            let stream = &self.device.stream;
            let read = |values: &CudaView<'_, bf16>| -> Result<Vec<f32>> {
                Ok(floats(&stream.clone_dtoh(values)?))
            };
            let hidden = session.hidden;
            Ok(FrameReads {
                mean: read(&session.user_mean.slice(..))?,
                sample: read(&session.user_sample.slice(..))?,
                model_y: read(&session.streams.slice(..hidden))?,
                user_y: read(
                    &session
                        .streams
                        .slice(session.stream_rows * hidden..session.stream_rows * hidden + hidden),
                )?,
            })
        }

        /// The frame's DRY table and its counts onto the device, for a model side a gate
        /// launches without a user side.
        pub(crate) fn haru_arm(&mut self) -> Result<()> {
            self.haru_session_mut()?.arm()
        }

        /// The model's side over the step just run, with `noise` (the session's own when none):
        /// the session's graph when `captured` and held, else launched. Returns the token, its
        /// margin and the audio.
        pub(crate) fn haru_model_side(
            &mut self,
            noise: Option<&[bf16]>,
            captured: bool,
        ) -> Result<(u32, f32, Vec<f32>)> {
            Engine::haru_model_step(self, noise, captured)
        }

        /// The model's side's cells, read back: `token`, `margin` and `audio` as its side
        /// returned them.
        pub(crate) fn haru_model_cells(
            &mut self,
            (token, margin, audio): (u32, f32, Vec<f32>),
        ) -> Result<Emission> {
            let session = self
                .qwen
                .as_ref()
                .context("the dense Qwen runtime is missing")?
                .haru
                .as_ref()
                .context("the Haru session is not loaded")?;
            let stream = &self.device.stream;
            let read = |values: &CudaSlice<bf16>| -> Result<Vec<f32>> {
                Ok(floats(&stream.clone_dtoh(values)?))
            };
            Ok(Emission {
                hidden: floats(
                    &stream.clone_dtoh(&session.audio.hidden_slot().slice(..session.hidden))?,
                ),
                logits: floats(&stream.clone_dtoh(&self.work.logits.slice(..session.vocab))?),
                row: stream.clone_dtoh(&session.row)?,
                token,
                margin,
                sample: read(session.audio.sample_values())?,
                latent: stream.clone_dtoh(session.audio.unscaled_values())?,
                audio,
            })
        }

        /// The head's taps of the last model side, in the publisher's order.
        pub(crate) fn haru_tape(&mut self) -> Result<Vec<Vec<bf16>>> {
            self.haru_session_mut()?.audio.tape()
        }

        /// The frame's token as the gate forces it: the next step embeds it, the text stream and
        /// the DRY history take it, and the model's stream of the next position is `latent`.
        pub(crate) fn haru_force(&mut self, token: u32, latent: &[f32]) -> Result<String> {
            let session = self.haru_session_mut()?;
            session.audio.set_unscaled(latent)?;
            let text = session.take(token)?;
            self.set_token(token)?;
            Ok(text)
        }

        /// A gate's plant on the session: every frame's user latent becomes the given latent,
        /// none lifts that, and the overlap state of the decoder's `transpose`-th transposed
        /// convolution is zeroed when named.
        pub(crate) fn haru_plant(
            &mut self,
            silent_user: Option<&[f32]>,
            transpose: Option<usize>,
        ) -> Result<()> {
            let session = self.haru_session_mut()?;
            session.silent_user = silent_user.is_some();
            if let Some(latent) = silent_user {
                ensure!(
                    latent.len() == session.latent_dim,
                    "the silence latent holds {} values, not {}",
                    session.latent_dim,
                    latent.len()
                );
                let latent: Vec<bf16> = latent.iter().map(|value| bf16::from_f32(*value)).collect();
                session
                    .stream
                    .memcpy_htod(&latent, &mut session.silence.slice_mut(..))?;
            }
            if let Some(transpose) = transpose {
                session.codec.zero_overlap(transpose)?;
            }
            Ok(())
        }

        /// The calls since the last read: the encoder, the decoder, the model's projector, the
        /// user's projector and the head.
        pub(crate) fn haru_calls(&mut self) -> Result<[usize; 5]> {
            Ok(std::mem::take(&mut self.haru_session_mut()?.calls))
        }

        /// Whether the engine holds the decode step's captured graph and both frame graphs.
        pub(crate) fn haru_captured(&self) -> bool {
            self.frame_captured()
        }

        /// The graph launches of a captured decode step: one for the engine's whole-step graph,
        /// else one the embed, one a layer and one the head of its segments; zero when none is held.
        pub(crate) fn haru_segments(&self) -> usize {
            if self.graph.is_some() {
                1
            } else if self.dense_graph_ready() {
                self.model_spec.layers.len() + 2
            } else {
                0
            }
        }

        /// A conversation's start on the engine's own path, the model side captured when
        /// `captured`.
        pub(crate) fn haru_start_form(
            &mut self,
            prompt: &HaruPrompt<'_>,
            captured: bool,
        ) -> Result<HaruFrame> {
            Engine::haru_start_as(self, prompt, captured)
        }

        /// A frame on the engine's own path: the frame's two sides captured when `sides` is
        /// set, the decode step when `dense` is.
        pub(crate) fn haru_step_form(
            &mut self,
            user_pcm: &[f32],
            sides: bool,
            dense: bool,
        ) -> Result<HaruFrame> {
            Engine::haru_step_parts(self, user_pcm, sides, dense)
        }

        /// The streams of the embed gates: `model` and `user`, `rows × hidden` BF16 each, held
        /// from row 0 for the rows the next embeds gather.
        pub(crate) fn haru_streams(&mut self, model: &[bf16], user: &[bf16]) -> Result<()> {
            let session = self.haru_session_mut()?;
            ensure!(
                !model.is_empty() && model.len() == user.len(),
                "the streams hold {} and {} values",
                model.len(),
                user.len()
            );
            ensure!(
                model.len().is_multiple_of(session.hidden)
                    && model.len() / session.hidden <= session.stream_rows,
                "the streams hold {} values, not rows of {} within {} rows",
                model.len(),
                session.hidden,
                session.stream_rows
            );
            let block = session.stream_rows * session.hidden;
            session.stream_row = 0;
            session
                .stream
                .memcpy_htod(model, &mut session.streams.slice_mut(..model.len()))?;
            session.stream.memcpy_htod(
                user,
                &mut session.streams.slice_mut(block..block + user.len()),
            )?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt of a five-row card, a three-frame reference and a two-row opening turn: the
    /// latents and masks of its spans, as the publisher lays them out, and the room tone of a
    /// reference without a whole frame, which is the silence latent.
    #[test]
    fn the_prompt_spans_lay_out_both_streams_latents() {
        let reference: Vec<bf16> = (0..12)
            .map(|index| bf16::from_f32((index / 4 + 1) as f32))
            .collect();
        let silence = vec![bf16::from_f32(9.0); 4];
        let value = |number: f32| vec![bf16::from_f32(number); 4];
        let (none, one, two, three) = (value(0.0), value(1.0), value(2.0), value(3.0));
        let hush = silence.clone();
        let streams = |latents: &[bf16], rows_of: usize| {
            let stream = |block: usize| {
                (0..rows_of)
                    .map(|row| {
                        latents[(block * rows_of + row) * 4..(block * rows_of + row + 1) * 4]
                            .to_vec()
                    })
                    .collect::<Vec<_>>()
            };
            (stream(0), stream(1))
        };
        let shape = PromptShape {
            card: 5,
            frames: 3,
            grid: 2,
            total: 10,
            room: 1,
            room_is_silence: false,
        };
        // The whole prompt as one span, its bucket sixteen rows.
        let (model, user) = streams(&shape.latents(0, 10, 16, 4, &reference, &silence), 16);
        assert_eq!(
            model,
            [
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                one,
                two.clone(),
                three.clone(),
                two.clone(),
                two.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone()
            ]
        );
        assert_eq!(
            user,
            [
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                hush.clone(),
                hush.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone(),
                none.clone()
            ]
        );
        assert_eq!(
            shape.masks(0, 10),
            (
                vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
            )
        );
        // The last three rows as a span of their own, its bucket four rows.
        let (model, user) = streams(&shape.latents(7, 3, 4, 4, &reference, &silence), 4);
        assert_eq!(model, [three, two.clone(), two, none.clone()]);
        assert_eq!(
            user,
            [none.clone(), hush.clone(), hush.clone(), none.clone()]
        );
        assert_eq!(shape.masks(7, 3), (vec![1, 1, 1], vec![0, 1, 1]));
        // A reference without a whole frame: the room tone is the silence latent.
        let short = PromptShape {
            card: 2,
            frames: 1,
            grid: 2,
            total: 5,
            room: 0,
            room_is_silence: true,
        };
        let (model, user) = streams(&short.latents(0, 5, 8, 4, &reference, &silence), 8);
        assert_eq!(
            model,
            [
                none.clone(),
                none.clone(),
                value(1.0),
                hush.clone(),
                hush.clone(),
                none.clone(),
                none.clone(),
                none.clone()
            ]
        );
        assert_eq!(
            user,
            [
                none.clone(),
                none.clone(),
                none.clone(),
                hush.clone(),
                hush,
                none.clone(),
                none.clone(),
                none
            ]
        );
    }

    #[test]
    fn decision_token_index_and_prefill_span_buckets_enforce_bounds() -> Result<()> {
        assert_eq!(decision_token_index(0, 128)?, 0);
        assert_eq!(decision_token_index(127, 128)?, 127);
        assert!(decision_token_index(128, 128).is_err());
        assert!(decision_token_index(u32::MAX, 128).is_err());
        let buckets = prefill_span_buckets(512)?;
        assert!(
            buckets.len() <= 32 && buckets.contains(&512) && !buckets.contains(&1),
            "expected compact prefill buckets for 512, got {} entries: {buckets:?}",
            buckets.len()
        );
        assert_eq!(
            buckets,
            (1..=512u32)
                .map(|rows| super::super::bucketed_prefill_rows(rows, 512))
                .collect::<Result<BTreeSet<_>>>()?
                .into_iter()
                .filter(|&rows| rows > 1)
                .map(|rows| rows as usize)
                .collect::<Vec<_>>()
        );
        Ok(())
    }
}
