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
