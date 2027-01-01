use super::*;

/// Conditioner stage: Qwen3-VL decoder layers `0..TEXT_ENCODER_LAYER` (released on return) map the prompt to the
/// transformer's BF16 text rows `[rows, hidden]`. A prompt with image tokens also loads the vision tower.
pub(super) fn condition(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    request: &H3Request,
    runtime: &Path,
) -> Result<Vec<bf16>> {
    let encoder = model.join("text_encoder");
    let spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let image_token = spec
        .vision
        .as_ref()
        .context("text encoder without vision")?
        .image_token;
    condition_prompt(
        (device, blas, budget),
        model,
        &video_conditioner_prompt(request, image_token),
        runtime,
        false,
    )
}

pub(super) fn video_conditioner_prompt(request: &H3Request, image_token: u32) -> ConditionerPrompt {
    ConditionerPrompt {
        modality: request
            .token_ids
            .iter()
            .map(|&id| u8::from(id == image_token))
            .collect(),
        tokens: request.token_ids.clone(),
        grids: request.grids.clone(),
        pixels: request.pixel_values.clone(),
    }
}

pub(super) fn condition_prompt(
    (device, blas, budget): (&Device, &mut Blas, &mut H3Budget),
    model: &Path,
    prompt: &ConditionerPrompt,
    runtime: &Path,
    single_image: bool,
) -> Result<Vec<bf16>> {
    use crate::backend::gpu::ops::common::CommonOpsRef;
    let encoder = model.join("text_encoder");
    let spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let image_token = spec
        .vision
        .as_ref()
        .context("text encoder without vision")?
        .image_token;
    let manifest = MappedCheckpoint::open_component(&encoder, "model")?
        .minimax_h3_conditioner_manifest(&spec, TEXT_ENCODER_LAYER)?;
    let disk = ReadKind::Bounce.calibrate(&encoder, &manifest, Some(runtime))?;
    let hidden = spec.hidden as usize;
    let fp16 = device.info.arch.fp16_stored_half();
    let upload_slot = cfg!(feature = "cuda")
        && single_image
        && !budget.unified_pool
        && !fp16
        && disk.rate < crate::backend::gpu::calibrate::pinned_h2d_rate(device, Some(runtime))?;
    let workers = (disk.workers, upload_slot);
    let table = conditioner_table(&encoder, &manifest, prompt, image_token, hidden, fp16)?;
    let runs = image_runs(&prompt.tokens, image_token);
    ensure!(
        runs.is_empty() == prompt.grids.is_empty()
            && prompt.grids.is_empty() == prompt.pixels.is_empty(),
        "image runs, grids and pixels disagree"
    );
    let count = prompt.tokens.len();
    let (mut conditioner, merged, encoded) = if runs.is_empty() {
        (
            Conditioner::new(
                (device, budget),
                &spec,
                (TEXT_ENCODER_LAYER, count, 0),
                Source::new(&encoder, &manifest, fp16),
                Placement::Derived,
                1,
                workers,
            )?,
            Vec::new(),
            None,
        )
    } else {
        let mut catalog =
            WeightCatalog::load_with_policy(&encoder, &spec, device, LoadPolicy::VisionOnly)?;
        let vision_weight_bytes = catalog.bytes;
        let tower = crate::backend::gpu::models::vision::LayerNormTower::from_catalog(
            &spec,
            &mut catalog,
            device,
            CommonOpsRef::new(&device.ctx)?,
        )?;
        ensure!(
            catalog.tensors.is_empty(),
            "vision binding left unloaded owners"
        );
        device.finish_upload()?;
        budget.charge_device("vision_tower", vision_weight_bytes)?;
        let input = crate::media::vision_input::MultimodalInput {
            input_ids: &prompt.tokens,
            modality_ids: &prompt.modality,
            pixel_values: &prompt.pixels,
            grids: &prompt.grids,
            audio: &[],
        };
        let media = crate::backend::gpu::models::vision::LayerNormTower::request_bytes(
            &spec, &input, count, false,
        )?;
        let conditioner = Conditioner::new(
            (device, budget),
            &spec,
            (TEXT_ENCODER_LAYER, count, media),
            Source::new(&encoder, &manifest, fp16),
            Placement::Derived,
            1,
            workers,
        )?;
        let prepared = tower.prepare(
            device,
            blas,
            &input,
            input.validate(&spec, count)?,
            0,
            false,
        )?;
        let encoded = tower.encode(&device.stream, blas, prepared, None)?;
        #[cfg(test)]
        println!("HYPERFLOW_VISION_ENCODER_CALL rows={count} calls=1");
        let merged = device.stream.clone_dtoh(&encoded.features)?;
        (conditioner, merged, Some(encoded))
    };
    conditioner.prepare(blas, count)?;
    finish_conditioner(
        (device, blas),
        &mut conditioner,
        (&spec, prompt, image_token),
        &table,
        (&merged, &runs),
        encoded
            .as_ref()
            .map_or(&[], |item| item.deepstack.as_slice()),
    )
}

fn conditioner_table(
    encoder: &Path,
    manifest: &TensorManifest,
    prompt: &ConditionerPrompt,
    image_token: u32,
    hidden: usize,
    fp16: bool,
) -> Result<std::collections::BTreeMap<u32, Vec<bf16>>> {
    let ids: Vec<u32> = prompt
        .tokens
        .iter()
        .copied()
        .filter(|&id| id != image_token)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let rows = embedding_rows(
        &mut Source::new(encoder, manifest, fp16),
        "model.language_model.embed_tokens.weight",
        hidden,
        &ids,
        fp16,
    )?;
    Ok(ids
        .iter()
        .zip(rows.chunks(hidden))
        .map(|(&id, row)| (id, row.to_vec()))
        .collect())
}

fn finish_conditioner(
    (device, blas): (&Device, &Blas),
    conditioner: &mut Conditioner,
    (spec, prompt, image_token): (&crate::model_spec::ModelSpec, &ConditionerPrompt, u32),
    table: &std::collections::BTreeMap<u32, Vec<bf16>>,
    (merged, runs): (&[bf16], &[(usize, usize)]),
    deepstack: &[CudaSlice<bf16>],
) -> Result<Vec<bf16>> {
    let hidden = spec.hidden as usize;
    let embeds = conditioner_embeds(prompt, image_token, table, merged, hidden)?;
    let rope = conditioner_rope(spec, prompt)?;
    let mut taps = conditioner.forward(
        &device.stream,
        blas,
        &ConditionerInput {
            embeds: &embeds,
            deepstack,
            runs,
            rope: &rope,
        },
        &[TEXT_ENCODER_LAYER],
    )?;
    taps.pop().context("conditioner returned no tap")
}

/// Each ordered keyframe maps to normalized `[latent_channels, height / r, width / r]` latents.
pub(super) fn keyframes(
    (device, blas, budget): (&Device, &Blas, &mut H3Budget),
    model: &Path,
    request: &H3Request,
    eps: Option<&CudaSlice<f32>>,
) -> Result<Vec<Vec<f32>>> {
    if request.keyframes.is_empty() {
        return Ok(Vec::new());
    }
    let eps = eps.context("keyframes require posterior noise")?;
    let spec = VaeSpec::read(model)?;
    let vae_dir = model.join("vae");
    let manifest = MappedCheckpoint::open_component(&vae_dir, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let mut stage = VideoEncodeStage::new(
        (device, budget),
        (&spec, &vae_dir, &manifest),
        [request.height, request.width],
    )?;
    stage.run(device, blas, request, eps)
}

pub(super) struct VideoEncodeStage {
    pub(super) encoder: KeyframeEncoder,
    pub(super) tiles: VaeTiles,
    pub(super) work: EncodeWork,
}

impl VideoEncodeStage {
    pub(super) fn new(
        (device, budget): (&Device, &mut H3Budget),
        (spec, dir, manifest): (&VaeSpec, &Path, &TensorManifest),
        [height, width]: [usize; 2],
    ) -> Result<Self> {
        let encoder = KeyframeEncoder::new(device, spec, dir, manifest, budget)?;
        let tiles = VaeTiles::released(spec, height, width)?;
        let work = EncodeWork::new(&device.stream, &encoder, (tiles.height, tiles.width))?;
        budget.charge_device("video_encode_work", work.device_bytes())?;
        Ok(Self {
            encoder,
            tiles,
            work,
        })
    }

    pub(super) fn run(
        &mut self,
        device: &Device,
        blas: &Blas,
        request: &H3Request,
        eps: &CudaSlice<f32>,
    ) -> Result<Vec<Vec<f32>>> {
        let s = &device.stream;
        let mut anchors = Vec::with_capacity(request.keyframes.len());
        for (_, pixels) in &request.keyframes {
            let frame = s.clone_htod(pixels)?;
            let [_, _, latents] = self.encoder.encode(
                (s, blas),
                &mut self.work,
                &self.tiles,
                (&frame, request.height, request.width),
                eps,
            )?;
            #[cfg(test)]
            println!("H3_VIDEO_KEYFRAME_ENCODER_CALL calls=1");
            anchors.push(s.clone_dtoh(&latents)?);
        }
        Ok(anchors)
    }
}

/// Resident BF16 and F32 video weights plus the published F32 audio weights.
pub(super) fn decoder_bytes(video: &TensorManifest, audio: &TensorManifest) -> usize {
    decoder_weight_bytes(video)
        + audio
            .entries
            .values()
            .filter(|e| e.load)
            .map(|e| e.bytes)
            .sum::<usize>()
}

/// Packed video rows become NCTHW; channel-major stereo rows become NCL. Both outputs are denormalized F32.
pub(super) fn decoder_latents(
    (spec, vae, audio_spec): (&H3Spec, &VaeSpec, &AudioVaeSpec),
    (geometry, layout): (&Geometry, &PackedLayout),
    (video, audio): (&[f32], &[f32]),
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = spec.video_row_width();
    ensure!(
        video.len() == layout.video_indices.len() * width
            && audio.len() == layout.audio_indices.len() * spec.audio_in_channels
            && spec.in_channels == vae.latent_channels
            && spec.audio_in_channels == audio_spec.latent_channels,
        "decoder handoff differs from packed video/audio extents"
    );
    let generated = &video[layout.condition_video_rows * width..];
    let mut video_latents = unpatchify_latents(
        generated,
        (
            vae.latent_channels,
            geometry.latent_frames,
            geometry.latent_height,
            geometry.latent_width,
        ),
        spec.patch,
    );
    let plane = geometry.latent_frames * geometry.latent_height * geometry.latent_width;
    for (c, chunk) in video_latents.chunks_mut(plane).enumerate() {
        for v in chunk {
            *v = *v * vae.latents_std[c] + vae.latents_mean[c];
        }
    }
    let (ac, latents) = (audio_spec.latent_channels, geometry.audio_latents);
    let mut audio_latents = vec![0f32; audio.len()];
    for ch in 0..2 {
        for t in 0..latents {
            for c in 0..ac {
                audio_latents[(ch * ac + c) * latents + t] = audio[(ch * latents + t) * ac + c]
                    * audio_spec.latents_std[c]
                    + audio_spec.latents_mean[c];
            }
        }
    }
    Ok((video_latents, audio_latents))
}

/// Greedy expansion. The published sampler is not used. `aspect_ratio` is required and ignored.
pub(super) fn expand_prompt(
    dir: &Path,
    prompt: &str,
    options: &crate::models::minimax_h3::ImageRunOptions,
) -> Result<String> {
    let system = std::fs::read_to_string(dir.join("prompt/t2i/system_prompt.txt"))
        .context("expander system prompt")?;
    let task = std::fs::read_to_string(dir.join("prompt/t2i/task_prompt.txt"))
        .context("expander task prompt")?;
    let rendered = crate::serve::http::render_image_messages(
        dir,
        &system,
        &format!("{task}\n\ninput_text:\n{prompt}"),
    )?;
    let ids = crate::format::detok::Shared::load(dir)?.encode_chat(&rendered)?;
    let spec = crate::model_spec::ModelSpec::read(dir)?;
    let room = ids
        .len()
        .checked_add(crate::models::minimax_h3::IMAGE_MAX_SEQUENCE_LENGTH)
        .context("expander capacity overflows")?;
    ensure!(
        room <= spec.max_position as usize,
        "expander prompt needs {room} positions, the model has {}",
        spec.max_position
    );
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(options.runtime_dir.clone()),
        device_budget_gib: None,
    };
    let mut model = crate::generate::model::Model::load(dir, options.device, room, None, settings)?;
    let generated = crate::generate::model::generate_plain(
        &mut model,
        &ids,
        crate::models::minimax_h3::IMAGE_MAX_SEQUENCE_LENGTH,
        false,
        false,
        None,
        &mut |_| true,
    )?;
    drop(model);
    let text = crate::format::tokenizer::decode(dir, &generated.ids)?;
    let parts: Vec<&str> = text.split("</think>").collect();
    ensure!(
        parts.len() == 2,
        "expander output is not one thinking block"
    );
    let value: serde_json::Value =
        serde_json::from_str(parts[1].trim()).context("expander output is not JSON")?;
    let obj = value
        .as_object()
        .context("expander output is not an object")?;
    ensure!(
        obj.len() == 2 && obj.contains_key("expanded_caption") && obj.contains_key("aspect_ratio"),
        "expander output keys"
    );
    let caption = obj
        .get("expanded_caption")
        .and_then(|v| v.as_str())
        .context("expander expanded_caption")?;
    ensure!(
        obj.get("aspect_ratio").and_then(|v| v.as_str()).is_some(),
        "expander aspect_ratio"
    );
    ensure!(!caption.is_empty(), "expander caption is empty");
    Ok(caption.to_string())
}

/// The last successful request's layer tap and every per-request input to it.
pub(super) struct Conditioned {
    pub(super) prompt: ConditionerPrompt,
    pub(super) text: Vec<bf16>,
}

impl Conditioned {
    pub(super) fn host_bytes(
        rows: usize,
        hidden: usize,
        grids: usize,
        pixels: usize,
    ) -> Result<usize> {
        let bytes = || {
            let row = size_of::<bf16>()
                .checked_mul(hidden)?
                .checked_add(size_of::<u32>() + size_of::<u8>())?;
            size_of::<Option<Self>>()
                .checked_add(rows.checked_mul(row)?)?
                .checked_add(
                    grids.checked_mul(size_of::<crate::media::vision_input::ImageGrid>())?,
                )?
                .checked_add(pixels.checked_mul(size_of::<f32>())?)
        };
        bytes().context("resident conditioner entry extent overflow")
    }
}

impl ConditionerPrompt {
    pub(super) fn matches(&self, prompt: &Self) -> bool {
        self.tokens == prompt.tokens
            && self.modality == prompt.modality
            && self.grids == prompt.grids
            && self
                .pixels
                .iter()
                .map(|x| x.to_bits())
                .eq(prompt.pixels.iter().map(|x| x.to_bits()))
    }
}

pub(super) struct ConditionerStage {
    pub(super) dir: PathBuf,
    pub(super) spec: crate::model_spec::ModelSpec,
    pub(super) manifest: TensorManifest,
    pub(super) vision: Option<LayerNormTower>,
    pub(super) conditioner: Conditioner,
    pub(super) blas: Blas,
    pub(super) image_token: u32,
}

pub(super) fn conditioner_vision_input(
    prompt: &ConditionerPrompt,
) -> crate::media::vision_input::MultimodalInput<'_> {
    crate::media::vision_input::MultimodalInput {
        input_ids: &prompt.tokens,
        modality_ids: &prompt.modality,
        pixel_values: &prompt.pixels,
        grids: &prompt.grids,
        audio: &[],
    }
}

impl ConditionerStage {
    #[cfg(test)]
    pub(super) fn counts(&self) -> Result<(usize, u64, usize)> {
        let c = &self.conditioner;
        let Some(tier) = &c.tier else {
            return Ok((c.forwards, 0, 0));
        };
        Ok((
            c.forwards,
            tier.dense.read_counts()?.0,
            tier.dense.uploaded_bytes,
        ))
    }

    pub(super) fn condition_last(
        &mut self,
        device: &Device,
        prompt: ConditionerPrompt,
        previous: Option<Conditioned>,
    ) -> Result<Conditioned> {
        let start_lookup = crate::backend::diagnostics_enabled().then(std::time::Instant::now);
        let cached = previous.filter(|entry| entry.prompt.matches(&prompt));
        let hit = cached.is_some();
        let lookup = start_lookup.map(|start| (start, start.elapsed().as_nanos()));
        let entry = if let Some(entry) = cached {
            entry
        } else {
            let text = self
                .run(device, &[(1, &prompt)])?
                .pop()
                .context("missing conditioner tap")?;
            Conditioned { prompt, text }
        };
        if let Some((start, lookup_ns)) = lookup {
            let condition_ns = start.elapsed().as_nanos();
            eprintln!(
                "{}",
                serde_json::json!({"h3_conditioner_lookup": {
                    "hit": hit, "lookup_ns": lookup_ns, "condition_ns": condition_ns,
                }})
            );
        }
        Ok(entry)
    }

    pub(super) fn run(
        &mut self,
        device: &Device,
        prompts: &[(usize, &ConditionerPrompt)],
    ) -> Result<Vec<Vec<bf16>>> {
        let &(_, prompt) = prompts
            .iter()
            .max_by_key(|(_, item)| item.tokens.len())
            .context("empty conditioner group")?;
        let runs = image_runs(&prompt.tokens, self.image_token);
        ensure!(
            runs.is_empty() == self.vision.is_none(),
            "resident vision input changed"
        );
        let fp16 = device.info.arch.fp16_stored_half();
        let mut deepstack = Vec::new();
        let rope = conditioner_rope(&self.spec, prompt)?;
        let hidden = self.spec.hidden as usize;
        let mut requests = Vec::with_capacity(prompts.len());
        for (slot, &(number, item)) in prompts.iter().enumerate() {
            (|| -> Result<()> {
                let merged = if let Some(tower) = &self.vision {
                    if !std::ptr::eq(item, prompt) {
                        let other = conditioner_rope(&self.spec, item)?;
                        ensure!(
                            image_runs(&item.tokens, self.image_token) == runs
                                && other
                                    .iter()
                                    .map(|x| x.to_bits())
                                    .eq(rope.iter().map(|x| x.to_bits())),
                            "conditioner vision positions differ"
                        );
                    }
                    let input = conditioner_vision_input(item);
                    let prepared = tower.prepare(
                        device,
                        &mut self.blas,
                        &input,
                        input.validate(&self.spec, item.tokens.len())?,
                        0,
                        false,
                    )?;
                    let encoded = tower.encode(&device.stream, &self.blas, prepared, None)?;
                    #[cfg(test)]
                    {
                        self.conditioner.vision_calls += 1;
                        println!(
                            "HYPERFLOW_VISION_ENCODER_CALL rows={} calls=1",
                            item.tokens.len()
                        );
                    }
                    deepstack.push(encoded.deepstack);
                    device.stream.clone_dtoh(&encoded.features)?
                } else {
                    ensure!(
                        item.modality.iter().all(|&tag| tag == 0)
                            && item.grids.is_empty()
                            && item.pixels.is_empty()
                            && !item.tokens.contains(&self.image_token),
                        "conditioner inputs differ in geometry"
                    );
                    Vec::new()
                };
                let table = conditioner_table(
                    &self.dir,
                    &self.manifest,
                    item,
                    self.image_token,
                    hidden,
                    fp16,
                )?;
                let embeds = conditioner_embeds(item, self.image_token, &table, &merged, hidden)?;
                let uploaded = self
                    .conditioner
                    .upload_embeds(&device.stream, slot, &embeds)?;
                ensure!(uploaded == item.tokens.len(), "conditioner row count");
                Ok(())
            })()
            .with_context(|| format!("prepare group request {number}"))?;
            requests.push((number, item.tokens.len()));
        }
        #[cfg(test)]
        if self.conditioner.swap_deepstack {
            deepstack.swap(0, 1);
        }
        self.conditioner.forward_loaded(
            (&device.stream, &self.blas),
            &requests,
            &deepstack,
            &runs,
            &rope,
            &[TEXT_ENCODER_LAYER],
        )
    }
}
