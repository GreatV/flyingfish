use super::*;

#[derive(Clone, Copy)]
struct DecLoad {
    hidden: usize,
    intermediate: usize,
    q: usize,
    kv: usize,
    dim: usize,
    qk_norm: bool,
}

fn coverage() -> BTreeSet<(usize, usize)> {
    let mut pairs = BTreeSet::new();
    for pair in [
        (TEXT_Q, TEXT_H),
        (TEXT_KVW, TEXT_H),
        (TEXT_H, TEXT_Q),
        (TEXT_I, TEXT_H),
        (TEXT_H, TEXT_I),
        (TEXT_OUT, TEXT_H),
        (BB_Q, BB_H),
        (BB_KVW, BB_H),
        (BB_H, BB_Q),
        (BB_I, BB_H),
        (BB_H, BB_I),
        (BB_VOCAB, BB_H),
        (DP_Q, DP_H),
        (DP_KVW, DP_H),
        (DP_H, DP_Q),
        (DP_I, DP_H),
        (DP_H, DP_I),
        (DP_H, BB_H),
        (CODEBOOK as usize, DP_H),
    ] {
        pairs.insert(pair);
    }
    pairs
}

fn read_bf16(ckpt: &MappedCheckpoint, name: &str, shape: &[usize]) -> Result<Vec<bf16>> {
    let view = ckpt
        .tensor(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        view.dtype() == Dtype::BF16,
        "{name} dtype {:?}",
        view.dtype()
    );
    ensure!(
        view.shape() == shape,
        "{name} shape {:?} != {shape:?}",
        view.shape()
    );
    let mut bytes = vec![0u8; view.data().len()];
    let shard = ckpt
        .index
        .weight_map
        .get(name)
        .with_context(|| format!("index lacks {name}"))?;
    ckpt.read_mapped_range(shard, view.data(), &mut bytes)?;
    let elems = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim).context("shape"))?;
    ensure!(bytes.len() == elems * 2, "{name} byte length");
    let mut host = Vec::with_capacity(elems);
    for chunk in bytes.as_chunks::<2>().0 {
        host.push(bf16::from_bits(u16::from_le_bytes(*chunk)));
    }
    Ok(host)
}

fn upload(stream: &Arc<CudaStream>, host: &[bf16], bytes: &mut usize) -> Result<CudaSlice<bf16>> {
    let device = stream.clone_htod(host)?;
    stream.synchronize()?;
    *bytes += host.len() * 2;
    Ok(device)
}

fn load_vec(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    len: usize,
    bytes: &mut usize,
) -> Result<CudaSlice<bf16>> {
    let host = read_bf16(ckpt, name, &[len])?;
    upload(stream, &host, bytes)
}

fn load_matrix(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    name: &str,
    output: usize,
    input: usize,
    bytes: &mut usize,
) -> Result<CudaSlice<bf16>> {
    let host = read_bf16(ckpt, name, &[output, input])?;
    upload(stream, &host, bytes)
}

fn upload_table(
    stream: &Arc<CudaStream>,
    positions: usize,
    dim: usize,
    law: RopeLaw,
) -> Result<CudaSlice<bf16>> {
    let host = rope_table(positions, dim, law)?;
    let device = stream.clone_htod(&host)?;
    stream.synchronize()?;
    Ok(device)
}

fn tensor_name(prefix: &str, index: usize, leaf: &str) -> String {
    format!("{prefix}.{index}.{leaf}")
}

fn load_text_embed(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    bytes: &mut usize,
) -> Result<CudaSlice<bf16>> {
    let mut host = read_bf16(
        ckpt,
        "text_encoder.embed_tokens.weight",
        &[TEXT_VOCAB as usize, TEXT_H],
    )?;
    let scale = bf16::from_f32((TEXT_H as f64).sqrt() as f32).to_f32();
    for value in &mut host {
        *value = bf16::from_f32(value.to_f32() * scale);
    }
    upload(stream, &host, bytes)
}

fn load_text_layer(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    index: usize,
    bytes: &mut usize,
) -> Result<TextLayer> {
    let prefix = "text_encoder.layers";
    Ok(TextLayer {
        pre_attn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "pre_self_attn_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        post_attn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "post_self_attn_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        pre_ffn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "pre_feedforward_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        post_ffn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "post_feedforward_layernorm.weight"),
            TEXT_H,
            bytes,
        )?,
        q: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_proj.weight"),
            TEXT_Q,
            TEXT_H,
            bytes,
        )?,
        k: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_proj.weight"),
            TEXT_KVW,
            TEXT_H,
            bytes,
        )?,
        v: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.v_proj.weight"),
            TEXT_KVW,
            TEXT_H,
            bytes,
        )?,
        o: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.o_proj.weight"),
            TEXT_H,
            TEXT_Q,
            bytes,
        )?,
        qn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_norm.weight"),
            TEXT_DIM,
            bytes,
        )?,
        kn: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_norm.weight"),
            TEXT_DIM,
            bytes,
        )?,
        gate: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.gate_proj.weight"),
            TEXT_I,
            TEXT_H,
            bytes,
        )?,
        up: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.up_proj.weight"),
            TEXT_I,
            TEXT_H,
            bytes,
        )?,
        down: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.down_proj.weight"),
            TEXT_H,
            TEXT_I,
            bytes,
        )?,
        full: (index + 1).is_multiple_of(6),
    })
}

fn load_decoder_layer(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    prefix: &str,
    index: usize,
    spec: DecLoad,
    bytes: &mut usize,
) -> Result<DecoderLayer> {
    let qn = if spec.qk_norm {
        load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_norm.weight"),
            spec.dim,
            bytes,
        )?
    } else {
        stream.alloc_zeros(spec.dim)?
    };
    let kn = if spec.qk_norm {
        load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_norm.weight"),
            spec.dim,
            bytes,
        )?
    } else {
        stream.alloc_zeros(spec.dim)?
    };
    Ok(DecoderLayer {
        pre: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "input_layernorm.weight"),
            spec.hidden,
            bytes,
        )?,
        post: load_vec(
            ckpt,
            stream,
            &tensor_name(prefix, index, "post_attention_layernorm.weight"),
            spec.hidden,
            bytes,
        )?,
        q: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.q_proj.weight"),
            spec.q,
            spec.hidden,
            bytes,
        )?,
        k: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.k_proj.weight"),
            spec.kv,
            spec.hidden,
            bytes,
        )?,
        v: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.v_proj.weight"),
            spec.kv,
            spec.hidden,
            bytes,
        )?,
        o: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "self_attn.o_proj.weight"),
            spec.hidden,
            spec.q,
            bytes,
        )?,
        qn,
        kn,
        gate: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.gate_proj.weight"),
            spec.intermediate,
            spec.hidden,
            bytes,
        )?,
        up: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.up_proj.weight"),
            spec.intermediate,
            spec.hidden,
            bytes,
        )?,
        down: load_matrix(
            ckpt,
            stream,
            &tensor_name(prefix, index, "mlp.down_proj.weight"),
            spec.hidden,
            spec.intermediate,
            bytes,
        )?,
    })
}

// Stored head is [1024, 2051]. The GEMM weight is [2051, 1024].
fn load_heads(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    bytes: &mut usize,
) -> Result<Vec<CudaSlice<bf16>>> {
    let vocab = CODEBOOK as usize;
    let host = read_bf16(
        ckpt,
        "depth_decoder.codebooks_head.weight",
        &[HEAD_N, DP_H, vocab],
    )?;
    let mut heads = Vec::with_capacity(HEAD_N);
    for head in 0..HEAD_N {
        let mut transposed = vec![bf16::ZERO; vocab * DP_H];
        for row in 0..DP_H {
            for col in 0..vocab {
                let src = (head * DP_H + row) * vocab + col;
                transposed[col * DP_H + row] = host[src];
            }
        }
        heads.push(upload(stream, &transposed, bytes)?);
    }
    Ok(heads)
}

fn load_weights(
    ckpt: &MappedCheckpoint,
    stream: &Arc<CudaStream>,
    bytes: &mut usize,
) -> Result<Weights> {
    let text_embed = load_text_embed(ckpt, stream, bytes)?;
    let mut text = Vec::with_capacity(TEXT_LAYERS);
    for index in 0..TEXT_LAYERS {
        text.push(load_text_layer(ckpt, stream, index, bytes)?);
    }
    let text_norm = load_vec(ckpt, stream, "text_encoder.norm.weight", TEXT_H, bytes)?;
    let text_proj = load_matrix(
        ckpt,
        stream,
        "text_encoder_proj.weight",
        TEXT_OUT,
        TEXT_H,
        bytes,
    )?;
    let backbone_spec = DecLoad {
        hidden: BB_H,
        intermediate: BB_I,
        q: BB_Q,
        kv: BB_KVW,
        dim: BB_DIM,
        qk_norm: true,
    };
    let mut backbone = Vec::with_capacity(BB_LAYERS);
    for index in 0..BB_LAYERS {
        backbone.push(load_decoder_layer(
            ckpt,
            stream,
            "backbone_model.layers",
            index,
            backbone_spec,
            bytes,
        )?);
    }
    let backbone_norm = load_vec(ckpt, stream, "backbone_model.norm.weight", BB_H, bytes)?;
    let lm = load_matrix(ckpt, stream, "lm_head.weight", BB_VOCAB, BB_H, bytes)?;
    let audio = load_matrix(
        ckpt,
        stream,
        "depth_decoder.model.embed_tokens.weight",
        BOOKS * CODEBOOK as usize,
        BB_H,
        bytes,
    )?;
    let projector = load_matrix(
        ckpt,
        stream,
        "depth_decoder.model.inputs_embeds_projector.weight",
        DP_H,
        BB_H,
        bytes,
    )?;
    let depth_spec = DecLoad {
        hidden: DP_H,
        intermediate: DP_I,
        q: DP_Q,
        kv: DP_KVW,
        dim: DP_DIM,
        qk_norm: false,
    };
    let mut depth = Vec::with_capacity(DP_LAYERS);
    for index in 0..DP_LAYERS {
        depth.push(load_decoder_layer(
            ckpt,
            stream,
            "depth_decoder.model.layers",
            index,
            depth_spec,
            bytes,
        )?);
    }
    let depth_norm = load_vec(ckpt, stream, "depth_decoder.model.norm.weight", DP_H, bytes)?;
    let heads = load_heads(ckpt, stream, bytes)?;
    ensure!(
        text.len() == TEXT_LAYERS && backbone.len() == BB_LAYERS && depth.len() == DP_LAYERS,
        "layer count"
    );
    ensure!(heads.len() == HEAD_N, "head count");
    ensure!(!text[0].full && text[5].full, "text layer 0 is sliding");
    Ok(Weights {
        text_embed,
        text,
        text_norm,
        text_proj,
        backbone,
        backbone_norm,
        lm,
        audio,
        projector,
        depth,
        depth_norm,
        heads,
    })
}

impl Breeze {
    pub fn load(weights: &Path, runtime: &Path) -> Result<Self> {
        Self::load_geometry(weights, runtime, GREEDY_GEOMETRY, 0)
    }

    pub fn load_for_generation(
        weights: &Path,
        runtime: &Path,
        ordinal: usize,
        text_rows: usize,
        max_new_tokens: usize,
    ) -> Result<Self> {
        let geometry = generation_geometry(text_rows, max_new_tokens)?;
        Self::load_geometry(weights, runtime, geometry, ordinal)
    }

    fn load_geometry(
        weights: &Path,
        runtime: &Path,
        geometry: Geometry,
        ordinal: usize,
    ) -> Result<Self> {
        ensure!(runtime.is_dir(), "runtime directory");
        let device = Device::new(ordinal)?;
        ensure!(
            !device.info.arch.fp16_stored_half(),
            "Breeze requires native BF16 support; device architecture {} uses FP16 stored half",
            device.info.arch
        );
        // Two streams enable event waits. Capture rejects a wait recorded outside it.
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let ops = Ops::new(&device.ctx)?;
        let common = CommonOpsRef::new(&device.ctx)?;
        let rope_module = cubin::module(&device.ctx, "rope")?;
        let embed_module = cubin::module(&device.ctx, "embed")?;
        let act_module = cubin::module(&device.ctx, "act")?;
        let sample_module = cubin::module(&device.ctx, "sample")?;
        let rope_one_plus = rope_module.load_function("qknorm_rope_table_kv_one_plus")?;
        let rope_cast = rope_module.load_function("qknorm_rope_table_kv_cast")?;
        let rope_skip = rope_module.load_function("qknorm_rope_table_kv_skip")?;
        let embed_rows_sum = embed_module.load_function("embed_rows_sum")?;
        let embed_code = embed_module.load_function("embed_code_broadcast")?;
        let residual_scale = act_module.load_function("residual_scale")?;
        let distribution = sample_module.load_function("distribution_rows_bf16")?;
        let categorical = sample_module.load_function("categorical_sample_rows")?;
        let stream = device.stream.clone();
        let table_slide = upload_table(&stream, TEXT_POSITIONS, TEXT_DIM, text_rope_law(false))?;
        let table_full = upload_table(&stream, TEXT_POSITIONS, TEXT_DIM, text_rope_law(true))?;
        let identity = identity_rope_table(TEXT_POSITIONS, TEXT_DIM)?;
        let table_identity = stream.clone_htod(&identity)?;
        stream.synchronize()?;
        let table_backbone = upload_table(
            &stream,
            geometry.backbone,
            BB_DIM,
            RopeLaw::Plain {
                theta: 1_000_000.0,
                divisor: 1.0,
            },
        )?;
        let table_depth = upload_table(&stream, DP_ROWS, DP_DIM, RopeLaw::Llama3)?;
        let depth_starts = stream.clone_htod(&(0..i32::try_from(DP_ROWS)?).collect::<Vec<_>>())?;
        let depth_meta_one = stream.clone_htod(&[0, 1, 1, 1, 1, 0, 0, 0])?;
        let depth_meta_two = stream.clone_htod(&[0, 2, 2, 2, 1, 0, 0, 0])?;
        stream.synchronize()?;
        let (slide_left, slide_right) = flash::window_radii(512);
        ensure!(slide_left == 255 && slide_right == 256, "window radii");
        let text_full = Flash::new(stream.clone(), TEXT_MAX, TEXT_HEADS, TEXT_KV, TEXT_DIM)
            .context("text full attention")?;
        let text_slide = Flash::new_with_score(
            stream.clone(),
            TEXT_MAX,
            TEXT_HEADS,
            TEXT_KV,
            TEXT_DIM,
            Score {
                scale: 0.0625,
                window_left: Some(slide_left),
                window_right: Some(slide_right),
            },
            TEXT_MAX,
        )
        .context("text sliding attention")?;
        let mut backbone_flash =
            Flash::new(stream.clone(), geometry.backbone, BB_HEADS, BB_KV, BB_DIM)
                .context("backbone attention")?;
        let mut depth_flash = Flash::new(stream.clone(), DP_ROWS, DP_HEADS, DP_KV, DP_DIM)
            .context("depth attention")?;
        let buf = alloc_buf(&stream, geometry)?;
        backbone_flash.bind_position(&buf.start, geometry.backbone - 1)?;
        depth_flash.bind_position(&buf.start, DP_ROWS - 1)?;
        let closure = Rc::new(Closure::new(false, "breeze-m0".to_string()));
        let mut blas = Blas::new(&device, &ops, runtime, Rc::clone(&closure))?;
        blas.declare(1024, &coverage());
        let ckpt = MappedCheckpoint::open(weights).context("open breeze weights")?;
        let mut weight_bytes = 0usize;
        let w = load_weights(&ckpt, &stream, &mut weight_bytes)?;
        drop(ckpt);
        eprintln!("weight_bytes={weight_bytes}");
        Ok(Self {
            w,
            k: Kern {
                stream,
                geometry,
                ops,
                common,
                rope_one_plus,
                rope_cast,
                rope_skip,
                embed_rows_sum,
                embed_code,
                residual_scale,
                distribution,
                categorical,
                table_slide,
                table_full,
                table_identity,
                table_backbone,
                table_depth,
                depth_starts,
                depth_meta_one,
                depth_meta_two,
                drains: Cell::new(0),
                h2d: Cell::new(0),
                d2h: Cell::new(0),
                d2d: Cell::new(0),
                closure,
                graph_on: Cell::new(true),
                captured: RefCell::new(Captured {
                    step: None,
                    depth: None,
                    depth_sample: None,
                    prefill: Vec::new(),
                    text: Vec::new(),
                }),
                graph_launches: Cell::new(0),
                graph_captures: Cell::new(0),
                closure_frozen: Cell::new(false),
                #[cfg(test)]
                pad_plant: Cell::new(0),
                #[cfg(test)]
                pad_once: Cell::new(false),
            },
            flash: Flashes {
                text_full,
                text_slide,
                backbone: backbone_flash,
                depth: depth_flash,
                slide_left,
            },
            buf,
            blas,
            weight_bytes,
        })
    }
}
