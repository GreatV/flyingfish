use super::*;
#[derive(serde::Deserialize)]
struct LayerInput {
    layer: usize,
    input: Vec<u16>,
}
#[derive(serde::Deserialize)]
struct Inputs {
    reference_only: bool,
    rows: usize,
    width: usize,
    layers: Vec<LayerInput>,
}

fn mixer_weights(
    loader: &mut crate::backend::cuda::weights::Loader,
    layer: usize,
    g: &MixerGeometry,
) -> Result<MixerWeights> {
    let p = format!("layers.{layer}.attn");
    let fp8 = |loader: &mut crate::backend::cuda::weights::Loader,
               name: &str,
               n: usize,
               k: usize|
     -> Result<Fp8Projection> {
        Ok(Fp8Projection {
            codes: loader.load_bytes(
                &format!("{p}.{name}.weight"),
                &[n, k],
                safetensors::Dtype::F8_E4M3,
            )?,
            scale: loader.load_bytes(
                &format!("{p}.{name}.scale"),
                &[n.div_ceil(32), k.div_ceil(32)],
                safetensors::Dtype::F8_E8M0,
            )?,
        })
    };
    Ok(MixerWeights {
        wq_a: fp8(loader, "wq_a", g.q_lora, g.hidden)?,
        wq_b: fp8(loader, "wq_b", g.heads * g.head_dim, g.q_lora)?,
        wkv: fp8(loader, "wkv", g.head_dim, g.hidden)?,
        wo_b: fp8(loader, "wo_b", g.hidden, g.o_groups * g.o_rank)?,
        q_norm: loader.load_bytes(
            &format!("{p}.q_norm.weight"),
            &[g.q_lora],
            safetensors::Dtype::BF16,
        )?,
        kv_norm: loader.load_bytes(
            &format!("{p}.kv_norm.weight"),
            &[g.head_dim],
            safetensors::Dtype::BF16,
        )?,
        attn_sink: loader.load_bytes(
            &format!("{p}.attn_sink"),
            &[g.heads],
            safetensors::Dtype::F32,
        )?,
        wo_a: loader.load_bytes(
            &format!("{p}.wo_a.weight"),
            &[g.o_groups * g.o_rank, g.o_in],
            safetensors::Dtype::F8_E4M3,
        )?,
        wo_a_scale: loader.load_bytes(
            &format!("{p}.wo_a.scale"),
            &[g.o_groups * g.o_rank / 32, g.o_in / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
    })
}

fn final_state(
    state: &LatentCompressedState,
    s: &Arc<CudaStream>,
    last_rows: usize,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for kv in &state.kv {
        let count = s.clone_dtoh(&kv.count)?[0] as usize;
        for (data, width) in [
            (&kv.codes, 256),
            (&kv.scales, 32),
            (&kv.index_codes, 64),
            (&kv.index_scales, 4),
        ] {
            bytes.extend(s.clone_dtoh(&data.slice(..count * width))?);
        }
        for data in [&kv.tail_values, &kv.tail_scores] {
            for value in s.clone_dtoh(data)? {
                bytes.extend(value.to_bits().to_le_bytes());
            }
        }
        ensure!(
            s.clone_dtoh(&kv.cursor)? == [129],
            "live owner cursor missed a token"
        );
        ensure!(
            count == 129 / kv.ratio,
            "live owner committed count differs"
        );
    }
    for selection in &state.index {
        for value in s.clone_dtoh(
            &selection
                .positions
                .slice((last_rows - 1) * 512..last_rows * 512),
        )? {
            bytes.extend(value.to_le_bytes());
        }
    }
    Ok(bytes)
}

#[test]
#[ignore]
fn deepseek_dsa_live_chain_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let dir = std::env::var_os("F3_MODEL").context("F3_MODEL required")?;
    let input: Inputs = serde_json::from_slice(&std::fs::read(std::env::var("D1_LIVE_INPUTS")?)?)?;
    ensure!(
        input.reference_only && input.rows == 129 && input.width == 5120,
        "live DSA fixture shape"
    );
    let expected = [2, 3, 8, 9, 14, 15, 20, 21, 24, 25, 28, 29, 32, 33, 36, 37];
    ensure!(
        input.layers.iter().map(|v| v.layer).eq(expected),
        "live DSA owner/consumer fixture coverage"
    );
    ensure!(
        input.layers.iter().all(|v| v.input.len() == 129 * 5120),
        "live DSA input extent"
    );
    let root: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/data/deepseek41-flash-config.json"
    ))?;
    let spec = ModelSpec::deepseek_v41(&root, &serde_json::Value::Null)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new_with_swiglu_rounding(&device.ctx, spec.swiglu_rounding())?;
    #[cfg(feature = "cuda")]
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory required")?,
    );
    #[cfg(feature = "cuda")]
    let mut blas = Blas::new(
        &device,
        &ops,
        &runtime,
        Rc::new(crate::backend::cuda::closure::Closure::new(
            false,
            "DSA live gate".into(),
        )),
    )?;
    #[cfg(feature = "rocm")]
    let mut blas = Blas::new(device.stream.clone())?;
    blas.enable_fp8(&device.ctx)?;
    let mut state = StateStore::new(&spec, 136, s)?;
    state.compressed = Some(LatentCompressedState::new(&spec, 136, 8, s)?);
    let mut mixer = DeepseekMixer::new(&device.ctx, s, &spec, 40, 8)?;
    let mut work = Work::new(s, &spec, 8)?;
    let checkpoint = crate::checkpoint::MappedCheckpoint::open(Path::new(&dir))?;
    let manifest = checkpoint.manifest(&spec, crate::checkpoint::LoadPolicy::TextOnly)?;
    let weights = crate::backend::cuda::weights::checkpoint_mapped(
        &checkpoint,
        &device,
        Some(&manifest),
        false,
        |loader| {
            let weights = load_weights(loader, &spec)?;
            for layer in 0..40 {
                mixer.bind_layer(layer, mixer_weights(loader, layer, &mixer.geometry)?)?;
            }
            for (name, entry) in &manifest.entries {
                if entry.load
                    && entry.scope == crate::checkpoint::TensorScope::Text
                    && !name.contains(".attn.")
                {
                    loader.defer(name)?;
                }
            }
            Ok(weights)
        },
    )?
    .0;
    mixer.dsa = Some(Runtime::new(
        (&device, &blas, &spec, &state, &mixer, &work),
        weights,
    )?);
    let mut baseline: Option<(Vec<Vec<u16>>, Vec<u8>)> = None;
    let mut defects = 0;
    let mut cases = 0;
    for width in [1, 5, 8] {
        for repeat in 0..2 {
            state.reset(s)?;
            let mut outputs = vec![Vec::<u16>::new(); input.layers.len()];
            for position in (0..129).step_by(width) {
                let rows = width.min(129 - position);
                state.set_sequence(s, position as u32, rows as u32, 8)?;
                for (slot, layer) in input.layers.iter().enumerate() {
                    let x = layer.input[position * 5120..(position + rows) * 5120]
                        .iter()
                        .copied()
                        .map(bf16::from_bits)
                        .collect::<Vec<_>>();
                    s.memcpy_htod(&x, &mut work.n.slice_mut(..rows * 5120))?;
                    mixer.run::<false>(
                        s,
                        &blas,
                        &ops,
                        state.latent_ring(layer.layer)?,
                        MixerStep {
                            position,
                            rows,
                            x: &work.n,
                            qkv: &mut work.qkv,
                            out: &mut work.out,
                            seq: state.seq_ref(s)?,
                            block: None,
                        },
                        layer.layer,
                    )?;
                    let result = s.clone_dtoh(&work.out.slice(..rows * 5120))?;
                    ensure!(
                        result.iter().all(|v| v.is_finite()),
                        "live DSA nonfinite model output"
                    );
                    outputs[slot].extend(result.iter().map(|v| v.to_bits()));
                    cases += 1;
                }
            }
            let state_bytes =
                final_state(state.compressed.as_ref().unwrap(), s, 1 + (129 - 1) % width)?;
            if let Some((base, state_base)) = &baseline {
                let output_bad = outputs
                    .iter()
                    .flatten()
                    .zip(base.iter().flatten())
                    .filter(|(a, b)| a != b)
                    .count();
                let state_bad = state_bytes
                    .iter()
                    .zip(state_base)
                    .filter(|(a, b)| a != b)
                    .count();
                defects += output_bad + state_bad;
                println!(
                    "DSA_LIVE_CHAIN width={width} repeat={repeat} output_bits_differ={output_bad} state_bytes_differ={state_bad}"
                );
            } else {
                baseline = Some((outputs, state_bytes));
            }
        }
    }
    println!("DSA_LIVE_CHAIN_RESULT cases={cases} owners=8 consumers=8 defects={defects}");
    ensure!(defects == 0, "live DSA chunk/reset invariance DEFECT");
    Ok(())
}
