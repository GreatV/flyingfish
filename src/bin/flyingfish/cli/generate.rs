use super::output_path;
use crate::{Cli, Command, Input, checkpoint_mtp};
use anyhow::{Result, ensure};
use flyingfish::format::tokenizer;
use flyingfish::format::trace::Trace;
use flyingfish::generate::model::Model;
use flyingfish::generate::model::check_generation_capacity;
use std::{path::PathBuf, time::Instant};

fn generate_mtp(cli: &Cli, input: &Input, count: usize, graph: bool, depth: u8) -> Result<()> {
    ensure!(count > 0, "max-new-tokens must be positive");
    let ids = input.read(&cli.model)?;
    let policy = flyingfish::generate::mtp::VerifyPolicy::default();
    let output = Model::generate_mtp(
        &cli.model,
        &ids,
        &flyingfish::generate::speculative::Options {
            device: cli.device,
            capacity: cli.capacity,
            chunk: cli.chunk,
            backend: cli.kernels.clone(),
            count,
            ignore_eos: false,
        },
        usize::from(depth),
        policy,
        graph,
    )?;
    let decode_steps = output.ids.len().saturating_sub(1);
    println!(
        "{}",
        serde_json::json!({
            "input_ids": ids,
            "generated_ids": output.ids,
            "text": tokenizer::decode(&cli.model, &output.ids)?,
            "load_ms": output.load_ms,
            "prefill_ms": output.prefill_ms,
            "decode_ms": output.decode_ms,
            "decode_steps": decode_steps,
            "decode_tok_s": if decode_steps > 0 { Some(decode_steps as f64 * 1000.0 / output.decode_ms) } else { None },
            "graph": graph,
            "mtp_depth": depth,
            "mode": "mtp",
            "mtp_verify": policy,
        })
    );
    Ok(())
}

fn generate(
    cli: &Cli,
    input: &Input,
    count: usize,
    graph: bool,
    dump: &Option<PathBuf>,
    trace_layer: Option<usize>,
    image_tensors: &Option<PathBuf>,
) -> Result<()> {
    ensure!(count > 0, "max-new-tokens must be positive");
    if let Some(layer) = trace_layer {
        let config = flyingfish::model_spec::ModelSpec::read(&cli.model)?;
        ensure!(
            layer < config.layers.len(),
            "trace layer {layer} is outside model"
        );
    }
    ensure!(
        !graph || dump.is_none(),
        "--graph and --dump cannot be combined"
    );
    let ids = input.read(&cli.model)?;
    let model_spec = match &image_tensors {
        Some(_) => Some(flyingfish::model_spec::ModelSpec::read(&cli.model)?),
        None => None,
    };
    let images = match (&image_tensors, &model_spec) {
        (Some(path), Some(spec)) => Some(flyingfish::media::image::PreparedInput::read(
            spec, path, &ids,
        )?),
        _ => None,
    };
    if let (Some(images), Some(spec)) = (&images, &model_spec) {
        images.input(&ids).validate(spec, cli.capacity)?;
    }
    if let Some(draft) = &cli.draft_model {
        ensure!(
            trace_layer.is_none(),
            "DSpark generate does not support --trace-layer"
        );
        ensure!(
            !graph || cli.kernels.spec_graph,
            "--graph conflicts with --spec-graph false"
        );
        ensure!(
            dump.is_none() || !cli.kernels.spec_graph,
            "DSpark --dump requires --spec-graph false"
        );
        let draft = draft.canonicalize()?;
        eprintln!("draft_model={}", draft.display());
        let dump = dump
            .as_ref()
            .map(|p| output_path(p, &cli.model))
            .transpose()?;
        if let Some(path) = &dump {
            ensure!(
                !path.starts_with(&draft),
                "dump cannot be inside draft weights"
            );
        }
        return flyingfish::generate::speculative::generate(
            &cli.model,
            &draft,
            &ids,
            images.as_ref().map(|images| images.input(&ids)).as_ref(),
            &flyingfish::generate::speculative::Options {
                device: cli.device,
                capacity: cli.capacity,
                chunk: cli.chunk,
                backend: cli.kernels.clone(),
                count,
                ignore_eos: false,
            },
            dump.as_deref(),
        );
    }

    check_generation_capacity(ids.len(), count, cli.capacity)?;
    let dump = dump
        .as_ref()
        .map(|p| output_path(p, &cli.model))
        .transpose()?;
    let load_start = Instant::now();
    let mut m = Model::load(
        &cli.model,
        cli.device,
        cli.capacity,
        cli.chunk,
        cli.kernels.clone(),
    )?;
    if let Some(layer) = trace_layer {
        m.trace_layer(layer)?;
    }
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let mut trace = dump.as_ref().map(|_| Trace::default());
    let output = if let Some(images) = &images {
        flyingfish::generate::model::generate_multimodal(
            &mut m,
            &images.input(&ids),
            count,
            false,
            graph,
            trace.as_mut(),
            &mut |_| true,
        )?
    } else {
        flyingfish::generate::model::generate_plain(
            &mut m,
            &ids,
            count,
            false,
            graph,
            trace.as_mut(),
            &mut |_| true,
        )?
    };
    if let (Some(t), Some(path)) = (&trace, &dump) {
        t.save(path)?;
    }
    println!(
        "{}",
        generation_report(
            &ids,
            &output,
            tokenizer::decode(&cli.model, &output.ids)?,
            load_ms,
            graph,
            &dump,
            trace_layer,
        )
    );
    Ok(())
}

pub(crate) fn generation_report(
    ids: &[u32],
    output: &flyingfish::generate::model::GenerationOutput,
    text: String,
    load_ms: f64,
    graph: bool,
    dump: &Option<PathBuf>,
    trace_layer: Option<usize>,
) -> serde_json::Value {
    let decode_steps = output.ids.len() - 1;
    serde_json::json!({ "input_ids": ids, "generated_ids": output.ids,
        "text": text, "load_ms": load_ms, "prefill_ms": output.prefill_ms,
        "capture_ms": output.capture_ms, "decode_ms": output.decode_ms, "decode_steps": decode_steps,
        "decode_tok_s": if decode_steps > 0 { Some(decode_steps as f64 * 1000.0 / output.decode_ms) } else { None },
        "graph": graph, "dump": dump, "trace_layer": trace_layer.unwrap_or(0), "mode": "plain" })
}

pub(crate) fn run(cli: &Cli) -> Result<()> {
    let Command::Generate {
        input,
        max_new_tokens,
        graph,
        dump,
        trace_layer,
        image_tensors,
        mtp,
    } = &cli.command
    else {
        unreachable!()
    };
    let plain_selected = cli.draft_model.is_some()
        || dump.is_some()
        || trace_layer.is_some()
        || image_tensors.is_some();
    if let Some(depth) = checkpoint_mtp(&cli.model, *mtp, plain_selected)? {
        generate_mtp(cli, input, *max_new_tokens, *graph, depth)
    } else {
        generate(
            cli,
            input,
            *max_new_tokens,
            *graph,
            dump,
            *trace_layer,
            image_tensors,
        )
    }
}
