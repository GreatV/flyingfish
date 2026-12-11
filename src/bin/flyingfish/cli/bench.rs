use crate::{Cli, Command, Input};
use anyhow::Result;
use flyingfish::generate::bench as measure;
use flyingfish::generate::model::Model;

pub(crate) fn calibrate(cli: &Cli) -> Result<()> {
    let settings = if let Some(draft) = &cli.draft_model {
        cli.kernels.with_draft(&draft.canonicalize()?)
    } else {
        cli.kernels.clone()
    };
    let _ = Model::calibrate(&cli.model, cli.device, cli.capacity, cli.chunk, settings)?;
    Ok(())
}

pub(crate) fn bench(
    cli: &Cli,
    input: &Input,
    steps: usize,
    warmup: usize,
    runs: usize,
    graph: bool,
) -> Result<()> {
    let ids = input.read(&cli.model)?;
    measure::run(
        &cli.model,
        &ids,
        &measure::Settings {
            device: cli.device,
            capacity: cli.capacity,
            dram_gb_s: cli.dram_gb_s,
            gemm_tflops: cli.gemm_tflops,
            chunk: cli.chunk,
            kernels: cli.kernels.clone(),
            steps,
            warmup,
            runs,
            graph,
        },
    )
}

pub(crate) fn profile(cli: &Cli) -> Result<()> {
    let Command::Profile {
        input,
        phase,
        warmup,
        graph,
    } = &cli.command
    else {
        unreachable!()
    };
    let ids = input.read(&cli.model)?;
    measure::profile(
        &cli.model,
        &ids,
        &measure::Settings {
            device: cli.device,
            capacity: cli.capacity,
            dram_gb_s: cli.dram_gb_s,
            gemm_tflops: cli.gemm_tflops,
            chunk: cli.chunk,
            kernels: cli.kernels.clone(),
            steps: 1,
            warmup: *warmup,
            runs: 1,
            graph: *graph,
        },
        *phase,
    )
}
