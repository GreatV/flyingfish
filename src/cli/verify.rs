use crate::{Cli, Command};
use anyhow::Result;
use flyingfish::format::tokenizer;
use flyingfish::generate::model::Model;
use flyingfish::model_spec::config::Config;

pub(crate) fn run(cli: &Cli) -> Result<()> {
    match &cli.command {
        Command::Inspect => {
            let c = Config::read(&cli.model)?;
            println!("{c:#?}");
            Ok(())
        }
        Command::Verify {
            fixture,
            hidden_limits,
            logit_limits,
            graph,
        } => {
            let config = Config::read(&cli.model)?;
            let rules = flyingfish::numerics::verify::Rules::read(
                Some(hidden_limits),
                logit_limits,
                fixture,
                config.num_hidden_layers,
            )?;
            let mut model = Model::load(
                &cli.model,
                cli.device,
                cli.capacity,
                cli.chunk,
                cli.kernels.clone(),
            )?;
            flyingfish::numerics::verify::run(&mut model, fixture, &rules, *graph)
        }
        Command::ComparePrefill {
            fixture,
            dump,
            hidden_limits,
            logit_limits,
        } => {
            let config = Config::read(&cli.model)?;
            let rules = flyingfish::numerics::verify::Rules::read(
                Some(hidden_limits),
                logit_limits,
                fixture,
                config.num_hidden_layers,
            )?;
            flyingfish::numerics::verify::compare_prefill(
                fixture,
                dump,
                config.vocab_size,
                config.hidden_size,
                &rules,
            )
        }
        Command::CompareLog {
            fixture,
            log,
            hidden_limits,
            logit_limits,
        } => {
            let config = Config::read(&cli.model)?;
            let rules = flyingfish::numerics::verify::Rules::read(
                Some(hidden_limits),
                logit_limits,
                fixture,
                config.num_hidden_layers,
            )?;
            flyingfish::numerics::verify::compare_saved(fixture, log, &rules)
        }
        Command::Tokenize { prompt } => {
            println!(
                "{}",
                serde_json::to_string(&tokenizer::encode(&cli.model, prompt)?)?
            );
            Ok(())
        }
        _ => unreachable!(),
    }
}
