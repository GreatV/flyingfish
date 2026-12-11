use super::output_path;
use crate::{Cli, Command};
use anyhow::{Context, Result, ensure};
use flyingfish::model_spec::config::Config;
use std::fs;

pub(crate) fn run(cli: &Cli) -> Result<()> {
    match &cli.command {
        Command::ProfileSpec { input } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("profile-spec requires --draft-model")?
                .canonicalize()?;
            flyingfish::generate::speculative::profile(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: 9,
                    ignore_eos: true,
                },
            )
        }
        Command::ReplayDraft { plan, thresholds } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("replay-draft requires --draft-model")?
                .canonicalize()?;
            eprintln!("draft_model={}", draft.display());
            flyingfish::generate::speculative::replay(
                &cli.model,
                &draft,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: 1,
                    ignore_eos: true,
                },
                plan,
                thresholds,
            )
        }
        Command::VerifySpec {
            input,
            steps,
            logit_limits,
            prompt_name,
            strict,
            reference,
        } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("verify-spec requires --draft-model")?
                .canonicalize()?;
            eprintln!("draft_model={}", draft.display());
            let limits: Vec<f64> = if *strict {
                eprintln!("spec comparison=strict exact; near-tie exceptions disabled");
                vec![0.0; *steps]
            } else {
                let limits: serde_json::Value = serde_json::from_slice(&fs::read(
                    logit_limits.as_ref().context("missing logit limits")?,
                )?)?;
                serde_json::from_value(
                    limits
                        .get(prompt_name.as_ref().context("missing prompt name")?)
                        .and_then(|v| v.get("max_abs"))
                        .context("prompt has no max_abs thresholds")?
                        .clone(),
                )?
            };
            flyingfish::generate::speculative::verify_greedy(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: *steps,
                    ignore_eos: true,
                },
                &limits,
                reference.as_deref(),
                match (logit_limits.as_deref(), reference.as_deref()) {
                    (Some(limits), Some(reference)) => {
                        Some(flyingfish::generate::verify::Rules::read(
                            None,
                            limits,
                            reference,
                            Config::read(&cli.model)?.num_hidden_layers,
                        )?)
                    }
                    _ => None,
                }
                .as_ref(),
            )
        }
        Command::ReplayTree {
            plan,
            dump,
            commit_policy,
            reset_each_round,
        } => {
            ensure!(
                commit_policy == "fixture" && *reset_each_round,
                "replay-tree requires --commit-policy fixture --reset-each-round"
            );
            let draft = cli
                .draft_model
                .as_ref()
                .context("replay-tree requires --draft-model")?
                .canonicalize()?;
            eprintln!("draft_model={}", draft.display());
            let dump = output_path(dump, &cli.model)?;
            flyingfish::generate::tree_replay::run(
                &cli.model,
                &draft,
                plan,
                &dump,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: 64,
                    ignore_eos: true,
                },
            )
        }
        Command::CheckTreeGreedy {
            input,
            steps,
            report,
            strict,
            ignore_eos,
        } => {
            ensure!(
                *strict && *ignore_eos,
                "check-tree-greedy requires --strict --ignore-eos"
            );
            let draft = cli
                .draft_model
                .as_ref()
                .context("check-tree-greedy requires --draft-model")?
                .canonicalize()?;
            let report = output_path(report, &cli.model)?;
            flyingfish::generate::speculative::check_tree_greedy(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: *steps,
                    ignore_eos: *ignore_eos,
                },
                &report,
            )
        }
        Command::CompareTreePadding { input, nodes } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("compare-tree-padding requires --draft-model")?
                .canonicalize()?;
            flyingfish::generate::speculative::compare_padding(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: 64,
                    ignore_eos: true,
                },
                *nodes,
            )
        }
        Command::CompareSpecGraph { input, steps } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("compare-spec-graph requires --draft-model")?
                .canonicalize()?;
            eprintln!("draft_model={}", draft.display());
            flyingfish::generate::speculative::compare_graph(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: *steps,
                    ignore_eos: true,
                },
            )
        }
        Command::CompareTreeBuilders { input, steps } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("compare-tree-builders requires --draft-model")?
                .canonicalize()?;
            eprintln!("draft_model={}", draft.display());
            flyingfish::generate::speculative::compare_builders(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: *steps,
                    ignore_eos: true,
                },
            )
        }
        Command::BenchSpec { input, steps, runs } => {
            let draft = cli
                .draft_model
                .as_ref()
                .context("bench-spec requires --draft-model")?
                .canonicalize()?;
            eprintln!("draft_model={}", draft.display());
            flyingfish::generate::speculative::bench(
                &cli.model,
                &draft,
                &input.read(&cli.model)?,
                &flyingfish::generate::speculative::Options {
                    device: cli.device,
                    capacity: cli.capacity,
                    chunk: cli.chunk,
                    backend: cli.kernels.clone(),
                    count: *steps,
                    ignore_eos: true,
                },
                *runs,
            )
        }
        _ => unreachable!(),
    }
}
