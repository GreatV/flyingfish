use crate::{Cli, Command, checkpoint_mtp};
use anyhow::Result;

pub(crate) fn run(cli: &Cli) -> Result<()> {
    let Command::Serve { port, mtp } = &cli.command else {
        unreachable!()
    };
    let draft = cli
        .draft_model
        .as_ref()
        .map(|path| path.canonicalize())
        .transpose()?;
    if let Some(draft) = &draft {
        eprintln!("draft_model={}", draft.display());
    }
    if let Some(depth) = checkpoint_mtp(&cli.model, *mtp, draft.is_some())? {
        return flyingfish::serve::run_mtp(
            cli.model.clone(),
            flyingfish::generate::speculative::Options {
                device: cli.device,
                capacity: cli.capacity,
                chunk: cli.chunk,
                backend: cli.kernels.clone(),
                count: 256,
                ignore_eos: false,
            },
            cli.model.clone(),
            *port,
            usize::from(depth),
        );
    }
    flyingfish::serve::run(
        cli.model.clone(),
        draft,
        flyingfish::generate::speculative::Options {
            device: cli.device,
            capacity: cli.capacity,
            chunk: cli.chunk,
            backend: cli.kernels.clone(),
            count: 256,
            ignore_eos: false,
        },
        cli.model.clone(),
        *port,
    )
}
