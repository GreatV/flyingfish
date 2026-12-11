#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
use super::output_path;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::read_request_lines;
use crate::{Cli, Command};
use anyhow::{Context, Result, bail, ensure};
#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn parse_image_size(text: &str) -> Result<(usize, usize)> {
    let (width, height) = text
        .split_once('x')
        .context("image size must be WIDTHxHEIGHT")?;
    let width = width
        .parse::<usize>()
        .with_context(|| format!("invalid image width {width}"))?;
    let height = height
        .parse::<usize>()
        .with_context(|| format!("invalid image height {height}"))?;
    ensure!(width > 0 && height > 0, "image size must be positive");
    Ok((width, height))
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu", test))]
pub(crate) fn png_output(path: &Path) -> Result<()> {
    ensure!(
        path.extension().is_some_and(|extension| extension == "png"),
        "image output must end in .png"
    );
    Ok(())
}

struct ImageCliRequest {
    prompt: String,
    width: usize,
    height: usize,
    seed: u64,
    expander: Option<PathBuf>,
    references: Vec<PathBuf>,
}

fn image(cli: &Cli, request: ImageCliRequest, output: &Path, json: bool) -> Result<()> {
    let _ = (
        cli,
        &request.prompt,
        &request.width,
        &request.height,
        &request.seed,
        &request.expander,
        &request.references,
        output,
        json,
    );
    #[cfg(not(any(feature = "cuda", feature = "rocm", feature = "tpu")))]
    bail!("image requires CUDA, ROCm or TPU");
    #[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
    flyingfish::backend::with_verbose(cli.verbose, || {
        png_output(output)?;
        let output = output_path(output, &cli.model)?;
        let request = prepare_image_request(request)?;
        let options = image_options(cli)?;
        let generated =
            flyingfish::models::minimax_h3::image_latents(&cli.model, &options, &request)?;
        write_image(&output, &request, &generated.rgb, json)
    })
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
fn prepare_image_request(
    request: ImageCliRequest,
) -> Result<flyingfish::models::minimax_h3::ImageRequest> {
    let expander = request
        .expander
        .as_ref()
        .map(|path| {
            path.canonicalize()
                .with_context(|| format!("resolve prompt expander {}", path.display()))
        })
        .transpose()?;
    let references = request
        .references
        .iter()
        .map(|path| {
            let path = path
                .canonicalize()
                .with_context(|| format!("resolve edit reference {}", path.display()))?;
            let bytes = fs::read(&path)
                .with_context(|| format!("read edit reference {}", path.display()))?;
            Ok(flyingfish::models::minimax_h3::ImageReference {
                image: flyingfish::media::image::decode_image(&bytes, None)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut request = flyingfish::models::minimax_h3::ImageRequest::new(
        request.prompt,
        request.width,
        request.height,
        request.seed,
    );
    request.expander = expander;
    request.references = references;
    Ok(request)
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
fn image_options(cli: &Cli) -> Result<flyingfish::models::minimax_h3::ImageRunOptions> {
    let Command::Image {
        low_precision_attention,
        ..
    } = &cli.command
    else {
        bail!("image options require the image subcommand");
    };
    Ok(flyingfish::models::minimax_h3::ImageRunOptions {
        device: cli.device,
        runtime_dir: cli.runtime_dir(),
        low_precision_attention: *low_precision_attention,
    })
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
fn write_image(
    output: &Path,
    request: &flyingfish::models::minimax_h3::ImageRequest,
    rgb: &[u8],
    json: bool,
) -> Result<()> {
    ensure!(
        rgb.len() == request.width * request.height * 3,
        "image entry RGB extent"
    );
    if let Err(error) = flyingfish::media::write_png(
        fs::File::create(output)?,
        request.width,
        request.height,
        rgb,
    ) {
        let _ = fs::remove_file(output);
        return Err(error);
    }
    if json {
        println!(
            "{}",
            serde_json::json!({"image": {
                "output": output.display().to_string(),
                "width": request.width,
                "height": request.height,
                "seed": request.seed,
                "references": request.references.len(),
            }})
        );
    } else {
        println!("{}", output.display());
    }
    Ok(())
}

fn image_requests(
    cli: &Cli,
    path: &Path,
    (width, height): (usize, usize),
    json: bool,
) -> Result<()> {
    let _ = (cli, path, width, height, json);
    #[cfg(feature = "tpu")]
    bail!("multi-request image --requests is not yet implemented on TPU");
    #[cfg(not(any(feature = "cuda", feature = "rocm", feature = "tpu")))]
    bail!("image requires CUDA, ROCm or TPU");
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    flyingfish::backend::with_verbose(cli.verbose, || {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Request {
            prompt: String,
            seed: u64,
            output: PathBuf,
            #[serde(default)]
            edit: Vec<PathBuf>,
            #[serde(default)]
            expand: Option<PathBuf>,
        }
        let read_requests = || -> Result<_> {
            Ok(read_request_lines::<Request>(path, "image")?.map(|record| {
                let record = record?;
                let request = ImageCliRequest {
                    prompt: record.prompt,
                    width,
                    height,
                    seed: record.seed,
                    expander: record.expand,
                    references: record.edit,
                };
                Ok::<_, anyhow::Error>((request, record.output))
            }))
        };
        let mut inputs = read_requests()?;
        let (request, output) = inputs.next().context("image requests file is empty")??;
        let Some(second) = inputs.next().transpose()? else {
            return image(cli, request, &output, json);
        };
        let options = image_options(cli)?;
        let check_requests = [Ok((request, output)), Ok(second)]
            .into_iter()
            .chain(inputs)
            .map(|entry| {
                let (request, output) = entry?;
                png_output(&output)?;
                output_path(&output, &cli.model)?;
                prepare_image_request(request)
            });
        let mut session = flyingfish::models::minimax_h3::ImageSession::open(
            &cli.model,
            &options,
            check_requests,
        )?;
        for entry in read_requests()? {
            let (request, output) = entry?;
            png_output(&output)?;
            let output = output_path(&output, &cli.model)?;
            let request = prepare_image_request(request)?;
            let generated = session.render(&request)?;
            write_image(&output, &request, &generated.rgb, json)?;
        }
        Ok(())
    })
}

pub(crate) fn run(cli: &Cli) -> Result<()> {
    let Command::Image {
        prompt,
        size,
        seed,
        expand,
        edit,
        output,
        requests,
        json,
        low_precision_attention: _,
    } = &cli.command
    else {
        unreachable!()
    };
    if let Some(path) = requests {
        return image_requests(cli, path, *size, *json);
    }
    let request = ImageCliRequest {
        prompt: prompt.clone().context("image prompt is required")?,
        width: size.0,
        height: size.1,
        seed: seed.context("image seed is required")?,
        expander: expand.clone(),
        references: edit.clone(),
    };
    image(
        cli,
        request,
        output.as_deref().context("image output is required")?,
        *json,
    )
}
