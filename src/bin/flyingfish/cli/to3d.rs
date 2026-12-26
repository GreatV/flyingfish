use crate::Cli;
#[cfg(feature = "cuda")]
use crate::Command;
#[cfg(feature = "cuda")]
use anyhow::{Context, ensure};
use anyhow::{Result, bail};
#[cfg(feature = "cuda")]
use std::fs;

pub(crate) fn run(cli: &Cli) -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cli;
        bail!("to-3d requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let Command::To3d {
            image,
            dino,
            view,
            camera,
            naf,
            clip,
            mesh,
            resolution,
            orientation,
            seed,
            output,
        } = &cli.command
        else {
            unreachable!()
        };
        let runtime_dir = cli.runtime_dir();
        let class = model_class(&cli.model, !view.is_empty())?;
        let extension = output
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_owned);
        ensure!(
            matches!(extension.as_deref(), Some("ply") | Some("obj")),
            "output must be .ply or .obj, got {extension:?}"
        );
        let write = |mesh: &flyingfish::numerics::sparse::SparseMesh,
                     rgb: Option<&[u8]>,
                     extras: &[(&str, &[f32])],
                     resolution: u32|
         -> Result<()> {
            let view = flyingfish::media::MeshWrite {
                positions: &mesh.vertices,
                triangles: &mesh.faces,
                rgb,
                extras,
            };
            let mut buffered = std::io::BufWriter::new(fs::File::create(output)?);
            use std::io::Write as _;
            match extension.as_deref() {
                Some("ply") => flyingfish::media::write_ply(&mut buffered, &view)?,
                Some("obj") => flyingfish::media::write_obj(&mut buffered, &view)?,
                _ => unreachable!(),
            }
            buffered.flush()?;
            println!(
                "wrote {} vertices {} faces resolution {resolution} to {}",
                mesh.vertices.len() / 3,
                mesh.faces.len() / 3,
                output.display()
            );
            Ok(())
        };
        match class {
            Class::Hi3D => {
                ensure!(
                    view.is_empty() && camera.is_empty(),
                    "--view/--camera serve Pixal3D"
                );
                let mesh_path = mesh
                    .as_ref()
                    .context("Hi3D requires --mesh (the coarse mesh to refine)")?;
                let mesh_extension = mesh_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or_default();
                let coarse = flyingfish::media::read_mesh(&fs::read(mesh_path)?, mesh_extension)?;
                let coarse = flyingfish::numerics::sparse::SparseMesh {
                    vertices: coarse.positions,
                    faces: coarse.triangles,
                };
                let dino = dino
                    .as_ref()
                    .context("Hi3D requires --dino (the DINOv2 directory)")?;
                let clip = clip
                    .as_ref()
                    .context("Hi3D requires --clip (the CLIP directory)")?;
                ensure!(naf.is_none(), "--naf serves Pixal3D");
                let (rgba, width, height) =
                    flyingfish::media::image::decode_image_rgba(&fs::read(image)?, None)?;
                let request = flyingfish::backend::Hi3DGeneration {
                    model: &cli.model,
                    dino,
                    clip,
                    runtime: &runtime_dir,
                    rgba: &rgba,
                    dimensions: [height, width],
                    orientation: *orientation,
                    mesh: &coarse,
                    requested_resolution: match *resolution {
                        0 => 512,
                        value => value,
                    },
                    seed: *seed,
                };
                let device = flyingfish::backend::BackendDevice::new(cli.device)?;
                let (mesh, resolution) = request.run_processed(&device)?;
                write(&mesh, None, &[], resolution)?;
                Ok(())
            }
            Class::Pixal { multiview } => {
                let naf = naf
                    .as_ref()
                    .context("Pixal3D requires --naf (the NAF directory)")?;
                ensure!(clip.is_none() && mesh.is_none(), "--clip/--mesh serve Hi3D");
                let dino = dino
                    .as_ref()
                    .context("Pixal3D requires --dino (the DINOv3 directory)")?;
                let mut paths = vec![image.clone()];
                paths.extend(view.iter().cloned());
                ensure!(
                    camera.len() == paths.len(),
                    "Pixal3D needs one --camera JSON per view ({} given for {} views)",
                    camera.len(),
                    paths.len()
                );
                let mut decoded = Vec::with_capacity(paths.len());
                for path in &paths {
                    let (rgba, width, height) =
                        flyingfish::media::image::decode_image_rgba(&fs::read(path)?, None)?;
                    decoded.push((rgba, width, height));
                }
                let mut views = Vec::with_capacity(paths.len());
                for ((rgba, width, height), camera_path) in decoded.iter().zip(camera) {
                    let camera: serde_json::Value =
                        serde_json::from_slice(&fs::read(camera_path)?)?;
                    let fov = camera["camera_angle_x"]
                        .as_f64()
                        .context("camera_angle_x")?;
                    let scale = parse_mesh_scale(&camera)?;
                    // The camera JSON may carry the publisher's
                    // world_to_camera extrinsic directly - a flat
                    // 12-float row-major 3x4, or the 4x4 nested form the
                    // fixture files store (top three rows taken). It is
                    // required for multiview, where a shared look-at
                    // would project every view from one direction;
                    // without it the single-view camera sits at
                    // (0, 0, distance) looking at the origin with up
                    // (0, 1, 0) (structured_latent_shape.py:135-138),
                    // the row-major
                    // [[1,0,0,0],[0,1,0,0],[0,0,1,distance]].
                    let world_to_camera: [f32; 12] = if let Some(matrix) =
                        camera["world_to_camera"].as_array()
                    {
                        let flat: Vec<f64> = if matrix.len() == 12 {
                            matrix
                                .iter()
                                .map(|value| value.as_f64().context("world_to_camera entry"))
                                .collect::<Result<_>>()?
                        } else {
                            ensure!(
                                matrix.len() == 4
                                    && matrix.iter().all(|row| row
                                        .as_array()
                                        .is_some_and(|row| row.len() == 4)),
                                "world_to_camera must be 12 floats or a 4x4 matrix"
                            );
                            matrix
                                .iter()
                                .take(3)
                                .flat_map(|row| row.as_array().expect("checked"))
                                .map(|value| value.as_f64().context("world_to_camera entry"))
                                .collect::<Result<_>>()?
                        };
                        let values: Vec<f32> = flat.into_iter().map(|value| value as f32).collect();
                        values
                            .try_into()
                            .map_err(|_| anyhow::anyhow!("world_to_camera needs 12 entries"))?
                    } else if multiview {
                        bail!("multiview requires per-view world_to_camera in each camera JSON");
                    } else {
                        let distance = camera["distance"].as_f64().context("distance")?;
                        [
                            1.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            1.0,
                            distance as f32,
                        ]
                    };
                    views.push(flyingfish::backend::PixalView {
                        rgba,
                        dimensions: [*height, *width],
                        camera: flyingfish::backend::ProjectionCamera {
                            world_to_camera,
                            horizontal_fov: fov as f32,
                            mesh_scale: scale as f32,
                        },
                    });
                }
                let requested_resolution = match *resolution {
                    0 => 1536,
                    value => value,
                };
                let device = flyingfish::backend::BackendDevice::new(cli.device)?;
                let output = flyingfish::backend::PixalSeededRequest {
                    model: &cli.model,
                    dino,
                    naf,
                    runtime: &runtime_dir,
                    views: &views,
                    multiview,
                    requested_resolution,
                }
                .run(*seed, &device)?;
                let rgb: Vec<u8> = output
                    .material
                    .features
                    .chunks(output.material.channels)
                    .flat_map(|row| {
                        [row[0], row[1], row[2]]
                            .iter()
                            .map(|v| (v * 255.0).clamp(0.0, 255.0) as u8)
                            .collect::<Vec<u8>>()
                    })
                    .collect();
                let metallic: Vec<f32> = output
                    .material
                    .features
                    .chunks(output.material.channels)
                    .map(|row| row[3])
                    .collect();
                let roughness: Vec<f32> = output
                    .material
                    .features
                    .chunks(output.material.channels)
                    .map(|row| row[4])
                    .collect();
                let alpha: Vec<f32> = output
                    .material
                    .features
                    .chunks(output.material.channels)
                    .map(|row| row[5])
                    .collect();
                write(
                    &output.mesh,
                    Some(&rgb),
                    &[
                        ("metallic", &metallic),
                        ("roughness", &roughness),
                        ("alpha", &alpha),
                    ],
                    output.resolution,
                )?;
                Ok(())
            }
            Class::Trellis => {
                ensure!(
                    view.is_empty()
                        && camera.is_empty()
                        && naf.is_none()
                        && clip.is_none()
                        && mesh.is_none()
                        && *resolution == 0
                        && *orientation == 1,
                    "--view/--camera/--naf/--clip/--mesh/--resolution/--orientation serve Pixal3D and Hi3D"
                );
                let dino = dino
                    .as_ref()
                    .context("TRELLIS.2 requires --dino (the DINOv3 directory)")?;
                let (rgba, width, height) =
                    flyingfish::media::image::decode_image_rgba(&fs::read(image)?, None)?;
                let request = flyingfish::backend::TrellisTo3d {
                    model: &cli.model,
                    dino,
                    runtime: &runtime_dir,
                    rgba: &rgba,
                    dimensions: [height, width],
                    seed: *seed,
                    device: cli.device,
                };
                let mesh = request.run()?;
                let rgb: Vec<u8> = mesh
                    .material
                    .chunks(6)
                    .flat_map(|row| {
                        [row[0], row[1], row[2]]
                            .iter()
                            .map(|v| (v * 255.0).clamp(0.0, 255.0) as u8)
                            .collect::<Vec<u8>>()
                    })
                    .collect();
                let metallic: Vec<f32> = mesh.material.chunks(6).map(|row| row[3]).collect();
                let roughness: Vec<f32> = mesh.material.chunks(6).map(|row| row[4]).collect();
                let alpha: Vec<f32> = mesh.material.chunks(6).map(|row| row[5]).collect();
                let mesh_view = flyingfish::numerics::sparse::SparseMesh {
                    vertices: mesh.vertices,
                    faces: mesh.faces,
                };
                write(
                    &mesh_view,
                    Some(&rgb),
                    &[
                        ("metallic", &metallic),
                        ("roughness", &roughness),
                        ("alpha", &alpha),
                    ],
                    mesh.resolution,
                )?;
                Ok(())
            }
        }
    }
}

/// Model class of the published descriptors of a model directory.
#[cfg(feature = "cuda")]
#[derive(Debug, PartialEq, Eq)]
enum Class {
    Trellis,
    Pixal { multiview: bool },
    Hi3D,
}

/// The JSON object of a descriptor, None when the file does not exist.
#[cfg(feature = "cuda")]
fn read_descriptor(path: &std::path::Path) -> Result<Option<serde_json::Value>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

/// Hi3D ships model_index.json; the Trellis2 pipelines ship pipeline.json, and a Trellis2ImageTo3DPipeline
/// is TRELLIS.2 or Pixal3D by the name in the config of the shape flow it names (ckpts/<name>.json of
/// args.models.shape_slat_flow_model_1024).
#[cfg(feature = "cuda")]
fn model_class(model: &std::path::Path, multiview: bool) -> Result<Class> {
    let index = read_descriptor(&model.join("model_index.json"))?;
    let pipeline = read_descriptor(&model.join("pipeline.json"))?;
    let flow = match pipeline
        .as_ref()
        .and_then(|pipeline| pipeline["args"]["models"]["shape_slat_flow_model_1024"].as_str())
    {
        Some(name) => Some(
            read_descriptor(
                &model.join(format!("ckpts/{}.json", name.trim_start_matches("ckpts/"))),
            )?
            .with_context(|| format!("shape flow config of {name}"))?,
        ),
        None => None,
    };
    class_of(index.as_ref(), pipeline.as_ref(), flow.as_ref(), multiview)
}

/// The decision on parsed descriptors; `flow` is the config of the shape flow the pipeline names.
#[cfg(feature = "cuda")]
fn class_of(
    index: Option<&serde_json::Value>,
    pipeline: Option<&serde_json::Value>,
    flow: Option<&serde_json::Value>,
    multiview: bool,
) -> Result<Class> {
    if let Some(index) = index {
        return match index["_class_name"].as_str() {
            Some("Sparc3DPipeline") => Ok(Class::Hi3D),
            other => bail!("unsupported model_index class {other:?}"),
        };
    }
    let Some(pipeline) = pipeline else {
        bail!("model directory carries neither model_index.json nor pipeline.json");
    };
    match pipeline["name"].as_str() {
        Some("Trellis2ImageTo3DPipeline") => match flow.and_then(|flow| flow["name"].as_str()) {
            Some("SLatFlowModel") => Ok(Class::Trellis),
            Some("ElasticSLatFlowModel") => Ok(Class::Pixal { multiview }),
            other => bail!("unsupported shape flow class {other:?}"),
        },
        Some("Pixal3DMVImageTo3DPipeline") => Ok(Class::Pixal { multiview: true }),
        other => bail!("unsupported pipeline class {other:?}"),
    }
}

#[cfg(feature = "cuda")]
fn parse_mesh_scale(camera: &serde_json::Value) -> Result<f64> {
    match camera.get("mesh_scale") {
        None | Some(serde_json::Value::Null) => Ok(1.0),
        Some(value) => {
            let scale = value
                .as_f64()
                .context("camera mesh_scale must be a finite positive number")?;
            ensure!(
                scale.is_finite() && scale > 0.0,
                "camera mesh_scale must be finite and positive, got {scale}"
            );
            Ok(scale)
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::{Class, class_of, parse_mesh_scale};
    use serde_json::json;

    #[test]
    fn mesh_scale_defaults_only_when_absent_or_null() -> anyhow::Result<()> {
        assert_eq!(parse_mesh_scale(&json!({}))?, 1.0);
        assert_eq!(parse_mesh_scale(&json!({"mesh_scale": null}))?, 1.0);
        assert_eq!(parse_mesh_scale(&json!({"mesh_scale": 0.75}))?, 0.75);
        for invalid in [
            json!({"mesh_scale": "bad"}),
            json!({"mesh_scale": 0.0}),
            json!({"mesh_scale": -2.0}),
        ] {
            let err = parse_mesh_scale(&invalid).unwrap_err().to_string();
            assert!(err.contains("mesh_scale"), "missing field name: {err}");
        }
        Ok(())
    }

    #[test]
    fn trellis2_and_pixal3d_are_classed_by_their_shape_flow_config() -> anyhow::Result<()> {
        // Both published pipelines are named Trellis2ImageTo3DPipeline and name a sparse structure decoder.
        let pipeline = json!({
            "name": "Trellis2ImageTo3DPipeline",
            "args": {"models": {
                "sparse_structure_decoder": "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
                "shape_slat_flow_model_1024": "ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16"
            }}
        });
        let flow = |name: &str| json!({"name": name, "args": {}});
        assert_eq!(
            class_of(None, Some(&pipeline), Some(&flow("SLatFlowModel")), false)?,
            Class::Trellis
        );
        assert_eq!(
            class_of(
                None,
                Some(&pipeline),
                Some(&flow("ElasticSLatFlowModel")),
                false
            )?,
            Class::Pixal { multiview: false }
        );
        assert_eq!(
            class_of(
                None,
                Some(&pipeline),
                Some(&flow("ElasticSLatFlowModel")),
                true
            )?,
            Class::Pixal { multiview: true }
        );
        assert!(
            class_of(
                None,
                Some(&pipeline),
                Some(&flow("SparseStructureFlowModel")),
                false
            )
            .is_err()
        );
        assert!(class_of(None, Some(&pipeline), None, false).is_err());
        Ok(())
    }
}
