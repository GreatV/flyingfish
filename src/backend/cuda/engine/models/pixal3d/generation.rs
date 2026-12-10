use super::*;

#[cfg(test)]
pub(super) fn flow_call_contract(spec: &FlowSpec, calls: [usize; 2]) -> Result<()> {
    let expected = if spec.texture() {
        [12, 0]
    } else if spec.sparse() {
        [12, 9]
    } else {
        [12, 10]
    };
    ensure!(
        calls == expected,
        "flow forward branch count mismatch: {calls:?} expected {expected:?}"
    );
    println!(
        "P1_M4C_FORWARD PASS sparse={} texture={} positive={} negative={}",
        spec.sparse(),
        spec.texture(),
        calls[0],
        calls[1]
    );
    Ok(())
}
#[cfg(test)]
pub(super) fn decoder_pass_contract(passes: usize) -> Result<()> {
    ensure!(passes == 1, "decoder executed {passes} complete passes");
    println!("P1_M4C_DECODE_PASS PASS count={passes}");
    Ok(())
}
#[cfg(test)]
pub(super) fn transform_contract(
    device: &Device,
    before: &[f32],
    after: &CudaSlice<f32>,
    statistics: [&[f32]; 2],
) -> Result<()> {
    let [mean, std] = statistics;
    let expected: Vec<_> = before
        .iter()
        .enumerate()
        .map(|(i, &v)| v * std[i % std.len()] + mean[i % mean.len()])
        .collect();
    ensure!(
        device.stream.clone_dtoh(after)? == expected,
        "latent transform was omitted, repeated or used different coefficients"
    );
    println!(
        "P1_M4C_TRANSFORM PASS values={} applications=1 exact=true",
        expected.len()
    );
    Ok(())
}

pub(super) fn channel_transform(
    d: &Device,
    ops: &PixalOps,
    values: &mut CudaSlice<f32>,
    normalization: [&[f32]; 2],
    inverse: bool,
) -> Result<()> {
    let [mean, std] = normalization;
    let channels = mean.len();
    ensure!(
        channels > 0
            && std.len() == channels
            && !values.is_empty()
            && values.len().is_multiple_of(channels),
        "shape latent normalization extent mismatch"
    );
    ensure!(
        mean.iter().all(|x| x.is_finite()) && std.iter().all(|x| x.is_finite() && *x > 0.0),
        "invalid shape normalization coefficients"
    );
    let mean = d.stream.clone_htod(mean)?;
    let std = d.stream.clone_htod(std)?;
    let kernel = if inverse {
        &ops.channel_affine_inverse_f32
    } else {
        &ops.channel_affine_f32
    };
    unsafe {
        d.stream
            .launch_builder(kernel)
            .arg(&ptr(values, d))
            .arg(&std)
            .arg(&mean)
            .arg(&ptr(values, d))
            .arg(&u32::try_from(values.len() / channels)?)
            .arg(&u32::try_from(channels)?)
            .launch(flat(values.len()))?;
    }
    Ok(())
}

/// Published [batch,x,y,z,channel] noise values; the request selects one batch.
pub struct CoordinateNoise<'a> {
    pub values: &'a [f32],
    pub shape: [usize; 5],
    pub batch: usize,
}
impl CoordinateNoise<'_> {
    pub(super) fn gather(
        &self,
        coordinates: &[[i32; 3]],
        channels: usize,
        channels_first: bool,
    ) -> Result<Vec<f32>> {
        let count = self
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .context("noise extent overflow")?;
        ensure!(
            self.shape.iter().all(|&n| n > 0)
                && count == self.values.len()
                && self.batch < self.shape[0]
                && channels == self.shape[4],
            "noise domain extent mismatch"
        );
        let count = coordinates
            .len()
            .checked_mul(channels)
            .context("selected noise extent overflow")?;
        let mut output = vec![0.0; count];
        for (row, point) in coordinates.iter().enumerate() {
            let mut index = self.batch;
            for (axis, &coordinate) in point.iter().enumerate() {
                let coordinate =
                    usize::try_from(coordinate).context("negative noise coordinate")?;
                ensure!(
                    coordinate < self.shape[axis + 1],
                    "noise coordinate outside supplied domain"
                );
                index = index * self.shape[axis + 1] + coordinate;
            }
            for channel in 0..channels {
                let value = self.values[index * channels + channel];
                ensure!(value.is_finite(), "nonfinite selected noise");
                output[if channels_first {
                    channel * coordinates.len() + row
                } else {
                    row * channels + channel
                }] = value;
            }
        }
        Ok(output)
    }
}

pub struct PixalView<'a> {
    pub rgba: &'a [u8],
    /// [height,width].
    pub dimensions: [usize; 2],
    pub camera: crate::backend::ProjectionCamera,
}

pub struct PixalGeneration<'a> {
    pub model: &'a Path,
    pub dino: &'a Path,
    pub naf: &'a Path,
    pub runtime: &'a Path,
    pub views: &'a [PixalView<'a>],
    pub multiview: bool,
    pub requested_resolution: u32,
    /// Structure, low-resolution shape, high-resolution shape, texture.
    pub noise: [CoordinateNoise<'a>; 4],
}

pub struct Hi3DGeneration<'a> {
    pub model: &'a Path,
    pub dino: &'a Path,
    pub clip: &'a Path,
    pub runtime: &'a Path,
    pub rgba: &'a [u8],
    /// [height,width].
    pub dimensions: [usize; 2],
    pub orientation: u8,
    /// Initial mesh; voxelized before any boundary fill.
    pub mesh: &'a crate::numerics::sparse::SparseMesh,
    pub requested_resolution: u32,
    pub seed: u64,
}

/// Philox counter-stream ids for the four Pixal3D stage noise draws (ss, lr,
/// hr, tex) of one request. This is flyingfish's seeded-noise convention for
/// the CLI, not the publisher's torch global RNG.
pub const PIXAL_NOISE_STREAMS: [u64; 4] = [1, 2, 3, 4];

/// A seeded Pixal3D request for the CLI: the four stage noise domains are
/// drawn from the philox counter streams at the shapes the run gathers. The
/// ss and lr domain sides are the flow checkpoints' published resolutions;
/// the hr/tex sides are `requested_resolution / 16`, the cascade grid side.
/// Channel counts are the flow checkpoints' output channels.
pub struct PixalSeededRequest<'a> {
    pub model: &'a Path,
    pub dino: &'a Path,
    pub naf: &'a Path,
    pub runtime: &'a Path,
    pub views: &'a [PixalView<'a>],
    pub multiview: bool,
    pub requested_resolution: u32,
}

impl PixalSeededRequest<'_> {
    pub fn run(&self, seed: u64, device: &Device) -> Result<PixalOutput> {
        let pipeline: serde_json::Value =
            serde_json::from_slice(&std::fs::read(self.model.join(if self.multiview {
                "pipeline_mv.json"
            } else {
                "pipeline.json"
            }))?)?;
        let keys = [
            "sparse_structure_flow_model",
            "shape_slat_flow_model_512",
            "shape_slat_flow_model_1024",
            "tex_slat_flow_model_1024",
        ];
        let ckpts = self.model.join("ckpts");
        let mut stages: Vec<(Vec<f32>, [usize; 5])> = Vec::with_capacity(4);
        for (index, key) in keys.iter().enumerate() {
            let stem = pipeline["args"]["models"][key]
                .as_str()
                .with_context(|| format!("{key} component missing"))?
                .strip_prefix("ckpts/")
                .context("flow checkpoint component path")?;
            let spec = crate::models::pixal3d::FlowSpec::read(&ckpts, stem)?;
            let side = match index {
                0 | 1 => spec.resolution,
                _ => (self.requested_resolution / 16) as usize,
            };
            let shape = [1, side, side, side, spec.out_channels];
            let count = shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .context("noise domain extent overflow")?;
            let values = super::super::super::super::engine::models::trellis2::philox_normals(
                device,
                seed,
                PIXAL_NOISE_STREAMS[index],
                count,
            )?;
            stages.push((values, shape));
        }
        let noise: [CoordinateNoise<'_>; 4] = stages
            .iter()
            .map(|(values, shape)| CoordinateNoise {
                values,
                shape: *shape,
                batch: 0,
            })
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| anyhow::anyhow!("noise stage count"))?;
        PixalGeneration {
            model: self.model,
            dino: self.dino,
            naf: self.naf,
            runtime: self.runtime,
            views: self.views,
            multiview: self.multiview,
            requested_resolution: self.requested_resolution,
            noise,
        }
        .run(device)
    }
}

impl Hi3DGeneration<'_> {
    /// Final filled, component-filtered, simplified and unit-radius mesh, with its resolution.
    pub fn run_processed(
        &self,
        device: &Device,
    ) -> Result<(crate::numerics::sparse::SparseMesh, u32)> {
        let (mut mesh, resolution) = self.run(device)?;
        let capacity = mesh
            .faces
            .len()
            .checked_mul(4)
            .context("filled mesh capacity overflow")?
            / 3;
        let reserve =
            |vertices: usize, faces: usize, per_vertex: usize, per_face: usize| -> Result<()> {
                let bytes = vertices
                    .checked_mul(per_vertex)
                    .and_then(|v| faces.checked_mul(per_face).and_then(|f| v.checked_add(f)))
                    .context("mesh processing host reservation overflow")?;
                let available = crate::backend::setup::host_memory(Path::new("/"))?;
                ensure!(
                    bytes as u64 <= available.saturating_sub(available / 16),
                    "mesh processing host reservation exceeds detected available memory"
                );
                Ok(())
            };
        reserve(mesh.vertices.len() / 3, capacity, 160, 48)?;
        mesh.fill_holes(capacity)?;
        reserve(mesh.vertices.len() / 3, mesh.faces.len() / 3, 160, 192)?;
        mesh.filter_components(0.005)?;
        let target = if resolution == 1536 {
            2_000_000
        } else {
            1_000_000
        };
        mesh.simplify(target)?;
        mesh.normalize()?;
        Ok((mesh, resolution))
    }

    pub(super) fn validate(&self) -> Result<()> {
        let mesh = self.mesh;
        ensure!(
            !mesh.vertices.is_empty()
                && mesh.vertices.len().is_multiple_of(3)
                && !mesh.faces.is_empty()
                && mesh.faces.len().is_multiple_of(3)
                && mesh.vertices.iter().all(|v| v.is_finite())
                && mesh
                    .faces
                    .iter()
                    .all(|&v| v >= 0 && (v as usize) < mesh.vertices.len() / 3),
            "invalid supplied refinement mesh"
        );
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for point in mesh.vertices.as_chunks::<3>().0 {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(point[axis]);
                hi[axis] = hi[axis].max(point[axis]);
            }
        }
        let extent = (0..3).map(|a| hi[a] - lo[a]).fold(0.0f32, f32::max);
        ensure!(
            extent.is_finite() && extent > 0.0,
            "supplied mesh has no finite positive extent"
        );
        ensure!(
            matches!(self.requested_resolution, 512 | 1024 | 1536),
            "unsupported refinement resolution"
        );
        ensure!(
            self.dimensions.iter().all(|&n| n > 0)
                && self.dimensions[0]
                    .checked_mul(self.dimensions[1])
                    .and_then(|n| n.checked_mul(4))
                    == Some(self.rgba.len())
                && (1..=8).contains(&self.orientation)
                && self.rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 0),
            "invalid supplied RGBA image"
        );
        Ok(())
    }

    pub(super) fn budget(&self, device: &Device) -> Result<usize> {
        let (free, total) = device.ctx.mem_get_info()?;
        let envelope = total - total / 8;
        envelope
            .checked_sub(total - free)
            .context("refinement live data exceeds detected device envelope")
    }

    /// Raw mesh before final fill, filtering, simplification and normalization, with its resolution.
    pub fn run(&self, device: &Device) -> Result<(crate::numerics::sparse::SparseMesh, u32)> {
        self.validate()?;
        let pixal_ops = PixalOps::load(device)?;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            device,
            &ops,
            self.runtime,
            Rc::new(Closure::new(false, "image refinement".into())),
        )?;
        let mut conditioner = crate::backend::Hi3DImageConditioner::load(
            device,
            &mut blas,
            self.dino,
            self.clip,
            self.budget(device)?,
        )?;
        conditioner.encode_rgba(&blas, self.rgba, self.dimensions, self.orientation)?;
        ensure!(
            conditioner.encoder_calls() == [1, 1],
            "refinement encoder call count differs"
        );
        let context = conditioner.into_context()?;
        drop(blas);
        println!(
            "HI3D_GENERATION_MEDIA encoder_calls=1,1 context_rows=2917 context_channels=2048 context_reused_per_rung=true"
        );
        let mut previous: Option<crate::numerics::sparse::SparseMesh> = None;
        for (stream, nominal, limit) in [
            (0u64, 64u32, 80_000usize),
            (1, 128, 90_000),
            (2, 192, 110_000),
        ] {
            let mut added = 0;
            if let Some(mesh) = previous.as_mut() {
                let available = crate::backend::setup::host_memory(Path::new("/"))?;
                let fill_bytes = mesh
                    .faces
                    .len()
                    .checked_add(mesh.vertices.len())
                    .and_then(|v| v.checked_mul(24))
                    .context("boundary host reservation overflow")?;
                ensure!(
                    fill_bytes as u64 <= available.saturating_sub(available / 16),
                    "boundary host reservation exceeds available memory"
                );
                let capacity = mesh
                    .faces
                    .len()
                    .checked_mul(4)
                    .context("boundary face capacity overflow")?
                    / 3;
                added = mesh.fill_holes(capacity)?;
            }
            let mesh = previous.as_ref().unwrap_or(self.mesh);
            let (free, _) = device.ctx.mem_get_info()?;
            let used = device.memory_used()?;
            let (accepted, voxels) = adaptive_mesh_support(
                device,
                mesh,
                nominal,
                limit,
                usize::MAX,
                [free, used, self.budget(device)?],
            )?;
            let coordinates = voxels.sites.coordinates().to_vec();
            let grid = coordinates
                .iter()
                .map(|p| [p[1], p[2], p[3]])
                .collect::<Vec<_>>();
            let frame = voxels.sites.unit_ball_frame()?;
            drop(voxels);
            drop(previous.take());
            let latent = self.flow_stage(device, &pixal_ops, &context, &grid, (stream, nominal))?;
            device.stream.synchronize()?;
            let decoder_budget = self.budget(device)?;
            let decoder = PixalDecoder::open(
                device,
                self.model,
                DecoderKind::PointTransformer,
                self.runtime,
                decoder_budget,
            )?;
            let mesh = decoder.points_mesh(coordinates, &latent, frame, nominal)?;
            drop(decoder);
            ensure!(
                !mesh.vertices.is_empty()
                    && mesh.vertices.len().is_multiple_of(3)
                    && !mesh.faces.is_empty()
                    && mesh.faces.len().is_multiple_of(3)
                    && mesh.vertices.iter().all(|v| v.is_finite())
                    && mesh
                        .faces
                        .iter()
                        .all(|&v| v >= 0 && (v as usize) < mesh.vertices.len() / 3),
                "invalid raw refinement mesh"
            );
            println!(
                "HI3D_GENERATION_RUNG resolution={} nominal_grid={nominal} accepted_grid={accepted} filled_faces_added={added} input_rows={} updates=25 component={} vertices={} faces={} noise=philox seed={} stream={stream} noise_boundary_D2H_H2D_bytes={} raw=true timing=false",
                nominal * 8,
                grid.len(),
                if stream == 0 {
                    "transformer_512"
                } else {
                    "transformer_1024"
                },
                mesh.vertices.len() / 3,
                mesh.faces.len() / 3,
                self.seed,
                grid.len() * 32 * 8
            );
            if nominal * 8 == self.requested_resolution {
                return Ok((mesh, nominal * 8));
            }
            previous = Some(mesh);
        }
        anyhow::bail!("refinement did not reach requested resolution")
    }

    pub(super) fn flow_stage(
        &self,
        device: &Device,
        ops: &PixalOps,
        context: &CudaSlice<f32>,
        grid: &[[i32; 3]],
        stage: (u64, u32),
    ) -> Result<Vec<f32>> {
        let (stream, nominal) = stage;
        let elements = grid
            .len()
            .checked_mul(32)
            .context("refinement noise extent overflow")?;
        let noise = device.stream.alloc_zeros::<f32>(elements)?;
        unsafe {
            device
                .stream
                .launch_builder(&ops.philox_normal_f32)
                .arg(&self.seed)
                .arg(&stream)
                .arg(&noise)
                .arg(&i64::try_from(elements)?)
                .launch(flat(elements.div_ceil(4)))?;
        }
        let noise_host = device.stream.clone_dtoh(&noise)?;
        drop(noise);
        let component = if stream == 0 {
            "transformer_512"
        } else {
            "transformer_1024"
        };
        let mut flow = Flow::<f16>::open_hi3d(
            device,
            self.model,
            component,
            self.runtime,
            grid,
            nominal as usize,
            self.budget(device)?,
        )?;
        ensure!(
            flow.coordinates == grid,
            "refinement support did not reach flow"
        );
        let positive = flow.conditioning_device(context, grid)?;
        let zero = device.stream.alloc_zeros::<f32>(2917 * 2048)?;
        let negative = flow.conditioning_device(&zero, grid)?;
        flow.sample_heun(&noise_host, &positive, &negative)
    }
}

pub struct PixalOutput {
    pub mesh: crate::numerics::sparse::SparseMesh,
    /// RGB, metallic, roughness, alpha at the final voxel coordinates.
    pub material: SparseDecoderOutput,
    pub resolution: u32,
    pub origin: [f32; 3],
    pub voxel_size: f32,
}

impl PixalGeneration<'_> {
    pub fn run(&self, device: &Device) -> Result<PixalOutput> {
        self.run_observed(device, usize::MAX, |_, _, _, _| Ok(()))
    }
    pub(super) fn run_observed<F>(
        &self,
        device: &Device,
        retention_limit: usize,
        mut observe: F,
    ) -> Result<PixalOutput>
    where
        F: FnMut(usize, u32, &[[i32; 3]], &CudaSlice<f32>) -> Result<()>,
    {
        ensure!(
            matches!(self.requested_resolution, 1024 | 1536),
            "unsupported requested resolution"
        );
        ensure!(
            !self.views.is_empty() && (self.multiview || self.views.len() == 1),
            "invalid single/multi-view request"
        );
        for view in self.views {
            let count = view
                .dimensions
                .iter()
                .try_fold(4usize, |n, &d| n.checked_mul(d))
                .context("RGBA size overflow")?;
            ensure!(
                view.dimensions.iter().all(|&n| n > 0)
                    && view.rgba.len() == count
                    && view.rgba.as_chunks::<4>().0.iter().any(|p| p[3] > 0)
                    && view.rgba.as_chunks::<4>().0.iter().any(|p| p[3] != 255),
                "request requires nonempty supplied RGBA foreground"
            );
        }
        let pipeline: serde_json::Value =
            serde_json::from_slice(&std::fs::read(self.model.join(if self.multiview {
                "pipeline_mv.json"
            } else {
                "pipeline.json"
            }))?)?;
        for (key, kind) in [
            ("sparse_structure_decoder", DecoderKind::Structure),
            ("shape_slat_decoder", DecoderKind::Shape),
            ("tex_slat_decoder", DecoderKind::Texture),
        ] {
            ensure!(
                pipeline["args"]["models"][key] == format!("ckpts/{}", kind.stem()),
                "decoder component differs from published geometry"
            );
        }
        let request = Rc::new(());
        let ss: Vec<_> = (0..16usize.pow(3))
            .map(|i| [(i / 256) as i32, ((i / 16) % 16) as i32, (i % 16) as i32])
            .collect();
        let structure = self.flow_stage(
            device,
            &pipeline,
            (0, 16),
            &ss,
            (&request, None),
            &mut observe,
        )?;
        let decoder = self.decoder(device, DecoderKind::Structure)?;
        let logits = decoder.structure_device(structure)?;
        let low = PixalDecoder::structure_sites(&logits, 64, 32)?;
        drop(logits);
        #[cfg(test)]
        decoder_pass_contract(decoder.decode_passes.get())?;
        drop(decoder);
        let low_xyz: Vec<_> = low
            .coordinates()
            .iter()
            .map(|p| [p[1], p[2], p[3]])
            .collect();
        let low_latent = self.flow_stage(
            device,
            &pipeline,
            (1, 32),
            &low_xyz,
            (&request, None),
            &mut observe,
        )?;
        drop(low_xyz);
        let decoder = self.decoder(device, DecoderKind::Shape)?;
        let (resolution, high) = decoder.cascade_coordinates_device(
            low.coordinates().to_vec(),
            low_latent,
            self.requested_resolution,
            49152,
        )?;
        drop(low);
        #[cfg(test)]
        decoder_pass_contract(decoder.decode_passes.get())?;
        let required = self.following_peak(&pipeline, high.coordinates().len(), resolution / 16)?;
        let measured = self.budget(device)?;
        let available = measured.min(retention_limit);
        let keep = required <= available;
        #[cfg(test)]
        {
            if retention_limit == 0 {
                ensure!(!keep, "test retention cap was ignored");
            }
            let weight_bytes = decoder
                .weights
                .half
                .values()
                .map(CudaSlice::num_bytes)
                .sum::<usize>()
                + decoder
                    .weights
                    .float
                    .values()
                    .map(CudaSlice::num_bytes)
                    .sum::<usize>();
            println!(
                "P1_M4C_STAGING required_bytes={required} measured_bytes={measured} available_bytes={available} retained_shape_decoder={keep} avoided_weight_upload_bytes={}",
                if keep { weight_bytes } else { 0 }
            );
        }
        let decoder = if keep {
            Some(decoder)
        } else {
            drop(decoder);
            None
        };
        let high_xyz: Vec<_> = high
            .coordinates()
            .iter()
            .map(|p| [p[1], p[2], p[3]])
            .collect();
        let shape = self.flow_stage(
            device,
            &pipeline,
            (2, resolution / 16),
            &high_xyz,
            (&request, None),
            &mut observe,
        )?;
        let texture = self.flow_stage(
            device,
            &pipeline,
            (3, resolution / 16),
            &high_xyz,
            (&request, Some(&shape)),
            &mut observe,
        )?;
        drop(high_xyz);
        let decoder = match decoder {
            Some(decoder) => decoder,
            None => self.decoder(device, DecoderKind::Shape)?,
        };
        #[cfg(test)]
        let previous_passes = decoder.decode_passes.get();
        let (mesh, guides) =
            decoder.shape_mesh_device(high.coordinates().to_vec(), shape, resolution)?;
        #[cfg(test)]
        decoder_pass_contract(decoder.decode_passes.get() - previous_passes)?;
        drop(decoder);
        let decoder = self.decoder(device, DecoderKind::Texture)?;
        let (material, predicted) =
            decoder.decode_device(high.coordinates().to_vec(), texture, &guides)?;
        #[cfg(test)]
        decoder_pass_contract(decoder.decode_passes.get())?;
        ensure!(
            predicted.is_empty(),
            "texture decoder predicted subdivision"
        );
        Ok(PixalOutput {
            mesh,
            material,
            resolution,
            origin: [-0.5; 3],
            voxel_size: 1.0 / resolution as f32,
        })
    }
    pub(super) fn budget(&self, device: &Device) -> Result<usize> {
        let (free, total) = device.ctx.mem_get_info()?;
        let used = device.memory_used()?;
        device.workspace_budget(free, used, total, total / 16)
    }
    pub(super) fn decoder(&self, device: &Device, kind: DecoderKind) -> Result<PixalDecoder> {
        PixalDecoder::open(device, self.model, kind, self.runtime, self.budget(device)?)
    }
    pub(super) fn flow_geometry<'a>(
        &self,
        pipeline: &'a serde_json::Value,
        stage: usize,
        grid_side: u32,
    ) -> Result<(&'a str, FlowSpec, crate::backend::PixalConditioningShape)> {
        let key = [
            "sparse_structure_flow_model",
            "shape_slat_flow_model_512",
            "shape_slat_flow_model_1024",
            "tex_slat_flow_model_1024",
        ][stage];
        let stem = pipeline["args"]["models"][key]
            .as_str()
            .context("flow component missing")?
            .strip_prefix("ckpts/")
            .context("flow checkpoint component path")?;
        ensure!(
            !stem.is_empty()
                && !stem.contains('/')
                && !stem.contains('\\')
                && stem.ends_with("_mv") == self.multiview,
            "invalid flow component variant"
        );
        let spec = FlowSpec::read(&self.model.join("ckpts"), stem)?;
        ensure!(
            spec.sparse() == (stage > 0) && spec.texture() == (stage == 3),
            "flow component stage mismatch"
        );
        let shape = crate::backend::PixalConditioningShape {
            image_side: if stage < 2 { 512 } else { 1024 },
            grid_side,
            naf_side: (stage > 0).then_some(if stage == 3 { 1024 } else { 512 }),
        };
        Ok((stem, spec, shape))
    }
    pub(super) fn following_peak(
        &self,
        pipeline: &serde_json::Value,
        rows: usize,
        grid_side: u32,
    ) -> Result<usize> {
        let mut peak = 0;
        for stage in [2, 3] {
            let (stem, spec, shape) = self.flow_geometry(pipeline, stage, grid_side)?;
            let conditioning = crate::backend::PixalConditioningRuntime::planned_bytes(
                self.dino,
                shape.naf_side.map(|_| self.naf),
                shape,
                rows,
            )?;
            let checkpoint = FlowCheckpoint::open(&self.model.join("ckpts"), stem)?;
            let sampler = if spec.texture() {
                "tex_slat_sampler"
            } else {
                "shape_slat_sampler"
            };
            let steps = usize::try_from(
                pipeline["args"][sampler]["params"]["steps"]
                    .as_u64()
                    .context("sampler steps missing")?,
            )?;
            let flow = Flow::<bf16>::planned_bytes(&checkpoint, rows, steps)?;
            let retained = rows
                .checked_mul(spec.out_channels * 4)
                .context("retained latent bytes overflow")?;
            peak = peak.max(
                conditioning
                    .max(flow)
                    .checked_add(retained)
                    .context("stage peak overflow")?,
            );
        }
        Ok(peak)
    }
    pub(super) fn flow_stage<F>(
        &self,
        device: &Device,
        pipeline: &serde_json::Value,
        stage: (usize, u32),
        coordinates: &[[i32; 3]],
        input: (&Rc<()>, Option<&CudaSlice<f32>>),
        observe: &mut F,
    ) -> Result<CudaSlice<f32>>
    where
        F: FnMut(usize, u32, &[[i32; 3]], &CudaSlice<f32>) -> Result<()>,
    {
        let (request, physical_shape) = input;
        let (stage, grid_side) = stage;
        let (stem, spec, shape) = self.flow_geometry(pipeline, stage, grid_side)?;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            device,
            &ops,
            self.runtime,
            Rc::new(Closure::new(false, "Pixal conditioning".into())),
        )?;
        let mut encoder = crate::backend::PixalConditioningRuntime::load(
            device,
            &mut blas,
            self.dino,
            shape.naf_side.map(|_| self.naf),
            shape,
            Some(coordinates),
            request,
        )?;
        for (index, view) in self.views.iter().enumerate() {
            if self.multiview {
                encoder.stage_view_rgba(&device.stream, view.rgba, view.dimensions, view.camera)?;
            } else {
                encoder.stage_rgba(&device.stream, view.rgba, view.dimensions, view.camera)?;
            }
            encoder.run_view(
                &device.stream,
                &blas,
                u32::try_from(index)?,
                u32::try_from(self.views.len())?,
            )?;
        }
        let projected = encoder.finish()?;
        drop(blas);
        let mut flow = Flow::open(
            device,
            &self.model.join("ckpts"),
            stem,
            self.runtime,
            (coordinates, grid_side),
            request,
            self.budget(device)?,
        )?;
        let cameras: Vec<_> = self.views.iter().map(|v| v.camera).collect();
        let mut positive = flow.conditioning_projected(&projected, &cameras)?;
        drop(projected);
        ensure!(
            physical_shape.is_some() == spec.texture(),
            "shape conditioning stage mismatch"
        );
        if let Some(shape) = physical_shape {
            flow.condition_shape_device(&mut positive, shape, coordinates)?;
        }
        let negative = if spec.texture() {
            None
        } else {
            Some(Conditioning {
                origin: flow.origin.clone(),
                identity: Rc::new(()),
                global: device.stream.alloc_zeros(positive.global.len())?,
                projected: device.stream.alloc_zeros(positive.projected.len())?,
                concat: None,
            })
        };
        let noise = self.noise[stage].gather(coordinates, spec.out_channels, !spec.sparse())?;
        let noise = device.stream.clone_htod(&noise)?;
        let mut output = flow.sample_device(noise, &positive, negative.as_ref())?;
        #[cfg(test)]
        let before_transform = device.stream.clone_dtoh(&output)?;
        if matches!(stage, 1 | 2) {
            let normalization = &pipeline["args"]["shape_slat_normalization"];
            let mean: Vec<f32> = serde_json::from_value(normalization["mean"].clone())?;
            let std: Vec<f32> = serde_json::from_value(normalization["std"].clone())?;
            ensure!(
                mean.len() == spec.out_channels && std.len() == spec.out_channels,
                "shape normalization channel count"
            );
            channel_transform(device, &flow.pixal_ops, &mut output, [&mean, &std], false)?;
            #[cfg(test)]
            transform_contract(device, &before_transform, &output, [&mean, &std])?;
        }
        #[cfg(test)]
        if stage == 0 || stage == 3 {
            ensure!(
                device.stream.clone_dtoh(&output)? == before_transform,
                "unchanged latent boundary differs"
            );
        }
        observe(stage, grid_side, coordinates, &output)?;
        Ok(output)
    }
}
