use super::*;

impl PixalDecoder {
    pub(super) fn linear16(
        &self,
        name: &str,
        input: &CudaSlice<f16>,
        output: &mut CudaSlice<f16>,
        shape: [usize; 3],
    ) -> Result<()> {
        let [rows, ci, co] = shape;
        let d = &self.device;
        let w = self
            .weights
            .half
            .get(&format!("{name}.weight"))
            .context("linear16 weight missing")?;
        let b = self
            .weights
            .half
            .get(&format!("{name}.bias"))
            .context("linear16 bias missing")?;
        self.k
            .bias(d, ptr(output, d), ptr(b, d), [rows, co], true, false)?;
        self.blas.linear_f16(
            matrix(ptr(w, d), co, ci)?,
            matrix(ptr(input, d), rows, ci)?,
            &mut TensorMut(matrix(ptr(output, d), rows, co)?),
            true,
        )
    }
    pub(super) fn linear32(
        &self,
        name: &str,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
        shape: [usize; 3],
    ) -> Result<()> {
        let [rows, ci, co] = shape;
        let d = &self.device;
        let w = self
            .weights
            .float
            .get(&format!("{name}.weight"))
            .context("linear32 weight missing")?;
        let b = self
            .weights
            .float
            .get(&format!("{name}.bias"))
            .context("linear32 bias missing")?;
        self.blas.linear_f32(
            matrix(ptr(w, d), co, ci)?,
            matrix(ptr(input, d), rows, ci)?,
            &mut TensorMut(matrix(ptr(output, d), rows, co)?),
        )?;
        self.k
            .bias(d, ptr(output, d), ptr(b, d), [rows, co], false, true)
    }
    pub(super) fn sparse_conv(
        &self,
        conv: &SparseConv,
        name: &str,
        input: &CudaSlice<f16>,
        output: &mut CudaSlice<f16>,
        ci: usize,
    ) -> Result<()> {
        let d = &self.device;
        let w = self
            .weights
            .half
            .get(&format!("{name}.weight"))
            .context("sparse conv weight missing")?;
        let b = self
            .weights
            .half
            .get(&format!("{name}.bias"))
            .context("sparse conv bias missing")?;
        conv.run(
            &self.blas,
            input,
            matrix(ptr(w, d), b.len(), 27 * ci)?,
            view(b, &d.stream, 0, [b.len() as u32], [1])?,
            output,
        )
    }
    pub(super) fn norm16(
        &self,
        name: Option<&str>,
        input: &CudaSlice<f16>,
        output: &CudaSlice<f16>,
        rows: usize,
        c: usize,
        eps: f32,
    ) -> Result<()> {
        self.k.norm(
            &self.device,
            [ptr(input, &self.device), ptr(output, &self.device)],
            [rows, c],
            self.weights.affine(&self.device, name)?,
            [false, false],
            eps,
        )
    }
    pub(super) fn next_blocks(
        &self,
        stage: usize,
        conv: &SparseConv,
        x: CudaSlice<f16>,
        c: usize,
        blocks: usize,
    ) -> Result<CudaSlice<f16>> {
        self.next_blocks_observed(stage, conv, x, c, blocks, |_, _| Ok(()))
    }
    pub(super) fn next_blocks_observed<F>(
        &self,
        stage: usize,
        conv: &SparseConv,
        x: CudaSlice<f16>,
        c: usize,
        blocks: usize,
        mut observe: F,
    ) -> Result<CudaSlice<f16>>
    where
        F: FnMut(usize, &CudaSlice<f16>) -> Result<()>,
    {
        let d = &self.device;
        let n = x.len() / c;
        let features = n.checked_mul(c).context("sparse features overflow")?;
        let additional = features
            .checked_mul(14)
            .context("sparse workspace overflow")?;
        d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            additional,
        )?;
        let mut a = d.stream.alloc_zeros::<f16>(features)?;
        let b = d.stream.alloc_zeros::<f16>(features)?;
        let mut wide = d.stream.alloc_zeros::<f16>(features * 4)?;
        for block in 0..blocks {
            let name = format!("blocks.{stage}.{block}");
            self.sparse_conv(conv, &format!("{name}.conv"), &x, &mut a, c)?;
            self.norm16(Some(&format!("{name}.norm")), &a, &b, n, c, 1e-6)?;
            self.linear16(&format!("{name}.mlp.0"), &b, &mut wide, [n, c, 4 * c])?;
            self.k.act(d, ptr(&wide, d), n, 4 * c, false)?;
            self.linear16(&format!("{name}.mlp.2"), &wide, &mut a, [n, 4 * c, c])?;
            self.k.add(d, &x, &a, &self.ones, [n, c])?;
            observe(block, &x)?;
        }
        Ok(x)
    }
    pub(super) fn c2s(
        &self,
        x: &CudaSlice<f16>,
        pairs: &CudaSlice<u32>,
        y: &CudaSlice<f16>,
        shape: [usize; 4],
        add: bool,
    ) -> Result<()> {
        let [parents, rows, ci, co] = shape;
        let launch = || unsafe {
            self.device
                .stream
                .launch_builder(&self.k.c2s)
                .arg(x)
                .arg(pairs)
                .arg(y)
                .arg(&(parents as u32))
                .arg(&(rows as u32))
                .arg(&(ci as u32))
                .arg(&(co as u32))
                .arg(&(add as i32))
                .launch(flat(rows * co))?;
            Ok(())
        };
        if add {
            run_fp16_fault(&self.k.vision_fault, &self.device.stream, launch)
        } else {
            launch()
        }
    }
    pub(super) fn up_stage(
        &self,
        stage: usize,
        sites: &SparseSites,
        x: CudaSlice<f16>,
        conv: SparseConv,
        guide: Option<&SubdivisionGuide<'_>>,
    ) -> Result<(SparseSites, CudaSlice<f16>, Vec<f32>, SparseConv)> {
        let c = 1024 >> stage;
        let co = c / 2;
        let n = sites.coordinates().len();
        let blocks = [4, 16, 8, 4][stage];
        if let Some(guide) = guide {
            guide.validate(sites.coordinates())?;
        }
        let d = &self.device;
        let available = d
            .workspace_budget(self.initial_free, self.initial_used, self.device_budget, 0)?
            .checked_add(conv.workspace_bytes())
            .context("released sparse workspace overflow")?;
        let capacity = subdivision_capacity(available, n, stage)?;
        let name = format!("blocks.{stage}.{blocks}");
        let live = n
            .checked_mul(c * 10 + 16)
            .context("C2S workspace overflow")?;
        d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            live,
        )?;
        let predicted = if matches!(self.kind, DecoderKind::Shape) {
            #[cfg(test)]
            self.subdivision_launches
                .set(self.subdivision_launches.get() + 1);
            let mut subdivision = d.stream.alloc_zeros::<f16>(n * 8)?;
            self.linear16(
                &format!("{name}.to_subdiv"),
                &x,
                &mut subdivision,
                [n, c, 8],
            )?;
            let predicted: Vec<f32> = d
                .stream
                .clone_dtoh(&subdivision)?
                .into_iter()
                .map(f16::to_f32)
                .collect();
            drop(subdivision);
            predicted
        } else {
            ensure!(guide.is_some(), "texture subdivision guide missing");
            Vec::new()
        };
        ensure!(
            predicted.iter().all(|x| x.is_finite()),
            "nonfinite subdivision logits"
        );
        let active: Vec<[bool; 8]> = guide
            .map_or(predicted.as_slice(), |g| g.logits)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|row| row.map(|x| x > 0.0))
            .collect();
        let (children, source) = sites
            .subdivide(&active, capacity)
            .with_context(|| format!("the room of the subdivision is {available} bytes"))?;
        let child_n = children.coordinates().len();
        #[cfg(test)]
        println!(
            "SPARSE_UP_STAGE stage={stage} parents={n} children={child_n} capacity={capacity} available={available}"
        );
        let normalized = d.stream.alloc_zeros::<f16>(n * c)?;
        self.norm16(Some(&format!("{name}.norm1")), &x, &normalized, n, c, 1e-6)?;
        self.k.act(d, ptr(&normalized, d), n, c, false)?;
        let mut expanded = d.stream.alloc_zeros::<f16>(n * 8 * co)?;
        self.sparse_conv(
            &conv,
            &format!("{name}.conv1"),
            &normalized,
            &mut expanded,
            c,
        )?;
        drop(conv);
        drop(normalized);
        let live = child_n
            .checked_mul(co * 2 + size_of::<[u32; 2]>())
            .context("C2S child workspace overflow")?;
        d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            live,
        )?;
        let pairs = d.stream.clone_htod(source.as_flattened())?;
        let child = d.stream.alloc_zeros::<f16>(child_n * co)?;
        self.c2s(&expanded, &pairs, &child, [n, child_n, co, co], false)?;
        drop(expanded);
        let normalized = d.stream.alloc_zeros::<f16>(child_n * co)?;
        self.norm16(None, &child, &normalized, child_n, co, 1e-6)?;
        drop(child);
        self.k.act(d, ptr(&normalized, d), child_n, co, false)?;
        let mut output = d.stream.alloc_zeros::<f16>(child_n * co)?;
        let additional = if stage + 1 == 4 {
            0
        } else {
            child_n
                .checked_mul(co * 14)
                .context("child workspace overflow")?
        };
        let budget = d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            additional,
        )?;
        let conv = SparseConv::new(d, &children, co, budget)?;
        self.sparse_conv(
            &conv,
            &format!("{name}.conv2"),
            &normalized,
            &mut output,
            co,
        )?;
        self.c2s(&x, &pairs, &output, [n, child_n, c / 8, co], true)?;
        Ok((children, output, predicted, conv))
    }
    #[cfg(test)]
    pub(super) fn sparse_decode<F>(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: &[f32],
        guides: &[SubdivisionGuide<'_>],
        observe: F,
    ) -> Result<(SparseSites, CudaSlice<f16>)>
    where
        F: FnMut([usize; 3], (&SparseSites, &[f32]), (&SparseSites, &CudaSlice<f16>)) -> Result<()>,
    {
        ensure!(
            latent.len() == coordinates.len() * 32 && latent.iter().all(|x| x.is_finite()),
            "invalid denormalized sparse latent"
        );
        self.device.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            latent
                .len()
                .checked_mul(size_of::<f32>())
                .context("latent bytes overflow")?,
        )?;
        let input = self.device.stream.clone_htod(latent)?;
        self.sparse_decode_rows(coordinates, input, guides, observe)
    }
    pub(super) fn sparse_decode_rows<F>(
        &self,
        coordinates: Vec<[i32; 4]>,
        input: CudaSlice<f32>,
        guides: &[SubdivisionGuide<'_>],
        mut observe: F,
    ) -> Result<(SparseSites, CudaSlice<f16>)>
    where
        F: FnMut([usize; 3], (&SparseSites, &[f32]), (&SparseSites, &CudaSlice<f16>)) -> Result<()>,
    {
        ensure!(
            matches!(self.kind, DecoderKind::Shape | DecoderKind::Texture),
            "sparse decoder required"
        );
        validate_guide_count(self.kind, guides.len())?;
        #[cfg(test)]
        self.decode_passes.set(self.decode_passes.get() + 1);
        let mut sites = SparseSites::new(coordinates)?;
        let n = sites.coordinates().len();
        ensure!(
            input.len() == n * 32,
            "invalid denormalized sparse latent extent"
        );
        let d = &self.device;
        wait_input(d, &input)?;
        let live = n
            .checked_mul(1024 * 6)
            .context("sparse input live bytes overflow")?;
        d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            live,
        )?;
        let mut float = d.stream.alloc_zeros::<f32>(n * 1024)?;
        self.linear32("from_latent", &input, &mut float, [n, 32, 1024])?;
        drop(input);
        let mut x = d.stream.alloc_zeros::<f16>(n * 1024)?;
        self.k
            .cast(d, [ptr(&float, d), ptr(&x, d)], n * 1024, false)?;
        drop(float);
        let additional = n
            .checked_mul(1024 * 14)
            .context("initial sparse workspace overflow")?;
        let budget = d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            additional,
        )?;
        let mut conv = SparseConv::new(d, &sites, 1024, budget)?;
        for stage in 0..4 {
            let parent_workspace = conv.workspace_bytes();
            x = self.next_blocks(stage, &conv, x, 1024 >> stage, [4, 16, 8, 4][stage])?;
            let (next, features, predicted, next_conv) =
                self.up_stage(stage, &sites, x, conv, guides.get(stage))?;
            observe(
                [stage, parent_workspace, next_conv.workspace_bytes()],
                (&sites, &predicted),
                (&next, &features),
            )?;
            sites = next;
            x = features;
            conv = next_conv;
        }
        Ok((sites, x))
    }
    /// Binds every subsequent F16 linear of this decoder to the reference
    /// library's algorithm pick (the heuristic first result).
    pub fn bind_reference_f16(&mut self) {
        self.blas.enable_f16_reference();
    }

    pub fn decode(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: &[f32],
        guides: &[SparseDecoderOutput],
    ) -> Result<(SparseDecoderOutput, Vec<SparseDecoderOutput>)> {
        ensure!(
            latent.len() == coordinates.len() * 32 && latent.iter().all(|x| x.is_finite()),
            "invalid denormalized sparse latent"
        );
        let input = self.device.stream.clone_htod(latent)?;
        self.decode_output(coordinates, input, guides)
    }
    pub fn decode_device(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: CudaSlice<f32>,
        guides: &[SparseDecoderOutput],
    ) -> Result<(SparseDecoderOutput, Vec<SparseDecoderOutput>)> {
        finite_copy(
            &self.device,
            &self.pixal_ops.copy_finite_f32,
            &latent,
            &latent,
        )?;
        self.decode_output(coordinates, latent, guides)
    }
    pub(super) fn decode_output(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: CudaSlice<f32>,
        guides: &[SparseDecoderOutput],
    ) -> Result<(SparseDecoderOutput, Vec<SparseDecoderOutput>)> {
        let (sites, output, generated) = self.decode_fields(coordinates, latent, guides)?;
        let features = self.device.stream.clone_dtoh(&output)?;
        ensure!(
            features.iter().all(|x| x.is_finite()),
            "nonfinite decoder output"
        );
        Ok((
            SparseDecoderOutput {
                coordinates: sites.coordinates().to_vec(),
                features,
                channels: output.len() / sites.coordinates().len(),
            },
            generated,
        ))
    }
    pub(super) fn decode_fields(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: CudaSlice<f32>,
        guides: &[SparseDecoderOutput],
    ) -> Result<(SparseSites, CudaSlice<f32>, Vec<SparseDecoderOutput>)> {
        ensure!(
            guides.iter().all(|g| g.channels == 8),
            "subdivision guide width mismatch"
        );
        ensure!(
            !matches!(self.kind, DecoderKind::Shape) || guides.is_empty(),
            "shape decoder predicts its own guides"
        );
        let borrowed: Vec<_> = guides
            .iter()
            .map(|g| SubdivisionGuide {
                coordinates: &g.coordinates,
                logits: &g.features,
            })
            .collect();
        let mut generated = Vec::new();
        let batch = begin_fp16_batch(
            self.device.info.arch.fp16_stored_half(),
            &self.device.stream,
        )?;
        let (sites, features) =
            self.sparse_decode_rows(coordinates, latent, &borrowed, |_, (parents, logits), _| {
                if matches!(self.kind, DecoderKind::Shape) {
                    generated.push(SparseDecoderOutput {
                        coordinates: parents.coordinates().to_vec(),
                        features: logits.to_vec(),
                        channels: 8,
                    });
                }
                Ok(())
            })?;
        let mut output = self.output_head(&sites, features)?;
        if matches!(self.kind, DecoderKind::Texture) {
            channel_transform(
                &self.device,
                &self.pixal_ops,
                &mut output,
                [&[0.5; 6], &[0.5; 6]],
                false,
            )?;
        }
        batch.finish()?;
        Ok((sites, output, generated))
    }
    pub fn shape_mesh_device(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: CudaSlice<f32>,
        resolution: u32,
    ) -> Result<(
        crate::numerics::sparse::SparseMesh,
        Vec<SparseDecoderOutput>,
    )> {
        ensure!(
            matches!(self.kind, DecoderKind::Shape),
            "shape decoder required for mesh"
        );
        finite_copy(
            &self.device,
            &self.pixal_ops.copy_finite_f32,
            &latent,
            &latent,
        )?;
        let (sites, fields, guides) = self.decode_fields(coordinates, latent, &[])?;
        let mesh = crate::backend::gpu::ops::sparse::dual_grid_mesh(
            &self.device,
            sites,
            fields,
            resolution,
            [self.initial_free, self.initial_used, self.device_budget],
        )?;
        Ok((mesh, guides))
    }
    pub fn cascade_coordinates_device(
        &self,
        coordinates: Vec<[i32; 4]>,
        latent: CudaSlice<f32>,
        requested_resolution: u32,
        token_limit: usize,
    ) -> Result<(u32, SparseSites)> {
        ensure!(
            matches!(self.kind, DecoderKind::Shape),
            "shape decoder required for cascade"
        );
        finite_copy(
            &self.device,
            &self.pixal_ops.copy_finite_f32,
            &latent,
            &latent,
        )?;
        let (sites, features) =
            self.sparse_decode_rows(coordinates, latent, &[], |_, _, _| Ok(()))?;
        drop(features);
        Self::cascade_grid(&sites, requested_resolution, token_limit)
    }
    pub(super) fn cascade_grid(
        sites: &SparseSites,
        requested_resolution: u32,
        token_limit: usize,
    ) -> Result<(u32, SparseSites)> {
        ensure!(
            matches!(requested_resolution, 1024 | 1536) && token_limit > 0,
            "invalid cascade resolution or token limit"
        );
        let mut resolution = requested_resolution;
        loop {
            let quantized = sites.round_unique(512, resolution / 16)?;
            if quantized.coordinates().len() < token_limit || resolution == 1024 {
                return Ok((resolution, quantized));
            }
            resolution -= 128;
        }
    }
    pub(super) fn output_head(
        &self,
        sites: &SparseSites,
        features: CudaSlice<f16>,
    ) -> Result<CudaSlice<f32>> {
        let d = &self.device;
        let rows = sites.coordinates().len();
        let channels = features.len() / rows;
        let output_channels = self
            .weights
            .float
            .get("output_layer.bias")
            .context("shape output bias missing")?
            .len();
        let bytes = rows
            .checked_mul(channels + output_channels)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .context("shape output workspace overflow")?;
        d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            bytes,
        )?;
        let normalized = d.stream.alloc_zeros::<f32>(rows * channels)?;
        self.k.norm(
            d,
            [ptr(&features, d), ptr(&normalized, d)],
            [rows, channels],
            [0, 0],
            [false, true],
            1e-5,
        )?;
        drop(features);
        let mut output = d.stream.alloc_zeros::<f32>(rows * output_channels)?;
        self.linear32(
            "output_layer",
            &normalized,
            &mut output,
            [rows, channels, output_channels],
        )?;
        drop(normalized);
        Ok(output)
    }
    pub(super) fn dense_conv(
        &self,
        name: &str,
        io: [u64; 2],
        shape: [usize; 3],
        half: bool,
    ) -> Result<()> {
        let [side, ci, co] = shape;
        ensure!(
            (2..=64).contains(&side) && ci > 0 && co > 0,
            "dense conv shape"
        );
        let n = side.checked_pow(3).context("dense conv side overflow")?;
        let weight_len = co
            .checked_mul(ci)
            .and_then(|len| len.checked_mul(27))
            .context("dense conv weight length")?;
        let d = &self.device;
        let (weight, bias) = if half {
            let w = self
                .weights
                .half
                .get(&format!("{name}.weight"))
                .context("dense F16 weight missing")?;
            let b = self
                .weights
                .half
                .get(&format!("{name}.bias"))
                .context("dense F16 bias missing")?;
            ensure!(
                w.len() == weight_len && b.len() == co,
                "dense F16 weight or bias length"
            );
            (ptr(w, d), ptr(b, d))
        } else {
            let w = self
                .weights
                .float
                .get(&format!("{name}.weight"))
                .context("dense F32 weight missing")?;
            let b = self
                .weights
                .float
                .get(&format!("{name}.bias"))
                .context("dense F32 bias missing")?;
            ensure!(
                w.len() == weight_len && b.len() == co,
                "dense F32 weight or bias length"
            );
            (ptr(w, d), ptr(b, d))
        };
        let config = structure_implicit_launch(side, co, half)?;
        let launch = || unsafe {
            d.stream
                .launch_builder(if half {
                    &self.k.implicit16
                } else {
                    &self.k.implicit32
                })
                .arg(&io[0])
                .arg(&weight)
                .arg(&io[1])
                .arg(&u32::try_from(side)?)
                .arg(&u32::try_from(ci)?)
                .arg(&u32::try_from(co)?)
                .launch(config)?;
            Ok(())
        };
        if half {
            run_fp16_fault(&self.k.conv3d_fault, &d.stream, launch)?;
        } else {
            launch()?;
        }
        self.k.bias(d, io[1], bias, [n, co], false, !half)?;
        Ok(())
    }
    pub(super) fn dense_residual(
        &self,
        name: &str,
        x: &CudaSlice<f16>,
        side: usize,
        c: usize,
    ) -> Result<()> {
        let d = &self.device;
        let rows = side.pow(3);
        let a = d.stream.alloc_zeros::<f16>(rows * c)?;
        let b = d.stream.alloc_zeros::<f16>(rows * c)?;
        self.norm16(Some(&format!("{name}.norm1")), x, &a, rows, c, 1e-5)?;
        self.k.act(d, ptr(&a, d), rows, c, false)?;
        self.dense_conv(
            &format!("{name}.conv1"),
            [ptr(&a, d), ptr(&b, d)],
            [side, c, c],
            true,
        )?;
        self.norm16(Some(&format!("{name}.norm2")), &b, &a, rows, c, 1e-5)?;
        self.k.act(d, ptr(&a, d), rows, c, false)?;
        self.dense_conv(
            &format!("{name}.conv2"),
            [ptr(&a, d), ptr(&b, d)],
            [side, c, c],
            true,
        )?;
        self.k.add(d, x, &b, &self.ones, [rows, c])
    }
    pub fn structure(&self, latent_chw: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            matches!(self.kind, DecoderKind::Structure),
            "structure decoder required"
        );
        ensure!(
            latent_chw.len() == 8 * 16usize.pow(3) && latent_chw.iter().all(|x| x.is_finite()),
            "structure latent must be finite [8,16,16,16]"
        );
        self.device.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            64usize.pow(3) * 32 * 8,
        )?;
        let rows = 16usize.pow(3);
        let input: Vec<f32> = (0..rows * 8)
            .map(|i| latent_chw[(i % 8) * rows + i / 8])
            .collect();
        let d = &self.device;
        let input = d.stream.clone_htod(&input)?;
        self.structure_rows(input)
    }
    pub fn structure_device(&self, latent_chw: CudaSlice<f32>) -> Result<Vec<f32>> {
        ensure!(
            matches!(self.kind, DecoderKind::Structure) && latent_chw.len() == 8 * 16usize.pow(3),
            "structure latent must be [8,16,16,16]"
        );
        let d = &self.device;
        finite_copy(d, &self.pixal_ops.copy_finite_f32, &latent_chw, &latent_chw)?;
        d.workspace_budget(
            self.initial_free,
            self.initial_used,
            self.device_budget,
            64usize.pow(3) * 32 * 8,
        )?;
        let rows = 16usize.pow(3);
        let input = d.stream.alloc_zeros::<f32>(latent_chw.len())?;
        let transpose = &self.pixal_ops.transpose_f32;
        unsafe {
            d.stream
                .launch_builder(transpose)
                .arg(&latent_chw)
                .arg(&input)
                .arg(&8i64)
                .arg(&(rows as i64))
                .launch(flat(input.len()))?;
        }
        drop(latent_chw);
        self.structure_rows(input)
    }
    pub(super) fn structure_rows(&self, input: CudaSlice<f32>) -> Result<Vec<f32>> {
        #[cfg(test)]
        self.decode_passes.set(self.decode_passes.get() + 1);
        let d = &self.device;
        let batch = begin_fp16_batch(d.info.arch.fp16_stored_half(), &d.stream)?;
        let rows = 16usize.pow(3);
        let float = d.stream.alloc_zeros::<f32>(rows * 512)?;
        self.dense_conv(
            "input_layer",
            [ptr(&input, d), ptr(&float, d)],
            [16, 8, 512],
            false,
        )?;
        drop(input);
        let mut x = d.stream.alloc_zeros::<f16>(rows * 512)?;
        self.k
            .cast(d, [ptr(&float, d), ptr(&x, d)], rows * 512, false)?;
        drop(float);
        for block in 0..2 {
            self.dense_residual(&format!("middle_block.{block}"), &x, 16, 512)?;
        }
        let mut side = 16usize;
        let mut c = 512;
        for block in 0..8 {
            if block == 2 || block == 5 {
                let co = c / 4;
                let expanded = d.stream.alloc_zeros::<f16>(side.pow(3) * co * 8)?;
                self.dense_conv(
                    &format!("blocks.{block}.conv"),
                    [ptr(&x, d), ptr(&expanded, d)],
                    [side, c, co * 8],
                    true,
                )?;
                drop(x);
                let next = d.stream.alloc_zeros::<f16>((side * 2).pow(3) * co)?;
                unsafe {
                    d.stream
                        .launch_builder(&self.k.shuffle)
                        .arg(&expanded)
                        .arg(&next)
                        .arg(&(side as u32))
                        .arg(&(co as u32))
                        .launch(flat(next.len()))?;
                }
                x = next;
                side *= 2;
                c = co;
            } else {
                self.dense_residual(&format!("blocks.{block}"), &x, side, c)?;
            }
        }
        let rows = side.pow(3);
        let float = d.stream.alloc_zeros::<f32>(rows * c)?;
        self.k
            .cast(d, [ptr(&x, d), ptr(&float, d)], rows * c, true)?;
        drop(x);
        let normalized = d.stream.alloc_zeros::<f32>(rows * c)?;
        self.k.norm(
            d,
            [ptr(&float, d), ptr(&normalized, d)],
            [rows, c],
            self.weights.affine(d, Some("out_layer.0"))?,
            [true, true],
            1e-5,
        )?;
        drop(float);
        self.k.act(d, ptr(&normalized, d), rows, c, true)?;
        let logits = d.stream.alloc_zeros::<f32>(rows)?;
        self.dense_conv(
            "out_layer.2",
            [ptr(&normalized, d), ptr(&logits, d)],
            [side, c, 1],
            false,
        )?;
        batch.finish()?;
        let logits = d.stream.clone_dtoh(&logits)?;
        ensure!(
            logits.iter().all(|x| x.is_finite()),
            "nonfinite structure logits"
        );
        Ok(logits)
    }
    pub fn structure_sites(logits: &[f32], side: usize, target: usize) -> Result<SparseSites> {
        ensure!(
            side > 0
                && target > 0
                && side.is_multiple_of(target)
                && side.checked_pow(3) == Some(logits.len())
                && logits.iter().all(|x| x.is_finite()),
            "invalid occupancy grid"
        );
        let factor = side / target;
        let mut points = Vec::new();
        for x in 0..target {
            for y in 0..target {
                for z in 0..target {
                    let mut occupied = false;
                    for dx in 0..factor {
                        for dy in 0..factor {
                            for dz in 0..factor {
                                occupied |= logits[((x * factor + dx) * side + y * factor + dy)
                                    * side
                                    + z * factor
                                    + dz]
                                    > 0.0;
                            }
                        }
                    }
                    if occupied {
                        points.push([0, i32::try_from(x)?, i32::try_from(y)?, i32::try_from(z)?]);
                    }
                }
            }
        }
        SparseSites::new(points)
    }
}

/// The children a subdivision of `parents` sites adds within `room` bytes at `stage`: the largest count whose
/// peaks stand in the room. A parent has `c = 1024 >> stage` channels and a child `co = c / 2`. Before a child
/// exists the rows of the parents take 12·c + 16 bytes a parent. The expanded rows of the parents then stand
/// beside 2·co + 8 bytes a child, and the features of the parents beside 4·co + 152 bytes a child. Before a
/// next stage, its first peak takes 12·co + 124 bytes a child.
pub(super) fn subdivision_capacity(room: usize, parents: usize, stage: usize) -> Result<usize> {
    let c = 1024 >> stage;
    let co = c / 2;
    let fits = |fixed: usize, child: usize| room.saturating_sub(fixed) / child;
    let rows = parents
        .checked_mul(12 * c + 16)
        .context("C2S workspace overflow")?;
    ensure!(
        rows <= room,
        "subdivision of {parents} sites needs {rows} bytes for the rows of the parents above a room of {room}"
    );
    let capacity = fits(parents * 10 * c, 2 * co + 8).min(fits(parents * 2 * c, 4 * co + 152));
    Ok(if stage < 3 {
        capacity.min(fits(0, 12 * co + 124))
    } else {
        capacity
    })
}
