use super::*;

pub(super) struct ProducerBias {
    pub(super) kernels: [CudaFunction; 4],
    pub(super) grids: [crate::backend::gpu::LaunchConfig; 4],
    pub(super) rows: u32,
    pub(super) width: u32,
    pub(super) output_widths: [u32; 4],
    q38_fault: Fp16Fault,
}

impl ProducerBias {
    pub(super) fn new(d: &Device, rows: usize, width: usize) -> Result<Self> {
        ensure!(
            rows > 0 && width == 2112,
            "F16 producer bias requires P>0,H2112"
        );
        ensure!(
            rows <= i32::MAX as usize,
            "F16 producer bias row count exceeds GEMM limit"
        );
        let rows = u32::try_from(rows)?;
        let width = u32::try_from(width)?;
        let output_widths = [3 * width, width, 4 * width, width];
        let grids = output_widths.map(|output| {
            let bias_blocks = (u64::from(rows) * u64::from(output))
                .div_ceil(256)
                .min(65535);
            grid(u64::from(rows).max(bias_blocks) as usize, 256)
        });
        let mut grids = grids;
        grids[3] = grid(
            (u64::from(rows) * u64::from(4 * width))
                .div_ceil(256)
                .min(65535) as usize,
            256,
        );
        let module = cubin::module(&d.ctx, "q38_common")?;
        Ok(Self {
            kernels: [
                module.load_function("layer_norm_modulate_bias_f16")?,
                module.load_function("gated_add_layer_norm_bias_f16")?,
                module.load_function("residual_layer_norm_modulate_bias_f16")?,
                module.load_function("gelu_bias_fill_f16")?,
            ],
            grids,
            rows,
            width,
            output_widths,
            q38_fault: fp16_fault(&d.ctx, &module, "Pixal3D producer bias")?,
        })
    }

    pub(super) fn row(
        &self,
        d: &Device,
        inputs: [u64; 5],
        outputs: [u64; 3],
        site: usize,
    ) -> Result<()> {
        ensure!(site < 3, "F16 producer bias row site invalid");
        let [hidden, projected, modulation, weight, bias] = inputs;
        let [normalized, output, output_bias] = outputs;
        run_fp16_fault(&self.q38_fault, &d.stream, || unsafe {
            d.stream
                .launch_builder(&self.kernels[site])
                .arg(&hidden)
                .arg(&projected)
                .arg(&modulation)
                .arg(&weight)
                .arg(&bias)
                .arg(&normalized)
                .arg(&self.rows)
                .arg(&self.width)
                .arg(&1e-6f32)
                .arg(&output)
                .arg(&output_bias)
                .arg(&self.output_widths[site])
                .launch(self.grids[site])?;
            Ok(())
        })
    }

    pub(super) fn gelu(&self, d: &Device, values: u64, output: u64, bias: u64) -> Result<()> {
        run_fp16_fault(&self.q38_fault, &d.stream, || unsafe {
            d.stream
                .launch_builder(&self.kernels[3])
                .arg(&values)
                .arg(&output)
                .arg(&bias)
                .arg(&self.rows)
                .arg(&(4 * self.width))
                .arg(&self.width)
                .launch(self.grids[3])?;
            Ok(())
        })
    }
}

pub(crate) struct Kernels {
    pub(crate) half: bool,
    pub(crate) heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) norm: CudaFunction,
    pub(crate) norm_f32: CudaFunction,
    pub(super) norm_silu: Option<[CudaFunction; 2]>,
    #[cfg(test)]
    pub(super) norm_silu_reference: bool,
    #[cfg(test)]
    pub(super) norm_silu_separate: Option<[CudaFunction; 2]>,
    pub(crate) l2: CudaFunction,
    pub(crate) unpack: CudaFunction,
    pub(super) qkv_prepare: Option<CudaFunction>,
    #[cfg(test)]
    pub(super) qkv_reference: bool,
    pub(super) row_norm: Option<[CudaFunction; 3]>,
    #[cfg(test)]
    pub(super) row_norm_reference: bool,
    pub(super) producer_bias: Option<ProducerBias>,
    #[cfg(test)]
    pub(super) bias_reference: bool,
    pub(crate) unpack_cross: CudaFunction,
    #[cfg(test)]
    pub(super) context_chains: std::cell::Cell<usize>,
    pub(crate) rope: CudaFunction,
    pub(crate) rope_hm: CudaFunction,
    pub(crate) phases: CudaFunction,
    pub(crate) modulate: CudaFunction,
    pub(crate) gated: CudaFunction,
    pub(crate) add_mod: CudaFunction,
    pub(crate) residual: CudaFunction,
    pub(crate) cast: CudaFunction,
    pub(crate) upcast: CudaFunction,
    pub(crate) bias: CudaFunction,
    pub(crate) silu: CudaFunction,
    pub(crate) sinusoid: CudaFunction,
    pub(crate) gelu: CudaFunction,
    pub(crate) transpose: CudaFunction,
    pub(crate) concat: CudaFunction,
    pub(crate) q38_fault: Fp16Fault,
    pub(crate) norm_fault: Fp16Fault,
    pub(crate) rope_fault: Fp16Fault,
    pub(crate) modulate_fault: Fp16Fault,
    pub(crate) vision_fault: Fp16Fault,
}
pub(super) enum CrossAttention {
    F32(F32Attention),
    F16(Flash),
}

pub(super) struct ResidualIo {
    pub(super) rows: usize,
    pub(super) input_width: usize,
    pub(super) output_width: usize,
    pub(super) norm: [u64; 2],
    pub(super) conv: [SparseConv; 2],
    pub(super) conv_weights: [(Tensor<f16, 2>, Tensor<f16, 1>); 2],
    pub(super) embedding: Linear<f16>,
    pub(super) linear: Linear<f16>,
    pub(super) skip: Option<Linear<f16>>,
    pub(super) normalized: CudaSlice<f16>,
    pub(super) first: CudaSlice<f16>,
    pub(super) second: CudaSlice<f16>,
    pub(super) result: CudaSlice<f16>,
    pub(super) residual: CudaSlice<f16>,
    pub(super) parameters: CudaSlice<f16>,
    pub(super) silu: CudaFunction,
    vision_fault: Fp16Fault,
}
impl ResidualIo {
    pub(super) fn new(
        d: &Device,
        sites: &SparseSites,
        weights: (&FlowWeights<f16>, &FlowWeights<f32>),
        name: &str,
        widths: [usize; 3],
        columns: Rc<CudaSlice<f16>>,
    ) -> Result<Self> {
        let [input, output, embedding] = widths;
        let hidden = output / 2;
        let rows = sites.coordinates().len();
        let (half, float) = weights;
        let bind = |suffix: &str, out, input| {
            Linear::bind(half, d, &format!("{name}.{suffix}"), [out, input])
        };
        let conv_weight = |suffix: &str, channels| -> Result<_> {
            let p = format!("{name}.{suffix}.conv");
            Ok((
                dense(
                    &half[&format!("{p}.weight")],
                    d,
                    [hidden as u32, (27 * channels) as u32],
                )?,
                dense(&half[&format!("{p}.bias")], d, [hidden as u32])?,
            ))
        };
        let vision = cubin::module(&d.ctx, "vision_ops")?;
        let vision_fault = fp16_fault(&d.ctx, &vision, "Hi3D residual IO")?;
        Ok(Self {
            rows,
            input_width: input,
            output_width: output,
            norm: [
                ptr(&float[&format!("{name}.norm1.weight")], d),
                ptr(&float[&format!("{name}.norm1.bias")], d),
            ],
            conv: [
                SparseConv::shared(d, sites, input, columns.clone())?,
                SparseConv::shared(d, sites, hidden, columns)?,
            ],
            conv_weights: [conv_weight("conv1", input)?, conv_weight("conv2", hidden)?],
            embedding: bind("emb_layers.1", 2 * hidden, embedding)?,
            linear: bind("linear", output, hidden)?,
            skip: if input == output {
                None
            } else {
                Some(bind("skip_connection", output, input)?)
            },
            normalized: d.stream.alloc_zeros(rows * input)?,
            first: d.stream.alloc_zeros(rows * hidden)?,
            second: d.stream.alloc_zeros(rows * hidden)?,
            result: d.stream.alloc_zeros(rows * output)?,
            residual: d
                .stream
                .alloc_zeros(if input == output { 0 } else { rows * output })?,
            parameters: d.stream.alloc_zeros(2 * hidden)?,
            silu: vision.load_function("vision_silu_f16")?,
            vision_fault,
        })
    }
    pub(super) fn run(
        &mut self,
        d: &Device,
        blas: &Blas,
        k: &Kernels,
        input: &CudaSlice<f16>,
        embedding: u64,
    ) -> Result<()> {
        let hidden = self.output_width / 2;
        let activate = |x: u64, out: u64, count: usize| -> Result<()> {
            run_fp16_fault(&self.vision_fault, &d.stream, || unsafe {
                d.stream
                    .launch_builder(&self.silu)
                    .arg(&x)
                    .arg(&out)
                    .arg(&u32::try_from(count)?)
                    .launch(flat(count))?;
                Ok(())
            })
        };
        self.embedding
            .run(blas, 1, embedding, ptr(&self.parameters, d))?;
        k.norm_silu(
            d,
            ptr(input, d),
            ptr(&self.normalized, d),
            [self.rows, self.input_width],
            self.norm,
            0,
        )?;
        self.conv[0].run(
            blas,
            &self.normalized,
            self.conv_weights[0].0,
            self.conv_weights[0].1,
            &mut self.first,
        )?;
        k.norm_silu(
            d,
            ptr(&self.first, d),
            ptr(&self.first, d),
            [self.rows, hidden],
            [0, 0],
            ptr(&self.parameters, d),
        )?;
        self.conv[1].run(
            blas,
            &self.first,
            self.conv_weights[1].0,
            self.conv_weights[1].1,
            &mut self.second,
        )?;
        activate(
            ptr(&self.second, d),
            ptr(&self.second, d),
            self.second.len(),
        )?;
        self.linear
            .run(blas, self.rows, ptr(&self.second, d), ptr(&self.result, d))?;
        if let Some(skip) = self.skip {
            skip.run(blas, self.rows, ptr(input, d), ptr(&self.residual, d))?;
            k.residual(
                d,
                ptr(&self.result, d),
                ptr(&self.residual, d),
                self.result.len(),
            )?;
        } else {
            k.residual(d, ptr(&self.result, d), ptr(input, d), self.result.len())?;
        }
        Ok(())
    }
}

pub(super) struct SparseFlowIo {
    pub(super) rows: usize,
    pub(super) inverse: CudaSlice<u32>,
    pub(super) offsets: CudaSlice<u32>,
    pub(super) children: CudaSlice<u32>,
    pub(super) blocks: [ResidualIo; 4],
    pub(super) projected: CudaSlice<f32>,
    pub(super) input: CudaSlice<f16>,
    pub(super) pooled: CudaSlice<f16>,
    #[cfg(test)]
    pub(super) concat: CudaSlice<f16>,
    pub(super) expanded: CudaSlice<f16>,
    pub(super) last_concat: CudaSlice<f16>,
    #[cfg(test)]
    pub(super) normalized: CudaSlice<f16>,
    pub(super) output_float: CudaSlice<f32>,
    pub(super) embedding: CudaSlice<f16>,
    pub(super) pool: CudaFunction,
    pub(super) index: CudaFunction,
    pub(super) concatenate: CudaFunction,
    pub(super) preparation: [CudaFunction; 2],
    #[cfg(test)]
    pub(super) preparation_reference: bool,
    pub(super) silu: CudaFunction,
    vision_fault: Fp16Fault,
    q38_fault: Fp16Fault,
}
impl SparseFlowIo {
    pub(super) fn gather_partition(shape: [usize; 4], budget: usize) -> Result<[usize; 8]> {
        let [rows, parents, hidden, channels] = shape;
        let width = hidden
            .max(channels)
            .checked_mul(2)
            .context("sparse gather width overflow")?;
        ensure!(
            rows > 0
                && parents > 0
                && hidden >= 2
                && channels >= 2
                && width <= i32::MAX as usize / 27,
            "invalid sparse gather geometry"
        );
        let full = rows
            .checked_mul(27 * width)
            .context("shared sparse gather extent overflow")?;
        let elements = full.min(budget / size_of::<f16>());
        let shapes = [
            (rows, channels),
            (rows, channels / 2),
            (parents, channels),
            (parents, hidden / 2),
            (rows, 2 * hidden),
            (rows, channels / 2),
            (rows, 2 * channels),
            (rows, channels / 2),
        ];
        let mut partition = [0; 8];
        for ((rows, channels), tile) in shapes.into_iter().zip(&mut partition) {
            *tile = SparseConv::tile_rows(rows, channels, elements)?;
        }
        Ok(partition)
    }
    pub(super) fn context_cache_fits(
        shape: [usize; 4],
        budget: usize,
        growth: usize,
    ) -> Result<bool> {
        let baseline = Self::gather_partition(shape, budget)?;
        ensure!(
            baseline.iter().all(|&rows| rows > 0),
            "sparse gather cannot fit one row"
        );
        let Some(remaining) = budget.checked_sub(growth) else {
            return Ok(false);
        };
        Ok(Self::gather_partition(shape, remaining)? == baseline)
    }
    pub(super) fn new(
        d: &Device,
        sites: &SparseSites,
        parent: &SparseSites,
        inverse: &[u32],
        weights: (&FlowWeights<f16>, &FlowWeights<f32>),
        budget: usize,
    ) -> Result<Self> {
        let h = weights.1["t_embedder.mlp.2.bias"].len();
        let c = weights.1["input_layer.bias"].len();
        let rows = sites.coordinates().len();
        let parents = parent.coordinates().len();
        ensure!(inverse.len() == rows, "invalid sparse IO inverse map");
        let mut lists = vec![Vec::new(); parents];
        for (child, &p) in inverse.iter().enumerate() {
            lists
                .get_mut(p as usize)
                .context("invalid sparse IO inverse parent")?
                .push(child as u32);
        }
        let mut offsets = vec![0u32];
        let mut children = Vec::with_capacity(rows);
        for list in lists {
            children.extend(list);
            offsets.push(children.len() as u32);
        }
        let full = rows
            .checked_mul(27 * (2 * h).max(2 * c))
            .context("shared sparse gather extent overflow")?;
        let columns = Rc::new(
            d.stream
                .alloc_zeros::<f16>(full.min(budget / size_of::<f16>()))?,
        );
        let v = cubin::module(&d.ctx, "vision_ops")?;
        let q = cubin::module(&d.ctx, "q38_common")?;
        Ok(Self {
            rows,
            inverse: d.stream.clone_htod(inverse)?,
            offsets: d.stream.clone_htod(&offsets)?,
            children: d.stream.clone_htod(&children)?,
            blocks: [
                ResidualIo::new(
                    d,
                    sites,
                    weights,
                    "input_blocks.0",
                    [c, c, h],
                    columns.clone(),
                )?,
                ResidualIo::new(
                    d,
                    parent,
                    weights,
                    "input_blocks.1",
                    [c, h, h],
                    columns.clone(),
                )?,
                ResidualIo::new(
                    d,
                    sites,
                    weights,
                    "out_blocks.0",
                    [(2 * h), c, h],
                    columns.clone(),
                )?,
                ResidualIo::new(
                    d,
                    sites,
                    weights,
                    "out_blocks.1",
                    [(2 * c), c, h],
                    columns.clone(),
                )?,
            ],
            projected: d.stream.alloc_zeros(rows * c)?,
            input: d.stream.alloc_zeros(rows * c)?,
            pooled: d.stream.alloc_zeros(parents * c)?,
            #[cfg(test)]
            concat: d.stream.alloc_zeros(parents * (2 * h))?,
            expanded: d.stream.alloc_zeros(rows * (2 * h))?,
            last_concat: d.stream.alloc_zeros(rows * (2 * c))?,
            #[cfg(test)]
            normalized: d.stream.alloc_zeros(rows * c)?,
            output_float: d.stream.alloc_zeros(rows * c)?,
            embedding: d.stream.alloc_zeros(h)?,
            pool: v.load_function("sparse_mean_seeded_f16")?,
            index: v.load_function("sparse_index_rows_f16")?,
            concatenate: v.load_function("concat_rows_f16")?,
            preparation: [
                v.load_function("indexed_concat_rows_f16")?,
                q.load_function("layer_norm_f16_round_to_f32")?,
            ],
            #[cfg(test)]
            preparation_reference: false,
            silu: v.load_function("vision_silu_f16")?,
            vision_fault: fp16_fault(&d.ctx, &v, "pixal3d sparse flow")?,
            q38_fault: fp16_fault(&d.ctx, &q, "pixal3d sparse flow norm")?,
        })
    }
    pub(super) fn copy(
        &self,
        d: &Device,
        input: u64,
        index: u64,
        output: u64,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        unsafe {
            d.stream
                .launch_builder(&self.index)
                .arg(&input)
                .arg(&index)
                .arg(&output)
                .arg(&(rows as u32))
                .arg(&(width as u32))
                .launch(flat(rows * width))?;
        }
        Ok(())
    }
    pub(super) fn concat(
        &self,
        d: &Device,
        input: u64,
        skip: u64,
        output: u64,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        unsafe {
            d.stream
                .launch_builder(&self.concatenate)
                .arg(&input)
                .arg(&skip)
                .arg(&output)
                .arg(&(rows as u32))
                .arg(&(width as u32))
                .arg(&(width as u32))
                .launch(flat(rows * width * 2))?;
        }
        Ok(())
    }
    pub(super) fn encode(
        &mut self,
        d: &Device,
        blas: &Blas,
        k: &Kernels,
        input: Linear<f32>,
        buffers: [u64; 3],
    ) -> Result<()> {
        let [values, embedding, hidden] = buffers;
        let c = self.blocks[0].output_width;
        let h = self.blocks[1].output_width;
        run_linear_f32(
            d,
            blas,
            k,
            input,
            self.rows,
            [values, ptr(&self.projected, d)],
            false,
        )?;
        k.cast(
            d,
            ptr(&self.projected, d),
            ptr(&self.input, d),
            self.input.len(),
        )?;
        run_fp16_fault(&self.vision_fault, &d.stream, || {
            unsafe {
                d.stream
                    .launch_builder(&self.silu)
                    .arg(&embedding)
                    .arg(&self.embedding)
                    .arg(&(h as u32))
                    .launch(flat(h))?;
            }
            Ok(())
        })?;
        self.blocks[0].run(d, blas, k, &self.input, ptr(&self.embedding, d))?;
        run_fp16_fault(&self.vision_fault, &d.stream, || {
            unsafe {
                d.stream
                    .launch_builder(&self.pool)
                    .arg(&self.blocks[0].result)
                    .arg(&self.offsets)
                    .arg(&self.children)
                    .arg(&self.pooled)
                    .arg(&((self.offsets.len() - 1) as u32))
                    .arg(&(c as u32))
                    .launch(flat(self.pooled.len()))?;
            }
            Ok(())
        })?;
        self.blocks[1].run(d, blas, k, &self.pooled, ptr(&self.embedding, d))?;
        self.copy(
            d,
            ptr(&self.blocks[1].result, d),
            0,
            hidden,
            self.offsets.len() - 1,
            h,
        )
    }
    pub(super) fn decode(
        &mut self,
        d: &Device,
        blas: &Blas,
        k: &Kernels,
        output: Linear<f32>,
        hidden: u64,
        values: u64,
    ) -> Result<()> {
        let c = self.blocks[3].output_width;
        self.expand(d, hidden)?;
        self.blocks[2].run(d, blas, k, &self.expanded, ptr(&self.embedding, d))?;
        self.concat(
            d,
            ptr(&self.blocks[2].result, d),
            ptr(&self.blocks[0].result, d),
            ptr(&self.last_concat, d),
            self.rows,
            c,
        )?;
        self.blocks[3].run(d, blas, k, &self.last_concat, ptr(&self.embedding, d))?;
        self.normalize(d, k)?;
        run_linear_f32(
            d,
            blas,
            k,
            output,
            self.rows,
            [ptr(&self.output_float, d), values],
            false,
        )
    }
    pub(super) fn expand(&self, d: &Device, hidden: u64) -> Result<()> {
        let width = self.blocks[1].output_width;
        let parents = self.offsets.len() - 1;
        #[cfg(test)]
        if self.preparation_reference {
            self.concat(
                d,
                hidden,
                ptr(&self.blocks[1].result, d),
                ptr(&self.concat, d),
                parents,
                width,
            )?;
            return self.copy(
                d,
                ptr(&self.concat, d),
                ptr(&self.inverse, d),
                ptr(&self.expanded, d),
                self.rows,
                2 * width,
            );
        }
        unsafe {
            d.stream
                .launch_builder(&self.preparation[0])
                .arg(&hidden)
                .arg(&self.blocks[1].result)
                .arg(&self.inverse)
                .arg(&self.expanded)
                .arg(&u32::try_from(self.rows)?)
                .arg(&u32::try_from(parents)?)
                .arg(&u32::try_from(width)?)
                .arg(&u32::try_from(width)?)
                .launch(flat(self.expanded.len()))?;
        }
        Ok(())
    }
    pub(super) fn normalize(&self, d: &Device, _k: &Kernels) -> Result<()> {
        let width = self.blocks[3].output_width;
        #[cfg(test)]
        if self.preparation_reference {
            _k.norm(
                d,
                ptr(&self.blocks[3].result, d),
                ptr(&self.normalized, d),
                [self.rows, width],
                [0, 0],
                (1e-5, false),
            )?;
            return _k.upcast(
                d,
                ptr(&self.normalized, d),
                ptr(&self.output_float, d),
                self.normalized.len(),
            );
        }
        run_fp16_fault(&self.q38_fault, &d.stream, || unsafe {
            d.stream
                .launch_builder(&self.preparation[1])
                .arg(&self.blocks[3].result)
                .arg(&self.output_float)
                .arg(&u32::try_from(self.rows)?)
                .arg(&u32::try_from(width)?)
                .arg(&1e-5f32)
                .launch(grid(self.rows, 256))?;
            Ok(())
        })
    }
}
impl Kernels {
    pub(crate) fn load<T: FlowElement>(d: &Device, spec: &FlowSpec) -> Result<Self> {
        let fp16_store = d.info.arch.fp16_stored_half();
        let q = cubin::module(&d.ctx, "q38_common")?;
        let n = cubin::module(&d.ctx, "norm")?;
        let r = cubin::module(&d.ctx, "rope")?;
        let m = cubin::module(&d.ctx, "modulate")?;
        let v = cubin::module(&d.ctx, "vision_ops")?;
        Ok(Self {
            half: T::HALF,
            heads: spec.num_heads,
            head_dim: spec.model_channels / spec.num_heads,
            norm: q.load_function(if T::HALF {
                "q38_layer_norm_f16_fma"
            } else if fp16_store {
                "q38_layer_norm_f16"
            } else {
                "q38_layer_norm_bf16_affine_f32"
            })?,
            norm_f32: q.load_function("q38_layer_norm_f32")?,
            norm_silu: if T::HALF {
                Some([
                    q.load_function("layer_norm_silu_f16")?,
                    q.load_function("layer_norm_modulate_silu_f16")?,
                ])
            } else {
                None
            },
            #[cfg(test)]
            norm_silu_reference: false,
            #[cfg(test)]
            norm_silu_separate: if T::HALF {
                Some([
                    v.load_function("vision_silu_f16")?,
                    m.load_function("row_modulate_f16")?,
                ])
            } else {
                None
            },
            l2: n.load_function(if T::HALF {
                "l2_norm_scale_f16"
            } else {
                "l2_norm_scale_bf16"
            })?,
            unpack: v.load_function(if T::HALF {
                "qkv_unpack_hm_f16"
            } else {
                "qkv_unpack_hm_bf16"
            })?,
            qkv_prepare: if T::HALF {
                Some(n.load_function("qkv_rope_l2_d96_f16")?)
            } else {
                None
            },
            #[cfg(test)]
            qkv_reference: false,
            row_norm: if T::HALF {
                Some([
                    q.load_function("layer_norm_modulate_f16")?,
                    q.load_function("gated_add_layer_norm_f16")?,
                    q.load_function("residual_layer_norm_modulate_f16")?,
                ])
            } else {
                None
            },
            #[cfg(test)]
            row_norm_reference: false,
            producer_bias: None,
            #[cfg(test)]
            bias_reference: false,
            unpack_cross: v.load_function(if T::HALF {
                "kv_unpack_head_major_f16"
            } else {
                "qkv_unpack_hm_bf16"
            })?,
            #[cfg(test)]
            context_chains: std::cell::Cell::new(0),
            rope: r.load_function(if T::HALF {
                "rope_pair_tail_f16"
            } else {
                "rope_pair_tail_rn"
            })?,
            rope_hm: r.load_function("rope_pair_tail_hm")?,
            phases: r.load_function("rope_pair_rows_3d_direct")?,
            modulate: m.load_function(if T::HALF {
                "row_modulate_f16_f32"
            } else {
                "row_modulate"
            })?,
            gated: m.load_function(if T::HALF {
                "row_gated_add_f16_f32"
            } else {
                "row_gated_add"
            })?,
            add_mod: m.load_function(if T::HALF {
                "add_row_f16_f32"
            } else {
                "add_row_bf16_f32"
            })?,
            residual: n.load_function(if T::HALF { "residual_f16" } else { "residual" })?,
            cast: v.load_function(if T::HALF {
                "vision_downcast_f32_to_f16"
            } else {
                "vision_affine_cast_bf16"
            })?,
            upcast: v.load_function(if T::HALF {
                "vision_upcast_f16_to_f32"
            } else {
                "vision_upcast_f32"
            })?,
            bias: v.load_function("vision_bias_f32")?,
            silu: v.load_function("vision_add_row_silu_f32")?,
            sinusoid: v.load_function("sinusoidal_embed_f32")?,
            gelu: q.load_function(if T::HALF || fp16_store {
                "q38_gelu_f16"
            } else {
                "q38_gelu"
            })?,
            transpose: q.load_function("transpose_f32")?,
            concat: q.load_function("concat_rows_f32")?,
            q38_fault: fp16_fault(&d.ctx, &q, "Pixal3D q38_common")?,
            norm_fault: fp16_fault(&d.ctx, &n, "Pixal3D norm")?,
            rope_fault: fp16_fault(&d.ctx, &r, "Pixal3D rope")?,
            modulate_fault: fp16_fault(&d.ctx, &m, "Pixal3D modulate")?,
            vision_fault: fp16_fault(&d.ctx, &v, "Pixal3D vision_ops")?,
        })
    }
    pub(super) fn prepare_qkv(
        &self,
        d: &Device,
        inputs: [u64; 4],
        outputs: [u64; 3],
        rows: usize,
    ) -> Result<()> {
        ensure!(
            self.half && self.head_dim == 96,
            "F16 QKV preparation requires D96"
        );
        let [packed, rotary, q_gamma, k_gamma] = inputs;
        let [q, k, v] = outputs;
        let count = rows
            .checked_mul(self.heads)
            .context("QKV head count overflow")?;
        let rows = i32::try_from(rows)?;
        let heads = i32::try_from(self.heads)?;
        i32::try_from(count)?;
        let kernel = self
            .qkv_prepare
            .as_ref()
            .context("F16 QKV preparation missing")?;
        run_fp16_fault(&self.norm_fault, &d.stream, || unsafe {
            d.stream
                .launch_builder(kernel)
                .arg(&packed)
                .arg(&rotary)
                .arg(&q_gamma)
                .arg(&k_gamma)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&rows)
                .arg(&heads)
                .arg(&(96f32).sqrt())
                .arg(&1e-12f32)
                .launch(grid(count.div_ceil(4), 128))?;
            Ok(())
        })
    }
    pub(super) fn prepare_qkv_separate(
        &self,
        d: &Device,
        inputs: [u64; 4],
        outputs: [u64; 4],
        rows: usize,
    ) -> Result<()> {
        let [packed, rotary, q_gamma, k_gamma] = inputs;
        let [q, key, kn, value] = outputs;
        self.unpack(d, packed, [q, key, value], rows, 3)?;
        if self.half {
            for data in [q, key] {
                run_fp16_fault(&self.rope_fault, &d.stream, || unsafe {
                    d.stream
                        .launch_builder(&self.rope)
                        .arg(&data)
                        .arg(&rotary)
                        .arg(&(rows as i32))
                        .arg(&(self.heads as i32))
                        .arg(&(self.head_dim as i32))
                        .arg(&(self.head_dim as i32))
                        .arg(&1i32)
                        .launch(flat(rows * self.heads * self.head_dim / 2))?;
                    Ok(())
                })?;
            }
        }
        self.l2(d, q, q, q_gamma, rows, false)?;
        self.l2(d, key, kn, k_gamma, rows, true)
    }
    pub(super) fn prepare_row_norm(
        &self,
        d: &Device,
        inputs: [u64; 5],
        output: u64,
        shape: [usize; 2],
        site: usize,
    ) -> Result<()> {
        let [rows, width] = shape;
        ensure!(self.half && width == 2112, "F16 row fusion requires H2112");
        let kernel = self
            .row_norm
            .as_ref()
            .and_then(|kernels| kernels.get(site))
            .context("F16 row fusion missing")?;
        let [hidden, projected, modulation, weight, bias] = inputs;
        run_fp16_fault(&self.q38_fault, &d.stream, || unsafe {
            d.stream
                .launch_builder(kernel)
                .arg(&hidden)
                .arg(&projected)
                .arg(&modulation)
                .arg(&weight)
                .arg(&bias)
                .arg(&output)
                .arg(&u32::try_from(rows)?)
                .arg(&u32::try_from(width)?)
                .arg(&1e-6f32)
                .launch(grid(rows, 256))?;
            Ok(())
        })
    }
    pub(super) fn prepare_cross_kv<T: FlowElement>(
        &self,
        d: &Device,
        blas: &Blas,
        linear: Linear<T>,
        input: u64,
        outputs: [u64; 3],
        rows: usize,
    ) -> Result<()> {
        ensure!(
            self.half && T::HALF,
            "context cache projection requires F16"
        );
        linear.run(blas, rows, input, outputs[0])?;
        self.unpack(d, outputs[0], [0, outputs[1], outputs[2]], rows, 2)?;
        #[cfg(test)]
        self.context_chains.set(self.context_chains.get() + 1);
        Ok(())
    }
    pub(crate) fn norm(
        &self,
        d: &Device,
        input: u64,
        output: u64,
        shape: [usize; 2],
        affine: [u64; 2],
        arithmetic: (f32, bool),
    ) -> Result<()> {
        let [rows, width] = shape;
        let (eps, f32_io) = arithmetic;
        let launch = || unsafe {
            d.stream
                .launch_builder(if f32_io { &self.norm_f32 } else { &self.norm })
                .arg(&input)
                .arg(&affine[0])
                .arg(&affine[1])
                .arg(&output)
                .arg(&(rows as u32))
                .arg(&1u32)
                .arg(&(width as u32))
                .arg(&(width as u64))
                .arg(&0u64)
                .arg(&1u64)
                .arg(&(width as u64))
                .arg(&0u64)
                .arg(&1u64)
                .arg(&eps)
                .launch(grid(rows, 256))?;
            Ok(())
        };
        run_fp16_fault_when(&self.q38_fault, !f32_io, &d.stream, launch)
    }
    pub(crate) fn gelu(&self, d: &Device, values: u64, rows: usize, width: usize) -> Result<()> {
        run_fp16_fault(&self.q38_fault, &d.stream, || unsafe {
            d.stream
                .launch_builder(&self.gelu)
                .arg(&values)
                .arg(&values)
                .arg(&(rows as u32))
                .arg(&1u32)
                .arg(&(width as u32))
                .arg(&(width as u64))
                .arg(&0u64)
                .arg(&1u64)
                .arg(&(width as u64))
                .arg(&0u64)
                .arg(&1u64)
                .arg(&1i32)
                .launch(grid((rows * width).div_ceil(256).min(65535), 256))?;
            Ok(())
        })
    }
    pub(super) fn norm_silu(
        &self,
        d: &Device,
        input: u64,
        output: u64,
        shape: [usize; 2],
        affine: [u64; 2],
        modulation: u64,
    ) -> Result<()> {
        let [rows, width] = shape;
        ensure!(
            self.half && rows > 0 && width > 0,
            "invalid F16 norm SiLU shape"
        );
        let rows32 = u32::try_from(rows)?;
        let width32 = u32::try_from(width)?;
        let functions = self
            .norm_silu
            .as_ref()
            .context("F16 norm SiLU kernels missing")?;
        #[cfg(test)]
        if self.norm_silu_reference {
            let separate = self
                .norm_silu_separate
                .as_ref()
                .context("norm SiLU reference missing")?;
            self.norm(d, input, output, shape, affine, (1e-6, false))?;
            if modulation != 0 {
                run_fp16_fault(&self.modulate_fault, &d.stream, || unsafe {
                    d.stream
                        .launch_builder(&separate[1])
                        .arg(&output)
                        .arg(&(modulation + 2 * width as u64))
                        .arg(&modulation)
                        .arg(&0u64)
                        .arg(&output)
                        .arg(&i32::try_from(rows)?)
                        .arg(&i32::try_from(width)?)
                        .arg(&(2 * width as u64))
                        .arg(&1u32)
                        .launch(crate::backend::gpu::LaunchConfig {
                            grid_dim: (rows32, width32.div_ceil(256), 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    Ok(())
                })?;
            }
            return run_fp16_fault(&self.vision_fault, &d.stream, || unsafe {
                d.stream
                    .launch_builder(&separate[0])
                    .arg(&output)
                    .arg(&output)
                    .arg(&u32::try_from(
                        rows.checked_mul(width)
                            .context("norm SiLU extent overflow")?,
                    )?)
                    .launch(flat(rows * width))?;
                Ok(())
            });
        }
        run_fp16_fault(&self.q38_fault, &d.stream, || unsafe {
            let mut launch = d
                .stream
                .launch_builder(&functions[usize::from(modulation != 0)]);
            launch
                .arg(&input)
                .arg(&affine[0])
                .arg(&affine[1])
                .arg(&output)
                .arg(&rows32)
                .arg(&width32)
                .arg(&1e-6f32);
            if modulation != 0 {
                launch.arg(&modulation);
            }
            launch.launch(grid(rows, 256))?;
            Ok(())
        })
    }
    pub(crate) fn cast(&self, d: &Device, input: u64, output: u64, count: usize) -> Result<()> {
        let count32 = u32::try_from(count)?;
        let count64 = count as u64;
        let launch = || unsafe {
            let mut launch = d.stream.launch_builder(&self.cast);
            launch.arg(&input).arg(&output);
            if self.half {
                launch.arg(&count32);
            } else {
                launch.arg(&count64).arg(&0f32).arg(&1f32);
            }
            launch.launch(flat(count))?;
            Ok(())
        };
        run_fp16_fault(&self.vision_fault, &d.stream, launch)
    }
    pub(crate) fn upcast(&self, d: &Device, input: u64, output: u64, count: usize) -> Result<()> {
        unsafe {
            d.stream
                .launch_builder(&self.upcast)
                .arg(&input)
                .arg(&output)
                .arg(&u32::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }
    pub(crate) fn l2(
        &self,
        d: &Device,
        input: u64,
        output: u64,
        gamma: u64,
        rows: usize,
        head_major: bool,
    ) -> Result<()> {
        let launch = || unsafe {
            d.stream
                .launch_builder(&self.l2)
                .arg(&input)
                .arg(&gamma)
                .arg(&output)
                .arg(&(rows as i32))
                .arg(&(self.heads as i32))
                .arg(&(self.head_dim as i32))
                .arg(&(self.head_dim as f32).sqrt())
                .arg(&1e-12f32)
                .arg(&(if head_major { rows as i32 } else { 0 }))
                .launch(grid(rows * self.heads, 32))?;
            Ok(())
        };
        run_fp16_fault(&self.norm_fault, &d.stream, launch)
    }
    pub(crate) fn unpack(
        &self,
        d: &Device,
        input: u64,
        outputs: [u64; 3],
        rows: usize,
        parts: i32,
    ) -> Result<()> {
        unsafe {
            d.stream
                .launch_builder(if parts == 2 {
                    &self.unpack_cross
                } else {
                    &self.unpack
                })
                .arg(&input)
                .arg(&outputs[0])
                .arg(&outputs[1])
                .arg(&outputs[2])
                .arg(&1u32)
                .arg(&(rows as u32))
                .arg(&(self.heads as u32))
                .arg(&(self.head_dim as u32))
                .arg(&parts)
                .launch(flat(rows * self.heads * self.head_dim))?;
        }
        Ok(())
    }
    pub(crate) fn residual(&self, d: &Device, x: u64, y: u64, count: usize) -> Result<()> {
        let launch = || unsafe {
            d.stream
                .launch_builder(&self.residual)
                .arg(&x)
                .arg(&y)
                .arg(&i32::try_from(count)?)
                .launch(flat(count))?;
            Ok(())
        };
        run_fp16_fault(&self.norm_fault, &d.stream, launch)
    }
    pub(crate) fn add_modulation(
        &self,
        d: &Device,
        modulation: u64,
        block_mod: u64,
        out: u64,
        count: usize,
    ) -> Result<()> {
        run_fp16_fault_when(&self.modulate_fault, !self.half, &d.stream, || unsafe {
            d.stream
                .launch_builder(&self.add_mod)
                .arg(&modulation)
                .arg(&block_mod)
                .arg(&out)
                .arg(&(count as u64))
                .arg(&u32::try_from(count)?)
                .launch(flat(count))?;
            Ok(())
        })
    }
    pub(crate) fn rope_qk(
        &self,
        d: &Device,
        q: u64,
        kn: u64,
        phases: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<()> {
        ensure!(!self.half, "rope_qk requires BF16/stored-half kernels");
        for (kernel, data) in [(&self.rope, q), (&self.rope_hm, kn)] {
            run_fp16_fault(&self.rope_fault, &d.stream, || unsafe {
                d.stream
                    .launch_builder(kernel)
                    .arg(&data)
                    .arg(phases)
                    .arg(&(rows as i32))
                    .arg(&(self.heads as i32))
                    .arg(&(self.head_dim as i32))
                    .arg(&(self.head_dim as i32))
                    .launch(flat(rows * self.heads * self.head_dim / 2))?;
                Ok(())
            })?;
        }
        Ok(())
    }
}

pub(super) fn spatial_phases(
    device: &Device,
    kernels: &Kernels,
    sites: &SparseSites,
) -> Result<CudaSlice<f32>> {
    let rows = sites.coordinates().len();
    let points: Vec<_> = sites
        .coordinates()
        .iter()
        .flat_map(|p| p[1..].iter().map(|&x| x as f32))
        .collect();
    let max = points.iter().copied().fold(0f32, f32::max) as usize;
    let frequencies: Vec<_> = (0..48)
        .map(|i| {
            let f = 1.0 / 10000f32.powf((i % 16) as f32 / 16.0);
            if max < 64 {
                f
            } else {
                let wavelength = f * 64.0 / (2.0 * std::f32::consts::PI);
                let stretch = 64.0 / ((64 + max) / 2) as f32;
                let ratio = (wavelength - 1.0) / 23.0;
                let ratio = if wavelength > 24.0 {
                    1.0
                } else if wavelength < 1.0 {
                    stretch
                } else {
                    ratio + (1.0 - ratio) * stretch
                };
                f * ratio
            }
        })
        .collect();
    let points = device.stream.clone_htod(&points)?;
    let frequencies = device.stream.clone_htod(&frequencies)?;
    let phases = device.stream.alloc_zeros(rows * 96)?;
    unsafe {
        device
            .stream
            .launch_builder(&kernels.phases)
            .arg(&points)
            .arg(&frequencies)
            .arg(&(rows as i32))
            .arg(&1i32)
            .arg(&96i32)
            .arg(&phases)
            .launch(flat(rows * 48))?;
    }
    Ok(phases)
}

pub(super) struct Work<T: FlowElement> {
    pub(super) row_index: CudaSlice<u32>,
    pub(super) hidden: CudaSlice<T>,
    pub(super) norm: CudaSlice<T>,
    pub(super) projected: CudaSlice<T>,
    pub(super) qkv: CudaSlice<T>,
    pub(super) q: CudaSlice<T>,
    pub(super) k: CudaSlice<T>,
    pub(super) v: CudaSlice<T>,
    pub(super) kn: CudaSlice<T>,
    pub(super) attention: CudaSlice<T>,
    pub(super) ff: CudaSlice<T>,
    pub(super) cross_kv: CudaSlice<T>,
    pub(super) cross_k: CudaSlice<T>,
    pub(super) cross_kn: CudaSlice<T>,
    pub(super) cross_v: CudaSlice<T>,
    pub(super) cross_q32: CudaSlice<f32>,
    pub(super) cross_k32: CudaSlice<f32>,
    pub(super) cross_v32: CudaSlice<f32>,
    pub(super) cross_out32: CudaSlice<f32>,
    pub(super) outer: CudaSlice<f32>,
    pub(super) input_rows: CudaSlice<f32>,
    pub(super) output_rows: CudaSlice<f32>,
    pub(super) block_mod: CudaSlice<T::Parameters>,
}
impl<T: FlowElement> Work<T> {
    pub(super) fn planned_bytes(n: usize, spec: &FlowSpec, context: usize) -> Result<usize> {
        let h = spec.model_channels;
        let row = 4usize
            .checked_add(
                size_of::<T>()
                    .checked_mul(11 * h + spec.feed_forward_width())
                    .context("work row overflow")?,
            )
            .and_then(|v| {
                v.checked_add(if T::HALF {
                    0
                } else {
                    4 * (3 * h + spec.in_channels + spec.out_channels)
                })
            })
            .context("work row bytes overflow")?;
        let fixed = context
            .checked_mul(h)
            .and_then(|n| {
                n.checked_mul(
                    size_of::<T>() * (if T::HALF { 4 } else { 5 }) + if T::HALF { 0 } else { 8 },
                )
            })
            .and_then(|n| n.checked_add(6 * h * size_of::<T::Parameters>()))
            .context("work fixed bytes overflow")?;
        n.checked_mul(row)
            .and_then(|n| n.checked_add(fixed))
            .context("work bytes overflow")
    }
    pub(super) fn bytes(&self) -> usize {
        [
            self.row_index.num_bytes(),
            self.hidden.num_bytes(),
            self.norm.num_bytes(),
            self.projected.num_bytes(),
            self.qkv.num_bytes(),
            self.q.num_bytes(),
            self.k.num_bytes(),
            self.v.num_bytes(),
            self.kn.num_bytes(),
            self.attention.num_bytes(),
            self.ff.num_bytes(),
            self.cross_kv.num_bytes(),
            self.cross_k.num_bytes(),
            self.cross_kn.num_bytes(),
            self.cross_v.num_bytes(),
            self.cross_q32.num_bytes(),
            self.cross_k32.num_bytes(),
            self.cross_v32.num_bytes(),
            self.cross_out32.num_bytes(),
            self.outer.num_bytes(),
            self.input_rows.num_bytes(),
            self.output_rows.num_bytes(),
            self.block_mod.num_bytes(),
        ]
        .into_iter()
        .sum()
    }
    pub(super) fn new(d: &Device, n: usize, spec: &FlowSpec, context_rows: usize) -> Result<Self> {
        let s = &d.stream;
        let h = spec.model_channels;
        let planned = Self::planned_bytes(n, spec, context_rows)?;
        let output = Self {
            row_index: s.alloc_zeros(n)?,
            hidden: s.alloc_zeros(n * h)?,
            norm: s.alloc_zeros(n * h)?,
            projected: s.alloc_zeros(n * h)?,
            qkv: s.alloc_zeros(n * 3 * h)?,
            q: s.alloc_zeros(n * h)?,
            k: s.alloc_zeros(n * h)?,
            v: s.alloc_zeros(n * h)?,
            kn: s.alloc_zeros(n * h)?,
            attention: s.alloc_zeros(n * h)?,
            ff: s.alloc_zeros(n * spec.feed_forward_width())?,
            cross_kv: s.alloc_zeros(2 * context_rows * h)?,
            cross_k: s.alloc_zeros(if T::HALF { 0 } else { context_rows * h })?,
            cross_kn: s.alloc_zeros(context_rows * h)?,
            cross_v: s.alloc_zeros(context_rows * h)?,
            cross_q32: s.alloc_zeros(if T::HALF { 0 } else { n * h })?,
            cross_k32: s.alloc_zeros(if T::HALF { 0 } else { context_rows * h })?,
            cross_v32: s.alloc_zeros(if T::HALF { 0 } else { context_rows * h })?,
            cross_out32: s.alloc_zeros(if T::HALF { 0 } else { n * h })?,
            outer: s.alloc_zeros(if T::HALF { 0 } else { n * h })?,
            input_rows: s.alloc_zeros(if T::HALF { 0 } else { n * spec.in_channels })?,
            output_rows: s.alloc_zeros(if T::HALF { 0 } else { n * spec.out_channels })?,
            block_mod: s.alloc_zeros(6 * h)?,
        };
        ensure!(
            output.bytes() == planned,
            "flow work allocation plan mismatch"
        );
        Ok(output)
    }
}
