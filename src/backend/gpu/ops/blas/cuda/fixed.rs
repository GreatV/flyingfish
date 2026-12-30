use super::*;

impl Blas {
    pub(crate) fn prepare_materialized_nvfp4(
        &self,
        rows: u32,
        [output, input]: [u32; 2],
    ) -> Result<()> {
        let key = (rows as usize, output as usize, input as usize, 0, false);
        if self.plans.borrow().contains_key(&key) {
            return Ok(());
        }
        let (algo_id, tile, stages, custom) = match (rows, output, input) {
            (1024, 10240 | 12288 | 17408, 5120) => (67, (128, 176), 35, 30),
            (1280, 10240 | 12288 | 17408, 5120) => (67, (128, 160), 35, 22),
            (2048, 6144 | 10240 | 12288 | 17408, 5120)
            | (2048, 5120, 6144)
            | (3072, 6144, 5120) => (67, (160, 128), 35, 22),
            (2048, 5120, 17408)
            | (2304, 6144 | 10240 | 12288 | 17408, 5120)
            | (2304, 5120, 6144) => (67, (192, 144), 35, 30),
            (3072 | 8192, 5120, 6144) => (21, (128, 128), 15, 0),
            _ => return self.prepare_fixed(rows, output, input),
        };
        let workspace = self.workspace_bytes();
        if self.calibration.key.cublaslt_version != 130800
            || self.half_dtype != sys::cudaDataType_t::CUDA_R_16BF
            || workspace != 32 * 1024 * 1024
            || cubin::capability(self.stream.context())? != 121
        {
            return self.prepare_fixed(rows, output, input);
        }
        self.closure.bind_fixed()?;
        let seed = Plan::new(
            self.handle,
            key.0,
            key.1,
            key.2,
            workspace,
            0,
            self.half_dtype,
        )?;
        let mut selected = None;
        for candidate in seed.heuristic_candidates(self.handle, 8)? {
            let id = algo_config(&candidate.algo)?;
            if tile_extent(id.tile) == Some(tile)
                && id.id == algo_id
                && id.custom == custom
                && id.stages == stages
                && id.split_k == 1
                && id.reduction == 0
                && id.swizzle == 0
                && id.inner == 0
                && id.cluster == 0
            {
                ensure!(
                    selected.is_none(),
                    "ambiguous materialized NVFP4 Lt plan {key:?}"
                );
                selected = Some(candidate.algo);
            }
        }
        let algo = selected
            .with_context(|| format!("missing materialized NVFP4 Lt plan {key:?} tile={tile:?}"))?;
        use sys::cublasLtMatmulAlgoCapAttributes_t as Cap;
        let flags: u64 = dense::capability(&algo, Cap::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS)?;
        ensure!(
            flags & (1 << 17) != 0 && flags & (1 << 9) != 0,
            "expected BF16/F32 Lt plan {key:?}"
        );
        for attr in [
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES,
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES,
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES,
        ] {
            ensure!(
                dense::capability::<u32>(&algo, attr)? <= 16,
                "Lt alignment exceeds 16 bytes {key:?} {attr:?}"
            );
        }
        let plan = Plan::build(
            self.handle,
            (key.0, key.1, key.2, key.2),
            workspace,
            None,
            PlanOperands {
                ab: self.half_dtype,
                c: self.half_dtype,
                device_alpha: false,
            },
            PlanAlgo::Fixed(algo),
        )?;
        ensure!(
            plan.workspace <= workspace,
            "Lt workspace exceeded for {key:?}"
        );
        plan.describe(key.0, key.1, key.2)?;
        self.plans.borrow_mut().insert(key, plan);
        Ok(())
    }

    /// Stores the lower whole-wave heuristic of this down shape at plan index 0. A tie keeps 0. `algo_count < 2` keeps 0.
    pub(crate) fn bind_lower_wave(&self, shape: LinearShape) -> Result<()> {
        let key = (shape.rows, shape.output, shape.input, 0u32, false);
        let (waves, algo_count) = {
            let plans = self.plans.borrow();
            let plan = plans.get(&key).context("fixed linear cost plan missing")?;
            (f64::from(plan.waves), plan.algo_count)
        };
        if algo_count < 2 {
            return Ok(());
        }
        let alternative = Plan::new(
            self.handle,
            shape.rows,
            shape.output,
            shape.input,
            self.workspace_bytes(),
            1,
            self.half_dtype,
        )?;
        let index = lower_wave_index(&[waves, f64::from(alternative.waves)])?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_down_wave":{
                    "rows": shape.rows, "output": shape.output, "input": shape.input,
                    "waves0": waves, "waves1": alternative.waves, "index": index
                }})
            );
        }
        if index == 0 {
            return Ok(());
        }
        self.bind_workspace(alternative.workspace)?;
        self.plans.borrow_mut().insert(key, alternative);
        Ok(())
    }

    /// Fixed Lt plan's whole-wave work multiplier and separate split-K reduction launch count.
    pub(crate) fn fixed_plan_cost(
        &self,
        shape: LinearShape,
        describe: bool,
        family: bool,
    ) -> Result<(f64, usize)> {
        if family {
            self.prepare_row_family(shape)?;
        } else {
            self.prepare_fixed(
                u32::try_from(shape.rows)?,
                u32::try_from(shape.output)?,
                u32::try_from(shape.input)?,
            )?;
        }
        let plans = self.plans.borrow();
        let plan = plans
            .get(&(shape.rows, shape.output, shape.input, 0, family))
            .context("fixed linear cost plan missing")?;
        let waves = f64::from(plan.waves);
        if describe {
            plan.describe(shape.rows, shape.output, shape.input)?;
            if let Some(&(_, original_workspace)) = self
                .row_families
                .borrow()
                .get(&(shape.output, shape.input))
                .filter(|_| family)
            {
                let previous = Plan::new(
                    self.handle,
                    shape.rows,
                    shape.output,
                    shape.input,
                    original_workspace,
                    0,
                    self.half_dtype,
                )?;
                if crate::backend::diagnostics_enabled() {
                    eprintln!(
                        "{}",
                        serde_json::json!({"row_family_comparison":{
                            "rows":shape.rows,"output":shape.output,"input":shape.input,
                            "bound":plan.identity()?,"heuristic":previous.identity()?,
                            "bound_workspace":plan.workspace,"heuristic_workspace":previous.workspace,
                            "bound_waves":plan.waves,"heuristic_waves":previous.waves
                        }})
                    );
                }
            }
        }
        let split =
            plan.attr(sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?;
        Ok((wave_multiplier(waves)?, usize::from(split > 1)))
    }

    fn prepare_request_with(
        &self,
        rows: u32,
        [output, input]: [u32; 2],
        canonical_rows: Option<usize>,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid fixed linear dimensions"
        );
        let key = (rows as usize, output as usize, input as usize, 0, false);
        if (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&key.0)
            && (input.is_multiple_of(256) || key.0 <= self.invariant_rows)
        {
            self.prepare_skinny(LinearShape {
                rows: key.0,
                output: key.1,
                input: key.2,
            })?;
        }
        if !self.plans.borrow().contains_key(&key) {
            let workspace = self.workspace_bytes();
            let p = match canonical_rows {
                Some(canonical) => {
                    checked_dims(key.0, key.1, key.2)?;
                    let algo = self.qualify_invariant_family(canonical, [output, input], None)?;
                    let plan = Plan::build(
                        self.handle,
                        (key.0, key.1, key.2, key.2),
                        workspace,
                        None,
                        PlanOperands {
                            ab: self.half_dtype,
                            c: self.half_dtype,
                            device_alpha: false,
                        },
                        PlanAlgo::Fixed(algo),
                    )?;
                    ensure!(
                        plan.workspace <= workspace,
                        "invariant fixed Lt plan exceeds workspace"
                    );
                    plan.describe(key.0, key.1, key.2)?;
                    plan
                }
                None => Plan::new(
                    self.handle,
                    key.0,
                    key.1,
                    key.2,
                    workspace,
                    0,
                    self.half_dtype,
                )?,
            };
            self.plans.borrow_mut().insert(key, p);
        }
        Ok(())
    }

    /// Request-bound BF16 Lt plans have no measured choices or calibration files.
    pub(crate) fn prepare_request_fixed(&self, rows: u32, output: u32, input: u32) -> Result<()> {
        self.prepare_request_with(rows, [output, input], None)
    }

    /// Request-bound BF16 Lt plan using the row-invariant algorithm qualified at `canonical_rows`.
    pub(crate) fn prepare_request_invariant(
        &self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
    ) -> Result<()> {
        let rows = u32::try_from(rows).context("invalid invariant linear row count")?;
        ensure!(
            canonical_rows > 0 && canonical_rows <= i32::MAX as usize,
            "invalid canonical linear row count"
        );
        self.prepare_request_with(rows, [output, input], Some(canonical_rows))
    }
    #[cfg(test)]
    pub(in crate::backend::gpu) fn fixed_plan_count(&self) -> usize {
        self.plans.borrow().len()
    }
    #[cfg(test)]
    pub(in crate::backend::gpu) fn has_fixed_plan(&self, rows: u32) -> bool {
        self.plans.borrow().keys().any(|key| key.0 == rows as usize)
    }
    #[inline(always)]
    pub(crate) fn linear_f32(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: super::contracts::Tensor<f32, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        linear_f32_on(&self.decode, weight, x, y)
    }

    /// `linear_f32` with TF32 tensor-core products (`CUBLAS_COMPUTE_32F_FAST_TF32`), sm80 and newer.
    pub(crate) fn linear_f32_tf32(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: super::contracts::Tensor<f32, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        linear_f32_tf32_on(&self.decode, weight, x, y, false)
    }

    /// `y = x weight^T + beta y` (`beta = 1` when `accumulate`, else `0`), TF32 when `tf32`.
    pub(crate) fn linear_f32_accum(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: super::contracts::Tensor<f32, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
        tf32: bool,
        accumulate: bool,
    ) -> Result<()> {
        let compute = if tf32 {
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F
        };
        linear_f32_with(&self.decode, (weight, x, y), compute, f32::from(accumulate))
    }

    pub(crate) fn linear_f16(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
        accumulate: bool,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride == [input as u64, 1]
                && y.0.shape == [rows as u32, output as u32]
                && y.0.stride == [output as u64, 1],
            "FP16 linear requires dense [output,input] x [rows,input] -> [rows,output]"
        );
        if self.f16_reference {
            return self.linear_f16_reference(weight, x, y, accumulate);
        }
        let alpha = 1f32;
        let beta = if accumulate { 1f32 } else { 0f32 };
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16F,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16F,
                input as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16F,
                output as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    /// Binds subsequent F16 linears to the heuristic first result, the
    /// reference library's algorithm pick, instead of the legacy GEMM entry.
    pub(crate) fn enable_f16_reference(&mut self) {
        self.f16_reference = true;
    }

    fn linear_f16_reference(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
        accumulate: bool,
    ) -> Result<()> {
        let shape = LinearShape {
            rows: x.shape[0] as usize,
            output: weight.shape[0] as usize,
            input: weight.shape[1] as usize,
        };
        {
            let mut plans = self.f16_plans.borrow_mut();
            if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(shape) {
                let plan = Plan::new_f16(
                    self.handle,
                    shape.rows,
                    shape.output,
                    shape.input,
                    1 << 20,
                    0,
                )?;
                entry.insert(plan);
            }
        }
        let plans = self.f16_plans.borrow();
        let p = plans.get(&shape).context("F16 reference plan missing")?;
        let workspace_owner = self.workspace.borrow();
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
        let alpha = 1f32;
        let beta = if accumulate { 1f32 } else { 0f32 };
        unsafe {
            lt::matmul(
                self.handle,
                p.desc,
                (&alpha as *const f32).cast(),
                (&beta as *const f32).cast(),
                weight.ptr as _,
                p.a,
                x.ptr as _,
                p.b,
                y.0.ptr as _,
                p.c,
                y.0.ptr as _,
                p.c,
                p.algo.as_ref().context("F16 reference algo missing")?,
                workspace as _,
                self.workspace_bytes(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }

    pub(crate) fn prepare_f16_biased(&mut self) -> Result<()> {
        if self.bias_fill_f16.is_none() {
            self.bias_fill_f16 = Some(
                cubin::module(self.stream.context(), "q38_common")?
                    .load_function("q38_bias_fill_f16")?,
            );
        }
        Ok(())
    }

    pub(crate) fn linear_f16_biased(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        let kernel = self
            .bias_fill_f16
            .as_ref()
            .context("F16 bias fill not prepared")?;
        self.linear_f16_biased_with_fill(kernel, weight, bias, x, y)
    }

    pub(crate) fn linear_f16_biased_with_fill(
        &self,
        kernel: &CudaFunction,
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        Self::validate_f16_bias(weight, bias, x, y)?;
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&y.0.ptr)
                .arg(&bias.ptr)
                .arg(&(u64::from(y.0.shape[0]) * u64::from(y.0.shape[1])))
                .arg(&y.0.shape[1])
                .launch(LaunchConfig {
                    grid_dim: (
                        (u64::from(y.0.shape[0]) * u64::from(y.0.shape[1]))
                            .div_ceil(256)
                            .min(65535) as u32,
                        1,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.linear_f16(weight, x, y, true)
    }

    fn validate_f16_bias(
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        bias.validate()?;
        super::linear::validate_call(weight.shape, x, &y.0)?;
        ensure!(
            bias.shape == [weight.shape[0]] && bias.stride == [1],
            "F16 bias extent"
        );
        super::linear::disjoint(&bias, &y.0)?;
        super::linear::disjoint(&weight, &y.0)
    }

    pub(crate) fn linear_f16_prefilled(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        Self::validate_f16_bias(weight, bias, x, y)?;
        self.linear_f16(weight, x, y, true)
    }

    pub(crate) fn linear_row_family(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        let (x_pitch, y_pitch) = (x.stride[0], y.0.stride[0]);
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride[1] == 1
                && x_pitch >= input as u64
                && y.0.shape == [rows as u32, output as u32]
                && y.0.stride[1] == 1
                && y_pitch >= output as u64
                && x_pitch <= i32::MAX as u64
                && y_pitch <= i32::MAX as u64,
            "accumulating linear requires dense [output,input] weights and unit-stride rows"
        );
        ensure!(alpha.is_finite(), "accumulating linear alpha {alpha}");
        ensure!(
            beta == 0.0 || beta == 1.0,
            "linear beta must be zero or one"
        );
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&x, &y.0)?;
        ensure!(
            [weight.ptr, x.ptr, y.0.ptr]
                .iter()
                .all(|p| p.is_multiple_of(256)),
            "fixed family pointer alignment"
        );
        ensure!(
            self.row_families.borrow().contains_key(&(output, input)),
            "accumulating row family not bound"
        );
        ensure!(
            x_pitch == input as u64 && y_pitch == output as u64,
            "fixed accumulating family requires dense rows"
        );
        let plans = self.plans.borrow();
        let p = plans
            .get(&(rows, output, input, 0, true))
            .context("accumulating family was not prepared")?;
        let owner = self.workspace.borrow();
        ensure!(
            p.workspace <= self.workspace_bytes(),
            "fixed accumulating workspace was not bound"
        );
        let (workspace, _guard) = owner.device_ptr(&self.stream);
        unsafe {
            lt::matmul(
                self.handle,
                p.desc,
                (&alpha as *const f32).cast(),
                (&beta as *const f32).cast(),
                weight.ptr as _,
                p.a,
                x.ptr as _,
                p.b,
                y.0.ptr as _,
                p.c,
                y.0.ptr as _,
                p.c,
                p.algo.as_ref().context("accumulating algorithm missing")?,
                workspace as _,
                self.workspace_bytes(),
                self.stream.cu_stream() as _,
            )?;
        }
        self.check_lt_fp16_output(&y.0)
    }

    pub(crate) fn linear_bf16(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        let (x_pitch, y_pitch) = (x.stride[0], y.0.stride[0]);
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride[1] == 1
                && x_pitch >= input as u64
                && y.0.shape == [rows as u32, output as u32]
                && y.0.stride[1] == 1
                && y_pitch >= output as u64
                && x_pitch <= i32::MAX as u64
                && y_pitch <= i32::MAX as u64,
            "linear_bf16 requires dense weights and unit-stride rows"
        );
        let alpha = 1f32;
        let beta = 0f32;
        let half = cuda_bs_dtype(self.half_dtype)?;
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                half,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                half,
                x_pitch as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                half,
                y_pitch as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        self.check_lt_fp16_output(&y.0)
    }

    /// `y[b] = x[b] W[b]^T` over a strided batch in BF16 with FP32 accumulation: the weights
    /// `[batch, output, input]` beside each other, `x [batch, rows, input]`, `y [batch, rows, output]`.
    pub(crate) fn linear_bf16_batched(
        &self,
        weight: super::contracts::Tensor<bf16, 3>,
        x: super::contracts::Tensor<bf16, 3>,
        y: &mut super::contracts::TensorMut<bf16, 3>,
    ) -> Result<()> {
        use super::contracts::no_overlap;
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let [batch, rows, input] = x.shape;
        let output = weight.shape[1];
        checked_dims(
            usize::try_from(rows)?,
            usize::try_from(output)?,
            usize::try_from(input)?,
        )?;
        ensure!(
            self.bf16_row_family(),
            "a batched BF16 projection takes BF16 rows, which this device does not store"
        );
        ensure!(
            batch > 0
                && weight.shape == [batch, output, input]
                && weight.stride == [u64::from(output) * u64::from(input), u64::from(input), 1]
                && x.stride == [x.stride[0], u64::from(input), 1]
                && y.0.shape == [batch, rows, output]
                && y.0.stride == [y.0.stride[0], u64::from(output), 1]
                && x.stride[0] >= u64::from(input)
                && y.0.stride[0] >= u64::from(output),
            "linear_bf16_batched requires dense weights and unit-stride rows"
        );
        no_overlap(&weight, &y.0, "weights", "output")?;
        no_overlap(&x, &y.0, "input", "output")?;
        let alpha = 1f32;
        let beta = 0f32;
        unsafe {
            bs::cublasGemmStridedBatchedEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                input as i32,
                i64::try_from(weight.stride[0])?,
                x.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                input as i32,
                i64::try_from(x.stride[0])?,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                output as i32,
                i64::try_from(y.0.stride[0])?,
                i32::try_from(batch)?,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    /// `y = x @ weight^T`, 16-bit operands (`self.half_dtype`), F32 output and accumulation.
    pub(crate) fn linear_bf16_to_f32(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        let operand = cuda_bs_dtype(self.half_dtype)?;
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        let (x_pitch, y_pitch) = (x.stride[0], y.0.stride[0]);
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride[1] == 1
                && x_pitch >= input as u64
                && y.0.shape == [rows as u32, output as u32]
                && y.0.stride[1] == 1
                && y_pitch >= output as u64
                && x_pitch <= i32::MAX as u64
                && y_pitch <= i32::MAX as u64,
            "linear_bf16_to_f32 requires dense weights and unit-stride rows"
        );
        let alpha = 1f32;
        let beta = 0f32;
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                operand,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                operand,
                x_pitch as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_32F,
                y_pitch as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    pub(crate) fn linear_typed(
        &self,
        phase: crate::plan::op_contract::ExecutionPhase,
        weight: super::linear::LinearWeightRef,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        self.linear_typed_bound(phase, weight, x, y, 0)
    }
    pub(crate) fn linear_typed_bound(
        &self,
        phase: crate::plan::op_contract::ExecutionPhase,
        weight: super::linear::LinearWeightRef,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        invariant_rows: usize,
    ) -> Result<()> {
        use super::linear::LinearWeightRef;
        if phase == crate::plan::op_contract::ExecutionPhase::Decode {
            ensure!(x.shape[0] == 1, "Decode requires M1");
        }
        match weight {
            LinearWeightRef::Fp8 {
                codes,
                scale,
                layout,
            } => {
                let fp8 = self.fp8_ops()?;
                let direct_rows = match layout {
                    crate::numerics::fp8::Fp8ScaleLayout::PerChannel => {
                        1..=fp8.channel_direct_rows()
                    }
                    crate::numerics::fp8::Fp8ScaleLayout::Block(_) => self.direct_fp8_rows(),
                };
                ensure!(
                    direct_rows.contains(&(x.shape[0] as usize)),
                    "direct FP8 rows={} exceeds the bound={} and requires materialized BF16 weight",
                    x.shape[0],
                    direct_rows.end()
                );
                fp8.small_gemm(&self.stream, codes, scale, layout, x, y)
            }
            LinearWeightRef::NvFp4 {
                codes,
                scale,
                global_scale,
            } => {
                let nvfp4 = self.nvfp4_ops()?;
                let direct_rows = 1..=nvfp4.direct_max_rows();
                ensure!(
                    direct_rows.contains(&(x.shape[0] as usize)),
                    "direct NVFP4 rows={} exceeds the bound={} and requires materialized BF16 weight",
                    x.shape[0],
                    direct_rows.end()
                );
                nvfp4.gemm(&self.stream, codes, scale, global_scale, x, y)
            }
            LinearWeightRef::Bf16(w) => {
                w.validate()?;
                super::linear::validate_call(w.shape, x, &y.0)?;
                super::linear::disjoint(&w, &y.0)?;
                ensure!(
                    w.stride == [u64::from(w.shape[1]), 1],
                    "BF16 linear requires row-major weight"
                );
                if (1..=self.invariant_rows.max(invariant_rows)).contains(&(x.shape[0] as usize)) {
                    #[cfg(test)]
                    if std::env::var_os("FF_ORACLE_ROWS").is_some() {
                        eprintln!(
                            "GEMMA4_LINEAR_LAUNCH backend=skinny phase={phase:?} rows={} output={} input={}",
                            x.shape[0], w.shape[0], w.shape[1]
                        );
                    }
                    return self.skinny_raw(
                        w.ptr,
                        x.ptr,
                        y.0.ptr,
                        LinearShape {
                            rows: x.shape[0] as usize,
                            output: w.shape[0] as usize,
                            input: w.shape[1] as usize,
                        },
                    );
                }
                let plans = self.plans.borrow();
                let p = plans
                    .get(&(
                        x.shape[0] as usize,
                        w.shape[0] as usize,
                        w.shape[1] as usize,
                        0,
                        false,
                    ))
                    .with_context(|| {
                        format!(
                            "fixed Lt plan missing; bind before run/capture rows={} output={} input={}",
                            x.shape[0], w.shape[0], w.shape[1]
                        )
                    })?;
                #[cfg(test)]
                if std::env::var_os("FF_ORACLE_ROWS").is_some() {
                    eprintln!(
                        "GEMMA4_LINEAR_LAUNCH backend=lt phase={phase:?} rows={} output={} input={}",
                        x.shape[0], w.shape[0], w.shape[1]
                    );
                }
                let alpha = 1f32;
                let beta = 0f32;
                let workspace_owner = self.workspace.borrow();
                ensure!(
                    p.workspace <= self.workspace_bytes(),
                    "fixed Lt workspace not bound"
                );
                let (workspace, _guard) = workspace_owner.device_ptr(&self.stream);
                unsafe {
                    lt::matmul(
                        self.handle,
                        p.desc,
                        (&alpha as *const f32).cast(),
                        (&beta as *const f32).cast(),
                        w.ptr as _,
                        p.a,
                        x.ptr as _,
                        p.b,
                        y.0.ptr as _,
                        p.c,
                        y.0.ptr as _,
                        p.c,
                        p.algo.as_ref().context("fixed Lt algo missing")?,
                        workspace as _,
                        self.workspace_bytes(),
                        self.stream.cu_stream() as _,
                    )?;
                }
                self.check_lt_fp16_output(&y.0)
            }
        }
    }

    /// BF16 Lt GEMM whose B leading dimension is `b_ld` and whose K stays `weight.shape[1]`.
    pub(crate) fn linear_bf16_b_ld(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        b_ld: usize,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1],
            "BF16 linear requires row-major weight"
        );
        ensure!(
            b_ld >= weight.shape[1] as usize
                && x.shape[1] == weight.shape[1]
                && y.0.shape == [x.shape[0], weight.shape[0]]
                && x.stride == [u64::try_from(b_ld)?, 1]
                && y.0.stride == [u64::from(weight.shape[0]), 1],
            "pitched linear shape rows={} output={} input={} b_ld={b_ld}",
            x.shape[0],
            weight.shape[0],
            weight.shape[1]
        );
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&x, &y.0)?;
        let plans = self.pitched_b.borrow();
        let p = plans
            .get(&(
                x.shape[0] as usize,
                weight.shape[0] as usize,
                weight.shape[1] as usize,
                b_ld,
            ))
            .with_context(|| {
                format!(
                    "pitched Lt plan missing; bind before run rows={} output={} input={} b_ld={b_ld}",
                    x.shape[0], weight.shape[0], weight.shape[1]
                )
            })?;
        self.run_bf16_plan(p, weight.ptr, x.ptr, y.0.ptr)?;
        self.check_lt_fp16_output(&y.0)
    }

    /// BF16 Lt GEMM whose weight is read in its stored order `[input, output]`:
    /// `y = x @ weight`.
    pub(crate) fn linear_bf16_stored_weight(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1]
                && x.shape[1] == weight.shape[0]
                && y.0.shape == [x.shape[0], weight.shape[1]]
                && x.stride == [u64::from(x.shape[1]), 1]
                && y.0.stride == [u64::from(weight.shape[1]), 1],
            "stored-weight linear shape rows={} output={} input={}",
            x.shape[0],
            weight.shape[1],
            weight.shape[0]
        );
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&x, &y.0)?;
        let plans = self.stored_weights.borrow();
        let p = plans
            .get(&(
                x.shape[0] as usize,
                weight.shape[1] as usize,
                weight.shape[0] as usize,
            ))
            .with_context(|| {
                format!(
                    "stored-weight Lt plan missing; bind before run rows={} output={} input={}",
                    x.shape[0], weight.shape[1], weight.shape[0]
                )
            })?;
        self.run_bf16_plan(p, weight.ptr, x.ptr, y.0.ptr)?;
        self.check_lt_fp16_output(&y.0)
    }

    /// One call of a bound BF16-out plan with alpha 1 and beta 0 on the op's workspace.
    fn run_bf16_plan(&self, p: &Plan, a: u64, b: u64, c: u64) -> Result<()> {
        let alpha = 1f32;
        let beta = 0f32;
        let workspace_owner = self.workspace.borrow();
        ensure!(
            p.workspace <= self.workspace_bytes(),
            "Lt workspace not bound: plan needs {} bytes",
            p.workspace
        );
        let (workspace, _guard) = workspace_owner.device_ptr(&self.stream);
        unsafe {
            lt::matmul(
                self.handle,
                p.desc,
                (&alpha as *const f32).cast(),
                (&beta as *const f32).cast(),
                a as _,
                p.a,
                b as _,
                p.b,
                c as _,
                p.c,
                c as _,
                p.c,
                p.algo.as_ref().context("Lt algorithm missing")?,
                workspace as _,
                self.workspace_bytes(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }
}
