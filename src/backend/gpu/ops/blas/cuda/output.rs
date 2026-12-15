use super::*;

impl Blas {
    pub(crate) fn workspace_bytes(&self) -> usize {
        self.workspace.borrow().len()
    }

    fn prepare_output_bias(&mut self, mode: super::linear::LinearBiasMode) -> Result<()> {
        if mode == super::linear::LinearBiasMode::AfterOutputRound && self.bias_add.is_none() {
            let symbol = match self.half_dtype {
                sys::cudaDataType_t::CUDA_R_16F => "q38_bias_add_f16",
                sys::cudaDataType_t::CUDA_R_16BF => "q38_bias_add",
                dtype => anyhow::bail!("unsupported bias-add output type {dtype:?}"),
            };
            let module = cubin::module(self.stream.context(), "q38_common")?;
            self.bias_fault = (self.half_dtype == sys::cudaDataType_t::CUDA_R_16F)
                .then(|| {
                    crate::backend::gpu::ops::linear::skinny_fault::StoreFault::for_operation(
                        module.clone(),
                        &self.stream,
                        "linear bias add",
                    )
                })
                .transpose()?;
            self.bias_add = Some(module.load_function(symbol)?);
        }
        Ok(())
    }

    /// Request-bound BF16 Lt plans are keyed by geometry, bias pointer and rounding mode.
    pub(crate) fn prepare_biased(
        &mut self,
        rows: u32,
        output: u32,
        input: u32,
        bias: super::contracts::Tensor<bf16, 1>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid biased linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let shape = LinearShape {
            rows: rows as usize,
            output: output as usize,
            input: input as usize,
        };
        self.prepare_output_bias(mode)?;
        let key = (shape, bias.ptr, mode);
        let mut plans = self.biased_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                self.workspace.borrow().len(),
                (mode == super::linear::LinearBiasMode::BeforeOutputRound).then_some(bias.ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(shape.rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    fn prepare_biased_canonical(
        &mut self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
        bias: super::contracts::Tensor<bf16, 1>,
        mode: super::linear::LinearBiasMode,
        include_canonical: bool,
    ) -> Result<()> {
        ensure!(
            [canonical_rows, rows, output as usize, input as usize]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as usize),
            "invalid biased linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        self.prepare_output_bias(mode)?;
        let shape = LinearShape {
            rows,
            output: output as usize,
            input: input as usize,
        };
        checked_dims(rows, shape.output, shape.input)?;
        let algo =
            self.qualify_invariant_family(canonical_rows, [output, input], Some((bias.ptr, mode)))?;
        let workspace = self.workspace.borrow().len();
        let (ab, c) = biased_group_dtypes(self.half_dtype);
        let lt_bias =
            (mode == super::linear::LinearBiasMode::BeforeOutputRound).then_some(bias.ptr);
        let mut plans = self.biased_plans.borrow_mut();
        let canonical = LinearShape {
            rows: canonical_rows,
            ..shape
        };
        for target in (include_canonical && canonical != shape)
            .then_some(canonical)
            .into_iter()
            .chain(std::iter::once(shape))
        {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                plans.entry((target, bias.ptr, mode))
            {
                let plan = Plan::build(
                    self.handle,
                    (target.rows, target.output, target.input, target.input),
                    workspace,
                    lt_bias,
                    PlanOperands {
                        ab,
                        c,
                        device_alpha: false,
                    },
                    PlanAlgo::Fixed(algo),
                )?;
                ensure!(
                    plan.workspace <= workspace,
                    "invariant biased Lt plan exceeds workspace"
                );
                plan.describe(target.rows, target.output, target.input)?;
                entry.insert(plan);
            }
        }
        Ok(())
    }

    pub(crate) fn prepare_biased_group(
        &mut self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
        bias: super::contracts::Tensor<bf16, 1>,
    ) -> Result<()> {
        self.prepare_biased_canonical(
            (rows, canonical_rows),
            [output, input],
            bias,
            super::linear::LinearBiasMode::BeforeOutputRound,
            true,
        )
    }

    /// Request-bound biased plan using the row-invariant algorithm qualified at `canonical_rows`.
    pub(crate) fn prepare_biased_invariant(
        &mut self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
        bias: super::contracts::Tensor<bf16, 1>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        self.prepare_biased_canonical((rows, canonical_rows), [output, input], bias, mode, false)
    }

    /// Biased Lt plan bound at heuristic rank 0 under a 1 MiB workspace
    /// preference.
    pub(crate) fn prepare_biased_reference(
        &mut self,
        rows: u32,
        output: u32,
        input: u32,
        bias: super::contracts::Tensor<bf16, 1>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid biased linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let shape = LinearShape {
            rows: rows as usize,
            output: output as usize,
            input: input as usize,
        };
        self.prepare_output_bias(mode)?;
        let key = (shape, bias.ptr, mode);
        let mut plans = self.biased_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                1 << 20,
                (mode == super::linear::LinearBiasMode::BeforeOutputRound).then_some(bias.ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(shape.rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// FP32 accumulation with bias before or after rounding to the device's stored half.
    pub(crate) fn linear_biased(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        bias: super::contracts::Tensor<bf16, 1>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        weight.validate()?;
        bias.validate()?;
        super::linear::validate_call(weight.shape, x, &y.0)?;
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1]
                && bias.shape == [weight.shape[0]]
                && bias.stride == [1],
            "biased linear layout mismatch"
        );
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&bias, &y.0)?;
        let add = match mode {
            super::linear::LinearBiasMode::BeforeOutputRound => None,
            super::linear::LinearBiasMode::AfterOutputRound => Some(
                self.bias_add
                    .as_ref()
                    .context("bias add kernel not prepared")?,
            ),
        };
        let shape = LinearShape {
            rows: x.shape[0] as usize,
            output: weight.shape[0] as usize,
            input: weight.shape[1] as usize,
        };
        let plans = self.biased_plans.borrow();
        let p = plans
            .get(&(shape, bias.ptr, mode))
            .with_context(|| format!(
                "biased Lt plan missing rows={} output={} input={} mode={mode:?}; bind before run/capture",
                x.shape[0], weight.shape[0], weight.shape[1],
            ))?;
        let workspace_owner = self.workspace.borrow();
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
        let alpha = 1f32;
        let beta = 0f32;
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
                p.algo.as_ref().context("biased Lt algo missing")?,
                workspace as _,
                self.workspace.borrow().len(),
                self.stream.cu_stream() as _,
            )?;
        }
        if let Some(add) = add {
            let count = u64::from(y.0.shape[0]) * u64::from(y.0.shape[1]);
            crate::backend::gpu::ops::linear::skinny_fault::StoreFault::run_opt(
                self.bias_fault.as_ref(),
                &self.stream,
                || unsafe {
                    self.stream
                        .launch_builder(add)
                        .arg(&y.0.ptr)
                        .arg(&bias.ptr)
                        .arg(&count)
                        .arg(&y.0.shape[1])
                        .launch(super::ops::grid(
                            count.div_ceil(256).min(65535) as usize,
                            256,
                        ))?;
                    Ok(())
                },
            )?;
        } else {
            self.check_lt_fp16_output(&y.0)?;
        }
        Ok(())
    }

    /// Request-bound strided-batch biased Lt plans are keyed by geometry and bias pointer. The
    /// bias is added before the output round.
    pub(crate) fn prepare_biased_batched(
        &mut self,
        shape: BatchedLinear,
        bias: super::contracts::Tensor<bf16, 1>,
    ) -> Result<()> {
        let BatchedLinear {
            rows,
            output,
            input,
            batch,
            offsets,
            bias_stride,
        } = shape;
        ensure!(
            [rows, output, input, batch]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as usize)
                && offsets.iter().all(|&offset| offset > 0)
                && bias_stride > 0,
            "invalid batched biased linear geometry {shape:?}"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [u32::try_from(output)?] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let mut plans = self.batched_biased.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry((shape, bias.ptr)) {
            let plan = Plan::build_with(
                self.handle,
                (rows, output, input, input),
                self.workspace.borrow().len(),
                super::PlanForm {
                    bias: Some(bias.ptr),
                    batch: Some(PlanBatch {
                        count: i32::try_from(batch)?,
                        offsets,
                        bias: Some(bias_stride),
                    }),
                    weight: super::WeightOrder::Transposed,
                },
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// BF16 inputs/weights/bias and FP32 accumulation over a strided batch: `weight [batch,
    /// output, input]`, `x [batch, rows, input]`, `y [batch, rows, output]`, the bias before the
    /// BF16 output round.
    pub(crate) fn linear_biased_batched(
        &self,
        shape: BatchedLinear,
        weight: super::contracts::Tensor<bf16, 3>,
        bias: super::contracts::Tensor<bf16, 1>,
        x: super::contracts::Tensor<bf16, 3>,
        y: &mut super::contracts::TensorMut<bf16, 3>,
    ) -> Result<()> {
        use super::contracts::no_overlap;
        weight.validate()?;
        bias.validate()?;
        x.validate()?;
        y.0.validate()?;
        let [batch, rows, output, input] = [
            u32::try_from(shape.batch)?,
            u32::try_from(shape.rows)?,
            u32::try_from(shape.output)?,
            u32::try_from(shape.input)?,
        ];
        ensure!(
            self.bf16_row_family(),
            "a biased batched projection takes BF16 rows, which this device does not store"
        );
        let [a, b, c] = shape.offsets.map(|offset| offset as u64);
        ensure!(
            weight.shape == [batch, output, input]
                && weight.stride == [a, u64::from(input), 1]
                && x.shape == [batch, rows, input]
                && x.stride == [b, u64::from(input), 1]
                && y.0.shape == [batch, rows, output]
                && y.0.stride == [c, u64::from(output), 1]
                && bias.shape == [output]
                && bias.stride == [1],
            "strided-batch biased linear layout mismatch {shape:?}"
        );
        no_overlap(&weight, &y.0, "weights", "output")?;
        no_overlap(&bias, &y.0, "bias", "output")?;
        no_overlap(&x, &y.0, "input", "output")?;
        let plans = self.batched_biased.borrow();
        let p = plans.get(&(shape, bias.ptr)).with_context(|| {
            format!("strided-batch biased Lt plan missing {shape:?}; bind before run/capture")
        })?;
        let workspace_owner = self.workspace.borrow();
        ensure!(
            p.workspace <= workspace_owner.len(),
            "the biased batched plan's workspace {} exceeds the bound {}",
            p.workspace,
            workspace_owner.len()
        );
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
        let alpha = 1f32;
        let beta = 0f32;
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
                p.algo.as_ref().context("biased Lt algo missing")?,
                workspace as _,
                self.workspace.borrow().len(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }

    /// FP16 A/B, F32 C, host alpha 1. `device_alpha` selects the device-pointer plan.
    pub(crate) fn prepare_wide_f32(
        &self,
        rows: usize,
        output: usize,
        input: usize,
        device_alpha: bool,
    ) -> Result<()> {
        checked_dims(rows, output, input)?;
        let shape = LinearShape {
            rows,
            output,
            input,
        };
        let key = (shape, u8::from(device_alpha));
        let mut plans = self.wide_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Plan::build(
                self.handle,
                (rows, output, input, input),
                self.workspace.borrow().len(),
                None,
                PlanOperands {
                    ab: self.half_dtype,
                    c: sys::cudaDataType_t::CUDA_R_32F,
                    device_alpha,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(rows, output, input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// `y = x @ weight^T`, stored 16-bit operands to F32 with one single-pass Lt algorithm per
    /// `(output, input)`, invariant across row counts and row offsets.
    pub(crate) fn linear_wide_f32_invariant(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        let shape = wide_f32_shape(weight, x, &y.0)?;
        let algo = {
            let mut families = self.wide_families.borrow_mut();
            if let Some(&algo) = families.get(&(shape.output, shape.input)) {
                algo
            } else {
                let algo = self.pick_wide_f32_family(shape.output, shape.input)?;
                families.insert((shape.output, shape.input), algo);
                algo
            }
        };
        let call = {
            let mut plans = self.wide_plans.borrow_mut();
            let plan = match plans.entry((shape, 2)) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let plan = Plan::build(
                        self.handle,
                        (shape.rows, shape.output, shape.input, shape.input),
                        0,
                        None,
                        PlanOperands {
                            ab: self.half_dtype,
                            c: sys::cudaDataType_t::CUDA_R_32F,
                            device_alpha: false,
                        },
                        PlanAlgo::Fixed(algo),
                    )?;
                    ensure!(
                        plan.workspace == 0,
                        "wide F32 invariant plan for {shape:?} requires {} workspace bytes",
                        plan.workspace
                    );
                    entry.insert(plan)
                }
            };
            wide_call(plan)?
        };
        let alpha = 1f32;
        let beta = 0f32;
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&alpha as *const f32).cast(),
            (&beta as *const f32).cast(),
        )
    }

    /// First zero-workspace, single-pass Lt heuristic algorithm for `(output, input)` that passes
    /// `cublasLtMatmulAlgoCheck` at `rows = 1` and matches F32 output bits across row counts and
    /// row offsets.
    fn pick_wide_f32_family(
        &self,
        output: usize,
        input: usize,
    ) -> Result<sys::cublasLtMatmulAlgo_t> {
        use crate::backend::gpu::ops::blas::ROW_INVARIANCE_ROWS_A;
        use crate::backend::gpu::ops::blas::ROW_INVARIANCE_ROWS_B;
        use crate::backend::gpu::ops::blas::RowInvarianceProbe;
        const CANDIDATE_LIMIT: u32 = 32;

        let fp16 = half_dtype_is_fp16(self.half_dtype)?;
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: sys::cudaDataType_t::CUDA_R_32F,
            device_alpha: false,
        };
        let seed_plan = Plan::build(
            self.handle,
            (1024, output, input, input),
            0,
            None,
            operands,
            PlanAlgo::Heuristic(0),
        )?;
        let candidates = seed_plan.heuristic_candidates(self.handle, CANDIDATE_LIMIT)?;
        let none = sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_NONE as i32;
        let mut probe: Option<RowInvarianceProbe<f32>> = None;

        for (index, candidate) in candidates.iter().enumerate() {
            if candidate.workspaceSize != 0 {
                continue;
            }
            let algo = candidate.algo;
            let id = super::algo_config(&algo)?;
            if id.split_k > 1 || id.reduction != none {
                continue;
            }
            let check = |rows: usize| {
                Plan::build(
                    self.handle,
                    (rows, output, input, input),
                    0,
                    None,
                    operands,
                    PlanAlgo::Fixed(algo),
                )
                .ok()
                .filter(|p| p.workspace == 0)
            };
            if check(1).is_none() {
                continue;
            }
            let (Some(plan_a), Some(plan_b)) =
                (check(ROW_INVARIANCE_ROWS_A), check(ROW_INVARIANCE_ROWS_B))
            else {
                continue;
            };
            let buffers = match &mut probe {
                Some(buffers) => buffers,
                None => probe.insert(RowInvarianceProbe::<f32>::new(
                    &self.stream,
                    fp16,
                    output,
                    input,
                )?),
            };
            let alpha = 1f32;
            let beta = 0f32;
            let matched = buffers.matches(&self.stream, |rows, [w, x, y]| {
                let call = wide_call(if rows == ROW_INVARIANCE_ROWS_A {
                    &plan_a
                } else {
                    &plan_b
                })?;
                self.launch_wide(
                    call,
                    w,
                    x,
                    y,
                    (&alpha as *const f32).cast(),
                    (&beta as *const f32).cast(),
                )
            })?;
            if matched {
                if crate::backend::diagnostics_enabled() {
                    eprintln!(
                        "{}",
                        serde_json::json!({"wide_f32_family":{
                            "output": output, "input": input, "index": index,
                            "candidates": candidates.len(), "algo": id
                        }})
                    );
                }
                return Ok(algo);
            }
        }
        anyhow::bail!(
            "no single-pass row-invariant wide F32 Lt algorithm for output={output} input={input}"
        )
    }

    pub(crate) fn linear_wide_f32(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        let shape = wide_f32_shape(weight, x, &y.0)?;
        let call = {
            let plans = self.wide_plans.borrow();
            let plan = plans.get(&(shape, 0)).with_context(|| {
                format!(
                    "wide F32 Lt plan missing rows={} output={} input={}",
                    shape.rows, shape.output, shape.input
                )
            })?;
            wide_call(plan)?
        };
        let alpha = 1f32;
        let beta = 0f32;
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&alpha as *const f32).cast(),
            (&beta as *const f32).cast(),
        )
    }

    /// Device alpha and beta. Both pointers are device addresses.
    pub(crate) fn linear_wide_f32_device(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
        alpha: u64,
        beta: u64,
    ) -> Result<()> {
        let shape = wide_f32_shape(weight, x, &y.0)?;
        ensure!(
            alpha != 0 && beta != 0 && alpha.is_multiple_of(4) && beta.is_multiple_of(4),
            "wide device scale pointers"
        );
        let call = {
            let plans = self.wide_plans.borrow();
            let plan = plans.get(&(shape, 1)).with_context(|| {
                format!(
                    "wide device-alpha Lt plan missing rows={} output={} input={}",
                    shape.rows, shape.output, shape.input
                )
            })?;
            wide_call(plan)?
        };
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            alpha as *const std::ffi::c_void,
            beta as *const std::ffi::c_void,
        )
    }

    fn launch_wide(
        &self,
        plan: WideCall,
        weight: u64,
        x: u64,
        y: u64,
        alpha: *const std::ffi::c_void,
        beta: *const std::ffi::c_void,
    ) -> Result<()> {
        let workspace_owner = self.workspace.borrow();
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
        let workspace_bytes = workspace_owner.len();
        unsafe {
            lt::matmul(
                self.handle,
                plan.desc,
                alpha,
                beta,
                weight as _,
                plan.a,
                x as _,
                plan.b,
                y as _,
                plan.c,
                y as _,
                plan.c,
                &plan.algo,
                workspace as _,
                workspace_bytes,
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }

    fn stored_half_f32(&self, bits: u16) -> Result<f32> {
        match self.half_dtype {
            sys::cudaDataType_t::CUDA_R_16F => Ok(half::f16::from_bits(bits).to_f32()),
            sys::cudaDataType_t::CUDA_R_16BF => Ok(bf16::from_bits(bits).to_f32()),
            _ => anyhow::bail!("F32-output Lt bias storage is not FP16 or BF16"),
        }
    }

    /// One F32 device buffer per source pointer. Length is `output`.
    fn f32_bias_ptr(&self, bias: super::contracts::Tensor<bf16, 1>, output: u32) -> Result<u64> {
        let output = output as usize;
        let reused = {
            let stored = self.biased_f32_bias.borrow();
            match stored.get(&bias.ptr) {
                Some(slice) => {
                    ensure!(slice.len() == output, "F32 bias length mismatch");
                    let (ptr, _guard) = slice.device_ptr(&self.stream);
                    Some(ptr)
                }
                None => None,
            }
        };
        if let Some(ptr) = reused {
            return Ok(ptr);
        }
        let mut bits = vec![0u16; output];
        unsafe { super::copy::dtoh_async(&mut bits, bias.ptr, &self.stream)? };
        self.stream.synchronize()?;
        let mut values = Vec::with_capacity(output);
        for word in bits {
            values.push(self.stored_half_f32(word)?);
        }
        let device = self.stream.clone_htod(&values)?;
        let ptr = {
            let (ptr, _guard) = device.device_ptr(&self.stream);
            ptr
        };
        self.biased_f32_bias.borrow_mut().insert(bias.ptr, device);
        Ok(ptr)
    }

    /// Setup-only F32 inputs, bias epilogue and output.
    pub(crate) fn linear_f32_affine(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        bias: super::contracts::Tensor<f32, 1>,
        x: super::contracts::Tensor<f32, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        super::linear::validate_call(weight.shape, x, &y.0)?;
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&bias, &y.0)?;
        let [output, input] = weight.shape;
        let rows = x.shape[0];
        ensure!(
            weight.stride == [u64::from(input), 1]
                && bias.shape == [output]
                && bias.stride == [1]
                && rows <= i32::MAX as u32,
            "F32 affine layout mismatch"
        );
        let plan = Plan::build(
            self.handle,
            (
                rows as usize,
                output as usize,
                input as usize,
                input as usize,
            ),
            self.workspace.borrow().len().min(1 << 20),
            Some(bias.ptr),
            PlanOperands {
                ab: sys::cudaDataType_t::CUDA_R_32F,
                c: sys::cudaDataType_t::CUDA_R_32F,
                device_alpha: false,
            },
            PlanAlgo::Heuristic(0),
        )?;
        let (alpha, beta) = (1f32, 0f32);
        self.launch_wide(
            wide_call(&plan)?,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&raw const alpha).cast(),
            (&raw const beta).cast(),
        )
    }

    /// A/B are the stored half type, C and the bias vector are F32.
    pub(crate) fn prepare_biased_f32(
        &self,
        rows: u32,
        output: u32,
        input: u32,
        bias: super::contracts::Tensor<bf16, 1>,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid biased F32 linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let shape = LinearShape {
            rows: rows as usize,
            output: output as usize,
            input: input as usize,
        };
        let bias_ptr = self.f32_bias_ptr(bias, output)?;
        let mut plans = self.biased_f32_out.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry((shape, bias.ptr)) {
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                self.workspace.borrow().len(),
                Some(bias_ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: sys::cudaDataType_t::CUDA_R_32F,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(shape.rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    pub(crate) fn linear_biased_f32(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        bias: super::contracts::Tensor<bf16, 1>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        weight.validate()?;
        bias.validate()?;
        let shape = wide_f32_shape(weight, x, &y.0)?;
        ensure!(
            bias.shape == [weight.shape[0]] && bias.stride == [1],
            "biased F32 linear layout mismatch"
        );
        super::linear::disjoint(&bias, &y.0)?;
        let call = {
            let plans = self.biased_f32_out.borrow();
            let plan = plans.get(&(shape, bias.ptr)).with_context(|| {
                format!(
                    "biased F32 Lt plan missing rows={} output={} input={}",
                    shape.rows, shape.output, shape.input
                )
            })?;
            wide_call(plan)?
        };
        let alpha = 1f32;
        let beta = 0f32;
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&alpha as *const f32).cast(),
            (&beta as *const f32).cast(),
        )
    }
}

struct WideCall {
    desc: sys::cublasLtMatmulDesc_t,
    a: sys::cublasLtMatrixLayout_t,
    b: sys::cublasLtMatrixLayout_t,
    c: sys::cublasLtMatrixLayout_t,
    algo: sys::cublasLtMatmulAlgo_t,
}

fn wide_call(plan: &Plan) -> Result<WideCall> {
    Ok(WideCall {
        desc: plan.desc,
        a: plan.a,
        b: plan.b,
        c: plan.c,
        algo: *plan.algo.as_ref().context("wide Lt algo missing")?,
    })
}

fn wide_f32_shape(
    weight: super::contracts::Tensor<bf16, 2>,
    x: super::contracts::Tensor<bf16, 2>,
    y: &super::contracts::Tensor<f32, 2>,
) -> Result<LinearShape> {
    weight.validate()?;
    x.validate()?;
    y.validate()?;
    ensure!(
        weight.shape[0] > 0
            && weight.shape[1] > 0
            && weight.shape.iter().all(|&v| v <= i32::MAX as u32)
            && weight.stride == [u64::from(weight.shape[1]), 1]
            && x.shape[1] == weight.shape[1]
            && y.shape == [x.shape[0], weight.shape[0]]
            && x.stride == [u64::from(weight.shape[1]), 1]
            && y.stride == [u64::from(weight.shape[0]), 1],
        "wide F32 linear layout"
    );
    super::linear::disjoint(&weight, y)?;
    super::linear::disjoint(&x, y)?;
    Ok(LinearShape {
        rows: x.shape[0] as usize,
        output: weight.shape[0] as usize,
        input: weight.shape[1] as usize,
    })
}

fn half_dtype_is_fp16(half_dtype: sys::cudaDataType_t) -> Result<bool> {
    match half_dtype {
        sys::cudaDataType_t::CUDA_R_16F => Ok(true),
        sys::cudaDataType_t::CUDA_R_16BF => Ok(false),
        other => anyhow::bail!("wide F32 invariance probe unsupported operand type {other:?}"),
    }
}

/// Deterministic wide-exponent stored-half values (`2^-5 .. 8`, finite in both BF16 and FP16).
#[cfg(test)]
pub(super) fn wide_probe_half(
    seed: u32,
    len: usize,
    half_dtype: sys::cudaDataType_t,
) -> Result<Vec<bf16>> {
    Ok(crate::backend::gpu::ops::blas::row_invariance_half(
        seed,
        len,
        half_dtype_is_fp16(half_dtype)?,
    ))
}

pub(crate) fn linear_f32_on(
    blas: &CudaBlas,
    weight: super::contracts::Tensor<f32, 2>,
    x: super::contracts::Tensor<f32, 2>,
    y: &mut super::contracts::TensorMut<f32, 2>,
) -> Result<()> {
    linear_f32_with(
        blas,
        (weight, x, y),
        bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        0.0,
    )
}

/// `y = x weight^T + beta y` with TF32 tensor-core products (`CUBLAS_COMPUTE_32F_FAST_TF32`), sm80 and
/// newer; `beta` is 1 when `accumulate`, else 0.
pub(crate) fn linear_f32_tf32_on(
    blas: &CudaBlas,
    weight: super::contracts::Tensor<f32, 2>,
    x: super::contracts::Tensor<f32, 2>,
    y: &mut super::contracts::TensorMut<f32, 2>,
    accumulate: bool,
) -> Result<()> {
    linear_f32_with(
        blas,
        (weight, x, y),
        bs::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
        if accumulate { 1.0 } else { 0.0 },
    )
}

/// Dense F32 operands; the output is column-major, or row-major with a row pitch of at least its width.
fn linear_f32_with(
    blas: &CudaBlas,
    (weight, x, y): (
        super::contracts::Tensor<f32, 2>,
        super::contracts::Tensor<f32, 2>,
        &mut super::contracts::TensorMut<f32, 2>,
    ),
    compute: bs::cublasComputeType_t,
    beta: f32,
) -> Result<()> {
    weight.validate()?;
    x.validate()?;
    y.0.validate()?;
    let rows = x.shape[0] as usize;
    let input = x.shape[1] as usize;
    let output = weight.shape[0] as usize;
    checked_dims(rows, output, input)?;
    let column_major = y.0.stride[0] == 1 && y.0.stride[1] >= rows as u64;
    let row_major = y.0.stride[1] == 1 && y.0.stride[0] >= output as u64;
    ensure!(
        weight.shape == [output as u32, input as u32]
            && weight.stride == [input as u64, 1]
            && x.stride == [input as u64, 1]
            && y.0.shape == [rows as u32, output as u32]
            && (row_major || column_major),
        "FP32 linear requires dense operands and row/column-major output"
    );
    let (m, n, a, b, ld) = if column_major {
        (
            rows,
            output,
            x.ptr,
            weight.ptr,
            usize::try_from(y.0.stride[1])?,
        )
    } else {
        (
            output,
            rows,
            weight.ptr,
            x.ptr,
            usize::try_from(y.0.stride[0])?,
        )
    };
    ensure!(ld <= i32::MAX as usize, "FP32 linear output pitch overflow");
    let alpha = 1f32;
    unsafe {
        bs::cublasGemmEx(
            *blas.handle(),
            bs::cublasOperation_t::CUBLAS_OP_T,
            bs::cublasOperation_t::CUBLAS_OP_N,
            m as i32,
            n as i32,
            input as i32,
            (&alpha as *const f32).cast(),
            a as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            b as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            (&beta as *const f32).cast(),
            y.0.ptr as *mut core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            ld as i32,
            compute,
            bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .result()?;
    }
    Ok(())
}

/// `y = x weight^T + beta y` over `batches` of `pixels` rows. The activation batch stride
/// may exceed `pixels * input` (the stride-1 pad gap is `2 * input`).
/// # Safety
/// Pointers cover the strided matrices.
/// Their allocations and ordering remain valid until the stream completes.
pub(crate) unsafe fn linear_f32_strided_batch_on(
    blas: &CudaBlas,
    weight: super::contracts::Tensor<f32, 2>,
    (x, x_stride): (u64, i64),
    (y, y_stride): (u64, i64),
    (batches, pixels): (u32, u32),
    beta: f32,
) -> Result<()> {
    weight.validate()?;
    let output = weight.shape[0] as usize;
    let input = weight.shape[1] as usize;
    let rows = pixels as usize;
    checked_dims(rows, output, input)?;
    ensure!(
        batches > 0
            && weight.shape == [output as u32, input as u32]
            && weight.stride == [input as u64, 1]
            && x != 0
            && y != 0
            && x % 4 == 0
            && y % 4 == 0
            && x_stride > 0
            && y_stride > 0
            && beta.is_finite(),
        "strided F32 linear layout"
    );
    let dense_x = i64::try_from(rows)? * i64::try_from(input)?;
    let dense_y = i64::try_from(rows)? * i64::try_from(output)?;
    ensure!(
        x_stride >= dense_x && y_stride == dense_y,
        "strided F32 linear batch pitch"
    );
    let dense_x_elems = u64::try_from(dense_x)?;
    let x_bytes = u64::from(batches - 1)
        .checked_mul(u64::try_from(x_stride)?)
        .and_then(|lead| lead.checked_add(dense_x_elems))
        .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
        .context("strided F32 activation span overflow")?;
    let y_bytes = u64::from(batches)
        .checked_mul(u64::try_from(y_stride)?)
        .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
        .context("strided F32 output span overflow")?;
    ensure!(
        super::contracts::spans_disjoint(weight.ptr, weight.span_bytes, y, y_bytes)?,
        "strided F32 weight overlaps output"
    );
    ensure!(
        super::contracts::spans_disjoint(x, x_bytes, y, y_bytes)?,
        "strided F32 activation overlaps output"
    );
    let alpha = 1f32;
    unsafe {
        bs::cublasGemmStridedBatchedEx(
            *blas.handle(),
            bs::cublasOperation_t::CUBLAS_OP_T,
            bs::cublasOperation_t::CUBLAS_OP_N,
            output as i32,
            pixels as i32,
            input as i32,
            (&alpha as *const f32).cast(),
            weight.ptr as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            0,
            x as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            x_stride,
            (&beta as *const f32).cast(),
            y as *mut core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            output as i32,
            y_stride,
            i32::try_from(batches)?,
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .result()?;
    }
    Ok(())
}

pub(crate) fn batched_f32_on(
    blas: &CudaBlas,
    left: super::contracts::Tensor<f32, 3>,
    right: super::contracts::Tensor<f32, 3>,
    output: &mut super::contracts::TensorMut<f32, 3>,
    transpose: [bool; 2],
    alpha: f32,
) -> Result<()> {
    use super::contracts::no_overlap;
    for t in [&left, &right, &output.0] {
        t.validate()?;
        ensure!(
            t.stride[2] == 1
                && t.stride[1] >= u64::from(t.shape[2])
                && (t.stride[0] >= u64::from(t.shape[1]) * t.stride[1]
                    || (t.stride[0] == u64::from(t.shape[2])
                        && t.stride[1] >= u64::from(t.shape[0]) * t.stride[0])),
            "F32 batched GEMM row/head stride"
        );
    }
    no_overlap(&left, &output.0, "left", "output")?;
    no_overlap(&right, &output.0, "right", "output")?;
    let [m, k] = if transpose[0] {
        [left.shape[2], left.shape[1]]
    } else {
        [left.shape[1], left.shape[2]]
    };
    let [rk, n] = if transpose[1] {
        [right.shape[2], right.shape[1]]
    } else {
        [right.shape[1], right.shape[2]]
    };
    let batches = left.shape[0];
    ensure!(
        k == rk
            && right.shape[0] == batches
            && output.0.shape == [batches, m, n]
            && alpha.is_finite(),
        "F32 batched GEMM shape/scale mismatch"
    );
    let trans = |value: bool| {
        if value {
            bs::cublasOperation_t::CUBLAS_OP_T
        } else {
            bs::cublasOperation_t::CUBLAS_OP_N
        }
    };
    let beta = 0f32;
    unsafe {
        bs::cublasGemmStridedBatchedEx(
            *blas.handle(),
            trans(transpose[1]),
            trans(transpose[0]),
            i32::try_from(n)?,
            i32::try_from(m)?,
            i32::try_from(k)?,
            (&alpha as *const f32).cast(),
            right.ptr as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            i32::try_from(right.stride[1])?,
            i64::try_from(right.stride[0])?,
            left.ptr as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            i32::try_from(left.stride[1])?,
            i64::try_from(left.stride[0])?,
            (&beta as *const f32).cast(),
            output.0.ptr as *mut core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            i32::try_from(output.0.stride[1])?,
            i64::try_from(output.0.stride[0])?,
            i32::try_from(batches)?,
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .result()?;
    }
    Ok(())
}

impl Blas {
    /// `y = x weight^T + beta y` over `batches` of `pixels` rows. The activation batch stride
    /// may exceed `pixels * input` (the stride-1 pad gap is `2 * input`).
    /// # Safety
    /// Pointers cover the strided matrices.
    /// Their allocations and ordering remain valid until the stream completes.
    pub(crate) unsafe fn linear_f32_strided_batch(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: (u64, i64),
        y: (u64, i64),
        tile: (u32, u32),
        beta: f32,
    ) -> Result<()> {
        unsafe { linear_f32_strided_batch_on(&self.decode, weight, x, y, tile, beta) }
    }

    pub(crate) fn batched_f32(
        &self,
        left: super::contracts::Tensor<f32, 3>,
        right: super::contracts::Tensor<f32, 3>,
        output: &mut super::contracts::TensorMut<f32, 3>,
        transpose: [bool; 2],
        alpha: f32,
    ) -> Result<()> {
        batched_f32_on(&self.decode, left, right, output, transpose, alpha)
    }
}
