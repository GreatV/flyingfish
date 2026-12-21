use super::*;

pub(crate) struct Sampler {
    pub(crate) state: CudaSlice<f32>,
    pub(crate) positive: CudaSlice<f32>,
    pub(crate) negative: Option<CudaSlice<f32>>,
    pub(super) velocity: CudaSlice<f32>,
    pub(super) x0: Option<CudaSlice<f32>>,
    pub(super) positive_x0: Option<CudaSlice<f32>>,
    pub(super) std: Option<CudaSlice<f32>>,
    pub(super) guided: CudaFunction,
    pub(super) convert: CudaFunction,
    pub(super) std_kernel: CudaFunction,
    pub(super) rescale: CudaFunction,
    pub(super) euler: CudaFunction,
}
impl Sampler {
    pub(crate) fn new(d: &Device, noise: &[f32], guided: bool) -> Result<Self> {
        ensure!(
            noise.len() > 1 && noise.iter().all(|x| x.is_finite()),
            "invalid flow noise"
        );
        Self::from_state(d, d.stream.clone_htod(noise)?, guided)
    }
    pub(super) fn from_state(d: &Device, state: CudaSlice<f32>, guided: bool) -> Result<Self> {
        let count = state.len();
        ensure!(count > 1, "invalid flow state extent");
        wait_input(d, &state)?;
        let common = cubin::module(&d.ctx, "q38_common")?;
        let flow = cubin::module(&d.ctx, "flow")?;
        let guided_buffer = |n| -> Result<Option<CudaSlice<f32>>> {
            if guided {
                Ok(Some(d.stream.alloc_zeros(n)?))
            } else {
                Ok(None)
            }
        };
        Ok(Self {
            state,
            positive: d.stream.alloc_zeros(count)?,
            negative: guided_buffer(count)?,
            velocity: d.stream.alloc_zeros(count)?,
            x0: guided_buffer(count)?,
            positive_x0: guided_buffer(count)?,
            std: guided_buffer(2)?,
            guided: common.load_function("guided_euler_f32")?,
            convert: flow.load_function("flow_x0_f32")?,
            std_kernel: cubin::module(&d.ctx, "norm")?.load_function("sample_std_f32")?,
            rescale: flow.load_function("flow_rescale_f32")?,
            euler: flow.load_function("euler_blend_f32")?,
        })
    }
    pub(super) fn convert(
        &self,
        d: &Device,
        input: u64,
        output: u64,
        t: f64,
        inverse: bool,
    ) -> Result<()> {
        let alpha = (1.0f64 - 1e-5) as f32;
        let beta = (1e-5 + (1.0 - 1e-5) * t) as f32;
        unsafe {
            d.stream
                .launch_builder(&self.convert)
                .arg(&self.state)
                .arg(&input)
                .arg(&output)
                .arg(&(self.state.len() as u64))
                .arg(&alpha)
                .arg(&beta)
                .arg(&(inverse as i32))
                .launch(flat(self.state.len()))?;
        }
        Ok(())
    }
    pub(crate) fn step(&mut self, d: &Device, t: f64, next: f64, sparse: bool) -> Result<()> {
        ensure!(
            t.is_finite() && next.is_finite() && next >= 0.0 && next < t && t <= 1.0,
            "invalid Euler time pair"
        );
        let count = self.state.len();
        if let Some(negative) = self.negative.as_ref().filter(|_| (0.6..=1.0).contains(&t)) {
            let x0 = self.x0.as_ref().context("CFG x0 buffer missing")?;
            let positive_x0 = self
                .positive_x0
                .as_ref()
                .context("CFG positive x0 buffer missing")?;
            let std = self.std.as_ref().context("CFG std buffer missing")?;
            unsafe {
                d.stream
                    .launch_builder(&self.guided)
                    .arg(&0u64)
                    .arg(&self.positive)
                    .arg(negative)
                    .arg(&7.5f32)
                    .arg(&0f32)
                    .arg(&(count as i64))
                    .arg(&1i32)
                    .arg(&self.velocity)
                    .launch(flat(count))?;
            }
            self.convert(d, ptr(&self.positive, d), ptr(positive_x0, d), t, false)?;
            self.convert(d, ptr(&self.velocity, d), ptr(x0, d), t, false)?;
            for (i, input) in [positive_x0, x0].into_iter().enumerate() {
                let output = ptr(std, d) + (i * 4) as u64;
                unsafe {
                    d.stream
                        .launch_builder(&self.std_kernel)
                        .arg(input)
                        .arg(&output)
                        .arg(&(count as u64))
                        .arg(&(sparse as i32))
                        .launch(grid(1, 256))?;
                }
            }
            let std_pos = ptr(std, d);
            let std_cfg = std_pos + 4;
            unsafe {
                d.stream
                    .launch_builder(&self.rescale)
                    .arg(x0)
                    .arg(&std_pos)
                    .arg(&std_cfg)
                    .arg(&(count as u64))
                    .arg(&(if sparse { 0.5f32 } else { 0.7f32 }))
                    .launch(flat(count))?;
            }
            self.convert(d, ptr(x0, d), ptr(&self.velocity, d), t, true)?;
        } else {
            d.stream.memcpy_dtod(&self.positive, &mut self.velocity)?;
        }
        unsafe {
            d.stream
                .launch_builder(&self.euler)
                .arg(&self.state)
                .arg(&self.velocity)
                .arg(&(count as u64))
                .arg(&(-(t - next) as f32))
                .arg(&0f32)
                .arg(&1f32)
                .launch(flat(count))?;
        }
        Ok(())
    }
}

pub(crate) fn schedule(sparse: bool, steps: usize) -> Vec<f64> {
    let scale = if sparse { 3.0 } else { 5.0 };
    (0..=steps)
        .map(|i| {
            let t = if i == steps {
                0.0
            } else {
                1.0 + i as f64 * (-1.0 / steps as f64)
            };
            scale * t / (1.0 + (scale - 1.0) * t)
        })
        .collect()
}
impl Flow<bf16> {
    pub fn sample(
        &mut self,
        noise: &[f32],
        positive: &Conditioning,
        negative: Option<&Conditioning>,
    ) -> Result<Vec<f32>> {
        ensure!(noise.iter().all(|x| x.is_finite()), "non-finite flow noise");
        let noise = self.device.stream.clone_htod(noise)?;
        let state = self.sample_state(noise, positive, negative)?;
        Ok(self.device.stream.clone_dtoh(&state)?)
    }
    pub fn sample_device(
        &mut self,
        noise: CudaSlice<f32>,
        positive: &Conditioning,
        negative: Option<&Conditioning>,
    ) -> Result<CudaSlice<f32>> {
        finite_copy(
            &self.device,
            &self.pixal_ops.copy_finite_f32,
            &noise,
            &noise,
        )?;
        self.sample_state(noise, positive, negative)
    }
    pub(super) fn sample_state(
        &mut self,
        noise: CudaSlice<f32>,
        positive: &Conditioning,
        negative: Option<&Conditioning>,
    ) -> Result<CudaSlice<f32>> {
        validate_conditioning_origin(&positive.origin, &self.origin)?;
        ensure!(
            negative.is_none() == self.spec.texture(),
            "sampler conditioning branch mismatch"
        );
        if let Some(negative) = negative {
            validate_conditioning_origin(&negative.origin, &self.origin)?;
        }
        ensure!(
            noise.len() == self.rows * self.spec.out_channels,
            "noise extent differs from flow geometry"
        );
        let times = schedule(self.spec.sparse(), self.steps);
        let model_times: Vec<_> = times[..self.steps]
            .iter()
            .map(|t| (1000.0 * t) as f32)
            .collect();
        self.set_times(&model_times)?;
        let mut sampler = Sampler::from_state(&self.device, noise, !self.spec.texture())?;
        #[cfg(test)]
        let mut calls = [0usize; 2];
        for step in 0..self.steps {
            self.forward(&sampler.state, step, positive, &mut sampler.positive)?;
            #[cfg(test)]
            {
                calls[0] += 1;
            }
            if let Some(negative) = negative.filter(|_| (0.6..=1.0).contains(&times[step])) {
                self.forward(
                    &sampler.state,
                    step,
                    negative,
                    sampler.negative.as_mut().context("CFG buffer missing")?,
                )?;
                #[cfg(test)]
                {
                    calls[1] += 1;
                }
            }
            sampler.step(
                &self.device,
                times[step],
                times[step + 1],
                self.spec.sparse(),
            )?;
        }
        #[cfg(test)]
        flow_call_contract(&self.spec, calls)?;
        if let Some(normalization) = &self.normalization {
            #[cfg(test)]
            let normalized = self.device.stream.clone_dtoh(&sampler.state)?;
            channel_transform(
                &self.device,
                &self.pixal_ops,
                &mut sampler.state,
                [&normalization[1][0], &normalization[1][1]],
                false,
            )?;
            #[cfg(test)]
            transform_contract(
                &self.device,
                &normalized,
                &sampler.state,
                [&normalization[1][0], &normalization[1][1]],
            )?;
        }
        Ok(sampler.state)
    }
}
