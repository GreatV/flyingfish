use super::{Layer, Runtime, matrix, ptr};
use crate::backend::gpu::contracts::{Tensor, TensorMut};
use crate::backend::gpu::copy::dtod_raw;
use crate::backend::gpu::ops::attention::flash::Shape;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::backend::gpu::{CudaSlice, LaunchConfig, PushKernelArg};
use crate::plan::op_contract::ExecutionPhase;
use anyhow::{Result, ensure};
use half::bf16;

impl Runtime {
    fn linear(
        &self,
        weight: Tensor<bf16, 2>,
        input: &CudaSlice<bf16>,
        output: &CudaSlice<bf16>,
        rows: usize,
    ) -> Result<()> {
        self.blas.linear_typed(
            ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(weight),
            matrix(input, &self.device, rows, weight.shape[1] as usize)?,
            &mut TensorMut(matrix(
                output,
                &self.device,
                rows,
                weight.shape[0] as usize,
            )?),
        )
    }

    fn norm(
        &self,
        input: &CudaSlice<bf16>,
        weight: u64,
        output: &CudaSlice<bf16>,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.norm)
                .arg(&ptr(input, &self.device))
                .arg(&weight)
                .arg(&ptr(output, &self.device))
                .arg(&(rows as i32))
                .arg(&(width as i32))
                .arg(&1e-6f32)
                .launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn add(&self, input: &CudaSlice<bf16>, other: &CudaSlice<bf16>, count: usize) -> Result<()> {
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.residual)
                .arg(&ptr(input, &self.device))
                .arg(&ptr(other, &self.device))
                .arg(&(count as i32))
                .launch(LaunchConfig::for_num_elems(count as u32))?;
        }
        Ok(())
    }

    pub(super) fn layer(&mut self, index: usize, rows: usize) -> Result<()> {
        if let Some(streaming) = &mut self.weights.dense {
            streaming.begin(index, &self.device.stream)?;
        }
        self.layer_compute(index, rows)?;
        if let Some(streaming) = &mut self.weights.dense {
            streaming.end(index, &self.device.stream)?;
        }
        Ok(())
    }

    pub(super) fn layer_compute(&mut self, index: usize, rows: usize) -> Result<()> {
        let layer = &self.layers[index];
        let n = rows * 2;
        self.norm(
            &self.work.hidden,
            layer.norm[0],
            &self.work.normalized,
            n,
            4096,
        )?;
        for (weight, out) in
            layer.matrices[..3]
                .iter()
                .zip([&self.work.q, &self.work.k, &self.work.v])
        {
            self.linear(*weight, &self.work.normalized, out, n)?;
        }
        self.norm(&self.work.q, layer.q_norm, &self.work.q_norm, n * 32, 128)?;
        self.norm(&self.work.k, layer.k_norm, &self.work.k_norm, n * 8, 128)?;
        for branch in 0..2 {
            let (k, v) = &layer.cache[branch];
            let d = &self.device;
            let q = ptr(&self.work.q_norm, d) + (branch * rows * 4096 * 2) as u64;
            let key = ptr(&self.work.k_norm, d) + (branch * rows * 1024 * 2) as u64;
            let value = ptr(&self.work.v, d) + (branch * rows * 1024 * 2) as u64;
            unsafe {
                d.stream
                    .launch_builder(&self.kernels.rotary_device)
                    .arg(&q)
                    .arg(&key)
                    .arg(&value)
                    .arg(&ptr(k, d))
                    .arg(&ptr(v, d))
                    .arg(&ptr(&self.table, d))
                    .arg(&ptr(&self.cursor, d))
                    .arg(&(rows as i32))
                    .arg(&32i32)
                    .arg(&8i32)
                    .arg(&128i32)
                    .arg(&128i32)
                    .arg(&(self.capacity as i32))
                    .launch(LaunchConfig::for_num_elems((rows * 40 * 128) as u32))?;
                dtod_raw(ptr(&self.work.branch_q, d), q, rows * 4096 * 2, &d.stream)?;
            }
            self.flash.run(
                &self.work.branch_q,
                4096,
                k,
                v,
                &mut self.work.branch_out,
                Shape {
                    rows,
                    start: self.position,
                    capacity: self.capacity,
                    q_heads: 32,
                    kv_heads: 8,
                    head_dim: 128,
                    causal: true,
                    window_left: None,
                },
            )?;
            unsafe {
                dtod_raw(
                    ptr(&self.work.attention, d) + (branch * rows * 4096 * 2) as u64,
                    ptr(&self.work.branch_out, d),
                    rows * 4096 * 2,
                    &d.stream,
                )?;
            }
        }
        self.finish_layer(layer, n)
    }

    fn finish_layer(&self, layer: &Layer, n: usize) -> Result<()> {
        let width = layer.matrices[4].shape[0] as usize;
        self.linear(
            layer.matrices[3],
            &self.work.attention,
            &self.work.projected,
            n,
        )?;
        self.add(&self.work.hidden, &self.work.projected, n * 4096)?;
        self.norm(
            &self.work.hidden,
            layer.norm[1],
            &self.work.normalized,
            n,
            4096,
        )?;
        self.linear(layer.matrices[4], &self.work.normalized, &self.work.gate, n)?;
        self.linear(layer.matrices[5], &self.work.normalized, &self.work.up, n)?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.silu)
                .arg(&ptr(&self.work.gate, &self.device))
                .arg(&ptr(&self.work.up, &self.device))
                .arg(&ptr(&self.work.activated, &self.device))
                .arg(&((n * width) as i32))
                .arg(&0i32)
                .launch(LaunchConfig::for_num_elems((n * width) as u32))?;
        }
        self.linear(
            layer.matrices[6],
            &self.work.activated,
            &self.work.projected,
            n,
        )?;
        self.add(&self.work.hidden, &self.work.projected, n * 4096)?;
        Ok(())
    }

    fn depth_layer(&mut self, index: usize, rows: usize, start: usize) -> Result<()> {
        let layer = &self.depth.layers[index];
        let n = 2 * rows;
        self.norm(
            &self.work.hidden,
            layer.norm[0],
            &self.work.normalized,
            n,
            4096,
        )?;
        for (weight, out) in
            layer.matrices[..3]
                .iter()
                .zip([&self.work.q, &self.work.k, &self.work.v])
        {
            self.linear(*weight, &self.work.normalized, out, n)?;
        }
        for branch in 0..2 {
            let (k, v) = &layer.cache[branch];
            let d = &self.device;
            let offset = (branch * rows * 4096 * 2) as u64;
            let q = ptr(&self.work.q, d) + offset;
            let key = ptr(&self.work.k, d) + offset;
            let value = ptr(&self.work.v, d) + offset;
            unsafe {
                d.stream
                    .launch_builder(&self.kernels.rotary)
                    .arg(&q)
                    .arg(&key)
                    .arg(&value)
                    .arg(&ptr(k, d))
                    .arg(&ptr(v, d))
                    .arg(&0u64)
                    .arg(&(start as i32))
                    .arg(&(rows as i32))
                    .arg(&16i32)
                    .arg(&16i32)
                    .arg(&256i32)
                    .arg(&0i32)
                    .arg(&16i32)
                    .launch(LaunchConfig::for_num_elems((rows * 32 * 256) as u32))?;
                dtod_raw(ptr(&self.work.branch_q, d), q, rows * 4096 * 2, &d.stream)?;
            }
            self.depth.flash.run(
                &self.work.branch_q,
                4096,
                k,
                v,
                &mut self.work.branch_out,
                Shape {
                    rows,
                    start,
                    capacity: 16,
                    q_heads: 16,
                    kv_heads: 16,
                    head_dim: 256,
                    causal: true,
                    window_left: None,
                },
            )?;
            unsafe {
                dtod_raw(
                    ptr(&self.work.attention, d) + offset,
                    ptr(&self.work.branch_out, d),
                    rows * 4096 * 2,
                    &d.stream,
                )?;
            }
        }
        self.finish_layer(layer, n)
    }

    pub(super) fn project_depth(&self, input: &CudaSlice<bf16>, position: usize) -> Result<()> {
        ensure!(position < 8, "depth projection position");
        self.linear(self.depth.projection, input, &self.work.projected, 2)?;
        for branch in 0..2 {
            unsafe {
                dtod_raw(
                    ptr(&self.depth.sequence, &self.device)
                        + ((branch * 8 + position) * 4096 * 2) as u64,
                    ptr(&self.work.projected, &self.device) + (branch * 4096 * 2) as u64,
                    4096 * 2,
                    &self.device.stream,
                )?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn depth_embed(&mut self, code: u32, table: u64) -> Result<()> {
        self.device
            .stream
            .memcpy_htod(&[code, code], &mut self.work.ids.slice_mut(..2))?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.embed)
                .arg(&table)
                .arg(&ptr(&self.work.ids, &self.device))
                .arg(&ptr(&self.work.hidden, &self.device))
                .arg(&2i32)
                .arg(&4096i32)
                .launch(LaunchConfig::for_num_elems(8192))?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn depth_begin(&mut self, semantic: u32) -> Result<()> {
        ensure!(semantic < 16384, "depth semantic code out of range");
        self.depth.position = 0;
        self.project_depth(&self.work.last, 0)?;
        self.depth_embed(semantic + 151675, self.embeddings)?;
        self.project_depth(&self.work.hidden, 1)
    }

    #[cfg(test)]
    pub(super) fn depth_append(&mut self, codebook: usize, code: u32) -> Result<()> {
        ensure!(
            (1..7).contains(&codebook) && code < 1024,
            "depth codebook/offset range"
        );
        self.depth_embed(code + ((codebook - 1) * 1024) as u32, self.depth.embeddings)?;
        self.project_depth(&self.work.hidden, codebook + 1)
    }

    pub(super) fn depth_step(&mut self, codebook: usize, cached: bool) -> Result<()> {
        ensure!(
            (1..=7).contains(&codebook)
                && self.depth.position == if codebook == 1 { 0 } else { codebook },
            "depth cache order/reset"
        );
        let start = if cached { self.depth.position } else { 0 };
        let end = codebook + 1;
        let rows = end - start;
        for branch in 0..2 {
            let destination =
                ptr(&self.work.hidden, &self.device) + (branch * rows * 4096 * 2) as u64;
            unsafe {
                dtod_raw(
                    destination,
                    ptr(&self.depth.sequence, &self.device)
                        + ((branch * 8 + start) * 4096 * 2) as u64,
                    rows * 4096 * 2,
                    &self.device.stream,
                )?;
                self.device
                    .stream
                    .launch_builder(&self.kernels.residual)
                    .arg(&destination)
                    .arg(&(self.depth.positions + (start * 4096 * 2) as u64))
                    .arg(&((rows * 4096) as i32))
                    .launch(LaunchConfig::for_num_elems((rows * 4096) as u32))?;
            }
        }
        for layer in 0..4 {
            self.depth_layer(layer, rows, start)?;
        }
        self.norm(
            &self.work.hidden,
            self.depth.norm,
            &self.work.normalized,
            2 * rows,
            4096,
        )?;
        for branch in 0..2 {
            unsafe {
                dtod_raw(
                    ptr(&self.depth.outputs, &self.device)
                        + ((branch * 8 + start) * 4096 * 2) as u64,
                    ptr(&self.work.normalized, &self.device) + (branch * rows * 4096 * 2) as u64,
                    rows * 4096 * 2,
                    &self.device.stream,
                )?;
                dtod_raw(
                    ptr(&self.depth.last, &self.device) + (branch * 4096 * 2) as u64,
                    ptr(&self.work.normalized, &self.device)
                        + ((branch * rows + rows - 1) * 4096 * 2) as u64,
                    4096 * 2,
                    &self.device.stream,
                )?;
            }
        }
        self.linear(
            self.depth.heads[codebook - 1],
            &self.depth.last,
            &self.depth.logits,
            2,
        )?;
        self.depth.position = end;
        Ok(())
    }

    fn forward(&mut self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.chunk && self.position + rows <= self.capacity,
            "AR global cache capacity"
        );
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.cursor)?;
        for index in 0..self.layers.len() {
            self.layer(index, rows)?;
        }
        self.finish_global(rows)?;
        self.position += rows;
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.cursor)?;
        Ok(())
    }

    pub(super) fn finish_global(&self, rows: usize) -> Result<()> {
        self.norm(
            &self.work.hidden,
            self.norm_weight,
            &self.work.normalized,
            rows * 2,
            4096,
        )?;
        for branch in 0..2 {
            unsafe {
                dtod_raw(
                    ptr(&self.work.last, &self.device) + (branch * 4096 * 2) as u64,
                    ptr(&self.work.normalized, &self.device)
                        + ((branch * rows + rows - 1) * 4096 * 2) as u64,
                    4096 * 2,
                    &self.device.stream,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn prefill(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(
            self.position == 0 && ids.len().is_multiple_of(2),
            "AR paired prompt/reset contract"
        );
        let prompt = ids.len() / 2;
        ensure!(
            prompt > 0
                && prompt <= 5000
                && prompt < self.capacity
                && ids.iter().all(|&id| id < 200000),
            "AR prompt extent/token"
        );
        for start in (0..prompt).step_by(self.chunk) {
            let rows = self.chunk.min(prompt - start);
            let mut pair = Vec::with_capacity(2 * rows);
            for branch in 0..2 {
                pair.extend_from_slice(
                    &ids[branch * prompt + start..branch * prompt + start + rows],
                );
            }
            self.device
                .stream
                .memcpy_htod(&pair, &mut self.work.ids.slice_mut(..pair.len()))?;
            unsafe {
                self.device
                    .stream
                    .launch_builder(&self.kernels.embed)
                    .arg(&self.embeddings)
                    .arg(&ptr(&self.work.ids, &self.device))
                    .arg(&ptr(&self.work.hidden, &self.device))
                    .arg(&((rows * 2) as i32))
                    .arg(&4096i32)
                    .launch(LaunchConfig::for_num_elems((rows * 2 * 4096) as u32))?;
            }
            self.forward(rows)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn feedback(&mut self, values: &[bf16]) -> Result<()> {
        ensure!(values.len() == 8192, "AR paired feedback shape");
        self.device
            .stream
            .memcpy_htod(values, &mut self.work.hidden.slice_mut(..8192))?;
        self.forward(1)
    }

    pub(super) fn head(&self) -> Result<()> {
        self.linear(self.head_weight, &self.work.last, &self.work.logits, 2)
    }

    #[cfg(test)]
    pub(super) fn logits(&self) -> Result<Vec<f32>> {
        self.head()?;
        Ok(self
            .device
            .stream
            .clone_dtoh(&self.work.logits)?
            .into_iter()
            .map(f32::from)
            .collect())
    }

    #[cfg(test)]
    pub(super) fn hidden(&self) -> Result<Vec<f32>> {
        Ok(self
            .device
            .stream
            .clone_dtoh(&self.work.last)?
            .into_iter()
            .map(f32::from)
            .collect())
    }

    #[cfg(test)]
    pub(super) fn kv_tail(&self, layer: usize, keys: bool) -> Result<Vec<f32>> {
        ensure!(
            layer < self.layers.len() && self.position > 0,
            "AR KV snapshot index"
        );
        let mut values = Vec::with_capacity(2048);
        for (k, v) in &self.layers[layer].cache {
            let buffer = if keys { k } else { v };
            for head in 0..8 {
                let offset = (head * self.capacity + self.position - 1) * 128;
                values.extend(
                    self.device
                        .stream
                        .clone_dtoh(&buffer.slice(offset..offset + 128))?
                        .into_iter()
                        .map(f32::from),
                );
            }
        }
        Ok(values)
    }
}
