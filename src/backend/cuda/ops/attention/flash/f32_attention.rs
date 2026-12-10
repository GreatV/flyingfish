#[cfg(feature = "cuda")]
use std::cell::Cell;
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::backend::gpu::{CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
#[cfg(feature = "cuda")]
use anyhow::{Context, Result, ensure};

#[cfg(feature = "cuda")]
pub(crate) struct F32Mask {
    pub(crate) causal: bool,
    pub(crate) valid_keys: u32,
    pub(crate) query_base: u32,
    pub(crate) window: u32,
}

#[cfg(feature = "cuda")]
pub(crate) struct F32Attention {
    stream: Arc<CudaStream>,
    geometry: [u32; 5],
    tile: u32,
    key_chunk: u32,
    partials: CudaSlice<f32>,
    sum_parts: CudaFunction,
    scores: CudaSlice<f32>,
    probabilities: CudaSlice<f32>,
    softmax: CudaFunction,
    masked_softmax: CudaFunction,
    length_query: Cell<u64>,
    length_valid: Cell<u64>,
    #[cfg(test)]
    strided_n: Cell<u64>,
    #[cfg(test)]
    masked_softmax_n: Cell<u64>,
    #[cfg(test)]
    softmax_n: Cell<u64>,
    #[cfg(test)]
    sum_n: Cell<u64>,
}

#[cfg(feature = "cuda")]
impl F32Attention {
    pub(crate) fn workspace_bytes(&self) -> usize {
        (self.partials.len() + self.scores.len() + self.probabilities.len()) * size_of::<f32>()
    }
    /// Query rows processed per workspace pass.
    pub(crate) fn tile(&self) -> u32 {
        self.tile
    }
    pub(crate) fn required_bytes(geometry: [u32; 5]) -> Result<usize> {
        let (bytes, _, _) = Self::row_bytes(geometry)?;
        bytes
            .checked_mul((geometry[1] as usize).min(128))
            .context("F32 attention full tile overflow")
    }
    fn row_bytes(geometry: [u32; 5]) -> Result<(usize, u32, u32)> {
        let [heads, _, keys, dim, value_dim] = geometry;
        ensure!(
            geometry.iter().all(|&d| d > 0) && dim.is_multiple_of(4) && value_dim.is_multiple_of(4),
            "F32 attention dimensions"
        );
        let key_chunk = keys.div_ceil(32).max(512).next_multiple_of(4);
        let parts = keys.div_ceil(key_chunk);
        let row_bytes = usize::try_from(heads)?
            .checked_mul((keys as usize) * 8 + (parts as usize) * (value_dim as usize) * 4)
            .context("F32 attention workspace overflow")?;
        Ok((row_bytes, key_chunk, parts))
    }
    pub(crate) fn new(
        stream: Arc<CudaStream>,
        geometry: [u32; 5],
        workspace_bytes: usize,
    ) -> Result<Self> {
        let [heads, queries, keys, _, value_dim] = geometry;
        let (row_bytes, key_chunk, parts) = Self::row_bytes(geometry)?;
        let tile = u32::try_from((workspace_bytes / row_bytes).min(queries as usize).min(128))?;
        ensure!(
            tile > 0,
            "F32 attention needs at least {row_bytes} workspace bytes; available {workspace_bytes}"
        );
        let elements = (heads as usize) * (keys as usize) * (tile as usize);
        let partial_elements =
            (heads as usize) * (tile as usize) * (value_dim as usize) * (parts as usize);
        let sample = super::super::super::super::engine::cubin::module(stream.context(), "sample")?;
        let softmax = sample.load_function("softmax_rows_dual")?;
        let masked_softmax = sample.load_function("masked_softmax_rows_f32")?;
        Ok(Self {
            geometry,
            tile,
            key_chunk,
            partials: stream.alloc_zeros(partial_elements)?,
            sum_parts: super::super::super::super::engine::cubin::module(
                stream.context(),
                "vision_ops",
            )?
            .load_function("sum_parts_f32")?,
            scores: stream.alloc_zeros(elements)?,
            probabilities: stream.alloc_zeros(elements)?,
            softmax,
            masked_softmax,
            stream,
            length_query: Cell::new(0),
            length_valid: Cell::new(0),
            #[cfg(test)]
            strided_n: Cell::new(0),
            #[cfg(test)]
            masked_softmax_n: Cell::new(0),
            #[cfg(test)]
            softmax_n: Cell::new(0),
            #[cfg(test)]
            sum_n: Cell::new(0),
        })
    }
    pub(crate) fn set_length_device(&self, query_base: u64, valid_keys: u64) {
        self.length_query.set(query_base);
        self.length_valid.set(valid_keys);
    }
    #[cfg(test)]
    pub(crate) fn attention_launches(&self) -> [u64; 4] {
        [
            self.strided_n.get(),
            self.masked_softmax_n.get(),
            self.softmax_n.get(),
            self.sum_n.get(),
        ]
    }
    #[cfg(test)]
    pub(crate) fn set_attention_launches(&self, counts: [u64; 4]) {
        self.strided_n.set(counts[0]);
        self.masked_softmax_n.set(counts[1]);
        self.softmax_n.set(counts[2]);
        self.sum_n.set(counts[3]);
    }
    pub(crate) fn issued_launches(&self, queries: u32, keys: u32, mask: &F32Mask) -> Result<u64> {
        let [_, cap_queries, cap_keys, _, _] = self.geometry;
        ensure!(
            queries > 0 && queries <= cap_queries && keys > 0 && keys <= cap_keys,
            "F32 attention launch count shape"
        );
        if mask.valid_keys == 0 || mask.valid_keys > keys {
            anyhow::bail!("F32 attention launch count keys");
        }
        let parts = u64::from(keys.div_ceil(self.key_chunk));
        Ok(u64::from(queries.div_ceil(self.tile)) * (3 + parts))
    }
    pub(crate) fn run(
        &self,
        blas: &super::super::super::super::ops::blas::Blas,
        q: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        k: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        v: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        output: &mut super::super::super::super::engine::contracts::TensorMut<f32, 3>,
        mask: F32Mask,
    ) -> Result<()> {
        self.execute(
            |left, right, out, transpose, alpha| {
                blas.batched_f32(left, right, out, transpose, alpha)
            },
            q,
            k,
            v,
            output,
            mask,
        )
    }
    pub(crate) fn run_cublas(
        &self,
        blas: &cudarc::cublas::CudaBlas,
        q: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        k: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        v: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        output: &mut super::super::super::super::engine::contracts::TensorMut<f32, 3>,
        mask: F32Mask,
    ) -> Result<()> {
        self.execute(
            |left, right, out, transpose, alpha| {
                super::super::super::super::ops::blas::batched_f32_on(
                    blas, left, right, out, transpose, alpha,
                )
            },
            q,
            k,
            v,
            output,
            mask,
        )
    }
    fn execute(
        &self,
        mut gemm: impl FnMut(
            super::super::super::super::engine::contracts::Tensor<f32, 3>,
            super::super::super::super::engine::contracts::Tensor<f32, 3>,
            &mut super::super::super::super::engine::contracts::TensorMut<f32, 3>,
            [bool; 2],
            f32,
        ) -> Result<()>,
        q: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        k: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        v: super::super::super::super::engine::contracts::Tensor<f32, 3>,
        output: &mut super::super::super::super::engine::contracts::TensorMut<f32, 3>,
        mask: F32Mask,
    ) -> Result<()> {
        use super::super::super::super::engine::contracts::Tensor;
        use super::super::super::super::engine::contracts::TensorMut;
        use super::super::super::super::engine::contracts::no_overlap;
        let [heads, cap_queries, cap_keys, dim, value_dim] = self.geometry;
        let F32Mask {
            causal,
            valid_keys,
            query_base,
            window,
        } = mask;
        let queries = q.shape[1];
        let keys = k.shape[1];
        if valid_keys == 0 || valid_keys > keys {
            ensure!(
                !(causal && valid_keys == 0),
                "F32 attention causal query has no finite key"
            );
            anyhow::bail!("F32 attention valid_keys {valid_keys} keys {keys}");
        }
        ensure!(
            queries > 0
                && queries <= cap_queries
                && keys > 0
                && keys <= cap_keys
                && q.shape == [heads, queries, dim]
                && k.shape == [heads, keys, dim]
                && v.shape == [heads, keys, value_dim]
                && output.0.shape == [heads, queries, value_dim],
            "F32 attention shape changed after setup"
        );
        no_overlap(&q, &output.0, "q", "output")?;
        no_overlap(&k, &output.0, "k", "output")?;
        no_overlap(&v, &output.0, "v", "output")?;
        ensure!(
            output.0.stride[2] == 1
                && output.0.stride[1] >= u64::from(value_dim)
                && (output.0.stride[0] >= u64::from(queries) * output.0.stride[1]
                    || (output.0.stride[0] == u64::from(value_dim)
                        && output.0.stride[1] >= u64::from(heads) * output.0.stride[0])),
            "F32 attention output row/head stride"
        );
        let slice = |t: Tensor<f32, 3>, start: u32, rows: u32| -> Result<Tensor<f32, 3>> {
            t.validate()?;
            let offset = u64::from(start)
                .checked_mul(t.stride[1])
                .and_then(|n| n.checked_mul(4))
                .context("F32 attention tile offset overflow")?;
            unsafe {
                Tensor::new(
                    t.ptr
                        .checked_add(offset)
                        .context("F32 attention tile pointer overflow")?,
                    [t.shape[0], rows, t.shape[2]],
                    t.stride,
                    t.span_bytes
                        .checked_sub(offset)
                        .context("F32 attention tile exceeds span")?,
                )
            }
        };
        let query_dev = self.length_query.get();
        let valid_dev = self.length_valid.get();
        for start in (0..queries).step_by(self.tile as usize) {
            let rows = self.tile.min(queries - start);
            let stride = [u64::from(rows) * u64::from(keys), u64::from(keys), 1];
            let shape = [heads, rows, keys];
            let scores = unsafe {
                Tensor::new(
                    self.scores.device_ptr(&self.stream).0,
                    shape,
                    stride,
                    self.scores.len() as u64 * 4,
                )?
            };
            let probabilities: Tensor<f32, 3> = unsafe {
                Tensor::new(
                    self.probabilities.device_ptr(&self.stream).0,
                    shape,
                    stride,
                    self.probabilities.len() as u64 * 4,
                )?
            };
            #[cfg(test)]
            self.strided_n.set(self.strided_n.get() + 1);
            gemm(
                slice(q, start, rows)?,
                k,
                &mut TensorMut(scores),
                [false, true],
                (dim as f32).sqrt().recip(),
            )?;
            let softmax_rows = heads
                .checked_mul(rows)
                .context("F32 attention softmax rows overflow")?;
            let launch = super::super::super::super::ops::common::grid(softmax_rows as usize, 256);
            if causal || valid_keys != keys || window != 0 {
                let query_index = query_base
                    .checked_add(start)
                    .context("F32 attention query_base overflow")?;
                unsafe {
                    self.stream
                        .launch_builder(&self.masked_softmax)
                        .arg(&scores.ptr)
                        .arg(&probabilities.ptr)
                        .arg(&rows)
                        .arg(&keys)
                        .arg(&query_index)
                        .arg(&valid_keys)
                        .arg(&u32::from(causal))
                        .arg(&window)
                        .arg(&query_dev)
                        .arg(&valid_dev)
                        .launch(launch)?;
                }
                #[cfg(test)]
                self.masked_softmax_n.set(self.masked_softmax_n.get() + 1);
            } else {
                unsafe {
                    self.stream
                        .launch_builder(&self.softmax)
                        .arg(&scores.ptr)
                        .arg(&probabilities.ptr)
                        .arg(&0u64)
                        .arg(&i32::try_from(softmax_rows)?)
                        .arg(&i64::from(keys))
                        .launch(launch)?;
                }
                #[cfg(test)]
                self.softmax_n.set(self.softmax_n.get() + 1);
            }
            let part_elements = u64::from(heads) * u64::from(rows) * u64::from(value_dim);
            for (part, first) in (0..keys).step_by(self.key_chunk as usize).enumerate() {
                let columns = self.key_chunk.min(keys - first);
                let left = unsafe {
                    Tensor::new(
                        probabilities.ptr + u64::from(first) * 4,
                        [heads, rows, columns],
                        probabilities.stride,
                        probabilities.span_bytes - u64::from(first) * 4,
                    )?
                };
                let offset = part as u64 * part_elements * 4;
                let partial = unsafe {
                    Tensor::new(
                        self.partials.device_ptr(&self.stream).0 + offset,
                        [heads, rows, value_dim],
                        [
                            u64::from(rows) * u64::from(value_dim),
                            u64::from(value_dim),
                            1,
                        ],
                        self.partials.len() as u64 * 4 - offset,
                    )?
                };
                #[cfg(test)]
                self.strided_n.set(self.strided_n.get() + 1);
                gemm(
                    left,
                    slice(v, first, columns)?,
                    &mut TensorMut(partial),
                    [false, false],
                    1.0,
                )?;
            }
            let destination = slice(output.0, start, rows)?;
            unsafe {
                self.stream
                    .launch_builder(&self.sum_parts)
                    .arg(&self.partials)
                    .arg(&destination.ptr)
                    .arg(&keys.div_ceil(self.key_chunk))
                    .arg(&heads)
                    .arg(&rows)
                    .arg(&value_dim)
                    .arg(&destination.stride[0])
                    .arg(&destination.stride[1])
                    .launch(super::super::super::super::ops::common::grid(
                        part_elements.div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
            #[cfg(test)]
            self.sum_n.set(self.sum_n.get() + 1);
        }
        Ok(())
    }
}
