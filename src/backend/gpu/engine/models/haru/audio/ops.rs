use super::{Batch, Pairs, Scratch, matrix_at, tensor_at, vector_at};
use crate::backend::gpu::contracts::{RowDomain, SeqRef, TensorMut};
use crate::backend::gpu::engine::models::haru::codec::{matrix, vector};
use crate::backend::gpu::ops::blas::{BatchedLinear, Blas};
use crate::backend::gpu::ops::common::{CommonOpsRef, Ops, RmsOptions, flat};
use crate::backend::gpu::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use crate::models::haru::SCALAR_FEATURES;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream};
use half::bf16;
use std::collections::BTreeMap;
use std::sync::Arc;

/// The device pieces one call uses: the stream, the kernels, the plans, the weights and the rows.
pub(super) struct Site<'a> {
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) common: &'a CommonOpsRef,
    pub(super) ops: &'a Ops,
    pub(super) unscale_kernel: &'a CudaFunction,
    pub(super) features_kernel: &'a CudaFunction,
    pub(super) silu_kernel: &'a CudaFunction,
    pub(super) silu_mul_kernel: &'a CudaFunction,
    pub(super) modulate_kernel: &'a CudaFunction,
    pub(super) gated_add_kernel: &'a CudaFunction,
    pub(super) blas: &'a Blas,
    pub(super) weights: &'a BTreeMap<String, CudaSlice<bf16>>,
    pub(super) pairs: &'a Pairs,
    pub(super) freqs: &'a CudaSlice<f32>,
    pub(super) ones: &'a CudaSlice<bf16>,
    /// The call's rows, and their metadata's address.
    pub(super) rows: usize,
    pub(super) meta: u64,
    /// The most rows a projector call takes: the streams' blocks of the slots.
    pub(super) widest: usize,
    /// The rows' own indices: each row is its entry in the ada tables.
    pub(super) index: &'a CudaSlice<u32>,
    pub(super) scratch: &'a mut Scratch,
    /// A gate's taps: on, and the values written so far.
    #[cfg(test)]
    pub(super) taping: bool,
    #[cfg(test)]
    pub(super) taped: usize,
    #[cfg(test)]
    pub(super) tape: &'a mut CudaSlice<bf16>,
}

impl Site<'_> {
    pub(super) fn weight(&self, name: &str) -> Result<&CudaSlice<bf16>> {
        self.weights
            .get(name)
            .with_context(|| format!("the checkpoint holds no tensor {name}"))
    }

    /// `y = x W^T`: `x [rows, input]` and the weight `[output, input]`.
    pub(super) fn gemm(
        &self,
        weight: &CudaSlice<bf16>,
        shape: (usize, usize, usize),
        x: u64,
        y: u64,
    ) -> Result<()> {
        let (rows, output, input) = shape;
        self.blas.linear_bf16(
            matrix(weight, self.stream, output, input)?,
            matrix_at(x, rows, input)?,
            &mut TensorMut(matrix_at(y, rows, output)?),
        )
    }

    /// `y[b] = x[b] W[b]^T` over a strided batch of `count` matmuls: the weights `[count, output,
    /// input]` beside each other.
    pub(super) fn gemm_batched(
        &self,
        weight: &CudaSlice<bf16>,
        (count, output, input): (usize, usize, usize),
        x: Batch,
        y: Batch,
    ) -> Result<()> {
        let weight = Batch {
            pointer: weight.device_ptr(self.stream).0,
            rows: output,
            stride: (output * input) as u64,
            span: count * output * input,
        };
        self.blas.linear_bf16_batched(
            weight.tensor(count, input)?,
            x.tensor(count, input)?,
            &mut TensorMut(y.tensor(count, output)?),
        )
    }

    /// `y[b] = x[b] W[b]^T + bias[b]` over the two projectors' batch, the bias before the BF16
    /// output round: the weights `[count, output, input]` and the biases `[count, output]`.
    pub(super) fn gemm_projectors(
        &self,
        weight: &CudaSlice<bf16>,
        bias: &CudaSlice<bf16>,
        (output, input): (usize, usize),
        x: Batch,
        y: Batch,
    ) -> Result<()> {
        let count = weight.len() / (output * input);
        let widest = i64::try_from(self.widest)?;
        let shape = BatchedLinear {
            rows: x.rows,
            output,
            input,
            batch: count,
            offsets: [
                i64::try_from(output * input)?,
                widest * i64::try_from(input)?,
                widest * i64::try_from(output)?,
            ],
            bias_stride: i64::try_from(output)?,
        };
        let weight = Batch {
            pointer: weight.device_ptr(self.stream).0,
            rows: output,
            stride: (output * input) as u64,
            span: count * output * input,
        };
        self.blas.linear_biased_batched(
            shape,
            weight.tensor(count, input)?,
            vector_at(bias.device_ptr(self.stream).0, output)?,
            x.tensor(count, input)?,
            &mut TensorMut(y.tensor(count, output)?),
        )
    }

    /// The RMS norm of `x [rows, width]` into `y`.
    pub(super) fn rms(
        &self,
        x: u64,
        weight: &CudaSlice<bf16>,
        y: u64,
        width: usize,
        options: RmsOptions,
    ) -> Result<()> {
        let rows = self.rows;
        let domain = RowDomain {
            meta: SeqRef { ptr: self.meta },
            row_base: 0,
            row_capacity: u32::try_from(rows)?,
        };
        self.common.norm.rms_with(
            self.stream,
            domain,
            tensor_at(x, rows, width)?,
            vector(weight, self.stream, width)?,
            &mut TensorMut(tensor_at(y, rows, width)?),
            options,
        )
    }

    /// `x += y` over `count` values.
    pub(super) fn add(&self, x: u64, y: u64, count: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(&self.ops.residual)
                .arg(&x)
                .arg(&y)
                .arg(&i32::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y = x / scale - bias` in F32 over `count` values, from `x` of BF16 into `y` of F32.
    pub(super) fn unscale(
        &self,
        x: u64,
        y: u64,
        scale: f32,
        bias: f32,
        count: usize,
    ) -> Result<()> {
        ensure!(scale != 0.0, "the latent scale is zero");
        unsafe {
            self.stream
                .launch_builder(self.unscale_kernel)
                .arg(&x)
                .arg(&scale)
                .arg(&bias)
                .arg(&y)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `x = silu(x)` over `count` values.
    pub(super) fn silu(&self, x: u64, count: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.silu_kernel)
                .arg(&x)
                .arg(&i64::try_from(count)?)
                .launch(flat(count))?;
        }
        Ok(())
    }

    /// `y = bf16(silu(gate) * up)`, the product rounded twice.
    pub(super) fn silu_mul(&self, gate: u64, up: u64, y: u64, count: usize) -> Result<()> {
        ensure!(
            count.is_multiple_of(8),
            "a silu product takes a multiple of 8 values, not {count}"
        );
        unsafe {
            self.stream
                .launch_builder(self.silu_mul_kernel)
                .arg(&gate)
                .arg(&up)
                .arg(&y)
                .arg(&i32::try_from(count)?)
                .arg(&0i32)
                .launch(flat(count / 8))?;
        }
        Ok(())
    }

    /// One row a grid row, `ceil(width / 256)` column blocks of 256 threads.
    fn row_launch(rows: usize, width: usize) -> Result<LaunchConfig> {
        Ok(LaunchConfig {
            grid_dim: (u32::try_from(rows)?, u32::try_from(width.div_ceil(256))?, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }

    /// The features of the `rows` scalar values at `values`: a row of `SCALAR_FEATURES` each.
    pub(super) fn features(&self, values: u64, features: u64, rows: usize) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.features_kernel)
                .arg(&values)
                .arg(self.freqs)
                .arg(&features)
                .arg(&i64::try_from(rows)?)
                .launch(flat(rows * SCALAR_FEATURES))?;
        }
        Ok(())
    }

    /// `y = bf16(bf16(x * bf16(1 + scale)) + shift)`: the table row of a row is the one at the
    /// row's own index, `stride` wide.
    pub(super) fn modulate(
        &self,
        x: u64,
        table: (u64, u64),
        y: u64,
        (width, stride): (usize, usize),
    ) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.modulate_kernel)
                .arg(&x)
                .arg(&table.0)
                .arg(&table.1)
                .arg(&self.index.slice(..self.rows))
                .arg(&y)
                .arg(&i32::try_from(self.rows)?)
                .arg(&i32::try_from(width)?)
                .arg(&(stride as u64))
                .arg(&u32::try_from(self.rows)?)
                .launch(Self::row_launch(self.rows, width)?)?;
        }
        Ok(())
    }

    /// `x = bf16(x + bf16(gate * y))`: the gate's table row of a row is the one at the row's own
    /// index, `stride` wide.
    pub(super) fn gated_add(
        &self,
        x: u64,
        y: u64,
        gate: u64,
        (width, stride): (usize, usize),
    ) -> Result<()> {
        unsafe {
            self.stream
                .launch_builder(self.gated_add_kernel)
                .arg(&x)
                .arg(&y)
                .arg(&gate)
                .arg(&self.index.slice(..self.rows))
                .arg(&i32::try_from(self.rows)?)
                .arg(&i32::try_from(width)?)
                .arg(&(stride as u64))
                .arg(&u32::try_from(self.rows)?)
                .launch(Self::row_launch(self.rows, width)?)?;
        }
        Ok(())
    }

    /// A gate's tap: the slot's first `values` values go to the tape.
    #[cfg(test)]
    pub(super) fn tap(
        &mut self,
        slot: fn(&Scratch) -> &CudaSlice<bf16>,
        values: usize,
    ) -> Result<()> {
        if self.taping {
            let offset = self.taped;
            self.taped += values;
            self.stream.memcpy_dtod(
                &slot(self.scratch).slice(..values),
                &mut self.tape.slice_mut(offset..offset + values),
            )?;
        }
        Ok(())
    }
}
