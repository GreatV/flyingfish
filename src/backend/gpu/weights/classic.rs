#[cfg(any(feature = "cuda", feature = "rocm"))]
use super::DenseStreaming;
use super::{Loader, StoredTensor, WeightCatalog};
#[cfg(feature = "cuda")]
use crate::backend::gpu::{CudaSlice, CudaStream};
use crate::format::checkpoint::TensorManifest;
use crate::model_spec::config::Config;
#[cfg(feature = "cuda")]
use anyhow::bail;
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
#[cfg(feature = "cuda")]
use half::bf16;
#[cfg(feature = "cuda")]
use std::sync::Arc;
use std::{collections::BTreeMap, path::Path};

/// Fused projection groups of one classic decoder layer, derived from Config.
/// qkv is `[qkv_dim, hidden]` in `[q; k; v]` order; gu is
/// `[2 * intermediate, hidden]` in `[gate; up]` order.
pub(crate) struct ClassicFused {
    pub qkv: [(String, Vec<usize>); 3],
    pub gu: [(String, Vec<usize>); 2],
}

impl ClassicFused {
    pub(crate) fn new(c: &Config, layer: usize) -> Self {
        let prefix = format!("model.layers.{layer}");
        let h = c.hidden_size;
        let kv = c.kv_dim();
        let f = c.intermediate_size;
        Self {
            qkv: [
                (format!("{prefix}.self_attn.q_proj.weight"), vec![h, h]),
                (format!("{prefix}.self_attn.k_proj.weight"), vec![kv, h]),
                (format!("{prefix}.self_attn.v_proj.weight"), vec![kv, h]),
            ],
            gu: [
                (format!("{prefix}.mlp.gate_proj.weight"), vec![f, h]),
                (format!("{prefix}.mlp.up_proj.weight"), vec![f, h]),
            ],
        }
    }

    /// Rejects any q/k/v or gate/up reorder. Call before binding the fused groups.
    pub(crate) fn validate(&self, layer: usize) -> Result<()> {
        let prefix = format!("model.layers.{layer}");
        let want_qkv = [
            format!("{prefix}.self_attn.q_proj.weight"),
            format!("{prefix}.self_attn.k_proj.weight"),
            format!("{prefix}.self_attn.v_proj.weight"),
        ];
        let want_gu = [
            format!("{prefix}.mlp.gate_proj.weight"),
            format!("{prefix}.mlp.up_proj.weight"),
        ];
        ensure!(
            self.qkv.iter().map(|p| &p.0).eq(want_qkv.iter()),
            "classic qkv binding out of order at layer {layer}"
        );
        ensure!(
            self.gu.iter().map(|p| &p.0).eq(want_gu.iter()),
            "classic gate/up binding out of order at layer {layer}"
        );
        Ok(())
    }
}

pub(super) fn classic_qkv_name(layer: usize) -> String {
    format!("model.layers.{layer}.self_attn.qkv_proj.weight")
}

pub(super) fn classic_gu_name(layer: usize) -> String {
    format!("model.layers.{layer}.mlp.gu_proj.weight")
}

#[cfg(feature = "cuda")]
fn slice_stream(s: &CudaSlice<bf16>) -> &Arc<CudaStream> {
    s.stream()
}

pub(super) fn classic_order(
    dir: &Path,
    spec: &crate::model_spec::ModelSpec,
) -> Result<Option<Vec<Vec<String>>>> {
    if spec.architecture != crate::model_spec::Architecture::Llama
        || spec.linear_format != crate::model_spec::LinearFormat::Bf16
    {
        return Ok(None);
    }
    let c = Config::read(dir)?;
    let mut order = Vec::with_capacity(spec.layers.len());
    for layer in 0..spec.layers.len() {
        let fused = ClassicFused::new(&c, layer);
        fused.validate(layer)?;
        let p = format!("model.layers.{layer}");
        let names = vec![
            fused.qkv[0].0.clone(),
            fused.qkv[1].0.clone(),
            fused.qkv[2].0.clone(),
            fused.gu[0].0.clone(),
            fused.gu[1].0.clone(),
            format!("{p}.self_attn.o_proj.weight"),
            format!("{p}.mlp.down_proj.weight"),
        ];
        crate::format::checkpoint::validate_classic_order(layer, &names)?;
        order.push(names);
    }
    Ok(Some(order))
}

pub(super) fn classic_fused_specs(
    manifest: &TensorManifest,
    order: &[String],
    layer: usize,
) -> Result<ClassicFused> {
    ensure!(
        order.len() == 7,
        "classic layer {layer} has {} projections",
        order.len()
    );
    let shape = |index: usize| -> Result<Vec<usize>> {
        Ok(manifest
            .entries
            .get(&order[index])
            .with_context(|| format!("classic tensor {} missing", order[index]))?
            .shape
            .clone())
    };
    let fused = ClassicFused {
        qkv: [
            (order[0].clone(), shape(0)?),
            (order[1].clone(), shape(1)?),
            (order[2].clone(), shape(2)?),
        ],
        gu: [(order[3].clone(), shape(3)?), (order[4].clone(), shape(4)?)],
    };
    fused.validate(layer)?;
    Ok(fused)
}

pub(super) fn emit_classic_resident(
    loader: &mut Loader<'_>,
    tensors: &mut BTreeMap<String, StoredTensor>,
    manifest: &TensorManifest,
    order: &[String],
    layer: usize,
) -> Result<()> {
    let fused = classic_fused_specs(manifest, order, layer)?;
    let qkv = loader.load(&fused.qkv)?;
    let gu = loader.load(&fused.gu)?;
    tensors.insert(classic_qkv_name(layer), StoredTensor::Bf16(qkv));
    tensors.insert(classic_gu_name(layer), StoredTensor::Bf16(gu));
    for name in &order[5..] {
        let entry = manifest
            .entries
            .get(name)
            .with_context(|| format!("classic tensor {name} missing"))?;
        tensors.insert(
            name.clone(),
            StoredTensor::load(loader, name, entry, false)?,
        );
    }
    Ok(())
}

pub(crate) struct ClassicCatalog {
    pub(super) order: Vec<Vec<String>>,
    #[cfg(feature = "cuda")]
    pub(super) bindings: Vec<ClassicLayer>,
}

#[cfg(feature = "cuda")]
pub(crate) struct ClassicLayer {
    pub qkv: crate::backend::gpu::ops::linear::LinearWeightRef,
    pub o: crate::backend::gpu::ops::linear::LinearWeightRef,
    pub gu: crate::backend::gpu::ops::linear::LinearWeightRef,
    pub down: crate::backend::gpu::ops::linear::LinearWeightRef,
    pub input_norm: crate::backend::gpu::contracts::Tensor<bf16, 1>,
    pub post_norm: crate::backend::gpu::contracts::Tensor<bf16, 1>,
}

#[cfg(feature = "cuda")]
pub(crate) struct SlotWeight<'a> {
    ptr: u64,
    len: usize,
    stream: &'a Arc<CudaStream>,
}

#[cfg(feature = "cuda")]
impl<'a> SlotWeight<'a> {
    pub(crate) fn new(
        weight: crate::backend::gpu::ops::linear::LinearWeightRef,
        stream: &'a Arc<CudaStream>,
    ) -> Result<Self> {
        let crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(tensor) = weight else {
            bail!("classic streamed weight is not BF16");
        };
        let len = usize::try_from(tensor.shape[0])?
            .checked_mul(usize::try_from(tensor.shape[1])?)
            .context("classic slot element count overflow")?;
        Ok(Self {
            ptr: tensor.ptr,
            len,
            stream,
        })
    }
}

#[cfg(feature = "cuda")]
impl cudarc::driver::DeviceSlice<bf16> for SlotWeight<'_> {
    fn len(&self) -> usize {
        self.len
    }
    fn stream(&self) -> &Arc<CudaStream> {
        self.stream
    }
}

#[cfg(feature = "cuda")]
impl cudarc::driver::DevicePtr<bf16> for SlotWeight<'_> {
    fn device_ptr<'b>(
        &'b self,
        _stream: &'b CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'b>) {
        (self.ptr, cudarc::driver::SyncOnDrop::Record(None))
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) fn emit_classic_streamed(
    loader: &mut Loader<'_>,
    tensors: &mut BTreeMap<String, StoredTensor>,
    dense: &mut DenseStreaming,
    manifest: &TensorManifest,
    order: &[String],
    offsets: &mut [usize],
    layer: usize,
) -> Result<()> {
    classic_fused_specs(manifest, order, layer)?;
    let mut qkv: Option<(u64, usize)> = None;
    let mut gu: Option<(u64, usize)> = None;
    for (index, name) in order.iter().enumerate() {
        let entry = manifest
            .entries
            .get(name)
            .with_context(|| format!("classic tensor {name} missing"))?;
        let offset = offsets[layer];
        let pointer = dense.pointer(layer, offset, entry.bytes)?;
        offsets[layer] = offset
            .checked_add(entry.bytes)
            .context("classic dense offset overflow")?;
        dense.defer(loader, name, entry, layer, offset)?;
        match index {
            0 => qkv = Some((pointer, entry.bytes)),
            1 | 2 => {
                let (base, bytes) = qkv.context("classic qkv group missing")?;
                qkv = Some((base, bytes + entry.bytes));
            }
            3 => gu = Some((pointer, entry.bytes)),
            4 => {
                let (base, bytes) = gu.context("classic gate/up group missing")?;
                gu = Some((base, bytes + entry.bytes));
            }
            5 | 6 => {
                tensors.insert(
                    name.clone(),
                    StoredTensor::Slot {
                        pointer,
                        bytes: entry.bytes,
                    },
                );
            }
            _ => unreachable!("classic layer has seven projections"),
        }
    }
    let (qkv_pointer, qkv_bytes) = qkv.context("classic qkv group missing")?;
    let (gu_pointer, gu_bytes) = gu.context("classic gate/up group missing")?;
    tensors.insert(
        classic_qkv_name(layer),
        StoredTensor::Slot {
            pointer: qkv_pointer,
            bytes: qkv_bytes,
        },
    );
    tensors.insert(
        classic_gu_name(layer),
        StoredTensor::Slot {
            pointer: gu_pointer,
            bytes: gu_bytes,
        },
    );
    Ok(())
}

impl WeightCatalog {
    pub(crate) fn classic_layers(&self) -> usize {
        self.classic
            .as_ref()
            .map_or(0, |classic| classic.order.len())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn classic_layer(&self, layer: usize) -> Result<&ClassicLayer> {
        self.classic
            .as_ref()
            .and_then(|classic| classic.bindings.get(layer))
            .with_context(|| format!("classic layer {layer} binding missing"))
    }

    #[cfg(feature = "cuda")]
    fn classic_norm_view(
        &self,
        layer: usize,
        kind: &str,
        stream: &Arc<CudaStream>,
    ) -> Result<crate::backend::gpu::contracts::Tensor<bf16, 1>> {
        let weight = self.bf16(&format!("model.layers.{layer}.{kind}.weight"))?;
        let elements = u32::try_from(weight.len())?;
        crate::backend::gpu::contracts::view(weight, stream, 0, [elements], [1])
    }

    #[cfg(feature = "cuda")]
    pub(super) fn bind_classic(mut self, stream: &Arc<CudaStream>) -> Result<Self> {
        let bindings = (0..self.classic_layers())
            .map(|layer| self.classic_binding(layer, stream))
            .collect::<Result<Vec<_>>>()?;
        if let Some(classic) = self.classic.as_mut() {
            classic.bindings = bindings;
        }
        Ok(self)
    }

    #[cfg(feature = "cuda")]
    pub(super) fn classic_weight(
        &self,
        name: &str,
        shape: [usize; 2],
    ) -> Result<crate::backend::gpu::ops::linear::LinearWeightRef> {
        let rows = u32::try_from(shape[0])?;
        let width = u32::try_from(shape[1])?;
        let bytes = shape[0]
            .checked_mul(shape[1])
            .and_then(|n| n.checked_mul(2))
            .context("classic fused group byte extent overflow")?;
        match self
            .tensors
            .get(name)
            .with_context(|| format!("classic fused group {name} missing"))?
        {
            #[cfg(feature = "cuda")]
            StoredTensor::Slot {
                pointer,
                bytes: extent,
            } => {
                ensure!(
                    *extent == bytes,
                    "classic fused slot extent differs: {name}"
                );
                Ok(crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(
                    unsafe {
                        crate::backend::gpu::contracts::Tensor::new(
                            *pointer,
                            [rows, width],
                            [u64::from(width), 1],
                            *extent as u64,
                        )?
                    },
                ))
            }
            StoredTensor::Bf16(values) => {
                ensure!(
                    values.len() * 2 == bytes,
                    "classic fused resident extent differs: {name}"
                );
                Ok(crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(
                    crate::backend::gpu::contracts::view(
                        values,
                        slice_stream(values),
                        0,
                        [rows, width],
                        [u64::from(width), 1],
                    )?,
                ))
            }
            _ => anyhow::bail!("classic fused group is not a BF16 tensor: {name}"),
        }
    }

    #[cfg(feature = "cuda")]
    fn classic_binding(&self, layer: usize, stream: &Arc<CudaStream>) -> Result<ClassicLayer> {
        let order = self
            .classic
            .as_ref()
            .context("classic catalogue binding missing")?
            .order
            .get(layer)
            .with_context(|| format!("classic layer {layer} outside catalogue"))?;
        crate::format::checkpoint::validate_classic_order(layer, order)?;
        let shapes: Vec<Vec<usize>> = order
            .iter()
            .map(|name| {
                Ok(self
                    .manifest
                    .entries
                    .get(name)
                    .with_context(|| format!("classic tensor {name} missing"))?
                    .shape
                    .clone())
            })
            .collect::<Result<_>>()?;
        let h = *shapes[0]
            .get(1)
            .context("classic q_proj has no input width")?;
        ensure!(
            shapes[..6].iter().all(|s| s.len() == 2 && s[1] == h),
            "classic layer {layer} projection widths differ"
        );
        ensure!(shapes[0][0] == h, "classic q_proj row width differs");
        ensure!(
            shapes[1] == shapes[2] && shapes[1][0] <= h,
            "classic k/v widths differ"
        );
        ensure!(shapes[3] == shapes[4], "classic gate/up widths differ");
        ensure!(shapes[5] == [h, h], "classic o_proj layout differs");
        ensure!(
            shapes[6] == [h, shapes[3][0]],
            "classic down_proj layout differs"
        );
        let qkv_rows = shapes[0][0] + shapes[1][0] + shapes[2][0];
        let gu_rows = shapes[3][0] + shapes[4][0];
        let qkv = self.classic_weight(&classic_qkv_name(layer), [qkv_rows, h])?;
        let gu = self.classic_weight(&classic_gu_name(layer), [gu_rows, h])?;
        let input_norm = self.classic_norm_view(layer, "input_layernorm", stream)?;
        let post_norm = self.classic_norm_view(layer, "post_attention_layernorm", stream)?;
        let o = self.linear_ref(&order[5], stream)?;
        let down = self.linear_ref(&order[6], stream)?;
        ensure!(
            matches!(
                o,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(_)
            ) && matches!(
                down,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(_)
            ),
            "classic layer {layer} has non-BF16 o/down projections"
        );
        Ok(ClassicLayer {
            qkv,
            o,
            gu,
            down,
            input_norm,
            post_norm,
        })
    }
}
