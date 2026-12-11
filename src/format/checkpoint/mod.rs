//! Shared mmap/index audit, independent of device upload and model execution.

pub(crate) mod manifest;
mod mapped_core;
mod tar;

#[cfg(test)]
use anyhow::{Context, Result, bail, ensure};
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use manifest::classic_layer_names;
pub(crate) use manifest::split_layer_role;
#[cfg(test)]
pub(crate) use manifest::tensor_bytes;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use manifest::validate_classic_order;
pub use manifest::{ExpectedTensor, LoadPolicy, TensorEntry, TensorManifest, TensorScope};
pub(crate) use manifest::{planned_bytes, put};
#[cfg(test)]
pub(crate) use mapped_core::Index;
pub(crate) use mapped_core::PublishedTensor;
use mapped_core::StoredTensor;
pub(crate) use mapped_core::{HeaderPolicy, MappedShard, SafetensorsHeader};
pub use mapped_core::{MappedCheckpoint, has_mtp_component};
#[cfg(test)]
use safetensors::{Dtype, SafeTensors};
#[cfg(test)]
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use tar::stored_zip_tensors;
#[cfg(test)]
pub(crate) use tar::tar_archive;
pub(crate) use tar::{read_nemo_config, tar_member, tar_member_suffix};

#[cfg(test)]
mod tests;
