//! Shared mmap/index audit, independent of device upload and model execution.

#[path = "checkpoint_gguf.rs"]
mod gguf;
#[path = "checkpoint_manifest.rs"]
mod manifest;
#[path = "checkpoint_core.rs"]
mod mapped_core;
#[path = "checkpoint_tar.rs"]
mod tar;

#[cfg(test)]
use anyhow::{Context, Result, bail, ensure};
#[cfg(test)]
use glm5_next::GLM_DSA_INDEX_GATE;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use manifest::classic_layer_names;
pub(crate) use manifest::minimax_h3_expected;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use manifest::validate_classic_order;
pub use manifest::{ExpectedTensor, LoadPolicy, TensorEntry, TensorManifest, TensorScope};
#[cfg(test)]
pub(crate) use manifest::{magi2_preview_expected, minimax_h3_image_expected};
#[cfg(test)]
use manifest::{planned_bytes, tensor_bytes};
use manifest::{projection_scoped, put, split_layer_role};
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) use mapped_core::Index;
pub(crate) use mapped_core::PublishedTensor;
use mapped_core::StoredTensor;
pub(crate) use mapped_core::{HeaderPolicy, MappedShard, SafetensorsHeader};
pub use mapped_core::{MappedCheckpoint, has_mtp_component};
#[cfg(test)]
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
#[cfg(test)]
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};
use tar::stored_zip_tensors;
#[cfg(test)]
pub(crate) use tar::tar_archive;
pub(crate) use tar::{tar_member, tar_member_bytes, tar_member_suffix};

mod deepseek_v41;

pub(crate) mod glm5_next;

#[cfg(test)]
#[path = "checkpoint_component_tests.rs"]
mod component_tests;

#[cfg(test)]
#[path = "checkpoint_gguf_tests.rs"]
mod gguf_tests;

#[cfg(test)]
#[path = "checkpoint_stored_zip_tests.rs"]
mod stored_zip_tests;

#[cfg(test)]
#[path = "checkpoint_hyperflow_manifest_tests.rs"]
mod hyperflow_manifest_tests;

#[cfg(test)]
#[path = "checkpoint_image_manifest_tests.rs"]
mod image_manifest_tests;
