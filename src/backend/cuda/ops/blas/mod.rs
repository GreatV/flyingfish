#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(crate) use cuda::*;
#[cfg(feature = "cuda")]
pub use cuda::{Blas, LT_CANDIDATES};

#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
pub use hip::{Blas, Choice, Identity, Implementation};
