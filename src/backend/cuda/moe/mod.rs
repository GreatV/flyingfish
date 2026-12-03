pub mod combine;
pub(crate) mod decode;
pub(crate) mod prefill;
#[cfg(feature = "cuda")]
pub(crate) mod prefill_w4a8_mma;
#[cfg(feature = "cuda")]
pub(crate) mod prefill_w4a8_sm120;
#[cfg(feature = "cuda")]
pub(crate) mod prefill_w4a8_sm90;
pub(crate) mod route;

#[cfg(feature = "cuda")]
pub(crate) use prefill::PrefillOps;
#[cfg(feature = "cuda")]
pub(crate) use route::{DiffusionRoute, RouteOps};
pub mod w4a8;
pub mod w8a8;

#[cfg(test)]
pub(crate) mod reference;
#[cfg(test)]
pub(crate) mod testing;

#[cfg(test)]
mod decode_tests;
#[cfg(test)]
mod prefill_tests;
#[cfg(test)]
mod route_tests;
