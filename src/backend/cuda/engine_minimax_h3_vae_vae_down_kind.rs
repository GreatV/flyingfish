use super::{VaeDownLaunch, vae_down_launch_kind};
use crate::backend::setup::DeviceArchitecture;

#[test]
fn launch_kind_locks_symbol_grid_and_rejects_a_swapped_shape() {
    let cuda89 = DeviceArchitecture::Cuda(89);
    let cuda80 = DeviceArchitecture::Cuda(80);
    let cuda75 = DeviceArchitecture::Cuda(75);
    let cuda120 = DeviceArchitecture::Cuda(120);
    let cuda70 = DeviceArchitecture::Cuda(70);
    let cuda79 = DeviceArchitecture::Cuda(79);
    let hip = DeviceArchitecture::Hip("gfx1100".to_string());
    let tpu = DeviceArchitecture::Tpu("v4".to_string());
    for arch in [
        &cuda89, &cuda80, &cuda75, &cuda120, &cuda70, &cuda79, &hip, &tpu,
    ] {
        assert_eq!(vae_down_launch_kind(arch, 2048, 8192), VaeDownLaunch::Off);
        assert_eq!(vae_down_launch_kind(arch, 1024, 4096), VaeDownLaunch::Off);
        assert_eq!(vae_down_launch_kind(arch, 2048, 4096), VaeDownLaunch::Off);
        assert_eq!(vae_down_launch_kind(arch, 1024, 8192), VaeDownLaunch::Off);
    }
}
