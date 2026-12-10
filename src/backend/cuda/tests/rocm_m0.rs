use super::super::*;
use crate::backend::gpu::{DevicePtr, DevicePtrMut, PushKernelArg};

#[test]
#[ignore = "requires ROCm GPU; verifies H3 flow and modulate HSACO modules"]
fn m0_flow_and_modulate_kernels_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let (free, total) = d.ctx.mem_get_info()?;
    let used = d.memory_used()?;
    let workspace = d.workspace_budget(free, used, free, 0)?;
    ensure!(total >= free && workspace > 0);

    let flow = crate::backend::cuda::engine::cubin::module(&d.ctx, "flow")?
        .load_function("euler_blend_f32")?;
    let modulate = crate::backend::cuda::engine::cubin::module(&d.ctx, "modulate")?
        .load_function("row_modulate")?;
    let flow_regs = flow.registers_per_thread()?;
    let mod_regs = modulate.registers_per_thread()?;

    let mut x = d.stream.clone_htod(&[1.0f32, 2.0, -3.5, 4.25])?;
    let v = d.stream.clone_htod(&[0.5f32, -1.0, 2.0, 0.75])?;
    let (x_ptr, _xg) = x.device_ptr_mut(&d.stream);
    let (v_ptr, _vg) = v.device_ptr(&d.stream);
    let count = 4u64;
    let (s, r, q) = (2.0f32, 0.0f32, 1.0f32);
    unsafe {
        d.stream
            .launch_builder(&flow)
            .arg(&x_ptr)
            .arg(&v_ptr)
            .arg(&count)
            .arg(&s)
            .arg(&r)
            .arg(&q)
            .launch(crate::backend::gpu::LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    d.stream.synchronize()?;
    let out = d.stream.clone_dtoh(&x)?;
    ensure!(
        out == [2.0f32, 0.0, 0.5, 5.75],
        "euler_blend_f32 mismatch: {out:?}"
    );
    println!(
        "PASS m0_flow_and_modulate_kernels_gpu free={free} total={total} workspace={workspace} flow_regs={flow_regs} mod_regs={mod_regs}"
    );
    Ok(())
}
