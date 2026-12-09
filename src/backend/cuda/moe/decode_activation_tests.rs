#[cfg(test)]
#[test]
fn shared_activation_half_boundary() {
    let product = 65.25f32 * 1004.0;
    assert_eq!(product, 65511.0);
    assert_eq!(half::f16::from_f32(product).to_f32(), 65504.0);
}

#[cfg(all(test, feature = "cuda"))]
fn shared_activation_gate(half: bool) -> Result<()> {
    use super::testing;
    use crate::backend::{cuda::Device, gpu::DevicePtr};
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
    let device = Device::new(0)?;
    let s = &device.stream;
    let arch = &device.info.arch;
    let (h, i) = (512u32, 256u32);
    ensure!(
        half || !arch.fp16_stored_half(),
        "native BF16 control requires sm80 or newer"
    );
    let ops = if half && !arch.is_sm75() {
        let file =
            std::env::var_os("FF_MOE_SM75_ACT_PTX").context("missing compute_75 activation PTX")?;
        let act =
            device
                .ctx
                .load_module(cudarc::nvrtc::Ptx::from_file(std::path::PathBuf::from(
                    file,
                )))?;
        DecodeOps::invariant_with_modules(
            &device.ctx,
            SwigluRounding::Once,
            RoutedWeightBoundary::AfterDownBf16,
            cubin::module(&device.ctx, "gemm_skinny_fp16")?,
            act,
            true,
        )?
    } else {
        DecodeOps::new_invariant_with_boundaries(
            &device.ctx,
            SwigluRounding::Once,
            RoutedWeightBoundary::AfterDownBf16,
        )?
    };
    ensure!(ops.shared_act_fault.is_some() == half);
    let word = |v| {
        if half {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let mut host = vec![bf16::ZERO; (h * i) as usize];
    host[0] = word(65.25);
    let gate = s.clone_htod(&host)?;
    host[0] = word(1004.0);
    let up = s.clone_htod(&host)?;
    let down = s.alloc_zeros::<bf16>((h * i) as usize)?;
    let mut x = s.alloc_zeros::<bf16>(h as usize)?;
    let ids = s.alloc_zeros::<i32>(1)?;
    let active = s.alloc_zeros::<u32>(1)?;
    let routed = s.alloc_zeros::<bf16>(1)?;
    let slots = s.alloc_zeros::<u64>(1)?;
    let shared = s.alloc_zeros::<bf16>(h as usize)?;
    let contrib = s.alloc_zeros::<bf16>(h as usize)?;
    let done = s.alloc_zeros::<u32>(1)?;
    let temp = s.alloc_zeros::<u8>(decode_scratch_bytes(1, 1, i as usize) as usize)?;
    let scratch = Scratch {
        ptr: temp.device_ptr(s).0,
        bytes: temp.len() as u64,
    };
    let mut shared_out = testing::dense_mut(&shared, s, 1, h)?;
    let mut done = testing::dense_mut(&done, s, 1, 1)?;
    let input = MoeDecode {
        x: testing::dense(&x, s, 1, h)?,
        ids: testing::dense(&ids, s, 1, 1)?,
        active: testing::dense(&active, s, 1, 1)?,
        weights: testing::dense(&routed, s, 1, 1)?,
        slots_gate_up: testing::view(&slots, s, [1], [1])?,
        slots_down: testing::view(&slots, s, [1], [1])?,
        slot_valid: testing::view(&active, s, [1], [1])?,
        slot_generation: testing::view(&slots, s, [1], [1])?,
        assignment_gen: testing::dense(&slots, s, 1, 1)?,
        shared_gate: testing::dense(&gate, s, i, h)?,
        shared_up: testing::dense(&up, s, i, h)?,
        shared_down: testing::dense(&down, s, h, i)?,
        shared_expert_gate: None,
        contributions: testing::view(&contrib, s, [1, 1, h], [h.into(), h.into(), 1])?,
        shared_out: &mut shared_out,
        done: &mut done,
    };
    let run = || ops.contribute_shared(s, &input, &scratch, i, false);
    run()?;
    let graph = testing::capture(s, run)?;
    for replay in [false, true] {
        for signal in [1.0, 0.0] {
            s.memcpy_htod(&[word(signal)], &mut x.slice_mut(..1))?;
            let result = if replay { graph.launch() } else { run() };
            if half && signal == 1.0 {
                let err = result.expect_err("hidden shared SwiGLU overflow accepted");
                ensure!(
                    format!("{err:#}").contains("invariant shared SwiGLU"),
                    "{err:#}"
                );
            } else {
                result?;
                ensure!(s.clone_dtoh(&shared)?.iter().all(|v| v.to_bits() == 0));
            }
        }
    }
    println!("SHARED_ACT_FAULT_PASS sm={arch} physical_half={half} eager=1 replay=1 recovery=1");
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires native BF16 hardware"]
fn shared_activation_native_gpu() -> Result<()> {
    shared_activation_gate(false)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires a GPU window; newer GPUs use compute_75 activation PTX"]
fn shared_activation_fault_gpu() -> Result<()> {
    shared_activation_gate(true)
}
