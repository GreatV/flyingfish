use super::super::*;

#[cfg(test)]
#[test]
#[ignore = "requires CUDA and compute_75 PTX for a cross-device FP16 control"]
fn mtp_physical_half_copy_and_sampler_gpu() -> Result<()> {
    use std::process::Command;
    let device = Device::new(0)?;
    let s = &device.stream;
    let virtual_75 = !device.info.arch.fp16_stored_half();
    let module = |name: &str, key: &str| -> Result<_> {
        if virtual_75 {
            let ptx = std::fs::read_to_string(std::env::var(key)?)?;
            Ok(device.ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx))?)
        } else {
            cubin::module(&device.ctx, name)
        }
    };
    let copy =
        module("q38_common", "FF_MTP_COPY_SM75_PTX")?.load_function("q38_copy_finite_bf16")?;
    let sample = module("sample", "FF_MTP_SAMPLE_SM75_PTX")?;
    let finite = sample.load_function("finite_bf16")?;
    let argmax = sample.load_function("argmax")?;
    let argmax_rows = sample.load_function("argmax_rows_bf16")?;
    let head = sample.load_function("lm_head_f32")?;
    let head_input = s.clone_htod(&[bf16::from_bits(0x4000)])?;
    let head_weight = s.clone_htod(&[bf16::ONE])?;
    let mut head_logit = s.alloc_zeros::<f32>(1)?;
    unsafe {
        s.launch_builder(&head)
            .arg(&head_input)
            .arg(&head_weight)
            .arg(&mut head_logit)
            .arg(&1i32)
            .arg(&1i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 256))?;
    }
    assert_eq!(s.clone_dtoh(&head_logit)?, [2.0]);
    let vocab = 248320usize;
    let mut words = vec![bf16::from_bits(0x3800); vocab];
    words[7] = bf16::from_bits(0x3c00);
    words[1025] = words[7];
    let bad_copy = std::env::var_os("FF_MTP_FP16_COPY_CONTROL").is_some();
    if bad_copy {
        words[vocab - 1] = bf16::from_bits(0x7e00);
    }
    let mut input = s.clone_htod(&words)?;
    let mut output = s.alloc_zeros::<bf16>(vocab)?;
    let mut id = s.alloc_zeros::<u32>(1)?;
    let mut flag = s.alloc_zeros::<u32>(1)?;
    device.finish_upload()?;
    let copied = unsafe {
        s.launch_builder(&copy)
            .arg(&input)
            .arg(&mut output)
            .arg(&(vocab as u64))
            .launch(flat(vocab))
    };
    if bad_copy {
        let status = copied.and_then(|_| s.synchronize());
        use cudarc::driver::sys::CUresult::{
            CUDA_ERROR_ILLEGAL_INSTRUCTION, CUDA_ERROR_LAUNCH_FAILED,
        };
        ensure!(
            matches!(
                status,
                Err(cudarc::driver::DriverError(
                    CUDA_ERROR_ILLEGAL_INSTRUCTION | CUDA_ERROR_LAUNCH_FAILED
                ))
            ),
            "FP16 nonfinite copy control returned {status:?}"
        );
        println!("MTP_FP16_COPY_CONTROL rejected {status:?}");
        std::io::Write::flush(&mut std::io::stdout())?;
        std::process::exit(0);
    }
    copied?;
    ensure!(
        s.clone_dtoh(&output)? == words,
        "finite FP16 copy changed bits"
    );
    for (width, last_word, expected_flag, expected_id) in [
        (vocab, 0x3800, 0, 7),
        (vocab, 0x7c00, 1, (vocab - 1) as u32),
        (vocab, 0x7e00, 1, 7),
        (vocab, 0xfc00, 1, 7),
        (vocab, 0x3800, 0, 7),
        (vocab - 1, 0x7e00, 1, 7),
    ] {
        s.memcpy_htod(
            &[bf16::from_bits(last_word)],
            &mut input.slice_mut(width - 1..width),
        )?;
        s.memset_zeros(&mut flag)?;
        unsafe {
            s.launch_builder(&finite)
                .arg(&input)
                .arg(&mut flag)
                .arg(&(width as u64))
                .launch(flat(width))?;
            s.launch_builder(&argmax)
                .arg(&input)
                .arg(&mut id)
                .arg(&(width as i32))
                .launch(crate::backend::gpu::ops::common::grid(1, 1024))?;
        }
        assert_eq!(s.clone_dtoh(&flag)?, [expected_flag]);
        assert_eq!(
            s.clone_dtoh(&id)?,
            [expected_id],
            "argmax {width} {last_word:#06x}"
        );
    }
    let valid_rows = s.clone_htod(&[2i32])?;
    for width in [32, 31] {
        let mut rows = vec![bf16::from_bits(0xfe00); 3 * width];
        rows[..width].fill(bf16::from_bits(0x3800));
        rows[7] = bf16::from_bits(0x3c00);
        rows[23] = rows[7];
        rows[width - 1] = bf16::from_bits(0x7e00);
        let logits = s.clone_htod(&rows)?;
        let mut ids = s.clone_htod(&[13u32; 3])?;
        unsafe {
            s.launch_builder(&argmax_rows)
                .arg(&logits)
                .arg(&mut ids)
                .arg(&(width as i32))
                .arg(&valid_rows)
                .launch(crate::backend::gpu::ops::common::grid(3, 1024))?;
        }
        assert_eq!(
            s.clone_dtoh(&ids)?,
            [7, u32::MAX, 13],
            "batched argmax {width}"
        );
    }
    let result = Command::new(std::env::current_exe()?)
        .args([
            concat!(module_path!(), "::mtp_physical_half_copy_and_sampler_gpu")
                .split_once("::")
                .expect("test crate module")
                .1,
            "--exact",
            "--include-ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("FF_MTP_FP16_COPY_CONTROL", "1")
        .output()?;
    ensure!(
        result.status.success()
            && String::from_utf8_lossy(&result.stdout).contains("MTP_FP16_COPY_CONTROL rejected"),
        "FP16 copy child control failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn mtp_checks_physical_half_words_and_preserves_dump_format() -> Result<()> {
    let published = [bf16::from_f32(1.0), bf16::from_f32(0.5)];
    ensure!(
        mtp_hidden_words(&published, true)?
            .as_ref()
            .iter()
            .map(|v| v.to_bits())
            .eq([0x3c00, 0x3800]),
        "physical MTP hidden conversion"
    );
    ensure!(
        matches!(
            mtp_hidden_words(&published, false)?,
            std::borrow::Cow::Borrowed(_)
        ),
        "BF16 MTP input copy"
    );
    let overflow = mtp_hidden_words(&[bf16::from_f32(65536.0)], true)
        .expect_err("MTP FP16 input overflow accepted");
    ensure!(
        overflow.to_string().contains("MTP input hidden"),
        "MTP FP16 input error lacks tensor name"
    );
    for bits in [0x7c00, 0xfc00, 0x7e00, 0xfe00] {
        let word = bf16::from_bits(bits);
        ensure!(
            crate::format::tensors::first_nonfinite_half(&[word], true).is_some()
                && crate::format::tensors::bf16_finite(&[word]),
            "incorrect FP16 exponent check"
        );
        let mut dump = Dump {
            fp16: true,
            ..Dump::default()
        };
        ensure!(
            dump.bf16("hidden", vec![1], vec![word]).is_err(),
            "nonfinite physical MTP dump accepted"
        );
    }
    let mut half = Dump {
        fp16: true,
        ..Dump::default()
    };
    half.bf16(
        "hidden",
        vec![3],
        vec![
            bf16::from_bits(0x3c00),
            bf16::from_bits(0x3800),
            bf16::from_bits(0x8000),
        ],
    )?;
    let (dtype, _, bytes) = &half.tensors["hidden"];
    ensure!(
        *dtype == safetensors::Dtype::BF16 && bytes.as_slice() == [0x80, 0x3f, 0, 0x3f, 0, 0x80],
        "physical MTP values changed in the BF16 reference dump"
    );
    Ok(())
}
