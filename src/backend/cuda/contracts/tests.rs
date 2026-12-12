use super::*;
use half::bf16;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exclusive CUDA correctness window"]
fn view_requires_the_allocations_cuda_context() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let ctx = crate::backend::gpu::CudaContext::new(0)?;
    let upload = ctx.new_stream()?;
    let stream = ctx.new_stream()?;
    let values = upload.clone_htod(&[11u32, 22, 33, 44, 55, 66, 77, 88])?;
    stream.wait(&upload.record_event(None)?)?;
    let valid = view(&values, &stream, 4, [4], [1])?;
    ensure!(
        valid.ptr == values.device_ptr(&upload).0 + 16 && valid.span_bytes == 16,
        "ordered CUDA alias"
    );
    let mut raw = std::ptr::null_mut();
    let mut params = cudarc::driver::sys::CUctxCreateParams {
        execAffinityParams: std::ptr::null_mut(),
        numExecAffinityParams: 0,
        cigParams: std::ptr::null_mut(),
    };
    let other = unsafe {
        cudarc::driver::sys::cuCtxCreate_v4(&mut raw, &mut params, 0, ctx.cu_device()).result()?;
        crate::backend::gpu::CudaContext::from_raw_context(0, ctx.cu_device(), raw)?
    };
    assert!(view(&values, &other.new_stream()?, 0, [8], [1]).is_err());
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a gfx1100 correctness window"]
fn view_requires_hip_stream_handoff() -> Result<()> {
    let ctx = crate::backend::gpu::CudaContext::new(0)?;
    let upload = ctx.new_stream()?;
    let stream = ctx.new_stream()?;
    let mut values = upload.clone_htod(&[11u32, 22, 33, 44, 55, 66, 77, 88])?;
    assert!(view(&values, &stream, 4, [4], [1]).is_err());
    values.handoff(&stream)?;
    assert_eq!(view(&values, &stream, 4, [4], [1])?.span_bytes, 16);
    assert_eq!(
        stream.clone_dtoh(&values)?,
        [11, 22, 33, 44, 55, 66, 77, 88]
    );
    Ok(())
}

#[test]
fn scalar_word_offsets_preserve_aligned_tensor_storage() -> Result<()> {
    for (words, index) in [(2, 1), (4, 1), (8, 7)] {
        let base = unsafe { Tensor::<u32, 1>::new(0x1000, [words], [1], u64::from(words) * 4)? };
        let ptr = base.element_ptr(index)?;
        assert_eq!(ptr, 0x1000 + index as u64 * 4);
        assert_eq!(ptr % 4, 0);
        assert!(unsafe { Tensor::<u32, 1>::new(ptr, [1], [1], 4) }.is_err());
        assert!(base.element_ptr(words as usize).is_err());
    }
    Ok(())
}

#[test]
fn prefix_rows_preserves_physical_projection_offsets() -> Result<()> {
    assert_eq!(dense_layout([3, 5, 7])?, ([35, 7, 1], 105));
    assert!(dense_layout([3, 0]).is_err());
    assert!(dense_layout([u32::MAX; 3]).is_err());
    assert!(dense_layout([]).is_err());
    for (a, b, expected) in [
        ((0x1000, 32), (0x1020, 16), true),
        ((0x1020, 16), (0x1000, 32), true),
        ((0x1000, 32), (0x1010, 16), false),
        ((0x1000, 32), (0x1000, 32), false),
    ] {
        assert_eq!(spans_disjoint(a.0, a.1, b.0, b.1)?, expected);
    }
    assert!(spans_disjoint(u64::MAX - 7, 16, 0x1000, 32).is_err());
    assert!(spans_disjoint(0x1000, 32, u64::MAX - 7, 16).is_err());
    let strided = unsafe { Tensor::<bf16, 2>::new(0x1000, [3, 5], [8, 1], 42)? };
    assert_eq!(strided.prefix_rows(2)?.span_bytes, 42);
    assert!(unsafe { Tensor::<bf16, 2>::new(0x1000, [3, 5], [8, 1], 40) }.is_err());
    let (stride, count) = dense_layout([3, 5])?;
    for span in [count * 2, 64] {
        let dense = unsafe { Tensor::<bf16, 2>::new(0x1000, [3, 5], stride, span)? };
        assert_eq!(dense.prefix_rows(2)?.span_bytes, span);
        assert!(no_overlap(&dense, &dense, "input", "output").is_err());
        let next = unsafe { Tensor::<bf16, 2>::new(0x1040, [1, 5], [5, 1], 10)? };
        no_overlap(&dense, &next, "input", "output")?;
    }
    // Synthetic addresses are used only for CPU layout validation.
    let workspace = 2048u64;
    for (offset, width) in [(0, 12288), (12288, 1024), (13312, 1024), (48, 48)] {
        let full = Tensor::<bf16, 2> {
            ptr: 0x1000 + workspace * offset * 2,
            shape: [workspace as u32, width as u32],
            stride: [width, 1],
            span_bytes: workspace * width * 2,
            marker: PhantomData,
        };
        for rows in 1..=4 {
            let small = full.prefix_rows(rows)?;
            small.validate()?;
            assert_eq!(small.ptr, full.ptr);
            assert_eq!(small.shape, [rows, width as u32]);
            assert_eq!(small.stride, full.stride);
            assert_eq!(small.span_bytes, full.span_bytes);
        }
        assert!(full.prefix_rows(0).is_err());
        assert!(full.prefix_rows(workspace as u32 + 1).is_err());
        assert!(full.prefix_rows(2)?.prefix_rows(3).is_err());
    }
    Ok(())
}
