use std::sync::Arc;

use super::super::ConvGeom;
use super::super::launch_conv;
use super::super::pointer;
use super::super::stride2_u32;
use crate::backend::cuda::Device;
use crate::backend::cuda::cubin;
use crate::backend::cuda::engine::models::parakeet::SpeechConvLaunch;
use crate::backend::cuda::engine::models::parakeet::launch_speech_conv2d;
use crate::backend::gpu::{CudaFunction, CudaStream};
use crate::models::parakeet::conv_out;
use anyhow::{Result, ensure};

#[derive(Clone, Copy)]
struct Plane<'a> {
    input: &'a [f32],
    time: usize,
    frequency: usize,
    weight: &'a [f32],
    bias: f32,
    pads: [u32; 4],
}

fn host_conv(spec: Plane<'_>) -> Vec<f32> {
    let [time_left, time_right, freq_left, freq_right] = spec.pads;
    let out_time = (spec.time + time_left as usize + time_right as usize - 3) / 2 + 1;
    let out_frequency = (spec.frequency + freq_left as usize + freq_right as usize - 3) / 2 + 1;
    let mut output = vec![0f32; out_time * out_frequency];
    for ot in 0..out_time {
        for of in 0..out_frequency {
            let mut sum = 0f32;
            for ky in 0..3usize {
                for kx in 0..3usize {
                    let it = ot as isize * 2 - time_left as isize + ky as isize;
                    let iff = of as isize * 2 - freq_left as isize + kx as isize;
                    if it >= 0
                        && (it as usize) < spec.time
                        && iff >= 0
                        && (iff as usize) < spec.frequency
                    {
                        let source = (it as usize) * spec.frequency + iff as usize;
                        sum += spec.input[source] * spec.weight[ky * 3 + kx];
                    }
                }
            }
            output[ot * out_frequency + of] = sum + spec.bias;
        }
    }
    output
}

fn parakeet_launch(
    stream: &Arc<CudaStream>,
    kernel: &CudaFunction,
    spec: Plane<'_>,
) -> Result<Vec<f32>> {
    let out_time = conv_out(spec.time, spec.pads[0], spec.pads[1])?;
    let out_frequency = conv_out(spec.frequency, spec.pads[2], spec.pads[3])?;
    let expect = host_conv(spec);
    ensure!(expect.len() == out_time * out_frequency, "host conv length");
    let input = stream.clone_htod(spec.input)?;
    let weight = stream.clone_htod(spec.weight)?;
    let bias = stream.clone_htod(std::slice::from_ref(&spec.bias))?;
    let output = stream.alloc_zeros::<f32>(expect.len())?;
    launch_speech_conv2d(
        stream,
        kernel,
        SpeechConvLaunch {
            input: &input,
            weight: &weight,
            bias: &bias,
            output: &output,
            time: u32::try_from(spec.time)?,
            frequency: u32::try_from(spec.frequency)?,
            in_channels: 1,
            out_channels: 1,
            groups: 1,
            valid_time: u32::try_from(out_time)?,
            pads: spec.pads,
        },
    )?;
    stream.synchronize()?;
    let got = stream.clone_dtoh(&output)?;
    let pads = spec.pads;
    ensure!(got == expect, "parakeet conv pads {pads:?}");
    Ok(got)
}

#[test]
#[ignore = "sm_89 speech_conv2d_f32 15-arg launch"]
fn speech_conv2d_fifteen_arg_matches_host() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let kernel = cubin::module(&device.ctx, "speech_ops")?.load_function("speech_conv2d_f32")?;
    let values: Vec<f32> = (1..=20u8).map(f32::from).collect();
    let weight = [1f32; 9];
    let bias = 0.5f32;
    let direct = parakeet_launch(
        stream,
        &kernel,
        Plane {
            input: &values,
            time: 5,
            frequency: 4,
            weight: &weight,
            bias,
            pads: [0, 0, 2, 1],
        },
    )?;
    let swapped = parakeet_launch(
        stream,
        &kernel,
        Plane {
            input: &values,
            time: 5,
            frequency: 4,
            weight: &weight,
            bias,
            pads: [0, 0, 1, 2],
        },
    )?;
    ensure!(direct != swapped, "frequency pad order is unread");
    let height = 4u32;
    let width = 5u32;
    let pads = [1u32, 1, 1, 1];
    let out_time = conv_out(height as usize, pads[0], pads[1])?;
    let out_frequency = conv_out(width as usize, pads[2], pads[3])?;
    ensure!(
        stride2_u32(height) == u32::try_from(out_time)?
            && stride2_u32(width) == u32::try_from(out_frequency)?,
        "sophon conv extent"
    );
    let expect = host_conv(Plane {
        input: &values,
        time: height as usize,
        frequency: width as usize,
        weight: &weight,
        bias,
        pads,
    });
    ensure!(
        expect.len() == out_time * out_frequency,
        "sophon host length"
    );
    let src = stream.clone_htod(&values)?;
    let weight_d = stream.clone_htod(&weight[..])?;
    let bias_d = stream.clone_htod(std::slice::from_ref(&bias))?;
    let dst = stream.alloc_zeros::<f32>(expect.len())?;
    launch_conv(
        stream,
        &kernel,
        pointer(&src, stream),
        pointer(&weight_d, stream),
        pointer(&bias_d, stream),
        pointer(&dst, stream),
        ConvGeom {
            height,
            width,
            in_channels: 1,
            out_channels: 1,
        },
    )?;
    stream.synchronize()?;
    let got = stream.clone_dtoh(&dst)?;
    ensure!(got == expect, "sophon conv pads");
    ensure!(
        got.iter()
            .chain(direct.iter())
            .all(|value| value.is_finite()),
        "speech conv output is non-finite"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn audio_fp16_fault_controls_gpu() -> Result<()> {
    use super::super::{clear_fp16_fault, load_kernels, read_fp16_fault};
    use crate::backend::cuda::ops::common::flat;
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};

    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    if !fp16 {
        return Ok(());
    }
    let s = &device.stream;
    let kernels = load_kernels(&device.ctx, fp16)?;
    let downcast = kernels
        .vision_module
        .load_function("vision_downcast_f32_to_f16")?;
    let ln = kernels.common_module.load_function("q38_layer_norm_f16")?;
    let n = 64usize;
    let mut x32 = s.alloc_zeros::<f32>(n)?;
    let y16 = s.alloc_zeros::<half::f16>(n)?;
    let x16 = s.alloc_zeros::<half::f16>(n)?;
    let weight32 = s.alloc_zeros::<f32>(n)?;
    let mut bias32 = s.alloc_zeros::<f32>(n)?;
    let mut check_vision = |val: f32, expect_err: bool| -> Result<()> {
        s.memcpy_htod(&vec![val; n], &mut x32)?;
        clear_fp16_fault(s, &kernels.vision_module)?;
        unsafe {
            s.launch_builder(&downcast)
                .arg(&x32)
                .arg(&y16)
                .arg(&(n as u32))
                .launch(flat(n))?;
        }
        let res = read_fp16_fault(s, &kernels.vision_module, "audio vision");
        if expect_err {
            let err = res.expect_err("audio vision_module FP16 store fault escaped");
            ensure!(
                format!("{err:#}").contains("audio vision"),
                "audio vision error missing module: {err:#}"
            );
            Ok(())
        } else {
            res
        }
    };
    let mut check_common = |bias: f32, expect_err: bool| -> Result<()> {
        s.memcpy_htod(&vec![bias; n], &mut bias32)?;
        clear_fp16_fault(s, &kernels.common_module)?;
        unsafe {
            s.launch_builder(&ln)
                .arg(&x16)
                .arg(&weight32)
                .arg(&bias32)
                .arg(&y16)
                .arg(&1u32)
                .arg(&1u32)
                .arg(&(n as u32))
                .arg(&(n as u64))
                .arg(&0u64)
                .arg(&1u64)
                .arg(&(n as u64))
                .arg(&0u64)
                .arg(&1u64)
                .arg(&1e-5f32)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let res = read_fp16_fault(s, &kernels.common_module, "audio common");
        if expect_err {
            let err = res.expect_err("audio common_module FP16 store fault escaped");
            ensure!(
                format!("{err:#}").contains("audio common"),
                "audio common error missing module: {err:#}"
            );
            Ok(())
        } else {
            res
        }
    };
    check_vision(65504.0, false)?;
    check_common(65504.0, false)?;
    for bad in [65520.0f32, -70000.0, f32::NAN, f32::INFINITY] {
        check_vision(bad, true)?;
        check_common(bad, true)?;
    }
    check_vision(65504.0, false)?;
    check_common(65504.0, false)?;
    Ok(())
}
