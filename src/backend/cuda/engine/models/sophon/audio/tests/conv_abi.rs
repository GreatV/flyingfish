use std::sync::Arc;

use super::super::ConvGeom;
use super::super::launch_conv;
use super::super::pointer;
use super::super::stride2_u32;
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::cubin;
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
