//! GPU correctness, control and trap gates for the decode contribute and
//! combine ops.
use crate::backend::cuda::Device;
use crate::backend::cuda::contracts::Scratch;
use crate::backend::cuda::contracts::Tensor;
use crate::backend::cuda::contracts::TensorMut;
use crate::backend::cuda::ops::moe::combine::CombineOps;
use crate::backend::cuda::ops::moe::combine::MoeCombine;
use crate::backend::cuda::ops::moe::decode::DecodeOps;
use crate::backend::cuda::ops::moe::decode::MoeDecode;
use crate::backend::cuda::ops::moe::decode::decode_scratch_bytes;
use crate::backend::cuda::ops::moe::decode::decode_scratch_bytes_mixed;
use crate::backend::cuda::ops::moe::reference;
use crate::backend::cuda::ops::moe::reference::Combine;
use crate::backend::cuda::ops::moe::reference::MoeDims;
use crate::backend::cuda::testing;
use crate::backend::gpu::{CudaSlice, CudaStream, DevicePtr};
use crate::{
    experts::catalogue::{ExpertGeometry, ExpertLayout},
    model_spec::ExpertFormat,
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::process::Command;
use std::sync::Arc;

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn decode_w8a16_physical_words_gpu() -> Result<()> {
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let half = device.info.arch.fp16_stored_half();
    #[cfg(feature = "cuda")]
    {
        use crate::backend::cuda::cubin;
        use cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        let module = cubin::module(&device.ctx, "act")?;
        let capture = device.ctx.new_stream()?;
        capture.begin_capture(CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let prepare = cubin::prepare_fp16_store_at(true, &capture, &module);
        let finish = cubin::finish_fp16_store_at(true, &capture, &module, "activation");
        drop(capture.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?);
        for result in [prepare, finish] {
            ensure!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("uncaptured stream"),
                "FP16 capture control"
            );
        }
    }
    let pack = |v: f32| testing::physical_half(v, half);
    let widen = |v: bf16| testing::widen_half(v, half);
    let round = |v: f32| widen(pack(v));
    const H: usize = 2048;
    const I: usize = 512;
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 1,
        top_k: 1,
        hidden: H as u32,
        intermediate: I as u32,
    };
    let layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let slot = layout.fp8_slot().context("missing W8A16 slot")?;
    let mut bytes = vec![0u8; layout.slot_bytes() as usize];
    bytes[slot.gate.start as usize] = 0x38;
    bytes[slot.up.start as usize] = 0x40;
    for &(offset, n, value) in &[
        (slot.gate_scale.start, I, 1.0),
        (slot.up_scale.start, I, 1.0),
        (slot.down_scale.start, H, 0.5),
    ] {
        for word in bytes[offset as usize..][..n * 2].as_chunks_mut::<2>().0 {
            word.copy_from_slice(&bf16::from_f32(value).to_le_bytes());
        }
    }
    for col in 0..H {
        bytes[slot.down.start as usize + col * I] = if col % 2 == 0 { 0x38 } else { 0xb8 };
    }
    let arena = stream.clone_htod(&bytes)?;
    let base = arena.device_ptr(stream).0;
    let table = testing::slots(
        stream,
        1,
        base,
        layout.slot_bytes(),
        base,
        layout.slot_bytes(),
    )?;
    let ids = stream.clone_htod(&[0i32; 2])?;
    let active = stream.clone_htod(&[1u32; 2])?;
    let generation = stream.clone_htod(&[1u64; 2])?;
    let weights = stream.clone_htod(&[bf16::from_f32(0.375); 2])?;
    let mut shared_words = vec![bf16::ZERO; H * I];
    shared_words[0] = bf16::ONE;
    let shared_weight = stream.clone_htod(&shared_words)?;
    let seg = stream.clone_htod(&shared_words[..H])?;
    let scratch_mem = stream.alloc_zeros::<u8>(decode_scratch_bytes(2, 1, I) as usize)?;
    let scratch = Scratch {
        ptr: scratch_mem.device_ptr(stream).0,
        bytes: scratch_mem.len() as u64,
    };
    let overflow_lane = std::env::var("FF_MOE_W8A16_OVERFLOW_CHILD").ok();
    let over = overflow_lane.is_some();
    let mut input = vec![bf16::ZERO; 2 * H];
    input[0] = pack(if over { 65_504.0 } else { 1.0 });
    input[H] = pack(-2.0);
    let x = stream.clone_htod(&input)?;
    if !over {
        let mut logits = stream.alloc_zeros::<bf16>(4)?;
        let mut route_ids = stream.alloc_zeros::<i32>(2)?;
        let mut route_weights = stream.alloc_zeros::<bf16>(2)?;
        for prefill in [false, true] {
            let router = crate::backend::cuda::ops::moe::route::RouteOps::for_decode(
                &device.ctx,
                stream,
                2,
                if half && prefill { 1 } else { 2 },
                half,
            )?;
            stream.memcpy_htod(&[bf16::NAN; 4], &mut logits)?;
            stream.memcpy_htod(&[-1i32; 2], &mut route_ids)?;
            stream.memset_zeros(&mut route_weights)?;
            let execute = if prefill {
                crate::backend::cuda::ops::moe::route::RouteOps::route_prefill
            } else {
                crate::backend::cuda::ops::moe::route::RouteOps::route
            };
            execute(
                &router,
                testing::dense(&x, stream, 2, H as u32)?,
                testing::dense(&shared_weight, stream, 2, H as u32)?,
                &mut testing::dense_mut(&route_ids, stream, 2, 1)?,
                &mut testing::dense_mut(&route_weights, stream, 2, 1)?,
                &mut testing::dense_mut(&logits, stream, 2, 2)?,
                crate::model_spec::RouterScore::Softmax,
            )?;
            assert_eq!(
                stream
                    .clone_dtoh(&logits)?
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                [pack(1.0).to_bits(), 0, pack(-2.0).to_bits(), 0]
            );
            assert_eq!(stream.clone_dtoh(&route_ids)?, [0, 1]);
            assert_eq!(stream.clone_dtoh(&route_weights)?, [bf16::ONE; 2]);
        }
    }
    let rt = Routing {
        ids: testing::dense(&ids, stream, 2, 1)?,
        weights: testing::dense(&weights, stream, 2, 1)?,
        active: testing::dense(&active, stream, 2, 1)?,
        agen: testing::dense(&generation, stream, 2, 1)?,
        gu: testing::view(&table.gate_up, stream, [1], [1])?,
        dn: testing::view(&table.down, stream, [1], [1])?,
        slot_gen: testing::view(&table.generation, stream, [1], [1])?,
    };
    let combine = CombineOps::for_decode(&device.ctx, half)?;
    for lane16 in [false, true] {
        if over && overflow_lane.as_deref() != Some(if lane16 { "16" } else { "8" }) {
            continue;
        }
        let ctor = if lane16 {
            DecodeOps::new_invariant_with_boundaries
        } else {
            DecodeOps::new_with_boundaries
        };
        let ops = ctor(
            &device.ctx,
            SwigluRounding::Twice,
            RoutedWeightBoundary::AfterDownBf16,
        )?;
        let gate = W8Gate {
            ops: &ops,
            s: stream,
            x: testing::dense(&x, stream, 2, H as u32)?,
            shared_gate: testing::dense(&shared_weight, stream, I as u32, H as u32)?,
            shared_up: testing::dense(&shared_weight, stream, I as u32, H as u32)?,
            shared_down: testing::dense(&shared_weight, stream, H as u32, I as u32)?,
            seg: testing::view(&seg, stream, [H as u32], [1])?,
            valid: testing::view(&table.valid, stream, [1], [1])?,
            slot_bytes: layout.slot_bytes(),
            top_k: 1,
            hidden: H as u32,
        };
        let mut io = decode_io(stream, 2, 1, H as u32)?;
        if over {
            let err = {
                let input =
                    gate.input(2, &rt, io.contributions, &mut io.shared_out, &mut io.done)?;
                ops.contribute_routed_w8a16(stream, &input, slot, &scratch, I as u32)
                    .expect_err("finite FP16 range fault missing")
            };
            let msg = format!("{err:#}");
            ensure!(
                msg.contains("MoE FFN FP16 output is non-finite or above 65504"),
                "unexpected W8A16 decode overflow error: {msg}"
            );
            let graph = testing::capture(stream, || {
                let input =
                    gate.input(2, &rt, io.contributions, &mut io.shared_out, &mut io.done)?;
                ops.contribute_routed_w8a16(stream, &input, slot, &scratch, I as u32)
            })?;
            stream.memset_zeros(&mut io._done_dev)?;
            let gerr = graph
                .launch()
                .expect_err("W8A16 decode graph replay fault missing");
            ensure!(
                format!("{gerr:#}").contains("MoE FFN FP16 output is non-finite or above 65504"),
                "unexpected W8A16 decode graph error: {gerr:#}"
            );
            stream.memset_zeros(&mut io._done_dev)?;
            let safe_x = stream.clone_htod(&[pack(1.0); 2 * H])?;
            let safe_gate = W8Gate {
                x: testing::dense(&safe_x, stream, 2, H as u32)?,
                ..gate
            };
            let ok_in =
                safe_gate.input(2, &rt, io.contributions, &mut io.shared_out, &mut io.done)?;
            ops.contribute_routed_w8a16(stream, &ok_in, slot, &scratch, I as u32)?;
            stream.synchronize()?;
            std::process::exit(42);
        } else {
            let input = gate.input(2, &rt, io.contributions, &mut io.shared_out, &mut io.done)?;
            ops.contribute_routed_w8a16(stream, &input, slot, &scratch, I as u32)?;
        }
        {
            let input = gate.input(2, &rt, io.contributions, &mut io.shared_out, &mut io.done)?;
            ops.contribute_shared(stream, &input, &scratch, I as u32, true)?;
        }
        let mut all = decode_io(stream, 2, 1, H as u32)?;
        let input = gate.input(
            2,
            &rt,
            all.contributions,
            &mut all.shared_out,
            &mut all.done,
        )?;
        ops.contribute_w8a16(stream, &input, slot, &scratch, I as u32)?;
        assert_eq!(stream.clone_dtoh(&all._done_dev)?, [1, 1]);
        assert_eq!(
            stream.clone_dtoh(&all._contrib_dev)?,
            stream.clone_dtoh(&io._contrib_dev)?
        );
        assert_eq!(
            stream.clone_dtoh(&all._shared_out_dev)?,
            stream.clone_dtoh(&io._shared_out_dev)?
        );
        let scales = stream.alloc_zeros::<bf16>(2)?;
        combine.shared_scale(
            stream,
            gate.x,
            gate.seg,
            &mut testing::dense_mut(&scales, stream, 2, 1)?,
        )?;
        let scales = stream.clone_dtoh(&scales)?;
        let shared = stream.clone_dtoh(&io._shared_out_dev)?;
        combine.combine_residual(
            stream,
            &crate::backend::cuda::ops::moe::combine::MoeCombineResidual {
                ids: rt.ids,
                final_active: rt.active,
                done: io.done.read(),
                contributions: io.contributions,
                shared_out: io.shared_out.read(),
                x: gate.x,
                shared_expert_gate: Some(gate.seg),
                residual: None,
                y_out: Some(io.y),
            },
            1,
        )?;
        stream.synchronize()?;
        let y = stream.clone_dtoh(&io.y_dev)?;
        if !lane16 {
            use crate::backend::cuda::ops::moe::prefill::MoePrefillFinish;
            use crate::backend::cuda::ops::moe::prefill::PrefillOps;
            use crate::backend::cuda::ops::moe::prefill::prefill_scratch_bytes;
            let prefill = PrefillOps::new(&device.ctx, stream, ExpertFormat::Fp8W8a16)?;
            let bytes = prefill_scratch_bytes(2, 2, 1, 1, H, I, Some(slot))?;
            let buffer = stream.alloc_zeros::<u8>(bytes as usize)?;
            let scratch = Scratch {
                ptr: buffer.device_ptr(stream).0,
                bytes,
            };
            let finish = |x: Tensor<bf16, 2>, y: TensorMut<bf16, 2>| -> Result<MoePrefillFinish> {
                Ok(MoePrefillFinish {
                    x,
                    expert_inter: I as u32,
                    ids: rt.ids,
                    final_active: rt.active,
                    contributions: all.contributions,
                    done: all.done.read(),
                    experts: 1,
                    shared_gate: gate.shared_gate,
                    shared_up: gate.shared_up,
                    shared_down: gate.shared_down,
                    shared_expert_gate: Some(gate.seg),
                    y,
                })
            };
            for (peer, residual) in [(false, false), (true, false), (false, true), (true, true)] {
                stream.memset_zeros(&mut all.y_dev)?;
                let f = finish(gate.x, testing::dense_mut(&all.y_dev, stream, 2, H as u32)?)?;
                let routed = testing::dense(&all._contrib_dev, stream, 2, H as u32)?;
                match (peer, residual) {
                    (false, false) => prefill.prefill_finish(stream, f, &scratch)?,
                    (true, false) => prefill.prefill_finish_routed(stream, f, routed, &scratch)?,
                    (false, true) => prefill.prefill_finish_residual(stream, f, &scratch)?,
                    (true, true) => {
                        prefill.prefill_finish_routed_residual(stream, f, routed, &scratch)?
                    }
                }
                assert_eq!(
                    stream.clone_dtoh(&all.y_dev)?,
                    y,
                    "prefill finish peer={peer} residual={residual}"
                );
            }
            if half {
                let mut overflowing = vec![pack(0.0); 2 * H];
                overflowing[0] = pack(256.0);
                let x = stream.clone_htod(&overflowing)?;
                let err = prefill
                    .prefill_finish(
                        stream,
                        finish(
                            testing::dense(&x, stream, 2, H as u32)?,
                            testing::dense_mut(&all.y_dev, stream, 2, H as u32)?,
                        )?,
                        &scratch,
                    )
                    .unwrap_err();
                assert!(
                    err.to_string().contains("MoE shared SiLU product"),
                    "{err:#}"
                );
            }
        }
        let intermediates = stream.clone_dtoh(&scratch_mem)?;
        assert_eq!(stream.clone_dtoh(&io._done_dev)?, [1, 1]);
        for (row, a) in [1.0f32, -2.0].into_iter().enumerate() {
            let h = round(round(a / (1.0 + (-a).exp())) * (2.0 * a));
            let scale = round(1.0 / (1.0 + (-a).exp()));
            let shared0 = round(round(a / (1.0 + (-a).exp())) * a);
            assert_eq!(scales[row].to_bits(), pack(scale).to_bits());
            assert_eq!(shared[row * H].to_bits(), pack(shared0).to_bits());
            let index = 2 * row * I;
            assert_eq!(
                u16::from_le_bytes(intermediates[index..index + 2].try_into()?),
                pack(h).to_bits()
            );
            for (col, got) in y[row * H..][..H].iter().enumerate() {
                let routed = round(round(h * if col % 2 == 0 { 0.5 } else { -0.5 }) * 0.375);
                let target = routed
                    + if col == 0 {
                        round(scale * shared0)
                    } else {
                        0.0
                    };
                assert_eq!(
                    got.to_bits(),
                    pack(target).to_bits(),
                    "lane16={lane16} row={row} col={col}"
                );
            }
        }
    }
    if half {
        let name = concat!(module_path!(), "::decode_w8a16_physical_words_gpu");
        let short = name.split_once("::").context("test crate module")?.1;
        for lane in ["8", "16"] {
            let status = Command::new(std::env::current_exe()?)
                .args([short, "--exact", "--include-ignored", "--test-threads=1"])
                .env("FF_MOE_W8A16_OVERFLOW_CHILD", lane)
                .status()?;
            ensure!(
                status.code() == Some(42),
                "W8A16 lane{lane} narrowing child returned {status}"
            );
        }
    }
    println!(
        "W8A16_PHYSICAL_WORDS_PASS H={H} I={I} legacy=1 lane16=1 channel_scale=3f80 fp16={half}"
    );
    Ok(())
}

/// Per-output-channel W8A16 quantization of one weight row:
/// s = amax(|w|)/448 in f32 (scale stored BF16), codes = e4m3(w/s).
fn quantize_row(row: &[bf16]) -> (Vec<u8>, bf16) {
    let amax = row.iter().map(|w| w.to_f32().abs()).fold(0.0f32, f32::max);
    if amax == 0.0 {
        return (vec![0u8; row.len()], bf16::from_f32(0.0));
    }
    let codes = row
        .iter()
        .map(|&w| crate::numerics::fp8::encode_e4m3(w.to_f32() / (amax / 448.0)))
        .collect();
    (codes, bf16::from_f32(amax / 448.0))
}

/// Per-expert W8A16 slots in the checkpoint in-slot order plus the
/// materialized effective BF16 weights bf16(f32(code) * f32(scale)).
struct W8a16World {
    slots: Vec<u8>,
    effective_gate_up: Vec<bf16>,
    effective_down: Vec<bf16>,
    slot_bytes: u64,
}

fn w8a16_world(fx: &reference::MoeFixture) -> Result<W8a16World> {
    let (e, h, i) = (fx.dims.experts, fx.dims.hidden, fx.dims.inter);
    let layout = ExpertLayout::new(
        ExpertFormat::Fp8W8a16,
        &ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: e as u32,
            hidden: h as u32,
            intermediate: i as u32,
            top_k: fx.dims.top_k as u32,
        },
    )?;
    let slot_bytes = layout.slot_bytes();
    let weight = i * h;
    let mut slots = vec![0u8; e * slot_bytes as usize];
    let mut effective_gate_up = vec![bf16::from_f32(0.0); e * 2 * i * h];
    let mut effective_down = vec![bf16::from_f32(0.0); e * h * i];
    let mut quantize_into =
        |row: &[bf16], codes_at: usize, scale_at: usize, effective: &mut [bf16]| {
            let (codes, scale) = quantize_row(row);
            assert_eq!(codes.len(), effective.len());
            slots[codes_at..codes_at + codes.len()].copy_from_slice(&codes);
            slots[scale_at..scale_at + 2].copy_from_slice(&scale.to_bits().to_le_bytes());
            for (dst, &code) in effective.iter_mut().zip(&codes) {
                *dst = crate::numerics::fp8::effective_weight(code, scale);
            }
        };
    for ex in 0..e {
        let base = ex * slot_bytes as usize;
        for j in 0..i {
            quantize_into(
                fx.gate_row(ex, j),
                base + j * h,
                base + 3 * weight + 2 * j,
                &mut effective_gate_up[(ex * 2 * i + j) * h..][..h],
            );
            quantize_into(
                fx.up_row(ex, j),
                base + weight + j * h,
                base + 3 * weight + 2 * (i + j),
                &mut effective_gate_up[(ex * 2 * i + i + j) * h..][..h],
            );
        }
        for d in 0..h {
            quantize_into(
                fx.down_row(ex, d),
                base + 2 * weight + d * i,
                base + 3 * weight + 4 * i + 2 * d,
                &mut effective_down[(ex * h + d) * i..][..i],
            );
        }
    }
    assert!(
        !slots.iter().any(|&b| (b & 0x7f) == 0x7f),
        "fixture quantization produced the reserved e4m3 code"
    );
    Ok(W8a16World {
        slots,
        effective_gate_up,
        effective_down,
        slot_bytes,
    })
}

fn u16_words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn bf16_bits(words: &[bf16]) -> Vec<u16> {
    words.iter().map(|w| w.to_bits()).collect()
}

fn row<T: Copy>(tensor: Tensor<T, 2>, index: usize) -> Result<Tensor<T, 2>> {
    ensure!(index < tensor.shape[0] as usize, "test row outside tensor");
    let offset = index as u64 * tensor.stride[0] * size_of::<T>() as u64;
    // SAFETY: the original view owns the complete row and outlives every test launch.
    unsafe {
        Tensor::new(
            tensor.ptr + offset,
            [1, tensor.shape[1]],
            tensor.stride,
            tensor.span_bytes - offset,
        )
    }
}

fn invariant_decode(
    device: &Device,
    rounding: crate::model_spec::SwigluRounding,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
) -> Result<()> {
    use crate::backend::cpu::expert_ffn as cpu;
    let max_rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let mut fx = reference::fixture(
        MoeDims {
            experts: 17,
            ..MoeDims::minicpm47(max_rows)
        },
        3,
    );
    let (e, k, h, i) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let once = rounding == crate::model_spec::SwigluRounding::Once;
    if once {
        fx.x[h] = bf16::ONE;
        fx.x[h + 1] = bf16::ZERO;
        let base = 5 * 2 * i * h;
        fx.gate_up[base..base + 2 * i * h].fill(bf16::ZERO);
        fx.gate_up[base] = bf16::from_bits(0x3f49);
        fx.gate_up[base + 1] = bf16::from_f32(352.0);
        fx.gate_up[base + i * h] = bf16::from_bits(0x3e5f);
        fx.gate_up[base + i * h + 1] = bf16::from_f32(97.5);
        fx.down[5 * h * i..6 * h * i].fill(bf16::ZERO);
        for column in 0..h {
            fx.down[5 * h * i + column * i] = bf16::ONE;
        }
    }
    let world = w8a16_world(&fx)?;
    if once {
        ensure!(
            world.effective_gate_up[5 * 2 * i * h].to_bits() == 0x3f49
                && world.effective_gate_up[(5 * 2 * i + i) * h].to_bits() == 0x3e5f
                && world.effective_down[5 * h * i].to_bits() == bf16::ONE.to_bits(),
            "Once control effective FP8 weights differ"
        );
    }
    let half = device.info.arch.fp16_stored_half();
    let fx_x_half: Vec<bf16> =
        fx.x.iter()
            .map(|w| testing::physical_half(w.to_f32(), true))
            .collect();
    let fx_x_cpu_half: Vec<bf16> = fx_x_half
        .iter()
        .map(|&w| bf16::from_f32(testing::widen_half(w, true)))
        .collect();
    let mut arena = fx.gate_up.clone();
    arena.extend_from_slice(&fx.down);
    let s = &device.stream;
    let x = s.clone_htod(&fx.x)?;
    let x_half = half.then(|| s.clone_htod(&fx_x_half)).transpose()?;
    let gu = s.clone_htod(&fx.gate_up)?;
    let dn = s.clone_htod(&fx.down)?;
    let fp8 = s.clone_htod(&world.slots)?;
    let shared_gate = s.clone_htod(&fx.shared_gate)?;
    let shared_up = s.clone_htod(&fx.shared_up)?;
    let shared_down = s.clone_htod(&fx.shared_down)?;
    let shared_expert_gate = s.clone_htod(&fx.shared_expert_gate)?;
    let ids: Vec<_> = (0..max_rows * k)
        .map(|a| ((a / k * 5 + a % k * 3) % e) as i32)
        .collect();
    let mut weights: Vec<_> = (0..max_rows * k)
        .map(|a| bf16::from_f32(1.0 / (2 + (a * 7) % 19) as f32))
        .collect();
    if once {
        weights[k] = bf16::from_f32(0.5);
    }
    let ids_device = s.clone_htod(&ids)?;
    let weights_device = s.clone_htod(&weights)?;
    let active = s.clone_htod(&vec![1u32; max_rows * k])?;
    let assigned = s.clone_htod(&vec![1u64; max_rows * k])?;
    let scratch = s.alloc_zeros::<u8>(decode_scratch_bytes(max_rows, k, i) as usize)?;
    let ops = DecodeOps::new_invariant_with_boundaries(&device.ctx, rounding, routed_weight)?;
    let legacy = DecodeOps::new_with_boundaries(&device.ctx, rounding, routed_weight)?;
    let combine = CombineOps::new(&device.ctx)?;
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: e as u32,
        top_k: k as u32,
        hidden: h as u32,
        intermediate: i as u32,
    };
    let layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
    let shape = cpu::Shape::new(h, i)?;
    let mut cpu_scratch = cpu::Scratch::new(&shape);
    device.finish_upload()?;
    let mut defects = 0;
    for format in [ExpertFormat::Bf16, ExpertFormat::Fp8W8a16] {
        let slot = (format == ExpertFormat::Fp8W8a16)
            .then(|| layout.fp8_slot())
            .flatten();
        let physical_half = half && slot.is_some();
        let x_device = if physical_half {
            x_half.as_ref().context("missing physical FP16 x buffer")?
        } else {
            &x
        };
        let table = if slot.is_some() {
            let base = fp8.device_ptr(s).0;
            testing::slots(s, e, base, world.slot_bytes, base, world.slot_bytes)?
        } else {
            testing::slots(
                s,
                e,
                gu.device_ptr(s).0,
                (2 * i * h * 2) as u64,
                dn.device_ptr(s).0,
                (h * i * 2) as u64,
            )?
        };
        let routing = Routing {
            ids: testing::dense(&ids_device, s, max_rows as u32, k as u32)?,
            weights: testing::dense(&weights_device, s, max_rows as u32, k as u32)?,
            active: testing::dense(&active, s, max_rows as u32, k as u32)?,
            agen: testing::dense(&assigned, s, max_rows as u32, k as u32)?,
            gu: testing::view(&table.gate_up, s, [e as u32], [1])?,
            dn: testing::view(&table.down, s, [e as u32], [1])?,
            slot_gen: testing::view(&table.generation, s, [e as u32], [1])?,
        };
        let gate = Gate {
            ops: &ops,
            combine: &combine,
            s,
            x: testing::dense(x_device, s, max_rows as u32, h as u32)?,
            shared_gate: testing::dense(&shared_gate, s, i as u32, h as u32)?,
            shared_up: testing::dense(&shared_up, s, i as u32, h as u32)?,
            shared_down: testing::dense(&shared_down, s, h as u32, i as u32)?,
            seg: testing::view(&shared_expert_gate, s, [h as u32], [1])?,
            valid: testing::view(&table.valid, s, [e as u32], [1])?,
            scratch: Scratch {
                ptr: scratch.device_ptr(s).0,
                bytes: scratch.len() as u64,
            },
            top_k: k as u32,
            hidden: h as u32,
            expert_inter: i as u32,
            inter: i as u32,
        };
        if !once && slot.is_none() {
            let weights = s.alloc_zeros::<bf16>(1280 * h)?;
            let bytes = decode_scratch_bytes_mixed(max_rows, k, i, 1280);
            let temporary = s.alloc_zeros::<u8>(bytes as usize)?;
            for width in [512, 1024, 1280] {
                let wide = Gate {
                    shared_gate: testing::dense(&weights, s, width, h as u32)?,
                    shared_up: testing::dense(&weights, s, width, h as u32)?,
                    shared_down: testing::dense(&weights, s, h as u32, width)?,
                    scratch: Scratch {
                        ptr: temporary.device_ptr(s).0,
                        bytes,
                    },
                    ..gate
                };
                for rows in [1, max_rows as u32] {
                    if width == 1280 {
                        let mut io = decode_io(s, rows, k as u32, h as u32)?;
                        let marker = bf16::from_bits(0x7fc1);
                        let protected =
                            s.clone_htod(&vec![marker; (rows * 2 * width) as usize + 8])?;
                        let mut logical = testing::dense_mut(&protected, s, rows, h as u32)?;
                        logical.0.span_bytes = u64::from(rows) * h as u64 * 2;
                        let input = wide.input(
                            rows,
                            &routing,
                            io.contributions,
                            &mut logical,
                            &mut io.done,
                        )?;
                        ensure!(
                            ops.contribute_shared(s, &input, &wide.scratch, i as u32, false)
                                .is_err()
                        );
                        ensure!(ops.contribute(s, &input, &wide.scratch, i as u32).is_err());
                        ops.contribute_routed(s, &input, &wide.scratch, i as u32)?;
                        ensure!(
                            s.clone_dtoh(&protected)?
                                .iter()
                                .all(|v| v.to_bits() == marker.to_bits())
                        );
                    } else {
                        let eager = wide.stages(rows, &routing, None, false)?;
                        let replay = wide.stages(rows, &routing, None, true)?;
                        ensure!(eager == replay && eager[1].iter().all(|x| x.to_bits() == 0));
                    }
                }
            }
        }
        let mut alias_io = decode_io(s, 1, k as u32, h as u32)?;
        let mut alias_shared = TensorMut(gate.x.prefix_rows(1)?);
        let alias = gate.input(
            1,
            &routing,
            alias_io.contributions,
            &mut alias_shared,
            &mut alias_io.done,
        )?;
        ensure!(
            crate::backend::cuda::ops::moe::decode::validate(
                &alias,
                &gate.scratch,
                gate.inter,
                crate::backend::cuda::ops::moe::decode::LaunchMode::All
            )
            .is_err(),
            "shared output may not alias the source activation"
        );
        println!(
            "PASS INVARIANT_MOE_ALIAS_CONTROL format={format:?} x_shared_overlap_rejected=true"
        );
        let mut serial: [Vec<bf16>; 3] = std::array::from_fn(|_| Vec::new());
        for r in 0..max_rows {
            let one = Gate {
                x: row(gate.x, r)?,
                scratch: Scratch {
                    ptr: gate.scratch.ptr,
                    bytes: gate.scratch.bytes,
                },
                ..gate
            };
            let route = Routing {
                ids: row(routing.ids, r)?,
                weights: row(routing.weights, r)?,
                active: row(routing.active, r)?,
                agen: row(routing.agen, r)?,
                ..routing
            };
            for (all, values) in serial.iter_mut().zip(one.stages(1, &route, slot, false)?) {
                all.extend(values);
            }
        }
        if once {
            let (expected_word, alt_label, alt_word) = if physical_half {
                (0x2b80u16, "twice_bits", 0x2b7fu16)
            } else {
                (0x3d71u16, "old_reciprocal_bits", 0x3d70u16)
            };
            let mismatches = serial[0][k * h..(k + 1) * h]
                .iter()
                .filter(|value| value.to_bits() != expected_word)
                .count();
            defects += usize::from(mismatches != 0);
            println!(
                "{} INVARIANT_MOE_ONCE_CONTROL format={format:?} row=1 expert=5 expected_bits={expected_word:x} {alt_label}={alt_word:x} bit_mismatches={mismatches}",
                if mismatches == 0 { "PASS" } else { "DEFECT" }
            );
        }
        for rows in [1, 7, 9, max_rows] {
            for graph in [false, true] {
                let got = gate.stages(rows as u32, &routing, slot, graph)?;
                for ((stage, values), reference) in ["contribution", "shared", "combine"]
                    .into_iter()
                    .zip(got)
                    .zip(&serial)
                {
                    let mismatches = values
                        .iter()
                        .zip(reference)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(mismatches != 0);
                    println!(
                        "{} INVARIANT_MOE format={format:?} x=[{rows},{h}] top_k={k} inter={i} stage={stage} graph={graph} bit_mismatches={mismatches}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" }
                    );
                }
            }
        }
        let hidden_cpu = if physical_half { &fx_x_cpu_half } else { &fx.x };
        let mut cpu_pass =
            |isa: cpu::Isa, form: cpu::Form, cpu_output: &mut Vec<bf16>| -> Result<()> {
                for r in 0..max_rows {
                    for c in 0..k {
                        let a = r * k + c;
                        let expert = ids[a] as usize;
                        let output = &mut cpu_output[a * h..(a + 1) * h];
                        if let Some(slot_layout) = slot {
                            let start = expert * world.slot_bytes as usize;
                            cpu::fp8_contribution(
                                isa,
                                cpu::Fp8Contribution {
                                    form,
                                    shape: &shape,
                                    slot: &world.slots[start..start + world.slot_bytes as usize],
                                    slot_layout,
                                    hidden: &hidden_cpu[r * h..(r + 1) * h],
                                    routing: weights[a].to_f32(),

                                    rounding,
                                    limit: 0.0,
                                    routed_weight,
                                },
                                output,
                                &mut cpu_scratch,
                            )?;
                        } else {
                            cpu::contribution(
                                isa,
                                cpu::Contribution {
                                    form,
                                    shape: &shape,
                                    arena: &arena,
                                    weights: &cpu::ExpertWeights {
                                        gate_up: expert * 2 * i * h..(expert + 1) * 2 * i * h,
                                        gate_up_stride: h,
                                        down: fx.gate_up.len() + expert * h * i
                                            ..fx.gate_up.len() + (expert + 1) * h * i,
                                        down_stride: i,
                                    },
                                    hidden: &hidden_cpu[r * h..(r + 1) * h],
                                    routing: weights[a].to_f32(),

                                    rounding,
                                    limit: 0.0,
                                    routed_weight,
                                },
                                output,
                                &mut cpu_scratch,
                            )?;
                        }
                    }
                }
                Ok(())
            };
        let mut cpu_output = vec![bf16::ZERO; max_rows * k * h];
        cpu_pass(cpu::Isa::detect(), cpu::Form::Lane16, &mut cpu_output)?;
        if physical_half {
            let (worst_abs, worst_rel, err_choices) =
                decode_fp8_half_choices(&serial[0], &cpu_output, max_rows * k, h);
            defects += usize::from(err_choices != 0);
            println!(
                "{} INVARIANT_MOE_CPU format={format:?} rows={max_rows} isa={} weighted=true physical_half=true max_abs={worst_abs:.6e} max_rel={worst_rel:.6e} choice_defects={err_choices}",
                if err_choices == 0 { "PASS" } else { "DEFECT" },
                cpu::Isa::detect().name()
            );
            let slot_layout = slot.context("FP8 slot layout missing")?;
            let wrong_expert = (ids[0] as usize + 1) % e;
            let start = wrong_expert * world.slot_bytes as usize;
            let mut wrong_cpu = vec![bf16::ZERO; h];
            let mut ctrl_scratch = cpu::Scratch::new(&shape);
            cpu::fp8_contribution(
                cpu::Isa::detect(),
                cpu::Fp8Contribution {
                    form: cpu::Form::Lane16,
                    shape: &shape,
                    slot: &world.slots[start..start + world.slot_bytes as usize],
                    slot_layout,
                    hidden: &hidden_cpu[..h],
                    routing: weights[0].to_f32(),
                    rounding,
                    limit: 0.0,
                    routed_weight,
                },
                &mut wrong_cpu,
                &mut ctrl_scratch,
            )?;
            let (ctrl_abs, ctrl_rel) = decode_fp8_half_error(&serial[0][..h], &wrong_cpu);
            ensure!(
                decode_fp8_half_exceeds(ctrl_abs, ctrl_rel),
                "wrong-expert FP8 physical-half control undetected: ctrl_abs={ctrl_abs:.6e} ctrl_rel={ctrl_rel:.6e}"
            );
            println!(
                "PASS INVARIANT_MOE_HALF_CONTROL format={format:?} wrong_expert={wrong_expert} ctrl_abs={ctrl_abs:.6e} ctrl_rel={ctrl_rel:.6e}"
            );
        } else {
            let mismatches = cpu_output
                .iter()
                .zip(&serial[0])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(mismatches != 0);
            println!(
                "{} INVARIANT_MOE_CPU format={format:?} rows={max_rows} isa={} weighted=true bit_mismatches={mismatches}",
                if mismatches == 0 { "PASS" } else { "DEFECT" },
                cpu::Isa::detect().name()
            );
        }
        let old = Gate {
            ops: &legacy,
            scratch: Scratch {
                ptr: gate.scratch.ptr,
                bytes: gate.scratch.bytes,
            },
            ..gate
        }
        .stages(1, &routing, slot, false)?;
        let control_ref = if physical_half {
            &serial[0]
        } else {
            &cpu_output
        };
        let mismatches = old[0]
            .iter()
            .zip(control_ref)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if !once {
            ensure!(
                mismatches > 0,
                "legacy lane8 control did not distinguish lane16"
            );
        }
        println!(
            "{} INVARIANT_MOE_CONTROL format={format:?} legacy_lane8=true bit_mismatches={mismatches}",
            if once { "MEASURE" } else { "PASS" }
        );
        // Lane8 arm: the CPU must reproduce the production kernel's 8-lane 4/2/1 tree, not just
        // the lane16 one. The legacy kernel traps above eight rows, so the arm stops there.
        let mut legacy_serial: [Vec<bf16>; 3] = std::array::from_fn(|_| Vec::new());
        for r in 0..max_rows {
            let one = Gate {
                ops: &legacy,
                combine: gate.combine,
                s: gate.s,
                x: row(gate.x, r)?,
                shared_gate: gate.shared_gate,
                shared_up: gate.shared_up,
                shared_down: gate.shared_down,
                seg: gate.seg,
                valid: gate.valid,
                scratch: Scratch {
                    ptr: gate.scratch.ptr,
                    bytes: gate.scratch.bytes,
                },
                top_k: gate.top_k,
                hidden: gate.hidden,
                expert_inter: gate.expert_inter,
                inter: gate.inter,
            };
            let route = Routing {
                ids: row(routing.ids, r)?,
                weights: row(routing.weights, r)?,
                active: row(routing.active, r)?,
                agen: row(routing.agen, r)?,
                ..routing
            };
            for (all, values) in legacy_serial
                .iter_mut()
                .zip(one.stages(1, &route, slot, false)?)
            {
                all.extend(values);
            }
        }
        for rows in [1, 5, 8] {
            for graph in [false, true] {
                let values = Gate {
                    ops: &legacy,
                    scratch: Scratch {
                        ptr: gate.scratch.ptr,
                        bytes: gate.scratch.bytes,
                    },
                    ..gate
                }
                .stages(rows, &routing, slot, graph)?;
                let mismatches = values
                    .iter()
                    .zip(&legacy_serial)
                    .map(|(got, reference)| {
                        got.iter()
                            .zip(reference)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count()
                    })
                    .sum::<usize>();
                defects += usize::from(mismatches != 0);
                println!(
                    "{} INVARIANT_MOE_LANE8_GPU format={format:?} rows={rows} graph={graph} bit_mismatches={mismatches}",
                    if mismatches == 0 { "PASS" } else { "DEFECT" }
                );
            }
        }
        let mut cpu_lane8 = vec![bf16::ZERO; max_rows * k * h];
        cpu_pass(cpu::Isa::detect(), cpu::Form::Lane8, &mut cpu_lane8)?;
        for isa in [cpu::Isa::Avx2, cpu::Isa::Avx512Bf16, cpu::Isa::Neon] {
            if !isa.available() {
                println!("INVARIANT_MOE_CPU_ISA_UNAVAILABLE isa={}", isa.name());
                continue;
            }
            for (form, gpu_ref, cpu_ref) in [
                (cpu::Form::Lane16, &serial[0], &cpu_output),
                (cpu::Form::Lane8, &legacy_serial[0], &cpu_lane8),
            ] {
                let mut forced = vec![bf16::ZERO; max_rows * k * h];
                cpu_pass(isa, form, &mut forced)?;
                if physical_half {
                    let bit_mismatches = forced
                        .iter()
                        .zip(cpu_ref)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let (worst_abs, worst_rel, err_choices) =
                        decode_fp8_half_choices(gpu_ref, &forced, max_rows * k, h);
                    let failed = bit_mismatches != 0 || err_choices != 0;
                    defects += usize::from(failed);
                    println!(
                        "{} INVARIANT_MOE_CPU_FORCED format={format:?} form={form:?} rows={max_rows} isa={} forced=true physical_half=true cpu_bits={bit_mismatches} max_abs={worst_abs:.6e} max_rel={worst_rel:.6e} choice_defects={err_choices}",
                        if !failed { "PASS" } else { "DEFECT" },
                        isa.name()
                    );
                } else {
                    let mismatches = forced
                        .iter()
                        .zip(gpu_ref)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(mismatches != 0);
                    println!(
                        "{} INVARIANT_MOE_CPU_FORCED format={format:?} form={form:?} rows={max_rows} isa={} forced=true bit_mismatches={mismatches}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" },
                        isa.name()
                    );
                }
            }
        }
        let lane16_vs_lane8 = cpu_output
            .iter()
            .zip(&cpu_lane8)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("LANE16_VS_LANE8_CPU bit_mismatches={lane16_vs_lane8}");
        if physical_half {
            let (worst_abs, worst_rel, err_choices) =
                decode_fp8_half_choices(&legacy_serial[0], &cpu_lane8, max_rows * k, h);
            defects += usize::from(err_choices != 0);
            println!(
                "{} INVARIANT_MOE_CPU_LANE8 format={format:?} rows={max_rows} isa={} tree=4/2/1 physical_half=true max_abs={worst_abs:.6e} max_rel={worst_rel:.6e} choice_defects={err_choices}",
                if err_choices == 0 { "PASS" } else { "DEFECT" },
                cpu::Isa::detect().name()
            );
        } else {
            let lane8_mismatches = cpu_lane8
                .iter()
                .zip(&legacy_serial[0])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            for (index, (a, b)) in cpu_lane8.iter().zip(&legacy_serial[0]).enumerate() {
                if a.to_bits() != b.to_bits() {
                    println!(
                        "LANE8_FIRST_MISMATCH index={index} row={} choice={} dim={} cpu={} gpu={}",
                        index / (k * h),
                        (index / h) % k,
                        index % h,
                        a.to_f32(),
                        b.to_f32()
                    );
                    break;
                }
            }
            defects += usize::from(lane8_mismatches != 0);
            println!(
                "{} INVARIANT_MOE_CPU_LANE8 format={format:?} rows={max_rows} isa={} tree=4/2/1 bit_mismatches={lane8_mismatches}",
                if lane8_mismatches == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                },
                cpu::Isa::detect().name()
            );
        }
    }
    println!(
        "INVARIANT_MOE_SUMMARY rounding={rounding:?} routed_weight={routed_weight:?} formats=2 rows=1..16 stages=3 eager_graph=true weighted_CPU=true defects={defects}"
    );
    ensure!(defects == 0, "invariant MoE DEFECT cells={defects}");
    Ok(())
}

/// Per-launch output buffers: contributions [rows, top_k, hidden],
/// shared_out [rows, hidden], done [rows, top_k] (zeroed) and y [rows, hidden].
struct DecodeIo {
    contributions: Tensor<bf16, 3>,
    shared_out: TensorMut<bf16, 2>,
    done: TensorMut<u32, 2>,
    y: TensorMut<bf16, 2>,
    _contrib_dev: CudaSlice<bf16>,
    _shared_out_dev: CudaSlice<bf16>,
    _done_dev: CudaSlice<u32>,
    y_dev: CudaSlice<bf16>,
}

fn decode_io(s: &Arc<CudaStream>, rows: u32, top_k: u32, hidden: u32) -> Result<DecodeIo> {
    let contrib_dev = testing::zeros::<bf16>(s, rows as usize * top_k as usize * hidden as usize)?;
    let contributions = testing::view(
        &contrib_dev,
        s,
        [rows, top_k, hidden],
        [u64::from(top_k) * u64::from(hidden), u64::from(hidden), 1],
    )?;
    let shared_out_dev = testing::zeros::<bf16>(s, rows as usize * hidden as usize)?;
    let shared_out = testing::mut_view(&shared_out_dev, s, [rows, hidden], [u64::from(hidden), 1])?;
    let done_dev = testing::zeros::<u32>(s, rows as usize * top_k as usize)?;
    let done = testing::mut_view(&done_dev, s, [rows, top_k], [u64::from(top_k), 1])?;
    let y_dev = testing::zeros::<bf16>(s, rows as usize * hidden as usize)?;
    let y = testing::mut_view(&y_dev, s, [rows, hidden], [u64::from(hidden), 1])?;
    Ok(DecodeIo {
        contributions,
        shared_out,
        done,
        y,
        _contrib_dev: contrib_dev,
        _shared_out_dev: shared_out_dev,
        _done_dev: done_dev,
        y_dev,
    })
}

#[test]
fn decode_live_span_boundaries() -> Result<()> {
    use crate::backend::cuda::ops::moe::decode::LaunchMode;
    use crate::backend::cuda::ops::moe::decode::validate;
    fn dense<T: Copy, const N: usize>(p: u64, shape: [u32; N]) -> Result<Tensor<T, N>> {
        let (stride, count) = crate::backend::cuda::contracts::dense_layout(shape)?;
        unsafe { Tensor::new(p, shape, stride, count * size_of::<T>() as u64) }
    }
    let scratch = Scratch {
        ptr: 0x8000000,
        bytes: decode_scratch_bytes(1, 8, 512),
    };
    let mut output = TensorMut(dense(0x6000000, [1, 2048])?);
    let mut done = TensorMut(dense(0x7000000, [1, 8])?);
    let mut input = MoeDecode {
        x: dense(0x10000, [1, 2048])?,
        ids: dense(0x20000, [1, 8])?,
        active: dense(0x30000, [1, 8])?,
        weights: dense(0x40000, [1, 8])?,
        slots_gate_up: dense(0x50000, [32])?,
        slots_down: dense(0x50000, [32])?,
        slot_valid: dense(0x60000, [32])?,
        slot_generation: dense(0x70000, [32])?,
        assignment_gen: dense(0x80000, [1, 8])?,
        shared_gate: dense(0x1000000, [512, 2048])?,
        shared_up: dense(0x1000000, [512, 2048])?,
        shared_down: dense(0x2000000, [2048, 512])?,
        shared_expert_gate: Some(dense(0x3000000, [2048])?),
        contributions: dense(0x4000000, [1, 8, 2048])?,
        shared_out: &mut output,
        done: &mut done,
    };
    validate(&input, &scratch, 512, LaunchMode::All)?;
    input.ids.ptr = input.done.0.ptr + 16;
    ensure!(validate(&input, &scratch, 512, LaunchMode::All).is_err());
    validate(&input, &scratch, 512, LaunchMode::Shared)?;
    input.ids.ptr = input.done.0.ptr + 32;
    validate(&input, &scratch, 512, LaunchMode::All)?;
    input.slot_generation.ptr = scratch.ptr;
    ensure!(validate(&input, &scratch, 512, LaunchMode::Routed).is_err());
    validate(&input, &scratch, 512, LaunchMode::Shared)?;
    input.slot_generation.ptr = 0x70000;
    input.shared_expert_gate.as_mut().unwrap().ptr = input.contributions.ptr;
    ensure!(validate(&input, &scratch, 512, LaunchMode::All).is_err());
    validate(&input, &scratch, 512, LaunchMode::Routed)?;
    ensure!(validate(&input, &scratch, 0, LaunchMode::Routed).is_err());
    assert_eq!(decode_scratch_bytes(3, 4, 64), 3 * 5 * 64 * 2 + 3 * 2);
    use crate::backend::cuda::ops::moe::decode::validate_invariant_widths;
    assert!(validate_invariant_widths(2048, 512, Some(1024)).is_ok());
    assert!(validate_invariant_widths(2048, 512, Some(1280)).is_err());
    assert!(validate_invariant_widths(2048, 512, Some(0)).is_err());
    Ok(())
}

/// Per-arm routed bindings: ids/active/weights/assignment_gen views (rows
/// narrowed per launch) and the two slot-table/generation views.
struct Routing {
    ids: Tensor<i32, 2>,
    active: Tensor<u32, 2>,
    weights: Tensor<bf16, 2>,
    agen: Tensor<u64, 2>,
    gu: Tensor<u64, 1>,
    dn: Tensor<u64, 1>,
    slot_gen: Tensor<u64, 1>,
}

struct Gate<'a> {
    ops: &'a DecodeOps,
    combine: &'a CombineOps,
    s: &'a Arc<CudaStream>,
    x: Tensor<bf16, 2>,
    shared_gate: Tensor<bf16, 2>,
    shared_up: Tensor<bf16, 2>,
    shared_down: Tensor<bf16, 2>,
    seg: Tensor<bf16, 1>,
    valid: Tensor<u32, 1>,
    scratch: Scratch,
    top_k: u32,
    hidden: u32,
    expert_inter: u32,
    inter: u32,
}

impl Gate<'_> {
    fn stages(
        &self,
        rows: u32,
        routing: &Routing,
        layout: Option<&crate::experts::catalogue::Fp8Slot>,
        graph: bool,
    ) -> Result<[Vec<bf16>; 3]> {
        let mut io = decode_io(self.s, rows + 1, self.top_k, self.hidden)?;
        let words = rows as usize * self.hidden as usize;
        let choices = rows as usize * self.top_k as usize;
        let marker = bf16::from_bits(0x7fc1);
        self.s
            .memcpy_htod(&vec![marker; io._contrib_dev.len()], &mut io._contrib_dev)?;
        self.s.memcpy_htod(
            &vec![marker; io._shared_out_dev.len()],
            &mut io._shared_out_dev,
        )?;
        self.s
            .memcpy_htod(&vec![marker; io.y_dev.len()], &mut io.y_dev)?;
        self.s
            .memcpy_htod(&vec![0xfeedbeefu32; io._done_dev.len()], &mut io._done_dev)?;
        io.contributions = io.contributions.prefix_rows(rows)?;
        io.shared_out = TensorMut(io.shared_out.read().prefix_rows(rows)?);
        io.done = TensorMut(io.done.read().prefix_rows(rows)?);
        io.y = TensorMut(io.y.read().prefix_rows(rows)?);
        let input = self.input(
            rows,
            routing,
            io.contributions,
            &mut io.shared_out,
            &mut io.done,
        )?;
        let mut done = io._done_dev.slice_mut(..choices);
        let mut execute = || -> Result<()> {
            self.s.memset_zeros(&mut done)?;
            self.ops.decode(
                self.s,
                &input,
                &mut io.y,
                &self.scratch,
                layout,
                self.expert_inter,
            )
        };
        execute()?;
        if graph {
            self.s.synchronize()?;
            testing::capture(self.s, &mut execute)?.launch()?;
        }
        self.s.synchronize()?;
        let completed = self.s.clone_dtoh(&io._done_dev)?;
        ensure!(
            completed[..choices].iter().all(|&v| v == 1)
                && completed[choices..].iter().all(|&v| v == 0xfeedbeef),
            "invariant FFN completion/tail rows={rows} graph={graph}"
        );
        let mut stages = [
            self.s.clone_dtoh(&io._contrib_dev)?,
            self.s.clone_dtoh(&io._shared_out_dev)?,
            self.s.clone_dtoh(&io.y_dev)?,
        ];
        for (stage, count) in stages
            .iter_mut()
            .zip([words * self.top_k as usize, words, words])
        {
            ensure!(
                stage[..count].iter().all(|v| v.is_finite())
                    && stage[count..]
                        .iter()
                        .all(|v| v.to_bits() == marker.to_bits()),
                "invariant FFN finite/tail rows={rows} graph={graph}"
            );
            stage.truncate(count);
        }
        Ok(stages)
    }

    fn input<'a>(
        &self,
        rows: u32,
        rt: &Routing,
        contributions: Tensor<bf16, 3>,
        shared_out: &'a mut TensorMut<bf16, 2>,
        done: &'a mut TensorMut<u32, 2>,
    ) -> Result<MoeDecode<'a>> {
        Ok(MoeDecode {
            x: self.x.prefix_rows(rows)?,
            ids: rt.ids.prefix_rows(rows)?,
            active: rt.active.prefix_rows(rows)?,
            weights: rt.weights.prefix_rows(rows)?,
            slots_gate_up: rt.gu,
            slots_down: rt.dn,
            slot_valid: self.valid,
            slot_generation: rt.slot_gen,
            assignment_gen: rt.agen.prefix_rows(rows)?,
            shared_gate: self.shared_gate,
            shared_up: self.shared_up,
            shared_down: self.shared_down,
            shared_expert_gate: Some(self.seg),
            contributions,
            shared_out,
            done,
        })
    }

    /// contribute + shared_scale + combine through DecodeOps::decode.
    fn run(&self, rows: u32, rt: &Routing) -> Result<Vec<bf16>> {
        let mut io = decode_io(self.s, rows, self.top_k, self.hidden)?;
        {
            let input = self.input(rows, rt, io.contributions, &mut io.shared_out, &mut io.done)?;
            self.ops.decode(
                self.s,
                &input,
                &mut io.y,
                &self.scratch,
                None,
                self.expert_inter,
            )?;
        }
        self.s.synchronize()?;
        self.s
            .clone_dtoh(&io.y_dev)
            .context("read MoE decode output")
    }

    /// contribute, then shared_scale and combine called directly.
    fn run_split(&self, rows: u32, rt: &Routing) -> Result<Vec<bf16>> {
        let mut io = decode_io(self.s, rows, self.top_k, self.hidden)?;
        {
            let input = self.input(rows, rt, io.contributions, &mut io.shared_out, &mut io.done)?;
            self.ops
                .contribute(self.s, &input, &self.scratch, self.expert_inter)?;
            let scale_ptr = self.scratch.ptr
                + (u64::from(rows) * u64::from(self.top_k) * u64::from(self.expert_inter)
                    + u64::from(rows) * u64::from(self.inter))
                    * 2;
            let mut scale = unsafe {
                TensorMut::<bf16, 2>::new(scale_ptr, [rows, 1], [1, 1], u64::from(rows) * 2)?
            };
            let shared_gate = input
                .shared_expert_gate
                .context("split decode reference has no shared gate")?;
            self.combine
                .shared_scale(self.s, input.x, shared_gate, &mut scale)?;
            let combine_input = MoeCombine {
                ids: input.ids,
                final_active: input.active,
                done: input.done.read(),
                contributions: input.contributions,
                shared_out: input.shared_out.read(),
                x: input.x,
                shared_expert_gate: Some(shared_gate),
                scale: Some(scale),
                y: TensorMut(io.y.read()),
            };
            self.combine.combine(self.s, &combine_input)?;
        }
        self.s.synchronize()?;
        self.s
            .clone_dtoh(&io.y_dev)
            .context("read MoE decode output")
    }

    /// contribute only, synchronized; trap children discriminate the error.
    fn contribute_sync(&self, rows: u32, rt: &Routing) -> Result<()> {
        let mut io = decode_io(self.s, rows, self.top_k, self.hidden)?;
        let input = self.input(rows, rt, io.contributions, &mut io.shared_out, &mut io.done)?;
        self.ops
            .contribute(self.s, &input, &self.scratch, self.expert_inter)?;
        self.s.synchronize().context("synchronize MoE contribution")
    }
}

/// A device-side trap aborts the launch and surfaces as
/// CUDA_ERROR_LAUNCH_FAILED; any other outcome (including success) fails the
/// child with exit 101 so the parent rejects it.
fn trap_exit(outcome: Result<()>) -> ! {
    match outcome {
        Ok(()) => {
            eprintln!("FF_MOE_CHILD: launch completed; trap did not fire");
            std::process::exit(101);
        }
        Err(error) if testing::is_device_trap(&error) => std::process::exit(3),
        Err(error) => {
            eprintln!("FF_MOE_CHILD: {error:?}");
            std::process::exit(101);
        }
    }
}

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn decode_expert_ffn_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    if std::env::var_os("FF_MOE_CHILD").is_none() {
        for (rounding, routed_weight) in [
            (
                crate::model_spec::SwigluRounding::Twice,
                crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            ),
            (
                crate::model_spec::SwigluRounding::Once,
                crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16,
            ),
        ] {
            invariant_decode(&device, rounding, routed_weight)?;
        }
    }
    let ops = DecodeOps::new(&device.ctx)?;
    let combine_ops = CombineOps::new(&device.ctx)?;
    let s = &device.stream;
    {
        let dims = MoeDims::minicpm47(2);
        let (rows, k, h) = (dims.rows, dims.top_k, dims.hidden);
        let mut io = decode_io(s, rows as u32, k as u32, h as u32)?;
        let half_ulp = 2f32.powi(-8);
        let mut contributions = vec![bf16::ZERO; rows * k * h];
        let mut shared = vec![bf16::ZERO; rows * h];
        for row in 0..rows {
            let sign = if row == 0 { 1.0 } else { -1.0 };
            contributions[row * k * h..][..h].fill(bf16::from_f32(sign));
            contributions[(row * k + 1) * h..][..h].fill(bf16::from_f32(sign * half_ulp));
            shared[row * h..][..h].fill(bf16::from_f32(sign * half_ulp));
        }
        s.memcpy_htod(&contributions, &mut io._contrib_dev)?;
        s.memcpy_htod(&shared, &mut io._shared_out_dev)?;
        let ids = testing::upload(s, (0..rows * k).map(|c| (c % k) as i32).collect())?;
        let active = testing::upload(s, vec![1u32; rows * k])?;
        let scale = testing::upload(s, vec![bf16::ONE; rows])?;
        let active_view = testing::dense(&active, s, rows as u32, k as u32)?;
        combine_ops.combine(
            s,
            &MoeCombine {
                ids: testing::dense(&ids, s, rows as u32, k as u32)?,
                final_active: active_view,
                done: active_view,
                contributions: io.contributions,
                shared_out: io.shared_out.read(),
                x: io.shared_out.read(),
                shared_expert_gate: Some(testing::view(&io._shared_out_dev, s, [h as u32], [1])?),
                scale: Some(testing::dense_mut(&scale, s, rows as u32, 1)?),
                y: TensorMut(io.y.read()),
            },
        )?;
        s.synchronize()?;
        let output = s.clone_dtoh(&io.y_dev)?;
        let mismatches = output
            .iter()
            .enumerate()
            .filter(|(word, value)| {
                let expected = bf16::from_f32(if *word < h { 1.0 } else { -1.0 });
                value.to_bits() != expected.to_bits()
            })
            .count();
        println!(
            "{} moe_combine_bf16_boundary rows={rows} top_k={k} hidden={h} bit_mismatches={mismatches}",
            if mismatches == 0 { "PASS" } else { "DEFECT" }
        );
        anyhow::ensure!(mismatches == 0, "DEFECT routed/shared BF16 boundary");

        let mut ungated_shared = vec![bf16::ZERO; rows * h];
        for row in 0..rows {
            let value = if row == 0 { 0.25 } else { -0.25 };
            ungated_shared[row * h..][..h].fill(bf16::from_f32(value));
        }
        s.memcpy_htod(&ungated_shared, &mut io._shared_out_dev)?;
        combine_ops.combine(
            s,
            &MoeCombine {
                ids: testing::dense(&ids, s, rows as u32, k as u32)?,
                final_active: active_view,
                done: active_view,
                contributions: io.contributions,
                shared_out: io.shared_out.read(),
                x: io.shared_out.read(),
                shared_expert_gate: None,
                scale: None,
                y: TensorMut(io.y.read()),
            },
        )?;
        s.synchronize()?;
        let ungated = s.clone_dtoh(&io.y_dev)?;
        let ungated_mismatches = ungated
            .iter()
            .enumerate()
            .filter(|(word, value)| {
                let expected = bf16::from_f32(if *word < h { 1.25 } else { -1.25 });
                value.to_bits() != expected.to_bits()
            })
            .count();
        println!(
            "{} moe_combine_ungated rows={rows} top_k={k} hidden={h} bit_mismatches={ungated_mismatches}",
            if ungated_mismatches == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        anyhow::ensure!(ungated_mismatches == 0, "DEFECT ungated shared expert");
    }
    let fx = reference::fixture(MoeDims::minicpm47(8), 0);
    let (e, k, h, i) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let (eu, ku, hu, iu) = (e as u32, k as u32, h as u32, i as u32);

    let x_dev = testing::upload_device(&device, fx.x.clone())?;
    let gu_dev = testing::upload_device(&device, fx.gate_up.clone())?;
    let dn_dev = testing::upload_device(&device, fx.down.clone())?;
    let sg_dev = testing::upload_device(&device, fx.shared_gate.clone())?;
    let su_dev = testing::upload_device(&device, fx.shared_up.clone())?;
    let sd_dev = testing::upload_device(&device, fx.shared_down.clone())?;
    let se_dev = testing::upload_device(&device, fx.shared_expert_gate.clone())?;
    device.finish_upload()?;

    let mut ids_host = Vec::with_capacity(8 * k);
    let mut weights_host = Vec::with_capacity(8 * k);
    for r in 0..8 {
        let routed = reference::route_row(&fx, r);
        ids_host.extend_from_slice(&routed.ids);
        weights_host.extend_from_slice(&routed.weights);
    }
    let ids_dev = testing::upload(s, ids_host.clone())?;
    let weights_dev = testing::upload(s, weights_host.clone())?;
    let keep_all: Vec<usize> = (0..k).collect();

    let (gu_base, dn_base) = (gu_dev.device_ptr(s).0, dn_dev.device_ptr(s).0);
    let (gu_stride, dn_stride) = ((2 * i * h * 2) as u64, ((h * i * 2) as u64));
    let table = testing::slots(s, e, gu_base, gu_stride, dn_base, dn_stride)?;
    let gu_view = testing::view(&table.gate_up, s, [eu], [1])?;
    let dn_view = testing::view(&table.down, s, [eu], [1])?;
    let valid_view = testing::view(&table.valid, s, [eu], [1])?;
    let gen_view = testing::view(&table.generation, s, [eu], [1])?;
    let x_full = testing::dense(&x_dev, s, 8, hu)?;
    let ids_full = testing::dense(&ids_dev, s, 8, ku)?;
    let weights_full = testing::dense(&weights_dev, s, 8, ku)?;
    let active_dev = testing::upload(s, vec![1u32; 8 * k])?;
    let active_full = testing::dense(&active_dev, s, 8, ku)?;
    let agen1_dev = testing::upload(s, vec![1u64; 8 * k])?;
    let agen1_full = testing::dense(&agen1_dev, s, 8, ku)?;
    let shared_gate_view = testing::dense(&sg_dev, s, iu, hu)?;
    let shared_up_view = testing::dense(&su_dev, s, iu, hu)?;
    let shared_down_view = testing::dense(&sd_dev, s, hu, iu)?;
    let seg_view = testing::view(&se_dev, s, [hu], [1])?;
    let scratch_mem = testing::zeros::<u8>(s, decode_scratch_bytes(8, k, i) as usize)?;
    let scratch = Scratch {
        ptr: scratch_mem.device_ptr(s).0,
        bytes: decode_scratch_bytes(8, k, i),
    };
    let gate = Gate {
        ops: &ops,
        combine: &combine_ops,
        s,
        x: x_full,
        shared_gate: shared_gate_view,
        shared_up: shared_up_view,
        shared_down: shared_down_view,
        seg: seg_view,
        valid: valid_view,
        scratch,
        top_k: ku,
        hidden: hu,
        expert_inter: iu,
        inter: iu,
    };

    match std::env::var("FF_MOE_CHILD").as_deref() {
        Ok("stale") => {
            let victim = ids_host[0] as usize;
            let mut gens = vec![1u64; e];
            gens[victim] = 2;
            let gens_dev = testing::upload(s, gens)?;
            let gens_view = testing::view(&gens_dev, s, [eu], [1])?;
            let rt = Routing {
                ids: ids_full.prefix_rows(1)?,
                active: active_full.prefix_rows(1)?,
                weights: weights_full.prefix_rows(1)?,
                agen: agen1_full.prefix_rows(1)?,
                gu: gu_view,
                dn: dn_view,
                slot_gen: gens_view,
            };
            trap_exit(gate.contribute_sync(1, &rt));
        }
        Ok("dup") => {
            let mut dup_ids = ids_host[..k].to_vec();
            dup_ids[1] = dup_ids[0];
            let dup_dev = testing::upload(s, dup_ids)?;
            let dup_view = testing::dense(&dup_dev, s, 1, ku)?;
            let rt = Routing {
                ids: dup_view,
                active: active_full.prefix_rows(1)?,
                weights: weights_full.prefix_rows(1)?,
                agen: agen1_full.prefix_rows(1)?,
                gu: gu_view,
                dn: dn_view,
                slot_gen: gen_view,
            };
            trap_exit(gate.contribute_sync(1, &rt));
        }
        Ok(other) => {
            eprintln!("FF_MOE_CHILD={other}: unknown trap arm");
            std::process::exit(101);
        }
        Err(_) => {}
    }

    for rows in [5u32, 8] {
        let rt = Routing {
            ids: ids_full.prefix_rows(rows)?,
            active: active_full.prefix_rows(rows)?,
            weights: weights_full.prefix_rows(rows)?,
            agen: agen1_full.prefix_rows(rows)?,
            gu: gu_view,
            dn: dn_view,
            slot_gen: gen_view,
        };
        let got = gate.run(rows, &rt)?;
        let sample: Vec<usize> = (0..rows as usize).collect();
        let tol = reference::tolerance(&fx, &sample)?;
        let mut worst = 0.0f64;
        for r in 0..rows as usize {
            let want = reference::moe_row_ids(
                &fx,
                r,
                &ids_host[r * k..(r + 1) * k],
                &weights_host[r * k..(r + 1) * k],
                &keep_all,
                Combine::Fp32,
            );
            let (diff, _) = crate::numerics::verify::max_abs_rmse(
                &format!("moe.decode.r{rows}.row{r}"),
                &got[r * h..(r + 1) * h],
                &want,
            )?;
            worst = worst.max(diff);
            anyhow::ensure!(
                diff <= f64::from(tol),
                "decode rows={rows} row={r} max diff {diff:e} exceeds tolerance {tol:e}"
            );
            println!("MOE_DECODE_SPREAD rows={rows} row={r} max_diff={diff:e} tol={tol:e}");
        }
        println!("MOE_DECODE rows={rows} worst_diff={worst:e} tol={tol:e} PASS");
    }

    {
        let dropped = [2usize, 5];
        let keep: Vec<usize> = (0..k).filter(|c| !dropped.contains(c)).collect();
        let mut partial = vec![1u32; 8 * k];
        for &c in &dropped {
            partial[c] = 0;
        }
        let partial_dev = testing::upload(s, partial)?;
        let partial_view = testing::dense(&partial_dev, s, 8, ku)?;
        let rt = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: partial_view.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen1_full.prefix_rows(1)?,
            gu: gu_view,
            dn: dn_view,
            slot_gen: gen_view,
        };
        let got = gate.run(1, &rt)?;
        let want = reference::moe_row_ids(
            &fx,
            0,
            &ids_host[..k],
            &weights_host[..k],
            &keep,
            Combine::Fp32,
        );
        let tol = reference::tolerance(&fx, &[0])?;
        let (diff, _) =
            crate::numerics::verify::max_abs_rmse("moe.decode.partial", &got[..h], &want)?;
        anyhow::ensure!(
            diff <= f64::from(tol),
            "partial-active row 0 (dropped {dropped:?}) max diff {diff:e} exceeds tolerance {tol:e}"
        );
        println!("MOE_DECODE_PARTIAL row=0 dropped={dropped:?} max_diff={diff:e} tol={tol:e} PASS");
    }

    {
        let mut mixed_dims = MoeDims::new(2, 16, 4, 128, 64);
        mixed_dims.shared_inter = 128;
        let mixed = reference::fixture(mixed_dims, 11);
        let (mi, msi, mh, mk, me) = (
            mixed.dims.inter,
            mixed.dims.shared_inter,
            mixed.dims.hidden,
            mixed.dims.top_k,
            mixed.dims.experts,
        );
        let x_m = testing::upload_device(&device, mixed.x.clone())?;
        let gu_m = testing::upload_device(&device, mixed.gate_up.clone())?;
        let dn_m = testing::upload_device(&device, mixed.down.clone())?;
        let sg_m = testing::upload_device(&device, mixed.shared_gate.clone())?;
        let su_m = testing::upload_device(&device, mixed.shared_up.clone())?;
        let sd_m = testing::upload_device(&device, mixed.shared_down.clone())?;
        let se_m = testing::upload_device(&device, mixed.shared_expert_gate.clone())?;
        device.finish_upload()?;
        let routed = reference::route_row(&mixed, 0);
        let ids_m = testing::upload(s, routed.ids.clone())?;
        let weights_m = testing::upload(s, routed.weights.clone())?;
        let active_m = testing::upload(s, vec![1u32; mk])?;
        let generations_m = testing::upload(s, vec![1u64; me])?;
        let valid_m = testing::upload(s, vec![1u32; me])?;
        let gu_base_m = gu_m.device_ptr(s).0;
        let dn_base_m = dn_m.device_ptr(s).0;
        let gu_stride_m = (2 * mi * mh * 2) as u64;
        let dn_stride_m = (mh * mi * 2) as u64;
        let gu_table_m: Vec<u64> = (0..me)
            .map(|expert| gu_base_m + expert as u64 * gu_stride_m)
            .collect();
        let dn_table_m: Vec<u64> = (0..me)
            .map(|expert| dn_base_m + expert as u64 * dn_stride_m)
            .collect();
        let gu_table_dev = testing::upload(s, gu_table_m)?;
        let dn_table_dev = testing::upload(s, dn_table_m)?;
        let scratch_m =
            testing::zeros::<u8>(s, decode_scratch_bytes_mixed(1, mk, mi, msi) as usize)?;
        let mixed_gate = Gate {
            ops: &ops,
            combine: &combine_ops,
            s,
            x: testing::dense(&x_m, s, 2, mh as u32)?,
            shared_gate: testing::dense(&sg_m, s, msi as u32, mh as u32)?,
            shared_up: testing::dense(&su_m, s, msi as u32, mh as u32)?,
            shared_down: testing::dense(&sd_m, s, mh as u32, msi as u32)?,
            seg: testing::view(&se_m, s, [mh as u32], [1])?,
            valid: testing::view(&valid_m, s, [me as u32], [1])?,
            scratch: Scratch {
                ptr: scratch_m.device_ptr(s).0,
                bytes: decode_scratch_bytes_mixed(1, mk, mi, msi),
            },
            top_k: mk as u32,
            hidden: mh as u32,
            expert_inter: mi as u32,
            inter: msi as u32,
        };
        let mixed_rt = Routing {
            ids: testing::dense(&ids_m, s, 1, mk as u32)?,
            active: testing::dense(&active_m, s, 1, mk as u32)?,
            weights: testing::dense(&weights_m, s, 1, mk as u32)?,
            agen: testing::dense(&generations_m, s, 1, mk as u32)?,
            gu: testing::view(&gu_table_dev, s, [me as u32], [1])?,
            dn: testing::view(&dn_table_dev, s, [me as u32], [1])?,
            slot_gen: testing::view(&generations_m, s, [me as u32], [1])?,
        };
        let got = mixed_gate.run(1, &mixed_rt)?;
        let want = reference::moe_row_ids(
            &mixed,
            0,
            &routed.ids,
            &routed.weights,
            &(0..mk).collect::<Vec<_>>(),
            Combine::Fp32,
        );
        let tol = reference::tolerance(&mixed, &[0])?;
        let (diff, _) =
            crate::numerics::verify::max_abs_rmse("moe.decode.mixed", &got[..mh], &want)?;
        anyhow::ensure!(
            diff <= f64::from(tol),
            "mixed shared width max diff {diff:e} exceeds tolerance {tol:e}"
        );
        println!(
            "MOE_DECODE_MIXED expert_inter={mi} shared_inter={msi} max_diff={diff:e} tol={tol:e} PASS"
        );
    }

    let tol0 = reference::tolerance(&fx, &[0])?;
    {
        let routed = reference::route_row(&fx, 0);
        let mut pair = (0usize, 1usize);
        let mut spread = 0.0f32;
        for c0 in 0..routed.weights.len() {
            for c1 in c0 + 1..routed.weights.len() {
                let d = (routed.weights[c0].to_f32() - routed.weights[c1].to_f32()).abs();
                if d > spread {
                    spread = d;
                    pair = (c0, c1);
                }
            }
        }
        anyhow::ensure!(spread > 0.0, "swap control requires distinct weights");
        let (a, b) = (routed.ids[pair.0] as usize, routed.ids[pair.1] as usize);
        let mut gu_tab: Vec<u64> = (0..e).map(|ex| gu_base + ex as u64 * gu_stride).collect();
        let mut dn_tab: Vec<u64> = (0..e).map(|ex| dn_base + ex as u64 * dn_stride).collect();
        gu_tab.swap(a, b);
        dn_tab.swap(a, b);
        let gu_sw = testing::upload(s, gu_tab)?;
        let dn_sw = testing::upload(s, dn_tab)?;
        let gu_sw_view = testing::view(&gu_sw, s, [eu], [1])?;
        let dn_sw_view = testing::view(&dn_sw, s, [eu], [1])?;
        let rt = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: active_full.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen1_full.prefix_rows(1)?,
            gu: gu_sw_view,
            dn: dn_sw_view,
            slot_gen: gen_view,
        };
        let got = gate.run(1, &rt)?;
        let want = reference::moe_row_ids(
            &fx,
            0,
            &ids_host[..k],
            &weights_host[..k],
            &keep_all,
            Combine::Fp32,
        );
        let (diff, _) =
            crate::numerics::verify::max_abs_rmse("moe.decode.swapped", &got[..h], &want)?;
        anyhow::ensure!(
            diff > f64::from(tol0),
            "swapped slot-table control undetected: diff {diff:e} within tolerance {tol0:e}"
        );
        println!("MOE_DECODE_CONTROL swapped_slots diff={diff:e} tol={tol0:e} DETECTED");
    }
    {
        let mut rolled = fx.gate_up.clone();
        let block = 2 * i * h;
        for ex in 0..e {
            let base = ex * block;
            let first = rolled[base..base + h].to_vec();
            rolled.copy_within(base + h..base + block, base);
            rolled[base + block - h..base + block].copy_from_slice(&first);
        }
        let rolled_dev = testing::upload_device(&device, rolled)?;
        device.finish_upload()?;
        let rolled_base = rolled_dev.device_ptr(s).0;
        let rolled_table = testing::slots(s, e, rolled_base, gu_stride, dn_base, dn_stride)?;
        let gu_rolled = testing::view(&rolled_table.gate_up, s, [eu], [1])?;
        let dn_rolled = testing::view(&rolled_table.down, s, [eu], [1])?;
        let gen_rolled = testing::view(&rolled_table.generation, s, [eu], [1])?;
        let rt = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: active_full.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen1_full.prefix_rows(1)?,
            gu: gu_rolled,
            dn: dn_rolled,
            slot_gen: gen_rolled,
        };
        let got = gate.run(1, &rt)?;
        let want = reference::moe_row_ids(
            &fx,
            0,
            &ids_host[..k],
            &weights_host[..k],
            &keep_all,
            Combine::Fp32,
        );
        let (diff, _) =
            crate::numerics::verify::max_abs_rmse("moe.decode.rolled", &got[..h], &want)?;
        anyhow::ensure!(
            diff > f64::from(tol0),
            "gate/up off-by-one control undetected: diff {diff:e} within tolerance {tol0:e}"
        );
        println!("MOE_DECODE_CONTROL gate_up_rolled diff={diff:e} tol={tol0:e} DETECTED");
    }
    {
        let victim = ids_host[0] as usize;
        let mut fx2 = reference::fixture(MoeDims::minicpm47(8), 0);
        let scaled = |v: bf16| bf16::from_f32(v.to_f32() * 1.25);
        for v in fx2.gate_up[victim * 2 * i * h..(victim + 1) * 2 * i * h].iter_mut() {
            *v = scaled(*v);
        }
        for v in fx2.down[victim * h * i..(victim + 1) * h * i].iter_mut() {
            *v = scaled(*v);
        }
        let gu_block = fx2.gate_up[victim * 2 * i * h..(victim + 1) * 2 * i * h].to_vec();
        let dn_block = fx2.down[victim * h * i..(victim + 1) * h * i].to_vec();
        let gu_ev = testing::upload(s, gu_block)?;
        let dn_ev = testing::upload(s, dn_block)?;
        let mut gu_tab: Vec<u64> = (0..e).map(|ex| gu_base + ex as u64 * gu_stride).collect();
        let mut dn_tab: Vec<u64> = (0..e).map(|ex| dn_base + ex as u64 * dn_stride).collect();
        gu_tab[victim] = gu_ev.device_ptr(s).0;
        dn_tab[victim] = dn_ev.device_ptr(s).0;
        let gens: Vec<u64> = (0..e).map(|ex| if ex == victim { 2 } else { 1 }).collect();
        let mut agen: Vec<u64> = vec![1; 8 * k];
        for c in 0..k {
            if ids_host[c] as usize == victim {
                agen[c] = 2;
            }
        }
        let gu_ev_tab = testing::upload(s, gu_tab)?;
        let dn_ev_tab = testing::upload(s, dn_tab)?;
        let gens_dev = testing::upload(s, gens)?;
        let agen_dev = testing::upload(s, agen)?;
        let gu_ev_view = testing::view(&gu_ev_tab, s, [eu], [1])?;
        let dn_ev_view = testing::view(&dn_ev_tab, s, [eu], [1])?;
        let gens_view = testing::view(&gens_dev, s, [eu], [1])?;
        let agen_view = testing::dense(&agen_dev, s, 8, ku)?;
        let rt = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: active_full.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen_view.prefix_rows(1)?,
            gu: gu_ev_view,
            dn: dn_ev_view,
            slot_gen: gens_view,
        };
        let got = gate.run_split(1, &rt)?;
        let want = reference::moe_row_ids(
            &fx2,
            0,
            &ids_host[..k],
            &weights_host[..k],
            &keep_all,
            Combine::Fp32,
        );
        let tol2 = reference::tolerance(&fx2, &[0])?;
        let (diff, _) =
            crate::numerics::verify::max_abs_rmse("moe.decode.evict", &got[..h], &want)?;
        anyhow::ensure!(
            diff <= f64::from(tol2),
            "eviction-reuse row 0 (victim {victim}, generation 2) max diff {diff:e} exceeds tolerance {tol2:e}"
        );
        println!(
            "MOE_DECODE_EVICT victim={victim} generation=2 max_diff={diff:e} tol={tol2:e} PASS"
        );
    }
    println!("MOE_DECODE_GPU rows=5,8 partial=1 evict=1 controls=2/2 PASS");
    Ok(())
}

/// A device-side trap poisons the CUDA context, so each trap arm runs in a
/// re-exec'd child; the parent accepts exit 3 only.
fn trap_parent(arm: &str) -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let status = Command::new(std::env::current_exe()?)
        .args(["decode_expert_ffn_gpu", "--ignored", "--test-threads=1"])
        .env("FF_MOE_CHILD", arm)
        .env(crate::test_support::GPU_WINDOW, "granted")
        .status()?;
    anyhow::ensure!(
        status.code() == Some(3),
        "FF_MOE_CHILD={arm} child exit {status:?}; expected exit 3 (verified trap launch failure)"
    );
    println!("MOE_DECODE_CONTROL {arm} child_exit=3 TRAPPED");
    Ok(())
}

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn decode_stale_generation_gpu() -> Result<()> {
    for arm in ["stale", "dup"] {
        trap_parent(arm)?;
    }
    Ok(())
}

/// W8A16 arm of the decode gate: the shared-expert BF16 tensors and the
/// validation surface of Gate, with Routing's gu/dn views carrying slot
/// base pointers.
struct W8Gate<'a> {
    ops: &'a DecodeOps,
    s: &'a Arc<CudaStream>,
    x: Tensor<bf16, 2>,
    shared_gate: Tensor<bf16, 2>,
    shared_up: Tensor<bf16, 2>,
    shared_down: Tensor<bf16, 2>,
    seg: Tensor<bf16, 1>,
    valid: Tensor<u32, 1>,
    slot_bytes: u64,
    top_k: u32,
    hidden: u32,
}

impl W8Gate<'_> {
    fn input<'a>(
        &self,
        rows: u32,
        rt: &Routing,
        contributions: Tensor<bf16, 3>,
        shared_out: &'a mut TensorMut<bf16, 2>,
        done: &'a mut TensorMut<u32, 2>,
    ) -> Result<MoeDecode<'a>> {
        Ok(MoeDecode {
            x: self.x.prefix_rows(rows)?,
            ids: rt.ids.prefix_rows(rows)?,
            active: rt.active.prefix_rows(rows)?,
            weights: rt.weights.prefix_rows(rows)?,
            slots_gate_up: rt.gu,
            slots_down: rt.dn,
            slot_valid: self.valid,
            slot_generation: rt.slot_gen,
            assignment_gen: rt.agen.prefix_rows(rows)?,
            shared_gate: self.shared_gate,
            shared_up: self.shared_up,
            shared_down: self.shared_down,
            shared_expert_gate: Some(self.seg),
            contributions,
            shared_out,
            done,
        })
    }

    /// The native slot layout selects the routed weight loads.
    fn run(&self, rows: u32, rt: &Routing, scratch: &Scratch) -> Result<Vec<bf16>> {
        let mut io = decode_io(self.s, rows, self.top_k, self.hidden)?;
        {
            let input = self.input(rows, rt, io.contributions, &mut io.shared_out, &mut io.done)?;
            let geometry = ExpertGeometry {
                first_layer: 0,
                layers: 1,
                experts: self.valid.shape[0],
                hidden: self.hidden,
                intermediate: self.shared_gate.shape[0],
                top_k: self.top_k,
            };
            let layout = ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?;
            ensure!(
                layout.slot_bytes() == self.slot_bytes,
                "W8A16 gate slot bytes"
            );
            self.ops.decode(
                self.s,
                &input,
                &mut io.y,
                scratch,
                layout.fp8_slot(),
                self.shared_gate.shape[0],
            )?;
        }
        self.s.synchronize()?;
        self.s
            .clone_dtoh(&io.y_dev)
            .context("read MoE decode output")
    }
}

#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn decode_expert_ffn_w8a16_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    if device.info.arch.fp16_stored_half() {
        return decode_w8a16_physical_words_gpu();
    }
    let ops = DecodeOps::new(&device.ctx)?;
    let s = &device.stream;
    let fx = reference::fixture(MoeDims::new(4, 16, 4, 128, 64), 0);
    let (e, k, h, i) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let (eu, ku, hu, iu) = (e as u32, k as u32, h as u32, i as u32);
    let world = w8a16_world(&fx)?;

    // Oracle fixture: routing inputs unchanged, routed experts replaced by
    // the materialized effective weights.
    let mut fxq = reference::fixture(MoeDims::new(4, 16, 4, 128, 64), 0);
    fxq.gate_up = world.effective_gate_up.clone();
    fxq.down = world.effective_down.clone();

    let x_dev = testing::upload_device(&device, fx.x.clone())?;
    let sg_dev = testing::upload_device(&device, fx.shared_gate.clone())?;
    let su_dev = testing::upload_device(&device, fx.shared_up.clone())?;
    let sd_dev = testing::upload_device(&device, fx.shared_down.clone())?;
    let se_dev = testing::upload_device(&device, fx.shared_expert_gate.clone())?;
    let slots_dev = testing::upload_device(&device, world.slots.clone())?;
    let gu_eff_dev = testing::upload_device(&device, world.effective_gate_up.clone())?;
    let dn_eff_dev = testing::upload_device(&device, world.effective_down.clone())?;
    device.finish_upload()?;

    let mut ids_host = Vec::with_capacity(4 * k);
    let mut weights_host = Vec::with_capacity(4 * k);
    for r in 0..4 {
        let routed = reference::route_row(&fx, r);
        ids_host.extend_from_slice(&routed.ids);
        weights_host.extend_from_slice(&routed.weights);
    }
    let ids_dev = testing::upload(s, ids_host.clone())?;
    let weights_dev = testing::upload(s, weights_host.clone())?;
    let keep_all: Vec<usize> = (0..k).collect();

    let x_full = testing::dense(&x_dev, s, 4, hu)?;
    let ids_full = testing::dense(&ids_dev, s, 4, ku)?;
    let weights_full = testing::dense(&weights_dev, s, 4, ku)?;
    let active_dev = testing::upload(s, vec![1u32; 4 * k])?;
    let active_full = testing::dense(&active_dev, s, 4, ku)?;
    let agen_dev = testing::upload(s, vec![1u64; 4 * k])?;
    let agen_full = testing::dense(&agen_dev, s, 4, ku)?;
    let shared_gate_view = testing::dense(&sg_dev, s, iu, hu)?;
    let shared_up_view = testing::dense(&su_dev, s, iu, hu)?;
    let shared_down_view = testing::dense(&sd_dev, s, hu, iu)?;
    let seg_view = testing::view(&se_dev, s, [hu], [1])?;

    let slot_base = slots_dev.device_ptr(s).0;
    let w8_table = testing::slots(
        s,
        e,
        slot_base,
        world.slot_bytes,
        slot_base,
        world.slot_bytes,
    )?;
    let w8_gu = testing::view(&w8_table.gate_up, s, [eu], [1])?;
    let w8_dn = testing::view(&w8_table.down, s, [eu], [1])?;
    let w8_valid = testing::view(&w8_table.valid, s, [eu], [1])?;
    let w8_gen = testing::view(&w8_table.generation, s, [eu], [1])?;

    let bf16_table = testing::slots(
        s,
        e,
        gu_eff_dev.device_ptr(s).0,
        (2 * i * h * 2) as u64,
        dn_eff_dev.device_ptr(s).0,
        (h * i * 2) as u64,
    )?;
    let bf16_gu = testing::view(&bf16_table.gate_up, s, [eu], [1])?;
    let bf16_dn = testing::view(&bf16_table.down, s, [eu], [1])?;
    let bf16_valid = testing::view(&bf16_table.valid, s, [eu], [1])?;
    let bf16_gen = testing::view(&bf16_table.generation, s, [eu], [1])?;

    let scratch_mem = testing::zeros::<u8>(s, decode_scratch_bytes(4, k, i) as usize)?;
    let scratch = Scratch {
        ptr: scratch_mem.device_ptr(s).0,
        bytes: decode_scratch_bytes(4, k, i),
    };
    let w8 = W8Gate {
        ops: &ops,
        s,
        x: x_full,
        shared_gate: shared_gate_view,
        shared_up: shared_up_view,
        shared_down: shared_down_view,
        seg: seg_view,
        valid: w8_valid,
        slot_bytes: world.slot_bytes,
        top_k: ku,
        hidden: hu,
    };

    // K1 bitwise cell: the W8A16 kernels against the BF16 kernels running on
    // the host-side materialized effective weights, one row's expert set.
    {
        let rt_w8 = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: active_full.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen_full.prefix_rows(1)?,
            gu: w8_gu,
            dn: w8_dn,
            slot_gen: w8_gen,
        };
        let mut io_w8 = decode_io(s, 1, ku, hu)?;
        {
            let input = w8.input(
                1,
                &rt_w8,
                io_w8.contributions,
                &mut io_w8.shared_out,
                &mut io_w8.done,
            )?;
            let layout = ExpertLayout::new(
                ExpertFormat::Fp8W8a16,
                &ExpertGeometry {
                    first_layer: 0,
                    layers: 1,
                    experts: eu,
                    hidden: hu,
                    intermediate: iu,
                    top_k: ku,
                },
            )?;
            ops.contribute_w8a16(s, &input, layout.fp8_slot().unwrap(), &scratch, iu)?;
        }
        s.synchronize()?;
        let scratch_w8 = s.clone_dtoh(&scratch_mem)?;
        let contrib_w8 = s.clone_dtoh(&io_w8._contrib_dev)?;
        let shared_out_w8 = s.clone_dtoh(&io_w8._shared_out_dev)?;

        let rt_bf16 = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: active_full.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen_full.prefix_rows(1)?,
            gu: bf16_gu,
            dn: bf16_dn,
            slot_gen: bf16_gen,
        };
        let mut io_bf16 = decode_io(s, 1, ku, hu)?;
        {
            let input = MoeDecode {
                x: w8.x.prefix_rows(1)?,
                ids: rt_bf16.ids,
                active: rt_bf16.active,
                weights: rt_bf16.weights,
                slots_gate_up: rt_bf16.gu,
                slots_down: rt_bf16.dn,
                slot_valid: bf16_valid,
                slot_generation: rt_bf16.slot_gen,
                assignment_gen: rt_bf16.agen,
                shared_gate: w8.shared_gate,
                shared_up: w8.shared_up,
                shared_down: w8.shared_down,
                shared_expert_gate: Some(w8.seg),
                contributions: io_bf16.contributions,
                shared_out: &mut io_bf16.shared_out,
                done: &mut io_bf16.done,
            };
            ops.contribute(s, &input, &scratch, iu)?;
        }
        s.synchronize()?;
        let scratch_bf16 = s.clone_dtoh(&scratch_mem)?;
        let contrib_bf16 = s.clone_dtoh(&io_bf16._contrib_dev)?;
        let shared_out_bf16 = s.clone_dtoh(&io_bf16._shared_out_dev)?;

        let (h_bytes, hs_bytes) = (k * i * 2, i * 2);
        let pairs = [
            (
                "moe.decode.w8a16.h",
                u16_words(&scratch_w8[..h_bytes]),
                u16_words(&scratch_bf16[..h_bytes]),
            ),
            (
                "moe.decode.w8a16.h_shared",
                u16_words(&scratch_w8[h_bytes..h_bytes + hs_bytes]),
                u16_words(&scratch_bf16[h_bytes..h_bytes + hs_bytes]),
            ),
            (
                "moe.decode.w8a16.contributions",
                bf16_bits(&contrib_w8),
                bf16_bits(&contrib_bf16),
            ),
            (
                "moe.decode.w8a16.shared_out",
                bf16_bits(&shared_out_w8),
                bf16_bits(&shared_out_bf16),
            ),
        ];
        for (name, got, want) in pairs {
            let got: Vec<bf16> = got.into_iter().map(bf16::from_bits).collect();
            let want: Vec<bf16> = want.into_iter().map(bf16::from_bits).collect();
            let mismatches = crate::numerics::verify::bit_mismatches(name, &got, &want)?;
            anyhow::ensure!(mismatches == 0, "{name} bit mismatches {mismatches}");
        }
        println!(
            "MOE_DECODE_W8A16_K1_BITWISE h={h_bytes}B h_shared={hs_bytes}B contributions={}w shared_out={}w PASS",
            k * h,
            h
        );
    }

    for rows in [3u32, 4] {
        let rt = Routing {
            ids: ids_full.prefix_rows(rows)?,
            active: active_full.prefix_rows(rows)?,
            weights: weights_full.prefix_rows(rows)?,
            agen: agen_full.prefix_rows(rows)?,
            gu: w8_gu,
            dn: w8_dn,
            slot_gen: w8_gen,
        };
        let got = w8.run(rows, &rt, &scratch)?;
        let sample: Vec<usize> = (0..rows as usize).collect();
        let tol = reference::tolerance(&fxq, &sample)?;
        let mut worst = 0.0f64;
        for r in 0..rows as usize {
            let want = reference::moe_row_ids(
                &fxq,
                r,
                &ids_host[r * k..(r + 1) * k],
                &weights_host[r * k..(r + 1) * k],
                &keep_all,
                Combine::Fp32,
            );
            let (diff, _) = crate::numerics::verify::max_abs_rmse(
                &format!("moe.decode.w8a16.r{rows}.row{r}"),
                &got[r * h..(r + 1) * h],
                &want,
            )?;
            worst = worst.max(diff);
            anyhow::ensure!(
                diff <= f64::from(tol),
                "w8a16 decode rows={rows} row={r} max diff {diff:e} exceeds tolerance {tol:e}"
            );
            println!("MOE_DECODE_W8A16_SPREAD rows={rows} row={r} max_diff={diff:e} tol={tol:e}");
        }
        println!("MOE_DECODE_W8A16 rows={rows} worst_diff={worst:e} tol={tol:e} PASS");
    }

    {
        let victim = ids_host[0] as usize;
        let vs = victim * world.slot_bytes as usize;
        let gate_scale_at = |j: usize| {
            let at = vs + 3 * i * h + 2 * j;
            bf16::from_bits(u16::from_le_bytes([world.slots[at], world.slots[at + 1]]))
        };
        let (mut j0, mut j1, mut spread) = (0usize, 1usize, 0.0f32);
        for a in 0..i {
            for b in a + 1..i {
                let d = (gate_scale_at(a).to_f32() - gate_scale_at(b).to_f32()).abs();
                if d > spread {
                    spread = d;
                    (j0, j1) = (a, b);
                }
            }
        }
        anyhow::ensure!(
            spread > 0.0,
            "swapped-scale control requires distinct gate scales"
        );
        let mut corrupted = world.slots.clone();
        let (a0, a1) = (vs + 3 * i * h + 2 * j0, vs + 3 * i * h + 2 * j1);
        for t in 0..2 {
            corrupted.swap(a0 + t, a1 + t);
        }
        let corrupt_dev = testing::upload(s, corrupted)?;
        let corrupt_base = corrupt_dev.device_ptr(s).0;
        let mut gu_tab: Vec<u64> = (0..e)
            .map(|ex| slot_base + ex as u64 * world.slot_bytes)
            .collect();
        let dn_tab = gu_tab.clone();
        gu_tab[victim] = corrupt_base;
        let gu_cor = testing::upload(s, gu_tab)?;
        let dn_cor = testing::upload(s, dn_tab)?;
        let gu_cor_view = testing::view(&gu_cor, s, [eu], [1])?;
        let dn_cor_view = testing::view(&dn_cor, s, [eu], [1])?;
        let rt = Routing {
            ids: ids_full.prefix_rows(1)?,
            active: active_full.prefix_rows(1)?,
            weights: weights_full.prefix_rows(1)?,
            agen: agen_full.prefix_rows(1)?,
            gu: gu_cor_view,
            dn: dn_cor_view,
            slot_gen: w8_gen,
        };
        let got = w8.run(1, &rt, &scratch)?;
        let want = reference::moe_row_ids(
            &fxq,
            0,
            &ids_host[..k],
            &weights_host[..k],
            &keep_all,
            Combine::Fp32,
        );
        let tol0 = reference::tolerance(&fxq, &[0])?;
        let (diff, _) =
            crate::numerics::verify::max_abs_rmse("moe.decode.w8a16.control", &got[..h], &want)?;
        anyhow::ensure!(
            diff > f64::from(tol0),
            "swapped gate-scale control undetected: diff {diff:e} within tolerance {tol0:e}"
        );
        println!(
            "MOE_DECODE_W8A16_CONTROL swapped_gate_scales victim={victim} rows=({j0},{j1}) diff={diff:e} tol={tol0:e} DETECTED"
        );
    }
    println!("MOE_DECODE_W8A16_GPU k1_bitwise=1 rows=3,4 control=1 PASS");
    Ok(())
}

fn fp8_decode_half_contribution(
    slot: &[u8],
    layout: &crate::experts::catalogue::Fp8Slot,
    hidden_f16: &[bf16],
    routing: f32,
    lanes_count: usize,
    once: bool,
) -> Vec<bf16> {
    use half::f16;
    let h = hidden_f16.len();
    let i = (layout.gate_scale.end - layout.gate_scale.start) as usize / 2;
    let dot_f32 = |codes: &[u8], scale_bytes: &[u8], x: &[f32], row: usize, inner: usize| -> f32 {
        let scale = bf16::from_le_bytes([scale_bytes[2 * row], scale_bytes[2 * row + 1]]).to_f32();
        let mut lanes = vec![0.0f32; lanes_count];
        for (lane, slot_sum) in lanes.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            let mut k = lane;
            while k < inner {
                let w = f16::from_f32(
                    crate::numerics::fp8::decode_e4m3(codes[row * inner + k]) * scale,
                )
                .to_f32();
                sum = x[k].mul_add(w, sum);
                k += lanes_count;
            }
            *slot_sum = sum;
        }
        let mut stride = 1;
        while stride < lanes_count {
            let mut idx = 0;
            while idx < lanes_count {
                lanes[idx] += lanes[idx + stride];
                idx += 2 * stride;
            }
            stride *= 2;
        }
        lanes[0]
    };
    let dot = |codes: &[u8], scale_bytes: &[u8], x: &[f32], row: usize, inner: usize| -> f32 {
        f16::from_f32(dot_f32(codes, scale_bytes, x, row, inner)).to_f32()
    };
    let x: Vec<f32> = hidden_f16
        .iter()
        .map(|w| f16::from_bits(w.to_bits()).to_f32())
        .collect();
    let gate_codes = &slot[layout.gate.start as usize..layout.gate.end as usize];
    let gate_scales = &slot[layout.gate_scale.start as usize..layout.gate_scale.end as usize];
    let up_codes = &slot[layout.up.start as usize..layout.up.end as usize];
    let up_scales = &slot[layout.up_scale.start as usize..layout.up_scale.end as usize];
    let down_codes = &slot[layout.down.start as usize..layout.down.end as usize];
    let down_scales = &slot[layout.down_scale.start as usize..layout.down_scale.end as usize];
    let mut act = vec![0.0f32; i];
    for (j, slot_act) in act.iter_mut().enumerate() {
        let g = dot(gate_codes, gate_scales, &x, j, h);
        let u = dot(up_codes, up_scales, &x, j, h);
        let s = if once {
            g / (1.0 + (-g).exp())
        } else {
            f16::from_f32(g / (1.0 + (-g).exp())).to_f32()
        };
        *slot_act = f16::from_f32(s * u).to_f32();
    }
    let mut out = vec![bf16::ZERO; h];
    for (c, slot_out) in out.iter_mut().enumerate() {
        let d = if once {
            dot_f32(down_codes, down_scales, &act, c, i)
        } else {
            dot(down_codes, down_scales, &act, c, i)
        };
        *slot_out = bf16::from_bits(f16::from_f32(d * routing).to_bits());
    }
    out
}

// Measured CPU FP16-vs-BF16 decode floor: Twice=(2.197266e-3, 1.225490e-2), Once=(8.0, 7.558140e-3); wrong-expert min_ctrl=(4.125977e-2, 1.000000e0).
const DECODE_FP8_HALF_MAX_ABS: f32 = 8.0e-3;
const DECODE_FP8_HALF_MAX_REL: f32 = 5.0e-2;

fn decode_fp8_half_exceeds(abs_err: f32, rel_err: f32) -> bool {
    abs_err > DECODE_FP8_HALF_MAX_ABS && rel_err > DECODE_FP8_HALF_MAX_REL
}

fn decode_fp8_half_error(gpu_half: &[bf16], cpu_bf16: &[bf16]) -> (f32, f32) {
    let mut max_abs = 0.0f32;
    let mut max_ref = 0.0f32;
    for (&a, &b) in gpu_half.iter().zip(cpu_bf16) {
        let av = testing::widen_half(a, true);
        let bv = testing::widen_half(testing::physical_half(b.to_f32(), true), true);
        max_abs = max_abs.max((av - bv).abs());
        max_ref = max_ref.max(bv.abs());
    }
    (max_abs, max_abs / max_ref.max(1.0e-7))
}

fn decode_fp8_half_choices(
    gpu_half: &[bf16],
    cpu_bf16: &[bf16],
    choices: usize,
    hidden: usize,
) -> (f32, f32, usize) {
    let (mut worst_abs, mut worst_rel, mut defects) = (0.0f32, 0.0f32, 0usize);
    for a in 0..choices {
        let span = a * hidden..(a + 1) * hidden;
        let (a_err, r_err) = decode_fp8_half_error(&gpu_half[span.clone()], &cpu_bf16[span]);
        worst_abs = worst_abs.max(a_err);
        worst_rel = worst_rel.max(r_err);
        if decode_fp8_half_exceeds(a_err, r_err) {
            defects += 1;
        }
    }
    (worst_abs, worst_rel, defects)
}

#[test]
fn fp8_decode_half_floor_and_wrong_expert_control() -> Result<()> {
    use crate::backend::cpu::expert_ffn as cpu;
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    let max_rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let mut fx = reference::fixture(
        MoeDims {
            experts: 17,
            ..MoeDims::minicpm47(max_rows)
        },
        3,
    );
    let (e, k, h, i) = (
        fx.dims.experts,
        fx.dims.top_k,
        fx.dims.hidden,
        fx.dims.inter,
    );
    let layout = ExpertLayout::new(
        ExpertFormat::Fp8W8a16,
        &ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: e as u32,
            top_k: k as u32,
            hidden: h as u32,
            intermediate: i as u32,
        },
    )?;
    let slot_layout = layout.fp8_slot().context("FP8 slot layout missing")?;
    let shape = cpu::Shape::new(h, i)?;
    let mut scratch = cpu::Scratch::new(&shape);
    let ids: Vec<_> = (0..max_rows * k)
        .map(|a| ((a / k * 5 + a % k * 3) % e) as i32)
        .collect();
    let mut weights: Vec<_> = (0..max_rows * k)
        .map(|a| bf16::from_f32(1.0 / (2 + (a * 7) % 19) as f32))
        .collect();
    let mut check_cells = |fx: &reference::MoeFixture,
                           weights: &[bf16],
                           cells: &[(usize, usize)],
                           once: bool|
     -> Result<(f32, f32, f32, f32, usize)> {
        let world = w8a16_world(fx)?;
        let hidden_half: Vec<_> =
            fx.x.iter()
                .map(|w| testing::physical_half(w.to_f32(), true))
                .collect();
        let hidden_cpu: Vec<_> = hidden_half
            .iter()
            .map(|&w| bf16::from_f32(testing::widen_half(w, true)))
            .collect();
        let (rounding, routed_weight) = if once {
            (
                SwigluRounding::Once,
                RoutedWeightBoundary::BeforeContributionBf16,
            )
        } else {
            (SwigluRounding::Twice, RoutedWeightBoundary::AfterDownBf16)
        };
        let (mut floor_abs, mut floor_rel) = (0.0f32, 0.0f32);
        let (mut min_ctrl_abs, mut min_ctrl_rel) = (f32::INFINITY, f32::INFINITY);
        let mut legacy_vs_lane16_bits = 0usize;
        for &(r, c) in cells {
            let h_gpu = &hidden_half[r * h..(r + 1) * h];
            let h_cpu = &hidden_cpu[r * h..(r + 1) * h];
            let a = r * k + c;
            let expert = ids[a] as usize;
            let start = expert * world.slot_bytes as usize;
            let slot = &world.slots[start..start + world.slot_bytes as usize];
            let routing = weights[a].to_f32();
            let half_l16 =
                fp8_decode_half_contribution(slot, slot_layout, h_gpu, routing, 16, once);
            let half_l8 = fp8_decode_half_contribution(slot, slot_layout, h_gpu, routing, 8, once);
            if once && r == 1 && c == 0 {
                let twice_l16 =
                    fp8_decode_half_contribution(slot, slot_layout, h_gpu, routing, 16, false);
                ensure!(
                    half_l16.iter().all(|w| w.to_bits() == 0x2b80),
                    "Once FP16 expected word drifted: {:#06x}",
                    half_l16[0].to_bits()
                );
                ensure!(
                    twice_l16[0].to_bits() == 0x2b7f,
                    "Twice FP16 control word drifted: {:#06x}",
                    twice_l16[0].to_bits()
                );
            }
            if legacy_vs_lane16_bits == 0 {
                let half_leg =
                    fp8_decode_half_contribution(slot, slot_layout, h_gpu, routing, 1, once);
                legacy_vs_lane16_bits = half_leg
                    .iter()
                    .zip(&half_l16)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count();
            }
            for (form, half_ref) in [(cpu::Form::Lane16, &half_l16), (cpu::Form::Lane8, &half_l8)] {
                let mut cpu_out = vec![bf16::ZERO; h];
                cpu::fp8_contribution(
                    cpu::Isa::detect(),
                    cpu::Fp8Contribution {
                        form,
                        shape: &shape,
                        slot,
                        slot_layout,
                        hidden: h_cpu,
                        routing,
                        rounding,
                        limit: 0.0,
                        routed_weight,
                    },
                    &mut cpu_out,
                    &mut scratch,
                )?;
                let (a_err, r_err) = decode_fp8_half_error(half_ref, &cpu_out);
                floor_abs = floor_abs.max(a_err);
                floor_rel = floor_rel.max(r_err);
                ensure!(
                    !decode_fp8_half_exceeds(a_err, r_err),
                    "FP8 decode half floor once={once} r={r} c={c} ({a_err:.6e}, {r_err:.6e}) exceeds frozen"
                );
                let wrong_expert = (expert + 1) % e;
                let w_start = wrong_expert * world.slot_bytes as usize;
                let w_slot = &world.slots[w_start..w_start + world.slot_bytes as usize];
                let mut wrong_out = vec![bf16::ZERO; h];
                cpu::fp8_contribution(
                    cpu::Isa::detect(),
                    cpu::Fp8Contribution {
                        form,
                        shape: &shape,
                        slot: w_slot,
                        slot_layout,
                        hidden: h_cpu,
                        routing,
                        rounding,
                        limit: 0.0,
                        routed_weight,
                    },
                    &mut wrong_out,
                    &mut scratch,
                )?;
                let (ca, cr) = decode_fp8_half_error(half_ref, &wrong_out);
                min_ctrl_abs = min_ctrl_abs.min(ca);
                min_ctrl_rel = min_ctrl_rel.min(cr);
                ensure!(
                    decode_fp8_half_exceeds(ca, cr),
                    "wrong-expert control once={once} r={r} c={c} ({ca:.6e}, {cr:.6e}) fell inside tolerance"
                );
            }
        }
        ensure!(
            legacy_vs_lane16_bits > 0,
            "FP16 legacy lane8 matched lane16"
        );
        Ok((
            floor_abs,
            floor_rel,
            min_ctrl_abs,
            min_ctrl_rel,
            legacy_vs_lane16_bits,
        ))
    };
    let twice = check_cells(
        &fx,
        &weights,
        &[
            (0, 0),
            (0, k / 2),
            (0, k - 1),
            (max_rows - 1, 0),
            (max_rows - 1, k - 1),
        ],
        false,
    )?;
    fx.x[h] = bf16::ONE;
    fx.x[h + 1] = bf16::ZERO;
    let base = 5 * 2 * i * h;
    fx.gate_up[base..base + 2 * i * h].fill(bf16::ZERO);
    fx.gate_up[base] = bf16::from_bits(0x3f49);
    fx.gate_up[base + 1] = bf16::from_f32(352.0);
    fx.gate_up[base + i * h] = bf16::from_bits(0x3e5f);
    fx.gate_up[base + i * h + 1] = bf16::from_f32(97.5);
    fx.down[5 * h * i..6 * h * i].fill(bf16::ZERO);
    for column in 0..h {
        fx.down[5 * h * i + column * i] = bf16::ONE;
    }
    weights[k] = bf16::from_f32(0.5);
    let once = check_cells(
        &fx,
        &weights,
        &[(0, 0), (1, 0), (1, 1), (10, 2), (15, 5)],
        true,
    )?;
    println!(
        "DECODE_FP8_HALF_FLOOR twice_abs={:.6e} twice_rel={:.6e} twice_ctrl=({:.6e},{:.6e}) once_abs={:.6e} once_rel={:.6e} once_ctrl=({:.6e},{:.6e}) legacy_bits={}",
        twice.0, twice.1, twice.2, twice.3, once.0, once.1, once.2, once.3, twice.4
    );
    Ok(())
}

mod activation;
