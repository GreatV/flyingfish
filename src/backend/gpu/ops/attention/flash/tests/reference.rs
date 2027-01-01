use super::*;

#[derive(Clone, serde::Deserialize)]
pub(super) struct Case {
    pub(super) name: String,
    pub(super) d: usize,
    pub(super) hq: usize,
    pub(super) hkv: usize,
    pub(super) mode: String,
    pub(super) seed: usize,
    pub(super) rows: usize,
    pub(super) start: usize,
    pub(super) keys: usize,
    pub(super) extent: usize,
    pub(super) capacity: usize,
    pub(super) pitch: usize,
    pub(super) scale: Option<f32>,
}
pub(super) struct Buffers {
    pub(super) q: CudaSlice<bf16>,
    pub(super) k: CudaSlice<bf16>,
    pub(super) v: CudaSlice<bf16>,
    pub(super) out: CudaSlice<bf16>,
}
impl Case {
    pub(super) fn extended_value(
        &self,
        row: usize,
        head: usize,
        dimension: usize,
        kind: u8,
    ) -> bf16 {
        let value = match kind {
            b'q' => ((row * 37 + head * 53 + dimension * self.seed + 11) % 1009) as i32 - 504,
            b'k' => ((row * 17 + head * 41 + dimension * (self.seed + 2) + 23) % 1013) as i32 - 506,
            _ => ((row * 29 + head * 67 + dimension * (self.seed + 4) + 7) % 1009) as i32 - 504,
        };
        bf16::from_f32(value as f32 / 512.0)
    }

    pub(super) fn binding(&self, stream: &Arc<CudaStream>) -> Result<Flash> {
        if let Some(scale) = self.scale {
            Flash::new_with_score(
                stream.clone(),
                self.rows,
                self.hq,
                self.hkv,
                self.d,
                Score {
                    scale,
                    window_left: matches!(self.mode.as_str(), "window" | "symmetric")
                        .then_some(self.extent),
                    window_right: None,
                },
                self.capacity,
            )
        } else {
            Flash::new(stream.clone(), self.rows, self.hq, self.hkv, self.d)
        }
    }

    pub(super) fn pattern(&self, count: usize, seed: usize) -> Vec<bf16> {
        (0..count)
            .map(|i| {
                bf16::from_f32(
                    ((i * 17 + seed * 31) % 257) as f32 / 64.0 - 2.0
                        + (((i * 29 + seed * 13) % 263) as f32 - 131.0) / 128.0,
                )
            })
            .collect()
    }
    pub(super) fn buffers(&self, stream: &Arc<CudaStream>) -> Result<Buffers> {
        let fp16 = crate::backend::gpu::device_info(stream.context())?
            .arch
            .fp16_stored_half();
        let width = self.hq * self.d;
        let mut q = vec![bf16::from_bits(0x7fc1); self.rows * self.pitch];
        for (row, data) in q.chunks_exact_mut(self.pitch).enumerate() {
            for (d, value) in data[..width].iter_mut().enumerate() {
                if self.scale.is_some() {
                    *value = encode_exact_half(
                        fp16,
                        self.extended_value(self.start + row, d / self.d, d % self.d, b'q'),
                    )?;
                    continue;
                }
                let i = row * width + d;
                *value = encode_exact_half(
                    fp16,
                    bf16::from_f32(
                        ((i * 17 + self.seed * 31) % 257) as f32 / 64.0 - 2.0
                            + (((i * 29 + self.seed * 13) % 263) as f32 - 131.0) / 128.0,
                    ),
                )?;
            }
        }
        let q = stream.clone_htod(&q)?;
        let elements = self.hkv * self.capacity * self.d;
        let cache = |kind, seed| -> Result<Vec<bf16>> {
            if self.scale.is_none() {
                return self
                    .pattern(elements, seed)
                    .into_iter()
                    .map(|v| encode_exact_half(fp16, v))
                    .collect();
            }
            (0..elements)
                .map(|i| {
                    let row = i / self.d % self.capacity;
                    if row >= self.keys {
                        Ok(bf16::from_bits(0x7fc1))
                    } else {
                        encode_exact_half(
                            fp16,
                            self.extended_value(
                                row,
                                i / (self.capacity * self.d),
                                i % self.d,
                                kind,
                            ),
                        )
                    }
                })
                .collect()
        };
        Ok(Buffers {
            q,
            k: stream.clone_htod(&cache(b'k', self.seed + 7)?)?,
            v: stream.clone_htod(&cache(b'v', self.seed + 19)?)?,
            out: stream.clone_htod(&vec![bf16::from_bits(0x7fc1); self.rows * width + 32])?,
        })
    }
    pub(super) fn run(&self, op: &mut Flash, b: &mut Buffers) -> Result<()> {
        op.run_masked(Query {
            q: &b.q,
            q_row_stride: self.pitch,
            k: &b.k,
            v: &b.v,
            out: &mut b.out,
            shape: Shape {
                rows: self.rows,
                start: self.start,
                q_heads: self.hq,
                kv_heads: self.hkv,
                capacity: self.capacity,
                head_dim: self.d,
                causal: matches!(self.mode.as_str(), "causal" | "window"),
                window_left: matches!(self.mode.as_str(), "window" | "symmetric")
                    .then_some(self.extent),
            },
            keys: self.keys,
            prefix: (self.mode == "prefix").then_some(self.extent),
            image_blocks: None,
        })
    }
}
fn reference_f64(tensors: &safetensors::SafeTensors<'_>, name: &str) -> Result<Vec<f64>> {
    let view = tensors.tensor(name)?;
    ensure!(
        view.dtype() == safetensors::Dtype::F64,
        "reference dtype must be F64"
    );
    Ok(view
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&v| f64::from_le_bytes(v))
        .collect())
}
pub(super) fn errors(actual: &[f64], expected: &[f64], normalized: bool) -> Result<(f64, f64)> {
    let (max_abs, rmse) = crate::numerics::verify::max_abs_rmse("flash", actual, expected)?;
    if !normalized {
        return Ok((max_abs, rmse));
    }
    let mut maximum = 0f64;
    let mut square = 0f64;
    let mut norm = 0f64;
    for (&a, &b) in actual.iter().zip(expected) {
        maximum = maximum.max((a - b).abs() / (1.0 + b.abs()));
        square += (a - b).powi(2);
        norm += b * b;
    }
    Ok((
        maximum,
        (square / actual.len() as f64).sqrt() / (1.0 + (norm / actual.len() as f64).sqrt()),
    ))
}
fn f16_values(
    tensors: &safetensors::SafeTensors<'_>,
    name: &str,
    shape: [usize; 3],
) -> Result<Vec<half::f16>> {
    let tensor = tensors.tensor(name)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::F16 && tensor.shape() == shape,
        "F16 attention fixture shape/dtype mismatch: {name}"
    );
    Ok(tensor
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&bits| half::f16::from_le_bytes(bits))
        .collect())
}

fn f16_attention_cell(
    stream: &Arc<CudaStream>,
    inputs: &[Vec<half::f16>; 3],
    [rows, keys, heads, dim]: [usize; 4],
    pitch: usize,
    defects: &mut usize,
) -> Result<(Vec<half::f16>, Vec<f32>)> {
    use half::f16;
    ensure!(
        inputs[0].len() == rows * heads * dim
            && inputs[1].len() == keys * heads * dim
            && inputs[2].len() == inputs[1].len(),
        "F16 attention fixture operand extent"
    );
    let capacity = keys + 3;
    let mut query = vec![f16::NAN; rows * pitch];
    for (row, values) in inputs[0].chunks_exact(heads * dim).enumerate() {
        query[row * pitch..row * pitch + heads * dim].copy_from_slice(values);
    }
    let mut caches = [
        vec![f16::NAN; heads * capacity * dim],
        vec![f16::NAN; heads * capacity * dim],
    ];
    for (cache, input) in caches.iter_mut().zip(&inputs[1..]) {
        for head in 0..heads {
            for key in 0..keys {
                cache[(head * capacity + key) * dim..(head * capacity + key + 1) * dim]
                    .copy_from_slice(
                        &input[(key * heads + head) * dim..(key * heads + head + 1) * dim],
                    );
            }
        }
    }
    let q = stream.clone_htod(&query)?;
    let k = stream.clone_htod(&caches[0])?;
    let v = stream.clone_htod(&caches[1])?;
    let sentinel = f16::from_f32(-123.0);
    let count = rows * heads * dim;
    let mut output = stream.clone_htod(&vec![sentinel; count + 8])?;
    let mut attention = Flash::new_f16(
        stream.clone(),
        rows,
        heads,
        heads,
        dim,
        Score::from_tokens((dim as f32).sqrt().recip(), None)?,
    )?;
    let mut candidate = None;
    let arms = if cfg!(feature = "cuda") && dim == 96 {
        3
    } else {
        1
    };
    for arm in 0..arms {
        #[cfg(feature = "cuda")]
        if dim == 96 {
            attention.set_f16_reference(arm)?;
        }
        #[cfg(feature = "cuda")]
        {
            let info = crate::backend::gpu::device_info(stream.context())?;
            let res = crate::backend::gpu::KernelResources::query(
                &attention.native[0],
                &info,
                128,
                attention.shared,
            )?;
            let target = if dim == 96 { 2 } else { 1 };
            let total_shared = res
                .total_shared_bytes()
                .context("F16 attention shared memory overflow")?;
            let min_blocks = info.derived_min_blocks(target, total_shared);
            ensure!(
                res.fits(&info, 128, target),
                "F16 attention resource gate: dim={dim} reference={arm} registers={} local={} shared={}+{} active_blocks={} min_blocks={} sm_shared={}",
                res.registers,
                res.local_bytes,
                res.dynamic_shared_bytes,
                res.static_shared_bytes,
                res.resident_blocks,
                min_blocks,
                info.sm_shared_bytes
            );
            println!(
                "F16_ATTENTION_RESOURCES dim={dim} reference={arm} padded={} threads=128 registers={} local_bytes={} shared_bytes={} active_blocks={} min_blocks={min_blocks}",
                arm == 2,
                res.registers,
                res.local_bytes,
                attention.shared,
                res.resident_blocks
            );
        }
        let mut run = || {
            attention.run_f16(
                &q.slice(..),
                pitch,
                &k.slice(..),
                &v.slice(..),
                &mut output.slice_mut(..count),
                (rows, keys, capacity),
            )
        };
        run()?;
        #[cfg(feature = "cuda")]
        stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        #[cfg(feature = "rocm")]
        let capture = stream.begin_capture()?;
        run()?;
        #[cfg(feature = "cuda")]
        let graph = stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("F16 attention graph missing")?;
        #[cfg(feature = "cuda")]
        {
            use cudarc::driver::sys;
            let mut count = 0;
            unsafe {
                sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count)
                    .result()?;
            }
            ensure!(count == 1, "F16 attention graph must have one kernel node");
            let mut node = std::ptr::null_mut();
            let mut params = std::mem::MaybeUninit::uninit();
            unsafe {
                sys::cuGraphGetNodes(graph.cu_graph(), &mut node, &mut count).result()?;
                sys::cuGraphKernelNodeGetParams_v2(node, params.as_mut_ptr()).result()?;
                let params = params.assume_init();
                ensure!(
                    params.func == attention.native[0].cu_function()
                        && params.blockDimX == 128
                        && params.sharedMemBytes == attention.shared,
                    "F16 attention captured kernel/launch mismatch"
                );
            }
            println!(
                "PASS F16_ATTENTION_LAUNCH reference={arm} padded={} kernel_nodes=1 threads=128 shared_bytes={}",
                arm == 2,
                attention.shared
            );
        }
        #[cfg(feature = "rocm")]
        let graph = capture.finish()?;
        let eager = stream.clone_dtoh(&output)?;
        let eager_lse = stream.clone_dtoh(&attention.lse)?;
        graph.launch()?;
        let captured = stream.clone_dtoh(&output)?;
        let captured_lse = stream.clone_dtoh(&attention.lse)?;
        ensure!(
            eager[..count].iter().all(|value| value.is_finite())
                && eager[count..].iter().all(|&value| value == sentinel)
                && eager_lse.iter().all(|value| value.is_finite()),
            "F16 attention output/LSE/guard invalid"
        );
        let graph_equal = eager
            .iter()
            .map(|v| v.to_bits())
            .eq(captured.iter().map(|v| v.to_bits()))
            && eager_lse
                .iter()
                .map(|v| v.to_bits())
                .eq(captured_lse.iter().map(|v| v.to_bits()));
        *defects += usize::from(!graph_equal);
        println!(
            "F16_ATTENTION_GRAPH {} rows={rows} keys={keys} reference={arm} padded={} output_and_lse=true",
            if graph_equal { "PASS" } else { "DEFECT" },
            arm == 2
        );
        if let Some((ref output, ref lse)) = candidate {
            let output: &Vec<f16> = output;
            let lse: &Vec<f32> = lse;
            let output_bits: u32 = output
                .iter()
                .zip(&eager)
                .map(|(a, b)| (a.to_bits() ^ b.to_bits()).count_ones())
                .sum();
            let lse_bits: u32 = lse
                .iter()
                .zip(&eager_lse)
                .map(|(a, b)| (a.to_bits() ^ b.to_bits()).count_ones())
                .sum();
            println!(
                "F16_ATTENTION_IDENTITY {} rows={rows} keys={keys} heads={heads} dim={dim} pitch={pitch} reference={arm} output_bits={output_bits} lse_bits={lse_bits} eager_graph=true",
                if output_bits == 0 && lse_bits == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
            *defects += usize::from(output_bits != 0 || lse_bits != 0);
        } else {
            candidate = Some((eager, eager_lse));
        }
    }
    let (output, lse) = candidate.context("F16 attention candidate missing")?;
    Ok((output[..count].to_vec(), lse))
}

#[test]
#[ignore = "GPU lease and FF_F16_ATTENTION_FIXTURES"]
fn f16_prefill_reference_gpu() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_F16_ATTENTION_FIXTURES")
            .context("FF_F16_ATTENTION_FIXTURES missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    ensure!(
        frozen["all_declared_arms_present"] == true,
        "F16 attention reference arms incomplete"
    );
    let cells = frozen["cells"]
        .as_object()
        .context("attention cells missing")?;
    ensure!(cells.len() == 4, "F16 attention reference cell count");
    let inputs_bytes = std::fs::read(root.join("inputs.safetensors"))?;
    let reference_bytes = std::fs::read(root.join("reference.safetensors"))?;
    let inputs_file = safetensors::SafeTensors::deserialize(&inputs_bytes)?;
    let reference_file = safetensors::SafeTensors::deserialize(&reference_bytes)?;
    let context = crate::backend::gpu::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    unsafe {
        context.disable_event_tracking();
    }
    let stream = context.new_stream()?;
    let mut defects = 0;
    let mut scored = 0;
    for (name, cell) in cells {
        let shape = cell["shape"]
            .as_array()
            .context("attention shape missing")?;
        let [rows, heads, dim]: [usize; 3] = shape
            .iter()
            .map(|n| {
                Ok(usize::try_from(
                    n.as_u64().context("invalid attention dimension")?,
                )?)
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("attention shape rank"))?;
        ensure!(heads == 22 && dim == 96, "F16 attention reference geometry");
        let keys = usize::try_from(cell["key_rows"].as_u64().context("key rows missing")?)?;
        let inputs = [
            f16_values(&inputs_file, &format!("{name}.input_q"), [rows, heads, dim])?,
            f16_values(&inputs_file, &format!("{name}.input_k"), [keys, heads, dim])?,
            f16_values(&inputs_file, &format!("{name}.input_v"), [keys, heads, dim])?,
        ];
        let selected = cell["compared_rows"]
            .as_array()
            .context("attention selected rows missing")?
            .iter()
            .map(|n| {
                Ok(usize::try_from(
                    n.as_u64().context("invalid selected row")?,
                )?)
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            selected.iter().all(|&r| r < rows),
            "attention selected row extent"
        );
        let expected = f16_values(
            &reference_file,
            &format!("{name}.anchor"),
            [selected.len(), heads, dim],
        )?
        .iter()
        .map(|value| value.to_f64())
        .collect::<Vec<_>>();
        let maximum = cell["bounds"]["max_abs"]
            .as_f64()
            .context("max bound missing")?;
        let rms = cell["bounds"]["rmse"]
            .as_f64()
            .context("rms bound missing")?;
        ensure!(maximum > 0.0 && rms > 0.0, "invalid attention bounds");
        for padding in [0, 8] {
            let actual = f16_attention_cell(
                &stream,
                &inputs,
                [rows, keys, heads, dim],
                heads * dim + padding,
                &mut defects,
            )?
            .0;
            let selected_values = selected
                .iter()
                .flat_map(|&row| {
                    actual[row * heads * dim..(row + 1) * heads * dim]
                        .iter()
                        .map(|v| v.to_f64())
                })
                .collect::<Vec<_>>();
            let (max_error, rms_error) = errors(&selected_values, &expected, false)?;
            let passed = max_error <= maximum && rms_error <= rms;
            defects += usize::from(!passed);
            scored += 1;
            println!(
                "F16_ATTENTION {} {name} padding={padding} max_abs={max_error:e} rmse={rms_error:e} graph_eager=identical",
                if passed { "PASS" } else { "DEFECT" }
            );
        }
        let mut wrong = inputs.clone();
        for input in &mut wrong {
            for head in input.chunks_exact_mut(dim) {
                head[64..].fill(half::f16::ZERO);
            }
        }
        let control = f16_attention_cell(
            &stream,
            &wrong,
            [rows, keys, heads, dim],
            heads * dim,
            &mut defects,
        )?
        .0;
        let control = selected
            .iter()
            .flat_map(|&row| {
                control[row * heads * dim..(row + 1) * heads * dim]
                    .iter()
                    .map(|v| v.to_f64())
            })
            .collect::<Vec<_>>();
        let (max_error, rms_error) = errors(&control, &expected, false)?;
        ensure!(
            max_error > 10.0 * maximum && rms_error > 10.0 * rms,
            "F16 attention D96-tail control below detection floor"
        );
        println!(
            "F16_ATTENTION_CONTROL PASS {name} max_ratio={} rms_ratio={}",
            max_error / maximum,
            rms_error / rms
        );
        if name == "self.tiny17" {
            ensure!(
                selected == (0..rows).collect::<Vec<_>>(),
                "query-repeat reference rows"
            );
            let repeated_rows = 4 * rows + 1;
            let mut repeated = inputs.clone();
            repeated[0] = (0..repeated_rows)
                .flat_map(|row| {
                    inputs[0][row % rows * heads * dim..(row % rows + 1) * heads * dim]
                        .iter()
                        .copied()
                })
                .collect();
            let actual = f16_attention_cell(
                &stream,
                &repeated,
                [repeated_rows, keys, heads, dim],
                heads * dim,
                &mut defects,
            )?
            .0;
            let expected = (0..repeated_rows)
                .flat_map(|row| {
                    expected[row % rows * heads * dim..(row % rows + 1) * heads * dim]
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            let actual = actual
                .iter()
                .map(|value| value.to_f64())
                .collect::<Vec<_>>();
            let (max_error, rms_error) = errors(&actual, &expected, false)?;
            let passed = max_error <= maximum && rms_error <= rms;
            defects += usize::from(!passed);
            scored += 1;
            println!(
                "F16_ATTENTION_QUERY_REPEAT {} rows={repeated_rows} keys={keys} max_abs={max_error:e} rmse={rms_error:e}",
                if passed { "PASS" } else { "DEFECT" }
            );
        }
    }
    f16_sharp_probe_cell(&stream, &mut defects)?;
    println!("F16_ATTENTION_RESULT cells={scored} controls=4 defects={defects}");
    ensure!(defects == 0, "F16 attention candidate DEFECT");
    Ok(())
}

/// One cell per head dimension 16, 64 and 96 with a one-hot attention: the first key's logit is at least 30
/// (Q = 8 for 16 columns and 4 otherwise, K = 1 for the first key and 0 for the others, scale 1/sqrt(dim)),
/// and the first key's V row is `1 + k * 2^-10` for k in 1..=7, exact in F16 and rounded in BF16. Every
/// output element must equal that V row within 2^-11. The tail control zeroes the last quarter of the columns
/// in all three inputs; the output must then miss the V row by more than ten times that limit.
fn f16_sharp_probe_cell(stream: &Arc<CudaStream>, defects: &mut usize) -> Result<()> {
    use half::f16;
    const ROWS: usize = 16;
    const KEYS: usize = 16;
    const HEADS: usize = 1;
    const MAX_ABS: f64 = 1.0 / 2048.0;
    for dim in [16usize, 64, 96] {
        let q = vec![f16::from_f32(if dim == 16 { 8.0 } else { 4.0 }); ROWS * HEADS * dim];
        let mut k = vec![f16::from_f32(0.0); KEYS * HEADS * dim];
        k[..dim].fill(f16::from_f32(1.0));
        let mut v = vec![f16::from_f32(0.0); KEYS * HEADS * dim];
        let expected: Vec<f16> = (0..dim)
            .map(|column| f16::from_f64(1.0 + ((1 + column % 7) as f64) / 1024.0))
            .collect();
        v[..dim].copy_from_slice(&expected);
        let miss = |output: &[f16]| {
            output
                .iter()
                .enumerate()
                .map(|(index, value)| (value.to_f64() - expected[index % dim].to_f64()).abs())
                .fold(0.0f64, f64::max)
        };
        let (output, _lse) = f16_attention_cell(
            stream,
            &[q.clone(), k.clone(), v.clone()],
            [ROWS, KEYS, HEADS, dim],
            HEADS * dim,
            defects,
        )?;
        let max_abs = miss(&output);
        let passed = max_abs <= MAX_ABS;
        *defects += usize::from(!passed);
        println!(
            "F16_ATTENTION_SHARP_PROBE dim={dim} {} max_abs={max_abs:e} limit={MAX_ABS:e}",
            if passed { "PASS" } else { "DEFECT" }
        );
        let tail = dim - dim / 4;
        let mut wrong = [q, k, v];
        for input in &mut wrong {
            for head in input.chunks_exact_mut(dim) {
                head[tail..].fill(f16::ZERO);
            }
        }
        let (control, _lse) = f16_attention_cell(
            stream,
            &wrong,
            [ROWS, KEYS, HEADS, dim],
            HEADS * dim,
            defects,
        )?;
        let control_max = miss(&control);
        let detected = control_max > 10.0 * MAX_ABS;
        *defects += usize::from(!detected);
        println!(
            "F16_ATTENTION_SHARP_TAIL dim={dim} {} max_abs={control_max:e} floor={:e}",
            if detected { "PASS" } else { "DEFECT" },
            10.0 * MAX_ABS
        );
    }
    Ok(())
}

/// The HIP d96 F16 prefill kernel must trap when the bidirectional key extent exceeds the cache capacity.
#[cfg(feature = "rocm")]
#[test]
#[ignore = "GPU lease; planted out-of-bound launch of the HIP d96 F16 prefill kernel must trap"]
fn f16_prefill_guard_traps_out_of_bound_gpu() -> Result<()> {
    use crate::backend::gpu::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
    use half::f16;
    let context = crate::backend::gpu::cubin::test_context(0)?;
    let stream = context.new_stream()?;
    let modules = FlashModules::open(&context)?;
    let function = modules.bind_native("attention_prefill_d96_bidirectional_f16")?;
    let rows = 16usize;
    let capacity = 20usize;
    let dim = 96usize;
    let q = stream.alloc_zeros::<f16>(rows * dim)?;
    let k = stream.alloc_zeros::<f16>(capacity * dim)?;
    let v = stream.alloc_zeros::<f16>(capacity * dim)?;
    let mut out = stream.alloc_zeros::<f16>(rows * dim)?;
    let mut lse = stream.alloc_zeros::<f32>(rows)?;
    let (q_ptr, _q) = q.device_ptr(&stream);
    let (k_ptr, _k) = k.device_ptr(&stream);
    let (v_ptr, _v) = v.device_ptr(&stream);
    let (out_ptr, _out) = out.device_ptr_mut(&stream);
    let (lse_ptr, _lse) = lse.device_ptr_mut(&stream);
    let args = Attention {
        q: q_ptr,
        k: k_ptr,
        v: v_ptr,
        out: out_ptr,
        lse: lse_ptr,
        rows: rows as u32,
        capacity: capacity as u32,
        q_stride: dim as u32,
        q_heads: 1,
        group: 1,
        start: 0,
        position: 0,
    };
    let keys = (capacity + 1) as u32;
    let scale = 1.0f32 / 96f32.sqrt();
    unsafe {
        let mut launch = stream.launch_builder(&function);
        launch.arg(&args).arg(&keys).arg(&scale);
        launch.launch(LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        })?;
    }
    let result = stream.synchronize();
    println!(
        "F16_GUARD_TRAP keys={keys} capacity={capacity} trapped={}",
        result.is_err()
    );
    ensure!(result.is_err(), "the out-of-bound launch did not trap");
    Ok(())
}

#[cfg(feature = "cuda")]
fn f16_q_reuse_cells(stream: &Arc<CudaStream>, defects: &mut usize) -> Result<()> {
    let shapes = [[65, 129], [22775, 2917]];
    let mut cells = 0;
    let mut controls = 0;
    for [rows, keys] in shapes {
        let inputs: [Vec<half::f16>; 3] = std::array::from_fn(|operand| {
            let count = if operand == 0 { rows } else { keys } * 22 * 96;
            let period = [97, 101, 103][operand];
            (0..count)
                .map(|i| {
                    half::f16::from_f32(
                        ((i * 37 % period) as f32 - (period / 2) as f32) / period as f32,
                    )
                })
                .collect()
        });
        for padding in [0, 8] {
            let (output, lse) = f16_attention_cell(
                stream,
                &inputs,
                [rows, keys, 22, 96],
                22 * 96 + padding,
                defects,
            )?;
            cells += 1;
            if rows == 65 && keys == 129 && padding == 0 {
                let mut wrong = inputs.clone();
                for row in wrong[0].as_chunks_mut::<{ 22 * 96 }>().0 {
                    row.copy_within(96 + 16..96 + 32, 96);
                }
                let (changed, changed_lse) =
                    f16_attention_cell(stream, &wrong, [rows, keys, 22, 96], 22 * 96, defects)?;
                let mut output_bits = 0u64;
                let mut prefix_bits = 0u64;
                for (i, (a, b)) in output.iter().zip(&changed).enumerate() {
                    let bits = u64::from((a.to_bits() ^ b.to_bits()).count_ones());
                    output_bits += bits;
                    if i % (22 * 96) < 96 {
                        prefix_bits += bits;
                    }
                }
                let lse_bits: u64 = lse
                    .iter()
                    .zip(&changed_lse)
                    .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
                    .sum();
                prefix_bits += lse[..rows]
                    .iter()
                    .zip(&changed_lse[..rows])
                    .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
                    .sum::<u64>();
                let valid = output_bits > 0 && lse_bits > 0 && prefix_bits == 0;
                *defects += usize::from(!valid);
                controls += 1;
                println!(
                    "{} F16_Q_REUSE_SLAB_CONTROL rows={rows} keys={keys} changed_head=1 output_bits={output_bits} lse_bits={lse_bits} unchanged_head0_bits={prefix_bits} positive_threshold_bits=0",
                    if valid { "PASS" } else { "DEFECT" }
                );
            }
        }
    }
    println!(
        "{} F16_Q_REUSE_IDENTITY cells={cells} controls={controls} defects={defects} output_bits_threshold=0 lse_bits_threshold=0 eager_graph=true timing=false",
        if *defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(cells == 4 && controls == 1, "Q reuse gate coverage");
    for dim in [16, 64] {
        let rows = 65;
        let keys = 129;
        let heads = 16;
        let inputs = [
            vec![half::f16::ZERO; rows * heads * dim],
            vec![half::f16::ZERO; keys * heads * dim],
            (0..keys * heads * dim)
                .map(|i| {
                    half::f16::from_f32(if (i / dim) % heads % 2 == 0 {
                        0.25
                    } else {
                        -0.5
                    })
                })
                .collect(),
        ];
        let (output, _) = f16_attention_cell(
            stream,
            &inputs,
            [rows, keys, heads, dim],
            heads * dim + 8,
            defects,
        )?;
        let bits: u64 = output
            .iter()
            .enumerate()
            .map(|(i, value)| {
                u64::from((value.to_bits() ^ inputs[2][i % (heads * dim)].to_bits()).count_ones())
            })
            .sum();
        *defects += usize::from(bits != 0);
        println!(
            "{} F16_Q_REUSE_PRESERVATION dim={dim} rows={rows} keys={keys} heads={heads} output_bits={bits} threshold_bits=0 eager_graph=true",
            if bits == 0 { "PASS" } else { "DEFECT" }
        );
    }

    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "GPU lease; F16 D96 Q reuse synthetic identity"]
fn f16_d96_q_reuse_identity_gpu() -> Result<()> {
    let context = crate::backend::gpu::cubin::test_context(0)?;
    unsafe {
        context.disable_event_tracking();
    }
    let stream = context.new_stream()?;
    let mut defects = 0;
    f16_q_reuse_cells(&stream, &mut defects)?;
    ensure!(defects == 0, "F16 Q reuse candidate DEFECT");
    Ok(())
}

fn ring_reference_cell(
    s: &Arc<CudaStream>,
    case: &Case,
    reference: (&[f64], &[f64]),
    bound: &serde_json::Value,
) -> Result<usize> {
    use crate::backend::gpu::contracts::Scratch;
    use crate::backend::gpu::contracts::TensorMut;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::attention::decode::RingDecode;
    use crate::backend::gpu::ops::attention::decode::RingDecodeInput;
    let fp16 = crate::backend::gpu::device_info(s.context())?
        .arch
        .fp16_stored_half();
    let op = RingDecode::new(s.context(), case.hq as u32, case.hkv as u32, 512, 1.0)?;
    let b = case.buffers(s)?;
    let ring = |kind| -> Result<Vec<bf16>> {
        let mut data = vec![bf16::from_bits(0x7fc1); case.hkv * 512 * 256];
        for head in 0..case.hkv {
            for key in case.start.saturating_sub(511)..=case.start {
                for d in 0..256 {
                    data[(head * 512 + key % 512) * 256 + d] =
                        encode_exact_half(fp16, case.extended_value(key, head, d, kind))?;
                }
            }
        }
        Ok(data)
    };
    let k = s.clone_htod(&ring(b'k')?)?;
    let v = s.clone_htod(&ring(b'v')?)?;
    let position = s.clone_htod(&[i32::try_from(case.start)?])?;
    let lse = s.clone_htod(&vec![f32::from_bits(0x7fc00001); case.hq + 32])?;
    let bytes = RingDecode::workspace(case.hq, 512)?;
    let scratch = s.clone_htod(&vec![0xa5u8; bytes + 256])?;
    let qshape = [1, case.hq as u32, 256];
    let run = || {
        op.run(
            s,
            RingDecodeInput {
                q: view(&b.q, s, 0, qshape, [case.pitch as u64, 256, 1])?,
                k: view(&k, s, 0, [case.hkv as u32, 512, 256], [512 * 256, 256, 1])?,
                v: view(&v, s, 0, [case.hkv as u32, 512, 256], [512 * 256, 256, 1])?,
                position: view(&position, s, 0, [1], [1])?,
                out: &mut TensorMut(view(
                    &b.out,
                    s,
                    0,
                    qshape,
                    [(case.hq * 256) as u64, 256, 1],
                )?),
                lse: &mut TensorMut(view(&lse, s, 0, [case.hq as u32], [1])?),
                scratch: Scratch {
                    ptr: scratch.device_ptr(s).0,
                    bytes: bytes as u64,
                },
            },
        )
    };
    run()?;
    let first = s.clone_dtoh(&b.out)?;
    let first_lse = s.clone_dtoh(&lse)?;
    #[cfg(feature = "cuda")]
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    #[cfg(feature = "rocm")]
    let capture = s.begin_capture()?;
    run()?;
    #[cfg(feature = "cuda")]
    let graph = s
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
        .context("ring reference graph empty")?;
    #[cfg(feature = "rocm")]
    let graph = capture.finish()?;
    let mut defects = 0;
    for _ in 0..2 {
        graph.launch()?;
        defects += usize::from(
            !s.clone_dtoh(&b.out)?
                .iter()
                .zip(&first)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
        defects += usize::from(
            !s.clone_dtoh(&lse)?
                .iter()
                .zip(&first_lse)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
    }
    defects += usize::from(!first[case.hq * 256..].iter().all(|v| v.to_bits() == 0x7fc1));
    defects += usize::from(
        !first_lse[case.hq..]
            .iter()
            .all(|v| v.to_bits() == 0x7fc00001),
    );
    defects += usize::from(!s.clone_dtoh(&scratch)?[bytes..].iter().all(|&v| v == 0xa5));
    let actual: Vec<_> = first[..case.hq * 256]
        .iter()
        .map(|v| flash_decode_word(*v, fp16))
        .collect();
    let actual_lse: Vec<_> = first_lse[..case.hq].iter().map(|&v| f64::from(v)).collect();
    let (maximum, rms) = errors(&actual, reference.0, false)?;
    let (lse_error, _) = errors(&actual_lse, reference.1, false)?;
    for (name, value) in [
        ("output_max", maximum),
        ("output_rms", rms),
        ("lse_max", lse_error),
    ] {
        defects += usize::from(
            value
                > bound[name]
                    .as_f64()
                    .context("ring reference bound missing")?,
        );
    }
    println!(
        "FFA_RING_CELL name={} max={maximum:e} rms={rms:e} lse={lse_error:e} defects={defects}",
        case.name
    );
    Ok(defects)
}

fn cell(
    stream: &Arc<CudaStream>,
    case: &Case,
    root: &std::path::Path,
    bound: &serde_json::Value,
    single_probability: bool,
) -> Result<usize> {
    let data = std::fs::read(root.join(format!("{}.safetensors", case.name)))?;
    let tensors = safetensors::SafeTensors::deserialize(&data)?;
    let selected = tensors
        .tensor("selected")?
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&v| usize::try_from(i64::from_le_bytes(v)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        selected.iter().all(|&r| r < case.rows),
        "selected reference rows"
    );
    let fp16 = crate::backend::gpu::device_info(stream.context())?
        .arch
        .fp16_stored_half();
    let reference = reference_f64(&tensors, "output")?;
    let reference_lse = reference_f64(&tensors, "lse")?;
    let mut buffers = case.buffers(stream)?;
    let mut op = case.binding(stream)?;
    if single_probability {
        op = op.with_full_single_probability()?;
    }
    if let Some(split) = &mut op.split {
        let elements = split.workspace.len();
        split.workspace = stream.clone_htod(&vec![f32::from_bits(0x7fc00001); elements + 32])?;
    }
    case.run(&mut op, &mut buffers)?;
    let first = stream.clone_dtoh(&buffers.out)?;
    let first_lse = stream.clone_dtoh(&op.lse)?;
    let mut defects = 0;
    ensure!(
        first_lse.iter().all(|x| x.is_finite()),
        "nonfinite prefill LSE"
    );
    ensure!(
        first[..case.rows * case.hq * case.d]
            .iter()
            .all(|x| flash_decode_word(*x, fp16).is_finite()),
        "nonfinite prefill output"
    );
    defects += usize::from(
        !first[case.rows * case.hq * case.d..]
            .iter()
            .all(|x| x.to_bits() == 0x7fc1),
    );
    #[cfg(feature = "cuda")]
    stream.begin_capture(
        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )?;
    #[cfg(feature = "rocm")]
    let capture = stream.begin_capture()?;
    case.run(&mut op, &mut buffers)?;
    #[cfg(feature = "cuda")]
    let graph = stream
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
        .context("attention graph missing")?;
    #[cfg(feature = "rocm")]
    let graph = capture.finish()?;
    for repeat in 0..3 {
        if repeat < 2 {
            graph.launch()?;
        } else {
            case.run(&mut op, &mut buffers)?;
        }
        defects += usize::from(
            !stream
                .clone_dtoh(&buffers.out)?
                .iter()
                .zip(&first)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
        defects += usize::from(
            !stream
                .clone_dtoh(&op.lse)?
                .iter()
                .zip(&first_lse)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        );
    }
    if let Some(split) = &op.split {
        let partials = stream.clone_dtoh(&split.workspace)?;
        defects += usize::from(
            !partials[partials.len() - 32..]
                .iter()
                .all(|x| x.to_bits() == 0x7fc00001),
        );
    }
    let actual = selected
        .iter()
        .flat_map(|&row| {
            first[row * case.hq * case.d..(row + 1) * case.hq * case.d]
                .iter()
                .map(|v| flash_decode_word(*v, fp16))
        })
        .collect::<Vec<_>>();
    let lse = selected
        .iter()
        .flat_map(|&row| {
            let values = &first_lse;
            (0..case.hq).map(move |h| f64::from(values[h * case.rows + row]))
        })
        .collect::<Vec<_>>();
    let (maximum, rms) = errors(&actual, &reference, case.scale.is_none())?;
    let (lse_error, _) = errors(&lse, &reference_lse, case.scale.is_none())?;
    let limit = |name| {
        bound[name]
            .as_f64()
            .context("missing frozen attention limit")
    };
    if lse_error > limit("lse_max")? {
        let (index, (&actual, &expected)) = lse
            .iter()
            .zip(&reference_lse)
            .enumerate()
            .max_by(|(_, (a, b)), (_, (c, d))| {
                ((**a - **b).abs() / (1.0 + b.abs()))
                    .total_cmp(&((**c - **d).abs() / (1.0 + d.abs())))
            })
            .context("LSE reference empty")?;
        println!(
            "FFA_LSE_DEFECT name={} row={} head={} actual={actual:.17e} expected={expected:.17e}",
            case.name,
            selected[index / case.hq],
            index % case.hq
        );
    }
    defects += usize::from(
        maximum > limit("output_max")?
            || rms > limit("output_rms")?
            || lse_error > limit("lse_max")?,
    );
    if matches!(case.name.as_str(), "e-cell149-seed47" | "e-cell732-seed47") {
        let original = stream.clone_dtoh(&buffers.v)?;
        let changed: Vec<_> = original
            .iter()
            .map(|v| {
                let decoded = flash_decode_word(*v, fp16);
                if decoded.is_finite() {
                    sm75_encode(fp16, decoded as f32 + 0.25)
                } else {
                    *v
                }
            })
            .collect();
        stream.memcpy_htod(&changed, &mut buffers.v)?;
        graph.launch()?;
        let replay = stream.clone_dtoh(&buffers.out)?;
        let replay_lse = stream.clone_dtoh(&op.lse)?;
        case.run(&mut op, &mut buffers)?;
        let eager = stream.clone_dtoh(&buffers.out)?;
        let eager_lse = stream.clone_dtoh(&op.lse)?;
        let changed = replay
            .iter()
            .zip(&first)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let equal = replay
            .iter()
            .zip(&eager)
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && replay_lse
                .iter()
                .zip(&eager_lse)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        defects += usize::from(!equal || changed == 0);
        println!(
            "FFA_E_GRAPH name={} changed={changed} graph_eager_bits_equal={equal}",
            case.name
        );
        stream.memcpy_htod(&original, &mut buffers.v)?;
        defects += extended_controls(
            case,
            &mut op,
            &mut buffers,
            (&reference, &reference_lse),
            bound,
        )?;
    }
    if single_probability && case.rows == 129 {
        let original = stream.clone_dtoh(&buffers.q)?;
        let mut shifted = original.clone();
        for row in 0..case.rows {
            let source = (row + 64) % case.rows;
            shifted[row * case.pitch..(row + 1) * case.pitch]
                .copy_from_slice(&original[source * case.pitch..(source + 1) * case.pitch]);
        }
        stream.memcpy_htod(&shifted, &mut buffers.q)?;
        case.run(&mut op, &mut buffers)?;
        let wrong = stream.clone_dtoh(&buffers.out)?;
        let values = selected
            .iter()
            .flat_map(|&row| {
                wrong[row * case.hq * case.d..(row + 1) * case.hq * case.d]
                    .iter()
                    .map(|v| flash_decode_word(*v, fp16))
            })
            .collect::<Vec<_>>();
        let (wrong_max, wrong_rms) = errors(&values, &reference, true)?;
        let detected = wrong_max > limit("output_max")? || wrong_rms > limit("output_rms")?;
        ensure!(detected, "single-probability Q-row control not detected");
        println!(
            "FFA_SINGLE_PV_CONTROL name={} max={wrong_max:e} rms={wrong_rms:e} detected={detected}",
            case.name
        );
    }
    if single_probability {
        println!(
            "FFA_SINGLE_PV_CELL name={} max={maximum:e} rms={rms:e} lse={lse_error:e} defects={defects}",
            case.name
        );
    }
    println!(
        "FFA_HIP_CELL name={} d={} hq={} hkv={} mode={} rows={} start={} max={maximum:e} rms={rms:e} lse={lse_error:e} defects={defects}",
        case.name, case.d, case.hq, case.hkv, case.mode, case.rows, case.start
    );
    if case.d == 256
        && case.rows == 1
        && case.scale == Some(1.0)
        && case.mode == "window"
        && case.extent == 511
    {
        ensure!(selected == [0], "single-query ring reference selection");
        defects += ring_reference_cell(stream, case, (&reference, &reference_lse), bound)?;
    }
    Ok(defects)
}

fn extended_margin(
    case: &Case,
    op: &Flash,
    b: &Buffers,
    reference: (&[f64], &[f64]),
    bound: &serde_json::Value,
) -> Result<f64> {
    let fp16 = crate::backend::gpu::device_info(op.stream.context())?
        .arch
        .fp16_stored_half();
    let actual: Vec<_> = op.stream.clone_dtoh(&b.out)?[..case.rows * case.hq * case.d]
        .iter()
        .map(|x| flash_decode_word(*x, fp16))
        .collect();
    let raw_lse = op.stream.clone_dtoh(&op.lse)?;
    let lse: Vec<_> = (0..case.rows)
        .flat_map(|r| {
            (0..case.hq).map({
                let raw_lse = &raw_lse;
                move |h| f64::from(raw_lse[h * case.rows + r])
            })
        })
        .collect();
    let (maximum, rms) = errors(&actual, reference.0, false)?;
    let (lse, _) = errors(&lse, reference.1, false)?;
    [
        ("output_max", maximum),
        ("output_rms", rms),
        ("lse_max", lse),
    ]
    .into_iter()
    .try_fold(0f64, |margin, (name, value)| {
        Ok(margin.max(value / bound[name].as_f64().context("extended control limit")?))
    })
}

fn extended_controls(
    case: &Case,
    op: &mut Flash,
    b: &mut Buffers,
    reference: (&[f64], &[f64]),
    bound: &serde_json::Value,
) -> Result<usize> {
    let stream = op.stream.clone();
    let mut defects = 0;
    for window_delta in if case.d == 256 {
        &[0i32, -1, 1][..]
    } else {
        &[0i32][..]
    } {
        let mut mutant = case.clone();
        let name = if *window_delta == 0 {
            mutant.scale = Some(1.0 / (case.d as f32).sqrt());
            "reciprocal-sqrt-scale"
        } else {
            mutant.extent = usize::try_from(case.extent as i64 + i64::from(*window_delta))?;
            if *window_delta < 0 {
                "first-legal-omission"
            } else {
                "first-illegal-inclusion"
            }
        };
        let mut wrong = mutant.binding(&stream)?;
        mutant.run(&mut wrong, b)?;
        let margin = extended_margin(case, &wrong, b, reference, bound)?;
        defects += usize::from(margin <= 1.0);
        println!(
            "FFA_E_CONTROL name={name} d={} mutant_margin={margin:e}",
            case.d
        );
    }
    if case.d == 512 {
        let original = stream.clone_dtoh(&b.q)?;
        let mut wrong = original.clone();
        for row in 0..case.rows {
            for head in 0..case.hq {
                wrong[row * case.pitch + head * case.d + 256
                    ..row * case.pitch + (head + 1) * case.d]
                    .fill(bf16::ZERO);
            }
        }
        stream.memcpy_htod(&wrong, &mut b.q)?;
        case.run(op, b)?;
        let margin = extended_margin(case, op, b, reference, bound)?;
        defects += usize::from(margin <= 1.0);
        println!("FFA_E_CONTROL name=missing-high-256-qk mutant_margin={margin:e}");
        stream.memcpy_htod(&original, &mut b.q)?;
        let original = stream.clone_dtoh(&b.k)?;
        let mut wrong = original.clone();
        wrong.rotate_left(case.capacity * case.d);
        stream.memcpy_htod(&wrong, &mut b.k)?;
        case.run(op, b)?;
        let margin = extended_margin(case, op, b, reference, bound)?;
        defects += usize::from(margin <= 1.0);
        println!("FFA_E_CONTROL name=wrong-gqa-head mutant_margin={margin:e}");
        stream.memcpy_htod(&original, &mut b.k)?;
        let split = op
            .split
            .take()
            .context("extended split control is not bound")?;
        ensure!(
            split.parts > 1,
            "extended control needs multiple partitions"
        );
        case.run(op, b)?;
        let margin = extended_margin(case, op, b, reference, bound)?;
        defects += usize::from(margin > 1.0);
        println!("FFA_E_CONTROL name=forced-unsplit margin={margin:e} parts=1");
        op.split = Some(split);
        case.run(op, b)?;
        let margin = extended_margin(case, op, b, reference, bound)?;
        defects += usize::from(margin > 1.0);
        {
            let split = op.split.as_ref().context("split control missing")?;
            println!(
                "FFA_E_CONTROL name=forced-split margin={margin:e} parts={} chunk={}",
                split.parts, split.chunk
            );
            let (out, _out) = b.out.device_ptr_mut(&stream);
            let (lse, _lse) = op.lse.device_ptr_mut(&stream);
            let (partials, _partials) = split.workspace.device_ptr(&stream);
            let args = Attention {
                q: 0,
                k: 0,
                v: 0,
                out,
                lse,
                rows: case.rows as u32,
                capacity: case.capacity as u32,
                q_stride: case.pitch as u32,
                q_heads: case.hq as u32,
                group: (case.hq / case.hkv) as u32,
                start: case.start as u32,
                position: 0,
            };
            let parts = split.parts - 1;
            unsafe {
                stream
                    .launch_builder(&split.merge)
                    .arg(&args)
                    .arg(&partials)
                    .arg(&parts)
                    .launch(LaunchConfig {
                        grid_dim: (case.rows as u32, case.hq as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        let margin = extended_margin(case, op, b, reference, bound)?;
        defects += usize::from(margin <= 1.0);
        println!("FFA_E_CONTROL name=wrong-partition-merge-index mutant_margin={margin:e}");
    }
    Ok(defects)
}
pub(super) fn visible(case: &Case, row: usize, key: usize) -> bool {
    let query = case.start + row;
    match case.mode.as_str() {
        "bidirectional" => key < case.keys,
        "prefix" => key < case.keys && key < case.extent.max(query + 1),
        "window" => key <= query && query - key <= case.extent,
        "symmetric" => key + case.extent >= query && key <= query + case.extent && key < case.keys,
        _ => key <= query,
    }
}
pub(super) fn uniform_reference(case: &Case, values: &[bf16], fp16: bool) -> Vec<f64> {
    (0..case.rows)
        .flat_map(|row| {
            let count = (0..case.keys)
                .filter(|&key| visible(case, row, key))
                .count();
            (0..case.hq * case.d).map(move |column| {
                let kv = column / case.d / (case.hq / case.hkv);
                (0..case.keys)
                    .filter(|&key| visible(case, row, key))
                    .map(|key| {
                        flash_decode_word(
                            values[(kv * case.capacity + key) * case.d + column % case.d],
                            fp16,
                        )
                    })
                    .sum::<f64>()
                    / count as f64
            })
        })
        .collect()
}
fn mask_control(
    stream: &Arc<CudaStream>,
    case: &Case,
    limits: &serde_json::Value,
) -> Result<usize> {
    let fp16 = crate::backend::gpu::device_info(stream.context())?
        .arch
        .fp16_stored_half();
    let mut values = vec![bf16::ZERO; case.hkv * case.capacity * case.d];
    let spike = match case.mode.as_str() {
        "prefix" => case.extent - 1,
        "window" => case.start - case.extent,
        "symmetric" => case.start + case.extent,
        _ => case.keys - 1,
    };
    for kv in 0..case.hkv {
        for key in 0..case.capacity {
            let value = kv as f32 * 4.0 + if key == spike { 64.0 } else { 0.0 }
                - if case.mode == "prefix" && key == case.keys - 1 {
                    128.0
                } else {
                    0.0
                };
            let encoded = encode_exact_half(fp16, bf16::from_f32(value))?;
            values[(kv * case.capacity + key) * case.d..(kv * case.capacity + key + 1) * case.d]
                .fill(encoded);
        }
    }
    let mut b = Buffers {
        q: stream.alloc_zeros(case.rows * case.pitch)?,
        k: stream.alloc_zeros(values.len())?,
        v: stream.clone_htod(&values)?,
        out: stream.alloc_zeros(case.rows * case.hq * case.d)?,
    };
    let mut op = if case.d == 512 || case.mode == "symmetric" {
        Flash::new_with_score(
            stream.clone(),
            case.rows,
            case.hq,
            case.hkv,
            case.d,
            Score {
                scale: if case.d == 512 {
                    0.044_194_174_f32
                } else {
                    0.0625
                },
                window_left: (case.mode == "symmetric").then_some(case.extent),
                window_right: None,
            },
            case.capacity,
        )?
    } else {
        Flash::new(stream.clone(), case.rows, case.hq, case.hkv, case.d)?
    };
    let expected = uniform_reference(case, &values, fp16);
    let limit = limits["limits"][format!("{}-{}", case.d, case.mode)]["output_max"]
        .as_f64()
        .with_context(|| {
            format!(
                "mask control limit for {}-{}: derive and freeze it before the run",
                case.d, case.mode
            )
        })?;
    case.run(&mut op, &mut b)?;
    let actual: Vec<_> = stream
        .clone_dtoh(&b.out)?
        .iter()
        .map(|v| flash_decode_word(*v, fp16))
        .collect();
    let (maximum, _) = errors(&actual, &expected, true)?;
    let mut defects = usize::from(maximum > limit);
    let mut mutant = case.clone();
    match case.mode.as_str() {
        "prefix" | "bidirectional" => mutant.mode = "causal".into(),
        "window" | "symmetric" => mutant.extent -= 1,
        _ => {
            mutant.start += 1;
            mutant.keys += 1;
        }
    }
    if case.mode == "symmetric" {
        let mut wrong_op = mutant.binding(stream)?;
        mutant.run(&mut wrong_op, &mut b)?;
    } else {
        mutant.run(&mut op, &mut b)?;
    }
    let wrong: Vec<_> = stream
        .clone_dtoh(&b.out)?
        .iter()
        .map(|v| flash_decode_word(*v, fp16))
        .collect();
    let (wrong_error, _) = errors(&wrong, &expected, true)?;
    defects += usize::from(wrong_error <= limit);
    values.rotate_left(case.capacity * case.d);
    stream.memcpy_htod(&values, &mut b.v)?;
    case.run(&mut op, &mut b)?;
    let wrong: Vec<_> = stream
        .clone_dtoh(&b.out)?
        .iter()
        .map(|v| flash_decode_word(*v, fp16))
        .collect();
    let (head_error, _) = errors(&wrong, &expected, true)?;
    defects += usize::from(head_error <= limit);
    println!(
        "FFA_HIP_CONTROL d={} mode={} actual={maximum:e} mask_mutant={wrong_error:e} head_mutant={head_error:e} limit={limit:e} defects={defects}",
        case.d, case.mode
    );
    if case.mode == "window" {
        values.rotate_right(case.capacity * case.d);
        stream.memcpy_htod(&values, &mut b.v)?;
        case.run(&mut op, &mut b)?;
        let sinks = (0..case.hq)
            .map(|h| bf16::from_f32([0.0, 4.0, -4.0][h % 3]))
            .collect::<Vec<_>>();
        op.apply_sinks(&stream.clone_htod(&sinks)?, &mut b.out, case.rows, case.hq)?;
        let wanted = expected
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let row = i / (case.hq * case.d);
                let head = i / case.d % case.hq;
                let count = (0..case.keys)
                    .filter(|&key| visible(case, row, key))
                    .count() as f64;
                let rounded = if fp16 {
                    half::f16::from_f64(v).to_f64()
                } else {
                    bf16::from_f64(v).to_f64()
                };
                rounded * count / (count + sinks[head].to_f64().exp())
            })
            .collect::<Vec<_>>();
        let actual: Vec<_> = stream
            .clone_dtoh(&b.out)?
            .iter()
            .map(|v| flash_decode_word(*v, fp16))
            .collect();
        let (sink_error, _) = errors(&actual, &wanted, true)?;
        let (omitted, _) = errors(&expected, &wanted, true)?;
        defects += usize::from(sink_error > limit || omitted <= limit);
        println!(
            "FFA_HIP_SINK actual={sink_error:e} omitted_mutant={omitted:e} limit={limit:e} defects={defects}"
        );
    }
    Ok(defects)
}
fn mask_controls(stream: &Arc<CudaStream>, limits: &serde_json::Value) -> Result<usize> {
    let mut defects = 0;
    for (d, hq, hkv, mode, rows, start, keys, extent) in [
        (256, 24, 4, "causal", 33, 17, 50, 0),
        (128, 16, 2, "causal", 33, 17, 50, 0),
        (128, 16, 8, "bidirectional", 17, 0, 33, 0),
        (256, 16, 8, "bidirectional", 17, 0, 33, 0),
        (512, 16, 2, "bidirectional", 17, 0, 33, 0),
        (512, 16, 2, "bidirectional", 1, 0, 33, 0),
        (256, 16, 8, "bidirectional", 1, 0, 33, 0),
        (256, 16, 8, "bidirectional", 17, 33, 50, 0),
        (256, 16, 8, "symmetric", 17, 0, 600, 512),
        (256, 16, 8, "symmetric", 17, 513, 1100, 512),
        (512, 16, 2, "bidirectional", 17, 33, 50, 0),
        (128, 12, 12, "prefix", 65, 0, 65, 33),
        (128, 32, 4, "window", 17, 127, 144, 31),
    ] {
        let case = Case {
            name: "control".into(),
            d,
            hq,
            hkv,
            mode: mode.into(),
            rows,
            start,
            keys,
            extent,
            seed: 31,
            capacity: keys + 23,
            pitch: hq * d + 128,
            scale: (mode == "symmetric").then_some(0.0625),
        };
        defects += mask_control(stream, &case, limits)?;
    }
    Ok(defects)
}
#[test]
#[ignore = "GPU lease; DG1 encoder scored-prefill per-band FP64 reference"]
fn scored_prefill_dg1_shapes_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let fp16 = crate::backend::gpu::device_info(&ctx)?
        .arch
        .fp16_stored_half();
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/fixtures/attention_reference.json"
    ))?;
    // DG1 encoder shapes: D256 sliding (window 1023, ring 1279) and D512
    // full causal, 16 query heads over 8/2 KV heads, score scale 1.0;
    // 256 rows at prefix 0 and the 44-row tail at prefix 256. The FP64
    // reference runs on the same bf16 inputs. Every band is judged
    // against the frozen operator bounds for this geometry (output_max /
    // output_rms of the e{d}-unit family, the same bounds the other
    // scored prefill cases use); cosine 0.99 stays only as the collapse
    // check. Thresholds frozen before the run.
    for (d, hkv, window, mode) in [
        (256usize, 8usize, Some(1023usize), "window"),
        (512, 2, None, "causal"),
        // The canvas form: bidirectional over prefix+canvas on the ring
        // at the DG1 P300 geometry.
        (256, 8, None, "bidirectional"),
    ] {
        let canvas_form = mode == "bidirectional";
        for (rows, start) in if canvas_form {
            vec![(256usize, 300usize)]
        } else {
            vec![(256usize, 0usize), (44, 256)]
        } {
            let case = Case {
                name: "dg1-op".into(),
                d,
                hq: 16,
                hkv,
                mode: mode.into(),
                seed: 3,
                rows,
                start,
                keys: start + rows,
                extent: window.unwrap_or(0),
                capacity: if d == 256 { 1279 } else { 512 },
                pitch: 16 * d + 128,
                scale: Some(1.0),
            };
            let mut buffers = case.buffers(&stream)?;
            let mut op = case.binding(&stream)?;
            case.run(&mut op, &mut buffers)?;
            let actual = stream.clone_dtoh(&buffers.out)?;
            ensure!(
                actual[..case.rows * case.hq * case.d]
                    .iter()
                    .all(|x| flash_decode_word(*x, fp16).is_finite()),
                "nonfinite DG1 prefill output d={d} start={start}"
            );
            let family = format!("e{d}-unit");
            let bound = &limits["limits"][&family];
            let out_max = bound["output_max"]
                .as_f64()
                .with_context(|| format!("{family} output_max bound"))?;
            let out_rms = bound["output_rms"]
                .as_f64()
                .with_context(|| format!("{family} output_rms bound"))?;
            let q_host = stream.clone_dtoh(&buffers.q)?;
            let k_host = stream.clone_dtoh(&buffers.k)?;
            let v_host = stream.clone_dtoh(&buffers.v)?;
            let (ref_out, _) = case_f64_oracle(&case, &q_host, &k_host, &v_host, fp16);
            let mut defects = Vec::new();
            for (lo, hi) in [
                (0, rows.min(64)),
                (64, rows.min(128)),
                (128, rows.min(192)),
                (192, rows),
            ] {
                if lo >= hi {
                    continue;
                }
                let span = lo * case.hq * case.d..hi * case.hq * case.d;
                let (mut dot, mut a, mut b, mut worst, mut square) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for (&acc, &got_bf) in ref_out[span.clone()].iter().zip(&actual[span.clone()]) {
                    let got = flash_decode_word(got_bf, fp16);
                    dot += acc * got;
                    a += acc * acc;
                    b += got * got;
                    worst = worst.max((acc - got).abs());
                    square += (acc - got).powi(2);
                }
                let cosine = dot / (a.sqrt() * b.sqrt());
                let rmse = (square / span.len() as f64).sqrt();
                println!(
                    "OPDG1 d={d} window={:?} rows={rows} start={start} band_rows={lo}..{hi} cosine={cosine:.6} max_abs={worst:.6} rmse={rmse:.6} bounds_max={out_max} bounds_rms={out_rms}",
                    window
                );
                if cosine < 0.99 {
                    defects.push(format!("band {lo}..{hi} collapsed (cosine {cosine:.6})"));
                }
                if worst > out_max {
                    defects.push(format!("band {lo}..{hi} max_abs {worst:.6} > {out_max}"));
                }
                if rmse > out_rms {
                    defects.push(format!("band {lo}..{hi} rmse {rmse:.6} > {out_rms}"));
                }
            }
            ensure!(
                defects.is_empty(),
                "DG1 scored prefill d={d} start={start} vs frozen {family} bounds: {}",
                defects.join("; ")
            );
            if d == 256 && mode == "window" && rows == 256 && start == 0 {
                let mutant = Case {
                    extent: 15,
                    ..case.clone()
                };
                let mut wrong_op = mutant.binding(&stream)?;
                mutant.run(&mut wrong_op, &mut buffers)?;
                let wrong = stream.clone_dtoh(&buffers.out)?;
                let ctrl_max = ref_out
                    .iter()
                    .zip(&wrong[..ref_out.len()])
                    .map(|(&acc, &got)| (acc - flash_decode_word(got, fp16)).abs())
                    .fold(0f64, f64::max);
                ensure!(
                    ctrl_max > out_max,
                    "DG1 window perturbation control escaped (max_abs={ctrl_max:e} <= {out_max:e})"
                );
                println!(
                    "OPDG1_CONTROL d={d} window_mutant=15 max_abs={ctrl_max:.6} bounds_max={out_max} detected=true"
                );
            }
        }
    }
    Ok(())
}

fn bf16_disjoint_window_cell(
    stream: &Arc<CudaStream>,
    lengths: &[usize],
    uniform: bool,
    limits: &serde_json::Value,
) -> Result<usize> {
    let fp16 = crate::backend::gpu::device_info(stream.context())?
        .arch
        .fp16_stored_half();
    let rows = lengths.iter().sum();
    let width = 32 * 64;
    let case = Case {
        name: "disjoint-bf16-d64".into(),
        d: 64,
        hq: 32,
        hkv: 32,
        mode: "bidirectional".into(),
        seed: 47,
        rows,
        start: 0,
        keys: rows,
        extent: 0,
        capacity: rows,
        pitch: width + 8,
        scale: Some(0.125),
    };
    let sentinel = sm75_encode(fp16, -123.5);
    let mut q = vec![sentinel; rows * case.pitch];
    let mut k = vec![sentinel; rows * width];
    let mut v = k.clone();
    let mut offsets = vec![0u32];
    for (tile, &length) in lengths.iter().enumerate() {
        let first = *offsets.last().context("disjoint offsets empty")? as usize;
        for row in first..first + length {
            for head in 0..32 {
                for col in 0..64 {
                    let position = row + tile * 269;
                    q[row * case.pitch + head * 64 + col] = if uniform {
                        bf16::ZERO
                    } else {
                        encode_exact_half(fp16, case.extended_value(position, head, col, b'q'))?
                    };
                    k[(head * rows + row) * 64 + col] =
                        encode_exact_half(fp16, case.extended_value(position, head, col, b'k'))?;
                    v[(head * rows + row) * 64 + col] = encode_exact_half(
                        fp16,
                        bf16::from_f32(
                            case.extended_value(position, head, col, b'v').to_f32()
                                + tile as f32 * 0.25,
                        ),
                    )?;
                }
            }
        }
        offsets.push(u32::try_from(first + length)?);
    }
    let mut expected = vec![bf16::ZERO; rows * width];
    let mut expected_lse = vec![0f32; rows * 32];
    let mut defects = 0;
    for (tile, &length) in lengths.iter().enumerate() {
        let (first, end) = (offsets[tile] as usize, offsets[tile + 1] as usize);
        let mut local_k = Vec::with_capacity(length * width);
        let mut local_v = Vec::with_capacity(length * width);
        for head in 0..32 {
            local_k.extend_from_slice(&k[(head * rows + first) * 64..(head * rows + end) * 64]);
            local_v.extend_from_slice(&v[(head * rows + first) * 64..(head * rows + end) * 64]);
        }
        let local_case = Case {
            rows: length,
            keys: length,
            capacity: length,
            ..case.clone()
        };
        let mut local = local_case.binding(stream)?;
        let mut buffers = Buffers {
            q: stream.clone_htod(&q[first * case.pitch..end * case.pitch])?,
            k: stream.clone_htod(&local_k)?,
            v: stream.clone_htod(&local_v)?,
            out: stream.alloc_zeros(length * width)?,
        };
        local_case.run(&mut local, &mut buffers)?;
        let output = stream.clone_dtoh(&buffers.out)?;
        let lse = stream.clone_dtoh(&local.lse)?;
        ensure!(
            output
                .iter()
                .all(|x| flash_decode_word(*x, fp16).is_finite())
                && lse.iter().all(|x| x.is_finite()),
            "RUNNER_FAIL serial disjoint-window reference nonfinite"
        );
        expected[first * width..end * width].copy_from_slice(&output);
        expected_lse[first * 32..end * 32].copy_from_slice(&lse);
        if uniform {
            let reference = uniform_reference(&local_case, &local_v, fp16);
            let actual: Vec<_> = output.iter().map(|x| flash_decode_word(*x, fp16)).collect();
            let (maximum, rms) = errors(&actual, &reference, false)?;
            let lse_error = lse
                .iter()
                .map(|&x| (f64::from(x) - (length as f64).ln()).abs())
                .fold(0f64, f64::max);
            let bound = &limits["limits"]["128-bidirectional"];
            let bad = maximum
                > bound["output_max"]
                    .as_f64()
                    .context("window output max bound")?
                || rms > bound["output_rms"].as_f64().context("window RMS bound")?
                || lse_error > bound["lse_max"].as_f64().context("window LSE bound")?;
            defects += usize::from(bad);
            println!(
                "BF16_WINDOWS_F64 tile={tile} rows={length} output_max={maximum:e} output_rms={rms:e} lse_max={lse_error:e} status={}",
                if bad { "DEFECT" } else { "PASS" }
            );
        }
    }
    let mut buffers = Buffers {
        q: stream.clone_htod(&q)?,
        k: stream.clone_htod(&k)?,
        v: stream.clone_htod(&v)?,
        out: stream.clone_htod(&vec![sentinel; rows * width + 8])?,
    };
    let mut grouped = case.binding(stream)?;
    grouped.lse = stream.clone_htod(&vec![-123.5f32; rows * 32 + 8])?;
    if lengths.len() > 1 {
        grouped.bind_bf16_windows(&offsets, false)?;
    }
    for graph in [false, true] {
        stream.memset_zeros(&mut buffers.out.slice_mut(..rows * width))?;
        stream.memset_zeros(&mut grouped.lse.slice_mut(..rows * 32))?;
        if graph {
            #[cfg(feature = "cuda")]
            {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                let launched = case.run(&mut grouped, &mut buffers);
                let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                launched?;
                captured?
                    .context("RUNNER_FAIL disjoint window graph empty")?
                    .launch()?;
            }
            #[cfg(feature = "rocm")]
            {
                let capture = stream.begin_capture()?;
                case.run(&mut grouped, &mut buffers)?;
                capture.finish()?.launch()?;
            }
        } else {
            case.run(&mut grouped, &mut buffers)?;
        }
        let output = stream.clone_dtoh(&buffers.out)?;
        let lse = stream.clone_dtoh(&grouped.lse)?;
        ensure!(
            output
                .iter()
                .all(|x| flash_decode_word(*x, fp16).is_finite())
                && lse.iter().all(|x| x.is_finite())
                && output[rows * width..]
                    .iter()
                    .all(|&x| x.to_bits() == sentinel.to_bits())
                && lse[rows * 32..].iter().all(|&x| x == -123.5),
            "RUNNER_FAIL disjoint window guard/nonfinite lengths={lengths:?} graph={graph}"
        );
        let output_bits = output[..rows * width]
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let lse_bits = lse[..rows * 32]
            .iter()
            .zip(&expected_lse)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        defects += usize::from(output_bits != 0 || lse_bits != 0);
        println!(
            "BF16_WINDOWS lengths={lengths:?} heads=32 d=64 graph={graph} uniform={uniform} output_bit_differences={output_bits} packed_lse_bit_differences={lse_bits} status={}",
            if output_bits == 0 && lse_bits == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
    }
    if lengths == [64, 64] {
        grouped.bind_bf16_windows(&[0, rows as u32], false)?;
        case.run(&mut grouped, &mut buffers)?;
        let wrong = stream.clone_dtoh(&buffers.out)?;
        let differences = wrong[..rows * width]
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(differences > 0, "RUNNER_FAIL merged-window control passed");
        println!(
            "BF16_WINDOWS_CONTROL merged_boundaries=1 output_bit_differences={differences} status=FAIL_AS_REQUIRED"
        );
    }
    Ok(defects)
}

fn bf16_disjoint_windows(stream: &Arc<CudaStream>, limits: &serde_json::Value) -> Result<usize> {
    let mut defects = 0;
    for lengths in [vec![64; 2], vec![1, 64, 65, 1797]] {
        defects += bf16_disjoint_window_cell(stream, &lengths, false, limits)?;
    }
    defects += bf16_disjoint_window_cell(stream, &[17, 19], true, limits)?;
    println!("BF16_WINDOWS_RESULT cases=3 modes=2 identity_bit_limit=0 defects={defects}");
    Ok(defects)
}

#[derive(Clone, serde::Deserialize)]
struct VideoWindowCell {
    lengths: Vec<usize>,
    tau: [f64; 3],
}

#[derive(Clone, serde::Deserialize)]
struct VideoFreeze {
    device: String,
    arch: String,
    precision: String,
    cases: std::collections::BTreeMap<String, VideoWindowCell>,
}

fn validate_video_freeze(
    frozen: &VideoFreeze,
    info: &crate::backend::setup::DeviceInfo,
) -> Result<bool> {
    let expected_arch = match &info.arch {
        crate::backend::setup::DeviceArchitecture::Cuda(sm) => format!("sm{sm}"),
        crate::backend::setup::DeviceArchitecture::Hip(gfx) => gfx.clone(),
        crate::backend::setup::DeviceArchitecture::Tpu(chip) => chip.clone(),
    };
    let fp16 = info.arch.fp16_stored_half();
    let expected_precision = if fp16 { "fp16" } else { "bf16" };
    ensure!(
        frozen.arch == expected_arch
            && frozen.device == info.name
            && frozen.precision == expected_precision,
        "uncalibrated video attention device"
    );
    Ok(fp16)
}

fn video_window_cell(
    stream: &Arc<CudaStream>,
    path: &std::path::Path,
    name: &str,
    cell: &VideoWindowCell,
    fp16: bool,
) -> Result<usize> {
    let rows = cell.lengths.iter().sum::<usize>();
    let width = 32 * 64;
    let bytes = std::fs::read(path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let want_dtype = if fp16 {
        safetensors::Dtype::F16
    } else {
        safetensors::Dtype::BF16
    };
    let input = |key, head_major| -> Result<_> {
        let t = tensors.tensor(key)?;
        ensure!(
            t.dtype() == want_dtype && t.shape() == [rows, 32, 64],
            "invalid video window operand {key}"
        );
        let mut data = vec![bf16::ZERO; rows * width];
        for (i, chunk) in t.data().as_chunks::<2>().0.iter().enumerate() {
            let word = bf16::from_le_bytes(*chunk);
            ensure!(
                flash_decode_word(word, fp16).is_finite(),
                "nonfinite video window operand {key}"
            );
            let target = if head_major {
                ((i / 64 % 32) * rows + i / width) * 64 + i % 64
            } else {
                i
            };
            data[target] = word;
        }
        stream
            .clone_htod(&data)
            .with_context(|| format!("upload video window operand {key}"))
    };
    let sentinel = sm75_encode(fp16, -123.5);
    let mut buffers = Buffers {
        q: input("q", false)?,
        k: input("k", true)?,
        v: input("v", true)?,
        out: stream.clone_htod(&vec![sentinel; rows * width + 8])?,
    };
    let expected = reference_f64(&tensors, "o")?;
    let reference_lse = reference_f64(&tensors, "lse")?;
    ensure!(
        expected.len() == rows * width
            && reference_lse.len() == rows * 32
            && cell.tau.iter().all(|v| v.is_finite() && *v >= 1e-6),
        "invalid D64 reference"
    );
    let case = Case {
        name: name.to_owned(),
        d: 64,
        hq: 32,
        hkv: 32,
        mode: "bidirectional".into(),
        seed: 47,
        rows,
        start: 0,
        keys: rows,
        extent: 0,
        capacity: rows,
        pitch: width,
        scale: Some(0.125),
    };
    let mut op = case.binding(stream)?;
    op.lse = stream.clone_htod(&vec![-123.5f32; rows * 32 + 8])?;
    let mut offsets = vec![0u32];
    for &length in &cell.lengths {
        offsets.push(
            offsets
                .last()
                .unwrap()
                .checked_add(length.try_into()?)
                .context("video window offset overflow")?,
        );
    }
    op.bind_bf16_windows(&offsets, true)?;
    let mut eager: Option<(Vec<bf16>, Vec<f32>)> = None;
    let mut defects = 0;
    for graph in [false, true] {
        stream.memset_zeros(&mut buffers.out.slice_mut(..rows * width))?;
        stream.memset_zeros(&mut op.lse.slice_mut(..rows * 32))?;
        if graph {
            #[cfg(feature = "cuda")]
            {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                let result = case.run(&mut op, &mut buffers);
                let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                result?;
                captured?.context("D64 video graph empty")?.launch()?;
            }
            #[cfg(feature = "rocm")]
            {
                let capture = stream.begin_capture()?;
                case.run(&mut op, &mut buffers)?;
                capture.finish()?.launch()?;
            }
        } else {
            case.run(&mut op, &mut buffers)?;
        }
        let o = stream.clone_dtoh(&buffers.out)?;
        let l = stream.clone_dtoh(&op.lse)?;
        ensure!(
            o[..rows * width]
                .iter()
                .all(|v| flash_decode_word(*v, fp16).is_finite())
                && l[..rows * 32].iter().all(|v| v.is_finite())
                && o[rows * width..]
                    .iter()
                    .all(|v| v.to_bits() == sentinel.to_bits())
                && l[rows * 32..].iter().all(|v| *v == -123.5),
            "video attention guard overwritten"
        );
        let values = o[..rows * width]
            .iter()
            .map(|v| flash_decode_word(*v, fp16))
            .collect::<Vec<_>>();
        let (absolute, rms) = errors(&values, &expected, false)?;
        let (lse, _) = errors(
            &l[..rows * 32]
                .iter()
                .map(|v| f64::from(*v))
                .collect::<Vec<_>>(),
            &reference_lse,
            false,
        )?;
        let issue = absolute > cell.tau[0] || rms > cell.tau[1] || lse > cell.tau[2];
        defects += usize::from(issue);
        println!(
            "VIDEO_D64 {name} graph={graph} max={absolute} rms={rms} lse={lse} tau={:?} defect={issue}",
            cell.tau
        );
        if let Some((prior_o, prior_l)) = eager.take() {
            ensure!(
                o.iter()
                    .zip(prior_o)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                    && l.iter()
                        .zip(prior_l)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "graph/eager differed {name}"
            );
        } else {
            eager = Some((o, l));
        }
    }
    if name == "boundary" {
        op.bind_bf16_windows(&[0, rows.try_into()?], true)?;
        case.run(&mut op, &mut buffers)?;
        let wrong = stream.clone_dtoh(&buffers.out)?;
        let (bad, rms) = errors(
            &wrong[..rows * width]
                .iter()
                .map(|v| flash_decode_word(*v, fp16))
                .collect::<Vec<_>>(),
            &expected,
            false,
        )?;
        ensure!(
            bad > cell.tau[0] || rms > cell.tau[1],
            "merged-window mutant escaped"
        );
        println!("VIDEO_D64_CONTROL merged_window max={bad} rms={rms} detected=true");
    }
    Ok(defects)
}

#[test]
#[ignore = "GPU lease and publisher-calibrated D64 fixtures"]
fn video_d64_windows_matches_publisher_floor() -> Result<()> {
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window missing"
    );
    let root = std::path::PathBuf::from(std::env::var("FF_DENSE_REFERENCE")?);
    let frozen: VideoFreeze = serde_json::from_slice(&std::fs::read(root.join("freeze.json"))?)?;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let info = crate::backend::gpu::device_info(&ctx)?;
    let fp16 = validate_video_freeze(&frozen, &info)?;
    let mut wrong_device = frozen.clone();
    wrong_device.device.push_str("-mismatch");
    ensure!(
        validate_video_freeze(&wrong_device, &info).is_err(),
        "video attention wrong-device control escaped"
    );
    let mut wrong_arch = frozen.clone();
    wrong_arch.arch = "uncalibrated-arch".into();
    ensure!(
        validate_video_freeze(&wrong_arch, &info).is_err(),
        "video attention wrong-arch control escaped"
    );
    let mut wrong_precision = frozen.clone();
    wrong_precision.precision = if fp16 { "bf16" } else { "fp16" }.into();
    ensure!(
        validate_video_freeze(&wrong_precision, &info).is_err(),
        "video attention wrong-precision control escaped"
    );
    println!(
        "VIDEO_D64_DEVICE_CONTROL wrong_device=rejected wrong_arch=rejected wrong_precision=rejected"
    );
    for family in ["minimax", "hyperflow"] {
        for block in [0, 35] {
            for batch in [1, 3, 14] {
                let name = format!("{family}-block{block}-b{batch}");
                let cell = frozen.cases.get(&name).with_context(|| name.clone())?;
                ensure!(
                    cell.lengths == vec![1797; batch],
                    "invalid lengths in {name}"
                );
            }
        }
    }
    for (name, lengths) in [
        ("mixed", &[1, 64, 65, 72, 73, 1797][..]),
        ("uniform", &[17, 19]),
        ("boundary", &[64, 64]),
    ] {
        ensure!(
            frozen.cases.get(name).is_some_and(|c| c.lengths == lengths),
            "missing or invalid {name}"
        );
    }
    #[cfg(feature = "cuda")]
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let mut defects = 0;
    for (name, cell) in &frozen.cases {
        defects += video_window_cell(
            &stream,
            &root.join(format!("{name}.safetensors")),
            name,
            cell,
            fp16,
        )?;
    }
    ensure!(defects == 0, "VIDEO_D64 defects={defects}");
    println!(
        "PASS VIDEO_D64 device={:?} precision={} cells={} eager_and_graph=true defects=0",
        info.name,
        if fp16 { "fp16" } else { "bf16" },
        frozen.cases.len()
    );
    Ok(())
}

#[test]
#[ignore = "GPU lease and independent attention reference fixtures"]
fn native_prefill_reference_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_DENSE_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window missing"
    );
    let root = std::path::PathBuf::from(std::env::var("FF_DENSE_REFERENCE")?);
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(root.join("cases.json"))?)?;
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/fixtures/attention_reference.json"
    ))?;
    ensure!(!cases.is_empty(), "attention fixtures empty");
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    // SAFETY: every allocation, launch and copy uses the single test stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let mut defects = mask_controls(&stream, &limits)?;
    defects += bf16_disjoint_windows(&stream, &limits)?;
    for case in &cases {
        let family = if let Some(scale) = case.scale {
            if case.d == 256 && scale == 0.0625 {
                "e256-legacy".to_string()
            } else {
                format!("e{}-unit", case.d)
            }
        } else {
            format!("{}-{}", case.d, case.mode)
        };
        let bound = &limits["limits"][family];
        defects += cell(&stream, case, &root, bound, false)?;
        #[cfg(feature = "cuda")]
        {
            if case.d == 128
                && case.mode == "bidirectional"
                && case.scale.is_none()
                && crate::backend::gpu::cubin::capability(&ctx)? >= 75
            {
                defects += cell(&stream, case, &root, bound, true)?;
            }
        }
        #[cfg(feature = "rocm")]
        {
            if case.d == 128 && case.mode == "bidirectional" && case.scale.is_none() {
                defects += cell(&stream, case, &root, bound, true)?;
            }
        }
    }
    println!(
        "FFA_HIP_RESULT cells={} defects={defects} frozen_limits=true",
        cases.len()
    );
    ensure!(defects == 0, "native prefill attention DEFECT");
    Ok(())
}

#[cfg(feature = "rocm")]
fn video_window_errors(
    stream: &Arc<CudaStream>,
    lengths: &[usize],
    limits: &serde_json::Value,
) -> Result<usize> {
    let rows = lengths.iter().sum();
    let width = 32 * 64;
    let case = Case {
        name: "video-window".into(),
        d: 64,
        hq: 32,
        hkv: 32,
        mode: "bidirectional".into(),
        seed: 47,
        rows,
        start: 0,
        keys: rows,
        extent: 0,
        capacity: rows,
        pitch: if lengths.len() == 28 {
            width
        } else {
            width + 8
        },
        scale: Some(0.125),
    };
    let mut buffers = case.buffers(stream)?;
    let q = stream.clone_dtoh(&buffers.q)?;
    let k = stream.clone_dtoh(&buffers.k)?;
    let v = stream.clone_dtoh(&buffers.v)?;
    let mut offsets = vec![0u32];
    let mut samples = Vec::new();
    let mut expected = Vec::new();
    let mut expected_lse = Vec::new();
    for &length in lengths {
        let first = *offsets.last().context("missing window start")? as usize;
        offsets.push((first + length).try_into()?);
        for row in 0..length {
            if length > 128 && ![0, 127, 128, 1791, 1792, length - 1].contains(&row) {
                continue;
            }
            samples.push((first + row, first * 32 + row, length));
            let (o, l) = flash_f64_oracle(
                &FlashOracle {
                    q: &q[(first + row) * case.pitch..],
                    k: &k[first * 64..],
                    v: &v[first * 64..],
                    rows: 1,
                    keys: length,
                    capacity: rows,
                    q_pitch: case.pitch,
                    hq: 32,
                    hkv: 32,
                    d: 64,
                    scale: 0.125,
                    fp16: false,
                },
                |_, _| true,
            );
            expected.extend(o);
            expected_lse.extend(l);
        }
    }
    let bound = &limits["limits"]["128-bidirectional"];
    let bounds = [
        bound["output_max"].as_f64().context("output_max")?,
        bound["output_rms"].as_f64().context("output_rms")?,
        bound["lse_max"].as_f64().context("lse_max")?,
        limits["limits"]["e256-unit"]["lse_max"]
            .as_f64()
            .context("lse_abs")?,
    ];
    let mut defects = 0;
    let mut prior = [0.0; 4];
    for video in [false, true] {
        let mut op = case.binding(stream)?;
        op.bind_bf16_windows(&offsets, video)?;
        let symbol = op.windows.as_ref().context("missing windows")?.symbol;
        ensure!(symbol == if video { VAE_D64_WMMA } else { VAE_D64_WINDOWS });
        let mut eager = None;
        for graph in [false, true] {
            buffers.out = stream.clone_htod(&vec![bf16::NAN; rows * width + 8])?;
            op.lse = stream.clone_htod(&vec![f32::NAN; rows * 32 + 8])?;
            if graph {
                let capture = stream.begin_capture()?;
                case.run(&mut op, &mut buffers)?;
                capture.finish()?.launch()?;
            } else {
                case.run(&mut op, &mut buffers)?;
            }
            let o = stream.clone_dtoh(&buffers.out)?;
            let l = stream.clone_dtoh(&op.lse)?;
            ensure!(
                o[..rows * width].iter().all(|x| x.is_finite())
                    && l[..rows * 32].iter().all(|x| x.is_finite())
                    && o[rows * width..]
                        .iter()
                        .all(|x| x.to_bits() == bf16::NAN.to_bits())
                    && l[rows * 32..]
                        .iter()
                        .all(|x| x.to_bits() == f32::NAN.to_bits()),
                "RUNNER_FAIL video window nonfinite or guard"
            );
            if graph {
                let (old_o, old_l): (Vec<bf16>, Vec<f32>) =
                    eager.take().context("missing eager")?;
                ensure!(
                    o.iter().zip(old_o).all(|(a, b)| a.to_bits() == b.to_bits())
                        && l.iter().zip(old_l).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "video graph mismatch"
                );
                continue;
            }
            let mut output = Vec::new();
            let mut lse = Vec::new();
            for &(r, base, stride) in &samples {
                output.extend(o[r * width..(r + 1) * width].iter().map(|x| x.to_f64()));
                lse.extend((0..32).map(|h| f64::from(l[base + h * stride])));
            }
            let (max, rms) = errors(&output, &expected, false)?;
            let err = [
                max,
                rms,
                errors(&lse, &expected_lse, true)?.0,
                errors(&lse, &expected_lse, false)?.0,
            ];
            let bad = (0..4).any(|i| err[i] > bounds[i] || (video && err[i] > 2.0 * prior[i]));
            println!(
                "VIDEO_WINDOW symbol={symbol} lengths={lengths:?} rows={} metrics={err:?} bounds={bounds:?} defect={bad}",
                samples.len()
            );
            defects += usize::from(bad);
            prior = err;
            eager = Some((o, l));
        }
        if video && lengths == [64, 64] {
            op.bind_bf16_windows(&[0, 128], true)?;
            case.run(&mut op, &mut buffers)?;
            let wrong = stream.clone_dtoh(&buffers.out)?;
            let (max, _) = errors(
                &wrong[..rows * width]
                    .iter()
                    .map(|x| x.to_f64())
                    .collect::<Vec<_>>(),
                &expected,
                false,
            )?;
            ensure!(max > bounds[0], "RUNNER_FAIL merged video window escaped");
            println!("VIDEO_WINDOW_CONTROL merged_max={max} detected=true");
        }
    }
    Ok(defects)
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "authorized HIP window; Flash D128 (64,8)/(56,56), D64 and disjoint windows"]
fn rocm_flash_attention_gpu() -> Result<()> {
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/fixtures/attention_reference.json"
    ))?;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let stream = ctx.new_stream()?;
    let mut defects = bf16_disjoint_windows(&stream, &limits)?;
    for lengths in [
        vec![64, 64],
        vec![17, 19],
        vec![1, 64, 65, 72, 73, 1797],
        vec![1797; 28],
    ] {
        defects += video_window_errors(&stream, &lengths, &limits)?;
    }
    let cases = [
        (
            "d128-gqa64-8-causal",
            128,
            64,
            8,
            "causal",
            17,
            15,
            32,
            None,
            "128-causal",
            false,
        ),
        (
            "d128-gqa64-8-bidir",
            128,
            64,
            8,
            "bidirectional",
            33,
            0,
            33,
            None,
            "128-bidirectional",
            false,
        ),
        (
            "d128-mha56-causal",
            128,
            56,
            56,
            "causal",
            17,
            15,
            32,
            None,
            "128-causal",
            false,
        ),
        (
            "d128-mha56-bidir",
            128,
            56,
            56,
            "bidirectional",
            33,
            0,
            33,
            None,
            "128-bidirectional",
            false,
        ),
        (
            "d128-mha56-bidir-single-pv-17",
            128,
            56,
            56,
            "bidirectional",
            17,
            0,
            17,
            None,
            "128-bidirectional",
            true,
        ),
        (
            "d128-mha56-bidir-single-pv-129",
            128,
            56,
            56,
            "bidirectional",
            129,
            0,
            129,
            None,
            "128-bidirectional",
            true,
        ),
        (
            "d128-mha56-bidir-single-pv-xattn",
            128,
            56,
            56,
            "bidirectional",
            137,
            0,
            311,
            None,
            "128-bidirectional",
            true,
        ),
        (
            "d128-mha56-bidir-single-pv-257",
            128,
            56,
            56,
            "bidirectional",
            257,
            0,
            257,
            None,
            "128-bidirectional",
            true,
        ),
        (
            "d64-mha32-bidir-129",
            64,
            32,
            32,
            "bidirectional",
            17,
            0,
            129,
            Some(0.125f32),
            "128-bidirectional",
            false,
        ),
        (
            "d256-bidir-scale1",
            256,
            16,
            8,
            "bidirectional",
            17,
            0,
            33,
            Some(1.0f32),
            "e256-unit",
            false,
        ),
        (
            "d256-causal-scale1",
            256,
            16,
            8,
            "causal",
            17,
            15,
            32,
            Some(1.0f32),
            "e256-unit",
            false,
        ),
        (
            "d256-causal-73",
            256,
            8,
            2,
            "causal",
            73,
            17,
            90,
            None,
            "256-causal",
            false,
        ),
        (
            "d256-bidir-73",
            256,
            8,
            2,
            "bidirectional",
            73,
            0,
            137,
            None,
            "256-bidirectional",
            false,
        ),
        (
            "d256-scored-73",
            256,
            8,
            2,
            "causal",
            73,
            17,
            90,
            Some(0.1f32),
            "e256-unit",
            false,
        ),
        (
            "d256-bidir-scored-73",
            256,
            8,
            2,
            "bidirectional",
            73,
            0,
            137,
            Some(0.1f32),
            "e256-unit",
            false,
        ),
        (
            "d256-window-73",
            256,
            8,
            2,
            "window",
            73,
            17,
            90,
            Some(0.1f32),
            "e256-unit",
            false,
        ),
        (
            "d256-symmetric-73",
            256,
            8,
            2,
            "symmetric",
            73,
            0,
            137,
            Some(0.1f32),
            "e256-unit",
            false,
        ),
        (
            "d512-causal-73",
            512,
            8,
            2,
            "causal",
            73,
            17,
            90,
            Some(0.044194174f32),
            "e512-unit",
            false,
        ),
        (
            "d512-bidir-73",
            512,
            8,
            2,
            "bidirectional",
            73,
            0,
            137,
            Some(0.044194174f32),
            "e512-unit",
            false,
        ),
    ];
    for (name, d, hq, hkv, mode, rows, start, keys, scale, family, single_pv) in cases {
        let capacity = keys + 16;
        let extent = if matches!(mode, "window" | "symmetric") {
            31
        } else {
            0
        };
        let case = Case {
            name: name.into(),
            d,
            hq,
            hkv,
            mode: mode.into(),
            seed: 47,
            rows,
            start,
            keys,
            extent,
            capacity,
            pitch: hq * d + 64,
            scale,
        };
        let mut buffers = case.buffers(&stream)?;
        let mut op = case.binding(&stream)?;
        if single_pv {
            op = op.with_full_single_probability()?;
        }
        case.run(&mut op, &mut buffers)?;
        let eager = stream.clone_dtoh(&buffers.out)?;
        let capture = stream.begin_capture()?;
        case.run(&mut op, &mut buffers)?;
        capture.finish()?.launch()?;
        let graph = stream.clone_dtoh(&buffers.out)?;
        ensure!(
            eager
                .iter()
                .zip(&graph)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT graph/eager mismatch for {name}"
        );
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let k_host = stream.clone_dtoh(&buffers.k)?;
        let v_host = stream.clone_dtoh(&buffers.v)?;
        let lse_host = stream.clone_dtoh(&op.lse)?;
        let (ref_out, ref_lse) = case_f64_oracle(&case, &q_host, &k_host, &v_host, false);
        let actual: Vec<f64> = eager[..rows * hq * d].iter().map(|v| v.to_f64()).collect();
        let lse_ref = &lse_host;
        let actual_lse: Vec<f64> = (0..rows)
            .flat_map(|r| (0..hq).map(move |h| f64::from(lse_ref[h * rows + r])))
            .collect::<Vec<_>>();
        let (out_max, out_rms) = errors(&actual, &ref_out, scale.is_none())?;
        let (lse_max, _) = errors(&actual_lse, &ref_lse, true)?;
        let (lse_abs, _) = errors(&actual_lse, &ref_lse, false)?;
        let bound = &limits["limits"][family];
        let max_lim = bound["output_max"].as_f64().context("output_max")?;
        let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
        let lse_lim = bound["lse_max"].as_f64().context("lse_max")?;
        let lse_abs_lim = limits["limits"]["e256-unit"]["lse_max"]
            .as_f64()
            .context("e256-unit lse_max")?;
        let bad = out_max > max_lim
            || out_rms > rms_lim
            || lse_max > lse_lim
            || ((scale.is_some() || single_pv) && lse_abs > lse_abs_lim);
        defects += usize::from(bad);
        println!(
            "HIP_FLASH name={name} d={d} hq={hq} hkv={hkv} mode={mode} rows={rows} keys={keys} start={start} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} lse_abs={lse_abs:e} status={}",
            if bad { "DEFECT" } else { "PASS" }
        );
        // Negative control: permute V heads and confirm error exceeds the frozen tolerance.
        let mut wrong_v = v_host.clone();
        wrong_v.rotate_left(capacity * d);
        stream.memcpy_htod(&wrong_v, &mut buffers.v)?;
        case.run(&mut op, &mut buffers)?;
        let wrong_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?[..rows * hq * d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (wrong_err, _) = errors(&wrong_actual, &ref_out, scale.is_none())?;
        ensure!(
            wrong_err > max_lim,
            "RUNNER_FAIL head-permutation control did not fail for {name}: err={wrong_err:e}"
        );
        if (single_pv || matches!(d, 256 | 512)) && matches!(rows, 73 | 129 | 137 | 257) {
            let mut shifted_q = q_host.clone();
            for r in 0..rows {
                let src = (r + 64) % rows;
                shifted_q[r * case.pitch..(r + 1) * case.pitch]
                    .copy_from_slice(&q_host[src * case.pitch..(src + 1) * case.pitch]);
            }
            stream.memcpy_htod(&v_host, &mut buffers.v)?;
            stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
            case.run(&mut op, &mut buffers)?;
            let wrong_q_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?[..rows * hq * d]
                .iter()
                .map(|v| v.to_f64())
                .collect();
            let (wq_max, wq_rms) = errors(&wrong_q_actual, &ref_out, scale.is_none())?;
            let detected = wq_max > max_lim || wq_rms > rms_lim;
            ensure!(
                detected,
                "RUNNER_FAIL single-probability Q-row control did not fail for {name}"
            );
            println!(
                "FFA_SINGLE_PV_CONTROL name={name} max={wq_max:e} rms={wq_rms:e} detected={detected}"
            );
        }
        if d == 128 && !single_pv {
            defects += mask_control(&stream, &case, &limits)?;
        }
    }
    defects += rocm_single_pv_large_shapes(&stream, &limits)?;
    ensure!(defects == 0, "ROCm Flash attention DEFECT count={defects}");
    println!(
        "PASS HIP_FLASH cells={} large_cells=2 disjoint_windows=3 defects=0",
        cases.len()
    );
    Ok(())
}

#[cfg(feature = "rocm")]
fn rocm_single_pv_large_shapes(
    stream: &Arc<CudaStream>,
    limits: &serde_json::Value,
) -> Result<usize> {
    let bound = &limits["limits"]["128-bidirectional"];
    let max_lim = bound["output_max"].as_f64().context("output_max")?;
    let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
    let lse_lim = bound["lse_max"].as_f64().context("lse_max")?;
    let lse_abs_lim = limits["limits"]["e256-unit"]["lse_max"]
        .as_f64()
        .context("e256-unit lse_max")?;
    let mut defects = 0usize;
    let scale = f64::from(std::f32::consts::FRAC_1_SQRT_2 / 8.0);
    for (shape_idx, n) in [4103usize, 7189].into_iter().enumerate() {
        let case = Case {
            name: format!("d128-mha56-bidir-single-pv-{n}"),
            d: 128,
            hq: 56,
            hkv: 56,
            mode: "bidirectional".into(),
            seed: 11,
            rows: n,
            start: 0,
            keys: n,
            extent: 0,
            capacity: n,
            pitch: 56 * 128,
            scale: None,
        };
        let mut buffers = case.buffers(stream)?;
        let mut op = case.binding(stream)?.with_full_single_probability()?;
        case.run(&mut op, &mut buffers)?;
        let eager = stream.clone_dtoh(&buffers.out)?;
        let capture = stream.begin_capture()?;
        case.run(&mut op, &mut buffers)?;
        capture.finish()?.launch()?;
        let graph = stream.clone_dtoh(&buffers.out)?;
        ensure!(
            eager
                .iter()
                .zip(&graph)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT graph/eager mismatch for {}",
            case.name
        );
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let k_host = stream.clone_dtoh(&buffers.k)?;
        let v_host = stream.clone_dtoh(&buffers.v)?;
        let lse_host = stream.clone_dtoh(&op.lse)?;
        let sample_rows = [0usize, 63, 64, 127, 128, n / 2, n - 2, n - 1];
        let sample_out = |out: &[bf16]| -> Vec<f64> {
            sample_rows
                .iter()
                .flat_map(|&row| {
                    out[row * 56 * 128..(row + 1) * 56 * 128]
                        .iter()
                        .map(|v| v.to_f64())
                })
                .collect()
        };
        let mut ref_out = Vec::with_capacity(sample_rows.len() * 56 * 128);
        let mut ref_lse = Vec::with_capacity(sample_rows.len() * 56);
        let actual = sample_out(&eager);
        let mut actual_lse = Vec::with_capacity(sample_rows.len() * 56);
        for &row in &sample_rows {
            let (mut r_out, mut r_lse) = flash_f64_oracle(
                &FlashOracle {
                    q: &q_host[row * case.pitch..],
                    k: &k_host,
                    v: &v_host,
                    rows: 1,
                    keys: n,
                    capacity: n,
                    q_pitch: case.pitch,
                    hq: 56,
                    hkv: 56,
                    d: 128,
                    scale,
                    fp16: false,
                },
                |_, _| true,
            );
            ref_out.append(&mut r_out);
            ref_lse.append(&mut r_lse);
            actual_lse.extend((0..56).map(|h| f64::from(lse_host[h * n + row])));
        }
        let (out_max, out_rms) = errors(&actual, &ref_out, true)?;
        let (lse_max, _) = errors(&actual_lse, &ref_lse, true)?;
        let (lse_abs, _) = errors(&actual_lse, &ref_lse, false)?;
        let bad =
            out_max > max_lim || out_rms > rms_lim || lse_max > lse_lim || lse_abs > lse_abs_lim;
        defects += usize::from(bad);
        println!(
            "HIP_FLASH_LARGE name={} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} lse_abs={lse_abs:e} status={}",
            case.name,
            if bad { "DEFECT" } else { "PASS" }
        );
        if shape_idx == 0 {
            let causal = Case {
                mode: "causal".into(),
                ..case.clone()
            };
            let mut causal_op = causal.binding(stream)?;
            causal.run(&mut causal_op, &mut buffers)?;
            let causal_actual = sample_out(&stream.clone_dtoh(&buffers.out)?);
            let (causal_err, _) = errors(&causal_actual, &ref_out, true)?;
            ensure!(
                causal_err > max_lim,
                "RUNNER_FAIL causal mutant on {} escaped: err={causal_err:e}",
                case.name
            );
            let mut shifted_q = q_host.clone();
            for r in 0..n {
                let src = (r + 64) % n;
                shifted_q[r * case.pitch..(r + 1) * case.pitch]
                    .copy_from_slice(&q_host[src * case.pitch..(src + 1) * case.pitch]);
            }
            stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
            case.run(&mut op, &mut buffers)?;
            let shifted_actual = sample_out(&stream.clone_dtoh(&buffers.out)?);
            let (shift_err, _) = errors(&shifted_actual, &ref_out, true)?;
            ensure!(
                shift_err > max_lim,
                "RUNNER_FAIL Q-shift control on {} escaped: err={shift_err:e}",
                case.name
            );
            println!(
                "HIP_FLASH_LARGE_CONTROL name={} causal_err={causal_err:e} shift_q_err={shift_err:e}",
                case.name
            );
        }
    }
    Ok(defects)
}

#[test]
fn rocm_single_pv_probe_derives_64_or_errors_without_fallback() -> Result<()> {
    use crate::backend::gpu::KernelResources;
    use crate::backend::setup::{DeviceArchitecture, DeviceInfo};
    let name = "attention_prefill_d128_bidirectional_single_pv";
    let info = DeviceInfo {
        name: "gfx1151".into(),
        arch: DeviceArchitecture::Hip("gfx1151".into()),
        sms: 40,
        l2_bytes: 4 * 1024 * 1024,
        warp: 32,
        max_threads: 1024,
        shared_bytes: 65_536,
        sm_shared_bytes: 65_536,
        cooperative: true,
        optin_shared_bytes: 65_536,
        clock_khz: 2_900_000,
        memory_bytes_per_second: 256e9,
    };
    let res = |local_bytes, registers, static_shared_bytes, resident_blocks| KernelResources {
        registers,
        local_bytes,
        static_shared_bytes,
        dynamic_shared_bytes: 0,
        max_threads_per_block: 1024,
        resident_blocks,
    };
    assert_eq!(
        probe_rocm_single_pv_tile(name, &info, res(0, 253, 32_768, 2), 1)?,
        64
    );
    assert_eq!(
        probe_rocm_single_pv_tile(name, &info, res(0, 205, 32_768, 2), 1)?,
        64
    );
    for (local, regs, shared, resident, prev) in [
        (4, 253, 32_768, 2, 1),
        (0, 257, 32_768, 2, 1),
        (0, 253, 36_864, 2, 1),
        (0, 253, 32_768, 1, 1),
        (0, 253, 32_768, 2, 3),
    ] {
        let err = probe_rocm_single_pv_tile(name, &info, res(local, regs, shared, resident), prev)
            .unwrap_err()
            .to_string();
        assert!(err.contains(name), "error must name {name}: {err}");
    }
    Ok(())
}

#[cfg(feature = "rocm")]
fn rocm_llvm_tool(tool: &str) -> std::path::PathBuf {
    for var in ["HIP_HOME", "ROCM_PATH"] {
        if let Some(home) = std::env::var_os(var) {
            for rel in [
                format!("lib/llvm/bin/{tool}"),
                format!("llvm/bin/{tool}"),
                format!("bin/{tool}"),
            ] {
                let candidate = std::path::Path::new(&home).join(rel);
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let direct = dir.join(tool);
            if direct.is_file() {
                return direct;
            }
            if let Some(parent) = dir.parent() {
                for rel in [format!("lib/llvm/bin/{tool}"), format!("llvm/bin/{tool}")] {
                    let llvm = parent.join(rel);
                    if llvm.is_file() {
                        return llvm;
                    }
                }
            }
        }
    }
    std::path::PathBuf::from(tool)
}

#[cfg(feature = "rocm")]
fn rocm_note_field(block: &str, key: &str) -> Result<u32> {
    block
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix(key)
                .and_then(|rest| rest.trim().parse().ok())
        })
        .with_context(|| format!("missing {key} in ELF notes"))
}

#[cfg(feature = "rocm")]
fn check_rocm_gfx11_arches(
    arches: &[&str],
    mut check: impl FnMut(&str) -> Result<()>,
) -> Result<usize> {
    let gfx11: Vec<&str> = arches
        .iter()
        .copied()
        .filter(|arch| arch.starts_with("gfx11"))
        .collect();
    if gfx11.is_empty() {
        println!(
            "ATTN_SINGLE_PV_ISA skipped: no gfx11 code object in built ROCm arches {arches:?}"
        );
        return Ok(0);
    }
    for arch in &gfx11 {
        check(arch)?;
    }
    Ok(gfx11.len())
}

#[cfg(feature = "rocm")]
#[test]
fn attention_rocm_hsaco_is_wmma_and_spill_free() -> Result<()> {
    assert_eq!(
        check_rocm_gfx11_arches(&["gfx1200"], |arch| {
            anyhow::bail!("unexpected non-gfx11 check for {arch}")
        })?,
        0
    );
    let mut visited = Vec::new();
    assert_eq!(
        check_rocm_gfx11_arches(&["gfx1200", "gfx1100", "gfx1151"], |arch| {
            visited.push(arch.to_string());
            Ok(())
        })?,
        2
    );
    assert_eq!(visited, ["gfx1100", "gfx1151"]);

    let name = "attention_prefill_d128_bidirectional_single_pv";
    check_rocm_gfx11_arches(crate::backend::gpu::cubin::rocm_arches(), |arch| {
        let dir = crate::test_support::TempDir::new("attn-isa")?;
        let bytes = crate::backend::gpu::cubin::rocm_bytes("attention", arch)
            .with_context(|| format!("attention hsaco {arch}"))?;
        let hsaco = dir.join(format!("{arch}.hsaco"));
        let elf = dir.join(format!("{arch}.elf"));
        std::fs::write(&hsaco, bytes).context("write attention hsaco")?;
        let unbundle = std::process::Command::new(rocm_llvm_tool("clang-offload-bundler"))
            .arg("--type=o")
            .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
            .arg(format!("--input={}", hsaco.display()))
            .arg(format!("--output={}", elf.display()))
            .arg("--unbundle")
            .output()
            .context("clang-offload-bundler")?;
        ensure!(
            unbundle.status.success(),
            "clang-offload-bundler {arch} failed: {}",
            String::from_utf8_lossy(&unbundle.stderr)
        );
        let disasm = std::process::Command::new(rocm_llvm_tool("llvm-objdump"))
            .arg("-d")
            .arg(format!("--mcpu={arch}"))
            .arg(&elf)
            .output()
            .context("llvm-objdump")?;
        let notes = std::process::Command::new(rocm_llvm_tool("llvm-readelf"))
            .arg("--notes")
            .arg(&elf)
            .output()
            .context("llvm-readelf")?;
        ensure!(
            disasm.status.success() && notes.status.success(),
            "llvm-objdump/llvm-readelf {arch} failed"
        );
        let disasm_text = String::from_utf8_lossy(&disasm.stdout);
        let notes_text = String::from_utf8_lossy(&notes.stdout);
        let inspect = |kname: &str| -> Result<(&str, u32, u32, u32, u32, usize)> {
            let marker = format!("<{kname}>:\n");
            let start = disasm_text
                .find(&marker)
                .with_context(|| format!("{arch} {kname} missing from llvm-objdump"))?
                + marker.len();
            let rest = &disasm_text[start..];
            let end = rest
                .lines()
                .scan(0usize, |offset, line| {
                    let pos = *offset;
                    *offset += line.len() + 1;
                    Some((pos, line))
                })
                .find(|(_, line)| line.ends_with(">:") && line.contains('<'))
                .map(|(pos, _)| pos)
                .unwrap_or(rest.len());
            let body = &rest[..end];
            let block = notes_text
                .split("\n  - .")
                .find(|chunk| {
                    chunk.lines().any(|line| {
                        line.trim().strip_prefix(".name:").map(str::trim) == Some(kname)
                    })
                })
                .with_context(|| format!("{arch} {kname} missing from llvm-readelf --notes"))?;
            let scratch =
                body.matches("scratch_load").count() + body.matches("scratch_store").count();
            Ok((
                body,
                rocm_note_field(block, ".vgpr_count:")?,
                rocm_note_field(block, ".private_segment_fixed_size:")?,
                rocm_note_field(block, ".vgpr_spill_count:")?,
                rocm_note_field(block, ".group_segment_fixed_size:")?,
                scratch,
            ))
        };
        let (body, vgprs, priv_bytes, spills, lds, scratch) = inspect(name)?;
        // On gfx1151, probe_rocm_single_pv_tile requires at least two resident workgroups.
        let vgpr_limit = if arch == "gfx1151" { 256 } else { 216 };
        let wmma = body.matches("v_wmma_f32_16x16x16_bf16").count();
        let ds_ld128 = body.matches("ds_load_b128").count();
        let ds_st128 = body.matches("ds_store_b128").count();
        let barriers = body.matches("s_barrier").count();
        let ds_u16 = body.matches("ds_load_u16").count() + body.matches("ds_store_u16").count();
        let ds_bperm = body.matches("ds_bpermute").count();
        let v_exp = body.matches("v_exp_f32").count();
        println!(
            "ATTN_SINGLE_PV_ISA {arch} WMMA={wmma} DS_LD128={ds_ld128} DS_ST128={ds_st128} BAR={barriers} DS_U16={ds_u16} DS_BPERM={ds_bperm} V_EXP={v_exp} LDS={lds} VGPR={vgprs} SPILL={spills} PRIV={priv_bytes} SCRATCH={scratch}"
        );
        ensure!(
            wmma >= 10
                && ds_ld128 >= 24
                && ds_st128 >= 24
                && (5..=12).contains(&barriers)
                && ds_u16 == 0
                && ds_bperm <= 64
                && lds <= 32_768
                && (1..=vgpr_limit).contains(&vgprs)
                && spills == 0
                && priv_bytes == 0
                && scratch == 0,
            "{arch} {name} failed ISA invariants: WMMA={wmma} DS_LD128={ds_ld128} DS_ST128={ds_st128} BAR={barriers} DS_U16={ds_u16} DS_BPERM={ds_bperm} V_EXP={v_exp} LDS={lds} VGPR={vgprs} SPILL={spills} PRIV={priv_bytes} SCRATCH={scratch}"
        );
        for (f16_name, wmma_f16) in [
            ("attention_prefill_d16_bidirectional_f16", 2usize),
            ("attention_prefill_d64_bidirectional_f16", 2),
            ("attention_prefill_d96_bidirectional_f16", 4),
        ] {
            let (body, vgprs, priv_bytes, spills, lds, scratch) = inspect(f16_name)?;
            let wmma = body.matches("v_wmma_f32_16x16x16_f16").count();
            println!(
                "ATTN_F16_ISA {arch} {f16_name} WMMA_F16={wmma} LDS={lds} VGPR={vgprs} SPILL={spills} PRIV={priv_bytes} SCRATCH={scratch}"
            );
            ensure!(
                wmma == wmma_f16
                    && lds <= 32_768
                    && vgprs <= 256
                    && spills == 0
                    && priv_bytes == 0
                    && scratch == 0,
                "{arch} {f16_name} failed ISA invariants: WMMA_F16={wmma} LDS={lds} VGPR={vgprs} SPILL={spills} PRIV={priv_bytes} SCRATCH={scratch}"
            );
        }
        for (d256_name, min_wmma) in [
            ("attention_prefill_d256", 18usize),
            ("attention_prefill_d256_bidirectional", 18),
            ("attention_prefill_d256_scored", 18),
            ("attention_prefill_d256_bidirectional_scored", 18),
            ("attention_prefill_d256_window", 18),
            ("attention_prefill_d256_symmetric", 18),
            ("attention_prefill_d512", 17),
            ("attention_prefill_d512_bidirectional", 17),
        ] {
            let (body, vgprs, priv_bytes, spills, lds, scratch) = inspect(d256_name)?;
            let wmma = body.matches("v_wmma_f32_16x16x16_bf16").count();
            let ds_ld128 = body.matches("ds_load_b128").count();
            let ds_st128 = body.matches("ds_store_b128").count();
            let ds_u16 = body.matches("ds_load_u16").count() + body.matches("ds_store_u16").count();
            let v_exp = body.matches("v_exp_f32").count();
            println!(
                "ATTN_D256_ISA {arch} {d256_name} WMMA={wmma} DS_LD128={ds_ld128} DS_ST128={ds_st128} DS_U16={ds_u16} V_EXP={v_exp} LDS={lds} VGPR={vgprs} SPILL={spills} PRIV={priv_bytes} SCRATCH={scratch}"
            );
            ensure!(
                wmma >= min_wmma
                    && ds_ld128 >= 12
                    && ds_st128 >= 8
                    && ds_u16 == 0
                    && v_exp >= 8
                    && lds <= 57_344
                    && vgprs <= 256
                    && spills == 0
                    && priv_bytes == 0
                    && scratch == 0,
                "{arch} {d256_name} failed ISA invariants: WMMA={wmma} DS_LD128={ds_ld128} DS_ST128={ds_st128} DS_U16={ds_u16} V_EXP={v_exp} LDS={lds} VGPR={vgprs} SPILL={spills} PRIV={priv_bytes} SCRATCH={scratch}"
            );
        }
        Ok(())
    })?;
    Ok(())
}
