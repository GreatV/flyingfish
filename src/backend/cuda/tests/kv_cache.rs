use crate::backend::cuda::Device;
use crate::backend::cuda::cubin;
use crate::backend::cuda::engine::mixer_state::CacheView;
use crate::backend::cuda::engine::mixer_state::StateCheckpoint;
use crate::backend::cuda::engine::mixer_state::StateStore;
use crate::backend::cuda::ops::attention::decode::Attention;
use crate::backend::cuda::ops::attention::decode::GqaDecodeInput;
use crate::backend::cuda::ops::attention::decode::SlidingWindow;
use crate::backend::cuda::ops::attention::flash::Flash;
use crate::backend::cuda::ops::attention::flash::Shape;
use crate::backend::cuda::ops::common::flat;
use crate::backend::setup::AttentionPlan;
use crate::generate::kv::KvFormat;
use crate::generate::prefix_state::sha256;
use crate::plan::op_contract::AttentionWorkspace;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg};
use half::bf16;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;

struct CommittedKv {
    prefix: usize,
    layout: crate::generate::kv::KvLayout,
    live: [Vec<bf16>; 2],
    codes: [Vec<u8>; 2],
    stats: [Vec<f32>; 2],
}

fn d128_boundary_on_device(
    device: &Device,
    config: &crate::model_spec::config::Config,
    plan: AttentionPlan,
) -> Result<()> {
    let s = &device.stream;
    let cap = 129usize;
    let plan = AttentionPlan { chunk: 128, ..plan };
    let mut attention = Attention::new(&device.ctx, s, config, cap, plan)?;
    let width = config.num_attention_heads * 128;
    let q = s.alloc_zeros::<bf16>(width + 8)?;
    let k = s.alloc_zeros::<bf16>(config.num_key_value_heads * cap * 128)?;
    let mut vals = vec![bf16::ZERO; k.len()];
    for head in vals.chunks_exact_mut(cap * 128) {
        head[(cap - 1) * 128..].fill(bf16::from_f32(129.));
    }
    let v = s.clone_htod(&vals)?;
    let sentinel = bf16::from_f32(-7.);
    let mut out = s.clone_htod(&vec![sentinel; width + 24])?;
    let mut length = s.clone_htod(&[7i32])?;
    {
        let _range = crate::backend::cuda::profile::Range::new(true, c"d128.bounds.valid");
        for live in [128, 129] {
            attention.set_length(s, live, &mut length)?;
            attention.run_with(
                s,
                GqaDecodeInput {
                    q: &q,
                    q_offset: 8,
                    k: &k,
                    v: &v,
                    output: &mut out,
                    output_offset: 16,
                    length: &length,
                    sinks: None,
                    window: None,
                },
            )?;
            let got = s.clone_dtoh(&out)?;
            let expected = if live == 128 { bf16::ZERO } else { bf16::ONE };
            ensure!(got[16..16 + width].iter().all(|&x| x == expected));
            ensure!(
                got[..16]
                    .iter()
                    .chain(&got[16 + width..])
                    .all(|&x| x == sentinel),
                "D128 output guards"
            );
        }
    }
    let saved = s.clone_dtoh(&out)?;
    {
        let _range = crate::backend::cuda::profile::Range::new(true, c"d128.bounds.rejected");
        for value in [-1, 0, 130, 256] {
            ensure!(attention.set_length(s, value, &mut length).is_err());
        }
        for (q_offset, output_offset) in [(9, 16), (8, 25), (q.len() + 1, 16), (8, usize::MAX)] {
            ensure!(
                attention
                    .run_with(
                        s,
                        GqaDecodeInput {
                            q: &q,
                            q_offset,
                            k: &k,
                            v: &v,
                            output: &mut out,
                            output_offset,
                            length: &length,
                            sinks: None,
                            window: None
                        }
                    )
                    .is_err()
            );
        }
    }
    ensure!(
        s.clone_dtoh(&length)? == [129] && s.clone_dtoh(&out)? == saved,
        "rejected D128 operation modified device storage"
    );
    println!(
        "PASS D128 logical capacity 129 accepted 128/129, rejected 130/256 and invalid offsets, guarded output unchanged"
    );
    Ok(())
}

fn logical_cache(logical: &dyn Fn(usize) -> Vec<bf16>, first: usize, ring: usize) -> Vec<bf16> {
    let (hkv, dim) = (4usize, 128usize);
    let mut values = vec![bf16::ZERO; hkv * ring * dim];
    for logical_pos in 0..ring {
        let p = first + logical_pos;
        let row = logical(p);
        for h in 0..hkv {
            let src = &row[h * dim..(h + 1) * dim];
            let dst =
                &mut values[(h * ring + logical_pos) * dim..(h * ring + logical_pos + 1) * dim];
            dst.copy_from_slice(src);
        }
    }
    values
}

fn affine_codes(values: &[bf16]) -> (Vec<u8>, [f32; 2]) {
    let lo = values.iter().map(|v| v.to_f32()).fold(f32::MAX, f32::min);
    let hi = values.iter().map(|v| v.to_f32()).fold(f32::MIN, f32::max);
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    let codes = values
        .iter()
        .map(|v| {
            ((v.to_f32() - lo) / scale)
                .clamp(0.0, 255.0)
                .round_ties_even() as u8
        })
        .collect();
    (codes, [lo, scale])
}

impl CommittedKv {
    fn capture(
        kv: &crate::backend::cuda::engine::Kv,
        prefix: usize,
        s: &Arc<CudaStream>,
    ) -> Result<Self> {
        let c = kv.compact.as_ref().context("compact snapshot missing")?;
        ensure!(
            s.clone_dtoh(&c.cursor)?
                == [
                    prefix as i32,
                    crate::generate::kv::sealed_until(prefix) as i32,
                    0,
                    0
                ],
            "compact snapshot is not committed at prefix {prefix}"
        );
        let live = [s.clone_dtoh(&kv.k)?, s.clone_dtoh(&kv.v)?];
        let stats = [s.clone_dtoh(&c.k_stats)?, s.clone_dtoh(&c.v_stats)?];
        ensure!(
            live.iter().flatten().all(|v| v.is_finite())
                && stats.iter().flatten().all(|v| v.is_finite()),
            "nonfinite compact snapshot"
        );
        Ok(Self {
            prefix,
            layout: c.layout,
            live,
            codes: [s.clone_dtoh(&c.k_code)?, s.clone_dtoh(&c.v_code)?],
            stats,
        })
    }

    fn differences(
        &self,
        kv: &crate::backend::cuda::engine::Kv,
        s: &Arc<CudaStream>,
    ) -> Result<usize> {
        let c = kv.compact.as_ref().context("compact comparison missing")?;
        let cursor = s.clone_dtoh(&c.cursor)?;
        let sealed = usize::try_from(cursor[1])?;
        let previous = crate::generate::kv::sealed_until(self.prefix);
        ensure!(
            cursor[0] >= self.prefix as i32
                && cursor[2..] == [0, 0]
                && sealed >= previous
                && sealed <= self.prefix
                && sealed.is_multiple_of(crate::generate::kv::GROUP_TOKENS),
            "compact comparison cursor {cursor:?} prefix={}",
            self.prefix
        );
        let mut codes = self.codes.clone();
        let mut stats = self.stats.clone();
        for h in 0..4 {
            for start in (previous..sealed).step_by(crate::generate::kv::GROUP_TOKENS) {
                for d in 0..256 {
                    let values = (start..start + crate::generate::kv::GROUP_TOKENS)
                        .map(|p| {
                            Ok(self.live[0][(h * self.layout.ring
                                + crate::generate::kv::ring_slot(p, self.layout.ring)?)
                                * 256
                                + d])
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let (packed, scale) = affine_codes(&values);
                    let stat = (h * self
                        .layout
                        .capacity
                        .div_ceil(crate::generate::kv::GROUP_TOKENS)
                        + start / crate::generate::kv::GROUP_TOKENS)
                        * 256
                        + d;
                    stats[0][2 * stat..2 * stat + 2].copy_from_slice(&scale);
                    for (r, code) in packed.into_iter().enumerate() {
                        codes[0][(h * self.layout.capacity + start + r) * 256 + d] = code;
                    }
                }
                for p in start..start + crate::generate::kv::GROUP_TOKENS {
                    let lo = (h * self.layout.ring
                        + crate::generate::kv::ring_slot(p, self.layout.ring)?)
                        * 256;
                    let (packed, scale) = affine_codes(&self.live[1][lo..lo + 256]);
                    let dest = (h * self.layout.capacity + p) * 256;
                    codes[1][dest..dest + 256].copy_from_slice(&packed);
                    let stat = h * self.layout.capacity + p;
                    stats[1][2 * stat..2 * stat + 2].copy_from_slice(&scale);
                }
            }
        }
        let mut different = 0;
        for (which, tensor) in [&kv.k, &kv.v].into_iter().enumerate() {
            let actual = s.clone_dtoh(tensor)?;
            for h in 0..4 {
                for p in (0..self.prefix)
                    .filter(|&p| p < crate::generate::kv::SINK_TOKENS || p >= sealed)
                {
                    let lo = (h * self.layout.ring
                        + crate::generate::kv::ring_slot(p, self.layout.ring)?)
                        * 256;
                    different += actual[lo..lo + 256]
                        .iter()
                        .zip(&self.live[which][lo..lo + 256])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
            }
        }
        for (which, tensor) in [&c.k_code, &c.v_code].into_iter().enumerate() {
            different += s
                .clone_dtoh(tensor)?
                .iter()
                .zip(&codes[which])
                .filter(|(a, b)| a != b)
                .count();
        }
        for (which, tensor) in [&c.k_stats, &c.v_stats].into_iter().enumerate() {
            let actual = s.clone_dtoh(tensor)?;
            ensure!(
                actual.iter().all(|v| v.is_finite()),
                "nonfinite KV statistics"
            );
            different += actual
                .iter()
                .zip(&stats[which])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
        Ok(different)
    }
}

fn input() -> Result<(PathBuf, PathBuf, Value)> {
    let root = PathBuf::from(
        std::env::var_os("FF_Q38_MTP_REF_ROOT").context("FF_Q38_MTP_REF_ROOT missing")?,
    );
    let out =
        PathBuf::from(std::env::var_os("FF_Q38_MTP_OUTPUT").context("FF_Q38_MTP_OUTPUT missing")?);
    let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("FIXTURES.json"))?)?;
    ensure!(
        manifest["capacity"] == 16640 && manifest["shape"] == json!([4, 16640, 256]),
        "KV fixture geometry"
    );
    std::fs::create_dir_all(&out)?;
    Ok((root, out, manifest))
}
fn bf16_file(path: PathBuf, elements: usize) -> Result<Vec<bf16>> {
    let bytes = std::fs::read(path)?;
    ensure!(bytes.len() == elements * 2, "KV fixture extent");
    let data = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| bf16::from_bits(u16::from_le_bytes([v[0], v[1]])))
        .collect::<Vec<_>>();
    ensure!(data.iter().all(|x| x.is_finite()), "nonfinite KV fixture");
    Ok(data)
}
fn digest<T: DeviceRepr>(device: &Device, tensor: &CudaSlice<T>) -> Result<String> {
    let host = device.stream.clone_dtoh(tensor)?;
    let bytes = unsafe {
        std::slice::from_raw_parts(
            host.as_ptr().cast::<u8>(),
            std::mem::size_of_val(host.as_slice()),
        )
    };
    Ok(sha256(bytes))
}
fn host_digest(values: &[bf16]) -> String {
    sha256(
        &values
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )
}
fn cache_hashes(device: &Device, state: &StateStore) -> Result<Value> {
    let c = state.kv[0]
        .compact
        .as_ref()
        .context("compact cache missing")?;
    Ok(
        json!({"k_code":digest(device,&c.k_code)?,"v_code":digest(device,&c.v_code)?,"k_stats":digest(device,&c.k_stats)?,"v_stats":digest(device,&c.v_stats)?}),
    )
}
struct Core<'a> {
    device: &'a Device,
    q: &'a CudaSlice<bf16>,
    k: &'a CudaSlice<bf16>,
    v: &'a CudaSlice<bf16>,
    compact: Option<CacheView>,
}
impl Core<'_> {
    fn run(&self, prefix: usize, rows: u32, qrow: usize, graph: bool) -> Result<Vec<bf16>> {
        let cap = 16640u32;
        let ws = AttentionWorkspace::new(
            &crate::plan::op_contract::FullAttentionSpec::q38(),
            rows,
            cap,
            256,
        )?;
        let s = &self.device.stream;
        let meta = s.clone_htod(&[
            prefix as i32,
            rows as i32,
            prefix as i32 + rows as i32,
            cap as i32,
            1,
            0,
            0,
            0,
        ])?;
        let scratch = s.alloc_zeros::<u8>(ws.bytes as usize)?;
        let output = s.alloc_zeros::<bf16>(rows as usize * 6144)?;
        let mask = s.clone_htod(
            &(0..64)
                .map(|i| {
                    if i == 63 {
                        u64::MAX
                    } else {
                        (1u64 << (i + 1)) - 1
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let module = cubin::module(&self.device.ctx, "tcmqa_d256")?;
        let p1 = module.load_function(if self.compact.is_some() {
            "tcmqa_d256_phase1_compact"
        } else {
            "tcmqa_d256_phase1"
        })?;
        crate::backend::cuda::set_max_dynamic_shared_bytes(&p1, 68096)?;
        let p2 = module.load_function("tcmqa_d256_phase2")?;
        let q = self.q.device_ptr(s).0 + (qrow * 6144 * 2) as u64;
        let (k, v) = (self.k.device_ptr(s).0, self.v.device_ptr(s).0);
        let base = scratch.device_ptr(s).0;
        let (max, sum, out) = (base + ws.p_max, base + ws.p_sum, base + ws.p_out);
        let (meta, mask, output_ptr) = (
            meta.device_ptr(s).0,
            mask.device_ptr(s).0,
            output.device_ptr(s).0,
        );
        let (qt, head, pos, chunk, parts, seg, row0) = (
            6144i32,
            cap as i32 * 256,
            256i32,
            256i32,
            cap.div_ceil(256) as i32,
            rows as i32,
            0i32,
        );
        let label = if self.compact.is_some() {
            "compact TCMQA"
        } else {
            "BF16 TCMQA"
        };
        if graph {
            s.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .with_context(|| format!("{label} graph begin"))?;
        }
        let launches = (|| -> Result<()> {
            unsafe {
                let mut launch = s.launch_builder(&p1);
                launch
                    .arg(&q)
                    .arg(&k)
                    .arg(&v)
                    .arg(&max)
                    .arg(&sum)
                    .arg(&out)
                    .arg(&mask)
                    .arg(&meta)
                    .arg(&qt)
                    .arg(&head)
                    .arg(&pos)
                    .arg(&head)
                    .arg(&pos)
                    .arg(&chunk)
                    .arg(&parts)
                    .arg(&seg)
                    .arg(&row0);
                if let Some(cache) = self.compact.as_ref() {
                    launch.arg(cache);
                }
                launch.launch(LaunchConfig {
                    grid_dim: (cap.div_ceil(256), 4, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 68096,
                })?;
                s.launch_builder(&p2)
                    .arg(&max)
                    .arg(&sum)
                    .arg(&out)
                    .arg(&output_ptr)
                    .arg(&meta)
                    .arg(&qt)
                    .arg(&chunk)
                    .arg(&parts)
                    .arg(&seg)
                    .arg(&row0)
                    .launch(LaunchConfig {
                        grid_dim: (rows * 24, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: (2 * cap.div_ceil(256) + 256) * 4,
                    })?;
            }
            Ok(())
        })();
        let captured = if graph {
            Some(s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0)))
        } else {
            None
        };
        launches.with_context(|| format!("{label} eager/graph launches"))?;
        let graph = captured
            .map(|g| {
                g.with_context(|| format!("{label} graph end"))?
                    .context("empty TCMQA graph")
            })
            .transpose()?;
        if let Some(g) = graph.as_ref() {
            g.launch()?;
        }
        s.synchronize()?;
        let result = s.clone_dtoh(&output)?;
        ensure!(
            result.iter().all(|x| x.is_finite()),
            "nonfinite attention output"
        );
        Ok(result)
    }
}
fn same(a: &[bf16], b: &[bf16], label: &str) -> Result<()> {
    ensure!(a.len() == b.len(), "{label}: extent");
    if let Some(i) = a
        .iter()
        .zip(b)
        .position(|(a, b)| a.to_bits() != b.to_bits())
    {
        anyhow::bail!(
            "{label}: word{i} got{} expected{}",
            a[i].to_bits(),
            b[i].to_bits()
        );
    }
    Ok(())
}

mod attention;

mod seal;

mod kernel;
