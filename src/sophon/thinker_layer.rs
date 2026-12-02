//! One Qwen3-VL text decoder layer. Storage between ops is BF16.
//! Text positions are `0..seq` on every mRoPE axis. Attention scale is `head_dim**-0.5` in f32.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;

use super::audio::{add, linear, mul, rms_norm, silu};
use super::dequant::channel_weight_bf16;
use super::{CopiedTensor, HeaderDtype, MappedSafetensors, copied_bf16};

/// Layer-0 BF16-vs-F32 max abs. Output shape `[1, 2, 5120]`.
pub const THINKER_LAYER0_BF16_F32_MAX_ABS: f32 = 0.008_355_141;

const HIDDEN: usize = 5120;
const HEADS: usize = 64;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const LAYER: &str = "language_model.model.layers.0.";

const LINEARS: [(&str, [u64; 2]); 7] = [
    ("self_attn.q_proj", [8192, 5120]),
    ("self_attn.k_proj", [1024, 5120]),
    ("self_attn.v_proj", [1024, 5120]),
    ("self_attn.o_proj", [5120, 8192]),
    ("mlp.gate_proj", [25600, 5120]),
    ("mlp.up_proj", [25600, 5120]),
    ("mlp.down_proj", [5120, 25600]),
];

pub struct ThinkerLayer {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub mrope_section: [usize; 3],
    pub input_norm: Vec<bf16>,
    pub post_norm: Vec<bf16>,
    pub q_norm: Vec<bf16>,
    pub k_norm: Vec<bf16>,
    pub q: Vec<bf16>,
    pub k: Vec<bf16>,
    pub v: Vec<bf16>,
    pub o: Vec<bf16>,
    pub gate: Vec<bf16>,
    pub up: Vec<bf16>,
    pub down: Vec<bf16>,
}

impl ThinkerLayer {
    pub fn load_layer0(root: &Path) -> Result<Self> {
        let thinker = root.join("Sophon-Realtime-32B-Tag/thinker");
        let index = read_weight_map(&thinker.join("model.safetensors.index.json"))?;
        let mut names = Vec::new();
        for (stem, _) in LINEARS {
            names.push(format!("{LAYER}{stem}.weight"));
            names.push(format!("{LAYER}{stem}.weight_scale"));
        }
        for stem in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ] {
            names.push(format!("{LAYER}{stem}"));
        }
        let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for name in &names {
            let shard = index.get(name).with_context(|| format!("missing {name}"))?;
            plain_file_name(shard)?;
            by_shard
                .entry(shard.clone())
                .or_default()
                .push(name.clone());
        }
        let mut copied = BTreeMap::new();
        for (shard, tensors) in &by_shard {
            let mapped = MappedSafetensors::open(&thinker.join(shard))?;
            for name in tensors {
                copied.insert(name.clone(), mapped.copy(name)?);
            }
        }
        let q = dequant_named(&copied, "self_attn.q_proj", [8192, 5120])?;
        let k = dequant_named(&copied, "self_attn.k_proj", [1024, 5120])?;
        let v = dequant_named(&copied, "self_attn.v_proj", [1024, 5120])?;
        let o = dequant_named(&copied, "self_attn.o_proj", [5120, 8192])?;
        let gate = dequant_named(&copied, "mlp.gate_proj", [25600, 5120])?;
        let up = dequant_named(&copied, "mlp.up_proj", [25600, 5120])?;
        let down = dequant_named(&copied, "mlp.down_proj", [5120, 25600])?;
        Ok(Self {
            heads: HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            rope_theta: 5_000_000.0,
            mrope_section: [24, 20, 20],
            input_norm: norm_named(&copied, "input_layernorm.weight", HIDDEN)?,
            post_norm: norm_named(&copied, "post_attention_layernorm.weight", HIDDEN)?,
            q_norm: norm_named(&copied, "self_attn.q_norm.weight", HEAD_DIM)?,
            k_norm: norm_named(&copied, "self_attn.k_norm.weight", HEAD_DIM)?,
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
        })
    }

    pub fn forward(&self, x: &[bf16], batch: usize, seq: usize, causal: bool) -> Result<Vec<bf16>> {
        let hidden = self.input_norm.len();
        ensure!(batch > 0 && seq > 0 && hidden > 0, "thinker shape");
        ensure!(x.len() == batch * seq * hidden, "thinker input length");
        ensure!(self.post_norm.len() == hidden, "post norm");
        ensure!(
            self.heads > 0 && self.kv_heads > 0 && self.heads.is_multiple_of(self.kv_heads),
            "gqa"
        );
        ensure!(
            self.head_dim > 0 && self.head_dim.is_multiple_of(2),
            "head dim"
        );
        ensure!(
            self.mrope_section.iter().sum::<usize>() == self.head_dim / 2,
            "mrope section"
        );
        ensure!(
            self.rope_theta.is_finite() && self.rope_theta > 0.0,
            "rope theta"
        );
        let q_width = self.heads * self.head_dim;
        let kv_width = self.kv_heads * self.head_dim;
        ensure!(self.q.len() == q_width * hidden, "q weight");
        ensure!(
            self.k.len() == kv_width * hidden && self.v.len() == kv_width * hidden,
            "kv weight"
        );
        ensure!(self.o.len() == hidden * q_width, "o weight");
        ensure!(
            self.q_norm.len() == self.head_dim && self.k_norm.len() == self.head_dim,
            "qk norm"
        );
        ensure!(
            hidden > 0
                && self.gate.len().is_multiple_of(hidden)
                && self.up.len() == self.gate.len(),
            "mlp up"
        );
        let intermediate = self.gate.len() / hidden;
        ensure!(self.down.len() == hidden * intermediate, "mlp down");
        let rows = batch * seq;
        let normed = rms_norm(x, &self.input_norm, rows, hidden)?;
        let q = linear(&normed, &self.q, None, rows, q_width, hidden)?;
        let k = linear(&normed, &self.k, None, rows, kv_width, hidden)?;
        let v = linear(&normed, &self.v, None, rows, kv_width, hidden)?;
        let q = rms_norm(&q, &self.q_norm, rows * self.heads, self.head_dim)?;
        let k = rms_norm(&k, &self.k_norm, rows * self.kv_heads, self.head_dim)?;
        let (cos, sin) = self.rope_tables(seq)?;
        let q = apply_rope(&q, &cos, &sin, batch, seq, self.heads, self.head_dim)?;
        let k = apply_rope(&k, &cos, &sin, batch, seq, self.kv_heads, self.head_dim)?;
        let context = self.attend(&q, &k, &v, batch, seq, causal)?;
        let attended = linear(&context, &self.o, None, rows, hidden, q_width)?;
        let hidden_states = add(x, &attended)?;
        let normed = rms_norm(&hidden_states, &self.post_norm, rows, hidden)?;
        let mixed = self.mlp(&normed, rows, hidden, intermediate)?;
        add(&hidden_states, &mixed)
    }

    fn mlp(
        &self,
        x: &[bf16],
        rows: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Vec<bf16>> {
        let gate = linear(x, &self.gate, None, rows, intermediate, hidden)?;
        let up = linear(x, &self.up, None, rows, intermediate, hidden)?;
        let mixed: Vec<bf16> = gate
            .iter()
            .zip(&up)
            .map(|(gate, up)| mul(silu(*gate), *up))
            .collect();
        linear(&mixed, &self.down, None, rows, hidden, intermediate)
    }

    fn rope_tables(&self, seq: usize) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let half = self.head_dim / 2;
        let mut inv = vec![0.0f32; half];
        for (index, slot) in inv.iter_mut().enumerate().take(half) {
            let exponent = (2 * index) as f32 / self.head_dim as f32;
            *slot = self.rope_theta.powf(-exponent);
        }
        let mut cos = vec![bf16::ZERO; seq * self.head_dim];
        let mut sin = vec![bf16::ZERO; seq * self.head_dim];
        for pos in 0..seq {
            let mut axes_cos = [vec![0.0f32; half], vec![0.0f32; half], vec![0.0f32; half]];
            let mut axes_sin = [vec![0.0f32; half], vec![0.0f32; half], vec![0.0f32; half]];
            for axis in 0..3 {
                for index in 0..half {
                    let angle = pos as f32 * inv[index];
                    axes_cos[axis][index] = angle.cos();
                    axes_sin[axis][index] = angle.sin();
                }
            }
            let cos_row = recompose(&axes_cos, self.mrope_section)?;
            let sin_row = recompose(&axes_sin, self.mrope_section)?;
            for index in 0..half {
                cos[pos * self.head_dim + index] = bf16::from_f32(cos_row[index]);
                cos[pos * self.head_dim + half + index] = bf16::from_f32(cos_row[index]);
                sin[pos * self.head_dim + index] = bf16::from_f32(sin_row[index]);
                sin[pos * self.head_dim + half + index] = bf16::from_f32(sin_row[index]);
            }
        }
        Ok((cos, sin))
    }

    fn attend(
        &self,
        q: &[bf16],
        k: &[bf16],
        v: &[bf16],
        batch: usize,
        seq: usize,
        causal: bool,
    ) -> Result<Vec<bf16>> {
        let hd = self.head_dim;
        let group = self.heads / self.kv_heads;
        let scale = (hd as f32).powf(-0.5);
        ensure!(scale.is_finite(), "attention scale");
        let mut out = vec![bf16::ZERO; batch * seq * self.heads * hd];
        for b in 0..batch {
            for head in 0..self.heads {
                let kv = head / group;
                let mut scores = vec![0.0f32; seq * seq];
                for i in 0..seq {
                    for j in 0..seq {
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            let qi = q[((b * seq + i) * self.heads + head) * hd + d].to_f32();
                            let kj = k[((b * seq + j) * self.kv_heads + kv) * hd + d].to_f32();
                            dot += qi * kj;
                        }
                        // The softmax score is one BF16 value. A future key adds 0xFF7F.
                        let mut score = bf16::from_f32(dot * scale);
                        if causal && j > i {
                            score =
                                bf16::from_f32(score.to_f32() + bf16::from_bits(0xFF7F).to_f32());
                        }
                        scores[i * seq + j] = score.to_f32();
                    }
                }
                for i in 0..seq {
                    let row = &scores[i * seq..(i + 1) * seq];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut denom = 0.0f32;
                    let mut prob = vec![0.0f32; seq];
                    for j in 0..seq {
                        prob[j] = (row[j] - max).exp();
                        denom += prob[j];
                    }
                    ensure!(denom > 0.0 && denom.is_finite(), "attention denom");
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for j in 0..seq {
                            let weight = bf16::from_f32(prob[j] / denom);
                            let value = v[((b * seq + j) * self.kv_heads + kv) * hd + d].to_f32();
                            acc += weight.to_f32() * value;
                        }
                        out[((b * seq + i) * self.heads + head) * hd + d] = bf16::from_f32(acc);
                    }
                }
            }
        }
        Ok(out)
    }
}

fn recompose(axes: &[Vec<f32>; 3], section: [usize; 3]) -> Result<Vec<f32>> {
    let half = axes[0].len();
    ensure!(axes[1].len() == half && axes[2].len() == half, "mrope axes");
    let mut row = axes[0].clone();
    for (dim, offset) in [(1usize, 1usize), (2, 2)] {
        let length = section[dim].checked_mul(3).context("mrope length")?;
        let mut index = offset;
        while index < length && index < half {
            row[index] = axes[dim][index];
            index += 3;
        }
    }
    Ok(row)
}

fn apply_rope(
    values: &[bf16],
    cos: &[bf16],
    sin: &[bf16],
    batch: usize,
    seq: usize,
    heads: usize,
    hd: usize,
) -> Result<Vec<bf16>> {
    let half = hd / 2;
    ensure!(values.len() == batch * seq * heads * hd, "rope values");
    ensure!(cos.len() == seq * hd && sin.len() == seq * hd, "rope table");
    let mut out = vec![bf16::ZERO; values.len()];
    for b in 0..batch {
        for s in 0..seq {
            for head in 0..heads {
                let base = ((b * seq + s) * heads + head) * hd;
                let cos_row = &cos[s * hd..(s + 1) * hd];
                let sin_row = &sin[s * hd..(s + 1) * hd];
                for d in 0..half {
                    let x1 = values[base + d];
                    let x2 = values[base + half + d];
                    let rot1 = bf16::from_f32(-x2.to_f32());
                    out[base + d] = add_one(mul(x1, cos_row[d]), mul(rot1, sin_row[d]));
                    out[base + half + d] =
                        add_one(mul(x2, cos_row[half + d]), mul(x1, sin_row[half + d]));
                }
            }
        }
    }
    Ok(out)
}

fn add_one(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() + b.to_f32())
}

pub(crate) fn finite_channel_weight(
    codes: &[u8],
    scale: &[bf16],
    rows: usize,
    cols: usize,
) -> Result<Vec<bf16>> {
    let weight = channel_weight_bf16(codes, scale, rows, cols)?;
    if let Some(index) = weight.iter().position(|value| !value.is_finite()) {
        bail!("non-finite dequant index {index}");
    }
    Ok(weight)
}

fn dequant_named(
    copied: &BTreeMap<String, CopiedTensor>,
    stem: &str,
    shape: [u64; 2],
) -> Result<Vec<bf16>> {
    let weight_name = format!("{LAYER}{stem}.weight");
    let scale_name = format!("{LAYER}{stem}.weight_scale");
    let weight = copied
        .get(&weight_name)
        .with_context(|| format!("missing {weight_name}"))?;
    let scale = copied
        .get(&scale_name)
        .with_context(|| format!("missing {scale_name}"))?;
    ensure!(
        weight.dtype == HeaderDtype::F8E4M3 && weight.shape == shape,
        "{weight_name} header"
    );
    let rows = usize::try_from(shape[0]).context("rows")?;
    let cols = usize::try_from(shape[1]).context("cols")?;
    ensure!(
        scale.dtype == HeaderDtype::Bf16 && scale.shape == [shape[0], 1],
        "{scale_name} header"
    );
    let scale_bf = copied_bf16(scale)?;
    finite_channel_weight(&weight.bytes, &scale_bf, rows, cols)
}

fn norm_named(
    copied: &BTreeMap<String, CopiedTensor>,
    stem: &str,
    len: usize,
) -> Result<Vec<bf16>> {
    let name = format!("{LAYER}{stem}");
    let tensor = copied
        .get(&name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        tensor.dtype == HeaderDtype::Bf16 && tensor.shape == [u64::try_from(len).context("norm")?],
        "{name} header"
    );
    let values = copied_bf16(tensor)?;
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        bail!("non-finite {name} index {index}");
    }
    Ok(values)
}

fn read_weight_map(path: &Path) -> Result<BTreeMap<String, String>> {
    let text = std::fs::read_to_string(path).context("read weight index")?;
    let value: serde_json::Value = serde_json::from_str(&text).context("weight index json")?;
    let map = value
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .context("weight_map")?;
    let mut out = BTreeMap::new();
    for (name, shard) in map {
        let shard = shard.as_str().with_context(|| format!("{name} shard"))?;
        out.insert(name.clone(), shard.to_string());
    }
    Ok(out)
}

fn plain_file_name(name: &str) -> Result<()> {
    let path = Path::new(name);
    ensure!(
        path.components().count() == 1 && path.file_name().and_then(|s| s.to_str()) == Some(name),
        "shard name {name}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{THINKER_LAYER0_BF16_F32_MAX_ABS, ThinkerLayer, finite_channel_weight};
    use half::bf16;

    #[test]
    fn tiny_layer_matches_the_publisher_bf16_bits() {
        let layer = ThinkerLayer {
            heads: 2,
            kv_heads: 2,
            head_dim: 4,
            rope_theta: 10_000.0,
            mrope_section: [2, 0, 0],
            input_norm: fill(8),
            post_norm: fill(8),
            q_norm: fill(4),
            k_norm: fill(4),
            q: fill(64),
            k: fill(64),
            v: fill(64),
            o: fill(64),
            gate: fill(64),
            up: fill(64),
            down: fill(64),
        };
        let hidden = fill(16);
        let got = layer.forward(&hidden, 1, 2, true).unwrap();
        let expect = [
            0xBE82u16, 0xBE8C, 0xBF87, 0xBE0D, 0xBF19, 0xBB4A, 0xBF2D, 0x3E08, 0xBC3C, 0x3E36,
            0xBD8B, 0x3E93, 0xBCBD, 0x3ECA, 0x3E7B, 0x3F01,
        ]
        .map(bf16::from_bits);
        assert_eq!(got, expect);
        let open = layer.forward(&hidden, 1, 2, false).unwrap();
        assert_ne!(&got[..8], &open[..8]);
        assert_eq!(&got[8..], &open[8..]);
    }

    #[test]
    fn non_finite_e4m3_code_errors() {
        let err = finite_channel_weight(&[0x7F], &[bf16::from_f32(1.0)], 1, 1).unwrap_err();
        assert!(err.to_string().contains("non-finite"), "{err}");
    }

    #[test]
    #[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_REF"]
    fn sophon_thinker_layer0_matches_publisher_bf16() {
        let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
        let reference =
            std::env::var_os("FF_SOPHON_M2_REF").unwrap_or_else(|| panic!("FF_SOPHON_M2_REF"));
        let layer = ThinkerLayer::load_layer0(std::path::Path::new(&root)).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let hidden = bf16_tensor(&file, "hidden");
        assert_eq!(hidden.len(), 2 * 5120);
        assert_eq!(hidden, fill(2 * 5120));
        let got = layer.forward(&hidden, 1, 2, true).unwrap();
        let expect = bf16_tensor(&file, "y_bf16");
        let err = max_abs(&got, &expect);
        assert!(
            err <= THINKER_LAYER0_BF16_F32_MAX_ABS,
            "layer0 max_abs {err}"
        );
        let open = layer.forward(&hidden, 1, 2, false).unwrap();
        let open0 = max_abs(&got[..5120], &open[..5120]);
        assert!(
            open0 > THINKER_LAYER0_BF16_F32_MAX_ABS,
            "open token0 {open0}"
        );
        assert_eq!(&got[5120..], &open[5120..]);
        let mut perturbed = hidden.clone();
        perturbed[0] = bf16::from_f32(perturbed[0].to_f32() + 1.0);
        let moved = layer.forward(&perturbed, 1, 2, true).unwrap();
        let perturb = max_abs(&got, &moved);
        assert!(
            perturb > THINKER_LAYER0_BF16_F32_MAX_ABS,
            "perturb {perturb}"
        );
        let open_ref = max_abs(&open, &bf16_tensor(&file, "y_open"));
        let perturb_ref = max_abs(&moved, &bf16_tensor(&file, "y_perturb"));
        assert!(
            open_ref <= THINKER_LAYER0_BF16_F32_MAX_ABS,
            "open ref {open_ref}"
        );
        assert!(
            perturb_ref <= THINKER_LAYER0_BF16_F32_MAX_ABS,
            "perturb ref {perturb_ref}"
        );
    }

    fn fill(len: usize) -> Vec<bf16> {
        (0..len)
            .map(|i| bf16::from_f32(((i % 17) as i32 - 8) as f32 / 16.0))
            .collect()
    }

    fn max_abs(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0, f32::max)
    }

    fn bf16_tensor(file: &safetensors::SafeTensors<'_>, name: &str) -> Vec<bf16> {
        let view = file.tensor(name).unwrap();
        assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
        view.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
            .collect()
    }
}
