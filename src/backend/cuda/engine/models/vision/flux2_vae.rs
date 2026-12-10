use anyhow::{Context, Result, ensure};
use half::bf16;
use std::mem::size_of;

#[derive(Clone, Debug, serde::Deserialize)]
pub struct Flux2VaeConfig {
    #[serde(rename = "_class_name")]
    pub class_name: String,
    pub act_fn: String,
    pub batch_norm_eps: f32,
    pub block_out_channels: Vec<u32>,
    pub down_block_types: Vec<String>,
    pub in_channels: u32,
    pub latent_channels: u32,
    pub layers_per_block: usize,
    pub mid_block_add_attention: bool,
    pub norm_num_groups: u32,
    pub patch_size: [u32; 2],
    pub sample_size: u32,
    pub use_quant_conv: bool,
}

impl Flux2VaeConfig {
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let path = if dir.join("config.json").exists()
            && (dir.join("diffusion_pytorch_model.safetensors").exists()
                || !dir.join("vae").join("config.json").exists())
        {
            dir.join("config.json")
        } else {
            dir.join("vae").join("config.json")
        };
        let cfg: Self = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let n = cfg.block_out_channels.len();
        let mid_ch = cfg.block_out_channels.last().copied().unwrap_or(0);
        ensure!(
            cfg.class_name == "AutoencoderKLFlux2"
                && cfg.act_fn == "silu"
                && (1..=32).contains(&n)
                && cfg.down_block_types.len() == n
                && cfg
                    .down_block_types
                    .iter()
                    .all(|t| t == "DownEncoderBlock2D")
                && cfg.layers_per_block == 2
                && cfg.mid_block_add_attention
                && cfg.use_quant_conv
                && cfg.in_channels == 3
                && cfg.latent_channels > 0
                && cfg.norm_num_groups > 0
                && cfg.batch_norm_eps.is_finite()
                && cfg.batch_norm_eps > 0.0
                && cfg
                    .block_out_channels
                    .iter()
                    .all(|&c| c > 0 && c <= mid_ch && c.is_multiple_of(cfg.norm_num_groups))
                && cfg.patch_size == [2, 2]
                && cfg.sample_size > 0
                && (cfg.sample_size >> (n - 1)) > 0
                && (cfg.sample_size >> (n - 1)).is_multiple_of(cfg.patch_size[0]),
            "unsupported FLUX.2 VAE configuration"
        );
        Ok(cfg)
    }

    pub fn safetensors_path(dir: &std::path::Path) -> std::path::PathBuf {
        if dir.join("diffusion_pytorch_model.safetensors").exists() {
            dir.join("diffusion_pytorch_model.safetensors")
        } else {
            dir.join("vae").join("diffusion_pytorch_model.safetensors")
        }
    }

    pub fn latent_side(&self) -> u32 {
        self.sample_size >> (self.block_out_channels.len() - 1)
    }

    pub fn latent_spatial(&self) -> u32 {
        let s = self.latent_side();
        s * s
    }

    pub fn mid_channels(&self) -> u32 {
        *self.block_out_channels.last().expect("validated non-empty")
    }

    pub fn quant_channels(&self) -> u32 {
        2 * self.latent_channels
    }

    pub fn bn_channels(&self) -> u32 {
        self.latent_channels * self.patch_size[0] * self.patch_size[1]
    }

    pub fn patch_rows(&self) -> u32 {
        let ls = self.latent_side();
        (ls / self.patch_size[0]) * (ls / self.patch_size[1])
    }

    pub fn max_feature_elements(&self) -> usize {
        self.block_out_channels
            .iter()
            .enumerate()
            .map(|(s, &c)| {
                let hw = (self.sample_size >> s) as usize;
                hw * hw * (c as usize)
            })
            .max()
            .unwrap_or(0)
    }

    pub fn expected_loaded_elements(&self) -> usize {
        let mut total = (self.block_out_channels[0] as usize) * (self.in_channels as usize) * 9
            + (self.block_out_channels[0] as usize);
        let resnet_elems = |c_in: u32, c_out: u32| -> usize {
            let ci = c_in as usize;
            let co = c_out as usize;
            let mut e = 2 * ci + co * ci * 9 + co + 2 * co + co * co * 9 + co;
            if ci != co {
                e += co * ci + co;
            }
            e
        };
        for (s, &c1) in self.block_out_channels.iter().enumerate() {
            let c0 = if s == 0 {
                self.block_out_channels[0]
            } else {
                self.block_out_channels[s - 1]
            };
            total += resnet_elems(c0, c1) + resnet_elems(c1, c1);
            if s + 1 < self.block_out_channels.len() {
                let c = c1 as usize;
                total += c * c * 9 + c;
            }
        }
        let mc = self.mid_channels();
        let mcu = mc as usize;
        total += 2 * resnet_elems(mc, mc);
        total += 2 * mcu + 4 * (mcu * mcu + mcu);
        let qc = self.quant_channels() as usize;
        total += 2 * mcu + qc * mcu * 9 + qc;
        total += qc * qc + qc;
        total += 2 * (self.bn_channels() as usize);
        total
    }

    pub fn base_workspace_bytes(&self, prefix_rows: usize) -> Result<usize> {
        let latent_spatial = self.latent_spatial() as usize;
        let feature2_rows = prefix_rows
            .checked_add(self.patch_rows() as usize)
            .context("feature2 row count overflow")?;
        let input_chw_elems =
            (self.in_channels as usize) * (self.sample_size as usize) * (self.sample_size as usize);
        Ok(input_chw_elems * size_of::<f32>()
            + 3 * self.max_feature_elements() * size_of::<bf16>()
            + latent_spatial * (self.mid_channels() as usize) * size_of::<bf16>()
            + (self.latent_channels as usize) * latent_spatial * size_of::<bf16>()
            + (self.quant_channels() as usize) * latent_spatial * size_of::<bf16>()
            + feature2_rows * (self.bn_channels() as usize) * size_of::<f32>())
    }
}
