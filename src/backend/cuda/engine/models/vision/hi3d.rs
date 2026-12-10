use super::{
    Blas, CommonOpsRef, CudaFunction, CudaSlice, Device, DinoEncoder, DinoWorkspace, PushKernelArg,
    VisionEncoderConfig, VisionEncoderTap, cubin, grid,
};
use anyhow::{Result, ensure};

pub struct Hi3DImageConditioner {
    device: Device,
    pub(super) encoders: [(DinoEncoder<f32>, DinoWorkspace<f32>); 2],
    context: CudaSlice<f32>,
    concatenate: CudaFunction,
    encoded: bool,
    pub allocated_bytes: usize,
}

impl Hi3DImageConditioner {
    pub fn load(
        device: &Device,
        blas: &mut Blas,
        dino_dir: &std::path::Path,
        clip_dir: &std::path::Path,
        limit: usize,
    ) -> Result<Self> {
        device.finish_upload()?;
        let (free_before, total) = device.ctx.mem_get_info()?;
        let used_before = device.memory_used()?;
        ensure!(
            limit > 0 && limit <= total,
            "invalid image conditioner device limit"
        );
        let mut encoders = Vec::with_capacity(2);
        for (dir, family, side) in [(dino_dir, "dinov2", 756), (clip_dir, "clip", 224)] {
            let cfg = VisionEncoderConfig::from_dir(dir)?;
            ensure!(
                cfg.model_type == family,
                "image conditioner encoder family mismatch"
            );
            let live = cfg.expected_loaded_elements() * 4
                + cfg.workspace_bytes(side)?
                + cfg.total_rows(side)? as usize * cfg.hidden_size as usize * 4;
            device.workspace_budget(free_before, used_before, limit, live)?;
            let file = std::fs::File::open(dir.join("model.safetensors"))?;
            let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
            encoders.push(DinoEncoder::<f32>::load(
                device,
                blas,
                CommonOpsRef::new(&device.ctx)?,
                cfg,
                side,
                &map,
                true,
            )?);
        }
        let encoders = encoders
            .try_into()
            .map_err(|_| anyhow::anyhow!("image encoder count mismatch"))?;
        let context = device.stream.alloc_zeros(2917 * 2048)?;
        let (free_after, _) = device.ctx.mem_get_info()?;
        // One pool shared with the host: the bytes this load allocated from the default memory pool.
        let allocated_bytes = if device.unified_pool()? {
            device.stream.synchronize()?;
            device.memory_used()?.saturating_sub(used_before)
        } else {
            free_before.saturating_sub(free_after)
        };
        ensure!(
            allocated_bytes <= limit,
            "image conditioner exceeded whole-request device limit"
        );
        Ok(Self {
            device: device.clone(),
            encoders,
            context,
            concatenate: cubin::module(&device.ctx, "vision_ops")?
                .load_function("concat_rows_broadcast_f32")?,
            encoded: false,
            allocated_bytes,
        })
    }

    pub fn encode_rgba(
        &mut self,
        blas: &Blas,
        rgba: &[u8],
        dimensions: [usize; 2],
        orientation: u8,
    ) -> Result<&CudaSlice<f32>> {
        self.encode_rgba_tapped(blas, rgba, dimensions, orientation, None)
    }

    pub(super) fn encode_rgba_tapped(
        &mut self,
        blas: &Blas,
        rgba: &[u8],
        dimensions: [usize; 2],
        orientation: u8,
        tap: Option<&mut VisionEncoderTap<'_>>,
    ) -> Result<&CudaSlice<f32>> {
        self.encoded = false;
        let (rgb, shape) =
            crate::media::vision_input::prepare_rgba_white(rgba, dimensions, orientation)?;
        self.encode_rgb_tapped(blas, &rgb, shape, tap)
    }

    pub(super) fn encode_rgb_tapped(
        &mut self,
        blas: &Blas,
        rgb: &[u8],
        shape: [usize; 2],
        mut tap: Option<&mut VisionEncoderTap<'_>>,
    ) -> Result<&CudaSlice<f32>> {
        self.encoded = false;
        ensure!(
            shape.iter().all(|&n| n > 0)
                && shape[0]
                    .checked_mul(shape[1])
                    .and_then(|n| n.checked_mul(3))
                    == Some(rgb.len()),
            "prepared RGB extent mismatch"
        );
        let pixels = rgb
            .iter()
            .map(|&v| f32::from(v) / 255.0)
            .collect::<Vec<_>>();
        let dino = crate::media::vision_input::resize_bilinear_chw_f32(
            &pixels,
            [shape[0], shape[1], 3],
            [756, 756],
        )?;
        let clip = crate::serve::image::resize_lanczos(
            rgb,
            [shape[0], shape[1], 3],
            [224, 224],
            crate::serve::image::ResizeRounding::Fixed22,
        )?;
        let clip = (0..3)
            .flat_map(|c| {
                clip.as_chunks::<3>()
                    .0
                    .iter()
                    .map(move |p| f32::from(p[c]) / 255.0)
            })
            .collect::<Vec<_>>();
        let stream = &self.device.stream;
        for (family, ((encoder, workspace), pixels)) in
            self.encoders.iter_mut().zip([dino, clip]).enumerate()
        {
            encoder.stage_input(stream, workspace, &pixels)?;
            encoder.embed(stream, blas, workspace)?;
            if let Some(tap) = tap.as_deref_mut() {
                let mut layer_tap = |index, values: &CudaSlice<f32>| tap(family, index, values);
                encoder.transform(stream, blas, workspace, None, false, Some(&mut layer_tap))?;
            } else {
                encoder.transform(stream, blas, workspace, None, false, None)?;
            }
        }
        unsafe {
            stream
                .launch_builder(&self.concatenate)
                .arg(&self.encoders[0].1.feature1)
                .arg(&self.encoders[1].1.feature1)
                .arg(&mut self.context)
                .arg(&2917u32)
                .arg(&1024u32)
                .arg(&1024u32)
                .launch(grid((2917usize * 2048).div_ceil(256), 256))?;
        }
        self.encoded = true;
        self.context()
    }

    pub fn context(&self) -> Result<&CudaSlice<f32>> {
        ensure!(self.encoded, "image conditioning has not completed");
        Ok(&self.context)
    }

    pub fn encoder_calls(&self) -> [u64; 2] {
        self.encoders
            .each_ref()
            .map(|(_, workspace)| workspace.completed_encodes)
    }

    pub fn into_context(self) -> Result<CudaSlice<f32>> {
        ensure!(self.encoded, "image conditioning has not completed");
        let Self {
            device,
            encoders,
            context,
            ..
        } = self;
        drop(encoders);
        device.stream.synchronize()?;
        Ok(context)
    }
}
