use super::{Graphs, Runtime, ptr};
use crate::backend::gpu::copy::{dtod_raw, dtoh_async};
use crate::backend::gpu::{CudaGraph, CudaSlice, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;

impl Runtime {
    pub(super) fn capture(
        &mut self,
        mut program: impl FnMut(&mut Self) -> Result<()>,
    ) -> Result<CudaGraph> {
        let s = self.device.stream.clone();
        s.memcpy_htod(&[0i32], &mut self.cursor)?;
        program(self)?;
        s.synchronize()?;
        s.memcpy_htod(&[0i32], &mut self.cursor)?;
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        let graph = {
            use cudarc::driver::sys;
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let result = program(self);
            let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
                s.clone(),
                sys::CUgraphInstantiate_flags(0),
            );
            result?;
            let graph = captured?.context("Music3 graph capture was empty")?;
            graph.upload()?;
            graph
        };
        #[cfg(feature = "rocm")]
        let graph = {
            let capture = s.begin_capture()?;
            let result = program(self);
            let captured = capture.finish();
            result?;
            captured?
        };
        s.synchronize()?;
        Ok(graph)
    }

    pub(super) fn prepare_graphs(&mut self) -> Result<()> {
        if self.graphs.is_some() {
            return Ok(());
        }
        self.device
            .stream
            .memcpy_htod(&[151675, 0, 0, 0, 0, 0, 0, 0], &mut self.policy.codes)?;
        let saved = self.position;
        self.position = 0;
        let global = if self.weights.dense.is_none() {
            vec![self.capture(|ar| ar.decode_program())?]
        } else {
            let mut graphs = Vec::new();
            for index in 0..self.layers.len() {
                self.weights
                    .dense
                    .as_mut()
                    .context("streamed graph plan")?
                    .begin(index, &self.device.stream)?;
                graphs.push(self.capture(|ar| {
                    if index == 0 {
                        ar.embed_feedback()?;
                    }
                    ar.layer_compute(index, 1)
                })?);
                self.weights
                    .dense
                    .as_mut()
                    .context("streamed graph plan")?
                    .end(index, &self.device.stream)?;
            }
            graphs.push(self.capture(|ar| ar.decode_finish())?);
            graphs
        };
        let mut depth = Vec::new();
        for book in 1..8 {
            depth.push(self.capture(|ar| {
                ar.depth.position = if book == 1 { 0 } else { book };
                ar.depth_program(book)
            })?);
        }
        self.position = saved;
        self.device
            .stream
            .memcpy_htod(&[saved as i32], &mut self.cursor)?;
        eprintln!(
            "MUSIC3_AR_GRAPHS global={} depth={} streamed={} cursor_device=true",
            global.len(),
            depth.len(),
            self.weights.dense.is_some()
        );
        self.graphs = Some(Graphs { global, depth });
        let used = self
            .initial_free
            .saturating_sub(self.device.pool_memory()?.0);
        ensure!(
            used <= self.admitted_bytes,
            "AR weights/state/graphs exceed admitted device bytes: used={used} admitted={}",
            self.admitted_bytes
        );
        eprintln!(
            "MUSIC3_AR_CAPACITY device_bytes={used} admitted_bytes={} capacity={} feature_host_bytes={} pinned_feature_tile_bytes=65536",
            self.admitted_bytes,
            self.capacity,
            self.frames * 131072
        );
        Ok(())
    }

    fn decode_finish(&mut self) -> Result<()> {
        self.finish_global(1)?;
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.advance)
                .arg(&ptr(&self.cursor, &self.device))
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn decode_program(&mut self) -> Result<()> {
        self.embed_feedback()?;
        for index in 0..self.layers.len() {
            self.layer(index, 1)?;
        }
        self.decode_finish()
    }

    fn decode(&mut self, graphs: bool) -> Result<()> {
        ensure!(self.position < self.capacity, "AR decode cache capacity");
        if graphs {
            let global = &self
                .graphs
                .as_ref()
                .context("AR graphs not prepared")?
                .global;
            if let Some(streaming) = &mut self.weights.dense {
                for (index, graph) in global[..self.layers.len()].iter().enumerate() {
                    streaming.begin(index, &self.device.stream)?;
                    graph.launch()?;
                    streaming.end(index, &self.device.stream)?;
                }
                global.last().context("AR graph finish")?.launch()?;
            } else {
                global[0].launch()?;
            }
        } else {
            self.decode_program()?;
        }
        self.position += 1;
        Ok(())
    }

    pub(super) fn distribution(&self, semantic: bool) -> Result<()> {
        let d = &self.device;
        let (logits, vocab, begin, count, extra, conditional) = if semantic {
            (&self.work.logits, 200000, 151675, 16384, 151670, 50)
        } else {
            (&self.depth.logits, 1024, 0, 1024, -1, 0)
        };
        unsafe {
            d.stream
                .launch_builder(&self.kernels.policy)
                .arg(&ptr(logits, d))
                .arg(&ptr(&self.policy.probabilities, d))
                .arg(&ptr(&self.policy.scratch, d))
                .arg(&ptr(&self.policy.thresholds, d))
                .arg(&ptr(&self.policy.keep, d))
                .arg(&vocab)
                .arg(&begin)
                .arg(&count)
                .arg(&extra)
                .arg(&conditional)
                .arg(&50i32)
                .arg(&1.5f32)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub(super) fn draw(
        &self,
        codebook: usize,
        seed: u64,
        draw: u64,
        margins: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        ensure!(codebook < 8, "AR draw codebook");
        let vocab = if codebook == 0 { 200000i64 } else { 1024i64 };
        unsafe {
            self.device
                .stream
                .launch_builder(&self.kernels.draw)
                .arg(&ptr(&self.policy.probabilities, &self.device))
                .arg(&(ptr(&self.policy.codes, &self.device) + (codebook * 4) as u64))
                .arg(&1i32)
                .arg(&vocab)
                .arg(&seed)
                .arg(&draw)
                .arg(&ptr(&self.policy.counter_base, &self.device))
                .arg(&256i32)
                .arg(&ptr(&self.policy.history, &self.device))
                .arg(&0i32)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        if let Some(margins) = margins {
            let row = self
                .device
                .stream
                .clone_dtoh(&self.policy.probabilities.slice(..vocab as usize))?;
            let code = self
                .device
                .stream
                .clone_dtoh(&self.policy.codes.slice(codebook..codebook + 1))?[0]
                as usize;
            let chosen = row[code];
            let top = row.iter().copied().fold(0.0f32, f32::max);
            margins.push(top - chosen);
        }
        Ok(())
    }

    fn code_embedding(&self, codebook: usize) -> Result<()> {
        ensure!(codebook < 7, "AR projected codebook");
        let d = &self.device;
        let (table, offset, vocab) = if codebook == 0 {
            (self.embeddings, 0, 200000)
        } else {
            (self.depth.embeddings, ((codebook - 1) * 1024) as i32, 1024)
        };
        unsafe {
            d.stream
                .launch_builder(&self.kernels.code_embed)
                .arg(&table)
                .arg(&(ptr(&self.policy.codes, d) + (codebook * 4) as u64))
                .arg(&ptr(&self.work.hidden, d))
                .arg(&offset)
                .arg(&vocab)
                .arg(&4096i32)
                .arg(&2i32)
                .launch(LaunchConfig::for_num_elems(8192))?;
        }
        self.project_depth(&self.work.hidden, codebook + 1)
    }

    fn frame_depth(
        &mut self,
        seed: Option<(u64, u64)>,
        graphs: bool,
        mut observe: impl FnMut(&Self, usize) -> Result<()>,
        mut margins: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        self.depth.position = 0;
        for codebook in 1..8 {
            if graphs {
                self.graphs
                    .as_ref()
                    .context("AR depth graphs not prepared")?
                    .depth[codebook - 1]
                    .launch()?;
                self.depth.position = codebook + 1;
            } else {
                self.depth_program(codebook)?;
            }
            observe(self, codebook)?;
            if let Some((seed, base)) = seed {
                self.draw(
                    codebook,
                    seed,
                    base + codebook as u64,
                    margins.as_deref_mut(),
                )?;
            }
        }
        Ok(())
    }

    fn depth_program(&mut self, codebook: usize) -> Result<()> {
        if codebook == 1 {
            self.project_depth(&self.work.last, 0)?;
            self.feature_part(&self.work.last, 0)?;
        }
        self.code_embedding(codebook - 1)?;
        self.depth_step(codebook, true)?;
        self.distribution(false)?;
        self.feature_part(&self.depth.last, codebook)
    }

    fn feature_part(&self, source: &CudaSlice<bf16>, part: usize) -> Result<()> {
        unsafe {
            dtod_raw(
                ptr(&self.policy.features, &self.device) + (part * 8192) as u64,
                ptr(source, &self.device),
                8192,
                &self.device.stream,
            )?;
        }
        Ok(())
    }

    pub(super) fn embed_feedback(&self) -> Result<()> {
        let d = &self.device;
        unsafe {
            d.stream
                .launch_builder(&self.kernels.feedback)
                .arg(&self.embeddings)
                .arg(&self.depth.embeddings)
                .arg(&ptr(&self.policy.codes, d))
                .arg(&ptr(&self.work.hidden, d))
                .arg(&151675i32)
                .arg(&16384i32)
                .arg(&7i32)
                .arg(&1024i32)
                .arg(&4096i32)
                .arg(&2i32)
                .arg(&(8.0f32.sqrt().recip()))
                .launch(LaunchConfig::for_num_elems(8192))?;
        }
        Ok(())
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        recorded: Option<&[u32]>,
        seed: u64,
    ) -> Result<Vec<f32>> {
        self.prepare_graphs()?;
        self.run(prompt, recorded, seed, true, |_, _, _| Ok(()), None)
    }

    /// Free-running native sampling: returns the features, the drawn code
    /// rows (semantic first, the END row's depth entries are zeros) and
    /// the per-draw sampling margin max_prob - p(chosen).
    pub(crate) fn generate_sampled(
        &mut self,
        prompt: &[u32],
        seed: u64,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
        self.prepare_graphs()?;
        let mut codes = Vec::new();
        let mut margins = Vec::new();
        let features = self.run(
            prompt,
            None,
            seed,
            true,
            |_, _, _| Ok(()),
            Some((&mut codes, &mut margins)),
        )?;
        Ok((features, codes, margins))
    }

    pub(super) fn run(
        &mut self,
        prompt: &[u32],
        recorded: Option<&[u32]>,
        seed: u64,
        graphs: bool,
        mut observe: impl FnMut(&Self, usize, usize) -> Result<()>,
        mut sink: Option<(&mut Vec<u32>, &mut Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        if let Some(codes) = recorded {
            ensure!(
                (codes.len() == (self.frames + 1) * 8
                    || (codes.len() % 8 == 1
                        && codes.len() <= self.frames * 8 + 1
                        && codes.last() == Some(&151670)))
                    && codes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .all(|row| (151675..168059).contains(&row[0])
                            && row[1..].iter().all(|&id| id < 1024)),
                "AR recorded draw extent/range"
            );
        }
        self.prefill(prompt)?;
        let mut features = Vec::with_capacity(self.frames * 32768);
        for frame in 0..=self.frames {
            self.head()?;
            self.distribution(true)?;
            observe(self, frame, 0)?;
            if let Some(codes) = recorded {
                let end = (frame * 8 + 8).min(codes.len());
                ensure!(frame * 8 < end, "AR recorded draw exhaustion");
                self.device.stream.memcpy_htod(
                    &codes[frame * 8..end],
                    &mut self.policy.codes.slice_mut(..end - frame * 8),
                )?;
            } else {
                let margins = sink.as_mut().map(|(_, margins)| &mut **margins);
                self.draw(0, seed, (frame * 8) as u64, margins)?;
            }
            let semantic = self
                .device
                .stream
                .clone_dtoh(&self.policy.codes.slice(..1))?[0];
            if semantic == 151670 {
                if let Some((codes, _)) = sink.as_mut() {
                    codes.extend_from_slice(&[semantic, 0, 0, 0, 0, 0, 0, 0]);
                }
                break;
            }
            ensure!(
                (151675..168059).contains(&semantic),
                "AR sampled semantic code range"
            );
            self.frame_depth(
                recorded.is_none().then_some((seed, (frame * 8) as u64)),
                graphs,
                |ar, book| observe(ar, frame, book),
                sink.as_mut().map(|(_, margins)| &mut **margins),
            )?;
            if let Some((codes, _)) = sink.as_mut() {
                let row = self
                    .device
                    .stream
                    .clone_dtoh(&self.policy.codes.slice(..8))?;
                codes.extend_from_slice(&row);
            }
            if frame > 0 {
                unsafe {
                    dtoh_async(
                        self.policy.host_features.as_mut_slice()?,
                        ptr(&self.policy.features, &self.device),
                        &self.device.stream,
                    )?;
                }
                self.device.stream.synchronize()?;
                features.extend(
                    self.policy
                        .host_features
                        .as_slice()?
                        .iter()
                        .copied()
                        .map(f32::from),
                );
                if frame == self.frames {
                    break;
                }
            }
            self.decode(graphs)?;
        }
        ensure!(!features.is_empty(), "AR generated zero audio frames");
        Ok(features)
    }
}
