mod depth;
mod layers;

use super::*;
use depth::{
    DepthSample, DepthStep, ScorePass, backbone_rows, depth_frame, depth_heads, depth_ids,
    depth_step, sample_depth, stage_audio_codes, upload_hidden,
};
use layers::{
    DepthIn, assemble_hidden, check_positions, decoder_layer, rotate_audio_table, sum_audio,
    text_layer,
};

struct GreedyIn<'a> {
    projected: &'a [f32],
    cond: &'a [f32],
    text_rows: usize,
    fed: &'a [i32],
    frames: &'a [i32],
    plant_head: bool,
    ids_only: bool,
}

struct GreedyOut {
    backbone: Vec<f32>,
    depth: Vec<f32>,
    backbone_ids: Vec<u32>,
    depth_ids: Vec<u32>,
}

impl Breeze {
    pub fn text(&mut self, token_ids: &[u32], plant: TextPlant) -> Result<Vec<f32>> {
        let rows = token_ids.len();
        ensure!((1..=TEXT_MAX).contains(&rows), "text rows {rows}");
        ensure!(
            token_ids
                .iter()
                .all(|&id| id != TEXT_EOI && id < TEXT_VOCAB),
            "text token id"
        );
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.graph_launches.set(0);
        k.graph_captures.set(0);
        let slide_left = flash.slide_left;
        ensure!(slide_left > 0, "sliding window left");
        set_meta(k, &mut buf.meta, rows)?;
        copy_h2d(k, token_ids, &mut buf.tok.slice_mut(..rows))?;
        upload_origin(k, &mut buf.start, 0)?;
        {
            let mut body = || -> Result<()> {
                embed_tokens(
                    k,
                    Embed {
                        weight: &w.text_embed,
                        ids: &buf.tok,
                        y: &mut buf.h,
                        id_off: 0,
                        y_off: 0,
                        rows,
                        dim: TEXT_H,
                    },
                )?;
                for index in 0..w.text.len() {
                    let unwindowed = w.text[index].full || plant == TextPlant::WindowIgnored;
                    let window_left = if unwindowed { None } else { Some(slide_left) };
                    let step = TextStep {
                        rows,
                        plant,
                        window_left,
                    };
                    if unwindowed {
                        text_layer(&w.text[index], k, &mut flash.text_full, buf, blas, step)?;
                    } else {
                        text_layer(&w.text[index], k, &mut flash.text_slide, buf, blas, step)?;
                    }
                }
                rms(
                    k,
                    &buf.meta,
                    Rms {
                        x: &buf.h,
                        y: &mut buf.n,
                        w: &w.text_norm,
                        rows,
                        width: TEXT_H,
                        mode: RmsMode::ZeroCentered,
                        eps: TEXT_EPS,
                    },
                )?;
                gemm(
                    k,
                    blas,
                    Gemm {
                        w: &w.text_proj,
                        x: &mut buf.n,
                        y: &mut buf.d,
                        x_off: 0,
                        y_off: 0,
                        logical: rows,
                        output: TEXT_OUT,
                        input: TEXT_H,
                    },
                )
            };
            if plant == TextPlant::Nominal {
                with_graph(k, Replay::Text(rows), &mut body)?;
            } else {
                body()?;
            }
        }
        eprintln!(
            "GRAPH captures={} launches={}",
            k.graph_captures.get(),
            k.graph_launches.get()
        );
        download_f32(k, &buf.d, rows * TEXT_OUT)
    }

    pub fn sliding_layer(&mut self, hidden: &[f32], plant: TextPlant) -> Result<Vec<f32>> {
        ensure!(
            matches!(plant, TextPlant::Nominal | TextPlant::WindowIgnored),
            "sliding plant"
        );
        ensure!(hidden.len().is_multiple_of(TEXT_H), "sliding input");
        let rows = hidden.len() / TEXT_H;
        ensure!((1..=TEXT_MAX).contains(&rows), "sliding rows {rows}");
        ensure!(
            hidden.iter().all(|value| value.is_finite()),
            "non-finite sliding input"
        );
        let host: Vec<bf16> = hidden.iter().copied().map(bf16::from_f32).collect();
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        ensure!(!w.text[0].full, "layer 0 is full");
        copy_h2d(k, &host, &mut buf.h.slice_mut(..host.len()))?;
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, 0)?;
        let slide_left = flash.slide_left;
        ensure!(slide_left > 0, "sliding window left");
        let ignored = plant == TextPlant::WindowIgnored;
        let window_left = if ignored { None } else { Some(slide_left) };
        let step = TextStep {
            rows,
            plant,
            window_left,
        };
        if ignored {
            text_layer(&w.text[0], k, &mut flash.text_full, buf, blas, step)?;
        } else {
            text_layer(&w.text[0], k, &mut flash.text_slide, buf, blas, step)?;
        }
        download_f32(k, &buf.h, rows * TEXT_H)
    }

    pub fn backbone(
        &mut self,
        projected: &[f32],
        positions: &Positions,
        codes: &[i32],
        plant_audio: bool,
    ) -> Result<Vec<f32>> {
        check_positions(positions, self.k.geometry)?;
        ensure!(
            projected.len() == positions.text.len() * BB_H,
            "projected length"
        );
        ensure!(
            codes.len() == positions.audio.len() * BOOKS,
            "audio code length"
        );
        ensure!(
            projected.iter().all(|value| value.is_finite()),
            "non-finite projected"
        );
        for &id in codes {
            ensure!((0..CODEBOOK).contains(&id), "audio code {id}");
        }
        if plant_audio {
            ensure!(!positions.audio.is_empty(), "audio plant with no audio");
        }
        let rows = positions.seq;
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        let audio = if positions.audio.is_empty() {
            Vec::new()
        } else if plant_audio {
            let rotated = rotate_audio_table(k, &w.audio)?;
            sum_audio(k, &rotated, buf, codes, positions.audio.len())?
        } else {
            sum_audio(k, &w.audio, buf, codes, positions.audio.len())?
        };
        let eos = if positions.eos.is_empty() {
            None
        } else {
            let zeros = [0i32; BOOKS];
            Some(sum_audio(k, &w.audio, buf, &zeros, 1)?)
        };
        let hidden = assemble_hidden(projected, positions, &audio, eos.as_deref())?;
        copy_h2d(k, &hidden, &mut buf.h.slice_mut(..hidden.len()))?;
        set_meta(k, &mut buf.meta, rows)?;
        upload_origin(k, &mut buf.start, 0)?;
        let geom = DecGeom {
            rows,
            hidden: BB_H,
            intermediate: BB_I,
            q_heads: BB_HEADS,
            kv_heads: BB_KV,
            dim: BB_DIM,
            eps: BB_EPS,
        };
        for index in 0..w.backbone.len() {
            decoder_layer(
                k,
                buf,
                blas,
                DecPass {
                    layer: &w.backbone[index],
                    table: &k.table_backbone,
                    flash: &mut flash.backbone,
                    kind: RopeKind::Cast,
                    geom,
                    origin: 0,
                    capacity: rows,
                    slot: KvSlot::Shared,
                },
            )?;
        }
        rms(
            k,
            &buf.meta,
            Rms {
                x: &buf.h,
                y: &mut buf.n,
                w: &w.backbone_norm,
                rows,
                width: BB_H,
                mode: RmsMode::Standard,
                eps: BB_EPS,
            },
        )?;
        gemm(
            k,
            blas,
            Gemm {
                w: &w.lm,
                x: &mut buf.n,
                y: &mut buf.d,
                x_off: 0,
                y_off: 0,
                logical: rows,
                output: BB_VOCAB,
                input: BB_H,
            },
        )?;
        download_f32(k, &buf.d, rows * BB_VOCAB)
    }

    pub fn depth(
        &mut self,
        cond: &[f32],
        codes: &[i32],
        frames: usize,
        plant_head: bool,
    ) -> Result<Vec<f32>> {
        ensure!(
            (1..=self.k.geometry.frames).contains(&frames),
            "frames {frames}"
        );
        ensure!(cond.len() == frames * BB_H, "cond length");
        ensure!(codes.len() == frames * DP_ROWS, "depth code length");
        ensure!(
            cond.iter().all(|value| value.is_finite()),
            "non-finite cond"
        );
        let mut id_rows = Vec::with_capacity(frames);
        for frame in 0..frames {
            let start = frame * DP_ROWS;
            id_rows.push(depth_ids(&codes[start..start + DP_ROWS])?);
        }
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        let required_kv = DP_KV * DP_ROWS * DP_DIM;
        ensure!(
            buf.k.len() >= required_kv && buf.v.len() >= required_kv,
            "shared depth KV capacity {}/{} below {required_kv}",
            buf.k.len(),
            buf.v.len()
        );
        set_meta(k, &mut buf.meta, DP_ROWS)?;
        for frame in 0..frames {
            let cond_row = &cond[frame * BB_H..(frame + 1) * BB_H];
            depth_frame(
                k,
                buf,
                blas,
                DepthIn {
                    layers: &w.depth,
                    norm: &w.depth_norm,
                    projector: &w.projector,
                    embed: &w.audio,
                    table: &k.table_depth,
                    flash: &mut flash.depth,
                    cond: cond_row,
                    ids: &id_rows[frame],
                    frame,
                    slot: KvSlot::Shared,
                },
            )?;
        }
        depth_heads(k, buf, blas, &w.heads, frames, plant_head)
    }

    pub fn sample_decode(
        &mut self,
        projected: &[f32],
        text_rows: usize,
        sampling: crate::generate::sampling::Sampling,
        seed: u64,
    ) -> Result<Vec<i32>> {
        ensure!((1..=TEXT_MAX).contains(&text_rows), "text rows {text_rows}");
        ensure!(
            projected.len() == text_rows * BB_H && projected.iter().all(|value| value.is_finite()),
            "sampled projected text"
        );
        ensure!(
            self.k.geometry.backbone == text_rows + self.k.geometry.frames,
            "sampled generation geometry"
        );
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.stream.memset_zeros(&mut buf.backbone_history)?;
        k.captured.borrow_mut().depth_sample = None;
        upload_hidden(k, buf, projected)?;
        let mut output = Vec::new();
        for frame in 0..k.geometry.frames {
            let prefill = frame == 0;
            let rows = if prefill { text_rows } else { 1 };
            let origin = if prefill { 0 } else { text_rows + frame - 1 };
            let score_row = if prefill { text_rows - 1 } else { 0 };
            backbone_rows(
                k,
                buf,
                blas,
                ScorePass {
                    layers: &w.backbone,
                    norm: &w.backbone_norm,
                    lm: &w.lm,
                    table: &k.table_backbone,
                    flash: &mut flash.backbone,
                    rows,
                    origin: i32::try_from(origin)?,
                    score_row,
                },
                (!prefill).then_some(&w.audio),
                false,
            )?;
            k.stream
                .memcpy_htod(&[frame as u64], &mut buf.sample_counters.slice_mut(0..1))?;
            k.h2d.set(k.h2d.get() + std::mem::size_of::<u64>() as u64);
            sample_rows(
                k,
                &buf.d,
                &mut buf.probabilities,
                &mut buf.picked,
                &mut buf.backbone_history,
                &buf.sample_counters,
                SampleRequest {
                    source_start: score_row * BB_VOCAB,
                    picked_start: 0,
                    rows: 1,
                    vocab: BB_VOCAB,
                    sampling,
                    seed,
                    stream: 0,
                    counter_index: 0,
                    allow: 2051,
                    repetition: true,
                },
            )?;
            let backbone = download_u32(k, &buf.picked, 0, 1)?[0];
            if backbone == 2051 {
                break;
            }
            ensure!(backbone < 2048, "reserved backbone token {backbone}");
            let cond = download_row(k, &buf.n, score_row, BB_H)?;
            let mut codes = [0i32; BOOKS];
            codes[0] = i32::try_from(backbone)?;
            sample_depth(
                k,
                buf,
                blas,
                DepthSample {
                    w,
                    flash: &mut flash.depth,
                    cond: &cond,
                    frame,
                    sampling,
                    seed,
                },
            )?;
            let depth = download_u32(k, &buf.picked, 1, HEAD_N)?;
            for (book, id) in depth.into_iter().enumerate() {
                ensure!(id < 2048, "reserved depth token {id}");
                codes[book + 1] = i32::try_from(id)?;
            }
            output.extend_from_slice(&codes);
            if frame + 1 < k.geometry.frames {
                stage_audio_codes(k, buf, &codes)?;
            }
        }
        ensure!(!output.is_empty(), "Breeze generated no audio frames");
        Ok(output)
    }

    /// Backbone KV is one BB_MAX cache per layer. Depth KV is DP_KV by DP_ROWS by DP_DIM, rewritten at positions 0..DP_ROWS before each depth attention.
    pub fn greedy_decode(
        &mut self,
        projected: &[f32],
        cond: &[f32],
        text_rows: usize,
        fed: &[i32],
        frames: &[i32],
        plant_head: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = self.decode_greedy(GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head,
            ids_only: false,
        })?;
        Ok((out.backbone, out.depth))
    }

    pub fn greedy_ids(
        &mut self,
        projected: &[f32],
        cond: &[f32],
        text_rows: usize,
        fed: &[i32],
        frames: &[i32],
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let out = self.decode_greedy(GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head: false,
            ids_only: true,
        })?;
        Ok((out.backbone_ids, out.depth_ids))
    }

    fn decode_greedy(&mut self, input: GreedyIn<'_>) -> Result<GreedyOut> {
        let GreedyIn {
            projected,
            cond,
            text_rows,
            fed,
            frames,
            plant_head,
            ids_only,
        } = input;
        let keep_scores = !ids_only;
        let (audio_steps, depth_frames) =
            decode_shape(projected, cond, text_rows, fed, frames, self.k.geometry)?;
        let Breeze {
            ref w,
            ref k,
            ref mut flash,
            ref mut buf,
            ref blas,
            ..
        } = *self;
        k.drains.set(0);
        k.h2d.set(0);
        k.d2h.set(0);
        k.d2d.set(0);
        k.graph_launches.set(0);
        k.graph_captures.set(0);
        #[cfg(test)]
        if k.pad_plant.get() == 2 || k.pad_plant.get() == 3 {
            k.pad_once.set(false);
        }
        upload_hidden(k, buf, projected)?;
        let mut backbone = Vec::new();
        let mut depth = Vec::new();
        let mut backbone_ids = Vec::new();
        let mut depth_ids = Vec::new();
        if ids_only {
            backbone_ids.reserve(audio_steps + 1);
            depth_ids.reserve(depth_frames * HEAD_N);
        } else {
            backbone.reserve((audio_steps + 1) * BB_VOCAB);
            depth.reserve(depth_frames * HEAD_N * (CODEBOOK as usize));
        }
        let prefill_scores = backbone_rows(
            k,
            buf,
            blas,
            ScorePass {
                layers: &w.backbone,
                norm: &w.backbone_norm,
                lm: &w.lm,
                table: &k.table_backbone,
                flash: &mut flash.backbone,
                rows: text_rows,
                origin: 0,
                score_row: text_rows - 1,
            },
            None,
            keep_scores,
        )?;
        if ids_only {
            let id = download_u32(k, &buf.picked, 0, 1)?;
            take_backbone_id(&mut backbone_ids, id[0])?;
        } else {
            backbone.extend(prefill_scores);
        }
        let mut fed_rows = fed.chunks(BOOKS);
        let mut cond_rows = cond.chunks(BB_H);
        for (frame, codes) in frames.chunks(BOOKS).enumerate() {
            let row = cond_rows.next().context("cond row")?;
            let depth_scores = depth_step(
                k,
                buf,
                blas,
                DepthStep {
                    w,
                    flash: &mut flash.depth,
                    cond: row,
                    codes,
                    frame,
                    plant: plant_head,
                },
                keep_scores,
            )?;
            if frame < audio_steps {
                let fed_row = fed_rows.next().context("fed row")?;
                stage_audio_codes(k, buf, fed_row)?;
                let origin = i32::try_from(text_rows + frame)?;
                let step_scores = backbone_rows(
                    k,
                    buf,
                    blas,
                    ScorePass {
                        layers: &w.backbone,
                        norm: &w.backbone_norm,
                        lm: &w.lm,
                        table: &k.table_backbone,
                        flash: &mut flash.backbone,
                        rows: 1,
                        origin,
                        score_row: 0,
                    },
                    Some(&w.audio),
                    keep_scores,
                )?;
                if ids_only {
                    let packed = download_u32(k, &buf.picked, 0, BOOKS)?;
                    take_backbone_id(&mut backbone_ids, packed[0])?;
                    take_depth_ids(&mut depth_ids, &packed[1..])?;
                } else {
                    depth.extend(depth_scores);
                    backbone.extend(step_scores);
                }
            } else if ids_only {
                let heads = download_u32(k, &buf.picked, 1, HEAD_N)?;
                take_depth_ids(&mut depth_ids, &heads)?;
            } else {
                depth.extend(depth_scores);
            }
        }
        if ids_only {
            ensure!(backbone_ids.len() == audio_steps + 1, "backbone ids");
            ensure!(depth_ids.len() == depth_frames * HEAD_N, "depth ids");
        } else {
            ensure!(
                backbone.len() == (audio_steps + 1) * BB_VOCAB,
                "backbone scores"
            );
            ensure!(
                depth.len() == depth_frames * HEAD_N * (CODEBOOK as usize),
                "depth scores"
            );
        }
        // per_layer: 2 RMS, 4 QKV/O GEMMs, 1 RoPE, 1 attention, 2 residuals, 3 MLP GEMMs, 1 SwiGLU.
        let per_layer = 14;
        let prefill = BB_LAYERS * per_layer + 3;
        let step = prefill + 1;
        let frame_launches = 2 + DP_LAYERS * per_layer + 1 + HEAD_N + HEAD_N;
        eprintln!(
            "LAUNCH backbone_prefill={prefill} backbone_step={step} depth_frame={frame_launches}"
        );
        let (backbone_row_bytes, depth_row_bytes) = if ids_only {
            (4, 4)
        } else {
            (BB_VOCAB * 4, (CODEBOOK as usize) * 4)
        };
        eprintln!(
            "COPY backbone_row_bytes={backbone_row_bytes} backbone_copies={} depth_row_bytes={depth_row_bytes} depth_copies={} depth_kv_clears={}",
            audio_steps + 1,
            depth_frames * HEAD_N,
            0
        );
        let (drains, h2d, d2h, d2d) = if ids_only {
            traffic_ids(text_rows, audio_steps, depth_frames)
        } else {
            traffic(text_rows, audio_steps, depth_frames)
        };
        eprintln!(
            "TRAFFIC drains={drains} h2d={h2d} d2h={d2h} d2d={d2d} got_drains={} got_h2d={} got_d2h={} got_d2d={}",
            k.drains.get(),
            k.h2d.get(),
            k.d2h.get(),
            k.d2d.get()
        );
        eprintln!(
            "GRAPH captures={} launches={}",
            k.graph_captures.get(),
            k.graph_launches.get()
        );
        ensure!(
            k.drains.get() == drains
                && k.h2d.get() == h2d
                && k.d2h.get() == d2h
                && k.d2d.get() == d2d,
            "traffic"
        );
        Ok(GreedyOut {
            backbone,
            depth,
            backbone_ids,
            depth_ids,
        })
    }
}
