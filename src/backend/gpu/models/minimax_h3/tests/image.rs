use super::*;

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn image_adaln_ring_and_conditioner_handoff() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = PathBuf::from(std::env::var_os("FF_H3_IMAGE").context("FF_H3_IMAGE missing")?);
    let device = Device::new(0)?;
    let dir = model.join("text_encoder");
    let text = crate::model_spec::ModelSpec::read(&dir)?;
    let layers = if device.unified_pool()? { 6 } else { 4 };
    let manifest = MappedCheckpoint::open_component(&dir, "model")?
        .minimax_h3_conditioner_manifest(&text, layers)?;
    let (sizes, largest) = Conditioner::layer_sizes(&manifest, layers)?;
    for extra in [false, true] {
        let mut budget = H3Budget::sample(&device)?;
        if extra
            && (!cfg!(feature = "cuda")
                || budget.unified_pool
                || device.info.arch.fp16_stored_half())
        {
            continue;
        }
        let mut cap = 3 * sizes[0] + (128 << 20);
        if budget.unified_pool {
            cap += budget_fill::pinned_host_reserve(2, sizes[0], largest)?;
        }
        budget.device_remaining = budget.device_remaining.min(cap);
        let enc = Conditioner::new(
            (&device, &mut budget),
            &text,
            (layers, 7, 0),
            Source::new(&dir, &manifest, device.info.arch.fp16_stored_half()),
            Placement::Derived,
            1,
            (2, extra),
        )?;
        let dense = &enc.tier.as_ref().context("missing disk tier")?.dense;
        ensure!(
            dense.plan.resident_bytes > 0 && dense.plan.disk_bytes > 0,
            "missing resident/disk handoff"
        );
        let issued = dense.read_counts()?.0;
        ensure!(
            issued == 2 + u64::from(extra) && dense.supply_workers() == 2,
            "issued {issued} disk reads before first demand, upload slot {extra}"
        );
        println!("PASS conditioner_handoff issued={issued} demands=0");
    }

    let image = ImageSpec::read(&model)?;
    let spec = image.to_h3_spec();
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image)?;
    let layout = image_layout(&image, &[TEXT_TAG; 7], &[], 64, 64)?;
    let schedule = ImageSchedule::published()?;
    let plan = AdalnPlan::from_tags(&layout.token_tags, &image_row_plan(&layout, &schedule)?)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let runtime = crate::test_support::TempDir::new("ff-h3-adaln")?;
    let mut blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "image AdaLN".into())),
    )?;
    let mut budget = H3Budget::sample(&device)?;
    let align = usize::try_from(crate::experts::disk::directory_alignment(&dir)?)?;
    budget.host_remaining = 2 * ((8 << 20) + align);
    let mut build = |plan: &AdalnPlan, budget: Option<&H3Budget>| -> Result<_> {
        let table = AdalnTable::build_with_budget(
            &device, &mut blas, &dir, &manifest, &spec, plan, budget,
        )?;
        let bits = |values: &CudaSlice<bf16>| -> Result<Vec<u16>> {
            Ok(device
                .stream
                .clone_dtoh(values)?
                .into_iter()
                .map(bf16::to_bits)
                .collect())
        };
        Ok((bits(&table.blocks)?, bits(&table.norm_out)?))
    };
    let serial = build(&plan, None)?;
    let actual = build(&plan, Some(&budget))?;
    ensure!(actual == serial, "AdaLN ring differs from serial");
    let mut swapped = plan.clone();
    for (_, tag) in &mut swapped.pairs {
        *tag = if *tag == TEXT_TAG {
            IMAGE_TAG
        } else {
            TEXT_TAG
        };
    }
    ensure!(
        build(&swapped, Some(&budget))?.0 != serial.0,
        "swapped tags accepted"
    );
    budget.host_remaining -= 1;
    ensure!(
        build(&plan, Some(&budget)).is_err(),
        "underfunded ring admitted"
    );
    println!(
        "PASS adaln_ring layers={} slots=2 blocks={} norm={} bit_mismatches=0 swapped_tags=detected one_byte_short=rejected",
        spec.layers,
        serial.0.len(),
        serial.1.len()
    );
    Ok(())
}

/// Blocks placed per `FF_H3_PLACEMENT`, eager. Step 0 and step 5 are separate forwards on the same patchified
/// rows. Euler step 0 writes generated rows only. `inputs.safetensors` supplies `t2i_rows` and `edit_rows`.
/// Image row `i` takes the `(h, w)` of image row `i + 1`. That line is printed.
/// Every image row's `(h, w)` is swapped to `(w, h)`.
/// On sm >= 80 the control bar is `3 * tau` against the BF16 reference.
/// On sm < 80 a `dit_*` cell uses the prod64 floor. Euler stays on `image_dit_tau`.
/// On `fp16_stored_half` both rope controls score rows whose `(h, w)` changed, against `image_dit_tau` of `dit_step0`.
/// `dit_edit_step0` scores the generated suffix. The reference prefix is printed and is not a defect.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE, FF_H3_IMAGE_DEVICE0, FF_H3_PLACEMENT"]
fn image_dit_512_matches_the_frozen_cells() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let path = |key: &str| -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(key).with_context(|| format!("{key} missing"))?,
        ))
    };
    let model = path("FF_H3_IMAGE")?;
    let floor = path("FF_H3_IMAGE_DEVICE0")?;
    let placement = Placement::from_env()?;
    let image_spec = ImageSpec::read(&model)?;
    let spec = image_spec.to_h3_spec();
    let width = image_spec.row_width();
    let capture_map = mapped(&floor.join("a.safetensors"))?;
    let capture = SafeTensors::deserialize(&capture_map)?;
    let inputs_map = mapped(&floor.join("inputs.safetensors"))?;
    let inputs = SafeTensors::deserialize(&inputs_map)?;
    let t2i_tags = image_tags(&capture, "conditioner_t2i_tags")?;
    let edit_tags = image_tags(&capture, "conditioner_edit_tags")?;
    let encode = capture.tensor("vae_encode_one")?;
    ensure!(
        encode.shape().len() == 4
            && encode.shape()[0] == 1
            && encode.shape()[1] == image_spec.in_channels,
        "vae_encode_one shape {:?}",
        encode.shape()
    );
    let (ref_h, ref_w) = (encode.shape()[2], encode.shape()[3]);
    let step0_ref = image_f32(&capture, "dit_step0")?;
    ensure!(
        step0_ref.len().is_multiple_of(width)
            && capture.tensor("dit_step0")?.shape().last() == Some(&width),
        "dit_step0 width"
    );
    let image_rows = step0_ref.len() / width;
    let mut tokens = 1usize;
    while tokens * tokens < image_rows {
        tokens += 1;
    }
    ensure!(
        tokens * tokens == image_rows,
        "t2i image rows {image_rows} are not a square token grid"
    );
    let latent = tokens * image_spec.patch[1];
    let t2i_layout = image_layout(&image_spec, &t2i_tags, &[], latent, latent)?;
    let edit_layout = image_layout(&image_spec, &edit_tags, &[(ref_h, ref_w)], latent, latent)?;
    let t2i_text = image_bf16_exact(&image_f32(&capture, "conditioner_t2i")?)?;
    let edit_text = image_bf16_exact(&image_f32(&capture, "conditioner_edit")?)?;
    let t2i_rows = image_f32(&inputs, "t2i_rows")?;
    let edit_rows = image_f32(&inputs, "edit_rows")?;
    let step5_ref = image_f32(&capture, "dit_step5")?;
    let euler_ref = image_f32(&capture, "euler_step0")?;
    let edit_step_ref = image_f32(&capture, "dit_edit_step0")?;
    let edit_euler_ref = image_f32(&capture, "euler_edit_step0")?;
    ensure!(
        t2i_tags.len() >= 2
            && t2i_text.len() == t2i_tags.len() * image_spec.text_dim
            && edit_text.len() == edit_tags.len() * image_spec.text_dim
            && t2i_layout.image_indices.len() == image_rows
            && t2i_rows.len() == step0_ref.len()
            && step5_ref.len() == step0_ref.len()
            && euler_ref.len() == step0_ref.len()
            && edit_layout.image_indices.len() * width == edit_step_ref.len()
            && edit_rows.len() == edit_step_ref.len()
            && edit_euler_ref.len() == edit_step_ref.len()
            && t2i_rows.iter().any(|v| *v != 0.0)
            && edit_rows.iter().any(|v| *v != 0.0)
            && t2i_rows.iter().chain(&edit_rows).all(|v| v.is_finite()),
        "512 DiT fixture extents"
    );
    let source = t2i_layout.position_ids.clone();
    let image_at = &t2i_layout.image_indices;
    let n_image = image_at.len();
    let mut shifted_ids = source.clone();
    for i in 0..n_image {
        let to = image_at[i] as usize;
        let from = image_at[(i + 1) % n_image] as usize;
        shifted_ids[to][1] = source[from][1];
        shifted_ids[to][2] = source[from][2];
    }
    ensure!(
        n_image >= 2
            && shifted_ids != source
            && shifted_ids
                .iter()
                .zip(&source)
                .all(|(got, want)| got[0] == want[0])
            && t2i_layout
                .text_indices
                .iter()
                .all(|&row| shifted_ids[row as usize] == source[row as usize])
            && image_at.iter().enumerate().all(|(i, &row)| {
                let from = image_at[(i + 1) % n_image] as usize;
                let got = shifted_ids[row as usize];
                got[1] == source[from][1] && got[2] == source[from][2]
            }),
        "rope shift is not a one-patch image-row rotation"
    );
    let mut transposed_ids = source.clone();
    for &row in image_at {
        let row = row as usize;
        transposed_ids[row][1] = source[row][2];
        transposed_ids[row][2] = source[row][1];
    }
    ensure!(
        transposed_ids != source
            && transposed_ids
                .iter()
                .zip(&source)
                .all(|(got, want)| got[0] == want[0])
            && t2i_layout
                .text_indices
                .iter()
                .all(|&row| transposed_ids[row as usize] == source[row as usize])
            && image_at.iter().all(|&row| {
                let row = row as usize;
                transposed_ids[row][1] == source[row][2] && transposed_ids[row][2] == source[row][1]
            }),
        "spatial transpose is not (h, w) to (w, h)"
    );
    let schedule = ImageSchedule::published()?;
    let t2i_plan = AdalnPlan::from_tags(
        &t2i_layout.token_tags,
        &image_row_plan(&t2i_layout, &schedule)?,
    )?;
    let edit_plan = AdalnPlan::from_tags(
        &edit_layout.token_tags,
        &image_row_plan(&edit_layout, &schedule)?,
    )?;
    ensure!(
        t2i_plan.row_pairs.len() == 6 && edit_plan.row_pairs.len() == 6,
        "evaluation count"
    );
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image_spec)?;
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    println!("H3_IMAGE_DIT arch={:?} fp16={fp16}", device.info.arch);
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-image-dit-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let mut blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "MiniMax-H3-Image DiT gate".into())),
    )?;
    let mut defects = Vec::new();
    let rope = {
        let direct_steps = [0, 5, 0, 0];
        let [first_step, later_step, shifted_step, transposed_step] = direct_steps;
        let visits = t2i_plan.row_pairs.len() + direct_steps.len();
        let mut budget = H3Budget::sample(&device)?;
        let table = AdalnTable::build(&device, &mut blas, &dir, &manifest, &spec, &t2i_plan)?;
        budget.charge_device("adaln_table", table.device_bytes())?;
        let mut dit = ImageDit::new(
            (&device, &mut blas, &mut budget),
            (&spec, &image_spec),
            &t2i_layout,
            (&dir, &manifest),
            (placement, visits, false),
        )?;
        println!("H3_IMAGE_DIT setup=ok");
        let kernels = BlockKernels::new(&device)?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: 1.0,
        };
        let counts = (
            u32::try_from(t2i_plan.pairs.len())?,
            u32::try_from(t2i_plan.timesteps.len())?,
        );
        let rows_d = s.clone_htod(&t2i_rows)?;
        let text_d = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "image_text",
            &t2i_text,
        )?;
        let velocity = |context: &BlockContext,
                        head: usize,
                        text: &CudaSlice<bf16>,
                        dit: &mut ImageDit|
         -> Result<Vec<f32>> {
            let row_pairs = s.clone_htod(&t2i_plan.row_pairs[head])?;
            let row_timesteps = s.clone_htod(&t2i_plan.row_timesteps[head])?;
            dit.step(
                context,
                &table,
                counts,
                head,
                &ImageStepInputs {
                    image: &rows_d,
                    text,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
            )?;
            s.clone_dtoh(&dit.velocity)
                .context("copy DiT velocity to host")
        };
        let step0 = velocity(&context, first_step, &text_d, &mut dit)?;
        let residual = image_dit_residual(s, &dit)?;
        let euler_rows = s.clone_htod(&t2i_rows)?;
        dit.euler(s, &euler_rows, &schedule, first_step)?;
        let euler = s.clone_dtoh(&euler_rows)?;
        let step5 = velocity(&context, later_step, &text_d, &mut dit)?;
        let mut fresh = s.clone_htod(&t2i_rows)?;
        dit.sample(
            &context,
            (&table, &t2i_plan),
            &schedule,
            &mut fresh,
            &text_d,
            (None, None),
        )?;
        let sampled = s.clone_dtoh(&fresh)?;
        let changed = sampled.len() == t2i_rows.len()
            && sampled.iter().all(|v| v.is_finite())
            && sampled
                .iter()
                .zip(&t2i_rows)
                .any(|(got, want)| got.to_bits() != want.to_bits());
        for (name, candidate, reference) in [
            ("dit_step0", &step0, &step0_ref),
            ("dit_step5", &step5, &step5_ref),
            ("euler_step0", &euler, &euler_ref),
        ] {
            let cell = IMAGE_DIT_512
                .iter()
                .find(|cell| cell.name == name)
                .context(name)?;
            let (max_abs, rmse) = image_max_rmse(candidate, reference)?;
            let (tau_max, tau_rmse) = scored_image_tau(
                fp16,
                name,
                image_dit_tau(cell.cross_max_abs),
                image_dit_tau(cell.cross_rmse),
            );
            let ok =
                candidate.iter().all(|v| v.is_finite()) && max_abs <= tau_max && rmse <= tau_rmse;
            println!(
                "H3_IMAGE_DIT {name} max_abs={max_abs:.8e} rmse={rmse:.8e} tau_max={tau_max:.8e} tau_rmse={tau_rmse:.8e} within={ok}"
            );
            if !ok {
                defects.push(name);
            }
        }
        let shifted_table = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &shifted_ids);
        let transposed_table = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &transposed_ids);
        ensure!(
            shifted_table.len() == dit.rotary.len() && transposed_table.len() == dit.rotary.len(),
            "rotated rotary length {} {} {}",
            shifted_table.len(),
            transposed_table.len(),
            dit.rotary.len()
        );
        dit.rotary = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "image_rotary",
            &shifted_table,
        )?;
        let shift = velocity(&context, shifted_step, &text_d, &mut dit)?;
        dit.rotary = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "image_rotary",
            &transposed_table,
        )?;
        let control = velocity(&context, transposed_step, &text_d, &mut dit)?;
        let (shift_max, shift_rmse) = image_max_rmse(&shift, &step0_ref)?;
        let (shift_vs_max, shift_vs_rmse) = image_max_rmse(&shift, &step0)?;
        let (control_max, control_rmse) = image_max_rmse(&control, &step0_ref)?;
        let (versus_max, versus_rmse) = image_max_rmse(&control, &step0)?;
        let shift_rows = velocity_rows_changed(&source, &shifted_ids, image_at);
        let transpose_rows = velocity_rows_changed(&source, &transposed_ids, image_at);
        let (shift_changed_max, shift_changed_rmse, shift_changed_rows) =
            masked_row_distance(&shift, &step0, width, &shift_rows)?;
        let (control_changed_max, control_changed_rmse, control_changed_rows) =
            masked_row_distance(&control, &step0, width, &transpose_rows)?;
        if placement == Placement::Derived {
            drop(dit);
            let mut streamed_budget = H3Budget::sample(&device)?;
            let mut streamed = ImageDit::new(
                (&device, &mut blas, &mut streamed_budget),
                (&spec, &image_spec),
                &t2i_layout,
                (&dir, &manifest),
                (
                    Placement::Streamed,
                    crate::generate::prefill::placement_visits(schedule.timesteps.len(), 1)?,
                    false,
                ),
            )?;
            let context = BlockContext {
                s,
                blas: &blas,
                kernels: &kernels,
                spec: &spec,
                lora_scale: 1.0,
            };
            let clean = velocity(&context, 0, &text_d, &mut streamed)?;
            let clean_diff = residual.bit_diffs(&image_dit_residual(s, &streamed)?)?;
            let velocity_diff = clean
                .iter()
                .zip(&step0)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(
                clean.len() == step0.len() && clean_diff == 0 && velocity_diff == 0,
                "Streamed/Derived residual differences {clean_diff}, velocity differences {velocity_diff}"
            );
            let dense = streamed
                .tier
                .as_mut()
                .context("forced streamed tier missing")?
                .ready()?;
            ensure!(
                dense.plan.slots[1].is_some() && dense.plan.slots[1] == dense.plan.slots[3],
                "control requires layers 1 and 3 to reuse one slot"
            );
            // At the tail of layer 2 the layer-3 slot still holds layer 1.
            streamed.blocks[3].norm1.tensor.ptr = dense.pointer(3, 0, 2 * spec.hidden)?;
            let error =
                require_resident_norms(s, &streamed.blocks, &streamed.norm_out, spec.hidden)
                    .unwrap_err();
            ensure!(
                error
                    .to_string()
                    .contains("transformer_blocks.3.norm1.weight"),
                "wrong residency error: {error}"
            );
            velocity(&context, 0, &text_d, &mut streamed)?;
            let control = residual.bit_diffs(&image_dit_residual(s, &streamed)?)?;
            ensure!(
                control > 0,
                "full-block residual missed the next-slot norm read"
            );
            println!(
                "H3_GATED_STREAMED_GATE PASS layers={} residual_elements={} residual_diff={clean_diff} velocity_diff={velocity_diff} next_slot_control={control}",
                streamed.blocks.len(),
                residual.len()
            );
        }
        RopeControl {
            shift_max,
            shift_rmse,
            shift_vs_max,
            shift_vs_rmse,
            shift_changed_max,
            shift_changed_rmse,
            shift_changed_rows,
            control_max,
            control_rmse,
            versus_max,
            versus_rmse,
            control_changed_max,
            control_changed_rmse,
            control_changed_rows,
            sample_changed: changed,
        }
    };
    {
        let mut budget = H3Budget::sample(&device)?;
        let table = AdalnTable::build(&device, &mut blas, &dir, &manifest, &spec, &edit_plan)?;
        budget.charge_device("adaln_table", table.device_bytes())?;
        let mut dit = ImageDit::new(
            (&device, &mut blas, &mut budget),
            (&spec, &image_spec),
            &edit_layout,
            (&dir, &manifest),
            (
                placement,
                crate::generate::prefill::placement_visits(schedule.timesteps.len(), 1)?,
                false,
            ),
        )?;
        let kernels = BlockKernels::new(&device)?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: 1.0,
        };
        let counts = (
            u32::try_from(edit_plan.pairs.len())?,
            u32::try_from(edit_plan.timesteps.len())?,
        );
        let rows_d = s.clone_htod(&edit_rows)?;
        let text_d = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "image_text",
            &edit_text,
        )?;
        let row_pairs = s.clone_htod(&edit_plan.row_pairs[0])?;
        let row_timesteps = s.clone_htod(&edit_plan.row_timesteps[0])?;
        dit.step(
            &context,
            &table,
            counts,
            0,
            &ImageStepInputs {
                image: &rows_d,
                text: &text_d,
                row_pairs: &row_pairs,
                row_timesteps: &row_timesteps,
            },
        )?;
        let step0 = s.clone_dtoh(&dit.velocity)?;
        dit.euler(s, &rows_d, &schedule, 0)?;
        let euler = s.clone_dtoh(&rows_d)?;
        let prefix = edit_layout.reference_rows * width;
        let reference_exact = euler[..prefix]
            .iter()
            .zip(&edit_rows[..prefix])
            .all(|(got, want)| got.to_bits() == want.to_bits());
        println!("H3_IMAGE_DIT euler_edit_reference_rows exact={reference_exact}");
        if !reference_exact {
            defects.push("euler_edit_reference_rows");
        }
        for (name, candidate, reference) in [
            ("dit_edit_step0", &step0, &edit_step_ref),
            ("euler_edit_step0", &euler, &edit_euler_ref),
        ] {
            let cell = IMAGE_DIT_512
                .iter()
                .find(|cell| cell.name == name)
                .context(name)?;
            let (max_abs, rmse) = if name == "dit_edit_step0" {
                edit_generated_distance(candidate, reference, width, edit_layout.reference_rows)?
            } else {
                image_max_rmse(candidate, reference)?
            };
            let (tau_max, tau_rmse) = scored_image_tau(
                fp16,
                name,
                image_dit_tau(cell.cross_max_abs),
                image_dit_tau(cell.cross_rmse),
            );
            let ok = candidate.iter().all(|v| v.is_finite())
                && velocity_within(max_abs, rmse, tau_max, tau_rmse);
            println!(
                "H3_IMAGE_DIT {name} max_abs={max_abs:.8e} rmse={rmse:.8e} tau_max={tau_max:.8e} tau_rmse={tau_rmse:.8e} within={ok}"
            );
            if !ok {
                defects.push(name);
            }
        }
        let image_rows = edit_step_ref.len() / width;
        ensure!(
            edit_layout.reference_rows > 0 && edit_layout.reference_rows < image_rows,
            "edit velocity split reference_rows={} image_rows={image_rows}",
            edit_layout.reference_rows
        );
        for (part, start, end) in [
            ("reference", 0, edit_layout.reference_rows),
            ("generated", edit_layout.reference_rows, image_rows),
        ] {
            let (rows, max_abs, rmse, argmax_row, above4) =
                image_part_distance(&step0, &edit_step_ref, width, start, end)?;
            println!(
                "H3_IMAGE_DIT dit_edit_step0_part {part} rows={rows} max_abs={max_abs:.8e} rmse={rmse:.8e} argmax_row={argmax_row} above4={above4}"
            );
        }
    }
    fs::remove_dir_all(&runtime)?;
    let step0_cell = IMAGE_DIT_512
        .iter()
        .find(|cell| cell.name == "dit_step0")
        .context("dit_step0")?;
    let tau_max = image_dit_tau(step0_cell.cross_max_abs);
    let tau_rmse = image_dit_tau(step0_cell.cross_rmse);
    let (bar_max, bar_rmse, shift_gt, caught) = if fp16 {
        (
            tau_max,
            tau_rmse,
            fp16_rope_changed_rows_separate(
                rope.shift_changed_max,
                rope.shift_changed_rmse,
                tau_max,
                tau_rmse,
            ),
            fp16_rope_changed_rows_separate(
                rope.control_changed_max,
                rope.control_changed_rmse,
                tau_max,
                tau_rmse,
            ),
        )
    } else {
        let bar_max = 3.0 * tau_max;
        let bar_rmse = 3.0 * tau_rmse;
        (
            bar_max,
            bar_rmse,
            rope.shift_max > bar_max && rope.shift_rmse > bar_rmse,
            rope.control_max > bar_max && rope.control_rmse > bar_rmse,
        )
    };
    println!(
        "H3_IMAGE_DIT rope_shift max_abs={:.8e} rmse={:.8e} vs_step0_max={:.8e} vs_step0_rmse={:.8e} changed_rows={} changed_max={:.8e} changed_rmse={:.8e} bar_max={bar_max:.8e} bar_rmse={bar_rmse:.8e} gt={shift_gt} sample_changed={}",
        rope.shift_max,
        rope.shift_rmse,
        rope.shift_vs_max,
        rope.shift_vs_rmse,
        rope.shift_changed_rows,
        rope.shift_changed_max,
        rope.shift_changed_rmse,
        rope.sample_changed
    );
    println!(
        "H3_IMAGE_DIT rope_transpose max_abs={:.8e} rmse={:.8e} vs_step0_max={:.8e} vs_step0_rmse={:.8e} changed_rows={} changed_max={:.8e} changed_rmse={:.8e} bar_max={bar_max:.8e} bar_rmse={bar_rmse:.8e} gt={caught} sample_changed={}",
        rope.control_max,
        rope.control_rmse,
        rope.versus_max,
        rope.versus_rmse,
        rope.control_changed_rows,
        rope.control_changed_max,
        rope.control_changed_rmse,
        rope.sample_changed
    );
    if fp16 {
        ensure!(
            shift_gt,
            "rope-shift control stayed within the dit_step0 tau on changed rows"
        );
    }
    ensure!(
        caught,
        "rope-transpose control stayed within {}",
        if fp16 {
            "the dit_step0 tau on changed rows"
        } else {
            "3x tau"
        }
    );
    ensure!(rope.sample_changed, "image sample left the input unchanged");
    ensure!(
        defects.is_empty(),
        "H3_IMAGE_DIT_GATE DEFECT cells outside the frozen taus: {defects:?}"
    );
    println!("H3_IMAGE_DIT_GATE PASS cells=5 control=FAIL_AS_REQUIRED");
    Ok(())
}

struct Image4096Cell {
    name: &'static str,
    tau_max: f64,
    tau_rmse: f64,
}

/// 4096 taus, `max(2 * worst pair, 1e-6)` of the four arms. The frozen reference is the G4 sdpa B=1 arm.
const IMAGE_DIT_4096: &[Image4096Cell] = &[
    Image4096Cell {
        name: "dit_step0",
        tau_max: 1.0555169582366943,
        tau_rmse: 0.10097579439649207,
    },
    Image4096Cell {
        name: "dit_step5",
        tau_max: 2.0533370971679688,
        tau_rmse: 0.10246208378706335,
    },
    Image4096Cell {
        name: "euler_step0",
        tau_max: 1.6550288200378418,
        tau_rmse: 0.3006873726360839,
    },
];

fn image_f32_shaped(
    file: &SafeTensors<'_>,
    name: &str,
    rows: usize,
    width: usize,
) -> Result<Vec<f32>> {
    let view = file.tensor(name).with_context(|| format!("lacks {name}"))?;
    let shape = view.shape();
    ensure!(
        shape == [rows, width] || shape == [1, rows, width],
        "{name} shape {shape:?}"
    );
    let values = image_f32(file, name)?;
    ensure!(
        values.len() == rows * width && values.iter().all(|v| v.is_finite()),
        "{name} length {} or a non-finite value",
        values.len()
    );
    Ok(values)
}

/// Canvas 4096, latent 256, 16384 image rows, S=16391. Placement is `Derived`.
/// Step 0, Euler of a copy of those rows, then step 5. The reference is the G4 sdpa B=1 arm.
/// Every image row swaps `(h, w)` to `(w, h)`.
/// On sm >= 80 the control bar is `3 * tau` against the BF16 reference.
/// On sm < 80 a `dit_*` cell uses the prod64 floor. Euler stays on the frozen 4096 tau.
/// On sm < 80 the transpose must differ from the unshifted candidate by more than that floor.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE, FF_H3_IMAGE_4096"]
fn image_dit_4096_matches_the_frozen_cells() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let path = |key: &str| -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(key).with_context(|| format!("{key} missing"))?,
        ))
    };
    let model = path("FF_H3_IMAGE")?;
    let fixture = path("FF_H3_IMAGE_4096")?;
    let image_spec = ImageSpec::read(&model)?;
    let spec = image_spec.to_h3_spec();
    let width = image_spec.row_width();
    let tokens = 128usize;
    let latent = tokens * image_spec.patch[1];
    ensure!(
        width == 96 && latent == 256 && image_spec.patch == [1, 2, 2],
        "4096 image geometry width={width} latent={latent} patch={:?}",
        image_spec.patch
    );
    let image_rows = tokens * tokens;
    let capture_map = mapped(&fixture)?;
    let capture = SafeTensors::deserialize(&capture_map)?;
    let tags = image_tags(&capture, "conditioner_t2i_tags")?;
    let text_view = capture.tensor("conditioner_t2i")?;
    ensure!(
        tags.len() == 7
            && tags
                .iter()
                .all(|&tag| tag == crate::models::minimax_h3::TEXT_TAG)
            && (text_view.shape() == [1, 7, image_spec.text_dim]
                || text_view.shape() == [7, image_spec.text_dim]),
        "conditioner tags {:?} text {:?}",
        tags,
        text_view.shape()
    );
    let text = image_bf16_exact(&image_f32(&capture, "conditioner_t2i")?)?;
    let rows_host = image_f32_shaped(&capture, "t2i_rows", image_rows, width)?;
    let step0_ref = image_f32_shaped(&capture, "dit_step0", image_rows, width)?;
    let step5_ref = image_f32_shaped(&capture, "dit_step5", image_rows, width)?;
    let euler_ref = image_f32_shaped(&capture, "euler_step0", image_rows, width)?;
    ensure!(
        text.len() == tags.len() * image_spec.text_dim && rows_host.iter().any(|v| *v != 0.0),
        "4096 fixture extents"
    );
    let layout = image_layout(&image_spec, &tags, &[], latent, latent)?;
    ensure!(
        layout.rows() == tags.len() + image_rows
            && layout.image_indices.len() == image_rows
            && layout.text_indices.len() == tags.len()
            && layout.reference_rows == 0,
        "4096 layout extents"
    );
    ensure!(
        layout
            .text_indices
            .iter()
            .enumerate()
            .all(|(k, &row)| { layout.position_ids[row as usize] == [k as f64, 0.0, 0.0] }),
        "text position ids"
    );
    ensure!(
        (0..tokens).all(|h| {
            (0..tokens).all(|w| {
                let id = layout.position_ids[tags.len() + h * tokens + w];
                id[0] == tags.len() as f64 && id[1] == h as f64 * 0.25 && id[2] == w as f64 * 0.25
            })
        }),
        "spatial position ids"
    );
    let source = layout.position_ids.clone();
    let mut transposed_ids = source.clone();
    for &row in &layout.image_indices {
        let row = row as usize;
        transposed_ids[row][1] = source[row][2];
        transposed_ids[row][2] = source[row][1];
    }
    ensure!(
        transposed_ids != source
            && transposed_ids
                .iter()
                .zip(&source)
                .all(|(got, want)| got[0] == want[0])
            && layout
                .text_indices
                .iter()
                .all(|&row| transposed_ids[row as usize] == source[row as usize])
            && layout.image_indices.iter().all(|&row| {
                let row = row as usize;
                transposed_ids[row][1] == source[row][2] && transposed_ids[row][2] == source[row][1]
            }),
        "spatial transpose is not (h, w) to (w, h)"
    );
    let schedule = ImageSchedule::published()?;
    let row_plan = AdalnPlan::from_tags(&layout.token_tags, &image_row_plan(&layout, &schedule)?)?;
    ensure!(row_plan.row_pairs.len() == 6, "evaluation count");
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image_spec)?;
    let device = Device::new(0)?;
    let sizing = super::super::dense_sizing(
        &dir,
        &manifest,
        spec.layers,
        device.info.arch.fp16_stored_half(),
    )?;
    let owned =
        spec.layers * 2 * (2 * spec.hidden + 2 * spec.head_dim) + sizing.staging + sizing.transient;
    let fp16 = device.info.arch.fp16_stored_half();
    println!("H3_IMAGE_4096 arch={:?} fp16={fp16}", device.info.arch);
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-image-dit-4096-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let mut blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "MiniMax-H3-Image 4096 DiT gate".into())),
    )?;
    let table = AdalnTable::build(&device, &mut blas, &dir, &manifest, &spec, &row_plan)?;
    let visits = crate::generate::prefill::placement_visits(schedule.timesteps.len(), 1)?;
    let counts = (
        u32::try_from(row_plan.pairs.len())?,
        u32::try_from(row_plan.timesteps.len())?,
    );
    let rows_d = s.clone_htod(&rows_host)?;
    let text_d = upload_runtime_half(s, device.info.arch.fp16_stored_half(), "image_text", &text)?;
    let mut defects = Vec::new();
    let mut score = |mode: Placement,
                     name: &'static str,
                     candidate: &[f32],
                     reference: &[f32]|
     -> Result<()> {
        ensure!(
            candidate.len() == image_rows * width && candidate.iter().all(|v| v.is_finite()),
            "{mode:?} {name} length {} or a non-finite value",
            candidate.len()
        );
        let cell = IMAGE_DIT_4096
            .iter()
            .find(|cell| cell.name == name)
            .context(name)?;
        let (max_abs, rmse) = image_max_rmse(candidate, reference)?;
        let (tau_max, tau_rmse) = scored_image_tau(fp16, name, cell.tau_max, cell.tau_rmse);
        let ok = max_abs <= tau_max && rmse <= tau_rmse;
        println!(
            "H3_IMAGE_4096 mode={mode:?} {name} max_abs={max_abs:.8e} rmse={rmse:.8e} tau_max={tau_max:.8e} tau_rmse={tau_rmse:.8e} within={ok}"
        );
        if !ok {
            defects.push(name);
        }
        Ok(())
    };
    let mut control_metrics = None;
    for placement in [Placement::Derived, Placement::Streamed] {
        let mut budget = H3Budget::sample(&device)?;
        let mut dit = ImageDit::new(
            (&device, &mut blas, &mut budget),
            (&spec, &image_spec),
            &layout,
            (&dir, &manifest),
            (placement, visits, false),
        )?;
        let kernels = BlockKernels::new(&device)?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: 1.0,
        };
        {
            let facts = dit.placement;
            ensure!(
                facts.largest_bytes == sizing.largest && facts.owned_bytes == owned,
                "placement facts differ from the image block sizes"
            );
            if placement == Placement::Streamed || dit.tier.is_some() {
                let dense = dit
                    .tier
                    .as_ref()
                    .map(|tier| &tier.dense)
                    .context("4096 placement kept every block resident")?;
                ensure!(
                    facts.host_available_bytes.is_some() && dense.plan.slot_bytes > 0,
                    "4096 placement kept every block resident"
                );
                let slot_count = dense
                    .plan
                    .slots
                    .iter()
                    .flatten()
                    .copied()
                    .max()
                    .map(|index| index + 1)
                    .context("4096 placement kept every block resident")?;
                let sample_transient = layout.image_indices.len() * image_spec.row_width() * 4
                    + layout.text_indices.len() * spec.text_dim * 2
                    + layout.rows() * 2 * std::mem::size_of::<u32>();
                let sample_charged =
                    stored_allocation_bytes(sample_transient, budget.device_granularity)?;
                let replay_budget = replay_budget_from_facts(facts, &budget)?;
                let (plan, again) = super::super::plan_dense_layers(
                    (
                        &sizing.layers,
                        &sizing.source_layers,
                        sizing.largest,
                        owned,
                        sample_charged,
                    ),
                    placement,
                    &replay_budget,
                    slot_count,
                    ReadKind::Bounce.calibrate(&dir, &manifest, None)?.workers,
                    visits,
                )?;
                let resident = plan.slots.iter().filter(|slot| slot.is_none()).count();
                let host = plan.host.iter().filter(|flag| **flag).count();
                let disk = plan
                    .slots
                    .iter()
                    .zip(&plan.host)
                    .filter(|(slot, flag)| slot.is_some() && !**flag)
                    .count();
                let streamed = sizing
                    .source_layers
                    .iter()
                    .zip(&plan.slots)
                    .filter(|(_, slot)| slot.is_some())
                    .map(|(bytes, _)| *bytes)
                    .sum::<usize>();
                let host_available = facts
                    .host_available_bytes
                    .context("4096 placement kept every block resident")?;
                println!(
                    "H3_IMAGE_4096_PLACEMENT mode={placement:?} resident={resident} host={host} disk={disk} free_bytes={} total_bytes={} device_budget={} host_budget={} slot_bytes={} host_available_bytes={host_available}",
                    facts.free_bytes,
                    facts.total_bytes,
                    facts.device_budget,
                    facts.host_budget,
                    plan.slot_bytes
                );
                ensure!(
                    again.device_budget == facts.device_budget
                        && again.host_budget == facts.host_budget
                        && plan.slots == dense.plan.slots
                        && plan.host == dense.plan.host
                        && plan.slot_bytes == dense.plan.slot_bytes
                        && plan.resident_bytes == dense.plan.resident_bytes
                        && plan.host_bytes == dense.plan.host_bytes
                        && plan.disk_bytes == dense.plan.disk_bytes,
                    "derived placement disagrees with the live free bytes"
                );
                if facts.host_budget >= streamed {
                    ensure!(plan.disk_bytes == 0, "host budget holds the spill");
                }
            } else {
                println!(
                    "H3_IMAGE_4096_PLACEMENT mode={placement:?} resident={} host=0 disk=0 free_bytes={} total_bytes={} device_budget={} host_budget={} slot_bytes=0 host_available_bytes={}",
                    spec.layers,
                    facts.free_bytes,
                    facts.total_bytes,
                    facts.device_budget,
                    facts.host_budget,
                    facts.host_available_bytes.unwrap_or(0)
                );
            }
        }
        let velocity = |head: usize, dit: &mut ImageDit| -> Result<Vec<f32>> {
            let row_pairs = s.clone_htod(&row_plan.row_pairs[head])?;
            let row_timesteps = s.clone_htod(&row_plan.row_timesteps[head])?;
            dit.step(
                &context,
                &table,
                counts,
                head,
                &ImageStepInputs {
                    image: &rows_d,
                    text: &text_d,
                    row_pairs: &row_pairs,
                    row_timesteps: &row_timesteps,
                },
            )?;
            s.clone_dtoh(&dit.velocity)
                .context("copy DiT velocity to host")
        };
        let step0 = velocity(0, &mut dit)?;
        score(placement, "dit_step0", &step0, &step0_ref)?;
        let euler_rows = s.clone_htod(&rows_host)?;
        dit.euler(s, &euler_rows, &schedule, 0)?;
        let euler = s.clone_dtoh(&euler_rows)?;
        score(placement, "euler_step0", &euler, &euler_ref)?;
        let step5 = velocity(5, &mut dit)?;
        score(placement, "dit_step5", &step5, &step5_ref)?;
        if placement == Placement::Derived {
            let transposed = rotary_rows(spec.rope_freq_dim, spec.rope_theta, &transposed_ids);
            ensure!(
                transposed.len() == dit.rotary.len(),
                "transposed rotary length {} {}",
                transposed.len(),
                dit.rotary.len()
            );
            dit.rotary = upload_runtime_half(
                s,
                device.info.arch.fp16_stored_half(),
                "image_rotary",
                &transposed,
            )?;
            let control = velocity(0, &mut dit)?;
            ensure!(
                control.len() == image_rows * width && control.iter().all(|v| v.is_finite()),
                "rope_transpose length {} or a non-finite value",
                control.len()
            );
            control_metrics = Some((
                image_max_rmse(&control, &step0_ref)?,
                image_max_rmse(&control, &step0)?,
            ));
        }
    }
    drop(score);
    drop(table);
    drop(blas);
    fs::remove_dir_all(&runtime)?;
    let ((control_max, control_rmse), (versus_max, versus_rmse)) =
        control_metrics.context("rope_transpose control missing")?;
    let step0_cell = IMAGE_DIT_4096
        .iter()
        .find(|cell| cell.name == "dit_step0")
        .context("dit_step0")?;
    let (bar_max, bar_rmse, caught) = if fp16 {
        let (bar_max, bar_rmse) = fp16_dit_bound();
        (
            bar_max,
            bar_rmse,
            versus_max > bar_max && versus_rmse > bar_rmse,
        )
    } else {
        let bar_max = 3.0 * step0_cell.tau_max;
        let bar_rmse = 3.0 * step0_cell.tau_rmse;
        (
            bar_max,
            bar_rmse,
            control_max > bar_max && control_rmse > bar_rmse,
        )
    };
    println!(
        "H3_IMAGE_4096 rope_transpose max_abs={control_max:.8e} rmse={control_rmse:.8e} vs_step0_max={versus_max:.8e} vs_step0_rmse={versus_rmse:.8e} bar_max={bar_max:.8e} bar_rmse={bar_rmse:.8e} gt={caught}"
    );
    ensure!(
        caught,
        "rope-transpose control stayed within {}",
        if fp16 { "the FP16 floor" } else { "3x tau" }
    );
    ensure!(
        defects.is_empty(),
        "H3_IMAGE_4096_GATE DEFECT cells outside the frozen taus: {defects:?}"
    );
    println!("H3_IMAGE_4096_GATE PASS cells=3 control=FAIL_AS_REQUIRED");
    Ok(())
}

/// Canvas 2048, latent 128, 4096 image rows. Placement is `Streamed`.
/// One step of constant 0.1. The velocity is finite. Two device slots and no resident block.
/// Host pins follow the sensed host budget. The counted re-read is `disk_layers * slot_bytes * 6`.
#[cfg(feature = "cuda")]
fn verify_image_2048_qualification(
    runtime: &Path,
    blas: &Blas,
    dit: &ImageDit,
    spec: &H3Spec,
    text_rows: usize,
) -> Result<()> {
    use crate::backend::setup::{LinearShape, LtAlgorithm};
    let rows = dit.work.rows;
    let chunk = dit.work.chunk;
    let tail = rows % chunk;
    let attn_width = spec.heads * spec.head_dim;
    let base_family = blas.bf16_row_family();
    let mut cached = BTreeMap::new();
    for entry in fs::read_dir(runtime)? {
        let path = entry?.path();
        if !path
            .file_name()
            .and_then(|v| v.to_str())
            .is_some_and(|name| name.starts_with("dense-v1-") && name.ends_with(".json"))
        {
            continue;
        }
        let record: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
        let descriptor = &record["descriptor"];
        let shape: LinearShape = serde_json::from_value(descriptor["shape"].clone())?;
        let family = descriptor["family"]
            .as_bool()
            .context("dense-v1 descriptor family missing")?;
        ensure!(
            cached.insert((shape, family), record).is_none(),
            "duplicate dense-v1 entry for {shape:?} family={family}"
        );
    }
    let mut expected = vec![
        (
            "Q",
            LinearShape {
                rows,
                output: attn_width,
                input: spec.hidden,
            },
            false,
            false,
        ),
        (
            "OUT",
            LinearShape {
                rows,
                output: spec.hidden,
                input: attn_width,
            },
            false,
            false,
        ),
    ];
    for m in [chunk, tail].into_iter().filter(|&n| n > 0) {
        expected.push((
            "FF_IN",
            LinearShape {
                rows: m,
                output: 2 * spec.ffn,
                input: spec.hidden,
            },
            base_family,
            m == chunk,
        ));
        expected.push((
            "FF_OUT",
            LinearShape {
                rows: m,
                output: spec.hidden,
                input: spec.ffn,
            },
            base_family,
            m == chunk,
        ));
    }
    let mut family_winners = BTreeMap::new();
    for (role, shape, family, is_chunk) in expected {
        let record = cached
            .remove(&(shape, family))
            .with_context(|| format!("missing dense-v1 record for {role} {shape:?}"))?;
        let h = (rows - 1) / 1024 * 1024 + 1;
        if chunk == rows && h < rows {
            let anchor = cached
                .remove(&(LinearShape { rows: h, ..shape }, family))
                .context("missing dense-v1 image anchor")?;
            ensure!(
                anchor["anchor_rows"].is_null()
                    && anchor["minimum_of"] == 5
                    && record["minimum_of"] == 5
                    && ((record["anchor_rows"] == h
                        && record["algorithm"] == anchor["algorithm"]
                        && record["medians_ms"] == anchor["medians_ms"])
                        || record["anchor_rejection"][0] == anchor["algorithm"]),
                "{role} anchor selection mismatch"
            );
        }
        let incumbent: LtAlgorithm = serde_json::from_value(record["incumbent"].clone())?;
        let algorithm: LtAlgorithm = serde_json::from_value(record["algorithm"].clone())?;
        let margin = record["challenger_margin"].as_f64();
        let medians: Vec<(LtAlgorithm, f32)> =
            serde_json::from_value(record["medians_ms"].clone())?;
        let inc_ms = medians.first().map_or(0.0, |v| v.1);
        let win_ms = medians
            .iter()
            .find(|(a, _)| *a == algorithm)
            .map_or(0.0, |v| v.1);
        ensure!(
            blas.dense_parent_count(shape, family) == 1
                && blas.dense_parent_count(shape, !family) == 0,
            "{role} dense parent count mismatch for {shape:?} family={family}"
        );
        let installed = if family {
            let winner = if is_chunk {
                family_winners.insert((shape.output, shape.input), algorithm);
                algorithm
            } else {
                *family_winners
                    .get(&(shape.output, shape.input))
                    .context("missing chunk family winner")?
            };
            let current = blas.row_family_identity(shape)?;
            ensure!(
                current == winner,
                "{role} family plan mismatch at {} rows: {current:?} != {winner:?}",
                shape.rows
            );
            if is_chunk {
                let text_shape = LinearShape {
                    rows: text_rows,
                    output: shape.output,
                    input: shape.input,
                };
                let text_current = blas.row_family_identity(text_shape)?;
                ensure!(
                    text_current == winner,
                    "{role} text refiner family plan mismatch: {text_current:?} != {winner:?}"
                );
            }
            Some(current)
        } else {
            None
        };
        println!(
            "H3_IMAGE_2048_QUALIFY role={role} rows={} output={} input={} family={family} chunk={chunk} tail={tail} adopted={} margin={margin:?} inc_ms={inc_ms:.3} win_ms={win_ms:.3} incumbent={incumbent:?} algorithm={algorithm:?} installed={installed:?}",
            shape.rows,
            shape.output,
            shape.input,
            algorithm != incumbent
        );
    }
    ensure!(
        cached.is_empty(),
        "unexpected dense-v1 entries: {}",
        cached.len()
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_H3_IMAGE"]
fn image_dit_2048_streamed_admission() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = PathBuf::from(std::env::var_os("FF_H3_IMAGE").context("FF_H3_IMAGE missing")?);
    let image_spec = ImageSpec::read(&model)?;
    let spec = image_spec.to_h3_spec();
    let width = image_spec.row_width();
    let tokens = 64usize;
    let latent = tokens * image_spec.patch[1];
    ensure!(
        width == 96 && latent == 128 && image_spec.patch == [1, 2, 2] && spec.layers == 50,
        "2048 image geometry width={width} latent={latent} layers={} patch={:?}",
        spec.layers,
        image_spec.patch
    );
    let image_rows = tokens * tokens;
    let tags = vec![TEXT_TAG; 7];
    let text = vec![bf16::from_f32(0.1); tags.len() * image_spec.text_dim];
    let rows_host = vec![0.1f32; image_rows * width];
    let layout = image_layout(&image_spec, &tags, &[], latent, latent)?;
    ensure!(
        layout.image_indices.len() == image_rows
            && layout.text_indices.len() == tags.len()
            && layout.reference_rows == 0,
        "2048 layout extents"
    );
    let schedule = ImageSchedule::published()?;
    let row_plan = AdalnPlan::from_tags(&layout.token_tags, &image_row_plan(&layout, &schedule)?)?;
    let steps = row_plan.row_pairs.len();
    ensure!(steps == 6, "evaluation count");
    let dir = model.join("transformer_diffusers");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_image_manifest(&image_spec)?;
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-image-2048-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let mut blas = open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(true, "MiniMax-H3-Image 2048 admission".into())),
        )?;
        let visits = crate::generate::prefill::placement_visits(schedule.timesteps.len(), 1)?;
        let mut budget = H3Budget::sample(&device)?;
        let table = AdalnTable::build(&device, &mut blas, &dir, &manifest, &spec, &row_plan)?;
        budget.charge_device("adaln_table", table.device_bytes())?;
        let mut dit = ImageDit::new(
            (&device, &mut blas, &mut budget),
            (&spec, &image_spec),
            &layout,
            (&dir, &manifest),
            (Placement::Streamed, visits, false),
        )?;
        #[cfg(feature = "cuda")]
        if !fp16 {
            verify_image_2048_qualification(&runtime, &blas, &dit, &spec, tags.len())?;
        }
        let host_budget = dit.placement.host_budget;
        let plan = dit
            .tier
            .as_ref()
            .context("2048 streamed tier missing")?
            .dense
            .plan
            .clone();
        let host_pins = plan.host.iter().filter(|flag| **flag).count();
        let disk_layers = plan
            .slots
            .iter()
            .zip(&plan.host)
            .filter(|(slot, flag)| slot.is_some() && !**flag)
            .count();
        let resident = plan.slots.iter().filter(|slot| slot.is_none()).count();
        let slot_n = plan
            .slots
            .iter()
            .flatten()
            .copied()
            .max()
            .map(|index| index + 1)
            .context("2048 streamed slots missing")?;
        let reread = disk_layers
            .checked_mul(plan.slot_bytes)
            .and_then(|bytes| bytes.checked_mul(steps))
            .context("2048 re-read bytes overflow")?;
        println!(
            "H3_IMAGE_2048_PLACEMENT arch={:?} fp16={fp16} resident={resident} resident_bytes={} host_pins={host_pins} disk_layers={disk_layers} slot_bytes={} slot_count={slot_n} host_bytes={} disk_bytes={} host_budget={host_budget} visits={visits} reread_bytes={reread}",
            device.info.arch,
            plan.resident_bytes,
            plan.slot_bytes,
            plan.host_bytes,
            plan.disk_bytes
        );
        ensure!(
            plan.slot_bytes == 770_703_360
                && plan.resident_bytes == 0
                && resident == 0
                && slot_n == 2
                && host_pins + disk_layers == spec.layers,
            "2048 streamed placement slot_bytes={} resident_bytes={} resident={resident} slots={slot_n} host_pins={host_pins} disk_layers={disk_layers}",
            plan.slot_bytes,
            plan.resident_bytes
        );
        let kernels = BlockKernels::new(&device)?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: 1.0,
        };
        let counts = (
            u32::try_from(row_plan.pairs.len())?,
            u32::try_from(row_plan.timesteps.len())?,
        );
        let rows_d = s.clone_htod(&rows_host)?;
        let text_d =
            upload_runtime_half(s, device.info.arch.fp16_stored_half(), "image_text", &text)?;
        let row_pairs = s.clone_htod(&row_plan.row_pairs[0])?;
        let row_timesteps = s.clone_htod(&row_plan.row_timesteps[0])?;
        dit.step(
            &context,
            &table,
            counts,
            0,
            &ImageStepInputs {
                image: &rows_d,
                text: &text_d,
                row_pairs: &row_pairs,
                row_timesteps: &row_timesteps,
            },
        )?;
        let velocity = s.clone_dtoh(&dit.velocity)?;
        drop(dit);
        ensure!(
            velocity.len() == image_rows * width && velocity.iter().all(|value| value.is_finite()),
            "2048 velocity length {} or a non-finite value",
            velocity.len()
        );
        println!(
            "H3_IMAGE_2048_ADMISSION finite=true rows={image_rows} width={width} arch={:?} fp16={fp16}",
            device.info.arch
        );
        Ok(())
    })();
    let cleanup = fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    Ok(())
}

struct ImageE2eCell {
    name: &'static str,
    tau_max: f64,
    tau_rmse: f64,
    tau_rel: f64,
    gate_max: bool,
    gate_rmse: bool,
    gate_rel: bool,
    uncross_max: f64,
    uncross_rmse: f64,
}

/// Taus are `max(2 * pair, 1e-6)`. t2i_conditioner and t2i cell (b) are the 2026-11-13 isolated correction.
/// Edit and RGB frozen taus are from the 2026-11-12 recapture.
/// 2026-11-22 erratum: CUDA conditioner max_abs allows the larger of the frozen tau and one BF16 ULP at each reference magnitude.
/// t2i `uncross_*` is the isolated arm-A versus MATH pair. It is 0 when a cell has no uncross figure.
/// `gate_max` is false where the max_abs tau exceeds rms(arm A).
const IMAGE_E2E: &[ImageE2eCell] = &[
    #[cfg(not(feature = "rocm"))]
    ImageE2eCell {
        name: "t2i_conditioner",
        tau_max: 4.0,
        tau_rmse: 0.11145047448683923,
        tau_rel: 0.0013261567336856647,
        gate_max: true,
        gate_rmse: true,
        gate_rel: true,
        uncross_max: 0.0,
        uncross_rmse: 0.0,
    },
    // 2026-11-21 ROCm: 2 * ROCm PyTorch BF16 (hipBLASLt) vs arm-A at `[0,0,731]` (`15680` vs `15744`, 1 BF16 ULP = 64.0).
    #[cfg(feature = "rocm")]
    ImageE2eCell {
        name: "t2i_conditioner",
        tau_max: 128.0,
        tau_rmse: 0.72555,
        tau_rel: 0.008634,
        gate_max: true,
        gate_rmse: true,
        gate_rel: true,
        uncross_max: 0.0,
        uncross_rmse: 0.0,
    },
    ImageE2eCell {
        name: "edit_conditioner",
        tau_max: 1.408e3,
        tau_rmse: 1.2445085138788345e+00,
        tau_rel: 1.0412441562422288e-01,
        gate_max: false,
        gate_rmse: true,
        gate_rel: true,
        uncross_max: 0.0,
        uncross_rmse: 0.0,
    },
    ImageE2eCell {
        name: "t2i_step0",
        tau_max: 0.02681148052215576,
        tau_rmse: 0.0015735558732471566,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.011798381805419922,
        uncross_rmse: 0.0006590668803632128,
    },
    ImageE2eCell {
        name: "t2i_step1",
        tau_max: 0.12804865837097168,
        tau_rmse: 0.0056322554985020635,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.06402432918548584,
        uncross_rmse: 0.0028161277492510317,
    },
    ImageE2eCell {
        name: "t2i_step2",
        tau_max: 0.27604198455810547,
        tau_rmse: 0.007397312102626611,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.13802099227905273,
        uncross_rmse: 0.0036986560513133054,
    },
    ImageE2eCell {
        name: "t2i_step3",
        tau_max: 0.2156376838684082,
        tau_rmse: 0.005701600502433918,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.1078188419342041,
        uncross_rmse: 0.002850800251216959,
    },
    ImageE2eCell {
        name: "t2i_step4",
        tau_max: 0.3148576021194458,
        tau_rmse: 0.0060046395838299835,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.1574288010597229,
        uncross_rmse: 0.0030023197919149917,
    },
    ImageE2eCell {
        name: "t2i_step5",
        tau_max: 0.1341700553894043,
        tau_rmse: 0.00342396006666815,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.06708502769470215,
        uncross_rmse: 0.001711980033334075,
    },
    ImageE2eCell {
        name: "t2i_latent",
        tau_max: 0.1341700553894043,
        tau_rmse: 0.00342396006666815,
        tau_rel: 0.0,
        gate_max: true,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.06708502769470215,
        uncross_rmse: 0.001711980033334075,
    },
    // 2026-12-31: edit_step0 gated across 8 seeds; self-recursive edit_step1..5 informational; edit_latent gated.
    ImageE2eCell {
        name: "edit_step0",
        tau_max: 4.474771022796631e-2,
        tau_rmse: 3.210507202025054e-3,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: false,
        gate_rel: false,
        uncross_max: 6.309986114501953e-2,
        uncross_rmse: 3.511065910889702e-3,
    },
    ImageE2eCell {
        name: "edit_step1",
        tau_max: 4.0012475848197937e-01,
        tau_rmse: 1.505041278553131e-2,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: false,
        gate_rel: false,
        uncross_max: 2.748512029647827e-1,
        uncross_rmse: 1.967127688184552e-2,
    },
    ImageE2eCell {
        name: "edit_step2",
        tau_max: 1.4161487221717834e+00,
        tau_rmse: 4.996969378738491e-2,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: false,
        gate_rel: false,
        uncross_max: 7.28495180606842e-1,
        uncross_rmse: 4.290312446688843e-2,
    },
    ImageE2eCell {
        name: "edit_step3",
        tau_max: 3.1202070713043213e+00,
        tau_rmse: 1.1337469423903028e-01,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: false,
        gate_rel: false,
        uncross_max: 1.487925112247467,
        uncross_rmse: 8.683005638543116e-2,
    },
    ImageE2eCell {
        name: "edit_step4",
        tau_max: 5.407879829406738,
        tau_rmse: 2.0802742376685993e-01,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: false,
        gate_rel: false,
        uncross_max: 2.5422056913375854e+00,
        uncross_rmse: 1.5130835032512951e-01,
    },
    ImageE2eCell {
        name: "edit_step5",
        tau_max: 7.03294825553894,
        tau_rmse: 2.8209972577655884e-01,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: false,
        gate_rel: false,
        uncross_max: 3.3823635578155518e+00,
        uncross_rmse: 2.022746474277021e-1,
    },
    ImageE2eCell {
        name: "edit_latent",
        tau_max: 7.03294825553894,
        tau_rmse: 2.820997257765589e-1,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 3.3823635578155518e+00,
        uncross_rmse: 2.022746474277021e-1,
    },
    ImageE2eCell {
        name: "t2i_rgb",
        tau_max: 0.0,
        tau_rmse: 1.465530558268238e-1,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.0,
        uncross_rmse: 0.0,
    },
    ImageE2eCell {
        name: "edit_rgb",
        tau_max: 0.0,
        tau_rmse: 1.406691362579064e-1,
        tau_rel: 0.0,
        gate_max: false,
        gate_rmse: true,
        gate_rel: false,
        uncross_max: 0.0,
        uncross_rmse: 0.0,
    },
];

const IMAGE_E2E_T2I_NAMES: [&str; 7] = [
    "t2i_step0",
    "t2i_step1",
    "t2i_step2",
    "t2i_step3",
    "t2i_step4",
    "t2i_step5",
    "t2i_latent",
];
const IMAGE_E2E_EDIT_NAMES: [&str; 7] = [
    "edit_step0",
    "edit_step1",
    "edit_step2",
    "edit_step3",
    "edit_step4",
    "edit_step5",
    "edit_latent",
];
const IMAGE_E2E_PROMPT_T2I: &str = "a red cube on a white table";
const IMAGE_E2E_PROMPT_EDIT: &str = "replace the left half of <Picture 1> with a blue square";
const IMAGE_E2E_SEED: u64 = 20261112;
const IMAGE_E2E_CONTROL_SEED: u64 = 20261113;
// 2026-12-31: 2x official diffusers v0.44.0 SDPA vs EFFICIENT_ATTENTION 8-seed edit_step0 pairs (geomean, median, worst).
const EDIT_STEP0_TAUS: [f64; 3] = [
    2.795825303720957e-3,
    4.300028085708618e-2,
    3.399239478250888e-3,
];

fn image_e2e_edit_step0_within(pairs: &[(f64, f64); 8]) -> Result<bool> {
    let valid = |&(m, r): &(f64, f64)| m >= 0.0 && r >= 0.0 && (m + r).is_finite();
    ensure!(pairs.iter().all(valid), "edit_step0 metric");
    let mut maxes = pairs.map(|(m, _)| m);
    maxes.sort_by(f64::total_cmp);
    let max_med = 0.5 * (maxes[3] + maxes[4]);
    let rmse_max = pairs.iter().map(|&(_, r)| r).fold(0.0_f64, f64::max);
    let ln_sum = pairs
        .iter()
        .try_fold(0.0, |s, &(_, r)| (r > 0.0).then(|| s + r.ln()));
    let rmse_geo = ln_sum.map_or(0.0, |s| (s / 8.0).exp());
    let (t_geo, t_med, t_max) = (EDIT_STEP0_TAUS[0], EDIT_STEP0_TAUS[1], EDIT_STEP0_TAUS[2]);
    let within = rmse_geo <= t_geo && max_med <= t_med && rmse_max <= t_max;
    println!(
        "H3_IMAGE_E2E edit_step0_8seeds rmse_geomean={rmse_geo:.16e} max_median={max_med:.16e} rmse_worst={rmse_max:.16e} tau_rmse_geomean={t_geo:.16e} tau_max_median={t_med:.16e} tau_rmse_seed_max={t_max:.16e} within={within}"
    );
    Ok(within)
}

fn image_e2e_cell(name: &'static str) -> Result<&'static ImageE2eCell> {
    IMAGE_E2E
        .iter()
        .find(|cell| cell.name == name)
        .context(name)
}

pub(super) fn image_e2e_env(key: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os(key).with_context(|| format!("{key} missing"))?,
    ))
}

fn image_e2e_npy(path: &Path, shape: &[usize]) -> Result<Vec<f32>> {
    let bytes = fs::read(path).with_context(|| format!("npy {}", path.display()))?;
    ensure!(
        bytes.len() >= 10 && bytes[..6] == *b"\x93NUMPY",
        "npy magic"
    );
    let (header_len, header_at) = match bytes[6] {
        1 => (
            u16::from_le_bytes(bytes[8..10].try_into().context("npy header")?) as usize,
            10,
        ),
        2 | 3 => (
            u32::from_le_bytes(bytes[8..12].try_into().context("npy header")?) as usize,
            12,
        ),
        major => bail!("npy version {major}"),
    };
    let header = std::str::from_utf8(
        bytes
            .get(header_at..header_at + header_len)
            .context("npy header length")?,
    )
    .context("npy header")?;
    ensure!(
        header.contains("'<f4'") && header.contains("'fortran_order': False"),
        "npy descr"
    );
    let shape_at = header.find("'shape':").context("npy shape")?;
    let rest = &header[shape_at..];
    let open = rest.find('(').context("npy shape")?;
    let close = rest.find(')').context("npy shape")?;
    let mut dims = Vec::new();
    for part in rest[open + 1..close].split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        dims.push(
            part.parse::<usize>()
                .with_context(|| format!("npy dim {part}"))?,
        );
    }
    ensure!(dims.as_slice() == shape, "npy shape {dims:?}");
    let data = &bytes[header_at + header_len..];
    let (chunks, rest) = data.as_chunks::<4>();
    ensure!(rest.is_empty(), "npy trailing bytes");
    let values: Vec<f32> = chunks
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    let count: usize = shape.iter().product();
    ensure!(
        values.len() == count && values.iter().all(|value| value.is_finite()),
        "npy values"
    );
    Ok(values)
}

fn image_e2e_tags(path: &Path, len: usize) -> Result<Vec<u8>> {
    image_e2e_npy(path, &[len])?
        .into_iter()
        .map(|value| {
            ensure!(value == 0.0 || value == 1.0, "tag {value}");
            Ok(value as u8)
        })
        .collect()
}

fn image_e2e_steps(dir: &Path, case: &str) -> Result<[Vec<f32>; 6]> {
    let load = |index: usize| {
        image_e2e_npy(
            &dir.join(format!("{case}-latent-step{index}.npy")),
            &[4096, 96],
        )
    };
    Ok([load(0)?, load(1)?, load(2)?, load(3)?, load(4)?, load(5)?])
}

fn image_e2e_rms(values: &[f32]) -> Result<f64> {
    ensure!(
        !values.is_empty() && values.iter().all(|value| value.is_finite()),
        "rms"
    );
    let sum: f64 = values
        .iter()
        .map(|&value| {
            let value = f64::from(value);
            value * value
        })
        .sum();
    let rms = (sum / values.len() as f64).sqrt();
    ensure!(rms.is_finite() && rms > 0.0, "rms");
    Ok(rms)
}

fn image_e2e_judge(
    cell: &ImageE2eCell,
    label: &'static str,
    candidate: &[f32],
    reference: &[f32],
    rms_a: f64,
) -> Result<bool> {
    ensure!(
        candidate.len() == reference.len()
            && candidate.iter().all(|value| value.is_finite())
            && reference.iter().all(|value| value.is_finite()),
        "{label} length {} or a non-finite value",
        candidate.len()
    );
    let (max_abs, rmse) = image_max_rmse(candidate, reference)?;
    let rel = rmse / rms_a;
    ensure!(rel.is_finite(), "{label} relative rmse");
    let conditioner_floor =
        cfg!(feature = "cuda") && matches!(cell.name, "t2i_conditioner" | "edit_conditioner");
    let within_max = !cell.gate_max
        || max_abs <= cell.tau_max
        || (conditioner_floor
            && candidate
                .iter()
                .zip(reference)
                .all(|(&native, &reference)| {
                    let reference = f64::from(reference);
                    let error = (f64::from(native) - reference).abs();
                    error <= cell.tau_max
                        || error <= 2.0 * crate::numerics::verify::bf16_half_ulp(reference.abs())
                }));
    let within = within_max
        && (!cell.gate_rmse || rmse <= cell.tau_rmse)
        && (!cell.gate_rel || rel <= cell.tau_rel);
    if cell.uncross_max != 0.0 || cell.uncross_rmse != 0.0 {
        println!(
            "H3_IMAGE_E2E {label} max_abs={max_abs:.16e} rmse={rmse:.16e} rel={rel:.16e} tau_max={:.16e} tau_rmse={:.16e} tau_rel={:.16e} gate_max={} gate_rmse={} gate_rel={} uncross_max={:.16e} uncross_rmse={:.16e} within={within}",
            cell.tau_max,
            cell.tau_rmse,
            cell.tau_rel,
            cell.gate_max,
            cell.gate_rmse,
            cell.gate_rel,
            cell.uncross_max,
            cell.uncross_rmse,
        );
    } else {
        println!(
            "H3_IMAGE_E2E {label} max_abs={max_abs:.16e} rmse={rmse:.16e} rel={rel:.16e} tau_max={:.16e} tau_rmse={:.16e} tau_rel={:.16e} gate_max={} gate_rmse={} gate_rel={} within={within}",
            cell.tau_max, cell.tau_rmse, cell.tau_rel, cell.gate_max, cell.gate_rmse, cell.gate_rel,
        );
    }
    Ok(within)
}

fn image_e2e_keep(defects: &mut Vec<&'static str>, label: &'static str, within: bool) {
    if !within {
        defects.push(label);
    }
}

pub(super) fn image_e2e_geometry(spec: &ImageSpec) -> Result<()> {
    let (canvas_h, canvas_w) = image_canvas(spec, 1024, 1024, IMAGE_MIN_GENERATION_AREA)?;
    let (latent_h, latent_w) = image_latent_extent(spec, canvas_h, canvas_w)?;
    let (ref_w, ref_h) = image_vae_reference_size(spec, 1536, 1024)?;
    let (crop_h, crop_w) = image_reference_latent_extent(spec, ref_h, ref_w)?;
    let reference_rows = (crop_h / spec.patch[1]) * (crop_w / spec.patch[2]);
    ensure!(
        canvas_h == 2048
            && canvas_w == 2048
            && latent_h == 128
            && latent_w == 128
            && spec.in_channels == 24
            && spec.patch == [1, 2, 2]
            && spec.row_width() == 96
            && spec.text_dim == 5120
            && ref_w == 1536
            && ref_h == 1024
            && crop_h == 64
            && crop_w == 96
            && reference_rows == 1536,
        "e2e geometry canvas={canvas_h}x{canvas_w} latent={latent_h}x{latent_w} ref={ref_w}x{ref_h} crop={crop_h}x{crop_w} rows={reference_rows} width={} patch={:?} text_dim={}",
        spec.row_width(),
        spec.patch,
        spec.text_dim
    );
    Ok(())
}

pub(super) fn image_e2e_noise_equal(root: &Path) -> Result<()> {
    for (name, shape) in [
        ("t2i-generated-noise.npy", &[1usize, 24, 1, 128, 128][..]),
        ("edit-generated-noise.npy", &[1, 24, 1, 128, 128][..]),
        ("edit-posterior-eps.npy", &[1, 24, 64, 96][..]),
        ("edit-reference-noise.npy", &[1, 24, 64, 96][..]),
    ] {
        let left = image_e2e_npy(&root.join("arm-a").join(name), shape)?;
        let right = image_e2e_npy(&root.join("arm-b").join(name), shape)?;
        ensure!(left == right, "{name} arms differ");
    }
    Ok(())
}

fn image_e2e_patch(values: &[f32], shape: (usize, usize, usize, usize)) -> Result<Vec<f32>> {
    let (channels, frames, height, width) = shape;
    ensure!(
        values.len() == channels * frames * height * width,
        "patchify extent"
    );
    let rows = patchify_latents(values, shape, [1, 2, 2]);
    ensure!(rows.len() == values.len(), "patchify length");
    Ok(rows)
}

fn image_e2e_mix(latent: &[f32], noise: &[f32]) -> Result<Vec<f32>> {
    ensure!(latent.len() == noise.len(), "mix extent");
    let scale = KEYFRAME_NOISE_AUG as f32;
    let mixed: Vec<f32> = latent
        .iter()
        .zip(noise)
        .map(|(&value, &draw)| scale * value + (1.0 - scale) * draw)
        .collect();
    ensure!(
        mixed.iter().all(|value| value.is_finite()),
        "non-finite reference mix"
    );
    Ok(mixed)
}

fn image_e2e_reference() -> crate::media::image::RgbImage {
    let (width, height) = (1536usize, 1024usize);
    let mut pixels = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.push(((3 * x + y) % 256) as u8);
            pixels.push(((x + 5 * y) % 256) as u8);
            pixels.push(((7 * x + 11 * y) % 256) as u8);
        }
    }
    crate::media::image::RgbImage {
        width,
        height,
        pixels,
    }
}

fn image_e2e_request(
    prompt: &str,
    seed: u64,
    edit: bool,
) -> crate::models::minimax_h3::ImageRequest {
    let mut request = crate::models::minimax_h3::ImageRequest::new(prompt, 1024, 1024, seed);
    if edit {
        request
            .references
            .push(crate::models::minimax_h3::ImageReference {
                image: image_e2e_reference(),
            });
    }
    request
}

fn image_e2e_runtime(label: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!("ff-h3-image-e2e-{label}-{}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    fs::create_dir(&dir)?;
    Ok(dir)
}

fn image_e2e_nchw(rgb: &[u8], height: usize, width: usize) -> Result<Vec<f32>> {
    ensure!(rgb.len() == height * width * 3, "rgb extent");
    let plane = height * width;
    let mut out = vec![0f32; 3 * plane];
    for y in 0..height {
        for x in 0..width {
            let pixel = (y * width + x) * 3;
            for channel in 0..3 {
                out[channel * plane + y * width + x] = f32::from(rgb[pixel + channel]) / 255.0;
            }
        }
    }
    Ok(out)
}

struct ImageE2eTeacher<'a> {
    model: &'a Path,
    spec: &'a ImageSpec,
    runtime: &'a Path,
    layout: &'a ImageLayout,
    rows: &'a [f32],
    text: &'a [bf16],
    steps: &'a [Vec<f32>; 6],
    latent: &'a [f32],
    names: &'a [&'static str; 7],
}

fn image_e2e_teacher(
    job: &ImageE2eTeacher<'_>,
    defects: &mut Vec<&'static str>,
) -> Result<(f64, f64)> {
    let width = job.spec.row_width();
    let mut trace = Vec::new();
    // Entering rows cover the image when reference_rows is 0.
    let entering = if job.layout.reference_rows == 0 {
        let mut prior = Vec::with_capacity(6);
        prior.push(job.rows.to_vec());
        for rows in &job.steps[..5] {
            ensure!(rows.len() == job.rows.len(), "t2i entering rows");
            prior.push(rows.clone());
        }
        Some(prior)
    } else {
        None
    };
    let sampled = super::super::image_sample_trace(
        job.model,
        job.layout,
        (0, job.runtime),
        job.rows,
        job.text,
        super::super::ImageSampleTrace {
            trace: Some(&mut trace),
            entering: entering.as_deref(),
        },
        false,
    )?;
    let prefix = job.layout.reference_rows * width;
    let generated = job.layout.image_indices.len() - job.layout.reference_rows;
    ensure!(
        sampled.len() == job.rows.len() && sampled[..prefix] == job.rows[..prefix],
        "sample moved a reference row"
    );
    ensure!(
        trace.len() == 6 && trace.iter().all(|rows| rows.len() == generated * width),
        "image step trace"
    );
    ensure!(
        trace[5].as_slice() == &sampled[prefix..],
        "step 5 differs from the returned rows"
    );
    for (index, (step, reference)) in trace.iter().zip(job.steps.iter()).enumerate() {
        let name = job.names[index];
        let cell = image_e2e_cell(name)?;
        let rms = image_e2e_rms(reference)?;
        let within = image_e2e_judge(cell, name, step, reference, rms)?;
        image_e2e_keep(defects, name, within);
    }
    let values = unpatchify_latents(
        &sampled[prefix..],
        (job.spec.in_channels, 1, 128, 128),
        job.spec.patch,
    );
    let cell = image_e2e_cell(job.names[6])?;
    let rms = image_e2e_rms(job.latent)?;
    let within = image_e2e_judge(cell, job.names[6], &values, job.latent, rms)?;
    image_e2e_keep(defects, job.names[6], within);
    image_max_rmse(&trace[0], &job.steps[0])
}

fn image_e2e_finish<T>(runtime: &Path, outcome: Result<T>) -> Result<T> {
    fs::remove_dir_all(runtime)?;
    outcome
}

fn image_e2e_edit_rows(arm: &Path) -> Result<Vec<f32>> {
    let gn = image_e2e_npy(&arm.join("edit-generated-noise.npy"), &[1, 24, 1, 128, 128])?;
    let rl = image_e2e_npy(&arm.join("edit-reference-latent.npy"), &[1, 24, 64, 96])?;
    let rn = image_e2e_npy(&arm.join("edit-reference-noise.npy"), &[1, 24, 64, 96])?;
    let mut packed = image_e2e_patch(&image_e2e_mix(&rl, &rn)?, (24, 1, 64, 96))?;
    packed.extend(image_e2e_patch(&gn, (24, 1, 128, 128))?);
    Ok(packed)
}

pub(super) fn image_e2e_run_teacher(
    model: &Path,
    spec: &ImageSpec,
    arm: &Path,
    edit: bool,
    defects: &mut Vec<&'static str>,
) -> Result<()> {
    let case = if edit { "edit" } else { "t2i" };
    let tags = image_e2e_tags(
        &arm.join(format!("{case}-tags.npy")),
        if edit { 1557 } else { 7 },
    )?;
    if !edit {
        ensure!(tags.iter().all(|&tag| tag == TEXT_TAG), "t2i tags");
    }
    let references: &[(usize, usize)] = if edit { &[(64, 96)] } else { &[] };
    let layout = image_layout(spec, &tags, references, 128, 128)?;
    ensure!(
        layout.reference_rows == if edit { 1536 } else { 0 }
            && layout.image_indices.len() == layout.reference_rows + 4096,
        "{case} layout rows"
    );
    let conditioner = image_e2e_npy(
        &arm.join(format!("{case}-conditioner.npy")),
        if edit {
            &[1usize, 1557, 5120][..]
        } else {
            &[1, 7, 5120][..]
        },
    )?;
    ensure!(
        conditioner.len() == tags.len() * spec.text_dim,
        "{case} conditioner rows"
    );
    let mut text = image_bf16_exact(&conditioner)?;
    if Device::new(0)?.info.arch.fp16_stored_half() {
        crate::format::tensors::bf16_table_to_runtime_half("image_text", &mut text)?;
    }
    let rows = if edit {
        image_e2e_edit_rows(arm)?
    } else {
        image_e2e_patch(
            &image_e2e_npy(&arm.join("t2i-generated-noise.npy"), &[1, 24, 1, 128, 128])?,
            (24, 1, 128, 128),
        )?
    };
    ensure!(
        rows.len() == layout.image_indices.len() * spec.row_width(),
        "{case} sample rows"
    );
    let steps = image_e2e_steps(arm, case)?;
    let latent = image_e2e_npy(&arm.join(format!("{case}-latent.npy")), &[1, 24, 128, 128])?;
    let names = if edit {
        &IMAGE_E2E_EDIT_NAMES
    } else {
        &IMAGE_E2E_T2I_NAMES
    };
    let runtime = image_e2e_runtime(&format!("{case}-b"))?;
    let outcome = image_e2e_teacher(
        &ImageE2eTeacher {
            model,
            spec,
            runtime: &runtime,
            layout: &layout,
            rows: &rows,
            text: &text,
            steps: &steps,
            latent: &latent,
            names,
        },
        defects,
    );
    let step0_first = image_e2e_finish(&runtime, outcome)?;
    if edit {
        use super::super::{ImageSampleTrace, image_sample_trace};
        let run_step0 = |tag: &str, r_in: &[f32], s_ref: &[f32]| -> Result<(f64, f64)> {
            let (rt, mut tr) = (image_e2e_runtime(tag)?, Vec::new());
            let st = ImageSampleTrace {
                trace: Some(&mut tr),
                entering: None,
            };
            let r = image_sample_trace(model, &layout, (0, &rt), r_in, &text, st, false)
                .and_then(|_| image_max_rmse(&tr[0], s_ref));
            let (max_abs, rmse) = image_e2e_finish(&rt, r)?;
            println!("H3_IMAGE_E2E edit_step0_{tag} max_abs={max_abs:.16e} rmse={rmse:.16e}");
            Ok((max_abs, rmse))
        };
        let seeds_root = image_e2e_env("FF_H3_IMAGE_E2E_SEEDS")?;
        let mut pairs = [step0_first; 8];
        for (i, seed) in (20261113u64..=20261119).enumerate() {
            let s_arm = seeds_root.join(format!("seed_{seed}/arm-a"));
            let s_ref = image_e2e_npy(&s_arm.join("edit-latent-step0.npy"), &[4096, 96])?;
            pairs[i + 1] = run_step0(
                &format!("seed_{seed}"),
                &image_e2e_edit_rows(&s_arm)?,
                &s_ref,
            )?;
        }
        image_e2e_keep(defects, "edit_step0", image_e2e_edit_step0_within(&pairs)?);
        let mut shifted = rows;
        shifted[..layout.reference_rows * spec.row_width()].rotate_left(spec.row_width());
        pairs[0] = run_step0("ref_shift1", &shifted, &steps[0])?;
        ensure!(!image_e2e_edit_step0_within(&pairs)?, "shifted ref");
    }
    Ok(())
}

fn image_e2e_noise(arm: &Path, edit: bool) -> Result<Vec<f32>> {
    let generated = image_e2e_patch(
        &image_e2e_npy(
            &arm.join(if edit {
                "edit-generated-noise.npy"
            } else {
                "t2i-generated-noise.npy"
            }),
            &[1, 24, 1, 128, 128],
        )?,
        (24, 1, 128, 128),
    )?;
    if !edit {
        return Ok(generated);
    }
    let epsilon = image_e2e_npy(&arm.join("edit-posterior-eps.npy"), &[1, 24, 64, 96])?;
    let mix = image_e2e_npy(&arm.join("edit-reference-noise.npy"), &[1, 24, 64, 96])?;
    ensure!(
        epsilon.len() == 24 * 64 * 96 && mix.len() == epsilon.len() && generated.len() == 4096 * 96,
        "edit noise extent"
    );
    let mut noise = epsilon;
    noise.extend(generated);
    noise.extend(mix);
    Ok(noise)
}

fn image_e2e_rgb_values(rgb: &[u8], reference: &[f32]) -> Result<Vec<f32>> {
    ensure!(rgb.len() == 1024 * 1024 * 3, "rgb bytes");
    let values = image_e2e_nchw(rgb, 1024, 1024)?;
    ensure!(values.len() == reference.len(), "rgb extent");
    Ok(values)
}

pub(super) fn image_e2e_run_pass(
    model: &Path,
    arm_a: &Path,
    arm_b: &Path,
    edit: bool,
    defects: &mut Vec<&'static str>,
) -> Result<bool> {
    let case = if edit { "edit" } else { "t2i" };
    let shape: &[usize] = if edit {
        &[1, 1557, 5120]
    } else {
        &[1, 7, 5120]
    };
    let left = image_e2e_npy(&arm_a.join(format!("{case}-conditioner.npy")), shape)?;
    let right = image_e2e_npy(&arm_b.join(format!("{case}-conditioner.npy")), shape)?;
    ensure!(left.len() == right.len(), "{case} conditioner pair");
    let rgb = image_e2e_npy(&arm_a.join(format!("{case}-rgb.npy")), &[1, 3, 1024, 1024])?;
    let noise = image_e2e_noise(arm_a, edit)?;
    let prompt = if edit {
        IMAGE_E2E_PROMPT_EDIT
    } else {
        IMAGE_E2E_PROMPT_T2I
    };
    let request = image_e2e_request(prompt, IMAGE_E2E_SEED, edit);
    let runtime = image_e2e_runtime(&format!("{case}-e"))?;
    let outcome = (|| {
        let options = crate::models::minimax_h3::ImageRunOptions {
            device: 0,
            runtime_dir: runtime.clone(),
            low_precision_attention: false,
        };
        let (latents, text) = crate::backend::gpu::models::minimax_h3::pipeline::image_pass(
            model,
            &options,
            &request,
            Some(&noise),
        )?;
        ensure!(
            latents.channels == 24 && latents.height == 128 && latents.width == 128,
            "{case} latent extent"
        );
        let got: Vec<f32> = text.iter().copied().map(|value| value.to_f32()).collect();
        let rms = image_e2e_rms(&left)?;
        let cell_name = if edit {
            "edit_conditioner"
        } else {
            "t2i_conditioner"
        };
        let cell = image_e2e_cell(cell_name)?;
        let (label_a, label_b) = if edit {
            ("edit_conditioner_a", "edit_conditioner_b")
        } else {
            ("t2i_conditioner_a", "t2i_conditioner_b")
        };
        image_e2e_keep(
            defects,
            label_a,
            image_e2e_judge(cell, label_a, &got, &left, rms)?,
        );
        image_e2e_keep(
            defects,
            label_b,
            image_e2e_judge(cell, label_b, &got, &right, rms)?,
        );
        #[cfg(feature = "cuda")]
        if !edit {
            let mut planted = got;
            planted.copy_from_slice(&left);
            ensure!(left[1016] == 1568.0, "t2i conditioner control reference");
            planted[1016] = 1552.0;
            ensure!(
                !image_e2e_judge(cell, "t2i_conditioner_two_ulp", &planted, &left, rms)?,
                "t2i conditioner accepted a two-ULP error"
            );
        }
        let rgb_name = if edit { "edit_rgb" } else { "t2i_rgb" };
        let values = image_e2e_rgb_values(&latents.rgb, &rgb)?;
        image_e2e_judge(
            image_e2e_cell(rgb_name)?,
            rgb_name,
            &values,
            &rgb,
            image_e2e_rms(&rgb)?,
        )
    })();
    fs::remove_dir_all(&runtime)?;
    outcome
}

pub(super) fn image_e2e_run_control(model: &Path, arm_a: &Path, edit: bool) -> Result<f64> {
    let case = if edit { "edit" } else { "t2i" };
    let rgb = image_e2e_npy(&arm_a.join(format!("{case}-rgb.npy")), &[1, 3, 1024, 1024])?;
    let prompt = if edit {
        IMAGE_E2E_PROMPT_EDIT
    } else {
        IMAGE_E2E_PROMPT_T2I
    };
    let request = image_e2e_request(prompt, IMAGE_E2E_CONTROL_SEED, edit);
    let runtime = image_e2e_runtime(&format!("{case}-c"))?;
    let outcome = (|| {
        let options = crate::models::minimax_h3::ImageRunOptions {
            device: 0,
            runtime_dir: runtime.clone(),
            low_precision_attention: false,
        };
        let latents = super::super::image_latents(model, &options, &request)?;
        ensure!(
            latents.channels == 24 && latents.height == 128 && latents.width == 128,
            "{case} control latent extent"
        );
        let values = image_e2e_rgb_values(&latents.rgb, &rgb)?;
        Ok(image_max_rmse(&values, &rgb)?.1)
    })();
    fs::remove_dir_all(&runtime)?;
    outcome
}

/// Control bar dated 2026-11-12: RGB rmse must exceed `3 * tau`.
pub(super) fn image_e2e_rgb_decision(
    defects: &mut Vec<&'static str>,
    label: &'static str,
    scored_within: bool,
    control_rmse: f64,
) -> Result<&'static str> {
    let cell = image_e2e_cell(label)?;
    let bar = 3.0 * cell.tau_rmse;
    let clears = control_rmse > bar;
    let decision = if clears { "gated" } else { "informational" };
    println!(
        "H3_IMAGE_E2E {label}_control rmse={control_rmse:.16e} bar={bar:.16e} clears={clears} decision={decision} scored_within={scored_within}"
    );
    if clears && !scored_within {
        defects.push(label);
    }
    Ok(decision)
}

fn replay_budget_from_facts(facts: PlacementFacts, budget: &H3Budget) -> Result<H3Budget> {
    let host_remaining = facts
        .host_available_bytes
        .context("4096 placement kept every block resident")?;
    let device_remaining = facts
        .free_bytes
        .checked_sub(budget.device_reserve)
        .context("placement free bytes below device reserve")?;
    Ok(H3Budget {
        device_total: facts.total_bytes,
        device_initial_free: facts.free_bytes,
        device_reserve: budget.device_reserve,
        device_remaining,
        device_granularity: budget.device_granularity,
        host_initial_available: host_remaining + budget.host_reserve,
        host_reserve: budget.host_reserve,
        host_remaining,
        unified_pool: budget.unified_pool,
        pooled_host_charged: 0,
    })
}

#[test]
fn dit4096_placement_replay_matches_live_budgets() -> Result<()> {
    let mib = 1usize << 20;
    let gib = 1usize << 30;
    let block = 735 * mib;
    let layers = [block; 50];
    let largest = 144 * mib;
    let owned = 96 * mib;
    let sample_charged = 64 * mib;
    let mut errors = Vec::new();

    let mut check_case = |label: &str, budget: H3Budget, placement: Placement| -> Result<()> {
        let (live, facts) = super::super::plan_dense_layers(
            (&layers, &layers, largest, owned, sample_charged),
            placement,
            &budget,
            2,
            2,
            8,
        )?;
        ensure!(
            facts.host_available_bytes == Some(budget.host_remaining),
            "{label}: host_available_bytes {:?} != pre-overhead remaining {}",
            facts.host_available_bytes,
            budget.host_remaining
        );
        let replay_budget = replay_budget_from_facts(facts, &budget)?;
        let (plan, again) = super::super::plan_dense_layers(
            (&layers, &layers, largest, owned, sample_charged),
            placement,
            &replay_budget,
            2,
            2,
            8,
        )?;
        if again.device_budget != facts.device_budget
            || again.host_budget != facts.host_budget
            || again.host_available_bytes != facts.host_available_bytes
            || plan.slots != live.slots
            || plan.host != live.host
            || plan.slot_bytes != live.slot_bytes
            || plan.resident_bytes != live.resident_bytes
            || plan.host_bytes != live.host_bytes
            || plan.disk_bytes != live.disk_bytes
        {
            errors.push(format!(
                "{label}: live=(dev={},host={},avail={:?}) replay=(dev={},host={},avail={:?})",
                facts.device_budget,
                facts.host_budget,
                facts.host_available_bytes,
                again.device_budget,
                again.host_budget,
                again.host_available_bytes,
            ));
        }
        if !budget.unified_pool {
            let mut double_subtracted = replay_budget;
            double_subtracted.host_remaining = budget.spendable_pinned_host();
            let (_, bad) = super::super::plan_dense_layers(
                (&layers, &layers, largest, owned, sample_charged),
                placement,
                &double_subtracted,
                2,
                2,
                8,
            )?;
            ensure!(
                bad.host_budget < facts.host_budget,
                "{label}: post-overhead replay failed to shrink host_budget"
            );
        } else {
            let mut forced_two_pool = replay_budget;
            forced_two_pool.unified_pool = false;
            let (_, bad) = super::super::plan_dense_layers(
                (&layers, &layers, largest, owned, sample_charged),
                placement,
                &forced_two_pool,
                2,
                2,
                8,
            )?;
            ensure!(
                bad.host_budget > 0 && facts.host_budget == 0,
                "{label}: unified_pool=false replay failed to diverge on host_budget"
            );
            if placement == Placement::Derived {
                ensure!(
                    bad.device_budget != facts.device_budget,
                    "{label}: unified_pool=false derived replay failed to diverge on device_budget"
                );
            }
        }
        Ok(())
    };

    check_case(
        "two_pool_derived",
        H3Budget::from_measured(20 * gib, 24 * gib, 1, 48 * gib)?,
        Placement::Derived,
    )?;
    check_case(
        "two_pool_streamed",
        H3Budget::from_measured(20 * gib, 24 * gib, 1, 48 * gib)?,
        Placement::Streamed,
    )?;
    check_case(
        "unified_pool_derived",
        H3Budget::from_pool(20 * gib, 24 * gib, 1)?,
        Placement::Derived,
    )?;
    check_case(
        "unified_pool_streamed",
        H3Budget::from_pool(112 * gib, 128 * gib, 1)?,
        Placement::Streamed,
    )?;
    ensure!(errors.is_empty(), "{}", errors.join(" | "));
    Ok(())
}

#[test]
fn image_e2e_edit_step0_multi_seed_rejects_defects() -> Result<()> {
    let [t_geo, t_med, t_max] = EDIT_STEP0_TAUS;
    let ok = [(0.5 * t_med, 0.5 * t_geo); 8];
    let (mut bad_med, mut bad_one) = (ok, [(ok[0].0, 1e-6); 8]);
    bad_med[..5].fill((1.05 * t_med, ok[0].1));
    bad_one[0].1 = 1.05 * t_max;
    ensure!(image_e2e_edit_step0_within(&ok)?);
    ensure!(!image_e2e_edit_step0_within(&[(ok[0].0, 1.05 * t_geo); 8])?);
    ensure!(!image_e2e_edit_step0_within(&bad_med)? && !image_e2e_edit_step0_within(&bad_one)?);
    Ok(())
}
