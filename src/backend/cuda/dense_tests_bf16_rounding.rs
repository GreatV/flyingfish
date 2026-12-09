fn bf16_add_sep(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() + b.to_f32())
}

fn bf16_sub_sep(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() - b.to_f32())
}

fn bf16_mul_sep(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() * b.to_f32())
}

fn bf16_pat(i: usize, stride: usize, bias: f32) -> bf16 {
    let v = (((i * stride) % 997) as f32 - 498.5) / 131.0 + bias;
    bf16::from_f32(v)
}

fn bf16_mismatches(a: &[bf16], b: &[bf16]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn check_latent_site(
    site: &str,
    actual: &[bf16],
    expected: &[bf16],
    contracted: &[bf16],
    failures: &mut Vec<String>,
) -> Result<()> {
    let mm = bf16_mismatches(actual, expected);
    let ctl = bf16_mismatches(contracted, expected);
    ensure!(
        ctl > 0,
        "site {site} input pattern is non-discriminating (contracted_control_diffs=0)"
    );
    println!(
        "LATENT_BF16_RN site={site} elements={} bit_mismatches={mm} contracted_control_diffs={ctl}",
        expected.len()
    );
    if mm != 0 {
        failures.push(format!("{site}: bit_mismatches={mm}"));
    }
    Ok(())
}

fn latent_check_rope_kv(
    s: &Arc<CudaStream>,
    ops: &ops::Ops,
    failures: &mut Vec<String>,
) -> Result<()> {
    let (rows, qh, kvh, dim, cap, start, theta) = (
        17usize, 4usize, 2usize, 128usize, 29usize, 5usize, 10000.0f32,
    );
    let heads = qh + 2 * kvh;
    let half = dim / 2;
    let input: Vec<bf16> = (0..rows * heads * dim)
        .map(|i| bf16_pat(i, 73, 0.13))
        .collect();
    let mut expected = input.clone();
    let mut contracted = input.clone();
    for row in 0..rows {
        for head in 0..(qh + kvh) {
            for d in 0..half {
                let off = (row * heads + head) * dim + d;
                let angle = (start + row) as f32 / theta.powf((2 * d) as f32 / dim as f32);
                let (c, sn) = (bf16::from_f32(angle.cos()), bf16::from_f32(angle.sin()));
                let (a, b) = (input[off], input[off + half]);
                expected[off] = bf16_sub_sep(bf16_mul_sep(a, c), bf16_mul_sep(b, sn));
                expected[off + half] = bf16_add_sep(bf16_mul_sep(b, c), bf16_mul_sep(a, sn));
                contracted[off] =
                    bf16::from_f32(a.to_f32() * c.to_f32() - bf16_mul_sep(b, sn).to_f32());
                contracted[off + half] =
                    bf16::from_f32(b.to_f32() * c.to_f32() + bf16_mul_sep(a, sn).to_f32());
            }
        }
    }
    let mut qkv = s.clone_htod(&input)?;
    let mut k = s.alloc_zeros::<bf16>(kvh * cap * dim)?;
    let mut v = s.alloc_zeros::<bf16>(kvh * cap * dim)?;
    let pos = s.clone_htod(&[start as i32])?;
    unsafe {
        s.launch_builder(&ops.rope_kv)
            .arg(&mut qkv)
            .arg(&mut k)
            .arg(&mut v)
            .arg(&pos)
            .arg(&(rows as i32))
            .arg(&(qh as i32))
            .arg(&(kvh as i32))
            .arg(&(dim as i32))
            .arg(&theta)
            .arg(&(cap as i32))
            .launch(ops::flat(rows * heads * half))?;
    }
    check_latent_site(
        "rope_kv",
        &s.clone_dtoh(&qkv)?,
        &expected,
        &contracted,
        failures,
    )
}

fn latent_check_tree_rope_kv(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "tree/tree_rope_kv")?;
    let f = module.load_function("tree_rope_kv")?;
    let (budget, valid, cap, prefix, theta) = (13usize, 11usize, 32usize, 3usize, 10000.0f32);
    let positions: Vec<i32> = (0..budget).map(|r| (r * 7 + 5) as i32).collect();
    let input: Vec<bf16> = (0..budget * 20 * 128)
        .map(|i| bf16_pat(i, 89, -0.07))
        .collect();
    let mut expected = vec![bf16::from_f32(0.0); input.len()];
    let mut contracted = expected.clone();
    for (row, &pos) in positions.iter().enumerate().take(valid) {
        for head in 0..20 {
            for d in 0..64 {
                let off = row * 2560 + head * 128 + d;
                if head >= 18 {
                    expected[off] = input[off];
                    expected[off + 64] = input[off + 64];
                    contracted[off] = input[off];
                    contracted[off + 64] = input[off + 64];
                } else {
                    let angle = pos as f32 / theta.powf((2 * d) as f32 / 128.0);
                    let (c, sn) = (bf16::from_f32(angle.cos()), bf16::from_f32(angle.sin()));
                    let (a, b) = (input[off], input[off + 64]);
                    expected[off] = bf16_sub_sep(bf16_mul_sep(a, c), bf16_mul_sep(b, sn));
                    expected[off + 64] = bf16_add_sep(bf16_mul_sep(b, c), bf16_mul_sep(a, sn));
                    contracted[off] =
                        bf16::from_f32(a.to_f32() * c.to_f32() - bf16_mul_sep(b, sn).to_f32());
                    contracted[off + 64] =
                        bf16::from_f32(b.to_f32() * c.to_f32() + bf16_mul_sep(a, sn).to_f32());
                }
            }
        }
    }
    let mut qkv = s.clone_htod(&input)?;
    let mut k = s.alloc_zeros::<bf16>(2 * cap * 128)?;
    let mut v = s.alloc_zeros::<bf16>(2 * cap * 128)?;
    let d_pos = s.clone_htod(&positions)?;
    let d_valid = s.clone_htod(&[valid as i32])?;
    let d_pref = s.clone_htod(&[prefix as i32])?;
    unsafe {
        s.launch_builder(&f)
            .arg(&mut qkv)
            .arg(&mut k)
            .arg(&mut v)
            .arg(&d_pos)
            .arg(&d_valid)
            .arg(&d_pref)
            .arg(&(budget as i32))
            .arg(&(cap as i32))
            .arg(&16i32)
            .arg(&2i32)
            .arg(&128i32)
            .arg(&theta)
            .launch(ops::flat(budget * 20 * 64))?;
    }
    check_latent_site(
        "tree_rope_kv",
        &s.clone_dtoh(&qkv)?,
        &expected,
        &contracted,
        failures,
    )
}

fn latent_check_rotary_prefix(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let rope_mod = cubin::module(&device.ctx, "rope")?;
    let f = rope_mod.load_function("rotary_prefix_kv")?;
    let (rows, qh, kvh, dim, rotary, cap, start) =
        (17usize, 4usize, 2usize, 128usize, 64usize, 29usize, 3usize);
    let half = rotary / 2;
    let table: Vec<bf16> = (0..cap * rotary).map(|i| bf16_pat(i, 61, 0.21)).collect();
    let q_in: Vec<bf16> = (0..rows * qh * dim)
        .map(|i| bf16_pat(i, 53, -0.17))
        .collect();
    let k_in: Vec<bf16> = (0..rows * kvh * dim)
        .map(|i| bf16_pat(i, 47, 0.31))
        .collect();
    let v_in: Vec<bf16> = (0..rows * kvh * dim)
        .map(|i| bf16_pat(i, 41, 0.05))
        .collect();
    let mut q_exp = q_in.clone();
    let mut q_ctl = q_in.clone();
    for r in 0..rows {
        let tbase = (start + r) * rotary;
        for h in 0..qh {
            let base = (r * qh + h) * dim;
            for d in 0..half {
                let (a, b, c, sn) = (
                    q_in[base + d],
                    q_in[base + d + half],
                    table[tbase + d],
                    table[tbase + d + half],
                );
                q_exp[base + d] = bf16_sub_sep(bf16_mul_sep(a, c), bf16_mul_sep(b, sn));
                q_exp[base + d + half] = bf16_add_sep(bf16_mul_sep(b, c), bf16_mul_sep(a, sn));
                q_ctl[base + d] =
                    bf16::from_f32(a.to_f32() * c.to_f32() - bf16_mul_sep(b, sn).to_f32());
                q_ctl[base + d + half] =
                    bf16::from_f32(b.to_f32() * c.to_f32() + bf16_mul_sep(a, sn).to_f32());
            }
        }
    }
    let mut dq = s.clone_htod(&q_in)?;
    let dk_in = s.clone_htod(&k_in)?;
    let dv_in = s.clone_htod(&v_in)?;
    let mut dk_out = s.alloc_zeros::<bf16>(kvh * cap * dim)?;
    let mut dv_out = s.alloc_zeros::<bf16>(kvh * cap * dim)?;
    let dt = s.clone_htod(&table)?;
    unsafe {
        s.launch_builder(&f)
            .arg(&mut dq)
            .arg(&dk_in)
            .arg(&dv_in)
            .arg(&mut dk_out)
            .arg(&mut dv_out)
            .arg(&dt)
            .arg(&(start as i32))
            .arg(&(rows as i32))
            .arg(&(qh as i32))
            .arg(&(kvh as i32))
            .arg(&(dim as i32))
            .arg(&(rotary as i32))
            .arg(&(cap as i32))
            .launch(ops::flat(rows * (qh + kvh) * dim))?;
    }
    check_latent_site(
        "rotary_prefix_kv",
        &s.clone_dtoh(&dq)?,
        &q_exp,
        &q_ctl,
        failures,
    )
}

fn rmsnorm_rotary_ref_row(
    x_row: &[bf16],
    w_vec: &[bf16],
    t_row: &[bf16],
    rotary: usize,
) -> (Vec<bf16>, Vec<bf16>) {
    let dim = x_row.len();
    let half = rotary / 2;
    let mut sep: Vec<bf16> = (0..dim)
        .map(|d| bf16::from_f32(x_row[d].to_f32() * 0.5 * w_vec[d].to_f32()))
        .collect();
    let mut ctl = sep.clone();
    for d in 0..half {
        let (a, b, c, sn) = (sep[d], sep[d + half], t_row[d], t_row[d + half]);
        sep[d] = bf16_sub_sep(bf16_mul_sep(a, c), bf16_mul_sep(b, sn));
        sep[d + half] = bf16_add_sep(bf16_mul_sep(b, c), bf16_mul_sep(a, sn));
        ctl[d] = bf16::from_f32(a.to_f32() * c.to_f32() - bf16_mul_sep(b, sn).to_f32());
        ctl[d + half] = bf16::from_f32(b.to_f32() * c.to_f32() + bf16_mul_sep(a, sn).to_f32());
    }
    (sep, ctl)
}

fn latent_check_rmsnorm_rotary_q_kv(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let norm_mod = cubin::module(&device.ctx, "norm")?;
    let (rows, qh, kvh, dim, rotary, cap, start, eps) = (
        17usize, 4usize, 2usize, 128usize, 64usize, 29usize, 3usize, 3.0f32,
    );
    let table: Vec<bf16> = (0..cap * rotary).map(|i| bf16_pat(i, 61, 0.21)).collect();
    let x_sign: Vec<bf16> = (0..rows * qh * dim)
        .map(|i| bf16::from_f32(if (i * 19 + 3) % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let w_vec: Vec<bf16> = (0..dim).map(|d| bf16_pat(d, 71, 0.43)).collect();
    let (mut rq_exp, mut rq_ctl) = (
        Vec::with_capacity(x_sign.len()),
        Vec::with_capacity(x_sign.len()),
    );
    for r in 0..rows {
        let t_row = &table[(start + r) * rotary..(start + r + 1) * rotary];
        for h in 0..qh {
            let base = (r * qh + h) * dim;
            let (sep, ctl) =
                rmsnorm_rotary_ref_row(&x_sign[base..base + dim], &w_vec, t_row, rotary);
            rq_exp.extend_from_slice(&sep);
            rq_ctl.extend_from_slice(&ctl);
        }
    }
    let (dx, dw, dt) = (
        s.clone_htod(&x_sign)?,
        s.clone_htod(&w_vec)?,
        s.clone_htod(&table)?,
    );
    let mut dqo = s.alloc_zeros::<bf16>(x_sign.len())?;
    let f_rq = norm_mod.load_function("rmsnorm_rotary_q")?;
    unsafe {
        s.launch_builder(&f_rq)
            .arg(&dx)
            .arg(&dw)
            .arg(&mut dqo)
            .arg(&dt)
            .arg(&(start as i32))
            .arg(&(rows as i32))
            .arg(&(qh as i32))
            .arg(&(dim as i32))
            .arg(&(rotary as i32))
            .arg(&(cap as i32))
            .arg(&eps)
            .launch(LaunchConfig {
                grid_dim: ((rows * qh).div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    check_latent_site(
        "rmsnorm_rotary_q",
        &s.clone_dtoh(&dqo)?,
        &rq_exp,
        &rq_ctl,
        failures,
    )?;

    let xk_sign = x_sign[..rows * kvh * dim].to_vec();
    let dv_in = s.clone_htod(&xk_sign)?;
    let dxk = s.clone_htod(&xk_sign)?;
    let mut dko = s.alloc_zeros::<bf16>(kvh * cap * dim)?;
    let mut dvo = s.alloc_zeros::<bf16>(kvh * cap * dim)?;
    let f_rkv = norm_mod.load_function("rmsnorm_rotary_kv")?;
    unsafe {
        s.launch_builder(&f_rkv)
            .arg(&dxk)
            .arg(&dw)
            .arg(&dv_in)
            .arg(&mut dko)
            .arg(&mut dvo)
            .arg(&dt)
            .arg(&(start as i32))
            .arg(&(rows as i32))
            .arg(&(kvh as i32))
            .arg(&(dim as i32))
            .arg(&(rotary as i32))
            .arg(&(cap as i32))
            .arg(&eps)
            .launch(LaunchConfig {
                grid_dim: ((rows * kvh).div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let got_k_all = s.clone_dtoh(&dko)?;
    let (mut got_k, mut exp_k, mut ctl_k) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let t_row = &table[(start + r) * rotary..(start + r + 1) * rotary];
        for h in 0..kvh {
            let dst = (h * cap + start + r) * dim;
            got_k.extend_from_slice(&got_k_all[dst..dst + dim]);
            let base = (r * kvh + h) * dim;
            let (sep, ctl) =
                rmsnorm_rotary_ref_row(&xk_sign[base..base + dim], &w_vec, t_row, rotary);
            exp_k.extend_from_slice(&sep);
            ctl_k.extend_from_slice(&ctl);
        }
    }
    check_latent_site("rmsnorm_rotary_kv", &got_k, &exp_k, &ctl_k, failures)
}

fn latent_check_rmsnorm_rotary_gqa(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let norm_mod = cubin::module(&device.ctx, "norm")?;
    let f_gqa = norm_mod.load_function("rmsnorm_rotary_gqa")?;
    let (rows, qh, kvh, dim, eps) = (17usize, 4usize, 2usize, 128usize, 3.0f32);
    let x_sign: Vec<bf16> = (0..rows * qh * dim)
        .map(|i| bf16::from_f32(if (i * 19 + 3) % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let xk_sign = x_sign[..rows * kvh * dim].to_vec();
    let w_vec: Vec<bf16> = (0..dim).map(|d| bf16_pat(d, 71, 0.43)).collect();
    let gqa_table: Vec<bf16> = (0..rows * dim).map(|i| bf16_pat(i, 67, -0.11)).collect();
    let (dx, dxk, dv, dw, dt) = (
        s.clone_htod(&x_sign)?,
        s.clone_htod(&xk_sign)?,
        s.clone_htod(&xk_sign)?,
        s.clone_htod(&w_vec)?,
        s.clone_htod(&gqa_table)?,
    );
    let mut dqo = s.alloc_zeros::<bf16>(rows * qh * dim)?;
    let mut dko = s.alloc_zeros::<bf16>(kvh * rows * dim)?;
    let mut dvo = s.alloc_zeros::<bf16>(kvh * rows * dim)?;
    unsafe {
        s.launch_builder(&f_gqa)
            .arg(&dx)
            .arg(&dxk)
            .arg(&dv)
            .arg(&dw)
            .arg(&dw)
            .arg(&dt)
            .arg(&mut dqo)
            .arg(&mut dko)
            .arg(&mut dvo)
            .arg(&(qh as i32))
            .arg(&(kvh as i32))
            .arg(&(dim as i32))
            .arg(&eps)
            .launch(LaunchConfig {
                grid_dim: (rows as u32, (qh + kvh) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: (dim * 2) as u32,
            })?;
    }
    let (mut gqa_exp, mut gqa_ctl) = (
        Vec::with_capacity(x_sign.len()),
        Vec::with_capacity(x_sign.len()),
    );
    for r in 0..rows {
        let t_row = &gqa_table[r * dim..(r + 1) * dim];
        for h in 0..qh {
            let base = (r * qh + h) * dim;
            let (sep, ctl) = rmsnorm_rotary_ref_row(&x_sign[base..base + dim], &w_vec, t_row, dim);
            gqa_exp.extend_from_slice(&sep);
            gqa_ctl.extend_from_slice(&ctl);
        }
    }
    check_latent_site(
        "rmsnorm_rotary_gqa",
        &s.clone_dtoh(&dqo)?,
        &gqa_exp,
        &gqa_ctl,
        failures,
    )
}

fn latent_check_vision_rope_and_anchor(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let vrope_mod = cubin::module(&device.ctx, "vision_rope")?;
    let f_axial = vrope_mod.load_function("vision_axial_rope_prepare_bf16")?;
    let (vrows, vheads, vdim) = (19u32, 4u32, 64u32);
    let quarter = (vdim / 4) as usize;
    let vcount = (vrows * vheads * vdim) as usize;
    let q_in: Vec<bf16> = (0..vcount).map(|i| bf16_pat(i, 79, 0.09)).collect();
    let k_in: Vec<bf16> = (0..vcount).map(|i| bf16_pat(i, 83, -0.19)).collect();
    let v_in: Vec<bf16> = (0..vcount).map(|i| bf16_pat(i, 43, 0.03)).collect();
    let tbl: Vec<bf16> = (0..(vrows * vdim) as usize)
        .map(|i| bf16_pat(i, 59, 0.27))
        .collect();
    let mut ax_exp = vec![bf16::from_f32(0.0); vcount];
    let mut ax_ctl = ax_exp.clone();
    for i in 0..vcount {
        let row = i / (vheads as usize * vdim as usize);
        let ch = i % vdim as usize;
        let axis = ch / (2 * quarter);
        let part = ch % (2 * quarter);
        let other = i - ch + axis * 2 * quarter + (part + quarter) % (2 * quarter);
        let ang = row * vdim as usize + (axis * quarter + part % quarter) * 2;
        let sign = if part < quarter { -1.0f32 } else { 1.0f32 };
        let (cos, sin) = (tbl[ang], tbl[ang + 1]);
        let rot = bf16::from_f32(sign * q_in[other].to_f32());
        ax_exp[i] = bf16_add_sep(bf16_mul_sep(q_in[i], cos), bf16_mul_sep(rot, sin));
        ax_ctl[i] =
            bf16::from_f32(q_in[i].to_f32() * cos.to_f32() + bf16_mul_sep(rot, sin).to_f32());
    }
    let (dq, dk, dv, dt) = (
        s.clone_htod(&q_in)?,
        s.clone_htod(&k_in)?,
        s.clone_htod(&v_in)?,
        s.clone_htod(&tbl)?,
    );
    let (mut dqo, mut dko, mut dvo) = (
        s.alloc_zeros::<bf16>(vcount)?,
        s.alloc_zeros::<bf16>(vcount)?,
        s.alloc_zeros::<bf16>(vcount)?,
    );
    unsafe {
        s.launch_builder(&f_axial)
            .arg(&dq)
            .arg(&dk)
            .arg(&dv)
            .arg(&dt)
            .arg(&mut dqo)
            .arg(&mut dko)
            .arg(&mut dvo)
            .arg(&vrows)
            .arg(&vheads)
            .arg(&vdim)
            .launch(ops::flat(vcount))?;
    }
    check_latent_site(
        "vision_axial_rope_prepare_bf16",
        &s.clone_dtoh(&dqo)?,
        &ax_exp,
        &ax_ctl,
        failures,
    )?;

    let vops_mod = cubin::module(&device.ctx, "vision_ops")?;
    let f_anchor = vops_mod.load_function("vision_anchor_reinject_bf16")?;
    let (arows, awidth) = (5usize, 1536usize);
    let states_in: Vec<bf16> = (0..arows * awidth).map(|i| bf16_pat(i, 97, 0.17)).collect();
    let anchor_in: Vec<bf16> = (0..arows * awidth)
        .map(|i| bf16_pat(i, 101, -0.23))
        .collect();
    let gates_in: Vec<bf16> = (0..arows).map(|i| bf16_pat(i, 37, 0.71)).collect();
    let raw_alpha = [0.0f32, 0.0f32];
    let alpha = bf16::from_f32(0.25);
    let mut anc_exp = vec![bf16::from_f32(0.0); states_in.len()];
    let mut anc_ctl = anc_exp.clone();
    for i in 0..states_in.len() {
        let sg = bf16_mul_sep(alpha, gates_in[i / awidth]);
        let delta = bf16_mul_sep(sg, anchor_in[i]);
        anc_exp[i] = bf16_add_sep(states_in[i], delta);
        anc_ctl[i] = bf16::from_f32(states_in[i].to_f32() + sg.to_f32() * anchor_in[i].to_f32());
    }
    let mut d_st = s.clone_htod(&states_in)?;
    let (d_an, d_ga, d_ra) = (
        s.clone_htod(&anchor_in)?,
        s.clone_htod(&gates_in)?,
        s.clone_htod(&raw_alpha)?,
    );
    unsafe {
        s.launch_builder(&f_anchor)
            .arg(&mut d_st)
            .arg(&d_an)
            .arg(&d_ga)
            .arg(&d_ra)
            .arg(&(arows as i32))
            .arg(&(awidth as i32))
            .arg(&0i32)
            .launch(ops::flat(states_in.len()))?;
    }
    check_latent_site(
        "vision_anchor_reinject_bf16",
        &s.clone_dtoh(&d_st)?,
        &anc_exp,
        &anc_ctl,
        failures,
    )
}

fn latent_check_vision_vae_ops(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let vops_mod = cubin::module(&device.ctx, "vision_ops")?;
    let f_chw = vops_mod.load_function("chw_to_nhwc_scale_shift_bf16")?;
    let (ch, h, w) = (3u32, 17u32, 19u32);
    let plane = (h * w) as usize;
    let ccount = ch as usize * plane;
    let chw_in: Vec<f32> = (0..ccount)
        .map(|i| bf16_pat(i, 103, 0.11).to_f32())
        .collect();
    let (sc, sh) = (1.375f32, -0.875f32);
    let (sc_b, sh_b) = (bf16::from_f32(sc), bf16::from_f32(sh));
    let mut chw_exp = vec![bf16::from_f32(0.0); ccount];
    let mut chw_ctl = chw_exp.clone();
    for i in 0..ccount {
        let x = bf16::from_f32(chw_in[(i % ch as usize) * plane + (i / ch as usize)]);
        chw_exp[i] = bf16_add_sep(bf16_mul_sep(x, sc_b), sh_b);
        chw_ctl[i] = bf16::from_f32(x.to_f32() * sc_b.to_f32() + sh_b.to_f32());
    }
    let d_chw_in = s.clone_htod(&chw_in)?;
    let mut d_chw_out = s.alloc_zeros::<bf16>(ccount)?;
    unsafe {
        s.launch_builder(&f_chw)
            .arg(&d_chw_in)
            .arg(&mut d_chw_out)
            .arg(&ch)
            .arg(&h)
            .arg(&w)
            .arg(&sc)
            .arg(&sh)
            .launch(ops::flat(ccount))?;
    }
    check_latent_site(
        "chw_to_nhwc_scale_shift_bf16",
        &s.clone_dtoh(&d_chw_out)?,
        &chw_exp,
        &chw_ctl,
        failures,
    )?;

    let f_dg = vops_mod.load_function("diagonal_gaussian_patch_bn_f32")?;
    let (lc, gh, gw) = (4u32, 8u32, 10u32);
    let (out_h, out_w, bn_c, mom_c) = (
        (gh / 2) as usize,
        (gw / 2) as usize,
        (lc * 4) as usize,
        (lc * 2) as usize,
    );
    let gcount = out_h * out_w * bn_c;
    let mut moments = vec![bf16::from_f32(0.0); gh as usize * gw as usize * mom_c];
    for hw in 0..(gh as usize * gw as usize) {
        for c in 0..lc as usize {
            moments[hw * mom_c + c] = bf16_pat(hw * lc as usize + c, 107, 0.29);
            moments[hw * mom_c + lc as usize + c] = bf16::from_f32(0.63671875);
        }
    }
    let noise: Vec<bf16> = (0..lc as usize * gh as usize * gw as usize)
        .map(|i| bf16_pat(i, 109, -0.31))
        .collect();
    let (rmean, rvar, dgeps) = (
        vec![bf16::from_f32(0.0); bn_c],
        vec![bf16::from_f32(0.75); bn_c],
        0.25f32,
    );
    let half_b = bf16::from_f32(0.5);
    let mut dg_exp = vec![bf16::from_f32(0.0); gcount];
    let mut dg_ctl = dg_exp.clone();
    for i in 0..gcount {
        let (token, c_bn) = (i / bn_c, i % bn_c);
        let (c, ph, pw) = (c_bn >> 2, (c_bn >> 1) & 1, c_bn & 1);
        let hw_in = (((token / out_w) << 1) + ph) * gw as usize + (((token % out_w) << 1) + pw);
        let mean = moments[hw_in * mom_c + c];
        let lv = moments[hw_in * mom_c + lc as usize + c];
        let std_val = bf16::from_f32(bf16_mul_sep(half_b, lv).to_f32().exp());
        let u = noise[c * gh as usize * gw as usize + hw_in];
        dg_exp[i] = bf16_add_sep(mean, bf16_mul_sep(std_val, u));
        dg_ctl[i] = bf16::from_f32(mean.to_f32() + std_val.to_f32() * u.to_f32());
    }
    let (d_mom, d_noi, d_rm, d_rv) = (
        s.clone_htod(&moments)?,
        s.clone_htod(&noise)?,
        s.clone_htod(&rmean)?,
        s.clone_htod(&rvar)?,
    );
    let null_ptr = 0u64;
    let mut d_dg_out = s.alloc_zeros::<f32>(gcount)?;
    unsafe {
        s.launch_builder(&f_dg)
            .arg(&d_mom)
            .arg(&d_noi)
            .arg(&d_rm)
            .arg(&d_rv)
            .arg(&null_ptr)
            .arg(&mut d_dg_out)
            .arg(&lc)
            .arg(&gh)
            .arg(&gw)
            .arg(&dgeps)
            .launch(ops::flat(gcount))?;
    }
    let got_dg: Vec<bf16> = s
        .clone_dtoh(&d_dg_out)?
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    check_latent_site(
        "diagonal_gaussian_patch_bn_f32",
        &got_dg,
        &dg_exp,
        &dg_ctl,
        failures,
    )
}

fn latent_check_q38_common_sites(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let common_mod = cubin::module(&device.ctx, "q38_common")?;
    let f_rsba = common_mod.load_function("rms_scaled_branch_add")?;
    let (rrows, rwidth) = (13usize, 256usize);
    let x_in: Vec<bf16> = (0..rrows * rwidth)
        .map(|i| bf16_pat(i, 113, 0.19))
        .collect();
    let br_sign: Vec<bf16> = (0..rrows * rwidth)
        .map(|i| bf16::from_f32(if (i * 23 + 5) % 2 == 0 { 1.0 } else { -1.0 }))
        .collect();
    let rw_vec: Vec<bf16> = (0..rwidth).map(|d| bf16_pat(d, 127, -0.37)).collect();
    let (reps, rlim, rscale) = (3.0f32, 100.0f32, 0.6875f32);
    let mult = bf16::from_f32(rscale);
    let mut rsba_exp = vec![bf16::from_f32(0.0); x_in.len()];
    let mut rsba_ctl = rsba_exp.clone();
    for i in 0..x_in.len() {
        let normed = bf16::from_f32(br_sign[i].to_f32() * 0.5 * rw_vec[i % rwidth].to_f32());
        rsba_exp[i] = bf16_add_sep(x_in[i], bf16_mul_sep(normed, mult));
        rsba_ctl[i] = bf16::from_f32(x_in[i].to_f32() + normed.to_f32() * mult.to_f32());
    }
    let mut d_rx = s.clone_htod(&x_in)?;
    let (d_rbr, d_rw) = (s.clone_htod(&br_sign)?, s.clone_htod(&rw_vec)?);
    unsafe {
        s.launch_builder(&f_rsba)
            .arg(&mut d_rx)
            .arg(&d_rbr)
            .arg(&d_rw)
            .arg(&(rwidth as u32))
            .arg(&reps)
            .arg(&rlim)
            .arg(&rscale)
            .launch(LaunchConfig {
                grid_dim: (rrows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    check_latent_site(
        "rms_scaled_branch_add",
        &s.clone_dtoh(&d_rx)?,
        &rsba_exp,
        &rsba_ctl,
        failures,
    )?;

    let f_csr = common_mod.load_function("channel_scale_residual_bf16")?;
    let (crows, cwidth) = (17u32, 192u32);
    let cs_n = (crows * cwidth) as usize;
    let res_in: Vec<bf16> = (0..cs_n).map(|i| bf16_pat(i, 131, -0.13)).collect();
    let br_in: Vec<bf16> = (0..cs_n).map(|i| bf16_pat(i, 137, 0.23)).collect();
    let sc_in: Vec<bf16> = (0..cwidth as usize)
        .map(|c| bf16_pat(c, 139, 0.41))
        .collect();
    let mut csr_exp = vec![bf16::from_f32(0.0); cs_n];
    let mut csr_ctl = csr_exp.clone();
    for i in 0..cs_n {
        let c = i % cwidth as usize;
        csr_exp[i] = bf16_add_sep(res_in[i], bf16_mul_sep(br_in[i], sc_in[c]));
        csr_ctl[i] = bf16::from_f32(res_in[i].to_f32() + br_in[i].to_f32() * sc_in[c].to_f32());
    }
    let (d_res, d_br, d_sc) = (
        s.clone_htod(&res_in)?,
        s.clone_htod(&br_in)?,
        s.clone_htod(&sc_in)?,
    );
    let mut d_cy = s.alloc_zeros::<bf16>(cs_n)?;
    unsafe {
        s.launch_builder(&f_csr)
            .arg(&d_res)
            .arg(&d_br)
            .arg(&d_sc)
            .arg(&mut d_cy)
            .arg(&crows)
            .arg(&cwidth)
            .launch(ops::flat(cs_n))?;
    }
    check_latent_site(
        "channel_scale_residual_bf16",
        &s.clone_dtoh(&d_cy)?,
        &csr_exp,
        &csr_ctl,
        failures,
    )
}

fn latent_check_snake(device: &Device, failures: &mut Vec<String>) -> Result<()> {
    let s = &device.stream;
    let common_mod = cubin::module(&device.ctx, "q38_common")?;
    let f_snake = common_mod.load_function("snake_rows_bf16")?;
    let (srows, sch) = (19usize, 64usize);
    let scnt = srows * sch;
    let sx_in: Vec<bf16> = (0..scnt).map(|i| bf16_pat(i, 149, 0.33)).collect();
    let sa_in: Vec<bf16> = (0..sch)
        .map(|c| bf16::from_f32(0.75 + ((c * 17) % 29) as f32 / 16.0))
        .collect();
    let mut snk_exp = vec![bf16::from_f32(0.0); scnt];
    let mut snk_ctl = snk_exp.clone();
    for i in 0..scnt {
        let a = sa_in[i % sch];
        let a_eps = bf16::from_f32(a.to_f32() + 1e-9f32);
        let recip = bf16::from_f32(1.0f32 / a_eps.to_f32());
        let sv = bf16::from_f32(bf16_mul_sep(a, sx_in[i]).to_f32().sin());
        let s2 = bf16_mul_sep(sv, sv);
        snk_exp[i] = bf16_add_sep(sx_in[i], bf16_mul_sep(recip, s2));
        snk_ctl[i] = bf16::from_f32(sx_in[i].to_f32() + recip.to_f32() * s2.to_f32());
    }
    let (d_sx, d_sa) = (s.clone_htod(&sx_in)?, s.clone_htod(&sa_in)?);
    let mut d_sy = s.alloc_zeros::<bf16>(scnt)?;
    unsafe {
        s.launch_builder(&f_snake)
            .arg(&d_sx)
            .arg(&d_sa)
            .arg(&mut d_sy)
            .arg(&(scnt as i64))
            .arg(&(sch as i32))
            .launch(ops::flat(scnt))?;
    }
    check_latent_site(
        "snake_rows_bf16",
        &s.clone_dtoh(&d_sy)?,
        &snk_exp,
        &snk_ctl,
        failures,
    )
}

#[test]
#[ignore = "requires a GPU"]
fn bf16_separate_rounding_latent_sites_gpu() -> Result<()> {
    let device = Device::new(0)?;
    if device.info.arch.fp16_stored_half() {
        eprintln!(
            "SKIP bf16_separate_rounding_latent_sites_gpu: fp16_stored_half device ({:?})",
            device.info.arch
        );
        return Ok(());
    }
    let ops = ops::Ops::new(&device.ctx)?;
    let mut failures = Vec::new();
    latent_check_rope_kv(&device.stream, &ops, &mut failures)?;
    latent_check_tree_rope_kv(&device, &mut failures)?;
    latent_check_rotary_prefix(&device, &mut failures)?;
    latent_check_rmsnorm_rotary_q_kv(&device, &mut failures)?;
    latent_check_rmsnorm_rotary_gqa(&device, &mut failures)?;
    latent_check_vision_rope_and_anchor(&device, &mut failures)?;
    latent_check_vision_vae_ops(&device, &mut failures)?;
    latent_check_q38_common_sites(&device, &mut failures)?;
    latent_check_snake(&device, &mut failures)?;
    ensure!(
        failures.is_empty(),
        "BF16 separate rounding mismatches: {}",
        failures.join(", ")
    );
    Ok(())
}
