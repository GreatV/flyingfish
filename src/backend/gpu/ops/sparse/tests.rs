use super::*;

#[test]
fn face_counts_preserve_empty_faces_and_reject_invalid_scans() -> Result<()> {
    let offsets = vec![0, 0, 3, 3, 11, 12, 12];
    let allocation = offsets.as_ptr();
    assert_eq!(largest_face(&offsets)?, 8);
    let counts = face_counts_from_offsets(offsets);
    assert_eq!(counts, [0, 3, 0, 8, 1, 0]);
    assert_eq!(counts.as_ptr(), allocation);
    for invalid in [&[][..], &[0], &[1, 2], &[0, 5, 4]] {
        assert!(largest_face(invalid).is_err());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn sparse_fp16_store_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::blas::Blas;
    use crate::backend::gpu::ops::common::Ops;
    use std::rc::Rc;

    crate::test_support::gpu_window("GPU window required")?;
    let root = std::env::temp_dir().join(format!("ff-sparse-fault-a-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let run = (|| -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let fp16_store = device.info.arch.fp16_stored_half();
        let channels = 32usize;
        let rows = 4usize;
        let gn = BatchGroupNorm::new(&device, &[0, 2, 4], channels, 4, 1e-6, 16 << 20)?;
        let x_f16 = s.clone_htod(&vec![f16::ZERO; rows * channels])?;
        let y_f16 = s.alloc_zeros::<f16>(rows * channels)?;
        let gamma = s.clone_htod(&vec![0.0f32; channels])?;
        let mut beta = s.alloc_zeros::<f32>(channels)?;
        let mut run_gn = |b: f32| -> Result<()> {
            s.memcpy_htod(&vec![b; channels], &mut beta)?;
            let xv = view(
                &x_f16,
                s,
                0,
                [rows as u32, channels as u32],
                [channels as u64, 1],
            )?;
            let gv = view(&gamma, s, 0, [channels as u32], [1])?;
            let bv = view(&beta, s, 0, [channels as u32], [1])?;
            let mut yv = TensorMut(view(
                &y_f16,
                s,
                0,
                [rows as u32, channels as u32],
                [channels as u64, 1],
            )?);
            gn.run(xv, [gv, bv], &mut yv)
        };
        run_gn(65504.0)?;
        for (label, b) in [
            ("pos_overflow", 65520.0f32),
            ("neg_overflow", -70000.0),
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
        ] {
            let res = run_gn(b);
            if fp16_store {
                let err = res.expect_err("batch group norm FP16 store fault escaped");
                ensure!(
                    format!("{err:#}").contains("batch group norm"),
                    "{label} gn error missing module: {err:#}"
                );
            } else {
                res?;
            }
        }
        run_gn(65504.0)?;

        let sites = SparseSites::new((0..rows as i32).map(|i| [0, i, 0, 0]).collect())?;
        let conv = SparseConv::<f32>::promoted(&device, &sites, [8, 8], 16 << 20)?;
        let ops = Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(true, "sparse conv fault test".into())),
        )?;
        let in_f32 = s.clone_htod(&vec![0.0f32; rows * 8])?;
        let weight = s.clone_htod(&vec![0.0f32; 8 * (27 * 8)])?;
        let mut bias = s.alloc_zeros::<f32>(8)?;
        let out_f16 = s.alloc_zeros::<f16>(rows * 8)?;
        let mut run_conv = |b: f32| -> Result<()> {
            s.memcpy_htod(&vec![b; 8], &mut bias)?;
            let iv = view(&in_f32, s, 0, [rows as u32, 8], [8, 1])?;
            let wv = view(&weight, s, 0, [8, 27 * 8], [27 * 8, 1])?;
            let bv = view(&bias, s, 0, [8], [1])?;
            let mut ov = TensorMut(view(&out_f16, s, 0, [rows as u32, 8], [8, 1])?);
            conv.run_promoted(&blas, iv, wv, bv, &mut ov)
        };
        run_conv(65504.0)?;
        for (label, b) in [
            ("pos_overflow", 65520.0f32),
            ("neg_overflow", -70000.0),
            ("nan", f32::NAN),
            ("pos_inf", f32::INFINITY),
        ] {
            let res = run_conv(b);
            if fp16_store {
                let err = res.expect_err("promoted sparse conv FP16 store fault escaped");
                ensure!(
                    format!("{err:#}").contains("promoted sparse conv"),
                    "{label} sparse conv error missing module: {err:#}"
                );
            } else {
                res?;
            }
        }
        run_conv(65504.0)?;
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    run
}

/// The device map of the sites equals the host map; a differing slot names its row and tap.
#[cfg(feature = "cuda")]
fn check_neighbour_map(device: &Device, sites: &SparseSites, host: &[[i32; 27]]) -> Result<()> {
    let map = neighbour_map(device, sites)?;
    let got = device.stream.clone_dtoh(&map)?;
    let want = host.as_flattened();
    ensure!(
        got.len() == want.len(),
        "the device map holds {} slots and the host map {}",
        got.len(),
        want.len()
    );
    if let Some(slot) = (0..want.len()).find(|&slot| got[slot] != want[slot]) {
        anyhow::bail!(
            "slot {slot} (row {}, tap {}): device {}, host {}",
            slot / 27,
            slot % 27,
            got[slot],
            want[slot]
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "sparse neighbour map on a GPU: the device map against the host map"]
fn sparse_neighbour_map_matches_the_host_map_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    // The boundary table: every site of the box [0,5) cubed (the sites at 0 and at 4 lack the
    // neighbours beyond the box), two sites one and two below I32::MAX on z, and one site of
    // another batch.
    let mut boundary: Vec<[i32; 4]> = (0..5)
        .flat_map(|z| (0..5).flat_map(move |y| (0..5).map(move |x| [0, z, y, x])))
        .collect();
    boundary.extend([
        [0, i32::MAX - 2, 0, 0],
        [0, i32::MAX - 1, 0, 0],
        [1, 0, 0, 0],
    ]);
    let sites = SparseSites::new(boundary.clone())?;
    let host = sites.neighbours_3x3()?;
    assert_eq!(host[0][0], -1);
    assert_eq!(host[0][13], 0);
    assert_eq!(host[0][26], 31);
    assert_eq!(host[124][13], 124);
    assert_eq!(host[124][26], -1);
    assert_eq!(host[125][22], 126);
    assert_eq!(host[126][22], -1);
    assert_eq!(
        host[127]
            .iter()
            .copied()
            .filter(|&row| row >= 0)
            .collect::<Vec<_>>(),
        [127]
    );
    let device = Device::new(0)?;
    check_neighbour_map(&device, &sites, &host)?;
    // The control: one site moved to a free cell; the device map follows and differs from the first.
    boundary[31] = [0, 9, 9, 9];
    let moved = SparseSites::new(boundary)?;
    let moved_host = moved.neighbours_3x3()?;
    ensure!(
        moved_host != host,
        "the moved site left the host map unchanged"
    );
    check_neighbour_map(&device, &moved, &moved_host)?;
    // A site at I32::MAX has a neighbour beyond the range of I32.
    let overflow = SparseSites::new(vec![[0, i32::MAX, 0, 0]])?;
    ensure!(
        overflow.neighbours_3x3().is_err(),
        "the host map accepted I32::MAX"
    );
    ensure!(
        neighbour_map(&device, &overflow).is_err(),
        "the device map accepted I32::MAX"
    );
    // The production scale: the first 7,557,997 candidates of the box of side 200 in lexicographic
    // order, with every candidate of (z*7919 + y*104_729 + x*1_299_709) % 53 == 0 left out.
    let rows = 7_557_997usize;
    let mut production = Vec::with_capacity(rows);
    'search: for z in 0..200 {
        for y in 0..200 {
            for x in 0..200 {
                if (z * 7919 + y * 104_729 + x * 1_299_709) % 53 != 0 {
                    production.push([0, z, y, x]);
                    if production.len() == rows {
                        break 'search;
                    }
                }
            }
        }
    }
    ensure!(
        production.len() == rows,
        "the production shape holds {} rows",
        production.len()
    );
    let sites = SparseSites::new(production)?;
    let host = sites.neighbours_3x3()?;
    check_neighbour_map(&device, &sites, &host)?;
    println!(
        "PASS SPARSE_NEIGHBOUR_MAP rows={rows} boundary_rows=128 control=moved overflow=error"
    );
    Ok(())
}
