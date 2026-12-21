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

/// The tile rule: the fewest tiles of equal rows whose columns hold at most 2 GiB each.
#[test]
fn sparse_tile_rule_splits_the_rows_by_their_bytes_alone() {
    // The last stage of the mesh decoder of the request at 1024, seed 8 (3,123,645 sites of 128
    // channels) takes eleven tiles; 2,097,152 sites of 64 channels take four; a bank within 2 GiB
    // is one tile; 2^40 rows of 1 MiB take 2^29 tiles of 2,048 rows.
    assert_eq!(rows_per_tile(3_123_645, 27 * 128 * 2), 283_968);
    assert_eq!(rows_per_tile(2_097_152, 27 * 64 * 2), 524_288);
    assert_eq!(rows_per_tile(524_288, 27 * 64 * 2), 524_288);
    assert_eq!(rows_per_tile(1 << 40, 1 << 20), 2_048);
    for &(rows, row_bytes) in &[
        (1usize, 54usize),
        (303_465, 6_944),
        (3_123_645, 6_912),
        (7_557_997, 6_912),
        (1 << 40, 1 << 20),
    ] {
        let tile = rows_per_tile(rows, row_bytes);
        assert!(tile > 0);
        let tiles = rows.div_ceil(tile);
        assert!(tile as u128 * row_bytes as u128 <= TILE_BYTES);
        assert!(tiles <= 1 || (rows.div_ceil(tiles - 1) as u128) * row_bytes as u128 > TILE_BYTES);
    }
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

/// The block that takes every free byte but 512 MiB beside the map of `rows` sites and its lookup
/// tables: the block and the free bytes beside it.
#[cfg(feature = "cuda")]
fn block_beside_map(device: &Device, rows: usize) -> Result<(CudaSlice<u8>, usize)> {
    // A map row holds 27 I32; the lookup tables hold 9 I32 a row.
    let beside = rows * 36 * size_of::<i32>() + (512 << 20);
    device.stream.synchronize()?;
    let (free, _) = device.ctx.mem_get_info()?;
    let block = unsafe {
        device.stream.alloc::<u8>(
            free.checked_sub(beside)
                .context("the free memory is below the map, its tables and 1 GiB")?,
        )?
    };
    device.stream.synchronize()?;
    let (free, _) = device.ctx.mem_get_info()?;
    Ok((block, free))
}

/// Both constructors beside a block that leaves one tile of free memory take for the columns the
/// free memory that is left after the map: fewer rows than the sites, at most the free bytes, at
/// least the free bytes less eight times the map and its tables, and the output of the tile is that
/// of the conv over all rows at once. A budget bounds the columns to its own rows.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "sparse conv on a GPU: the tile that the free memory bounds"]
fn sparse_conv_tile_bounded_by_free_memory_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::blas::Blas;
    use crate::backend::gpu::ops::common::Ops;
    use crate::test_support::TempDir;
    use std::rc::Rc;

    crate::test_support::gpu_window("GPU window required")?;
    let runtime = TempDir::new("sparse-conv-free-bound")?;
    // The 262,144 sites of the box [0,64)x[0,64)x[0,64): the gathered columns of both constructors
    // (27 times 64 F16 and 27 times 64 plus 8 F32 a row) hold within one tile of 2 GiB. Output o
    // takes channel o of the site that tap 3o + 1 names.
    let rows = 262_144usize;
    let channels = 64usize;
    let out = 8usize;
    let width = 27 * channels;
    let map = rows * 27 * size_of::<i32>();
    let tables = rows * 9 * size_of::<i32>();
    let sites = SparseSites::new(
        (0..rows as i32)
            .map(|i| [0, i / 4096, (i / 64) % 64, i % 64])
            .collect(),
    )?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let blas = Blas::new(
        &device,
        &ops,
        runtime.path(),
        Rc::new(Closure::new(true, "sparse conv free bound test".into())),
    )?;
    let half = || -> Result<(usize, usize, usize)> {
        let input: Vec<f16> = (0..rows * channels)
            .map(|i| f16::from_f32((i % 251) as f32))
            .collect();
        let mut weight = vec![f16::ZERO; out * width];
        for o in 0..out {
            weight[o * width + (o * 3 + 1) * channels + o] = f16::from_f32(1.0);
        }
        let input = s.clone_htod(&input)?;
        let weight = s.clone_htod(&weight)?;
        let bias = s.clone_htod(&vec![f16::ZERO; out])?;
        let weight = view(&weight, s, 0, [out as u32, width as u32], [width as u64, 1])?;
        let bias = view(&bias, s, 0, [out as u32], [1])?;
        let run = |conv: &SparseConv| -> Result<Vec<f16>> {
            let mut output = s.alloc_zeros::<f16>(rows * out)?;
            conv.run(&blas, &input, weight, bias, &mut output)?;
            Ok(s.clone_dtoh(&output)?)
        };
        let full = SparseConv::new(&device, &sites, channels, usize::MAX)?;
        ensure!(
            full.tile == rows,
            "the tile over all rows is {} of {rows}",
            full.tile
        );
        let want = run(&full)?;
        drop(full);
        ensure!(
            want.iter().any(|v| v.to_bits() != 0),
            "the output over all rows is all zero"
        );
        let row_bytes = width * size_of::<f16>();
        let budgeted_rows = (300 << 20) / row_bytes;
        let budgeted = SparseConv::new(&device, &sites, channels, map + (300 << 20))?;
        ensure!(
            budgeted.tile == budgeted_rows,
            "the budgeted tile is {} against {budgeted_rows} rows",
            budgeted.tile
        );
        drop(budgeted);
        let (block, free) = block_beside_map(&device, rows)?;
        let conv = SparseConv::new(&device, &sites, channels, usize::MAX)?;
        drop(block);
        let columns = conv.tile * row_bytes;
        ensure!(
            conv.tile > 0 && conv.tile < rows,
            "the tile is {} of {rows} rows",
            conv.tile
        );
        ensure!(
            columns <= free,
            "the columns of {columns} bytes exceed the {free} free bytes"
        );
        ensure!(
            columns + 8 * (map + tables) >= free,
            "the columns of {columns} bytes leave more than eight times the map and its tables of {free} free bytes"
        );
        let got = run(&conv)?;
        let wrong = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits());
        ensure!(
            wrong.is_none(),
            "the bounded output differs at index {}",
            wrong.unwrap_or(0)
        );
        Ok((free, conv.tile, budgeted_rows))
    }();
    // The decoders read their workspace budget after a stream synchronization; the memory pool has
    // then released what the step before freed.
    device.stream.synchronize()?;
    let promoted = || -> Result<(usize, usize, usize)> {
        let input: Vec<f32> = (0..rows * channels).map(|i| (i % 251) as f32).collect();
        let mut weight = vec![0.0f32; out * width];
        for o in 0..out {
            weight[o * width + (o * 3 + 1) * channels + o] = 1.0;
        }
        let input = s.clone_htod(&input)?;
        let weight = s.clone_htod(&weight)?;
        let bias = s.clone_htod(&vec![0.0f32; out])?;
        let run = |conv: &SparseConv<f32>| -> Result<Vec<f32>> {
            let output = s.alloc_zeros::<f32>(rows * out)?;
            conv.run_promoted(
                &blas,
                view(
                    &input,
                    s,
                    0,
                    [rows as u32, channels as u32],
                    [channels as u64, 1],
                )?,
                view(&weight, s, 0, [out as u32, width as u32], [width as u64, 1])?,
                view(&bias, s, 0, [out as u32], [1])?,
                &mut TensorMut(view(
                    &output,
                    s,
                    0,
                    [rows as u32, out as u32],
                    [out as u64, 1],
                )?),
            )?;
            Ok(s.clone_dtoh(&output)?)
        };
        let full = SparseConv::<f32>::promoted(&device, &sites, [channels, out], usize::MAX)?;
        ensure!(
            full.tile == rows,
            "the promoted tile over all rows is {} of {rows}",
            full.tile
        );
        let want = run(&full)?;
        drop(full);
        ensure!(
            want.iter().any(|v| v.to_bits() != 0),
            "the promoted output over all rows is all zero"
        );
        let row_bytes = (width + out) * size_of::<f32>();
        let budgeted_rows = (300 << 20) / row_bytes;
        let budgeted =
            SparseConv::<f32>::promoted(&device, &sites, [channels, out], map + (300 << 20))?;
        ensure!(
            budgeted.tile == budgeted_rows,
            "the promoted budgeted tile is {} against {budgeted_rows} rows",
            budgeted.tile
        );
        drop(budgeted);
        let (block, free) = block_beside_map(&device, rows)?;
        let conv = SparseConv::<f32>::promoted(&device, &sites, [channels, out], usize::MAX)?;
        drop(block);
        let columns = conv.tile * row_bytes;
        ensure!(
            conv.tile > 0 && conv.tile < rows,
            "the promoted tile is {} of {rows} rows",
            conv.tile
        );
        ensure!(
            columns <= free,
            "the promoted columns of {columns} bytes exceed the {free} free bytes"
        );
        ensure!(
            columns + 8 * (map + tables) >= free,
            "the promoted columns of {columns} bytes leave more than eight times the map and its tables of {free} free bytes"
        );
        let got = run(&conv)?;
        let wrong = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits());
        ensure!(
            wrong.is_none(),
            "the bounded promoted output differs at index {}",
            wrong.unwrap_or(0)
        );
        Ok((free, conv.tile, budgeted_rows))
    }();
    let (half, promoted) = match (half, promoted) {
        (Ok(half), Ok(promoted)) => (half, promoted),
        (half, promoted) => anyhow::bail!(
            "the constructors beside the block: half [{half:?}] promoted [{promoted:?}]"
        ),
    };
    println!(
        "PASS SPARSE_CONV_FREE_BOUND rows={rows} half_free_bytes={} half_tile={} half_budget_tile={} promoted_free_bytes={} promoted_tile={} promoted_budget_tile={}",
        half.0, half.1, half.2, promoted.0, promoted.1, promoted.2
    );
    Ok(())
}

/// The tile of a sparse convolution follows its rows and its channels alone. With 2,097,152 sites
/// of 64 channels the gathered columns of all rows are 6.75 GiB, so a tile is 524,288 rows, four
/// tiles, with every budget that holds room for it; the outputs under two such budgets are
/// bit-equal. The weights are dense: every product of the GEMM rounds.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "sparse conv on a GPU: the tile by rows and channels alone"]
fn sparse_conv_tile_by_rows_and_channels_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::blas::Blas;
    use crate::backend::gpu::ops::common::Ops;
    use crate::test_support::TempDir;
    use std::rc::Rc;

    crate::test_support::gpu_window("GPU window required")?;
    let runtime = TempDir::new("sparse-conv-tile-rule")?;
    let rows = 2_097_152usize;
    let channels = 64usize;
    let out = 64usize;
    let width = 27 * channels;
    let row_bytes = width * size_of::<f16>();
    let tile = rows_per_tile(rows, row_bytes);
    ensure!(
        tile == 524_288,
        "the tile of {rows} rows is {tile}, not 524_288"
    );
    let sites = SparseSites::new(
        (0..rows as i32)
            .map(|i| [0, i / 65_536, (i / 256) % 256, i % 256])
            .collect(),
    )?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let blas = Blas::new(
        &device,
        &ops,
        runtime.path(),
        Rc::new(Closure::new(true, "sparse conv tile rule test".into())),
    )?;
    let input: Vec<f16> = (0..rows * channels)
        .map(|i| f16::from_f32(((i * 7) % 251) as f32 / 8.0 - 15.5))
        .collect();
    let weight: Vec<f16> = (0..out * width)
        .map(|i| f16::from_f32(((i * 13) % 97) as f32 / 32.0 - 1.5))
        .collect();
    let bias: Vec<f16> = (0..out)
        .map(|o| f16::from_f32(o as f32 / 64.0 - 0.5))
        .collect();
    let input = s.clone_htod(&input)?;
    let weight = s.clone_htod(&weight)?;
    let bias = s.clone_htod(&bias)?;
    let weight = view(&weight, s, 0, [out as u32, width as u32], [width as u64, 1])?;
    let bias = view(&bias, s, 0, [out as u32], [1])?;
    let run = |budget: usize| -> Result<(usize, Vec<f16>)> {
        let conv = SparseConv::new(&device, &sites, channels, budget)?;
        let tile = conv.tile;
        let mut output = s.alloc_zeros::<f16>(rows * out)?;
        conv.run(&blas, &input, weight, bias, &mut output)?;
        let output = s.clone_dtoh(&output)?;
        drop(conv);
        Ok((tile, output))
    };
    let (tile_a, a) = run(usize::MAX)?;
    // A budget that holds the map of the sites, the columns of one tile and 256 MiB more.
    let (tile_b, b) = run(map_bytes(rows)? + tile * row_bytes + (256 << 20))?;
    ensure!(
        tile_a == tile && tile_b == tile,
        "the tiles are {tile_a} and {tile_b}, not {tile}"
    );
    ensure!(a.iter().any(|v| v.to_bits() != 0), "the output is all zero");
    let wrong = (0..a.len()).find(|&i| a[i].to_bits() != b[i].to_bits());
    ensure!(
        wrong.is_none(),
        "the outputs under the two budgets differ at index {}",
        wrong.unwrap_or(0)
    );
    println!(
        "PASS SPARSE_CONV_TILE_RULE rows={rows} channels={channels} tile={tile} tiles={} outputs={}",
        rows.div_ceil(tile),
        a.len()
    );
    Ok(())
}

/// The block that leaves `leave` bytes of the free memory of the device, less the rounding of the
/// block: the block and the free bytes beside it.
#[cfg(feature = "cuda")]
fn block_leaving(device: &Device, leave: usize) -> Result<(CudaSlice<u8>, usize)> {
    let (free, _) = device.ctx.mem_get_info()?;
    let bytes = free
        .checked_sub(leave)
        .context("the free memory is below what the block leaves")?;
    ensure!(bytes > 0, "no block fits beside {leave} bytes");
    let block = unsafe { device.stream.alloc::<u8>(bytes)? };
    let (free, _) = device.ctx.mem_get_info()?;
    Ok((block, free))
}

/// The bytes of the default memory pool of the device that no allocation holds.
#[cfg(feature = "cuda")]
fn pool_free(device: &Device) -> Result<u64> {
    use cudarc::driver::sys::{self, CUmemPool_attribute};
    let mut pool = std::ptr::null_mut();
    let (mut reserved, mut used) = (0u64, 0u64);
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, device.ctx.cu_device()).result()?;
        sys::cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            (&mut reserved as *mut u64).cast(),
        )
        .result()?;
        sys::cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            (&mut used as *mut u64).cast(),
        )
        .result()?;
    }
    Ok(reserved.saturating_sub(used))
}

/// The bytes that a memory pool of the device reserves for its first allocation, of one byte, read
/// from a pool of the device made for the reading.
#[cfg(feature = "cuda")]
fn segment_of(device: &Device) -> Result<usize> {
    use cudarc::driver::result::{self, mem_pool};
    use cudarc::driver::sys::{self, CUmemAllocationType, CUmemLocationType, CUmemPool_attribute};
    #[repr(C)]
    struct DeviceLocation {
        type_: CUmemLocationType,
        id: std::ffi::c_int,
    }
    const _: () = assert!(size_of::<DeviceLocation>() == size_of::<sys::CUmemLocation>());
    const _: () = assert!(align_of::<DeviceLocation>() == align_of::<sys::CUmemLocation>());
    let mut properties: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
    properties.allocType = CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = unsafe {
        std::mem::transmute::<DeviceLocation, sys::CUmemLocation>(DeviceLocation {
            type_: CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: device.ctx.cu_device(),
        })
    };
    let pool = unsafe { mem_pool::create(&properties)? };
    let reserved = (|| -> Result<u64> {
        let block = unsafe { mem_pool::alloc_async(pool, 1, device.stream.cu_stream())? };
        let mut reserved = 0u64;
        let attribute = unsafe {
            mem_pool::get_attribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                (&mut reserved as *mut u64).cast(),
            )
        };
        unsafe { result::free_async(block, device.stream.cu_stream())? };
        device.stream.synchronize()?;
        attribute?;
        Ok(reserved)
    })();
    unsafe { mem_pool::destroy(pool)? };
    usize::try_from(reserved?).context("memory pool segment size overflow")
}

/// The tiles beside the cached lookup tables of the sites for one constructor. `sizes` holds the
/// sites, the bytes of the map, of one segment of the pool, of one row of the columns and the bytes
/// the block leaves; `build` takes the workspace budget, and `check` a convolution and returns its
/// tile. At each of four offsets of the free memory a block leaves what `sizes` names, a map of the
/// sites that stays alive leaves its lookup tables to the pool, and three constructors are built:
/// with the columns bounded by the free memory only, by a budget of half a map less 16 MiB and by a
/// budget of 8 MiB.
#[cfg(feature = "cuda")]
fn beside_cached_tables<C>(
    device: &Device,
    sites: &SparseSites,
    sizes: [usize; 5],
    build: &dyn Fn(usize) -> Result<C>,
    check: &dyn Fn(&C) -> Result<usize>,
) -> Result<Vec<[usize; 3]>> {
    let [rows, map, segment, row_bytes, leave] = sizes;
    let near = map / 2 - (16 << 20);
    let mut tiles = Vec::new();
    for offset in 0..4usize {
        let mut at_offset = [0; 3];
        for (index, columns) in [usize::MAX, near, 8 << 20].into_iter().enumerate() {
            // The pool released what the phase before freed.
            device.stream.synchronize()?;
            let (block, _) = block_leaving(device, leave + offset * (segment / 4))?;
            // The map of the sites stays alive and has left its lookup tables to the pool.
            let _first = neighbour_map(device, sites)?;
            let (beside, _) = device.ctx.mem_get_info()?;
            let held = usize::try_from(pool_free(device)?)?;
            let second = build(if columns == usize::MAX {
                usize::MAX
            } else {
                map + columns
            })?;
            drop(block);
            let tile = check(&second)?;
            ensure!(
                tile > 0 && tile < rows,
                "the tile beside the cached tables is {tile} of {rows} rows at offset {offset} phase {index}"
            );
            let room = beside.saturating_sub(map + segment);
            if columns == usize::MAX {
                // The map can take bytes that the pool held before it grew.
                ensure!(
                    tile * row_bytes <= room + held,
                    "the columns of {} bytes exceed the {} bytes left after the map and one segment and the {held} bytes the pool holds at offset {offset}",
                    tile * row_bytes,
                    room
                );
            } else {
                ensure!(
                    tile == columns / row_bytes,
                    "the tile beside the cached tables within a budget of {columns} bytes is {tile} rows, not {} at offset {offset}",
                    columns / row_bytes
                );
            }
            at_offset[index] = tile;
        }
        tiles.push(at_offset);
    }
    Ok(tiles)
}

/// Both constructors beside a block while the pool serves their lookup tables from the memory that
/// the map of the sites built before them freed, a map that stays alive. At four offsets of the
/// free device memory the columns bounded by the free memory take at most what is left after the
/// map, one segment of the pool and the bytes the pool holds; a budget of half a map less 16 MiB
/// and one of 8 MiB give their own rows; the output of every tile is that of the conv built with
/// every room there is, whose tile is the rule's. The lookup tables and the map of the sites are
/// whole segments of the pool.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "sparse conv on a GPU: the tile beside a map that took fresh memory"]
fn sparse_conv_tile_after_cached_tables_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::blas::Blas;
    use crate::backend::gpu::ops::common::Ops;
    use crate::test_support::TempDir;
    use std::rc::Rc;

    crate::test_support::gpu_window("GPU window required")?;
    let runtime = TempDir::new("sparse-conv-cached-tables")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let blas = Blas::new(
        &device,
        &ops,
        runtime.path(),
        Rc::new(Closure::new(true, "sparse conv cached tables test".into())),
    )?;
    // A lookup table row holds 4 I32 and 5 I32, a map row 27 I32: one quarter of the pool segment
    // as the row count makes the tables and the map whole segments. Output o takes channel o of
    // the site that tap 3o + 1 names.
    let segment = segment_of(&device)?;
    let rows = segment / 4;
    ensure!(
        [16, 20, 108]
            .iter()
            .all(|&bytes| (bytes * rows).is_multiple_of(segment)),
        "one quarter of the pool segment of {segment} bytes is not whole segments of the tables and the map"
    );
    let sites = SparseSites::new(
        (0..rows as i32)
            .map(|i| [0, i / 65_536, (i / 256) % 256, i % 256])
            .collect(),
    )?;
    let channels = 8usize;
    // A tile of the conv starts at a multiple of its rows, and the output view of a tile must start
    // at a 16 byte boundary: an output width of 8 gives that for every tile.
    let out = 8usize;
    let width = 27 * channels;
    let map = map_bytes(rows)?;
    // The block leaves the lookup tables, two maps, half a map for the columns and one segment.
    let leave = map_table_bytes(rows)? + 2 * map + map / 2 + segment;
    let half = || -> Result<Vec<[usize; 3]>> {
        let input: Vec<f16> = (0..rows * channels)
            .map(|i| f16::from_f32((i % 251) as f32))
            .collect();
        let mut weight = vec![f16::ZERO; out * width];
        for o in 0..out {
            weight[o * width + (o * 3 + 1) * channels + o] = f16::from_f32(1.0);
        }
        let input = s.clone_htod(&input)?;
        let weight = s.clone_htod(&weight)?;
        let bias = s.clone_htod(&vec![f16::ZERO; out])?;
        let weight = view(&weight, s, 0, [out as u32, width as u32], [width as u64, 1])?;
        let bias = view(&bias, s, 0, [out as u32], [1])?;
        let run = |conv: &SparseConv| -> Result<Vec<f16>> {
            let mut output = s.alloc_zeros::<f16>(rows * out)?;
            conv.run(&blas, &input, weight, bias, &mut output)?;
            Ok(s.clone_dtoh(&output)?)
        };
        let full = SparseConv::new(&device, &sites, channels, usize::MAX)?;
        ensure!(
            full.tile == rows_per_tile(rows, width * size_of::<f16>()),
            "the tile over all rows is {} of {rows}, the rule {}",
            full.tile,
            rows_per_tile(rows, width * size_of::<f16>())
        );
        let want = run(&full)?;
        drop(full);
        ensure!(
            want.iter().any(|v| v.to_bits() != 0),
            "the output over all rows is all zero"
        );
        beside_cached_tables(
            &device,
            &sites,
            [rows, map, segment, width * size_of::<f16>(), leave],
            &|budget| SparseConv::new(&device, &sites, channels, budget),
            &|conv| {
                let got = run(conv)?;
                let wrong = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits());
                ensure!(
                    wrong.is_none(),
                    "the output beside the cached tables differs at index {}",
                    wrong.unwrap_or(0)
                );
                Ok(conv.tile)
            },
        )
    }();
    device.stream.synchronize()?;
    let promoted = || -> Result<Vec<[usize; 3]>> {
        let input: Vec<f32> = (0..rows * channels).map(|i| (i % 251) as f32).collect();
        let mut weight = vec![0.0f32; out * width];
        for o in 0..out {
            weight[o * width + (o * 3 + 1) * channels + o] = 1.0;
        }
        let input = s.clone_htod(&input)?;
        let weight = s.clone_htod(&weight)?;
        let bias = s.clone_htod(&vec![0.0f32; out])?;
        let run = |conv: &SparseConv<f32>| -> Result<Vec<f32>> {
            let output = s.alloc_zeros::<f32>(rows * out)?;
            conv.run_promoted(
                &blas,
                view(
                    &input,
                    s,
                    0,
                    [rows as u32, channels as u32],
                    [channels as u64, 1],
                )?,
                view(&weight, s, 0, [out as u32, width as u32], [width as u64, 1])?,
                view(&bias, s, 0, [out as u32], [1])?,
                &mut TensorMut(view(
                    &output,
                    s,
                    0,
                    [rows as u32, out as u32],
                    [out as u64, 1],
                )?),
            )?;
            Ok(s.clone_dtoh(&output)?)
        };
        let full = SparseConv::<f32>::promoted(&device, &sites, [channels, out], usize::MAX)?;
        ensure!(
            full.tile == rows_per_tile(rows, (width + out) * size_of::<f32>()),
            "the promoted tile over all rows is {} of {rows}, the rule {}",
            full.tile,
            rows_per_tile(rows, (width + out) * size_of::<f32>())
        );
        let want = run(&full)?;
        drop(full);
        ensure!(
            want.iter().any(|v| v.to_bits() != 0),
            "the promoted output over all rows is all zero"
        );
        beside_cached_tables(
            &device,
            &sites,
            [rows, map, segment, (width + out) * size_of::<f32>(), leave],
            &|budget| SparseConv::<f32>::promoted(&device, &sites, [channels, out], budget),
            &|conv| {
                let got = run(conv)?;
                let wrong = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits());
                ensure!(
                    wrong.is_none(),
                    "the promoted output beside the cached tables differs at index {}",
                    wrong.unwrap_or(0)
                );
                Ok(conv.tile)
            },
        )
    }();
    let (half, promoted) = match (half, promoted) {
        (Ok(half), Ok(promoted)) => (half, promoted),
        (half, promoted) => anyhow::bail!(
            "the constructors beside the cached tables: half [{half:?}] promoted [{promoted:?}]"
        ),
    };
    println!(
        "PASS SPARSE_CONV_CACHED_TABLES rows={rows} segment={segment} map_bytes={map} leave_bytes={leave} half_tiles={half:?} promoted_tiles={promoted:?}"
    );
    Ok(())
}
