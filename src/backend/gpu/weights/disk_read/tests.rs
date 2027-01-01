use super::*;
use safetensors::Dtype;

fn test_entry(
    shard: &str,
    bytes: usize,
    load: bool,
    data_start: u64,
    offset: u64,
    layer: Option<u32>,
    role: &str,
) -> TensorEntry {
    TensorEntry {
        dtype: Dtype::BF16,
        shape: vec![bytes / 2],
        shard: shard.to_owned(),
        bytes,
        load,
        data_start,
        data_offsets: [offset, offset + bytes as u64],
        scope: crate::format::checkpoint::TensorScope::Text,
        layer,
        role: role.to_owned(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

#[test]
fn leaf_drives_resolve_through_sysfs_mounts_and_overlays() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-disk-read-topology-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        // Synthetic sysfs topologies: 1-drive partition (T4), 2 partitions on 1 disk,
        // 3-drive LVM (4090), tmpfs, and missing sysfs node error.
        let sys_block = root.join("sys/dev/block");
        let devices = root.join("sys/devices");
        std::fs::create_dir_all(&sys_block)?;
        // Disk sda (8:0) with two partitions sda1 (8:1) and sda2 (8:2).
        let sda = devices.join("sda");
        let sda1 = sda.join("sda1");
        let sda2 = sda.join("sda2");
        std::fs::create_dir_all(&sda1)?;
        std::fs::create_dir_all(&sda2)?;
        std::fs::write(sda.join("dev"), "8:0\n")?;
        std::fs::write(sda1.join("dev"), "8:1\n")?;
        std::fs::write(sda1.join("partition"), "1\n")?;
        std::fs::write(sda2.join("dev"), "8:2\n")?;
        std::fs::write(sda2.join("partition"), "2\n")?;
        std::os::unix::fs::symlink(&sda, sys_block.join("8:0"))?;
        std::os::unix::fs::symlink(&sda1, sys_block.join("8:1"))?;
        std::os::unix::fs::symlink(&sda2, sys_block.join("8:2"))?;
        // LVM dm-1 (252:1) spanning sda1 + sda2 -> 1 physical disk.
        let dm1 = devices.join("dm-1");
        std::fs::create_dir_all(dm1.join("slaves"))?;
        std::fs::write(dm1.join("dev"), "252:1\n")?;
        std::os::unix::fs::symlink(&sda1, dm1.join("slaves/sda1"))?;
        std::os::unix::fs::symlink(&sda2, dm1.join("slaves/sda2"))?;
        std::os::unix::fs::symlink(&dm1, sys_block.join("252:1"))?;
        // 3-NVMe LVM dm-0 (252:0): nvme0n1 (259:0), nvme1n1p3 (259:5 -> nvme1n1 259:2), nvme2n1 (259:1).
        let nvme0 = devices.join("nvme0n1");
        let nvme1 = devices.join("nvme1n1");
        let nvme1p3 = nvme1.join("nvme1n1p3");
        let nvme2 = devices.join("nvme2n1");
        for d in [&nvme0, &nvme1p3, &nvme2] {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(nvme0.join("dev"), "259:0\n")?;
        std::fs::write(nvme1.join("dev"), "259:2\n")?;
        std::fs::write(nvme1p3.join("dev"), "259:5\n")?;
        std::fs::write(nvme1p3.join("partition"), "3\n")?;
        std::fs::write(nvme2.join("dev"), "259:1\n")?;
        std::os::unix::fs::symlink(&nvme0, sys_block.join("259:0"))?;
        std::os::unix::fs::symlink(&nvme1, sys_block.join("259:2"))?;
        std::os::unix::fs::symlink(&nvme1p3, sys_block.join("259:5"))?;
        std::os::unix::fs::symlink(&nvme2, sys_block.join("259:1"))?;
        let dm0 = devices.join("dm-0");
        std::fs::create_dir_all(dm0.join("slaves"))?;
        std::fs::write(dm0.join("dev"), "252:0\n")?;
        std::os::unix::fs::symlink(&nvme0, dm0.join("slaves/nvme0n1"))?;
        std::os::unix::fs::symlink(&nvme1p3, dm0.join("slaves/nvme1n1p3"))?;
        std::os::unix::fs::symlink(&nvme2, dm0.join("slaves/nvme2n1"))?;
        std::os::unix::fs::symlink(&dm0, sys_block.join("252:0"))?;
        std::fs::create_dir_all(root.join("proc/self"))?;
        let existing_upper = root.join("existing_upper");
        std::fs::create_dir_all(&existing_upper)?;
        std::fs::write(root.join("not_a_dir"), b"x")?;
        std::fs::write(
            root.join("proc/self/mountinfo"),
            concat!(
                "28 24 0:25 / /run rw - tmpfs tmpfs rw\n",
                "29 24 0:26 / /content rw - overlay overlay rw,upperdir=/missing/host/upper,lowerdir=/missing/host/lower\n",
                "30 24 0:27 / /bad rw - overlay overlay rw,upperdir=/not_a_dir/upper,lowerdir=/missing/host/lower\n",
                "31 24 0:28 / /resolved rw - overlay overlay rw,upperdir=/existing_upper,lowerdir=/missing/host/lower\n",
                "32 24 0:29 /@ /btrfs_single rw - btrfs /dev/dm-0 rw,subvol=/@\n",
                "33 24 0:30 /@ /btrfs_multi rw - btrfs /dev/nvme0n1 rw,subvol=/@\n",
                "34 24 0:31 / /zfs_models rw - zfs rpool/models rw\n",
                "35 24 0:32 / /btrfs_bad rw - btrfs /not_a_dir/dev rw\n",
                "36 24 0:33 / /btrfs_missing rw - btrfs /dev/missing_btrfs_dev rw\n",
            ),
        )?;
        let btrfs_features = root.join("sys/fs/btrfs/features");
        std::fs::create_dir_all(&btrfs_features)?;
        std::fs::write(root.join("sys/fs/btrfs/attr"), b"1\n")?;
        let btrfs_devs = root.join("sys/fs/btrfs/11111111-2222-3333-4444-555555555555/devices");
        std::fs::create_dir_all(&btrfs_devs)?;
        std::os::unix::fs::symlink(&nvme0, btrfs_devs.join("nvme0n1"))?;
        std::os::unix::fs::symlink(&nvme2, btrfs_devs.join("nvme2n1"))?;
        let makedev = |maj: u64, min: u64| libc::makedev(maj as u32, min as u32);
        assert_eq!(
            block_drive_count_for_dev(makedev(8, 1), &root, &root)?,
            (1, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(252, 1), &root, &root)?,
            (1, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(252, 0), &root, &root)?,
            (3, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 25), &root, &root)?,
            (1, "virtual_fs".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 26), &root, &root)?,
            (1, "overlay_backing_unresolved".into())
        );
        let non_enoent = block_drive_count_for_dev(makedev(0, 27), &root, &root)
            .err()
            .context("ENOTDIR overlay backing stat must error")?;
        assert!(
            non_enoent.to_string().contains("not_a_dir/upper"),
            "unexpected ENOTDIR error: {non_enoent:#}"
        );
        assert_eq!(
            block_drive_count_for_dev_with(makedev(0, 28), &root, &root, &|path| {
                assert_eq!(path, existing_upper.as_path());
                Ok(PathStat {
                    dev: makedev(252, 0),
                    rdev: 0,
                    is_block: false,
                })
            })?,
            (3, "sysfs_block".into())
        );
        assert_eq!(
            block_drive_count_for_dev_with(makedev(0, 29), &root, &root, &|path| {
                assert_eq!(path, root.join("dev/dm-0").as_path());
                Ok(PathStat {
                    dev: makedev(0, 5),
                    rdev: makedev(252, 0),
                    is_block: true,
                })
            })?,
            (3, "mount_source".into())
        );
        assert_eq!(
            block_drive_count_for_dev_with(makedev(0, 30), &root, &root, &|path| {
                assert_eq!(path, root.join("dev/nvme0n1").as_path());
                Ok(PathStat {
                    dev: makedev(0, 5),
                    rdev: makedev(259, 0),
                    is_block: true,
                })
            })?,
            (2, "btrfs_devices".into())
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 31), &root, &root)?,
            (1, "unresolved_fs:zfs".into())
        );
        let bad_src = block_drive_count_for_dev(makedev(0, 32), &root, &root)
            .err()
            .context("ENOTDIR mount source stat must error")?;
        assert!(
            bad_src.to_string().contains("not_a_dir/dev"),
            "unexpected ENOTDIR mount source error: {bad_src:#}"
        );
        assert_eq!(
            block_drive_count_for_dev(makedev(0, 33), &root, &root)?,
            (1, "unresolved_fs:btrfs".into())
        );
        assert!(block_drive_count_for_dev(makedev(8, 99), &root, &root).is_err());
        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn reader_count_tracks_disk_and_window_geometry() -> Result<()> {
    assert_eq!(pick_disk_workers(&[[1.0e9, 5.0e9, 8.0e9, 7.0e9]])?.0, 4);
    assert_eq!(pick_disk_workers(&[[1.0e9, 7.6e9, 8.0e9, 7.9e9]])?.0, 2);
    assert_eq!(pick_disk_workers(&[[6.0e9, 7.0e9, 8.0e9, 7.5e9]])?.0, 4);
    assert_eq!(pick_disk_workers(&[[2.0e9, 2.0e9, 2.0e9, 2.0e9]])?.0, 1);
    // Recorded under transparent huge pages on one RTX 4090: 1 reader is 9.5% below the best, 2 readers 1.6%.
    assert_eq!(pick_disk_workers(&[[6.30e9, 6.85e9, 6.88e9, 6.96e9]])?.0, 2);
    assert!(pick_disk_workers(&[]).is_err());
    assert!(pick_disk_workers(&[[0.0, 1.0e9, 1.0e9, 1.0e9]]).is_err());
    assert!(pick_disk_workers(&[[f64::NAN, 1.0e9, 1.0e9, 1.0e9]]).is_err());
    assert_eq!(READER_COUNTS, [1, 2, 4, 8]);
    let key = |binary, dev, mount: &str, align, offset| {
        Probe::signature(
            binary,
            &[(dev, mount.into(), align)],
            &[(0, offset, 65536)],
            ReadKind::Bounce,
        )
    };
    let id = key("A", 1, "ext4", 4096, 0)?;
    assert_ne!(id, key("B", 1, "ext4", 4096, 0)?);
    assert_ne!(id, key("A", 2, "ext4", 4096, 0)?);
    assert_ne!(id, key("A", 1, "xfs", 4096, 0)?);
    assert_ne!(id, key("A", 1, "ext4", 512, 0)?);
    assert_ne!(id, key("A", 1, "ext4", 4096, 4096)?);
    let root = std::env::temp_dir().join(format!("ff-disk-calibration-{}", std::process::id()));
    let result = (|| -> Result<()> {
        let runtime = root.join("runtime");
        let mut calibrations = ReaderCalibrations::new();
        std::fs::create_dir_all(&runtime)?;
        let manifest = TensorManifest {
            entries: [(
                "t".into(),
                test_entry("shard.bin", 4096, true, 0, 0, None, ""),
            )]
            .into(),
            resident_bytes: 0,
        };
        let [first, second, third] = ["first", "second", "third"].map(|name| root.join(name));
        for (dir, bytes) in [(&first, 65536), (&second, 131072), (&third, 65536)] {
            std::fs::create_dir(dir)?;
            std::fs::write(dir.join("shard.bin"), vec![0u8; bytes])?;
        }
        plant_reader_calibration(&runtime, &first, [2.; 4])?;
        plant_reader_calibration(&runtime, &second, [0.5, 3e9, 3e9, 3e9])?;
        let one = calibrations.get(&first, &manifest, Some(&runtime), ReadKind::Bounce)?;
        let two = calibrations.get(&second, &manifest, Some(&runtime), ReadKind::Bounce)?;
        assert_eq!((one.workers, one.rate, one.probe_bytes), (1, 2., 8 * 65536));
        assert_eq!(
            (two.workers, two.rate, two.probe_bytes),
            (2, 3e9, 8 * 131072)
        );
        assert!(one.from_record && two.from_record);
        let direct = stage::test_probe(&first, ReadKind::Direct)?;
        assert_ne!(direct.key, stage::test_probe(&first, ReadKind::Bounce)?.key);
        let measured = calibrations.get(&first, &manifest, Some(&runtime), ReadKind::Direct)?;
        assert!(!measured.from_record && direct.path(&runtime).is_file());
        assert_eq!(
            ReaderCalibrations::new().get(&third, &manifest, Some(&runtime), ReadKind::Bounce)?,
            one
        );
        std::fs::remove_file(stage::test_probe(&first, ReadKind::Bounce)?.path(&runtime))?;
        assert_eq!(
            calibrations.get(&third, &manifest, Some(&runtime), ReadKind::Bounce)?,
            one
        );
        let measured =
            ReaderCalibrations::new().get(&third, &manifest, Some(&runtime), ReadKind::Bounce)?;
        assert!(!measured.from_record && measured.rate > 0.);
        assert!(
            stage::test_probe(&third, ReadKind::Bounce)?
                .path(&runtime)
                .is_file()
        );
        std::fs::write(third.join("shard.bin"), vec![0u8; 131072])?;
        assert_eq!(
            calibrations.get(&third, &manifest, Some(&runtime), ReadKind::Bounce)?,
            two
        );
        std::fs::remove_file(third.join("shard.bin"))?;
        assert!(
            calibrations
                .get(&third, &manifest, Some(&runtime), ReadKind::Bounce)
                .is_err()
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn stage_probe_windows_are_aligned_and_every_prefix_is_spread() -> Result<()> {
    use super::{
        STAGE_READ_WINDOW, bounded, kept, slow_windows, stage_neighbours, stage_windows,
        van_der_corput,
    };
    let fraction = |index: u64| {
        let (numerator, shift) = van_der_corput(index);
        numerator as f64 / 2f64.powi(shift as i32)
    };
    let got: Vec<f64> = (0..10).map(fraction).collect();
    let want = [
        0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625,
    ];
    assert!(got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-15));
    assert!((1..256u64).all(|index| fraction(index) < 1.0));
    let (len, count, window, align) = (5_331_906_296u64, 12, STAGE_READ_WINDOW, 4096);
    let windows = stage_windows(len, count, window, align);
    assert_eq!(windows.len(), count);
    for &(at, width) in &windows {
        assert!(at.is_multiple_of(align) && width == window && at + width <= len);
    }
    assert_eq!(windows[0].0, 0);
    assert!((windows[1].0 as f64 - (len - window) as f64 / 2.0).abs() < align as f64);
    for prefix in 2..=count {
        let mut at: Vec<u64> = windows[..prefix].iter().map(|w| w.0).collect();
        at.push(len);
        at.sort_unstable();
        let gap = at.windows(2).map(|pair| pair[1] - pair[0]).max().unwrap();
        assert!(gap as f64 <= 2.0 * len as f64 / prefix as f64);
    }
    assert_eq!(stage_windows(4097, count, window, align), vec![(0, 4097)]);
    assert_eq!(
        stage_windows(window, count, window, align),
        vec![(0, window)]
    );
    assert!(stage_windows(0, count, window, align).is_empty());
    assert!(stage_windows(len, 0, window, align).is_empty());

    // Neighbour windows stay inside their shard.
    assert_eq!(
        stage_neighbours(&windows, len, window),
        windows
            .iter()
            .map(|&(at, width)| (at + window, width))
            .collect::<Vec<_>>()
    );
    let last = len - window;
    assert_eq!(
        stage_neighbours(
            &[
                (last, window),
                (last - window, window),
                (window / 2, window)
            ],
            len,
            window,
        ),
        vec![
            (last - window, window),
            (last, window),
            (window / 2 + window, window)
        ]
    );
    let tight = stage_windows(9 << 20, 2, window, align);
    assert_eq!(stage_neighbours(&tight, 9 << 20, window), tight);
    assert_eq!(
        stage_neighbours(&[(0, 4097)], 4097, window),
        vec![(0, 4097)]
    );

    // Slow-class detection, bounding, and retention.
    let mib_rates = |bytes: u64, rates: &[f64]| -> Vec<(u64, f64)> {
        rates.iter().map(|&rate| (bytes, rate)).collect()
    };
    let near = |got: Option<(f64, f64)>, share: f64, bound: f64| {
        got.is_some_and(|(s, b)| (s - share).abs() < 1e-12 && (b - bound).abs() < 1e-12)
    };
    assert_eq!(
        slow_windows(&mib_rates(8 << 20, &[5.9, 3.0, 4.1, 5.4])),
        None
    );
    assert_eq!(
        slow_windows(&mib_rates(8 << 20, &[2.0, 1.0, 1.0, 1.0])),
        None
    );
    assert_eq!(
        slow_windows(&mib_rates(8 << 20, &[5.9, 0.65, 5.4, 5.1])),
        None
    );
    let mut sparse = vec![5.5; 25];
    sparse[0] = 5.9;
    sparse[1] = 0.65;
    sparse[2] = 0.62;
    assert_eq!(slow_windows(&mib_rates(8 << 20, &sparse)), None);
    assert!(near(
        slow_windows(&mib_rates(
            8 << 20,
            &[5.9, 0.65, 5.4, 0.62, 5.1, 5.3, 5.0, 5.2]
        )),
        0.25,
        0.635
    ));
    assert!(near(
        slow_windows(&mib_rates(8 << 20, &[6.0, 0.8, 0.6, 0.9, 0.7, 6.0])),
        4.0 / 6.0,
        0.75
    ));
    assert!(near(
        slow_windows(&mib_rates(
            8 << 20,
            &[6.0, 0.8, 0.6, 0.9, 0.7, 0.65, 6.0, 6.0, 6.0]
        )),
        5.0 / 9.0,
        0.7
    ));
    assert!(near(
        slow_windows(&[
            (8 << 20, 6.0),
            (4 << 20, 0.5),
            (8 << 20, 6.0),
            (4 << 20, 0.5),
            (8 << 20, 6.0),
            (8 << 20, 6.0),
            (8 << 20, 6.0),
        ]),
        8.0 / 48.0,
        0.5
    ));
    assert_eq!(slow_windows(&[]), None);
    assert!(near(bounded(Some((0.3, 0.8)), Some(0.5)), 0.3, 0.5));
    assert!(near(bounded(Some((0.3, 0.8)), Some(2.0)), 0.3, 0.8));
    assert!(near(bounded(Some((0.3, 0.8)), None), 0.3, 0.8));
    assert_eq!(bounded(None, Some(0.5)), None);
    assert!(near(kept(Some((0.4, 0.8)), Some((0.3, 0.5))), 0.4, 0.5));
    assert!(near(kept(Some((0.4, 0.3)), Some((0.3, 0.5))), 0.4, 0.3));
    assert!(near(kept(None, Some((0.3, 0.5))), 0.3, 0.5));
    assert!(near(kept(Some((0.4, 0.8)), None), 0.4, 0.8));
    assert_eq!(kept(None, None), None);

    let root = crate::test_support::TempDir::new("disk-probe")?;
    let files: Vec<_> = (0..8).map(|i| root.join(format!("{i}.bin"))).collect();
    for file in &files {
        std::fs::File::create(file)?.set_len(64 << 20)?;
    }
    let full = Probe::open(files.clone(), ReadKind::Bounce)?;
    assert_eq!(full.bytes(), 8 * (32 << 20));
    assert_ne!(
        Probe::open(files[..4].to_vec(), ReadKind::Bounce)?.key,
        full.key
    );
    assert!(Probe::open([], ReadKind::Bounce).is_err());
    Ok(())
}

#[test]
fn stage_read_measures_at_every_setup_and_keeps_a_recorded_class() -> Result<()> {
    use super::{
        STAGE_READ_SCHEMA, StageRead, plant_stage_bound, stage_files, stage_probe, stage_read,
    };
    let root = std::env::temp_dir().join(format!("ff-stage-read-{}", std::process::id()));
    std::fs::create_dir_all(root.join("model"))?;
    std::fs::create_dir_all(root.join("runtime"))?;
    let result = (|| -> Result<()> {
        let dir = root.join("model");
        let runtime = root.join("runtime");
        // Two shards a window longer than the probe's window give four windows each; a
        // short shard gives one of its whole length.
        let write = |sizes: [(&str, usize); 3]| -> Result<TensorManifest> {
            let mut entries = BTreeMap::new();
            for ((shard, bytes), layer) in sizes.into_iter().zip(0..) {
                std::fs::write(dir.join(shard), vec![layer as u8 + 1; bytes])?;
                // A direct read of a range held dirty waits for its write.
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(dir.join(shard))?
                    .sync_all()?;
                entries.insert(
                    shard.to_owned(),
                    test_entry(shard, bytes, true, 0, 0, Some(layer), shard),
                );
            }
            Ok(TensorManifest {
                entries,
                resident_bytes: 0,
            })
        };
        let manifest = write([("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)])?;
        let files = stage_files(&dir, &manifest)?.0;
        assert_eq!(
            files
                .iter()
                .map(|(name, len, _)| (name.as_str(), *len))
                .collect::<Vec<_>>(),
            [("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)]
        );
        // A pass the test expects complete runs without a limit: no elapsed time exceeds
        // Duration::MAX, so what the pass reads does not depend on the drive's rate.
        let whole = std::time::Duration::MAX;
        // Each pass reads rounds of one window a shard: three, then two, two and two. The
        // short shard's window is read and is no member of a class.
        let probe = stage_probe(&dir, &files, (2, 4), (false, whole))?;
        ensure!(
            probe.windows == 18
                && probe.read == 18
                && !probe.partial()
                && probe.alone.len() == 8
                && probe.alone.iter().all(|&(bytes, rate)| {
                    bytes == super::STAGE_READ_WINDOW && rate.is_finite() && rate > 0.0
                })
                && probe.aggregate.is_finite()
                && probe.aggregate > 0.0,
            "{probe:?}"
        );
        // A limit of zero plants a reader slower than any limit: every read ends after it.
        // Each pass still reads its first round, one window of every shard, and that round
        // is the measurement: one reader reads exactly the six windows, more readers leave
        // one window in flight each at most.
        for workers in [1, 3] {
            let slow = stage_probe(
                &dir,
                &files,
                (workers, 4),
                (false, std::time::Duration::ZERO),
            )?;
            ensure!(
                slow.partial()
                    && slow.windows == 18
                    && slow.read >= 6
                    && slow.read < 6 + workers
                    && slow.alone.len() == 2
                    && slow.alone.iter().all(|&(bytes, rate)| {
                        bytes == super::STAGE_READ_WINDOW && rate.is_finite() && rate > 0.0
                    })
                    && slow.aggregate.is_finite()
                    && slow.aggregate > 0.0,
                "workers {workers}: {slow:?}"
            );
        }
        let readers = [
            SpanReader::open(&dir.join("a.bin"), true)?,
            SpanReader::open(&dir.join("b.bin"), true)?,
            SpanReader::open(&dir.join("s.bin"), true)?,
        ];
        let first_round = [(0, 0, 8 << 20), (1, 0, 8 << 20), (2, 0, 4097)];
        let alignment = readers
            .iter()
            .map(|reader| reader.alignment as usize)
            .max()
            .unwrap_or(4096);
        for count in [1, 8] {
            let (read, rate) = read_together(
                &readers,
                &first_round,
                (count, 3, alignment),
                std::time::Duration::ZERO,
            )?;
            ensure!(
                read == 3 && rate.is_finite() && rate > 0.0,
                "count {count}: {read} windows at {rate}"
            );
        }
        ensure!(
            stage_probe(
                &dir,
                &files,
                (3, 4),
                (true, std::time::Duration::from_secs(60))
            )
            .is_err(),
            "a worker count outside the reader counts probed every count"
        );
        // A count's rate is the aggregate scaled by its first-round rate over the calibrated
        // count's.
        assert_eq!(
            anchored_rates(6.0, [(1, 2.0), (2, 4.0), (4, 5.0), (8, 3.0)], 2),
            [3.0, 6.0, 7.5, 4.5]
        );
        // Measured and kept first. One leaf drive behind the directory: a pass still reads
        // the least 48 windows, 16 of every long shard. The record carries the rate at every
        // reader count, its own at the calibrated count; the file keeps none of them.
        let first = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;
        ensure!(
            first.windows == 66 + 4 * 3
                && first.read == 66 + 4 * 3
                && first.aggregate > 0.0
                && first.rounds.is_some_and(|rounds| {
                    rounds[1] == first.rate()
                        && rounds.iter().all(|&rate| rate.is_finite() && rate > 0.0)
                }),
            "{first:?}"
        );
        let dir_key = directory_key(&dir)?;
        let record = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
            dir_key.slug
        ));
        ensure!(
            first.canonical_dir == dir_key.canonical_dir
                && first.mount_identity == dir_key.mount_identity,
            "stage record identity mismatch: {first:?} vs {dir_key:?}"
        );
        let kept_record = || -> Result<StageRead> {
            serde_json::from_slice(&std::fs::read(&record)?).context("stage record json")
        };
        ensure!(
            kept_record()?.rounds == first.rounds && kept_record()?.workers == 2,
            "the record file must persist workers and reader-count rates"
        );
        // Repeated call on the same completed record returns cached rates without re-probing.
        let mut sentinel = kept_record()?;
        sentinel.aggregate = 1234.5;
        sentinel.rounds = Some([111.0, 1234.5, 333.0, 444.0]);
        std::fs::write(&record, serde_json::to_vec(&sentinel)?)?;
        let cached = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;
        ensure!(
            cached.aggregate == 1234.5 && cached.rounds == Some([111.0, 1234.5, 333.0, 444.0]),
            "stage_read re-probed instead of returning cached record: {cached:?}"
        );
        // Schema mismatch is not read with defaults: it measures and overwrites anew.
        let mut stale = serde_json::to_value(&sentinel)?;
        stale["schema"] = serde_json::json!(STAGE_READ_SCHEMA - 1);
        std::fs::write(&record, serde_json::to_vec(&stale)?)?;
        let refreshed = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;
        ensure!(
            refreshed.schema == STAGE_READ_SCHEMA
                && refreshed.aggregate != 1234.5
                && refreshed.rounds != Some([111.0, 1234.5, 333.0, 444.0])
                && kept_record()?.schema == STAGE_READ_SCHEMA,
            "schema mismatch was not measured anew: {refreshed:?}"
        );
        // Changed worker count re-probes and updates the record.
        let re_workers = stage_read(&dir, &manifest, &runtime, (4, 1), whole, (true, false))?;
        ensure!(
            re_workers.workers == 4 && kept_record()?.workers == 4,
            "worker count change did not re-probe: {re_workers:?}"
        );
        // Shards no longer than a window are read whole, so no probe of them finds a class.
        let short = write([("a.bin", 5 << 20), ("b.bin", 4 << 20), ("s.bin", 4097)])?;
        // A recorded class survives a later probe of the same shards that finds none, in the
        // session and in the record, and that probe is a new measurement.
        plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
        let again = stage_read(&dir, &short, &runtime, (2, 4), whole, (true, false))?;
        ensure!(
            again.windows == 18
                    && again.read == 18
                    && again.aggregate > 0.5
                    && again.slow == Some((0.25, 0.5))
                    && again.rate() == 0.5
                    && kept_record()?.rate() == 0.5
                    // Under a kept class every count's rate is the bound scaled by its round rate.
                    && again.rounds.is_some_and(|rounds| {
                        rounds[1] == 0.5 && rounds.iter().all(|&rate| rate > 0.0)
                    }),
            "{again:?}"
        );
        // Without a recorded class (or with windows=0 uncompleted record) the stage is priced at what the probe measured.
        let mut bare: StageRead = kept_record()?;
        bare.slow = None;
        bare.windows = 0;
        std::fs::write(&record, serde_json::to_vec(&bare)?)?;
        let again = stage_read(&dir, &short, &runtime, (2, 4), whole, (false, false))?;
        ensure!(
            again.windows == 6
                && again.read == 6
                && again.slow.is_none()
                && again.rate() == again.aggregate,
            "{again:?}"
        );
        // A changed shard is measured again and keeps no class of the old shards.
        plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
        let mut more = std::fs::read(dir.join("s.bin"))?;
        more.push(0);
        std::fs::write(dir.join("s.bin"), &more)?;
        let remeasured = stage_read(&dir, &short, &runtime, (2, 8), whole, (false, false))?;
        ensure!(
            remeasured.windows == 6
                && remeasured.read == 6
                && remeasured.aggregate > 0.5
                && remeasured.slow.is_none()
                && kept_record()?.files == remeasured.files,
            "{remeasured:?}"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn the_calibration_probe_reads_every_sample_bytes() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-disk-read-samples-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let kib = 1usize << 10;
        let alignment = usize::try_from(crate::experts::disk::directory_alignment(&root)?)?;
        // Windows start at the file alignment and, except for the last window of a shard, end on it.
        let lengths: [&[usize]; 3] = [
            &[75 * alignment, 16 * alignment, 137],
            &[5 * alignment, 5 * kib + 3],
            &[77 * alignment - 1],
        ];
        let mut samples = Vec::new();
        let mut wanted = Vec::new();
        for (shard, lengths) in lengths.into_iter().enumerate() {
            let mut file = Vec::new();
            for (tensor, &len) in lengths.iter().enumerate() {
                let at = file.len().div_ceil(alignment) * alignment;
                file.resize(at, 0xab);
                let bytes: Vec<u8> = (0..len)
                    .map(|index| (index % 251) as u8 ^ (shard as u8 * 37 + tensor as u8))
                    .collect();
                samples.push((shard, at as u64, len));
                file.extend_from_slice(&bytes);
                wanted.push(bytes);
            }
            std::fs::write(root.join(format!("shard{shard}.bin")), &file)?;
        }
        let mut readers = Vec::new();
        for shard in ["shard0.bin", "shard1.bin", "shard2.bin"] {
            readers.push(SpanReader::open(&root.join(shard), true)?);
        }
        // The last shard has a stricter alignment and the widest window.
        readers[2].alignment *= 2;
        for kind in [ReadKind::Direct, ReadKind::Bounce] {
            let mut scratch = kind.reader_buffers(&readers, &samples)?;
            for workers in READER_COUNTS {
                let mut buffers: Vec<_> = samples
                    .iter()
                    .map(|&(file, _, len)| {
                        let align = usize::try_from(readers[file].alignment)?;
                        ring_buffer(len.div_ceil(align) * align, align)
                    })
                    .collect::<Result<_>>()?;
                read_samples(&readers, &samples, &mut buffers, &mut scratch[..workers])?;
                for (buffer, wanted) in buffers.iter_mut().zip(&wanted) {
                    ensure!(
                        buffer.as_mut()[..wanted.len()] == wanted[..],
                        "{workers} readers: a sample's bytes differ"
                    );
                }
            }
        }
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn the_probe_warms_up_unrecorded_then_records_six_rounds_in_equal_orders() -> Result<()> {
    assert_eq!(DISK_READ_ROUNDS, 6);
    let ascending = [0, 1, 2, 3];
    let descending = [3, 2, 1, 0];
    let rates = [1.0e9, 2.0e9, 3.0e9, 2.5e9];
    let mut orders = Vec::new();
    let mut rounds = Vec::new();
    probe_rounds(
        |order| {
            orders.push(order);
            Ok(rates)
        },
        |rates| rounds.push(rates),
    )?;
    assert_eq!(orders[0], round_order(0), "the warm-up pass runs first");
    assert_eq!(
        orders.len(),
        DISK_READ_ROUNDS + 1,
        "one warm-up pass, then one pass a round"
    );
    assert_eq!(
        rounds,
        vec![rates; DISK_READ_ROUNDS],
        "every round is recorded and the warm-up is not"
    );
    let recorded = &orders[1..];
    assert_eq!(
        recorded.iter().filter(|&&order| order == ascending).count(),
        DISK_READ_ROUNDS / 2
    );
    assert_eq!(
        recorded
            .iter()
            .filter(|&&order| order == descending)
            .count(),
        DISK_READ_ROUNDS / 2
    );
    Ok(())
}

#[test]
fn disk_worker_pick_is_stable_on_recorded_noisy_probes_and_scales_linearly() -> Result<()> {
    fn combinations(samples: &[[f64; 4]], k: usize) -> Vec<Vec<[f64; 4]>> {
        let mut out = Vec::new();
        let mut cur = Vec::with_capacity(k);
        fn dfs(
            samples: &[[f64; 4]],
            start: usize,
            k: usize,
            cur: &mut Vec<[f64; 4]>,
            out: &mut Vec<Vec<[f64; 4]>>,
        ) {
            if cur.len() == k {
                out.push(cur.clone());
                return;
            }
            for idx in start..=samples.len() - (k - cur.len()) {
                cur.push(samples[idx]);
                dfs(samples, idx + 1, k, cur, out);
                cur.pop();
            }
        }
        dfs(samples, 0, k, &mut cur, &mut out);
        out
    }

    // Recorded uncached direct-read rate vectors (bytes/s) across repeated runs of one directory.
    let recorded_cond: &[[f64; 4]] = &[
        [1.908e9, 4.468e9, 5.053e9, 5.171e9],
        [1.752e9, 3.820e9, 3.869e9, 4.146e9],
        [1.660e9, 4.615e9, 4.955e9, 4.666e9],
        [2.734e9, 5.341e9, 4.949e9, 4.945e9],
        [1.181e9, 3.656e9, 5.087e9, 4.464e9],
        [2.109e9, 5.309e9, 3.954e9, 4.704e9],
    ];
    let recorded_slow: &[[f64; 4]] = &[
        [0.786e9, 1.667e9, 1.685e9, 1.647e9],
        [0.852e9, 1.493e9, 1.851e9, 1.690e9],
        [0.695e9, 1.474e9, 1.329e9, 1.525e9],
    ];
    let recorded_large: &[[f64; 4]] = &[
        [1.835e9, 4.867e9, 5.383e9, 4.893e9],
        [1.887e9, 4.824e9, 5.382e9, 3.513e9],
    ];
    let recorded_dit: &[[f64; 4]] = &[
        [1.94e9, 5.07e9, 5.83e9, 6.51e9],
        [1.94e9, 5.35e9, 6.08e9, 5.74e9],
    ];
    let recorded_unified: &[[f64; 4]] = &[
        [1.98e9, 4.86e9, 4.56e9, 4.62e9],
        [1.69e9, 4.10e9, 4.75e9, 4.65e9],
    ];

    // Over five of the six conditioner rounds the selector returns 2 or 4 readers.
    // The two large rounds put 2 readers at 90.0% of the best median rate: 4 are picked.
    assert_eq!(pick_disk_workers(recorded_large)?.0, 4);
    for (name, samples, subset_k, allowed_picks) in [
        ("same_inode", recorded_cond, 5usize, &[2usize, 4usize][..]),
        ("slow", recorded_slow, 3, &[4usize][..]),
        ("dit", recorded_dit, 2, &[4usize][..]),
        ("unified", recorded_unified, 2, &[2usize][..]),
    ] {
        let single_picks: BTreeSet<usize> = samples
            .iter()
            .map(|&s| Ok(pick_disk_workers(&[s])?.0))
            .collect::<Result<_>>()?;
        ensure!(
            single_picks.len() >= 2,
            "{name}: single-pass 93% cutoff must flip on recorded samples, got {single_picks:?}"
        );
        let mut stable_picks = BTreeSet::new();
        let mut worst_ratio = f64::INFINITY;
        for subset in combinations(samples, subset_k) {
            let (picked, medians) = pick_disk_workers(&subset)?;
            stable_picks.insert(picked);
            let idx = READER_COUNTS
                .iter()
                .position(|&c| c == picked)
                .context("picked count outside READER_COUNTS")?;
            let best = medians.iter().copied().fold(0.0f64, f64::max);
            worst_ratio = worst_ratio.min(medians[idx] / best);
        }
        ensure!(
            !stable_picks.is_empty()
                && stable_picks.iter().all(|pick| allowed_picks.contains(pick)),
            "{name}: median 93% selector returned {stable_picks:?} (allowed {allowed_picks:?})"
        );
        ensure!(
            worst_ratio >= 0.93,
            "{name}: worst median ratio {worst_ratio:.4} violated 0.93 bound"
        );
    }

    // Multi-drive linear scaling under 6% jitter selects each exact scaling width 1, 2, 4, 8.
    let scaling: &[(usize, &[[f64; 4]])] = &[
        (
            1,
            &[
                [1.00e9, 1.02e9, 0.98e9, 1.01e9],
                [1.06e9, 0.97e9, 1.04e9, 0.96e9],
                [0.95e9, 1.04e9, 1.00e9, 1.05e9],
                [1.03e9, 0.99e9, 0.96e9, 1.02e9],
                [0.98e9, 1.01e9, 1.03e9, 0.97e9],
            ],
        ),
        (
            2,
            &[
                [1.00e9, 1.95e9, 1.98e9, 1.92e9],
                [1.06e9, 1.86e9, 2.05e9, 1.98e9],
                [0.95e9, 2.04e9, 1.90e9, 2.02e9],
                [1.02e9, 1.92e9, 2.01e9, 1.94e9],
                [0.98e9, 2.00e9, 1.96e9, 2.04e9],
            ],
        ),
        (
            4,
            &[
                [1.00e9, 1.95e9, 3.70e9, 3.82e9],
                [1.05e9, 1.88e9, 3.92e9, 3.68e9],
                [0.96e9, 2.02e9, 3.62e9, 3.90e9],
                [1.02e9, 1.92e9, 3.85e9, 3.75e9],
                [0.98e9, 2.00e9, 3.78e9, 3.84e9],
            ],
        ),
        (
            8,
            &[
                [1.00e9, 1.95e9, 3.75e9, 6.80e9],
                [1.04e9, 1.90e9, 3.95e9, 7.20e9],
                [0.96e9, 2.02e9, 3.65e9, 6.55e9],
                [1.02e9, 1.92e9, 3.88e9, 7.05e9],
                [0.98e9, 2.00e9, 3.72e9, 6.90e9],
            ],
        ),
    ];
    for &(expected, rounds) in scaling {
        let (picked, _) = pick_disk_workers(rounds)?;
        ensure!(
            picked == expected,
            "linear scaling width {expected}: picked {picked}"
        );
    }
    Ok(())
}

#[test]
fn directory_inode_renumber_keeps_worker_and_stage_cache_hits() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let root = std::env::temp_dir().join(format!("ff-disk-inode-renumber-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        let dir = root.join("model");
        let runtime = root.join("runtime");
        let holding = root.join("holding");
        let retired = root.join("retired");
        std::fs::create_dir_all(&dir)?;
        std::fs::create_dir_all(&runtime)?;
        std::fs::create_dir_all(&holding)?;

        let kib = 1usize << 10;
        let shard_path = dir.join("shard.bin");
        std::fs::write(&shard_path, vec![0x5au8; 128 * kib])?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&shard_path)?
            .sync_all()?;
        let entry = |offset: u64| test_entry("shard.bin", 64 * kib, true, 0, offset, None, "");
        let manifest = TensorManifest {
            entries: [
                ("t0".to_owned(), entry(0)),
                ("t1".to_owned(), entry((64 * kib) as u64)),
            ]
            .into_iter()
            .collect(),
            resident_bytes: 0,
        };

        let mut calibrations = ReaderCalibrations::new();
        let first_workers = calibrations.get(&dir, &manifest, Some(&runtime), ReadKind::Bounce)?;
        ensure!(
            !first_workers.from_record,
            "initial worker calibration unexpectedly hit a record: {first_workers:?}"
        );
        let whole = std::time::Duration::from_secs(60);
        let first_stage = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;
        let key_before = directory_key(&dir)?;
        let workers_record = stage::test_probe(&dir, ReadKind::Bounce)?.path(&runtime);
        let stage_record = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
            key_before.slug
        ));
        ensure!(
            workers_record.is_file() && stage_record.is_file(),
            "expected persisted worker and stage records in {}",
            runtime.display()
        );

        let mut workers_sentinel: DiskReadWorkers =
            serde_json::from_slice(&std::fs::read(&workers_record)?)?;
        // Lossy JSON decoding moves two stored medians by one ULP on this probe.
        workers_sentinel.rounds = vec![
            [
                9873364562.981096,
                11588673024.398706,
                12036586209.607038,
                12406218946.665342,
            ],
            [
                9776318176.396626,
                12153507501.241564,
                11918183155.793324,
                12154063283.426605,
            ],
            [
                9099101687.470598,
                11330771780.278248,
                12024412784.240246,
                12225563738.557241,
            ],
            [
                10056558270.863094,
                12627280713.00279,
                12251736273.945866,
                11627401402.89199,
            ],
            [
                9380198779.43531,
                11363279012.548035,
                12161490877.957256,
                12657011484.90938,
            ],
            [
                9990054658.552172,
                12823373291.209051,
                11673511525.98305,
                12174871192.000116,
            ],
        ];
        let (picked_workers, picked_rates) = pick_disk_workers(&workers_sentinel.rounds)?;
        workers_sentinel.workers = picked_workers;
        workers_sentinel.rates = picked_rates;
        std::fs::write(&workers_record, serde_json::to_vec(&workers_sentinel)?)?;

        let mut stage_sentinel: StageRead = serde_json::from_slice(&std::fs::read(&stage_record)?)?;
        stage_sentinel.aggregate = 1234.5;
        stage_sentinel.rounds = Some([111.0, 1234.5, 333.0, 444.0]);
        std::fs::write(&stage_record, serde_json::to_vec(&stage_sentinel)?)?;

        let old_meta = std::fs::metadata(&dir)?;
        let (old_dev, old_ino) = (old_meta.dev(), old_meta.ino());
        std::fs::rename(dir.join("shard.bin"), holding.join("shard.bin"))?;
        // Keep `retired` on disk so the filesystem cannot recycle `old_ino`.
        std::fs::rename(&dir, &retired)?;
        std::fs::create_dir_all(&dir)?;
        std::fs::rename(holding.join("shard.bin"), dir.join("shard.bin"))?;

        let new_ino = std::fs::metadata(&dir)?.ino();
        ensure!(
            new_ino != old_ino,
            "recreated directory {} reused inode {old_ino}",
            dir.display()
        );
        ensure!(
            directory_key(&dir)? == key_before,
            "directory key changed across inode renumber"
        );
        let legacy_workers = runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{old_dev}-{new_ino}.json"
        ));
        let legacy_stage = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{old_dev}-{new_ino}.json"
        ));
        ensure!(
            !legacy_workers.exists() && !legacy_stage.exists(),
            "unexpected dev-ino cache files present"
        );

        let held_hit = calibrations.get(&dir, &manifest, Some(&runtime), ReadKind::Bounce)?;
        ensure!(
            held_hit == first_workers,
            "held calibration missed across inode renumber: {held_hit:?}"
        );
        let fresh_workers_hit =
            ReaderCalibrations::new().get(&dir, &manifest, Some(&runtime), ReadKind::Bounce)?;
        ensure!(
            fresh_workers_hit.from_record
                && fresh_workers_hit.workers == 2
                && fresh_workers_hit.rate == 11871090262.820135,
            "on-disk worker record missed after inode renumber: {fresh_workers_hit:?}"
        );
        let stage_hit = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;
        ensure!(
            stage_hit.aggregate == 1234.5
                && stage_hit.rounds == Some([111.0, 1234.5, 333.0, 444.0])
                && stage_hit.windows == first_stage.windows,
            "on-disk stage record missed after inode renumber: {stage_hit:?}"
        );

        let link = root.join("model-link");
        std::os::unix::fs::symlink(&dir, &link)?;
        ensure!(
            directory_key(&link)? == key_before,
            "symlink did not canonicalize to the same directory key"
        );

        // A renamed directory keeps the worker rate but re-probes the stage. Legacy
        // schema files for the relocated dev/ino must be ignored without a fallback read.
        let relocated = root.join("relocated");
        std::fs::rename(&dir, &relocated)?;
        let relocated_meta = std::fs::metadata(&relocated)?;
        std::fs::write(
            runtime.join(format!(
                "disk-read-workers-v4-{}-{}.json",
                relocated_meta.dev(),
                relocated_meta.ino()
            )),
            b"{legacy}",
        )?;
        std::fs::write(
            runtime.join(format!(
                "disk-read-stage-v5-{}-{}.json",
                relocated_meta.dev(),
                relocated_meta.ino()
            )),
            b"{legacy}",
        )?;
        let relocated_key = directory_key(&relocated)?;
        ensure!(
            relocated_key.canonical_dir != key_before.canonical_dir
                && relocated_key.slug != key_before.slug,
            "renamed path kept the old directory key: {relocated_key:?}"
        );
        let reprobed_workers = ReaderCalibrations::new().get(
            &relocated,
            &manifest,
            Some(&runtime),
            ReadKind::Bounce,
        )?;
        ensure!(
            reprobed_workers == fresh_workers_hit,
            "renamed path missed worker cache: {reprobed_workers:?}"
        );
        let reprobed_stage = stage_read(
            &relocated,
            &manifest,
            &runtime,
            (2, 1),
            whole,
            (true, false),
        )?;
        ensure!(
            reprobed_stage.aggregate != 1234.5,
            "renamed path unexpectedly reused old stage cache: {reprobed_stage:?}"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn mount_identity_distinguishes_same_canonical_path_and_binds_longest_prefix() -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let root = std::env::temp_dir().join(format!("ff-disk-mount-identity-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        let mnt = root.join("mnt");
        let sub = mnt.join("sub");
        let space_dir = root.join("space dir/models");
        std::fs::create_dir_all(&sub)?;
        std::fs::create_dir_all(&space_dir)?;
        let runtime = root.join("runtime");
        std::fs::create_dir_all(&runtime)?;

        let canonical_mnt = std::fs::canonicalize(&mnt)?;
        let canonical_mnt_str = canonical_mnt.to_str().context("utf8 mount path")?;
        let canonical_sub = std::fs::canonicalize(&sub)?;
        let canonical_sub_str = canonical_sub.to_str().context("utf8 sub path")?;
        let canonical_space_parent = std::fs::canonicalize(root.join("space dir"))?;
        let canonical_space_str = canonical_space_parent
            .to_str()
            .context("utf8 space path")?
            .replace(' ', r"\040");

        let meta = std::fs::metadata(&canonical_sub)?;
        let dev = meta.dev();
        let (maj, min) = (u64::from(libc::major(dev)), u64::from(libc::minor(dev)));
        let dev_str = format!("{maj}:{min}");

        let mi_a = root.join("mi_a");
        let mi_b = root.join("mi_b");
        let mi_volatile = root.join("mi_volatile");
        let mi_bind = root.join("mi_bind");
        let mi_minor_a = root.join("mi_minor_a");
        let mi_minor_b = root.join("mi_minor_b");
        std::fs::write(
            &mi_a,
            format!(
                "29 24 {dev_str} / / rw,relatime shared:1 - overlay overlay rw,lowerdir=/lowerA,upperdir=/upperA\n"
            ),
        )?;
        std::fs::write(
            &mi_b,
            format!(
                "29 24 {dev_str} / / rw,relatime shared:1 - overlay overlay rw,lowerdir=/lowerA,upperdir=/upperB\n"
            ),
        )?;
        std::fs::write(
            &mi_volatile,
            format!(
                "901 44 {dev_str} / / rw,relatime shared:99 - overlay overlay rw,lowerdir=/lowerA,upperdir=/upperA\n"
            ),
        )?;
        std::fs::write(
            &mi_bind,
            format!(
                "10 1 {dev_str} / / rw,relatime - ext4 /dev/nvme0n1 rw\n\
                 11 10 {dev_str} /bind_models {canonical_mnt_str} rw,relatime - ext4 /dev/nvme0n1 rw\n\
                 12 10 {dev_str} /bind_space {canonical_space_str} rw,relatime - ext4 /dev/nvme0n1 rw\n"
            ),
        )?;
        std::fs::write(
            &mi_minor_a,
            "29 24 0:47 / / rw,relatime shared:1 - overlay overlay rw,lowerdir=/lowerA,upperdir=/upperA\n",
        )?;
        std::fs::write(
            &mi_minor_b,
            "88 12 0:99 / / rw,relatime shared:7 - overlay overlay rw,lowerdir=/lowerA,upperdir=/upperA\n",
        )?;

        let key_a = directory_key_with(&sub, &mi_a)?;
        let key_b = directory_key_with(&sub, &mi_b)?;
        let key_volatile = directory_key_with(&sub, &mi_volatile)?;
        ensure!(
            key_a.canonical_dir == key_b.canonical_dir
                && key_a.mount_identity != key_b.mount_identity
                && key_a.slug != key_b.slug,
            "different overlay upperdir must produce distinct mount identity and slug: {key_a:?} vs {key_b:?}"
        );
        ensure!(
            key_a == key_volatile,
            "volatile mount_id/parent_id/shared tag must not perturb directory key: {key_a:?} vs {key_volatile:?}"
        );
        ensure!(
            mount_identity_for_dev_with(
                canonical_sub_str.as_bytes(),
                libc::makedev(0, 47),
                &mi_minor_a
            )? == mount_identity_for_dev_with(
                canonical_sub_str.as_bytes(),
                libc::makedev(0, 99),
                &mi_minor_b
            )?,
            "overlay minor device renumbering perturbed mount identity"
        );

        let key_bind = directory_key_with(&sub, &mi_bind)?;
        ensure!(
            key_bind.mount_identity.starts_with("/bind_models\t"),
            "longest mount_point prefix did not win: {key_bind:?}"
        );
        let key_space = directory_key_with(&space_dir, &mi_bind)?;
        ensure!(
            key_space.mount_identity.starts_with("/bind_space\t"),
            "octal-escaped space mount_point failed to match: {key_space:?}"
        );

        // A mismatched probe key at the expected record path is an error.
        let kib = 1usize << 10;
        std::fs::write(sub.join("shard.bin"), vec![1u8; 128 * kib])?;
        let manifest = TensorManifest {
            entries: [(
                "t0".to_owned(),
                test_entry("shard.bin", 64 * kib, true, 0, 0, None, ""),
            )]
            .into_iter()
            .collect(),
            resident_bytes: 0,
        };
        let sub_key = directory_key(&sub)?;
        plant_reader_calibration(&runtime, &sub, [2.0; 4])?;
        let workers_path = stage::test_probe(&sub, ReadKind::Bounce)?.path(&runtime);
        let mut workers_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&workers_path)?)?;
        workers_json["key"] = serde_json::json!("other_mount_identity");
        std::fs::write(&workers_path, serde_json::to_vec(&workers_json)?)?;
        let workers_err = ReaderCalibrations::new()
            .get(&sub, &manifest, Some(&runtime), ReadKind::Bounce)
            .unwrap_err()
            .to_string();
        ensure!(
            workers_err.contains("key mismatch"),
            "expected worker mount mismatch error, got: {workers_err}"
        );

        plant_stage_bound(&runtime, &sub, &manifest, (0.25, 0.5))?;
        let stage_path = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
            sub_key.slug
        ));
        let mut stage_json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&stage_path)?)?;
        stage_json["mount_identity"] = serde_json::json!("other_mount_identity");
        std::fs::write(&stage_path, serde_json::to_vec(&stage_json)?)?;
        let stage_err = stage_read(
            &sub,
            &manifest,
            &runtime,
            (2, 1),
            std::time::Duration::from_secs(60),
            (false, false),
        )
        .unwrap_err()
        .to_string();
        ensure!(
            stage_err.contains("directory mismatch"),
            "expected stage mount mismatch error, got: {stage_err}"
        );

        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn non_utf8_directory_caches_workers_and_stage_losslessly() -> Result<()> {
    use std::ffi::OsStr;
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};

    let root = std::env::temp_dir().join(format!("ff-disk-non-utf8-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        let parent = root.join(OsStr::from_bytes(b"parent-\xfe-dir"));
        let dir = parent.join(OsStr::from_bytes(b"model-\xff"));
        let sibling = parent.join(OsStr::from_bytes(b"model-\xfd"));
        let runtime = root.join("runtime");
        std::fs::create_dir_all(&dir)?;
        std::fs::create_dir_all(&sibling)?;
        std::fs::create_dir_all(&runtime)?;

        let kib = 1usize << 10;
        let entry = |offset: u64| test_entry("shard.bin", 64 * kib, true, 0, offset, None, "");
        let manifest = TensorManifest {
            entries: [
                ("t0".to_owned(), entry(0)),
                ("t1".to_owned(), entry((64 * kib) as u64)),
            ]
            .into_iter()
            .collect(),
            resident_bytes: 0,
        };
        for target in [&dir, &sibling] {
            let shard_path = target.join("shard.bin");
            std::fs::write(&shard_path, vec![0x5au8; 128 * kib])?;
            std::fs::OpenOptions::new()
                .write(true)
                .open(&shard_path)?
                .sync_all()?;
        }

        let key = directory_key(&dir)?;
        let sibling_key = directory_key(&sibling)?;
        ensure!(
            key.canonical_dir != sibling_key.canonical_dir && key.slug != sibling_key.slug,
            "distinct non-utf8 directories collided: {key:?} vs {sibling_key:?}"
        );

        let first =
            ReaderCalibrations::new().get(&dir, &manifest, Some(&runtime), ReadKind::Bounce)?;
        ensure!(
            !first.from_record,
            "unexpected initial hit for non-utf8 directory: {first:?}"
        );
        let whole = std::time::Duration::from_secs(60);
        let first_stage = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;

        plant_reader_calibration(&runtime, &dir, [777.0; 4])?;
        let stage_record = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
            key.slug
        ));
        let mut stage_sentinel: StageRead = serde_json::from_slice(&std::fs::read(&stage_record)?)?;
        stage_sentinel.aggregate = 1234.5;
        stage_sentinel.rounds = Some([111.0, 1234.5, 333.0, 444.0]);
        std::fs::write(&stage_record, serde_json::to_vec(&stage_sentinel)?)?;

        let cached =
            ReaderCalibrations::new().get(&dir, &manifest, Some(&runtime), ReadKind::Bounce)?;
        ensure!(
            cached.from_record && cached.workers == 1 && cached.rate == 777.0,
            "fresh calibration missed non-utf8 record: {cached:?}"
        );
        let cached_stage = stage_read(&dir, &manifest, &runtime, (2, 1), whole, (true, false))?;
        ensure!(
            cached_stage.aggregate == 1234.5
                && cached_stage.rounds == Some([111.0, 1234.5, 333.0, 444.0])
                && cached_stage.windows == first_stage.windows,
            "stage cache missed non-utf8 record: {cached_stage:?}"
        );

        let sibling_cal =
            ReaderCalibrations::new().get(&sibling, &manifest, Some(&runtime), ReadKind::Bounce)?;
        ensure!(
            sibling_cal == cached,
            "sibling non-utf8 directory missed record: {sibling_cal:?}"
        );

        let canonical_parent = std::fs::canonicalize(&parent)?;
        let dev = std::fs::metadata(&dir)?.dev();
        let (maj, min) = (u64::from(libc::major(dev)), u64::from(libc::minor(dev)));
        let mut mount_point_escaped = Vec::new();
        for &b in canonical_parent.as_os_str().as_bytes() {
            if b >= 0x80 || b == b' ' {
                mount_point_escaped.extend_from_slice(format!("\\{:03o}", b).as_bytes());
            } else {
                mount_point_escaped.push(b);
            }
        }
        let mut mi_bytes = format!("10 1 {maj}:{min} / ").into_bytes();
        mi_bytes.extend_from_slice(&mount_point_escaped);
        mi_bytes.extend_from_slice(b" rw,relatime - ext4 /dev/nvme0n1 rw\n");
        let mi_non_utf8 = root.join("mi_non_utf8");
        std::fs::write(&mi_non_utf8, mi_bytes)?;
        let non_utf8_bind_key = directory_key_with(&dir, &mi_non_utf8)?;
        ensure!(
            non_utf8_bind_key.canonical_dir == key.canonical_dir
                && non_utf8_bind_key.mount_identity != key.mount_identity,
            "octal-escaped non-utf8 mount point failed to bind: {non_utf8_bind_key:?}"
        );

        let workers_record = stage::test_probe(&dir, ReadKind::Bounce)?.path(&runtime);
        let mut tampered_workers: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&workers_record)?)?;
        tampered_workers["key"] = serde_json::json!(sibling_key.canonical_dir);
        std::fs::write(&workers_record, serde_json::to_vec(&tampered_workers)?)?;
        let mismatch_err = ReaderCalibrations::new()
            .get(&dir, &manifest, Some(&runtime), ReadKind::Bounce)
            .unwrap_err()
            .to_string();
        ensure!(
            mismatch_err.contains("key mismatch"),
            "expected probe mismatch error, got: {mismatch_err}"
        );

        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn stage_read_layer_strata_requires_confirmation_merges_max_and_invalidates() -> Result<()> {
    use super::{confirm_layer_strata, layer_probe_count, layer_samples, stage_layer_ranges};
    use std::collections::BTreeMap;

    let make_rank2 = |shard: &str, start: u64, end: u64, layer: Option<u32>, load: bool| {
        let mut entry = test_entry(shard, (end - start) as usize, load, 64, start, layer, "");
        entry.shape = vec![1, ((end - start) / 2) as usize];
        entry
    };
    let mut entries = BTreeMap::new();
    entries.insert(
        "a".into(),
        make_rank2("s0.safetensors", 0, 4096, Some(2), true),
    );
    entries.insert(
        "b".into(),
        make_rank2("s0.safetensors", 4096, 12288, Some(2), true),
    );
    // 1D tensor must not bridge or shift rank-2 ranges.
    entries.insert(
        "norm".into(),
        test_entry("s0.safetensors", 4096, true, 64, 12288, Some(2), "norm"),
    );
    entries.insert(
        "dormant".into(),
        make_rank2("s0.safetensors", 16384, 24576, Some(2), false),
    );
    entries.insert(
        "nolayer".into(),
        make_rank2("s0.safetensors", 24576, 32768, None, true),
    );
    let files = vec![("s0.safetensors".to_string(), 65536, (1, 0))];
    let ranges = stage_layer_ranges(
        &TensorManifest {
            entries: entries.clone(),
            resident_bytes: 0,
        },
        &files,
    )?;
    assert_eq!(ranges, vec![(2, vec![(0, 64, 64 + 12288)])]);

    // Out-of-bounds range is rejected even when shorter than one sample.
    let mut oob = entries;
    oob.insert(
        "bad".into(),
        make_rank2("s0.safetensors", 65000, 66000, Some(3), true),
    );
    assert!(
        stage_layer_ranges(
            &TensorManifest {
                entries: oob,
                resident_bytes: 0,
            },
            &files,
        )
        .is_err()
    );

    // Strict alignment and stride checks.
    assert!(layer_samples(&ranges, (4096, 8192, 0)).is_err());
    assert!(layer_samples(&ranges, (4096, 8192, 3000)).is_err());
    assert!(layer_samples(&ranges, (4096, 8192 + 512, 4096)).is_err());

    // Exact 1-sample EOF drops instead of self-confirming; exact 2-sample and unaligned EOF keep distinct neighbor.
    let (s, st, al) = (256u64 << 10, 8u64 << 20, 4096u64);
    assert!(layer_samples(&[(0, vec![(0, 0, s)])], (s, st, al))?.is_empty());
    assert_eq!(
        layer_samples(&[(0, vec![(0, 0, 2 * s)])], (s, st, al))?,
        vec![(0, 0, 0, s, s)]
    );
    assert_eq!(
        layer_samples(&[(0, vec![(0, 0, 2 * s + 123)])], (s, st, al))?,
        vec![(0, 0, 0, s, s)]
    );
    // Stratum boundary with width > alignment caps phase at stride - width and confirms backward.
    let mut boundary_layer = 0u32;
    for l in 0..1000u32 {
        let phase = (u64::from(l).wrapping_mul(2_654_435_761) % (4 * al)) / al * al;
        if phase == 3 * al {
            boundary_layer = l;
            break;
        }
    }
    assert_eq!(
        layer_samples(
            &[(boundary_layer, vec![(0, 0, 8 * al)])],
            (2 * al, 4 * al, al)
        )?,
        vec![
            (boundary_layer, 0, 2 * al, 2 * al, 0),
            (boundary_layer, 0, 6 * al, 2 * al, 4 * al),
        ]
    );
    // Two 1 MiB shards match one contiguous 2 MiB extent for layer 0 (phase 0).
    let contiguous = layer_samples(&[(0, vec![(0, 0, 2 << 20)])], (s, st, al))?;
    let split = layer_samples(&[(0, vec![(0, 0, 1 << 20), (1, 0, 1 << 20)])], (s, st, al))?;
    assert_eq!(contiguous.len(), 1);
    assert_eq!(split.len(), 1);
    assert_eq!(contiguous[0].2, split[0].2);
    assert_eq!(contiguous[0].4, split[0].4);

    // Layer 7 has 1 unconfirmed (1000) and 1 confirmed (90); layer 30 has 1 confirmed; layer 19 has 2.
    let samples = vec![
        (7, 0, 0, s, s),
        (7, 0, 6 * s, s, 7 * s),
        (30, 0, s, s, 2 * s),
        (19, 0, 2 * s, s, 3 * s),
        (19, 0, 4 * s, s, 5 * s),
    ];
    let counts = confirm_layer_strata(
        &samples,
        &[0, 1, 2, 3, 4],
        &[1000.0, 90.0, 90.0, 90.0, 95.0],
        250.0,
        2,
    );
    assert_eq!(counts.get(&7), None);
    assert_eq!(counts.get(&30), None);
    assert_eq!(counts.get(&19), Some(&2));

    // Real stage_read cache lifecycle: hit, changed byte ranges, changed worker, changed file.
    let root = std::env::temp_dir().join(format!("ff-layer-cost-cache-{}", std::process::id()));
    std::fs::remove_dir_all(&root).ok();
    let result = (|| -> Result<()> {
        let dir = root.join("model");
        let runtime = root.join("runtime");
        std::fs::create_dir_all(&dir)?;
        let len = 1usize << 20;
        std::fs::write(dir.join("s.bin"), vec![0u8; len])?;
        let manifest_with = |end: u64| {
            let mut entries = BTreeMap::new();
            entries.insert("w".into(), make_rank2("s.bin", 0, end, Some(0), true));
            TensorManifest {
                entries,
                resident_bytes: 0,
            }
        };
        let m0 = manifest_with(len as u64 - 64);
        let whole = std::time::Duration::MAX;
        let p0 = layer_probe_count();
        let first = stage_read(&dir, &m0, &runtime, (2, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 1,
            "initial call did not probe layers"
        );
        let key = directory_key(&dir)?;
        let record = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
            key.slug
        ));
        let mut sentinel: StageRead = serde_json::from_slice(&std::fs::read(&record)?)?;
        sentinel.aggregate = 1234.5;
        sentinel.layer_strata.insert(0, 9);
        std::fs::write(&record, serde_json::to_vec(&sentinel)?)?;

        // Unchanged key with a scored record hits without re-probing.
        let hit = stage_read(&dir, &m0, &runtime, (2, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 1
                && hit.aggregate == 1234.5
                && hit.layer_strata.get(&0) == Some(&9),
            "unchanged scored key missed: {hit:?}"
        );
        // Unchanged key with an empty layer record re-probes layers while keeping rate hit.
        let mut empty_rec = sentinel.clone();
        empty_rec.layer_strata.clear();
        std::fs::write(&record, serde_json::to_vec(&empty_rec)?)?;
        let empty_miss = stage_read(&dir, &m0, &runtime, (2, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 2
                && empty_miss.aggregate == 1234.5
                && empty_miss.layer_strata.is_empty(),
            "empty layer record was not re-probed: {empty_miss:?}"
        );
        std::fs::write(&record, serde_json::to_vec(&sentinel)?)?;
        // Changed byte ranges alone re-probe layers while keeping rate hit.
        let m1 = manifest_with(len as u64 - 4096 - 64);
        plant_reader_calibration(&runtime, &dir, [777.; 4])?;
        for manifest in [&m0, &m1] {
            let cal =
                ReaderCalibrations::new().get(&dir, manifest, Some(&runtime), ReadKind::Bounce)?;
            assert!(cal.from_record && cal.rate == 777.);
        }
        let (f1, c1) = stage_files(&dir, &m1)?;
        assert_ne!(stage_layer_ranges(&m0, &f1)?, stage_layer_ranges(&m1, &f1)?);
        let expected_range_key = (stage_layer_ranges(&m1, &f1)?, c1);
        let range_miss = stage_read(&dir, &m1, &runtime, (2, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 3
                && range_miss.aggregate == 1234.5
                && range_miss.layer_key == expected_range_key
                && range_miss.layer_strata.get(&0) != Some(&9),
            "range change did not preserve rate hit or re-probe layers: {range_miss:?}"
        );
        // Changed worker on same layer key re-probes rate while retaining max strata.
        sentinel.layer_key = range_miss.layer_key.clone();
        std::fs::write(&record, serde_json::to_vec(&sentinel)?)?;
        let worker_miss = stage_read(&dir, &m1, &runtime, (4, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 4
                && worker_miss.workers == 4
                && worker_miss.aggregate != 1234.5
                && worker_miss.layer_strata.get(&0) == Some(&9),
            "worker change failed to re-probe or keep max: {worker_miss:?}"
        );
        // Rename shard (same size, mtime, dev, ino; new ctime): rate hits, layers re-probe.
        sentinel.workers = 4;
        sentinel.layer_key = worker_miss.layer_key.clone();
        std::fs::write(&record, serde_json::to_vec(&sentinel)?)?;
        let shard = dir.join("s.bin");
        let moved = dir.join("s.bin.moved");
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::rename(&shard, &moved)?;
        std::fs::rename(&moved, &shard)?;
        let (f2, c2) = stage_files(&dir, &m1)?;
        let expected_rename_key = (stage_layer_ranges(&m1, &f2)?, c2);
        let rename_miss = stage_read(&dir, &m1, &runtime, (4, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 5
                && rename_miss.aggregate == 1234.5
                && rename_miss.layer_key == expected_rename_key
                && rename_miss.layer_strata.get(&0) != Some(&9),
            "rename did not keep rate hit or re-probe layers: {rename_miss:?}"
        );
        // Overwrite shard with new content of same length and restored mtime: rate hits, layers re-probe.
        let orig_mtime = std::fs::metadata(&shard)?.modified()?;
        sentinel.layer_key = rename_miss.layer_key.clone();
        std::fs::write(&record, serde_json::to_vec(&sentinel)?)?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        {
            let mut f = std::fs::OpenOptions::new().write(true).open(&shard)?;
            use std::io::Write;
            f.write_all(&vec![1u8; len])?;
            f.set_modified(orig_mtime)?;
        }
        let (f3, c3) = stage_files(&dir, &m1)?;
        let expected_rewrite_key = (stage_layer_ranges(&m1, &f3)?, c3);
        let rewrite_miss = stage_read(&dir, &m1, &runtime, (4, 1), whole, (true, true))?;
        ensure!(
            layer_probe_count() == p0 + 6
                && rewrite_miss.aggregate == 1234.5
                && rewrite_miss.layer_key == expected_rewrite_key
                && rewrite_miss.layer_strata.get(&0) != Some(&9),
            "mtime-restored rewrite did not keep rate hit or re-probe layers: {rewrite_miss:?}"
        );
        let _ = first;
        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}
