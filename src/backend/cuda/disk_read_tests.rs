use super::*;
use safetensors::Dtype;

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
        {
            use std::os::unix::fs::MetadataExt;
            let upper_dev = std::fs::metadata(&existing_upper)?.dev();
            let (umaj, umin) = (
                u64::from(libc::major(upper_dev)),
                u64::from(libc::minor(upper_dev)),
            );
            if umaj != 0 {
                let ov_root = root.join("overlay_real_stat");
                let ov_sys_block = ov_root.join("sys/dev/block");
                let ov_devs = ov_root.join("sys/devices");
                let leaf_maj = if umaj == 259 { 258 } else { 259 };
                std::fs::create_dir_all(&ov_sys_block)?;
                let dm_ov = ov_devs.join("dm-ov");
                std::fs::create_dir_all(dm_ov.join("slaves"))?;
                std::fs::write(dm_ov.join("dev"), format!("{umaj}:{umin}\n"))?;
                for (idx, min_id) in [0u64, 1, 2].into_iter().enumerate() {
                    let leaf = ov_devs.join(format!("disk{idx}"));
                    std::fs::create_dir_all(&leaf)?;
                    std::fs::write(leaf.join("dev"), format!("{leaf_maj}:{min_id}\n"))?;
                    std::os::unix::fs::symlink(
                        &leaf,
                        ov_sys_block.join(format!("{leaf_maj}:{min_id}")),
                    )?;
                    std::os::unix::fs::symlink(&leaf, dm_ov.join(format!("slaves/disk{idx}")))?;
                }
                std::os::unix::fs::symlink(&dm_ov, ov_sys_block.join(format!("{umaj}:{umin}")))?;
                std::fs::create_dir_all(ov_root.join("proc/self"))?;
                std::fs::create_dir_all(ov_root.join("existing_upper"))?;
                std::fs::write(
                    ov_root.join("proc/self/mountinfo"),
                    "31 24 0:28 / /resolved rw - overlay overlay rw,upperdir=/existing_upper,lowerdir=/missing/host/lower\n",
                )?;
                assert_eq!(
                    block_drive_count_for_dev(makedev(0, 28), &ov_root, &ov_root)?,
                    (3, "sysfs_block".into())
                );
            }
        }
        assert!(block_drive_count_for_dev(makedev(8, 99), &root, &root).is_err());
        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn disk_worker_pick_takes_the_smallest_candidate_near_the_best_rate() -> Result<()> {
    use super::pick_disk_workers;
    use crate::prefill::READER_COUNTS;
    assert_eq!(pick_disk_workers(&[1.0e9, 5.0e9, 8.0e9, 7.0e9])?, 4);
    assert_eq!(pick_disk_workers(&[1.0e9, 7.6e9, 8.0e9, 7.9e9])?, 2);
    assert_eq!(pick_disk_workers(&[6.0e9, 7.0e9, 8.0e9, 7.5e9])?, 4);
    assert_eq!(pick_disk_workers(&[2.0e9, 2.0e9, 2.0e9, 2.0e9])?, 1);
    assert!(pick_disk_workers(&[0.0, 1.0e9, 1.0e9, 1.0e9]).is_err());
    assert!(pick_disk_workers(&[f64::NAN, 1.0e9, 1.0e9, 1.0e9]).is_err());
    assert_eq!(READER_COUNTS, [1, 2, 4, 8]);
    Ok(())
}

#[test]
fn every_directory_keeps_its_own_reader_count() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-disk-calibration-{}", std::process::id()));
    let result = (|| -> Result<()> {
        let runtime = root.join("runtime");
        let mut calibrations = ReaderCalibrations::new();
        std::fs::create_dir_all(&runtime)?;
        let empty = TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: 0,
        };
        // Two directories hold records at different counts.
        let first = root.join("first");
        let second = root.join("second");
        std::fs::create_dir_all(&first)?;
        std::fs::create_dir_all(&second)?;
        plant_reader_calibration(&runtime, &first, [2.0; 4])?;
        plant_reader_calibration(&runtime, &second, [0.5, 3.0e9, 3.0e9, 3.0e9])?;
        let one = calibrations.get(&first, &empty, Some(&runtime))?;
        ensure!(
            one == ReaderCalibration {
                probe_bytes: 83_886_080,
                rate: 2.0,
                workers: 1,
                from_record: true
            },
            "the first directory's calibration is {one:?}"
        );
        let two = calibrations.get(&second, &empty, Some(&runtime))?;
        ensure!(
            two == ReaderCalibration {
                probe_bytes: 83_886_080,
                rate: 3.0e9,
                workers: 2,
                from_record: true
            },
            "the second directory's calibration is {two:?}"
        );
        // The third directory holds no record: its rate is measured on its shards and kept.
        let third = root.join("third");
        let kib = 1usize << 10;
        std::fs::create_dir_all(&third)?;
        std::fs::write(third.join("shard.bin"), vec![0u8; 128 * kib])?;
        let entry = |offset: u64| TensorEntry {
            dtype: Dtype::BF16,
            shape: vec![32 * kib],
            shard: "shard.bin".to_owned(),
            bytes: 64 * kib,
            load: true,
            data_start: 0,
            data_offsets: [offset, offset + (64 * kib) as u64],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: String::new(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let manifest = TensorManifest {
            entries: [
                ("t0".to_owned(), entry(0)),
                ("t1".to_owned(), entry((64 * kib) as u64)),
            ]
            .into_iter()
            .collect(),
            resident_bytes: 0,
        };
        let measured = calibrations.get(&third, &manifest, Some(&runtime))?;
        ensure!(
            !measured.from_record
                && measured.rate.is_finite()
                && measured.rate > 0.0
                && READER_COUNTS.contains(&measured.workers),
            "the third directory's calibration is {measured:?}"
        );
        let key = directory_key(&third)?;
        let record = runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{}-{}.json",
            key.0, key.1
        ));
        ensure!(record.is_file(), "the measured calibration was not written");
        ensure!(
            std::fs::read_dir(&runtime)?.count() == 3,
            "three directories left another number of records"
        );
        // Without its shards and its record the third directory is served from the held calibrations.
        std::fs::remove_file(third.join("shard.bin"))?;
        std::fs::remove_file(&record)?;
        let again = calibrations.get(&third, &manifest, Some(&runtime))?;
        ensure!(
            again == measured,
            "the third directory's calibration changed to {again:?}"
        );
        let fresh = ReaderCalibrations::new()
            .get(&third, &manifest, Some(&runtime))
            .unwrap_err()
            .to_string();
        ensure!(
            fresh.contains("shard.bin"),
            "a new process calibrated the third directory without its shards or record: {fresh}"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn stage_probe_windows_are_aligned_and_every_prefix_is_spread() {
    use super::{STAGE_READ_WINDOW, stage_windows, van_der_corput};
    let fraction = |index: u64| {
        let (numerator, shift) = van_der_corput(index);
        numerator as f64 / 2f64.powi(shift as i32)
    };
    let got: Vec<f64> = (0..10).map(fraction).collect();
    let want = [
        0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625,
    ];
    assert!(
        got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-15),
        "{got:?}"
    );
    // The probe reads at most 256 windows a shard; beyond 53 bits the fraction rounds.
    assert!((1..256u64).all(|index| fraction(index) < 1.0));
    let (len, count, window, align) = (5_331_906_296u64, 12, STAGE_READ_WINDOW, 4096);
    let windows = stage_windows(len, count, window, align);
    assert_eq!(windows.len(), count);
    for &(at, width) in &windows {
        assert!(at.is_multiple_of(align) && width == window && at + width <= len);
    }
    assert_eq!(windows[0].0, 0);
    let span = len - window;
    assert!((windows[1].0 as f64 - span as f64 / 2.0).abs() < align as f64);
    // The greatest gap between neighbouring windows of a prefix is at most twice the gap
    // of an even spread of that prefix.
    for prefix in 2..=count {
        let mut at: Vec<u64> = windows[..prefix].iter().map(|w| w.0).collect();
        at.push(len);
        at.sort_unstable();
        let gap = at.windows(2).map(|pair| pair[1] - pair[0]).max().unwrap();
        assert!(
            gap as f64 <= 2.0 * len as f64 / prefix as f64,
            "prefix {prefix}: gap {gap}"
        );
    }
    // A shard no longer than a window is read once, whole; none gives no window.
    assert_eq!(stage_windows(4097, count, window, align), vec![(0, 4097)]);
    assert_eq!(
        stage_windows(window, count, window, align),
        vec![(0, window)]
    );
    assert!(stage_windows(0, count, window, align).is_empty());
    assert!(stage_windows(len, 0, window, align).is_empty());
}

#[test]
fn stage_windows_beside_the_points_stay_in_their_shard() {
    use super::{STAGE_READ_WINDOW, stage_neighbours, stage_windows};
    let (window, align) = (STAGE_READ_WINDOW, 4096);
    let len = 5_331_906_296;
    // Every point of the spread holds the window after it.
    let points = stage_windows(len, 12, window, align);
    assert_eq!(
        stage_neighbours(&points, len, window),
        points
            .iter()
            .map(|&(at, width)| (at + window, width))
            .collect::<Vec<_>>()
    );
    // A point near the end takes the window before it.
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
    // Points that hold no window after or before them are their own neighbours.
    let points = stage_windows(9 << 20, 2, window, align);
    assert_eq!(stage_neighbours(&points, 9 << 20, window), points);
    assert_eq!(
        stage_neighbours(&[(0, 4097)], 4097, window),
        vec![(0, 4097)]
    );
}

#[test]
fn a_slow_class_needs_two_windows_below_half_the_fastest_and_a_tenth_of_the_bytes() {
    use super::{bounded, kept, slow_windows};
    let mib = |bytes: u64, rates: &[f64]| -> Vec<(u64, f64)> {
        rates.iter().map(|&rate| (bytes, rate)).collect()
    };
    let near = |got: Option<(f64, f64)>, share: f64, bound: f64| {
        got.is_some_and(|(s, b)| (s - share).abs() < 1e-12 && (b - bound).abs() < 1e-12)
    };
    // No window reads below half the fastest.
    assert_eq!(slow_windows(&mib(8 << 20, &[5.9, 3.0, 4.1, 5.4])), None);
    // Half the fastest is not below half.
    assert_eq!(slow_windows(&mib(8 << 20, &[2.0, 1.0, 1.0, 1.0])), None);
    // One slow window is no class.
    assert_eq!(slow_windows(&mib(8 << 20, &[5.9, 0.65, 5.4, 5.1])), None);
    // Two of twenty-five windows hold less than a tenth of the bytes.
    assert_eq!(
        slow_windows(&mib(
            8 << 20,
            &[
                5.9, 0.65, 0.62, 5.4, 5.1, 5.3, 5.0, 5.2, 5.5, 5.6, 5.7, 5.8, 5.9, 5.2, 5.3, 5.4,
                5.5, 5.6, 5.7, 5.8, 5.9, 5.0, 5.1, 5.2, 5.3
            ]
        )),
        None
    );
    // Two of eight: a quarter of the bytes, the mean of two rates.
    assert!(near(
        slow_windows(&mib(8 << 20, &[5.9, 0.65, 5.4, 0.62, 5.1, 5.3, 5.0, 5.2])),
        0.25,
        0.635
    ));
    // Four of six: the mean of the two middle rates.
    assert!(near(
        slow_windows(&mib(8 << 20, &[6.0, 0.8, 0.6, 0.9, 0.7, 6.0])),
        4.0 / 6.0,
        0.75
    ));
    // Five of nine: the middle rate.
    assert!(near(
        slow_windows(&mib(
            8 << 20,
            &[6.0, 0.8, 0.6, 0.9, 0.7, 0.65, 6.0, 6.0, 6.0]
        )),
        5.0 / 9.0,
        0.7
    ));
    // The share counts bytes: two slow windows of four MiB among five of eight.
    let windows = [
        (8 << 20, 6.0),
        (4 << 20, 0.5),
        (8 << 20, 6.0),
        (4 << 20, 0.5),
        (8 << 20, 6.0),
        (8 << 20, 6.0),
        (8 << 20, 6.0),
    ];
    assert!(near(slow_windows(&windows), 8.0 / 48.0, 0.5));
    assert_eq!(slow_windows(&[]), None);
    // Behind a record of other shards: the rate it held lowers a found class's bound and
    // never raises it; no class stays none.
    assert!(near(bounded(Some((0.3, 0.8)), Some(0.5)), 0.3, 0.5));
    assert!(near(bounded(Some((0.3, 0.8)), Some(2.0)), 0.3, 0.8));
    assert!(near(bounded(Some((0.3, 0.8)), None), 0.3, 0.8));
    assert_eq!(bounded(None, Some(0.5)), None);
    // Behind a record of the same shards: a found class takes the lesser of its median and
    // the recorded bound; a recorded class survives a probe that finds none; without a
    // recorded class the found one stands.
    assert!(near(kept(Some((0.4, 0.8)), Some((0.3, 0.5))), 0.4, 0.5));
    assert!(near(kept(Some((0.4, 0.3)), Some((0.3, 0.5))), 0.4, 0.3));
    assert!(near(kept(None, Some((0.3, 0.5))), 0.3, 0.5));
    assert!(near(kept(Some((0.4, 0.8)), None), 0.4, 0.8));
    assert_eq!(kept(None, None), None);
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
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: vec![bytes / 2],
                        shard: shard.to_owned(),
                        bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, bytes as u64],
                        scope: crate::checkpoint::TensorScope::Text,
                        layer: Some(layer),
                        role: shard.to_owned(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
            }
            Ok(TensorManifest {
                entries,
                resident_bytes: 0,
            })
        };
        let manifest = write([("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)])?;
        let files = stage_files(&dir, &manifest)?;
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
        for workers in [1, 2, 3] {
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
        // A probe out of time in both passes keeps what it read: 1,024 windows of every long
        // shard in each pass, three readers and 20 ms leave 4,098 planned, the first round of
        // each pass read and more.
        let partial = stage_probe(
            &dir,
            &files,
            (3, 1024),
            (false, std::time::Duration::from_millis(20)),
        )?;
        ensure!(
            partial.partial()
                && partial.windows == 4098
                && partial.read >= 6
                && !partial.alone.is_empty(),
            "{partial:?}"
        );
        // A pass read together reads its first round, one window of every shard, whole
        // whatever the limit, at every reader count.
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
        for count in [1, 2, 4, 8] {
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
        // Every reader count: before the second pass its first round is read at each of the
        // four counts. Four readers and 20 ms plan 12 windows more, 4,110, and read the four
        // rounds beside the first round of each pass.
        let counted = stage_probe(
            &dir,
            &files,
            (4, 1024),
            (true, std::time::Duration::from_millis(20)),
        )?;
        let rounds = counted
            .rounds
            .filter(|rounds| {
                rounds
                    .iter()
                    .all(|&(_, rate)| rate.is_finite() && rate > 0.0)
            })
            .map(|rounds| rounds.map(|(count, _)| count));
        ensure!(
            rounds == Some([1, 2, 4, 8])
                && counted.windows == 4110
                && counted.read >= 18
                && counted.read <= 4110,
            "{counted:?}"
        );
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
        let first = stage_read(&dir, &manifest, &runtime, (2, 1), whole, true)?;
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
        let record = runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}-{}.json",
            first.st_dev, first.st_ino
        ));
        let kept_record =
            || -> Result<StageRead> { Ok(serde_json::from_slice(&std::fs::read(&record)?)?) };
        ensure!(
            kept_record()?.rounds.is_none(),
            "the record file keeps the rates of the reader counts"
        );
        // Shards no longer than a window are read whole, so no probe of them finds a class.
        let short = write([("a.bin", 5 << 20), ("b.bin", 4 << 20), ("s.bin", 4097)])?;
        // A recorded class survives a later probe of the same shards that finds none, in the
        // session and in the record, and that probe is a new measurement.
        plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
        let again = stage_read(&dir, &short, &runtime, (2, 4), whole, true)?;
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
        // Without a recorded class the stage is priced at what the probe measured.
        let mut bare: StageRead = kept_record()?;
        bare.slow = None;
        std::fs::write(&record, serde_json::to_vec(&bare)?)?;
        let again = stage_read(&dir, &short, &runtime, (2, 4), whole, false)?;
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
        let remeasured = stage_read(&dir, &short, &runtime, (2, 8), whole, false)?;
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
fn disk_probe_samples_hold_one_request_per_reader() -> Result<()> {
    let mib = 1usize << 20;
    let kib = 1usize << 10;
    let entry = |name: &str, shard: &str, bytes: usize, load: bool| {
        (
            name.to_owned(),
            TensorEntry {
                dtype: Dtype::BF16,
                shape: vec![bytes / 2],
                shard: shard.to_owned(),
                bytes,
                load,
                data_start: 0,
                data_offsets: [0, 0],
                scope: crate::checkpoint::TensorScope::Text,
                layer: None,
                role: String::new(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        )
    };
    let manifest = |entries: &[(&str, &str, usize, bool)]| TensorManifest {
        entries: entries
            .iter()
            .map(|&(name, shard, bytes, load)| entry(name, shard, bytes, load))
            .collect(),
        resident_bytes: 0,
    };
    fn names(manifest: &TensorManifest) -> Result<Vec<&str>> {
        Ok(super::disk_read_samples(manifest)?
            .iter()
            .map(|(name, _)| *name)
            .collect())
    }
    // Two shards of five window tensors: one per shard and round, largest first. Tensors
    // of the other classes, above every class and not loaded stay out.
    let entries = [
        ("a.0", "a", 10 * mib, true),
        ("a.1", "a", 20 * mib, true),
        ("a.2", "a", 30 * mib, true),
        ("a.3", "a", 40 * mib, true),
        ("a.4", "a", 50 * mib, true),
        ("b.0", "b", 12 * mib, true),
        ("b.1", "b", 22 * mib, true),
        ("b.2", "b", 32 * mib, true),
        ("b.3", "b", 42 * mib, true),
        ("b.4", "b", 52 * mib, true),
        ("huge", "a", 200 * mib, true),
        ("large", "a", 70 * mib, true),
        ("tiny", "a", mib, true),
        ("skip", "a", 30 * mib, false),
    ];
    assert_eq!(
        names(&manifest(&entries))?,
        ["a.4", "b.4", "a.3", "b.3", "a.2", "b.2", "a.1", "b.1"]
    );
    // Three sample tensors repeat to one request per reader.
    assert_eq!(
        names(&manifest(&[
            ("t0", "a", 10 * mib, true),
            ("t1", "a", 20 * mib, true),
            ("t2", "a", 30 * mib, true),
        ]))?,
        ["t2", "t1", "t0", "t2", "t1", "t0", "t2", "t1"]
    );
    // Without a window tensor the larger class comes first, then the small one.
    assert_eq!(
        names(&manifest(&[
            ("l.0", "a", 70 * mib, true),
            ("l.1", "a", 80 * mib, true),
            ("s.0", "a", 512 * kib, true),
            ("s.1", "a", 700 * kib, true),
            ("s.2", "a", 900 * kib, true),
            ("s.3", "a", mib, true),
        ]))?,
        ["l.1", "l.0", "s.3", "s.2", "s.1", "s.0", "l.1", "l.0"]
    );
    assert!(
        super::disk_read_samples(&manifest(&[("huge", "a", 200 * mib, true)])).is_err(),
        "a manifest without a sample tensor yielded samples"
    );
    Ok(())
}

#[test]
fn the_calibration_probe_reads_every_sample_bytes() -> Result<()> {
    let root = std::env::temp_dir().join(format!("ff-disk-read-samples-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        // Three shards; a tensor starts three bytes off every alignment, and the last tensor
        // of a shard ends at the end of its file.
        let kib = 1usize << 10;
        let lengths: [&[usize]; 3] = [
            &[300 * kib + 137, 64 * kib + 5],
            &[17 * kib + 3, 5 * kib],
            &[64 * kib + 7],
        ];
        let mut entries = Vec::new();
        let mut wanted = Vec::new();
        for (shard, lengths) in lengths.into_iter().enumerate() {
            let mut file = Vec::new();
            for (tensor, &len) in lengths.iter().enumerate() {
                let bytes: Vec<u8> = (0..len)
                    .map(|index| (index % 251) as u8 ^ (shard as u8 * 37 + tensor as u8))
                    .collect();
                entries.push(TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![len / 2],
                    shard: format!("shard{shard}.bin"),
                    bytes: len,
                    load: true,
                    data_start: (file.len() + 3) as u64,
                    data_offsets: [0, len as u64],
                    scope: crate::checkpoint::TensorScope::Text,
                    layer: None,
                    role: String::new(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                });
                file.extend([0xab; 3]);
                file.extend_from_slice(&bytes);
                wanted.push(bytes);
            }
            std::fs::write(root.join(format!("shard{shard}.bin")), &file)?;
        }
        let names: Vec<String> = (0..entries.len())
            .map(|index| format!("t{index}"))
            .collect();
        let samples: Vec<(&str, &TensorEntry)> =
            names.iter().map(String::as_str).zip(&entries).collect();
        let mut readers = BTreeMap::new();
        for shard in ["shard0.bin", "shard1.bin", "shard2.bin"] {
            readers.insert(shard.to_owned(), SpanReader::open(&root.join(shard), true)?);
        }
        for workers in READER_COUNTS {
            let mut buffers: Vec<Vec<u8>> =
                entries.iter().map(|entry| vec![0u8; entry.bytes]).collect();
            read_samples(&readers, &samples, &mut buffers, workers)?;
            ensure!(
                buffers == wanted,
                "{workers} readers: a sample's bytes differ"
            );
        }
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}
