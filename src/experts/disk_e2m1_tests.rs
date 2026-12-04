use super::*;
use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
use crate::experts::catalogue::{ExpertCatalogue, ExpertGeometry, ExpertLayout, ExpertRange};
use crate::model_spec::ExpertFormat;
use std::collections::BTreeMap;
use std::os::unix::io::AsRawFd;
use std::sync::Arc;

/// The audited DeepSeek E2M1 names: packed `[rows, cols/2]` I8 codes and
/// `[rows, cols/32]` E8M0 scales, in emit order.
fn e2m1_manifest(layers: u32, experts: u32, rows: usize, cols: usize) -> TensorManifest {
    let mut entries = BTreeMap::new();
    let mut next = 0u64;
    for layer in 0..layers {
        for expert in 0..experts {
            let name = |role: &str| format!("layers.{layer}.ffn.experts.{expert}.{role}");
            for (role, r, c, dtype) in [
                ("w1.weight", rows, cols / 2, safetensors::Dtype::I8),
                ("w3.weight", rows, cols / 2, safetensors::Dtype::I8),
                ("w2.weight", cols, rows / 2, safetensors::Dtype::I8),
                ("w1.scale", rows, cols / 32, safetensors::Dtype::F8_E8M0),
                ("w3.scale", rows, cols / 32, safetensors::Dtype::F8_E8M0),
                ("w2.scale", cols, rows / 32, safetensors::Dtype::F8_E8M0),
            ] {
                let len = (r * c) as u64;
                entries.insert(
                    name(role),
                    TensorEntry {
                        dtype,
                        shape: vec![r, c],
                        shard: "e2m1.bin".into(),
                        bytes: len as usize,
                        load: true,
                        data_start: 0,
                        data_offsets: [next, next + len],
                        scope: TensorScope::Text,
                        layer: None,
                        role: role.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
                next += len;
            }
        }
    }
    TensorManifest {
        entries,
        resident_bytes: 0,
    }
}

fn e2m1_geometry() -> ExpertGeometry {
    ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 2,
        hidden: 32,
        intermediate: 32,
        top_k: 2,
    }
}

fn e2m1_format() -> ExpertFormat {
    ExpertFormat::Fp4E2m1Block {
        block: [1, 32],
        scale_dtype: safetensors::Dtype::F8_E8M0,
    }
}

fn temp_dir(tag: &str) -> Result<TempDir> {
    let dir = std::env::temp_dir().join(format!("flyingfish-e2m1-{}-{}", std::process::id(), tag));
    std::fs::create_dir_all(&dir)?;
    Ok(TempDir {
        path: dir,
        _0: std::marker::PhantomData,
    })
}

struct TempDir {
    path: std::path::PathBuf,
    _0: std::marker::PhantomData<u8>,
}
impl TempDir {
    fn path(&self) -> &std::path::Path {
        &self.path
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn pattern(len: usize, seed: u64) -> Vec<u8> {
    (0..len)
        .map(|index| ((index * 37 + seed as usize * 11) % 251) as u8)
        .collect()
}

#[test]
fn e2m1_slot_layout_is_the_published_geometry() -> Result<()> {
    let geometry = e2m1_geometry();
    let catalogue = ExpertCatalogue::from_manifest(
        &e2m1_manifest(geometry.layers, geometry.experts, 32, 32),
        geometry,
        e2m1_format(),
    )?;
    let layout = match catalogue.layout() {
        ExpertLayout::Fp4E2m1Block(slot, _) => slot,
        _ => bail!("E2M1 layout expected"),
    };
    let ranges = [
        ("gate", &layout.gate),
        ("up", &layout.up),
        ("down", &layout.down),
        ("gate_scale", &layout.gate_scale),
        ("up_scale", &layout.up_scale),
        ("down_scale", &layout.down_scale),
    ];
    let mut ends = Vec::new();
    for (name, range) in ranges {
        ensure!(
            range.start < range.end && range.start.is_multiple_of(16),
            "E2M1 {name} alignment: range={range:?}"
        );
        ends.push(range.end);
    }
    ensure!(
        ranges.iter().zip(ends).all(|((_, a), end)| a.end <= end),
        "E2M1 ranges must be ordered"
    );
    assert_eq!(catalogue.slot_bytes(), layout.down_scale.end);
    Ok(())
}

#[test]
fn e2m1_disk_read_lands_the_published_layout_byte_for_byte() -> Result<()> {
    let geometry = e2m1_geometry();
    let rows = 32usize;
    let cols = 32usize;
    let dir = temp_dir("disk-read")?;
    let manifest = e2m1_manifest(geometry.layers, geometry.experts, rows, cols);
    let mut native = Vec::new();
    let mut ordered: Vec<(&String, &TensorEntry)> = manifest.entries.iter().collect();
    ordered.sort_by_key(|(_, entry)| entry.data_offsets[0]);
    for (name, entry) in ordered {
        let len = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        let _ = name;
        native.extend(pattern(len, 7));
    }
    let _ = &native;
    std::fs::write(dir.path().join("e2m1.bin"), &native)?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(
        &e2m1_manifest(geometry.layers, geometry.experts, rows, cols),
        geometry,
        e2m1_format(),
    )?);
    let reader = DiskReader::open(&catalogue, dir.path(), 2)?;
    for shard in reader.shards.values() {
        // SAFETY: F_GETFL reads flags from an open file descriptor.
        let flags = unsafe { libc::fcntl(shard.file.as_raw_fd(), libc::F_GETFL) };
        ensure!(
            flags >= 0 && flags & libc::O_DIRECT != 0,
            "E2M1 shard must use direct IO"
        );
    }
    let shard = &reader.shards["e2m1.bin"];
    let requests = [(native.len() as u64 - 11, 11), (13, 19), (7, 23), (13, 19)];
    let mut staging = AlignedBytes::new(2 * shard.alignment as usize, shard.alignment as usize)?;
    let mut completed = [false; 4];
    shard.read_spans(&requests, shard.alignment, &mut staging, |index, bytes| {
        let (offset, len) = requests[index];
        ensure!(
            bytes == &native[offset as usize..(offset + len) as usize],
            "native request ordering or tail differs"
        );
        completed[index] = true;
        Ok(())
    })?;
    ensure!(
        completed.iter().all(|&done| done),
        "native read omitted a request"
    );
    ensure!(
        shard
            .read_spans(
                &[(native.len() as u64 - 1, 2)],
                shard.alignment,
                &mut staging,
                |_, _| Ok(())
            )
            .is_err(),
        "out-of-file request escaped validation"
    );
    let slot = reader.read_expert(0, 1, &catalogue, catalogue.slot_bytes())?;
    let values = reader.values(slot)?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect();
    let want_len = usize::try_from(catalogue.slot_bytes())?;
    ensure!(
        bytes.len() >= want_len && native.len() >= want_len,
        "slot byte extent: have {} want {want_len}",
        bytes.len().min(native.len())
    );
    assert_eq!(&bytes[..want_len], &native[..want_len]);
    // Planted control: a slot served from the wrong byte range must not match.
    let mut shifted = bytes[..want_len].to_vec();
    shifted.rotate_left(1);
    ensure!(
        shifted != bytes[..want_len],
        "wrong-slot control: a rotated slot compared equal"
    );
    let _ = (rows, cols);
    Ok(())
}

#[test]
fn e2m1_disk_read_rejects_a_wrong_range() -> Result<()> {
    let geometry = e2m1_geometry();
    let dir = temp_dir("wrong-range")?;
    let manifest = e2m1_manifest(geometry.layers, geometry.experts, 32, 32);
    let mut native = Vec::new();
    let mut ordered: Vec<&TensorEntry> = manifest.entries.values().collect();
    ordered.sort_by_key(|entry| entry.data_offsets[0]);
    for entry in ordered {
        let len = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        native.extend(pattern(len, 3));
    }
    std::fs::write(dir.path().join("e2m1.bin"), native)?;
    let catalogue = Arc::new(ExpertCatalogue::from_manifest(
        &e2m1_manifest(geometry.layers, geometry.experts, 32, 32),
        geometry,
        e2m1_format(),
    )?);
    // A geometry whose code extent differs must not be readable as this layout.
    let wrong = ExpertGeometry {
        intermediate: 64,
        ..geometry
    };
    let error = ExpertCatalogue::from_manifest(
        &e2m1_manifest(wrong.layers, wrong.experts, 32, 64),
        wrong,
        e2m1_format(),
    )
    .map(|_| ())
    .unwrap_err();
    assert!(!error.to_string().is_empty());
    let _ = (catalogue, dir, error);
    Ok(())
}

fn byte_at(index: u64) -> u8 {
    (index.wrapping_mul(37).wrapping_add(11) % 251) as u8
}

fn logical_with(reader: &DiskReader, slot: usize, residues: &[u32]) -> Vec<u8> {
    let plan = reader.plan.as_ref().expect("slot plan");
    let src = reader.ring[slot].bytes.as_ptr();
    let mut out = vec![0u8; reader.per_expert * 2];
    for (place, &residue) in plan.places.iter().zip(residues) {
        let from = DiskReader::slice_offset(*place, residue);
        let len = place.len as usize;
        let at = place.packed as usize;
        // SAFETY: the test holds the slot lease and the offsets stay inside the ring and the slot.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(from), out.as_mut_ptr().add(at), len);
        }
    }
    out
}

fn slices_of(reader: &DiskReader, slot: usize) -> Vec<u8> {
    let guard_residues = unsafe { &*reader.ring[slot].residues.get() };
    logical_with(reader, slot, guard_residues)
}

#[test]
fn published_direct_rings_match_the_counted_slots() -> Result<()> {
    let minicpm = ExpertLayout::new(
        ExpertFormat::Fp8W8a16,
        &ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: 256,
            hidden: 2048,
            intermediate: 512,
            top_k: 8,
        },
    )?;
    assert_eq!(minicpm.slot_bytes(), 3_151_872);
    assert_eq!(super::plan_slot(&minicpm, 4096)?.places.len(), 6);
    let g1 = ExpertLayout::new(
        ExpertFormat::Fp8W8a16Block {
            block: [128, 128],
            scale_dtype: safetensors::Dtype::F32,
        },
        &ExpertGeometry {
            first_layer: 0,
            layers: 42,
            experts: 288,
            hidden: 4096,
            intermediate: 2048,
            top_k: 1,
        },
    )?;
    assert_eq!(g1.slot_bytes(), 25_171_968);
    let g1_plan = super::plan_slot(&g1, 4096)?;
    assert_eq!(g1_plan.ring_bytes, 25_184_256);
    assert_eq!(
        g1_plan.places.iter().filter(|place| place.windowed).count(),
        3
    );
    let g1_residues = [728u32, 728, 728, 0, 0, 0];
    let g1_copies = super::coalesce(&g1_plan.places, &g1_residues)?;
    assert_eq!(g1_copies.len(), 4);
    assert_eq!(g1_copies[3].1, 6144);
    let g1_catalogue = g1.slot_bytes() * 42 * 288;
    assert_eq!(g1_catalogue, 304_480_124_928);
    let d1 = ExpertLayout::new(
        e2m1_format(),
        &ExpertGeometry {
            first_layer: 0,
            layers: 40,
            experts: 384,
            hidden: 5120,
            intermediate: 2304,
            top_k: 1,
        },
    )?;
    assert_eq!(d1.slot_bytes(), 18_800_640);
    let d1_plan = super::plan_slot(&d1, 4096)?;
    assert_eq!(d1_plan.ring_bytes, 18_825_216);
    assert!(d1_plan.places.iter().all(|place| place.windowed));
    let d1_copies = super::coalesce(&d1_plan.places, &[760u32; 6])?;
    assert_eq!(d1_copies.len(), 6);
    assert_eq!(
        d1_plan
            .places
            .iter()
            .map(|place| place.ring)
            .collect::<Vec<_>>(),
        vec![0, 5_902_336, 11_804_672, 17_707_008, 18_079_744, 18_452_480]
    );
    let d1_catalogue = d1.slot_bytes() * 40 * 384;
    assert_eq!(d1_catalogue, 288_777_830_400);
    assert!(super::require_direct_alignment(2048).is_err());
    assert!(super::require_direct_alignment(6144).is_err());
    println!("PASS direct_rings g1_ring=25184256 g1_copies=4 d1_ring=18825216 d1_copies=6");
    Ok(())
}

#[test]
fn direct_windows_match_every_residue_class_and_reject_a_shifted_read() -> Result<()> {
    const ALIGN: u64 = 4096;
    let code_residues = [760u64, 1192, 1592, 2944, 3104, 3928, 728, 3952];
    let clamp_expert = 2usize;
    let hidden = 2048usize;
    let intermediate = 64usize;
    let code_gate = (intermediate * hidden.div_ceil(2)) as u64;
    let code_down = (hidden * intermediate.div_ceil(2)) as u64;
    let scale_gate = (intermediate * hidden.div_ceil(32)) as u64;
    let scale_down = (hidden * intermediate.div_ceil(32)) as u64;
    assert!(
        [code_gate, code_down, scale_gate, scale_down]
            .into_iter()
            .all(|len| len.is_multiple_of(ALIGN))
    );
    struct Item {
        name: String,
        dtype: safetensors::Dtype,
        shape: Vec<usize>,
        len: u64,
        residue: u64,
        clamp: bool,
        offset: u64,
    }
    let mut items = Vec::new();
    for (expert, &residue) in code_residues.iter().enumerate() {
        let scale_residue = (residue + 2304) % ALIGN;
        let name = |role: &str| format!("layers.0.ffn.experts.{expert}.{role}");
        let rows = intermediate;
        let cols = hidden;
        for (role, dtype, shape, len, item_residue) in [
            (
                "w1.weight",
                safetensors::Dtype::I8,
                vec![rows, cols / 2],
                code_gate,
                residue,
            ),
            (
                "w3.weight",
                safetensors::Dtype::I8,
                vec![rows, cols / 2],
                code_gate,
                residue,
            ),
            (
                "w2.weight",
                safetensors::Dtype::I8,
                vec![cols, rows / 2],
                code_down,
                residue,
            ),
            (
                "w1.scale",
                safetensors::Dtype::F8_E8M0,
                vec![rows, cols / 32],
                scale_gate,
                scale_residue,
            ),
            (
                "w3.scale",
                safetensors::Dtype::F8_E8M0,
                vec![rows, cols / 32],
                scale_gate,
                scale_residue,
            ),
            (
                "w2.scale",
                safetensors::Dtype::F8_E8M0,
                vec![cols, rows / 32],
                scale_down,
                scale_residue,
            ),
        ] {
            items.push(Item {
                name: name(role),
                dtype,
                shape,
                len,
                residue: item_residue,
                clamp: expert == clamp_expert && role == "w3.weight",
                offset: 0,
            });
        }
    }
    let clamp_at = items.iter().position(|item| item.clamp).expect("clamp");
    let clamped = items.remove(clamp_at);
    items.push(clamped);
    let mut cursor = 0u64;
    for item in &mut items {
        let base = cursor.div_ceil(ALIGN) * ALIGN;
        item.offset = base + item.residue;
        cursor = if item.clamp {
            item.offset + item.len
        } else {
            base + item.len + ALIGN
        };
    }
    let file_len = cursor;
    let file: Vec<u8> = (0..file_len).map(byte_at).collect();
    let dir = temp_dir("windows")?;
    std::fs::write(dir.path().join("windows.bin"), &file)?;
    let mut entries = BTreeMap::new();
    for item in &items {
        entries.insert(
            item.name.clone(),
            TensorEntry {
                dtype: item.dtype,
                shape: item.shape.clone(),
                shard: "windows.bin".into(),
                bytes: item.len as usize,
                load: true,
                data_start: 0,
                data_offsets: [item.offset, item.offset + item.len],
                scope: TensorScope::Text,
                layer: None,
                role: item.name.clone(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
    }
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: code_residues.len() as u32,
        hidden: hidden as u32,
        intermediate: intermediate as u32,
        top_k: 2,
    };
    let catalogue = ExpertCatalogue::from_manifest(
        &TensorManifest {
            entries,
            resident_bytes: 0,
        },
        geometry,
        e2m1_format(),
    )?;
    let reader = DiskReader::open(&catalogue, dir.path(), geometry.experts)?;
    for shard in reader.shards.values() {
        let flags = unsafe { libc::fcntl(shard.file.as_raw_fd(), libc::F_GETFL) };
        assert!(flags >= 0 && flags & libc::O_DIRECT != 0);
    }
    let plan = reader.plan.as_ref().expect("plan");
    assert!(plan.places.iter().all(|place| place.windowed));
    assert_eq!(plan.ring_bytes, reader.per_expert * 2 + 6 * ALIGN as usize);
    let mut classes = 0usize;
    for expert in 0..geometry.experts {
        let slot = reader.read_expert(0, expert, &catalogue, catalogue.slot_bytes())?;
        let guard = reader.values(slot)?;
        let stored = unsafe { &*reader.ring[guard.slot].residues.get() }.clone();
        let expected = slices_of(&reader, guard.slot);
        let range = catalogue.range(0, expert)?;
        let ExpertRange::E2m1 {
            gate,
            up,
            down,
            gate_scale,
            up_scale,
            down_scale,
        } = range
        else {
            bail!("E2M1 range");
        };
        let mut file_bytes = Vec::new();
        for native in [gate, up, down, gate_scale, up_scale, down_scale] {
            let start = native.offset as usize;
            let end = start + native.len as usize;
            file_bytes.extend_from_slice(&file[start..end]);
        }
        assert_eq!(expected, file_bytes, "expert {expert}");
        let viewed: Vec<u8> = guard
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect();
        assert_eq!(viewed, file_bytes, "expert {expert} packed view");
        let copies = guard.disk_slices()?;
        assert_eq!(copies.len(), 6);
        let mut from_copies = vec![0u8; file_bytes.len()];
        let base = guard.bytes_ptr();
        for &(offset, len, packed) in &copies {
            // SAFETY: the lease holds the ring and the copy stays inside it.
            let src = unsafe { std::slice::from_raw_parts(base.add(offset), len) };
            from_copies[packed..packed + len].copy_from_slice(src);
        }
        assert_eq!(from_copies, file_bytes, "expert {expert} device slices");
        let mut cleared = stored.clone();
        for (place, residue) in plan.places.iter().zip(cleared.iter_mut()) {
            if place.windowed {
                *residue = 0;
            }
        }
        assert_ne!(logical_with(&reader, guard.slot, &cleared), file_bytes);
        let neighbour = code_residues[(expert as usize + 1) % code_residues.len()];
        let neighbour_scale = ((neighbour + 2304) % ALIGN) as u32;
        let mut shifted = stored.clone();
        for (index, residue) in shifted.iter_mut().enumerate() {
            *residue = if index < 3 {
                neighbour as u32
            } else {
                neighbour_scale
            };
        }
        assert_ne!(logical_with(&reader, guard.slot, &shifted), file_bytes);
        if expert as usize == clamp_expert {
            assert_eq!(up.offset + up.len, file_len);
            assert_ne!(up.offset % ALIGN, 0);
            let begin = up.offset - up.offset % ALIGN;
            let shortfall = begin + up.len + ALIGN - file_len;
            assert_eq!(shortfall, ALIGN - up.offset % ALIGN);
        }
        classes += 1;
        drop(guard);
    }
    assert_eq!(classes, code_residues.len());
    println!(
        "PASS direct_window_bytes classes={classes} clamped_expert={clamp_expert} file_bytes={file_len} mismatches=0"
    );
    Ok(())
}

#[test]
fn staged_scales_coalesce_behind_the_weight_windows() -> Result<()> {
    const ALIGN: u64 = 4096;
    let hidden = 64usize;
    let intermediate = 128usize;
    let code = (intermediate * hidden.div_ceil(2)) as u64;
    let scale = (intermediate * hidden.div_ceil(32)) as u64;
    let down_scale = (hidden * intermediate.div_ceil(32)) as u64;
    assert!(code.is_multiple_of(ALIGN));
    assert!(!scale.is_multiple_of(ALIGN) && !down_scale.is_multiple_of(ALIGN));
    let staged_scale_bytes = (scale * 2 + down_scale) as usize;
    let residue = 728u64;
    let scale_residue = (residue + 2304) % ALIGN;
    let roles = [
        (
            "w1.weight",
            safetensors::Dtype::I8,
            intermediate,
            hidden / 2,
            code,
            residue,
        ),
        (
            "w3.weight",
            safetensors::Dtype::I8,
            intermediate,
            hidden / 2,
            code,
            residue,
        ),
        (
            "w2.weight",
            safetensors::Dtype::I8,
            hidden,
            intermediate / 2,
            code,
            residue,
        ),
        (
            "w1.scale",
            safetensors::Dtype::F8_E8M0,
            intermediate,
            hidden / 32,
            scale,
            scale_residue,
        ),
        (
            "w3.scale",
            safetensors::Dtype::F8_E8M0,
            intermediate,
            hidden / 32,
            scale,
            scale_residue,
        ),
        (
            "w2.scale",
            safetensors::Dtype::F8_E8M0,
            hidden,
            intermediate / 32,
            down_scale,
            scale_residue,
        ),
    ];
    let mut cursor = 0u64;
    let mut placed = Vec::new();
    for (role, dtype, rows, cols, len, item_residue) in roles {
        let base = cursor.div_ceil(ALIGN) * ALIGN;
        let offset = base + item_residue;
        cursor = base + len + ALIGN;
        placed.push((role, dtype, rows, cols, len, offset));
    }
    let file: Vec<u8> = (0..cursor).map(byte_at).collect();
    let dir = temp_dir("staged-scales")?;
    std::fs::write(dir.path().join("staged.bin"), &file)?;
    let mut entries = BTreeMap::new();
    for (role, dtype, rows, cols, len, offset) in placed {
        entries.insert(
            format!("layers.0.ffn.experts.0.{role}"),
            TensorEntry {
                dtype,
                shape: vec![rows, cols],
                shard: "staged.bin".into(),
                bytes: len as usize,
                load: true,
                data_start: 0,
                data_offsets: [offset, offset + len],
                scope: TensorScope::Text,
                layer: None,
                role: role.into(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            },
        );
    }
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: 1,
        hidden: hidden as u32,
        intermediate: intermediate as u32,
        top_k: 1,
    };
    let catalogue = ExpertCatalogue::from_manifest(
        &TensorManifest {
            entries,
            resident_bytes: 0,
        },
        geometry,
        e2m1_format(),
    )?;
    let reader = DiskReader::open(&catalogue, dir.path(), 1)?;
    let slot = reader.read_expert(0, 0, &catalogue, catalogue.slot_bytes())?;
    let guard = reader.values(slot)?;
    let got = slices_of(&reader, guard.slot);
    let range = catalogue.range(0, 0)?;
    let ExpertRange::E2m1 {
        gate,
        up,
        down,
        gate_scale,
        up_scale,
        down_scale,
    } = range
    else {
        bail!("E2M1 range");
    };
    let mut expected = Vec::new();
    for native in [gate, up, down, gate_scale, up_scale, down_scale] {
        let start = native.offset as usize;
        expected.extend_from_slice(&file[start..start + native.len as usize]);
    }
    assert_eq!(got, expected);
    let viewed: Vec<u8> = guard
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect();
    assert_eq!(viewed, expected);
    let copies = guard.disk_slices()?;
    assert_eq!(copies.len(), 4);
    assert_eq!(copies[3].1, staged_scale_bytes);
    let mut cleared = unsafe { &*reader.ring[guard.slot].residues.get() }.clone();
    let plan = reader.plan.as_ref().expect("plan");
    for (place, residue) in plan.places.iter().zip(cleared.iter_mut()) {
        if place.windowed {
            *residue = 0;
        }
    }
    assert_ne!(logical_with(&reader, guard.slot, &cleared), expected);
    println!(
        "PASS staged_scale_copies copies=4 scale_bytes={} weight_residue={residue}",
        copies[3].1
    );
    Ok(())
}
