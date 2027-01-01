//! Disk tier: bounded aligned native-range reads with per-slot completion leases.
use crate::experts::catalogue::{ExpertCatalogue, ExpertLayout, ExpertRange, Fp8Slot, NativeRange};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::{Cell, UnsafeCell};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::mpsc;

/// Alignment of a ring slot; one slot holds one expert's gate-up then down bytes.
const RING_ALIGN: usize = 4096;

#[cfg(all(test, feature = "cuda"))]
thread_local! {
    pub(crate) static READ_CENSUS: std::cell::RefCell<Option<Vec<serde_json::Value>>> = const {
        std::cell::RefCell::new(None)
    };
}

#[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
const HUGE_PAGE_BYTES: usize = 2 << 20;

/// `madvise(MADV_HUGEPAGE)` on an aligned anonymous mapping returns `EINVAL` only on a kernel built
/// without `CONFIG_TRANSPARENT_HUGEPAGE`.
#[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
fn kernel_lacks_huge_pages(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(libc::EINVAL)
}

enum AlignedBacking {
    Heap(Layout),
    #[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
    Mapped {
        len: usize,
        alignment: usize,
        mapped_len: usize,
    },
}

/// An aligned, zeroed, caller-sized buffer. The one aligned allocation both the expert ring and
/// the Engram row reader use.
pub(crate) struct AlignedBytes {
    ptr: NonNull<u8>,
    backing: AlignedBacking,
}

// SAFETY: each allocation has one owner and no thread-affine resources.
unsafe impl Send for AlignedBytes {}

impl AlignedBytes {
    #[cfg(feature = "cuda")]
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: the allocation holds len initialized bytes throughout this borrow.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len()) }
    }

    pub(crate) fn new(bytes: usize, alignment: usize) -> Result<Self> {
        ensure!(bytes > 0, "zero aligned buffer bytes");
        ensure!(
            alignment.is_power_of_two() && alignment >= 4096,
            "aligned buffer alignment {alignment} is not a power of two of at least 4096"
        );
        let layout = Layout::from_size_align(bytes, alignment)
            .with_context(|| format!("invalid aligned buffer layout: {bytes} B / {alignment}"))?;
        // SAFETY: the layout has a nonzero size and a power-of-two alignment.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) })
            .with_context(|| format!("allocate {bytes} B aligned buffer"))?;
        #[cfg(test)]
        tests::ALIGNED_ALLOCATIONS.with(|count| count.set(count.get() + 1));
        Ok(Self {
            ptr,
            backing: AlignedBacking::Heap(layout),
        })
    }

    /// Fresh anonymous 2 MiB-aligned mapping advised with `MADV_HUGEPAGE` before first touch.
    #[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
    pub(crate) fn new_huge(bytes: usize, alignment: usize) -> Result<Self> {
        Self::map_huge(bytes, alignment, HUGE_PAGE_BYTES)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn new_touched(bytes: usize, alignment: usize) -> Result<Self> {
        #[cfg(not(target_os = "linux"))]
        return Self::new(bytes, alignment);
        #[cfg(target_os = "linux")]
        {
            let mut buf = Self::map_huge(bytes, alignment, alignment)?;
            for page in buf.as_mut().chunks_mut(RING_ALIGN) {
                // SAFETY: the first byte of every nonempty chunk is writable.
                unsafe { page.as_mut_ptr().write_volatile(0) };
            }
            Ok(buf)
        }
    }

    #[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
    fn map_huge(bytes: usize, alignment: usize, unit: usize) -> Result<Self> {
        ensure!(bytes > 0, "zero aligned buffer bytes");
        ensure!(
            alignment.is_power_of_two() && alignment >= 4096,
            "aligned buffer alignment {alignment} is not a power of two of at least 4096"
        );
        let align = alignment.max(HUGE_PAGE_BYTES);
        let mapped_len = bytes
            .checked_next_multiple_of(unit)
            .context("hugepage buffer size overflow")?;
        let total = mapped_len
            .checked_add(align)
            .context("hugepage reservation overflow")?;
        // SAFETY: anonymous private mapping with positive length; checked against MAP_FAILED below.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        ensure!(
            raw != libc::MAP_FAILED,
            "mmap {total} B hugepage buffer: {}",
            std::io::Error::last_os_error()
        );
        let raw_addr = raw as usize;
        let aligned_addr = (raw_addr + align - 1) & !(align - 1);
        let head = aligned_addr - raw_addr;
        let tail_start = aligned_addr + mapped_len;
        let tail = (raw_addr + total) - tail_start;
        // SAFETY: `head` and `tail` are page-aligned subranges outside the retained `[aligned_addr, tail_start)` mapping.
        unsafe {
            if head > 0 {
                libc::munmap(raw, head);
            }
            if tail > 0 {
                libc::munmap(tail_start as *mut libc::c_void, tail);
            }
        }
        // SAFETY: `[aligned_addr, aligned_addr + mapped_len)` is a live anonymous mapping not yet faulted.
        if unsafe {
            libc::madvise(
                aligned_addr as *mut libc::c_void,
                mapped_len,
                libc::MADV_HUGEPAGE,
            )
        } != 0
        {
            let err = std::io::Error::last_os_error();
            if !kernel_lacks_huge_pages(&err) {
                unsafe {
                    libc::munmap(aligned_addr as *mut libc::c_void, mapped_len);
                }
                bail!("madvise(MADV_HUGEPAGE) on {mapped_len} B buffer: {err}");
            }
            static REPORT: std::sync::Once = std::sync::Once::new();
            REPORT.call_once(|| {
                eprintln!(
                    "this kernel rejects MADV_HUGEPAGE (EINVAL): read buffers use ordinary pages"
                );
            });
        }
        #[cfg(test)]
        tests::ALIGNED_ALLOCATIONS.with(|count| count.set(count.get() + 1));
        Ok(Self {
            ptr: NonNull::new(aligned_addr as *mut u8).context("null aligned mmap")?,
            backing: AlignedBacking::Mapped {
                len: bytes,
                alignment: align,
                mapped_len,
            },
        })
    }

    pub(crate) fn len(&self) -> usize {
        match self.backing {
            AlignedBacking::Heap(layout) => layout.size(),
            #[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
            AlignedBacking::Mapped { len, .. } => len,
        }
    }

    pub(crate) fn alignment(&self) -> usize {
        match self.backing {
            AlignedBacking::Heap(layout) => layout.align(),
            #[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
            AlignedBacking::Mapped { alignment, .. } => alignment,
        }
    }

    pub(crate) fn as_mut(&mut self) -> &mut [u8] {
        // SAFETY: the buffer owns `self.len()` zero-initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len()) }
    }

    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        match self.backing {
            AlignedBacking::Heap(layout) => {
                // SAFETY: the pointer and layout came from alloc_zeroed.
                unsafe { dealloc(self.ptr.as_ptr(), layout) };
            }
            #[cfg(all(target_os = "linux", any(feature = "cuda", test)))]
            AlignedBacking::Mapped { mapped_len, .. } => {
                // SAFETY: `[ptr, ptr + mapped_len)` is the live mapping retained by `new_huge`.
                unsafe {
                    libc::munmap(self.ptr.as_ptr().cast(), mapped_len);
                }
            }
        }
    }
}

struct AlignedSlot {
    bytes: AlignedBytes,
    state: Cell<RingState>,
    /// One residue per planned slice, written by the read that filled the slot.
    residues: UnsafeCell<Vec<u32>>,
    /// Packed logical bytes. Filled on the first `values` view when a window is in use.
    packed_view: UnsafeCell<Vec<u8>>,
    /// Staging for this slot's non-window slices. One fill owns it until the fill returns.
    staging: Cell<Option<AlignedBytes>>,
}

/// One slice inside a ring slot. `ring` is the window or staged-tail offset.
#[derive(Clone, Copy)]
struct Place {
    ring: u32,
    len: u32,
    packed: u32,
    windowed: bool,
}

/// Ring placement of one native slot. Built once at open.
struct SlotPlan {
    scan: Option<(usize, bool)>,
    places: Vec<Place>,
    ring_bytes: usize,
    alignment: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RingState {
    #[cfg(any(test, feature = "cuda"))]
    Reading,
    Free,
    Filled,
    Guarded,
    Copied {
        event: u64,
    },
}

/// Lease over one filled ring slot; dropping it returns the slot to the ring unless `copied`
/// recorded a device copy event.
pub struct SlotLease<'a> {
    reader: &'a DiskReader,
    slot: usize,
    release: bool,
}

impl SlotLease<'_> {
    fn fp8_view(&self, logical: &Fp8Slot) -> Result<(&[u8], Fp8Slot)> {
        let ring = &self.reader.ring[self.slot];
        // SAFETY: this guard owns the initialized slot until the borrow ends.
        let bytes = unsafe { std::slice::from_raw_parts(ring.bytes.as_ptr(), ring.bytes.len()) };
        let mut physical = logical.clone();
        if let Some(plan) = &self.reader.plan {
            // SAFETY: only a new fill can change the residues.
            let residues = unsafe { &*ring.residues.get() };
            let ranges = [
                &mut physical.gate,
                &mut physical.up,
                &mut physical.down,
                &mut physical.gate_scale,
                &mut physical.up_scale,
                &mut physical.down_scale,
            ];
            ensure!(
                plan.places.len() == ranges.len() && residues.len() == ranges.len(),
                "incomplete FP8 ring ranges"
            );
            for ((range, &place), &residue) in ranges.into_iter().zip(&plan.places).zip(residues) {
                ensure!(
                    range.start == u64::from(place.packed)
                        && range.end == range.start + u64::from(place.len),
                    "FP8 ring placement differs from slot layout"
                );
                let start = DiskReader::slice_offset(place, residue) as u64;
                let end = start + u64::from(place.len);
                ensure!(end <= bytes.len() as u64, "FP8 slice exceeds guarded ring");
                *range = start..end;
            }
        }
        Ok((bytes, physical))
    }

    pub fn values(&self) -> &[bf16] {
        let ptr = self.reader.packed_bytes(self.slot);
        // SAFETY: `packed_bytes` returns `per_expert` initialized bf16 values owned by this slot.
        // The view is not resized while this lease is held.
        unsafe { std::slice::from_raw_parts(ptr as *const bf16, self.reader.per_expert) }
    }

    /// Base of this slot's ring allocation.
    pub fn bytes_ptr(&self) -> *const u8 {
        self.reader.ring[self.slot].bytes.as_ptr()
    }

    /// Coalesced `(ring_offset, len, packed_offset)` device copies of the logical slices.
    pub fn disk_slices(&self) -> Result<Vec<(usize, usize, usize)>> {
        self.reader.disk_slices(self.slot)
    }

    /// Writes the packed logical bytes into `dst` from the ring windows.
    pub fn copy_logical(&self, dst: &mut [bf16]) -> Result<()> {
        self.reader.copy_logical(self.slot, dst)
    }

    /// Marks the slot's data copied to the device; the slot is reusable only through `reclaim`
    /// with this event.
    pub fn copied(mut self, event: u64) -> Result<()> {
        self.mark_copied(event)
    }

    pub(crate) fn mark_copied(&mut self, event: u64) -> Result<()> {
        ensure!(
            self.reader.ring[self.slot].state.get() == RingState::Guarded,
            "disk ring slot {} is not guarded",
            self.slot
        );
        self.reader.ring[self.slot]
            .state
            .set(RingState::Copied { event });
        self.release = false;
        Ok(())
    }
}

impl std::ops::Deref for SlotLease<'_> {
    type Target = [bf16];

    fn deref(&self) -> &[bf16] {
        self.values()
    }
}

impl Drop for SlotLease<'_> {
    fn drop(&mut self) {
        if self.release {
            self.reader.ring[self.slot].state.set(RingState::Free);
        }
    }
}

impl AlignedSlot {
    fn new(bytes: usize, alignment: usize) -> Result<Self> {
        Ok(Self::from_bytes(AlignedBytes::new(bytes, alignment)?))
    }

    fn from_bytes(bytes: AlignedBytes) -> Self {
        Self {
            bytes,
            state: Cell::new(RingState::Free),
            residues: UnsafeCell::new(Vec::new()),
            packed_view: UnsafeCell::new(Vec::new()),
            staging: Cell::new(None),
        }
    }
}

/// `alignment` is a power of two and at least [`RING_ALIGN`].
fn require_direct_alignment(alignment: u64) -> Result<()> {
    ensure!(
        alignment.is_power_of_two() && alignment >= RING_ALIGN as u64,
        "invalid direct IO alignment {alignment}"
    );
    Ok(())
}

fn layout_slices(layout: &ExpertLayout) -> Vec<(u64, u64)> {
    let six = |gate: &std::ops::Range<u64>,
               up: &std::ops::Range<u64>,
               down: &std::ops::Range<u64>,
               gate_scale: &std::ops::Range<u64>,
               up_scale: &std::ops::Range<u64>,
               down_scale: &std::ops::Range<u64>| {
        [gate, up, down, gate_scale, up_scale, down_scale]
            .into_iter()
            .map(|range| (range.start, range.end - range.start))
            .collect()
    };
    match layout {
        ExpertLayout::Bf16Fused {
            slot_bytes,
            gate_up_bytes,
        } => vec![
            (0, *gate_up_bytes),
            (*gate_up_bytes, slot_bytes - gate_up_bytes),
        ],
        ExpertLayout::Bf16Separate { matrix_bytes, .. } => {
            vec![
                (0, *matrix_bytes),
                (*matrix_bytes, *matrix_bytes),
                (matrix_bytes * 2, *matrix_bytes),
            ]
        }
        ExpertLayout::Fp8W8a16(slot) | ExpertLayout::Fp8W8a16Block(slot, _) => six(
            &slot.gate,
            &slot.up,
            &slot.down,
            &slot.gate_scale,
            &slot.up_scale,
            &slot.down_scale,
        ),
        ExpertLayout::Fp4E2m1Block(slot, _) => six(
            &slot.gate,
            &slot.up,
            &slot.down,
            &slot.gate_scale,
            &slot.up_scale,
            &slot.down_scale,
        ),
    }
}

fn coalesce(places: &[Place], residues: &[u32]) -> Result<Vec<(usize, usize, usize)>> {
    ensure!(
        residues.len() == places.len(),
        "disk residues {} do not cover {} slices",
        residues.len(),
        places.len()
    );
    let mut out = Vec::with_capacity(places.len());
    for (place, &residue) in places.iter().zip(residues) {
        let src = DiskReader::slice_offset(*place, residue);
        let len = place.len as usize;
        let packed = place.packed as usize;
        if let Some((prev_src, prev_len, prev_packed)) = out.last_mut()
            && *prev_src + *prev_len == src
            && *prev_packed + *prev_len == packed
        {
            *prev_len += len;
            continue;
        }
        out.push((src, len, packed));
    }
    Ok(out)
}

fn plan_slot(layout: &ExpertLayout, alignment: u64) -> Result<SlotPlan> {
    ensure!(
        alignment.is_power_of_two() && alignment >= RING_ALIGN as u64,
        "invalid direct IO alignment {alignment}"
    );
    let align = usize::try_from(alignment)?;
    let slices = layout_slices(layout);
    ensure!(!slices.is_empty(), "native slot has no slices");
    let mut windowed = vec![false; slices.len()];
    for (index, &(_, len)) in slices.iter().enumerate() {
        let len = usize::try_from(len).context("native slice exceeds usize")?;
        ensure!(len > 0, "native slice is empty");
        windowed[index] = len.is_multiple_of(align);
    }
    let mut ring_of = vec![0u32; slices.len()];
    let mut cursor = 0usize;
    if windowed.iter().any(|&flag| flag) {
        for (index, &is_window) in windowed.iter().enumerate() {
            if !is_window {
                continue;
            }
            let len = usize::try_from(slices[index].1).context("native slice exceeds usize")?;
            ring_of[index] = u32::try_from(cursor).context("ring offset exceeds u32")?;
            cursor = cursor
                .checked_add(len + align)
                .context("native ring extent overflow")?;
        }
        for (index, &is_window) in windowed.iter().enumerate() {
            if is_window {
                continue;
            }
            let len = usize::try_from(slices[index].1).context("native slice exceeds usize")?;
            ring_of[index] = u32::try_from(cursor).context("ring offset exceeds u32")?;
            cursor = cursor
                .checked_add(len)
                .context("native ring extent overflow")?;
        }
    } else {
        let mut end = 0u64;
        for (index, &(packed, len)) in slices.iter().enumerate() {
            ring_of[index] = u32::try_from(packed).context("packed offset exceeds u32")?;
            end = end.max(
                packed
                    .checked_add(len)
                    .context("packed slice end overflow")?,
            );
        }
        cursor = usize::try_from(end).context("packed slot exceeds usize")?;
    }
    let places = slices
        .iter()
        .enumerate()
        .map(|(index, &(_, len))| {
            Ok(Place {
                ring: ring_of[index],
                len: u32::try_from(len).context("native slice exceeds u32")?,
                packed: u32::try_from(slices[index].0).context("packed offset exceeds u32")?,
                windowed: windowed[index],
            })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(cursor > 0, "native ring is empty");
    Ok(SlotPlan {
        scan: None,
        places,
        ring_bytes: cursor,
        alignment,
    })
}

/// One planned aligned read: a file span and the request range that lands inside it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ReadSpan {
    pub(crate) begin: u64,
    pub(crate) end: u64,
    pub(crate) first: usize,
    pub(crate) last: usize,
}

/// Merges `(offset, len)` requests into aligned reads: sorted, merged while the next request falls
/// inside the span already planned, capped at `cap`, tail clamped to `file_len`. Shared by the
/// expert ring and the Engram row reader.
pub(crate) fn plan_spans(
    requests: &[(u64, u64)],
    alignment: u64,
    file_len: u64,
    cap: u64,
) -> Result<Vec<ReadSpan>> {
    ensure!(
        alignment.is_power_of_two() && alignment > 0,
        "span alignment {alignment} is not a power of two"
    );
    let mut reordered;
    let ordered = if requests.is_sorted() {
        requests
    } else {
        reordered = requests.to_vec();
        reordered.sort_unstable();
        &reordered
    };
    let mut spans: Vec<ReadSpan> = Vec::new();
    for (index, &(offset, len)) in ordered.iter().enumerate() {
        ensure!(len > 0, "zero-length span request at {offset}");
        let finish = offset
            .checked_add(len)
            .context("span request end overflow")?;
        ensure!(
            finish <= file_len,
            "span request {offset}+{len} exceeds file length {file_len}"
        );
        // The final aligned byte is representable even when its exclusive end exceeds u64.
        let last_byte = (finish - 1) | (alignment - 1);
        if let Some(span) = spans.last_mut()
            && finish <= span.end
            && last_byte - span.begin < cap
        {
            span.last = index + 1;
            continue;
        }
        spans.push(ReadSpan {
            begin: offset & !(alignment - 1),
            end: last_byte.saturating_add(1).min(file_len),
            first: index,
            last: index + 1,
        });
    }
    Ok(spans)
}

fn filesystem_alignment(file: &File) -> Result<u64> {
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: the file descriptor is open and stat is writable.
    let rc = unsafe { libc::fstatvfs(file.as_raw_fd(), &mut stat) };
    ensure!(rc == 0, "fstatvfs: {}", std::io::Error::last_os_error());
    // SAFETY: sysconf takes no pointer arguments.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    ensure!(
        page > 0 && stat.f_frsize > 0,
        "invalid direct IO page/filesystem block size"
    );
    let page = u64::try_from(page)?;
    let block = stat.f_frsize;
    let (mut a, mut b) = (page, block);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let alignment = (page / a)
        .checked_mul(block)
        .context("direct IO alignment overflow")?;
    require_direct_alignment(alignment)?;
    Ok(alignment)
}

/// Alignment `DiskReader::open` will require of the shards under `path`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn directory_alignment(path: &Path) -> Result<u64> {
    let file = File::open(path)
        .with_context(|| format!("open {} for direct alignment", path.display()))?;
    filesystem_alignment(&file)
}

/// Outstanding `read_at` calls for one layer. The depth is `top_k`.
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) fn disk_read_depth(path: &Path, top_k: u32) -> Result<u32> {
    ensure!(top_k >= 1, "disk read depth has top_k 0");
    File::open(path).with_context(|| format!("open {} for disk read depth", path.display()))?;
    Ok(top_k)
}

pub(crate) fn ring_slot_bytes(layout: &ExpertLayout, alignment: u64) -> Result<u64> {
    u64::try_from(plan_slot(layout, alignment)?.ring_bytes).context("ring slot bytes exceed u64")
}

/// Shared shard reader; direct mode uses filesystem-derived aligned IO.
pub(crate) struct SpanReader {
    file: File,
    pub(crate) alignment: u64,
    len: u64,
    direct: bool,
}

impl SpanReader {
    pub(crate) fn open(path: &Path, direct: bool) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(if direct {
                libc::O_DIRECT | libc::O_CLOEXEC
            } else {
                libc::O_CLOEXEC
            })
            .open(path)
            .with_context(|| format!("open native shard {} direct={direct}", path.display()))?;
        let len = file.metadata().context("stat native shard")?.len();
        let alignment = if direct {
            filesystem_alignment(&file)?
        } else {
            RING_ALIGN as u64
        };
        Ok(Self {
            file,
            alignment,
            len,
            direct,
        })
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn file_len(&self) -> u64 {
        self.len
    }

    pub(crate) fn plan(&self, requests: &[(u64, u64)], chunk: u64) -> Result<Vec<ReadSpan>> {
        plan_spans(
            requests,
            self.alignment,
            self.len,
            chunk.max(self.alignment),
        )
    }

    pub(crate) fn read_span<'a>(
        &self,
        span: &ReadSpan,
        chunk: u64,
        staging: &'a mut AlignedBytes,
    ) -> Result<&'a [u8]> {
        ensure!(
            chunk > 0 && span.begin < span.end && span.end <= self.len,
            "invalid prepared native span"
        );
        ensure!(
            !self.direct
                || (chunk.is_multiple_of(self.alignment)
                    && span.begin.is_multiple_of(self.alignment)),
            "misaligned prepared native span"
        );
        let width = usize::try_from(span.end - span.begin)?;
        let allocated = if self.direct {
            u64::try_from(width)?
                .checked_add(self.alignment - 1)
                .context("direct span overflow")?
                & !(self.alignment - 1)
        } else {
            u64::try_from(width)?
        };
        ensure!(
            allocated <= staging.len() as u64,
            "native span {allocated} exceeds staging {}",
            staging.len()
        );
        ensure!(
            !self.direct || (staging.as_ptr() as usize as u64).is_multiple_of(self.alignment),
            "native direct buffer is misaligned"
        );
        let mut written = 0usize;
        while written < width {
            let logical = usize::try_from(chunk)?.min(width - written);
            let requested = if self.direct {
                logical.div_ceil(self.alignment as usize) * self.alignment as usize
            } else {
                logical
            };
            let at = span.begin + written as u64;
            let buffer = &mut staging.as_mut()[written..written + requested];
            if self.direct {
                let got = self
                    .file
                    .read_at(buffer, at)
                    .with_context(|| format!("direct read {at}+{requested}"))?;
                ensure!(
                    got == logical,
                    "short native direct read at {at}: got {got}, expected {logical}"
                );
            } else {
                self.file
                    .read_exact_at(buffer, at)
                    .with_context(|| format!("native read {at}+{requested}"))?;
            }
            written += logical;
        }
        Ok(&staging.as_mut()[..width])
    }

    /// Direct read of `[begin, begin+width)` into `dest`. `dest` holds the next multiple of the
    /// alignment. A short read is accepted when `got == width`.
    pub(crate) fn read_direct(&self, begin: u64, width: u64, dest: &mut [u8]) -> Result<()> {
        ensure!(self.direct, "buffered reader issued a direct window");
        let align = self.alignment;
        ensure!(
            width > 0 && begin.checked_add(width).is_some_and(|end| end <= self.len),
            "direct window {begin}+{width} outside {}",
            self.len
        );
        ensure!(
            begin.is_multiple_of(align),
            "misaligned direct window at {begin}"
        );
        let requested = width.div_ceil(align) * align;
        ensure!(
            dest.len() as u64 >= requested,
            "direct window buffer holds {} of {requested}",
            dest.len()
        );
        ensure!(
            (dest.as_ptr() as usize).is_multiple_of(align as usize),
            "direct window buffer is misaligned"
        );
        let mut written = 0u64;
        while written < width {
            let logical = width - written;
            let count = logical.div_ceil(align) * align;
            let at = begin + written;
            let buffer = &mut dest[written as usize..(written + count) as usize];
            let got = self
                .file
                .read_at(buffer, at)
                .with_context(|| format!("direct read {at}+{count}"))?;
            if got == logical as usize {
                break;
            }
            ensure!(
                got > 0 && (got as u64).is_multiple_of(align) && (got as u64) < logical,
                "short native direct read at {at}: got {got}, expected {logical}"
            );
            written += got as u64;
        }
        Ok(())
    }

    /// Reads the file window that holds `[start, start+len)` through `staging`, which is
    /// replaced when smaller than the aligned read, and returns the `len`
    /// bytes at `start`. The window begins at the alignment below `start`, ends at the next
    /// alignment or at the end of the file, and is read with [`Self::read_direct`].
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn read_window<'a>(
        &self,
        start: u64,
        len: usize,
        staging: &'a mut AlignedBytes,
    ) -> Result<&'a [u8]> {
        let align = self.alignment as usize;
        let head = usize::try_from(start % self.alignment)
            .context("window head exceeds the address space")?;
        let begin = start - head as u64;
        let width = len
            .checked_add(head)
            .and_then(|bytes| bytes.checked_add(align - 1))
            .context("window width overflow")?
            & !(align - 1);
        let rest = usize::try_from(
            self.len
                .checked_sub(begin)
                .context("window begins past the end of the file")?,
        )?;
        if staging.len() < width {
            *staging = AlignedBytes::new(width, align)?;
        }
        let width = width.min(rest).max(len + head);
        let span = staging.as_mut();
        self.read_direct(begin, width as u64, span)?;
        Ok(&span[head..head + len])
    }

    /// The callback receives the original request index and its complete native bytes.
    pub(crate) fn read_spans(
        &self,
        requests: &[(u64, u64)],
        chunk_bytes: u64,
        staging: &mut AlignedBytes,
        mut consume: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<usize> {
        ensure!(chunk_bytes > 0, "native read chunk is zero");
        let chunk = if self.direct {
            chunk_bytes
                .checked_add(self.alignment - 1)
                .context("direct chunk overflow")?
                & !(self.alignment - 1)
        } else {
            chunk_bytes
        };
        let mut order: Vec<usize> = (0..requests.len()).collect();
        order.sort_unstable_by_key(|&i| requests[i]);
        let sorted: Vec<_> = order.iter().map(|&i| requests[i]).collect();
        let spans = self.plan(&sorted, chunk)?;
        for span in &spans {
            let bytes = self.read_span(span, chunk, staging)?;
            let width = bytes.len();
            for index in span.first..span.last {
                let (offset, len) = sorted[index];
                let from = usize::try_from(offset - span.begin)?;
                let end = from
                    .checked_add(usize::try_from(len)?)
                    .context("native slice overflow")?;
                ensure!(end <= width, "native request exceeds its span");
                consume(order[index], &bytes[from..end])?;
            }
        }
        Ok(spans.len())
    }
}

struct FillJob {
    id: usize,
    layer: u32,
    expert: u32,
    slot: *const AlignedSlot,
    plan: *const SlotPlan,
    parts: Vec<(u64, NativeRange)>,
    target: Option<(*mut bf16, usize)>,
    #[cfg(test)]
    tracked: bool,
    #[cfg(all(test, feature = "cuda"))]
    census: bool,
}

// SAFETY: `slot`, `plan`, and any `target` slice stay valid and unaliased until this job's reply
// is received or the pool joins. Both the ring allocation and plan have stable addresses.
unsafe impl Send for FillJob {}

enum ReadCmd {
    Fill(FillJob),
    #[cfg(feature = "cuda")]
    Layer(Box<dyn FnOnce() + Send>),
    Stop,
}

struct Done {
    id: usize,
    result: Result<()>,
    #[cfg(all(test, feature = "cuda"))]
    reads: Vec<serde_json::Value>,
}

/// `open` starts one thread per ring slot. The thread blocks in `read_at` into that slot.
/// `read_experts` submits the layer's routed experts, at most one per slot, and waits for every read.
/// A read error or a short read returns the first failure in submission order and names the layer, expert, and slice.
struct ReadPool {
    txs: Vec<mpsc::SyncSender<ReadCmd>>,
    done: mpsc::Receiver<Done>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ReadPool {
    fn empty() -> Self {
        let (_tx, done) = mpsc::channel();
        Self {
            txs: Vec::new(),
            done,
            threads: Vec::new(),
        }
    }

    fn start(
        shards: Arc<BTreeMap<String, SpanReader>>,
        threads: usize,
        queue: usize,
    ) -> Result<Self> {
        let (done_tx, done) = mpsc::channel();
        let mut txs: Vec<mpsc::SyncSender<ReadCmd>> = Vec::with_capacity(threads);
        let mut handles: Vec<std::thread::JoinHandle<()>> = Vec::with_capacity(threads);
        for _ in 0..threads {
            let (tx, rx) = mpsc::sync_channel(queue);
            let shards = Arc::clone(&shards);
            let done_tx = done_tx.clone();
            let handle = match std::thread::Builder::new()
                .name("expert-disk-read".into())
                .spawn(move || reader_loop(shards, rx, done_tx))
            {
                Ok(handle) => handle,
                Err(error) => {
                    for tx in &txs {
                        let _ = tx.send(ReadCmd::Stop);
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(error).context("start expert disk reader");
                }
            };
            txs.push(tx);
            handles.push(handle);
        }
        drop(done_tx);
        Ok(Self {
            txs,
            done,
            threads: handles,
        })
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        for tx in &self.txs {
            let _ = tx.send(ReadCmd::Stop);
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn reader_loop(
    shards: Arc<BTreeMap<String, SpanReader>>,
    rx: mpsc::Receiver<ReadCmd>,
    done: mpsc::Sender<Done>,
) {
    while let Ok(job) = rx.recv() {
        match job {
            ReadCmd::Stop => break,
            #[cfg(feature = "cuda")]
            ReadCmd::Layer(read) => read(),
            ReadCmd::Fill(fill) => {
                #[cfg(all(test, feature = "cuda"))]
                READ_CENSUS.with(|records| {
                    *records.borrow_mut() = fill.census.then(Vec::new);
                });
                #[cfg(test)]
                if fill.tracked {
                    flight::enter();
                }
                let result = fill_job(&shards, &fill);
                #[cfg(all(test, feature = "cuda"))]
                let reads = READ_CENSUS
                    .with(|records| records.borrow_mut().take())
                    .unwrap_or_default();
                #[cfg(test)]
                if fill.tracked {
                    flight::leave();
                }
                if done
                    .send(Done {
                        id: fill.id,
                        result,
                        #[cfg(all(test, feature = "cuda"))]
                        reads,
                    })
                    .is_err()
                {
                    break;
                }
            }
        }
    }
}

fn fill_job(shards: &BTreeMap<String, SpanReader>, fill: &FillJob) -> Result<()> {
    // SAFETY: the owner waits for this reply before moving the reader or writing this slot.
    let slot = unsafe { &*fill.slot };
    let plan = unsafe { &*fill.plan };
    let parts: Vec<(u64, &NativeRange)> = fill
        .parts
        .iter()
        .map(|(packed, native)| (*packed, native))
        .collect();
    fill_slot(shards, plan, slot, &parts, fill.layer, fill.expert)?;
    if let Some((dst_ptr, dst_len)) = fill.target {
        // SAFETY: `WriteClaim` owns this exclusive slice until the owner receives this job's reply.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len) };
        copy_slot_logical(slot, Some(plan), dst_len, dst)?;
    }
    Ok(())
}

fn copy_slot_logical(
    ring: &AlignedSlot,
    plan: Option<&SlotPlan>,
    per_expert: usize,
    dst: &mut [bf16],
) -> Result<()> {
    ensure!(
        dst.len() == per_expert,
        "logical copy holds {} elements for {}",
        dst.len(),
        per_expert
    );
    let nbytes = per_expert * std::mem::size_of::<bf16>();
    // SAFETY: `dst` is `nbytes` initialized bytes and is exclusive for this call.
    let dst_bytes =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<u8>(), nbytes) };
    let Some(plan) = plan else {
        // SAFETY: a dense slot's prefix is the packed slot.
        let src = unsafe { std::slice::from_raw_parts(ring.bytes.as_ptr(), nbytes) };
        dst_bytes.copy_from_slice(src);
        return Ok(());
    };
    // SAFETY: the caller owns the filled slot exclusively.
    let residues = unsafe { &*ring.residues.get() };
    ensure!(
        residues.len() == plan.places.len(),
        "disk residues incomplete"
    );
    let needs = plan
        .places
        .iter()
        .any(|place| place.windowed || place.ring != place.packed);
    if !needs {
        let src = unsafe { std::slice::from_raw_parts(ring.bytes.as_ptr(), nbytes) };
        dst_bytes.copy_from_slice(src);
        return Ok(());
    }
    let src = ring.bytes.as_ptr();
    let ring_len = ring.bytes.len();
    for (place, &residue) in plan.places.iter().zip(residues) {
        let from = place.ring as usize + if place.windowed { residue as usize } else { 0 };
        let start = place.packed as usize;
        let len = place.len as usize;
        ensure!(
            from + len <= ring_len && start + len <= nbytes,
            "logical slice outside the ring"
        );
        // SAFETY: the source window and the packed destination do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(from), dst_bytes.as_mut_ptr().add(start), len);
        }
    }
    Ok(())
}

#[cfg(test)]
mod flight;

/// Read-only disk tier over the native checkpoint shards with a bounded aligned ring.
pub struct DiskReader {
    // Drop joins all queued reads before freeing the slots and their plan.
    pool: ReadPool,
    /// Threads that take scan jobs and layer reads. The pool holds more threads only for its setup.
    #[cfg(any(test, feature = "cuda"))]
    depth: usize,
    shards: Arc<BTreeMap<String, SpanReader>>,
    per_expert: usize,
    ring: Vec<AlignedSlot>,
    next: Cell<usize>,
    staging: Cell<Option<AlignedBytes>>,
    plan: Option<Arc<SlotPlan>>,
}

// SAFETY: the ring holds a private allocation owned by this reader; moving the reader to one
// worker thread transfers that ownership.
unsafe impl Send for DiskReader {}

/// Visits one expert's native ranges in the single documented in-slot order.
fn visit_slices(
    range: &ExpertRange,
    visit: &mut impl FnMut(&NativeRange) -> Result<()>,
) -> Result<()> {
    match range {
        ExpertRange::Bf16 { gate_up, down } => {
            visit(gate_up)?;
            visit(down)?;
        }
        ExpertRange::Bf16Separate { gate, up, down } => {
            visit(gate)?;
            visit(up)?;
            visit(down)?;
        }
        ExpertRange::Fp8 {
            gate,
            up,
            down,
            gate_scale,
            up_scale,
            down_scale,
        } => {
            for native in [gate, up, down, gate_scale, up_scale, down_scale] {
                visit(native)?;
            }
        }
        ExpertRange::E2m1 {
            gate,
            up,
            down,
            gate_scale,
            up_scale,
            down_scale,
        } => {
            for native in [gate, up, down, gate_scale, up_scale, down_scale] {
                visit(native)?;
            }
        }
    }
    Ok(())
}

fn owned_parts(
    catalogue: &ExpertCatalogue,
    layer: u32,
    expert: u32,
) -> Result<Vec<(u64, NativeRange)>> {
    let range = catalogue.range(layer, expert)?;
    let layout = catalogue.layout();
    let mut parts = Vec::new();
    match (layout, range) {
        (ExpertLayout::Bf16Fused { gate_up_bytes, .. }, ExpertRange::Bf16 { gate_up, down }) => {
            parts.push((0, gate_up.clone()));
            parts.push((*gate_up_bytes, down.clone()));
        }
        (
            ExpertLayout::Bf16Separate { matrix_bytes, .. },
            ExpertRange::Bf16Separate { gate, up, down },
        ) => {
            parts.push((0, gate.clone()));
            parts.push((*matrix_bytes, up.clone()));
            parts.push((*matrix_bytes * 2, down.clone()));
        }
        (
            ExpertLayout::Fp8W8a16(slot) | ExpertLayout::Fp8W8a16Block(slot, _),
            ExpertRange::Fp8 {
                gate,
                up,
                down,
                gate_scale,
                up_scale,
                down_scale,
            },
        ) => {
            parts.push((slot.gate.start, gate.clone()));
            parts.push((slot.up.start, up.clone()));
            parts.push((slot.down.start, down.clone()));
            parts.push((slot.gate_scale.start, gate_scale.clone()));
            parts.push((slot.up_scale.start, up_scale.clone()));
            parts.push((slot.down_scale.start, down_scale.clone()));
        }
        (
            ExpertLayout::Fp4E2m1Block(slot, _),
            ExpertRange::E2m1 {
                gate,
                up,
                down,
                gate_scale,
                up_scale,
                down_scale,
            },
        ) => {
            parts.push((slot.gate.start, gate.clone()));
            parts.push((slot.up.start, up.clone()));
            parts.push((slot.down.start, down.clone()));
            parts.push((slot.gate_scale.start, gate_scale.clone()));
            parts.push((slot.up_scale.start, up_scale.clone()));
            parts.push((slot.down_scale.start, down_scale.clone()));
        }
        _ => bail!("expert range does not match the catalogue layout"),
    }
    Ok(parts)
}

fn fill_slot(
    shards: &BTreeMap<String, SpanReader>,
    plan: &SlotPlan,
    slot: &AlignedSlot,
    parts: &[(u64, &NativeRange)],
    layer: u32,
    expert: u32,
) -> Result<()> {
    let alignment = plan.alignment;
    let places = &plan.places;
    ensure!(
        parts.len() == places.len(),
        "native plan covers {} slices, read has {}",
        places.len(),
        parts.len()
    );
    // SAFETY: this fill owns the slot until it returns.
    unsafe {
        (*slot.residues.get()).clear();
        (*slot.packed_view.get()).clear();
    }
    let ring_len = slot.bytes.len();
    let ring_ptr = slot.bytes.as_ptr() as *mut u8;
    let mut residues = Vec::with_capacity(places.len());
    let mut staging = slot.staging.take();
    let outcome = (|| -> Result<()> {
        for (index, (place, &(packed, native))) in places.iter().zip(parts).enumerate() {
            (|| -> Result<()> {
                ensure!(
                    packed == u64::from(place.packed) && native.len == u64::from(place.len),
                    "native slice does not match the slot plan"
                );
                let shard = shards
                    .get(native.shard.as_ref())
                    .with_context(|| format!("disk shard {} not open", native.shard))?;
                ensure!(
                    shard.direct && shard.alignment == alignment,
                    "native shard {} is not the planned direct alignment",
                    native.shard
                );
                if place.windowed {
                    let residue = native.offset % alignment;
                    let begin = native.offset - residue;
                    let raw_end = begin
                        .checked_add(native.len)
                        .and_then(|end| end.checked_add(alignment))
                        .context("window end overflow")?;
                    let end = raw_end.min(shard.len);
                    let width = end - begin;
                    let logical_end = native
                        .offset
                        .checked_add(native.len)
                        .context("window logical end overflow")?;
                    ensure!(
                        logical_end <= end,
                        "windowed slice {}+{} outside {begin}..{end}",
                        native.offset,
                        native.len
                    );
                    let dest = place.ring as usize;
                    let requested = usize::try_from(width.div_ceil(alignment) * alignment)?;
                    ensure!(dest + requested <= ring_len, "window exceeds the ring");
                    // SAFETY: the window is inside this slot's allocation and is not aliased.
                    let buffer =
                        unsafe { std::slice::from_raw_parts_mut(ring_ptr.add(dest), requested) };
                    if let Some((chunk, half)) = plan.scan {
                        let mut at = 0;
                        while at < requested {
                            let left = requested - at;
                            let n = if left.saturating_sub(chunk) <= alignment as usize {
                                left
                            } else {
                                chunk
                            };
                            shard.read_direct(
                                begin + at as u64,
                                (width - at as u64).min(n as u64),
                                &mut buffer[at..at + n],
                            )?;
                            at += n;
                        }
                        if half {
                            let name = format!(
                                "layer {layer} expert batch {expert} {}",
                                if index == 0 { "W_gate_up" } else { "W_down" }
                            );
                            crate::format::tensors::bf16_weight_to_fp16(
                                &name,
                                &mut buffer[residue as usize..][..native.len as usize],
                                false,
                            )?;
                        }
                    } else {
                        shard.read_direct(begin, width, buffer)?;
                    }
                    #[cfg(all(test, feature = "cuda"))]
                    READ_CENSUS.with(|records| {
                        if let Some(records) = records.borrow_mut().as_mut() {
                            records.push(serde_json::json!({
                                "layer": layer, "expert": expert,
                                "shard": native.shard.as_ref(), "direct": true,
                                "logical_bytes": native.len, "span_bytes": width,
                                "requested_bytes": requested, "spans": [[begin, end]],
                                "requests": [[native.offset, native.len]], "chunk_bytes": requested,
                            }));
                        }
                    });
                    residues.push(u32::try_from(residue).context("window residue exceeds u32")?);
                } else {
                    let begin = native.offset & !(alignment - 1);
                    let logical_end = native
                        .offset
                        .checked_add(native.len)
                        .context("staged slice end overflow")?;
                    let aligned_end = logical_end.div_ceil(alignment) * alignment;
                    let end = aligned_end.min(shard.len);
                    ensure!(logical_end <= end, "staged slice extends past the shard");
                    let span = ReadSpan {
                        begin,
                        end,
                        first: 0,
                        last: 1,
                    };
                    let need =
                        DiskReader::aligned_staging_bytes(native.offset, native.len, alignment)?;
                    let align_usize = usize::try_from(alignment)?;
                    if staging.as_ref().is_none_or(|buffer| {
                        buffer.len() < need || buffer.alignment() < align_usize
                    }) {
                        drop(staging.take());
                        staging = Some(AlignedBytes::new(need, align_usize)?);
                    }
                    let bytes = shard.read_span(
                        &span,
                        alignment,
                        staging.as_mut().context("native staging missing")?,
                    )?;
                    #[cfg(all(test, feature = "cuda"))]
                    READ_CENSUS.with(|records| {
                        if let Some(records) = records.borrow_mut().as_mut() {
                            records.push(serde_json::json!({
                                "layer": layer, "expert": expert,
                                "shard": native.shard.as_ref(), "direct": true,
                                "logical_bytes": native.len, "span_bytes": end - begin,
                                "requested_bytes": (end - begin).div_ceil(alignment) * alignment,
                                "spans": [[begin, end]], "requests": [[native.offset, native.len]],
                                "chunk_bytes": alignment,
                            }));
                        }
                    });
                    let from = usize::try_from(native.offset - begin)?;
                    let len = usize::try_from(native.len)?;
                    ensure!(from + len <= bytes.len(), "staged slice exceeds its span");
                    let dest = place.ring as usize;
                    ensure!(dest + len <= ring_len, "staged slice exceeds the ring");
                    // SAFETY: the staging allocation and the ring allocation do not overlap.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            bytes.as_ptr().add(from),
                            ring_ptr.add(dest),
                            len,
                        );
                    }
                    residues.push(0);
                }
                Ok(())
            })()
            .with_context(|| {
                format!(
                    "layer {layer} expert {expert} slice {index} shard {} offset {}",
                    native.shard, native.offset
                )
            })?;
        }
        Ok(())
    })();
    slot.staging.set(staging);
    outcome?;
    // SAFETY: the slot is not leased until the caller marks it filled.
    unsafe {
        *slot.residues.get() = residues;
    }
    Ok(())
}

impl DiskReader {
    pub fn open(catalogue: &ExpertCatalogue, model_dir: &Path, ring_slots: u32) -> Result<Self> {
        Self::open_native(
            catalogue,
            model_dir,
            ring_slots,
            ring_slots as usize,
            ring_slots as usize,
            None,
        )
    }

    /// `depth` threads take scan jobs and layer reads. The pool holds `setup` threads; its setup jobs use all of them.
    pub(crate) fn open_native(
        catalogue: &ExpertCatalogue,
        model_dir: &Path,
        ring_slots: u32,
        depth: usize,
        setup: usize,
        scan: Option<(usize, bool)>,
    ) -> Result<Self> {
        ensure!(
            ring_slots > 0 && depth > 0 && depth <= ring_slots as usize,
            "invalid disk ring slots={ring_slots} depth={depth}"
        );
        ensure!(
            setup >= depth,
            "disk reader setup holds {setup} threads for depth {depth}"
        );
        let geometry = catalogue.geometry();
        let slot_bytes = usize::try_from(catalogue.slot_bytes())?;
        let per_expert = slot_bytes / std::mem::size_of::<bf16>();
        let mut names = BTreeSet::new();
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                visit_slices(catalogue.range(layer, expert)?, &mut |native| {
                    names.insert(native.shard.clone());
                    Ok(())
                })?;
            }
        }
        let mut shards = BTreeMap::new();
        let mut lengths = BTreeMap::new();
        let mut alignment = None;
        for name in names {
            let file = SpanReader::open(&model_dir.join(name.as_ref()), true)?;
            if let Some(previous) = alignment {
                ensure!(
                    previous == file.alignment,
                    "native shard {name} alignment {} differs from {previous}",
                    file.alignment
                );
            } else {
                alignment = Some(file.alignment);
            }
            let length = file.len;
            shards.insert(name.to_string(), file);
            lengths.insert(name.to_string(), length);
        }
        let alignment = alignment.context("native catalogue has no shards")?;
        require_direct_alignment(alignment)?;
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                visit_slices(catalogue.range(layer, expert)?, &mut |native| {
                    let name = native.shard.as_ref();
                    let length = lengths
                        .get(name)
                        .copied()
                        .with_context(|| format!("disk shard {name} not open"))?;
                    let end = native
                        .offset
                        .checked_add(native.len)
                        .context("disk range end overflow")?;
                    ensure!(
                        end <= length,
                        "disk range {}..{end} of shard {name} exceeds {length} bytes",
                        native.offset
                    );
                    Ok(())
                })?;
            }
        }
        let mut plan = plan_slot(catalogue.layout(), alignment)?;
        if let Some((chunk, _)) = scan {
            ensure!(
                chunk > 0
                    && chunk.is_multiple_of(alignment as usize)
                    && plan.places.iter().all(|p| p.windowed),
                "expert scan needs aligned chunks and planes"
            );
            plan.scan = scan;
        }
        let ring_align = usize::try_from(alignment)?;
        let bytes = plan.ring_bytes;
        let shards = Arc::new(shards);
        let pool = ReadPool::start(
            Arc::clone(&shards),
            setup,
            (ring_slots as usize).div_ceil(depth),
        )?;
        let mut reader = Self {
            #[cfg(any(test, feature = "cuda"))]
            depth,
            shards,
            per_expert,
            ring: Vec::with_capacity(ring_slots as usize),
            next: Cell::new(0),
            staging: Cell::new(None),
            plan: Some(Arc::new(plan)),
            pool,
        };
        #[cfg(feature = "cuda")]
        if scan.is_some() {
            let jobs = (0..ring_slots)
                .map(|i| {
                    reader.enqueue_setup(i as usize, move || {
                        AlignedBytes::new_touched(bytes, ring_align).map(AlignedSlot::from_bytes)
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            for job in jobs {
                reader
                    .ring
                    .push(job.recv().context("ring allocator stopped")??);
            }
            return Ok(reader);
        }
        for _ in 0..ring_slots {
            reader.ring.push(AlignedSlot::new(bytes, ring_align)?);
        }
        Ok(reader)
    }

    pub fn open_ranges(
        layers: &[Vec<(u64, NativeRange)>],
        slot_bytes: usize,
        model_dir: &Path,
        ring_slots: u32,
    ) -> Result<Self> {
        ensure!(ring_slots > 0, "zero disk ring slots");
        ensure!(
            slot_bytes > 0 && slot_bytes.is_multiple_of(std::mem::size_of::<bf16>()),
            "invalid disk slot byte count {slot_bytes}"
        );
        let per_expert = slot_bytes / std::mem::size_of::<bf16>();
        let mut names = BTreeSet::new();
        for ranges in layers {
            for (_, native) in ranges {
                names.insert(native.shard.clone());
            }
        }
        let mut shards = BTreeMap::new();
        let mut lengths = BTreeMap::new();
        for name in names {
            let file = SpanReader::open(&model_dir.join(name.as_ref()), false)?;
            let length = file.len;
            shards.insert(name.to_string(), file);
            lengths.insert(name.to_string(), length);
        }
        for ranges in layers {
            for (offset, native) in ranges {
                let slot_end = offset
                    .checked_add(native.len)
                    .context("disk slot range end overflow")?;
                ensure!(
                    slot_end <= slot_bytes as u64,
                    "disk slot range {offset}..{slot_end} exceeds {slot_bytes} bytes"
                );
                let name = native.shard.as_ref();
                let length = lengths
                    .get(name)
                    .copied()
                    .with_context(|| format!("disk shard {name} not open"))?;
                let end = native
                    .offset
                    .checked_add(native.len)
                    .context("disk range end overflow")?;
                ensure!(
                    end <= length,
                    "disk range {}..{end} of shard {name} exceeds {length} bytes",
                    native.offset
                );
            }
        }
        let ring = (0..ring_slots)
            .map(|_| AlignedSlot::new(slot_bytes, RING_ALIGN))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            #[cfg(any(test, feature = "cuda"))]
            depth: 0,
            shards: Arc::new(shards),
            per_expert,
            ring,
            next: Cell::new(0),
            staging: Cell::new(None),
            plan: None,
            pool: ReadPool::empty(),
        })
    }

    #[cfg(test)]
    fn detached(shards: BTreeMap<String, SpanReader>) -> Self {
        Self {
            #[cfg(any(test, feature = "cuda"))]
            depth: 0,
            shards: Arc::new(shards),
            per_expert: 0,
            ring: Vec::new(),
            next: Cell::new(0),
            staging: Cell::new(None),
            plan: None,
            pool: ReadPool::empty(),
        }
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn ring_spans(&self) -> Vec<(u64, usize)> {
        self.ring
            .iter()
            .map(|slot| (slot.bytes.as_ptr() as u64, slot.bytes.len()))
            .collect()
    }

    pub(crate) fn aligned_staging_bytes(offset: u64, len: u64, alignment: u64) -> Result<usize> {
        ensure!(
            alignment.is_power_of_two() && alignment >= RING_ALIGN as u64,
            "invalid expert staging alignment {alignment}"
        );
        let bytes = (offset % alignment)
            .checked_add(len)
            .and_then(|n| n.checked_add(alignment - 1))
            .map(|n| n & !(alignment - 1))
            .context("expert staging extent overflow")?;
        usize::try_from(bytes).context("expert staging extent exceeds usize")
    }

    fn reset_view(&self, slot: usize) {
        // SAFETY: this thread owns the reader and the slot is not leased.
        unsafe {
            (*self.ring[slot].residues.get()).clear();
            (*self.ring[slot].packed_view.get()).clear();
        }
    }

    fn slice_offset(place: Place, residue: u32) -> usize {
        place.ring as usize + if place.windowed { residue as usize } else { 0 }
    }

    fn disk_slices(&self, slot: usize) -> Result<Vec<(usize, usize, usize)>> {
        let plan = self.plan.as_deref().context("disk slice plan missing")?;
        // SAFETY: the lease owns the slot. The residue vec is not mutated while the lease is held.
        let residues = unsafe { &*self.ring[slot].residues.get() };
        coalesce(&plan.places, residues)
    }

    fn copy_logical(&self, slot: usize, dst: &mut [bf16]) -> Result<()> {
        copy_slot_logical(&self.ring[slot], self.plan.as_deref(), self.per_expert, dst)
    }

    fn packed_bytes(&self, slot: usize) -> *const u8 {
        let nbytes = self.per_expert * std::mem::size_of::<bf16>();
        let ring = &self.ring[slot];
        let src = ring.bytes.as_ptr();
        // SAFETY: plan, residues and the packed view are distinct and owned by this thread.
        let plan = self.plan.as_deref().map(|plan| plan as *const SlotPlan);
        let residues_ptr = ring.residues.get();
        let view_ptr = ring.packed_view.get();
        unsafe {
            let Some(plan) = plan else {
                return src;
            };
            let plan = &*plan;
            let residues = &*residues_ptr;
            let needs = residues.len() == plan.places.len()
                && plan
                    .places
                    .iter()
                    .any(|place| place.windowed || place.ring != place.packed);
            if !needs {
                return src;
            }
            let view = &mut *view_ptr;
            if view.len() != nbytes {
                view.resize(nbytes, 0);
                for (place, &residue) in plan.places.iter().zip(residues.iter()) {
                    let from = Self::slice_offset(*place, residue);
                    std::ptr::copy_nonoverlapping(
                        src.add(from),
                        view.as_mut_ptr().add(place.packed as usize),
                        place.len as usize,
                    );
                }
            }
            view.as_ptr()
        }
    }

    fn read_planned(
        &self,
        parts: &[(u64, &NativeRange)],
        slot: usize,
        layer: u32,
        expert: u32,
    ) -> Result<()> {
        let plan = self.plan.as_deref().context("native slot plan missing")?;
        fill_slot(&self.shards, plan, &self.ring[slot], parts, layer, expert)
    }

    fn claim_free_slot(&self) -> Result<usize> {
        let slots = self.ring.len();
        let mut chosen = None;
        for step in 0..slots {
            let index = (self.next.get() + step) % slots;
            if self.ring[index].state.get() == RingState::Free {
                chosen = Some(index);
                break;
            }
        }
        let slot = chosen.with_context(|| format!("all {slots} disk ring slots are in use"))?;
        self.ring[slot].state.set(RingState::Filled);
        self.next.set((slot + 1) % slots);
        Ok(slot)
    }

    /// Reads one layer's native ranges into a free ring slot at their configured slot offsets.
    pub fn read_ranges(&self, ranges: &[(u64, NativeRange)], chunk_bytes: u64) -> Result<u32> {
        ensure!(chunk_bytes > 0, "disk read chunk is not positive");
        let slot = self.claim_free_slot()?;
        let filled = (|| -> Result<()> {
            self.reset_view(slot);
            let bytes = self.ring[slot].bytes.len();
            let ptr = self.ring[slot].bytes.as_ptr() as *mut u8;
            // SAFETY: the slot owns `bytes` writable bytes with the ring alignment.
            let buffer: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(ptr, bytes) };
            let parts: Vec<(u64, &NativeRange)> = ranges
                .iter()
                .map(|(offset, native)| (*offset, native))
                .collect();
            self.read_parts(&parts, buffer, chunk_bytes)?;
            Ok(())
        })();
        if let Err(error) = filled {
            self.ring[slot].state.set(RingState::Free);
            return Err(error);
        }
        u32::try_from(slot).context("disk ring slot exceeds u32")
    }

    /// The job runs on the thread that takes scan `sequence`.
    #[cfg(feature = "cuda")]
    pub(crate) fn enqueue_layer<T: Send + 'static>(
        &self,
        sequence: usize,
        read: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        self.send_layer(sequence % self.depth, read)
    }

    /// The job runs on the next thread of the whole pool in turn.
    #[cfg(feature = "cuda")]
    pub(crate) fn enqueue_setup<T: Send + 'static>(
        &self,
        sequence: usize,
        read: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        self.send_layer(sequence % self.pool.txs.len(), read)
    }

    #[cfg(feature = "cuda")]
    fn send_layer<T: Send + 'static>(
        &self,
        thread: usize,
        read: impl FnOnce() -> Result<T> + Send + 'static,
    ) -> Result<mpsc::Receiver<Result<T>>> {
        let (tx, rx) = mpsc::channel();
        let job = ReadCmd::Layer(Box::new(move || {
            let _ = tx.send(read());
        }));
        self.pool.txs[thread]
            .send(job)
            .map_err(|_| anyhow::anyhow!("layer reader stopped"))?;
        Ok(rx)
    }

    /// Each scan owns one outstanding job per claimed ring slot.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn enqueue(
        &self,
        catalogue: &ExpertCatalogue,
        layer: u32,
        expert: u32,
        sequence: usize,
    ) -> Result<u32> {
        let plan = self
            .plan
            .as_deref()
            .filter(|p| p.scan.is_some())
            .context("disk batch scan not configured")?;
        let parts = owned_parts(catalogue, layer, expert)?;
        let id = self.claim_free_slot()?;
        let slot = &self.ring[id];
        slot.state.set(RingState::Reading);
        // SAFETY: the ring allocation and Arc plan remain stable until pool join.
        let job = FillJob {
            id,
            layer,
            expert,
            slot,
            plan,
            parts,
            target: None,
            #[cfg(test)]
            tracked: false,
            #[cfg(all(test, feature = "cuda"))]
            census: false,
        };
        if self.pool.txs[sequence % self.depth]
            .send(ReadCmd::Fill(job))
            .is_err()
        {
            slot.state.set(RingState::Free);
            anyhow::bail!("disk scan stopped at layer {layer} batch {expert}");
        }
        Ok(id as u32)
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn await_read(&self, slot: u32) -> Result<()> {
        ensure!(
            self.plan.as_ref().is_some_and(|p| p.scan.is_some()),
            "disk scan not configured"
        );
        let target = self
            .ring
            .get(slot as usize)
            .context("scan slot out of range")?;
        while target.state.get() == RingState::Reading {
            let done = self.pool.done.recv().context("lost expert scan reply")?;
            self.ring[done.id].state.set(if done.result.is_ok() {
                RingState::Filled
            } else {
                RingState::Free
            });
            done.result?;
        }
        ensure!(
            target.state.get() == RingState::Filled,
            "scan slot {slot} not loaded"
        );
        Ok(())
    }

    /// Reads one expert's native ranges into a free ring slot in the layout's slot order.
    pub fn read_expert(
        &self,
        layer: u32,
        expert: u32,
        catalogue: &ExpertCatalogue,
        chunk_bytes: u64,
    ) -> Result<u32> {
        ensure!(chunk_bytes > 0, "disk read chunk is not positive");
        let slot = self.claim_free_slot()?;
        if let Err(error) = self.read_into(layer, expert, catalogue, slot, chunk_bytes) {
            self.ring[slot].state.set(RingState::Free);
            return Err(error);
        }
        u32::try_from(slot).context("disk ring slot exceeds u32")
    }

    fn read_into(
        &self,
        layer: u32,
        expert: u32,
        catalogue: &ExpertCatalogue,
        slot: usize,
        chunk_bytes: u64,
    ) -> Result<()> {
        self.reset_view(slot);
        #[cfg(all(test, feature = "cuda"))]
        let census_start = READ_CENSUS.with(|records| records.borrow().as_ref().map(Vec::len));
        let owned = owned_parts(catalogue, layer, expert)?;
        let parts: Vec<(u64, &NativeRange)> = owned
            .iter()
            .map(|(packed, native)| (*packed, native))
            .collect();
        if self.plan.is_some() {
            self.read_planned(&parts, slot, layer, expert)?;
        } else {
            let bytes = self.ring[slot].bytes.len();
            let ptr = self.ring[slot].bytes.as_ptr() as *mut u8;
            // SAFETY: the slot owns `bytes` writable bytes with the ring alignment.
            let buffer: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(ptr, bytes) };
            self.read_parts(&parts, buffer, chunk_bytes)?;
        }
        #[cfg(all(test, feature = "cuda"))]
        if let Some(start) = census_start {
            READ_CENSUS.with(|records| -> Result<()> {
                let mut records = records.borrow_mut();
                let records = records
                    .as_mut()
                    .context("file census ended during a disk read")?;
                for read in &mut records[start..] {
                    read["catalogue_experts"] = catalogue.geometry().experts.into();
                    read["layer"] = layer.into();
                    read["expert"] = expert.into();
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Reads `experts` of one layer into free ring slots and waits for every read.
    /// At most one expert is in flight per ring slot. Slot `i` is filled by pool thread `i`.
    pub fn read_experts(
        &self,
        layer: u32,
        experts: &[u32],
        catalogue: &ExpertCatalogue,
    ) -> Result<Vec<u32>> {
        ensure!(
            !experts.is_empty(),
            "layer {layer} disk read has no experts"
        );
        ensure!(
            experts.len() <= self.ring.len(),
            "layer {layer} has {} disk experts; the ring holds {}",
            experts.len(),
            self.ring.len()
        );
        ensure!(
            self.pool.txs.len() == self.ring.len()
                && self.plan.as_ref().is_none_or(|p| p.scan.is_none()),
            "disk reader pool holds {} threads for {} slots",
            self.pool.txs.len(),
            self.ring.len()
        );
        let mut assigned: Vec<(u32, usize)> = Vec::with_capacity(experts.len());
        for &expert in experts {
            let slot = match self.claim_free_slot() {
                Ok(slot) => slot,
                Err(error) => {
                    for &(_, slot) in &assigned {
                        self.ring[slot].state.set(RingState::Free);
                    }
                    return Err(error);
                }
            };
            assigned.push((expert, slot));
        }
        let filled = self.fill_assigned(layer, &assigned, catalogue);
        if let Err(error) = filled {
            for &(_, slot) in &assigned {
                self.discard_if_filled(slot);
            }
            return Err(error);
        }
        let mut slots = Vec::with_capacity(assigned.len());
        for &(_, slot) in &assigned {
            self.ring[slot].state.set(RingState::Filled);
            slots.push(u32::try_from(slot).context("disk ring slot exceeds u32")?);
        }
        Ok(slots)
    }

    fn fill_assigned(
        &self,
        layer: u32,
        assigned: &[(u32, usize)],
        catalogue: &ExpertCatalogue,
    ) -> Result<()> {
        for (i, &(_, slot)) in assigned.iter().enumerate() {
            ensure!(
                assigned[..i].iter().all(|&(_, other)| other != slot),
                "layer {layer} disk slot {slot} got two reads"
            );
        }
        #[cfg(test)]
        if flight::TRACK.get() && flight::serial() {
            for &(expert, slot) in assigned {
                flight::enter();
                let result = self.read_into(layer, expert, catalogue, slot, 1);
                flight::leave();
                result?;
            }
            return Ok(());
        }
        let plan = self.plan.as_deref().context("native slot plan missing")? as *const SlotPlan;
        let mut jobs = Vec::with_capacity(assigned.len());
        for (id, &(expert, slot)) in assigned.iter().enumerate() {
            jobs.push(FillJob {
                id,
                layer,
                expert,
                slot: &self.ring[slot] as *const AlignedSlot,
                plan,
                parts: owned_parts(catalogue, layer, expert)?,
                target: None,
                #[cfg(test)]
                tracked: flight::TRACK.get(),
                #[cfg(all(test, feature = "cuda"))]
                census: READ_CENSUS.with(|records| records.borrow().is_some()),
            });
        }
        for (sent, job) in jobs.into_iter().enumerate() {
            let index = assigned[job.id].1;
            if self.pool.txs[index].send(ReadCmd::Fill(job)).is_err() {
                for _ in 0..sent {
                    self.pool
                        .done
                        .recv()
                        .with_context(|| format!("layer {layer} disk reader dropped a reply"))?;
                }
                bail!("layer {layer} disk reader stopped");
            }
        }
        let mut first: Option<(usize, anyhow::Error)> = None;
        for _ in 0..assigned.len() {
            let done = self
                .pool
                .done
                .recv()
                .with_context(|| format!("layer {layer} disk reader dropped a reply"))?;
            #[cfg(all(test, feature = "cuda"))]
            READ_CENSUS.with(|records| -> Result<()> {
                if !done.reads.is_empty() {
                    let mut records = records.borrow_mut();
                    let records = records
                        .as_mut()
                        .context("file census ended before disk replies")?;
                    for mut read in done.reads {
                        read["catalogue_experts"] = catalogue.geometry().experts.into();
                        records.push(read);
                    }
                }
                Ok(())
            })?;
            if let Err(error) = done.result
                && first.as_ref().is_none_or(|(id, _)| done.id < *id)
            {
                first = Some((done.id, error));
            }
        }
        if let Some((_, error)) = first {
            return Err(error);
        }
        Ok(())
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn release_registered_ring(&mut self, mut released: impl FnMut(usize, u64) -> bool) {
        if self.plan.as_ref().is_some_and(|p| p.scan.is_some()) {
            drop(std::mem::replace(&mut self.pool, ReadPool::empty()));
        }
        for (index, slot) in std::mem::take(&mut self.ring).into_iter().enumerate() {
            if !released(index, slot.bytes.as_ptr() as u64) {
                // The driver may still read these registered pages until process teardown.
                std::mem::forget(slot.bytes);
            }
        }
    }

    #[cfg(any(test, feature = "cuda", feature = "rocm"))]
    pub(crate) fn slot_is_free(&self, slot: usize) -> bool {
        self.ring
            .get(slot)
            .is_some_and(|slot| slot.state.get() == RingState::Free)
    }

    /// Buffered single-request spans land directly in their slot slices; gathered and direct-IO
    /// spans use aligned staging and scatter in physical source order.
    fn read_parts(
        &self,
        parts: &[(u64, &NativeRange)],
        slot: &mut [u8],
        chunk_bytes: u64,
    ) -> Result<()> {
        ensure!(!parts.is_empty(), "expert read has no native ranges");
        ensure!(chunk_bytes > 0, "native read chunk is zero");
        for (offset, native) in parts {
            let end = offset
                .checked_add(native.len)
                .context("expert slice end overflow")?;
            ensure!(end <= slot.len() as u64, "expert range exceeds slot");
        }
        let mut by_shard: std::collections::BTreeMap<&str, Vec<usize>> =
            std::collections::BTreeMap::new();
        for (index, (_, native)) in parts.iter().enumerate() {
            by_shard
                .entry(native.shard.as_ref())
                .or_default()
                .push(index);
        }
        let mut staging = self.staging.take();
        let outcome = (|| -> Result<()> {
            for (shard_name, mut indexes) in by_shard {
                let shard = self
                    .shards
                    .get(shard_name)
                    .with_context(|| format!("disk shard {shard_name} not open"))?;
                indexes.sort_unstable_by_key(|&index| (parts[index].1.offset, parts[index].1.len));
                let requests: Vec<(u64, u64)> = indexes
                    .iter()
                    .map(|&index| (parts[index].1.offset, parts[index].1.len))
                    .collect();
                let chunk = if shard.direct {
                    chunk_bytes
                        .checked_add(shard.alignment - 1)
                        .context("direct chunk overflow")?
                        & !(shard.alignment - 1)
                } else {
                    chunk_bytes
                };
                let spans = shard.plan(&requests, chunk)?;
                #[cfg(all(test, feature = "cuda"))]
                let census_read = serde_json::json!({
                    "shard": shard_name, "direct": shard.direct,
                    "logical_bytes": requests.iter().map(|(_, len)| *len).sum::<u64>(),
                    "span_bytes": spans.iter().map(|span| span.end - span.begin).sum::<u64>(),
                    "requested_bytes": spans.iter().map(|span| {
                        let bytes = span.end - span.begin;
                        if shard.direct { bytes.div_ceil(shard.alignment) * shard.alignment } else { bytes }
                    }).sum::<u64>(),
                    "spans": spans.iter().map(|span| [span.begin, span.end]).collect::<Vec<_>>(),
                    "requests": requests,
                    "chunk_bytes": chunk,
                });
                let mut needed = 0;
                for span in &spans {
                    if shard.direct || span.last > span.first + 1 {
                        needed = needed.max(Self::aligned_staging_bytes(
                            span.begin,
                            span.end - span.begin,
                            shard.alignment,
                        )?);
                    }
                }
                let align = usize::try_from(shard.alignment)?;
                if needed > 0
                    && staging
                        .as_ref()
                        .is_none_or(|buffer| buffer.len() < needed || buffer.alignment() < align)
                {
                    drop(staging.take());
                    staging = Some(AlignedBytes::new(needed, align)?);
                }
                for span in spans {
                    if !shard.direct && span.last == span.first + 1 {
                        let index = indexes[span.first];
                        let (offset, native) = parts[index];
                        let start = usize::try_from(offset)?;
                        let end = start + usize::try_from(native.len)?;
                        let mut at = native.offset;
                        for bytes in slot[start..end].chunks_mut(usize::try_from(chunk)?) {
                            shard.file.read_exact_at(bytes, at).with_context(|| {
                                format!("native read {shard_name} {at}+{}", bytes.len())
                            })?;
                            at += bytes.len() as u64;
                        }
                    } else {
                        let bytes = shard.read_span(
                            &span,
                            chunk,
                            staging.as_mut().context("native staging missing")?,
                        )?;
                        for index in span.first..span.last {
                            let (offset, len) = requests[index];
                            let from = usize::try_from(offset - span.begin)?;
                            let end = from
                                .checked_add(usize::try_from(len)?)
                                .context("native slice overflow")?;
                            ensure!(end <= bytes.len(), "native request exceeds its span");
                            let start = usize::try_from(parts[indexes[index]].0)?;
                            slot[start..start + end - from].copy_from_slice(&bytes[from..end]);
                        }
                    }
                }
                #[cfg(all(test, feature = "cuda"))]
                READ_CENSUS.with(|records| {
                    if let Some(records) = records.borrow_mut().as_mut() {
                        records.push(census_read);
                    }
                });
            }
            Ok(())
        })();
        self.staging.set(staging);
        outcome
    }

    /// Lease over a filled ring slot; the guard holds the values until it drops or records the
    /// device copy event.
    pub fn values(&self, slot: u32) -> Result<SlotLease<'_>> {
        let index = usize::try_from(slot).context("disk ring slot exceeds usize")?;
        ensure!(
            index < self.ring.len(),
            "disk ring slot {slot} outside {}",
            self.ring.len()
        );
        ensure!(
            self.ring[index].state.get() == RingState::Filled,
            "disk ring slot {slot} is not filled"
        );
        self.ring[index].state.set(RingState::Guarded);
        Ok(SlotLease {
            reader: self,
            slot: index,
            release: true,
        })
    }

    pub(crate) fn discard_if_filled(&self, slot: usize) {
        let state = &self.ring[slot].state;
        if state.get() == RingState::Filled {
            state.set(RingState::Free);
        }
    }

    /// Discards unconsumed prefetched bytes.
    pub fn discard(&self, slot: u32) -> Result<()> {
        let index = usize::try_from(slot).context("disk ring slot exceeds usize")?;
        ensure!(
            index < self.ring.len() && self.ring[index].state.get() == RingState::Filled,
            "disk ring slot {slot} is not filled"
        );
        self.ring[index].state.set(RingState::Free);
        Ok(())
    }

    /// Returns a copied slot to the ring after its device copy event completed.
    pub fn reclaim(&self, slot: u32, event: u64) -> Result<()> {
        let index = usize::try_from(slot).context("disk ring slot exceeds usize")?;
        ensure!(
            index < self.ring.len()
                && self.ring[index].state.get() == (RingState::Copied { event }),
            "disk ring slot {slot} has no copy with event {event}"
        );
        self.ring[index].state.set(RingState::Free);
        Ok(())
    }

    pub(crate) fn fill_host_layer(
        &self,
        layer: u32,
        experts: &[u32],
        catalogue: &ExpertCatalogue,
        mut consume: impl FnMut(u32, SlotLease<'_>) -> Result<()>,
    ) -> Result<()> {
        let width = self.pool.txs.len();
        if width <= 1 {
            for &expert in experts {
                let slot = self.read_expert(layer, expert, catalogue, catalogue.slot_bytes())?;
                consume(expert, self.values(slot)?)?;
            }
            return Ok(());
        }
        for batch in experts.chunks(width) {
            let slots = self.read_experts(layer, batch, catalogue)?;
            for (i, (&expert, &slot)) in batch.iter().zip(&slots).enumerate() {
                if let Err(error) = self.values(slot).and_then(|lease| consume(expert, lease)) {
                    for &pending in &slots[i + 1..] {
                        self.discard(pending)?;
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    pub fn ring_slots(&self) -> u32 {
        u32::try_from(self.ring.len()).expect("ring slot count fits u32")
    }

    /// Starts a scoped parallel batch that fills claimed host blocks directly on `ReadPool` threads.
    #[cfg(any(test, feature = "cuda", feature = "rocm"))]
    pub(crate) fn begin_fills(&self, capacity: usize) -> Result<DiskFillBatch<'_>> {
        ensure!(
            self.plan.is_some(),
            "native slot plan missing for parallel disk fills"
        );
        ensure!(
            self.pool.txs.len() == self.ring.len()
                && self.plan.as_ref().is_none_or(|p| p.scan.is_none()),
            "disk reader pool holds {} threads for {} slots",
            self.pool.txs.len(),
            self.ring.len()
        );
        let mut claims = Vec::with_capacity(capacity);
        claims.resize_with(capacity, || None);
        Ok(DiskFillBatch {
            reader: self,
            claims,
            in_flight: 0,
            #[cfg(all(test, feature = "cuda"))]
            catalogue_experts: 0,
        })
    }
}

/// Scoped streaming fill batch; `Drop` drains every in-flight worker before releasing claims.
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) struct DiskFillBatch<'a> {
    reader: &'a DiskReader,
    claims: Vec<Option<(usize, crate::experts::arena::WriteClaim)>>,
    in_flight: usize,
    #[cfg(all(test, feature = "cuda"))]
    catalogue_experts: u32,
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
impl<'a> DiskFillBatch<'a> {
    pub(crate) fn has_capacity(&self) -> bool {
        self.in_flight < self.reader.ring.len()
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.in_flight
    }

    pub(crate) fn submit(
        &mut self,
        id: usize,
        layer: u32,
        expert: u32,
        catalogue: &ExpertCatalogue,
        mut claim: crate::experts::arena::WriteClaim,
    ) -> Result<()> {
        ensure!(
            id < self.claims.len() && self.claims[id].is_none(),
            "disk fill id {id} invalid or already active"
        );
        ensure!(
            self.in_flight < self.reader.ring.len(),
            "disk fill batch exceeds {} ring slots",
            self.reader.ring.len()
        );
        let slice = claim.slice()?;
        ensure!(
            slice.len() == self.reader.per_expert,
            "disk fill target holds {} elements for {}",
            slice.len(),
            self.reader.per_expert
        );
        let target = (slice.as_mut_ptr(), slice.len());
        let parts = owned_parts(catalogue, layer, expert)?;
        let plan = self
            .reader
            .plan
            .as_deref()
            .context("native slot plan missing")? as *const SlotPlan;
        let slot = self.reader.claim_free_slot()?;
        let job = FillJob {
            id,
            layer,
            expert,
            slot: &self.reader.ring[slot] as *const AlignedSlot,
            plan,
            parts,
            target: Some(target),
            #[cfg(test)]
            tracked: flight::TRACK.get(),
            #[cfg(all(test, feature = "cuda"))]
            census: READ_CENSUS.with(|records| records.borrow().is_some()),
        };
        #[cfg(all(test, feature = "cuda"))]
        {
            self.catalogue_experts = catalogue.geometry().experts;
        }
        if self.reader.pool.txs[slot].send(ReadCmd::Fill(job)).is_err() {
            self.reader.ring[slot].state.set(RingState::Free);
            bail!("layer {layer} disk reader stopped");
        }
        self.claims[id] = Some((slot, claim));
        self.in_flight += 1;
        Ok(())
    }

    pub(crate) fn next_done(
        &mut self,
    ) -> Result<Option<(usize, crate::experts::arena::WriteClaim, Result<()>)>> {
        if self.in_flight == 0 {
            return Ok(None);
        }
        let done = self
            .reader
            .pool
            .done
            .recv()
            .context("disk fill worker dropped a reply")?;
        #[cfg(all(test, feature = "cuda"))]
        READ_CENSUS.with(|records| -> Result<()> {
            if !done.reads.is_empty() {
                let mut records = records.borrow_mut();
                let records = records
                    .as_mut()
                    .context("file census ended before disk replies")?;
                for mut read in done.reads {
                    read["catalogue_experts"] = self.catalogue_experts.into();
                    records.push(read);
                }
            }
            Ok(())
        })?;
        let (slot, claim) = self
            .claims
            .get_mut(done.id)
            .and_then(Option::take)
            .with_context(|| format!("unexpected disk fill reply id {}", done.id))?;
        self.reader.ring[slot].state.set(RingState::Free);
        self.in_flight -= 1;
        Ok(Some((done.id, claim, done.result)))
    }
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
impl Drop for DiskFillBatch<'_> {
    fn drop(&mut self) {
        while self.in_flight > 0 {
            match self.reader.pool.done.recv() {
                Ok(done) => {
                    if let Some((slot, claim)) = self.claims.get_mut(done.id).and_then(Option::take)
                    {
                        self.reader.ring[slot].state.set(RingState::Free);
                        drop(claim);
                    }
                    self.in_flight -= 1;
                }
                Err(_) => {
                    for entry in &mut self.claims {
                        if let Some((slot, claim)) = entry.take() {
                            self.reader.ring[slot].state.set(RingState::Free);
                            drop(claim);
                        }
                    }
                    self.in_flight = 0;
                }
            }
        }
    }
}

struct Work {
    layer: u32,
    hidden: Vec<bf16>,
    routes: Vec<crate::experts::runtime::Route>,
    swiglu_rounding: crate::model_spec::SwigluRounding,
    swiglu_limit: f32,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
    form: crate::backend::cpu::expert_ffn::Form,
    output: Vec<bf16>,
}

struct Completed {
    work: Work,
    error: Option<String>,
}

struct Worker {
    input: Option<std::sync::mpsc::SyncSender<Work>>,
    output: std::sync::mpsc::Receiver<Completed>,
    handle: Option<std::thread::JoinHandle<()>>,
    work: Option<Work>,
}

/// Bounded native disk reads and CPU contributions, with one persistent reader per worker.
pub struct Job<'a> {
    pub layer: u32,
    pub hidden: &'a [bf16],
    pub rows: usize,
    pub routes: &'a [crate::experts::runtime::Route],
    pub form: crate::backend::cpu::expert_ffn::Form,
}

pub struct DiskExperts {
    geometry: crate::experts::catalogue::ExpertGeometry,
    max_rows: usize,
    max_routes: usize,
    running: bool,
    failed: bool,
    workers: Vec<Worker>,
}

impl DiskExperts {
    pub fn new(
        catalogue: std::sync::Arc<ExpertCatalogue>,
        directory: &Path,
        workers: u32,
        max_rows: u32,
    ) -> Result<Self> {
        Self::new_with_swiglu_rounding(
            catalogue,
            directory,
            workers,
            max_rows,
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            0.0,
        )
    }

    pub fn new_with_swiglu_rounding(
        catalogue: std::sync::Arc<ExpertCatalogue>,
        directory: &Path,
        workers: u32,
        max_rows: u32,
        swiglu_rounding: crate::model_spec::SwigluRounding,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
        swiglu_limit: f32,
    ) -> Result<Self> {
        let geometry = catalogue.geometry();
        ensure!(
            workers > 0 && workers <= 256 && max_rows > 0,
            "disk expert bounds workers={workers} rows={max_rows}"
        );
        let shape = crate::backend::cpu::expert_ffn::Shape::new(
            geometry.hidden as usize,
            geometry.intermediate as usize,
        )?;
        let max_routes = (max_rows as usize)
            .checked_mul(geometry.top_k as usize)
            .context("disk route capacity overflow")?;
        let elements = max_routes
            .checked_mul(shape.hidden)
            .context("disk output capacity overflow")?;
        let mut pool = Self {
            geometry,
            max_rows: max_rows as usize,
            max_routes,
            running: false,
            failed: false,
            workers: Vec::with_capacity(workers as usize),
        };
        for index in 0..workers {
            let reader = DiskReader::open(&catalogue, directory, 1)?;
            let mut scratch = crate::backend::cpu::expert_ffn::Scratch::new(&shape);
            let mut vector = vec![bf16::ZERO; shape.hidden];
            let native = crate::backend::cpu::expert_ffn::ExpertWeights::from_slot(
                shape,
                0..usize::try_from(catalogue.slot_bytes() / 2)?,
                catalogue.layout(),
            )?;
            let isa = crate::backend::cpu::expert_ffn::Isa::detect();
            let compute = if catalogue.layout().fp8_slot().is_some() {
                disk_contributions::<true>
            } else {
                disk_contributions::<false>
            };
            let source = catalogue.clone();
            let (input, requests) = std::sync::mpsc::sync_channel::<Work>(1);
            let (results, output) = std::sync::mpsc::sync_channel(1);
            let handle = std::thread::Builder::new()
                .name(format!("expert-disk-{index}"))
                .spawn(move || {
                    while let Ok(mut work) = requests.recv() {
                        let result = compute(
                            &reader,
                            &source,
                            &mut work,
                            &native,
                            &mut scratch,
                            &mut vector,
                            isa,
                        );
                        let error = result.err().map(|error| format!("{error:#}"));
                        if results.send(Completed { work, error }).is_err() {
                            break;
                        }
                    }
                })
                .context("spawn native disk expert worker")?;
            pool.workers.push(Worker {
                input: Some(input),
                output,
                handle: Some(handle),
                work: Some(Work {
                    layer: 0,
                    hidden: Vec::with_capacity(max_rows as usize * shape.hidden),
                    routes: Vec::with_capacity(max_routes),
                    swiglu_rounding,
                    swiglu_limit,
                    routed_weight,
                    form: crate::backend::cpu::expert_ffn::Form::Lane8,
                    output: vec![bf16::ZERO; elements],
                }),
            });
        }
        Ok(pool)
    }

    pub fn check_ready(&self) -> Result<()> {
        ensure!(!self.failed, "disk expert worker service is unavailable");
        ensure!(!self.running, "disk contribution job is already running");
        for (index, worker) in self.workers.iter().enumerate() {
            ensure!(
                worker.work.is_some() && worker.input.is_some(),
                "disk expert worker {index} has no reusable job or input"
            );
        }
        Ok(())
    }

    pub fn start(&mut self, job: Job<'_>) -> Result<()> {
        let Job {
            layer,
            hidden,
            rows,
            routes,
            form,
        } = job;
        self.check_ready()?;
        ensure!(
            layer < self.geometry.layers
                && rows > 0
                && rows <= self.max_rows
                && hidden.len() == rows * self.geometry.hidden as usize
                && routes.len() <= self.max_routes,
            "disk contribution bounds layer={layer} rows={rows} hidden={} routes={}",
            hidden.len(),
            routes.len()
        );
        for (index, route) in routes.iter().enumerate() {
            ensure!(
                (route.row as usize) < rows
                    && route.expert < self.geometry.experts
                    && (route.choice as usize) < self.max_routes
                    && route.weight.is_finite(),
                "disk route outside job bounds: {route:?}"
            );
            ensure!(
                !routes[..index]
                    .iter()
                    .any(|previous| previous.choice == route.choice),
                "disk choice={} has duplicate routes",
                route.choice
            );
        }
        let workers = self.workers.len();
        self.running = true;
        let mut failure = None;
        for (index, worker) in self.workers.iter_mut().enumerate() {
            let mut work = worker.work.take().expect("preflight checked reusable job");
            work.layer = layer;
            work.form = form;
            work.hidden.clear();
            work.hidden.extend_from_slice(hidden);
            work.routes.clear();
            work.routes.extend(
                routes
                    .iter()
                    .filter(|r| r.expert as usize % workers == index),
            );
            if let Err(error) = worker
                .input
                .as_ref()
                .expect("preflight checked worker input")
                .send(work)
            {
                worker.work = Some(error.0);
                failure = Some(anyhow::anyhow!("disk expert worker {index} stopped"));
                break;
            }
        }
        if let Some(error) = failure {
            self.failed = true;
            return match self.collect(None) {
                Ok(()) => Err(error),
                Err(cleanup) => Err(error.context(format!("disk cleanup: {cleanup:#}"))),
            };
        }
        Ok(())
    }

    pub fn run(
        &mut self,
        job: Job<'_>,
        output: &mut [bf16],
        contribute: impl FnOnce(&mut [bf16]) -> Result<()>,
    ) -> Result<()> {
        self.start(job)?;
        let result = contribute(output);
        let disk = self.collect(if result.is_ok() { Some(output) } else { None });
        match (result, disk) {
            (Ok(()), disk) => disk,
            (Err(error), Ok(())) => Err(error),
            (Err(error), Err(cleanup)) => Err(error.context(format!("disk cleanup: {cleanup:#}"))),
        }
    }

    pub fn finish(&mut self, output: &mut [bf16]) -> Result<()> {
        ensure!(
            self.running,
            "disk contribution finish without a running job"
        );
        self.collect(Some(output))
    }

    fn collect(&mut self, mut output: Option<&mut [bf16]>) -> Result<()> {
        let width = self.geometry.hidden as usize;
        let mut failures = Vec::new();
        for (index, worker) in self.workers.iter_mut().enumerate() {
            if worker.work.is_some() {
                continue;
            }
            let completed = match worker.output.recv() {
                Ok(completed) => completed,
                Err(error) => {
                    self.failed = true;
                    failures.push(format!("receive disk worker {index}: {error}"));
                    continue;
                }
            };
            if let Some(error) = completed.error {
                failures.push(format!("disk worker {index}: {error}"));
            } else if let Some(target) = output.as_deref_mut() {
                let copied = (|| -> Result<()> {
                    for route in &completed.work.routes {
                        let first = route.choice as usize * width;
                        ensure!(
                            first + width <= target.len(),
                            "disk contribution choice={} outside output={}",
                            route.choice,
                            target.len()
                        );
                        target[first..first + width]
                            .copy_from_slice(&completed.work.output[first..first + width]);
                    }
                    Ok(())
                })();
                if let Err(error) = copied {
                    failures.push(format!("disk worker {index}: {error:#}"));
                }
            }
            worker.work = Some(completed.work);
        }
        self.running = false;
        ensure!(
            failures.is_empty(),
            "disk expert contribution: {}",
            failures.join("; ")
        );
        Ok(())
    }
}

impl Drop for DiskExperts {
    fn drop(&mut self) {
        if self.running
            && let Err(error) = self.collect(None)
        {
            eprintln!("disk expert cleanup failed: {error:#}");
        }
        for worker in &mut self.workers {
            worker.input.take();
        }
        for (index, worker) in self.workers.iter_mut().enumerate() {
            if let Some(handle) = worker.handle.take()
                && handle.join().is_err()
            {
                eprintln!("disk expert worker {index} panicked");
            }
        }
    }
}

fn disk_contributions<const FP8: bool>(
    reader: &DiskReader,
    catalogue: &ExpertCatalogue,
    work: &mut Work,
    weights: &crate::backend::cpu::expert_ffn::ExpertWeights,
    scratch: &mut crate::backend::cpu::expert_ffn::Scratch,
    vector: &mut [bf16],
    isa: crate::backend::cpu::expert_ffn::Isa,
) -> Result<()> {
    use crate::backend::cpu::expert_ffn::Contribution;
    use crate::backend::cpu::expert_ffn::Fp8Contribution;
    use crate::backend::cpu::expert_ffn::Shape;
    use crate::backend::cpu::expert_ffn::contribution;
    use crate::backend::cpu::expert_ffn::fp8_contribution;
    let geometry = catalogue.geometry();
    let shape = Shape::new(geometry.hidden as usize, geometry.intermediate as usize)?;
    for expert in 0..geometry.experts {
        if !work.routes.iter().any(|route| route.expert == expert) {
            continue;
        }
        let slot = reader.read_expert(work.layer, expert, catalogue, catalogue.slot_bytes())?;
        let values = reader.values(slot)?;
        let fp8 = if FP8 {
            Some(
                values.fp8_view(
                    catalogue
                        .layout()
                        .fp8_slot()
                        .context("FP8 disk slot missing")?,
                )?,
            )
        } else {
            None
        };
        for route in work.routes.iter().filter(|route| route.expert == expert) {
            let first = route.row as usize * shape.hidden;
            if let Some((bytes, layout)) = &fp8 {
                fp8_contribution(
                    isa,
                    Fp8Contribution {
                        shape: &shape,
                        slot: bytes,
                        slot_layout: layout,
                        hidden: &work.hidden[first..first + shape.hidden],
                        routing: route.weight,
                        rounding: work.swiglu_rounding,
                        limit: work.swiglu_limit,
                        routed_weight: work.routed_weight,
                        form: work.form,
                    },
                    vector,
                    scratch,
                )?;
            } else {
                contribution(
                    isa,
                    Contribution {
                        shape: &shape,
                        arena: &values,
                        weights,
                        hidden: &work.hidden[first..first + shape.hidden],
                        routing: route.weight,
                        rounding: work.swiglu_rounding,
                        limit: work.swiglu_limit,
                        routed_weight: work.routed_weight,
                        form: work.form,
                    },
                    vector,
                    scratch,
                )?;
            }
            ensure!(
                crate::format::tensors::bf16_finite(vector),
                "non-finite disk contribution layer={} expert={expert} row={}",
                work.layer,
                route.row
            );
            let first = route.choice as usize * shape.hidden;
            work.output[first..first + shape.hidden].copy_from_slice(vector);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
