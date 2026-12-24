#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

use core::arch::{asm, global_asm};

global_asm!(".extern .shared .align 16 .b8 attention_shared[];");

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe {
        asm!("trap;", options(noreturn));
    }
}

#[cfg(ff_sm75)]
const SM75_F16: bool = true;
#[cfg(not(ff_sm75))]
const SM75_F16: bool = false;

// bytes other than 16 stores four zero words and does not load.
#[cfg(ff_sm75)]
#[inline(always)]
unsafe fn stage16(shared: u32, shared_offset: u32, src: *const u16, src_offset: u32, bytes: u32) {
    unsafe {
        let mut x = 0u32;
        let mut y = 0u32;
        let mut z = 0u32;
        let mut w = 0u32;
        if bytes == 16 {
            let p = src.cast::<u8>().wrapping_add(src_offset as usize);
            asm!(
                "ld.global.cg.v4.u32 {{{x}, {y}, {z}, {w}}}, [{s}];",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                s = in(reg64) p
            );
        }
        asm!(
            "st.shared.v4.u32 [{d}], {{{x}, {y}, {z}, {w}}};",
            d = in(reg32) shared.wrapping_add(shared_offset),
            x = in(reg32) x,
            y = in(reg32) y,
            z = in(reg32) z,
            w = in(reg32) w
        );
    }
}

// m16n8k16 A is (a0, a1) then (a2, a3). B is b0 then b1.
#[cfg(ff_sm75)]
#[inline(always)]
unsafe fn mma_k8(a0: u32, a1: u32, b0: u32, c: &mut [f32; 4]) {
    unsafe {
        asm!(
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{{c0},{c1},{c2},{c3}}}, {{{a0},{a1}}}, {{{b0}}}, {{{c0},{c1},{c2},{c3}}};",
            c0 = inout(reg32) c[0],
            c1 = inout(reg32) c[1],
            c2 = inout(reg32) c[2],
            c3 = inout(reg32) c[3],
            a0 = in(reg32) a0,
            a1 = in(reg32) a1,
            b0 = in(reg32) b0
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Attention {
    q: *const u16,
    k: *const u16,
    v: *const u16,
    out: *mut u16,
    lse: *mut f32,
    rows: u32,
    capacity: u32,
    q_stride: u32,
    q_heads: u32,
    group: u32,
    start: u32,
    position: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowWindow {
    q_first: u32,
    q_rows: u32,
    at: u32,
    count: u32,
}

#[inline(always)]
unsafe fn resolve_position(mut p: Attention) -> Attention {
    if !p.position.is_null() {
        unsafe { p.start = core::cmp::min(*p.position, p.start) };
    }
    p
}

#[inline(always)]
fn address(base: u32, row: u32, col: u32, stride: u32) -> u32 {
    if stride == 96 {
        base + (col / 32) * 4096 + 2 * ((row * 32 + (col & 31)) ^ ((row & 7) << 3))
    } else {
        base + 2 * (row * stride + (col ^ ((row & 7) << 3)))
    }
}

#[inline(always)]
unsafe fn copy(dst: u32, src: *const u16, valid: bool) {
    #[cfg(ff_sm75)]
    unsafe {
        stage16(dst, 0, src, 0, if valid { 16 } else { 0 });
    }
    #[cfg(not(ff_sm75))]
    unsafe {
        asm!("cp.async.cg.shared.global [{d}], [{s}], 16, {n};",
            d = in(reg32) dst, s = in(reg64) src, n = in(reg32) if valid { 16u32 } else { 0u32 });
    }
}

#[inline(always)]
unsafe fn commit() {
    #[cfg(ff_sm75)]
    unsafe {
        asm!("");
    }
    #[cfg(not(ff_sm75))]
    unsafe {
        asm!("cp.async.commit_group;");
    }
}
#[inline(always)]
unsafe fn wait() {
    #[cfg(ff_sm75)]
    unsafe {
        asm!("bar.sync 0;");
    }
    #[cfg(not(ff_sm75))]
    unsafe {
        asm!("cp.async.wait_group 0; bar.sync 0;");
    }
}
#[inline(always)]
unsafe fn barrier() {
    unsafe {
        asm!("bar.sync 0;");
    }
}

#[inline(always)]
unsafe fn ld4<const OFFSET: u32>(p: u32) -> [u32; 4] {
    let (a, b, c, d);
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a},{b},{c},{d}}}, [{p}+{offset}];",
            a=out(reg32) a,b=out(reg32) b,c=out(reg32) c,d=out(reg32) d,p=in(reg32) p,offset=const OFFSET);
    }
    [a, b, c, d]
}

#[inline(always)]
unsafe fn ld4_trans<const OFFSET: u32>(p: u32) -> [u32; 4] {
    let (a, b, c, d);
    unsafe {
        asm!("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{a},{b},{c},{d}}}, [{p}+{offset}];",
            a=out(reg32) a,b=out(reg32) b,c=out(reg32) c,d=out(reg32) d,p=in(reg32) p,offset=const OFFSET);
    }
    [a, b, c, d]
}

#[inline(always)]
unsafe fn mma<const F16: bool>(a: [u32; 4], b: [u32; 2], mut c: [f32; 4]) -> [f32; 4] {
    unsafe {
        if F16 {
            #[cfg(ff_sm75)]
            {
                mma_k8(a[0], a[1], b[0], &mut c);
                mma_k8(a[2], a[3], b[1], &mut c);
            }
            #[cfg(not(ff_sm75))]
            asm!("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{c0},{c1},{c2},{c3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
                c0=inout(reg32) c[0],c1=inout(reg32) c[1],c2=inout(reg32) c[2],c3=inout(reg32) c[3],
                a0=in(reg32) a[0],a1=in(reg32) a[1],a2=in(reg32) a[2],a3=in(reg32) a[3],b0=in(reg32) b[0],b1=in(reg32) b[1]);
        } else {
            #[cfg(ff_sm75)]
            {
                mma_k8(a[0], a[1], b[0], &mut c);
                mma_k8(a[2], a[3], b[1], &mut c);
            }
            #[cfg(not(ff_sm75))]
            asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{c0},{c1},{c2},{c3}}}, {{{a0},{a1},{a2},{a3}}}, {{{b0},{b1}}}, {{{c0},{c1},{c2},{c3}}};",
                c0=inout(reg32) c[0],c1=inout(reg32) c[1],c2=inout(reg32) c[2],c3=inout(reg32) c[3],
                a0=in(reg32) a[0],a1=in(reg32) a[1],a2=in(reg32) a[2],a3=in(reg32) a[3],b0=in(reg32) b[0],b1=in(reg32) b[1]);
        }
    }
    c
}

#[inline(always)]
unsafe fn maximum(a: f32, b: f32) -> f32 {
    let x;
    unsafe {
        asm!("max.f32 {x}, {a}, {b};",x=out(reg32) x,a=in(reg32) a,b=in(reg32) b);
    }
    x
}
#[inline(always)]
unsafe fn shuffle(a: f32, mask: u32) -> f32 {
    let x: u32;
    unsafe {
        asm!("shfl.sync.bfly.b32 {x}, {a}, {m}, 31, 0xffffffff;", x=out(reg32) x,a=in(reg32) a.to_bits(),m=in(reg32) mask);
    }
    f32::from_bits(x)
}
#[inline(always)]
unsafe fn probability<const D: usize>(a: f32, negative_peak: f32, scale: f32) -> f32 {
    let x;
    unsafe {
        asm!("fma.rn.ftz.f32 {x}, {a}, {scale}, {peak}; ex2.approx.ftz.f32 {x}, {x};",
            x=out(reg32) x,a=in(reg32) a,scale=in(reg32) (core::f32::consts::LOG2_E * scale),peak=in(reg32) negative_peak);
    }
    x
}
#[inline(always)]
unsafe fn logarithm(a: f32) -> f32 {
    let bits = a.to_bits();
    let mut exponent = ((bits >> 23) & 0xff) as i32 - 127;
    let mut mantissa = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    if mantissa > core::f32::consts::SQRT_2 {
        mantissa *= 0.5;
        exponent += 1;
    }
    let t = (mantissa - 1.0) / (mantissa + 1.0);
    let square = t * t;
    let series = 1.0
        + square
            * (1.0 / 3.0
                + square
                    * (1.0 / 5.0
                        + square * (1.0 / 7.0 + square * (1.0 / 9.0 + square * (1.0 / 11.0)))));
    2.0 * t * series + exponent as f32 * core::f32::consts::LN_2
}
#[inline(always)]
unsafe fn reciprocal(a: f32) -> f32 {
    let x;
    unsafe {
        asm!("rcp.approx.ftz.f32 {x}, {a};",x=out(reg32) x,a=in(reg32) a);
    }
    x
}
#[cfg(ff_sm75)]
#[unsafe(no_mangle)]
pub static ff_fp16_store_fault: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);

#[cfg(ff_sm75)]
#[inline(always)]
fn check_f16_store(value: f32) {
    if !value.is_finite() || value.abs() > 65504.0 {
        ff_fp16_store_fault.swap(1, core::sync::atomic::Ordering::Relaxed);
    }
}

#[inline(always)]
unsafe fn pack_checked<const F16: bool>(a: f32, b: f32) -> u32 {
    #[cfg(ff_sm75)]
    if F16 {
        check_f16_store(a);
        check_f16_store(b);
    }
    unsafe { pack::<F16>(a, b) }
}

#[inline(always)]
unsafe fn pack<const F16: bool>(a: f32, b: f32) -> u32 {
    let x;
    unsafe {
        #[cfg(ff_sm75)]
        {
            let _ = F16;
            asm!("{{.reg .f16 low, high; cvt.rn.f16.f32 low, {a}; cvt.rn.f16.f32 high, {b}; mov.b32 {x}, {{low, high}};}}",
                x=out(reg32) x,a=in(reg32) a,b=in(reg32) b);
        }
        #[cfg(not(ff_sm75))]
        if F16 {
            asm!("cvt.rn.f16x2.f32 {x}, {b}, {a};",x=out(reg32) x,a=in(reg32) a,b=in(reg32) b);
        } else {
            asm!("cvt.rn.bf16x2.f32 {x}, {b}, {a};",x=out(reg32) x,a=in(reg32) a,b=in(reg32) b);
        }
    }
    x
}
#[inline(always)]
unsafe fn pack_residual<const F16: bool>(a: f32, b: f32, high: u32) -> u32 {
    let ah: f32;
    let bh: f32;
    unsafe {
        #[cfg(ff_sm75)]
        asm!("{{ .reg .b16 lo, hi; mov.b32 {{lo, hi}}, {high}; cvt.f32.f16 {ah}, lo; cvt.f32.f16 {bh}, hi; }}",
            high=in(reg32) high,ah=out(reg32) ah,bh=out(reg32) bh);
        #[cfg(not(ff_sm75))]
        if F16 {
            asm!("{{ .reg .b16 lo, hi; mov.b32 {{lo, hi}}, {high}; cvt.f32.f16 {ah}, lo; cvt.f32.f16 {bh}, hi; }}",
                high=in(reg32) high,ah=out(reg32) ah,bh=out(reg32) bh);
        } else {
            asm!("{{ .reg .b16 lo, hi; mov.b32 {{lo, hi}}, {high}; cvt.f32.bf16 {ah}, lo; cvt.f32.bf16 {bh}, hi; }}",
                high=in(reg32) high,ah=out(reg32) ah,bh=out(reg32) bh);
        }
        pack::<F16>(a - ah, b - bh)
    }
}
#[inline(always)]
unsafe fn store_shared4(p: u32, x: [u32; 4]) {
    unsafe {
        asm!("st.shared.v4.b32 [{p}], {{{a},{b},{c},{d}}};",
            p=in(reg32) p,a=in(reg32) x[0],b=in(reg32) x[1],c=in(reg32) x[2],d=in(reg32) x[3]);
    }
}
#[inline(always)]
unsafe fn load_shared(p: u32) -> u32 {
    let x;
    unsafe {
        asm!("ld.shared.u32 {x}, [{p}];",x=out(reg32) x,p=in(reg32) p);
    }
    x
}
#[inline(always)]
unsafe fn store_global4(p: *mut u16, x: [u32; 4]) {
    unsafe {
        asm!("st.global.v4.b32 [{p}], {{{a},{b},{c},{d}}};",
            p=in(reg64) p,a=in(reg32) x[0],b=in(reg32) x[1],c=in(reg32) x[2],d=in(reg32) x[3]);
    }
}
macro_rules! four {
    ($m:ident) => {
        $m!(0);
        $m!(1);
        $m!(2);
        $m!(3);
    };
}
macro_rules! eight {
    ($m:ident) => {
        $m!(0);
        $m!(1);
        $m!(2);
        $m!(3);
        $m!(4);
        $m!(5);
        $m!(6);
        $m!(7);
    };
}
macro_rules! six {
    ($m:ident) => {
        four!($m);
        $m!(4);
        $m!(5);
    };
}
macro_rules! sixteen {
    ($m:ident) => {
        eight!($m);
        $m!(8);
        $m!(9);
        $m!(10);
        $m!(11);
        $m!(12);
        $m!(13);
        $m!(14);
        $m!(15);
    };
}
macro_rules! thirty_two {
    ($m:ident) => {
        sixteen!($m);
        $m!(16);
        $m!(17);
        $m!(18);
        $m!(19);
        $m!(20);
        $m!(21);
        $m!(22);
        $m!(23);
        $m!(24);
        $m!(25);
        $m!(26);
        $m!(27);
        $m!(28);
        $m!(29);
        $m!(30);
        $m!(31);
    };
}

#[inline(always)]
unsafe fn copy_kv<const D: usize, const L: usize, const MASK: bool>(
    dst: [u32; 2],
    src: *const u16,
    row: u32,
    rows: u32,
    col: u32,
) {
    unsafe {
        macro_rules! transfer {
            ($i:expr) => {
                #[cfg(ff_sm75)]
                {
                    if D == 96 {
                        let bytes: u32 = if !MASK || row + ($i % 2) * 32 < rows { 16 } else { 0 };
                        let src_off = (($i % 2) * 32 * L + ($i / 2) * 32) * 2;
                        stage16(dst[0], ($i as u32) * 2048, src, src_off as u32, bytes);
                    } else {
                        let bytes: u32 = if (!MASK || row + $i * (1024 / D as u32) < rows)
                            && col < L as u32
                        {
                            16
                        } else {
                            0
                        };
                        let src_off = $i * (1024 / D) * L * 2;
                        stage16(dst[$i % 2], ($i as u32) / 2 * 4096, src, src_off as u32, bytes);
                    }
                }
                #[cfg(not(ff_sm75))]
                if D == 96 {
                    asm!("cp.async.cg.shared.global [{dst}+{shared_offset}], [{src}+{global_offset}], 16, {bytes};",
                        dst=in(reg32) dst[0],src=in(reg64) src,
                        shared_offset=const $i * 2048,global_offset=const (($i % 2) * 32 * L + ($i / 2) * 32) * 2,
                        bytes=in(reg32) if !MASK || row + ($i % 2) * 32 < rows {16u32} else {0u32});
                } else {
                    asm!("cp.async.cg.shared.global [{dst}+{shared_offset}], [{src}+{global_offset}], 16, {bytes};",
                        dst=in(reg32) dst[$i % 2],src=in(reg64) src,
                        shared_offset=const ($i / 2) * 4096,global_offset=const $i * (1024 / D) * L * 2,
                        bytes=in(reg32) if (!MASK || row + $i * (1024 / D as u32) < rows) && col < L as u32 {16u32} else {0u32});
                }
            };
        }
        if D == 256 {
            #[cfg(ff_sm75)]
            {
                let mut i = 0u32;
                while i < 16 {
                    let bytes: u32 = if (!MASK || row + i * 4 < rows) && col < L as u32 {
                        16
                    } else {
                        0
                    };
                    let src_off = i * (4 * L as u32 * 2);
                    let d = if (i & 1) == 0 { dst[0] } else { dst[1] };
                    stage16(d, (i >> 1) * 4096, src, src_off, bytes);
                    asm!("add.u32 {i}, {i}, 1;", i = inout(reg32) i, options(nomem, nostack));
                }
            }
            #[cfg(not(ff_sm75))]
            sixteen!(transfer);
        } else if D == 64 {
            four!(transfer);
        } else if D == 96 {
            six!(transfer);
        } else {
            eight!(transfer);
        }
    }
}

#[inline(always)]
unsafe fn copy_kv_rows<const D: usize, const L: usize, const MASK: bool>(
    dst: [u32; 2],
    plane: *const u16,
    index: *const u32,
    row: u32,
    rows: u32,
    col: u32,
) {
    const { assert!(D == 128) };
    unsafe {
        #[cfg(ff_sm80)]
        {
            let mut i = 0u32;
            while i < 8 {
                let logical = row + i * 8;
                let valid = (!MASK || logical < rows) && col < L as u32;
                let src = if valid {
                    let src_row: u32;
                    asm!(
                        "ld.global.nc.u32 {r}, [{p}];",
                        r = out(reg32) src_row,
                        p = in(reg64) index.add(logical as usize),
                        options(readonly, nostack)
                    );
                    plane.wrapping_add(src_row as usize * L + col as usize)
                } else {
                    plane
                };
                let dst_addr = if (i & 1) == 0 { dst[0] } else { dst[1] } + ((i >> 1) << 12);
                asm!(
                    "cp.async.cg.shared.global [{dst}], [{src}], 16, {bytes};",
                    dst = in(reg32) dst_addr,
                    src = in(reg64) src,
                    bytes = in(reg32) if valid { 16u32 } else { 0u32 }
                );
                asm!("add.u32 {i}, {i}, 1;", i = inout(reg32) i, options(nomem, nostack));
            }
        }
        #[cfg(not(ff_sm80))]
        {
            macro_rules! transfer {
                ($i:expr) => {{
                    let logical = row + $i * (1024 / D as u32);
                    let valid = (!MASK || logical < rows) && col < L as u32;
                    let src = if valid {
                        let src_row: u32;
                        asm!(
                            "ld.global.nc.u32 {r}, [{p}];",
                            r = out(reg32) src_row,
                            p = in(reg64) index.add(logical as usize),
                            options(readonly, nostack)
                        );
                        plane.wrapping_add(src_row as usize * L + col as usize)
                    } else {
                        plane
                    };
                    #[cfg(ff_sm75)]
                    stage16(
                        dst[$i % 2],
                        ($i as u32) / 2 * 4096,
                        src,
                        0,
                        if valid { 16 } else { 0 },
                    );
                    #[cfg(not(ff_sm75))]
                    asm!(
                        "cp.async.cg.shared.global [{dst}+{shared_offset}], [{src}], 16, {bytes};",
                        dst = in(reg32) dst[$i % 2],
                        src = in(reg64) src,
                        shared_offset = const ($i / 2) * 4096,
                        bytes = in(reg32) if valid { 16u32 } else { 0u32 }
                    );
                }};
            }
            eight!(transfer);
        }
    }
}

/// # Safety
/// Launch uses 128 threads and disjoint Q/K/V/output and F32 LSE buffers. Turing uses FP16 and 65536 shared bytes. BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256(p: Attention) {
    unsafe {
        let p = resolve_position(p);
        attention::<256, 32, 0, 256, SM75_F16, true, false>(
            p,
            p.start + p.rows,
            0,
            0,
            0.0625,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Launch uses 128 threads, 49152 shared bytes and buffers covering the declared extents.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128(p: Attention) {
    unsafe {
        let p = resolve_position(p);
        attention::<128, 16, 0, 128, SM75_F16, true, false>(
            p,
            p.start + p.rows,
            0,
            0,
            core::f32::consts::FRAC_1_SQRT_2 / 8.0,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// All keys below `keys` are populated; Turing uses FP16 and 65536 shared bytes, BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_bidirectional(p: Attention, keys: u32) {
    unsafe {
        attention::<256, 32, 1, 256, SM75_F16, true, false>(
            resolve_position(p),
            keys,
            0,
            0,
            0.0625,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Keys with `query - left <= key <= query + right` are visible; Turing uses FP16 and 65536 shared bytes, BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_symmetric(
    p: Attention,
    keys: u32,
    left: u32,
    right: u32,
    scale: f32,
) {
    unsafe {
        attention::<256, 32, 6, 256, SM75_F16, true, false>(
            resolve_position(p),
            keys,
            left,
            right,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// All keys below `keys` are populated; Turing uses FP16 and 65536 shared bytes, BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_bidirectional_scored(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention::<256, 32, 1, 256, SM75_F16, true, false>(
            p,
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Launch uses 128 threads and disjoint Q/K/V/output and F32 LSE buffers; Turing uses FP16 and 65536 shared bytes, BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_scored(p: Attention, scale: f32) {
    unsafe {
        let p = resolve_position(p);
        attention::<256, 32, 0, 256, SM75_F16, true, false>(
            p,
            p.start + p.rows,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// All keys below `keys` are populated in this sequence; launch uses 128 threads and 49152 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128_bidirectional(p: Attention, keys: u32) {
    unsafe {
        let p = resolve_position(p);
        attention::<128, 16, 1, 128, SM75_F16, true, false>(
            p,
            keys,
            0,
            0,
            core::f32::consts::FRAC_1_SQRT_2 / 8.0,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// All keys below `keys` are populated; launch uses 128 threads and 49152 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128_bidirectional_single_pv(
    p: Attention,
    keys: u32,
) {
    unsafe {
        attention::<128, 16, 1, 128, SM75_F16, false, false>(
            resolve_position(p),
            keys,
            0,
            0,
            core::f32::consts::FRAC_1_SQRT_2 / 8.0,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// All keys below `keys` are populated; launch uses 128 threads and 24576 shared bytes (FP16 on Turing, BF16 on sm80+).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d64_bidirectional(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention::<64, 8, 1, 64, SM75_F16, true, false>(
            p,
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// All keys below `keys` are populated in F16; launch uses 128 threads and 24576 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d64_bidirectional_f16(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention::<64, 8, 1, 64, true, true, false>(p, keys, 0, 0, scale, core::ptr::null(), 0);
    }
}

/// # Safety
/// Heads have 16 F16 columns; launch uses 128 threads and 24576 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d16_bidirectional_f16(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        attention::<64, 8, 1, 16, true, true, false>(
            resolve_position(p),
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

macro_rules! window_attention {
    ($p:ident, $first:ident, $end:ident, $dim:expr) => {
        $p.q = $p.q.add($first as usize * $p.q_stride as usize);
        $p.k = $p.k.add($first as usize * $dim);
        $p.v = $p.v.add($first as usize * $dim);
        $p.out = $p.out.add($first as usize * $p.q_heads as usize * $dim);
        $p.lse = $p.lse.add($first as usize * $p.q_heads as usize);
        $p.rows = $end - $first;
        $p.start = 0;
    };
}

/// # Safety
/// Offsets delimit disjoint windows of at most 48 rows; grid Z equals their count.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d16_bidirectional_f16_windows(
    mut p: Attention,
    keys: u32,
    scale: f32,
    offsets: *const u32,
    windows: u32,
) {
    unsafe {
        let window: u32;
        asm!("mov.u32 {w}, %ctaid.z;", w=out(reg32) window);
        assert!(!offsets.is_null() && window < windows && keys == p.rows);
        let first = *offsets.add(window as usize);
        let end = *offsets.add(window as usize + 1);
        assert!(first < end && end <= p.rows && end - first <= 48);
        window_attention!(p, first, end, 16);
        attention::<64, 8, 1, 16, true, true, false>(p, p.rows, 0, 0, scale, core::ptr::null(), 0);
    }
}

macro_rules! d64_window_kernel {
    ($name:ident, $residual:literal) => {
        /// # Safety
        /// Offsets delimit disjoint BF16 D64 windows; grid X covers the longest window, Z equals their count.
        #[unsafe(no_mangle)]
        pub unsafe extern "ptx-kernel" fn $name(
            mut p: Attention,
            keys: u32,
            scale: f32,
            offsets: *const u32,
            windows: u32,
        ) {
            unsafe {
                let window: u32;
                asm!("mov.u32 {w}, %ctaid.z;", w=out(reg32) window);
                assert!(!offsets.is_null() && window < windows && keys == p.rows);
                let first = *offsets.add(window as usize);
                let end = *offsets.add(window as usize + 1);
                assert!(first < end && end <= p.rows);
                window_attention!(p, first, end, 64);
                let tile: u32;
                asm!("mov.u32 {b}, %ctaid.x;", b=out(reg32) tile);
                if tile * 64 >= p.rows {
                    return;
                }
                attention::<64, 8, 1, 64, SM75_F16, $residual, false>(
                    p,
                    p.rows,
                    0,
                    0,
                    scale,
                    core::ptr::null(),
                    0,
                );
            }
        }
    };
}

d64_window_kernel!(attention_prefill_d64_bidirectional_windows, true);
d64_window_kernel!(attention_prefill_d64_bidirectional_windows_single_pv, false);

/// # Safety
/// Offsets delimit disjoint BF16 D64 windows; launch uses 128 threads, 32768 shared bytes, grid X covering ceil(longest/128), Z windows.
#[cfg(any(ff_sm80, ff_sm120))]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d64_bidirectional_windows_single_pv_q128(
    mut p: Attention,
    keys: u32,
    scale: f32,
    offsets: *const u32,
    windows: u32,
) {
    unsafe {
        let window: u32;
        asm!("mov.u32 {w}, %ctaid.z;", w=out(reg32) window);
        assert!(!offsets.is_null() && window < windows && keys == p.rows);
        let first = *offsets.add(window as usize);
        let end = *offsets.add(window as usize + 1);
        assert!(first < end && end <= p.rows);
        window_attention!(p, first, end, 64);
        let tile: u32;
        asm!("mov.u32 {b}, %ctaid.x;", b=out(reg32) tile);
        if tile * 128 >= p.rows {
            return;
        }
        attention_d64_bidir_single_pv_q128(p, p.rows, scale);
    }
}

#[cfg(any(ff_sm80, ff_sm120))]
#[inline(always)]
unsafe fn attention_d64_bidir_single_pv_q128(p: Attention, end: u32, scale: f32) {
    unsafe {
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 128;
        let sk = sm + 16384;
        let sv = sm + 24576;
        let copy_row = tid / 8;
        let copy_lane = tid % 8;
        let copy_col = copy_lane * 8;
        let copy_shared = [
            address(0, copy_row, copy_col, 64),
            address(0, copy_row + 16, copy_col, 64),
        ];
        let kv = (head / p.group) as usize * p.capacity as usize * 64;
        let mut kp =
            p.k.wrapping_add(kv + copy_row as usize * 64 + copy_col as usize);
        let mut vp =
            p.v.wrapping_add(kv + copy_row as usize * 64 + copy_col as usize);
        macro_rules! copy_q {
            ($i:expr) => {{
                let row = copy_row + $i * 16;
                copy(
                    sm + copy_shared[$i % 2] + ($i / 2) * 4096,
                    p.q.wrapping_add(
                        (qstart + row) as usize * p.q_stride as usize
                            + head as usize * 64
                            + copy_col as usize,
                    ),
                    qstart + row < p.rows,
                );
            }};
        }
        eight!(copy_q);
        copy_kv::<64, 64, true>(
            [sk + copy_shared[0], sk + copy_shared[1]],
            kp,
            copy_row,
            end,
            copy_col,
        );
        commit();
        wait();
        let qr = warp * 32 + (lane & 15);
        let qc = (lane >> 4) * 8;
        let kr = (lane & 7) + (lane >> 4) * 8;
        let kc = ((lane >> 3) & 1) * 8;
        let vr = lane & 15;
        let vc = (lane >> 4) * 8;
        let qb = [
            address(sm, qr, qc, 64),
            address(sm, qr, qc + 16, 64),
            address(sm, qr, qc + 32, 64),
            address(sm, qr, qc + 48, 64),
        ];
        let kb = [
            address(sk, kr, kc, 64),
            address(sk, kr, kc + 16, 64),
            address(sk, kr, kc + 32, 64),
            address(sk, kr, kc + 48, 64),
        ];
        let vb = [
            address(sv, vr, vc, 64),
            address(sv, vr, vc + 16, 64),
            address(sv, vr, vc + 32, 64),
            address(sv, vr, vc + 48, 64),
        ];
        let mut output = [[[0.0f32; 4]; 8]; 2];
        let mut peak = [[f32::NEG_INFINITY; 2]; 2];
        let mut denominator = [[0.0f32; 2]; 2];
        let mut key = 0u32;
        macro_rules! tile_step_q128 {
            ($masked:expr) => {{
                copy_kv::<64, 64, $masked>(
                    [sv + copy_shared[0], sv + copy_shared[1]],
                    vp,
                    key + copy_row,
                    end,
                    copy_col,
                );
                commit();
                let mut scores = [[[0.0f32; 4]; 8]; 2];
                let mut a0_cur = ld4::<0>(qb[0]);
                let mut a1_cur = ld4::<2048>(qb[0]);
                let mut b_cur = ld4::<0>(kb[0]);
                macro_rules! qk_pairs012 {
                    ($inner:literal) => {{
                        let b1 = ld4::<2048>(kb[$inner]);
                        scores[0][0] = mma::<false>(a0_cur, [b_cur[0], b_cur[1]], scores[0][0]);
                        scores[0][1] = mma::<false>(a0_cur, [b_cur[2], b_cur[3]], scores[0][1]);
                        scores[1][0] = mma::<false>(a1_cur, [b_cur[0], b_cur[1]], scores[1][0]);
                        scores[1][1] = mma::<false>(a1_cur, [b_cur[2], b_cur[3]], scores[1][1]);
                        let b2 = ld4::<4096>(kb[$inner]);
                        scores[0][2] = mma::<false>(a0_cur, [b1[0], b1[1]], scores[0][2]);
                        scores[0][3] = mma::<false>(a0_cur, [b1[2], b1[3]], scores[0][3]);
                        scores[1][2] = mma::<false>(a1_cur, [b1[0], b1[1]], scores[1][2]);
                        scores[1][3] = mma::<false>(a1_cur, [b1[2], b1[3]], scores[1][3]);
                        let b3 = ld4::<6144>(kb[$inner]);
                        scores[0][4] = mma::<false>(a0_cur, [b2[0], b2[1]], scores[0][4]);
                        scores[0][5] = mma::<false>(a0_cur, [b2[2], b2[3]], scores[0][5]);
                        scores[1][4] = mma::<false>(a1_cur, [b2[0], b2[1]], scores[1][4]);
                        scores[1][5] = mma::<false>(a1_cur, [b2[2], b2[3]], scores[1][5]);
                        b_cur = b3;
                    }};
                }
                macro_rules! qk_step_q128 {
                    ($inner:literal, $next:literal) => {{
                        qk_pairs012!($inner);
                        let a0_next = ld4::<0>(qb[$next]);
                        let a1_next = ld4::<2048>(qb[$next]);
                        let b_next = ld4::<0>(kb[$next]);
                        scores[0][6] = mma::<false>(a0_cur, [b_cur[0], b_cur[1]], scores[0][6]);
                        scores[0][7] = mma::<false>(a0_cur, [b_cur[2], b_cur[3]], scores[0][7]);
                        scores[1][6] = mma::<false>(a1_cur, [b_cur[0], b_cur[1]], scores[1][6]);
                        scores[1][7] = mma::<false>(a1_cur, [b_cur[2], b_cur[3]], scores[1][7]);
                        a0_cur = a0_next;
                        a1_cur = a1_next;
                        b_cur = b_next;
                    }};
                    ($inner:literal) => {{
                        qk_pairs012!($inner);
                        scores[0][6] = mma::<false>(a0_cur, [b_cur[0], b_cur[1]], scores[0][6]);
                        scores[0][7] = mma::<false>(a0_cur, [b_cur[2], b_cur[3]], scores[0][7]);
                        scores[1][6] = mma::<false>(a1_cur, [b_cur[0], b_cur[1]], scores[1][6]);
                        scores[1][7] = mma::<false>(a1_cur, [b_cur[2], b_cur[3]], scores[1][7]);
                    }};
                }
                qk_step_q128!(0, 1);
                qk_step_q128!(1, 2);
                qk_step_q128!(2, 3);
                qk_step_q128!(3);
                wait();
                let next_key = key + 64;
                kp = kp.wrapping_add(64 * 64);
                if next_key < end {
                    let destinations = [sk + copy_shared[0], sk + copy_shared[1]];
                    if next_key + 64 <= end {
                        copy_kv::<64, 64, false>(
                            destinations,
                            kp,
                            next_key + copy_row,
                            end,
                            copy_col,
                        );
                    } else {
                        copy_kv::<64, 64, true>(
                            destinations,
                            kp,
                            next_key + copy_row,
                            end,
                            copy_col,
                        );
                    }
                    commit();
                }
                let mut next = peak;
                macro_rules! mask_max_m {
                    ($m:literal, $n:expr) => {{
                        if $masked {
                            let col = key + $n * 8 + (lane & 3) * 2;
                            if col >= end {
                                scores[$m][$n][0] = f32::NEG_INFINITY;
                                scores[$m][$n][2] = f32::NEG_INFINITY;
                            }
                            if col + 1 >= end {
                                scores[$m][$n][1] = f32::NEG_INFINITY;
                                scores[$m][$n][3] = f32::NEG_INFINITY;
                            }
                        }
                        next[$m][0] =
                            maximum(next[$m][0], maximum(scores[$m][$n][0], scores[$m][$n][1]));
                        next[$m][1] =
                            maximum(next[$m][1], maximum(scores[$m][$n][2], scores[$m][$n][3]));
                    }};
                }
                macro_rules! mask_max_both {
                    ($n:expr) => {{
                        mask_max_m!(0, $n);
                        mask_max_m!(1, $n);
                    }};
                }
                eight!(mask_max_both);
                for m in 0..2 {
                    next[m][0] = maximum(next[m][0], shuffle(next[m][0], 1));
                    next[m][0] = maximum(next[m][0], shuffle(next[m][0], 2));
                    next[m][1] = maximum(next[m][1], shuffle(next[m][1], 1));
                    next[m][1] = maximum(next[m][1], shuffle(next[m][1], 2));
                }
                let neg_scale = -(core::f32::consts::LOG2_E * scale);
                let negative_peak = [
                    [next[0][0] * neg_scale, next[0][1] * neg_scale],
                    [next[1][0] * neg_scale, next[1][1] * neg_scale],
                ];
                let alpha = [
                    [
                        probability::<64>(peak[0][0] - next[0][0], 0.0, scale),
                        probability::<64>(peak[0][1] - next[0][1], 0.0, scale),
                    ],
                    [
                        probability::<64>(peak[1][0] - next[1][0], 0.0, scale),
                        probability::<64>(peak[1][1] - next[1][1], 0.0, scale),
                    ],
                ];
                peak = next;
                macro_rules! rescale_q128 {
                    ($n:expr) => {{
                        output[0][$n][0] *= alpha[0][0];
                        output[0][$n][1] *= alpha[0][0];
                        output[0][$n][2] *= alpha[0][1];
                        output[0][$n][3] *= alpha[0][1];
                        output[1][$n][0] *= alpha[1][0];
                        output[1][$n][1] *= alpha[1][0];
                        output[1][$n][2] *= alpha[1][1];
                        output[1][$n][3] *= alpha[1][1];
                    }};
                }
                eight!(rescale_q128);
                let mut sum = [[0.0f32; 2]; 2];
                let mut v_cur = ld4_trans::<0>(vb[0]);
                macro_rules! pack_chunk_m {
                    ($m:literal, $inner:literal) => {{
                        let a0 = probability::<64>(
                            scores[$m][$inner * 2][0],
                            negative_peak[$m][0],
                            scale,
                        );
                        let b0 = probability::<64>(
                            scores[$m][$inner * 2][1],
                            negative_peak[$m][0],
                            scale,
                        );
                        let c0 = probability::<64>(
                            scores[$m][$inner * 2][2],
                            negative_peak[$m][1],
                            scale,
                        );
                        let d0 = probability::<64>(
                            scores[$m][$inner * 2][3],
                            negative_peak[$m][1],
                            scale,
                        );
                        sum[$m][0] += a0 + b0;
                        sum[$m][1] += c0 + d0;
                        let p0 = pack::<false>(a0, b0);
                        let p1 = pack::<false>(c0, d0);
                        let a1 = probability::<64>(
                            scores[$m][$inner * 2 + 1][0],
                            negative_peak[$m][0],
                            scale,
                        );
                        let b1 = probability::<64>(
                            scores[$m][$inner * 2 + 1][1],
                            negative_peak[$m][0],
                            scale,
                        );
                        let c1 = probability::<64>(
                            scores[$m][$inner * 2 + 1][2],
                            negative_peak[$m][1],
                            scale,
                        );
                        let d1 = probability::<64>(
                            scores[$m][$inner * 2 + 1][3],
                            negative_peak[$m][1],
                            scale,
                        );
                        sum[$m][0] += a1 + b1;
                        sum[$m][1] += c1 + d1;
                        [p0, p1, pack::<false>(a1, b1), pack::<false>(c1, d1)]
                    }};
                }
                macro_rules! pv_pairs012 {
                    ($inner:literal, $p0:ident, $p1:ident) => {{
                        let v1 = ld4_trans::<{ $inner * 2048 }>(vb[1]);
                        output[0][0] = mma::<false>($p0, [v_cur[0], v_cur[1]], output[0][0]);
                        output[0][1] = mma::<false>($p0, [v_cur[2], v_cur[3]], output[0][1]);
                        output[1][0] = mma::<false>($p1, [v_cur[0], v_cur[1]], output[1][0]);
                        output[1][1] = mma::<false>($p1, [v_cur[2], v_cur[3]], output[1][1]);
                        let v2 = ld4_trans::<{ $inner * 2048 }>(vb[2]);
                        output[0][2] = mma::<false>($p0, [v1[0], v1[1]], output[0][2]);
                        output[0][3] = mma::<false>($p0, [v1[2], v1[3]], output[0][3]);
                        output[1][2] = mma::<false>($p1, [v1[0], v1[1]], output[1][2]);
                        output[1][3] = mma::<false>($p1, [v1[2], v1[3]], output[1][3]);
                        let v3 = ld4_trans::<{ $inner * 2048 }>(vb[3]);
                        output[0][4] = mma::<false>($p0, [v2[0], v2[1]], output[0][4]);
                        output[0][5] = mma::<false>($p0, [v2[2], v2[3]], output[0][5]);
                        output[1][4] = mma::<false>($p1, [v2[0], v2[1]], output[1][4]);
                        output[1][5] = mma::<false>($p1, [v2[2], v2[3]], output[1][5]);
                        v_cur = v3;
                    }};
                }
                macro_rules! pv_step_q128 {
                    ($inner:literal, $next:literal) => {{
                        let p0 = pack_chunk_m!(0, $inner);
                        let p1 = pack_chunk_m!(1, $inner);
                        pv_pairs012!($inner, p0, p1);
                        let v_next = ld4_trans::<{ $next * 2048 }>(vb[0]);
                        output[0][6] = mma::<false>(p0, [v_cur[0], v_cur[1]], output[0][6]);
                        output[0][7] = mma::<false>(p0, [v_cur[2], v_cur[3]], output[0][7]);
                        output[1][6] = mma::<false>(p1, [v_cur[0], v_cur[1]], output[1][6]);
                        output[1][7] = mma::<false>(p1, [v_cur[2], v_cur[3]], output[1][7]);
                        v_cur = v_next;
                    }};
                    ($inner:literal) => {{
                        let p0 = pack_chunk_m!(0, $inner);
                        let p1 = pack_chunk_m!(1, $inner);
                        pv_pairs012!($inner, p0, p1);
                        output[0][6] = mma::<false>(p0, [v_cur[0], v_cur[1]], output[0][6]);
                        output[0][7] = mma::<false>(p0, [v_cur[2], v_cur[3]], output[0][7]);
                        output[1][6] = mma::<false>(p1, [v_cur[0], v_cur[1]], output[1][6]);
                        output[1][7] = mma::<false>(p1, [v_cur[2], v_cur[3]], output[1][7]);
                    }};
                }
                pv_step_q128!(0, 1);
                pv_step_q128!(1, 2);
                pv_step_q128!(2, 3);
                pv_step_q128!(3);
                for m in 0..2 {
                    denominator[m][0] = denominator[m][0] * alpha[m][0] + sum[m][0];
                    denominator[m][1] = denominator[m][1] * alpha[m][1] + sum[m][1];
                }
                wait();
            }};
        }
        while key + 64 <= end {
            tile_step_q128!(false);
            key += 64;
            vp = vp.wrapping_add(64 * 64);
        }
        while key < end {
            tile_step_q128!(true);
            key += 64;
            vp = vp.wrapping_add(64 * 64);
        }
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 128;
        let copy_row = tid / 8;
        let copy_lane = tid % 8;
        let copy_col = copy_lane * 8;
        let mut norm = [[0.0f32; 2]; 2];
        for m in 0..2 {
            denominator[m][0] += shuffle(denominator[m][0], 1);
            denominator[m][0] += shuffle(denominator[m][0], 2);
            denominator[m][1] += shuffle(denominator[m][1], 1);
            denominator[m][1] += shuffle(denominator[m][1], 2);
            norm[m] = [reciprocal(denominator[m][0]), reciprocal(denominator[m][1])];
            let r0 = warp * 32 + (m as u32) * 16 + (lane >> 2);
            let r1 = r0 + 8;
            if lane & 3 == 0 {
                if qstart + r0 < p.rows {
                    p.lse
                        .add((head * p.rows + qstart + r0) as usize)
                        .write(peak[m][0] * scale + logarithm(denominator[m][0]));
                }
                if qstart + r1 < p.rows {
                    p.lse
                        .add((head * p.rows + qstart + r1) as usize)
                        .write(peak[m][1] * scale + logarithm(denominator[m][1]));
                }
            }
        }
        macro_rules! stage_slice {
            ($m:literal, $group:literal) => {{
                let base = sm + (warp * 2 + $m) * 2048 + $group * 1024 + (lane ^ $group) * 16;
                store_shared4(
                    base,
                    [
                        pack::<false>(
                            output[$m][$group * 4][0] * norm[$m][0],
                            output[$m][$group * 4][1] * norm[$m][0],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 1][0] * norm[$m][0],
                            output[$m][$group * 4 + 1][1] * norm[$m][0],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 2][0] * norm[$m][0],
                            output[$m][$group * 4 + 2][1] * norm[$m][0],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 3][0] * norm[$m][0],
                            output[$m][$group * 4 + 3][1] * norm[$m][0],
                        ),
                    ],
                );
                store_shared4(
                    base + 512,
                    [
                        pack::<false>(
                            output[$m][$group * 4][2] * norm[$m][1],
                            output[$m][$group * 4][3] * norm[$m][1],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 1][2] * norm[$m][1],
                            output[$m][$group * 4 + 1][3] * norm[$m][1],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 2][2] * norm[$m][1],
                            output[$m][$group * 4 + 2][3] * norm[$m][1],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 3][2] * norm[$m][1],
                            output[$m][$group * 4 + 3][3] * norm[$m][1],
                        ),
                    ],
                );
            }};
        }
        stage_slice!(0, 0);
        stage_slice!(0, 1);
        stage_slice!(1, 0);
        stage_slice!(1, 1);
        barrier();
        macro_rules! write_output_q128 {
            ($step:expr) => {{
                let row = copy_row + $step * 16;
                if qstart + row < p.rows {
                    let base = sm
                        + (row / 16) * 2048
                        + (copy_lane / 4) * 1024
                        + ((row / 8) & 1) * 512
                        + (copy_lane & 3) * 4;
                    let source = ((row & 7) * 4) ^ (copy_lane / 4);
                    let values = [
                        load_shared(base + source * 16),
                        load_shared(base + (source ^ 1) * 16),
                        load_shared(base + (source ^ 2) * 16),
                        load_shared(base + (source ^ 3) * 16),
                    ];
                    let dst = p.out.wrapping_add(
                        ((qstart + row) as usize * p.q_heads as usize + head as usize) * 64
                            + copy_col as usize,
                    );
                    store_global4(dst, values);
                }
            }};
        }
        eight!(write_output_q128);
    }
}

/// # Safety
/// Heads have 96 F16 columns; launch uses 128 threads and 36864 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d96_bidirectional_f16(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        attention::<96, 12, 1, 96, true, true, true>(
            resolve_position(p),
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Gate reference has 96 F16 columns; launch uses 128 threads and 36864 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d96_bidirectional_f16_reload(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        attention::<96, 12, 1, 96, true, true, false>(
            resolve_position(p),
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Gate reference has 96 F16 columns; launch uses 128 threads and 49152 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d96_bidirectional_f16_padded(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        attention::<128, 16, 1, 96, true, true, false>(
            resolve_position(p),
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Global heads have 72 columns; launch uses 128 threads and 49152 shared bytes (FP16 on Turing, BF16 on sm80+).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d72_bidirectional(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        attention::<128, 16, 1, 72, SM75_F16, true, false>(
            resolve_position(p),
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Blocks cover [origin + start, origin + start + rows, 2]; Turing uses FP16 and 65536 shared bytes, BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_blocks(
    p: Attention,
    keys: u32,
    window: u32,
    scale: f32,
    blocks: *const u32,
    origin: u32,
) {
    unsafe {
        let p = resolve_position(p);
        attention::<256, 32, 5, 256, SM75_F16, true, false>(
            p, keys, window, 0, scale, blocks, origin,
        );
    }
}

#[inline(always)]
unsafe fn block_bounds(
    p: Attention,
    row: u32,
    window: u32,
    blocks: *const u32,
    origin: u32,
) -> [u32; 2] {
    if row >= p.rows {
        return [0, 0];
    }
    let q = p.start + row;
    unsafe {
        let index = (origin + q) as usize * 2;
        [
            q.saturating_sub(window),
            core::cmp::max(q + 1, (*blocks.add(index + 1)).saturating_sub(origin)),
        ]
    }
}

/// # Safety
/// All prefix keys are populated; launch uses 128 threads and 49152 shared bytes (FP16 on Turing, BF16 on sm80+).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128_prefix(p: Attention, prefix: u32) {
    unsafe {
        let p = resolve_position(p);
        attention::<128, 16, 2, 128, SM75_F16, true, false>(
            p,
            prefix.max(p.start + p.rows),
            prefix,
            0,
            core::f32::consts::FRAC_1_SQRT_2 / 8.0,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Window is an inclusive left distance; Turing uses FP16 and 65536 shared bytes, BF16 targets use 98304 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_window(
    p: Attention,
    window: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention::<256, 32, 3, 256, SM75_F16, true, false>(
            p,
            p.start + p.rows,
            window,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Window is an inclusive left distance; launch uses 128 threads and 49152 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128_window(p: Attention, window: u32) {
    unsafe {
        let p = resolve_position(p);
        attention::<128, 16, 3, 128, SM75_F16, true, false>(
            p,
            p.start + p.rows,
            window,
            0,
            core::f32::consts::FRAC_1_SQRT_2 / 8.0,
            core::ptr::null(),
            0,
        );
    }
}

#[inline(always)]
unsafe fn attention<
    const D: usize,
    const OUTPUT: usize,
    const MODE: u32,
    const L: usize,
    const F16: bool,
    const RESIDUAL: bool,
    const REUSE_Q: bool,
>(
    p: Attention,
    end: u32,
    prefix: u32,
    right: u32,
    scale: f32,
    blocks: *const u32,
    origin: u32,
) {
    const { assert!(MODE != 7 || D == 128) };
    unsafe {
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 64;
        let diagonal = p.start + qstart;
        let sk = sm + (128 * D) as u32;
        #[cfg(ff_sm75)]
        let sv = if D == 256 { sk } else { sm + (256 * D) as u32 };
        #[cfg(not(ff_sm75))]
        let sv = sm + (256 * D) as u32;
        let stop = if MODE == 5 {
            block_bounds(p, (qstart + 63).min(p.rows - 1), prefix, blocks, origin)[1].min(end)
        } else if MODE == 1 || MODE == 7 {
            end
        } else if MODE == 6 {
            end.min(diagonal + 64 + right)
        } else if MODE == 2 {
            end.min(prefix.max(diagonal + 64))
        } else {
            end.min(diagonal + 64)
        };
        let interior = if MODE == 5 {
            block_bounds(p, qstart, prefix, blocks, origin)[1].min(end)
        } else if MODE == 1 || MODE == 7 {
            end
        } else if MODE == 6 {
            end.min(diagonal + right)
        } else if MODE == 2 {
            end.min(prefix.max(diagonal))
        } else {
            end.min(diagonal)
        };
        let copy_width = if D == 96 { 4 } else { D as u32 / 8 };
        let copy_row = tid / copy_width;
        let copy_lane = tid % copy_width;
        let copy_col = copy_lane * 8;
        let copy_shared = [
            address(0, copy_row, copy_col, D as u32),
            address(0, copy_row + 1024 / D as u32, copy_col, D as u32),
        ];
        let kv = (head / p.group) as usize * p.capacity as usize * L;
        let first = if MODE == 5 {
            block_bounds(p, qstart, prefix, blocks, origin)[0] / 64 * 64
        } else if MODE == 3 || MODE == 6 {
            diagonal.saturating_sub(prefix) / 64 * 64
        } else {
            0
        };
        #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
        let mut kp =
            p.k.wrapping_add(kv + (first + copy_row) as usize * L + copy_col as usize);
        #[cfg(any(ff_sm80, ff_sm86, ff_sm120))]
        let kp =
            p.k.wrapping_add(kv + (first + copy_row) as usize * L + copy_col as usize);
        #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
        let mut vp =
            p.v.wrapping_add(kv + (first + copy_row) as usize * L + copy_col as usize);
        let q_rows_copy = if MODE == 7 { prefix } else { p.rows };
        macro_rules! copy_q {
            ($i:expr) => {{
                let row = copy_row
                    + if D == 96 {
                        ($i % 2) * 32
                    } else {
                        $i * (1024 / D as u32)
                    };
                let col = copy_col + if D == 96 { ($i / 2) * 32 } else { 0 };
                copy(
                    if D == 96 {
                        sm + copy_shared[0] + $i * 2048
                    } else {
                        sm + copy_shared[$i % 2] + ($i / 2) * 4096
                    },
                    p.q.wrapping_add(
                        (qstart + row) as usize * p.q_stride as usize
                            + head as usize * L
                            + col as usize,
                    ),
                    qstart + row < q_rows_copy && copy_col < L as u32,
                );
            }};
        }
        if D == 256 {
            #[cfg(ff_sm75)]
            {
                let mut i = 0u32;
                while i < 16 {
                    let row = copy_row + i * 4;
                    let d_base = if (i & 1) == 0 {
                        copy_shared[0]
                    } else {
                        copy_shared[1]
                    };
                    let d_off = d_base + (i >> 1) * 4096;
                    copy(
                        sm + d_off,
                        p.q.wrapping_add(
                            (qstart + row) as usize * p.q_stride as usize
                                + head as usize * L
                                + copy_col as usize,
                        ),
                        qstart + row < p.rows && copy_col < L as u32,
                    );
                    asm!("add.u32 {i}, {i}, 1;", i = inout(reg32) i, options(nomem, nostack));
                }
            }
            #[cfg(not(ff_sm75))]
            sixteen!(copy_q);
        } else if D == 64 {
            four!(copy_q);
        } else if D == 96 {
            six!(copy_q);
        } else {
            eight!(copy_q);
        }
        if MODE == 7 {
            copy_kv_rows::<128, L, true>(
                [sk + copy_shared[0], sk + copy_shared[1]],
                p.k.wrapping_add(kv),
                blocks,
                first + copy_row,
                end,
                copy_col,
            );
        } else {
            copy_kv::<D, L, true>(
                [sk + copy_shared[0], sk + copy_shared[1]],
                kp,
                first + copy_row,
                end,
                copy_col,
            );
        }
        commit();
        wait();
        let qr = warp * 16 + (lane & 15);
        let qc = (lane >> 4) * 8;
        let kr = (lane & 7) + (lane >> 4) * 8;
        let kc = ((lane >> 3) & 1) * 8;
        let vr = lane & 15;
        let vc = (lane >> 4) * 8;
        let qb = [
            address(sm, qr, qc, D as u32),
            address(sm, qr, qc + 16, D as u32),
            address(sm, qr, qc + 32, D as u32),
            address(sm, qr, qc + 48, D as u32),
        ];
        let kb = [
            address(sk, kr, kc, D as u32),
            address(sk, kr, kc + 16, D as u32),
            address(sk, kr, kc + 32, D as u32),
            address(sk, kr, kc + 48, D as u32),
        ];
        let vb = [
            address(sv, vr, vc, D as u32),
            address(sv, vr, vc + 16, D as u32),
            address(sv, vr, vc + 32, D as u32),
            address(sv, vr, vc + 48, D as u32),
        ];
        let mut queries = [[0u32; 4]; 16];
        let reuse_piped_q = cfg!(ff_sm120) && D == 128 && MODE == 1 && L == 128 && !RESIDUAL;
        if reuse_piped_q {
            macro_rules! load_query {
                ($i:literal) => {
                    queries[$i] = ld4::<{ ($i / 4) * 128 }>(qb[$i % 4]);
                };
            }
            eight!(load_query);
        } else if REUSE_Q {
            queries[0] = ld4::<0>(qb[0]);
            queries[1] = ld4::<0>(qb[1]);
            queries[2] = ld4::<4096>(qb[0]);
            queries[3] = ld4::<4096>(qb[1]);
            queries[4] = ld4::<8192>(qb[0]);
            queries[5] = ld4::<8192>(qb[1]);
        }
        let mut output = [[0.0f32; 4]; OUTPUT];
        let mut peak = [f32::NEG_INFINITY; 2];
        let mut denominator = [0.0f32; 2];
        #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
        let r0 = warp * 16 + (lane >> 2);
        #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
        let r1 = r0 + 8;
        let mut key = first;
        macro_rules! tile_step {
            ($masked:expr) => {{
                #[cfg(any(ff_sm80, ff_sm86, ff_sm120))]
                {
                    let (tid_v, head_v, sm_v): (u32, u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_v, h = out(reg32) head_v, s = out(reg32) sm_v);
                    let cw = if D == 96 { 4 } else { D as u32 / 8 };
                    let cr = tid_v / cw;
                    let cc = (tid_v % cw) * 8;
                    let cs0 = address(0, cr, cc, D as u32);
                    let cs1 = if D == 128 {
                        cs0 + 2048
                    } else {
                        address(0, cr + 1024 / D as u32, cc, D as u32)
                    };
                    let sv_base = sm_v + (256 * D) as u32;
                    let kv_v = (head_v / p.group) as usize * p.capacity as usize * L;
                    if MODE == 7 {
                        copy_kv_rows::<128, L, $masked>(
                            [sv_base + cs0, sv_base + cs1],
                            p.v.wrapping_add(kv_v),
                            blocks,
                            key + cr,
                            end,
                            cc,
                        );
                    } else {
                        let vp_v =
                            p.v.wrapping_add(kv_v + (key + cr) as usize * L + cc as usize);
                        copy_kv::<D, L, $masked>(
                            [sv_base + cs0, sv_base + cs1],
                            vp_v,
                            key + cr,
                            end,
                            cc,
                        );
                    }
                    commit();
                }
                #[cfg(not(any(ff_sm75, ff_sm80, ff_sm86, ff_sm120)))]
                {
                    if MODE == 7 {
                        copy_kv_rows::<128, L, $masked>(
                            [sv + copy_shared[0], sv + copy_shared[1]],
                            p.v.wrapping_add(kv),
                            blocks,
                            key + copy_row,
                            end,
                            copy_col,
                        );
                    } else {
                        copy_kv::<D, L, $masked>(
                            [sv + copy_shared[0], sv + copy_shared[1]],
                            vp,
                            key + copy_row,
                            end,
                            copy_col,
                        );
                    }
                    commit();
                }
                #[cfg(ff_sm75)]
                if D != 256 {
                    if MODE == 7 {
                        copy_kv_rows::<128, L, $masked>(
                            [sv + copy_shared[0], sv + copy_shared[1]],
                            p.v.wrapping_add(kv),
                            blocks,
                            key + copy_row,
                            end,
                            copy_col,
                        );
                    } else {
                        copy_kv::<D, L, $masked>(
                            [sv + copy_shared[0], sv + copy_shared[1]],
                            vp,
                            key + copy_row,
                            end,
                            copy_col,
                        );
                    }
                    commit();
                }
                #[cfg(ff_sm75)]
                let (qb0_d256, kb0_d256) = if D == 256 {
                    let (tid_q, sm_q): (u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_q, s = out(reg32) sm_q);
                    let lq = tid_q & 31;
                    let wq = tid_q >> 5;
                    let qrq = wq * 16 + (lq & 15);
                    let qcq = (lq >> 4) * 8;
                    let krq = (lq & 7) + (lq >> 4) * 8;
                    let kcq = ((lq >> 3) & 1) * 8;
                    (
                        address(sm_q, qrq, qcq, 256),
                        address(sm_q + 32768, krq, kcq, 256),
                    )
                } else {
                    (qb[0], kb[0])
                };
                let mut scores = [[0.0f32; 4]; 8];
                macro_rules! qk_step {
                    ($inner:expr) => {{
                        let a = if REUSE_Q {
                            queries[$inner]
                        } else if D == 96 {
                            ld4::<{ ($inner / 2) * 4096 }>(qb[$inner % 2])
                        } else {
                            #[cfg(ff_sm75)]
                            let q_addr = if D == 256 {
                                qb0_d256 ^ ((($inner % 4) as u32) * 32)
                            } else {
                                qb[$inner % 4]
                            };
                            #[cfg(not(ff_sm75))]
                            let q_addr = qb[$inner % 4];
                            ld4::<{ ($inner / 4) * 128 }>(q_addr)
                        };
                        macro_rules! qk_pair {
                            ($pair:expr) => {{
                                let b = if D == 256 {
                                    #[cfg(ff_sm75)]
                                    let k_addr = kb0_d256 ^ ((($inner % 4) as u32) * 32);
                                    #[cfg(not(ff_sm75))]
                                    let k_addr = kb[$inner % 4];
                                    ld4::<{ ($inner / 4) * 128 + $pair * 8192 }>(k_addr)
                                } else if D == 64 {
                                    ld4::<{ $pair * 2048 }>(kb[$inner % 4])
                                } else if D == 96 {
                                    ld4::<{ ($inner / 2) * 4096 + $pair * 1024 }>(kb[$inner % 2])
                                } else {
                                    ld4::<{ ($inner / 4) * 128 + $pair * 4096 }>(kb[$inner % 4])
                                };
                                scores[$pair * 2] = mma::<F16>(a, [b[0], b[1]], scores[$pair * 2]);
                                scores[$pair * 2 + 1] =
                                    mma::<F16>(a, [b[2], b[3]], scores[$pair * 2 + 1]);
                            }};
                        }
                        four!(qk_pair);
                    }};
                }
                #[cfg(ff_sm80)]
                let piped_attention = D == 128 && L != 96 && !REUSE_Q;
                #[cfg(ff_sm120)]
                let piped_attention = (D == 128 || D == 256) && L != 96 && !REUSE_Q;
                #[cfg(ff_sm86)]
                let piped_attention = D == 128 && L != 96 && !RESIDUAL && !REUSE_Q;
                #[cfg(any(ff_sm80, ff_sm86, ff_sm120))]
                if piped_attention {
                    let (tid_q, sm_q): (u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_q, s = out(reg32) sm_q);
                    let lq = tid_q & 31;
                    let wq = tid_q >> 5;
                    let qb0_rel = address(0, wq * 16 + (lq & 15), (lq >> 4) * 8, D as u32);
                    let kb0_rel =
                        address(0, (lq & 7) + (lq >> 4) * 8, ((lq >> 3) & 1) * 8, D as u32);
                    let qb_addr = |k: u32| sm_q + (qb0_rel ^ (k * 32));
                    let kb_addr = |k: u32| sm_q + (kb0_rel ^ (k * 32));
                    macro_rules! qk_pipe_pairs012 {
                        ($inner:literal, $stride:literal, $kbase:literal, $a:ident, $b:ident) => {{
                            scores[0] = mma::<F16>($a, [$b[0], $b[1]], scores[0]);
                            let b1 = ld4::<{ $kbase + ($inner / 4) * 128 + $stride }>(kb_addr(
                                $inner % 4,
                            ));
                            scores[1] = mma::<F16>($a, [$b[2], $b[3]], scores[1]);
                            scores[2] = mma::<F16>($a, [b1[0], b1[1]], scores[2]);
                            let b2 = ld4::<{ $kbase + ($inner / 4) * 128 + 2 * $stride }>(kb_addr(
                                $inner % 4,
                            ));
                            scores[3] = mma::<F16>($a, [b1[2], b1[3]], scores[3]);
                            scores[4] = mma::<F16>($a, [b2[0], b2[1]], scores[4]);
                            let b3 = ld4::<{ $kbase + ($inner / 4) * 128 + 3 * $stride }>(kb_addr(
                                $inner % 4,
                            ));
                            scores[5] = mma::<F16>($a, [b2[2], b2[3]], scores[5]);
                            $b = b3;
                        }};
                    }
                    macro_rules! qk_step_pipe {
                        ($inner:literal, $next:literal, $stride:literal, $kbase:literal, $a:ident, $b:ident) => {{
                            qk_pipe_pairs012!($inner, $stride, $kbase, $a, $b);
                            scores[6] = mma::<F16>($a, [$b[0], $b[1]], scores[6]);
                            let b_next =
                                ld4::<{ $kbase + ($next / 4) * 128 }>(kb_addr($next % 4));
                            scores[7] = mma::<F16>($a, [$b[2], $b[3]], scores[7]);
                            $a = if reuse_piped_q {
                                queries[$next]
                            } else {
                                ld4::<{ ($next / 4) * 128 }>(qb_addr($next % 4))
                            };
                            $b = b_next;
                        }};
                        ($inner:literal, $stride:literal, $kbase:literal, $a:ident, $b:ident) => {{
                            qk_pipe_pairs012!($inner, $stride, $kbase, $a, $b);
                            scores[6] = mma::<F16>($a, [$b[0], $b[1]], scores[6]);
                            scores[7] = mma::<F16>($a, [$b[2], $b[3]], scores[7]);
                        }};
                    }
                    if D == 256 {
                        let mut a_cur = ld4::<0>(qb_addr(0));
                        let mut b_cur = ld4::<32768>(kb_addr(0));
                        qk_step_pipe!(0, 1, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(1, 2, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(2, 3, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(3, 4, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(4, 5, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(5, 6, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(6, 7, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(7, 8, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(8, 9, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(9, 10, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(10, 11, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(11, 12, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(12, 13, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(13, 14, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(14, 15, 8192, 32768, a_cur, b_cur);
                        qk_step_pipe!(15, 8192, 32768, a_cur, b_cur);
                    } else {
                        let mut a_cur = if reuse_piped_q {
                            queries[0]
                        } else {
                            ld4::<0>(qb_addr(0))
                        };
                        let mut b_cur = ld4::<16384>(kb_addr(0));
                        qk_step_pipe!(0, 1, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(1, 2, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(2, 3, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(3, 4, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(4, 5, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(5, 6, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(6, 7, 4096, 16384, a_cur, b_cur);
                        qk_step_pipe!(7, 4096, 16384, a_cur, b_cur);
                    }
                } else if D == 256 {
                    sixteen!(qk_step);
                } else if D == 64 {
                    four!(qk_step);
                } else if D == 96 {
                    six!(qk_step);
                } else {
                    eight!(qk_step);
                }
                #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
                if D == 256 {
                    sixteen!(qk_step);
                } else if D == 64 {
                    four!(qk_step);
                } else if D == 96 {
                    six!(qk_step);
                } else {
                    eight!(qk_step);
                }
                wait();
                let next_key = key + 64;
                #[cfg(not(any(ff_sm75, ff_sm80, ff_sm86, ff_sm120)))]
                if MODE != 7 {
                    kp = kp.wrapping_add(64 * L);
                }
                #[cfg(ff_sm75)]
                if D == 256 {
                    let (tid_v, head_v, sm_v): (u32, u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_v, h = out(reg32) head_v, s = out(reg32) sm_v);
                    let cr = tid_v >> 5;
                    let cc = (tid_v & 31) << 3;
                    let cs0 = address(0, cr, cc, 256);
                    let cs1 = address(0, cr + 4, cc, 256);
                    let sv_base = sm_v + 32768;
                    let kv_v = (head_v / p.group) as usize * p.capacity as usize * L;
                    let vp_v = p.v.wrapping_add(kv_v + (key + cr) as usize * L + cc as usize);
                    copy_kv::<D, L, $masked>(
                        [sv_base + cs0, sv_base + cs1],
                        vp_v,
                        key + cr,
                        end,
                        cc,
                    );
                    commit();
                    wait();
                } else {
                    if MODE != 7 {
                        kp = kp.wrapping_add(64 * L);
                    }
                    if next_key < stop {
                        let destinations = [sk + copy_shared[0], sk + copy_shared[1]];
                        if MODE == 7 {
                            if next_key + 64 <= end {
                                copy_kv_rows::<128, L, false>(
                                    destinations,
                                    p.k.wrapping_add(kv),
                                    blocks,
                                    next_key + copy_row,
                                    end,
                                    copy_col,
                                );
                            } else {
                                copy_kv_rows::<128, L, true>(
                                    destinations,
                                    p.k.wrapping_add(kv),
                                    blocks,
                                    next_key + copy_row,
                                    end,
                                    copy_col,
                                );
                            }
                        } else if next_key + 64 <= end {
                            copy_kv::<D, L, false>(
                                destinations,
                                kp,
                                next_key + copy_row,
                                end,
                                copy_col,
                            );
                        } else {
                            copy_kv::<D, L, true>(
                                destinations,
                                kp,
                                next_key + copy_row,
                                end,
                                copy_col,
                            );
                        }
                        commit();
                    }
                }
                #[cfg(any(ff_sm80, ff_sm86, ff_sm120))]
                if next_key < stop {
                    let (tid_k, head_k, sm_k): (u32, u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_k, h = out(reg32) head_k, s = out(reg32) sm_k);
                    let cw = if D == 96 { 4 } else { D as u32 / 8 };
                    let cr = tid_k / cw;
                    let cc = (tid_k % cw) * 8;
                    let cs0 = address(0, cr, cc, D as u32);
                    let cs1 = if D == 128 {
                        cs0 + 2048
                    } else {
                        address(0, cr + 1024 / D as u32, cc, D as u32)
                    };
                    let sk_base = sm_k + (128 * D) as u32;
                    let destinations = [sk_base + cs0, sk_base + cs1];
                    let kv_k = (head_k / p.group) as usize * p.capacity as usize * L;
                    if MODE == 7 {
                        let kp_plane = p.k.wrapping_add(kv_k);
                        if next_key + 64 <= end {
                            copy_kv_rows::<128, L, false>(
                                destinations,
                                kp_plane,
                                blocks,
                                next_key + cr,
                                end,
                                cc,
                            );
                        } else {
                            copy_kv_rows::<128, L, true>(
                                destinations,
                                kp_plane,
                                blocks,
                                next_key + cr,
                                end,
                                cc,
                            );
                        }
                    } else {
                        let kp_k = p
                            .k
                            .wrapping_add(kv_k + (next_key + cr) as usize * L + cc as usize);
                        if next_key + 64 <= end {
                            copy_kv::<D, L, false>(destinations, kp_k, next_key + cr, end, cc);
                        } else {
                            copy_kv::<D, L, true>(destinations, kp_k, next_key + cr, end, cc);
                        }
                    }
                    commit();
                }
                #[cfg(not(any(ff_sm75, ff_sm80, ff_sm86, ff_sm120)))]
                if next_key < stop {
                    let destinations = [sk + copy_shared[0], sk + copy_shared[1]];
                    if MODE == 7 {
                        if next_key + 64 <= end {
                            copy_kv_rows::<128, L, false>(
                                destinations,
                                p.k.wrapping_add(kv),
                                blocks,
                                next_key + copy_row,
                                end,
                                copy_col,
                            );
                        } else {
                            copy_kv_rows::<128, L, true>(
                                destinations,
                                p.k.wrapping_add(kv),
                                blocks,
                                next_key + copy_row,
                                end,
                                copy_col,
                            );
                        }
                    } else if next_key + 64 <= end {
                        copy_kv::<D, L, false>(
                            destinations,
                            kp,
                            next_key + copy_row,
                            end,
                            copy_col,
                        );
                    } else {
                        copy_kv::<D, L, true>(destinations, kp, next_key + copy_row, end, copy_col);
                    }
                    commit();
                }
                let mut next = peak;
                #[cfg(ff_sm75)]
                let (lane_m, hi0, hi1, lo0, lo1) = if D == 256 {
                    let (tid_m, tile_m): (u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x;", t = out(reg32) tid_m, b = out(reg32) tile_m);
                    let lm = tid_m & 31;
                    let wm = tid_m >> 5;
                    let r0m = wm * 16 + (lm >> 2);
                    let r1m = r0m + 8;
                    let qsm = tile_m * 64;
                    let diagm = p.start + qsm;
                    let upper_m = |row: u32| {
                        if MODE == 5 {
                            block_bounds(p, qsm + row, prefix, blocks, origin)[1].min(end)
                        } else if MODE == 1 || MODE == 7 {
                            end
                        } else if MODE == 2 {
                            prefix.max(diagm + row + 1).min(end)
                        } else if MODE == 6 {
                            (diagm + row + 1 + right).min(end)
                        } else {
                            (diagm + row + 1).min(end)
                        }
                    };
                    if MODE == 5 {
                        let [l0, u0] = block_bounds(p, qsm + r0m, prefix, blocks, origin);
                        let [l1, u1] = block_bounds(p, qsm + r1m, prefix, blocks, origin);
                        (lm, u0.min(end), u1.min(end), l0, l1)
                    } else {
                        (
                            lm,
                            upper_m(r0m),
                            upper_m(r1m),
                            (diagm + r0m).saturating_sub(prefix),
                            (diagm + r1m).saturating_sub(prefix),
                        )
                    }
                } else {
                    let upper = |row: u32| {
                        if MODE == 5 {
                            block_bounds(p, qstart + row, prefix, blocks, origin)[1].min(end)
                        } else if MODE == 1 || MODE == 7 {
                            end
                        } else if MODE == 2 {
                            prefix.max(diagonal + row + 1).min(end)
                        } else if MODE == 6 {
                            (diagonal + row + 1 + right).min(end)
                        } else {
                            (diagonal + row + 1).min(end)
                        }
                    };
                    if MODE == 5 {
                        let [l0, u0] = block_bounds(p, qstart + r0, prefix, blocks, origin);
                        let [l1, u1] = block_bounds(p, qstart + r1, prefix, blocks, origin);
                        (lane, u0.min(end), u1.min(end), l0, l1)
                    } else {
                        (
                            lane,
                            upper(r0),
                            upper(r1),
                            (diagonal + r0).saturating_sub(prefix),
                            (diagonal + r1).saturating_sub(prefix),
                        )
                    }
                };
                #[cfg(any(ff_sm80, ff_sm86, ff_sm120))]
                let (lane_m, r0_m, r1_m, qstart_m, diagonal_m) =
                    if $masked || MODE == 3 || MODE == 5 || MODE == 6 {
                        let (tid_m, tile_m): (u32, u32);
                        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x;",
                            t = out(reg32) tid_m, b = out(reg32) tile_m);
                        let lane_m = tid_m & 31;
                        let warp_m = tid_m >> 5;
                        let r0_m = warp_m * 16 + (lane_m >> 2);
                        let qstart_m = tile_m * 64;
                        (lane_m, r0_m, r0_m + 8, qstart_m, p.start + qstart_m)
                    } else {
                        (0u32, 0u32, 0u32, 0u32, 0u32)
                    };
                #[cfg(not(any(ff_sm75, ff_sm80, ff_sm86, ff_sm120)))]
                let (lane_m, r0_m, r1_m, qstart_m, diagonal_m) =
                    (lane, r0, r1, qstart, diagonal);
                #[cfg(not(ff_sm75))]
                let upper = |row: u32| {
                    if MODE == 5 {
                        block_bounds(p, qstart_m + row, prefix, blocks, origin)[1].min(end)
                    } else if MODE == 1 || MODE == 7 {
                        end
                    } else if MODE == 2 {
                        prefix.max(diagonal_m + row + 1).min(end)
                    } else if MODE == 6 {
                        (diagonal_m + row + 1 + right).min(end)
                    } else {
                        (diagonal_m + row + 1).min(end)
                    }
                };
                macro_rules! mask_max {
                    ($n:expr) => {{
                        if $masked || MODE == 3 || MODE == 5 {
                            let col = key + $n * 8 + (lane_m & 3) * 2;
                            #[cfg(ff_sm75)]
                            {
                                if col >= hi0 {
                                    scores[$n][0] = f32::NEG_INFINITY;
                                }
                                if col + 1 >= hi0 {
                                    scores[$n][1] = f32::NEG_INFINITY;
                                }
                                if col >= hi1 {
                                    scores[$n][2] = f32::NEG_INFINITY;
                                }
                                if col + 1 >= hi1 {
                                    scores[$n][3] = f32::NEG_INFINITY;
                                }
                            }
                            #[cfg(not(ff_sm75))]
                            {
                                if col >= upper(r0_m) {
                                    scores[$n][0] = f32::NEG_INFINITY;
                                }
                                if col + 1 >= upper(r0_m) {
                                    scores[$n][1] = f32::NEG_INFINITY;
                                }
                                if col >= upper(r1_m) {
                                    scores[$n][2] = f32::NEG_INFINITY;
                                }
                                if col + 1 >= upper(r1_m) {
                                    scores[$n][3] = f32::NEG_INFINITY;
                                }
                            }
                        }
                        if MODE == 3 || MODE == 5 || MODE == 6 {
                            let col = key + $n * 8 + (lane_m & 3) * 2;
                            #[cfg(ff_sm75)]
                            let (l0, l1) = (lo0, lo1);
                            #[cfg(not(ff_sm75))]
                            let l0 = if MODE == 5 {
                                block_bounds(p, qstart_m + r0_m, prefix, blocks, origin)[0]
                            } else {
                                (diagonal_m + r0_m).saturating_sub(prefix)
                            };
                            #[cfg(not(ff_sm75))]
                            let l1 = if MODE == 5 {
                                block_bounds(p, qstart_m + r1_m, prefix, blocks, origin)[0]
                            } else {
                                (diagonal_m + r1_m).saturating_sub(prefix)
                            };
                            if col < l0 {
                                scores[$n][0] = f32::NEG_INFINITY;
                            }
                            if col + 1 < l0 {
                                scores[$n][1] = f32::NEG_INFINITY;
                            }
                            if col < l1 {
                                scores[$n][2] = f32::NEG_INFINITY;
                            }
                            if col + 1 < l1 {
                                scores[$n][3] = f32::NEG_INFINITY;
                            }
                        }
                        next[0] = maximum(next[0], maximum(scores[$n][0], scores[$n][1]));
                        next[1] = maximum(next[1], maximum(scores[$n][2], scores[$n][3]));
                    }};
                }
                eight!(mask_max);
                next[0] = maximum(next[0], shuffle(next[0], 1));
                next[0] = maximum(next[0], shuffle(next[0], 2));
                next[1] = maximum(next[1], shuffle(next[1], 1));
                next[1] = maximum(next[1], shuffle(next[1], 2));
                let mut negative_peak = [
                    -next[0] * (core::f32::consts::LOG2_E * scale),
                    -next[1] * (core::f32::consts::LOG2_E * scale),
                ];
                let mut alpha = [
                    probability::<{ D }>(peak[0] - next[0], 0.0, scale),
                    probability::<{ D }>(peak[1] - next[1], 0.0, scale),
                ];
                if MODE == 3 || MODE == 5 || MODE == 6 {
                    for row in 0..2 {
                        if next[row] == f32::NEG_INFINITY {
                            negative_peak[row] = 0.0;
                            alpha[row] = 0.0;
                        }
                    }
                }
                macro_rules! rescale {
                    ($n:expr) => {{
                        output[$n][0] *= alpha[0];
                        output[$n][1] *= alpha[0];
                        output[$n][2] *= alpha[1];
                        output[$n][3] *= alpha[1];
                    }};
                }
                macro_rules! standard_softmax_pv {
                    () => {{
                        #[cfg(ff_sm75)]
                        if D == 256 {
                            thirty_two!(rescale);
                            let mut sum = [0.0f32; 2];
                            let mut packed = [[0u32; 4]; 4];
                            macro_rules! probabilities_d256 {
                                ($n:expr) => {{
                                    let p0 = {
                                        let x = probability::<{ D }>(
                                            scores[$n][0],
                                            negative_peak[0],
                                            scale,
                                        );
                                        let y = probability::<{ D }>(
                                            scores[$n][1],
                                            negative_peak[0],
                                            scale,
                                        );
                                        sum[0] += x + y;
                                        pack::<F16>(x, y)
                                    };
                                    let p1 = {
                                        let x = probability::<{ D }>(
                                            scores[$n][2],
                                            negative_peak[1],
                                            scale,
                                        );
                                        let y = probability::<{ D }>(
                                            scores[$n][3],
                                            negative_peak[1],
                                            scale,
                                        );
                                        sum[1] += x + y;
                                        pack::<F16>(x, y)
                                    };
                                    packed[$n / 2][($n % 2) * 2] = p0;
                                    packed[$n / 2][($n % 2) * 2 + 1] = p1;
                                }};
                            }
                            eight!(probabilities_d256);
                            denominator[0] = denominator[0] * alpha[0] + sum[0];
                            denominator[1] = denominator[1] * alpha[1] + sum[1];
                            peak = next;
                            let (tid_p, sm_p): (u32, u32);
                            asm!("mov.u32 {t}, %tid.x; mov.u32 {s}, attention_shared;",
                                t = out(reg32) tid_p, s = out(reg32) sm_p);
                            let lp = tid_p & 31;
                            let dep = (packed[0][0]
                                ^ packed[0][1]
                                ^ packed[0][2]
                                ^ packed[0][3]
                                ^ packed[1][0]
                                ^ packed[1][1]
                                ^ packed[1][2]
                                ^ packed[1][3]
                                ^ packed[2][0]
                                ^ packed[2][1]
                                ^ packed[2][2]
                                ^ packed[2][3]
                                ^ packed[3][0]
                                ^ packed[3][1]
                                ^ packed[3][2]
                                ^ packed[3][3]
                                ^ denominator[0].to_bits()
                                ^ denominator[1].to_bits())
                                & (tid_p >> 7);
                            let vb0_d256 =
                                address(sm_p + 32768, lp & 15, (lp >> 4) * 8, 256) | dep;
                            macro_rules! pv_step_sm75_d256 {
                                ($inner:expr) => {{
                                    let a = packed[$inner];
                                    macro_rules! pv_pair_sm75_d256 {
                                        ($pair:expr) => {{
                                            let v_addr = vb0_d256 ^ ((($pair % 4) as u32) * 32);
                                            let b =
                                                ld4_trans::<{ ($pair / 4) * 128 + $inner * 8192 }>(
                                                    v_addr,
                                                );
                                            output[$pair * 2] =
                                                mma::<F16>(a, [b[0], b[1]], output[$pair * 2]);
                                            output[$pair * 2 + 1] =
                                                mma::<F16>(a, [b[2], b[3]], output[$pair * 2 + 1]);
                                        }};
                                    }
                                    sixteen!(pv_pair_sm75_d256);
                                }};
                            }
                            four!(pv_step_sm75_d256);
                        } else {
                            let mut sum = [0.0f32; 2];
                            let mut packed = [[0u32; 4]; 4];
                            let mut residual = [[0u32; 4]; 4];
                            macro_rules! probabilities {
                                ($n:expr) => {{
                                    let a = probability::<{ D }>(
                                        scores[$n][0],
                                        negative_peak[0],
                                        scale,
                                    );
                                    let b = probability::<{ D }>(
                                        scores[$n][1],
                                        negative_peak[0],
                                        scale,
                                    );
                                    let c = probability::<{ D }>(
                                        scores[$n][2],
                                        negative_peak[1],
                                        scale,
                                    );
                                    let d = probability::<{ D }>(
                                        scores[$n][3],
                                        negative_peak[1],
                                        scale,
                                    );
                                    sum[0] += a + b;
                                    sum[1] += c + d;
                                    packed[$n / 2][($n % 2) * 2] = pack::<F16>(a, b);
                                    packed[$n / 2][($n % 2) * 2 + 1] = pack::<F16>(c, d);
                                    if D <= 128 && RESIDUAL {
                                        residual[$n / 2][($n % 2) * 2] =
                                            pack_residual::<F16>(a, b, packed[$n / 2][($n % 2) * 2]);
                                        residual[$n / 2][($n % 2) * 2 + 1] = pack_residual::<F16>(
                                            c,
                                            d,
                                            packed[$n / 2][($n % 2) * 2 + 1],
                                        );
                                    }
                                }};
                            }
                            eight!(probabilities);
                            denominator[0] = denominator[0] * alpha[0] + sum[0];
                            denominator[1] = denominator[1] * alpha[1] + sum[1];
                            peak = next;
                            if D == 64 {
                                eight!(rescale);
                            } else if D == 96 {
                                eight!(rescale);
                                rescale!(8);
                                rescale!(9);
                                rescale!(10);
                                rescale!(11);
                            } else {
                                sixteen!(rescale);
                            }
                            macro_rules! pv_step {
                                ($inner:expr) => {{
                                    let a = packed[$inner];
                                    macro_rules! pv_pair {
                                        ($pair:expr) => {{
                                            let b = if D == 64 {
                                                ld4_trans::<{ $inner * 2048 }>(vb[$pair % 4])
                                            } else if D == 96 {
                                                ld4_trans::<{ ($pair / 2) * 4096 + $inner * 1024 }>(
                                                    vb[$pair % 2],
                                                )
                                            } else {
                                                ld4_trans::<{ ($pair / 4) * 128 + $inner * 4096 }>(
                                                    vb[$pair % 4],
                                                )
                                            };
                                            output[$pair * 2] =
                                                mma::<F16>(a, [b[0], b[1]], output[$pair * 2]);
                                            output[$pair * 2 + 1] =
                                                mma::<F16>(a, [b[2], b[3]], output[$pair * 2 + 1]);
                                            if D <= 128 && RESIDUAL {
                                                output[$pair * 2] = mma::<F16>(
                                                    residual[$inner],
                                                    [b[0], b[1]],
                                                    output[$pair * 2],
                                                );
                                                output[$pair * 2 + 1] = mma::<F16>(
                                                    residual[$inner],
                                                    [b[2], b[3]],
                                                    output[$pair * 2 + 1],
                                                );
                                            }
                                        }};
                                    }
                                    if D == 64 {
                                        four!(pv_pair);
                                    } else if D == 96 {
                                        six!(pv_pair);
                                    } else {
                                        eight!(pv_pair);
                                    }
                                }};
                            }
                            four!(pv_step);
                        }
                        #[cfg(not(ff_sm75))]
                        {
                            let mut sum = [0.0f32; 2];
                            let mut packed = [[0u32; 4]; 4];
                            let mut residual = [[0u32; 4]; 4];
                            macro_rules! probabilities {
                                ($n:expr) => {{
                                    let a = probability::<{ D }>(
                                        scores[$n][0],
                                        negative_peak[0],
                                        scale,
                                    );
                                    let b = probability::<{ D }>(
                                        scores[$n][1],
                                        negative_peak[0],
                                        scale,
                                    );
                                    let c = probability::<{ D }>(
                                        scores[$n][2],
                                        negative_peak[1],
                                        scale,
                                    );
                                    let d = probability::<{ D }>(
                                        scores[$n][3],
                                        negative_peak[1],
                                        scale,
                                    );
                                    sum[0] += a + b;
                                    sum[1] += c + d;
                                    packed[$n / 2][($n % 2) * 2] = pack::<F16>(a, b);
                                    packed[$n / 2][($n % 2) * 2 + 1] = pack::<F16>(c, d);
                                    if D <= 128 && RESIDUAL {
                                        residual[$n / 2][($n % 2) * 2] =
                                            pack_residual::<F16>(a, b, packed[$n / 2][($n % 2) * 2]);
                                        residual[$n / 2][($n % 2) * 2 + 1] = pack_residual::<F16>(
                                            c,
                                            d,
                                            packed[$n / 2][($n % 2) * 2 + 1],
                                        );
                                    }
                                }};
                            }
                            eight!(probabilities);
                            denominator[0] = denominator[0] * alpha[0] + sum[0];
                            denominator[1] = denominator[1] * alpha[1] + sum[1];
                            peak = next;
                            if D == 256 {
                                thirty_two!(rescale);
                            } else if D == 64 {
                                eight!(rescale);
                            } else if D == 96 {
                                eight!(rescale);
                                rescale!(8);
                                rescale!(9);
                                rescale!(10);
                                rescale!(11);
                            } else {
                                sixteen!(rescale);
                            }
                            macro_rules! pv_step {
                                ($inner:expr) => {{
                                    let a = packed[$inner];
                                    macro_rules! pv_pair {
                                        ($pair:expr) => {{
                                            let b = if D == 256 {
                                                ld4_trans::<{ ($pair / 4) * 128 + $inner * 8192 }>(
                                                    vb[$pair % 4],
                                                )
                                            } else if D == 64 {
                                                ld4_trans::<{ $inner * 2048 }>(vb[$pair % 4])
                                            } else if D == 96 {
                                                ld4_trans::<{ ($pair / 2) * 4096 + $inner * 1024 }>(
                                                    vb[$pair % 2],
                                                )
                                            } else {
                                                ld4_trans::<{ ($pair / 4) * 128 + $inner * 4096 }>(
                                                    vb[$pair % 4],
                                                )
                                            };
                                            output[$pair * 2] =
                                                mma::<F16>(a, [b[0], b[1]], output[$pair * 2]);
                                            output[$pair * 2 + 1] =
                                                mma::<F16>(a, [b[2], b[3]], output[$pair * 2 + 1]);
                                            if D <= 128 && RESIDUAL {
                                                output[$pair * 2] = mma::<F16>(
                                                    residual[$inner],
                                                    [b[0], b[1]],
                                                    output[$pair * 2],
                                                );
                                                output[$pair * 2 + 1] = mma::<F16>(
                                                    residual[$inner],
                                                    [b[2], b[3]],
                                                    output[$pair * 2 + 1],
                                                );
                                            }
                                        }};
                                    }
                                    if D == 256 {
                                        sixteen!(pv_pair);
                                    } else if D == 64 {
                                        four!(pv_pair);
                                    } else if D == 96 {
                                        six!(pv_pair);
                                    } else {
                                        eight!(pv_pair);
                                    }
                                }};
                            }
                            four!(pv_step);
                        }
                    }};
                }
                #[cfg(any(ff_sm80, ff_sm86, ff_sm120))]
                if piped_attention {
                    let (tid_p, sm_p): (u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_p, s = out(reg32) sm_p);
                    let lp = tid_p & 31;
                    let vb0_rel = address(0, lp & 15, (lp >> 4) * 8, D as u32);
                    let vb_addr = |base: u32, k: u32| sm_p + (base ^ (k * 32));
                    peak = next;
                    denominator[0] *= alpha[0];
                    denominator[1] *= alpha[1];
                    if D == 256 {
                        thirty_two!(rescale);
                    } else {
                        sixteen!(rescale);
                    }
                    let mut tile_sum = [0.0f32; 2];
                    macro_rules! pv_pack_chunk {
                        ($inner:literal) => {{
                            let a0 =
                                probability::<{ D }>(scores[$inner * 2][0], negative_peak[0], scale);
                            let b0 =
                                probability::<{ D }>(scores[$inner * 2][1], negative_peak[0], scale);
                            let pair = a0 + b0;
                            tile_sum[0] = if $inner == 0 {
                                pair
                            } else {
                                tile_sum[0] + pair
                            };
                            let p0 = pack::<F16>(a0, b0);
                            let r0 = if D <= 128 && RESIDUAL {
                                pack_residual::<F16>(a0, b0, p0)
                            } else {
                                0u32
                            };
                            let c0 =
                                probability::<{ D }>(scores[$inner * 2][2], negative_peak[1], scale);
                            let d0 =
                                probability::<{ D }>(scores[$inner * 2][3], negative_peak[1], scale);
                            let pair = c0 + d0;
                            tile_sum[1] = if $inner == 0 {
                                pair
                            } else {
                                tile_sum[1] + pair
                            };
                            let p1 = pack::<F16>(c0, d0);
                            let r1 = if D <= 128 && RESIDUAL {
                                pack_residual::<F16>(c0, d0, p1)
                            } else {
                                0u32
                            };
                            let a1 = probability::<{ D }>(
                                scores[$inner * 2 + 1][0],
                                negative_peak[0],
                                scale,
                            );
                            let b1 = probability::<{ D }>(
                                scores[$inner * 2 + 1][1],
                                negative_peak[0],
                                scale,
                            );
                            tile_sum[0] += a1 + b1;
                            let p2 = pack::<F16>(a1, b1);
                            let r2 = if D <= 128 && RESIDUAL {
                                pack_residual::<F16>(a1, b1, p2)
                            } else {
                                0u32
                            };
                            let c1 = probability::<{ D }>(
                                scores[$inner * 2 + 1][2],
                                negative_peak[1],
                                scale,
                            );
                            let d1 = probability::<{ D }>(
                                scores[$inner * 2 + 1][3],
                                negative_peak[1],
                                scale,
                            );
                            tile_sum[1] += c1 + d1;
                            let p3 = pack::<F16>(c1, d1);
                            let r3 = if D <= 128 && RESIDUAL {
                                pack_residual::<F16>(c1, d1, p3)
                            } else {
                                0u32
                            };
                            if $inner == 3 {
                                denominator[0] += tile_sum[0];
                                denominator[1] += tile_sum[1];
                            }
                            ([p0, p1, p2, p3], [r0, r1, r2, r3])
                        }};
                    }
                    macro_rules! pv_mma_lo {
                        ($pair:literal, $a:ident, $r:ident, $b:ident) => {{
                            output[$pair * 2] =
                                mma::<F16>($a, [$b[0], $b[1]], output[$pair * 2]);
                            if D <= 128 && RESIDUAL {
                                output[$pair * 2] =
                                    mma::<F16>($r, [$b[0], $b[1]], output[$pair * 2]);
                            }
                        }};
                    }
                    macro_rules! pv_mma_hi {
                        ($pair:literal, $a:ident, $r:ident, $b:ident) => {{
                            output[$pair * 2 + 1] =
                                mma::<F16>($a, [$b[2], $b[3]], output[$pair * 2 + 1]);
                            if D <= 128 && RESIDUAL {
                                output[$pair * 2 + 1] =
                                    mma::<F16>($r, [$b[2], $b[3]], output[$pair * 2 + 1]);
                            }
                        }};
                    }
                    macro_rules! pv_pair_pipe {
                        ($inner:literal, $pair:literal, $npair:literal, $stride:literal, $vbase:literal, $vb:ident, $a:ident, $r:ident, $b:ident) => {{
                            pv_mma_lo!($pair, $a, $r, $b);
                            let b_next =
                                ld4_trans::<{ $vbase + ($npair / 4) * 128 + $inner * $stride }>(
                                    vb_addr($vb, $npair % 4),
                                );
                            pv_mma_hi!($pair, $a, $r, $b);
                            $b = b_next;
                        }};
                    }
                    if D == 256 {
                        let (a0, _) = pv_pack_chunk!(0);
                        let (a1, _) = pv_pack_chunk!(1);
                        let (a2, _) = pv_pack_chunk!(2);
                        let (a3, _) = pv_pack_chunk!(3);
                        let packed = [a0, a1, a2, a3];
                        let dep = (packed[0][0]
                            ^ packed[0][1]
                            ^ packed[0][2]
                            ^ packed[0][3]
                            ^ packed[1][0]
                            ^ packed[1][1]
                            ^ packed[1][2]
                            ^ packed[1][3]
                            ^ packed[2][0]
                            ^ packed[2][1]
                            ^ packed[2][2]
                            ^ packed[2][3]
                            ^ packed[3][0]
                            ^ packed[3][1]
                            ^ packed[3][2]
                            ^ packed[3][3]
                            ^ denominator[0].to_bits()
                            ^ denominator[1].to_bits())
                            & (tid_p >> 7);
                        let vb_d256 = vb0_rel | dep;
                        macro_rules! pv_step_pipe256 {
                            ($inner:literal) => {{
                                let a_cur = packed[$inner];
                                let r_cur = [0u32; 4];
                                let mut b_cur =
                                    ld4_trans::<{ 65536 + $inner * 8192 }>(vb_addr(vb_d256, 0));
                                pv_pair_pipe!($inner, 0, 1, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 1, 2, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 2, 3, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 3, 4, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 4, 5, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 5, 6, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 6, 7, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 7, 8, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 8, 9, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 9, 10, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 10, 11, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 11, 12, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 12, 13, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 13, 14, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 14, 15, 8192, 65536, vb_d256, a_cur, r_cur, b_cur);
                                pv_mma_lo!(15, a_cur, r_cur, b_cur);
                                pv_mma_hi!(15, a_cur, r_cur, b_cur);
                            }};
                        }
                        pv_step_pipe256!(0);
                        pv_step_pipe256!(1);
                        pv_step_pipe256!(2);
                        pv_step_pipe256!(3);
                    } else {
                        macro_rules! pv_step_pipe128 {
                            ($inner:literal) => {{
                                let (a_cur, r_cur) = pv_pack_chunk!($inner);
                                let dep = (a_cur[0]
                                    ^ a_cur[1]
                                    ^ a_cur[2]
                                    ^ a_cur[3]
                                    ^ r_cur[0]
                                    ^ r_cur[1]
                                    ^ r_cur[2]
                                    ^ r_cur[3])
                                    & (tid_p >> 7);
                                let vb_step = vb0_rel | dep;
                                let mut b_cur =
                                    ld4_trans::<{ 32768 + $inner * 4096 }>(vb_addr(vb_step, 0));
                                pv_pair_pipe!($inner, 0, 1, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 1, 2, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 2, 3, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 3, 4, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 4, 5, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 5, 6, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_pair_pipe!($inner, 6, 7, 4096, 32768, vb_step, a_cur, r_cur, b_cur);
                                pv_mma_lo!(7, a_cur, r_cur, b_cur);
                                pv_mma_hi!(7, a_cur, r_cur, b_cur);
                            }};
                        }
                        pv_step_pipe128!(0);
                        pv_step_pipe128!(1);
                        pv_step_pipe128!(2);
                        pv_step_pipe128!(3);
                    }
                } else {
                    standard_softmax_pv!();
                }
                #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
                standard_softmax_pv!();
                wait();
                #[cfg(ff_sm75)]
                if D == 256 && next_key < stop {
                    let (tid_k, head_k, sm_k): (u32, u32, u32);
                    asm!("mov.u32 {t}, %tid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
                        t = out(reg32) tid_k, h = out(reg32) head_k, s = out(reg32) sm_k);
                    let cr = tid_k >> 5;
                    let cc = (tid_k & 31) << 3;
                    let cs0 = address(0, cr, cc, 256);
                    let cs1 = address(0, cr + 4, cc, 256);
                    let sk_base = sm_k + 32768;
                    let kv_k = (head_k / p.group) as usize * p.capacity as usize * L;
                    let kp_k = p.k.wrapping_add(kv_k + (next_key + cr) as usize * L + cc as usize);
                    copy_kv::<D, L, true>(
                        [sk_base + cs0, sk_base + cs1],
                        kp_k,
                        next_key + cr,
                        end,
                        cc,
                    );
                    commit();
                    wait();
                }
            }};
        }
        #[cfg(ff_sm75)]
        if D == 256 {
            while key < stop {
                tile_step!(true);
                key += 64;
            }
        } else {
            while key + 64 <= interior {
                tile_step!(false);
                key += 64;
                if MODE != 7 {
                    vp = vp.wrapping_add(64 * L);
                }
            }
            while key < stop {
                tile_step!(true);
                key += 64;
                if MODE != 7 {
                    vp = vp.wrapping_add(64 * L);
                }
            }
        }
        #[cfg(not(ff_sm75))]
        {
            while key + 64 <= interior {
                tile_step!(false);
                key += 64;
                #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
                if MODE != 7 {
                    vp = vp.wrapping_add(64 * L);
                }
            }
            while key < stop {
                tile_step!(true);
                key += 64;
                #[cfg(not(any(ff_sm80, ff_sm86, ff_sm120)))]
                if MODE != 7 {
                    vp = vp.wrapping_add(64 * L);
                }
            }
        }
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 64;
        let copy_row = tid / (D as u32 / 8);
        let copy_lane = tid % (D as u32 / 8);
        let copy_col = copy_lane * 8;
        let r0 = warp * 16 + (lane >> 2);
        let r1 = r0 + 8;
        denominator[0] += shuffle(denominator[0], 1);
        denominator[0] += shuffle(denominator[0], 2);
        denominator[1] += shuffle(denominator[1], 1);
        denominator[1] += shuffle(denominator[1], 2);
        let norm = [reciprocal(denominator[0]), reciprocal(denominator[1])];
        let q_rows = if MODE == 7 { prefix } else { p.rows };
        let q_first = if MODE == 7 { origin } else { 0 };
        if lane & 3 == 0 {
            if qstart + r0 < q_rows {
                p.lse
                    .add(head as usize * p.rows as usize + (q_first + qstart + r0) as usize)
                    .write(peak[0] * scale + logarithm(denominator[0]));
            }
            if qstart + r1 < q_rows {
                p.lse
                    .add(head as usize * p.rows as usize + (q_first + qstart + r1) as usize)
                    .write(peak[1] * scale + logarithm(denominator[1]));
            }
        }
        macro_rules! stage_output {
            ($group:expr) => {{
                let base = sm + warp * (32 * D) as u32 + $group * 1024 + (lane ^ $group) * 16;
                #[cfg(ff_sm75)]
                for slab in 0..4 {
                    for element in 0..4 {
                        let col =
                            $group * 32 + slab * 8 + ((lane & 3) * 2) as usize + (element & 1);
                        let half = element / 2;
                        let row = if half == 0 { r0 } else { r1 };
                        let value = output[$group * 4 + slab][element] * norm[half];
                        if qstart + row < q_rows && col < L {
                            check_f16_store(value);
                        }
                    }
                }
                store_shared4(
                    base,
                    [
                        pack::<F16>(
                            output[$group * 4][0] * norm[0],
                            output[$group * 4][1] * norm[0],
                        ),
                        pack::<F16>(
                            output[$group * 4 + 1][0] * norm[0],
                            output[$group * 4 + 1][1] * norm[0],
                        ),
                        pack::<F16>(
                            output[$group * 4 + 2][0] * norm[0],
                            output[$group * 4 + 2][1] * norm[0],
                        ),
                        pack::<F16>(
                            output[$group * 4 + 3][0] * norm[0],
                            output[$group * 4 + 3][1] * norm[0],
                        ),
                    ],
                );
                store_shared4(
                    base + 512,
                    [
                        pack::<F16>(
                            output[$group * 4][2] * norm[1],
                            output[$group * 4][3] * norm[1],
                        ),
                        pack::<F16>(
                            output[$group * 4 + 1][2] * norm[1],
                            output[$group * 4 + 1][3] * norm[1],
                        ),
                        pack::<F16>(
                            output[$group * 4 + 2][2] * norm[1],
                            output[$group * 4 + 2][3] * norm[1],
                        ),
                        pack::<F16>(
                            output[$group * 4 + 3][2] * norm[1],
                            output[$group * 4 + 3][3] * norm[1],
                        ),
                    ],
                );
            }};
        }
        if D == 256 {
            eight!(stage_output);
        } else if D == 64 {
            stage_output!(0);
            stage_output!(1);
        } else if D == 96 {
            stage_output!(0);
            stage_output!(1);
            stage_output!(2);
        } else {
            four!(stage_output);
        }
        barrier();
        macro_rules! write_compact_output {
            ($step:expr) => {{
                let row = tid / 16 + $step * 8;
                let lane = tid % 16;
                let col = lane * 8;
                if qstart + row < p.rows && col < 96 {
                    let base = sm
                        + (row / 16) * 3072
                        + (lane / 4) * 1024
                        + ((row / 8) & 1) * 512
                        + (lane & 3) * 4;
                    let source = ((row & 7) * 4) ^ (lane / 4);
                    let values = [
                        load_shared(base + source * 16),
                        load_shared(base + (source ^ 1) * 16),
                        load_shared(base + (source ^ 2) * 16),
                        load_shared(base + (source ^ 3) * 16),
                    ];
                    store_global4(
                        p.out.wrapping_add(
                            ((qstart + row) as usize * p.q_heads as usize + head as usize) * L
                                + col as usize,
                        ),
                        values,
                    );
                }
            }};
        }
        macro_rules! write_output {
            ($step:expr) => {{
                let row = copy_row + $step * (1024 / D as u32);
                if qstart + row < q_rows && copy_col < L as u32 {
                    let base = sm
                        + (row / 16) * (32 * D) as u32
                        + (copy_lane / 4) * 1024
                        + ((row / 8) & 1) * 512
                        + (copy_lane & 3) * 4;
                    let source = ((row & 7) * 4) ^ (copy_lane / 4);
                    let values = [
                        load_shared(base + source * 16),
                        load_shared(base + (source ^ 1) * 16),
                        load_shared(base + (source ^ 2) * 16),
                        load_shared(base + (source ^ 3) * 16),
                    ];
                    let dst = p.out.wrapping_add(
                        ((q_first + qstart + row) as usize * p.q_heads as usize + head as usize)
                            * L
                            + copy_col as usize,
                    );
                    store_global4(dst, values);
                }
            }};
        }
        if D == 256 {
            sixteen!(write_output);
        } else if D == 64 {
            four!(write_output);
        } else if D == 96 {
            eight!(write_compact_output);
        } else {
            eight!(write_output);
        }
    }
}

/// # Safety
/// Launch uses 128 threads and buffers covering the declared extents; Turing uses FP16 and 57344 shared bytes, BF16 targets use 90112 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d512(p: Attention, scale: f32) {
    unsafe {
        let p = resolve_position(p);
        attention_d512::<false, false>(p, 0, scale, core::ptr::null_mut(), 1, 0)
    }
}

/// # Safety
/// All keys below `keys` are populated; Turing uses FP16 and 57344 shared bytes, BF16 targets use 90112 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d512_bidirectional(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention_d512::<false, true>(p, keys, scale, core::ptr::null_mut(), 1, 0)
    }
}

/// # Safety
/// Partials cover [rows, heads, parts, 514] F32 values; chunk is a multiple of 32; Turing uses FP16 and 57344 shared bytes, BF16 targets use 90112 shared bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_partial_d512(
    p: Attention,
    scale: f32,
    partials: *mut f32,
    parts: u32,
    chunk: u32,
) {
    unsafe {
        let p = resolve_position(p);
        attention_d512::<true, false>(p, 0, scale, partials, parts, chunk)
    }
}

#[inline(always)]
unsafe fn attention_d512<const SPLIT: bool, const BIDI: bool>(
    p: Attention,
    keys: u32,
    scale: f32,
    partials: *mut f32,
    parts: u32,
    chunk: u32,
) {
    unsafe {
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 16;
        // BIDI: every query row sees all keys below the explicit extent.
        let end = if BIDI { keys } else { p.start + p.rows };
        let part: u32;
        asm!("mov.u32 {p}, %ctaid.z;", p=out(reg32) part);
        let begin = if SPLIT { part * chunk } else { 0 };
        let stop = (if BIDI {
            end
        } else {
            end.min(p.start + qstart + 16)
        })
        .min(if SPLIT { begin + chunk } else { end });
        let sk = sm + 16384;
        #[cfg(ff_sm75)]
        let sv = sk;
        #[cfg(not(ff_sm75))]
        let sv = sm + 49152;
        #[cfg(ff_sm75)]
        let partial = sm + 49152;
        #[cfg(not(ff_sm75))]
        let partial = sm + 81920;
        let kv = (head / p.group) as usize * p.capacity as usize * 512;
        let copy_row = tid / 64;
        let copy_col = (tid % 64) * 8;
        macro_rules! q_copy {
            ($i:expr) => {{
                let row = copy_row + $i * 2;
                copy(
                    address(sm, row, copy_col, 512),
                    p.q.wrapping_add(
                        (qstart + row) as usize * p.q_stride as usize
                            + head as usize * 512
                            + copy_col as usize,
                    ),
                    qstart + row < p.rows,
                );
            }};
        }
        macro_rules! k_copy {
            ($i:expr) => {{
                let row = copy_row + $i * 2;
                copy(
                    address(sk, row, copy_col, 512),
                    p.k.wrapping_add(kv + (begin + row) as usize * 512 + copy_col as usize),
                    begin + row < stop,
                );
            }};
        }
        eight!(q_copy);
        sixteen!(k_copy);
        commit();
        wait();
        let r0 = lane >> 2;
        let r1 = r0 + 8;
        let mut output = [[0.0f32; 4]; 16];
        let mut peak = [f32::NEG_INFINITY; 2];
        let mut denominator = [0.0f32; 2];
        let mut compensation = [0.0f32; 2];
        let mut key = begin;
        while key < stop {
            macro_rules! v_copy {
                ($i:expr) => {{
                    let row = copy_row + $i * 2;
                    copy(
                        address(sv, row, copy_col, 512),
                        p.v.wrapping_add(kv + (key + row) as usize * 512 + copy_col as usize),
                        key + row < end,
                    );
                }};
            }
            #[cfg(not(ff_sm75))]
            {
                sixteen!(v_copy);
                commit();
            }
            let mut scores = [[0.0f32; 4]; 4];
            macro_rules! qk_step {
                ($i:expr) => {{
                    let a = ld4::<0>(address(
                        sm,
                        lane & 15,
                        warp * 128 + $i * 16 + (lane >> 4) * 8,
                        512,
                    ));
                    macro_rules! pair {
                        ($pair:expr) => {{
                            let b = ld4::<0>(address(
                                sk,
                                (lane & 7) + (lane >> 4) * 8 + $pair * 16,
                                warp * 128 + $i * 16 + ((lane >> 3) & 1) * 8,
                                512,
                            ));
                            scores[$pair * 2] = mma::<SM75_F16>(a, [b[0], b[1]], scores[$pair * 2]);
                            scores[$pair * 2 + 1] =
                                mma::<SM75_F16>(a, [b[2], b[3]], scores[$pair * 2 + 1]);
                        }};
                    }
                    pair!(0);
                    pair!(1);
                }};
            }
            eight!(qk_step);
            wait();
            #[cfg(ff_sm75)]
            sixteen!(v_copy);
            macro_rules! publish {
                ($i:expr) => {{
                    let col = $i * 8 + (lane & 3) * 2;
                    for j in 0..4 {
                        let row = if j < 2 { r0 } else { r1 };
                        let addr = partial + (warp * 512 + row * 32 + col + (j as u32 & 1)) * 4;
                        asm!("st.shared.f32 [{p}], {x};",p=in(reg32) addr,x=in(reg32) scores[$i][j]);
                    }
                }};
            }
            four!(publish);
            barrier();
            macro_rules! reduce {
                ($i:expr) => {{
                    let col = $i * 8 + (lane & 3) * 2;
                    for j in 0..4 {
                        let row = if j < 2 { r0 } else { r1 };
                        let addr = partial + (row * 32 + col + (j as u32 & 1)) * 4;
                        let a = f32::from_bits(load_shared(addr));
                        let b = f32::from_bits(load_shared(addr + 2048));
                        let c = f32::from_bits(load_shared(addr + 4096));
                        let d = f32::from_bits(load_shared(addr + 6144));
                        scores[$i][j] = ((a + b) + c) + d;
                        let bound = if BIDI {
                            end
                        } else {
                            (p.start + qstart + row + 1).min(end)
                        };
                        if key + col + (j as u32 & 1) >= bound {
                            scores[$i][j] = f32::NEG_INFINITY;
                        }
                    }
                }};
            }
            four!(reduce);
            #[cfg(not(ff_sm75))]
            {
                barrier();
                if key + 32 < stop {
                    macro_rules! next_copy {
                        ($i:expr) => {{
                            let row = copy_row + $i * 2;
                            copy(
                                address(sk, row, copy_col, 512),
                                p.k.wrapping_add(
                                    kv + (key + 32 + row) as usize * 512 + copy_col as usize,
                                ),
                                key + 32 + row < end,
                            );
                        }};
                    }
                    sixteen!(next_copy);
                    commit();
                }
            }
            let mut next = peak;
            macro_rules! maxima {
                ($i:expr) => {{
                    next[0] = maximum(next[0], maximum(scores[$i][0], scores[$i][1]));
                    next[1] = maximum(next[1], maximum(scores[$i][2], scores[$i][3]));
                }};
            }
            four!(maxima);
            for x in &mut next {
                *x = maximum(*x, shuffle(*x, 1));
                *x = maximum(*x, shuffle(*x, 2));
            }
            let mut alpha = [0.0; 2];
            let mut negative_peak = [0.0; 2];
            for i in 0..2 {
                if next[i] != f32::NEG_INFINITY {
                    alpha[i] = probability::<512>(peak[i] - next[i], 0.0, scale);
                    negative_peak[i] = -next[i] * core::f32::consts::LOG2_E * scale;
                }
            }
            let mut sum = [0.0; 2];
            let mut packed = [[0u32; 4]; 2];
            macro_rules! probabilities {
                ($i:expr) => {{
                    let a = probability::<512>(scores[$i][0], negative_peak[0], scale);
                    let b = probability::<512>(scores[$i][1], negative_peak[0], scale);
                    let c = probability::<512>(scores[$i][2], negative_peak[1], scale);
                    let d = probability::<512>(scores[$i][3], negative_peak[1], scale);
                    sum[0] += a + b;
                    sum[1] += c + d;
                    packed[$i / 2][($i % 2) * 2] = pack::<SM75_F16>(a, b);
                    packed[$i / 2][($i % 2) * 2 + 1] = pack::<SM75_F16>(c, d);
                }};
            }
            four!(probabilities);
            for i in 0..2 {
                let scaled = denominator[i] * alpha[i];
                let adjusted = sum[i] - compensation[i] * alpha[i];
                let next = scaled + adjusted;
                compensation[i] = (next - scaled) - adjusted;
                denominator[i] = next;
            }
            peak = next;
            macro_rules! rescale {
                ($i:expr) => {{
                    output[$i][0] *= alpha[0];
                    output[$i][1] *= alpha[0];
                    output[$i][2] *= alpha[1];
                    output[$i][3] *= alpha[1];
                }};
            }
            sixteen!(rescale);
            macro_rules! pv_step {
                ($inner:expr) => {{
                    macro_rules! pair {
                        ($pair:expr) => {{
                            let b = ld4_trans::<0>(address(
                                sv,
                                (lane & 15) + $inner * 16,
                                warp * 128 + $pair * 16 + (lane >> 4) * 8,
                                512,
                            ));
                            output[$pair * 2] =
                                mma::<SM75_F16>(packed[$inner], [b[0], b[1]], output[$pair * 2]);
                            output[$pair * 2 + 1] = mma::<SM75_F16>(
                                packed[$inner],
                                [b[2], b[3]],
                                output[$pair * 2 + 1],
                            );
                        }};
                    }
                    eight!(pair);
                }};
            }
            pv_step!(0);
            pv_step!(1);
            wait();
            #[cfg(ff_sm75)]
            if key + 32 < stop {
                macro_rules! next_copy {
                    ($i:expr) => {{
                        let row = copy_row + $i * 2;
                        copy(
                            address(sk, row, copy_col, 512),
                            p.k.wrapping_add(
                                kv + (key + 32 + row) as usize * 512 + copy_col as usize,
                            ),
                            key + 32 + row < end,
                        );
                    }};
                }
                sixteen!(next_copy);
                wait();
            }
            key += 32;
        }
        for i in 0..2 {
            denominator[i] += shuffle(denominator[i], 1);
            denominator[i] += shuffle(denominator[i], 2);
            compensation[i] += shuffle(compensation[i], 1);
            compensation[i] += shuffle(compensation[i], 2);
            denominator[i] -= compensation[i];
        }
        if SPLIT {
            macro_rules! write_partial {
                ($i:expr) => {{
                    let col = warp * 128 + $i * 8 + (lane & 3) * 2;
                    for j in 0..4 {
                        let row = qstart + if j < 2 { r0 } else { r1 };
                        if row < p.rows {
                            let offset = ((row as usize * p.q_heads as usize + head as usize)
                                * parts as usize
                                + part as usize)
                                * 514
                                + col as usize
                                + (j & 1);
                            *partials.add(offset) = output[$i][j];
                        }
                    }
                }};
            }
            sixteen!(write_partial);
            if warp == 0 && lane & 3 == 0 {
                for i in 0..2 {
                    let row = qstart + if i == 0 { r0 } else { r1 };
                    if row < p.rows {
                        let offset = ((row as usize * p.q_heads as usize + head as usize)
                            * parts as usize
                            + part as usize)
                            * 514;
                        *partials.add(offset + 512) = peak[i] * scale;
                        *partials.add(offset + 513) = denominator[i];
                    }
                }
            }
            return;
        }
        let inv = [reciprocal(denominator[0]), reciprocal(denominator[1])];
        macro_rules! write {
            ($i:expr) => {{
                let col = warp * 128 + $i * 8 + (lane & 3) * 2;
                if qstart + r0 < p.rows {
                    let v0 = output[$i][0] * inv[0];
                    let v1 = output[$i][1] * inv[0];
                    let dst = p.out.wrapping_add(((qstart + r0) as usize * p.q_heads as usize + head as usize)*512 + col as usize);
                    asm!("st.global.u32 [{p}], {x};",p=in(reg64) dst,x=in(reg32) pack_checked::<SM75_F16>(v0, v1));
                }
                if qstart + r1 < p.rows {
                    let v2 = output[$i][2] * inv[1];
                    let v3 = output[$i][3] * inv[1];
                    let dst = p.out.wrapping_add(((qstart + r1) as usize * p.q_heads as usize + head as usize)*512 + col as usize);
                    asm!("st.global.u32 [{p}], {x};",p=in(reg64) dst,x=in(reg32) pack_checked::<SM75_F16>(v2, v3));
                }
            }};
        }
        sixteen!(write);
        if warp == 0 && lane & 3 == 0 {
            for i in 0..2 {
                let row = qstart + if i == 0 { r0 } else { r1 };
                if row < p.rows {
                    let value = peak[i] * scale + logarithm(denominator[i]);
                    *p.lse.add(head as usize * p.rows as usize + row as usize) = value;
                }
            }
        }
    }
}

/// # Safety
/// Launch uses 128 threads per [row, head], with partials [rows, heads, parts, 514].
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_merge_d512(
    p: Attention,
    partials: *const f32,
    parts: u32,
) {
    unsafe {
        let (tid, row, head): (u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {r}, %ctaid.x; mov.u32 {h}, %ctaid.y;",
            t=out(reg32) tid,r=out(reg32) row,h=out(reg32) head);
        let base = (row as usize * p.q_heads as usize + head as usize) * parts as usize * 514;
        let mut peak = f32::NEG_INFINITY;
        for part in 0..parts {
            peak = maximum(peak, *partials.add(base + part as usize * 514 + 512));
        }
        let mut sum = 0.0f32;
        let mut output = [0.0f32; 4];
        for part in 0..parts {
            let source = partials.add(base + part as usize * 514);
            let denominator = *source.add(513);
            if denominator > 0.0 {
                let weight = probability::<512>(*source.add(512) - peak, 0.0, 1.0);
                sum += weight * denominator;
                for (i, value) in output.iter_mut().enumerate() {
                    *value += weight * *source.add(tid as usize * 4 + i);
                }
            }
        }
        let inv = reciprocal(sum);
        let dst = p
            .out
            .add((row as usize * p.q_heads as usize + head as usize) * 512 + tid as usize * 4);
        let v0 = output[0] * inv;
        let v1 = output[1] * inv;
        let v2 = output[2] * inv;
        let v3 = output[3] * inv;
        let a = pack_checked::<SM75_F16>(v0, v1);
        let b = pack_checked::<SM75_F16>(v2, v3);
        asm!("st.global.v2.u32 [{p}], {{{a},{b}}};", p=in(reg64) dst,a=in(reg32) a,b=in(reg32) b);
        if tid == 0 {
            *p.lse.add(head as usize * p.rows as usize + row as usize) = peak + logarithm(sum);
        }
    }
}

/// # Safety
/// All keys below `keys` are populated; launch uses 128 threads, 65536 shared bytes,
/// and grid X covering `ceil(rows / 128)`.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128_bidirectional_single_pv_q128(
    p: Attention,
    keys: u32,
) {
    unsafe {
        attention_d128_bidir_single_pv_q128(p, keys);
    }
}

// 4 warps x 32 Q rows (BQ=128, BK=64, D=128), 67584 B SMEM (Q 32 KiB, K 16 KiB, V 16 KiB, then the
// four row peaks of each thread, 16 B a thread, at 65536).
#[cfg(ff_sm80)]
const Q128_PEAKS: u32 = 65536;
/// Shared address of the two row peaks of Q row block `m` of this thread.
#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn q128_peaks(m: usize) -> u32 {
    let (tid, sm): (u32, u32);
    unsafe {
        asm!("mov.u32 {t}, %tid.x; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,s=out(reg32) sm,options(pure,nomem,nostack,preserves_flags));
    }
    sm + Q128_PEAKS + tid * 16 + m as u32 * 8
}
#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn q128_load_peaks(m: usize) -> [f32; 2] {
    let (a, b): (f32, f32);
    unsafe {
        asm!("ld.shared.v2.f32 {{{a},{b}}}, [{p}];",
            p=in(reg32) q128_peaks(m),a=out(reg32) a,b=out(reg32) b,
            options(readonly,nostack,preserves_flags));
    }
    [a, b]
}
#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn q128_store_peaks(m: usize, x: [f32; 2]) {
    unsafe {
        asm!("st.shared.v2.f32 [{p}], {{{a},{b}}};",
            p=in(reg32) q128_peaks(m),a=in(reg32) x[0],b=in(reg32) x[1],
            options(nostack,preserves_flags));
    }
}
#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn attention_d128_bidir_single_pv_q128(p: Attention, end: u32) {
    const SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2 / 8.0;
    unsafe {
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 128;
        let sk = sm + 32768;
        let sv = sm + 49152;
        let copy_row = tid / 16;
        let copy_lane = tid % 16;
        let copy_col = copy_lane * 8;
        let copy_shared = [
            address(0, copy_row, copy_col, 128),
            address(0, copy_row + 8, copy_col, 128),
        ];
        let kv = (head / p.group) as usize * p.capacity as usize * 128;
        let mut kp =
            p.k.wrapping_add(kv + copy_row as usize * 128 + copy_col as usize);
        let mut vp =
            p.v.wrapping_add(kv + copy_row as usize * 128 + copy_col as usize);
        macro_rules! copy_q {
            ($i:expr) => {{
                let row = copy_row + $i * 8;
                copy(
                    sm + copy_shared[$i % 2] + ($i / 2) * 4096,
                    p.q.wrapping_add(
                        (qstart + row) as usize * p.q_stride as usize
                            + head as usize * 128
                            + copy_col as usize,
                    ),
                    qstart + row < p.rows,
                );
            }};
        }
        sixteen!(copy_q);
        copy_kv::<128, 128, true>(
            [sk + copy_shared[0], sk + copy_shared[1]],
            kp,
            copy_row,
            end,
            copy_col,
        );
        commit();
        wait();
        let qr = warp * 32 + (lane & 15);
        let qc = (lane >> 4) * 8;
        let kr = (lane & 7) + (lane >> 4) * 8;
        let kc = ((lane >> 3) & 1) * 8;
        let vr = lane & 15;
        let vc = (lane >> 4) * 8;
        let q_off = address(0, qr, qc, 128);
        let k_off = address(0, kr, kc, 128);
        let v_off = address(0, vr, vc, 128);
        let mut output = [[[0.0f32; 4]; 16]; 2];
        q128_store_peaks(0, [f32::NEG_INFINITY; 2]);
        q128_store_peaks(1, [f32::NEG_INFINITY; 2]);
        let mut denominator = [[0.0f32; 2]; 2];
        let mut key = 0u32;
        macro_rules! tile_step_q128 {
            ($masked:expr) => {{
                copy_kv::<128, 128, $masked>(
                    [sv + copy_shared[0], sv + copy_shared[1]],
                    vp,
                    key + copy_row,
                    end,
                    copy_col,
                );
                commit();
                let mut scores = [[[0.0f32; 4]; 8]; 2];
                macro_rules! qk_step_q128 {
                    ($inner:literal) => {{
                        let q_ptr = sm + (q_off ^ (($inner % 4) * 32));
                        let k_ptr = sk + (k_off ^ (($inner % 4) * 32));
                        let a0 = ld4::<{ ($inner / 4) * 128 }>(q_ptr);
                        let a1 = ld4::<{ ($inner / 4) * 128 + 4096 }>(q_ptr);
                        macro_rules! qk_pair {
                            ($pair:literal) => {{
                                let b = ld4::<{ ($inner / 4) * 128 + $pair * 4096 }>(k_ptr);
                                scores[0][$pair * 2] =
                                    mma::<false>(a0, [b[0], b[1]], scores[0][$pair * 2]);
                                scores[0][$pair * 2 + 1] =
                                    mma::<false>(a0, [b[2], b[3]], scores[0][$pair * 2 + 1]);
                                scores[1][$pair * 2] =
                                    mma::<false>(a1, [b[0], b[1]], scores[1][$pair * 2]);
                                scores[1][$pair * 2 + 1] =
                                    mma::<false>(a1, [b[2], b[3]], scores[1][$pair * 2 + 1]);
                            }};
                        }
                        qk_pair!(0);
                        qk_pair!(1);
                        qk_pair!(2);
                        qk_pair!(3);
                    }};
                }
                qk_step_q128!(0);
                qk_step_q128!(1);
                qk_step_q128!(2);
                qk_step_q128!(3);
                qk_step_q128!(4);
                qk_step_q128!(5);
                qk_step_q128!(6);
                qk_step_q128!(7);
                wait();
                let next_key = key + 64;
                kp = kp.wrapping_add(64 * 128);
                if next_key < end {
                    let destinations = [sk + copy_shared[0], sk + copy_shared[1]];
                    if next_key + 64 <= end {
                        copy_kv::<128, 128, false>(
                            destinations,
                            kp,
                            next_key + copy_row,
                            end,
                            copy_col,
                        );
                    } else {
                        copy_kv::<128, 128, true>(
                            destinations,
                            kp,
                            next_key + copy_row,
                            end,
                            copy_col,
                        );
                    }
                    commit();
                }
                let peak = [q128_load_peaks(0), q128_load_peaks(1)];
                let mut next = peak;
                macro_rules! mask_max_q128 {
                    ($n:expr) => {{
                        if $masked {
                            let col = key + $n * 8 + (lane & 3) * 2;
                            if col >= end {
                                scores[0][$n][0] = f32::NEG_INFINITY;
                                scores[0][$n][2] = f32::NEG_INFINITY;
                                scores[1][$n][0] = f32::NEG_INFINITY;
                                scores[1][$n][2] = f32::NEG_INFINITY;
                            }
                            if col + 1 >= end {
                                scores[0][$n][1] = f32::NEG_INFINITY;
                                scores[0][$n][3] = f32::NEG_INFINITY;
                                scores[1][$n][1] = f32::NEG_INFINITY;
                                scores[1][$n][3] = f32::NEG_INFINITY;
                            }
                        }
                        next[0][0] =
                            maximum(next[0][0], maximum(scores[0][$n][0], scores[0][$n][1]));
                        next[0][1] =
                            maximum(next[0][1], maximum(scores[0][$n][2], scores[0][$n][3]));
                        next[1][0] =
                            maximum(next[1][0], maximum(scores[1][$n][0], scores[1][$n][1]));
                        next[1][1] =
                            maximum(next[1][1], maximum(scores[1][$n][2], scores[1][$n][3]));
                    }};
                }
                eight!(mask_max_q128);
                for m in 0..2 {
                    next[m][0] = maximum(next[m][0], shuffle(next[m][0], 1));
                    next[m][0] = maximum(next[m][0], shuffle(next[m][0], 2));
                    next[m][1] = maximum(next[m][1], shuffle(next[m][1], 1));
                    next[m][1] = maximum(next[m][1], shuffle(next[m][1], 2));
                }
                let negative_peak = [
                    [
                        -next[0][0] * (core::f32::consts::LOG2_E * SCALE),
                        -next[0][1] * (core::f32::consts::LOG2_E * SCALE),
                    ],
                    [
                        -next[1][0] * (core::f32::consts::LOG2_E * SCALE),
                        -next[1][1] * (core::f32::consts::LOG2_E * SCALE),
                    ],
                ];
                let alpha = [
                    [
                        probability::<128>(peak[0][0] - next[0][0], 0.0, SCALE),
                        probability::<128>(peak[0][1] - next[0][1], 0.0, SCALE),
                    ],
                    [
                        probability::<128>(peak[1][0] - next[1][0], 0.0, SCALE),
                        probability::<128>(peak[1][1] - next[1][1], 0.0, SCALE),
                    ],
                ];
                q128_store_peaks(0, next[0]);
                q128_store_peaks(1, next[1]);
                for m in 0..2 {
                    denominator[m][0] *= alpha[m][0];
                    denominator[m][1] *= alpha[m][1];
                }
                macro_rules! rescale_q128 {
                    ($n:expr) => {{
                        output[0][$n][0] *= alpha[0][0];
                        output[0][$n][1] *= alpha[0][0];
                        output[0][$n][2] *= alpha[0][1];
                        output[0][$n][3] *= alpha[0][1];
                        output[1][$n][0] *= alpha[1][0];
                        output[1][$n][1] *= alpha[1][0];
                        output[1][$n][2] *= alpha[1][1];
                        output[1][$n][3] *= alpha[1][1];
                    }};
                }
                // Rescaling by one leaves finite accumulators unchanged.
                let unit = (alpha[0][0] == 1.0)
                    & (alpha[0][1] == 1.0)
                    & (alpha[1][0] == 1.0)
                    & (alpha[1][1] == 1.0);
                let unanimous: u32;
                asm!(
                    "{{ .reg .pred p, q; setp.ne.u32 p,{u},0; vote.sync.all.pred q,p,0xffffffff; selp.u32 {y},1,0,q; }}",
                    u = in(reg32) unit as u32,
                    y = out(reg32) unanimous,
                );
                if unanimous == 0 {
                    sixteen!(rescale_q128);
                }
                let mut tile_sum = [[0.0f32; 2]; 2];
                macro_rules! pv_step_q128 {
                    ($inner:literal) => {{
                        let mut p_row = [[0u32; 4]; 2];
                        for m in 0..2 {
                            let a0 = probability::<128>(
                                scores[m][$inner * 2][0],
                                negative_peak[m][0],
                                SCALE,
                            );
                            let b0 = probability::<128>(
                                scores[m][$inner * 2][1],
                                negative_peak[m][0],
                                SCALE,
                            );
                            let c0 = probability::<128>(
                                scores[m][$inner * 2][2],
                                negative_peak[m][1],
                                SCALE,
                            );
                            let d0 = probability::<128>(
                                scores[m][$inner * 2][3],
                                negative_peak[m][1],
                                SCALE,
                            );
                            let pair = [a0 + b0, c0 + d0];
                            tile_sum[m] = if $inner == 0 {
                                pair
                            } else {
                                [tile_sum[m][0] + pair[0], tile_sum[m][1] + pair[1]]
                            };
                            let a1 = probability::<128>(
                                scores[m][$inner * 2 + 1][0],
                                negative_peak[m][0],
                                SCALE,
                            );
                            let b1 = probability::<128>(
                                scores[m][$inner * 2 + 1][1],
                                negative_peak[m][0],
                                SCALE,
                            );
                            let c1 = probability::<128>(
                                scores[m][$inner * 2 + 1][2],
                                negative_peak[m][1],
                                SCALE,
                            );
                            let d1 = probability::<128>(
                                scores[m][$inner * 2 + 1][3],
                                negative_peak[m][1],
                                SCALE,
                            );
                            tile_sum[m][0] += a1 + b1;
                            tile_sum[m][1] += c1 + d1;
                            if $inner == 3 {
                                denominator[m][0] += tile_sum[m][0];
                                denominator[m][1] += tile_sum[m][1];
                            }
                            p_row[m] = [
                                pack::<false>(a0, b0),
                                pack::<false>(c0, d0),
                                pack::<false>(a1, b1),
                                pack::<false>(c1, d1),
                            ];
                        }
                        let p0 = p_row[0];
                        let p1 = p_row[1];
                        macro_rules! pv_pair {
                            ($pair:literal) => {{
                                let v = ld4_trans::<{ ($pair / 4) * 128 + $inner * 4096 }>(
                                    sv + (v_off ^ (($pair % 4) * 32)),
                                );
                                output[0][$pair * 2] =
                                    mma::<false>(p0, [v[0], v[1]], output[0][$pair * 2]);
                                output[0][$pair * 2 + 1] =
                                    mma::<false>(p0, [v[2], v[3]], output[0][$pair * 2 + 1]);
                                output[1][$pair * 2] =
                                    mma::<false>(p1, [v[0], v[1]], output[1][$pair * 2]);
                                output[1][$pair * 2 + 1] =
                                    mma::<false>(p1, [v[2], v[3]], output[1][$pair * 2 + 1]);
                            }};
                        }
                        pv_pair!(0);
                        pv_pair!(1);
                        pv_pair!(2);
                        pv_pair!(3);
                        pv_pair!(4);
                        pv_pair!(5);
                        pv_pair!(6);
                        pv_pair!(7);
                    }};
                }
                pv_step_q128!(0);
                pv_step_q128!(1);
                pv_step_q128!(2);
                pv_step_q128!(3);
                wait();
            }};
        }
        while key + 64 <= end {
            tile_step_q128!(false);
            key += 64;
            vp = vp.wrapping_add(64 * 128);
        }
        while key < end {
            tile_step_q128!(true);
            key += 64;
            vp = vp.wrapping_add(64 * 128);
        }
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid,b=out(reg32) tile,h=out(reg32) head,s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 128;
        let copy_row = tid / 16;
        let copy_lane = tid % 16;
        let copy_col = copy_lane * 8;
        let peak = [q128_load_peaks(0), q128_load_peaks(1)];
        let mut norm = [[0.0f32; 2]; 2];
        for m in 0..2 {
            denominator[m][0] += shuffle(denominator[m][0], 1);
            denominator[m][0] += shuffle(denominator[m][0], 2);
            denominator[m][1] += shuffle(denominator[m][1], 1);
            denominator[m][1] += shuffle(denominator[m][1], 2);
            norm[m] = [reciprocal(denominator[m][0]), reciprocal(denominator[m][1])];
            let r0 = warp * 32 + (m as u32) * 16 + (lane >> 2);
            let r1 = r0 + 8;
            if lane & 3 == 0 {
                if qstart + r0 < p.rows {
                    p.lse
                        .add((head * p.rows + qstart + r0) as usize)
                        .write(peak[m][0] * SCALE + logarithm(denominator[m][0]));
                }
                if qstart + r1 < p.rows {
                    p.lse
                        .add((head * p.rows + qstart + r1) as usize)
                        .write(peak[m][1] * SCALE + logarithm(denominator[m][1]));
                }
            }
        }
        macro_rules! stage_slice {
            ($m:literal, $group:literal) => {{
                let base = sm + (warp * 2 + $m) * 4096 + $group * 1024 + (lane ^ $group) * 16;
                store_shared4(
                    base,
                    [
                        pack::<false>(
                            output[$m][$group * 4][0] * norm[$m][0],
                            output[$m][$group * 4][1] * norm[$m][0],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 1][0] * norm[$m][0],
                            output[$m][$group * 4 + 1][1] * norm[$m][0],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 2][0] * norm[$m][0],
                            output[$m][$group * 4 + 2][1] * norm[$m][0],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 3][0] * norm[$m][0],
                            output[$m][$group * 4 + 3][1] * norm[$m][0],
                        ),
                    ],
                );
                store_shared4(
                    base + 512,
                    [
                        pack::<false>(
                            output[$m][$group * 4][2] * norm[$m][1],
                            output[$m][$group * 4][3] * norm[$m][1],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 1][2] * norm[$m][1],
                            output[$m][$group * 4 + 1][3] * norm[$m][1],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 2][2] * norm[$m][1],
                            output[$m][$group * 4 + 2][3] * norm[$m][1],
                        ),
                        pack::<false>(
                            output[$m][$group * 4 + 3][2] * norm[$m][1],
                            output[$m][$group * 4 + 3][3] * norm[$m][1],
                        ),
                    ],
                );
            }};
        }
        stage_slice!(0, 0);
        stage_slice!(0, 1);
        stage_slice!(0, 2);
        stage_slice!(0, 3);
        stage_slice!(1, 0);
        stage_slice!(1, 1);
        stage_slice!(1, 2);
        stage_slice!(1, 3);
        barrier();
        macro_rules! write_output_q128 {
            ($step:expr) => {{
                let row = copy_row + $step * 8;
                if qstart + row < p.rows {
                    let base = sm
                        + (row / 16) * 4096
                        + (copy_lane / 4) * 1024
                        + ((row / 8) & 1) * 512
                        + (copy_lane & 3) * 4;
                    let source = ((row & 7) * 4) ^ (copy_lane / 4);
                    let values = [
                        load_shared(base + source * 16),
                        load_shared(base + (source ^ 1) * 16),
                        load_shared(base + (source ^ 2) * 16),
                        load_shared(base + (source ^ 3) * 16),
                    ];
                    let dst = p.out.wrapping_add(
                        ((qstart + row) as usize * p.q_heads as usize + head as usize) * 128
                            + copy_col as usize,
                    );
                    store_global4(dst, values);
                }
            }};
        }
        sixteen!(write_output_q128);
    }
}

#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn copy_kv_sm80<const D: usize, const MASK: bool>(
    dst: u32,
    src: *const u16,
    row: u32,
    rows: u32,
) {
    unsafe {
        macro_rules! transfer {
            ($i:expr) => {
                asm!("cp.async.cg.shared.global [{dst}+{shared_offset}], [{src}+{global_offset}], 16, {bytes};",
                    dst=in(reg32) dst, src=in(reg64) src,
                    shared_offset=const $i * 4096, global_offset=const $i * 4096,
                    bytes=in(reg32) if !MASK || row + $i * (2048 / D as u32) < rows { 16u32 } else { 0u32 });
            };
        }
        if D == 256 {
            eight!(transfer);
        } else {
            four!(transfer);
        }
    }
}

/// # Safety
/// Launch uses 256 threads, 131072 shared bytes (BQ=64, BK=32, 4x2 split-D), disjoint BF16 buffers covering declared extents.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d512_sm80(p: Attention, scale: f32) {
    unsafe {
        let p = resolve_position(p);
        attention_d512_sm80::<false>(p, 0, scale);
    }
}

/// # Safety
/// All keys below `keys` are populated; launch uses 256 threads and 131072 shared bytes (BQ=64, BK=32, 4x2 split-D).
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d512_bidirectional_sm80(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention_d512_sm80::<true>(p, keys, scale);
    }
}

#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn attention_d512_sm80<const BIDI: bool>(p: Attention, keys: u32, scale: f32) {
    unsafe {
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid, b=out(reg32) tile, h=out(reg32) head, s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let warp_q = warp >> 1;
        let d_half = warp & 1;
        let qstart = tile * 64;
        let end = if BIDI { keys } else { p.start + p.rows };
        let stop = if BIDI {
            end
        } else {
            end.min(p.start + qstart + 64)
        };
        let sk = sm + 65536;
        let sv = sm + 98304;
        let kv = (head / p.group) as usize * p.capacity as usize * 512;
        let copy_row = tid / 64;
        let copy_col = (tid % 64) * 8;
        macro_rules! q_copy {
            ($i:expr) => {{
                let row = copy_row + $i * 4;
                copy(
                    address(sm, row, copy_col, 512),
                    p.q.wrapping_add(
                        (qstart + row) as usize * p.q_stride as usize
                            + head as usize * 512
                            + copy_col as usize,
                    ),
                    qstart + row < p.rows,
                );
            }};
        }
        macro_rules! k_copy {
            ($i:expr) => {{
                let row = copy_row + $i * 4;
                copy(
                    address(sk, row, copy_col, 512),
                    p.k.wrapping_add(kv + row as usize * 512 + copy_col as usize),
                    row < stop,
                );
            }};
        }
        sixteen!(q_copy);
        eight!(k_copy);
        commit();
        wait();
        let r0 = warp_q * 16 + (lane >> 2);
        let r1 = r0 + 8;
        let q_ld_row = warp_q * 16 + (lane & 15);
        let q_ld_col = (lane >> 4) * 8;
        let k_ld_row0 = (lane & 7) + (lane >> 4) * 8;
        let k_ld_col = ((lane >> 3) & 1) * 8;
        let mut output = [[0.0f32; 4]; 32];
        let mut peak = [f32::NEG_INFINITY; 2];
        let mut denominator = [0.0f32; 2];
        let mut compensation = [0.0f32; 2];
        let mut key = 0u32;
        while key < stop {
            macro_rules! v_copy {
                ($i:expr) => {{
                    let row = copy_row + $i * 4;
                    copy(
                        address(sv, row, copy_col, 512),
                        p.v.wrapping_add(kv + (key + row) as usize * 512 + copy_col as usize),
                        key + row < end,
                    );
                }};
            }
            eight!(v_copy);
            commit();
            let mut scores = [[0.0f32; 4]; 4];
            let mut d_col = 0u32;
            while d_col < 512 {
                let a = ld4::<0>(address(sm, q_ld_row, d_col + q_ld_col, 512));
                macro_rules! pair {
                    ($pair:expr) => {{
                        let b =
                            ld4::<0>(address(sk, k_ld_row0 + $pair * 16, d_col + k_ld_col, 512));
                        scores[$pair * 2] = mma::<false>(a, [b[0], b[1]], scores[$pair * 2]);
                        scores[$pair * 2 + 1] =
                            mma::<false>(a, [b[2], b[3]], scores[$pair * 2 + 1]);
                    }};
                }
                pair!(0);
                pair!(1);
                d_col += 16;
            }
            wait();
            if key + 32 < stop {
                macro_rules! next_copy {
                    ($i:expr) => {{
                        let row = copy_row + $i * 4;
                        copy(
                            address(sk, row, copy_col, 512),
                            p.k.wrapping_add(
                                kv + (key + 32 + row) as usize * 512 + copy_col as usize,
                            ),
                            key + 32 + row < end,
                        );
                    }};
                }
                eight!(next_copy);
                commit();
            }
            let bound0 = if BIDI {
                end
            } else {
                (p.start + qstart + r0 + 1).min(end)
            };
            let bound1 = if BIDI {
                end
            } else {
                (p.start + qstart + r1 + 1).min(end)
            };
            let mut next = peak;
            macro_rules! mask_max {
                ($i:expr) => {{
                    let col = key + $i * 8 + (lane & 3) * 2;
                    if col >= bound0 {
                        scores[$i][0] = f32::NEG_INFINITY;
                    }
                    if col + 1 >= bound0 {
                        scores[$i][1] = f32::NEG_INFINITY;
                    }
                    if col >= bound1 {
                        scores[$i][2] = f32::NEG_INFINITY;
                    }
                    if col + 1 >= bound1 {
                        scores[$i][3] = f32::NEG_INFINITY;
                    }
                    next[0] = maximum(next[0], maximum(scores[$i][0], scores[$i][1]));
                    next[1] = maximum(next[1], maximum(scores[$i][2], scores[$i][3]));
                }};
            }
            four!(mask_max);
            for x in &mut next {
                *x = maximum(*x, shuffle(*x, 1));
                *x = maximum(*x, shuffle(*x, 2));
            }
            let mut alpha = [0.0; 2];
            let mut negative_peak = [0.0; 2];
            for i in 0..2 {
                if next[i] != f32::NEG_INFINITY {
                    alpha[i] = probability::<512>(peak[i] - next[i], 0.0, scale);
                    negative_peak[i] = -next[i] * core::f32::consts::LOG2_E * scale;
                }
            }
            let mut sum = [0.0; 2];
            let mut packed = [[0u32; 4]; 2];
            macro_rules! probabilities {
                ($i:expr) => {{
                    let a = probability::<512>(scores[$i][0], negative_peak[0], scale);
                    let b = probability::<512>(scores[$i][1], negative_peak[0], scale);
                    let c = probability::<512>(scores[$i][2], negative_peak[1], scale);
                    let d = probability::<512>(scores[$i][3], negative_peak[1], scale);
                    sum[0] += a + b;
                    sum[1] += c + d;
                    packed[$i / 2][($i % 2) * 2] = pack::<false>(a, b);
                    packed[$i / 2][($i % 2) * 2 + 1] = pack::<false>(c, d);
                }};
            }
            four!(probabilities);
            for i in 0..2 {
                let scaled = denominator[i] * alpha[i];
                let adjusted = sum[i] - compensation[i] * alpha[i];
                let next_d = scaled + adjusted;
                compensation[i] = (next_d - scaled) - adjusted;
                denominator[i] = next_d;
            }
            peak = next;
            macro_rules! rescale {
                ($i:expr) => {{
                    output[$i][0] *= alpha[0];
                    output[$i][1] *= alpha[0];
                    output[$i][2] *= alpha[1];
                    output[$i][3] *= alpha[1];
                }};
            }
            thirty_two!(rescale);
            macro_rules! pv_step {
                ($inner:expr) => {{
                    macro_rules! pair {
                        ($pair:expr) => {{
                            let b = ld4_trans::<0>(address(
                                sv,
                                (lane & 15) + $inner * 16,
                                d_half * 256 + $pair * 16 + (lane >> 4) * 8,
                                512,
                            ));
                            output[$pair * 2] =
                                mma::<false>(packed[$inner], [b[0], b[1]], output[$pair * 2]);
                            output[$pair * 2 + 1] =
                                mma::<false>(packed[$inner], [b[2], b[3]], output[$pair * 2 + 1]);
                        }};
                    }
                    sixteen!(pair);
                }};
            }
            pv_step!(0);
            pv_step!(1);
            wait();
            key += 32;
        }
        for i in 0..2 {
            denominator[i] += shuffle(denominator[i], 1);
            denominator[i] += shuffle(denominator[i], 2);
            compensation[i] += shuffle(compensation[i], 1);
            compensation[i] += shuffle(compensation[i], 2);
            denominator[i] -= compensation[i];
        }
        let inv = [reciprocal(denominator[0]), reciprocal(denominator[1])];
        macro_rules! write {
            ($i:expr) => {{
                let col = d_half * 256 + $i * 8 + (lane & 3) * 2;
                if qstart + r0 < p.rows {
                    let dst = p.out.wrapping_add(
                        ((qstart + r0) as usize * p.q_heads as usize + head as usize) * 512
                            + col as usize,
                    );
                    asm!("st.global.u32 [{p}], {x};",
                        p=in(reg64) dst,
                        x=in(reg32) pack::<false>(output[$i][0] * inv[0], output[$i][1] * inv[0]));
                }
                if qstart + r1 < p.rows {
                    let dst = p.out.wrapping_add(
                        ((qstart + r1) as usize * p.q_heads as usize + head as usize) * 512
                            + col as usize,
                    );
                    asm!("st.global.u32 [{p}], {x};",
                        p=in(reg64) dst,
                        x=in(reg32) pack::<false>(output[$i][2] * inv[1], output[$i][3] * inv[1]));
                }
            }};
        }
        thirty_two!(write);
        if d_half == 0 && lane & 3 == 0 {
            for i in 0..2 {
                let row = qstart + if i == 0 { r0 } else { r1 };
                if row < p.rows {
                    let value = peak[i] * scale + logarithm(denominator[i]);
                    *p.lse.add(head as usize * p.rows as usize + row as usize) = value;
                }
            }
        }
    }
}

/// # Safety
/// Launch uses 256 threads, 131072 shared bytes (BQ=128, BK=64) and buffers covering declared extents.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_sm80(p: Attention) {
    unsafe {
        let p = resolve_position(p);
        attention_sm80_q128::<256, 32, 0>(p, p.start + p.rows, 0, 0, 0.0625, core::ptr::null(), 0);
    }
}

/// # Safety
/// All keys below `keys` are populated; launch uses 256 threads and 131072 shared bytes (BQ=128, BK=64).
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_bidirectional_sm80(
    p: Attention,
    keys: u32,
) {
    unsafe {
        attention_sm80_q128::<256, 32, 1>(
            resolve_position(p),
            keys,
            0,
            0,
            0.0625,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Launch uses 256 threads, 131072 shared bytes (BQ=128, BK=64) and buffers covering declared extents.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_scored_sm80(p: Attention, scale: f32) {
    unsafe {
        let p = resolve_position(p);
        attention_sm80_q128::<256, 32, 0>(p, p.start + p.rows, 0, 0, scale, core::ptr::null(), 0);
    }
}

/// # Safety
/// All keys below `keys` are populated; launch uses 256 threads and 131072 shared bytes (BQ=128, BK=64).
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_bidirectional_scored_sm80(
    p: Attention,
    keys: u32,
    scale: f32,
) {
    unsafe {
        attention_sm80_q128::<256, 32, 1>(
            resolve_position(p),
            keys,
            0,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Keys with `query - window <= key <= query` are visible; launch uses 256 threads and 131072 shared bytes.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_window_sm80(
    p: Attention,
    window: u32,
    scale: f32,
) {
    unsafe {
        let p = resolve_position(p);
        attention_sm80_q128::<256, 32, 3>(
            p,
            p.start + p.rows,
            window,
            0,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Keys with `query - left <= key <= query + right` are visible; launch uses 256 threads and 131072 shared bytes.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_symmetric_sm80(
    p: Attention,
    keys: u32,
    left: u32,
    right: u32,
    scale: f32,
) {
    unsafe {
        attention_sm80_q128::<256, 32, 6>(
            resolve_position(p),
            keys,
            left,
            right,
            scale,
            core::ptr::null(),
            0,
        );
    }
}

/// # Safety
/// Blocks cover [origin + start, origin + start + rows, 2]; launch uses 256 threads and 131072 shared bytes.
#[cfg(ff_sm80)]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d256_blocks_sm80(
    p: Attention,
    keys: u32,
    window: u32,
    scale: f32,
    blocks: *const u32,
    origin: u32,
) {
    unsafe {
        let p = resolve_position(p);
        attention_sm80_q128::<256, 32, 5>(p, keys, window, 0, scale, blocks, origin);
    }
}

#[cfg(ff_sm80)]
#[inline(always)]
unsafe fn attention_sm80_q128<const D: usize, const OUTPUT: usize, const MODE: u32>(
    p: Attention,
    end: u32,
    prefix: u32,
    right: u32,
    scale: f32,
    blocks: *const u32,
    origin: u32,
) {
    unsafe {
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid, b=out(reg32) tile, h=out(reg32) head, s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 128;
        let diagonal = p.start + qstart;
        let sk = sm + (256 * D) as u32;
        let sv = sm + (384 * D) as u32;
        let stop = if MODE == 5 {
            block_bounds(p, (qstart + 127).min(p.rows - 1), prefix, blocks, origin)[1].min(end)
        } else if MODE == 1 {
            end
        } else if MODE == 6 {
            end.min(diagonal + 128 + right)
        } else if MODE == 2 {
            end.min(prefix.max(diagonal + 128))
        } else {
            end.min(diagonal + 128)
        };
        let interior = if MODE == 5 {
            block_bounds(p, qstart, prefix, blocks, origin)[1].min(end)
        } else if MODE == 1 {
            end
        } else if MODE == 6 {
            end.min(diagonal + right)
        } else if MODE == 2 {
            end.min(prefix.max(diagonal))
        } else {
            end.min(diagonal)
        };
        let copy_width = D as u32 / 8;
        let copy_row = tid / copy_width;
        let copy_lane = tid % copy_width;
        let copy_col = copy_lane * 8;
        let copy_shared = address(0, copy_row, copy_col, D as u32);
        let kv = (head / p.group) as usize * p.capacity as usize * D;
        let first = if MODE == 5 {
            block_bounds(p, qstart, prefix, blocks, origin)[0] / 64 * 64
        } else if MODE == 3 || MODE == 6 {
            diagonal.saturating_sub(prefix) / 64 * 64
        } else {
            0
        };
        let mut kp =
            p.k.wrapping_add(kv + (first + copy_row) as usize * D + copy_col as usize);
        let mut vp =
            p.v.wrapping_add(kv + (first + copy_row) as usize * D + copy_col as usize);
        macro_rules! copy_q {
            ($i:expr) => {{
                let row = copy_row + $i * (2048 / D as u32);
                copy(
                    sm + copy_shared + $i * 4096,
                    p.q.wrapping_add(
                        (qstart + row) as usize * p.q_stride as usize
                            + head as usize * D
                            + copy_col as usize,
                    ),
                    qstart + row < p.rows,
                );
            }};
        }
        if D == 256 {
            sixteen!(copy_q);
        } else {
            eight!(copy_q);
        }
        copy_kv_sm80::<D, true>(sk + copy_shared, kp, first + copy_row, end);
        commit();
        wait();
        let qr = warp * 16 + (lane & 15);
        let qc = (lane >> 4) * 8;
        let kr = (lane & 7) + (lane >> 4) * 8;
        let kc = ((lane >> 3) & 1) * 8;
        let vr = lane & 15;
        let vc = (lane >> 4) * 8;
        let qb = [
            address(sm, qr, qc, D as u32),
            address(sm, qr, qc + 16, D as u32),
            address(sm, qr, qc + 32, D as u32),
            address(sm, qr, qc + 48, D as u32),
        ];
        let kb = [
            address(sk, kr, kc, D as u32),
            address(sk, kr, kc + 16, D as u32),
            address(sk, kr, kc + 32, D as u32),
            address(sk, kr, kc + 48, D as u32),
        ];
        let vb = [
            address(sv, vr, vc, D as u32),
            address(sv, vr, vc + 16, D as u32),
            address(sv, vr, vc + 32, D as u32),
            address(sv, vr, vc + 48, D as u32),
        ];
        let mut output = [[0.0f32; 4]; OUTPUT];
        let mut peak = [f32::NEG_INFINITY; 2];
        let mut denominator = [0.0f32; 2];
        let r0 = warp * 16 + (lane >> 2);
        let r1 = r0 + 8;
        let mut key = first;
        macro_rules! tile_step {
            ($masked:expr) => {{
                copy_kv_sm80::<D, $masked>(sv + copy_shared, vp, key + copy_row, end);
                commit();
                let mut scores = [[0.0f32; 4]; 8];
                macro_rules! qk_step {
                    ($inner:expr) => {{
                        let a = ld4::<{ ($inner / 4) * 128 }>(qb[$inner % 4]);
                        macro_rules! qk_pair {
                            ($pair:expr) => {{
                                let b = if D == 256 {
                                    ld4::<{ ($inner / 4) * 128 + $pair * 8192 }>(kb[$inner % 4])
                                } else {
                                    ld4::<{ ($inner / 4) * 128 + $pair * 4096 }>(kb[$inner % 4])
                                };
                                scores[$pair * 2] =
                                    mma::<false>(a, [b[0], b[1]], scores[$pair * 2]);
                                scores[$pair * 2 + 1] =
                                    mma::<false>(a, [b[2], b[3]], scores[$pair * 2 + 1]);
                            }};
                        }
                        four!(qk_pair);
                    }};
                }
                sixteen!(qk_step);
                wait();
                let next_key = key + 64;
                kp = kp.wrapping_add(64 * D);
                if next_key < stop {
                    if next_key + 64 <= end {
                        copy_kv_sm80::<D, false>(sk + copy_shared, kp, next_key + copy_row, end);
                    } else {
                        copy_kv_sm80::<D, true>(sk + copy_shared, kp, next_key + copy_row, end);
                    }
                    commit();
                }
                let mut next = peak;
                let (lane_m, r0_m, r1_m, qstart_m, diagonal_m) = (lane, r0, r1, qstart, diagonal);
                let upper = |row: u32| {
                    if MODE == 5 {
                        block_bounds(p, qstart_m + row, prefix, blocks, origin)[1].min(end)
                    } else if MODE == 1 {
                        end
                    } else if MODE == 2 {
                        prefix.max(diagonal_m + row + 1).min(end)
                    } else if MODE == 6 {
                        (diagonal_m + row + 1 + right).min(end)
                    } else {
                        (diagonal_m + row + 1).min(end)
                    }
                };
                macro_rules! mask_max {
                    ($n:expr) => {{
                        if $masked || MODE == 3 || MODE == 5 {
                            let col = key + $n * 8 + (lane_m & 3) * 2;
                            if col >= upper(r0_m) {
                                scores[$n][0] = f32::NEG_INFINITY;
                            }
                            if col + 1 >= upper(r0_m) {
                                scores[$n][1] = f32::NEG_INFINITY;
                            }
                            if col >= upper(r1_m) {
                                scores[$n][2] = f32::NEG_INFINITY;
                            }
                            if col + 1 >= upper(r1_m) {
                                scores[$n][3] = f32::NEG_INFINITY;
                            }
                        }
                        if MODE == 3 || MODE == 5 || MODE == 6 {
                            let col = key + $n * 8 + (lane_m & 3) * 2;
                            let lo0 = if MODE == 5 {
                                block_bounds(p, qstart_m + r0_m, prefix, blocks, origin)[0]
                            } else {
                                (diagonal_m + r0_m).saturating_sub(prefix)
                            };
                            let lo1 = if MODE == 5 {
                                block_bounds(p, qstart_m + r1_m, prefix, blocks, origin)[0]
                            } else {
                                (diagonal_m + r1_m).saturating_sub(prefix)
                            };
                            if col < lo0 {
                                scores[$n][0] = f32::NEG_INFINITY;
                            }
                            if col + 1 < lo0 {
                                scores[$n][1] = f32::NEG_INFINITY;
                            }
                            if col < lo1 {
                                scores[$n][2] = f32::NEG_INFINITY;
                            }
                            if col + 1 < lo1 {
                                scores[$n][3] = f32::NEG_INFINITY;
                            }
                        }
                        next[0] = maximum(next[0], maximum(scores[$n][0], scores[$n][1]));
                        next[1] = maximum(next[1], maximum(scores[$n][2], scores[$n][3]));
                    }};
                }
                eight!(mask_max);
                next[0] = maximum(next[0], shuffle(next[0], 1));
                next[0] = maximum(next[0], shuffle(next[0], 2));
                next[1] = maximum(next[1], shuffle(next[1], 1));
                next[1] = maximum(next[1], shuffle(next[1], 2));
                let mut negative_peak = [
                    -next[0] * (core::f32::consts::LOG2_E * scale),
                    -next[1] * (core::f32::consts::LOG2_E * scale),
                ];
                let mut alpha = [
                    probability::<{ D }>(peak[0] - next[0], 0.0, scale),
                    probability::<{ D }>(peak[1] - next[1], 0.0, scale),
                ];
                if MODE == 3 || MODE == 5 || MODE == 6 {
                    for row in 0..2 {
                        if next[row] == f32::NEG_INFINITY {
                            negative_peak[row] = 0.0;
                            alpha[row] = 0.0;
                        }
                    }
                }
                let mut sum = [0.0f32; 2];
                macro_rules! rescale {
                    ($n:expr) => {{
                        output[$n][0] *= alpha[0];
                        output[$n][1] *= alpha[0];
                        output[$n][2] *= alpha[1];
                        output[$n][3] *= alpha[1];
                    }};
                }
                let mut packed = [[0u32; 4]; 4];
                macro_rules! probabilities {
                    ($n:expr) => {{
                        let a = probability::<{ D }>(scores[$n][0], negative_peak[0], scale);
                        let b = probability::<{ D }>(scores[$n][1], negative_peak[0], scale);
                        let c = probability::<{ D }>(scores[$n][2], negative_peak[1], scale);
                        let d = probability::<{ D }>(scores[$n][3], negative_peak[1], scale);
                        sum[0] += a + b;
                        sum[1] += c + d;
                        packed[$n / 2][($n % 2) * 2] = pack::<false>(a, b);
                        packed[$n / 2][($n % 2) * 2 + 1] = pack::<false>(c, d);
                    }};
                }
                eight!(probabilities);
                denominator[0] = denominator[0] * alpha[0] + sum[0];
                denominator[1] = denominator[1] * alpha[1] + sum[1];
                peak = next;
                thirty_two!(rescale);
                macro_rules! pv_step {
                    ($inner:expr) => {{
                        let a = packed[$inner];
                        macro_rules! pv_pair {
                            ($pair:expr) => {{
                                let b = ld4_trans::<{ ($pair / 4) * 128 + $inner * 8192 }>(
                                    vb[$pair % 4],
                                );
                                output[$pair * 2] =
                                    mma::<false>(a, [b[0], b[1]], output[$pair * 2]);
                                output[$pair * 2 + 1] =
                                    mma::<false>(a, [b[2], b[3]], output[$pair * 2 + 1]);
                            }};
                        }
                        sixteen!(pv_pair);
                    }};
                }
                four!(pv_step);
                wait();
            }};
        }
        while key + 64 <= interior {
            tile_step!(false);
            key += 64;
            vp = vp.wrapping_add(64 * D);
        }
        while key < stop {
            tile_step!(true);
            key += 64;
            vp = vp.wrapping_add(64 * D);
        }
        let (tid, tile, head, sm): (u32, u32, u32, u32);
        asm!("mov.u32 {t}, %tid.x; mov.u32 {b}, %ctaid.x; mov.u32 {h}, %ctaid.y; mov.u32 {s}, attention_shared;",
            t=out(reg32) tid, b=out(reg32) tile, h=out(reg32) head, s=out(reg32) sm);
        let lane = tid & 31;
        let warp = tid >> 5;
        let qstart = tile * 128;
        let copy_row = tid / (D as u32 / 8);
        let copy_lane = tid % (D as u32 / 8);
        let copy_col = copy_lane * 8;
        let r0 = warp * 16 + (lane >> 2);
        let r1 = r0 + 8;
        denominator[0] += shuffle(denominator[0], 1);
        denominator[0] += shuffle(denominator[0], 2);
        denominator[1] += shuffle(denominator[1], 1);
        denominator[1] += shuffle(denominator[1], 2);
        let norm = [reciprocal(denominator[0]), reciprocal(denominator[1])];
        if lane & 3 == 0 {
            if qstart + r0 < p.rows {
                p.lse
                    .add((head * p.rows + qstart + r0) as usize)
                    .write(peak[0] * scale + logarithm(denominator[0]));
            }
            if qstart + r1 < p.rows {
                p.lse
                    .add((head * p.rows + qstart + r1) as usize)
                    .write(peak[1] * scale + logarithm(denominator[1]));
            }
        }
        macro_rules! stage_output {
            ($group:expr) => {{
                let base = sm + warp * (32 * D) as u32 + $group * 1024 + (lane ^ $group) * 16;
                store_shared4(
                    base,
                    [
                        pack::<false>(
                            output[$group * 4][0] * norm[0],
                            output[$group * 4][1] * norm[0],
                        ),
                        pack::<false>(
                            output[$group * 4 + 1][0] * norm[0],
                            output[$group * 4 + 1][1] * norm[0],
                        ),
                        pack::<false>(
                            output[$group * 4 + 2][0] * norm[0],
                            output[$group * 4 + 2][1] * norm[0],
                        ),
                        pack::<false>(
                            output[$group * 4 + 3][0] * norm[0],
                            output[$group * 4 + 3][1] * norm[0],
                        ),
                    ],
                );
                store_shared4(
                    base + 512,
                    [
                        pack::<false>(
                            output[$group * 4][2] * norm[1],
                            output[$group * 4][3] * norm[1],
                        ),
                        pack::<false>(
                            output[$group * 4 + 1][2] * norm[1],
                            output[$group * 4 + 1][3] * norm[1],
                        ),
                        pack::<false>(
                            output[$group * 4 + 2][2] * norm[1],
                            output[$group * 4 + 2][3] * norm[1],
                        ),
                        pack::<false>(
                            output[$group * 4 + 3][2] * norm[1],
                            output[$group * 4 + 3][3] * norm[1],
                        ),
                    ],
                );
            }};
        }
        if D == 256 {
            eight!(stage_output);
        } else {
            four!(stage_output);
        }
        barrier();
        macro_rules! write_output {
            ($step:expr) => {{
                let row = copy_row + $step * (2048 / D as u32);
                if qstart + row < p.rows {
                    let base = sm
                        + (row / 16) * (32 * D) as u32
                        + (copy_lane / 4) * 1024
                        + ((row / 8) & 1) * 512
                        + (copy_lane & 3) * 4;
                    let source = ((row & 7) * 4) ^ (copy_lane / 4);
                    let values = [
                        load_shared(base + source * 16),
                        load_shared(base + (source ^ 1) * 16),
                        load_shared(base + (source ^ 2) * 16),
                        load_shared(base + (source ^ 3) * 16),
                    ];
                    let dst = p.out.wrapping_add(
                        ((qstart + row) as usize * p.q_heads as usize + head as usize) * D
                            + copy_col as usize,
                    );
                    store_global4(dst, values);
                }
            }};
        }
        if D == 256 {
            sixteen!(write_output);
        } else {
            eight!(write_output);
        }
    }
}

/// # Safety
/// Grid is `(ceil(max_q_rows / 64), q_heads, num_windows)`, 128 threads, 49152 shared bytes.
/// Traps on zero `count`, zero `q_rows`, `q_rows > gridDim.x * 64`, or `q_first + q_rows > p.rows`.
/// Windows must cover disjoint `[q_first, q_first + q_rows)`; every `index[at..at + count]` is `< p.capacity`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn attention_prefill_d128_bidirectional_rows(
    p: Attention,
    windows: *const RowWindow,
    index: *const u32,
) {
    unsafe {
        let (tile, tiles, win_id): (u32, u32, u32);
        asm!(
            "mov.u32 {b}, %ctaid.x; mov.u32 {n}, %nctaid.x; mov.u32 {z}, %ctaid.z;",
            b = out(reg32) tile,
            n = out(reg32) tiles,
            z = out(reg32) win_id
        );
        let win = *windows.add(win_id as usize);
        if win.count == 0
            || win.q_rows == 0
            || win.q_rows > tiles.saturating_mul(64)
            || win.q_first > p.rows
            || win.q_rows > p.rows - win.q_first
        {
            asm!("trap;", options(noreturn));
        }
        if tile * 64 >= win.q_rows {
            return;
        }
        let mut wp = resolve_position(p);
        wp.q =
            wp.q.wrapping_add(win.q_first as usize * wp.q_stride as usize);
        attention::<128, 16, 7, 128, SM75_F16, true, false>(
            wp,
            win.count,
            win.q_rows,
            0,
            core::f32::consts::FRAC_1_SQRT_2 / 8.0,
            index.add(win.at as usize),
            win.q_first,
        );
    }
}
