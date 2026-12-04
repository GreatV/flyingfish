use super::{Device, PushKernelArg, cubin, structure_implicit_launch};
use anyhow::{Context, Result, ensure};
use half::f16;

const CONV3D_IMPLICIT_MAX_ULP: u32 = 0;

#[derive(Clone, Copy)]
struct ConvGeom {
    side: usize,
    ci: usize,
    co: usize,
    reflect: bool,
}

fn pattern(i: usize) -> i32 {
    const VALUES: [i32; 5] = [-2, -1, 0, 1, 2];
    VALUES[i.wrapping_mul(3).wrapping_add(1) % 5]
}

fn ordered_f16(bits: u16) -> i32 {
    let signed = i32::from(i16::from_ne_bytes(bits.to_ne_bytes()));
    if signed < 0 {
        i32::from(i16::MIN).wrapping_sub(signed)
    } else {
        signed
    }
}

fn ordered_f32(bits: u32) -> i32 {
    let signed = bits as i32;
    if signed < 0 {
        i32::MIN.wrapping_sub(signed)
    } else {
        signed
    }
}

fn ulp_f16(a: u16, b: u16) -> u32 {
    ordered_f16(a).abs_diff(ordered_f16(b))
}

fn ulp_f32(a: u32, b: u32) -> u32 {
    ordered_f32(a).abs_diff(ordered_f32(b))
}

#[inline(always)]
fn axis_index(i: isize, side: usize, reflect: bool) -> Option<usize> {
    let n = isize::try_from(side).ok()?;
    if (0..n).contains(&i) {
        return usize::try_from(i).ok();
    }
    if !reflect {
        return None;
    }
    let reflected = if i < 0 { -i } else { 2 * (n - 1) - i };
    if (0..n).contains(&reflected) {
        usize::try_from(reflected).ok()
    } else {
        None
    }
}

#[inline(always)]
fn neighbor(origin: usize, delta: usize, side: usize, reflect: bool) -> Option<usize> {
    axis_index(origin as isize + delta as isize - 1, side, reflect)
}

#[inline(always)]
fn tap_product(x: &[i32], w: &[i32], geom: ConvGeom, at: [usize; 4], tap: [usize; 4]) -> f64 {
    let [xv, yv, zv, o] = at;
    let [kx, ky, kz, c] = tap;
    let Some(ix) = neighbor(xv, kx, geom.side, geom.reflect) else {
        return 0.0;
    };
    let Some(iy) = neighbor(yv, ky, geom.side, geom.reflect) else {
        return 0.0;
    };
    let Some(iz) = neighbor(zv, kz, geom.side, geom.reflect) else {
        return 0.0;
    };
    let p = (iz * geom.side + iy) * geom.side + ix;
    let weight = kz * 9 + ky * 3 + kx;
    f64::from(x[p * geom.ci + c]) * f64::from(w[(o * geom.ci + c) * 27 + weight])
}

#[inline(always)]
fn dot_at(x: &[i32], w: &[i32], geom: ConvGeom, at: [usize; 4]) -> f64 {
    let mut sum = 0.0f64;
    for c in 0..geom.ci {
        for kz in 0..3 {
            for ky in 0..3 {
                for kx in 0..3 {
                    sum += tap_product(x, w, geom, at, [kx, ky, kz, c]);
                }
            }
        }
    }
    sum
}

fn product(x: &[i32], w: &[i32], geom: ConvGeom) -> Result<Vec<f64>> {
    let voxels = geom.side.checked_pow(3).context("side overflow")?;
    ensure!(
        x.len() == voxels * geom.ci && w.len() == geom.co * geom.ci * 27,
        "conv fixture length"
    );
    let mut y = vec![0.0; voxels * geom.co];
    for z in 0..geom.side {
        for yv in 0..geom.side {
            for xv in 0..geom.side {
                let p = (z * geom.side + yv) * geom.side + xv;
                for o in 0..geom.co {
                    y[p * geom.co + o] = dot_at(x, w, geom, [xv, yv, z, o]);
                }
            }
        }
    }
    Ok(y)
}

fn exact_integer(sum: f64) -> Result<f32> {
    let rounded = sum as i32;
    ensure!(
        sum.is_finite() && sum.abs() <= 55296.0 && f64::from(rounded).to_bits() == sum.to_bits(),
        "oracle sum {sum} is outside the exact integer range"
    );
    Ok(rounded as f32)
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn check_f16(got: &[f16], sums: &[f64]) -> Result<()> {
    ensure!(got.len() == sums.len(), "f16 length");
    for (i, (&value, &sum)) in got.iter().zip(sums).enumerate() {
        let expect = f16::from_f32(exact_integer(sum)?);
        let ulp = ulp_f16(value.to_bits(), expect.to_bits());
        ensure!(
            ulp == CONV3D_IMPLICIT_MAX_ULP,
            "f16 index {i} got {got_bits:04x} expect {expect_bits:04x} ulp {ulp}",
            got_bits = value.to_bits(),
            expect_bits = expect.to_bits(),
        );
    }
    Ok(())
}

fn check_f32(got: &[f32], sums: &[f64]) -> Result<()> {
    ensure!(got.len() == sums.len(), "f32 length");
    for (i, (&value, &sum)) in got.iter().zip(sums).enumerate() {
        let expect = exact_integer(sum)?;
        let ulp = ulp_f32(value.to_bits(), expect.to_bits());
        ensure!(
            ulp == CONV3D_IMPLICIT_MAX_ULP,
            "f32 index {i} got {got_bits:08x} expect {expect_bits:08x} ulp {ulp}",
            got_bits = value.to_bits(),
            expect_bits = expect.to_bits(),
        );
    }
    Ok(())
}

fn launch_f16(device: &Device, x: &[i32], w: &[i32], geom: ConvGeom) -> Result<()> {
    let sums = product(x, w, geom)?;
    let x_h: Vec<f16> = x.iter().map(|v| f16::from_f32(*v as f32)).collect();
    let w_h: Vec<f16> = w.iter().map(|v| f16::from_f32(*v as f32)).collect();
    let x_d = device.stream.clone_htod(&x_h)?;
    let w_d = device.stream.clone_htod(&w_h)?;
    let y_d = device.stream.alloc_zeros::<f16>(sums.len())?;
    let kernel =
        cubin::module(&device.ctx, "conv3d_implicit")?.load_function("conv3d_implicit_f16")?;
    let config = structure_implicit_launch(geom.side, geom.co, true)?;
    unsafe {
        device
            .stream
            .launch_builder(&kernel)
            .arg(&x_d)
            .arg(&w_d)
            .arg(&y_d)
            .arg(&u32::try_from(geom.side)?)
            .arg(&u32::try_from(geom.ci)?)
            .arg(&u32::try_from(geom.co)?)
            .launch(config)?;
    }
    device.stream.synchronize()?;
    check_f16(&device.stream.clone_dtoh(&y_d)?, &sums)
}

fn launch_f32(device: &Device, x: &[i32], w: &[i32], geom: ConvGeom) -> Result<()> {
    let sums = product(x, w, geom)?;
    let x_h: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    let w_h: Vec<f32> = w.iter().map(|v| *v as f32).collect();
    let x_d = device.stream.clone_htod(&x_h)?;
    let w_d = device.stream.clone_htod(&w_h)?;
    let y_d = device.stream.alloc_zeros::<f32>(sums.len())?;
    let kernel =
        cubin::module(&device.ctx, "conv3d_implicit")?.load_function("conv3d_implicit_f32")?;
    let config = structure_implicit_launch(geom.side, geom.co, false)?;
    unsafe {
        device
            .stream
            .launch_builder(&kernel)
            .arg(&x_d)
            .arg(&w_d)
            .arg(&y_d)
            .arg(&u32::try_from(geom.side)?)
            .arg(&u32::try_from(geom.ci)?)
            .arg(&u32::try_from(geom.co)?)
            .launch(config)?;
    }
    device.stream.synchronize()?;
    check_f32(&device.stream.clone_dtoh(&y_d)?, &sums)
}

fn patterned(geom: ConvGeom) -> (Vec<i32>, Vec<i32>) {
    let voxels = geom.side.pow(3);
    let x: Vec<i32> = (0..voxels * geom.ci).map(pattern).collect();
    let w: Vec<i32> = (0..geom.co * geom.ci * 27).map(pattern).collect();
    (x, w)
}

fn cuobjdump_bin() -> std::path::PathBuf {
    std::env::var_os("CUDA_HOME")
        .map(|home| std::path::Path::new(&home).join("bin/cuobjdump"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"))
}

fn function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
    let marker = format!("Function : {name}\n");
    let start = dump.find(&marker)? + marker.len();
    let rest = &dump[start..];
    let end = rest.find("Function :").unwrap_or(rest.len());
    Some(&rest[..end])
}

fn function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
    let marker = format!("Function {function}:");
    let rest = dump
        .find(&marker)
        .map(|start| &dump[start + marker.len()..])
        .with_context(|| format!("{function} resources"))?;
    let end = rest.find("Function ").unwrap_or(rest.len());
    let block = &rest[..end];
    let field = |name: &str| -> Result<u32> {
        block
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.parse().ok())
            .with_context(|| format!("missing {name}"))
    };
    Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
}

fn sass_ops(body: &str) -> Vec<&str> {
    body.split_whitespace()
        .map(|word| word.trim_end_matches(';'))
        .filter(|word| word.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
        .collect()
}

fn spill_count(ops: &[&str]) -> usize {
    ops.iter()
        .filter(|code| {
            **code == "STL"
                || code.starts_with("STL.")
                || **code == "LDL"
                || code.starts_with("LDL.")
        })
        .count()
}

fn assert_symbol(sm: u32, sass: &str, usage: &str, name: &str) -> Result<()> {
    let body = function_sass(sass, name).with_context(|| format!("sm_{sm} {name} missing"))?;
    let ops = sass_ops(body);
    let spills = spill_count(&ops);
    let hmma = ops.iter().filter(|op| op.starts_with("HMMA")).count();
    let (reg, stack, local) = function_resources(usage, name)?;
    ensure!(
        stack == 0 && local == 0 && spills == 0,
        "sm_{sm} {name} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills} HMMA={hmma}"
    );
    // F16 HMMA on every compiled arch. F32 stays SIMT. F16 smem pairs are ld.shared.b32.
    if name == "conv3d_implicit_f16" {
        let lds_u16 = ops.iter().filter(|op| op.starts_with("LDS.U16")).count();
        ensure!(hmma > 0, "sm_{sm} {name} HMMA={hmma}");
        ensure!(lds_u16 == 0, "sm_{sm} {name} LDS.U16={lds_u16}");
    } else if name == "conv3d_implicit_f32" {
        ensure!(hmma == 0, "sm_{sm} {name} HMMA={hmma}");
    }
    Ok(())
}

struct CubinTemp(std::path::PathBuf);
impl Drop for CubinTemp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn structure_implicit_conv_cubin_is_spill_free() -> Result<()> {
    let sms = cubin::arches();
    ensure!(!sms.is_empty(), "conv3d_implicit cubin missing");
    for &sm in sms {
        let bytes = cubin::bytes("conv3d_implicit", sm)
            .with_context(|| format!("conv3d_implicit cubin sm_{sm}"))?;
        let temp = CubinTemp(
            std::env::temp_dir().join(format!("conv3d-implicit-{}-{sm}.cubin", std::process::id())),
        );
        std::fs::write(&temp.0, bytes).context("conv3d_implicit cubin")?;
        let sass = std::process::Command::new(cuobjdump_bin())
            .arg("-sass")
            .arg(&temp.0)
            .output()
            .context("cuobjdump")?;
        let resources = std::process::Command::new(cuobjdump_bin())
            .arg("-res-usage")
            .arg(&temp.0)
            .output()
            .context("cuobjdump resources")?;
        let err = String::from_utf8_lossy(&sass.stderr);
        ensure!(
            sass.status.success(),
            "cuobjdump sm_{sm} status {} {err}",
            sass.status
        );
        let usage_err = String::from_utf8_lossy(&resources.stderr);
        ensure!(
            resources.status.success(),
            "cuobjdump resources sm_{sm} status {} {usage_err}",
            resources.status
        );
        let text = String::from_utf8_lossy(&sass.stdout);
        let usage = String::from_utf8_lossy(&resources.stdout);
        assert_symbol(sm, &text, &usage, "conv3d_implicit_f16")?;
        assert_symbol(sm, &text, &usage, "conv3d_implicit_f32")?;
    }
    Ok(())
}

fn far_corner(device: &Device) -> Result<()> {
    let geom = ConvGeom {
        side: 4,
        ci: 4,
        co: 3,
        reflect: false,
    };
    let (x, _) = patterned(geom);
    let mut corner = vec![0i32; geom.co * geom.ci * 27];
    let mut center = vec![0i32; corner.len()];
    for o in 0..geom.co {
        for c in 0..geom.ci {
            corner[(o * geom.ci + c) * 27 + 26] = 1;
            center[(o * geom.ci + c) * 27 + 13] = 1;
        }
    }
    let corner_sums = product(&x, &corner, geom)?;
    let center_sums = product(&x, &center, geom)?;
    ensure!(
        !same_bits(&corner_sums, &center_sums),
        "far-corner gather matches the center tap"
    );
    launch_f16(device, &x, &corner, geom)
}

fn zero_pad_not_reflect(device: &Device) -> Result<()> {
    let geom = ConvGeom {
        side: 2,
        ci: 4,
        co: 3,
        reflect: false,
    };
    let mut x = vec![0i32; geom.side.pow(3) * geom.ci];
    let p = (geom.side + 1) * geom.side + 1;
    x[p * geom.ci] = 1;
    let mut w = vec![0i32; geom.co * geom.ci * 27];
    w[0] = 1;
    let zero = product(&x, &w, geom)?;
    let reflected = product(
        &x,
        &w,
        ConvGeom {
            reflect: true,
            ..geom
        },
    )?;
    ensure!(!same_bits(&zero, &reflected), "zero pad matches reflect");
    ensure!(
        zero.iter().all(|value| value.to_bits() == 0),
        "zero-pad control is not zero"
    );
    ensure!(
        reflected[0].to_bits() == 1.0f64.to_bits(),
        "reflect of output (0,0,0) tap 0 is not input (1,1,1)"
    );
    launch_f16(device, &x, &w, geom)
}

#[test]
#[ignore]
fn structure_implicit_conv_matches_f64_zero_pad_oracle_gpu() -> Result<()> {
    println!("CONV3D_IMPLICIT_MAX_ULP={CONV3D_IMPLICIT_MAX_ULP}");
    let device = Device::new(0)?;
    for geom in [
        ConvGeom {
            side: 2,
            ci: 4,
            co: 3,
            reflect: false,
        },
        ConvGeom {
            side: 4,
            ci: 4,
            co: 3,
            reflect: false,
        },
        ConvGeom {
            side: 4,
            ci: 512,
            co: 8,
            reflect: false,
        },
        ConvGeom {
            side: 8,
            ci: 37,
            co: 71,
            reflect: false,
        },
        ConvGeom {
            side: 16,
            ci: 512,
            co: 128,
            reflect: false,
        },
    ] {
        let (x, w) = patterned(geom);
        launch_f16(&device, &x, &w, geom)?;
    }
    for geom in [
        ConvGeom {
            side: 4,
            ci: 8,
            co: 1,
            reflect: false,
        },
        ConvGeom {
            side: 8,
            ci: 8,
            co: 71,
            reflect: false,
        },
        ConvGeom {
            side: 16,
            ci: 8,
            co: 512,
            reflect: false,
        },
    ] {
        let (x, w) = patterned(geom);
        launch_f32(&device, &x, &w, geom)?;
    }
    far_corner(&device)?;
    zero_pad_not_reflect(&device)?;
    Ok(())
}
