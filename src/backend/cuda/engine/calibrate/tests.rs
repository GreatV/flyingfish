use super::*;

#[test]
fn parse_cpu_list_handles_ranges_singles_and_rejects_reversed() -> Result<()> {
    let mut allowed = parse_cpu_list("0-3,8,10-12")?;
    let online = parse_cpu_list("0-1,8,11-15")?;
    allowed.retain(|cpu| online.contains(cpu));
    assert_eq!(
        allowed.into_iter().collect::<Vec<_>>(),
        vec![0, 1, 8, 11, 12]
    );
    assert!(parse_cpu_list("4-2").is_err());
    assert!(parse_cpu_list("x").is_err());
    Ok(())
}

#[test]
fn cpu_identity_names_every_distinct_processor_block() -> Result<()> {
    let x86_block = |n: usize| {
        format!(
            "processor\t: {n}\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\nmodel name\t: fixture\nstepping\t: 1\nflags\t\t: fpu vme\n"
        )
    };
    let x86 = format!("{}\n{}", x86_block(0), x86_block(1));
    assert_eq!(
        cpu_identity(&x86)?,
        "vendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\nmodel name\t: fixture\nstepping\t: 1\nflags\t\t: fpu vme"
    );
    let arm64_block = |n: usize, part: &str| {
        format!(
            "processor\t: {n}\nBogoMIPS\t: 2000.00\nFeatures\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: {part}\nCPU revision\t: 1\n"
        )
    };
    let little = "0xd87";
    let big = "0xd85";
    let mut arm64 = String::new();
    for n in 0..20 {
        let part = match n {
            5..=9 | 15..=19 => big,
            _ => little,
        };
        arm64.push_str(&arm64_block(n, part));
        arm64.push('\n');
    }
    let little_lines = "Features\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd87\nCPU revision\t: 1";
    let big_lines = "Features\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd85\nCPU revision\t: 1";
    let identity = cpu_identity(&arm64)?;
    assert_eq!(identity, format!("{little_lines}\n{big_lines}"));
    let other = arm64.replace("CPU part\t: 0xd85", "CPU part\t: 0xd86");
    assert_eq!(other.matches("0xd86").count(), 10);
    assert_ne!(cpu_identity(&other)?, identity);
    let error = cpu_identity("processor\t: 0\nBogoMIPS\t: 50.00\n").unwrap_err();
    assert!(format!("{error:#}").contains("host CPU identity has no hardware fields"));
    Ok(())
}

mod long;
