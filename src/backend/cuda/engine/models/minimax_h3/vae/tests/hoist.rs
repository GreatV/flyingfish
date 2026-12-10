use super::super::*;

#[test]
fn hoist_admission_skips_where_the_arena_starves_the_pinned_tier() -> Result<()> {
    let total = 4_847_660_208usize;
    // Arena alone fits in remaining spendable host RAM, but arena + pinned tier does not.
    let constrained = total + 1;
    ensure!(
        constrained >= total && !hoist_fits(constrained, total)?,
        "constrained budget admitted the hoist"
    );
    ensure!(
        hoist_fits(total.saturating_mul(2), total)?,
        "healthy budget skipped the hoist"
    );
    Ok(())
}
