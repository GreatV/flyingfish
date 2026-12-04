use super::{CudaContext, binaries, capability, check, holders, module};
use anyhow::Result;
use std::sync::Arc;

#[test]
#[ignore = "requires a CUDA device"]
fn a_module_is_loaded_once_per_context_and_kept_by_its_holders() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let first = module(&ctx, "norm")?;
    let again = module(&ctx, "norm")?;
    if capability(&ctx)? < 80 {
        assert!(
            !Arc::ptr_eq(&first, &again),
            "below sm_80 a module is loaded for each call"
        );
        assert_eq!(holders(&ctx, "norm"), None, "below sm_80 no module is kept");
        return Ok(());
    }
    assert!(
        Arc::ptr_eq(&first, &again),
        "one module per context and name"
    );
    assert_eq!(holders(&ctx, "norm"), Some(2));
    drop(again);
    assert_eq!(holders(&ctx, "norm"), Some(1));
    let other = module(&ctx, "act")?;
    assert!(!Arc::ptr_eq(&first, &other), "one module per name");
    drop((first, other));
    assert_eq!(holders(&ctx, "norm"), None, "released with its last holder");
    let reloaded = module(&ctx, "norm")?;
    assert_eq!(holders(&ctx, "norm"), Some(1));
    let other_context = CudaContext::new(0)?;
    assert!(
        !Arc::ptr_eq(&reloaded, &module(&other_context, "norm")?),
        "one module a context"
    );
    drop((reloaded, ctx));
    Ok(())
}

#[test]
fn exact_architecture_and_elf_only() {
    for &sm in binaries::ARCHES {
        check(sm).unwrap();
        for name in [
            "embed",
            "norm",
            "rope",
            "act",
            "sample",
            "attention",
            "mhc",
            "latent_window_attention",
        ] {
            let bytes = binaries::cubin(name, sm).unwrap();
            assert_eq!(&bytes[..4], b"\x7fELF");
        }
    }
    assert!(check(0).unwrap_err().to_string().contains("sm_0"));
    assert!(binaries::cubin("norm", 0).is_none());
}
