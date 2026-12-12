use super::CudaContext;
use super::binaries;
use super::capability;
use super::capability_queries;
use super::check;
use super::holders;
use super::module;
use super::optin_shared_queries;
use super::record_device;
use super::test_context;
use crate::backend::cuda::cubin::optin_shared_bytes;
use anyhow::Result;
use std::sync::Arc;

#[test]
#[ignore = "requires a CUDA device"]
fn a_module_is_loaded_once_per_context_and_kept_by_its_holders() -> Result<()> {
    let ctx = test_context(0)?;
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
    let other_context = test_context(0)?;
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
        let sm90 = binaries::cubin("fp8_sm90", sm);
        if sm == 90 {
            assert_eq!(&sm90.unwrap()[..4], b"\x7fELF");
        } else {
            assert!(sm90.is_none(), "fp8_sm90 present on sm_{sm}");
        }
        let sm120 = binaries::cubin("fp8_sm120", sm);
        if matches!(sm, 120 | 121) {
            assert_eq!(&sm120.unwrap()[..4], b"\x7fELF");
        } else {
            assert!(sm120.is_none(), "fp8_sm120 present on sm_{sm}");
        }
    }
    assert!(check(0).unwrap_err().to_string().contains("sm_0"));
    assert!(binaries::cubin("norm", 0).is_none());
}

/// Records are keyed per context: unrecorded contexts error without querying the driver, and
/// recording queries the driver once for both capability and opt-in shared memory.
#[test]
#[ignore = "requires a CUDA device"]
fn capability_is_read_from_a_record_keyed_by_context() -> Result<()> {
    let first = test_context(0)?;
    let second = test_context(0)?;
    assert_eq!(capability(&first)?, capability(&second)?);
    assert_eq!(optin_shared_bytes(&first)?, optin_shared_bytes(&second)?);
    let cap_before = capability_queries();
    let optin_before = optin_shared_queries();
    let bare = CudaContext::new(0)?;
    let addr = format!("{:p}", Arc::as_ptr(&bare));
    for err in [
        capability(&bare).unwrap_err().to_string(),
        optin_shared_bytes(&bare).unwrap_err().to_string(),
    ] {
        assert!(err.contains(&addr) && err.contains("no recorded"), "{err}");
    }
    assert_eq!(capability_queries(), cap_before);
    assert_eq!(optin_shared_queries(), optin_before);
    record_device(&bare)?;
    assert_eq!(capability(&bare)?, capability(&first)?);
    assert_eq!(optin_shared_bytes(&bare)?, optin_shared_bytes(&first)?);
    assert_eq!(capability_queries(), cap_before + 1);
    assert_eq!(optin_shared_queries(), optin_before + 1);
    assert_eq!(capability(&bare)?, capability(&first)?);
    assert_eq!(optin_shared_bytes(&bare)?, optin_shared_bytes(&first)?);
    assert_eq!(capability_queries(), cap_before + 1);
    assert_eq!(optin_shared_queries(), optin_before + 1);
    let other = CudaContext::new(0)?;
    assert!(capability(&other).is_err());
    assert!(optin_shared_bytes(&other).is_err());
    Ok(())
}
