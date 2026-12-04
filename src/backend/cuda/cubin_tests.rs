use super::{
    CudaContext, binaries, capability, capability_queries, check, holders, module,
    record_capability, test_context,
};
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
    }
    assert!(check(0).unwrap_err().to_string().contains("sm_0"));
    assert!(binaries::cubin("norm", 0).is_none());
}

/// The record is keyed by context: two contexts of one device keep their own entries, and a
/// context with no record errors naming itself instead of querying the driver.
#[test]
#[ignore = "requires a CUDA device"]
fn capability_is_read_from_a_record_keyed_by_context() -> Result<()> {
    let first = test_context(0)?;
    let second = test_context(0)?;
    assert_eq!(capability(&first)?, capability(&second)?);
    let before = capability_queries();
    let bare = CudaContext::new(0)?;
    let error = capability(&bare)
        .err()
        .map(|error| error.to_string())
        .expect("a context without a record must error");
    assert!(
        error.contains(&format!("{:p}", Arc::as_ptr(&bare))) && error.contains("no recorded"),
        "the error names the context: {error}"
    );
    assert_eq!(
        capability_queries(),
        before,
        "a context without a record does not query the driver"
    );
    let recorded = record_capability(&bare)?;
    assert_eq!(recorded, capability(&first)?);
    assert_eq!(
        capability_queries(),
        before + 1,
        "recording queries the driver once"
    );
    assert_eq!(capability(&bare)?, recorded);
    assert_eq!(
        capability_queries(),
        before + 1,
        "reading a record does not query the driver"
    );
    Ok(())
}

/// A record keyed wrongly, by a constant for every context, would give one device's capability to
/// another; two recorded contexts of one device and the missing record of a third tell them apart.
#[test]
#[ignore = "requires a CUDA device"]
fn a_wrongly_keyed_capability_record_is_refused() -> Result<()> {
    let recorded = test_context(0)?;
    let expected = capability(&recorded)?;
    let bare = CudaContext::new(0)?;
    let refused = capability(&bare).is_err();
    assert!(
        refused,
        "a context without a record must not read another context's record"
    );
    record_capability(&bare)?;
    assert_eq!(capability(&bare)?, expected);
    let other = CudaContext::new(0)?;
    assert!(capability(&other).is_err());
    Ok(())
}

/// The record is keyed by context: two contexts of one device keep their own entries, and a
/// context with no record errors naming itself instead of querying the driver.
#[test]
#[ignore = "requires a CUDA device"]
fn optin_shared_bytes_is_read_from_a_record_keyed_by_context() -> Result<()> {
    let first = test_context(0)?;
    let second = test_context(0)?;
    assert_eq!(
        super::super::optin_shared_bytes(&first)?,
        super::super::optin_shared_bytes(&second)?
    );
    let before = super::super::optin_shared_queries();
    let bare = CudaContext::new(0)?;
    let error = super::super::optin_shared_bytes(&bare)
        .err()
        .map(|error| error.to_string())
        .expect("a context without a record must error");
    assert!(
        error.contains(&format!("{:p}", Arc::as_ptr(&bare))) && error.contains("no recorded"),
        "the error names the context: {error}"
    );
    assert_eq!(
        super::super::optin_shared_queries(),
        before,
        "a context without a record does not query the driver"
    );
    let recorded = super::super::record_optin_shared_bytes(&bare)?;
    assert_eq!(recorded, super::super::optin_shared_bytes(&first)?);
    assert_eq!(
        super::super::optin_shared_queries(),
        before + 1,
        "recording queries the driver once"
    );
    assert_eq!(super::super::optin_shared_bytes(&bare)?, recorded);
    assert_eq!(
        super::super::optin_shared_queries(),
        before + 1,
        "reading a record does not query the driver"
    );
    Ok(())
}

/// A record keyed wrongly, by a constant for every context, would give one device's opt-in shared
/// memory to another; two recorded contexts of one device and the missing record of a third tell
/// them apart.
#[test]
#[ignore = "requires a CUDA device"]
fn a_wrongly_keyed_optin_record_is_refused() -> Result<()> {
    let recorded = test_context(0)?;
    let expected = super::super::optin_shared_bytes(&recorded)?;
    let bare = CudaContext::new(0)?;
    let refused = super::super::optin_shared_bytes(&bare).is_err();
    assert!(
        refused,
        "a context without a record must not read another context's record"
    );
    super::super::record_optin_shared_bytes(&bare)?;
    assert_eq!(super::super::optin_shared_bytes(&bare)?, expected);
    let other = CudaContext::new(0)?;
    assert!(super::super::optin_shared_bytes(&other).is_err());
    Ok(())
}
