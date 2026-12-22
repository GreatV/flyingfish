use super::*;

pub struct Module {
    pub(super) handle: usize,
    pub(super) context: Arc<Context>,
    /// The dynamic shared memory limit each function handle was last given.
    pub(super) dynamic_shared_limits: Mutex<BTreeMap<usize, usize>>,
}
impl Module {
    pub fn load_function(self: &Arc<Self>, name: &str) -> Result<Function> {
        self.context.bind_to_thread()?;
        let symbol = CString::new(name)?;
        let mut handle = std::ptr::null_mut();
        unsafe {
            check(
                hipModuleGetFunction(&mut handle, self.handle as Handle, symbol.as_ptr()),
                "hipModuleGetFunction",
            )
            .with_context(|| format!("HIP kernel symbol {name}"))?;
        }
        Ok(Function {
            handle: handle as usize,
            module: self.clone(),
        })
    }
}
impl Drop for Module {
    fn drop(&mut self) {
        drop_result(self.context.synchronize().and_then(|()| unsafe {
            check(hipModuleUnload(self.handle as Handle), "hipModuleUnload")
        }));
    }
}
#[derive(Clone)]
pub struct Function {
    handle: usize,
    module: Arc<Module>,
}
impl Function {
    pub fn registers_per_thread(&self) -> Result<i32> {
        self.module.context.bind_to_thread()?;
        let mut value = 0;
        unsafe {
            check(
                hipFuncGetAttribute(&mut value, 4, self.handle as Handle),
                "hipFuncGetAttribute(numRegs)",
            )?;
        }
        Ok(value)
    }

    pub fn local_size_bytes(&self) -> Result<i32> {
        self.module.context.bind_to_thread()?;
        let mut value = 0;
        unsafe {
            check(
                hipFuncGetAttribute(&mut value, 3, self.handle as Handle),
                "hipFuncGetAttribute(localSizeBytes)",
            )?;
        }
        Ok(value)
    }

    pub fn shared_size_bytes(&self) -> Result<i32> {
        self.module.context.bind_to_thread()?;
        let mut value = 0;
        unsafe {
            check(
                hipFuncGetAttribute(
                    &mut value,
                    HIP_FUNC_SHARED_SIZE_BYTES,
                    self.handle as Handle,
                ),
                "hipFuncGetAttribute(sharedSizeBytes)",
            )?;
        }
        Ok(value)
    }
    pub fn max_threads_per_block(&self) -> Result<i32> {
        self.module.context.bind_to_thread()?;
        let mut value = 0;
        unsafe {
            check(
                hipFuncGetAttribute(&mut value, 0, self.handle as Handle),
                "hipFuncGetAttribute(maxThreads)",
            )?;
        }
        Ok(value)
    }
    /// The function's dynamic shared memory limit becomes at least `bytes`; it is never lowered.
    pub fn set_max_dynamic_shared_bytes(&self, bytes: usize) -> Result<()> {
        let mut limits = self
            .module
            .dynamic_shared_limits
            .lock()
            .map_err(|_| anyhow::anyhow!("HIP dynamic shared memory limits mutex poisoned"))?;
        if limits
            .get(&self.handle)
            .is_some_and(|limit| *limit >= bytes)
        {
            return Ok(());
        }
        let static_shared = usize::try_from(self.shared_size_bytes()?)?;
        let optin = usize::try_from(self.module.context.properties.optin_shared_bytes)?;
        ensure!(optin > 0, "HIP device sharedMemPerBlockOptin returned 0");
        let total = static_shared
            .checked_add(bytes)
            .context("HIP dynamic shared memory extent overflow")?;
        ensure!(
            total <= optin,
            "HIP dynamic shared memory {bytes} + static {static_shared} exceeds sharedMemPerBlockOptin {optin}"
        );
        self.module.context.bind_to_thread()?;
        unsafe {
            check(
                hipFuncSetAttribute(
                    self.handle as Handle,
                    HIP_FUNC_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    i32::try_from(bytes)?,
                ),
                "hipFuncSetAttribute(maxDynamicSharedMemorySize)",
            )?
        }
        limits.insert(self.handle, bytes);
        Ok(())
    }
    pub fn occupancy_max_active_blocks_per_multiprocessor(
        &self,
        threads: u32,
        shared: usize,
        flags: Option<u32>,
    ) -> Result<i32> {
        ensure!(flags.is_none(), "HIP occupancy flags are unsupported");
        self.module.context.bind_to_thread()?;
        let mut count = 0;
        unsafe {
            check(
                hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
                    &mut count,
                    self.handle as Handle,
                    i32::try_from(threads)?,
                    shared,
                ),
                "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
            )?;
        }
        Ok(count)
    }
}
#[derive(Clone, Copy)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}
impl LaunchConfig {
    pub fn for_num_elems(n: u32) -> Self {
        Self {
            grid_dim: (n.div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}
pub struct Launch<'a> {
    pub(super) stream: &'a Arc<Stream>,
    pub(super) function: &'a Function,
    pub(super) arguments: [[u64; 9]; 32],
    pub(super) allocations: [Option<Arc<Allocation>>; 32],
    pub(super) count: usize,
}
pub trait PushKernelArg<A> {
    fn arg(&mut self, value: A) -> &mut Self;
}
impl Launch<'_> {
    fn push<T: Copy>(&mut self, value: &T) {
        assert!(
            self.count < self.arguments.len(),
            "HIP_KERNEL_ARGUMENT_LIMIT=32"
        );
        assert!(
            size_of::<T>() <= 72 && align_of::<T>() <= 8,
            "HIP_ARGUMENT_BYTES_LIMIT=72 alignment_limit=8"
        );
        let bytes = &mut self.arguments[self.count];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (value as *const T).cast::<u8>(),
                bytes.as_mut_ptr().cast(),
                size_of::<T>(),
            );
        }
        self.count += 1;
    }
    /// # Safety
    /// Raw pointer arguments, aliasing, launch shape and inter-stream dependencies must match the kernel contract.
    /// Captured raw pointer arguments must remain live until the graph is destroyed.
    pub unsafe fn launch(&mut self, config: LaunchConfig) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.stream.context, &self.function.module.context),
            "HIP launch context mismatch"
        );
        ensure!(
            [
                config.grid_dim.0,
                config.grid_dim.1,
                config.grid_dim.2,
                config.block_dim.0,
                config.block_dim.1,
                config.block_dim.2
            ]
            .iter()
            .all(|&v| v > 0),
            "empty HIP launch dimension"
        );
        self.stream.context.bind_to_thread()?;
        self.stream.retain(&self.function.module);
        let mut pointers = [std::ptr::null_mut(); 32];
        for (pointer, argument) in pointers
            .iter_mut()
            .zip(&mut self.arguments)
            .take(self.count)
        {
            *pointer = argument.as_mut_ptr().cast();
        }
        unsafe {
            check(
                hipModuleLaunchKernel(
                    self.function.handle as Handle,
                    config.grid_dim.0,
                    config.grid_dim.1,
                    config.grid_dim.2,
                    config.block_dim.0,
                    config.block_dim.1,
                    config.block_dim.2,
                    config.shared_mem_bytes,
                    self.stream.raw(),
                    pointers.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "hipModuleLaunchKernel",
            )
        }
    }
}
impl<T: DeviceRepr> PushKernelArg<&T> for Launch<'_> {
    fn arg(&mut self, value: &T) -> &mut Self {
        self.push(value);
        self
    }
}
macro_rules! argument {
    ($ty:ty) => {
        impl<T> PushKernelArg<&$ty> for Launch<'_> {
            fn arg(&mut self, value: &$ty) -> &mut Self {
                self.push(&value.device_ptr(self.stream).0);
                self.allocations[self.count - 1] = Some(value.allocation.clone());
                self
            }
        }
        impl<T> PushKernelArg<&mut $ty> for Launch<'_> {
            fn arg(&mut self, value: &mut $ty) -> &mut Self {
                self.push(&value.device_ptr(self.stream).0);
                self.allocations[self.count - 1] = Some(value.allocation.clone());
                self
            }
        }
    };
}
argument!(Slice<T>);
argument!(View<'_, T>);
argument!(ViewMut<'_, T>);
