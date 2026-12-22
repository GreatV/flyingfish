use super::*;

/// # Safety
/// Every bit pattern written by the device must be valid for this plain-data type.
pub unsafe trait DeviceRepr: Copy {}
/// # Safety
/// All-zero bytes must represent a valid value.
pub unsafe trait ValidAsZeroBits: DeviceRepr {}
macro_rules! plain {
    ($($t:ty),*) => { $(unsafe impl DeviceRepr for $t {} unsafe impl ValidAsZeroBits for $t {})* };
}
plain!(
    u8,
    u16,
    u32,
    u64,
    i8,
    i32,
    i64,
    f32,
    bool,
    half::bf16,
    half::f16
);
#[cfg(test)]
plain!(f64);

pub(super) fn extent<T>(len: usize) -> Result<usize> {
    len.checked_mul(size_of::<T>())
        .filter(|&v| v <= isize::MAX as usize)
        .context("HIP allocation extent overflow")
}
pub(super) struct Allocation {
    pub(super) ptr: usize,
    pub(super) stream: Arc<Stream>,
}
impl Drop for Allocation {
    fn drop(&mut self) {
        if self.ptr != 0 {
            drop_result(
                self.stream
                    .context
                    .synchronize()
                    .and_then(|()| unsafe { check(hipFree(self.ptr as Handle), "hipFree") }),
            );
        }
    }
}
pub struct Slice<T> {
    pub(super) allocation: Arc<Allocation>,
    pub(super) len: usize,
    pub(super) marker: PhantomData<T>,
}
pub struct View<'a, T> {
    pub(super) allocation: &'a Arc<Allocation>,
    offset: usize,
    len: usize,
    marker: PhantomData<&'a T>,
}
pub struct ViewMut<'a, T> {
    pub(super) allocation: &'a Arc<Allocation>,
    offset: usize,
    len: usize,
    marker: PhantomData<&'a mut T>,
}

impl<'a, T> ViewMut<'a, T> {
    pub fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        let (start, len) = bounds(range, self.len);
        View {
            allocation: self.allocation,
            offset: self.offset + start,
            len,
            marker: PhantomData,
        }
    }

    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        let (start, len) = bounds(range, self.len);
        ViewMut {
            allocation: self.allocation,
            offset: self.offset + start,
            len,
            marker: PhantomData,
        }
    }
}

fn bounds(range: impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let start = match range.start_bound() {
        Bound::Included(&v) => v,
        Bound::Excluded(&v) => v.checked_add(1).expect("HIP slice start overflow"),
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&v) => v.checked_add(1).expect("HIP slice end overflow"),
        Bound::Excluded(&v) => v,
        Bound::Unbounded => len,
    };
    assert!(start <= end && end <= len, "HIP slice outside allocation");
    (start, end - start)
}
impl<T> Slice<T> {
    pub fn context(&self) -> &Arc<Context> {
        self.allocation.stream.context()
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn stream(&self) -> &Arc<Stream> {
        &self.allocation.stream
    }
    /// Transfers exclusive stream ownership after fencing all prior owner-stream work.
    pub fn handoff(&mut self, stream: &Arc<Stream>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&stream.context, &self.allocation.stream.context),
            "HIP handoff context mismatch"
        );
        if Arc::ptr_eq(stream, &self.allocation.stream) {
            return Ok(());
        }
        ensure!(
            Arc::strong_count(&self.allocation) == 1,
            "HIP handoff requires exclusive allocation ownership"
        );
        let completed = self
            .allocation
            .stream
            .record_event(Some(HIP_EVENT_DISABLE_TIMING))?;
        stream.wait(&completed)?;
        let previous = std::mem::replace(
            &mut self.allocation,
            Arc::new(Allocation {
                ptr: 0,
                stream: stream.clone(),
            }),
        );
        let mut allocation = match Arc::try_unwrap(previous) {
            Ok(allocation) => allocation,
            Err(previous) => {
                self.allocation = previous;
                anyhow::bail!("HIP handoff raced with graph retention");
            }
        };
        allocation.stream = stream.clone();
        self.allocation = Arc::new(allocation);
        stream.register(&self.allocation);
        Ok(())
    }
    pub fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        let (offset, len) = bounds(range, self.len);
        View {
            allocation: &self.allocation,
            offset,
            len,
            marker: PhantomData,
        }
    }
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        let (offset, len) = bounds(range, self.len);
        ViewMut {
            allocation: &self.allocation,
            offset,
            len,
            marker: PhantomData,
        }
    }
    /// The first `len` elements of `U` over this slice's bytes, or `None` when they do not fit.
    ///
    /// # Safety
    /// Any bit pattern the bytes hold must be a valid value of `U`, and every other access to
    /// the bytes is ordered by the caller through the borrow of the returned view.
    pub unsafe fn transmute_mut<U>(&mut self, len: usize) -> Option<ViewMut<'_, U>> {
        let bytes = len.checked_mul(size_of::<U>())?;
        (size_of::<U>() > 0 && bytes <= self.len.checked_mul(size_of::<T>())?).then_some(ViewMut {
            allocation: &self.allocation,
            offset: 0,
            len,
            marker: PhantomData,
        })
    }
}
pub struct PointerGuard<'a>(PhantomData<&'a Allocation>);
impl<T> View<'_, T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
impl<'a, T> ViewMut<'a, T> {
    pub fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        assert!(mid <= self.len, "HIP mutable split exceeds view");
        let allocation: &'a Arc<Allocation> = self.allocation;
        (
            ViewMut {
                allocation,
                offset: self.offset,
                len: mid,
                marker: PhantomData,
            },
            ViewMut {
                allocation,
                offset: self.offset + mid,
                len: self.len - mid,
                marker: PhantomData,
            },
        )
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
/// # Safety
/// The returned pointer must cover `len` elements and remain live for the guard's borrow.
/// During capture its storage must be retained by the stream, or `check_stream` must reject access.
pub unsafe trait DevicePtr<T> {
    fn len(&self) -> usize;
    fn check_stream(&self, stream: &Arc<Stream>) -> Result<()>;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn device_ptr<'a>(&'a self, stream: &'a Arc<Stream>) -> (u64, PointerGuard<'a>);
}
/// # Safety
/// The returned span must be exclusively writable during the mutable borrow.
pub unsafe trait DevicePtrMut<T>: DevicePtr<T> {
    fn device_ptr_mut<'a>(&'a mut self, stream: &'a Arc<Stream>) -> (u64, PointerGuard<'a>);
}
macro_rules! pointer {
    ($ty:ty, $offset:expr) => {
        unsafe impl<T> DevicePtr<T> for $ty {
            fn len(&self) -> usize {
                self.len
            }
            fn check_stream(&self, stream: &Arc<Stream>) -> Result<()> {
                ensure!(
                    Arc::ptr_eq(stream, &self.allocation.stream),
                    "HIP cross-stream access requires Slice::handoff with an explicit fence"
                );
                Ok(())
            }
            fn device_ptr<'a>(&'a self, stream: &'a Arc<Stream>) -> (u64, PointerGuard<'a>) {
                self.check_stream(stream)
                    .expect("HIP pointer stream ownership");
                (
                    (self.allocation.ptr + $offset(self) * size_of::<T>()) as u64,
                    PointerGuard(PhantomData),
                )
            }
        }
    };
}
pointer!(Slice<T>, |_: &Slice<T>| 0);
pointer!(View<'_, T>, |v: &View<'_, T>| v.offset);
pointer!(ViewMut<'_, T>, |v: &ViewMut<'_, T>| v.offset);
unsafe impl<T> DevicePtrMut<T> for Slice<T> {
    fn device_ptr_mut<'a>(&'a mut self, s: &'a Arc<Stream>) -> (u64, PointerGuard<'a>) {
        self.device_ptr(s)
    }
}
unsafe impl<T> DevicePtrMut<T> for ViewMut<'_, T> {
    fn device_ptr_mut<'a>(&'a mut self, s: &'a Arc<Stream>) -> (u64, PointerGuard<'a>) {
        self.device_ptr(s)
    }
}

pub(crate) struct PinnedAccess<'a> {
    completed: &'a Event,
    stream: &'a Arc<Stream>,
}
impl Drop for PinnedAccess<'_> {
    fn drop(&mut self) {
        self.stream
            .context
            .record_err(self.completed.record(self.stream));
    }
}

pub struct PinnedHostSlice<T> {
    pub(super) completed: Event,
    pub(super) ptr: usize,
    pub(super) len: usize,
    pub(super) context: Arc<Context>,
    pub(super) marker: PhantomData<T>,
}
impl<T> PinnedHostSlice<T> {
    /// # Safety
    /// All writers must have completed and the span stays live through stream completion.
    pub(crate) unsafe fn stream_synced_slice<'a>(
        &'a self,
        stream: &'a Arc<Stream>,
    ) -> (&'a [T], PinnedAccess<'a>) {
        assert!(
            Arc::ptr_eq(&self.context, stream.context()),
            "HIP pinned context mismatch"
        );
        stream
            .wait(&self.completed)
            .expect("HIP pinned access event wait");
        (
            unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) },
            PinnedAccess {
                completed: &self.completed,
                stream,
            },
        )
    }
    /// # Safety
    /// All prior accesses must have completed and the span stays exclusive through stream completion.
    pub(crate) unsafe fn stream_synced_mut_slice<'a>(
        &'a mut self,
        stream: &'a Arc<Stream>,
    ) -> (&'a mut [T], PinnedAccess<'a>) {
        assert!(
            Arc::ptr_eq(&self.context, stream.context()),
            "HIP pinned context mismatch"
        );
        stream
            .wait(&self.completed)
            .expect("HIP pinned access event wait");
        (
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) },
            PinnedAccess {
                completed: &self.completed,
                stream,
            },
        )
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_slice(&self) -> Result<&[T]> {
        self.completed.synchronize()?;
        Ok(unsafe { std::slice::from_raw_parts(self.ptr as *const T, self.len) })
    }
    pub fn as_mut_slice(&mut self) -> Result<&mut [T]> {
        self.completed.synchronize()?;
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, self.len) })
    }
    pub fn as_ptr(&self) -> Result<*const T> {
        Ok(self.ptr as *const T)
    }
    pub fn as_mut_ptr(&mut self) -> Result<*mut T> {
        Ok(self.ptr as *mut T)
    }
}
impl<T> Drop for PinnedHostSlice<T> {
    fn drop(&mut self) {
        drop_result(
            self.context
                .synchronize()
                .and_then(|()| unsafe { check(hipHostFree(self.ptr as Handle), "hipHostFree") }),
        );
    }
}
