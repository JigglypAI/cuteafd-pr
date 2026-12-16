use crate::{CuteafdDeviceBuffer, NativeLibrary};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DsparkRingKvLayout;
use std::ffi::c_void;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct V41KvWrite {
    pub position: u64,
    pub source_row: u32,
    pub token_count: u32,
    pub slot: u32,
    pub reserved: u32,
}
const _: [(); 24] = [(); std::mem::size_of::<V41KvWrite>()];
type Launch =
    unsafe extern "C" fn(*const u16, *const V41KvWrite, *mut u8, i32, i32, *mut c_void) -> i32;
pub struct V41DsparkCache<'a> {
    _library: &'a NativeLibrary,
    launch: Launch,
    layout: DsparkRingKvLayout,
    sized_bank: bool,
}
/// An exact committed-stage ring view. Layout is selected by its admitted owner,
/// not inferred from the buffer's byte count.
#[derive(Clone, Copy)]
pub struct DsparkRingView {
    pub buffer: CuteafdDeviceBuffer,
    pub layout: DsparkRingKvLayout,
    pub slots: usize,
}
impl DsparkRingView {
    pub fn validate(self, layout: DsparkRingKvLayout) -> Result<()> {
        ensure!(self.layout == layout && layout.stage_bytes(self.slots) == Some(self.buffer.bytes)
            && !self.buffer.ptr.is_null() && (self.buffer.ptr as usize).is_multiple_of(16),
            "invalid typed dSpark ring extent/layout");
        Ok(())
    }
}
impl NativeLibrary {
    pub fn v41_dspark_cache(&self) -> Result<V41DsparkCache<'_>> {
        Ok(V41DsparkCache { _library: self, launch: unsafe { *self.lib.get(b"cuteafd_v41_dspark_cache_write_fp8")? }, layout: DsparkRingKvLayout::Fp8, sized_bank: false })
    }

    pub fn ernie_dspark_cache(&self, layout: DsparkRingKvLayout) -> Result<V41DsparkCache<'_>> {
        let symbol: &[u8] = match layout {
            DsparkRingKvLayout::Fp8 => b"cuteafd_ernie55_dspark_cache_write_fp8",
            DsparkRingKvLayout::Bf16 => b"cuteafd_ernie55_dspark_cache_write_bf16_v1",
        };
        // SAFETY: both exported writer functions use the same signature.
        Ok(V41DsparkCache { _library: self, launch: unsafe { *self.lib.get(symbol)? }, layout, sized_bank: true })
    }
}
impl V41DsparkCache<'_> {
    /// E4M3 values followed by one E8M0 scale per 32 coordinates.
    pub const ROW_BYTES: usize = DsparkRingKvLayout::Fp8.record_bytes();
    pub const SLOT_BYTES: usize = DsparkRingKvLayout::Fp8.slot_bytes();
    /// One native 24-byte write record per physical request slot.
    pub fn descriptor_bytes(slots: usize) -> Result<usize> {
        ensure!((1..=cuteafd_core::V41_MAX_REQUESTS).contains(&slots), "invalid dSpark descriptor slots");
        Ok(slots * std::mem::size_of::<V41KvWrite>())
    }
    /// Validate every physical operand before any descriptor upload or write.
    pub fn validate_ernie(&self, source: CuteafdDeviceBuffer, writes: CuteafdDeviceBuffer,
        ring: DsparkRingView, source_rows: usize) -> Result<()> {
        ensure!(self.sized_bank, "ERNIE writer requires sized descriptor bank");
        ring.validate(self.layout)?;
        ensure!((1..=4096).contains(&source_rows), "invalid dSpark source rows");
        let spans = [(source, source_rows.checked_mul(1024).context("source extent")?, 2),
            (writes, Self::descriptor_bytes(ring.slots)?, 8),
            (ring.buffer, ring.buffer.bytes, 16)];
        for (i, &(buf, size, align)) in spans.iter().enumerate() {
            let base = buf.ptr as usize;
            let end = base.checked_add(size).context("dSpark buffer extent")?;
            ensure!(base != 0 && base.is_multiple_of(align) && buf.bytes >= size
                && buf.device_id == ring.buffer.device_id, "invalid dSpark buffer extent/device/alignment");
            for &(other, n, _) in &spans[..i] {
                let start = other.ptr as usize;
                ensure!(end <= start || start.checked_add(n).is_some_and(|top| top <= base),
                    "aliased dSpark buffer");
            }
        }
        Ok(())
    }

    /// # Safety
    /// Validated host descriptors have been queued to writes on the same stream.
    /// The caller exclusively owns the live typed ring and retains all operands.
    pub unsafe fn launch_ernie(&self, source: CuteafdDeviceBuffer, writes: CuteafdDeviceBuffer,
        ring: DsparkRingView, source_rows: usize, stream: *mut c_void) -> Result<()> {
        self.validate_ernie(source, writes, ring, source_rows)?;
        let status = unsafe { (self.launch)(source.ptr.cast(), writes.ptr.cast(), ring.buffer.ptr.cast(),
            source_rows as i32, ring.slots as i32, stream) };
        crate::cuda_status_to_result("native dSpark cache", status)
    }
    /// # Safety
    /// Source is normalized and rotated finite BF16 KV. All compiled request-bank
    /// descriptors have valid source spans, unique active slots, and positions
    /// that do not overflow. Storage is distinct on the stream device and remains
    /// live and exclusively writable through completion and graph replay.
    pub unsafe fn launch(
        &self,
        source: CuteafdDeviceBuffer,
        writes: CuteafdDeviceBuffer,
        ring: CuteafdDeviceBuffer,
        source_rows: u32,
        slots: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(self.layout == DsparkRingKvLayout::Fp8, "legacy V41 dSpark writer requires FP8");
        ensure!(
            (1..=4096).contains(&source_rows) && (1..=cuteafd_core::V41_MAX_REQUESTS as u32).contains(&slots),
            "invalid dSpark cache geometry"
        );
        for (buffer, bytes) in [
            (source, source_rows as usize * 1024),
            (writes, if self.sized_bank { Self::descriptor_bytes(slots as usize)? }
                else { cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES }),
            (ring, slots as usize * Self::SLOT_BYTES),
        ] {
            ensure!(
                !buffer.ptr.is_null() && buffer.bytes >= bytes,
                "invalid dSpark cache buffer"
            );
        }
        let status = unsafe {
            (self.launch)(
                source.ptr.cast(),
                writes.ptr.cast(),
                ring.ptr.cast(),
                source_rows as i32,
                slots as i32,
                stream,
            )
        };
        crate::cuda_status_to_result("native dSpark cache", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_dspark_ring_checks_layout_device_and_all_operand_spans() -> Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        let layout = DsparkRingKvLayout::Bf16;
        let writer = lib.ernie_dspark_cache(layout)?;
        let buf = |ptr: usize, bytes| CuteafdDeviceBuffer { ptr: ptr as *mut c_void, bytes, device_id: 0, flags: 0 };
        let ring = DsparkRingView { buffer: buf(0x100000, layout.slot_bytes()), layout, slots: 1 };
        let source = buf(0x200000, 1024);
        let writes = buf(0x300000, V41DsparkCache::descriptor_bytes(1)?);
        assert!(writer.validate_ernie(source, buf(0x300000, 23), ring, 1).is_err());
        assert!(lib.v41_dspark_cache()?.validate_ernie(source, writes, ring, 1).is_err());
        writer.validate_ernie(source, writes, ring, 1)?;
        assert!(writer.validate_ernie(source, writes, DsparkRingView { layout: DsparkRingKvLayout::Fp8, ..ring }, 1).is_err());
        assert!(writer.validate_ernie(source, writes, DsparkRingView { buffer: buf(0x100000, layout.slot_bytes()-1), ..ring }, 1).is_err());
        assert!(writer.validate_ernie(CuteafdDeviceBuffer { device_id: 1, ..source }, writes, ring, 1).is_err());
        assert!(writer.validate_ernie(buf(0x100000,1024), writes, ring, 1).is_err());
        assert!(writer.validate_ernie(source, buf(0x200000,1536), ring, 1).is_err());
        assert!(writer.validate_ernie(source, writes, ring, 2).is_err());
        // The CPU fixture has the writer only: the missing matching reader must
        // fail capability resolution rather than bind FP8 or claim readiness.
        assert!(lib.require_ernie_draft_ring(layout).is_err());
        Ok(())
    }

    #[test]
    fn cache_launches_keep_raw_cuda_codes_tagged() -> Result<()> {
        unsafe extern "C" fn fail(_: *const u16, _: *const V41KvWrite, _: *mut u8, _: i32, _: i32,
            _: *mut c_void) -> i32 { 98 }
        let library = crate::tests::draft_failure_library()?;
        let layout = DsparkRingKvLayout::Fp8;
        let writer = V41DsparkCache { _library: &library, launch: fail, layout, sized_bank: true };
        // Disjoint fake extents: the fake launch never reads them.
        let buffer = |index: usize| CuteafdDeviceBuffer { ptr: (index << 32) as *mut c_void, bytes: 1 << 31,
            device_id: 0, flags: 0 };
        let ring = DsparkRingView { buffer: CuteafdDeviceBuffer { bytes: layout.slot_bytes(), ..buffer(3) },
            layout, slots: 1 };
        let stream = std::ptr::null_mut();
        // SAFETY: the fake launch ignores every operand.
        unsafe {
            crate::tests::assert_raw_cuda_failure(writer.launch_ernie(buffer(1), buffer(2), ring, 1, stream));
            crate::tests::assert_raw_cuda_failure(writer.launch(buffer(1), buffer(2), ring.buffer, 1, 1, stream));
        }
        Ok(())
    }
}
