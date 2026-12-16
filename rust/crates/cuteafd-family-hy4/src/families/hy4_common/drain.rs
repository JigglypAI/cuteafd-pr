//! The drain that opens a Hy4 rank's teardown.
use crate::shared::memory::device::Stream;
use std::rc::Rc;

/// Drains the rank's stream on Drop. As a rank's first field it runs before any of the rank's
/// storage is released: its experts may keep the stream, and so `Stream`'s own drain, until later.
pub struct StreamDrain<'a> {
    stream: Rc<Stream<'a>>,
    site: &'static str,
}
impl<'a> StreamDrain<'a> {
    pub fn new(stream: &Rc<Stream<'a>>, site: &'static str) -> Self {
        Self { stream: Rc::clone(stream), site }
    }
}
impl Drop for StreamDrain<'_> {
    fn drop(&mut self) {
        // A failed drain aborts, exactly as `Stream::drop` does: the storage may still be in use.
        self.stream.drain_or_abort(self.site);
    }
}

/// Drops a rank's drain, storage, stream handle and experts in the order of `RankRuntime`'s
/// fields; `source` is the family's `execution.rs`, whose rank must declare the drain first. The
/// rank itself needs programs and weights the CPU fixture has not.
#[cfg(test)]
pub(crate) fn assert_rank_drains_before_release(source: &str) -> anyhow::Result<()> {
    use crate::shared::experts::rtx::exl3::{assert_drains_before_stream_destruction, Exl3Lane, Exl3Tp2};
    use crate::shared::memory::{cpu_stream_fixture, device::{Allocation, Device}, TEST};
    let first = source.split("struct RankRuntime<'a> {\n").nth(1).unwrap().lines().map(str::trim)
        .find(|line| !line.starts_with("//"));
    assert_eq!(first, Some("_drain: StreamDrain<'a>,"), "the drain must be the rank's first field");

    struct Rank<'a> {
        _drain: StreamDrain<'a>,
        _storage: Allocation<'a>,
        _stream: Rc<Stream<'a>>,
        _experts: Exl3Lane<'a>,
    }
    let (_directory, fixture) = cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device { library: &library, id: 0 };
    let stream = Rc::new(Stream::new(device)?);
    let rank = Rank {
        _drain: StreamDrain::new(&stream, "test rank"),
        _storage: Allocation::new(device, 256, TEST)?,
        // The last launch could not record its completion, so the experts drain the stream too.
        _experts: Exl3Lane::new(Exl3Tp2::failed_record_for_test(device, stream.raw)?, &stream),
        _stream: stream,
    };
    let before = fixture.events()?.len();
    assert_drains_before_stream_destruction(&fixture, rank)?;
    let events = fixture.events()?.split_off(before);
    // S: stream drain, d: storage release, E: the experts' completion event, T: stream destruction.
    let at = |event| events.find(event).unwrap_or_else(|| panic!("no {event} in {events}"));
    assert!(at('S') < at('d'), "the rank's storage was released before a drain: {events}");
    assert!(at('E') < at('T'), "the stream was destroyed before its experts were: {events}");
    Ok(())
}
