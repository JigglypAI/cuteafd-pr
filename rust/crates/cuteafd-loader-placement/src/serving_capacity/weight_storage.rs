//! Exact aligned regions used by the coordinator's physical weight arenas.
use anyhow::{ensure, Context, Result};
use std::{collections::BTreeMap, ops::Range};

/// One physical CUDA request and its immutable tensor views. IDs survive
/// planning/loading so granularity owners charge backings, not views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightArenaLayout {
    id: String,
    bytes: usize,
    views: BTreeMap<String, WeightArenaView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightArenaView { offset: usize, bytes: usize }
impl WeightArenaView {
    pub fn offset(&self) -> usize { self.offset }
    pub fn bytes(&self) -> usize { self.bytes }
}

impl WeightArenaLayout {
    pub const ALIGNMENT: usize = 256;
    pub const fn allocation_bytes(bytes: usize) -> usize { if bytes < Self::ALIGNMENT { Self::ALIGNMENT } else { bytes } }
    /// Preserve cudaMalloc's 256-byte alignment for every consumer (including
    /// the native K6 dispatcher and TMA's 16-byte tensor-map bases).
    pub fn new(id: impl Into<String>, tensors: impl IntoIterator<Item = (String, usize)>) -> Result<Self> {
        let id = id.into();
        ensure!(!id.is_empty(), "empty weight arena ID");
        let tensors = tensors.into_iter().collect::<Vec<_>>();
        ensure!(!tensors.is_empty(), "empty weight arena scope");
        ensure!(tensors.iter().all(|(name, bytes)| !name.is_empty() && *bytes > 0), "empty weight arena tensor");
        let packed = PackedWeightRegions::new(tensors.iter().map(|(_, bytes)| *bytes))?;
        let mut views = BTreeMap::new();
        for ((name, bytes), region) in tensors.into_iter().zip(packed.regions) {
            ensure!(views.insert(name, WeightArenaView { offset: region.start, bytes }).is_none(),
                "duplicate weight arena tensor");
        }
        Ok(Self { id, bytes: packed.bytes, views })
    }
    /// Attic maps whole slices into one Spark expert arena. Its views retain their native extents.
    pub fn spark_backing_bytes(logical: u64) -> Result<u64> {
        logical.checked_next_multiple_of(cuteafd_ffi::attic::SLICE_BYTES)
            .context("Spark expert carveout backing overflow")
    }
    pub fn with_spark_carveout(mut self) -> Result<Self> {
        self.bytes = usize::try_from(Self::spark_backing_bytes(self.bytes.try_into()?)?)?;
        Ok(self)
    }
    pub fn id(&self) -> &str { &self.id }
    pub fn bytes(&self) -> usize { self.bytes }
    pub fn views(&self) -> &BTreeMap<String, WeightArenaView> { &self.views }
    pub fn view(&self, name: &str) -> Option<WeightArenaView> { self.views.get(name).copied() }
    pub fn payload_bytes(&self) -> usize { self.views.values().map(WeightArenaView::bytes).sum() }
    pub fn padding_bytes(&self) -> usize { self.bytes - self.payload_bytes() }
}

#[derive(Debug, Clone)]
pub struct PackedWeightRegions {
    pub regions: Vec<Range<usize>>,
    pub bytes: usize,
}

impl PackedWeightRegions {
    pub fn new(sizes: impl IntoIterator<Item = usize>) -> Result<Self> {
        let sizes = sizes.into_iter();
        let mut regions = Vec::with_capacity(sizes.size_hint().0);
        let mut bytes = 0usize;
        for size in sizes {
            bytes = bytes.checked_add(WeightArenaLayout::ALIGNMENT - 1)
                .context("weight region alignment overflow")? & !(WeightArenaLayout::ALIGNMENT - 1);
            let end = bytes.checked_add(size).context("weight region extent overflow")?;
            regions.push(bytes..end);
            bytes = end;
        }
        Ok(Self { regions, bytes })
    }
}

/// Final weight and scale views shared by package admission and runtime mounts.
pub fn fp8_expert_regions(tensors: &crate::formats::fp8_experts::Fp8ExpertTensors,
    layers: &[usize], tp: usize, rank: usize,
    slicing: crate::formats::fp8_experts::Slicing) -> Result<Vec<(String, usize)>> {
    let mut regions = Vec::new();
    for &layer in layers {
        let tensors = tensors.for_layer_metadata(layer)?;
        for (index, &projection) in tensors.projections().iter().enumerate() {
            let (weights, _) = tensors.slice_bytes_with(projection, tp, rank, slicing)?;
            for (plane, bytes) in [(index * 2, weights * tensors.shape().experts),
                (index * 2 + 1, tensors.scale_region_bytes_with(projection, tp, rank, slicing)?)] {
                if bytes > 0 { regions.push((format!("{layer}.{plane}"), bytes)); }
            }
        }
    }
    Ok(regions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_plane_order_alignment_and_final_extent() {
        let layout = PackedWeightRegions::new([3, 0, 257, 16]).unwrap();
        assert_eq!(layout.regions, [0..3, 256..256, 256..513, 768..784]);
        assert_eq!(layout.bytes, 784);
        assert_eq!(PackedWeightRegions::new([]).unwrap().bytes, 0);
        assert!(PackedWeightRegions::new([usize::MAX, 1]).is_err());
        assert!(PackedWeightRegions::new([256, usize::MAX]).is_err());
    }

    #[test]
    fn named_arena_views_match_the_single_physical_request() -> Result<()> {
        let layout = WeightArenaLayout::new("core/gpu0", [("payload".into(), 257), ("scale".into(), 2)])?;
        assert_eq!(layout.id(), "core/gpu0");
        assert_eq!(layout.bytes(), 514);
        assert_eq!(layout.payload_bytes(), 259);
        assert_eq!(layout.padding_bytes(), 255);
        assert_eq!(layout.view("scale").unwrap().offset(), 512);
        assert_eq!(layout.view("scale").unwrap().bytes(), 2);
        assert!(layout.view("absent").is_none());
        let mut regions = layout.views().values().copied().collect::<Vec<_>>();
        regions.sort_by_key(WeightArenaView::offset);
        let mut end = 0;
        for region in regions {
            assert_eq!(region.offset() % 256, 0);
            assert!(region.offset() >= end);
            end = region.offset() + region.bytes();
        }
        assert_eq!(end, layout.bytes());
        assert!(WeightArenaLayout::new("x", []).is_err());
        assert!(WeightArenaLayout::new("", [("a".into(), 1)]).is_err());
        assert!(WeightArenaLayout::new("x", [("".into(), 1)]).is_err());
        assert!(WeightArenaLayout::new("x", [("same".into(), 1), ("same".into(), 2)]).is_err());
        assert!(WeightArenaLayout::new("x", [("empty".into(), 0)]).is_err());
        assert!(WeightArenaLayout::new("x", [("a".into(), usize::MAX), ("b".into(), 1)]).is_err());
        Ok(())
    }
}
