use super::{MediaKey, MediaError};
use std::{collections::HashMap, sync::Arc};

/// A request/encode pin. Cloning keeps the entry pinned; dropping needs no cache callback.
#[derive(Clone, Debug)]
pub struct EmbeddingLease {
    key: MediaKey,
    rows: Option<Arc<[u8]>>,
    _pin: Arc<()>,
}
impl EmbeddingLease {
    pub fn key(&self) -> MediaKey {
        self.key
    }
    pub fn features(&self) -> Option<&Arc<[u8]>> {
        self.rows.as_ref()
    }
}
struct Entry {
    rows: Option<Arc<[u8]>>,
    pin: Arc<()>,
    bytes: usize,
    last_use: u64,
}
struct Ephemeral {
    pin: Arc<()>,
    bytes: usize,
}

/// Default aggregate byte cap for live ephemeral embeddings when `capacity == 0`
/// (encode-with-no-retention mode). Sized for bf16 features across up to 32768 image
/// tokens at hidden width 4096 (256 MiB) through 8192 (512 MiB); wider or fp32 towers
/// must raise the limit via `with_ephemeral_limit`. Bounds transient host RAM.
pub const DEFAULT_EPHEMERAL_MAX_BYTES: usize = 512 << 20;

/// Host-RAM LRU. Reservations count against the byte budget before the encoder allocates.
/// Pinned entries (including encodes in flight) never become eviction candidates.
/// Capacity 0 enables encode-with-no-retention mode: in-flight reservations and active
/// completed leases are tracked ephemerally against `ephemeral_capacity` (default
/// `DEFAULT_EPHEMERAL_MAX_BYTES`), completed embeddings are handed directly to the caller's
/// lease without retaining feature references, and `bytes()` / `len()` / `hits()` stay zero.
pub struct EmbeddingCache {
    entries: HashMap<MediaKey, Entry>,
    ephemeral: HashMap<MediaKey, Ephemeral>,
    ephemeral_leases: Vec<Ephemeral>,
    capacity: usize,
    ephemeral_capacity: usize,
    bytes: usize,
    ephemeral_bytes: usize,
    clock: u64,
    hits: u64,
}
impl EmbeddingCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            ephemeral: HashMap::new(),
            ephemeral_leases: Vec::new(),
            capacity,
            ephemeral_capacity: DEFAULT_EPHEMERAL_MAX_BYTES,
            bytes: 0,
            ephemeral_bytes: 0,
            clock: 0,
            hits: 0,
        }
    }
    /// Override the aggregate byte cap enforced for live ephemeral allocations when `capacity == 0`.
    pub fn with_ephemeral_limit(mut self, limit: usize) -> Self {
        self.ephemeral_capacity = limit;
        self
    }
    pub fn default_budget(host_ram: usize) -> usize {
        (8usize << 30).min(host_ram / 20)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Aggregate byte cap enforced for live ephemeral allocations when `capacity == 0`.
    pub fn ephemeral_capacity(&self) -> usize {
        self.ephemeral_capacity
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// Live bytes currently pinned by active in-flight reservations and completed leases when `capacity == 0`.
    pub fn ephemeral_bytes(&self) -> usize {
        self.ephemeral
            .values()
            .chain(self.ephemeral_leases.iter())
            .filter(|entry| Arc::strong_count(&entry.pin) > 1)
            .map(|entry| entry.bytes)
            .sum()
    }
    pub fn hits(&self) -> u64 {
        self.hits
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn contains(&self, key: impl Into<MediaKey>) -> bool {
        self.entries.get(&key.into()).is_some_and(|e| e.rows.is_some())
    }

    /// Includes references hidden by a prefix hit: callers touch all history images.
    pub fn get(&mut self, key: impl Into<MediaKey>) -> Option<EmbeddingLease> {
        let key = key.into();
        let entry = self.entries.get_mut(&key)?;
        if entry.rows.is_none() {
            return None;
        }
        self.clock += 1;
        entry.last_use = self.clock;
        self.hits += 1;
        Some(EmbeddingLease {
            key,
            rows: entry.rows.clone(),
            _pin: entry.pin.clone(),
        })
    }
    pub fn reserve(&mut self, key: impl Into<MediaKey>, bytes: usize) -> Result<EmbeddingLease, MediaError> {
        let key = key.into();
        if bytes == 0 {
            return Err(MediaError::Features);
        }
        if self.capacity == 0 {
            if bytes > self.ephemeral_capacity {
                return Err(MediaError::ImageTooLarge {
                    needed: bytes,
                    capacity: self.ephemeral_capacity,
                });
            }
            self.prune_reservations();
            if let Some(entry) = self.ephemeral.get(&key) {
                if entry.bytes != bytes {
                    return Err(MediaError::Features);
                }
                return Ok(EmbeddingLease {
                    key,
                    rows: None,
                    _pin: entry.pin.clone(),
                });
            }
            let free = self.ephemeral_capacity.saturating_sub(self.ephemeral_bytes);
            if bytes > free {
                return Err(MediaError::CacheFull {
                    needed: bytes,
                    free,
                    capacity: self.ephemeral_capacity,
                });
            }
            let pin = Arc::new(());
            self.ephemeral.insert(
                key,
                Ephemeral {
                    pin: pin.clone(),
                    bytes,
                },
            );
            self.ephemeral_bytes += bytes;
            return Ok(EmbeddingLease {
                key,
                rows: None,
                _pin: pin,
            });
        }
        if bytes > self.capacity {
            return Err(MediaError::ImageTooLarge { needed: bytes, capacity: self.capacity });
        }
        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.bytes != bytes {
                return Err(MediaError::Features);
            }
            self.clock += 1;
            entry.last_use = self.clock;
            return Ok(EmbeddingLease {
                key,
                rows: entry.rows.clone(),
                _pin: entry.pin.clone(),
            });
        }
        self.make_room(bytes)?;
        self.clock += 1;
        let pin = Arc::new(());
        self.entries.insert(
            key,
            Entry {
                rows: None,
                pin: pin.clone(),
                bytes,
                last_use: self.clock,
            },
        );
        self.bytes += bytes;
        Ok(EmbeddingLease {
            key,
            rows: None,
            _pin: pin,
        })
    }
    pub fn complete(
        &mut self,
        key: impl Into<MediaKey>,
        rows: Arc<[u8]>,
    ) -> Result<EmbeddingLease, MediaError> {
        let key = key.into();
        if self.capacity == 0 {
            self.prune_reservations();
            let entry = self
                .ephemeral
                .get(&key)
                .ok_or(MediaError::NotReady(key))?;
            if rows.len() != entry.bytes {
                return Err(MediaError::Features);
            }
            let entry = self.ephemeral.remove(&key).expect("checked ephemeral reservation");
            // Transfer accounted bytes to an independent lease pin without retaining `rows`.
            let pin = Arc::new(());
            self.ephemeral_leases.push(Ephemeral {
                pin: pin.clone(),
                bytes: entry.bytes,
            });
            return Ok(EmbeddingLease {
                key,
                rows: Some(rows),
                _pin: pin,
            });
        }
        let entry = self
            .entries
            .get_mut(&key)
            .ok_or(MediaError::NotReady(key))?;
        if rows.len() != entry.bytes
            || entry
                .rows
                .as_ref()
                .is_some_and(|old| old.as_ref() != rows.as_ref())
        {
            return Err(MediaError::Features);
        }
        self.clock += 1;
        entry.last_use = self.clock;
        let rows = entry.rows.get_or_insert(rows).clone();
        Ok(EmbeddingLease {
            key,
            rows: Some(rows),
            _pin: entry.pin.clone(),
        })
    }
    /// Remove unused reservations after failed/cancelled jobs, without evicting warm embeddings.
    pub fn prune_reservations(&mut self) {
        let unused: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, e)| e.rows.is_none() && Arc::strong_count(&e.pin) == 1)
            .map(|(&key, _)| key)
            .collect();
        for key in unused {
            self.remove(key);
        }
        self.ephemeral.retain(|_, e| {
            let live = Arc::strong_count(&e.pin) > 1;
            if !live {
                self.ephemeral_bytes -= e.bytes;
            }
            live
        });
        self.ephemeral_leases.retain(|e| {
            let live = Arc::strong_count(&e.pin) > 1;
            if !live {
                self.ephemeral_bytes -= e.bytes;
            }
            live
        });
    }
    #[cfg(test)]
    pub(crate) fn ephemeral_len(&self) -> usize {
        self.ephemeral.len()
    }
    #[cfg(test)]
    pub(crate) fn ephemeral_lease_len(&self) -> usize {
        self.ephemeral_leases.len()
    }
    fn remove(&mut self, key: MediaKey) {
        if let Some(entry) = self.entries.remove(&key) {
            self.bytes -= entry.bytes;
        }
    }
    fn make_room(&mut self, needed: usize) -> Result<(), MediaError> {
        self.prune_reservations();
        let free = self.capacity - self.bytes;
        // Fail atomically when pins make this impossible (do not flush unrelated warm images).
        let evictable: usize = self
            .entries
            .values()
            .filter(|e| Arc::strong_count(&e.pin) == 1)
            .map(|e| e.bytes)
            .sum();
        if needed > free.saturating_add(evictable) {
            return Err(MediaError::CacheFull {
                needed,
                free,
                capacity: self.capacity,
            });
        }
        while needed > self.capacity - self.bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| Arc::strong_count(&e.pin) == 1)
                .min_by_key(|(key, e)| (e.last_use, **key))
                .map(|(&key, _)| key)
                .expect("checked evictable budget");
            self.remove(victim);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ImageKey;
    fn key(i: u8) -> MediaKey {
        ImageKey([i; 32]).into()
    }
    fn put(cache: &mut EmbeddingCache, i: u8) -> EmbeddingLease {
        let pending = cache.reserve(key(i), 4).unwrap();
        let lease = cache.complete(key(i), Arc::from([i; 4])).unwrap();
        drop(pending);
        lease
    }
    #[test]
    fn pins_and_byte_lru_including_prefix_references() {
        let mut cache = EmbeddingCache::new(8);
        let a = put(&mut cache, 1);
        drop(put(&mut cache, 2));
        assert!(cache.reserve(key(3), 8).is_err());
        assert_eq!(cache.bytes(), 8);
        let a2 = a.clone();
        drop(a);
        drop(put(&mut cache, 3));
        assert!(cache.contains(key(1)) && !cache.contains(key(2)));
        drop(a2);
        drop(cache.get(key(1)).unwrap());
        drop(put(&mut cache, 4));
        assert!(cache.contains(key(1)) && !cache.contains(key(3)));
        assert!(cache.bytes() <= cache.capacity());
    }
    #[test]
    fn oversized_image_is_admission_not_pressure_and_preserves_cache() {
        let mut cache = EmbeddingCache::new(4);
        drop(put(&mut cache, 1));
        let error = cache.reserve(key(2), 5).unwrap_err();
        assert_eq!(error, MediaError::ImageTooLarge { needed: 5, capacity: 4 });
        assert_eq!(error.to_string(), "image needs 5 bytes > media cache capacity 4");
        assert!(cache.contains(key(1)));
        assert_eq!(cache.bytes(), 4);
        assert_eq!(cache.len(), 1);
        let pin = cache.get(key(1)).unwrap();
        assert!(matches!(cache.reserve(key(2), 4), Err(MediaError::CacheFull { .. })));
        drop(pin);
    }
    #[test]
    fn reservation_cleanup_and_no_unbudgeted_completion() {
        let mut cache = EmbeddingCache::new(4);
        let pin = cache.reserve(key(1), 4).unwrap();
        assert!(cache.reserve(key(2), 4).is_err());
        assert!(cache.complete(key(1), Arc::from([1; 3])).is_err());
        drop(pin);
        cache.prune_reservations();
        assert_eq!(cache.bytes(), 0);
        assert!(cache.complete(key(1), Arc::from([1; 4])).is_err());
    }
    #[test]
    fn zero_capacity_encodes_without_retention_and_prunes_ephemeral_reservations() {
        let mut cache = EmbeddingCache::new(0);
        assert_eq!((cache.capacity(), cache.bytes(), cache.len(), cache.hits()), (0, 0, 0, 0));
        assert!(cache.is_empty());
        assert!(!cache.contains(key(1)));
        assert!(cache.get(key(1)).is_none());
        assert_eq!(cache.reserve(key(1), 0).unwrap_err(), MediaError::Features);
        assert_eq!(cache.complete(key(1), Arc::from([1; 4])).unwrap_err(), MediaError::NotReady(key(1)));

        let pin1 = cache.reserve(key(1), 4).unwrap();
        assert!(pin1.features().is_none());
        assert_eq!((cache.bytes(), cache.len(), cache.hits(), cache.ephemeral_len()), (0, 0, 0, 1));
        assert!(cache.is_empty() && !cache.contains(key(1)) && cache.get(key(1)).is_none());
        assert_eq!(cache.reserve(key(1), 5).unwrap_err(), MediaError::Features);
        let pin2 = cache.reserve(key(1), 4).unwrap();
        assert_eq!(cache.ephemeral_len(), 1);
        assert_eq!(cache.complete(key(1), Arc::from([1; 3])).unwrap_err(), MediaError::Features);

        let rows: Arc<[u8]> = Arc::from([1; 4]);
        let weak = Arc::downgrade(&rows);
        let lease = cache.complete(key(1), rows).unwrap();
        assert_eq!(lease.features().unwrap().as_ref(), &[1; 4]);
        assert_eq!((cache.bytes(), cache.len(), cache.hits(), cache.ephemeral_len()), (0, 0, 0, 0));
        assert!(cache.is_empty() && !cache.contains(key(1)) && cache.get(key(1)).is_none());
        assert_eq!(cache.complete(key(1), Arc::from([1; 4])).unwrap_err(), MediaError::NotReady(key(1)));
        drop((pin1, pin2, lease));
        assert!(weak.upgrade().is_none(), "zero-capacity cache must retain no feature references");

        // Dropped reservation without completion is cleaned by prune_reservations or next reserve.
        let cancelled = cache.reserve(key(2), 4).unwrap();
        assert_eq!(cache.ephemeral_len(), 1);
        drop(cancelled);
        cache.prune_reservations();
        assert_eq!((cache.bytes(), cache.ephemeral_len()), (0, 0));
        assert_eq!(cache.complete(key(2), Arc::from([2; 4])).unwrap_err(), MediaError::NotReady(key(2)));

        let abandoned = cache.reserve(key(2), 4).unwrap();
        drop(abandoned);
        let resized = cache.reserve(key(2), 8).unwrap();
        assert_eq!((cache.bytes(), cache.ephemeral_len()), (0, 1));
        let lease = cache.complete(key(2), Arc::from([2; 8])).unwrap();
        assert_eq!(lease.features().unwrap().as_ref(), &[2; 8]);
        assert_eq!((cache.bytes(), cache.ephemeral_bytes(), cache.ephemeral_lease_len()), (0, 8, 1));
        drop((resized, lease));
        cache.prune_reservations();
        assert_eq!(
            (cache.bytes(), cache.len(), cache.hits(), cache.ephemeral_len(), cache.ephemeral_lease_len(), cache.ephemeral_bytes()),
            (0, 0, 0, 0, 0, 0)
        );

        // Positive capacity still enforces ImageTooLarge (G7 quota contract).
        let mut bounded = EmbeddingCache::new(1);
        assert_eq!(
            bounded.reserve(key(3), 2).unwrap_err(),
            MediaError::ImageTooLarge { needed: 2, capacity: 1 }
        );
    }

    #[test]
    fn zero_capacity_enforces_ephemeral_byte_cap_across_inflight_and_active_leases() {
        let mut default_cache = EmbeddingCache::new(0);
        assert_eq!(default_cache.ephemeral_capacity(), DEFAULT_EPHEMERAL_MAX_BYTES);
        assert_eq!(
            default_cache.reserve(key(1), DEFAULT_EPHEMERAL_MAX_BYTES + 1).unwrap_err(),
            MediaError::ImageTooLarge {
                needed: DEFAULT_EPHEMERAL_MAX_BYTES + 1,
                capacity: DEFAULT_EPHEMERAL_MAX_BYTES,
            }
        );

        // Explicit zero ephemeral limit fails closed on every image.
        let mut zero_cap = EmbeddingCache::new(0).with_ephemeral_limit(0);
        assert_eq!(
            zero_cap.reserve(key(1), 1).unwrap_err(),
            MediaError::ImageTooLarge { needed: 1, capacity: 0 }
        );

        // Single image above ephemeral cap fails closed with ImageTooLarge without altering state.
        let mut cache = EmbeddingCache::new(0).with_ephemeral_limit(12);
        assert_eq!(
            cache.reserve(key(1), 13).unwrap_err(),
            MediaError::ImageTooLarge { needed: 13, capacity: 12 }
        );
        assert_eq!((cache.bytes(), cache.ephemeral_bytes(), cache.ephemeral_len(), cache.ephemeral_lease_len()), (0, 0, 0, 0));

        // Same-key concurrent dedupe does not double-count against ephemeral_capacity.
        let pin1 = cache.reserve(key(1), 8).unwrap();
        let pin1_dup = cache.reserve(key(1), 8).unwrap();
        assert_eq!((cache.bytes(), cache.ephemeral_bytes(), cache.ephemeral_len()), (0, 8, 1));

        // Aggregate in-flight bytes exceeding cap fails with CacheFull; exact remaining budget fits.
        assert_eq!(
            cache.reserve(key(2), 5).unwrap_err(),
            MediaError::CacheFull { needed: 5, free: 4, capacity: 12 }
        );
        let pin2 = cache.reserve(key(2), 4).unwrap();
        assert_eq!((cache.bytes(), cache.ephemeral_bytes(), cache.ephemeral_len()), (0, 12, 2));
        // Even at zero free bytes, same-key dedupe still succeeds without double-counting.
        let pin2_dup = cache.reserve(key(2), 4).unwrap();
        assert_eq!(cache.ephemeral_bytes(), 12);
        assert_eq!(
            cache.reserve(key(3), 1).unwrap_err(),
            MediaError::CacheFull { needed: 1, free: 0, capacity: 12 }
        );

        // Completing key(1) transfers its 8 bytes from in-flight to an active lease without retaining `rows`.
        let rows1: Arc<[u8]> = Arc::from([1; 8]);
        let weak1 = Arc::downgrade(&rows1);
        let lease1 = cache.complete(key(1), rows1).unwrap();
        let lease1_clone = lease1.clone();
        drop((pin1, pin1_dup));
        assert_eq!(
            (cache.bytes(), cache.hits(), cache.ephemeral_len(), cache.ephemeral_lease_len(), cache.ephemeral_bytes()),
            (0, 0, 1, 1, 12)
        );
        // Active completed lease still counts against the cap (both for another key and for a fresh re-encode of key(1)).
        assert_eq!(
            cache.reserve(key(3), 1).unwrap_err(),
            MediaError::CacheFull { needed: 1, free: 0, capacity: 12 }
        );
        assert_eq!(
            cache.reserve(key(1), 8).unwrap_err(),
            MediaError::CacheFull { needed: 8, free: 0, capacity: 12 }
        );

        // Dropping an uncompleted reservation frees its 4 bytes; active lease1 still holds 8 bytes.
        drop((pin2, pin2_dup));
        assert_eq!(
            cache.reserve(key(3), 5).unwrap_err(),
            MediaError::CacheFull { needed: 5, free: 4, capacity: 12 }
        );
        assert_eq!((cache.ephemeral_len(), cache.ephemeral_lease_len(), cache.ephemeral_bytes()), (0, 1, 8));

        // Dropping only one clone of lease1 keeps the 8-byte allocation pinned.
        drop(lease1);
        assert!(weak1.upgrade().is_some());
        assert_eq!(
            cache.reserve(key(3), 5).unwrap_err(),
            MediaError::CacheFull { needed: 5, free: 4, capacity: 12 }
        );

        // Dropping the final clone immediately drops live `ephemeral_bytes()` to 0 and lets the next reserve reclaim the 8 bytes.
        drop(lease1_clone);
        assert!(weak1.upgrade().is_none(), "zero-capacity cache must retain no feature references");
        assert_eq!(cache.ephemeral_bytes(), 0);
        let pin3 = cache.reserve(key(3), 12).unwrap();
        assert_eq!(
            (cache.bytes(), cache.hits(), cache.ephemeral_len(), cache.ephemeral_lease_len(), cache.ephemeral_bytes()),
            (0, 0, 1, 0, 12)
        );
        let lease3 = cache.complete(key(3), Arc::from([3; 12])).unwrap();
        drop((pin3, lease3));
        assert_eq!(cache.ephemeral_bytes(), 0);
        let pin4 = cache.reserve(key(4), 4).unwrap();
        let lease4 = cache.complete(key(4), Arc::from([4; 4])).unwrap();
        assert_eq!((cache.ephemeral_lease_len(), cache.ephemeral_bytes()), (1, 4));
        drop((pin4, lease4));
        cache.prune_reservations();
        assert_eq!(
            (cache.bytes(), cache.len(), cache.hits(), cache.ephemeral_len(), cache.ephemeral_lease_len(), cache.ephemeral_bytes()),
            (0, 0, 0, 0, 0, 0)
        );
    }
}
