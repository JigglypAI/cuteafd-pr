use super::PlacementError;

/// BMS staging/seal owners shared by GLM 5.3 Flash and Ling-3.2-flash.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsCharges {
    pub staging: cuteafd_core::BmsStaging,
    pub list: cuteafd_core::BmsSealList,
    pub launch: cuteafd_core::BmsLaunchRows,
    /// Rows of the two staging-slot tables: the decode step's, then the widest launch's.
    pub slot_rows: [usize; 2],
}

impl BmsCharges {
    /// Only ranks holding at least one BMS MLA layer allocate open-page state.
    /// Each family supplies its own widest concurrently resident launch.
    pub fn owners_for(record: cuteafd_core::MlaKvLayout, mla: u64, slots: u64, decode_rows: u64,
        launch_rows: u64) -> Result<Vec<(&'static str, u64)>, PlacementError> {
        if !record.is_bms() || mla == 0 {
            return Ok(Vec::new());
        }
        Self::new(mla, slots, decode_rows, launch_rows)?.owners()
    }

    pub fn new(mla: u64, slots: u64, decode_rows: u64, launch_rows: u64) -> Result<Self, PlacementError> {
        let int = |n: u64| usize::try_from(n).map_err(|_| PlacementError::Overflow("BMS owners"));
        let bms = |error: cuteafd_core::BmsError| {
            PlacementError::Inventory(match error {
                cuteafd_core::BmsError::DecodeRows(_) => {
                    "BMS pages need DECODE_ROWS of at most 64"
                }
                _ => "BMS owner geometry",
            })
        };
        let (decode, rows) = (int(decode_rows)?, int(launch_rows.max(decode_rows))?);
        let staging =
            cuteafd_core::BmsStaging::new(int(slots)?, int(mla)?, cuteafd_core::KV_BMS_MLA_CHANNELS, decode)
                .map_err(bms)?;
        let list = cuteafd_core::BmsSealList::new(int(slots)?, rows).map_err(bms)?;
        Ok(Self {
            staging,
            list,
            launch: cuteafd_core::BmsLaunchRows {
                rows,
                channels: cuteafd_core::KV_BMS_MLA_CHANNELS,
            },
            slot_rows: [decode, rows],
        })
    }

    pub fn slot_bytes(&self) -> Result<u64, PlacementError> {
        let rows = self.slot_rows[0]
            .checked_add(self.slot_rows[1])
            .ok_or(PlacementError::Overflow("BMS slot tables"))?;
        u64::try_from(rows)
            .ok()
            .and_then(|rows| rows.checked_mul(4))
            .ok_or(PlacementError::Overflow("BMS slot tables"))
    }

    pub fn owners(&self) -> Result<Vec<(&'static str, u64)>, PlacementError> {
        let bms = |_: cuteafd_core::BmsError| PlacementError::Inventory("BMS owner geometry");
        Ok(vec![
            (cuteafd_core::KV_BMS_STAGING_OWNER, self.staging.bytes().map_err(bms)?),
            (cuteafd_core::KV_BMS_SEAL_LIST_OWNER, self.list.bytes().map_err(bms)?),
            (cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, self.launch.bytes().map_err(bms)?),
            (cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, self.slot_bytes()?),
        ])
    }
}
