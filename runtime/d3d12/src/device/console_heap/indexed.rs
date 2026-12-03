//! A dispatch captures the placement of its structures. The descriptors
//! naming them can change until ExecuteCommandLists, like other heap views.
use super::{ConsoleHeap, EMPTY_SCENE, SCENES};
use std::{collections::HashMap, sync::Arc};
use windows::Win32::{
    Foundation::{E_INVALIDARG, E_OUTOFMEMORY},
    Graphics::Direct3D12::*,
};
use windows::core::Result;

pub(crate) struct ScenePlaces {
    pub(crate) nodes: ID3D12Resource,
    offsets: HashMap<u64, u32>,
}

impl ConsoleHeap {
    pub(crate) fn scene_places(&self) -> Result<Option<Arc<ScenePlaces>>> {
        let mut inner = self.lock();
        let Some(space) = &inner.space else { return Ok(None) };
        if let Some(last) = &inner.snapshot
            && last.nodes == space.buffer
        {
            return Ok(Some(last.clone()));
        }
        let mut offsets = HashMap::new();
        offsets.try_reserve(inner.book.structures.len() + inner.book.scenes.len()).map_err(|_| E_OUTOFMEMORY)?;
        for (&address, placed) in &inner.book.structures {
            offsets.insert(address, u32::try_from(placed.offset).map_err(|_| E_INVALIDARG)?);
        }
        for (&address, scene) in &inner.book.scenes {
            offsets.insert(address, u32::try_from(scene.at).map_err(|_| E_INVALIDARG)?);
        }
        let snapshot = Arc::new(ScenePlaces { nodes: space.buffer.clone(), offsets });
        inner.snapshot = Some(snapshot.clone());
        Ok(Some(snapshot))
    }
}

/// One upload per distinct scene layout in a recording. The first 256 bytes
/// serve the optional fixed CBV. Raw t1 starts with the guest slot count,
/// followed by one byte offset per slot.
pub(crate) struct IndexedTable {
    pub(crate) places: Arc<ScenePlaces>,
    pub(crate) fixed: [Option<u64>; SCENES],
    pub(crate) upload: ID3D12Resource,
    slots: u32,
}

impl IndexedTable {
    pub(crate) fn new(
        device: &ID3D12Device,
        places: Arc<ScenePlaces>,
        fixed: [Option<u64>; SCENES],
        slots: u32,
    ) -> Result<Self> {
        let upload = crate::device::blas::upload_buffer(device, 256 + (1 + u64::from(slots)) * 4)?;
        Ok(Self { places, fixed, upload, slots })
    }

    pub(crate) fn prepare(&self, views: &[(u32, u64)]) -> Result<()> {
        // Write only through the last placed descriptor. The shader checks
        // the count before loading, including when a late write clears it.
        let mut words = vec![EMPTY_SCENE; 65];
        words[64] = 0;
        let offset = |address: u64| self.places.offsets.get(&address).copied();
        for (word, va) in words[..SCENES].iter_mut().zip(self.fixed) {
            *word = va.and_then(offset).unwrap_or(EMPTY_SCENE);
        }
        for &(slot, address) in views {
            if slot >= self.slots {
                return Err(E_INVALIDARG.into());
            }
            if let Some(base) = offset(address) {
                let count = slot + 1;
                let len = 65 + count as usize;
                if len > words.len() {
                    words.try_reserve(len - words.len()).map_err(|_| E_OUTOFMEMORY)?;
                    words.resize(len, EMPTY_SCENE);
                }
                words[64] = words[64].max(count);
                words[65 + slot as usize] = base;
            }
        }
        let mut at = core::ptr::null_mut();
        // SAFETY: each recording owns its upload. A list can be submitted
        // again once its previous execution has completed. Every slot above
        // was checked against the allocated capacity.
        unsafe {
            self.upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut at))?;
            core::ptr::copy_nonoverlapping(words.as_ptr(), at.cast::<u32>(), words.len());
            self.upload.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: words.len() * 4 }));
        }
        Ok(())
    }
}
