//! Snapshot the scenes named by a compute dispatch's root and resource heap.
use super::*;
use crate::device::{MediaResources, blas, console_heap, descriptor_paging::Arena};
use windows::Win32::Foundation::E_OUTOFMEMORY;

#[derive(Clone, Copy)]
pub(in crate::commands) struct ConsoleBinding {
    nodes: u64,
    fixed: Option<u64>,
    indexed: Option<u64>,
}

impl ConsoleBinding {
    /// # Safety
    /// `list` is open and the private root signature is bound.
    pub(super) unsafe fn bind(&self, list: &ID3D12GraphicsCommandList, root: &SceneRoot) {
        let slot = root.bvh_slot();
        // SAFETY: the recording retains the buffers and the root declares these slots.
        unsafe {
            list.SetComputeRootShaderResourceView(slot, self.nodes);
            if let Some(bases) = self.fixed {
                list.SetComputeRootConstantBufferView(slot + 1, bases);
            }
            if let Some(table) = self.indexed {
                list.SetComputeRootShaderResourceView(slot + 1 + u32::from(self.fixed.is_some()), table);
            }
        }
    }
}

pub(in crate::commands) struct IndexedScenes {
    heap: ID3D12DescriptorHeap,
    arena: Option<Arc<Arena>>,
    table: console_heap::IndexedTable,
}

impl IndexedScenes {
    /// # Safety
    /// `owner` is the controlling guest device for the recorded heap.
    pub(in crate::commands) unsafe fn prepare(&self, owner: &IUnknown) -> Result<()> {
        // SAFETY: the recorded heap belongs to owner.
        let views = unsafe { blas::indexed_scene_views(owner, &self.heap, self.arena.as_deref()) }?;
        self.table.prepare(&views)
    }

    fn binding(&self, fixed: bool) -> ConsoleBinding {
        // SAFETY: the allocator retains both buffers across execution.
        let (nodes, upload) =
            unsafe { (self.table.places.nodes.GetGPUVirtualAddress(), self.table.upload.GetGPUVirtualAddress()) };
        ConsoleBinding { nodes, fixed: fixed.then_some(upload), indexed: Some(upload + 256) }
    }
}

impl Bindings {
    pub(in crate::commands) fn console_binding(
        &self,
        guest: &crate::commands::List,
        root: &SceneRoot,
        arena: Option<&Arc<Arena>>,
        resources: &MediaResources,
        commands: &mut Vec<crate::commands::raytracing::SceneCommand>,
    ) -> Result<Option<ConsoleBinding>> {
        let Some(plan) = &root.bvh else { return Ok(None) };
        if !plan.indexed {
            return Ok(self.console_scenes(guest, root, arena, resources).map(|(nodes, fixed)| ConsoleBinding {
                nodes,
                fixed,
                indexed: None,
            }));
        }
        if !console_heap::enabled() || !console_heap::walks(&root.program.source_hash) {
            return Ok(None);
        }
        let owner = guest.parent.as_ref().ok_or(E_INVALIDARG)?;
        let heap = self
            .heaps
            .iter()
            .flatten()
            // SAFETY: the list retains each descriptor heap.
            .find(|heap| unsafe { heap.GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV })
            .ok_or(E_INVALIDARG)?;
        // SAFETY: owner is the command list's controlling guest device.
        let (console, device) = unsafe { blas::console(owner) };
        let Some(places) = console.scene_places()? else { return Ok(None) };
        let mut fixed = [None; console_heap::SCENES];
        for (target, source) in fixed.iter_mut().zip(root.console.iter()) {
            *target = source.and_then(|s| self.scene_address(owner, s, arena));
        }
        use crate::commands::raytracing::SceneCommand;
        if let Some(SceneCommand::Indexed(last)) = commands.last()
            && last.heap == *heap
            && Arc::ptr_eq(&places, &last.table.places)
            && last.table.fixed == fixed
        {
            return Ok(Some(last.binding(plan.offsets())));
        }
        // SAFETY: the bound heap is live and GetDesc only reads its descriptor count.
        let slots = arena.map_or_else(|| unsafe { heap.GetDesc().NumDescriptors }, |a| a.slot_count());
        let table = console_heap::IndexedTable::new(device, places, fixed, slots)?;
        let mut held = resources.lock().unwrap_or_else(|e| e.into_inner());
        held.try_reserve(2).map_err(|_| E_OUTOFMEMORY)?;
        held.extend([ID3D12Pageable::from(table.places.nodes.clone()), ID3D12Pageable::from(table.upload.clone())]);
        let indexed = IndexedScenes { heap: heap.clone(), arena: arena.cloned(), table };
        let binding = indexed.binding(plan.offsets());
        commands.try_reserve(1).map_err(|_| E_OUTOFMEMORY)?;
        commands.push(SceneCommand::Indexed(indexed));
        Ok(Some(binding))
    }
}
