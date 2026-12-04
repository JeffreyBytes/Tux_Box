//! An EXECZ branch around scalar writes or fixed resource operations can skip inactive
//! quads. The active quads execute together so implicit derivatives have
//! their neighboring coordinates. Only selected lanes receive vector results.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Skip {
    pub at: usize,
    pub end: usize,
    pub quad: bool,
}

/// Enter the selected arm and merge it at its own EXECZ target. Complementary
/// arms can independently require a whole-quad resource guard.
pub(super) fn advance(
    l: &mut Lowering,
    mut block: usize,
    state: &mut branch::State,
    pending: &mut Option<quad::Predicated>,
    guard: &mut Option<branch::Scope>,
) -> Result<Option<(usize, Option<Value>)>, String> {
    let Some(region) = pending.as_mut() else { return Ok(None) };
    if let Some(skip) = region.skip
        && skip.at == l.current
    {
        if !skip.quad {
            return Ok(Some((block, None)));
        }
        let condition = state.quad.as_ref().expect("pixel EXEC").quad_active(l, block);
        let (scope, inside) = branch::Scope::guard(l, block, state, skip.end, condition);
        *guard = Some(scope);
        return Ok(Some((inside, Some(condition))));
    }
    let alternate = region.alternate.filter(|(at, _)| *at == l.current);
    if alternate.is_none() && region.target != l.current {
        return Ok(None);
    }
    if let Some(scope) = guard.take() {
        // Every selected lane executed the arm. Keep those lanes' vector
        // definitions until complement or restore intersects the two masks.
        let vectors: Vec<_> =
            state.defined.iter().filter_map(|(&r, &v)| matches!(r, Reg::V(_)).then_some((r, v))).collect();
        block = scope.close_resource_arm(l, block, state)?;
        state.defined.extend(vectors);
        // Another quad may have executed a scalar write while this quad
        // skipped it. The next arm must establish such scalars before use.
        region.defined.retain(|r, _| matches!(r, Reg::V(_)) || state.defined.contains_key(r));
    }
    let q = state.quad.as_mut().expect("pixel EXEC");
    if let Some((_, other_skip)) = alternate {
        q.complement(l, block, region, &mut state.defined);
        region.skip = other_skip;
        region.alternate = None;
    } else {
        q.restore(l, block, pending.take().expect("pending region"), &mut state.defined);
    }
    Ok(Some((block, None)))
}

/// Offset from EXECZ to the first instruction after its arm.
pub(super) fn end(l: &Lowering, start: usize) -> Option<usize> {
    let branch = l.em.insns.get(start)?;
    if branch.mnemonic != "s_cbranch_execz" || branch.aux.imm <= 0 {
        return None;
    }
    let end = branch::target(&l.em.insns, branch).ok()?;
    fixed_body(l, start + 1, end, false).then_some(end - start)
}

/// The nested-kill path may also build its kill predicate from scalar masks.
pub(super) fn fixed_body(l: &Lowering, start: usize, end: usize, kill: bool) -> bool {
    let mut needs_guard = false;
    for (index, ins) in (start..end).zip(&l.em.insns[start..end]) {
        if matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop") {
            continue;
        }
        if ins.mnemonic == "v_readfirstlane_b32"
            && ins.aux.sdwa.is_none()
            && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=105)])
            && !kill
        {
            needs_guard = true;
            continue;
        }
        if ins.enc == Enc::Smem
            && matches!(ins.op, 2 | 3)
            && l.em.dsel_loads.contains_key(&index)
            && !l.em.field_reads.contains_key(&index)
            && l.em.pointer_base(index).is_none()
        {
            continue;
        }
        if ins.enc == Enc::Smem
            && (8..=12).contains(&ins.op)
            && matches!(
                l.em.res.get(&index).map(Vec::as_slice),
                Some([Res::Cb(_) | Res::Raw(_, false) | Res::Buf(_, false)])
            )
        {
            needs_guard = true;
            continue;
        }
        if matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=105)]) && alu::scalar_word_alu(ins) {
            // EXECZ skips scalar writes too. Active lanes can consume them
            // here, and close_resource_arm invalidates the writes at the join.
            needs_guard |= !kill;
            continue;
        }
        // Comparisons produce a per-lane VCC or SGPR mask. Its consumers
        // execute inside this arm and the join invalidates its scalar outputs.
        if matches!(ins.enc, Enc::Vopc | Enc::Vop3)
            && ins.mnemonic.starts_with("v_cmp_")
            && ins.mnemonic.ends_with("32")
            && ins.aux.sdwa.is_none()
            && matches!(ins.dst.as_slice(), [Opnd::VccLo | Opnd::Sgpr(0..=104)])
        {
            continue;
        }
        if matches!(ins.mnemonic.as_str(), "s_and_b32" | "s_and_b64")
            && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=104)])
            && ins.src.iter().all(|s| matches!(s, Opnd::Sgpr(0..=104) | Opnd::VccLo))
        {
            continue;
        }
        if kill
            && (ins.enc == Enc::Sopc && ins.mnemonic.starts_with("s_cmp_")
                || matches!(ins.mnemonic.as_str(), "s_cselect_b32" | "s_cselect_b64" | "s_or_b32" | "s_or_b64")
                    && matches!(ins.dst.as_slice(), [Opnd::Sgpr(0..=104)]))
        {
            continue;
        }
        if !matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)]) {
            return false;
        }
        if matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
            && !ins.mnemonic.starts_with("v_interp")
            && !l.em.epilog_pack.contains_key(&index)
        {
            continue;
        }
        let resource = l.em.res.get(&index).map(Vec::as_slice);
        match (ins.enc, ins.mnemonic.as_str(), resource) {
            (
                Enc::Mubuf,
                "buffer_load_dword" | "buffer_load_dwordx2" | "buffer_load_dwordx3" | "buffer_load_dwordx4",
                Some([Res::Raw(_, false) | Res::Buf(_, false)]),
            ) => {}
            (Enc::Mimg, "image_store", Some([Res::Uav(_, 1)])) => {}
            (Enc::Mimg, "image_load" | "image_load_mip", Some([Res::Tex(_, 1 | 5)])) => {}
            (
                Enc::Mimg,
                "image_sample" | "image_sample_lz" | "image_sample_b",
                Some([Res::Tex(_, 1 | 5), Res::Samp(slot)]),
            ) if !l.em.heap_sampler_slots.contains(slot) => {}
            (Enc::Mimg, "image_gather4_lz", Some([Res::Tex(_, 1), Res::Samp(slot)]))
                if !l.em.heap_sampler_slots.contains(slot) => {}
            _ => return false,
        }
        needs_guard = true;
    }
    needs_guard
}
