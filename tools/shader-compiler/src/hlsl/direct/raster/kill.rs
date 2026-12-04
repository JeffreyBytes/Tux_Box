//! A compare can remove covered lanes immediately before the final exports.
//! The SCC branch skips those exports when the entire wave is dead.
use super::*;

pub(super) fn supported_comparison(cmp: &Insn) -> bool {
    (cmp.enc == Enc::Vopc || cmp.enc == Enc::Vop3 && cmp.dst == [Opnd::ExecLo])
        && cmp.aux.sdwa.is_none()
        && cmp.mnemonic.starts_with("v_cmpx_")
        && !cmp.mnemonic.contains("_class_")
        && ["_f32", "_u32", "_i32", "_u64", "_i64"].iter().any(|suffix| cmp.mnemonic.ends_with(suffix))
}

/// Compare under the current EXEC. A 64-bit register operand consumes both
/// words, even when comparison with a literal only changes its upper word.
pub(super) fn compare(
    l: &mut Lowering,
    block: usize,
    cmp: &Insn,
    defined: &BTreeMap<Reg, Defined>,
) -> Result<Value, String> {
    if !supported_comparison(cmp) {
        return Err("direct: unsupported pixel kill selection".into());
    }
    for src in &cmp.src[..2] {
        l.check_raster_operand(src, defined)?;
        if cmp.mnemonic.ends_with("64") {
            match *src {
                Opnd::Vgpr(n) => l.check_raster_operand(
                    &Opnd::Vgpr(n.checked_add(1).ok_or("direct: pixel compare pair overflows v255")?),
                    defined,
                )?,
                Opnd::Sgpr(n @ 0..=104) => l.check_raster_operand(&Opnd::Sgpr(n + 1), defined)?,
                Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => {}
                Opnd::Sgpr(_)
                | Opnd::VccLo
                | Opnd::VccHi
                | Opnd::ExecLo
                | Opnd::ExecHi
                | Opnd::M0
                | Opnd::Scc
                | Opnd::Null
                | Opnd::Raw(_)
                | Opnd::Temp(_) => return Err("direct: undefined pixel compare register pair".into()),
            }
        }
    }
    l.instruction(l.current, block)?;
    Ok(l.body.read(Reg::ExecLo, block))
}

pub(super) fn lower(
    l: &mut Lowering,
    block: usize,
    quad: &mut quad::QuadExec,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<Option<Value>, String> {
    let [cmp, subtract, branch, apply, tail @ ..] = &l.em.insns[l.current..] else { return Ok(None) };
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let words = if narrow { 1 } else { 2 };
    let [survivors @ Opnd::Sgpr(reg)] = subtract.dst.as_slice() else { return Ok(None) };
    let [saved, live] = apply.src.as_slice() else { return Ok(None) };
    if l.em.insns[..l.current].iter().any(|op| op.enc == Enc::Exp)
        || !supported_comparison(cmp)
        || subtract.mnemonic != if narrow { "s_andn2_b32" } else { "s_andn2_b64" }
        || subtract.src != [*survivors, Opnd::ExecLo]
        || !quad.saved_coverage(*survivors, words)
        || branch.mnemonic != "s_cbranch_scc0"
        || branch.aux.imm <= 0
        || apply.mnemonic != if narrow { "s_and_b32" } else { "s_and_b64" }
        || apply.dst != [Opnd::ExecLo]
        || live != survivors
        || saved == survivors
        || !quad.saved_coverage(*saved, words)
    {
        return Ok(None);
    }
    let target = branch.pc() + 4 + 4 * branch.aux.imm;
    let Some(jump) = tail.iter().position(|op| op.pc() == target) else { return Ok(None) };
    let (stores, empty) = tail.split_at(jump);
    let [restore, null, end, ..] = empty else { return Ok(None) };
    let [body @ .., last, done] = stores else { return Ok(None) };
    if done.mnemonic != "s_endpgm"
        || last.enc != Enc::Exp
        || last.raw[0] & 0x1800 != 0x1800
        || !body.iter().all(|op| matches!(op.mnemonic.as_str(), "v_mov_b32" | "v_cvt_pkrtz_f16_f32" | "s_nop" | "exp"))
        || restore.mnemonic != if narrow { "s_mov_b32" } else { "s_mov_b64" }
        || restore.dst != [Opnd::ExecLo]
        || restore.src != [*survivors]
        || null.enc != Enc::Exp
        || null.aux.imm != 9
        || null.aux.mask != 0
        || null.raw[0] & 0x1800 != 0x1800
        || end.mnemonic != "s_endpgm"
    {
        return Ok(None);
    }
    let bits = compare(l, block, cmp, defined)?;
    let zero = l.dx.i32(0);
    let killed = l.compare(block, Predicate::Ne, bits, zero);
    let discard = l.dx.op("dx.op.discard", l.dx.t.void, &[l.dx.t.i1], &[Attr::NoUnwind]);
    let call = l.dx.call(discard, 82, &[killed]);
    l.body.push(block, call, None);
    // Discard controls coverage on the host. Remaining lanes follow the color/depth arm.
    l.body.write(Reg::ExecLo, block, quad.coverage());
    quad.clobber(*reg, words);
    for k in 0..words {
        defined.remove(&Reg::S(*reg + k));
    }
    Ok(Some(killed))
}

/// A wave with no surviving coverage takes the terminal null-export arm. In the
/// live arm, killed lanes can still supply derivatives to neighboring survivors.
pub(super) fn guarded(
    l: &mut Lowering,
    block: usize,
    quad: &mut quad::QuadExec,
    defined: &mut BTreeMap<Reg, Defined>,
) -> Result<(Value, Value), String> {
    let reg = survivor_register(l, l.current)?;
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let cmp = &l.em.insns[l.current];
    let selected = quad.select_kill(l, block, cmp, defined)?;
    let (killed, alive) = quad.survivor_guard(l, block, reg, if narrow { 1 } else { 2 }, selected, defined)?;
    Ok((killed, alive))
}

/// Check the subtraction, all-dead branch and terminating null export.
pub(super) fn survivor_register(l: &Lowering, at: usize) -> Result<u8, String> {
    let why = || {
        if l.em.insns[at].mnemonic.starts_with("s_and_saveexec") {
            format!("direct: unsupported predicated SAVEEXEC region at {:#x}", l.em.insns[at].offset)
        } else {
            format!("direct: unsupported conditional pixel export at {:#x}", l.em.insns[at].offset)
        }
    };
    let [_, subtract, branch, after @ ..] = &l.em.insns[at..] else { return Err(why()) };
    let narrow = crate::meta::pixel_wave32(&l.em.ex.fssm);
    let andn = if narrow { "s_andn2_b32" } else { "s_andn2_b64" };
    let and = if narrow { "s_and_b32" } else { "s_and_b64" };
    let mov = if narrow { "s_mov_b32" } else { "s_mov_b64" };
    let [keep @ Opnd::Sgpr(reg)] = subtract.dst.as_slice() else { return Err(why()) };
    if subtract.mnemonic != andn
        || subtract.src != [*keep, Opnd::ExecLo]
        || branch.mnemonic != "s_cbranch_scc0"
        || branch.aux.imm <= 0
        || l.em.insns[..at].iter().any(|op| op.enc == Enc::Exp)
    {
        return Err(why());
    }
    let target = branch.pc() + 4 + 4 * branch.aux.imm;
    let split = after.iter().position(|op| op.pc() == target).ok_or_else(why)?;
    let (work, skipped) = after.split_at(split);
    let skipped = match skipped {
        [mask, tail @ ..]
            if mask.mnemonic == and && mask.dst == [Opnd::ExecLo] && mask.src == [Opnd::ExecLo, *keep] =>
        {
            tail
        }
        other => other,
    };
    let [restore, null, end, ..] = skipped else { return Err(why()) };
    if restore.mnemonic != mov
        || restore.src != [*keep]
        || restore.dst != [Opnd::ExecLo]
        || end.mnemonic != "s_endpgm"
        || null.enc != Enc::Exp
        || null.aux.imm != 9
        || null.aux.mask != 0
        || null.raw[0] & 0x1800 != 0x1800
    {
        return Err(why());
    }
    // A terminal live arm precedes a trailing null return. Some layouts put
    // the null return in the middle of the function and jump over it instead.
    // Each accepted jump targets an instruction, and the dead arm must still
    // restore this exact mask and terminate without any other effect.
    let Some((last, live)) = work.split_last() else { return Err(why()) };
    let live_returns =
        last.mnemonic == "s_endpgm" && live.last().is_some_and(|op| op.enc == Enc::Exp && op.raw[0] & 0x1800 == 0x1800);
    let resume = (last.mnemonic == "s_branch")
        .then(|| super::branch::target(&l.em.insns, last).ok())
        .flatten()
        .filter(|&j| l.em.insns[j].pc() > end.pc());
    if !(live_returns || resume.is_some()) || live.iter().any(|op| op.mnemonic == "s_endpgm") {
        return Err(why());
    }
    Ok(*reg)
}

pub(super) fn discard(l: &mut Lowering, block: usize, condition: Value) {
    let f = l.dx.op("dx.op.discard", l.dx.t.void, &[l.dx.t.i1], &[Attr::NoUnwind]);
    let call = l.dx.call(f, 82, &[condition]);
    l.body.push(block, call, None);
}
