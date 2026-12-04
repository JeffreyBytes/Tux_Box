//! A VCCNZ edge may skip register-only work even when VCC varies by lane.
//! On fallthrough every VCC bit is zero. Keep values proven equal on both
//! paths and require a fresh definition before using any other destination.
use super::*;

impl QuadExec {
    pub(in super::super) fn equivalent_vcc_arm(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        next_branch: Option<usize>,
    ) -> Option<usize> {
        let branch = &l.em.insns[l.current];
        if branch.mnemonic != "s_cbranch_vccnz"
            || branch.aux.imm <= 0
            || self.vcc.is_none()
            || self.uniform_vcc(l, block, defined).is_some()
        {
            return None;
        }
        let end = branch::target(&l.em.insns, branch).ok()?;
        if next_branch.is_some_and(|target| target < end) {
            return None;
        }
        let zero = l.dx.i32(0);
        let whole =
            matches!(self.exec.lanes, Lanes::All | Lanes::SelectedQuads | Lanes::SurvivorQuads | Lanes::PriorQuads);
        let mut zeros = BTreeMap::new();
        let mut vcc_zero = true;
        for index in l.current + 1..end {
            let ins = &l.em.insns[index];
            if ins.aux.sdwa.is_some() || l.em.epilog_pack.contains_key(&index) {
                return None;
            }
            let mut is_zero = |src: &Opnd| {
                if let Opnd::Vgpr(n) = src {
                    zeros.get(n).copied().unwrap_or_else(|| {
                        defined.contains_key(&Reg::V(*n)) && self.scalar_value(l, block, *n) == Some(zero)
                    })
                } else {
                    matches!(src, Opnd::ConstInt(0) | Opnd::Literal(0))
                        || matches!(src, Opnd::ConstF32(value) if value.to_bits() == 0)
                }
            };
            match (ins.mnemonic.as_str(), ins.enc, ins.dst.as_slice(), ins.src.as_slice()) {
                ("s_waitcnt" | "s_nop" | "v_nop", _, _, _) => {}
                ("v_mov_b32", Enc::Vop1, [Opnd::Vgpr(dst)], [src])
                    if ins.op == 1 || whole && crate::hlsl::pixel_quad::straight_axis_move(ins) =>
                {
                    let value = is_zero(src);
                    zeros.insert(*dst, value);
                }
                ("v_add_f32", Enc::Vop2, [Opnd::Vgpr(dst)], [a, b]) => {
                    let value = is_zero(a) && is_zero(b);
                    zeros.insert(*dst, value);
                }
                ("v_cmp_lt_f32", Enc::Vopc, [Opnd::VccLo], [a, b]) => {
                    vcc_zero = is_zero(a) && is_zero(b);
                }
                ("v_cndmask_b32", Enc::Vop3, [Opnd::Vgpr(dst)], [a, b, Opnd::VccLo])
                    if ins.raw[0] & !255 == 0xd5010000 && ins.raw[1] >> 27 == 0 =>
                {
                    let value = is_zero(a) && (vcc_zero || is_zero(b));
                    zeros.insert(*dst, value);
                }
                _ => return None,
            }
        }

        // A zero under this EXEC stays zero on either edge, and both edges
        // preserve the old bits elsewhere. Other temporary values may differ.
        let mut unknown = BTreeSet::new();
        for (n, known_zero) in zeros {
            if !known_zero || self.scalar_value(l, block, n) != Some(zero) {
                unknown.insert(Reg::V(n));
                self.broadcasts.remove(&n);
            }
        }
        if !vcc_zero {
            unknown.extend([Reg::VccLo, Reg::VccHi]);
        }
        self.forget_guard_writes(&unknown);
        defined.retain(|r, _| !unknown.contains(r));
        Some(end)
    }
}
