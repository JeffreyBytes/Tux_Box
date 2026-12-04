//! Mesh wave masks chosen by a uniform scalar condition, and vector words
//! that every lane of a full guest wave computes alike.
//!
//! `s_cselect_b64 s[n:n+1], exec, 0` keeps this lane's EXEC bit when SCC is
//! set, and zero otherwise. While every lane of the guest wave is in EXEC
//! that bit is the same in every lane. A vertex-count mask leaves inactive
//! lanes at zero. The pair is not a number. Only mask operations, a VCC
//! branch on a uniform pair, and `v_cndmask_b32` may consume it.
use super::*;

fn selected(word: u8, uniform: bool) -> Defined {
    Defined::VertexPredicate { word, uniform }
}

pub(super) fn selected_pair(defined: &BTreeMap<Reg, Defined>, low: u8) -> Option<bool> {
    if low > 104 || !low.is_multiple_of(2) {
        return None;
    }
    match (defined.get(&Reg::S(low)), defined.get(&Reg::S(low + 1))) {
        (
            Some(&Defined::VertexPredicate { word: 0, uniform }),
            Some(&Defined::VertexPredicate { word: 1, uniform: high }),
        ) if uniform == high => Some(uniform),
        // A saved EXEC pair is this lane's bit at the save. Combining it with
        // the live mask is a wave-mask operation, not a numeric one.
        (Some(&Defined::VertexExec(0)), Some(&Defined::VertexExec(1))) => Some(false),
        _ => None,
    }
}

pub(super) fn uniform_source(op: &Opnd, defined: &BTreeMap<Reg, Defined>) -> bool {
    match op {
        Opnd::Vgpr(n) => defined.get(&Reg::V(*n)) == Some(&Defined::WaveUniform),
        Opnd::Sgpr(n) => matches!(defined.get(&Reg::S(*n)), Some(Defined::Word | Defined::BufferCount)),
        Opnd::Literal(_) | Opnd::ConstF32(_) | Opnd::ConstInt(_) => true,
        Opnd::VccLo
        | Opnd::VccHi
        | Opnd::ExecLo
        | Opnd::ExecHi
        | Opnd::M0
        | Opnd::Scc
        | Opnd::Null
        | Opnd::Raw(_)
        | Opnd::Temp(_) => false,
    }
}

impl Lowering<'_, '_> {
    /// This invocation's EXEC bit is still the launch constant. Mesh lowering
    /// admits a path only while all 64 lanes of its guest wave execute it.
    pub(super) fn full_mesh_wave(&mut self, block: usize) -> bool {
        let exec = self.body.read(Reg::ExecLo, block);
        self.known(exec) == Some(1)
    }

    /// Whether a completed VGPR write left the same word in every lane of the
    /// guest wave. `defined` still describes the operands before the write.
    pub(super) fn mesh_uniform_write(&mut self, block: usize, ins: &Insn, defined: &BTreeMap<Reg, Defined>) -> bool {
        matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
            && uniform_alu_sources(ins).is_some_and(|mut sources| sources.all(|op| uniform_source(op, defined)))
            && self.full_mesh_wave(block)
    }

    /// Lower a scalar-selected wave mask and the mask operations which combine
    /// it. Returns false for an instruction that names no such mask.
    pub(super) fn mesh_wave_mask(
        &mut self,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        let m = ins.mnemonic.as_str();
        let at = ins.offset;
        if m == "v_cndmask_b32"
            && ins.enc == Enc::Vop3
            && ins.aux.sdwa.is_none()
            && let [a, b, Opnd::Sgpr(n)] = ins.src.as_slice()
            && selected_pair(defined, *n).is_some()
        {
            let [Opnd::Vgpr(_)] = ins.dst.as_slice() else {
                return Err(format!("direct: mesh wave mask destination of {m} at {at:#x}"));
            };
            self.check_raster_operand(a, defined)?;
            self.check_raster_operand(b, defined)?;
            self.instruction(self.current, block)?;
            defined.insert(self.reg(&ins.dst[0])?, Defined::Word);
            return Ok(true);
        }
        let (bit, uniform) = match (m, ins.src.as_slice()) {
            ("s_cselect_b64", [chosen, other]) => {
                let inverted = match (chosen, other) {
                    (Opnd::ExecLo, Opnd::ConstInt(0)) => false,
                    (Opnd::ConstInt(0), Opnd::ExecLo) => true,
                    _ => return Err(format!("direct: mesh scalar pair select of {chosen:?} and {other:?} at {at:#x}")),
                };
                if !defined.contains_key(&Reg::Scc) {
                    return Err(format!("direct: mesh scalar pair select needs a defined uniform SCC at {at:#x}"));
                }
                let scc = self.body.read(Reg::Scc, block);
                let one = self.dx.i32(1);
                // SCC is uniform. Inactive lanes holding the same bit does not
                // change a later VCC zero-test once empty waves have skipped.
                let bit = if inverted { self.bin(block, BinOp::Xor, scc, one) } else { scc };
                (bit, true)
            }
            ("s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64", [left, right])
                if !matches!(ins.dst.as_slice(), [Opnd::ExecLo]) =>
            {
                let mask = |op: &Opnd| match *op {
                    Opnd::ExecLo => Some((None, true)),
                    // All-ones is this lane's bit inverted: XOR is a per-lane NOT.
                    Opnd::ConstInt(-1) if m == "s_xor_b64" => Some((None, true)),
                    Opnd::Sgpr(n) => selected_pair(defined, n).map(|uniform| (Some(Reg::S(n)), uniform)),
                    Opnd::VccLo => match defined.get(&Reg::VccLo) {
                        Some(&Defined::VertexPredicate { word: 0, uniform }) => Some((Some(Reg::VccLo), uniform)),
                        _ => None,
                    },
                    Opnd::Vgpr(_)
                    | Opnd::Literal(_)
                    | Opnd::ConstF32(_)
                    | Opnd::ConstInt(_)
                    | Opnd::VccHi
                    | Opnd::ExecHi
                    | Opnd::M0
                    | Opnd::Scc
                    | Opnd::Null
                    | Opnd::Raw(_)
                    | Opnd::Temp(_) => None,
                };
                let (Some((a, ua)), Some((b, ub))) = (mask(left), mask(right)) else {
                    if [left, right].into_iter().any(|op| mask(op).is_some()) {
                        return Err(format!("direct: mesh wave mask {m} of {left:?} and {right:?} at {at:#x}"));
                    }
                    return Ok(false);
                };
                let one = self.dx.i32(1);
                let [a, b] = [a, b].map(|reg| reg.map_or(one, |reg| self.body.read(reg, block)));
                let bit = if m == "s_or_b64" {
                    self.bin(block, BinOp::Or, a, b)
                } else if m == "s_xor_b64" {
                    self.bin(block, BinOp::Xor, a, b)
                } else if m == "s_andn2_b64" {
                    let not_b = self.bin(block, BinOp::Xor, b, one);
                    self.bin(block, BinOp::And, a, not_b)
                } else {
                    self.bin(block, BinOp::And, a, b)
                };
                (bit, ua && ub)
            }
            _ => return Ok(false),
        };
        match ins.dst.as_slice() {
            [Opnd::Sgpr(n @ 0..=104)] if n.is_multiple_of(2) => {
                self.body.write(Reg::S(*n), block, bit);
                defined.insert(Reg::S(*n), selected(0, uniform));
                defined.insert(Reg::S(n + 1), selected(1, uniform));
            }
            [Opnd::VccLo] => {
                self.body.write(Reg::VccLo, block, bit);
                defined.insert(Reg::VccLo, selected(0, uniform));
                defined.remove(&Reg::VccHi);
            }
            _ => return Err(format!("direct: mesh wave mask destination of {m} at {at:#x}")),
        }
        // The bitwise forms set SCC when any lane remains, which is this
        // invocation's bit only while every lane of the guest wave agrees.
        if m != "s_cselect_b64" {
            if uniform {
                self.body.write(Reg::Scc, block, bit);
                defined.insert(Reg::Scc, Defined::Word);
            } else {
                defined.remove(&Reg::Scc);
            }
        }
        Ok(true)
    }
}
