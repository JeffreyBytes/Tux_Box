//! Mesh wave masks chosen by a uniform scalar condition, and vector words
//! that every lane of a full guest wave computes alike.
//!
//! `s_cselect_b64 s[n:n+1], exec, 0` keeps either every lane of the wave or
//! none. Each invocation holds its own bit of that mask, which is also the
//! answer for the whole wave. The pair is not a number. Only mask operations
//! and a VCC branch may consume it.
use super::*;

const SELECTED: [Defined; 2] =
    [Defined::VertexPredicate { word: 0, uniform: true }, Defined::VertexPredicate { word: 1, uniform: true }];

fn selected_pair(defined: &BTreeMap<Reg, Defined>, low: u8) -> bool {
    low <= 104
        && low.is_multiple_of(2)
        && (0..2).all(|k| defined.get(&Reg::S(low + k)) == Some(&SELECTED[usize::from(k)]))
}

impl Lowering<'_, '_> {
    /// This invocation's EXEC bit is still the launch constant. Mesh lowering
    /// admits a path only while all 64 lanes of its guest wave execute it.
    fn full_mesh_wave(&mut self, block: usize) -> bool {
        let exec = self.body.read(Reg::ExecLo, block);
        self.known(exec) == Some(1)
    }

    /// Whether a completed VGPR write left the same word in every lane of the
    /// guest wave. `defined` still describes the operands before the write.
    pub(super) fn mesh_uniform_write(&mut self, block: usize, ins: &Insn, defined: &BTreeMap<Reg, Defined>) -> bool {
        let uniform = |op: &Opnd| match op {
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
        };
        matches!(ins.dst.as_slice(), [Opnd::Vgpr(_)])
            && uniform_alu_sources(ins).is_some_and(|mut sources| sources.all(uniform))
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
        let bit = match (m, ins.src.as_slice()) {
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
                if inverted { self.bin(block, BinOp::Xor, scc, one) } else { scc }
            }
            ("s_and_b64" | "s_or_b64", [left, right]) => {
                let mask = |op: &Opnd| match *op {
                    Opnd::ExecLo => Some(None),
                    Opnd::Sgpr(n) if selected_pair(defined, n) => Some(Some(Reg::S(n))),
                    Opnd::Sgpr(_)
                    | Opnd::Vgpr(_)
                    | Opnd::Literal(_)
                    | Opnd::ConstF32(_)
                    | Opnd::ConstInt(_)
                    | Opnd::VccLo
                    | Opnd::VccHi
                    | Opnd::ExecHi
                    | Opnd::M0
                    | Opnd::Scc
                    | Opnd::Null
                    | Opnd::Raw(_)
                    | Opnd::Temp(_) => None,
                };
                let (Some(a), Some(b)) = (mask(left), mask(right)) else {
                    if [left, right].into_iter().any(|op| mask(op).is_some()) {
                        return Err(format!("direct: mesh wave mask {m} of {left:?} and {right:?} at {at:#x}"));
                    }
                    return Ok(false);
                };
                let one = self.dx.i32(1);
                let [a, b] = [a, b].map(|reg| reg.map_or(one, |reg| self.body.read(reg, block)));
                self.bin(block, if m == "s_or_b64" { BinOp::Or } else { BinOp::And }, a, b)
            }
            _ => return Ok(false),
        };
        if !self.full_mesh_wave(block) {
            return Err(format!("direct: mesh wave mask {m} needs a full guest wave at {at:#x}"));
        }
        match ins.dst.as_slice() {
            [Opnd::Sgpr(n @ 0..=104)] if n.is_multiple_of(2) => {
                self.body.write(Reg::S(*n), block, bit);
                defined.insert(Reg::S(*n), SELECTED[0]);
                defined.insert(Reg::S(n + 1), SELECTED[1]);
            }
            [Opnd::VccLo] => {
                self.body.write(Reg::VccLo, block, bit);
                defined.insert(Reg::VccLo, SELECTED[0]);
                defined.remove(&Reg::VccHi);
            }
            _ => return Err(format!("direct: mesh wave mask destination of {m} at {at:#x}")),
        }
        // The bitwise forms set SCC when any lane remains. The select keeps it.
        if m != "s_cselect_b64" {
            self.body.write(Reg::Scc, block, bit);
            defined.insert(Reg::Scc, Defined::Word);
        }
        Ok(true)
    }
}
