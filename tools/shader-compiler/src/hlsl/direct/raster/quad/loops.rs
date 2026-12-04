//! A single-entry pixel loop under full EXEC. Only the loop predicate needs
//! to agree across the wave. Each lane keeps its own accumulated VGPRs.
use super::*;

pub(in super::super) fn latches(code: &[Insn]) -> BTreeMap<usize, usize> {
    code.iter()
        .enumerate()
        .filter_map(|(i, ins)| {
            if ins.aux.imm >= 0 || !matches!(ins.mnemonic.as_str(), "s_cbranch_vccnz" | "s_cbranch_vccz") {
                return None;
            }
            let head = branch::target(code, ins).ok()?;
            (head < i).then_some((head, i))
        })
        .collect()
}

impl QuadExec {
    pub(in super::super) fn loop_header(
        &mut self,
        l: &mut Lowering,
        before: usize,
        latch: usize,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Option<usize> {
        if self.exec.lanes != Lanes::All {
            return None;
        }
        let body = &l.em.insns[l.current..latch];
        let and = if self.narrow { "s_and_b32" } else { "s_and_b64" };
        for (i, ins) in body.iter().enumerate() {
            let numeric = matches!(ins.dst.as_slice(), [Opnd::Vgpr(2..)]) && uniform_alu_sources(ins).is_some();
            let sample = ins.mnemonic == "image_sample"
                && ins.enc == Enc::Mimg
                && ins.raw[1] >> 31 == 0
                && matches!(ins.dst.as_slice(), [Opnd::Vgpr(2..)]);
            let compare = ins.mnemonic.starts_with("v_cmp_")
                && ins.mnemonic.ends_with("32")
                && matches!(ins.enc, Enc::Vopc | Enc::Vop3)
                && ins.dst == [Opnd::VccLo]
                && ins.aux.sdwa.is_none();
            let mask = ins.mnemonic == and && ins.dst == [Opnd::VccLo] && ins.src == [Opnd::ExecLo, Opnd::VccLo];
            if l.em.epilog_pack.contains_key(&(l.current + i))
                || !(numeric
                    || sample
                    || compare
                    || mask
                    || matches!(ins.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop"))
            {
                return None;
            }
        }
        // A header phi is uniform only when both its incoming values are
        // uniform. Remove a candidate if any update can introduce lane data,
        // then propagate the loss through its dependent registers.
        let mut uniform: BTreeSet<_> =
            self.broadcasts.keys().copied().filter(|&n| self.scalar_value(l, before, n).is_some()).collect();
        loop {
            let count = uniform.len();
            for ins in body {
                let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { continue };
                if ins.mnemonic == "v_nop" {
                    continue;
                }
                let stays_uniform = uniform_alu_sources(ins).is_some_and(|mut src| {
                    src.all(|op| match op {
                        Opnd::Vgpr(n) => uniform.contains(n),
                        Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => true,
                        Opnd::VccLo
                        | Opnd::VccHi
                        | Opnd::ExecLo
                        | Opnd::ExecHi
                        | Opnd::M0
                        | Opnd::Scc
                        | Opnd::Null
                        | Opnd::Raw(_)
                        | Opnd::Temp(_) => false,
                    })
                });
                if !stays_uniform {
                    for k in 0..crate::hlsl::heap_offsets::result_words(ins) {
                        uniform.remove(&dst.checked_add(u8::try_from(k).ok()?)?);
                    }
                }
            }
            if uniform.len() == count {
                break;
            }
        }
        let header = l.body.add_block();
        let zero = l.dx.i32(0);
        l.body.write(Reg::Guard, before, zero);
        l.body.push(before, Instruction::Branch(header.try_into().expect("loop header")), None);
        l.body.add_edge(before, header);
        l.body.write(Reg::ExecLo, header, self.exec.bit);
        self.broadcasts.clear();
        for n in uniform {
            let value = l.body.read(Reg::V(n), header);
            self.broadcasts.insert(n, (value, self.exec, value));
        }
        self.vcc = None;
        defined.remove(&Reg::VccLo);
        defined.remove(&Reg::VccHi);
        defined.remove(&Reg::Scc);
        Some(header)
    }

    pub(in super::super) fn loop_latch(
        &self,
        l: &mut Lowering,
        block: usize,
        header: usize,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Result<(usize, Value), String> {
        let nz = self.uniform_vcc(l, block, defined).ok_or("direct: pixel loop requires a uniform back edge")?;
        let zero = l.dx.i32(0);
        let sense = if l.em.insns[l.current].mnemonic == "s_cbranch_vccz" { Predicate::Eq } else { Predicate::Ne };
        let repeat = l.compare(block, sense, nz, zero);
        let rounds = l.body.read(Reg::Guard, block);
        let one = l.dx.i32(1);
        let rounds = l.bin(block, BinOp::Add, rounds, one);
        l.body.write(Reg::Guard, block, rounds);
        let cap = l.dx.i32(crate::loop_guard::cap(Stage::Pixel));
        let allowed = l.compare(block, Predicate::Ult, rounds, cap);
        let repeat = l.both(block, repeat, allowed);
        let exit = l.body.add_block();
        l.body.push(
            block,
            Instruction::CondBranch(
                repeat,
                header.try_into().expect("loop header"),
                exit.try_into().expect("loop exit"),
            ),
            None,
        );
        l.body.add_edge(block, header);
        l.body.add_edge(block, exit);
        l.body.seal(header);
        l.body.seal(exit);
        Ok((exit, repeat))
    }
}
