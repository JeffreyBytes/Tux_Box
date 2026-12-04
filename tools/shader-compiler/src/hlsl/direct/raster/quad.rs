//! Straight-line transitions between initial pixel coverage and complete quads.
//! Each saved mask carries this invocation’s bit. Its SGPRs cannot be read as ordinary integers.
use super::*;

mod guarded_kill;
pub(super) mod loops;
pub(super) use guarded_kill::GuardedKill;
mod region;
mod uniform_kill;
mod vcc_join;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lanes {
    Coverage,
    All,
    Selected,
    SelectedQuads,
    Survivors,
    SurvivorQuads,
    CoveredSurvivorQuads,
    PriorSurvivors,
    Removed,
    PriorQuads,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Mask {
    lanes: Lanes,
    bit: Value,
    // When present, zero means empty and one includes every still-live covered lane.
    // This condition is independent of wave width, coverage and helper placement.
    uniform: Option<Value>,
}

impl Mask {
    fn prior(&mut self) {
        self.lanes = match self.lanes {
            Lanes::Survivors => Lanes::PriorSurvivors,
            Lanes::SurvivorQuads => Lanes::PriorQuads,
            Lanes::CoveredSurvivorQuads => Lanes::Selected,
            Lanes::Coverage
            | Lanes::All
            | Lanes::Selected
            | Lanes::SelectedQuads
            | Lanes::PriorSurvivors
            | Lanes::Removed
            | Lanes::PriorQuads => self.lanes,
        };
    }

    fn expanded(self, l: &mut Lowering, block: usize) -> Self {
        let lanes = match self.lanes {
            // Every quad contributing a pixel has at least one covered lane.
            Lanes::Coverage => return Self { lanes: Lanes::All, bit: l.dx.i32(1), uniform: self.uniform },
            Lanes::Selected | Lanes::Removed => Lanes::SelectedQuads,
            Lanes::Survivors | Lanes::CoveredSurvivorQuads => Lanes::SurvivorQuads,
            Lanes::PriorSurvivors => Lanes::PriorQuads,
            Lanes::All | Lanes::SelectedQuads | Lanes::SurvivorQuads | Lanes::PriorQuads => return self,
        };
        let mut bit = self.bit;
        for axis in 0..3 {
            let neighbor = quad_read(l, block, self.bit, axis);
            bit = l.bin(block, BinOp::Or, bit, neighbor);
        }
        Self { lanes, bit, uniform: self.uniform }
    }

    /// Covering a set of lanes also covers every value defined for that set.
    /// Restoring a subset cannot expose uninitialized registers to new lanes.
    fn contains(self, other: Self) -> bool {
        self.bit == other.bit
            || self.lanes == Lanes::All
            || other.lanes == Lanes::Survivors
                && matches!(
                    self.lanes,
                    Lanes::Coverage
                        | Lanes::SurvivorQuads
                        | Lanes::CoveredSurvivorQuads
                        | Lanes::PriorSurvivors
                        | Lanes::PriorQuads
                )
            || other.lanes == Lanes::SurvivorQuads && self.lanes == Lanes::PriorQuads
            || other.lanes == Lanes::CoveredSurvivorQuads
                && matches!(self.lanes, Lanes::Coverage | Lanes::PriorQuads | Lanes::SurvivorQuads)
    }

    fn intersect(self, l: &mut Lowering, block: usize, other: Self) -> Self {
        if matches!((self.lanes, other.lanes), (Lanes::Removed, Lanes::Survivors) | (Lanes::Survivors, Lanes::Removed))
        {
            let zero = l.dx.i32(0);
            return Self { lanes: Lanes::Selected, bit: zero, uniform: Some(zero) };
        }
        if self.contains(other) {
            return other;
        }
        if other.contains(self) {
            return self;
        }
        let lanes = if self.lanes == Lanes::SelectedQuads && other.lanes == Lanes::SelectedQuads {
            Lanes::SelectedQuads
        } else if matches!(
            (self.lanes, other.lanes),
            (Lanes::Coverage, Lanes::SurvivorQuads) | (Lanes::SurvivorQuads, Lanes::Coverage)
        ) {
            Lanes::CoveredSurvivorQuads
        } else {
            Lanes::Selected
        };
        self.combine(l, block, other, BinOp::And, lanes)
    }

    fn combine(self, l: &mut Lowering, block: usize, other: Self, op: BinOp, lanes: Lanes) -> Self {
        let uniform = self.uniform.zip(other.uniform).map(|(a, b)| l.bin(block, op, a, b));
        Self { lanes, bit: l.bin(block, op, self.bit, other.bit), uniform }
    }
}

#[derive(Clone)]
pub(super) struct QuadExec {
    narrow: bool,
    killed: bool,
    exec: Mask,
    vcc: Option<Mask>,
    // An immediate scalar-only transition can reuse vector definitions from before CMPX.
    survivor_restore: Option<(usize, Mask)>,
    vcc_branches: bool,
    // Register version, lanes receiving the write, and the unmasked scalar.
    broadcasts: BTreeMap<u8, (Value, Mask, Value)>,
    saved: BTreeMap<u8, (u8, Mask)>,
    // Definitions valid in every lane before predicated writes began.
    all_lanes: BTreeMap<Reg, Defined>,
}

/// Every destination in a predicated arm retains its previous bits outside
/// that arm. An optional complementary arm covers the rest of the entry mask.
pub(super) struct Predicated {
    pub target: usize,
    pub skip: Option<super::resource_region::Skip>,
    pub alternate: Option<(usize, Option<super::resource_region::Skip>)>,
    entry: Mask,
    // Broadcasts on the incoming mask before the first arm writes any VGPR.
    incoming: Vec<(u8, Value, Mask, Value)>,
    pub(super) defined: BTreeMap<Reg, Defined>,
}

impl Predicated {
    /// A subset of live pixel coverage can issue memory side effects.
    pub(super) fn covered(&self) -> bool {
        matches!(self.entry.lanes, Lanes::Coverage | Lanes::Survivors)
    }
}

impl QuadExec {
    pub(super) fn new(l: &mut Lowering, initialized: &BTreeMap<Reg, Defined>) -> Option<Self> {
        let ex = l.em.ex;
        if ex.stage != Stage::Pixel
            || !l.em.insns.iter().any(|i| {
                matches!(i.mnemonic.as_str(), "s_wqm_b32" | "s_wqm_b64" | "image_store")
                    || i.src.contains(&Opnd::ExecLo)
                    || i.mnemonic.starts_with("s_cbranch_vcc")
                    || matches!(i.mnemonic.as_str(), "ds_swizzle_b32" | "v_readfirstlane_b32")
                    || i.mnemonic.starts_with("s_and_saveexec_")
                    || i.mnemonic.starts_with("v_cmpx_")
                    || i.enc == Enc::Vop3 && i.mnemonic.starts_with("v_cmp_")
            })
        {
            return None;
        }
        let i1 = l.dx.t.i1;
        let f = l.dx.op("dx.op.isHelperLane.i1", i1, &[], &[Attr::NoUnwind, Attr::ReadOnly]);
        let call = l.dx.call(f, 221, &[]);
        let helper = l.body.push(0, call, Some(i1));
        let one = l.dx.int(i1, 1);
        let covered = l.bin(0, BinOp::Xor, helper, one);
        let coverage = l.zext(0, covered);
        l.body.write(Reg::ExecLo, 0, coverage);
        Some(Self {
            narrow: crate::meta::pixel_wave32(&ex.fssm),
            killed: false,
            exec: Mask { lanes: Lanes::Coverage, bit: coverage, uniform: Some(l.dx.i32(1)) },
            vcc: None,
            survivor_restore: None,
            vcc_branches: l.em.insns.iter().any(|i| i.mnemonic.starts_with("s_cbranch_vcc")),
            broadcasts: BTreeMap::new(),
            saved: BTreeMap::new(),
            all_lanes: initialized.clone(),
        })
    }

    /// Before leaving full EXEC, every currently defined vector also belongs
    /// to the snapshot used when a later mask reactivates helper lanes.
    pub(super) fn remember_full_exec(&mut self, defined: &BTreeMap<Reg, Defined>) {
        if self.exec.lanes == Lanes::All {
            self.all_lanes.clone_from(defined);
        }
    }

    pub(super) fn merge(
        &mut self,
        l: &mut Lowering,
        skipped: &Self,
        written: &BTreeSet<Reg>,
        [taken, other, join]: [usize; 3],
        wave_uniform: bool,
    ) -> Result<(), String> {
        // A branch taken by the whole guest wave picks one uniform value
        // for everyone. A per-quad resource guard cannot establish that.
        let mut broadcasts = BTreeMap::new();
        if wave_uniform && self.exec == skipped.exec && self.killed == skipped.killed {
            for (&n, value) in &self.broadcasts {
                if skipped.broadcasts.get(&n) != Some(value)
                    && let Some(left) = self.scalar_value(l, taken, n)
                    && let Some(right) = skipped.scalar_value(l, other, n)
                {
                    let scalar = l.body.merge_value(join, l.dx.t.i32, [(taken, left), (other, right)]);
                    broadcasts.insert(n, (l.body.read(Reg::V(n), join), self.exec, scalar));
                }
            }
        }
        let mut phi = |a, b| l.body.merge_value(join, l.dx.t.i32, [(taken, a), (other, b)]);
        self.survivor_restore = None;
        if self.killed || skipped.killed {
            // In an arm which skipped all kills, coverage is still exactly the live
            // pixels and whole-quad mode includes precisely their helper quads.
            let live_kind = |mask: Mask, killed| match (mask.lanes, killed) {
                (Lanes::Coverage, false) => Lanes::Survivors,
                (Lanes::All, false) => Lanes::SurvivorQuads,
                (kind, _) => kind,
            };
            let mut join = |a: Mask, b: Mask| {
                if a == b {
                    return a;
                }
                let (first, second) = (live_kind(a, self.killed), live_kind(b, skipped.killed));
                let lanes = if first == second { first } else { Lanes::Selected };
                Mask { lanes, bit: phi(a.bit, b.bit), uniform: a.uniform.zip(b.uniform).map(|(x, y)| phi(x, y)) }
            };
            self.exec = join(self.exec, skipped.exec);
            self.saved.retain(|reg, (width, mask)| {
                let Some((other_width, other)) = skipped.saved.get(reg) else { return false };
                if width != other_width {
                    return false;
                }
                *mask = join(*mask, *other);
                true
            });
            self.vcc = self.vcc.zip(skipped.vcc).map(|(a, b)| join(a, b));
            self.killed |= skipped.killed;
        } else {
            if self.exec != skipped.exec {
                return Err("direct: conditional block changes the execution mask at its join".into());
            }
            self.saved.retain(|reg, mask| skipped.saved.get(reg) == Some(mask));
            if self.vcc != skipped.vcc {
                self.vcc = None;
            }
        }
        self.broadcasts.retain(|reg, value| skipped.broadcasts.get(reg) == Some(value));
        self.broadcasts.extend(broadcasts);
        branch::merge_defs(&mut self.all_lanes, &skipped.all_lanes, written, false);
        Ok(())
    }

    pub(super) fn predicated(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<Option<Predicated>, String> {
        let i = l.current;
        let [cmp, rest @ ..] = &l.em.insns[i..] else { return Ok(None) };
        let words = if self.narrow { 1 } else { 2 };
        let mov = if self.narrow { "s_mov_b32" } else { "s_mov_b64" };
        let andn = if self.narrow { "s_andn2_b32" } else { "s_andn2_b64" };
        let save = if self.narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" };
        let new_save = match (cmp.mnemonic.as_str(), cmp.dst.as_slice(), cmp.src.as_slice()) {
            (m, [Opnd::Sgpr(dst)], [src]) if m == save && *dst <= 105 && (self.narrow || dst % 2 == 0) => {
                let mask =
                    self.operand(l, block, src, words, defined).ok_or("direct: SAVEEXEC needs a mask operand")?;
                Some((*dst, mask))
            }
            _ if kill::supported_comparison(cmp) => None,
            _ => return Ok(None),
        };
        let saved = |op: &Opnd, end: usize| {
            let Opnd::Sgpr(n) = op else { return false };
            !rest[..end].iter().any(|ins| (0..words).any(|k| crate::rdna2::clobbers_scalar(ins, *n + k)))
                && new_save.map_or_else(|| self.saved.get(n) == Some(&(words, self.exec)), |(dst, _)| *n == dst)
        };
        let end_arm = |start: usize| {
            let code = &rest[start..];
            let skip = code.first().filter(|op| op.mnemonic == "s_cbranch_execz");
            let body = start + usize::from(skip.is_some());
            let (index, end) = rest.iter().enumerate().skip(body).find(|(at, op)| {
                if matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop") {
                    return false;
                }
                if resources::bit_atomic(op) {
                    // The memory instruction itself branches on the selected
                    // lane. An empty arm issues no atomics and changes no SGPR.
                    return false;
                }
                // Without EXECZ the wave always executes the comparison.
                // VCC then holds the predicate intersected with this arm.
                if skip.is_none()
                    && matches!(op.enc, Enc::Vopc | Enc::Vop3)
                    && op.dst == [Opnd::VccLo]
                    && op.mnemonic.starts_with("v_cmp_")
                    && op.mnemonic.ends_with("32")
                    && op.aux.sdwa.is_none()
                {
                    return false;
                }
                if skip.is_none()
                    && op.mnemonic == "s_mov_b32"
                    && matches!(op.dst.as_slice(), [Opnd::Sgpr(0..=105)])
                    && matches!(op.src.as_slice(), [Opnd::Literal(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_)])
                {
                    return false;
                }
                !matches!(op.dst.as_slice(), [Opnd::Vgpr(_)])
                    || !(matches!(op.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) || op.mnemonic == "ds_swizzle_b32")
                    || op.mnemonic.starts_with("v_interp")
                    || l.em.epilog_pack.contains_key(&(i + 1 + *at))
            })?;
            if skip.is_some_and(|op| op.aux.imm < 0 || op.pc() + 4 + op.aux.imm * 4 != end.pc()) {
                return None;
            }
            Some((index, end, skip.is_some()))
        };
        let arm = |start| {
            if let Some(length) = super::resource_region::end(l, i + 1 + start) {
                let end = start + length;
                Some((
                    end,
                    &rest[end],
                    Some(super::resource_region::Skip { at: i + 1 + start, end: i + 1 + end, quad: true }),
                ))
            } else {
                end_arm(start).map(|(end, restore, skip)| {
                    (
                        end,
                        restore,
                        skip.then_some(super::resource_region::Skip {
                            at: i + 1 + start,
                            end: i + 1 + end,
                            quad: false,
                        }),
                    )
                })
            }
        };
        let Some((index, first_end, skip)) = arm(0) else { return Ok(None) };
        let mut alternate = None;
        let (target, restore) = if first_end.mnemonic == andn
            && first_end.dst == [Opnd::ExecLo]
            && matches!(first_end.src.as_slice(), [a, Opnd::ExecLo] if saved(a, index))
        {
            let Some((end, restore, other_skip)) = arm(index + 1) else { return Ok(None) };
            alternate = Some((i + 1 + index, other_skip));
            (end, restore)
        } else {
            (index, first_end)
        };
        if restore.mnemonic != mov
            || restore.dst != [Opnd::ExecLo]
            || !matches!(restore.src.as_slice(), [a] if saved(a, target))
        {
            return Ok(None);
        }
        let mut incoming = Vec::new();
        if alternate.is_some() {
            for (&reg, &(version, lanes, scalar)) in &self.broadcasts {
                if lanes.contains(self.exec) && version == l.body.read(Reg::V(reg), block) {
                    incoming.push((reg, version, lanes, scalar));
                }
            }
        }
        let entry = self.exec;
        self.exec = if let Some((dst, mask)) = new_save {
            self.save_selection(l, block, dst, words, mask, defined)
        } else {
            Mask { lanes: Lanes::Selected, bit: kill::compare(l, block, cmp, defined)?, uniform: None }
        };
        l.body.write(Reg::ExecLo, block, self.exec.bit);
        let region = Predicated { target: i + 1 + target, skip, alternate, entry, incoming, defined: defined.clone() };
        Ok(Some(region))
    }

    /// Successive CMPX instructions narrow the same mask. With no memory or
    /// wave operations, empty-mask branches to the common restore can be
    /// represented by the predicated VGPR writes themselves.
    pub(super) fn selection_chain(
        &mut self,
        l: &mut Lowering,
        block: usize,
        defined: &mut BTreeMap<Reg, Defined>,
        packs: &mut HashMap<usize, [Value; 2]>,
        next_branch: Option<usize>,
    ) -> Result<Option<(usize, Value)>, String> {
        let code = &l.em.insns;
        let start = l.current;
        let Some(skip) = code.get(start + 1) else { return Ok(None) };
        if !kill::supported_comparison(&code[start]) || skip.mnemonic != "s_cbranch_execz" || skip.aux.imm <= 0 {
            return Ok(None);
        }
        let end = branch::target(code, skip)?;
        let width = if self.narrow { 1 } else { 2 };
        let mov = if self.narrow { "s_mov_b32" } else { "s_mov_b64" };
        let restore = &code[end];
        let [Opnd::Sgpr(saved)] = restore.src.as_slice() else { return Ok(None) };
        let body = &code[start..end];
        if restore.mnemonic != mov
            || restore.dst != [Opnd::ExecLo]
            || self.saved.get(saved) != Some(&(width, self.exec))
            || next_branch.is_some_and(|target| target <= end)
            || !body[1..].iter().any(kill::supported_comparison)
        {
            return Ok(None);
        }
        let mut scratch = BTreeSet::from([Reg::Scc, Reg::VccLo, Reg::VccHi]);
        for (at, ins) in body.iter().enumerate() {
            if (0..width).any(|k| crate::rdna2::clobbers_scalar(ins, saved + k)) {
                return Ok(None);
            }
            match (ins.mnemonic.as_str(), ins.dst.as_slice()) {
                ("s_cbranch_execz", [])
                    if at > 0 && kill::supported_comparison(&body[at - 1]) && branch::target(code, ins)? == end => {}
                (name, [Opnd::Sgpr(n)])
                    if (name == mov && ins.src == [Opnd::ExecLo]
                        || name.starts_with("v_cmp_") && name.ends_with("32") && ins.aux.sdwa.is_none())
                        && *n <= 106 - width
                        && (self.narrow || n.is_multiple_of(2)) =>
                {
                    scratch.extend((*n..*n + width).map(Reg::S));
                }
                (name, [Opnd::VccLo])
                    if name.starts_with("v_cmp_") && name.ends_with("32") && ins.aux.sdwa.is_none() => {}
                ("v_mov_b32" | "v_cndmask_b32", [Opnd::Vgpr(_)]) if ins.aux.sdwa.is_none() => {}
                _ if kill::supported_comparison(ins) => {}
                _ => return Ok(None),
            }
        }

        let entry = self.exec;
        let prior = defined.clone();
        for (at, ins) in body.iter().enumerate() {
            l.current = start + at;
            if kill::supported_comparison(ins) {
                let bit = kill::compare(l, block, ins, defined)?;
                self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
                self.vcc = None;
                defined.remove(&Reg::VccLo);
            } else if ins.mnemonic == mov {
                // These intermediate saves may be skipped by the whole wave.
                // Only the mask saved before the chain may serve its restore.
                let Opnd::Sgpr(n) = ins.dst[0] else { unreachable!() };
                self.clobber(n, width);
                for k in 0..width {
                    defined.remove(&Reg::S(n + k));
                }
            } else if ins.mnemonic != "s_cbranch_execz" && !self.instruction(l, block, ins, defined, packs)? {
                let dst = l.raster_alu(block, ins, defined)?;
                defined.insert(dst, Defined::Word);
            }
        }
        let selected = self.exec.bit;
        self.exec = entry;
        l.body.write(Reg::ExecLo, block, entry.bit);
        branch::merge_defs(defined, &prior, &BTreeSet::new(), false);
        self.forget_guard_writes(&scratch);
        defined.retain(|r, _| !scratch.contains(r));
        Ok(Some((end, selected)))
    }

    pub(super) fn covered(&self) -> bool {
        matches!(self.exec.lanes, Lanes::Coverage | Lanes::Survivors)
    }

    pub(super) fn quad_active(&self, l: &mut Lowering, block: usize) -> Value {
        let expanded = self.exec.expanded(l, block);
        let zero = l.dx.i32(0);
        l.compare(block, Predicate::Ne, expanded.bit, zero)
    }

    pub(super) fn complement(
        &mut self,
        l: &mut Lowering,
        block: usize,
        region: &mut Predicated,
        defined: &mut BTreeMap<Reg, Defined>,
    ) {
        // The other arm enters with the original definitions. At restore,
        // intersect its definitions with those from the completed first arm.
        std::mem::swap(defined, &mut region.defined);
        defined.remove(&Reg::Scc);
        region.defined.remove(&Reg::Scc);
        let one = l.dx.i32(1);
        let excluded = l.bin(block, BinOp::Xor, self.exec.bit, one);
        let bit = l.bin(block, BinOp::And, region.entry.bit, excluded);
        self.exec = Mask { lanes: Lanes::Selected, bit, uniform: None };
        // Each complementary lane retained the entry word even if the
        // selected lanes wrote a different value to the same VGPR.
        for &(reg, _, _, scalar) in &region.incoming {
            if self.scalar_value(l, block, reg).is_none() {
                let version = l.body.read(Reg::V(reg), block);
                self.broadcasts.insert(reg, (version, self.exec, scalar));
            }
        }
        l.body.write(Reg::ExecLo, block, bit);
    }

    pub(super) fn restore(
        &mut self,
        l: &mut Lowering,
        block: usize,
        region: Predicated,
        defined: &mut BTreeMap<Reg, Defined>,
    ) {
        self.exec = region.entry;
        l.body.write(Reg::ExecLo, block, self.exec.bit);
        for (reg, version, lanes, scalar) in region.incoming {
            if version == l.body.read(Reg::V(reg), block) {
                self.broadcasts.insert(reg, (version, lanes, scalar));
            }
        }
        branch::merge_defs(defined, &region.defined, &BTreeSet::new(), false);
    }

    /// Invalidate a saved pair if either of its words gets a new meaning.
    pub(super) fn clobber(&mut self, start: u8, words: u8) {
        self.saved.retain(|&low, (count, _)| low + *count <= start || start.saturating_add(words) <= low);
    }

    /// A quad that skipped the guard cannot use the previous value of a
    /// scalar mask written by a different quad of the same guest wave.
    pub(super) fn forget_guard_writes(&mut self, writes: &BTreeSet<Reg>) {
        for &reg in writes {
            if let Reg::S(n) = reg {
                self.clobber(n, 1);
            }
        }
        if writes.contains(&Reg::VccLo) {
            self.vcc = None;
        }
        self.all_lanes.retain(|reg, _| !writes.contains(reg));
    }

    fn operand(
        &self,
        l: &mut Lowering,
        block: usize,
        src: &Opnd,
        words: u8,
        initialized: &BTreeMap<Reg, Defined>,
    ) -> Option<Mask> {
        match *src {
            Opnd::ExecLo => Some(self.exec),
            Opnd::Sgpr(n) => self.saved.get(&n).filter(|(size, _)| *size == words).map(|(_, mask)| *mask),
            Opnd::VccLo if initialized.contains_key(&Reg::VccLo) => {
                let bit = l.body.read(Reg::VccLo, block);
                Some(self.vcc.filter(|m| m.bit == bit).unwrap_or(Mask { lanes: Lanes::Selected, bit, uniform: None }))
            }
            Opnd::Vgpr(_)
            | Opnd::VccLo
            | Opnd::VccHi
            | Opnd::ExecHi
            | Opnd::M0
            | Opnd::Scc
            | Opnd::Null
            | Opnd::ConstInt(_)
            | Opnd::ConstF32(_)
            | Opnd::Literal(_)
            | Opnd::Raw(_)
            | Opnd::Temp(_) => None,
        }
    }

    fn scalar_value(&self, l: &mut Lowering, block: usize, n: u8) -> Option<Value> {
        let &(version, lanes, scalar) = self.broadcasts.get(&n)?;
        (lanes.contains(self.exec) && version == l.body.read(Reg::V(n), block)).then_some(scalar)
    }

    /// Every invocation in a whole quad read the same SRV address. The VGPR
    /// then holds the loaded value even in helpers that later leave EXEC.
    pub(super) fn uniform_buffer_load(&mut self, l: &mut Lowering, block: usize, dst: u8, width: u8) {
        if self.exec.lanes == Lanes::All {
            for k in 0..width {
                let n = dst + k;
                let word = l.body.read(Reg::V(n), block);
                self.broadcasts.insert(n, (word, self.exec, word));
            }
        }
    }

    fn uniform_source(&self, l: &mut Lowering, block: usize, op: &Opnd) -> bool {
        match *op {
            Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_) => true,
            Opnd::Vgpr(n) => self.scalar_value(l, block, n).is_some(),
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

    /// Evaluate a lane-invariant expression from its scalar inputs. Preserve
    /// that value for a later first-lane read, including in helper invocations
    /// whose VGPR did not receive the masked result.
    pub(super) fn uniform_alu(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Result<Option<Reg>, String> {
        let [Opnd::Vgpr(dst)] = ins.dst.as_slice() else { return Ok(None) };
        let Some(src) = uniform_alu_sources(ins) else { return Ok(None) };
        if !src.clone().all(|op| self.uniform_source(l, block, op)) {
            return Ok(None);
        }
        let reg = Reg::V(*dst);
        let scalar = if self.exec.lanes == Lanes::All {
            l.raster_alu(block, ins, defined)?;
            l.body.read(reg, block)
        } else {
            let mut inputs = BTreeMap::new();
            for op in src {
                if let Opnd::Vgpr(n) = *op {
                    inputs.insert(
                        Reg::V(n),
                        (l.body.read(Reg::V(n), block), self.scalar_value(l, block, n).expect("uniform input")),
                    );
                }
            }
            let prior = l.body.read(reg, block);
            for (&input, &(_, scalar)) in &inputs {
                l.body.write(input, block, scalar);
            }
            l.body.write(Reg::ExecLo, block, l.dx.i32(1));
            l.raster_alu(block, ins, defined)?;
            let result = l.body.read(reg, block);
            for (input, (value, _)) in inputs {
                l.body.write(input, block, value);
            }
            l.body.write(reg, block, prior);
            l.body.write(Reg::ExecLo, block, self.exec.bit);
            l.write_vector(block, &ins.dst[0], result)?;
            result
        };
        self.broadcasts.insert(*dst, (l.body.read(reg, block), self.exec, scalar));
        Ok(Some(reg))
    }

    pub(super) fn uniform_vcc(
        &self,
        l: &mut Lowering,
        block: usize,
        defined: &BTreeMap<Reg, Defined>,
    ) -> Option<Value> {
        self.operand(l, block, &Opnd::VccLo, if self.narrow { 1 } else { 2 }, defined)?.uniform
    }

    /// A quad inside an EXECZ guard has at least one selected lane. Reading
    /// its broadcast value is valid there even when other quads skipped it.
    pub(super) fn first_lane(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        initialized: &mut BTreeMap<Reg, Defined>,
        guarded: bool,
    ) -> Result<bool, String> {
        if ins.mnemonic == "v_readfirstlane_b32"
            && ins.aux.sdwa.is_none()
            && let ([Opnd::Sgpr(dst)], [Opnd::Vgpr(src)]) = (ins.dst.as_slice(), ins.src.as_slice())
        {
            if !guarded
                && !matches!(self.exec.lanes, Lanes::All | Lanes::Coverage | Lanes::Survivors | Lanes::SurvivorQuads)
            {
                return Err("direct: first lane needs nonempty pixel coverage".into());
            }
            l.check_raster_operand(&Opnd::Vgpr(*src), initialized)?;
            let scalar = self.scalar_value(l, block, *src).ok_or_else(|| {
                format!("direct: first lane needs a uniform pixel value in v{src} at {:#x}", ins.offset)
            })?;
            self.clobber(*dst, 1);
            l.body.write(Reg::S(*dst), block, scalar);
            initialized.insert(Reg::S(*dst), Defined::Word);
            return Ok(true);
        }
        Ok(false)
    }

    pub(super) fn instruction(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        initialized: &mut BTreeMap<Reg, Defined>,
        packed_sources: &mut HashMap<usize, [Value; 2]>,
    ) -> Result<bool, String> {
        let m = ins.mnemonic.as_str();
        let narrow_op = m.ends_with("_b32");
        let words = if narrow_op { 1 } else { 2 };
        let ([dst], src) = (ins.dst.as_slice(), ins.src.as_slice()) else { return Ok(false) };
        if ins.enc == Enc::Vop1
            && ins.op == 1
            && ins.aux.sdwa.is_none()
            && let (
                [Opnd::Vgpr(n)],
                [source @ (Opnd::Sgpr(_) | Opnd::ConstInt(_) | Opnd::ConstF32(_) | Opnd::Literal(_))],
            ) = (ins.dst.as_slice(), src)
        {
            l.check_raster_operand(source, initialized)?;
            let value = l.read(block, source)?;
            l.write_vector(block, dst, value)?;
            self.broadcasts.insert(*n, (l.body.read(Reg::V(*n), block), self.exec, value));
            initialized.insert(Reg::V(*n), Defined::Word);
            return Ok(true);
        }
        if matches!(ins.enc, Enc::Vop3 | Enc::Vopc)
            && m.starts_with("v_cmp_")
            && m.ends_with("32")
            && ins.aux.sdwa.is_none()
            && matches!(dst, Opnd::Sgpr(_) | Opnd::VccLo)
        {
            let width = if self.narrow { 1 } else { 2 };
            let high = if let Opnd::Sgpr(n) = *dst {
                if n > 105 || width == 2 && n % 2 != 0 {
                    return Err("direct: invalid compare mask register".into());
                }
                self.narrow.then(|| l.body.read(Reg::S(n + 1), block))
            } else {
                None
            };
            for source in &src[..2] {
                l.check_raster_operand(source, initialized)?;
            }
            let uniform_inputs = src[..2].iter().all(|op| self.uniform_source(l, block, op));
            l.instruction(l.current, block)?;
            let bit = l.body.read(l.reg(dst)?, block);
            let uniform = if !uniform_inputs || self.exec.uniform.is_none() || !self.vcc_branches {
                None
            } else if self.exec.lanes == Lanes::All {
                Some(bit)
            } else {
                // Every covered lane agrees. Voting removes helper-lane differences
                // without depending on the guest and host having equal wave sizes.
                let zero = l.dx.i32(0);
                let active = l.compare(block, Predicate::Ne, bit, zero);
                let any = l.wave_any_true_value(block, active);
                Some(l.zext(block, any))
            };
            let mask = Mask { lanes: Lanes::Selected, bit, uniform };
            if let Opnd::Sgpr(n) = *dst {
                if let Some(high) = high {
                    l.body.write(Reg::S(n + 1), block, high);
                }
                self.clobber(n, width);
                self.saved.insert(n, (width, mask));
                for r in n..n + width {
                    initialized.remove(&Reg::S(r));
                }
            } else {
                self.vcc = Some(mask);
                initialized.insert(Reg::VccLo, Defined::Word);
            }
            return Ok(true);
        }
        if m == "v_cndmask_b32"
            && ins.enc == Enc::Vop3
            && let [a, b, condition @ Opnd::Sgpr(_)] = src
        {
            let width = if self.narrow { 1 } else { 2 };
            let pred =
                self.operand(l, block, condition, width, initialized).ok_or("direct: undefined raster predicate")?;
            for source in [a, b] {
                l.check_raster_operand(source, initialized)?;
            }
            l.body.write(l.reg(condition)?, block, pred.bit);
            l.instruction(l.current, block)?;
            initialized.insert(l.reg(dst)?, Defined::Word);
            return Ok(true);
        }
        if *dst == Opnd::VccLo
            && !matches!(
                m,
                "s_mov_b32"
                    | "s_mov_b64"
                    | "s_and_b32"
                    | "s_and_b64"
                    | "s_or_b32"
                    | "s_or_b64"
                    | "s_xor_b32"
                    | "s_xor_b64"
                    | "s_andn2_b32"
                    | "s_andn2_b64"
            )
        {
            return Ok(false);
        }
        if !matches!(dst, Opnd::ExecLo | Opnd::Sgpr(_) | Opnd::VccLo) {
            return Ok(false);
        }
        let operand = |l: &mut Lowering, src| self.operand(l, block, src, words, initialized);
        let mask = match (m, src) {
            ("s_mov_b32" | "s_mov_b64", [a]) => operand(l, a),
            ("s_cselect_b32" | "s_cselect_b64", [a, b]) if matches!(dst, Opnd::Sgpr(_)) => {
                // A scalar zero supplies an empty mask when the other arm is a mask.
                let zero = l.dx.i32(0);
                let empty = Mask { lanes: Lanes::Selected, bit: zero, uniform: Some(zero) };
                let arms = match (operand(l, a), operand(l, b)) {
                    (Some(a), Some(b)) => Some((a, b)),
                    (Some(a), None) if *b == Opnd::ConstInt(0) => Some((a, empty)),
                    (None, Some(b)) if *a == Opnd::ConstInt(0) => Some((empty, b)),
                    _ => None,
                };
                arms.map(|(a, b)| {
                    let scc = l.body.read(Reg::Scc, block);
                    let zero = l.dx.i32(0);
                    let flag = l.compare(block, Predicate::Ne, scc, zero);
                    let bit = l.select(block, flag, a.bit, b.bit);
                    let uniform = if a.uniform == Some(a.bit) && b.uniform == Some(b.bit) {
                        Some(bit)
                    } else {
                        a.uniform.zip(b.uniform).map(|(x, y)| l.select(block, flag, x, y))
                    };
                    Mask { lanes: Lanes::Selected, bit, uniform }
                })
            }
            ("s_wqm_b32" | "s_wqm_b64", [a]) => operand(l, a).map(|mask| mask.expanded(l, block)),
            ("s_and_b32" | "s_and_b64", [a, b]) => {
                operand(l, a).zip(operand(l, b)).map(|(a, b)| a.intersect(l, block, b))
            }
            ("s_andn2_b32" | "s_andn2_b64", [a, b]) => {
                operand(l, a).zip(operand(l, b)).map(|(a, b)| {
                    let one = l.dx.i32(1);
                    if b.bit == l.dx.i32(0) {
                        return a;
                    }
                    let inverted = l.bin(block, BinOp::Xor, b.bit, one);
                    let bit = l.bin(block, BinOp::And, a.bit, inverted);
                    // If B has a single value even on helpers, negation preserves
                    // that agreement. Otherwise B may contain all covered lanes
                    // and still omit a helper selected by A.
                    let uniform = if a.bit == b.bit {
                        Some(l.dx.i32(0))
                    } else if b.uniform == Some(b.bit) {
                        a.uniform.map(|v| l.bin(block, BinOp::And, v, inverted))
                    } else if a.lanes == Lanes::Coverage && !self.killed || a.lanes == Lanes::Survivors {
                        a.uniform.zip(b.uniform).map(|(x, y)| {
                            let excluded = l.bin(block, BinOp::Xor, y, one);
                            l.bin(block, BinOp::And, x, excluded)
                        })
                    } else {
                        None
                    };
                    Mask { lanes: Lanes::Selected, bit, uniform }
                })
            }
            ("s_xor_b32" | "s_xor_b64", [mask, Opnd::ConstInt(-1)] | [Opnd::ConstInt(-1), mask]) => {
                operand(l, mask).map(|mask| {
                    let one = l.dx.i32(1);
                    // A complement may include helpers or otherwise inactive lanes.
                    // An all-covered input therefore cannot prove its complement empty.
                    Mask { lanes: Lanes::Selected, bit: l.bin(block, BinOp::Xor, mask.bit, one), uniform: None }
                })
            }
            ("s_xor_b32" | "s_xor_b64", [a, b]) => {
                operand(l, a).zip(operand(l, b)).map(|(a, b)| {
                    let bit = l.bin(block, BinOp::Xor, a.bit, b.bit);
                    // Equal covered bits can still differ in helpers. A
                    // wave-wide branch needs agreement for the whole mask.
                    let uniform = (a.uniform == Some(a.bit) && b.uniform == Some(b.bit)).then_some(bit);
                    Mask { lanes: Lanes::Selected, bit, uniform }
                })
            }
            ("s_or_b32" | "s_or_b64", [a, b]) => {
                operand(l, a).zip(operand(l, b)).map(|(a, b)| a.combine(l, block, b, BinOp::Or, Lanes::Selected))
            }
            _ => None,
        };
        let Some(mask) = mask else {
            if let Opnd::Sgpr(n) = *dst {
                // Only ordinary single-word scalar writes pass raster_alu.
                self.clobber(n, 1);
                return Ok(false);
            }
            return Err("direct: unsupported raster EXEC transition or clobbered saved mask".into());
        };
        if narrow_op && !self.narrow {
            return Err("direct: partial wave mask in a wide pixel shader".into());
        }
        if *dst == Opnd::VccLo {
            self.vcc = Some(mask);
            l.body.write(Reg::VccLo, block, mask.bit);
            initialized.insert(Reg::VccLo, Defined::Word);
            return Ok(true);
        }
        if let Opnd::Sgpr(n) = *dst {
            if n > 105 || words == 2 && n % 2 != 0 {
                return Err("direct: invalid pixel mask register".into());
            }
            self.clobber(n, words);
            self.saved.insert(n, (words, mask));
            for r in n..n + words {
                initialized.remove(&Reg::S(r));
            }
            return Ok(true);
        }
        // A scalar condition-code consumer needs a wave-wide test; raster_alu refuses it.
        let and = matches!(m, "s_and_b32" | "s_and_b64");
        let intersection = and && src.contains(&Opnd::ExecLo);
        let prior = self.survivor_restore.take().filter(|&(at, _)| at == l.current);
        let pre_kill_vectors = prior.is_some_and(|(_, entry)| {
            entry.contains(mask)
                || and
                    && src.iter().any(|op| {
                        self.operand(l, block, op, words, initialized).is_some_and(|part| entry.contains(part))
                    })
        });
        if mask.bit == l.dx.i32(0)
            && let Some((_, entry)) = prior
        {
            // A zero EXEC interval cannot change any VGPR through a vector
            // ALU instruction. Carry its validity to the next mask assignment.
            self.survivor_restore =
                l.em.insns
                    .iter()
                    .enumerate()
                    .skip(l.current + 1)
                    .find(|(_, op)| {
                        !(matches!(op.dst.as_slice(), [Opnd::Vgpr(_)]) && uniform_alu_sources(op).is_some()
                            || matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop")
                            || op.mnemonic == "s_mov_b32" && matches!(op.dst.as_slice(), [Opnd::Sgpr(_)]))
                    })
                    .and_then(|(at, op)| (op.dst == [Opnd::ExecLo]).then_some((at, entry)));
        }
        if self.exec.lanes == Lanes::All {
            self.all_lanes.clone_from(initialized);
        } else if !self.exec.contains(mask) && !intersection {
            initialized.retain(|r, value| {
                // A comparison writes VCC as a complete mask, including
                // zero bits for its inactive lanes. Changing EXEC preserves it.
                if !matches!(r, Reg::V(_)) || pre_kill_vectors {
                    return true;
                }
                let Some(prior) = self.all_lanes.get(r) else { return false };
                if *prior == Defined::LowHalf {
                    *value = Defined::LowHalf;
                }
                true
            });
            // The channel values of an epilogue pack may be undefined in the newly enabled lanes.
            packed_sources.clear();
        }
        self.exec = mask;
        l.body.write(Reg::ExecLo, block, mask.bit);
        Ok(true)
    }

    /// Only the original, covered lanes may enter the recognized conditional export.
    pub(super) fn saved_coverage(&self, src: Opnd, words: u8) -> bool {
        let Opnd::Sgpr(reg) = src else { return false };
        self.exec.lanes == Lanes::Coverage
            && self.saved.get(&reg).is_some_and(|(n, mask)| *n == words && mask.bit == self.exec.bit)
    }

    fn save_selection(
        &mut self,
        l: &mut Lowering,
        block: usize,
        dst: u8,
        words: u8,
        mask: Mask,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Mask {
        // Read the mask before saving EXEC, including when the SGPRs overlap.
        self.clobber(dst, words);
        self.saved.insert(dst, (words, self.exec));
        for reg in dst..dst + words {
            defined.remove(&Reg::S(reg));
        }
        self.exec.intersect(l, block, mask)
    }

    pub(super) fn select_kill(
        &mut self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<Value, String> {
        let words = if self.narrow { 1 } else { 2 };
        if ins.mnemonic == if self.narrow { "s_and_saveexec_b32" } else { "s_and_saveexec_b64" }
            && let ([Opnd::Sgpr(dst @ 0..=105)], [src]) = (ins.dst.as_slice(), ins.src.as_slice())
            && (self.narrow || dst % 2 == 0)
        {
            let mask = self.operand(l, block, src, words, defined).ok_or("direct: kill needs a defined saved mask")?;
            return Ok(self.save_selection(l, block, *dst, words, mask, defined).bit);
        }
        kill::compare(l, block, ins, defined)
    }

    pub(super) fn survivor_guard(
        &mut self,
        l: &mut Lowering,
        block: usize,
        reg: u8,
        words: u8,
        selected: Value,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(Value, Value), String> {
        let Some(&(width, entry)) = self.saved.get(&reg) else { return Err("direct: missing saved coverage".into()) };
        let expected = if self.killed { Lanes::Survivors } else { Lanes::Coverage };
        if width != words
            || entry.lanes != expected
            || !matches!(
                self.exec.lanes,
                Lanes::All
                    | Lanes::Coverage
                    | Lanes::Survivors
                    | Lanes::SurvivorQuads
                    | Lanes::PriorSurvivors
                    | Lanes::PriorQuads
            )
        {
            return Err("direct: pixel kill requires the saved entry mask".into());
        }
        self.remember_full_exec(defined);
        let one = l.dx.i32(1);
        let zero = l.dx.i32(0);
        let keep = l.bin(block, BinOp::Xor, selected, one);
        let keep = l.bin(block, BinOp::And, entry.bit, keep);
        let killed = l.bin(block, BinOp::And, entry.bit, selected);
        let killed = l.compare(block, Predicate::Ne, killed, zero);
        let alive = l.compare(block, Predicate::Ne, keep, zero);
        // An alias of the former live mask can still enable helpers, but it no
        // longer identifies exactly the pixels allowed to export.
        if self.killed {
            for (_, saved) in self.saved.values_mut() {
                saved.prior();
            }
            for (_, lanes, _) in self.broadcasts.values_mut() {
                lanes.prior();
            }
            if let Some(vcc) = &mut self.vcc {
                vcc.prior();
            }
        }
        // CMPX and the all-dead branch do not write VGPRs. A following
        // scalar mask expansion also leaves every pre-kill VGPR untouched.
        // Preserve these definitions only at the first EXEC assignment and
        // only if it enables a subset of the lanes that held them.
        let mut before = self.exec;
        if self.killed {
            before.prior();
        }
        self.survivor_restore =
            l.em.insns
                .iter()
                .enumerate()
                .skip(l.current + 3)
                .find(|(_, op)| {
                    !(matches!(op.mnemonic.as_str(), "s_waitcnt" | "s_nop" | "v_nop")
                        || matches!(op.mnemonic.as_str(), "s_wqm_b32" | "s_wqm_b64")
                            && matches!(op.dst.as_slice(), [Opnd::Sgpr(_)]))
                })
                .and_then(|(at, op)| {
                    (op.dst == [Opnd::ExecLo]
                        && matches!(op.mnemonic.as_str(), "s_and_b32" | "s_and_b64" | "s_mov_b32" | "s_mov_b64"))
                    .then_some((at, before))
                });
        l.body.write(Reg::ExecLo, block, selected);
        // Whatever CMPX selected is disjoint from the new surviving coverage.
        // Selected helpers may still be needed by a neighboring survivor.
        self.exec = Mask { lanes: Lanes::Removed, bit: selected, uniform: None };
        self.clobber(reg, words);
        // The caller branches on waveAny(keep). Only its nonempty edge
        // continues, so a later wave test of a scalar predicate masked by these
        // lanes (or their expanded quads) can observe that predicate exactly.
        self.saved.insert(reg, (words, Mask { lanes: Lanes::Survivors, bit: keep, uniform: Some(one) }));
        for k in 0..words {
            defined.remove(&Reg::S(reg + k));
        }
        self.killed = true;
        Ok((killed, l.wave_any_true_value(block, alive)))
    }

    pub(super) fn coverage(&self) -> Value {
        self.exec.bit
    }

    pub(super) fn nonempty(&self) -> bool {
        matches!(self.exec.lanes, Lanes::All | Lanes::Coverage | Lanes::Survivors | Lanes::SurvivorQuads)
    }

    pub(super) fn can_export(&self) -> bool {
        if self.killed {
            self.exec.lanes == Lanes::Survivors
        } else {
            matches!(self.exec.lanes, Lanes::Coverage | Lanes::All)
        }
    }

    /// FI=1, all rows and banks enabled. Every lane issues the quad read in
    /// the same straight-line DXIL block, including uncovered neighbors.
    pub(super) fn exchange(
        &self,
        l: &mut Lowering,
        block: usize,
        ins: &Insn,
        initialized: &mut BTreeMap<Reg, Defined>,
    ) -> Result<(), String> {
        let whole =
            matches!(self.exec.lanes, Lanes::All | Lanes::SelectedQuads | Lanes::SurvivorQuads | Lanes::PriorQuads);
        if !whole && ins.mnemonic != "ds_swizzle_b32" {
            return Err("direct: raster DPP exchange needs a whole quad".into());
        }
        l.check_raster_operand(&ins.src[0], initialized)?;
        let src = l.read(block, &ins.src[0])?;
        let value = if ins.mnemonic == "ds_swizzle_b32" {
            let pattern = ins.raw[0] & 255;
            let lane = pattern & 3;
            if ins.raw[0] & 0xffff_ff00 != 0xd8d4_8000 || ins.raw[1] & 0x00ff_ff00 != 0 || pattern != lane * 0x55 {
                return Err("direct: raster DS swizzle needs a quad broadcast".into());
            }
            let i32 = l.dx.t.i32;
            let f = l.dx.op("dx.op.quadReadLaneAt.i32", i32, &[i32, i32], &[Attr::NoUnwind]);
            let lane = l.dx.i32(lane);
            // A disabled DS source contributes zero. The destination write below
            // is independently gated by its own EXEC bit.
            let value = if whole {
                src
            } else {
                let active = l.active(block);
                let zero = l.dx.i32(0);
                l.select(block, active, src, zero)
            };
            let read = l.dx.call(f, 122, &[value, lane]);
            l.dx.uses_wave_ops();
            l.body.push(block, read, Some(i32))
        } else if crate::hlsl::pixel_quad::straight_axis_move(ins) {
            quad_read(l, block, src, i64::from(ins.aux.imm == 0x4e))
        } else {
            return Err("direct: raster DPP exchange needs an unmasked FI=1 axis move".into());
        };
        let dest = l.reg(&ins.dst[0])?;
        l.write_vector(block, &ins.dst[0], value)?;
        initialized.insert(dest, Defined::Word);
        Ok(())
    }
}

fn quad_read(l: &mut Lowering, block: usize, src: Value, axis: i64) -> Value {
    let (i32, i8) = (l.dx.t.i32, l.dx.t.i8);
    let f = l.dx.op("dx.op.quadOp.i32", i32, &[i32, i8], &[Attr::NoUnwind]);
    let axis = l.dx.int(i8, axis);
    let call = l.dx.call(f, 123, &[src, axis]);
    l.dx.uses_wave_ops();
    l.body.push(block, call, Some(i32))
}
