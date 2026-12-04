//! Texture sizes read out of a descriptor.
//!
//! A console program can take a texture's size from the descriptor it loaded
//! instead of asking for it. The image descriptor keeps the width less one in
//! bits 30-31 of word 1 and 0-11 of word 2, the height less one from bit 14 of
//! word 2, and the view's first mip level in bits 12-15 of word 3
//! (`SQ_IMG_RSRC_WORD1..3` in Mesa's `gfx10-rsrc.json`: WIDTH_LO, WIDTH_HI,
//! HEIGHT, BASE_LEVEL). Compiled code computes `(field + 1) >> level`. It
//! takes each field as 16 bits, two more than Mesa names; a size the host
//! can report (at most 16384) leaves those two zero either way.
//!
//! The host descriptor has no words, and a shader can only ask for the size
//! of the view's first mip. So the load fills these fields with that size and
//! level 0, which gives the same `(field + 1) >> level` wherever the console's
//! shift leaves at least one texel. That is exact only for this computation,
//! so the fields are followed from the descriptor to the shift, and a program
//! that does anything else with them is refused.
//!
//! A buffer descriptor keeps its record count in word 2 (`SQ_BUF_RSRC_WORD2`),
//! which is what `GetDimensions` returned to the program's source: bytes for
//! a raw buffer, elements otherwise. The count is the whole word, so the load
//! fills it and every later use is right. A structured buffer is counted only
//! when the translation declares its element with the stride the program's
//! records give, since a host may divide the view's size by that element.
use super::operand_fields::{constant_before, memory, run_start, unused_field};
use super::*;
use crate::rdna2::clobbers_scalar;

/// A value on the way from a descriptor to its texture's size. `u32` is the
/// descriptor (`table << 24 | offset`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SizePart {
    /// Bits 30-31 of word 1, shifted down.
    WidthLow(u32),
    /// Word 2 shifted up by two.
    WidthHigh(u32),
    /// The two together, with the height above bit 13.
    WidthAndMore(u32),
    WidthLessOne(u32),
    Width(u32),
    HeightLessOne(u32),
    Height(u32),
    Level(u32),
    /// Some size value on one path and not on another.
    Lost,
}

/// Dataflow key of the size fact of an SGPR, beside the descriptor facts.
pub(super) const KEY: u16 = 3000;

/// Size facts of a heap descriptor: high byte 0xFF, low byte the load's first SGPR.
const HEAP_SIZE: u32 = 0xFF00_0000;

fn constant(insns: &[Insn], at: usize, operand: Option<&Opnd>) -> Option<u32> {
    match operand {
        Some(Opnd::ConstInt(value)) => Some(crate::rdna2::low_word(*value)),
        Some(Opnd::Literal(value)) => Some(*value),
        Some(Opnd::Sgpr(register)) => constant_before(insns, at, *register),
        _ => None,
    }
}

/// The mask that leaves the width less one: 14 bits as Mesa names the field,
/// or the 16 the console's compiler takes (the height is extracted as 16 too).
fn width_mask(mask: Option<u32>) -> bool {
    matches!(mask, Some(0x3fff | 0xffff))
}

impl<'a> Emitter<'a> {
    /// Follow size values through one instruction. Runs before the instruction's
    /// own descriptor transfer, which never touches these keys.
    pub(super) fn step_texture_size(
        &mut self,
        insns: &[Insn],
        at: usize,
        sym: &mut HashMap<u16, Sym>,
    ) -> Result<(), String> {
        let ins = &insns[at];
        if ins.mnemonic == "v_nop" {
            return Ok(());
        }
        let part = |sym: &HashMap<u16, Sym>, operand: Option<&Opnd>| match operand {
            Some(Opnd::Sgpr(register)) => match sym.get(&(KEY + u16::from(*register))) {
                Some(Sym::Size(part)) => Some(*part),
                _ => None,
            },
            _ => None,
        };
        let word = |sym: &HashMap<u16, Sym>, operand: Option<&Opnd>| match operand {
            Some(Opnd::Sgpr(register)) => match sym.get(&u16::from(*register)) {
                Some(Sym::Desc { table, off, k }) => Some(((u32::from(*table) << 24) | off, *k)),
                Some(Sym::HeapWord(k, _)) => {
                    register.checked_sub(*k).map(|base| (HEAP_SIZE | u32::from(base), u32::from(*k)))
                }
                _ => None,
            },
            _ => None,
        };
        let (a, b) = (ins.src.first(), ins.src.get(1));
        let scalar = ins.dst.len() == 1 && matches!(ins.dst.first(), Some(Opnd::Sgpr(_)));
        let result = match ins.mnemonic.as_str() {
            _ if !scalar => None,
            "s_mov_b32" => part(sym, a),
            "s_lshr_b32" => match (word(sym, a), part(sym, a), part(sym, b)) {
                (Some((id, 1)), _, _) if constant(insns, at, b) == Some(30) => Some(SizePart::WidthLow(id)),
                // The size at the view's first mip: an ordinary number from here on.
                (_, Some(SizePart::Width(id) | SizePart::Height(id)), Some(SizePart::Level(level))) if id == level => {
                    self.clear_size(ins, sym);
                    return Ok(());
                }
                _ => None,
            },
            "s_lshl_b32" => match word(sym, a) {
                Some((id, 2)) if constant(insns, at, b) == Some(2) => Some(SizePart::WidthHigh(id)),
                _ => None,
            },
            "s_bfe_u32" => match (word(sym, a), constant(insns, at, b)) {
                (Some((id, 2)), Some(0x10000e)) => Some(SizePart::HeightLessOne(id)),
                (Some((id, 3)), Some(0x4000c)) => Some(SizePart::Level(id)),
                _ => None,
            },
            "s_or_b32" => match (part(sym, a), part(sym, b)) {
                (Some(SizePart::WidthLow(low)), Some(SizePart::WidthHigh(high)))
                | (Some(SizePart::WidthHigh(high)), Some(SizePart::WidthLow(low)))
                    if low == high =>
                {
                    Some(SizePart::WidthAndMore(low))
                }
                _ => None,
            },
            "s_and_b32" => match (part(sym, a), part(sym, b)) {
                (Some(SizePart::WidthAndMore(id)), None) if width_mask(constant(insns, at, b)) => {
                    Some(SizePart::WidthLessOne(id))
                }
                (None, Some(SizePart::WidthAndMore(id))) if width_mask(constant(insns, at, a)) => {
                    Some(SizePart::WidthLessOne(id))
                }
                _ => None,
            },
            "s_add_i32" | "s_add_u32" => {
                let (value, one) = match (part(sym, a), part(sym, b)) {
                    (Some(value), None) => (Some(value), constant(insns, at, b)),
                    (None, Some(value)) => (Some(value), constant(insns, at, a)),
                    _ => (None, None),
                };
                match (value, one) {
                    (Some(SizePart::WidthLessOne(id)), Some(1)) => Some(SizePart::Width(id)),
                    (Some(SizePart::HeightLessOne(id)), Some(1)) => Some(SizePart::Height(id)),
                    _ => None,
                }
            }
            _ => None,
        };
        if result.is_none() {
            // Any other read of a size value is not the computation described above.
            for (index, source) in ins.src.iter().enumerate() {
                let Opnd::Sgpr(register) = *source else { continue };
                if unused_field(ins, index, register) {
                    continue;
                }
                if let Some(part) = part(sym, Some(source)) {
                    let heap = match part {
                        SizePart::Lost => false,
                        SizePart::WidthLow(id)
                        | SizePart::WidthHigh(id)
                        | SizePart::WidthAndMore(id)
                        | SizePart::WidthLessOne(id)
                        | SizePart::Width(id)
                        | SizePart::HeightLessOne(id)
                        | SizePart::Height(id)
                        | SizePart::Level(id) => id & 0xff00_0000 == HEAP_SIZE,
                    };
                    if !heap {
                        return Err(format!(
                            "texture size field from a descriptor used outside its size computation at {:#x}",
                            ins.offset
                        ));
                    }
                }
            }
        }
        self.clear_size(ins, sym);
        if let (Some(part), Some(Opnd::Sgpr(register))) = (result, ins.dst.first()) {
            if let SizePart::WidthLow(id) | SizePart::WidthHigh(id) | SizePart::HeightLessOne(id) | SizePart::Level(id) =
                part
                && ins.mnemonic != "s_mov_b32"
            {
                self.size_reads.insert(id);
            }
            sym.insert(KEY + u16::from(*register), Sym::Size(part));
        }
        Ok(())
    }

    /// Forget the size fact of every scalar register the instruction writes. A
    /// compare's mask is one register where the emitter writes it as one.
    fn clear_size(&self, ins: &Insn, sym: &mut HashMap<u16, Sym>) {
        let one_word = self.one_word_vector_mask();
        let clobbers = |register: u8| {
            if one_word && ins.mnemonic.starts_with("v_cmp_") {
                ins.dst == [Opnd::Sgpr(register)]
            } else if one_word
                && ins.enc == Enc::Vop3
                && (ins.mnemonic.contains("_co_")
                    || matches!(
                        ins.mnemonic.as_str(),
                        "v_mad_u64_u32" | "v_mad_i64_i32" | "v_div_scale_f32" | "v_div_scale_f64"
                    ))
            {
                // A VOP3 carry-out or scale writes one scalar register, named in bits 8..14.
                ins.raw.first().is_some_and(|w| u8::try_from((w >> 8) & 127).is_ok_and(|sdst| sdst == register))
            } else {
                clobbers_scalar(ins, register)
            }
        };
        // Keeps the original `as u8` truncation: keys of other analyses above KEY + 255 map to a register too.
        sym.retain(|&key, _| key < KEY || !clobbers(((key - KEY) & 0xff) as u8));
    }

    /// Resolve descriptor words after resource and stride inference, before either
    /// backend walks the program. Keep refusals at their load sites so a skipped
    /// instruction does not prevent translation.
    pub(super) fn prepare_field_reads(&mut self) {
        if self.size_reads.is_empty() && self.count_reads.is_empty() {
            return;
        }
        // Resolving a table binding can allocate an alias for a register space.
        // Visit loads in instruction order so both writers get stable aliases.
        for idx in 0..self.insns.len() {
            if let Some(&(first, id)) = self.dsel_loads.get(&idx)
                && (self.size_reads.contains(&id) || self.count_reads.contains_key(&id))
            {
                let reads = self.resolve_field_reads(idx, first, id);
                self.field_reads.insert(idx, reads);
            }
            if let Some([Res::HeapLoad(_)]) = self.res.get(&idx).map(Vec::as_slice)
                && let Some(Opnd::Sgpr(dst)) = self.insns[idx].dst.first()
            {
                let id = HEAP_SIZE | u32::from(*dst);
                // Texture size fills an eight-word image descriptor. A four-word
                // heap buffer can reuse the same destination; it is not that fill.
                if self.size_reads.contains(&id) && self.insns[idx].op == 3 {
                    let reads = self.resolve_heap_size(idx, *dst);
                    self.field_reads.insert(idx, reads);
                }
            }
        }
    }

    fn resolve_heap_size(&self, idx: usize, first: u8) -> Result<FieldReads, String> {
        if self.insns[idx].op != 3 {
            return Err("texture size read from a heap descriptor that is not eight words".into());
        }
        let mut dim = None;
        for view in self.res.values() {
            let Some(Res::HeapTexture(src, d)) = view.first() else { continue };
            if *src != u16::from(first) {
                continue;
            }
            if dim.is_some_and(|old| old != *d) {
                return Err("texture size read from a heap descriptor used with two dimensions".into());
            }
            dim = Some(*d);
        }
        let dim = dim.filter(|d| matches!(d, 0..=5)).ok_or("texture size read from a heap descriptor no image uses")?;
        Ok([Some(FieldRead::HeapTextureSize { first, dim }), None])
    }

    fn resolve_field_reads(&mut self, idx: usize, first: u16, id: u32) -> Result<FieldReads, String> {
        let size = if self.size_reads.contains(&id) { Some(self.texture_size(idx, first, id)?) } else { None };
        let count = match self.count_reads.get(&id) {
            Some(&certain) => self.buffer_count(first, id, certain)?,
            None => None,
        };
        Ok([size, count])
    }

    /// The low address words of a descriptor used as a pointer. Ordinary
    /// views start at zero, while a scene starts at its offset in the scene heap.
    pub(super) fn pointer_base(&self, idx: usize) -> Option<(u16, Option<u32>)> {
        let &(first, id) = self.dsel_loads.get(&idx)?;
        if !self.pointer_loads.values().any(|&d| d == id) {
            return None;
        }
        let scene = match self.pointer_views.get(&id) {
            Some(&Res::Raw(slot, false)) if slot & bvh_node::SCENE != 0 => Some(slot & !bvh_node::SCENE),
            _ => None,
        };
        Some((first, scene))
    }

    fn texture_size(&mut self, idx: usize, first: u16, id: u32) -> Result<FieldRead, String> {
        let (table, offset) = ((id >> 24) as u8, id & 0x00ff_ffff);
        if self.insns[idx].op != 3 {
            return Err("texture size read from a descriptor that is not eight words".into());
        }
        let (kind, slot) = self.table_binding(table, offset, 32)?;
        let uav = match kind {
            Some(0) => false,
            Some(1) => true,
            _ => return Err("texture size read from a descriptor that is not a texture".into()),
        };
        let dim = if uav { self.uav.get(&slot) } else { self.tex.get(&slot) };
        let Some(&dim) = dim.filter(|&&dim| matches!(dim, 1 | 2 | 5) || (!uav && dim == 3)) else {
            return Err("texture size read from a descriptor no supported image instruction uses".into());
        };
        let first =
            u8::try_from(first).ok().filter(|&n| n < 102).ok_or("descriptor words outside the scalar registers")?;
        Ok(FieldRead::TextureSize { first, uav, slot, dim })
    }

    pub(super) fn emit_field_read(&mut self, idx: usize) -> Result<(), String> {
        let Some(reads) = self.field_reads.get(&idx).cloned() else { return Ok(()) };
        for read in reads?.into_iter().flatten() {
            match read {
                FieldRead::TextureSize { first, uav, slot, dim } => self.emit_texture_size(first, uav, slot, dim)?,
                FieldRead::HeapTextureSize { first, dim } => self.emit_heap_texture_size(first, dim)?,
                FieldRead::BufferCount { first, uav, slot, kind } => self.emit_buffer_count(first, uav, slot, kind)?,
            }
        }
        Ok(())
    }

    fn emit_texture_size(&mut self, first: u8, uav: bool, slot: u32, dim: u32) -> Result<(), String> {
        let texture = format!("{}{slot}", if uav { "uav" } else { "tex" });
        let outputs = match (uav, dim) {
            (true, 2) => "w, h, d",
            (true, 5) => "w, h, e",
            (true, _) => "w, h",
            (false, 2) => "0u, w, h, d, n",
            (false, 5) => "0u, w, h, e, n",
            (false, _) => "0u, w, h, n",
        };
        let t = self.tmp;
        self.tmp += 1;
        let names: Vec<String> = outputs
            .split(", ")
            .map(|name| if name == "0u" { name.to_string() } else { format!("{name}{t}") })
            .collect();
        let declared: Vec<&str> = names.iter().map(String::as_str).filter(|name| *name != "0u").collect();
        self.line(&format!("uint {}; {texture}.GetDimensions({});", declared.join(", "), names.join(", ")));
        // A null view reports no texels. The console's empty descriptor holds zero
        // in these fields, which reads as one texel each way.
        let [width, height] = ["w", "h"].map(|name| format!("(max({name}{t}, 1u) - 1u)"));
        self.ws(&Opnd::Sgpr(first + 1), &format!("({width} & 3u) << 30"))?;
        self.ws(&Opnd::Sgpr(first + 2), &format!("({width} >> 2) | ({height} << 14)"))?;
        self.ws(&Opnd::Sgpr(first + 3), "0u")
    }

    fn emit_heap_texture_size(&mut self, first: u8, dim: u32) -> Result<(), String> {
        let ty = match dim {
            0 => "Texture1D<float4>",
            1 => "Texture2D<float4>",
            2 => "Texture3D<float4>",
            3 => "TextureCube<float4>",
            4 => "Texture1DArray<float4>",
            _ => "Texture2DArray<float4>",
        };
        let outputs = match dim {
            2 | 5 => "w, h, e, n",
            0 => "w, n",
            _ => "w, h, n",
        };
        let t = self.tmp;
        self.tmp += 1;
        let names: Vec<String> = outputs.split(", ").map(|name| format!("{name}{t}")).collect();
        self.line(&format!(
            "{ty} tb_hsz{t} = ResourceDescriptorHeap[NonUniformResourceIndex(s{first})]; uint {}; tb_hsz{t}.GetDimensions({});",
            names.join(", "),
            names.join(", ")
        ));
        let [width, height] = ["w", "h"]
            .map(|name| if dim == 0 && name == "h" { "0u".into() } else { format!("(max({name}{t}, 1u) - 1u)") });
        self.ws(&Opnd::Sgpr(first + 1), &format!("({width} & 3u) << 30"))?;
        self.ws(&Opnd::Sgpr(first + 2), &format!("({width} >> 2) | ({height} << 14)"))?;
        self.ws(&Opnd::Sgpr(first + 3), "0u")
    }
}

impl<'a> Emitter<'a> {
    /// Record a read of word 2 of a four-word descriptor as a number.
    pub(super) fn note_buffer_count(&mut self, insns: &[Insn], at: usize, sym: &HashMap<u16, Sym>) {
        let ins = &insns[at];
        // These take a descriptor as a descriptor, and a move carries the fact along,
        // as does a copy `descriptor_broadcast` proved a waterfall reads back.
        if memory(ins)
            || matches!(ins.mnemonic.as_str(), "v_nop" | "s_mov_b32" | "s_mov_b64" | "s_getpc_b64")
            || self.descriptor_copies.contains(&at)
        {
            return;
        }
        for (index, source) in ins.src.iter().enumerate() {
            let Opnd::Sgpr(register) = *source else { continue };
            if unused_field(ins, index, register) {
                continue;
            }
            let Some(Sym::Desc { table, off, k: 2 }) = sym.get(&u16::from(register)).copied() else { continue };
            let id = (u32::from(table) << 24) | off;
            let loads: Vec<usize> =
                self.dsel_loads.iter().filter(|&(_, &(_, loaded))| loaded == id).map(|(&load, _)| load).collect();
            if loads.is_empty() || loads.iter().any(|&load| insns[load].op != 2) {
                continue;
            }
            // Certain when the load is in the same straight run and nothing
            // wrote the register since: the descriptor facts are optimistic
            // where paths join.
            // A waterfall's read of the copied word is as sure as the word it copied,
            // except in the loop's own test for the lanes that hold that descriptor.
            let read_back = !ins.mnemonic.starts_with("v_cmp_eq_u")
                && (run_start(insns, at)..at)
                    .rev()
                    .find(|&k| clobbers_scalar(&insns[k], register))
                    .is_some_and(|k| self.descriptor_reads.contains(&k));
            let certain = read_back
                || loads.iter().any(|&load| {
                    load < at
                        && load >= run_start(insns, at)
                        && self.dsel_loads[&load].0 + 2 == u16::from(register)
                        && !(load + 1..at).any(|between| clobbers_scalar(&insns[between], register))
                });
            *self.count_reads.entry(id).or_insert(false) |= certain;
        }
    }

    fn buffer_count(&mut self, first: u16, id: u32, certain: bool) -> Result<Option<FieldRead>, String> {
        let (table, offset) = ((id >> 24) as u8, id & 0x00ff_ffff);
        let query = self.table_binding(table, offset, 32).ok().and_then(|(kind, slot)| {
            let is_uav = match kind? {
                0 => false,
                1 => true,
                _ => return None,
            };
            // The view type PSV names decides what the console counted.
            let space = self.binding_spaces.get(&(u32::from(is_uav), slot)).copied().unwrap_or(0);
            let (native, space) = self.native_binding(is_uav, slot, space);
            let base = if is_uav { 6 } else { 3 };
            let mut types = self
                .ex
                .resources
                .iter()
                .filter(|p| {
                    p.space == space && p.lower <= native && native <= p.upper && (base..base + 3).contains(&p.res_type)
                })
                .map(|p| p.res_type - base);
            let ty = types.next()?;
            if types.next().is_some() {
                return None;
            }
            let key = (is_uav, slot);
            // A buffer the program asks only for its count is declared for the query.
            if ![self.tbuf.contains(&key), self.raw.contains(&key), self.sbuf.contains_key(&key)].contains(&true) {
                match ty {
                    0 => {
                        self.tbuf.insert(key);
                    }
                    1 => {
                        self.raw.insert(key);
                    }
                    _ => {
                        let words = self.table_structured_stride(slot, space, is_uav).or_else(|| {
                            if space != 0 || (native, space) != (slot, space) {
                                return None;
                            }
                            fssm_bindings::stride_words(&self.ex.fssm, &self.ex.resources, self.ex.stage, slot, is_uav)
                        })?;
                        self.sbuf.insert(key, words);
                        self.reflected_strides.insert(key);
                    }
                }
            }
            let declared = [self.tbuf.contains(&key), self.raw.contains(&key), self.sbuf.contains_key(&key)];
            match (ty, declared) {
                (0, [true, false, false]) | (1, [false, true, false]) => Some((is_uav, slot, ty)),
                // A host can count records by the element the shader declares, so
                // that element must have the stride the program's records give.
                (2, [false, false, true]) if self.reflected_strides.contains(&key) => Some((is_uav, slot, ty)),
                _ => None,
            }
        });
        let Some((uav, slot, kind)) = query else {
            // A read the dataflow is sure of has no number to use.
            return if certain {
                Err("buffer record count read from a descriptor with no one host buffer".into())
            } else {
                Ok(None)
            };
        };
        let first =
            u8::try_from(first).ok().filter(|&n| n < 102).ok_or("descriptor words outside the scalar registers")?;
        Ok(Some(FieldRead::BufferCount { first, uav, slot, kind }))
    }

    fn emit_buffer_count(&mut self, first: u8, uav: bool, slot: u32, kind: u32) -> Result<(), String> {
        let prefix = match (kind, uav) {
            (0, false) => "stb",
            (0, true) => "utb",
            (1, false) => "raw_sbuf",
            (1, true) => "raw_ubuf",
            (_, false) => "sbuf",
            (_, true) => "ubuf",
        };
        let buffer = format!("{prefix}{slot}");
        let t = self.tmp;
        self.tmp += 1;
        if kind == 2 {
            self.line(&format!("uint n{t}, st{t}; {buffer}.GetDimensions(n{t}, st{t});"));
        } else {
            self.line(&format!("uint n{t}; {buffer}.GetDimensions(n{t});"));
        }
        self.ws(&Opnd::Sgpr(first + 2), &format!("n{t}"))
    }
}

#[cfg(test)]
#[path = "../tests/hlsl/descriptor_size.rs"]
mod tests;
