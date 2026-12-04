//! Numeric raster operands and full-word ALU results.
use super::*;

pub(super) fn scalar_word_alu(ins: &Insn) -> bool {
    matches!(ins.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk)
        && matches!(
            ins.mnemonic.as_str(),
            "s_mov_b32"
                | "s_movk_i32"
                | "s_cselect_b32"
                | "s_brev_b32"
                | "s_bitset0_b32"
                | "s_bitset1_b32"
                | "s_lshl_b32"
                | "s_lshr_b32"
                | "s_ashr_i32"
                | "s_bfe_i32"
                | "s_bfe_u32"
                | "s_addk_i32"
                | "s_mulk_i32"
                | "s_sub_i32"
                | "s_ff1_i32_b32"
                | "s_bcnt1_i32_b32"
                | "s_bcnt1_i32_b64"
                | "s_min_i32"
                | "s_add_i32"
                | "s_add_u32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_xor_b32"
                | "s_mul_i32"
                | "s_mul_hi_u32"
        )
}

impl Lowering<'_, '_> {
    /// The two full-word scratch registers have no launch value. The SDST bits
    /// in a literal hardware write do not name a scalar destination register.
    pub(super) fn raster_scratch(
        &mut self,
        block: usize,
        ins: &Insn,
        defined: &mut BTreeMap<Reg, Defined>,
    ) -> Result<bool, String> {
        // MODE 0 selects the host's native round-to-nearest-even.
        if ins.mnemonic == "s_setreg_imm32_b32" && ins.aux.imm == 0x881 && ins.raw.get(1) == Some(&0) {
            return Ok(true);
        }
        let scratch = match ins.raw[0] & 0xffff {
            0xf814 => Reg::Hw(1),
            0xf815 => Reg::Hw(2),
            _ => return Ok(false),
        };
        let dst = match (ins.mnemonic.as_str(), ins.dst.as_slice()) {
            ("s_setreg_imm32_b32", _) => scratch,
            ("s_getreg_b32", [Opnd::Sgpr(dst)]) => {
                if !defined.contains_key(&scratch) {
                    return Err("direct: read of uninitialized raster scratch register".into());
                }
                Reg::S(*dst)
            }
            _ => return Ok(false),
        };
        self.instruction(self.current, block)?;
        defined.insert(dst, Defined::Word);
        Ok(true)
    }

    pub(super) fn raster_alu(
        &mut self,
        block: usize,
        ins: &Insn,
        initialized: &BTreeMap<Reg, Defined>,
    ) -> Result<Reg, String> {
        let m = ins.mnemonic.as_str();
        let float = matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3) && crate::hlsl::direct::float::ported(m);
        let compare = matches!(ins.enc, Enc::Vopc | Enc::Vop3)
            && ins.dst == [Opnd::VccLo]
            && m.starts_with("v_cmp_")
            && m.ends_with("32");
        let ordinary = scalar_word_alu(ins)
            || matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3)
                && matches!(
                    m,
                    "v_mov_b32"
                        | "v_cndmask_b32"
                        | "v_pack_b32_f16"
                        | "v_and_or_b32"
                        | "v_bfe_u32"
                        | "v_bfi_b32"
                        | "v_bcnt_u32_b32"
                        | "v_mul_lo_u32"
                        | "v_mul_u32_u24"
                        | "v_mad_u32_u24"
                        | "v_med3_i32"
                        | "v_or3_b32"
                        | "v_xor3_b32"
                        | "v_alignbit_b32"
                        | "v_perm_b32"
                        | "v_mul_hi_u32"
                        | "v_add3_u32"
                        | "v_max3_i32"
                        | "v_lshl_add_u32"
                        | "v_add_lshl_u32"
                        | "v_xad_u32"
                        | "v_xor_b32"
                        | "v_not_b32"
                        | "v_bfrev_b32"
                        | "v_ffbl_b32"
                        | "v_ffbh_u32"
                        | "v_ffbh_i32"
                        | "v_and_b32"
                        | "v_or_b32"
                        | "v_min_u32"
                        | "v_lshl_or_b32"
                        | "v_lshlrev_b32"
                        | "v_ashrrev_i32"
                        | "v_lshrrev_b32"
                        | "v_add_nc_u32"
                        | "v_sub_nc_u32"
                        | "v_subrev_nc_u32"
                        | "v_add_co_u32"
                        | "v_sub_co_u32"
                        | "v_subrev_co_u32"
                        | "v_add_co_ci_u32"
                        | "v_sub_co_ci_u32"
                        | "v_subrev_co_ci_u32"
                );
        // A full destination needs no old bits from the VGPR. The shared
        // SDWA lowering selects the source half before interpreting its bits.
        let word_conversion = matches!(m, "v_cvt_f32_u32" | "v_cvt_f32_f16")
            && ins.aux.sdwa.is_some_and(|sd| {
                let modifiers = sd & 0x0038_e000;
                (sd >> 8) & 7 == 6
                    && matches!((sd >> 16) & 7, 4 | 5)
                    && (modifiers == 0 || m == "v_cvt_f32_u32" && modifiers == 0x4000)
            });
        // These integer operations and byte conversions take ordinary word
        // operands. SDWA selects their source byte or half before evaluation.
        // A full-word destination never consumes an uninitialized old value.
        let full_word_sdwa = matches!(
            m,
            "v_and_b32"
                | "v_or_b32"
                | "v_xor_b32"
                | "v_add_nc_u32"
                | "v_sub_nc_u32"
                | "v_subrev_nc_u32"
                | "v_cvt_f32_ubyte0"
                | "v_cvt_f32_ubyte1"
                | "v_cvt_f32_ubyte2"
                | "v_cvt_f32_ubyte3"
        ) && ins.aux.sdwa.is_some_and(|sd| (sd >> 8) & 7 == 6 && sd & 0x3838_e000 == 0);
        // Pack a converted half into the low or high 16 bits. SDWA applies the
        // source select and destination insert; the conversion itself is the
        // ordinary `v_cvt_f16_f32` path.
        let half_pack = m == "v_cvt_f16_f32"
            && ins.aux.sdwa.is_some_and(|sd| matches!((sd >> 8) & 7, 4 | 5 | 6) && (sd >> 16) & 7 == 6);
        if !(float || compare || ordinary)
            || ins.aux.sdwa.is_some() && !(word_conversion || full_word_sdwa || half_pack)
        {
            return Err(format!("direct: raster instruction {m} at {:#x}", ins.offset));
        }
        // Accumulators and writes to part of a VGPR also consume the previous destination.
        if matches!(
            m,
            "s_addk_i32"
                | "s_mulk_i32"
                | "v_fmac_f32"
                | "v_mac_f32"
                | "v_fmac_legacy_f32"
                | "v_mac_legacy_f32"
                | "v_cvt_f16_f32"
                | "v_fma_mixlo_f16"
                | "v_fma_mixhi_f16"
        ) {
            // A mesh half conversion may write a VGPR that has no launch value.
            // The IR reads zero for those bits; a later full write replaces them.
            let mesh_fresh_half = m == "v_cvt_f16_f32"
                && self.em.ex.stage == crate::Stage::Mesh
                && !initialized.contains_key(&self.reg(&ins.dst[0])?);
            if !mesh_fresh_half {
                self.check_raster_operand(&ins.dst[0], initialized)?;
            }
        }
        // VOP3 encodes three source fields even for promoted unary and binary ops.
        let count = if compare
            || matches!(m, "v_pack_b32_f16" | "v_mul_lo_u32" | "v_mul_hi_u32" | "v_ldexp_f32" | "v_bcnt_u32_b32")
        {
            2
        } else if ins.enc == Enc::Vop3 {
            crate::hlsl::rewrite::vop3_sources(ins.op)
        } else {
            ins.src.len()
        };
        let sources = ins.src.get(..count).ok_or("direct: missing raster ALU operand")?;
        for (i, src) in sources.iter().enumerate() {
            if ins.mnemonic == "v_cndmask_b32" && *src == Opnd::VccLo && initialized.contains_key(&Reg::VccLo) {
                continue;
            }
            if let Opnd::Vgpr(r) = src
                && initialized.get(&Reg::V(*r)) == Some(&Defined::LowHalf)
            {
                let low = match m {
                    "v_cvt_f32_f16" => {
                        i == 0
                            && ins.aux.sdwa.map_or_else(
                                || ins.enc != Enc::Vop3 || ins.raw[0] & 0x0800 == 0,
                                |sd| (sd >> 16) & 7 == 4,
                            )
                    }
                    "v_pack_b32_f16" => ins.raw[0] & (1 << (11 + i)) == 0,
                    "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
                        crate::hlsl::direct::mix::half_source_high(ins, i) == Some(false)
                    }
                    _ => false,
                };
                if low {
                    continue;
                }
            }
            self.check_raster_operand(src, initialized)?;
        }
        if ins.mnemonic == "v_cndmask_b32"
            && (!initialized.contains_key(&Reg::VccLo) || ins.enc == Enc::Vop3 && ins.src.get(2) != Some(&Opnd::VccLo))
        {
            return Err("direct: undefined raster predicate".into());
        }
        if !(matches!(ins.dst.as_slice(), [Opnd::Vgpr(_) | Opnd::Sgpr(_)]) || compare) {
            return Err(format!("direct: unsupported raster register write for {m} at {:#x}", ins.offset));
        }
        self.instruction(self.current, block)?;
        self.reg(&ins.dst[0])
    }
}
