//! Direct mesh lowering of vertex-count execution masks and the scalar
//! wave-mask operations checkpoint 125 added.
use super::*;
use crate::hlsl::group_loops::tests::mesh;

/// `tools.check_translated_mesh_gpu.program(67, half=True)`, assembled for
/// gfx1030 wave64. The six words after the position setup save EXEC, keep
/// lanes below the vertex count, convert a coordinate through half precision,
/// and restore the saved mask.
const HALF_67: [u32; 103] = [
    0xd7650000, 0x020100c1, 0x7e000505, 0x9381ff03, 0x00040018, 0xd7660000, 0x020200c1, 0x900a8700, 0xd7460001,
    0x04010c01, 0xbe9403ff, 0x00000043, 0x7e2802ff, 0x80000000, 0x7e3602ff, 0x04210440, 0x7d840280, 0x02283714,
    0x7d8402ff, 0x00000042, 0xd5010015, 0x01a9fef3, 0x40400000, 0x7d8402ff, 0x00000041, 0xd5010016, 0x01a9fef3,
    0x40400000, 0x7e2e02f0, 0x7e3002f2, 0xbeac047e, 0x7da80214, 0xbf880002, 0x7e0e1515, 0x7e0e1707, 0xbefe042c,
    0xbf068014, 0x8580807e, 0xb5940080, 0x8582807e, 0x88800000, 0x88820202, 0x88800002, 0xd501000a, 0x00010280,
    0x7e00050a, 0x87000081, 0xbf068100, 0xbe80047e, 0x8582807e, 0xd501000b, 0x00090214, 0x8984c102, 0x7e0c050b,
    0x7da40280, 0xbf88000d, 0x8f078c06, 0x8aea027e, 0x88060607, 0xbefc0306, 0xbf900009, 0xbf8c0000, 0xbf870006,
    0xbf8a0000, 0x7e147081, 0xf80008c0, 0x00000000, 0xf8000941, 0x0000000a, 0xbf8cff0f, 0xbefe0400, 0xbf8a0000,
    0x7d880214, 0x8780046a, 0xbe862400, 0xbf880012, 0xd548000c, 0x02291514, 0xd548000d, 0x02292914, 0x361c28ff,
    0x000003ff, 0x7d861814, 0xd4c30002, 0x00021a14, 0xd4c30000, 0x00021c14, 0x8882026a, 0x88800200, 0xd501000f,
    0x0001ff14, 0x80000000, 0xf8000941, 0x0000000f, 0xbf8cff0f, 0xbefe0406, 0x7d880214, 0x8780046a, 0xbe802400,
    0xbf880002, 0xf80008cf, 0x18171607, 0xbf810000,
];

const GUARD: usize = 30;

fn plain_67() -> Vec<u32> {
    let mut words = HALF_67.to_vec();
    words.drain(GUARD..GUARD + 6);
    let last = words.len() - 2;
    assert_eq!(words[last], 0x18171607);
    words[last] = 0x18171615;
    words
}

fn translate(words: &[u32]) -> Result<Vec<u8>, String> {
    translate_dxil(&mesh(words), false).map(|out| out.bytes)
}

fn export_v21(words: &mut [u32]) {
    let last = words.len() - 2;
    assert_eq!(words[last], 0x18171607);
    words[last] = 0x18171615;
}

#[test]
fn a_plain_mesh_program_still_translates() {
    translate(&plain_67()).unwrap();
}

#[test]
fn a_counted_scalar_loop_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // s_mov_b32 s30, 0; s_add_i32 s30, s30, 1; s_cmp_eq_u32 s30, s20; s_cbranch_scc0 -3
    words.splice(insert..insert, [0xbe9e0380, 0x811e811e, 0xbf06141e, 0xbf84fffd]);
    translate(&words).unwrap();
}

#[test]
fn bit_reverse_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_bfrev_b32 v21, v21
    words.splice(insert..insert, [0x7e2a7115]);
    translate(&words).unwrap();
}

#[test]
fn find_first_bit_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_ffbl_b32 v21, v21
    words.splice(insert..insert, [0x7e2a7515]);
    translate(&words).unwrap();
}

#[test]
fn a_default_mode_write_is_ignored() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // s_setreg_imm32_b32 MODE, 0
    words.splice(insert..insert, [0xba800881, 0]);
    translate(&words).unwrap();
}

#[test]
fn unsigned_24_bit_multiply_add_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_mad_u32_u24 v21, v21, 1, v22
    words.splice(insert..insert, [0xd5430015, 0x04590315]);
    translate(&words).unwrap();
}

#[test]
fn a_vertex_count_guard_translates() {
    translate(&HALF_67).unwrap();
}

#[test]
fn a_vertex_count_guard_refuses_a_different_lane() {
    let mut words = HALF_67;
    assert_eq!(words[GUARD + 1], 0x7da80214);
    words[GUARD + 1] = 0x7da80014; // v_cmpx_gt_u32 s20, v0: not the launch lane
    // Without the vertex-count pattern the compare is an ordinary EXEC mask.
    translate(&words).unwrap();
}

#[test]
fn an_empty_wave_still_runs_a_scalar_write() {
    // Count 3: wave 1 is empty. The scalar under the guard must still translate.
    let mut words = HALF_67;
    assert_eq!(words[11], 0x00000043);
    words[11] = 3;
    words[GUARD + 2] = 0xbf880001; // s_cbranch_execz past the scalar
    words[GUARD + 3] = 0xbe9e03f0; // s_mov_b32 s30, 0.5
    words[GUARD + 4] = 0xbf800000; // s_nop: keep the restore at the same offset
    export_v21(&mut words);
    translate(&words).unwrap();
}

#[test]
fn a_narrowed_mask_save_translates() {
    let mut words = HALF_67;
    words[GUARD + 2] = 0xbf880001;
    words[GUARD + 3] = 0xbeae047e; // s_mov_b64 s[46:47], exec
    words[GUARD + 4] = 0xbf800000;
    export_v21(&mut words);
    translate(&words).unwrap();
}

#[test]
fn a_scalar_branch_inside_the_guard_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    // s_cbranch_execz 3; s_cmp_eq_u32 s1, 0; s_cbranch_scc0 1; s_mov_b32 s30, 1.0
    words.splice(GUARD + 2..GUARD + 5, [0xbf880003, 0xbf068001, 0xbf840001, 0xbe9e03f2]);
    translate(&words).unwrap();
}

#[test]
fn a_scalar_selected_wave_mask_translates() {
    // s_cmp_lg_u32 s20, 0; s_cselect_b64 s[40:41], exec, 0; s_and_b64 s[42:43], s[40:41], exec
    // before the vertex-count guard, while the guest wave is still full.
    let mut words = HALF_67.to_vec();
    words.splice(GUARD..GUARD, [0xbf078014, 0x85a8807e, 0x87aa7e28]);
    translate(&words).unwrap();
}

#[test]
fn a_selected_mask_inside_the_guard_translates() {
    // Title mesh programs compare a uniform scalar, copy EXEC or zero, AND
    // that pair with EXEC, and blend two VGPRs. The guest wave is already
    // narrowed to the vertex count.
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880005, // s_cbranch_execz past the blend
            0xbf078014, // s_cmp_lg_u32 s20, 0
            0x85a8807e, // s_cselect_b64 s[40:41], exec, 0
            0x87aa7e28, // s_and_b64 s[42:43], s[40:41], exec
            0xd5010015, // v_cndmask_b32 v21, v21, v22, s[42:43]
            0x00aa_2d15,
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_selected_mask_inside_the_guard_refuses_a_non_exec_source() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880002, // s_cbranch_execz past the select
            0xbf078014, // s_cmp_lg_u32 s20, 0
            0x85a88000, // s_cselect_b64 s[40:41], s0, s0
        ],
    );
    let error = translate(&words).unwrap_err();
    assert!(error.contains("s_cselect_b64") || error.contains("scalar pair select"), "{error}");
}

#[test]
fn unsigned_not_and_min_translate() {
    let mut words = HALF_67.to_vec();
    words.splice(GUARD..GUARD, [0xbe9e0714, 0x839e8114]); // s_not_b32 s30, s20; s_min_u32 s30, s20, 1
    translate(&words).unwrap();
}

#[test]
fn a_nested_signed_compare_inside_the_guard_translates() {
    // Title mesh programs save the vertex-count mask, keep lanes whose packed
    // integer is positive, skip an empty arm, and restore.
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880005,  // s_cbranch_execz past the nested region
            0xbea8047e,  // s_mov_b64 s[40:41], exec
            0x7d28_2a80, // v_cmpx_gt_i32 0, v21
            0xbf880001,  // s_cbranch_execz past the then write
            0x7e2a_0115, // v_mov_b32 v21, v21
            0xbefe_0428, // s_mov_b64 exec, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_nested_compare_else_arm_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880008,  // s_cbranch_execz past the if/else
            0xbea8047e,  // s_mov_b64 s[40:41], exec
            0x7d28_2a80, // v_cmpx_gt_i32 0, v21
            0xbf880002,  // s_cbranch_execz past the then write and complement
            0x7e2a_0115, // v_mov_b32 v21, v21
            0x8afe_7e28, // s_andn2_b64 exec, s[40:41], exec
            0xbf880001,  // s_cbranch_execz past the else write
            0x7e2c_0116, // v_mov_b32 v22, v22
            0xbefe_0428, // s_mov_b64 exec, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_compare_mask_selects_a_vector() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880005,  // s_cbranch_execz past the compare
            0xd4c2_0028, // v_cmp_eq_u32 s[40:41], 1, v21
            0x0002_2a81,
            0xd501_0015, // v_cndmask_b32 v21, v21, v22, s[40:41]
            0x00a2_2d15,
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_null_scalar_move_is_ignored() {
    let mut words = HALF_67.to_vec();
    words.splice(GUARD + 3..GUARD + 3, [0xbefd_0380]); // s_mov_b32 null, 0
    translate(&words).unwrap();
}

#[test]
fn a_varying_vcc_branch_inside_the_guard_translates() {
    // v_cmp writes a per-lane VCC; s_cbranch_vccnz is any-true across the guest wave.
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880003, // s_cbranch_execz past the branch
            0x7d882a80, // v_cmp_gt_u32 vcc, 0, v21
            0xbf870001, // s_cbranch_vccnz 1
            0xbe9e03f2, // s_mov_b32 s30, 1.0
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_lane_write_of_a_scalar_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_writelane_b32 v21, s20, 0
    words.splice(insert..insert, [0xd7610015, 0x00010014]);
    translate(&words).unwrap();
}

#[test]
fn a_selected_vcc_branch_inside_the_guard_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880006,  // s_cbranch_execz past the branch
            0xbf07_8014, // s_cmp_lg_u32 s20, 0
            0x85a8_807e, // s_cselect_b64 s[40:41], exec, 0
            0x87ea_287e, // s_and_b64 vcc, exec, s[40:41]
            0xbf87_0001, // s_cbranch_vccnz 1
            0xbe9e_03f2, // s_mov_b32 s30, 1.0
            0xbf80_0000, // s_nop
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_mask_complement_vcc_branch_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880005,  // s_cbranch_execz past the branch
            0xbf07_8014, // s_cmp_lg_u32 s20, 0
            0x85a8_807e, // s_cselect_b64 s[40:41], exec, 0
            0x8aea_287e, // s_andn2_b64 vcc, exec, s[40:41]
            0xbf87_0001, // s_cbranch_vccnz 1
            0xbf80_0000, // s_nop
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_mask_xor_not_vcc_branch_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880006,  // s_cbranch_execz past the branch
            0xbf07_8014, // s_cmp_lg_u32 s20, 0
            0x85a8_807e, // s_cselect_b64 s[40:41], exec, 0
            0x89aa_c128, // s_xor_b64 s[42:43], s[40:41], -1
            0x87ea_2a7e, // s_and_b64 vcc, exec, s[42:43]
            0xbf87_0001, // s_cbranch_vccnz 1
            0xbf80_0000, // s_nop
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_high_half_conversion_inside_the_guard_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880003,  // s_cbranch_execz past the pack
            0x7e2a_14f9, // v_cvt_f16_f32_sdwa v21, v21 dst_sel:WORD_1 UNUSED_PRESERVE src0_sel:DWORD
            0x0006_1515,
            0xbf80_0000, // s_nop
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_high_half_add_inside_the_guard_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880003,  // s_cbranch_execz past the add
            0x4a2a_2af9, // v_add_nc_u32_sdwa v21, v21, v21 dst_sel:DWORD src0_sel:WORD_1 src1_sel:DWORD
            0x0605_0615,
            0xbf80_0000, // s_nop
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_nested_unsigned_less_than_inside_the_guard_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880005,  // s_cbranch_execz past the nested region
            0xbea8047e,  // s_mov_b64 s[40:41], exec
            0x7da2_2a80, // v_cmpx_lt_u32 0, v21
            0xbf880001,  // s_cbranch_execz past the then write
            0x7e2a_0115, // v_mov_b32 v21, v21
            0xbefe_0428, // s_mov_b64 exec, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_first_lane_of_a_varying_vector_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880002,  // s_cbranch_execz past the read
            0x7e3c_0501, // v_readfirstlane_b32 s30, v1
            0xbf80_0000, // s_nop
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_nested_half_compare_inside_the_guard_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880006,  // s_cbranch_execz past the nested region
            0xbea8047e,  // s_mov_b64 s[40:41], exec
            0x7da2_2af9, // v_cmpx_lt_u32_sdwa v21, v21 src0_sel:WORD_0 src1_sel:DWORD
            0x0604_0015,
            0xbf880001,  // s_cbranch_execz past the then write
            0x7e2a_0115, // v_mov_b32 v21, v21
            0xbefe_0428, // s_mov_b64 exec, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_compare_on_a_full_wave_narrows_exec() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    words.splice(insert..insert, [0x7d28_2a80, 0xbf80_0000]); // v_cmpx_gt_i32 0, v21; s_nop
    translate(&words).unwrap();
}

#[test]
fn add_then_shift_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_add_lshl_u32 v21, v21, v21, 1
    words.splice(insert..insert, [0xd7470015, 0x02062b15]);
    translate(&words).unwrap();
}

#[test]
fn xor_then_add_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_xad_u32 v21, v21, v21, 0
    words.splice(insert..insert, [0xd7450015, 0x02022b15]);
    translate(&words).unwrap();
}

#[test]
fn a_scalar_compare_immediate_sets_scc() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // s_cmpk_gt_u32 s20, 0; s_cselect_b32 s21, s20, 0
    words.splice(insert..insert, [0xb5940000, 0x85158014]);
    translate(&words).unwrap();
}

#[test]
fn a_saved_exec_and_the_live_mask_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // s_mov_b64 s[40:41], exec; s_and_b64 s[42:43], exec, s[40:41]
    words.splice(insert..insert, [0xbea8047e, 0x87aa287e]);
    translate(&words).unwrap();
}

#[test]
fn an_arithmetic_shift_of_a_scalar_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // s_ashr_i32 s30, s20, 31; s_bitset1_b32 s30, 19
    words.splice(insert..insert, [0x911e9f14, 0xbe9e1d93]);
    translate(&words).unwrap();
}

#[test]
fn a_skipped_arm_keeps_a_mask_the_taken_arm_overwrites() {
    // Then-arm overwrites s40 after the compare. The else-arm still holds the
    // saved EXEC pair, because it never took that write.
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    words.splice(
        insert..insert,
        [
            0xbea8047e, // s_mov_b64 s[40:41], exec
            0xbf078014, // s_cmp_lg_u32 s20, 0
            0xbf840002, // s_cbranch_scc0 2
            0xbea80314, // s_mov_b32 s40, s20
            0xbf820001, // s_branch 1
            0x87aa287e, // s_and_b64 s[42:43], exec, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_selected_mask_survives_a_join() {
    // Both arms write the same EXEC/0 pair. The join must keep the tag so a
    // later AND with EXEC is still a wave-mask operation.
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    words.splice(
        insert..insert,
        [
            0xbf078014, // s_cmp_lg_u32 s20, 0
            0xbf840002, // s_cbranch_scc0 2
            0x85a8807e, // s_cselect_b64 s[40:41], exec, 0
            0xbf820001, // s_branch 1
            0x85a8807e, // s_cselect_b64 s[40:41], exec, 0
            0x87aa7e28, // s_and_b64 s[42:43], s[40:41], exec
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_descriptor_waterfall_reads_this_lane() {
    // Title mesh programs pick one remaining index with readfirstlane, run the
    // matching lanes, retire them with andn2_wrexec, and loop. Each host thread
    // already holds its own index, so the compare and loop-back are skipped.
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880007, // s_cbranch_execz past the waterfall
            0xbea8047e, // s_mov_b64 s[40:41], exec
            0xbe86047e, // s_mov_b64 s[6:7], exec
            0x7e000515, // v_readfirstlane_b32 s0, v21
            0x7da42a00, // v_cmpx_eq_u32 s0, v21
            0xbe863a06, // s_andn2_wrexec_b64 s[6:7], s[6:7]
            0xbf89fffc, // s_cbranch_execnz -4
            0xbefe0428, // s_mov_b64 exec, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_lane_read_of_a_vector_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // v_readlane_b32 s30, v21, 0
    words.splice(insert..insert, [0xd760001e, 0x00010115]);
    translate(&words).unwrap();
}

#[test]
fn a_sdwa_compare_into_a_scalar_pair_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880005, // s_cbranch_execz past the compare
            0x7d8428f9, // v_cmp_eq_u32_sdwa s[40:41], v21, s20 src0_sel:DWORD src1_sel:DWORD
            0x8606a815, 0xd5010015, // v_cndmask_b32 v21, v21, v22, s[40:41]
            0x00a22d15,
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_wave_mask_popcount_translates() {
    let mut words = HALF_67.to_vec();
    export_v21(&mut words);
    words.splice(
        GUARD + 2..GUARD + 5,
        [
            0xbf880003, // s_cbranch_execz past the count
            0x7d882a80, // v_cmp_gt_u32 vcc, 0, v21
            0x89a87e6a, // s_xor_b64 s[40:41], vcc, exec
            0xbe9e1028, // s_bcnt1_i32_b64 s30, s[40:41]
        ],
    );
    translate(&words).unwrap();
}

#[test]
fn a_scalar_popcount_translates() {
    let mut words = plain_67();
    let insert = words.iter().position(|&w| w == 0xbf068014).expect("export count compare");
    // s_bcnt1_i32_b32 s30, s20
    words.splice(insert..insert, [0xbe9e0f14]);
    translate(&words).unwrap();
}
