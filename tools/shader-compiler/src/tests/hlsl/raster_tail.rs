use super::lane_local_tail;
use crate::rdna2::disassemble;

#[test]
fn masks_stay_live_through_lane_reads_and_execution_changes() {
    let multiply: u32 = 0x0e0a0003; // v_mul_legacy_f32 v5, s3, v0
    let end = [multiply, 0xf8001801, 5, 0xbf810000];
    for (barrier, count) in [
        (&[][..], 0),
        (&[0x7e0802fa, 0xff0cb107][..], 2), // DPP neighbor move
        (&[0xbefe0a7e][..], 2),             // re-enable helper lanes
        (&[0xf0800808, 0x00440002][..], 1), // only the sample destination may ignore helpers
        (&[0xbf850001][..], 2),             // forward branch
    ] {
        let words = [&[multiply][..], barrier, &end].concat();
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        assert_eq!(lane_local_tail(&disassemble(&bytes)), count, "{barrier:x?}");
    }
}
