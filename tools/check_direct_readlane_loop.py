#!/usr/bin/env python3
"""Dispatch standalone lane reads, permutes and scans under changing execution masks."""
import argparse
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.check_lockstep_gpu import LANE_READ_BODIES, WAVE_SUM_U64, lane_read_model, words_of as wave32_words
from tools.check_paired_wave64 import (START, interleaved_loops, readlane_loop_program, readlane_loop_reference,
                                      row_scan64_program, row_scan64_reference, words_of)
from tools.frosty_gpu_guest import run_gpu_guest
from tools.reference.scarlett_worker_fixture import uav_shader


def shader(llvm_mc, limit):
    # Save the local ID's byte offset before the loop uses v0 as its input.
    # Both halves publish their original vector registers after EXEC is restored.
    load = ["s_load_dwordx4 s[32:35], s[4:5], 0", "v_lshlrev_b32_e32 v30, 2, v0",
            "s_waitcnt lgkmcnt(0)", "buffer_load_dword v0, v30, s[32:35], 0 offen", "s_waitcnt vmcnt(0)"]
    store = ["s_mov_b64 exec, -1", "buffer_store_dword v10, v30, s[32:35], 0 offen offset:512",
             "buffer_store_dword v11, v30, s[32:35], 0 offen offset:1024"]
    return uav_shader(words_of(llvm_mc, load + START + readlane_loop_program(limit=limit) + store), width=128)


def retired_program():
    # Every iteration consumes one set of equal keys. Lanes 5 and 30 can still
    # supply values after retiring or when they were inactive from the start.
    return ["v_mov_b32_e32 v10, 0", "s_mov_b32 s20, 0", "s_mov_b32 s21, 0",
            "v_cmp_gt_i32_e32 vcc_lo, 0, v0", "s_and_saveexec_b32 s12, vcc_lo",
            *LANE_READ_BODIES["retired"], "s_mov_b32 exec_lo, s12", "v_mov_b32_e32 v11, s20"]


def permute_program():
    # Read the next dword after the partner's byte address, including lane 31 wrapping to 0.
    return ["v_mbcnt_lo_u32_b32 v13, -1, 0", "v_xor_b32_e32 v14, 5, v13",
            "v_lshlrev_b32_e32 v15, 2, v14", "v_add_nc_u32_e32 v15, 3, v15",
            "v_mov_b32_e32 v10, 0xa1b2c3d4", "s_mov_b32 s20, 0",
            "v_cmp_gt_i32_e32 vcc_lo, 0, v0", "s_and_saveexec_b32 s12, vcc_lo",
            ("branch", "s_cbranch_execz", "done"), "ds_bpermute_b32 v10, v15, v0 offset:4",
            "s_waitcnt lgkmcnt(0)", "s_mov_b32 s20, 1", ("label", "done"),
            "s_mov_b32 exec_lo, s12", "v_mov_b32_e32 v11, s20"]


def permute_cases(waves):
    rng = random.Random(0x330)
    masks = [0, 0xffffffff, 1, 1 << 31, 0x55555555, 0x0000ffff, 0xf0f0f0f0]
    for start in range(len(masks)):
        values, results = [], []
        for wave in range(waves):
            mask = masks[(start + wave) % len(masks)]
            words = [rng.getrandbits(31) | (((mask >> lane) & 1) << 31) for lane in range(32)]
            values.extend(words)
            for lane, word in enumerate(words):
                source = words[((lane ^ 5) + 1) % 32]
                value = 0xa1b2c3d4
                if word >> 31:
                    value = source if source >> 31 else 0
                results.append((value, int(mask != 0)))
        yield values, results


def mixed_lane_program(reduce, flagged_permute=False):
    # v6 is both a vector and scalar lane storage. v7 is an ordinary vector
    # with a masked update. Physical lane reads see it even when EXEC is empty.
    start = ["v_mov_b32_e32 v6, v0", "v_mov_b32_e32 v7, v0", "s_mov_b32 s8, 0x5a5a31f2",
             "s_mov_b32 s9, 11", "v_cmp_gt_i32_e64 s13, 0, v0", "s_and_saveexec_b32 s12, s13",
             "v_xor_b32_e32 v7, 0x3579bdf1, v7", "v_writelane_b32 v6, s8, 11",
             "v_readlane_b32 s15, v6, s9"]
    if reduce:
        # OP_SEL[3] on these two row exchanges selects the comparison path's
        # whole-wave sum fallback. The bit leaves the native lane selection intact.
        exchanges = {
            "v_permlanex16_b32 v4, v2, 0, 0": ("words", [0xd7784004, 0x02010102]),
            "v_permlanex16_b32 v5, v3, 0, 0": ("words", [0xd7784005, 0x02010103]),
        }
        tree = [exchanges.get(op, op) for op in WAVE_SUM_U64] if flagged_permute else WAVE_SUM_U64
        return start + ["v_mov_b32_e32 v1, v0", "v_not_b32_e32 v14, v0", *tree,
                        "s_mov_b32 exec_lo, s12", "v_mov_b32_e32 v10, s2", "v_mov_b32_e32 v11, s3"]
    return start + ["v_readlane_b32 s16, v7, 31", "v_readlane_b32 s17, v7, 35",
                    "s_mov_b32 exec_lo, s12", "v_mov_b32_e32 v10, s16", "v_mov_b32_e32 v11, s17",
                    "v_xor_b32_e32 v11, s15, v11"]


def mixed_lane_results(values, reduce):
    if reduce:
        total = sum((((word ^ 0xffffffff) << 32) | word) for word in values if word >> 31)
        result = (total & 0xffffffff, (total >> 32) & 0xffffffff)
    else:
        updated = [word ^ 0x3579bdf1 if word >> 31 else word for word in values]
        result = (updated[31], updated[3] ^ 0x5a5a31f2)
    return [result] * 32


def masked_sum(source):
    return ["s_or_saveexec_b64 s[10:11], -1", f"v_cndmask_b32_e64 v2, 0, {source}, s[10:11]",
            *[f'v_add_nc_u32 v2, v2, v2 dpp8:[{",".join(str(i ^ step) for i in range(8))}]'
              for step in (1, 2, 4)],
            "v_add_nc_u32_dpp v2, v2, v2 row_mirror row_mask:0xf bank_mask:0xf",
            "v_permlanex16_b32 v3, v2, 0, 0", "v_add_nc_u32_e32 v2, v3, v2",
            "v_readlane_b32 s6, v2, 32", "v_add_nc_u32_e32 v2, s6, v2",
            "v_readlane_b32 s7, v2, 0", "s_mov_b64 exec, s[10:11]"]


def wave_control_program(election):
    prefix = ["v_mov_b32_e32 v3, 0x123", "s_mov_b32 s7, 0x41239876",
              "v_cmp_gt_i32_e32 vcc, 0, v0", "s_and_saveexec_b64 s[12:13], vcc"]
    if election:
        body = ["v_mbcnt_lo_u32_b32 v2, -1, 0", "v_mbcnt_hi_u32_b32 v2, -1, v2",
                "s_ff1_i32_b64 s7, exec", "v_mov_b32_e32 v2, s7"]
    else:
        # The branch is wave-wide. The cross-row exchange temporary is live
        # after the reduction, so replacing the tree with a maximum loses data.
        maximum = [op.replace("v_add_nc_u32", "v_max_u32") for op in masked_sum("v0")]
        body = ["s_xor_b32 s17, s12, 17", ("branch", "s_cbranch_vccz", "done"), *maximum, ("label", "done")]
    output = ["s_mov_b64 exec, s[12:13]", "v_mov_b32_e32 v10, s7", "v_xor_b32_e32 v11, s7, v0"]
    if not election:
        output += ["v_xor_b32_e32 v11, s17, v11", "v_xor_b32_e32 v11, v3, v11"]
    return prefix + body + output


def wave_control_results(values, election):
    active = [i for i, word in enumerate(values) if word >> 31]
    if election:
        first = active[0] if active else 0xffffffff
        return [(first, first ^ word) for word in values]
    maximum = max((values[i] for i in active), default=0x41239876)
    results = []
    for i, word in enumerate(values):
        row = (i & ~15) ^ 16
        other = max((values[j] for j in active if row <= j < row + 16), default=0) if active else 0x123
        results.append((maximum, word ^ maximum ^ 0xffffffee ^ other))
    return results


def barrier_election_program():
    # Each wave publishes its elected lane twice. Read both rounds from the
    # opposite wave, including when one wave has no active lanes.
    return ["s_mov_b32 s33, 0", ("label", "round"), "v_cmp_gt_i32_e32 vcc, 0, v0",
            "s_and_saveexec_b64 s[12:13], vcc", "v_mbcnt_lo_u32_b32 v2, -1, 0",
            "v_mbcnt_hi_u32_b32 v2, -1, v2", "s_ff1_i32_b64 s7, exec", "v_mov_b32_e32 v2, s7",
            "s_mov_b64 exec, s[12:13]", "v_xor_b32_e32 v16, s7, v0", "v_xor_b32_e32 v16, s33, v16",
            "s_lshl_b32 s18, s33, 9", "v_add_nc_u32_e32 v15, s18, v30", "ds_write_b32 v15, v16",
            "s_waitcnt lgkmcnt(0)", "s_barrier", "s_add_i32 s33, s33, 1", "s_cmp_eq_u32 s33, 2",
            ("branch", "s_cbranch_scc0", "round"), "v_xor_b32_e32 v15, 0x100, v30",
            "ds_read_b32 v10, v15", "ds_read_b32 v11, v15 offset:512", "s_waitcnt lgkmcnt(0)"]


def pointer_overwrite_program():
    # Read the base word through its address. The following indexed load
    # writes data over the previous low address, adjacent to its input v1.
    return ["s_load_dwordx4 s[16:19], s[4:5], 0", "s_waitcnt lgkmcnt(0)",
            "s_and_b32 s8, s16, 0xffffff00", "s_and_b32 s9, s17, 0xff",
            "v_mov_b32_e32 v2, s8", "v_mov_b32_e32 v3, s9", "flat_load_dword v6, v[2:3]",
            "v_mov_b32_e32 v1, v30", "buffer_load_dword v2, v1, s[16:19], 0 offen", "s_waitcnt vmcnt(0)",
            "v_and_b32_e32 v10, 32, v2", "v_xor_b32_e32 v11, v6, v2"]


def partial_wave_program():
    # Initialize all 64 lanes, then overwrite only the launched lanes. The
    # second sum reads every initialized lane, including those past the group.
    return ["s_or_saveexec_b64 s[12:13], -1", "v_mov_b32_e32 v5, 0xa1b2c3d4",
            "s_mov_b64 exec, s[12:13]", "v_mov_b32_e32 v5, v0",
            "v_cmp_gt_i32_e32 vcc, 0, v0", "s_and_b64 exec, exec, vcc",
            *masked_sum("v0"), "s_mov_b32 s8, s7", "s_mov_b64 exec, -1", *masked_sum("v5"),
            "s_mov_b64 exec, s[12:13]", "v_mov_b32_e32 v10, s8", "v_xor_b32_e32 v11, s7, v0"]


def partial_wave_cases(threads):
    for values in inputs():
        values = values[:threads]
        total = sum(word for word in values if word >> 31) & 0xffffffff
        full = (sum(values) + (64 - threads) * 0xa1b2c3d4) & 0xffffffff
        yield values, [(total, full ^ word) for word in values]


def local_id_shader(llvm_mc, width, height, body, stride, wave64=False):
    # The same wave runs as a row and as a tile. Use both guest coordinates
    # to address each input so a disagreement about lane numbering shows up.
    load = ["s_load_dwordx4 s[32:35], s[4:5], 0", f"v_mul_lo_u32 v30, v1, {width}",
            "v_add_nc_u32_e32 v30, v0, v30", "v_lshlrev_b32_e32 v30, 2, v30",
            "s_waitcnt lgkmcnt(0)", "buffer_load_dword v0, v30, s[32:35], 0 offen", "s_waitcnt vmcnt(0)"]
    store = [f"buffer_store_dword v10, v30, s[32:35], 0 offen offset:{4 * stride}",
             f"buffer_store_dword v11, v30, s[32:35], 0 offen offset:{8 * stride}"]
    isa = load + body + store
    code = words_of(llvm_mc, isa) if wave64 else wave32_words(isa + ["s_endpgm"], llvm_mc)
    return uav_shader(code, width=width, height=height)


def inputs():
    rng = random.Random(0x1036)
    full = (1 << 64) - 1
    masks = [full, 0, 1, 1 << 63, 0xffffffff, full >> 1, 0x5555555555555555, 0xaaaaaaaaaaaaaaaa]
    for i, mask in enumerate(masks):
        values = []
        for wave_mask in (mask, full ^ mask):
            for lane in range(64):
                enabled = (wave_mask >> lane) & 1
                values.append(rng.getrandbits(31) | (enabled << 31))
        for wave, bound in enumerate([i, 7 - i]):
            lane = wave * 64 + 63
            values[lane] = (values[lane] & ~7) | bound
        yield values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "llvm-mc", "dxv", "dxc", "proton", "prefix", "compiler-dir", "provider", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.work) as tmp:
        trial = Path(tmp).resolve()
        expected = {}
        cases = list(inputs())
        def compile_shader(name, data, comparison_sum=False):
            source, emitted, blob = (trial / (name + ext) for ext in (".dxbc", ".dxil", ".cso"))
            source.write_bytes(data)
            hlsl = trial / (name + ".hlsl")
            flags = ["--hlsl-out", hlsl] if comparison_sum else []
            subprocess.run([args.emitter, source, "--dxil-out", emitted, *flags], check=True)
            if comparison_sum:
                assert "WaveActiveSum(" in hlsl.read_text(), name
                subprocess.run([args.dxc, "-T", "cs_6_6", "-E", "main", "-HV", "2021",
                                "-Fo", trial / f"{name}-hlsl.cso", hlsl], check=True)
            subprocess.run([args.dxv, emitted, "-o", blob], check=True)
            return blob

        def add_case(name, blob, values, results, stride=128):
            # The raw UAV starts after 96 guard words.
            seed = [0x76540000 + j for j in range(1216)]
            seed[96:96 + len(values)] = values
            (trial / f"{name}.seed").write_bytes(struct.pack("<1216I", *seed))
            for lane, (total, trips) in enumerate(results):
                seed[96 + stride + lane] = total
                seed[96 + 2 * stride + lane] = trips
            expected[name] = seed
            (trial / f"{name}.cso").hardlink_to(blob)

        for limit, data in [(17, cases), (65545, [cases[6]])]:
            blob = compile_shader(f"loop-{limit}", shader(args.llvm_mc, limit))
            for i, values in enumerate(data):
                rows = [row[:2] for base in (0, 64)
                        for row in readlane_loop_reference(values[base:base + 64], limit)]
                add_case(f"loop-{limit}-{i}", blob, values, rows)
        for size, prefix in [(64, []), (128, interleaved_loops())]:
            body = prefix + START + row_scan64_program() + ["s_mov_b64 exec, -1"]
            data = local_id_shader(args.llvm_mc, size, 1, body, 128, wave64=True)
            blob = compile_shader(f"scan-{size}", data)
            for i, values in enumerate(cases):
                values = values[:size]
                rows = [row[:2] for base in range(0, size, 64)
                        for row in row_scan64_reference(values[base:base + 64])]
                add_case(f"scan-{size}-{i}", blob, values, rows)
        for width in (32, 8):
            blob = compile_shader(f"retired-{width}", local_id_shader(args.llvm_mc, width, 32 // width, retired_program(), 128))
            for i, case in enumerate(cases):
                values = case[:32]
                rows = lane_read_model("retired", [bool(v >> 31) for v in values], values)
                add_case(f"retired-{width}-{i}", blob, values, [(v10, trips) for trips, _, v10, _ in rows])
            for mode in ("read", "sum", "comparison-sum"):
                reduce = mode != "read"
                comparison = mode == "comparison-sum"
                name = f"mixed-{mode}-{width}"
                body = mixed_lane_program(reduce, flagged_permute=comparison)
                data = local_id_shader(args.llvm_mc, width, 32 // width, body, 128)
                blob = compile_shader(name, data, comparison_sum=comparison)
                for i, case in enumerate(cases):
                    values = case[:32]
                    results = mixed_lane_results(values, reduce)
                    add_case(f"{name}-{i}", blob, values, results)
                    if comparison:
                        add_case(f"{name}-hlsl-{i}", trial / f"{name}-hlsl.cso", values, results)
        for width, height in [(8, 8), (128, 1)]:
            for election in (False, True):
                name = f"wave-{'election' if election else 'maximum'}-{width}"
                data = local_id_shader(args.llvm_mc, width, height, wave_control_program(election), 128, wave64=True)
                blob = compile_shader(name, data)
                for i, case in enumerate(cases):
                    values = case[:width * height]
                    rows = [pair for j in range(0, len(values), 64)
                            for pair in wave_control_results(values[j:j + 64], election)]
                    add_case(f"{name}-{i}", blob, values, rows)
        for name, body in [("barrier", barrier_election_program()), ("pointer", pointer_overwrite_program())]:
            blob = compile_shader(name, local_id_shader(args.llvm_mc, 128, 1, body, 128, wave64=True))
            for i, values in enumerate(cases):
                if name == "barrier":
                    elected = [wave_control_results(values[j:j + 64], True)[0][0] for j in (0, 64)]
                    other = [values[k ^ 64] ^ elected[(k ^ 64) // 64] for k in range(128)]
                    rows = [(word, word ^ 1) for word in other]
                else:
                    rows = [(word & 32, word ^ values[0]) for word in values]
                add_case(f"{name}-{i}", blob, values, rows)
        for width, height in [(4, 8), (160, 1)]:
            size = width * height
            blob = compile_shader(f"gather-{size}", local_id_shader(args.llvm_mc, width, height, permute_program(), size))
            for i, (values, rows) in enumerate(permute_cases(size // 32)):
                add_case(f"gather-{size}-{i}", blob, values, rows, size)
        for width, height in [(1, 1), (4, 4), (32, 1), (6, 6), (63, 1)]:
            size = width * height
            data = local_id_shader(args.llvm_mc, width, height, partial_wave_program(), 128, wave64=True)
            blob = compile_shader(f"partial-{size}", data)
            for i, (values, rows) in enumerate(partial_wave_cases(size)):
                add_case(f"partial-{size}-{i}", blob, values, rows)
        (trial / "cases.txt").write_text("".join(f"{name} 0 raw-wide 1\n" for name in expected))
        _, status, fields = run_gpu_guest(ROOT / "tools/reference/independent-shaders/compute.cpp", "read-loop.exe",
                                          trial, args.work, args.proton, args.prefix, args.provider, args.compiler_dir)
        assert status == 0 and fields.get("adapter") == args.adapter, fields
        for name, reference in expected.items():
            actual = (trial / f"{name}.bin").read_bytes()
            words = struct.unpack("<1216I", actual)
            for index, (got, want) in enumerate(zip(words, reference)):
                assert got == want, f"{name} word {index}: got {got:#010x}, expected {want:#010x}"
        words = sum(map(len, expected.values()))
        args.output.write_text(json.dumps(dict(adapter=args.adapter, cases=list(expected), matched_words=words)) + "\n")
        print(f"PASS: {len(expected)} cases, {words} words matched")


if __name__ == "__main__":
    main()
