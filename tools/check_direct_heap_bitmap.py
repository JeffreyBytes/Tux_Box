#!/usr/bin/env python3
"""Dispatch direct DXIL that copies a heap texture and check both halves of the access bitmap."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.lanes import shader_fixture as lanes
from tools.check_direct_heap_stride import root_signature
from tools.compare_direct_dxil import assemble, parts
from tools.frosty_gpu_guest import run_gpu_guest

SLOTS = (1 << 20) - 1
HALF = (SLOTS + 1) // 8
LANES = 64
SOURCE = 30
HOST_SOURCE, HOST_DEST = 11, 10


def image_descriptor(slot):
    # s4 is both the byte offset and the first destination register.
    return [0xbe8403ff, slot << 5, 0xf40c0101, 0x08000000, 0xbf8cc07f]


def shader(destination, masked):
    code = [
        0x7e020300, 0x7e040280,          # v1 = group thread x, v2 = 0
        *image_descriptor(SOURCE),
        0xf0001108, 0x00010301,         # image_load v3, v[1:2], s[4:11]
        0xbf8c3f70,
        *image_descriptor(destination),
    ]
    if masked:
        code.append(0xbefe0380)         # s_mov_b32 exec_lo, 0
    code.extend([0xf0201108, 0x00010301, 0xbf810000])  # image_store v3; s_endpgm
    metadata = [(tag, data) for tag, data in parts(lanes.bindless_texture_store_shader()) if tag != b"DXIL"]
    return lanes.stage_container(0x50066, lanes.image(7, code, [(5, 0, 1, 0, 2)]), metadata)


def mark(bitmap, base, slot):
    bit = slot + 1 if slot < SLOTS else 0
    bitmap[base + bit // 8] |= 1 << (bit % 8)


def prepare(trial, args, name, destination, masked, guest_root, host_parts):
    program = trial / f"{name}.dxbc"
    program.write_bytes(shader(destination, masked))
    blob = trial / f"{name}.dxil"
    subprocess.run([args.emitter, program, "--root", guest_root, "--dxil-out", blob], check=True)
    blob.write_bytes(assemble(parts(blob.read_bytes()) + host_parts))
    subprocess.run([args.dxv, blob, "-o", trial / f"{name}.cso"], check=True)

    count = max(destination, SOURCE) + 1
    mapping = bytearray(4 * (count + 1))
    for offset, val in [(0, count), (SOURCE + 1, HOST_SOURCE), (destination + 1, HOST_DEST)]:
        struct.pack_into("<I", mapping, 4 * offset, val)
    # Seed adjacent bits and guard words beyond the runtime's bitmap.
    bitmap = bytearray(2 * HALF + 16)
    bitmap[0:8] = bitmap[HALF:HALF + 8] = b"\x08" * 8
    if name == "already_marked":
        mark(bitmap, 0, destination)
        mark(bitmap, HALF, HOST_SOURCE)
        mark(bitmap, HALF, HOST_DEST)
    bitmap[2 * HALF:] = b"bitmap end guard"
    source = struct.pack(f"<{LANES}I", *(0x3f000000 + i for i in range(LANES)))
    dest = b"\x99" * len(source)
    resources = [
        (f"srv_raw buffer 0 1 {len(mapping)} 1 1 0", mapping),
        (f"uav_raw buffer 0 1 {len(bitmap)} 1 1 0", bitmap),
        (f"heap@{HOST_SOURCE}:srv_tex 2d 41 1 {LANES} 1 1 0", source),
        (f"heap@{HOST_DEST}:uav_tex 2d 42 1 {LANES} 1 1 0", dest),
    ]
    (trial / f"{name}.bind").write_text("".join(line + "\n" for line, _ in resources))
    for i, (_, data) in enumerate(resources):
        (trial / f"{name}.r{i}.e0.seed").write_bytes(data)
    (trial / f"{name}.grid").write_text("1 1 1\n")
    mark(bitmap, HALF, HOST_SOURCE)
    mark(bitmap, HALF, HOST_DEST)  # Binding the writable image also records its residency.
    if not masked:
        mark(bitmap, 0, destination)
    return {f"{name}.u1.e0.bin": bitmap, f"{name}.u3.e0.bin": dest if masked else source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "dxc", "dxv", "proton", "prefix", "compiler-dir", "provider", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.work) as tmp:
        trial = Path(tmp).resolve()
        guest = root_signature(trial, "guest", "SRV(t0,space=32766), UAV(u0,space=32766)", args.dxc)
        host = root_signature(trial, "host", "DescriptorTable(SRV(t0,space=32766), UAV(u0,space=32766))", args.dxc)
        host_parts = parts(host.read_bytes())
        expected = {}
        cases = [("remapped", 31, False), ("already_marked", 31, False), ("empty_exec", 31, True),
                 ("last_slot", SLOTS - 1, False), ("unknown", SLOTS, False)]
        for name, destination, masked in cases:
            expected.update(prepare(trial, args, name, destination, masked, guest, host_parts))
        (trial / "cases.txt").write_text("".join(name + "\n" for name, _, _ in cases))
        _, status, fields = run_gpu_guest(ROOT / "tools/reference/execute-shaders/guest.cpp", "heap-bitmap.exe",
                                          trial, args.work, args.proton, args.prefix, args.provider, args.compiler_dir)
        assert status == 0 and fields.get("adapter") == args.adapter, fields
        for name, _, _ in cases:
            assert fields.get(f"{name}_ok") == "1", fields
        for path, reference in expected.items():
            actual = (trial / path).read_bytes()
            assert len(actual) == len(reference), path
            for i, (got, want) in enumerate(zip(actual, reference)):
                if got != want:
                    raise ValueError(f"{path} byte {i}: got {got:#04x}, expected {want:#04x}")
        words = sum(len(data) // 4 for data in expected.values())
        args.output.write_text(json.dumps(dict(adapter=args.adapter, cases=[c[0] for c in cases], matched_words=words)) + "\n")
        print(f"PASS: {len(cases)} cases, {words} words matched")


if __name__ == "__main__":
    main()
