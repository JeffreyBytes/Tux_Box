#!/usr/bin/env python3
"""Run the Lanes indexed heap load as standalone DXIL with per-slot strides and a nonidentity heap map."""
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
from tools.compare_direct_dxil import assemble, parts
from tools.frosty_gpu_guest import run_gpu_guest


def root_signature(directory, name, parameters, dxc):
    source = directory / f"{name}.hlsl"
    source.write_text(f'#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), {parameters}"\n')
    path = directory / f"{name}.rts"
    subprocess.run([dxc, "-T", "rootsig_1_1", "-E", "RS", "-Fo", path, source], check=True)
    return path


def wide_shader():
    # Keep the Lanes program's heap ABI and thread group. This load's byte
    # offset is v1 (4) + s20 (8) + the immediate (12), after scaling v0.
    # The fetch also overwrites its own offset register s9 with descriptor word 1.
    code = [
        0xB0140000 | lanes.HEAP_STRIDE_INPUT_SLOT, 0x8F098514,  # s9 = input slot << 5
        0xF4080201, 0x12000000, 0xBF8CC07F,                    # s[8:11] = heap[s9]; wait
        0x7E020284, 0xBE940388,                                # v1 = 4; s20 = 8
        0xE038300C, 0x14020400, 0xBF8C3F70,                    # load v[4:7], IDXEN|OFFEN
        0xB0140000 | lanes.HEAP_STRIDE_OUTPUT_SLOT, 0x8F158514, # s21 = output slot << 5
        0xF4080601, 0x2A000000, 0xBF8CC07F,                    # s[24:27] = heap[s21]; wait
        0x34120085, 0xE0781000, 0x80060409, 0xBF810000,        # store v[4:7] at v0 * 32; end
    ]
    metadata = [(tag, data) for tag, data in parts(lanes.heap_stride_compute_shader()) if tag != b"DXIL"]
    return lanes.stage_container(0x50060, lanes.image(7, code, [(5, 0, 1, 0, 2)]), metadata)


def prepare(trial, args, name, source, root, host_parts):
    shader = trial / f"{name}.dxbc"
    shader.write_bytes(source)
    blob = trial / f"{name}.dxil"
    command = [args.emitter, shader, "--dxil-out", blob]
    missing = subprocess.run(command, capture_output=True, text=True, check=False)
    assert missing.returncode == 65 and "no known stride" in missing.stderr, missing.stderr
    subprocess.run([*command, "--root", root], check=True)
    rooted = trial / f"{name}-rooted.dxil"
    rooted.write_bytes(assemble(parts(blob.read_bytes()) + host_parts))
    signed = trial / f"{name}.cso"
    subprocess.run([args.dxv, rooted, "-o", signed], check=True)
    return signed


def cases(trial, signed, width, byte_offset):
    expected = {}
    threads = lanes.HEAP_STRIDE_THREADS
    src, dst = lanes.HEAP_STRIDE_INPUT_SLOT, lanes.HEAP_STRIDE_OUTPUT_SLOT
    count = max(src, dst) + 1
    for stride in (0, 4, 12, 32):
        name = f"words{width}-stride{stride}"
        mapping = [0] * count
        mapping[src], mapping[dst] = 2, 3
        strides = [8] * count  # The mapped slot carries a different stride.
        strides[src] = stride
        data = [0x12340000 + i for i in range(threads * 8 + byte_offset // 4 + width)]
        output = [0xdeadbeef] * (threads * lanes.HEAP_STRIDE_RECORD_BYTES // 4)
        bindings = []
        for i, (kind, words) in enumerate([("srv_raw", [count, *mapping]), ("srv_raw", strides),
                                            ("heap@2:srv_raw", data), ("heap@3:uav_raw", output)]):
            (trial / f"{name}.r{i}.e0.seed").write_bytes(struct.pack(f"<{len(words)}I", *words))
            bindings.append(f"{kind} buffer 0 1 {4 * len(words)} 1 1 0\n")
        (trial / f"{name}.bind").write_text("".join(bindings))
        (trial / f"{name}.grid").write_text("1 1 1\n")
        (trial / f"{name}.cso").hardlink_to(signed)
        for lane in range(threads):
            write = lane * lanes.HEAP_STRIDE_RECORD_BYTES // 4
            read = (lane * stride + byte_offset) // 4
            output[write:write + width] = data[read:read + width]
        expected[name] = struct.pack(f"<{len(output)}I", *output)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("emitter", "dxc", "dxv", "proton", "prefix", "compiler-dir", "provider", "work", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.work) as tmp:
        trial = Path(tmp).resolve()
        # Console root as augmented by the provider. The guest binds the same
        # registers in a table, then places the mapped descriptors at slots 2 and 3.
        root = root_signature(trial, "guest", "SRV(t0,space=32766), SRV(t1,space=32766)", args.dxc)
        host = root_signature(trial, "host", "DescriptorTable(SRV(t0,numDescriptors=2,space=32766))", args.dxc)
        host_parts = parts(host.read_bytes())
        expected = {}
        for name, source, width, offset in [("lanes", lanes.heap_stride_compute_shader(), 1, 0),
                                            ("wide", wide_shader(), 4, 24)]:
            blob = prepare(trial, args, name, source, root, host_parts)
            expected.update(cases(trial, blob, width, offset))
        (trial / "cases.txt").write_text("".join(f"{name}\n" for name in expected))
        _, status, fields = run_gpu_guest(ROOT / "tools/reference/execute-shaders/guest.cpp", "heap-stride.exe",
                                          trial, args.work, args.proton, args.prefix, args.provider, args.compiler_dir)
        assert status == 0 and fields.get("adapter") == args.adapter, fields
        for name, want in expected.items():
            assert fields.get(f"{name}_ok") == "1", fields
            assert (trial / f"{name}.u3.e0.bin").read_bytes() == want, name
        words = sum(len(want) // 4 for want in expected.values())
        args.output.write_text(json.dumps(dict(adapter=args.adapter, cases=list(expected), matched_words=words)) + "\n")
        print(f"PASS: {len(expected)} cases, {words} words matched")


if __name__ == "__main__":
    main()
