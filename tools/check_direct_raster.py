#!/usr/bin/env python3
"""Draw a fullscreen triangle with directly translated RDNA2 vertex and pixel programs."""
import argparse
import json
import re
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.lanes.raster_fixture import SAMPLER_PIXEL_CODE, SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
from examples.lanes.raster_fixture import PIXEL_CODE, PIXEL_RESOURCES, PIXEL_USED, PIXEL_USER
from examples.lanes.raster_fixture import constants_pixel, container, image, pixel, signature, validation
from tools.frosty_gpu_guest import run_gpu_guest
from tools.reference.portable_link_fixture import VERTEX_CODE


def program(stage, code, inputs, outputs, enabled=0, depth_control=0, wave32=False, user=(), used=(), bindings=(), features=0, root=None):
    data = bytearray(image(7 if stage else 5, code, user, used, inputs=enabled))
    if wave32:
        struct.pack_into("<I", data, 0x68 + 0x14, 1 << 5)
    if depth_control:
        struct.pack_into("<I", data, 0x68 + 0x18c, depth_control)
    parts = [
        (b"ISGN", signature(inputs)), (b"OSGN", signature(outputs)), (b"PSV0", validation(stage, bindings)),
    ]
    if root is not None:
        parts.append((b"RTS0", root))
    if features:
        parts.append((b"SFI0", struct.pack("<Q", features)))
    return container(stage << 16 | 0x60, data, parts)


def survivor_execz_program(empty=True, predicate=False):
    # Removed lanes and survivors are disjoint. A write in their
    # intersection leaves v8 intact even with an undefined VGPR source.
    # The SGPR write still executes, and EXECZ sees the surviving wave.
    live = [0xbe84047e, 0xbe80047e, 0x7e100f02, 0x360c1081,
            0x7da40c80, 0x8a847e04, 0xbf840000, 0x87fe047e if empty else 0xbefe0404, 0x7e100363, 0xbe860387,
            0x8afe7e00, 0x87fe047e, 0xbf880001, 0x4a0e1006,
            0xbefe0404, 0xf800180f, 0x07070707, 0xbf810000]
    if predicate:
        # VCC selects the upper pair in each four-pixel group. CMPX changes
        # EXEC, and a later SAVEEXEC still reads those original predicate bits.
        live[4:4] = [0x360e1082, 0x7d8a0e80]
        restore = live.index(0xbefe0404)
        live[restore:restore] = [0xbe8a246a, 0x7e0e029f, 0xbefe040a]
    branch = live.index(0xbf840000)
    live[branch] |= len(live) - branch - 1
    live.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
    return program(0, live, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def uniform_loop_program(increment=0x4a121281):
    # Full quads accumulate fragment X for two or three iterations. The
    # counter and draw constant agree across the wave on every back edge.
    code = (0xbe94047e, 0xbefe0a7e, 0x7e0c0f02, 0x7e120280, 0x7e140287, 0x7e160208,
            0x4a161682, 0x4a141506, increment, 0x7d86130b, 0x87ea6a7e, 0xbf86fffb,
            0xbefe0414, 0xf800180f, 0x090a090a, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
                   user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def guarded_scalar_program(export_value=()):
    # Quads with x & 4 clear skip both the scalar write and its vector use.
    code = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e10028b, 0x7daa0c80, 0xbf880002,
            0xbe800397, 0x7e100200, 0xbefe0414, *export_value, 0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def guarded_first_lane_program(source=0x7e120297, export_value=()):
    # Some quads skip the entire arm. Within an active quad every selected
    # lane supplies the same first-lane value, which only that arm consumes.
    code = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e10028b, 0x7daa0c80, 0xbf880003,
            source, 0x7e000509, 0x7e100200, 0xbefe0414, *export_value,
            0xf800180f, 0x08080808, 0xbf810000)
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102)


def uniform_subset_kill_program(comparison_source=0x7e120c08, write=0x7e140297, expand=True):
    # A uniform float decides whether every selected lane survives or
    # every selected lane is removed. The complement keeps its old color.
    code = [0xbe820397, 0xbe84047e, 0x7e0c0f02, 0x360c0c81, comparison_source, 0x7e14028b,
            0x7d8a0c80, 0xbe80246a, 0xbf880000, 0x7c0a1280, 0x87ea6a7e, 0xbf870000,
            0x8a847e04, 0xbf840000]
    if expand:
        code.append(0xbe820a04)
    code.append(0x87fe027e if expand else 0x87fe047e)
    code[11] |= len(code) - 12
    code.append(write)
    code[8] |= len(code) - 9
    if expand:
        code.append(0xbe820a04)
    code.extend((0x87fe0200 if expand else 0x87fe0400, 0x87fe047e, 0xf800180f, 0x0a0a0a0a, 0xbf810000))
    code[13] |= len(code) - 14
    code.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
    return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
        user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])


def flat_half_program(stage):
    # The signature names a half, while PSV assigns a full, noninterpolated
    # parameter channel. The guest can read both the word and its low half.
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    vertex_id = ("SV_VertexID", 0, 6, 1, 0, 1, 1)
    attribute = ("TEXCOORD", 0, 0, 6, 1, 1, 1)
    target = ("SV_Target", 0, 64, 1, 0, 15, 0)
    if stage:
        inputs, outputs = [vertex_id], [position, attribute]
        # Each vertex exports a different word. Vertex zero supplies P0.
        code = (*VERTEX_CODE[:9], 0x4a1000ff, 0x3f803400, 0xf80000cf, 0x07060504,
                0xf8000a01, 8, 0xbf810000)
    else:
        inputs, outputs = [attribute], [target]
        code = (0xc8020002, 0x7e0216f9, 0x00040600, 0x7e0416f9, 0x00050600,
                0xf800180f, 0x00020100, 0xbf810000)
    psv = bytearray(validation(stage))
    psv[32:34] = bytes([len(inputs), len(outputs)])
    psv[35:37] = bytes([1 + max(row[4] for row in rows) for rows in (inputs, outputs)])
    names = b"\0TEXCOORD\0\0\0"
    psv.extend(struct.pack("<I", len(names)) + names + struct.pack("<3I", 1, 0, 16))
    for _, _, system, kind, register, mask, _ in inputs + outputs:
        psv.extend(struct.pack("<2I8B", int(system == 0), 0, 1, register, 0x40 | mask.bit_count(),
                               {0: 0, 1: 3, 6: 1, 64: 16}[system], kind, int(system == 0), 0, 0))
    return container(stage << 16 | 0x60, image(7 if stage else 5, code, [], []), [
        (b"ISGN", signature(inputs)), (b"OSGN", signature(outputs)), (b"PSV0", psv)])


def geometry_code():
    # A geometry invocation receives the three input offsets in v0/v1.
    # Read their positions through LDS, resize the triangle, then emit it.
    geometry = [0x9400ff03, 0x00080008, 0x92fe8000, 0xbf06c000, 0x85fe7ec1,
                0xd7650002, 0x000100c1, 0xd7660002, 0x000204c1,
                0xd543000c, 0x000a04b0,  # v12 = 48 * lane + s2
                0x341a0082, 0x361a1aff, 0x3fffc, 0x2c1c008e, 0x361c1cff, 0x3fffc,
                0x341e0282, 0xbe910380, 0xf4080108, 0xfa000040, # descriptor s[4:7] from s16 + 64
                0xf4240102, 0xfa000000]  # load X and Y offsets
    for vertex in range(3):
        pair = vertex * 0x404
        geometry.extend((0xd8dc0100, 0x0400000d + vertex, 0xd8dc0302, 0x0600000d + vertex,
                         0xd54b0004, 0x00120813, 0xd54b0005, 0x00160a13,
                         0xd8380100 + pair, 0x0005040c, 0xd8380302 + pair, 0x0007060c, 0xbf900022))
    geometry.extend((0xbf900012, 0xbf900003, 0xbf810000))
    return geometry


def geometry_root(visibility=4, kind=2, offset=2, flags=0):
    # Parameter zero holds the CBV at physical table element two. Parameter
    # one supplies the scale. The application uses different host registers.
    return struct.pack("<23I", 2, 2, 24, 0, 0, flags, 0, visibility, 48, 1, 4, 80, 1, 56,
                       kind, 1, 37, 4, 0, offset, 51, 7, 1)


def geometry_program(geometry, root=None):
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    info = bytearray(validation(2, [[2, 2, 6, 6], [2, 1, 502, 502]]))
    struct.pack_into("<3I", info, 4, 3, 5, 1)  # triangle input, triangle strip output, stream zero
    struct.pack_into("<H", info, 30, 3)
    location = 0x30b if root is None else 0x10b
    parts = [(b"ISGN", signature([(*position[:-1], 15)])), (b"OSGN", signature([position])), (b"PSV0", info)]
    if root is not None:
        parts.append((b"RTS0", root))
    return container(0x20060, image(3, geometry,
        [[3, 16, 1, 6, 8], [0, 0, 1, 502, location]],
        [[0x302, 16, 6, 0, 0x804], [2, 0, 502, 0, location << 8 | 4]]), parts)


def raw_vertex_program(*, condition=None, position_arms=None, after_arms=(), skip_empty=True, position_select=None, packed_position=None, root=None,
                       user=None, used=None, bindings=None, extent=0xbe9203c1, format_word=0x11014fac):
    # Assemble a byte-address SRV from the root GPU address in s10:s11.
    # Each vertex fetches four position words at a 16-byte offset.
    code = (0x8811ff0b, 0x10000, 0xbe90030a, extent, 0xbe9303ff, format_word, 0x34000084,
            0xe0381000, 0x80040400, 0xbf8c3f70, 0xf80008cf, 0x07060504, 0xbf810000)
    if packed_position is not None:
        # Two signed normalized halves supply XY, or four normalized bytes supply XYZW.
        fetch = (0xe8c11000, 0x80040400, 0x7e0c0280, 0x7e0e02f2) if packed_position == "snorm" else (0xe9c31000, 0x80040400)
        code = (*code[:7], *fetch, *code[9:])
    if condition is not None:
        # A uniform buffer word selects EXEC or zero. The same mask drives an
        # explicit vector select and a VCC branch after the buffer read.
        code = (*code[:-3], 0xf4200208, 0xfa000030, 0xbf8cc07f, 0xbf078008, 0x8594807e,
                *condition, 0x061008f0, 0xd5010004, 0x00521104, 0x87ea147e, 0xbf860001,
                0x060a0af0, *code[-3:])
    if position_arms is not None:
        # Vertex 1 has byte offset 16. Each arm defines the exported X from
        # scratch, so the join must preserve the value written by that vertex.
        first, second = position_arms
        # A one-armed branch starts with the fetched X as its default.
        default = (0x7e120304,) if second is None else ()
        def arm(body):
            return (0xbf880000 | len(body), *body) if skip_empty else body
        alternate = () if second is None else (0x8afe7e14, *arm(second))
        code = (*code[:-3], *default, 0xbe94047e, 0x7da40090, *arm(first),
                *alternate, 0xbefe0414, *after_arms,
                0xf80008cf, 0x07060509, 0xbf810000)
    if position_select is not None:
        # The SGPR pair holds one comparison bit per vertex. Select X using
        # that vertex's bit, keeping the fetched Y, Z and W.
        code = (*code[:-3], 0xd4c20014, 0x00020090, *position_select, 0xd5010009, 0x0051e0f3,
                0xf80008cf, 0x07060509, 0xbf810000)
    return program(1, code, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [("SV_Position", 0, 1, 3, 0, 15, 0)],
                   user=[[1, 0, 2, 7, 10]] if user is None else user,
                   used=[[0x100, 0, 7, 1, 0xa04]] if used is None else used,
                   bindings=[[4, 3, 7, 7]] if bindings is None else bindings, root=root)


def heap_vertex_code():
    # Select a 32-byte descriptor, load one bias word and a 16-byte vertex,
    # then add the bias to X. The scalar load reuses the root index register.
    return [0xbe800309, 0xbe810380, 0x8f028508, 0xf4080400, 0x04000000,
            0xf4200208, 0xfa000030, 0x34000084, 0xe0381000, 0x80040400,
            0xbf8c0000, 0x06080808, 0xf80008cf, 0x07060504, 0xbf810000]


def heap_vertex_program(code):
    return program(1, code, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [("SV_Position", 0, 1, 3, 0, 15, 0)],
                   user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]], used=[[2, 0, 500, 0, 0x804]],
                   bindings=[[2, 0, 500, 500]], features=1 << 25)


def raw_vertex_root(kind=3, visibility=1, flags=0):
    return struct.pack("<12I", 2, 1, 24, 0, 0, flags, kind, visibility, 36, 11, 5, 0)


def merged_vertex_code():
    # ES receives its fetch address in s12:s13 and the next stage in s6:s7.
    # Each lane writes its position and varying to its own 32-byte LDS record.
    return [0x9417ff03, 0x80000, 0x92fe8017, 0xbf06c017, 0x85fe7ec1,
            0xbe97030d, 0x870dff0d, 255, 0xbe8c210c, 0xbe980406,
            0x9386ff03, 0x40018, 0x8f068b06, 0xd7650002, 0x000100c1,
            0xd7660002, 0x000204c1, 0xd543000f, 0x00194102,
            0x7e160280, 0x7e1802f2, 0xd9380100, 0x000b090f, 0xd9340010,
            0x00000d0f, 0xbe860418, 0xbe8d0317, 0xbf8a0000, 0xbe802018, 0xbf810000]


def vertex_store_code(selected):
    work = (0xf4080404, 0xfa000000, 0x7e02028e, 0xbf8cc07f, 0xe0702000, 0x80040100)
    return [0xbe890380, 0xbe8c047e, 0x7da40080 + selected, 0xbf880000 + len(work),
            *work, 0xbefe040c, *VERTEX_CODE[:9], 0xf80008cf, 0x07060504, 0xbf810000]


def vertex_store_program(code):
    return program(1, code, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [("SV_Position", 0, 1, 3, 0, 15, 0)],
                   user=[[3, 0, 1, 18, 8]], used=[[0x303, 0, 18, 4, 0x804]], bindings=[[8, 1, 18, 18]])


def masked_sample_code(select):
    sample = SAMPLER_PIXEL_CODE.index(0xf09c0108)
    body = (*SAMPLER_PIXEL_CODE[2:10], 0xf0940108, 0x00a10703)
    return [*SAMPLER_PIXEL_CODE[:2], 0x7e0c0f02, 0x36020c83, 0x7e0e0287,
            0x100804f0, 0x7e0a02f0, 0x7e0602f2, 0xd4c2000c, 0x02020280 + select,
            0xbe8c240c, 0xbf880000 + len(body), *body, 0xbefe040c, *SAMPLER_PIXEL_CODE[sample + 2:]]


def masked_compare_code(select, *, after_restore=()):
    # The first comparison writes VCC. The second reuses the scalar pair that held
    # the texture descriptor. Each selected lane combines the two results.
    body = (*SAMPLER_PIXEL_CODE[2:4], 0x7d820c88, 0xf0000108, 0x00010404, 0xbf8c3f70,
            0xd4c10004, 0x02020885, 0x8784046a, 0xd5010007, 0x00112e8b)
    return (*SAMPLER_PIXEL_CODE[:2], 0x7e0c0f02, 0x36020c83, 0x7e080281, 0x7e0a0281,
            0x7e0e0287, 0xbe8c047e, 0x7da40280 + select, 0xbf880000 + len(body),
            *body, 0xbefe040c, *after_restore, 0xf8001801, 7, 0xbf810000)


def programs(packed=False):
    position = ("SV_Position", 0, 1, 3, 0, 15, 0)
    varying = ("TEXCOORD", 0, 0, 3, 1, 15, 0)
    target = ("SV_Target", 0, 64, 1, 0, 15, 0)
    # Export the position, then use v_fma_f32 to map its X coordinate to [0, 1].
    # Both parameter registers share the semantic name and have different indices.
    position_code = (*VERTEX_CODE[:9], 0xf80000cf, 0x07060504, 0xd54b0004, 0x03c1e104)
    vs = (*position_code, 0xf800020f, 0x07060504, 0xf8000a1f, 0x07060504, 0xbf810000)
    # Perspective-center I/J occupy v0:v1, fragment X/Y occupy v2:v3.
    ps = (0xc8100000, 0xc8110001, 0xc8140100, 0xc8150101,
          0xf800180f, 0x05040302, 0xbf810000)
    constant = (0x7e000297, 0x7e0202ae, 0x7e0402ff, 67, 0x7e0602ff, 89,
                0xbf800000, 0xbf800000, 0x5e080300, 0x5e0a0702, 0xf8001c0f, 0x00000504, 0xbf810000)
    vs_outputs = [position, varying, ("TEXCOORD", 1, 0, 3, 2, 15, 0)]
    ps_inputs = [(*position[:-1], 3), (*varying[:-1], 3)]
    if packed:
        # Two float semantics share one register. Two half semantics share the
        # register 8 and are both exported in one hardware parameter word.
        vs_outputs = [("TEXCOORD", 1, 0, 3, 1, 2, 0), ("TEXCOORD", 0, 0, 3, 1, 1, 0),
                      ("COLOR", 1, 0, 6, 8, 2, 0), ("COLOR", 0, 0, 6, 8, 1, 0), position]
        ps_inputs = [(*e[:-1], e[-2]) for e in vs_outputs]
        # The low half truncates a positive offset just below one binary16 ULP.
        # The high varies from 1 to 1 + 20/1024 across the triangle.
        vs = (*position_code, 0x061408ff, 0x3f801c00, 0x7e1802ff, 0x3f828000, 0x021618f2, 0x5e10170a,
              0xf8000203, 0x00000406, 0xf8000a11, 8, 0xbf810000)
        # Interpolate attr0.y and both halves of attr1.x. P2 replaces just
        # the low half of its destination, whose high half holds a sentinel.
        ps = (0xc8100100, 0xc8110101, 0x7e0a02ff, 0xabcd7654, 0x7e0c02ff, 0x12344321,
              0xd7420009, 0x02020001, 0xd75a0005, 0x04260201,
              0xd7420009, 0x02020101, 0xd75a0006, 0x04260301,
              0xf800180f, 0x06050402, 0xbf810000)
        # P1 and P2 alias in the first pair. The second writes a fresh register.
        # Both low halves are consumed by a conversion that overwrites the word.
        converted = (0xd7420005, 0x02020001, 0xd75a0005, 0x04160201, 0x7e0a1705,
                     0xd7420009, 0x02020101, 0xd75a0006, 0x04260301, 0x7e0c1706,
                     0xf800180f, 0x06050302, 0xbf810000)
    shaders = {
        "vertex": program(1, vs, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], vs_outputs),
        "copy": program(0, ps, ps_inputs, [target], enabled=0x302),
        "inplace": program(0, converted, ps_inputs, [target], enabled=0x302) if packed else program(0, constant, [], [target]),
    }
    if packed:
        # RDNA2 stores the two vertex differences in binary16 before P1/P2.
        # 1 -> -3.005859375 has an inexact difference, rounded to -4.0078125.
        wide_vs = tuple(0xc0406000 if w == 0x3f828000 else w for w in vs)
        shaders["wide_vertex"] = program(1, wide_vs, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], vs_outputs)
        shaders["half_delta"] = shaders["copy"]
        # Set FP_ROUND16_64 to RTZ, issue both P1s, then retire P2s in reverse.
        rtz = (0xba800881, 3, *ps[:6], 0xd7420009, 0x02020001, 0xd742000a, 0x02020101,
               0xd75a0006, 0x042a0301, 0xd75a0005, 0x04260201, *ps[-3:])
        shaders["half_rtz"] = program(0, rtz, ps_inputs, [target], enabled=0x302)
        # Both P2 destinations start uninitialized. Take only their low halves.
        consumers = (*rtz[:2], *rtz[8:-3], 0xd7110007, 0x00020d05,
                     0xcc200008, 0x1a020d05, 0x7e0c1706, 0xf800180f, 0x06080702, 0xbf810000)
        shaders["half_consumers"] = program(0, consumers, ps_inputs, [target], enabled=0x302)
        # The second hardware color export feeds the second declaration, SV_Target2.
        sparse = (*constant[:6], 0xf800000f, 0x03020100, 0xf800181f, 0x00010203, 0xbf810000)
        shaders["sparse"] = program(0, sparse, [], [target, ("SV_Target", 2, 64, 1, 2, 15, 0)])
    else:
        # A fetch-shader call populates four VGPRs for each live input row.
        # The unused COLOR between the two live rows occupies no guest VGPRs.
        fetched = (0xbe842104, 0x7e0c0280, 0x7e0e02f2, 0xf80000cf, 0x07060504,
                   0xf8000a03, 0x00000908, 0xbf810000)
        ia = [("POSITION", 0, 0, 3, 0, 3, 3), ("COLOR", 0, 0, 1, 3, 1, 0),
              ("TEXCOORD", 1, 0, 3, 7, 3, 3)]
        shaders["fetch_vertex"] = program(1, fetched, ia, [position, ("TEXCOORD", 0, 0, 3, 1, 3, 0)])
        shaders["fetched"] = program(0, ps, [ps_inputs[0], ("TEXCOORD", 0, 0, 3, 1, 3, 3)], [target], enabled=0x302)
        shaders["merged_vertex"] = program(1, merged_vertex_code(), ia, [position, ("TEXCOORD", 0, 0, 3, 1, 3, 0)])
        shaders["merged_fetched"] = shaders["fetched"]
        shaders["snorm_vertex"] = raw_vertex_program(packed_position="snorm")
        shaders["unorm_vertex"] = raw_vertex_program(packed_position="unorm")
        shaders["raw_vertex"] = raw_vertex_program()
        shaders["heap_raw_vertex"] = heap_vertex_program(heap_vertex_code())
        descriptor = heap_vertex_code()[:5]
        for name, read in (("heap_float_vertex", (0xe00c2000, 0x80040400, 0xbf8c3f70)),
                           ("heap_uint_vertex", (0xe0002000, 0x80040800, 0xbf8c3f70,
                                                 0x7e080d08, 0x100808ff, 0x3d800000, 0x060808f3,
                                                 0x7e0202ff, 0xc0400000, 0x7d840082, 0x020a02f2,
                                                 0x7e0c0280, 0x7e0e02f2))):
            # Float records supply the position directly. Unsigned elements
            # encode X in sixteenths and vertex ID supplies the other coordinates.
            shaders[name] = heap_vertex_program((*descriptor, *read, 0xf80008cf, 0x07060504, 0xbf810000))
        shaders["select_vertex"] = raw_vertex_program(position_select=())
        # Union vertices 0 and 1, then intersect with the nonzero vertices.
        # Only vertex 1 receives the positive X coordinate.
        shaders["mask_logic_vertex"] = raw_vertex_program(position_select=(
            0x7d840080, 0x88946a14, 0x7d8a0080, 0x8794146a))

        shaders["xor_vertex"] = raw_vertex_program(position_select=(0x7d840080, 0x88946a14, 0x89946a14))

        shaders["complement_vertex"] = raw_vertex_program(position_select=(
            0xd4c50014, 0x00020090, 0x8994c114))

        shaders["uniform_compare_vertex"] = raw_vertex_program(condition=(
            0xd4c20014, 0x00010008, 0x8aea147e, 0x8594807e))
        shaders["offset_vertex"] = raw_vertex_program(position_arms=((0x4e12008f, 0x7e120d09, 0x101212f0), None))
        # Each arm writes its own scalar immediate before the vertex reads it.
        shaders["arm_scalar_vertex"] = raw_vertex_program(position_arms=(
            (0xbe8203f0, 0x7e120202), (0xbe8203f3, 0x7e120202)))
        shaders["unskipped_vertex"] = raw_vertex_program(
            position_arms=((0x7e1202f0,), (0x7e1202f3,)), skip_empty=False)
        shaders["arms_vertex"] = raw_vertex_program(position_arms=((0x7e1202f0,), (0x7e1202f3,)))
        shaders["mask_raw_vertex"] = raw_vertex_program(condition=())
        # Convert the uniform reciprocal and use its high product to recover SCC.
        shaders["reciprocal_vertex"] = raw_vertex_program(condition=(
            0x7e120e08, 0x4a121281, 0x7e120d09, 0x7e125709, 0x0e1212f4,
            0x7e120f09, 0x7e120509, 0x9a89ff09, 0x80000000, 0xbf068009, 0x8594807e))
        # Complement the saved mask. Each uniform arm writes a different VGPR
        # value, then a first-lane read rebuilds the original scalar condition.
        shaders["first_vertex"] = raw_vertex_program(condition=(
            0x8aea147e, 0xbf860002, 0x7e120280, 0xbf820001, 0x7e120281,
            0x7e140309, 0x7e12050a, 0xbf068109, 0x8594807e,
        ))
        shaders["rooted_raw_vertex"] = raw_vertex_program(root=raw_vertex_root())
        # Read a fixed R32_FLOAT texture through its UAV descriptor.
        texel = (*SAMPLER_PIXEL_CODE[:4], 0x7e080281, 0x7e0a0281, 0xf0000108, 0x00010604,
                 0xbf8c3f70, 0xf8001801, 6, 0xbf810000)
        shaders["uav_texel"] = program(0, texel, [], [(*target[:5], 1, 0)], user=SAMPLER_PIXEL_USER,
                                       used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        # Store one float4 at each covered pixel and export the X position.
        store = (*SAMPLER_PIXEL_CODE[:4], 0x7e0c0f02, 0x7e0e0f03, 0x7e0802f4, 0x7e0a02ff, 0x40400000,
                 0xf0201f08, 0x00010206, 0xf8001801, 2, 0xbf810000)
        shaders["uav_store"] = program(0, store, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                       user=SAMPLER_PIXEL_USER, used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        # The NSA word supplies Y separately. Swap X and Y so a lowering
        # that reads the consecutive VGPR instead writes the wrong texel.
        swapped = (*store[:9], 0xf0201f0a, 0x00010207, 0xfafbfc06, *store[11:])
        shaders["uav_store_nsa"] = program(0, swapped, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                           user=SAMPLER_PIXEL_USER, used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        guarded_store = (*store[:9], 0x36100c81, 0xbe94047e, 0x7daa1080, 0xbf880002,
                         *store[9:11], 0xbefe0414, *store[11:])
        shaders["uav_store_mask"] = program(0, guarded_store, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                            user=SAMPLER_PIXEL_USER, used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]])
        shaders["raw_table"] = pixel()
        # All helper and covered lanes read the same dword. Restore coverage
        # before taking the first lane and exporting its value.
        first_buffer = (0xbe8a047e, 0xbefe0a7e, *PIXEL_CODE[:8], 0xbefe040a,
                        0x7e180500, 0x7e00020c, *PIXEL_CODE[8:])
        shaders["first_buffer"] = program(0, first_buffer, [position], [(*target[:5], 1, 0)],
                                          user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        # Odd columns issue a raw SRV load. Even columns retain the sentinel.
        guarded_raw = (*PIXEL_CODE[:5], 0x7e080289, 0x7e100f02, 0x36021081, 0xbe8c047e, 0x7daa0280,
                       0xbf880002, 0xe0300000, 0x80010400, 0xbefe040c, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["guarded_raw"] = program(0, guarded_raw, [(*position[:-1], 1)], [target], enabled=0x102,
                                        user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        # A two-word scalar read starts at byte four and crosses an element
        # boundary in the structured view. Only odd columns receive it.
        scalar_read = (*guarded_raw[:10], 0xbf880003, 0xf4240402, 0xfa000004, 0x7e080211, *guarded_raw[13:])
        for name, shape, kind in (("guarded_scalar_raw", 1, 4), ("guarded_scalar_struct", 8, 5)):
            shaders[name] = program(0, scalar_read, [(*position[:-1], 1)], [target], enabled=0x102, user=PIXEL_USER,
                                    used=[[0x300, 16, 3, shape, 0x10904]], bindings=[[kind, 2, 3, 3]])
        # Load a dword through the descriptor and return its byte count alongside it.
        count_code = (*PIXEL_CODE[:8], 0x7e020206, 0xf8001803, 0x0100, 0xbf810000)
        shaders["raw_count"] = program(0, count_code, [position], [(*target[:5], 3, 0)],
                                       user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        # Read two packed elements eight bytes apart. The address aliases the
        # first destination, so every component must use the original address.
        for name, encoding in (("raw_rgb10a2", 0xe9931000), ("raw_rgba8", 0xe9e31000), ("raw_rgba16", 0xea2b1000),
                               ("raw_unorm8", 0xe9c31000), ("raw_unorm16", 0xe8b91000), ("raw_snorm16", 0xe8c11000)):
            code = (*PIXEL_CODE[:5], 0x7e000f02, 0x36000081, 0x34000083, encoding, 0x80010000,
                    0xbf8c3f70, 0xf800180f, 0x03020100, 0xbf810000)
            if name in ("raw_snorm16", "raw_unorm16"):
                code = (*code[:-3], 0x7e040280, 0x7e060280, *code[-3:])  # only XY were loaded
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102,
                                    user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)
        for name, sample in (("sample_zero", 0xf09c0108), ("sample_auto", 0xf0800108)):
            code = tuple(sample if word == 0xf09c0108 else word for word in SAMPLER_PIXEL_CODE)
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        sample_at = SAMPLER_PIXEL_CODE.index(0xf09c0108)
        # Pairs of pixel columns select successive cube faces. Alternating
        # X and Y pick all four texel centers of each face.
        cube = (*SAMPLER_PIXEL_CODE[:10], 0x7e000f02, 0x7e020f03, 0x2c0c0081, 0x260c0c85,
                0x7e0c0d06, 0x36080081, 0x360a0281, 0x7e080d04, 0x7e0a0d05, 0x100808f0,
                0x100a0af0, 0x060808ff, 0x3fa00000, 0x060a0aff, 0x3fa00000, 0xbf8cc07f,
                0xf09c0118, 0x00a10704, *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_cube"] = program(0, cube, [(*position[:-1], 3)], [(*target[:5], 1, 0)], enabled=0x302,
                                         user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # A one-texel X derivative gives LOD zero. A bias of one selects the
        # distinct 1x1 mip, while zero preserves the two base-level columns.
        for name, bias in (("sample_bias", 0x7e0602f2), ("sample_bias_zero", 0x7e060280)):
            code = (*SAMPLER_PIXEL_CODE[:sample_at], 0x100804f0, bias, 0xf0940108, 0x00a10703,
                    *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # Only column one of each four-column group samples. A neighbor's
        # coordinate supplies the derivative that selects the second mip.
        for name, select in (("sample_masked", 1), ("sample_masked_empty", 4)):
            shaders[name] = program(0, masked_sample_code(select), [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # A compare changes EXEC before the descriptor load. The fetch
        # overwrites its coordinate VGPR in the selected columns only.
        for name, select in (("sample_masked_texel", 1), ("sample_masked_texel_empty", 4)):
            body = (*SAMPLER_PIXEL_CODE[2:4], 0xf0000108, 0x00010404)
            code = (*SAMPLER_PIXEL_CODE[:2], 0x7e0c0f02, 0x36020c83, 0x7e080281, 0x7e0a0281,
                    0xbe8c047e, 0x7da40280 + select, 0xbf880000 + len(body), *body, 0xbefe040c,
                    0xf8001801, 4, 0xbf810000)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        for name, select in (("sample_masked_compare", 1), ("sample_masked_compare_empty", 4)):
            code = masked_compare_code(select)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [(*target[:5], 1, 0)], enabled=0x102,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # Moving half a texel per pixel gives unclamped LOD -1. The sampler
        # clamps to level zero. Both query components are packed in DMASK order.
        lod = (*SAMPLER_PIXEL_CODE[:sample_at], 0x100804ff, 0x3e800000, 0xf1800308, 0x00a10704,
               0xf8001803, 0x0807, 0xbf810000)
        shaders["sample_lod"] = program(0, lod, [(*position[:-1], 1)], [(*target[:5], 3, 0)], enabled=0x102,
            user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        lequal_sampler = tuple(0xb0143092 if w == 0xb0140092 else w for w in SAMPLER_PIXEL_CODE[:sample_at])
        comparison = (*lequal_sampler, 0x7e0602ff, 0x3e800000, 0xf0bc0108, 0x00a10703,
                      *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_compare_zero"] = program(0, comparison, [position], [(*target[:5], 1, 0)], enabled=2,
            user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # Capture the root word before the texture descriptor overwrites s10.
        # Only the full draw samples. The clipped draw exports the initial 7.
        # Vary the scalar argument between 1 and 0 to exercise signed overflow,
        # the zero case of FF1, and a pair whose high word decides equality.
        integer = (0xbe8103ff, 0x80000000, 0x81820801, 0x8503878d, 0x8f049f08, 0xbe851304,
                   0xbe860380, 0xbe870308, 0xbf128006, 0x8506978b, 0x7e000205, 0x7e020203,
                   0x7e040202, 0x300404a1, 0x7e060206, 0xf800180f, 0x03020100, 0xbf810000)
        shaders["integer_flags"] = program(0, integer, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        conditional = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], 0x7e0e0287, 0xbf068010, 0xbf850002,
                       *SAMPLER_PIXEL_CODE[sample_at:])
        shaders["sample_conditional"] = program(0, conditional, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
            used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
            bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        array = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], 0x7e0c0c10, 0xf09c0128, 0x00a10704,
                 *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_array"] = program(0, array, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
            used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
            bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        # Read a texel from the slice selected by the root constant. In A16
        # the slice and mip share one VGPR, with the mip in its upper half.
        for name, operands in (
            ("sample_array_texel", (0x7e080281, 0x7e0a0281, 0x7e0c0210, 0xf0000128, 0x00010704)),
            ("sample_array_texel_mip_half", (0x7e080280, 0x7e0a0210, 0x380a0aff, 0x10000,
                                             0xf0040128, 0xc0010704, 0x7e0e1707)),
        ):
            code = (0xbe90030a, *SAMPLER_PIXEL_CODE[:4], *operands, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
                used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
                bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        # Coordinates are constant across the draw. The explicit gradients
        # select mip one on the full draw and mip zero on the clipped draw.
        gradients = (0x7e100c10, 0x7e120280, 0x7e140280, 0x7e160308)
        for name, instruction in (("sample_grad", (0x7e180304, 0x7e1a0305, 0xf0880108, 0x00a10708)),
                                  ("sample_grad_half", (0x7e1802ff, 0x38003600, 0xf0880108, 0x40a10708)),
                                  ("sample_array_grad", (0xf088012c, 0x00a10708, 0x040b0a09, 0x0805))):
            code = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], *gradients, *instruction, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
                used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
                bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        # Both arms define v7. No value exists before the branch. The empty
        # descriptor path jumps over the load, and both paths reach one export.
        alternative = (0xbe90030a, *SAMPLER_PIXEL_CODE[:sample_at], 0xbf068010, 0xbf850003,
                       *SAMPLER_PIXEL_CODE[sample_at:sample_at + 2], 0xbf820001, 0x7e0e0287,
                       *SAMPLER_PIXEL_CODE[sample_at + 2:])
        shaders["sample_else"] = program(0, alternative, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 0x10a]],
            used=[*SAMPLER_PIXEL_USED, [2, 0, 500, 0, 0x10a04]],
            bindings=[*SAMPLER_PIXEL_RESOURCES, [2, 0, 500, 500]])
        for name, instruction in [
            ("sample_nsa", (0x7e100305, 0x7e0a0280, 0xf09c010a, 0x00a10704, 8)),
            ("sample_offset", (0x7e040281, 0xf0dc010a, 0x00a10702, 0x504)),
            ("sample_half", (0x7e0802ff, 0x38003600, 0x7e0e02ff, 0x1234abcd, 0xf09c0108, 0xc0a10704, 0x7e0e1707)),
        ]:
            code = (*SAMPLER_PIXEL_CODE[:sample_at], *instruction, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        gather = (*SAMPLER_PIXEL_CODE[:sample_at], 0xf11c0108, 0x00a10404, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["sample_gather"] = program(0, gather, [position], [target], enabled=2,
            user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # A quad may contain a single selected lane. Each gather component
        # has an independent previous value in the other three lanes.
        for name, select in (("sample_guarded_gather", 1), ("sample_guarded_gather_empty", 4)):
            setup = (0x7e100287, 0x7e12028b, 0x7e14028d, 0x7e160291,
                     0x7e0c0f02, 0x36020c83, 0xbe8c047e, 0x7da40280 + select)
            gather = (*SAMPLER_PIXEL_CODE[:sample_at], *setup, 0xbf880002, 0xf11c0108, 0x00a10804,
                      0xbefe040c, 0xf800180f, 0x0b0a0908, 0xbf810000)
            shaders[name] = program(0, gather, [(*position[:-1], 1)], [target], enabled=0x102,
                user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        for name, load in [("sample_texel", (0xf0000108, 0x00010704)),
                           ("sample_texel_mip", (0xf0040108, 0x00010704)),
                           ("sample_texel_half", (0xf0000108, 0xc0010704, 0x7e0e1707))]:
            coords = (0x7e0802ff, 0x10001) if name.endswith("half") else (0x7e080281, 0x7e0a0281, 0x7e0c0280)
            code = (*SAMPLER_PIXEL_CODE[:4], *coords, *load, *SAMPLER_PIXEL_CODE[sample_at + 2:])
            shaders[name] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
                                    user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED, bindings=SAMPLER_PIXEL_RESOURCES)
        # The sampler descriptor is slot 1 of a directly indexed sampler heap.
        code = (0xbe82030a, 0xbe830380, *SAMPLER_PIXEL_CODE[:4], 0xf4080501, 0xfa000010,
                *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_heap_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [6, 0, 1, 0, 10]], used=SAMPLER_PIXEL_USED[:1],
            bindings=SAMPLER_PIXEL_RESOURCES[:1], features=1 << 26)
        # Root constant b500 chooses one of two sampler descriptors at draw time.
        code = (0xbe82030a, 0xbe830380, 0x890e8008, 0x8f0e840e, *SAMPLER_PIXEL_CODE[:4], 0xf4080501, 0x1c000000,
                *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_dynamic_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 8], [6, 0, 1, 0, 10]],
            used=[SAMPLER_PIXEL_USED[0], [2, 0, 500, 0, 0x804]], bindings=[SAMPLER_PIXEL_RESOURCES[0], [2, 0, 500, 500]],
            features=1 << 26)
        # A uniform branch loads either sampler slot 1 or 0 into the same SGPRs.
        code = (0xbe82030a, 0xbe830380, 0xbe8e0308, *SAMPLER_PIXEL_CODE[:4], 0xbf06810e, 0xbf840003,
                0xf4080501, 0xfa000010, 0xbf820002, 0xf4080501, 0xfa000000,
                *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_branch_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[*SAMPLER_PIXEL_USER, [0, 0, 1, 500, 8], [6, 0, 1, 0, 10]],
            used=[SAMPLER_PIXEL_USED[0], [2, 0, 500, 0, 0x804]], bindings=[SAMPLER_PIXEL_RESOURCES[0], [2, 0, 500, 500]],
            features=1 << 26)
        # Serialized 1.1 root with an SRV table at t0 space1, b500 root constants,
        # and a directly indexed sampler heap. The sampler offset comes from s9.
        root = struct.pack("<23I", 2, 2, 24, 0, 0, 0x800, 0, 0, 48, 1, 0, 80, 1, 56,
                           0, 1, 0, 1, 0, 0xffffffff, 500, 0, 1)
        code = (0xbe82030a, 0xbe830380, 0x8f0e8409, 0xbe800308, 0xbe810380,
                *SAMPLER_PIXEL_CODE[2:4], 0xf4080501, 0x1c000000, *SAMPLER_PIXEL_CODE[SAMPLER_PIXEL_CODE.index(0x7e0802ff):])
        shaders["sample_root_sampler"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[[3, 0, 1, 0, 8], [0, 0, 1, 500, 0x109], [6, 0, 1, 0, 10]],
            used=[[0x300, 0, 0, 0, 0x808], [2, 0, 500, 0, 0x10904]], bindings=[SAMPLER_PIXEL_RESOURCES[0], [2, 0, 500, 500]],
            features=1 << 26, root=root)
        # A root constant chooses a guest texture descriptor in the resource heap.
        # The rootless binding uses the guest slot directly as its host index.
        code = (0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000, *SAMPLER_PIXEL_CODE[4:])
        shaders["sample_heap"] = program(0, code, [position], [(*target[:5], 1, 0)], enabled=2,
            user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]],
            used=[[2, 0, 500, 0, 0x804], [0x401, 0, 0, 0, 0]],
            bindings=[[2, 0, 500, 500], [1, 0, 0, 0]], features=1 << 25)
        # Load a texel through the root-selected SRV. The float add consumes
        # the loaded channel twice and exposes which descriptor and mip were read.
        for name, operands in (("sample_heap_texel", (0x7e080281, 0x7e0a0281, 0xf0000108)),
                               ("sample_heap_mip", (0x7e080280, 0x7e0a0280, 0x7e0c0281, 0xf0040108))):
            load = (*code[:5], *operands, 0x00010704, 0xbf8c3f70, 0x060e0f07, 0xf8001801, 7, 0xbf810000)
            shaders[name] = program(0, load, [position], [(*target[:5], 1, 0)], enabled=2,
                user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]], used=[[2, 0, 500, 0, 0x804]],
                bindings=[[2, 0, 500, 500]], features=1 << 25)
        shaders["table_constants"] = constants_pixel()
        scratch = (0xba80f814, 0x12340009, 0xba80f815, 0x9876000b,
                   0xb900f814, 0xb901f815, 0x7e000200, 0x7e020201, 0xf800180f, 0x01000100, 0xbf810000)
        shaders["scratch_registers"] = program(0, scratch, [], [target])
        arithmetic = (0xbe880485, 0x87088308, 0x93088408,
                      0xd51a0000, 0x00001080,  # shift s8 left by zero; SRC2 is unused
                      0xd5860000, 0x00000100,  # convert v0; SRC1 and SRC2 are unused
                      0x0e0000f0, 0x560000f2,
                      0x7e025500, 0x7e044901, 0xd54b0003, 0x0401e101, 0xf800180f, 0x03020100, 0xbf810000)
        # Pack X and Y into one dword, then convert each unsigned half to f32.
        word_coords = (0x7e080f02, 0x7e0a0f03, 0x340a0a90, 0x38080b04, 0x7e0c0cf9, 0x00041604,
                       0x7e0e0cf9, 0x00051604, 0xf8001803, 0x0706, 0xbf810000)
        shaders["word_coords"] = program(0, word_coords, [(*position[:-1], 3)], [(*target[:5], 3, 0)], enabled=0x302)
        # Scale the selected low and high unsigned words after converting to float.
        scaled_words = (*word_coords[:5], 0x00044604, word_coords[6], 0x00054604, *word_coords[8:])
        shaders["scaled_words"] = program(0, scaled_words, [(*position[:-1], 3)], [(*target[:5], 3, 0)], enabled=0x302)
        # The selector picks bytes, sign fill, zero and one fill. The last
        # component is the upper word of the unsigned 64-bit product.
        bytes_and_product = (0x7e080f02, 0x380808ff, 0x8f01ab00, 0x7e0a02ff, 0x34de7801,
                             0x7e1002ff, 0x04050700, 0xd7440006, 0x04220905, 0x7e1002ff, 0x090a0c0d,
                             0xd7440007, 0x04220905, 0xd56a0008, 0x02020b04, 0xf8001807, 0x00080706, 0xbf810000)
        shaders["bytes_and_product"] = program(0, bytes_and_product, [(*position[:-1], 1)], [(*target[:5], 7, 0)], enabled=0x102)
        e64 = (0x7e0002f2, 0x7e0202f4, 0xd5070000, 0x00020300, 0xd52b0000, 0x00020300,
               0xf800180f, 0, 0xbf810000)
        shaders["e64"] = program(0, e64, [], [target])
        # VOP3 writes the comparison mask to an SGPR pair, independent of VCC.
        predicate = (0xd4030006, 0x0201e102, 0xd5010004, 0x00190280, 0xd76f0004, 0x020d0904, 0x2608088c,
                     0xf800180f, 0x04040404, 0xbf810000)
        shaders["predicate"] = program(0, predicate, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["flat_half_vertex"] = flat_half_program(1)
        shaders["flat_half_p0"] = flat_half_program(0)
        shaders["flat_p0"] = program(0, (0xc8020002, 0xf800180f, 0, 0xbf810000),
                                     [("TEXCOORD", 0, 0, 1, 1, 1, 1)], [target])
        conditional = (0x7e080281, 0xbf068008, 0xbe820397, 0xbf850001, 0x7e080282,
                       0x8584807e, 0xd5010006, 0x00100504, 0x85038182, 0x7e0e0203,
                       0xf800180f, 0x04070604, 0xbf810000)
        shaders["conditional_alu"] = program(0, conditional, [], [target], user=[[0, 0, 1, 500, 8]],
                                             used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Both branches target a join. The inner comparison is reached only
        # when the outer one falls through. Each skipped write retains its value.
        nested = (0x7e080281, 0x7e0a0282, 0xbf068008, 0xbf850004, 0x7e080283,
                  0xbf068108, 0xbf840001, 0x7e0a0284, 0xf800180f, 0x05040504, 0xbf810000)
        shaders["nested_branch"] = program(0, nested, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        shaders["triangle_geometry"] = geometry_program(geometry_code())
        shaders["rooted_geometry"] = geometry_program(geometry_code(), geometry_root())
        # Each arm exports a different color and ends the program. The early
        # terminal block cannot fall into the second arm.
        early = (0xbf068008, 0xbf850004, 0x7e080282, 0xf800180f, 0x04040404, 0xbf810000,
                 0x7e080283, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["early_return"] = program(0, early, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Both arms export, then reach a shared return. The output values
        # need phis just like ordinary vector registers.
        joined = (*early[:5], 0xbf820003, *early[6:])
        shaders["joined_export"] = program(0, joined, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # VCC is nonempty exactly when the uniform root word is zero or two.
        # Keep both saved coverage predicates live across a scalar comparison.
        # Three crossing forward branches reach four distinct definitions
        # of v4. Every arm then reaches the same render-target export.
        dispatch = (0xbf068008, 0xbf850006, 0xbf068108, 0xbf850006, 0xbf068208, 0xbf850006,
                    0x7e0802a5, 0xbf820005, 0x7e08028b, 0xbf820003, 0x7e080291, 0xbf820001,
                    0x7e08029d, 0xf800180f, 0x04040404, 0xbf810000)
        for name in ("forward_join_low", "forward_join_high"):
            shaders[name] = program(0, dispatch, [], [target], user=[[0, 0, 1, 500, 8]],
                used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # In whole-quad mode an all-or-empty scalar selection agrees even
        # in helper lanes. Its difference from EXEC controls a VCC branch.
        difference = (0xbe8e047e, 0xbefe0a7e, 0xbf068108, 0x858c807e, 0x8aea0c7e, 0xbefe040e,
                      0x7e080286, 0xbf870001, 0x7e080281, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["difference_branch"] = program(0, difference, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        mask_branch = (0x7e080281, 0xbf068008, 0x8584807e, 0xbf068208, 0x8586807e,
                       0x88840604, 0x87ea047e, 0xbf870001, 0x7e080286,
                       0xf800180f, 0x04040404, 0xbf810000)
        shaders["mask_branch"] = program(0, mask_branch, [], [target], user=[[0, 0, 1, 500, 8]],
                                         used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        broadcast = (0x7e080281, 0x7e020208, 0x7d840280, 0x87ea6a7e, 0xbf860001, 0x7e080286,
                     0xf800180f, 0x04040404, 0xbf810000)
        shaders["broadcast_branch"] = program(0, broadcast, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Whole-quad arithmetic broadcasts the same root-derived value to
        # every lane. Reading the guest's first active lane must return it.
        first = (0xbe8a047e, 0xbefe0a7e, 0x7e020c08, 0x080202f2, 0x7e100501, 0xbefe040a, 0x7e080208,
                 0xf800180f, 0x04040404, 0xbf810000)
        shaders["first_uniform"] = program(0, first, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Each converted byte is wave-uniform. Read the four first-lane
        # results after restoring coverage and export their binary32 bits.
        byte_reads = (0xbe8a047e, 0xbefe0a7e, 0x8809ff08, 0x44332210,
                      0x7e082209, 0x7e0a2409, 0x7e0c2609, 0x7e0e2809, 0xbefe040a,
                      0x7e180504, 0x7e1a0505, 0x7e1c0506, 0x7e1e0507,
                      0x7e08020c, 0x7e0a020d, 0x7e0c020e, 0x7e0e020f,
                      0xf800180f, 0x07060504, 0xbf810000)
        shaders["first_bytes"] = program(0, byte_reads, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Read a packed binary16 root value and the median of that value, 0
        # and 1. The root bit distinguishes 1 from the next binary16 number.
        half_median = (0xbe8a047e, 0xbefe0a7e, 0x8809ff08, 0xa5a53c00, 0x7e081609,
                       0xd5570005, 0x104 | (0x80 << 9) | (0xf2 << 18), 0xbefe040a,
                       0x7e180504, 0x7e1a0505, 0x7e08020c, 0x7e0a020d,
                       0xf800180f, 0x05040504, 0xbf810000)
        shaders["first_half_median"] = program(0, half_median, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Odd columns enter the arm. Its comparison changes only their output.
        compare_arm = (0x7e060f02, 0x36080681, 0x7e0c0286, 0xbe8a047e, 0x7daa0880, 0x7d820688,
                       0xd5010006, 0x01a92e8b, 0xbefe040a, 0xf800180f, 0x06060606, 0xbf810000)
        shaders["masked_compare_alu"] = program(0, compare_arm, [(*position[:-1], 1)], [target], enabled=0x102)
        # XOR a VCC predicate for X parity with an SGPR predicate for Y.
        parity = (0x7e0c0f02, 0x7e0e0f03, 0x360c0c81, 0x360e0e81, 0x7d8a0c80, 0xd4c50000, 0x00020e80,
                  0x8980006a, 0xd5010008, 0x00012e8b, 0xf800180f, 0x08080808, 0xbf810000)
        shaders["xor_pixel"] = program(0, parity, [(*position[:-1], 3)], [target], enabled=0x302)
        # Add the population count of X to Y. The unused third VOP3 field
        # names an uninitialized register.
        bit_count = (0x7e0c0f02, 0x7e0e0f03, 0xd7640008, 0x058e0f06,
                     0xf800180f, 0x08080808, 0xbf810000)
        shaders["bit_count"] = program(0, bit_count, [(*position[:-1], 3)], [target], enabled=0x302)
        # A signed scalar minimum sets SCC on a strict comparison. Fragment X
        # selects the low word of a right-shifted 64-bit concatenation.
        shift_min = (0x8109c108, 0x830a8009, 0x850b968b, 0x7e080f02, 0x7e0a02ff, 0x89abcdef,
                     0xd54e0006, 0x04120aff, 0x12345678, 0x7e0e020a, 0x7e10020b, 0xf800180f, 0x04080706, 0xbf810000)
        shaders["shift_min"] = program(0, shift_min, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Each failed equality narrows EXEC. All empty-mask branches share
        # the restore, so each column retains the value of its last live arm.
        cascade = (0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680, 0xbf88000b,
                   0x7e080294, 0xbe8c047e, 0x7daa0681, 0xbf880007, 0x7e08029e, 0xbe8e047e,
                   0x7daa0682, 0xd4c20000, 0x00020683, 0xd5010004, 0x00015080,
                   0xbefe040a, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["mask_cascade"] = program(0, cascade, [(*position[:-1], 1)], [target], enabled=0x102)
        vcc_chain = (*cascade[:5], 0xbf88000a, *cascade[6:9], 0xbf880006, *cascade[10:13], 0x7d840683, 0xd5010004, 0x01a95080, *cascade[17:])
        shaders["mask_cascade_vcc"] = program(0, vcc_chain, [(*position[:-1], 1)], [target], enabled=0x102)
        # Three lanes enter the outer block. Nested masks and their complements
        # partition those lanes before the original coverage is restored.
        nested_masks = (0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680, 0xbf880009,
                        0x7d840681, 0xbe8c246a, 0x7e080294, 0x8afe7e0c, 0x7d840682, 0xbe8e246a,
                        0x7e08029e, 0x8afe7e0e, 0x7e0802a8, 0xbefe040a, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["nested_lane_masks"] = program(0, nested_masks, [(*position[:-1], 1)], [target], enabled=0x102)
        # The prior destination is the third input of an accumulating multiply-add.
        # Root values 1 and 0 put the comparison on opposite sides of the branch.
        accum = (0x7e080c08, 0x7e0a02f2, 0x56080b05, 0x7c0408f4, 0x87ea6a7e, 0x7e0c0297,
                 0xbf870001, 0x7e0c028b, 0xf800180f, 0x06040604, 0xbf810000)
        shaders["uniform_accumulate"] = program(0, accum, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Each incoming scalar branch supplies a different wave-uniform VGPR.
        # A first-lane read and a VCC branch both consume the joined value.
        joined = (0xbe94047e, 0xbefe0a7e, 0x7e080281, 0xbf068008, 0xbf850001, 0x7e080282,
                  0x7e180504, 0x7d840882, 0x7e0a0297, 0xbf870001, 0x7e0a028b,
                  0x7e0c020c, 0xbefe0414, 0xf800180f, 0x05060504, 0xbf810000)
        shaders["uniform_join"] = program(0, joined, [], [target], user=[[0, 0, 1, 500, 8]],
            used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # VCC may contain different bits across a wave. The skipped arm
        # exchanges zero within whole quads and preserves its zero predicate.
        same_arm = (0xbe94047e, 0xbefe0a7e, 0x7e060f02, 0x36080681, 0x36080808, 0x7d8a0880,
                    0x7e0c0280, 0xbf870009, 0x7e0c0280, 0x7e0c02fa, 0xff0cb106,
                    0x7e2202fa, 0xff0c4e06, 0x060c0d11, 0x7c020c80, 0xd5010006, 0x01a98280,
                    0xd5010007, 0x01a92e8b, 0xbefe0414, 0xf800180f, 0x06030706, 0xbf810000)
        shaders["same_vcc_arm"] = program(0, same_arm, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Extract and insert fields in a position-dependent word; include a
        # signed scalar field and negative 16-bit inline arithmetic.
        fields = (0xb0020007, 0xb782fffd, 0xb8020005, 0x7e000f02,
                  0xd7460001, 0x00090900, 0xd5480004, 0x02150501, 0xd54a0005, 0x0406089f,
                  0xd5690006, 0x02020b04, 0xd5580007, 0x041110c1, 0x9383ff02, 0x00020002,
                  0x9404ff02, 0x00030002, 0x4a0c0c03, 0x4a0e0e04, 0xf800180f, 0x07060504, 0xbf810000)
        # Pack the pixel column in byte 3. Both operations select that byte
        # before performing an integer AND or an unsigned-to-float conversion.
        packed_byte = (0xbe80038b, 0x7e080f02, 0x340a0898, 0x360c0af9, 0x03860600,
                       0x7e0e22f9, 0x00030605, 0xf800180f, 0x05040706, 0xbf810000)
        shaders["packed_byte"] = program(0, packed_byte, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["bitfields"] = program(0, fields, [(*position[:-1], 1)], [target], enabled=0x102)
        # Mix four different scalar and vector operands into the result. The
        # three-input ops reuse destinations from earlier instructions.
        tri = (0x7e000f02, 0x7e080285, 0x7e0c0287, 0xd7720004, 0x04014104, 0xd5780005, 0x020e0d04,
               0xd76d0006, 0x02460b04, 0xd5550007, 0x03060b04, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["ternary_int"] = program(0, tri, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["arithmetic"] = program(0, arithmetic, [], [target])
        # A fixed CBV; the four returned dwords begin at byte offset 16.
        cbv = (0xbe890380, 0xf4080004, 0xfa000000, 0xf4280000, 0xfa000010,
               0x7e080200, 0x7e0a0201, 0x7e0c0202, 0x7e0e0203, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["scalar_cbv"] = program(0, cbv, [], [target], user=[[3, 0, 1, 5, 8]],
                                        used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        for name, select in (("masked_cbv", 1), ("masked_cbv_empty", 4)):
            # Four defined vector values survive in the lanes skipping the CBV load.
            init = (0x7e080287, 0x7e0a028b, 0x7e0c028d, 0x7e0e029f)
            body = (*cbv[3:5], *cbv[5:9])
            code = (*cbv[:3], 0x7e100f02, 0x36021083, *init, 0xd4c2000c, 0x02020280 + select,
                    0xbe8c240c, 0xbf880000 + len(body), *body, 0xbefe040c, *cbv[9:])
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102,
                                    user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]],
                                    bindings=[[2, 1, 5, 5]])
        # The two guarded arms load different CBV rows into scratch SGPRs.
        # Both arms initialize the previously unwritten output vector.
        def row(offset, *scalar_ops):
            return (0xf4280400, 0xfa000000 | offset, *scalar_ops, 0x7e080210, 0x7e0a0211, 0x7e0c0212, 0x7e0e0213)
        code = (*cbv[:3], 0x7e100f02, 0x36021083, 0xd4c2000c, 0x02020281, 0xbe8c240c,
                0xbf880008, *row(16, 0xbe910b11, 0x90118111), 0x8afe7e0c, 0xbf880006, *row(0), 0xbefe040c, *cbv[9:])
        shaders["masked_cbv_arms"] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        # Some quads skip the load entirely. Inside selected quads the CBV
        # word chooses which rows to kill. All other covered lanes survive.
        for name, column in (("masked_cbv_kill", 1), ("masked_cbv_kill_empty", 4),
                             ("masked_cbv_kill_twice", 1)):
            code = [*cbv[:3], 0xbe9c047e, 0xbefe0a7e, 0xbe9e047e,
                    0x7e0c0f02, 0x360c0c83, 0x7e0e0f03, 0x360e0e81, 0x7da40c80 | column,
                    0xbf880000, 0xf4200400, 0xfa000000, 0x7d840e10, 0xbe94246a, 0x8a9c7e1c,
                    0xbf840000, 0xbe860a1c, 0x87fe067e, 0xbe860a1c, 0x87fe0614]
            code[11] |= len(code) - 12
            code.extend((0xbe940a1c, 0x87fe141e, 0x7e080297, 0xbefe041c, 0xf800180f, 0x04040404, 0xbf810000))
            code[17] |= len(code) - 18
            code.extend((0xbefe041c, 0xf8001890, 0, 0xbf810000))
            if name.endswith("twice"):
                # v11 is initialized only after the first kill expands its
                # survivors. The second kill can only narrow those quads.
                first_kill = [0x7e120f03, 0x36121283, 0x7da41283, 0x8a9c7e1c, 0xbf840000,
                              0xbefe0a1c, 0xbe9e047e, 0x7e16029f]
                code = [*code[:5], *first_kill, *code[6:]]
                code[9] |= len(code) - 4 - 10
                code[code.index(0x7e080297)] = 0x7e08030b
            shaders[name] = program(0, code, [(*position[:-1], 3)], [target], enabled=0x302,
                user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        # Each pixel changes one bit of its row using complementary EXEC
        # masks. The color records which arm ran, the UAV records the mutation.
        atomics = (0xbe890380, 0xf4080404, 0xfa000000, 0x7e080f02, 0x7e0a0f03, 0xd51a0006, 0x02010304,
                   0x36080881, 0x7e0e028d, 0xbf8cc07f, 0xbe8a047e, 0x7da40880, 0xbf880003,
                   0xe0e82000, 0x80040605, 0x7e0e0287, 0x8afe7e0a, 0xbf880004, 0x7e0c6f06,
                   0xe0e42000, 0x80040605, 0x7e0e028b, 0xbefe040a, 0xf800180f, 0x07070707, 0xbf810000)
        shaders["atomic_mask"] = program(0, atomics, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[3, 0, 1, 18, 8]], used=[[0x303, 0, 18, 4, 0x804]], bindings=[[8, 1, 18, 18]])
        # Only the selected vertex stores a payload at its vertex ID. An empty selection
        # must preserve the entire seeded UAV. All three vertices still rasterize.
        for name, selected in (("store_one_vertex", 1), ("store_empty_vertex", 5)):
            shaders[name] = vertex_store_program(vertex_store_code(selected))
        # The low bit of fragment X chooses a CBV row. A two-dword load at
        # byte offset 12 straddles two rows, with the address VGPR also a result.
        indexed_cbv = (0xbe890380, 0xf4080004, 0xfa000000, 0x7e080f02, 0x36000881,
                       0x7e0a02ff, 0x10000000, 0x7d820887, 0x02000b00, # x >= 8: large index
                       0x7e0a02ff, 4095, 0x7d82088b, 0x02000b00,       # x >= 12: final row
                       0xe034200c, 0x80000000, 0xf800180f, 0x01000100, 0xbf810000)
        shaders["indexed_cbv"] = program(0, indexed_cbv, [(*position[:-1], 1)], [target], enabled=0x102,
            user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]], bindings=[[2, 1, 5, 5]])
        # The fallthrough arm loads four CBV words. The taken arm keeps the
        # values set before the branch. The memory instruction stays in its arm.
        init = (0x7e080281, 0x7e0a0282, 0x7e0c0283, 0x7e0e0284)
        conditional_load = (*init, 0xbf06800a, 0xbf850009, *cbv)
        shaders["conditional_load"] = program(0, conditional_load, [], [target],
            user=[[3, 0, 1, 5, 8], [0, 0, 1, 500, 0x10a]],
            used=[[0x302, 0, 5, 0, 0x804], [2, 0, 500, 0, 0x10a04]], bindings=[[2, 1, 5, 5], [2, 0, 500, 500]])
        # The primitive mask follows a root table in s8. Interleave the two
        # interpolation pairs and finish them in reverse destination order.
        interp = (0xbe870309, 0xbefc0307, ps[0], ps[2], 0x7e140303, ps[3], ps[1],
                  0xf800180f, 0x05040a02, 0xbf810000)
        shaders["interleaved"] = program(0, interp, ps_inputs, [target], enabled=0x302,
                                         user=[[3, 0, 1, 0, 8]])
        # The fragment ABI puts facing in v0 when no earlier input is enabled.
        facing = (0xf800180f, 0, 0xbf810000)
        shaders["facing"] = program(0, facing, [position, ("SV_ClipDistance", 0, 2, 3, 1, 1, 0),
                                                ("SV_IsFrontFace", 0, 9, 1, 2, 1, 1)], [target], enabled=0x1000)
        # A triangle whose diagonal leaves helper lanes on both sides of a quad.
        # The guest also exports PARAM0 although the vertex signature only
        # declares position. The linked pixel shader consumes no varying.
        edge = (*VERTEX_CODE[:2], 0x3f840000, *VERTEX_CODE[3:9], 0xf80008cf, 0x07060504,
                0xf800020f, 0x07060504, 0xbf810000)
        shaders["edge_vertex"] = program(1, edge, [("SV_VertexID", 0, 6, 1, 0, 1, 1)], [position])
        for narrow in (False, True):
            save = 0xbe88037e if narrow else 0xbe88047e
            expand = 0xbefe097e if narrow else 0xbefe0a7e
            restore = 0xbefe0308 if narrow else 0xbefe0408
            # Seed v4 on helpers too. Overwrite on covered pixels only, then
            # fetch each neighbor's retained value and position in whole-quad mode.
            code = (0xbe88047e, expand, 0x7e08029f, 0xbefe0408, 0x7e080287, save, expand,
                    0x7e0c02fa, 0xff0cb104, 0x7e0e02fa, 0xff0c4e04,
                    0x7e1002fa, 0xff0cb102, restore, 0xf800180f, 0x08040706, 0xbf810000)
            shaders["wqm32" if narrow else "wqm64"] = program(
                0, code, [(*position[:-1], 3)], [target], enabled=0x302, wave32=narrow, depth_control=0x1010)
        swizzle = (0xbe88047e, 0xbefe0a7e, 0x7e0c0f02, 0x7e0e0f03, 0xd7460000, 0x04190907, 0x4a000081,
                   0xd8d48000, 0x04000000, 0xd8d48055, 0x05000000, 0xd8d480aa, 0x06000000, 0xd8d480ff, 0x07000000,
                   0xbefe0408, 0xf800180f, 0x07060504, 0xbf810000)
        shaders["swizzle"] = program(0, swizzle, [(*position[:-1], 3)], [target], enabled=0x302, depth_control=0x1010)
        # Odd X lanes execute four DS reads. Inactive destinations retain 63.
        # An active destination receives zero from each disabled source lane.
        masked = (0xbe8a047e, *swizzle[1:7], 0x36020c81, 0x7e0802bf, 0x7e0a02bf, 0x7e0c02bf, 0x7e0e02bf,
                  0xbe88047e, 0x7da40281, 0xbf880008, *swizzle[7:-4], 0xbefe0408, 0xbefe040a, *swizzle[-3:])
        shaders["swizzle_selected"] = program(0, masked, [(*position[:-1], 3)], [target], enabled=0x302, depth_control=0x1010)
        # The two masks partition the entry coverage. Both arms define v4
        # for the first time. v5 retains its previous value on odd columns.
        for name, skip in (("mask_else", ()), ("mask_else_skip", (0xbf880001,))):
            code = (0x7e0c0f02, 0x36020c81, 0x7e0a029f, 0xbe88047e, 0x7da40281, *skip,
                    0x7e080287, 0x8afe7e08, *((0xbf880002,) if skip else ()), 0x7e08028b,
                    0x7e0a028d, 0xbefe0408, 0xf800180f, 0x05040504, 0xbf810000)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102)
        # Scalar moves execute even with empty EXEC unless an explicit branch
        # skips them. The second arm and the join both consume the new s3.
        for name, compare in (("mask_scalar", 0x7da40281), ("mask_scalar_empty", 0x7da40282)):
            code = (0x7e0c0f02, 0x36020c81, 0xbe88047e, compare, 0xbe83038b, 0x7e080287,
                    0x8afe7e08, 0x7e080203, 0xbefe0408, 0x7e0a0203, 0xf800180f, 0x05040504, 0xbf810000)
            shaders[name] = program(0, code, [(*position[:-1], 1)], [target], enabled=0x102)
        # SAVEEXEC reads the condition before replacing its destination
        # with the old EXEC. Exercise aliasing for both guest wave sizes.
        for narrow in (False, True):
            compare = (0xd4c20008, 0x02020281)  # v_cmp_eq_u32 s[8:9], 1, v1
            save = 0xbe883c08 if narrow else 0xbe882408
            complement = 0x8a7e7e08 if narrow else 0x8afe7e08
            restore = 0xbefe0308 if narrow else 0xbefe0408
            code = (0x7e0c0f02, 0x36020c81, 0x7e0a029f, *compare, save, 0xbf880001,
                    0x7e080287, complement, 0xbf880002, 0x7e08028b, 0x7e0a028d, restore,
                    0xf800180f, 0x05040504, 0xbf810000)
            shaders["save_mask32" if narrow else "save_mask64"] = program(
                0, code, [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
            # Invert the per-lane compare before the aliased SAVEEXEC.
            invert = 0x8908c108 if narrow else 0x8988c108
            inverted = (*code[:5], invert, *code[5:])
            shaders["invert_mask32" if narrow else "invert_mask64"] = program(
                0, inverted, [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
            difference = 0x8a08087e if narrow else 0x8a88087e
            shaders["difference_mask32" if narrow else "difference_mask64"] = program(
                0, (*code[:5], difference, *code[5:]), [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
        # Select one covered lane per 4x4 tile, then expand that lane to its
        # 2x2 quad. Tiles with no covered seed keep their original value.
        selected = (0xbe88047e, 0xbefe0a7e, 0x7e08029f, 0x7e0a029f, 0xbefe0408,
                    0x7e0c0f02, 0x7e0e0f03, 0x360c0c83, 0x360e0e83, 0x380c0f06,
                    0x7d840c80, 0x87fe6a7e, 0xbe8a047e, 0xbefe0a7e, 0x7e080287, 0xbefe0408,
                    # Expand the saved selection into s[12:13], then use it for a second channel.
                    0xbe8c0a0a, 0xbefe040c, 0x7e0a028b, 0xbefe0408, 0xf800180f, 0x05040504, 0xbf810000)
        shaders["wqm_selected"] = program(0, selected, [(*position[:-1], 3)], [target], enabled=0x302)
        # Clear EXEC, then send its empty valid mask to the depth backend.
        discard = (0xbefe0480, 0xf8001890, 0, 0xbf810000)
        for name, control in [("early", 0x1050), ("late", 0x40)]:
            shaders[name] = program(0, discard, [], [], depth_control=control)
        for narrow in (False, True):
            # Compare each pixel's X parity; branch to the null export when the wave has no survivors.
            mov = 0x300 if narrow else 0x400
            tail = (0x7e080297, 0xf800180f, 0x04040404, 0xbf810000)
            kill = (0xbe80007e | mov, 0xbe84007e | mov, 0x7e040f02, 0xd7710002, 0x02010302, 0x7da40480,
                    0x8a047e04 if narrow else 0x8a847e04, 0xbf840005, 0x877e0400 if narrow else 0x87fe0400,
                    *tail, 0xbefe0004 | mov, 0xf8001890, 0, 0xbf810000)
            shaders["kill32" if narrow else "kill64"] = program(0, kill, [(*position[:-1], 1)], [target],
                                                                 enabled=0x102, wave32=narrow)
            save = 0xbe803c6a if narrow else 0xbe80246a
            masked = (*kill[:5], 0x7d840480, save, *kill[6:])
            shaders["kill_saved32" if narrow else "kill_saved64"] = program(
                0, masked, [(*position[:-1], 1)], [target], enabled=0x102, wave32=narrow)
        # A floating-point less-than comparison kills all pixels with X above one.
        kill = (0xbe80047e, 0xbe84047e, 0x7c2204f2, 0x8a847e04, 0xbf840005, 0x87fe0400,
                0x7e080297, 0xf800180f, 0x04040404, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000)
        shaders["kill_lt"] = program(0, kill, [(*position[:-1], 1)], [target], enabled=0x102)
        # Compare two dwords as one u64. Only the high word changes.
        pair_kill = (0xbe80047e, 0xbe84047e, 0x7e0e0f02, 0x360e0e81, 0x7e0c0280,
                     0x7de40c80, *kill[3:])
        shaders["kill_pair"] = program(0, pair_kill, [(*position[:-1], 1)], [target], enabled=0x102)
        # An unordered comparison with a generated quiet NaN kills odd X.
        # Even X compares 1.0 with 1.0 and survives.
        nan_kill = (0xbe80047e, 0xbe84047e, 0x7e0c0f02, 0x360c0c81, 0x7d840c81,
                    0x7e0e02ff, 0x7fc00000, 0x020c0ef2, 0x7c3a0cf2, *kill[3:])
        shaders["kill_nan"] = program(0, nan_kill, [(*position[:-1], 1)], [target], enabled=0x102)
        for name, parity in [("kill_quad", (0x7e0c0f02, 0xd7710006, 0x02010306)), ("kill_all", (0x7e0c0280,))]:
            # Kill even X lanes, re-enable each survivor's quad, then read its killed X neighbor.
            compare = (0xd4d2007e, 0x02020c80) if name == "kill_quad" else (0x7da40c80,)
            guarded = (0xbe84047e, 0xbefe0a7e, *parity, 0xbe80047e, *compare, 0x8a847e04, 0xbf840009,
                       0xbe8a0a04, 0x87fe0a00, 0x7e0e0302, 0x7e0802fa, 0xff0cb107, 0x87fe047e,
                       0xf800180f, 0x04040404, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000)
            shaders[name] = program(0, guarded, [(*position[:-1], 1)], [target], enabled=0x102)
        # Only covered lanes initialize v8. The intersection with saved coverage
        # keeps that value available, even when a survivor's quad includes a helper.
        for name, mask in [("survivor_saved", (0x87fe0400,)),
                           ("survivor_intersection", (0xbe8a0a04, 0x87fe0a00))]:
            live = [0xbe84047e, 0xbe80047e, 0x7e100f02, 0x360c1081, 0x7da40c80, 0x8a847e04,
                    0xbf840000, *mask, 0x4a0e1087, 0xbefe0404, 0xf800180f, 0x07070707, 0xbf810000]
            live[6] |= len(live) - 7
            live.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
            shaders[name] = program(0, live, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["survivor_execz"] = survivor_execz_program()
        shaders["survivor_vcc"] = survivor_execz_program(predicate=True)
        # X selects one half of the pixels. Within that half, kill even Y
        # and write 31 to the remaining lanes. The other half keeps 11.
        code = [0xbe84047e, 0x7e0c0f02, 0x360c0c81, 0x7e0e0f03, 0x360e0e81, 0x7e10028b,
                0x7d8a0c80, 0xbe80246a, 0xbe82047e, 0x7da40e80, 0x8a847e04, 0xbf840000,
                0x87fe0402, 0x7e10029f, 0x87fe0400,
                0xf800180f, 0x08080808, 0xbf810000]
        code[11] |= len(code) - 12
        code.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["subset_kill"] = program(0, code, [(*position[:-1], 3)], [target], enabled=0x302)
        shaders["uniform_subset_kill"] = uniform_subset_kill_program()
        # The first arm replaces a uniform word with fragment X. Pixels in
        # the complementary mask still hold the original 23 in v9.
        alternate = (0xbe94047e, 0x7e0c0f02, 0x360c0c84, 0x7e120297, 0x7e10028b, 0x7daa0c80,
                     0xbf880001, 0x7e120302, 0x8afe7e14, 0xbf880002, 0x7e000509,
                     0x7e100200, 0xbefe0414, 0xf800180f, 0x08080808, 0xbf810000)
        shaders["complement_first_lane"] = program(0, alternate, [(*position[:-1], 1)], [target], enabled=0x102)
        shaders["uniform_loop"] = uniform_loop_program()
        shaders["guarded_first_lane"] = guarded_first_lane_program()
        shaders["guarded_scalar"] = guarded_scalar_program()
        shaders["covered_subset_kill"] = uniform_subset_kill_program(expand=False)
        # Two kills subtract from the same live mask. Each surviving pixel
        # must be odd in both X and Y, including at a clipped quad boundary.
        twice = [0xbe84047e, 0xbefe0a7e, 0x7e0c0f02, 0x360c0c81, 0x7e0e0f03, 0x360e0e81,
                 0x7da40c80, 0x8a847e04, 0xbf840000, 0xbefe0a04,
                 0x7da40e80, 0x8a847e04, 0xbf840000, 0xbefe0404,
                 0x7e080297, 0xf800180f, 0x04040404, 0xbf810000]
        tail = len(twice)
        for branch in (8, 12):
            twice[branch] |= tail - branch - 1
        twice.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["kill_twice"] = program(0, twice, [(*position[:-1], 3)], [target], enabled=0x302)
        # A uniform root word can bypass the X kill. Both arms still enter
        # the second kill with their own survivor masks and deferred discards.
        branched = (*twice[:6], 0xbf068008, 0xbf850004, *twice[6:])
        shaders["kill_branch"] = program(0, branched, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # The uniform branch joins on the first instruction after the
        # all-dead test. Both paths expand their own current survivors.
        joined_kill = (*twice[:6], 0xbf068008, 0xbf850003, *twice[6:])
        shaders["kill_at_join"] = program(0, joined_kill, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # The all-dead wave already took the null-export arm. A scalar
        # comparison in the surviving quads can therefore guard a uniform branch.
        live_branch = [*twice[:10], 0x7e080297, 0xd4c20000, 0x00010008,
                       0x87ea007e, 0xbf870001, 0x7e080287, 0xbefe0404,
                       0xf800180f, 0x04040404, 0xbf810000]
        live_branch[8] = 0xbf840000 | (len(live_branch) - 9)
        live_branch.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["survivor_branch"] = program(0, live_branch, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Broadcast in the expanded survivor quads and read the first active
        # lane after restoring the narrower, known nonempty coverage.
        first_live = [*twice[:10], 0x7e0a0208, 0xbefe0404, 0x7e180505, 0x7e08020c,
                      0xf800180f, 0x04040404, 0xbf810000]
        first_live[8] = 0xbf840000 | (len(first_live) - 9)
        first_live.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["survivor_first"] = program(0, first_live, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # Convert a scalar input and subtract it from one only in live quads. Its first
        # active lane still yields the scalar result after narrowing EXEC.
        first_alu = [*twice[:10], 0x7e0a0c08, 0x080a0af2, 0xbefe0404, 0x7e180505, 0x7e08020c,
                     0xf800180f, 0x04040404, 0xbf810000]
        first_alu[8] = 0xbf840000 | (len(first_alu) - 9)
        first_alu.extend((0xbefe0404, 0xf8001890, 0, 0xbf810000))
        shaders["survivor_first_alu"] = program(0, first_alu, [(*position[:-1], 3)], [target], enabled=0x302,
            user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]])
        # The all-dead return sits between the two pieces of the live arm.
        # Its preceding unconditional jump carries the survivors to the export.
        cold = (*twice[:8], 0xbf840002, 0xbefe0404, 0xbf820004, 0xbefe0404, 0xf8001890, 0,
                0xbf810000, 0x7e080297, 0xf800180f, 0x04040404, 0xbf810000)
        shaders["kill_cold_return"] = program(0, cold, [(*position[:-1], 3)], [target], enabled=0x302)
        shaders["keep"] = program(0, discard[1:], [], [])
        # MRTZ exports depth in X and stencil reference in Y.
        mrtz = (0x7e0002ff, 0x3e000000, 0x7e02029d, 0xf8001883, 0x00000100, 0xbf810000)
        shaders["depth_export"] = program(0, (*mrtz[:3], 0xf8001881, 0, 0xbf810000), [], [
            ("SV_Depth", 0, 65, 3, 0xffffffff, 1, 14)])
        shaders["depth_stencil"] = program(0, mrtz, [], [
            ("SV_Depth", 0, 65, 3, 0xffffffff, 1, 14), ("SV_StencilRef", 0, 69, 1, 0xffffffff, 1, 14)])

    return shaders



def draw(args, layout):
    packed = layout == "packed"
    sampling = layout == "sampling"
    work = args.work / layout
    work.mkdir()
    words = 0
    max_error = 0.0
    depth_pixels = 0
    stencil_export = None
    with TemporaryDirectory(dir=work) as temp:
        trial = Path(temp)
        for name, data in programs(packed).items():
            if name != "vertex":
                if layout == "geometry":
                    if name not in ("triangle_geometry", "rooted_geometry", "e64"):
                        continue
                elif name in ("early", "late", "keep", "depth_export", "depth_stencil"):
                    if layout != "depth":
                        continue
                elif layout == "depth" or name.endswith("geometry") or name.startswith("sample_") != sampling:
                    continue
            source = trial / (name + ".dxbc")
            source.write_bytes(data)
            unsigned = trial / (name + ".dxil")
            subprocess.run([args.emitter, source, "--dxil-out", unsigned], check=True)
            subprocess.run([args.dxv, unsigned, "-o", trial / (name + ".cso")], check=True)
            if name in ("swizzle_selected", "interleaved", "raw_rgb10a2", "raw_unorm8", "raw_unorm16", "raw_snorm16"):
                reference = trial / (name + ".hlsl")
                compiled = "swizzle_reference" if name == "swizzle_selected" else name + "_reference"
                subprocess.run([args.emitter, source, "--hlsl-out", reference], check=True)
                subprocess.run([args.dxv.with_name("dxc"), "-T", "ps_6_6", reference, "-Fo",
                                trial / (compiled + ".cso")], check=True)
            if name == "conditional_load":
                # The bound CBV is valid on both draws. Check the IR as well so a
                # speculative read followed by a select cannot pass the test.
                listing = subprocess.check_output([args.dxv.with_name("dxc"), "-dumpbin", unsigned], text=True)
                branch = re.search(r"br i1 [^,]+, label %(\d+), label %(\d+)", listing)
                guarded = re.search(r"; <label>:(\d+)[^\n]*\n([^;]*?cbufferLoadLegacy[^\n]*i32 1\))", listing)
                reads = re.findall(r"call [^\n]*cbufferLoadLegacy[^\n]*i32 1\)", listing)
                if not branch or not guarded or guarded[1] != branch[1] or len(reads) != 1:
                    raise ValueError("conditional CBV load must execute only on the fallthrough arm")
        if layout == "geometry":
            geometry = trial / "triangle.hlsl"
            geometry.write_text("""cbuffer Transform : register(b6, space2) { float2 offset; };
cbuffer Scale : register(b502, space1) { float scale; };
struct Vertex { float4 p : SV_Position; };
[maxvertexcount(3)]
void main(triangle Vertex input[3], inout TriangleStream<Vertex> stream) {
    [unroll] for (uint k = 0; k < 3; k++) {
        Vertex v = input[k];
        v.p.xy = v.p.xy * scale + offset;
        stream.Append(v);
    }
    stream.RestartStrip();
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "gs_6_6", geometry,
                            "-Fo", trial / "reference_geometry.cso"], check=True)
        if layout == "ordinary":
            vertex = trial / "clipping.hlsl"
            vertex.write_text("""struct Out { float4 pos : SV_Position; float clip : SV_ClipDistance; };
Out main(uint id : SV_VertexID) {
    Out v;
    v.pos = float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
    v.clip = v.pos.x;
    return v;
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "vs_6_6", "-E", "main", vertex,
                            "-Fo", trial / "clipping_vertex.cso"], check=True)
            vertex.write_text("""struct Out { float4 pos : SV_Position; nointerpolation uint value : TEXCOORD0; };
Out main(uint id : SV_VertexID) {
    Out v;
    v.pos = float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1);
    v.value = 0x3400 + id;
    return v;
}
""")
            subprocess.run([args.dxv.with_name("dxc"), "-T", "vs_6_6", "-E", "main", vertex,
                            "-Fo", trial / "flat_vertex.cso"], check=True)
        guest = ROOT / "tools/reference/straight-pixel-quads/main.cpp"
        _, status, fields = run_gpu_guest(guest, "direct-raster.exe", trial, work, args.proton,
                                          args.prefix, args.provider, args.compiler_dir)
        if status or fields.get("adapter") != args.adapter.lower():
            raise RuntimeError(f"draw failed on {args.adapter}: {status} {fields}")
        if layout == "geometry":
            for suffix in ("_full.bin", "_clipped.bin"):
                pixels = (trial / ("triangle_geometry" + suffix)).read_bytes()
                rooted = (trial / ("rooted_geometry" + suffix)).read_bytes()
                reference = (trial / ("reference_geometry" + suffix)).read_bytes()
                colors = list(struct.iter_unpack("<4I", pixels))
                if (pixels != reference or rooted != reference or len(colors) != 256 or colors[5 * 16 + 4] == (17, 29, 43, 71)
                        or colors[10 * 16 + 10] != (17, 29, 43, 71)):
                    raise ValueError(f"geometry{suffix} emitted triangle differs from the DXC reference")
                words += (len(pixels) + len(rooted)) // 4
            return words, max_error, depth_pixels, stencil_export
        if layout == "depth":
            stencil_export = {"0": False, "1": True}[fields["stencil_export"]]
            depth_cases = ["early", "late", "keep", "depth_export"]
            if stencil_export:
                depth_cases.append("depth_stencil")
            for name in depth_cases:
                for clipped in (False, True):
                    path = trial / (name + ("_clipped.bin" if clipped else "_full.bin"))
                    data = path.read_bytes()
                    if len(data) != 16 * 16 * 5:
                        raise ValueError(f"{path.name} has {len(data)} bytes")
                    depth_pixels += 16 * 16
                    for i in range(16 * 16):
                        x, y = i % 16, i // 16
                        written = name != "late" and (not clipped or (3 <= x < 11 and 3 <= y < 11))
                        depth_stencil = (0.125, 29) if name == "depth_stencil" else (0.125 if name == "depth_export" else 0.25, 7)
                        expected = depth_stencil if written else (0.75, 3)
                        actual = (struct.unpack_from("<f", data, 4 * i)[0], data[16 * 16 * 4 + i])
                        if actual != expected:
                            raise ValueError(f"{path.name} pixel {(x, y)}: {actual} != {expected}")
            return words, max_error, depth_pixels, stencil_export
        if sampling:
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                levels = [p[:2] for p in struct.iter_unpack("<4I", (trial / ("sample_lod" + suffix)).read_bytes())]
                expected_levels = [(0, 0xbf800000) if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29)
                                   for y in range(16) for x in range(16)]
                if levels != expected_levels:
                    raise ValueError(f"sample_lod{suffix} clamped and unclamped levels differ from the expected values")
                words += 2 * len(expected_levels)
                gather = (trial / ("sample_gather" + suffix)).read_bytes()
                expected = b"".join(struct.pack("<4f", 2, 4, 2, 0)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11
                                    else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if gather != expected:
                    raise ValueError(f"sample_gather{suffix} texel order mismatch")
                words += len(expected) // 4
                for name in ("sample_guarded_gather", "sample_guarded_gather_empty"):
                    previous = struct.pack("<4I", 7, 11, 13, 17)
                    sampled = struct.pack("<4f", 2, 4, 2, 0)
                    clear = struct.pack("<4I", 17, 29, 43, 71)
                    expected = b"".join((sampled if name == "sample_guarded_gather" and x % 4 == 1 else previous)
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else clear
                                        for y in range(16) for x in range(16))
                    if (trial / (name + suffix)).read_bytes() != expected:
                        raise ValueError(f"{name}{suffix} lost selected or unselected gather components")
                    words += len(expected) // 4
                cube = [r for r, _, _, _ in struct.iter_unpack("<4I", (trial / ("sample_cube" + suffix)).read_bytes())]
                expected_cube = [
                    struct.unpack("<I", struct.pack("<f", 10 * (min(x // 2, 5) + 1) + (x & 1) + 2 * (y & 1)))[0]
                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                    for y in range(16) for x in range(16)
                ]
                if cube != expected_cube:
                    raise ValueError(f"sample_cube{suffix} face or texel mismatch")
                words += len(expected_cube)
                for name in ("sample_zero", "sample_auto", "sample_conditional", "sample_grad", "sample_grad_half", "sample_array_grad", "sample_array", "sample_else", "sample_compare_zero", "sample_bias", "sample_bias_zero", "sample_heap", "sample_heap_texel", "sample_heap_mip", "sample_offset", "sample_half", "sample_nsa", "sample_heap_sampler",
                             "sample_texel", "sample_texel_mip", "sample_masked", "sample_masked_empty", "sample_masked_texel", "sample_masked_texel_empty", "sample_masked_compare", "sample_masked_compare_empty", "sample_texel_half", "sample_array_texel", "sample_array_texel_mip_half", "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler"):
                    bits = [r for r, _, _, _ in struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes())]
                    filtered = 0x3f800000 if name == "sample_heap" and clipped else 0x3fc00000
                    if name in ("sample_heap_texel", "sample_heap_mip"):
                        filtered = 0x40000000 if clipped else (0x41000000 if name == "sample_heap_texel" else 0x41900000)
                    if name in ("sample_heap_sampler", "sample_dynamic_sampler", "sample_branch_sampler", "sample_root_sampler") and clipped:
                        filtered = 0x40000000
                    if name in ("sample_conditional", "sample_else") and clipped:
                        filtered = 7
                    if name.startswith("sample_texel"):
                        filtered = 0x40800000
                    if name == "sample_array_texel":
                        filtered = 0x40800000 if clipped else 0x41100000  # 4 or 9
                    if name == "sample_array_texel_mip_half":
                        filtered = 0x41500000 if clipped else 0x41880000  # 13 or 17
                    if name == "sample_offset":
                        filtered = 0x40400000
                    if name == "sample_compare_zero":
                        filtered = 0x3f200000  # Three of the four weighted comparisons pass (0.625).
                    if name in ("sample_array", "sample_array_grad", "sample_grad", "sample_grad_half") and not clipped:
                        filtered = 0x41100000  # The selected array slice or mip contains 9.0.
                    if name == "sample_bias":
                        filtered = 0x41100000  # 9.0 in mip 1
                    columns = [filtered] * 16 if name != "sample_bias_zero" else [0x3f800000] + [0x40400000] * 15
                    if name in ("sample_masked", "sample_masked_empty"):
                        columns = [0x41100000 if name == "sample_masked" and x % 4 == 1 else 7 for x in range(16)]
                    if name in ("sample_masked_compare", "sample_masked_compare_empty"):
                        columns = [(23 if x > 8 else 11) if name == "sample_masked_compare" and x % 4 == 1
                                   else 7 for x in range(16)]
                    if name in ("sample_masked_texel", "sample_masked_texel_empty"):
                        columns = [0x40800000 if name == "sample_masked_texel" and x % 4 == 1 else 1 for x in range(16)]
                    expected = [columns[x] if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                                for y in range(16) for x in range(16)]
                    if bits != expected:
                        raise ValueError(f"{name}{suffix} unexpected sampled texture value")
                    words += len(expected)
            return words, max_error, depth_pixels, stencil_export
        for name in (("copy", "inplace", "half_delta", "half_rtz", "half_consumers") if packed else ("copy", "inplace", "interleaved", "interleaved_reference", "fetched", "merged_fetched")):
            for clipped in (False, True):
                path = trial / (name + ("_clipped.bin" if clipped else "_full.bin"))
                data = path.read_bytes()
                if len(data) != 16 * 16 * 16:
                    raise ValueError(f"{path.name} has {len(data)} bytes")
                for y in range(16):
                    for x in range(16):
                        at = (y * 16 + x) * 16
                        actual = data[at:at + 16]
                        if clipped and not (3 <= x < 11 and 3 <= y < 11):
                            expected = struct.pack("<4I", 17, 29, 43, 71)
                            matches = actual == expected
                        elif name == "inplace" and not packed:
                            expected = struct.pack("<4I", 23, 46, 67, 89)
                            matches = actual == expected
                        else:
                            px, py = x + 0.5, y + 0.5
                            u, v = px / 16, 1 - py / 8
                            if packed:
                                high = 1 + (v + 1) * 5 / 1024
                                if name in ("half_delta", "half_rtz", "half_consumers"):
                                    high = 1 - (v + 1) * 4.0078125 / 4
                                halves = struct.pack("<2e", 1 + u, high)
                                lo, hi = struct.unpack("<2H", halves)
                                if name in ("half_rtz", "half_consumers") and abs(struct.unpack_from("<e", halves, 2)[0]) > abs(high):
                                    hi -= 1
                                if name == "half_consumers":
                                    a, b = struct.unpack("<2e", struct.pack("<2H", lo, hi))
                                    expected = struct.pack("<fI2f", px, lo | (hi << 16), a * b, b)
                                    errors = [0.0]
                                    exact = actual == expected
                                elif name in ("copy", "half_delta", "half_rtz"):
                                    expected = struct.pack("<2f2I", px, u, 0xabcd0000 | lo, 0x12340000 | hi)
                                    got_u, = struct.unpack_from("<f", actual, 4)
                                    errors = [abs(got_u - u)]
                                    exact = actual[:4] == expected[:4] and actual[8:] == expected[8:]
                                else:
                                    expected = struct.pack("<4f", px, py, *struct.unpack("<2e", halves))
                                    errors = [0.0]
                                    exact = actual == expected
                            else:
                                expected = struct.pack("<4f", px, py, u, v)
                                got_u, got_v = struct.unpack_from("<2f", actual, 8)
                                errors = [abs(got_u - u), abs(got_v - v)]
                                exact = actual[:8] == expected[:8]
                            max_error = max(max_error, *errors)
                            matches = exact and all(err <= 4e-7 for err in errors)
                        if not matches:
                            raise ValueError(f"{path.name} pixel {(x, y)}: {actual.hex()} != {expected.hex()}")
                        words += 4
        if layout == "ordinary":
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("store_one_vertex", "store_empty_vertex"):
                    observed = (trial / (name + "_uav" + suffix)).read_bytes()
                    expected_uav = [0xa55aaaaa] * 18
                    if name == "store_one_vertex":
                        expected_uav[1] = 14
                    if observed != struct.pack("<18I", *expected_uav):
                        raise ValueError(f"{name}{suffix} wrote unexpected vertex data")
                    color = struct.pack("<4f", 6, 6, 6, 6)
                    clear = struct.pack("<4I", 17, 29, 43, 71)
                    expected_color = b"".join(color if not clipped or 3 <= x < 11 and 3 <= y < 11 else clear
                                              for y in range(16) for x in range(16))
                    if (trial / (name + suffix)).read_bytes() != expected_color:
                        raise ValueError(f"{name}{suffix} failed to restore vertex EXEC")
                    words += len(expected_uav) + len(expected_color) // 4
                colors = (trial / ("atomic_mask" + suffix)).read_bytes()
                expected = [((7,) * 4 if x % 2 == 0 else (11,) * 4)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                rows = list(struct.unpack("<18I", (trial / ("atomic_mask_uav" + suffix)).read_bytes()))
                expected_rows = [0xa55aaaaa] * 18
                for y in range(16):
                    for x in range(16):
                        if not clipped or 3 <= x < 11 and 3 <= y < 11:
                            if x % 2:
                                expected_rows[y] &= ~(1 << x)
                            else:
                                expected_rows[y] |= 1 << x
                if list(struct.iter_unpack("<4I", colors)) != expected or rows != expected_rows:
                    raise ValueError(f"atomic_mask{suffix} color or UAV mismatch")
                words += len(colors) // 4 + len(rows)
                for name in ("masked_cbv", "masked_cbv_empty"):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = [((0xff0022, 8, 34, 0xacab) if name == "masked_cbv" and x % 4 == 1 else (7, 11, 13, 31))
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} guarded constant-buffer mismatch")
                    words += len(data) // 4
                pixels = list(struct.iter_unpack("<4I", (trial / ("masked_cbv_arms" + suffix)).read_bytes()))
                expected = [((0xff0022, 0x08000000, 34, 0xacab) if x % 4 == 1 else (1, 2, 3, 4))
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"masked_cbv_arms{suffix} complementary buffer reads mismatch")
                words += 4 * len(expected)
                for name in ("masked_cbv_kill", "masked_cbv_kill_empty", "masked_cbv_kill_twice"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [((31 if name.endswith("twice") else 23),) * 4
                                if (not clipped or 3 <= x < 11 and 3 <= y < 11)
                                and (not name.endswith("twice") or y % 4 != 3)
                                and (name.endswith("empty") or x % 4 != 1 or y % 2 == 0) else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} guarded survivor mask mismatch")
                    words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<IfII", (trial / ("packed_byte" + suffix)).read_bytes()))
                clear = struct.unpack("<IfII", struct.pack("<4I", 17, 29, 43, 71))
                expected = [(x & 11, float(x), x, x << 24)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else clear
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"packed_byte{suffix} selected source byte mismatch")
                words += 4 * len(expected)
                for name in ("guarded_raw", "guarded_scalar_raw", "guarded_scalar_struct"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    loaded = 0x971413e3 if clipped else 0x7ab1e001
                    if name != "guarded_raw":
                        loaded ^= 0xff00ff00
                    expected = [((loaded if x % 2 else 9),) * 4
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} selected buffer read mismatch")
                    words += 4 * len(expected)
                pixels = (trial / ("indexed_cbv" + suffix)).read_bytes()
                expected = bytearray()
                for y in range(16):
                    for x in range(16):
                        pair = (0xacab, 0xbedded) if x % 2 else (4, 0xff0022)
                        if x >= 8:
                            pair = (0x99173a4e, 0) if x >= 12 else (0, 0)
                        value = pair * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                        expected.extend(struct.pack("<4I", *value))
                if pixels != expected:
                    raise ValueError("per-pixel CBV load across rows differs from its addressed words")
                words += len(pixels) // 4
        if not packed:
            for clipped, value in ((False, 0x7ab1e001), (True, 0x971413e3)):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("raw_position", "rooted_raw_position", "heap_raw_vertex", "heap_float_vertex", "heap_uint_vertex"):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(
                        struct.pack("<4f", 6, 6, 6, 6)
                        if not clipped or 3 <= x < 11 and 3 <= y < 11 and (x + .5) / 12 + (y + .5) / 32 < 1
                        else struct.pack("<4I", 17, 29, 43, 71)
                        for y in range(16) for x in range(16)
                    )
                    if data != expected:
                        raise ValueError(f"{name}{suffix} raw vertex position mismatch")
                    words += len(expected) // 4
                expected = b"".join(
                    struct.pack("<4f", 6, 6, 6, 6)
                    if (not clipped or 3 <= x < 11 and 3 <= y < 11) and (x + .5) / 12 + (y + .5) / 32 < 1
                    else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16))
                for name in ("arms_vertex", "select_vertex", "mask_logic_vertex", "xor_vertex", "complement_vertex", "unskipped_vertex", "offset_vertex", "arm_scalar_vertex"):
                    if (trial / (name + suffix)).read_bytes() != expected:
                        raise ValueError(f"{name}{suffix} divergent vertex position mismatch")
                    words += len(expected) // 4
                for name, left, size in (("snorm_position", 0, 16), ("unorm_position", 8, 8)):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(
                        struct.pack("<4f", 6, 6, 6, 6)
                        if (not clipped or 3 <= x < 11 and 3 <= y < 11)
                        and x >= left and x - left + y + 1 < size
                        else struct.pack("<4I", 17, 29, 43, 71)
                        for y in range(16) for x in range(16)
                    )
                    if data != expected:
                        raise ValueError(f"{name}{suffix} packed vertex position mismatch")
                    words += len(expected) // 4
                expected_masked = b"".join(
                    struct.pack("<4f", 6, 6, 6, 6)
                    if not clipped or 4 <= x < 11 and 3 <= y < 11 and (x - 3.5) / 12 + (y + 4.5) / 32 < 1
                    else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16)
                )
                for name in ("mask_raw_position", "first_vertex", "uniform_compare_vertex", "reciprocal_vertex"):
                    if (trial / (name + suffix)).read_bytes() != expected_masked:
                        raise ValueError(f"{name}{suffix} vertex predicate mismatch")
                    words += len(expected_masked) // 4
                for name, scale in (("word_coords", 1), ("scaled_words", 2)):
                    data = (trial / (name + suffix)).read_bytes()
                    pairs = [values[:2] for values in struct.iter_unpack("<4I", data)]
                    expected_pairs = [struct.unpack("<2I", struct.pack("<2f", scale * x, scale * y))
                                      if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29)
                                      for y in range(16) for x in range(16)]
                    if pairs != expected_pairs:
                        raise ValueError(f"{name}{suffix} halfword conversion mismatch")
                    words += 2 * len(pairs)
                triples = [values[:3] for values in struct.iter_unpack("<4I", (trial / ("bytes_and_product" + suffix)).read_bytes())]
                expected_triples = [(0x01783400 | x, 0xff0000ff, ((0x8f01ab00 | x) * 0x34de7801) >> 32)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43)
                                    for y in range(16) for x in range(16)]
                if triples != expected_triples:
                    raise ValueError(f"bytes_and_product{suffix} permutation or product mismatch")
                words += 3 * len(triples)
                for name in ("raw_rgb10a2", "raw_rgba8", "raw_rgba16", "raw_unorm8", "raw_unorm16", "raw_snorm16"):
                    expected = bytearray()
                    for y in range(16):
                        for x in range(16):
                            first, second = ((0x1a0f7c20, 0xa3218976) if x % 2 else (0x4ddfb811, 0x8e1c70d3))
                            if clipped and not (3 <= x < 11 and 3 <= y < 11):
                                expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                            elif name == "raw_rgb10a2":
                                expected.extend(struct.pack("<4f", *((first >> shift & 1023) / 1023
                                                                     for shift in (0, 10, 20)), (first >> 30) / 3))
                            elif name == "raw_unorm8":
                                expected.extend(struct.pack("<4f", *(c / 255 for c in struct.pack("<I", first))))
                            elif name == "raw_unorm16":
                                halves = struct.unpack("<2H", struct.pack("<I", first))
                                expected.extend(struct.pack("<4f", *(c / 65535 for c in halves), 0, 0))
                            elif name == "raw_snorm16":
                                signed = struct.unpack("<2h", struct.pack("<I", first))
                                expected.extend(struct.pack("<4f", *(max(-1, c / 32767) for c in signed), 0, 0))
                            elif name == "raw_rgba8":
                                expected.extend(struct.pack("<4I", *struct.pack("<I", first)))
                            else:
                                expected.extend(struct.pack("<4I", *struct.unpack("<4H", struct.pack("<2I", first, second))))
                    names = (name, name + "_reference") if name in ("raw_rgb10a2", "raw_unorm8", "raw_unorm16", "raw_snorm16") else (name,)
                    for shader in names:
                        if expected != (trial / (shader + suffix)).read_bytes():
                            raise ValueError(f"{shader}{suffix} packed raw buffer component mismatch")
                        words += len(expected) // 4
                for name in ("uav_store", "uav_store_mask", "uav_store_nsa"):
                    data = (trial / (name + suffix)).read_bytes()
                    color, stored = data[:4096], data[4096:]
                    expected_red = [struct.pack("<f", x + .5) if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<I", 17)
                                    for y in range(16) for x in range(16)]
                    expected_uav = b"".join(struct.pack("<4f", (y if name == "uav_store_nsa" else x) + .5,
                                            (x if name == "uav_store_nsa" else y) + .5, 2, 3)
                                            if (name != "uav_store_mask" or x % 2) and (not clipped or 3 <= x < 11 and 3 <= y < 11) else struct.pack("<4f", 17, 29, 43, 71)
                                            for y in range(16) for x in range(16))
                    if [color[i:i + 4] for i in range(0, len(color), 16)] != expected_red or stored != expected_uav:
                        raise ValueError(f"{name}{suffix} color or storage texture mismatch")
                    words += len(expected_red) + len(stored) // 4
                pixels = struct.iter_unpack("<4I", (trial / ("uav_texel" + suffix)).read_bytes())
                expected = [0x40800000 if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                            for y in range(16) for x in range(16)]
                if [r for r, _, _, _ in pixels] != expected:
                    raise ValueError(f"uav_texel{suffix} typed load mismatch")
                words += len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("shift_min" + suffix)).read_bytes()))
                expected = [((0x1234567889abcdef >> x) & 0xffffffff, 0xffffffff if clipped else 0,
                             11 if clipped else 22, x) if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"shift_min{suffix} signed minimum or bit alignment mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("bit_count" + suffix)).read_bytes()))
                expected = [((x.bit_count() + y,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"bit_count{suffix} population count or addend mismatch")
                words += 4 * len(pixels)
                pixels = list(struct.iter_unpack("<4I", (trial / ("complement_first_lane" + suffix)).read_bytes()))
                expected = [((11 if x & 4 else 23,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"complement_first_lane{suffix} lost incoming value in complementary lanes")
                words += 4 * len(pixels)
                expected = [((23 if x & 4 else 11,) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                for name in ("guarded_first_lane", "guarded_scalar"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} read or empty-arm mismatch")
                    words += 4 * len(pixels)
                pixels = list(struct.iter_unpack("<4I", (trial / ("uniform_loop" + suffix)).read_bytes()))
                rounds = 2 if clipped else 3
                expected = [((7 + rounds * x, rounds) * 2 if not clipped or 3 <= x < 11 and 3 <= y < 11
                             else (17, 29, 43, 71)) for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"uniform_loop{suffix} counter or per-pixel accumulation mismatch")
                words += 4 * len(pixels)
                pixels = (trial / ("xor_pixel" + suffix)).read_bytes()
                expected = b"".join(struct.pack("<4I", *((23 if (x ^ y) & 1 else 11,) * 4 if
                    not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)))
                    for y in range(16) for x in range(16))
                if pixels != expected:
                    raise ValueError("xor_pixel comparison mask mismatch")
                words += len(pixels) // 4
                pixels = list(struct.iter_unpack("<4I", (trial / ("masked_compare_alu" + suffix)).read_bytes()))
                expected = [((23 if x > 8 else 11) if x % 2 else 6,) * 4
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"masked_compare_alu{suffix} per-lane comparison mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("uniform_join" + suffix)).read_bytes()))
                joined = (1, 11) * 2 if clipped else (2, 23) * 2
                expected = [joined if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"uniform_join{suffix} first-lane read or wave branch mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("uniform_accumulate" + suffix)).read_bytes()))
                accumulated = (0x3f800000, 11) * 2 if clipped else (0x40000000, 23) * 2
                expected = [accumulated if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"uniform_accumulate{suffix} accumulated comparison mismatch")
                words += 4 * len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("same_vcc_arm" + suffix)).read_bytes()))
                expected = [(0, 23 if x % 2 and not clipped else 11, x, 0)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"same_vcc_arm{suffix} branch join mismatch")
                words += 4 * len(expected)
                for name in ("mask_cascade", "mask_cascade_vcc", "nested_lane_masks"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = [(10 * (x % 4 + 1),) * 4 if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if pixels != expected:
                        raise ValueError(f"{name}{suffix} nested EXEC selection mismatch")
                    words += 4 * len(expected)
                data = (trial / ("raw_count" + suffix)).read_bytes()
                expected_count = 68 if clipped else 196
                for index, (red, green, _, _) in enumerate(struct.iter_unpack("<4I", data)):
                    x, y = index % 16, index // 16
                    expected = (value, expected_count) if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29)
                    if (red, green) != expected:
                        raise ValueError(f"raw_count{suffix} buffer contents or byte count mismatch")
                    words += 2
                expected = [value if not clipped or 3 <= x < 11 and 3 <= y < 11 else 17
                            for y in range(16) for x in range(16)]
                for name in ("raw_table", "first_buffer"):
                    path = trial / (name + suffix)
                    pixels = list(struct.iter_unpack("<4I", path.read_bytes()))
                    if [r for r, _, _, _ in pixels] != expected:
                        raise ValueError(f"{path.name} raw SRV readback mismatch")
                    words += len(expected)
                pixels = list(struct.iter_unpack("<4I", (trial / ("scalar_cbv" + suffix)).read_bytes()))
                expected = [(0xff0022, 8, 34, 0xacab)
                            if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                            for y in range(16) for x in range(16)]
                if pixels != expected:
                    raise ValueError(f"scalar_cbv{suffix} constant-buffer mismatch")
                words += 4 * len(expected)
                constants = 0x1234 ^ 0x67000 ^ 0x8900000 ^ 0xab000000
                for name in ("facing", "table_constants"):
                    pixels = list(struct.iter_unpack("<4I", (trial / (name + suffix)).read_bytes()))
                    expected = []
                    for y in range(16):
                        for x in range(16):
                            inside = not clipped or 3 <= x < 11 and 3 <= y < 11
                            if name == "facing":
                                expected.append((0 if clipped else 0xffffffff) if inside and x >= 8 else 17)
                            else:
                                expected.append(value ^ constants if inside else 17)
                    if [r for r, _, _, _ in pixels] != expected:
                        raise ValueError(f"{name}{suffix} pixel readback mismatch")
                    words += len(expected)
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                data = (trial / ("conditional_alu" + suffix)).read_bytes()
                expected = b"".join(struct.pack("<4I", *((1, 23, 2, 1) if clipped else (2, 2, 1, 2)))
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"conditional_alu{suffix} skipped writes mismatch")
                words += len(data) // 4
                data = (trial / ("nested_branch" + suffix)).read_bytes()
                pair = (1, 2) if clipped else (3, 4)
                expected = b"".join(struct.pack("<4I", *(pair * 2))
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"nested_branch{suffix} merged registers mismatch")
                words += len(data) // 4
                for name in ("mask_branch", "difference_branch", "forward_join_low", "forward_join_high", "broadcast_branch", "first_uniform", "early_return", "joined_export"):
                    data = (trial / (name + suffix)).read_bytes()
                    value = 1 if clipped == (name == "mask_branch") else 6
                    if name.startswith("forward_join_"):
                        value = (11, 17, 29, 37)[2 * (name == "forward_join_high") + int(clipped)]
                    if name in ("early_return", "joined_export"):
                        value = 3 if clipped else 2
                    if name == "first_uniform":
                        value = 0x3f800000 if clipped else 0
                    expected = b"".join(struct.pack("<4I", value, value, value, value)
                                        if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                        for y in range(16) for x in range(16))
                    if data != expected:
                        raise ValueError(f"{name}{suffix} uniform VCC branch mismatch")
                    words += len(data) // 4
                data = (trial / ("first_bytes" + suffix)).read_bytes()
                expected = b"".join(
                    struct.pack("<4f", 16 if clipped else 17, 34, 51, 68)
                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"first_bytes{suffix} converted scalar byte mismatch")
                words += len(data) // 4
                data = (trial / ("first_half_median" + suffix)).read_bytes()
                half = 1.0 if clipped else 1.0 + 2.0 ** -10
                expected = b"".join(struct.pack("<4f", half, 1, half, 1)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"first_half_median{suffix} first-lane result mismatch")
                words += len(data) // 4
                data = (trial / ("conditional_load" + suffix)).read_bytes()
                color = (1, 2, 3, 4) if clipped else (0xff0022, 8, 34, 0xacab)
                expected = b"".join(struct.pack("<4I", *color)
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else struct.pack("<4I", 17, 29, 43, 71)
                                    for y in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"conditional_load{suffix} CBV readback mismatch")
                words += len(data) // 4
            data = (trial / "predicate_full.bin").read_bytes()
            expected = b"".join(struct.pack("<4I", *((12 if x == 0 else 3,) * 4))
                                for _ in range(16) for x in range(16))
            if data != expected:
                raise ValueError("explicit scalar-pair pixel predicate mismatch")
            words += len(data) // 4
            for name, pixel in (("flat_half_p0", struct.pack("<IffI", 0x3f803400, .25, 1.875, 0x3f803400)),
                                ("flat_p0", struct.pack("<4I", *((0x3400,) * 4))),
                                ("e64", struct.pack("<4f", 6, 6, 6, 6))):
                data = (trial / (name + "_full.bin")).read_bytes()
                if data != pixel * 256:
                    raise ValueError(f"{name} pixel readback mismatch: {data[:16].hex()}")
                words += len(data) // 4
            arithmetic = (trial / "arithmetic_full.bin").read_bytes()
            if arithmetic != struct.pack("<4f", 4, .25, 0, 4.125) * 256:
                raise ValueError("scalar and floating-point arithmetic readback mismatch")
            words += len(arithmetic) // 4
            columns = []
            for x in range(16):
                shifted = x * 16 + 20
                field = shifted >> 2 & 31
                merged = shifted & ~31 | field
                columns.append(struct.pack("<4I", field, merged, field * merged + 1, (min(field, 8) - 3) & 0xffffffff))
            ternary = []
            for x in range(16):
                r = 5 | 32 | x
                g = r ^ 7 ^ 3
                ternary.append(struct.pack("<4I", r, g, r + g + 17, max(r, g)))
            if (trial / "ternary_int_full.bin").read_bytes() != b"".join(ternary) * 16:
                raise ValueError("three-input raster integer results mismatch")
            words += 1024
            if (trial / "bitfields_full.bin").read_bytes() != b"".join(columns) * 16:
                raise ValueError("integer bitfield and signed arithmetic mismatch")
            words += 1024
            scratch = (trial / "scratch_registers_full.bin").read_bytes()
            expected = struct.pack("<4I", 0x12340009, 0x9876000b, 0x12340009, 0x9876000b) * 256
            if scratch != expected:
                raise ValueError("scratch register readback mismatch")
            words += len(expected) // 4
            for name in ("kill32", "kill64", "kill_saved32", "kill_saved64", "kill_pair", "kill_nan", "kill_lt"):
                data = (trial / (name + "_full.bin")).read_bytes()
                surviving = [x == 0 if name == "kill_lt" else x % 2 == (0 if name == "kill_nan" else 1) for x in range(16)]
                expected = b"".join(struct.pack("<4I", *((23,) * 4 if surviving[x] else (17, 29, 43, 71)))
                                    for _ in range(16) for x in range(16))
                if data != expected:
                    raise ValueError(f"{name} conditional discard coverage mismatch")
                words += len(expected) // 4
            for name in ("kill_twice", "kill_branch", "kill_at_join", "survivor_branch", "survivor_first", "survivor_first_alu", "kill_cold_return"):
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    pixels = (trial / (name + suffix)).read_bytes()
                    expected = bytearray()
                    for y in range(16):
                        for x in range(16):
                            inside = not clipped or 3 <= x < 11 and 3 <= y < 11
                            survives = (y % 2 or name in ("survivor_branch", "survivor_first", "survivor_first_alu", "kill_cold_return")) and inside and (x % 2 or name in ("kill_branch", "kill_at_join") and clipped)
                            value = 7 if name == "survivor_branch" and not clipped else 23
                            if name == "survivor_first":
                                value = int(not clipped)
                            elif name == "survivor_first_alu":
                                value = 0x3f800000 if clipped else 0
                            expected.extend(struct.pack("<4I", *((value,) * 4 if survives else (17, 29, 43, 71))))
                    if pixels != expected:
                        raise ValueError(f"{name} lost a coverage condition")
                    words += len(pixels) // 4
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                pixels = (trial / ("integer_flags" + suffix)).read_bytes()
                value = (0xffffffff, 7, 0xc0000000, 11) if clipped else (31, 13, 0x3fffffff, 23)
                expected = b"".join(struct.pack("<4I", *(value if not clipped or 3 <= x < 11 and 3 <= y < 11
                                                        else (17, 29, 43, 71))) for y in range(16) for x in range(16))
                if pixels != expected:
                    raise ValueError("scalar flags or signed vector shift mismatch")
                words += len(pixels) // 4
            for name in ("survivor_saved", "survivor_intersection", "survivor_execz", "survivor_vcc"):
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    pixels = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(struct.pack("<4I", *(((31 if name == "survivor_vcc" and x & 2 else 7 + x),) * 4 if x % 2 and
                        (not clipped or 3 <= x < 11 and 3 <= y < 11) else (17, 29, 43, 71)))
                        for y in range(16) for x in range(16))
                    if pixels != expected:
                        raise ValueError(f"{name} lost a value defined before the kill")
                    words += len(pixels) // 4
            for clipped in (False, True):
                pixels = (trial / ("subset_kill_clipped.bin" if clipped else "subset_kill_full.bin")).read_bytes()
                expected = b"".join(struct.pack("<4I", *((31 if x % 2 else 11,) * 4 if
                    (not x % 2 or y % 2) and (not clipped or 3 <= x < 11 and 3 <= y < 11)
                    else (17, 29, 43, 71))) for y in range(16) for x in range(16))
                if pixels != expected:
                    raise ValueError("subset_kill changed pixels outside its selected mask")
                words += len(pixels) // 4
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                for name in ("uniform_subset_kill", "covered_subset_kill"):
                    pixels = (trial / (name + suffix)).read_bytes()
                    expected = b"".join(struct.pack("<4I", *((23 if x % 2 else 11,) * 4 if
                        not clipped or (3 <= x < 11 and 3 <= y < 11 and x % 2 == 0)
                        else (17, 29, 43, 71))) for y in range(16) for x in range(16))
                    if pixels != expected:
                        raise ValueError(f"{name} lost its uniform discard condition")
                    words += len(pixels) // 4
            for name in ("kill_quad", "kill_all"):
                for clipped in (False, True):
                    suffix = "_clipped.bin" if clipped else "_full.bin"
                    data = (trial / (name + suffix)).read_bytes()
                    expected = bytearray()
                    for y in range(16):
                        for x in range(16):
                            if name == "kill_quad" and x % 2 and (not clipped or 3 <= x < 11 and 3 <= y < 11):
                                expected.extend(struct.pack("<4f", *((x - 0.5,) * 4)))
                            else:
                                expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                    if data != expected:
                        raise ValueError(f"{name}{suffix} conditional whole-quad coverage mismatch")
                    words += len(expected) // 4
            for clipped in (False, True):
                suffix = "_clipped.bin" if clipped else "_full.bin"
                data = (trial / ("swizzle" + suffix)).read_bytes()
                expected = []
                for y in range(16):
                    for x in range(16):
                        origin = 1 + (x & ~1) + 16 * (y & ~1)
                        values = (origin, origin + 1, origin + 16, origin + 17)
                        expected.append(values if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71))
                if list(struct.iter_unpack("<4I", data)) != expected:
                    raise ValueError(f"swizzle{suffix} four quad broadcasts mismatch")
                words += len(data) // 4
                for i, values in enumerate(expected):
                    x, y = i % 16, i // 16
                    if not clipped or 3 <= x < 11 and 3 <= y < 11:
                        expected[i] = (0, values[1], 0, values[3]) if x % 2 else (63, 63, 63, 63)
                for name in ("swizzle_selected", "swizzle_reference"):
                    data = (trial / (name + suffix)).read_bytes()
                    if list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} inactive quad source or destination mismatch")
                    words += len(data) // 4
                for name in ("mask_else", "mask_else_skip", "save_mask32", "save_mask64", "invert_mask32", "invert_mask64", "difference_mask32", "difference_mask64", "mask_scalar", "mask_scalar_empty"):
                    data = (trial / (name + suffix)).read_bytes()
                    expected = [((7, 31, 7, 31) if x % 2 else (11, 13, 11, 13))
                                if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                for y in range(16) for x in range(16)]
                    if name.startswith(("invert_mask", "difference_mask")):
                        expected = [((11, 13, 11, 13) if x % 2 else (7, 31, 7, 31))
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                    if name.startswith("mask_scalar"):
                        expected = [(7 if name == "mask_scalar" and x % 2 else 11, 11) * 2
                                    if not clipped or 3 <= x < 11 and 3 <= y < 11 else (17, 29, 43, 71)
                                    for y in range(16) for x in range(16)]
                    if list(struct.iter_unpack("<4I", data)) != expected:
                        raise ValueError(f"{name}{suffix} complementary EXEC writes mismatch")
                    words += len(data) // 4
            for name in ("wqm32", "wqm64", "wqm_selected"):
                data = (trial / (name + "_full.bin")).read_bytes()
                expected = bytearray()
                for y in range(16):
                    for x in range(16):
                        if name == "wqm_selected" and x <= y:
                            seed_x, seed_y = x & ~1, y & ~1
                            selected = seed_x % 4 == seed_y % 4 == 0 and seed_x <= seed_y
                            rg = (7, 11) if selected else (31, 31)
                            expected.extend(struct.pack("<4I", *rg, *rg))
                        elif x <= y:
                            expected.extend(struct.pack("<3If", 7 if (x ^ 1) <= y else 31,
                                                        7 if x <= (y ^ 1) else 31, 7, (x ^ 1) + 0.5))
                        else:
                            expected.extend(struct.pack("<4I", 17, 29, 43, 71))
                if data != expected:
                    raise ValueError(f"{name} quad-neighbor pixels differ from the triangle reference")
                words += len(expected) // 4
        if packed:
            for clipped in (False, True):
                path = trial / ("sparse_clipped.bin" if clipped else "sparse_full.bin")
                expected = bytearray()
                for color in [(23, 46, 67, 89), (17, 29, 43, 71), (89, 67, 46, 23)]:
                    for y in range(16):
                        for x in range(16):
                            value = (17, 29, 43, 71) if clipped and not (3 <= x < 11 and 3 <= y < 11) else color
                            expected.extend(struct.pack("<4I", *value))
                if path.read_bytes() != expected:
                    raise ValueError(f"{path.name} render targets differ from the reference")
                words += len(expected) // 4
    return words, max_error, depth_pixels, stencil_export


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("emitter", "provider", "proton", "prefix", "compiler-dir", "dxv", "work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=False)
    # Each layout runs in a fresh GPU process. Mixing geometry or sampling
    # with the depth draw exposed a driver fault during adapter comparisons.
    results = [draw(args, layout) for layout in ("ordinary", "packed", "sampling", "geometry", "depth")]
    words = sum(r[0] for r in results)
    max_error = max(r[1] for r in results)
    report = dict(passed=True, adapter=args.adapter, words=words, max_interpolation_error=max_error, depth_stencil_pixels=sum(r[2] for r in results), shader_stencil_ref=results[-1][3])
    if not report["shader_stencil_ref"]:
        print("SKIP: this adapter does not support a pixel-shader stencil reference")
    args.output.write_text(json.dumps(report) + "\n")
    print(f"PASS: {words} color words and {report['depth_stencil_pixels']} depth/stencil pixels checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
