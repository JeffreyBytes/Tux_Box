import os
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools.reference.scarlett_worker_fixture import uav_shader


class DirectCompute(unittest.TestCase):
    def test_dxil_only_compute_cli(self):
        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            folder = Path(work)
            source = folder / "input.dxbc"
            source.write_bytes(uav_shader([0x7e0002ff, 0x12345678, 0xbf810000]))
            output = folder / "compute.dxil"
            profile = folder / "profile"
            subprocess.run([compiler, source, "--dxil-out", output, "--profile-out", profile], check=True)
            data = output.read_bytes()
            self.assertEqual(data[:4], b"DXBC")
            count, = struct.unpack_from("<I", data, 28)
            chunks = struct.unpack_from(f"<{count}I", data, 32)
            dxil = next(at for at in chunks if data[at:at + 4] == b"DXIL")
            model, = struct.unpack_from("<I", data, dxil + 8)
            self.assertEqual(model >> 16, 5)
            self.assertEqual(profile.read_text(), f"cs_{(model >> 4) & 15}_{model & 15}")
            self.assertEqual({p.name for p in folder.iterdir()}, {"input.dxbc", "compute.dxil", "profile"})

            # The literal word of the last instruction is missing.
            source.write_bytes(uav_shader([0x7e0002ff]))
            invalid = folder / "invalid.dxil"
            refused = subprocess.run([compiler, source, "--dxil-out", invalid], capture_output=True, text=True)
            self.assertEqual(refused.returncode, 1, refused.stderr)
            self.assertIn("truncated shader instruction", refused.stderr)
            self.assertFalse(invalid.exists())

            # A compute container relabelled as a pixel shader has no output signature.
            pixel = bytearray(uav_shader([0xbf810000]))
            first, second = struct.unpack_from("<II", pixel, 32)
            struct.pack_into("<I", pixel, first + 8, 0x60)
            pixel[second + 8 + 4 + 24] = 0
            source.write_bytes(pixel)
            unsupported = subprocess.run([compiler, source, "--dxil-out", invalid], capture_output=True, text=True)
            self.assertEqual(unsupported.returncode, 65, unsupported.stderr)
            self.assertIn("missing raster output signature", unsupported.stderr)
            self.assertFalse(invalid.exists())


class DirectRaster(unittest.TestCase):
    def test_vertex_and_pixel_comparison_matches_standalone(self):
        from tools.check_direct_raster import programs

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            for packed in (False, True):
                folder = Path(work) / str(packed)
                folder.mkdir()
                for name, program in programs(packed).items():
                    with self.subTest(packed=packed, name=name):
                        source = folder / (name + ".dxbc")
                        direct = folder / (name + ".dxil")
                        sidecar = folder / (name + ".comparison")
                        profile = folder / (name + ".profile")
                        source.write_bytes(program)
                        subprocess.run([compiler, source, "--dxil-out", direct, "--profile-out", profile], check=True)
                        stage = "vs" if name.endswith("vertex") else "gs" if name.endswith("geometry") else "ps"
                        self.assertEqual(profile.read_text(), stage + "_6_6")
                        comparison = subprocess.run([compiler, source, "--hlsl-out", folder / (name + ".hlsl"),
                                                     "--dxil-out", sidecar], capture_output=True, text=True)
                        if comparison.returncode and name in ("kill_quad", "kill_all", "same_vcc_arm"):
                            # The source backend refuses these conditional quad exchanges.
                            self.assertEqual(comparison.returncode, 65)
                            self.assertIn("quad exchange behind", comparison.stderr)
                            continue
                        self.assertEqual(comparison.returncode, 0, comparison.stderr)
                        self.assertEqual(direct.read_bytes(), sidecar.read_bytes())

    def test_merged_vertex_requires_its_own_lane_record_and_next_stage(self):
        from tools.check_direct_raster import merged_vertex_code, program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        inputs = [("POSITION", 0, 0, 3, 0, 3, 3), ("TEXCOORD", 1, 0, 3, 1, 3, 3)]
        outputs = [("SV_Position", 0, 1, 3, 0, 15, 0), ("TEXCOORD", 0, 0, 3, 1, 3, 0)]
        cases = [(0x8f068b06, 0x8f068a06),  # wave base uses a different record size
                 (0x00194102, 0x00192102),  # lane stride disagrees with the interface
                 (0xd9340010, 0xd9360010),  # global data share
                 (0xd9340010, 0xd9340020),  # writes into the following vertex
                 (0x00000d0f, 0x00000f0f),  # address exported as varying data
                 (0xbe802018, 0xbe80201a),  # jumps to an unknown address
                 (0xbe802018, 0xbf810000)]  # omits the handoff
        with TemporaryDirectory() as work:
            for word, replacement in cases:
                with self.subTest(replacement=replacement):
                    code = merged_vertex_code()
                    code[code.index(word)] = replacement
                    source = Path(work) / "vertex.dxbc"
                    output = Path(work) / "vertex.dxil"
                    source.write_bytes(program(1, code, inputs, outputs))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_predicated_sample_rejects_escaping_scalar_and_clobbered_mask(self):
        from examples.lanes.raster_fixture import SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
        from tools.check_direct_raster import masked_sample_code, program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [
            (0xbf8c3f70, 0x7e0e0214),  # export s20, set only in a taken sampling arm
            (0xf40c0100, 0xf40c0200),  # the eight-word descriptor now covers the saved mask
            (0xbf88000a, 0xbf880008),  # skip the descriptor setup but still execute the sample
        ]
        with TemporaryDirectory() as work:
            for before, after in cases:
                with self.subTest(before=hex(before)):
                    code = masked_sample_code(1)
                    code[code.index(before)] = after
                    source = Path(work) / "pixel.dxbc"
                    output = Path(work) / "pixel.dxil"
                    source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                               [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x102,
                                               user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                                               bindings=SAMPLER_PIXEL_RESOURCES))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_conditional_texture_masks_cannot_escape_to_unselected_quads(self):
        from examples.lanes.raster_fixture import SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
        from tools.check_direct_raster import masked_compare_code, program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            for words in ((0xd5010007, 0x00112e8b),  # explicit SGPR mask written inside the arm
                          (0xd5010007, 0x01a92e8b)):  # VCC written inside the arm
                with self.subTest(words=words):
                    source, output = Path(work) / "input.dxbc", Path(work) / "out.dxil"
                    code = masked_compare_code(1, after_restore=words)
                    source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                               [("SV_Target", 0, 64, 1, 0, 1, 0)], enabled=0x102,
                                               user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                                               bindings=SAMPLER_PIXEL_RESOURCES))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertFalse(output.exists())

    def test_nested_exec_edges_preserve_lane_and_scalar_definitions(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # s10 saves original coverage. s12 saves the outer selected mask.
        start = (0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680)
        cases = [
            # A wave skipping the inner block must not have lanes reactivated
            # from the older saved mask inside it.
            (0xbe8c047e, 0x7daa0681, 0xbf880002, 0x8afe7e0c, 0x7e080294),
            # Only the narrowed lanes initialized v7. The complement reads v7.
            (0x7d840681, 0xbe8c246a, 0x7e0e0294, 0x8afe7e0c, 0x7e080307),
        ]
        with TemporaryDirectory() as temp:
            source, out = Path(temp) / "input.dxbc", Path(temp) / "out.dxil"
            for body in cases:
                code = (*start, 0xbf880000 | len(body), *body, 0xbefe040a, 0xf800180f, 0x04040404, 0xbf810000)
                source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                           [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102))
                result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(out.exists())

    def test_only_an_empty_mask_can_ignore_an_uninitialized_move(self):
        from tools.check_direct_raster import survivor_execz_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Restore survivors before the v99 read. The move now has active lanes.
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            source.write_bytes(survivor_execz_program(empty=False))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("unbound raster operand Vgpr(99)", result.stderr)

    def test_pixel_loop_rejects_varying_induction(self):
        from tools.check_direct_raster import uniform_loop_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            # Start at zero, then add fragment X to the counter each round.
            source.write_bytes(uniform_loop_program(increment=0x4a121306))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("uniform back edge", result.stderr)

    def test_guarded_first_lane_checks_its_input_and_output_scope(self):
        from tools.check_direct_raster import guarded_first_lane_program, guarded_scalar_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [
            (guarded_scalar_program(export_value=(0x7e100200,)), "unbound raster operand Sgpr(0)"),
            (guarded_first_lane_program(source=0x7e120302), "uniform pixel value in v9"),
            (guarded_first_lane_program(export_value=(0x7e100200,)), "unbound raster operand Sgpr(0)"),
        ]
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for code, reason in cases:
                with self.subTest(reason=reason):
                    source.write_bytes(code)
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertIn(reason, result.stderr)

    def test_vertex_complement_cannot_supply_wave_scc(self):
        from tools.check_direct_raster import raw_vertex_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # An always-true comparison sets active bits. Inverting all 64 bits
        # may leave inactive bits set even when every active vertex sees zero.
        ops = (0xd4c20014, 0x00010080, 0x8994c114, 0xbf850001, 0x7e0a02f2)
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "vertex.dxbc", Path(tmp) / "out.dxil"
            source.write_bytes(raw_vertex_program(position_select=ops))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("defined uniform SCC", result.stderr)

    def test_uniform_subset_kill_checks_its_condition_and_skipped_scalar(self):
        from tools.check_direct_raster import uniform_subset_kill_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [
            # A differing value across selected pixels cannot drive the wave branch.
            {"comparison_source": 0x7e120302},
            # The taken arm left s2 numeric. The other arm replaced it with a mask.
            {"write": 0x7e140202},
        ]
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            for args in cases:
                with self.subTest(args=args):
                    source.write_bytes(uniform_subset_kill_program(**args))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_varying_accumulator_cannot_supply_a_uniform_branch(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Both factors are 1, but the destination initially holds fragment X.
        words = (0x7e080302, 0x7e0a02f2, 0x56080b05, 0x7c0408f4, 0x87ea6a7e, 0x7e0c0297,
                 0xbf870001, 0x7e0c028b, 0xf800180f, 0x06040604, 0xbf810000)
        with TemporaryDirectory() as temp:
            source, out = Path(temp) / "input.dxbc", Path(temp) / "out.dxil"
            source.write_bytes(program(0, words, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                       [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102))
            result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("unbound raster operand Vgpr(6)", result.stderr)

    def test_pixel_uniform_join_requires_a_uniform_value_on_each_edge(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # v4 is uniform before the branch. On one edge it receives pixel X,
        # so the old uniform value cannot reach a first-lane read at the join.
        code = (0xbe94047e, 0xbefe0a7e, 0x7e080281, 0xbf068008, 0xbf850001, 0x7e080302,
                0x7e180504, 0x7e08020c, 0xbefe0414, 0xf800180f, 0x04040404, 0xbf810000)
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "pixel.dxbc", Path(tmp) / "out.dxil"
            source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                       [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
                                       user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]],
                                       bindings=[[2, 0, 500, 500]]))
            result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("first lane needs a uniform pixel value", result.stderr)

    def test_complement_cannot_reuse_scalar_overwritten_in_guarded_arm(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # s16 starts at 9. One quad can replace it with a CBV word while a
        # different quad on the same guest wave goes straight to the other arm.
        code = (0xbe890380, 0xf4080004, 0xfa000000, 0xbe900389, 0x7e100f02, 0x36021083,
                0x7e080287, 0xd4c2000c, 0x02020281, 0xbe8c240c, 0xbf880003,
                0xf4200400, 0xfa000010, 0x7e080210, 0x8afe7e0c, 0xbf880001,
                0x7e080210, 0xbefe040c, 0xf800180f, 0x04040404, 0xbf810000)
        with TemporaryDirectory() as temp:
            source, out = Path(temp) / "input.dxbc", Path(temp) / "out.dxil"
            source.write_bytes(program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)],
                                       [("SV_Target", 0, 64, 1, 0, 15, 0)], enabled=0x102,
                                       user=[[3, 0, 1, 5, 8]], used=[[0x302, 0, 5, 0, 0x804]],
                                       bindings=[[2, 1, 5, 5]]))
            result = subprocess.run([compiler, source, "--dxil-out", out], capture_output=True, text=True)
            self.assertEqual(result.returncode, 65, result.stderr)
            self.assertIn("unbound raster operand Sgpr(16)", result.stderr)

    def test_interleaved_interpolation_uses_the_rasterizer_only_for_complete_pairs(self):
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        inputs = [("TEXCOORD", 0, 0, 3, 0, 3, 3)]
        target = [("SV_Target", 0, 64, 1, 0, 1, 0)]
        with TemporaryDirectory() as work:
            source, output = Path(work) / "input.dxbc", Path(work) / "out.hlsl"
            for between, pulled in ((0x7e140303, False),  # unrelated move from v3
                                    (0x0e140683, False),  # independent multiply with v3
                                    (0x0e140883, True),   # multiply reads the partial in v4
                                    (0x7e140304, True),   # reads the first partial from v4
                                    (0x7e020303, True)):  # overwrites the second weight in v1
                with self.subTest(between=hex(between)):
                    code = (0xc8100000, 0xc8140100, between, 0xc8150101, 0xc8110001,
                            0xf8001801, 4, 0xbf810000)
                    source.write_bytes(program(0, code, inputs, target, enabled=2))
                    subprocess.run([compiler, source, "--hlsl-out", output], check=True)
                    self.assertEqual("GetAttributeAtVertex(" in output.read_text(), pulled)

    def test_vertex_raw_srv_requires_a_complete_matching_argument(self):
        from tools.check_direct_raster import raw_vertex_program, raw_vertex_root

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = {
            "missing user argument": {"user": []},
            "user register mismatch": {"user": [[1, 0, 2, 8, 10]]},
            "used argument offset": {"used": [[0x100, 1, 7, 1, 0xa04]]},
            "typed buffer": {"bindings": [[5, 3, 7, 7]]},
            "ambiguous register space": {"bindings": [[4, 3, 7, 7], [4, 2, 7, 7]]},
            "divergent vertex mask feeds wave branch": {"position_select": (0x87ea147e, 0xbf870001, 0xbf800000)},
            "divergent vertex mask feeds scalar condition": {"position_select": (0x87ea147e, 0x8596807e)},
            "union of varying masks feeds wave branch": {"position_select": (
                0x7d840080, 0x88ea6a14, 0xbf870001, 0xbf800000)},
            "overwritten high word feeds mask intersection": {"position_select": (
                0x7d8a0080, 0xbe950380, 0x8794146a)},
            "divergent vertex mask overwritten high word": {"position_select": (0xbe950380,)},
            "vertex arm missing a definition": {"position_arms": [(0x7e1202f0,), (0x7e1002f3,)]},
            "vertex arm overwrites the saved EXEC": {"position_arms": [(0xbe940380, 0x7e1202f0), (0x7e1202f3,)]},
            "scalar from first arm read in second": {"position_arms": [(0xbe8203f0, 0x7e120202), (0x7e120202,)]},
            "wave scalar written in divergent arms escapes": {
                "position_arms": [(0xbe8203f0,), (0xbe8203f3,)], "after_arms": (0x7e120202,)},
            "first lane reads vertex ID": {"condition": [0x7e120500]},
            "first lane reads overwritten uniform": {"condition": [0x7e120281, 0x7e120300, 0x7e140509]},
            "first lane has a varying incoming arm": {"condition": [0x7e120300, 0xbf840001, 0x7e120281, 0x7e140509]},
            "complement after high mask word changed": {"condition": [0xbe950380, 0x8aea147e]},
            "overwritten mask high word": {"condition": [0xbe950380]},
            "mask value used as numeric data": {"condition": [0x7e100214]},
            "short buffer extent": {"extent": 0xbe9203c0},
            "wrong buffer format": {"format_word": 0x11014fad},
            "pixel-only root SRV": {"root": raw_vertex_root(visibility=5)},
            "root UAV": {"root": raw_vertex_root(kind=4)},
            "vertex access denied": {"root": raw_vertex_root(flags=2)},
        }
        with TemporaryDirectory() as work:
            source = Path(work) / "input.dxbc"
            for name, args in cases.items():
                with self.subTest(name=name):
                    output = Path(work) / (name + ".dxil")
                    source.write_bytes(raw_vertex_program(**args))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0, result.stderr)
                    self.assertFalse(output.exists())

    def test_geometry_rejects_invalid_addresses_and_incomplete_vertices(self):
        from tools.check_direct_raster import geometry_code, geometry_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        cases = [(0x000a04b0, 0x000a04af, "geometry"),  # wrong primitive stride
                 (0xd8dc0100, 0xd8de0100, "GDS"),        # global data share
                 (0x0005040c, 0x0005000c, "unbound"),    # export packed vertex addresses as color
                 (0xd8380302, 0xd8380100, "unwritten")]  # overlap the preceding output pair
        with TemporaryDirectory() as work:
            for needle, replacement, reason in cases:
                with self.subTest(replacement=replacement):
                    code = geometry_code()
                    code[code.index(needle)] = replacement
                    source = Path(work) / "geometry.dxbc"
                    output = Path(work) / "geometry.dxil"
                    source.write_bytes(geometry_program(code))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)
                    self.assertIn(reason, result.stderr)
                    self.assertFalse(output.exists())

    def test_vertex_heap_load_needs_all_four_descriptor_words(self):
        from tools.check_direct_raster import heap_vertex_code, heap_vertex_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Overwrite the high descriptor word before the scalar or vector load.
        for instruction in (0xf4200208, 0xe0381000):
            code = heap_vertex_code()
            code.insert(code.index(instruction), 0xbe930380)
            with self.subTest(instruction=hex(instruction)), TemporaryDirectory() as tmp:
                source = Path(tmp) / "vertex.dxbc"
                output = Path(tmp) / "vertex.dxil"
                source.write_bytes(heap_vertex_program(code))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(output.exists())

    def test_vertex_store_requires_a_complete_restore_and_a_local_descriptor(self):
        from tools.check_direct_raster import vertex_store_code, vertex_store_program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        # Clobber the saved pair, restore from a different pair, jump into the
        # store, or consume a descriptor word as numeric data.
        for old, new in ((0xf4080404, 0xf4080304), (0xbefe040c, 0xbefe040e),
                         (0xbf880006, 0xbf880004), (0x7e02028e, 0x7e020210)):
            with self.subTest(instruction=hex(new)), TemporaryDirectory() as tmp:
                code = vertex_store_code(1)
                code[code.index(old)] = new
                source = Path(tmp) / "vertex.dxbc"
                output = Path(tmp) / "vertex.dxil"
                source.write_bytes(vertex_store_program(code))
                result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True)
                self.assertEqual(result.returncode, 65, result.stderr)
                self.assertFalse(output.exists())

    def test_geometry_rejects_inaccessible_root_tables(self):
        from tools.check_direct_raster import geometry_code, geometry_program, geometry_root

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        with TemporaryDirectory() as work:
            for change in ({"visibility": 5}, {"flags": 0x10}, {"offset": 3}, {"kind": 0}):
                with self.subTest(change=change):
                    source = Path(work) / "geometry.dxbc"
                    output = Path(work) / "invalid.dxil"
                    source.write_bytes(geometry_program(geometry_code(), geometry_root(**change)))
                    result = subprocess.run([compiler, source, "--dxil-out", output], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 65, result.stderr)

    def test_pixel_resource_and_discard_proofs_reject_conflicting_operands(self):
        from examples.lanes.raster_fixture import PIXEL_CODE, PIXEL_RESOURCES, PIXEL_USED, PIXEL_USER
        from examples.lanes.raster_fixture import SAMPLER_PIXEL_CODE, SAMPLER_PIXEL_RESOURCES, SAMPLER_PIXEL_USED, SAMPLER_PIXEL_USER
        from tools.check_direct_raster import program

        compiler = os.environ.get("TUXBOX_XSHADER") or shutil.which("xshader")
        if not compiler:
            self.skipTest("set TUXBOX_XSHADER to exercise the compiler")
        output = [("SV_Target", 0, 64, 1, 0, 1, 0)]
        def table(code):
            return program(0, code, [], output, user=PIXEL_USER, used=PIXEL_USED, bindings=PIXEL_RESOURCES)

        sample = SAMPLER_PIXEL_CODE.index(0xf09c0108)
        # A taken branch skips the last literal offset. Folding that literal
        # into the sample would select the wrong texel.
        offset = (*SAMPLER_PIXEL_CODE[:sample], 0x7e040280, 0xbf068181, 0xbf850001, 0x7e040281,
                  0xf0dc010a, 0x00a10702, 0x504, *SAMPLER_PIXEL_CODE[sample + 2:])
        # The conditional write changes the texture descriptor on only one path.
        descriptor = (*SAMPLER_PIXEL_CODE[:sample], 0xbf068181, 0xbf850001, 0xbe840380,
                      *SAMPLER_PIXEL_CODE[sample:])
        def texture(code):
            return program(0, code, [], output, user=SAMPLER_PIXEL_USER, used=SAMPLER_PIXEL_USED,
                           bindings=SAMPLER_PIXEL_RESOURCES)
        # An unconditional jump bypasses the second offset definition.
        alternative_offset = (*SAMPLER_PIXEL_CODE[:sample], 0xbf068181, 0xbf850002, 0x7e040281,
                              0xbf820001, 0x7e040282, 0xf0dc010a, 0x00a10702, 0x504,
                              *SAMPLER_PIXEL_CODE[sample + 2:])
        def position(code):
            return program(0, code, [("SV_Position", 0, 1, 3, 0, 15, 1)], output, enabled=0x102)
        branch_tail = (0xbf860001, 0x7e080286, 0xf8001801, 4, 0xbf810000)
        def heap_texel(body):
            code = (0xbe800309, 0xbe810380, 0x8f028508, 0xf40c0100, 0x04000000,
                    0x7e080281, 0x7e0a0281, *body, 0xf8001801, 7, 0xbf810000)
            return program(0, code, [], output, user=[[0, 0, 1, 500, 8], [5, 0, 1, 0, 9]],
                           used=[[2, 0, 500, 0, 0x804]], bindings=[[2, 0, 500, 500]], features=1 << 25)
        cases = {
            # In whole-quad mode, a buffer load addressed by fragment X can
            # differ between lanes even when its descriptor is wave-uniform.
            "first_lane_varying_buffer": program(0, (
                0xbe8a047e, 0xbefe0a7e, *PIXEL_CODE[:5], 0x7e000f02, 0xe0301000, 0x80010000,
                0xbf8c3f70, 0xbefe040a, 0x7e180500, 0x7e00020c, *PIXEL_CODE[8:]),
                [("SV_Position", 0, 1, 3, 0, 15, 1)], output, enabled=0x102, user=PIXEL_USER,
                used=PIXEL_USED, bindings=PIXEL_RESOURCES),
            "store_in_whole_quad_mode": program(0, (
                0xbefe0a7e, *SAMPLER_PIXEL_CODE[:4], 0x7e0c0f02, 0x7e0e0f03, 0x7e0802f4, 0x7e0a02f2,
                0xf0201f08, 0x00010206, 0xf8001801, 2, 0xbf810000),
                [("SV_Position", 0, 1, 3, 0, 15, 3)], output, enabled=0x302, user=SAMPLER_PIXEL_USER,
                used=[[0x303, 0, 0, 0, 0x10908]], bindings=[[6, 1, 0, 0]]),
            # The comparison inside the chain can be skipped by a whole wave.
            # Its SGPR pair cannot select an output after restoring the entry mask.
            "escaped_chain_predicate": position((
                0x7e060f02, 0x36060683, 0x7e08028a, 0xbe8a047e, 0x7daa0680, 0xbf880005,
                0x7e080294, 0x7daa0681, 0xd4c20000, 0x00020683, 0x7e08029e, 0xbefe040a,
                0xd5010004, 0x00015080, 0xf8001801, 4, 0xbf810000)),
            "heap_texel_unknown_type": heap_texel((0xf0000108, 0x00010704, 0xbf8c3f70)),
            "heap_texel_overwritten_word": heap_texel((0xbe8b0380, 0xf0000108, 0x00010704, 0xbf8c3f70, 0x060e0f07)),
            # Fragment X can differ across guest wave halves. A host-wave vote
            # cannot implement a guest-wide branch from this comparison.
            # A return in the taken arm has no color export. The other arm's
            # export cannot initialize it.
            "missing_exit_color": program(0, (0xbf068008, 0xbf850001, 0xbf810000,
                                              0x7e080283, 0xf8001801, 4, 0xbf810000), [], output,
                                          user=[[0, 0, 1, 500, 8]], used=[[2, 0, 500, 0, 0x804]],
                                          bindings=[[2, 0, 500, 500]]),
            # Whole-quad EXEC minus original coverage leaves only helpers.
            # The number and placement of these lanes depends on rasterization.
            "helper_only_vcc": position((0xbe8e047e, 0xbefe0a7e, 0x8aea0e7e, 0xbefe040e,
                                         0x7e080286, 0xbf870001, 0x7e080281, 0xf8001801, 4, 0xbf810000)),
            "varying_first_lane": position((0x7e100502, 0x7e080208, 0xf8001801, 4, 0xbf810000)),
            "varying_vcc": position((0x7e080281, 0x7e020280, 0x7d840280, 0x7d840480, *branch_tail)),
            "overwritten_broadcast": position((0x7e080281, 0x7e020280, 0x7e020302, 0x7d840280, *branch_tail)),
            "alternate_texel_offset": texture(alternative_offset),
            "conditional_texel_offset": texture(offset),
            "conditional_descriptor": texture(descriptor),
            "address": table((PIXEL_CODE[0], 0xbe810381, *PIXEL_CODE[2:])),
            "pointer_as_color": table((*PIXEL_CODE[:2], 0x7e000200, *PIXEL_CODE[8:])),
            "descriptor_as_color": table((*PIXEL_CODE[:5], 0x7e000204, *PIXEL_CODE[8:])),
            # EXECZ can jump over this scalar write. Its value is not defined on every wave.
            "skipped_scalar": position((0x7e0c0f02, 0x36020c81, 0xbe88047e, 0x7da40281,
                                        0xbf880002, 0xbe83038b, 0x7e080287, 0x8afe7e08,
                                        0x7e080203, 0xbefe0408, 0xf8001801, 4, 0xbf810000)),
            # The saved mask is a pair. A scalar write into its high word invalidates the restore.
            "clobbered_mask_high": position((0x7e0c0f02, 0x36020c81, 0xbe88047e, 0x7da40281,
                                             0xbe89038b, 0x7e080287, 0x8afe7e08, 0x7e08028b,
                                             0xbefe0408, 0xf8001801, 4, 0xbf810000)),
            # A 64-bit comparison also reads v7. Only v6 was initialized.
            "kill_pair_high": position((0xbe80047e, 0xbe84047e, 0x7e0c0280, 0x7de40c80,
                                        0x8a847e04, 0xbf840005, 0x87fe0400, 0x7e080297,
                                        0xf8001801, 4, 0xbf810000, 0xbefe0404, 0xf8001890, 0, 0xbf810000)),
            # Restoring the mask saved before the second kill would resurrect those pixels.
            "stale_survivors": position((0xbe84047e, 0xbefe0a7e, 0x7e0c0f02, 0x360c0c81,
                                         0x7da40c80, 0x8a847e04, 0xbf84000a, 0xbe860404, 0xbefe0a04,
                                         0x7da40c81, 0x8a847e04, 0xbf840005, 0xbefe0406,
                                         0x7e080297, 0xf8001801, 4, 0xbf810000, 0xbefe0404,
                                         0xf8001890, 0, 0xbf810000)),
            # A different branch destination would bypass the null export.
            "kill_target": program(0, (0xbe80047e, 0xbe84047e, 0x7e040280, 0x7da40480, 0x8a847e04,
                                      0xbf840004, 0x87fe0400, 0x7e080297, 0xf8001801, 4, 0xbf810000,
                                      0xbefe0404, 0xf8001890, 0, 0xbf810000), [], output),
        }
        with TemporaryDirectory() as work:
            for name, data in cases.items():
                with self.subTest(name=name):
                    file = Path(work) / name
                    file.write_bytes(data)
                    dxil = file.with_suffix(".dxil")
                    run = subprocess.run([compiler, file, "--dxil-out", dxil], capture_output=True)
                    self.assertEqual(run.returncode, 65, run.stderr)
                    self.assertFalse(dxil.exists())
