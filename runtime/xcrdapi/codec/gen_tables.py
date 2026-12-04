"""Generate BC1, BC3, BC4, BC5 and BC7 Rust tables from synthetic probe measurements.

Run python gen_tables.py OUTPUT to regenerate using only Python. The measurement
file records each probe request (format and lane symbols, or a BC7 control header)
followed by the response bytes in hex. An optional probe command after OUTPUT
uses a live codec with the same request/response protocol instead.
"""
import argparse
from functools import partial
import itertools
from pathlib import Path
import subprocess
import tempfile


def read_measurements(path):
    measured = {}
    for line in path.read_text(encoding="ascii").splitlines():
        request, response = line.rsplit(" ", 1)
        if request in measured:
            raise ValueError(f"duplicate measurement for {request}")
        measured[request] = bytes.fromhex(response)

    def lookup(requests):
        try:
            return [measured[request] for request in requests]
        except KeyError as exc:
            raise ValueError(f"missing measurement for {exc.args[0]}") from exc

    return lookup


def run_probe(command, requests):
    # A Wine service can inherit a pipe and keep it open after the probe exits.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as output:
        subprocess.run(command, input="".join(f"{r}\n" for r in requests),
                       stdout=output, text=True, check=True)
        output.seek(0)
        return [bytes.fromhex(line) for line in output]


def query(reference, requests):
    responses = reference(requests)
    for request, response in zip(requests, responses, strict=True):
        kind = request.split(" ", 1)[0]
        expected = 2 if kind == "control" else 8 if kind in ("1", "4") else 16
        if len(response) != expected:
            raise ValueError(f"expected {expected} bytes for {request}, got {len(response)}")
    return responses


def symbols(fmt):
    return [bytearray(1 if fmt in (1, 4) else 2) for _ in range(16 if fmt == 7 else 12)]


def probe(fmt, lanes):
    return f"{fmt} {b''.join(lanes).hex()}"


def split(value):
    return [sum(((value >> (2 * j + i)) & 1) << j for j in range(4)) for i in (0, 1)]


def colour_endpoints(block):
    fields = []
    for start in (0, 2):
        v = int.from_bytes(block[start:start + 2], "little")
        fields.extend((v >> 11, (v >> 5) & 63, v & 31))
    return fields


def indices(data, width, count):
    bits = int.from_bytes(data, "little")
    return [(bits >> (width * i)) & ((1 << width) - 1) for i in range(count)]


ALPHA_CODES = (0, 2, 3, 4, 5, 6, 7, 1)
COLOUR_CODES = (0, 2, 3, 1)


def ranks(reference, fmt, lane, count):
    requests = []
    for symbol in range(count):
        lanes = symbols(fmt)
        lanes[lane][0] = symbol
        requests.append(probe(fmt, lanes))
    result = []
    for block in query(reference, requests):
        if count == 64:
            pair = indices(block[2:8], 3, 2)
            result.append([ALPHA_CODES.index(v) for v in pair])
        else:
            codes = indices(block[-4:], 2, 16)
            quad = [codes[k] for k in (0, 1, 4, 5)]
            result.append(quad if fmt == 1 else [COLOUR_CODES.index(v) for v in quad])
    if len(set(map(tuple, result))) != count:
        raise ValueError(f"BC{fmt} lane {lane} rank table is incomplete")
    return result


def window(reference):
    requests = []
    for slot in range(1, 256):
        # Block zero reads slot (-distance) mod 256. Lane zero is zigzag signed.
        distance = ((-slot + 128) % 256) - 128
        lanes = symbols(1)
        lanes[0][0] = 2 * distance if distance >= 0 else -2 * distance - 1
        requests.append(probe(1, lanes))
    return [[0] * 6] + [colour_endpoints(block) for block in query(reference, requests)]


def bcn_dictionary(reference, fmt, pairs, quads):
    base = symbols(fmt)
    # Select zero residuals using the measured rank tables.
    pair_lanes = {3: range(3, 7), 4: range(4, 12), 5: range(4, 12)}[fmt]
    for lane in pair_lanes:
        base[lane][:] = [pairs.index([0, 0])] * len(base[lane])
    if fmt == 3:
        for lane in (10, 11):
            base[lane][:] = [quads.index([0] * 4)] * 2
    requests = []
    for distance in range(1, 256):
        # Equal endpoint and index references give a zero lane-zero delta.
        base[1][:] = [distance] if fmt == 4 else split(distance)
        requests.append(probe(fmt, base))
    entries = []
    for block in query(reference, requests):
        ep, ix = [], []
        for offset in range(0, len(block), 8):
            part = block[offset:offset + 8]
            if fmt == 3 and offset == 8:
                ep.extend(colour_endpoints(part))
                ix.extend(COLOUR_CODES.index(v) for v in indices(part[4:], 2, 16))
            else:
                ep.extend(v ^ 128 for v in part[:2])
                ix.extend(ALPHA_CODES.index(v) for v in indices(part[2:], 3, 16))
        entries.append((ep, ix))
    return entries


PARTITION_BITS = (4, 6, 6, 6, 0, 0, 0, 6)
SUBSETS = (3, 2, 3, 2, 1, 1, 1, 2)
COLOUR_BITS = (4, 6, 5, 7, 5, 7, 7, 5)
ALPHA_BITS = (0, 0, 0, 0, 6, 8, 7, 5)


def bc7_controls(reference):
    headers = []
    requests = []
    for mode in range(8):
        for part, rotation, selection in itertools.product(
                range(1 << PARTITION_BITS[mode]), range(4 if mode in (4, 5) else 1),
                range(2 if mode == 4 else 1)):
            header = ((part | rotation | selection << 2) << (mode + 1)) | (1 << mode)
            headers.append((mode, part, rotation, selection))
            requests.append(f"control {header}")
    controls = dict(zip(headers, query(reference, requests), strict=True))
    if len(set(controls.values())) != 285:
        raise ValueError("BC7 controls are incomplete")
    return controls


def bc7_fields(block, mode, rotation):
    """Read the predictor bits exposed by this zero-residual BC7 block."""
    bits = int.from_bytes(block, "little")

    def take(width):
        nonlocal bits
        value = bits & ((1 << width) - 1)
        bits >>= width
        return value

    if take(mode + 1) != 1 << mode or take(PARTITION_BITS[mode]) != 0:
        raise ValueError("unexpected BC7 mode or partition")
    if mode == 5 and take(2) != rotation:
        raise ValueError("unexpected BC7 rotation")
    order = [0, 1, 2, 3]
    if rotation:
        order[rotation - 1], order[3] = order[3], order[rotation - 1]
    rows = SUBSETS[mode]
    fields = {}
    for ch, width in zip(order, [COLOUR_BITS[mode]] * 3 + [ALPHA_BITS[mode]]):
        if width:
            for row, end in itertools.product(range(rows), range(2)):
                fields[row, ch, end] = (width, take(width))
    if mode in (3, 6, 7):
        for row, end in itertools.product(range(rows), range(2)):
            key = row, 0, end
            width, value = fields[key]
            fields[key] = (width + 1, (value << 1) | take(1))
    ix = {}
    if mode in (5, 6):
        for plane, width in enumerate([2, 2] if mode == 5 else [4]):
            for pixel in range(16):
                # All partitions omit the high bit of pixel zero. It can never
                # affect a stored index, including after another prediction.
                ix[plane, pixel] = (width, take(width - int(pixel == 0)))
    return fields, ix


def bc7_dictionary(reference, controls):
    # These projections expose every predictor bit the supported BC7 modes can use.
    # Rotation gives each channel eight bits in subset zero. Mode 3 supplies the
    # two-subset RGB endpoints, mode 7 their alpha, and mode 2 three-subset RGB.
    projections = [(2, 0), (3, 0), (7, 0), (6, 0)] + [(5, rotation) for rotation in range(4)]
    requests = []
    for distance, (mode, rotation) in itertools.product(range(1, 256), projections):
        lanes = symbols(7)
        lanes[1][:] = split(distance)
        lanes[15][:] = controls[mode, 0, rotation, 0]
        requests.append(probe(7, lanes))
    blocks = iter(query(reference, requests))
    result = []
    for _ in range(255):
        endpoints, indices_ = {}, {}
        for mode, rotation in projections:
            fields, ix = bc7_fields(next(blocks), mode, rotation)
            for target, observed in ((endpoints, fields), (indices_, ix)):
                for key, (width, value) in observed.items():
                    old_width, old_value = target.get(key, (0, 0))
                    common = min(width, old_width)
                    if value >> (width - common) != old_value >> (old_width - common):
                        raise ValueError(f"inconsistent projections at entry {len(result)}, field {key}")
                    if width > old_width:
                        target[key] = width, value
        ep = [0] * 24
        for (row, ch, end), (width, value) in endpoints.items():
            ep[row * 8 + ch * 2 + end] = value << (8 - width)
        ix = [0] * 32
        for (plane, pixel), (width, value) in indices_.items():
            ix[plane * 16 + pixel] = value << (4 - width)
        # Each measured row already includes the reference decoder's subset-zero
        # fallback. Storing the three predictions directly avoids guessing how many
        # subsets the original dictionary entry contained.
        result.append((3, ep, ix))
    return result


def array(name, rust_type, items, per_line=1):
    def render(value):
        if isinstance(value, tuple):
            return "(" + ", ".join(map(render, value)) + ")"
        if isinstance(value, list):
            return "[" + ", ".join(map(str, value)) + "]"
        return str(value)
    lines = ["    " + " ".join(render(v) + "," for v in items[i:i + per_line])
             for i in range(0, len(items), per_line)]
    descriptions = {
        "WINDOW": "Endpoint fields R0 G0 B0 R1 G1 B1 by window slot. Slot zero is unused.",
        "QUADS": "Four quadrant values per symbol, in TL, TR, BL, BR order.",
        "PAIRS": "Index-line position residuals of the two pixels of each symbol.",
        "CONTROLS": "BC7 control lane symbols E and O, mode, partition, rotation and index selection.",
        "DICTIONARY": "Predictors for distances 1 through 255 before the start of a chunk.",
    }
    return f"/// {descriptions[name]}\n#[rustfmt::skip]\npub const {name}: [{rust_type}; {len(items)}] = [\n" + "\n".join(lines) + "\n];\n"


def generate(reference):
    source = {}
    quads = ranks(reference, 1, 8, 256)
    source[1] = [array("WINDOW", "[u8; 6]", window(reference)), array("QUADS", "[u8; 4]", quads, 8)]
    for fmt, ep_width, ix_width in ((3, 8, 32), (4, 2, 16), (5, 4, 32)):
        pairs = ranks(reference, fmt, 3 if fmt == 3 else 4, 64)
        tables = [array("PAIRS", "[u8; 2]", pairs, 8)]
        quads = ranks(reference, 3, 10, 256) if fmt == 3 else []
        if quads:
            tables.append(array("QUADS", "[u8; 4]", quads, 8))
        entries = bcn_dictionary(reference, fmt, pairs, quads)
        tables.append(array("DICTIONARY", f"([u8; {ep_width}], [u8; {ix_width}])", entries))
        source[fmt] = tables
    controls = bc7_controls(reference)
    rows = sorted(([e, o, *hdr] for hdr, (e, o) in controls.items()), key=lambda row: (row[1], row[0]))
    source[7] = [array("CONTROLS", "[u8; 6]", rows, 6),
                 array("DICTIONARY", "(u8, [u8; 24], [u8; 32])", bc7_dictionary(reference, controls))]
    return source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs="*", help="optional live reference probe and its arguments")
    args = parser.parse_args()
    if args.command:
        reference = partial(run_probe, args.command)
    else:
        reference = read_measurements(Path(__file__).with_name("table_measurements.txt"))
    source = generate(reference)
    args.output.mkdir(parents=True, exist_ok=True)
    for fmt, tables in source.items():
        header = f"//! BC{fmt} format tables measured with synthetic BCPack streams by gen_tables.py.\n\n"
        (args.output / f"bc{fmt}.rs").write_text(header + "\n".join(tables), encoding="utf-8", newline="\n")
