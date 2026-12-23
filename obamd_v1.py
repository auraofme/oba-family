import os
import struct
import sys
import traceback

CONTAINERS = [b'moov', b'trak', b'edts', b'mdia', b'minf', b'stbl']
DURATION_UNKNOWN = 0xFFFFFFFFFFFFFFFF

# obamd_v1 - standalone "mvhd.duration = formal ISO unknown sentinel" patch,
# isolated from oba_v1's audio-poison logic so the two compose as two
# independent passes (obamd_v1 first, oba_v1 second - or either alone).
#
# What it does, and nothing else: promotes mvhd to version 1 if it isn't
# already (so the 64-bit all-1s sentinel fits), sets duration to
# DURATION_UNKNOWN, leaves every other field (timescale, rate, volume,
# matrix, next_track_ID, ...) byte-identical, and reflows the file the same
# way every other script in this family does (prefix/moov/mdat/trailer,
# snapshot+shift every stco/co64 exactly once from pristine values). It does
# NOT touch edts/elst, stts, tkhd, mdhd, or any track - those are other
# tools' jobs. It does NOT run against fragmented (moof/mfra) input - that
# shape has no single mvhd-sized moov to grow/reflow against a fixed mdat
# the way this technique assumes; the fMP4 family in this project (oba_v3_fmp4*,
# fix_stbl_*) uses an entirely different mechanism (per-fragment tfhd.base_data_offset
# patching) for a reason.
#
# "Bulletproof" here specifically means: handles mvhd already at v1, v0->v1
# promotion (which grows mvhd by 12 bytes and must reflow moov/mdat/stco
# exactly like a normal poison pass does), moov-before-mdat AND
# moov-after-mdat source layout (output is always faststart, matching the
# rest of this family), multiple moov/mdat top-level boxes (first one used,
# rest logged and ignored/dropped - same convention as oba_v1..v3), 64-bit
# ("largesize") top-level box headers, and >32-bit chunk offsets (promotes
# stco to co64 automatically, same snapshot_chunk_offset_boxes/apply_shift
# helper used everywhere else in this project). It does not assume AAC/H.264
# specifically or any particular track layout - mvhd is a single,
# well-defined, codec-independent box, so this applies to "almost any video"
# in the sense the source is a valid ISO-BMFF flat MP4/MOV at all.

class PoisonError(Exception):
    """Expected/recognized failure - unsupported or malformed source. Distinct
    from an unhandled bug so a batch runner can tell "doesn't fit the
    technique" apart from "the script itself broke"."""

def log(level, msg):
    prefixes = {"INFO": "[*]", "SUCCESS": "[+]", "ERROR": "[-]", "WARN": "[!]"}
    print(f"{prefixes.get(level, '[*]')} {msg}")

def parse_boxes(data):
    boxes = []
    i = 0
    while i < len(data):
        if i + 8 > len(data): break
        size, name = struct.unpack(">I4s", data[i:i+8])
        header_len = 8
        if size == 1:
            if i + 16 > len(data): break
            size = struct.unpack(">Q", data[i+8:i+16])[0]
            header_len = 16
        elif size == 0:
            size = len(data) - i
        if size < header_len or i + size > len(data): break
        box_data = data[i+header_len:i+size]
        if name in CONTAINERS:
            boxes.append({'name': name, 'children': parse_boxes(box_data), 'data': None})
        else:
            boxes.append({'name': name, 'children': [], 'data': box_data})
        i += size
    return boxes

def build_boxes(boxes):
    out = bytearray()
    for b in boxes:
        b_data = build_boxes(b['children']) if b['children'] else (b['data'] or b'')
        size = len(b_data) + 8
        out.extend(struct.pack(">I4s", size, b['name']))
        out.extend(b_data)
    return bytes(out)

def find_box(boxes, path):
    if not path: return [boxes]
    result = []
    for b in boxes:
        if b['name'] == path[0]:
            if len(path) == 1: result.append(b)
            else: result.extend(find_box(b['children'], path[1:]))
    return result

def require_box(boxes, path):
    """Like find_box(...)[0], but fails with a clear PoisonError instead of
    a raw IndexError when a mandatory box is missing/malformed."""
    found = find_box(boxes, path)
    if not found:
        raise PoisonError(f"Required box path {b'/'.join(path).decode('latin1')!r} not found - "
                          f"unsupported or malformed source.")
    return found[0]

def walk(boxes, fn):
    for b in boxes:
        fn(b)
        if b['children']:
            walk(b['children'], fn)

def snapshot_chunk_offset_boxes(moov_boxes):
    """Every stco/co64 in the tree, with its ORIGINAL (pristine, unshifted)
    offsets captured once. Shifting is always re-derived from this snapshot,
    never accumulated onto already-shifted data, so re-running a pass is safe."""
    snapshots = []
    def _visit(b):
        if b['name'] in (b'stco', b'co64'):
            is_co64 = (b['name'] == b'co64')
            fmt_char = "Q" if is_co64 else "I"
            entry_sz = 8 if is_co64 else 4
            data = b['data']
            if len(data) < 8:
                raise PoisonError(f"Malformed {b['name'].decode('latin1')} box (too short).")
            cnt = struct.unpack(">I", data[4:8])[0]
            if 8 + cnt * entry_sz > len(data):
                raise PoisonError(f"Malformed {b['name'].decode('latin1')} box "
                                  f"(declares {cnt} entries but data is too short).")
            offsets = list(struct.unpack(f">{cnt}{fmt_char}", data[8:8+cnt*entry_sz]))
            snapshots.append({'box': b, 'orig_name': b['name'], 'orig_offsets': offsets})
    walk(moov_boxes, _visit)
    return snapshots

def apply_shift(snapshots, shift):
    for snap in snapshots:
        b = snap['box']
        offsets = [o + shift for o in snap['orig_offsets']]
        is_co64 = (snap['orig_name'] == b'co64') or (max(offsets, default=0) > 0xFFFFFFFF)
        fmt_char = "Q" if is_co64 else "I"
        b['name'] = b'co64' if is_co64 else b'stco'
        b['data'] = struct.pack(">II", 0, len(offsets)) + struct.pack(f">{len(offsets)}{fmt_char}", *offsets)

def set_duration_unknown(data):
    """Forces mvhd.duration to the ISO/IEC 14496-12 all-1s 'unknown
    duration' sentinel, promoting version 0 -> 1 if needed so the 64-bit
    value fits. Every other field (rate, volume, matrix, next_track_ID, ...)
    is carried through byte-identical - only the width of creation_time/
    modification_time/duration changes on promotion (4 bytes -> 8 bytes
    each for the first two, 4 -> 8 for duration itself)."""
    if not data or len(data) < 4:
        raise PoisonError("Malformed 'mvhd' box (too short to contain a version/flags word).")
    version = data[0]
    if version == 1:
        if len(data) < 32:
            raise PoisonError("Malformed version-1 'mvhd' box (too short to contain duration).")
        return data[:24] + struct.pack('>Q', DURATION_UNKNOWN) + data[32:]
    if version != 0:
        raise PoisonError(f"Unsupported 'mvhd' version: {version} (only 0 and 1 are defined).")
    if len(data) < 20:
        raise PoisonError("Malformed version-0 'mvhd' box (too short to contain duration).")
    return (b'\x01' + data[1:4]           # version -> 1, flags carried through
            + b'\x00\x00\x00\x00' + data[4:8]    # creation_time   32 -> 64 bit
            + b'\x00\x00\x00\x00' + data[8:12]   # modification_time 32 -> 64 bit
            + data[12:16]                         # timescale, unchanged width
            + struct.pack('>Q', DURATION_UNKNOWN) # duration, now 64-bit sentinel
            + data[20:])                          # rate/volume/matrix/... byte-identical

def _build_obamd(input_file, output_file):
    """Does the actual work. Raises PoisonError for recognized/expected
    failures (bad input); lets any other exception propagate as a bug."""
    log("INFO", "Initializing obamd_v1 (mvhd.duration -> ISO 'unknown' sentinel, "
               "always outputs faststart, nothing else touched)...")
    log("INFO", f"Target: '{input_file}'")

    if not os.path.exists(input_file):
        raise PoisonError(f"File '{input_file}' does not exist.")
    if os.path.getsize(input_file) < 16:
        raise PoisonError(f"File '{input_file}' is too small to be a valid MP4.")

    with open(input_file, "rb") as f:
        raw = f.read()

    top_boxes = []
    i = 0
    while i < len(raw):
        if i + 8 > len(raw): break
        size, name = struct.unpack(">I4s", raw[i:i+8])
        if size == 1:
            if i + 16 > len(raw):
                raise PoisonError("Truncated 64-bit box header at top level.")
            size = struct.unpack(">Q", raw[i+8:i+16])[0]
        elif size == 0:
            size = len(raw) - i
        if size < 8 or i + size > len(raw):
            raise PoisonError(f"Malformed top-level box '{name!r}' at offset {i} "
                              f"(declared size {size} doesn't fit in the file).")
        top_boxes.append({'name': name, 'offset': i, 'size': size})
        i += size

    moof_candidates = [b for b in top_boxes if b['name'] == b'moof']
    if moof_candidates:
        raise PoisonError("'moof' box(es) found - this is a fragmented MP4. obamd_v1 only "
                          "supports flat (moov+mdat) input; use the oba_v3_fmp4* family instead.")

    moov_candidates = [b for b in top_boxes if b['name'] == b'moov']
    mdat_candidates = [b for b in top_boxes if b['name'] == b'mdat']
    if not moov_candidates or not mdat_candidates:
        raise PoisonError("Mandatory atoms ('moov' or 'mdat') missing.")
    if len(moov_candidates) > 1:
        log("WARN", f"{len(moov_candidates)} 'moov' boxes found; using the first, ignoring the rest.")
    if len(mdat_candidates) > 1:
        log("WARN", f"{len(mdat_candidates)} 'mdat' boxes found; using only the first as the real "
                    f"payload - any additional mdat data will be dropped from the output.")
    moov_entry, mdat_entry = moov_candidates[0], mdat_candidates[0]
    already_faststart = moov_entry['offset'] < mdat_entry['offset']
    log("INFO", f"Input layout: {'already faststart (moov before mdat)' if already_faststart else 'NOT faststart (mdat before moov) - will relocate moov'}")

    mdat_off, mdat_size = mdat_entry['offset'], mdat_entry['size']
    moov_off, moov_size = moov_entry['offset'], moov_entry['size']

    tail_edge = max(mdat_off + mdat_size, moov_off + moov_size)
    prefix_boxes = [b for b in top_boxes if b['name'] not in (b'moov', b'mdat') and b['offset'] < min(mdat_off, moov_off)]
    trailer_boxes = [b for b in top_boxes if b['name'] not in (b'moov', b'mdat') and b['offset'] >= tail_edge]
    prefix_bytes = b"".join(raw[b['offset']:b['offset']+b['size']] for b in prefix_boxes)
    trailer_bytes = b"".join(raw[b['offset']:b['offset']+b['size']] for b in trailer_boxes)

    if not prefix_bytes.startswith(b'\x00\x00\x00'):
        log("WARN", "Prefix bytes don't look like they start with a normal box header ('ftyp' expected first).")

    moov_boxes = parse_boxes(raw[moov_off+8:moov_off+moov_size])
    if not moov_boxes:
        raise PoisonError("'moov' box is empty or failed to parse.")

    mvhd = require_box(moov_boxes, [b'mvhd'])
    old_mvhd_version = mvhd['data'][0] if mvhd['data'] else None
    mvhd['data'] = set_duration_unknown(mvhd['data'])
    log("INFO", f"mvhd.duration set to unknown sentinel (version {old_mvhd_version} -> "
               f"{mvhd['data'][0]}).")

    snapshots = snapshot_chunk_offset_boxes(moov_boxes)

    def apply_all(shift):
        apply_shift(snapshots, shift)

    # Pass 1: placeholder shift=0, just to measure the final moov size (mvhd
    # already grew if it was promoted v0->v1; entry *widths* in stco/co64 -
    # not values - are what determine their box size, so this is stable
    # between passes as long as we don't cross the 32-bit boundary).
    apply_all(0)
    new_moov_body = build_boxes(moov_boxes)
    new_moov_size = len(new_moov_body) + 8

    new_mdat_offset = len(prefix_bytes) + new_moov_size
    shift = new_mdat_offset - mdat_off

    # Pass 2: real shift.
    apply_all(shift)
    new_moov_body = build_boxes(moov_boxes)
    new_moov_size = len(new_moov_body) + 8
    if len(prefix_bytes) + new_moov_size != new_mdat_offset:
        raise PoisonError("Internal consistency check failed: moov size changed between passes "
                          "(likely crossed the 32-bit offset boundary on a huge source).")

    try:
        with open(output_file, "wb") as out:
            out.write(prefix_bytes)
            out.write(struct.pack(">I4s", new_moov_size, b'moov'))
            out.write(new_moov_body)
            out.write(raw[mdat_off:mdat_off+mdat_size])   # mdat payload, byte-identical, just relocated
            out.write(trailer_bytes)                        # whatever genuinely trailed the original file
    except OSError as e:
        raise PoisonError(f"Failed to write output file '{output_file}': {e}")

    log("SUCCESS", f"Wrote '{output_file}': mvhd.duration -> unknown sentinel, "
                   f"layout={'faststart (unchanged)' if already_faststart else 'converted to faststart'}, "
                   f"shift={shift}. Every track/sample table byte-identical.")

def build_obamd(input_file, output_file):
    """Public entry point. Never raises - returns True on success, False on
    any failure (expected or not), after logging a clean message. Safe to
    call in a loop over many files without a wrapping try/except."""
    try:
        _build_obamd(input_file, output_file)
        return True
    except PoisonError as e:
        log("ERROR", f"{input_file}: {e}")
        return False
    except Exception as e:
        log("ERROR", f"{input_file}: unexpected {type(e).__name__}: {e}")
        log("ERROR", traceback.format_exc().strip().replace("\n", "\n    "))
        return False

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python obamd_v1.py <pristine_input.mp4> <output.mp4>", file=sys.stderr)
        sys.exit(1)
    ok = build_obamd(sys.argv[1], sys.argv[2])
    sys.exit(0 if ok else 1)
