import copy
import os
import struct
import sys
import traceback

CONTAINERS = [b'moov', b'trak', b'edts', b'mdia', b'minf', b'stbl']
DURATION_UNKNOWN = 0xFFFFFFFFFFFFFFFF

# oba_v5 - tests "no elst + track-level mdhd.duration = formal ISO unknown
# sentinel" (obmd_v1's mvhd trick, applied one level down at mdhd instead of
# mvhd), across four targets in one run:
#
#   video_main  - the REAL video track, modified in place (elst removed if
#                 present, its own mdhd.duration sentineled). Audio track
#                 untouched.
#   audio_main  - the REAL audio track, modified in place (elst removed,
#                 mdhd.duration sentineled). Video track untouched.
#   video_decoy - a NEW disabled duplicate of the video track spliced in
#                 (mirrors oba_v4's hide-the-track approach); the copy has
#                 its elst removed and mdhd.duration sentineled. Both
#                 original tracks are left 100% untouched.
#   audio_decoy - same, but duplicating the audio track instead.
#
# No poison/frame-inflation here - this isolates "duration field itself is
# unknown, with no edit list to fall back on" as its own single variable,
# separate from oba_v3/v4's sample-count poisoning.


class PoisonError(Exception):
    pass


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
    found = find_box(boxes, path)
    if not found:
        raise PoisonError(f"Required box path {b'/'.join(path).decode('latin1')!r} not found.")
    return found[0]


def walk(boxes, fn):
    for b in boxes:
        fn(b)
        if b['children']:
            walk(b['children'], fn)


def snapshot_chunk_offset_boxes(moov_boxes):
    snapshots = []
    def _visit(b):
        if b['name'] in (b'stco', b'co64'):
            is_co64 = (b['name'] == b'co64')
            fmt_char = "Q" if is_co64 else "I"
            entry_sz = 8 if is_co64 else 4
            data = b['data']
            cnt = struct.unpack(">I", data[4:8])[0]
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


def get_track_id(tkhd_data):
    is_v1 = tkhd_data[0] == 1
    return struct.unpack(">I", tkhd_data[20:24] if is_v1 else tkhd_data[12:16])[0]


def set_track_id(tkhd_data, new_id):
    off = 20 if tkhd_data[0] == 1 else 12
    return tkhd_data[:off] + struct.pack(">I", new_id) + tkhd_data[off+4:]


def clear_enabled_flag(tkhd_data):
    flags = int.from_bytes(tkhd_data[1:4], 'big')
    flags &= ~0x000001
    return tkhd_data[:1] + flags.to_bytes(3, 'big') + tkhd_data[4:]


def get_next_track_id(mvhd_data):
    is_v1 = mvhd_data[0] == 1
    off = 108 if is_v1 else 96
    return struct.unpack(">I", mvhd_data[off:off+4])[0]


def set_next_track_id(mvhd_data, new_id):
    off = 108 if mvhd_data[0] == 1 else 96
    return mvhd_data[:off] + struct.pack(">I", new_id) + mvhd_data[off+4:]


def sentinel_mdhd_duration(mdhd_data):
    """Same trick as obmd_v1's mvhd sentinel, one level down: force
    mdhd.duration to the ISO/IEC 14496-12 all-1s 'unknown' value, promoting
    v0->v1 only if the source can't hold the 64-bit sentinel on its own.
    timescale/creation/modification are left exactly as they were (creation/
    modification zero-extended on promotion, same as obmd_v1)."""
    version = mdhd_data[0]
    if version == 1:
        return mdhd_data[:20] + struct.pack(">Q", DURATION_UNKNOWN) + mdhd_data[28:]
    if version != 0:
        raise PoisonError(f"Unsupported mdhd version: {version}")
    version_flags = b'\x01' + mdhd_data[1:4]
    creation = b'\x00\x00\x00\x00' + mdhd_data[4:8]
    modification = b'\x00\x00\x00\x00' + mdhd_data[8:12]
    timescale = mdhd_data[12:16]
    duration = struct.pack(">Q", DURATION_UNKNOWN)
    tail = mdhd_data[20:]  # language + pre_defined, byte-identical
    return version_flags + creation + modification + timescale + duration + tail


def remove_elst(trak):
    edts = find_box(trak['children'], [b'edts'])
    if edts:
        trak['children'] = [c for c in trak['children'] if c is not edts[0]]
        return True
    return False


def build_variant(raw, top_boxes, moov_entry, mdat_entry, mode, kind, output_file):
    """mode: 'main' (modify the real track in place) or 'decoy' (duplicate,
    disable, modify the copy, leave both originals untouched).
    kind: 'video' or 'audio'."""
    moov_off, moov_size = moov_entry['offset'], moov_entry['size']
    mdat_off, mdat_size = mdat_entry['offset'], mdat_entry['size']
    moov_before_mdat = moov_off < mdat_off

    moov_boxes = parse_boxes(raw[moov_off+8:moov_off+moov_size])
    traks = find_box(moov_boxes, [b'trak'])

    target = None
    for trak in traks:
        hdlr = find_box(trak['children'], [b'mdia', b'hdlr'])
        want = b'vide' if kind == 'video' else b'soun'
        if hdlr and len(hdlr[0]['data']) >= 12 and hdlr[0]['data'][8:12] == want:
            target = trak
            break
    if not target:
        raise PoisonError(f"No {kind} track found.")

    if mode == 'main':
        had_elst = remove_elst(target)
        mdhd = require_box(target['children'], [b'mdia', b'mdhd'])
        mdhd['data'] = sentinel_mdhd_duration(mdhd['data'])
        log("INFO", f"[{kind}/main] elst removed={had_elst}, mdhd.duration -> sentinel on the REAL track in place.")
    else:  # decoy
        new_trak = copy.deepcopy(target)
        had_elst = remove_elst(new_trak)
        mvhd = require_box(moov_boxes, [b'mvhd'])
        tkhd_all = find_box(moov_boxes, [b'trak', b'tkhd'])
        existing_ids = [get_track_id(t['data']) for t in tkhd_all]
        new_id = max(existing_ids + [get_next_track_id(mvhd['data']) - 1]) + 1
        new_tkhd = require_box(new_trak['children'], [b'tkhd'])
        new_tkhd['data'] = set_track_id(new_tkhd['data'], new_id)
        new_tkhd['data'] = clear_enabled_flag(new_tkhd['data'])
        mvhd['data'] = set_next_track_id(mvhd['data'], new_id + 1)

        mdhd = require_box(new_trak['children'], [b'mdia', b'mdhd'])
        mdhd['data'] = sentinel_mdhd_duration(mdhd['data'])

        insert_at = next(idx for idx, t in enumerate(moov_boxes) if t is target) + 1
        moov_boxes.insert(insert_at, new_trak)
        log("INFO", f"[{kind}/decoy] new disabled track_ID={new_id}, elst removed={had_elst}, "
                     f"mdhd.duration -> sentinel on the COPY; original {kind} track untouched.")

    new_moov_body = build_boxes(moov_boxes)
    new_moov = struct.pack(">I4s", len(new_moov_body) + 8, b'moov') + new_moov_body

    tail_edge = max(mdat_off + mdat_size, moov_off + moov_size)
    prefix_boxes = [b for b in top_boxes if b['name'] not in (b'moov', b'mdat') and b['offset'] < min(mdat_off, moov_off)]
    trailer_boxes = [b for b in top_boxes if b['name'] not in (b'moov', b'mdat') and b['offset'] >= tail_edge]
    prefix_bytes = b"".join(raw[b['offset']:b['offset']+b['size']] for b in prefix_boxes)
    trailer_bytes = b"".join(raw[b['offset']:b['offset']+b['size']] for b in trailer_boxes)

    if moov_before_mdat:
        shift = (len(prefix_bytes) + len(new_moov)) - mdat_off
        if shift:
            snapshots = snapshot_chunk_offset_boxes(moov_boxes)
            apply_shift(snapshots, shift)
            new_moov_body = build_boxes(moov_boxes)
            new_moov = struct.pack(">I4s", len(new_moov_body) + 8, b'moov') + new_moov_body
            shift2 = (len(prefix_bytes) + len(new_moov)) - mdat_off
            if shift2 != shift:
                apply_shift(snapshots, shift2)
                new_moov_body = build_boxes(moov_boxes)
                new_moov = struct.pack(">I4s", len(new_moov_body) + 8, b'moov') + new_moov_body
                shift3 = (len(prefix_bytes) + len(new_moov)) - mdat_off
                if shift3 != shift2:
                    raise PoisonError("moov size did not settle after shifting stco/co64.")

        final = prefix_bytes + new_moov + raw[mdat_off:mdat_off+mdat_size] + trailer_bytes
    else:
        # moov after mdat: nothing downstream of moov exists to shift; mdat/prefix
        # stay exactly where they are, only moov's own bytes change (and it's last).
        final = prefix_bytes + raw[mdat_off:mdat_off+mdat_size] + new_moov + trailer_bytes

    with open(output_file, "wb") as out:
        out.write(final)
    log("SUCCESS", f"Wrote '{output_file}' ({len(final)} bytes).")


def build_all(input_file, output_dir):
    if not os.path.exists(input_file):
        raise PoisonError(f"File '{input_file}' does not exist.")
    with open(input_file, "rb") as f:
        raw = f.read()

    top_boxes = []
    i = 0
    while i < len(raw):
        if i + 8 > len(raw): break
        size, name = struct.unpack(">I4s", raw[i:i+8])
        if size == 1:
            size = struct.unpack(">Q", raw[i+8:i+16])[0]
        elif size == 0:
            size = len(raw) - i
        if size < 8 or i + size > len(raw):
            raise PoisonError(f"Malformed top-level box '{name!r}' at offset {i}.")
        top_boxes.append({'name': name, 'offset': i, 'size': size})
        i += size

    moov_entry = next(b for b in top_boxes if b['name'] == b'moov')
    mdat_entry = next(b for b in top_boxes if b['name'] == b'mdat')

    base = os.path.splitext(os.path.basename(input_file))[0]
    variants = [
        ('main', 'video', f'{base}_v5_video_main.mp4'),
        ('main', 'audio', f'{base}_v5_audio_main.mp4'),
        ('decoy', 'video', f'{base}_v5_video_decoy.mp4'),
        ('decoy', 'audio', f'{base}_v5_audio_decoy.mp4'),
    ]
    os.makedirs(output_dir, exist_ok=True)
    for mode, kind, name in variants:
        out_path = os.path.join(output_dir, name)
        log("INFO", f"--- building {name} ---")
        try:
            build_variant(raw, top_boxes, moov_entry, mdat_entry, mode, kind, out_path)
        except PoisonError as e:
            log("ERROR", f"{name}: {e}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python oba_v5.py <pristine_input.mp4> <output_dir>", file=sys.stderr)
        sys.exit(1)
    try:
        build_all(sys.argv[1], sys.argv[2])
    except Exception as e:
        log("ERROR", f"unexpected {type(e).__name__}: {e}")
        log("ERROR", traceback.format_exc().strip().replace("\n", "\n    "))
        sys.exit(1)
