#!/usr/bin/env python3
"""Add a silent AAC tail and two shared-data audio tracks, without FFmpeg.

The first track switches only its final silent AAC samples to an SL/SR PCE.
The second track remains stereo. Existing encoded samples are not modified.
Supports conventional, self-contained, unencrypted AAC-LC stereo MP4.
"""
import copy
import os
import struct
import sys
import traceback
from pathlib import Path

# CONFIGURATION (same style as oba_v3.py)
SILENCE_SECONDS = 0.35
TAIL_SAMPLES = 8
MAX_MOOV_BYTES = 256 * 1024 * 1024
MAX_AUDIO_SAMPLES = 5_000_000
# AAC-LC stereo CPE, tag 0, 1024 samples/channel, digitally silent.
SILENT_AAC_LC = bytes.fromhex('211004608c1c')
SAMPLE_RATES = (96000, 88200, 64000, 48000, 44100, 32000, 24000,
                22050, 16000, 12000, 11025, 8000, 7350)
CONTAINERS = {b'moov', b'trak', b'edts', b'mdia', b'minf', b'stbl', b'dinf'}

class PoisonError(Exception):
    """Input is unsupported or inconsistent; no output should be left behind."""

def log(level, msg):
    print(f"{ {'INFO':'[*]', 'SUCCESS':'[+]', 'WARN':'[!]', 'ERROR':'[-]'}.get(level, '[*]') } {msg}")

class Box:
    def __init__(self, kind, payload=b'', children=None, extended=False):
        self.kind, self.payload, self.children, self.extended = kind, payload, children, extended
    def encode(self):
        body = b''.join(x.encode() for x in self.children) if self.children is not None else self.payload
        size = len(body) + (16 if self.extended else 8)
        if self.extended or size > 0xffffffff:
            return struct.pack('>I4sQ', 1, self.kind, len(body) + 16) + body
        return struct.pack('>I4s', size, self.kind) + body

def parse_boxes(data, start=0, end=None):
    if end is None: end = len(data)
    out = []
    while start < end:
        if start + 8 > end: raise PoisonError(f'Truncated box header at {start}')
        size, kind = struct.unpack_from('>I4s', data, start)
        header = 8
        extended = size == 1
        if extended:
            if start + 16 > end: raise PoisonError('Truncated extended box header')
            size = struct.unpack_from('>Q', data, start + 8)[0]
            header = 16
        elif size == 0:
            size = end - start
        if size < header or start + size > end:
            raise PoisonError(f'Invalid {kind!r} box at {start}')
        a, b = start + header, start + size
        children = parse_boxes(data, a, b) if kind in CONTAINERS else None
        out.append(Box(kind, data[a:b] if children is None else b'', children, extended))
        start = b
    return out

def walk(boxes):
    for box in boxes:
        yield box
        if box.children is not None:
            yield from walk(box.children)

def child(parent, kind, required=True):
    found = [x for x in (parent.children or []) if x.kind == kind]
    if len(found) > 1 or (required and len(found) != 1):
        raise PoisonError(f'Expected {"one" if required else "at most one"} {kind!r} inside {parent.kind!r}')
    return found[0] if found else None

def read_top(path):
    size = path.stat().st_size
    items = []
    with path.open('rb') as f:
        pos = 0
        while pos < size:
            if pos + 8 > size: raise PoisonError(f'Truncated top-level header at {pos}')
            f.seek(pos); head = f.read(8)
            n, kind = struct.unpack('>I4s', head); header = 8; zero = n == 0
            if n == 1:
                ext = f.read(8)
                if len(ext) != 8: raise PoisonError('Truncated extended top-level header')
                n = struct.unpack('>Q', ext)[0]; header = 16
            elif zero:
                n = size - pos
            if n < header or pos + n > size:
                raise PoisonError(f'Invalid top-level {kind!r} at {pos}')
            if zero and n > 0xffffffff:
                raise PoisonError('A size-zero top-level box larger than 4 GiB cannot be preserved safely')
            items.append(dict(kind=kind, pos=pos, size=n, header=header, zero=zero))
            pos += n
    return items, size

def descriptor(data, pos, limit):
    if pos >= limit: raise PoisonError('Missing MPEG-4 descriptor')
    tag = data[pos]; pos += 1; size = 0
    for _ in range(4):
        if pos >= limit: raise PoisonError('Truncated descriptor length')
        b = data[pos]; pos += 1; size = (size << 7) | (b & 127)
        if not b & 128: break
    else: raise PoisonError('Invalid descriptor length')
    if pos + size > limit: raise PoisonError('Descriptor exceeds parent')
    return tag, pos, pos + size

def make_descriptor(tag, payload):
    n = len(payload)
    if n >= 1 << 28: raise PoisonError('Descriptor too large')
    return bytes([tag, 128 | (n >> 21 & 127), 128 | (n >> 14 & 127),
                  128 | (n >> 7 & 127), n & 127]) + payload

def pce_asc(rate_index):
    bits = ''
    for value, width in [(2,5),(rate_index,4),(0,4),(0,1),(0,1),(0,1),
                         (0,4),(1,2),(rate_index,4),(0,4),(1,4),(0,4),
                         (0,2),(0,3),(0,4),(0,1),(0,1),(0,1),(1,1),(0,4)]:
        bits += format(value, '0' + str(width) + 'b')
    bits += '0' * (-len(bits) % 8) + '00000000'
    return int(bits, 2).to_bytes(len(bits)//8, 'big')

def validate_asc(config):
    if len(config) < 2 or config[0] >> 3 != 2 or (config[1] >> 3 & 15) != 2 or config[1] & 7:
        raise PoisonError('Requires ordinary AAC-LC stereo with 1024-sample frames')
    rate = ((config[0] & 7) << 1) | (config[1] >> 7)
    if rate >= len(SAMPLE_RATES): raise PoisonError('Explicit or reserved AAC sample rate is unsupported')
    # AAC-LC ASC may contain the backward-compatible sync extension written by
    # common muxers.  Accept it only when it explicitly says SBR is absent.
    extra = ''.join(format(x, '08b') for x in config[2:])
    if '1' in extra:
        if len(extra) < 17 or int(extra[:11], 2) != 0x2b7 or int(extra[11:16], 2) != 5:
            raise PoisonError('Unknown extended AAC config; refusing to discard it')
        if extra[16] != '0' or '1' in extra[17:]:
            raise PoisonError('SBR/PS or additional AAC extensions are unsupported')
    return rate

def alternate_esds(payload):
    if len(payload) < 4 or payload[:4] != bytes(4): raise PoisonError('Expected version-0 ESDS')
    tag, start, end = descriptor(payload, 4, len(payload))
    if tag != 3 or end-start < 3 or payload[start+2] != 0:
        raise PoisonError('Unsupported ES descriptor flags')
    pos = start + 3; parts = []; configs = 0; rate = None
    while pos < end:
        tag, a, b = descriptor(payload, pos, end)
        if tag != 4:
            parts.append(payload[pos:b])
        else:
            if b-a < 13 or payload[a] != 64: raise PoisonError('Expected MPEG-4 Audio decoder config')
            q = a + 13; children = []
            while q < b:
                typ, x, y = descriptor(payload, q, b)
                if typ == 5:
                    rate = validate_asc(payload[x:y]); configs += 1
                    children.append(make_descriptor(5, pce_asc(rate)))
                else:
                    children.append(payload[q:y])
                q = y
            parts.append(make_descriptor(4, payload[a:a+13] + b''.join(children)))
        pos = b
    if configs != 1: raise PoisonError('Expected exactly one AudioSpecificConfig')
    return payload[:4] + make_descriptor(3, payload[start:start+3] + b''.join(parts)) + payload[end:], rate

def make_alternate_description(stbl):
    sd = child(stbl, b'stsd'); p = sd.payload
    if len(p) < 44 or p[:4] != bytes(4) or struct.unpack_from('>I', p, 4)[0] != 1:
        raise PoisonError('Requires one version-0 audio sample description')
    entry = p[8:]
    if len(entry) < 36 or entry[4:8] != b'mp4a' or struct.unpack_from('>I',entry)[0] != len(entry) or entry[16:18] != bytes(2):
        raise PoisonError('Requires a version-0 unencrypted mp4a sample entry')
    if struct.unpack_from('>H', entry, 24)[0] != 2:
        raise PoisonError('Audio sample entry is not stereo')
    ext = parse_boxes(entry, 36, len(entry))
    esds = [x for x in ext if x.kind == b'esds']
    if len(esds) != 1 or any(x.kind in (b'wave', b'sinf') for x in ext):
        raise PoisonError('Requires a direct unencrypted ESDS')
    esds[0].payload, rate = alternate_esds(esds[0].payload)
    second = bytearray(entry[:36] + b''.join(x.encode() for x in ext))
    struct.pack_into('>I', second, 0, len(second))
    sd.payload = p[:4] + struct.pack('>I', 2) + entry + second
    return rate

def fullbox_version(payload, label):
    if len(payload) < 4 or payload[0] not in (0, 1):
        raise PoisonError(f'Unsupported or truncated {label} version')
    return payload[0]

def time_fields(box, header):
    p = box.payload; ver = fullbox_version(p, header)
    if header in ('mvhd','mdhd'):
        tpos, dpos, width = ((20,24,8) if ver else (12,16,4))
    else:
        tpos, dpos, width = (None, (28 if ver else 20), (8 if ver else 4))
    if len(p) < dpos + width: raise PoisonError(f'Truncated {header}')
    timescale = struct.unpack_from('>I', p, tpos)[0] if tpos is not None else None
    duration = int.from_bytes(p[dpos:dpos+width], 'big')
    return timescale, duration, dpos, width

def set_uint(box, pos, width, value, name):
    if value < 0 or value >= (1 << (width * 8)) - 1:
        raise PoisonError(f'{name} cannot be represented without changing box version')
    data = bytearray(box.payload); data[pos:pos+width] = value.to_bytes(width, 'big'); box.payload = bytes(data)

def track_id(track):
    p = child(track, b'tkhd').payload; v = fullbox_version(p, 'tkhd'); off = 20 if v else 12
    if len(p) < off + 4: raise PoisonError('Truncated track ID')
    return struct.unpack_from('>I',p,off)[0]

def set_track_id(track, val):
    box = child(track, b'tkhd'); p = bytearray(box.payload); v = fullbox_version(p, 'tkhd'); off = 20 if v else 12
    if len(p) < off + 4: raise PoisonError('Truncated track ID')
    struct.pack_into('>I',p,off,val); box.payload = bytes(p)

def parse_sample_sizes(stbl):
    a, b = child(stbl,b'stsz',False), child(stbl,b'stz2',False)
    if (a is None) == (b is None): raise PoisonError('Expected exactly one audio stsz or stz2')
    box = a or b; p = box.payload
    if len(p) < 12 or p[0] != 0: raise PoisonError('Invalid audio sample-size table')
    if a:
        fixed, n = struct.unpack_from('>II', p, 4)
        if n > MAX_AUDIO_SAMPLES: raise PoisonError('Audio sample count exceeds the configured safety limit')
        if n == 0 or len(p) != (12 if fixed else 12+4*n): raise PoisonError('Invalid stsz size/count')
        sizes = [fixed]*n if fixed else list(struct.unpack_from(f'>{n}I',p,12))
    else:
        field, n = p[7], struct.unpack_from('>I',p,8)[0]
        if n > MAX_AUDIO_SAMPLES: raise PoisonError('Audio sample count exceeds the configured safety limit')
        if n == 0 or field not in (4,8,16) or len(p) != 12 + (n*field+7)//8:
            raise PoisonError('Invalid stz2 size/count')
        if field == 4:
            sizes = [(p[12+i//2] >> (4 if i%2==0 else 0)) & 15 for i in range(n)]
        elif field == 8: sizes = list(p[12:])
        else: sizes = list(struct.unpack_from(f'>{n}H',p,12))
    if any(v == 0 for v in sizes): raise PoisonError('Zero-sized original AAC samples are unsupported')
    return box, sizes

def table_entries(box, width, label):
    p = box.payload
    if len(p)<8 or p[0] not in (0,1): raise PoisonError(f'Invalid {label}')
    n=struct.unpack_from('>I',p,4)[0]
    if len(p)!=8+n*width: raise PoisonError(f'Invalid {label} count/size')
    return n

def validate_and_get_chunks(stbl, sizes, media_ranges):
    co, co64 = child(stbl,b'stco',False), child(stbl,b'co64',False)
    if (co is None) == (co64 is None): raise PoisonError('Expected exactly one audio stco or co64')
    offsets = co or co64; width=4 if co else 8; fmt='I' if co else 'Q'
    n=table_entries(offsets,width,'chunk offsets'); values=list(struct.unpack_from(f'>{n}{fmt}',offsets.payload,8))
    sc=child(stbl,b'stsc'); k=table_entries(sc,12,'stsc')
    entries=[struct.unpack_from('>III',sc.payload,8+i*12) for i in range(k)]
    if not entries or entries[0][0]!=1 or any(x[1]==0 or x[2]!=1 for x in entries):
        raise PoisonError('Audio chunks must use original sample description 1')
    if any(a[0]>=b[0] for a,b in zip(entries,entries[1:])) or entries[-1][0]>n:
        raise PoisonError('Invalid stsc run ordering')
    current=idx=0
    for number,off in enumerate(values,1):
        while current+1<len(entries) and entries[current+1][0]<=number: current+=1
        count=entries[current][1]
        if idx+count>len(sizes): raise PoisonError('Audio chunks exceed sample count')
        end=off+sum(sizes[idx:idx+count])
        if not any(a<=off and end<=b for a,b in media_ranges):
            raise PoisonError('Audio chunk extends outside original mdat')
        idx+=count
    if idx!=len(sizes): raise PoisonError('Audio chunks omit samples')
    return offsets,values,sc,entries

def extend_sample_tables(stbl, old_count, add_count):
    # Standard per-sample tables must not be left shorter than stsz.
    allowed = {b'stsd',b'stsz',b'stz2',b'stsc',b'stts',b'stco',b'co64',
               b'ctts',b'stss',b'stps',b'sdtp',b'stdp',b'sbgp',b'sgpd',b'subs',b'free',b'skip'}
    for box in stbl.children or []:
        if box.kind not in allowed:
            raise PoisonError(f'Unsupported audio sample table {box.kind!r}')
        p=box.payload
        if box.kind==b'ctts':
            n=table_entries(box,8,'ctts'); rows=[struct.unpack_from('>II',p,8+i*8) for i in range(n)]
            if sum(x for x,_ in rows)!=old_count: raise PoisonError('ctts/sample-count mismatch')
            if any(offset for _,offset in rows):
                raise PoisonError('Nonzero audio composition offsets are unsupported')
            rows.append((add_count,0)); box.payload=p[:4]+struct.pack('>I',len(rows))+b''.join(struct.pack('>II',*x) for x in rows)
        elif box.kind in (b'stss',b'stps'):
            n=table_entries(box,4,box.kind.decode()); vals=list(struct.unpack_from(f'>{n}I',p,8))
            if vals!=sorted(set(vals)) or any(x<1 or x>old_count for x in vals): raise PoisonError('Invalid sync sample table')
            vals.extend(range(old_count+1,old_count+add_count+1))
            box.payload=p[:4]+struct.pack('>I',len(vals))+struct.pack(f'>{len(vals)}I',*vals)
        elif box.kind==b'sdtp':
            if len(p)!=4+old_count: raise PoisonError('sdtp/sample-count mismatch')
            box.payload=p+bytes(add_count)
        elif box.kind==b'stdp':
            if len(p)!=4+2*old_count: raise PoisonError('stdp/sample-count mismatch')
            box.payload=p+bytes(2*add_count)
        elif box.kind==b'sbgp':
            if len(p)<12 or p[0] not in (0,1): raise PoisonError('Unsupported sbgp version')
            off=12 if p[0]==1 else 8
            if len(p)<off+4: raise PoisonError('Truncated sbgp')
            n=struct.unpack_from('>I',p,off)[0]
            if len(p)!=off+4+n*8: raise PoisonError('Invalid sbgp size')
            rows=[struct.unpack_from('>II',p,off+4+i*8) for i in range(n)]
            covered=sum(x for x,_ in rows)
            if covered>old_count: raise PoisonError('sbgp exceeds sample count')
            missing=old_count-covered+add_count
            if rows and rows[-1][1]==0:
                rows[-1]=(rows[-1][0]+missing,0)
            else: rows.append((missing,0))
            if any(x>0xffffffff for x,_ in rows): raise PoisonError('sbgp count overflow')
            box.payload=p[:off]+struct.pack('>I',len(rows))+b''.join(struct.pack('>II',*x) for x in rows)

def extend_edit_list(track, added_movie_ticks, old_decode_ticks, audio_ts, movie_ts, rate, track_duration):
    edts=child(track,b'edts',False)
    if edts is None:
        expected=(old_decode_ticks*movie_ts+audio_ts//2)//audio_ts
        tolerance=max(2,(2048*movie_ts+rate-1)//rate)
        if abs(track_duration-expected)>tolerance:
            raise PoisonError('Audio tkhd duration is inconsistent with sample timing')
        return False, added_movie_ticks
    elst=child(edts,b'elst'); p=elst.payload
    if len(p)<8 or p[0] not in (0,1): raise PoisonError('Unsupported elst')
    ver=p[0]; width=20 if ver else 12; n=struct.unpack_from('>I',p,4)[0]
    if n==0 or len(p)!=8+n*width: raise PoisonError('Invalid edit list')
    edit_duration_total=0
    for i in range(n):
        row=p[8+i*width:8+(i+1)*width]
        edit_rate=struct.unpack_from('>hh',row,16 if ver else 8)
        if edit_rate!=(1,0): raise PoisonError('Non-unit edit-list rate is unsupported')
        edit_duration_total+=struct.unpack_from('>Q' if ver else '>I',row,0)[0]
    tolerance=max(2,2*((movie_ts+999)//1000))
    if abs(edit_duration_total-track_duration)>tolerance:
        raise PoisonError('Audio tkhd duration is inconsistent with its edit list')
    # Extend the final media edit rather than adding another edit. A second
    # edit makes some MOV demuxers seek back to the first audio keyframe and
    # emit duplicate packets with discard flags. Preserve the existing edit
    # start and bridge only the small encoder-padding gap at its end.
    last=8+(n-1)*width
    if ver:
        segment,media_time=struct.unpack_from('>Qq',p,last)
        duration_width=8
    else:
        segment,media_time=struct.unpack_from('>Ii',p,last)
        duration_width=4
    if media_time<0:
        raise PoisonError('The final edit is empty; cannot safely append the audible tail')
    gap_numerator=(old_decode_ticks-media_time)*movie_ts-segment*audio_ts
    max_gap_numerator=((2048*audio_ts+rate-1)//rate)*movie_ts
    if abs(gap_numerator)>max_gap_numerator:
        raise PoisonError('The last edit does not reach the end of the audio; cannot safely append silence')
    bridge=max(0,(gap_numerator+audio_ts-1)//audio_ts)
    growth=added_movie_ticks+bridge
    result=segment+growth
    if result >= (1 << (duration_width*8))-1:
        raise PoisonError('Edit-list duration overflows its existing version')
    data=bytearray(p);data[last:last+duration_width]=result.to_bytes(duration_width,'big');elst.payload=bytes(data)
    return True,growth

def _build_poison_reproduction(input_file, output_file):
    source, target=Path(input_file),Path(output_file)
    if not source.is_file(): raise PoisonError(f'Input file not found: {source}')
    if source.resolve()==target.resolve(): raise PoisonError('Input and output must differ')
    if target.exists(): raise PoisonError('Output already exists; choose a new name')
    if target.suffix.lower()!='.mp4': raise PoisonError('Output file must have .mp4 extension')
    if not (0.0 < SILENCE_SECONDS <= 10.0) or not (1 <= TAIL_SAMPLES <= 10000):
        raise PoisonError('Invalid SILENCE_SECONDS or TAIL_SAMPLES configuration')
    source_stat=source.stat()
    top,source_size=read_top(source)
    if source_stat.st_size!=source_size:
        raise PoisonError('Input changed while reading its box layout')
    if any(x['kind'] in (b'moof',b'sidx',b'mfra',b'ssix') for x in top):
        raise PoisonError('Fragmented/indexed MP4 is unsupported')
    moovs=[x for x in top if x['kind']==b'moov']; mdats=[x for x in top if x['kind']==b'mdat']
    if len(moovs)!=1 or not mdats: raise PoisonError('Expected one moov and at least one mdat (not MPEG-TS)')
    moov_info=moovs[0]
    if moov_info['size'] > MAX_MOOV_BYTES:
        raise PoisonError('moov exceeds the configured safety limit')
    with source.open('rb') as f:
        f.seek(moov_info['pos']); raw=f.read(moov_info['size'])
    if len(raw)!=moov_info['size']:
        raise PoisonError('Input was truncated while reading moov')
    moov=parse_boxes(raw)[0]
    forbidden={b'mvex',b'pssh',b'senc',b'saio',b'saiz',b'iloc',b'encv',b'enca',b'tenc',b'sinf'}
    present={b.kind for b in walk([moov])}&forbidden
    if present: raise PoisonError('Unsupported fragmented/encrypted/absolute-offset metadata: '+', '.join(x.decode('latin1') for x in sorted(present)))
    tracks=[x for x in moov.children or [] if x.kind==b'trak']
    ids=[track_id(t) for t in tracks]
    if not ids or 0 in ids or len(ids)!=len(set(ids)): raise PoisonError('Invalid or duplicate track IDs')
    audio=[]
    for tr in tracks:
        mdia=child(tr,b'mdia'); h=child(mdia,b'hdlr').payload
        if len(h)<12: raise PoisonError('Truncated hdlr')
        if h[8:12]==b'soun': audio.append(tr)
    if len(audio)!=1: raise PoisonError(f'Expected exactly one audio track, found {len(audio)}; output is limited to two')
    audio_track=audio[0]; mdia=child(audio_track,b'mdia'); minf=child(mdia,b'minf'); stbl=child(minf,b'stbl')
    # A self-contained data reference is required; never follow external data.
    dinf=child(minf,b'dinf'); dref=child(dinf,b'dref'); d=dref.payload
    if len(d)<8 or d[0]!=0: raise PoisonError('Invalid data reference table')
    dcount=struct.unpack_from('>I',d,4)[0]; refs=parse_boxes(d,8,len(d))
    if dcount!=len(refs) or not refs or any(r.kind!=b'url ' or len(r.payload)<4 or (int.from_bytes(r.payload[:4],'big')&0xffffff)!=1 for r in refs):
        raise PoisonError('External or unsupported media data reference')
    sizebox,sizes=parse_sample_sizes(stbl); old_count=len(sizes)
    ranges=[(x['pos']+x['header'],x['pos']+x['size']) for x in mdats]
    offsets,orig_offsets,sc,sc_entries=validate_and_get_chunks(stbl,sizes,ranges)
    stts=child(stbl,b'stts'); n=table_entries(stts,8,'stts')
    stts_rows=[struct.unpack_from('>II',stts.payload,8+8*i) for i in range(n)]
    if not stts_rows or any(not count or not delta for count,delta in stts_rows) or sum(x for x,_ in stts_rows)!=old_count:
        raise PoisonError('stts and sample counts disagree')
    old_decode_ticks=sum(count*delta for count,delta in stts_rows)
    movie=child(moov,b'mvhd'); movie_ts,movie_duration,movie_duration_off,movie_duration_width=time_fields(movie,'mvhd')
    mdhd=child(mdia,b'mdhd'); audio_ts,audio_duration,audio_duration_off,audio_duration_width=time_fields(mdhd,'mdhd')
    if not movie_ts or not audio_ts: raise PoisonError('Zero timescale')
    rate_index=make_alternate_description(stbl); rate=SAMPLE_RATES[rate_index]
    max_audio_gap=(2048*audio_ts+rate-1)//rate
    if (audio_duration == 0 or audio_duration == (1 << (audio_duration_width*8))-1
            or abs(audio_duration-old_decode_ticks)>max_audio_gap):
        raise PoisonError('Audio mdhd duration is missing or inconsistent with sample timing')
    silence_count=max(int(SILENCE_SECONDS*rate/1024 + 0.999999999), TAIL_SAMPLES+2)
    if old_count+silence_count>0xffffffff: raise PoisonError('Sample count overflow')
    initial_silence=silence_count-TAIL_SAMPLES
    num=1024*audio_ts; den=rate
    deltas=[((i+1)*num//den)-(i*num//den) for i in range(silence_count)]
    if any(d<=0 or d>0xffffffff for d in deltas): raise PoisonError('Audio timescale cannot represent AAC frame durations')
    extra_ticks=sum(deltas)
    extra_movie=(extra_ticks*movie_ts+audio_ts//2)//audio_ts
    if not extra_movie: raise PoisonError('Movie timescale cannot represent the silent tail')
    extend_sample_tables(stbl,old_count,silence_count)
    sizebox.kind=b'stsz'; all_sizes=sizes+[len(SILENT_AAC_LC)]*silence_count
    sizebox.payload=bytes(4)+struct.pack('>II',0,len(all_sizes))+struct.pack(f'>{len(all_sizes)}I',*all_sizes)
    rows=list(stts_rows)
    for delta in deltas:
        if rows and rows[-1][1]==delta and rows[-1][0]<0xffffffff:
            rows[-1]=(rows[-1][0]+1,delta)
        else: rows.append((1,delta))
    stts.payload=stts.payload[:4]+struct.pack('>I',len(rows))+b''.join(struct.pack('>II',*x) for x in rows)
    set_uint(mdhd,audio_duration_off,audio_duration_width,audio_duration+extra_ticks,'mdhd duration')
    tkhd=child(audio_track,b'tkhd'); _,tk_duration,tk_off,tk_width=time_fields(tkhd,'tkhd')
    if not (int.from_bytes(tkhd.payload[:4], 'big') & 1):
        raise PoisonError('Source audio track is disabled')
    if tk_duration == 0 or tk_duration == (1 << (tk_width*8))-1:
        raise PoisonError('Source audio track duration is missing or unknown')
    had_edit,track_growth=extend_edit_list(audio_track,extra_movie,old_decode_ticks,audio_ts,movie_ts,rate,tk_duration)
    if track_growth>extra_movie:
        log('INFO',f'Extended the final edit by {track_growth-extra_movie} movie ticks to bridge existing AAC padding before the silent tail.')
    set_uint(tkhd,tk_off,tk_width,tk_duration+track_growth,'audio tkhd duration')
    silent_start=source_size+8  # new mdat immediately after the original file
    silent_second=silent_start+initial_silence*len(SILENT_AAC_LC)
    offsets_out=orig_offsets+[silent_start,silent_second]
    wide=offsets.kind==b'co64' or max(offsets_out)>0xffffffff
    offsets.kind=b'co64' if wide else b'stco'; fmt='Q' if wide else 'I'
    offsets.payload=offsets.payload[:4]+struct.pack('>I',len(offsets_out))+struct.pack(f'>{len(offsets_out)}{fmt}',*offsets_out)
    patched_rows=sc_entries+[(len(orig_offsets)+1,initial_silence,1),(len(orig_offsets)+2,TAIL_SAMPLES,2)]
    sc.payload=sc.payload[:4]+struct.pack('>I',len(patched_rows))+b''.join(struct.pack('>III',*x) for x in patched_rows)
    duplicate=copy.deepcopy(audio_track)
    # The clean second track uses description 1 for every chunk, including silence.
    clean_stbl=child(child(child(child(duplicate,b'mdia'),b'minf'),b'stbl'),b'stsd')
    p=clean_stbl.payload; first_len=struct.unpack_from('>I',p,8)[0]
    clean_stbl.payload=p[:4]+struct.pack('>I',1)+p[8:8+first_len]
    clean_sc=child(child(child(child(duplicate,b'mdia'),b'minf'),b'stbl'),b'stsc')
    clean_rows=sc_entries+[(len(orig_offsets)+1,initial_silence,1),(len(orig_offsets)+2,TAIL_SAMPLES,1)]
    clean_sc.payload=clean_sc.payload[:4]+struct.pack('>I',len(clean_rows))+b''.join(struct.pack('>III',*x) for x in clean_rows)
    new_id=max(ids)+1
    if new_id>=0xffffffff: raise PoisonError('No usable track ID remains')
    set_track_id(duplicate,new_id)
    next_id=new_id+1
    if next_id>0xffffffff: raise PoisonError('next_track_ID overflow')
    mv=bytearray(movie.payload)
    movie_version=fullbox_version(mv,'mvhd')
    minimum=112 if movie_version else 100
    if len(mv)<minimum: raise PoisonError('Truncated mvhd next_track_ID')
    next_id_offset=108 if movie_version else 96
    original_next=struct.unpack_from('>I',mv,next_id_offset)[0]
    next_id=max(next_id,original_next) if original_next!=0xffffffff else next_id
    struct.pack_into('>I',mv,next_id_offset,next_id); movie.payload=bytes(mv)
    if movie_duration not in (0,(1<<(movie_duration_width*8))-1):
        other_durations=[]
        for tr in tracks:
            if tr is audio_track: continue
            _,duration,_,width=time_fields(child(tr,b'tkhd'),'tkhd')
            if duration not in (0,(1<<(width*8))-1): other_durations.append(duration)
        new_movie=max([movie_duration,tk_duration+track_growth]+other_durations)
        set_uint(movie,movie_duration_off,movie_duration_width,new_movie,'mvhd duration')
    insert=next(i for i,x in enumerate(moov.children) if x is audio_track)+1
    moov.children.insert(insert,duplicate)
    encoded_moov=moov.encode()
    silence=SILENT_AAC_LC*silence_count
    silence_mdat=struct.pack('>I4s',len(silence)+8,b'mdat')+silence
    # Preserve every original absolute media offset. Retire the old moov as a
    # same-sized free box, append a new mdat, then append the updated moov.
    substitutions={moov_info['pos']+4:b'free'}
    for entry in top:
        if entry['zero']: substitutions[entry['pos']]=struct.pack('>I',entry['size'])
    target.parent.mkdir(parents=True,exist_ok=True)
    created=False
    try:
        with source.open('rb') as inp, target.open('xb') as out:
            created=True; at=0
            for pos,replacement in sorted(substitutions.items()):
                remaining=pos-at
                if remaining<0: raise PoisonError('Overlapping top-level substitutions')
                while remaining:
                    buf=inp.read(min(1024*1024,remaining))
                    if not buf: raise PoisonError('Source truncated while reading')
                    out.write(buf);remaining-=len(buf)
                old=inp.read(len(replacement))
                if len(old)!=len(replacement): raise PoisonError('Source truncated while patching')
                out.write(replacement);at=pos+len(replacement)
            remaining=source_size-at
            while remaining:
                buf=inp.read(min(1024*1024,remaining))
                if not buf: raise PoisonError('Source truncated while copying')
                out.write(buf);remaining-=len(buf)
            current=os.fstat(inp.fileno())
            if current.st_size!=source_stat.st_size or current.st_mtime_ns!=source_stat.st_mtime_ns:
                raise PoisonError('Input changed while copying; refusing incomplete output')
            out.write(silence_mdat);out.write(encoded_moov)
    except Exception:
        if created:
            try: target.unlink()
            except OSError: pass
        raise
    log('SUCCESS',f"Saved '{target}': patched track first, clean stereo second; {silence_count} silent AAC frames, final {TAIL_SAMPLES} use SL/SR.")
    log('INFO',f'Sample rate: {rate} Hz; added silence {extra_ticks}/{audio_ts} s; shared mdat offset {silent_start}; new track ID {new_id}; original edit list: {had_edit}.')

def build_poison_reproduction(input_file, output_file):
    """Public entry point like oba_v3: log errors and return True/False."""
    try:
        _build_poison_reproduction(input_file, output_file)
        return True
    except PoisonError as e:
        log('ERROR',f'{input_file}: {e}')
        return False
    except Exception as e:
        log('ERROR',f'{input_file}: unexpected {type(e).__name__}: {e}')
        log('ERROR',traceback.format_exc().strip().replace('\n','\n    '))
        return False

if __name__=='__main__':
    if len(sys.argv)!=3:
        print('Usage: python oba_sl_sr.py <input.mp4> <output.mp4>',file=sys.stderr)
        sys.exit(1)
    sys.exit(0 if build_poison_reproduction(sys.argv[1],sys.argv[2]) else 1)

