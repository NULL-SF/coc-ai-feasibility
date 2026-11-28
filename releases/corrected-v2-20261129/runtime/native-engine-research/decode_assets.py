"""Decode bundled CSV resources without altering the signed APK.

Observed layout: Sig: + 64 opaque signature bytes, then five LZMA property
bytes, a 32-bit LE decoded size, and the LZMA stream. This does not verify the
resource signature; APK signature verification is recorded separately.
"""
import csv
import hashlib
import io
import json
import lzma
from pathlib import Path
import struct
import zipfile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'native-engine-research/international-18.647.5'


def decode(raw):
    offset = 68 if raw.startswith(b'Sig:') else 0
    if len(raw) < offset + 9:
        raise ValueError('truncated header')
    declared = struct.unpack_from('<I', raw, offset + 5)[0]
    if declared > 128 * 1024 * 1024:
        raise ValueError('decoded size exceeds bound')
    stream = raw[offset:offset + 9] + b'\0' * 4 + raw[offset + 9:]
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_ALONE)
    decoded = decoder.decompress(stream, max_length=declared + 1)
    if len(decoded) != declared or not decoder.eof or decoder.unused_data:
        raise ValueError('size, end-of-stream or trailing-byte mismatch')
    return decoded


def main():
    records = []
    with zipfile.ZipFile(ROOT / 'apk-samples/international-18.647.5.apk') as archive:
        configuration = archive.read('assets/globals.json')
        json.loads(configuration)
        destination = OUT / 'decoded-assets/globals.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(configuration)
        for name in archive.namelist():
            if not name.startswith(('assets/logic/', 'assets/csv/')) or not name.endswith('.csv'):
                continue
            raw = archive.read(name)
            record = {'apk_path': name, 'source_sha256': hashlib.sha256(raw).hexdigest()}
            try:
                decoded = decode(raw)
                rows = list(csv.reader(io.StringIO(decoded.decode('utf-8-sig'))))
                target = OUT / 'decoded-assets' / name.removeprefix('assets/')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(decoded)
                record.update(status='decoded', decoded_bytes=len(decoded), rows=len(rows),
                    decoded_sha256=hashlib.sha256(decoded).hexdigest(), columns=rows[0])
            except Exception as exc:
                record.update(status='failed', error=str(exc))
            records.append(record)
    (OUT / 'resource-decoding-report.json').write_text(json.dumps(records, indent=2))
    print(json.dumps({'decoded': sum(x['status'] == 'decoded' for x in records),
                      'failed': [x for x in records if x['status'] != 'decoded']}, indent=2))


if __name__ == '__main__':
    main()
