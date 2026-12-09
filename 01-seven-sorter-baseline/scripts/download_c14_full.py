#!/usr/bin/env python3
"""Download the public C14 binary; promote only after size and prefix validation."""

import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    spec = json.loads((ROOT / "benchmarks/c14/dataset.json").read_text())
    dest = ROOT / spec["windows"]["full"]["raw_file"]
    expected = spec["windows"]["full"]["expected_bytes"]
    prefix_bytes = spec["windows"]["first30s"]["expected_bytes"]
    prefix_hash = spec["windows"]["first30s"]["sha256"]
    if dest.exists():
        raise SystemExit(f"Refusing to replace existing file: {dest}")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_file = ROOT / "reports" / f"c14-full-download-{stamp}.json"
    partial = dest.with_name(dest.name + f".download-{stamp}")
    url = "https://drive.usercontent.google.com/download?id=1Rlb9vKnIitVczNXolIt36zJbDYK_DJ0X&export=download&confirm=t"
    report = {"source": spec["source_raw_file"], "requested_url": url,
              "started_utc": stamp, "expected_bytes": expected, "partial_file": str(partial),
              "destination": str(dest), "status": "requesting", "downloaded_bytes": 0}

    def save():
        temp = report_file.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(report_file)

    save()
    try:
        with urllib.request.urlopen(url, timeout=45) as response:
            ctype = response.headers.get("Content-Type", "")
            length = response.headers.get("Content-Length")
            crange = response.headers.get("Content-Range")
            report.update(http_status=response.status, content_type=ctype,
                          content_length=length, content_range=crange)
            if "html" in ctype.lower():
                body = response.read(8192).decode("utf-8", errors="replace")
                report["quota_notice"] = "quota" in body.lower() or "too many users" in body.lower()
                raise RuntimeError("Source returned an HTML notice, not the recording")
            if length is not None and int(length) != expected:
                raise RuntimeError(f"Source returned {length} bytes; expected {expected}")
            if response.status == 206 and crange != f"bytes 0-{expected - 1}/{expected}":
                raise RuntimeError(f"Source returned only a partial range: {crange}")
            if response.status not in (200, 206):
                raise RuntimeError(f"Unexpected response status {response.status}")
            report["status"] = "downloading"
            save()
            digest, prefix = hashlib.sha256(), hashlib.sha256()
            total, updated = 0, time.monotonic()
            with partial.open("xb") as output:
                while block := response.read(8 * 1024 * 1024):
                    if total + len(block) > expected:
                        raise RuntimeError("Response exceeds expected recording size")
                    digest.update(block)
                    if total < prefix_bytes:
                        prefix.update(block[:prefix_bytes - total])
                    output.write(block)
                    total += len(block)
                    report["downloaded_bytes"] = total
                    if time.monotonic() - updated > 20:
                        save()
                        print(f"C14 downloaded {total / 1e9:.2f}/{expected / 1e9:.2f} GB", flush=True)
                        updated = time.monotonic()
            if total != expected or prefix.hexdigest() != prefix_hash:
                raise RuntimeError("Downloaded size or verified 30-second prefix does not match")
            partial.replace(dest)
            report.update(status="completed", sha256=digest.hexdigest(),
                          prefix_sha256=prefix.hexdigest(), prefix_matches=True)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        print(json.dumps(report, indent=2), flush=True)
        return 1
    save()
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
