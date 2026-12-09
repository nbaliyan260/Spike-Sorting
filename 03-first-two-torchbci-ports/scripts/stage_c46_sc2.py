"""Stage C46 from the authors' public Drive. Run in the benchmark's scratch root."""
import hashlib
import json
from pathlib import Path
import urllib.request


def fetch(spec, key, root):
    window = spec["windows"][key]
    dest = root / window["raw_file"]
    tmp = dest.with_suffix(".partial")
    size = window["expected_bytes"]
    prefix_size = spec["windows"]["first30s"]["expected_bytes"]
    headers = {"Range": f"bytes=0-{size - 1}"} if key == "first30s" else {}
    request = urllib.request.Request(spec["raw_download_url"], headers=headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        total = spec["windows"]["full"]["expected_bytes"]
        if "application/octet-stream" not in response.headers.get_content_type():
            raise ValueError(f"Unexpected download type {response.headers.get_content_type()}")
        if key == "first30s" and (response.status != 206 or response.headers.get("Content-Range") != f"bytes 0-{size-1}/{total}"):
            raise ValueError("Unexpected pilot byte range")
        if response.headers.get("Content-Length") and int(response.headers["Content-Length"]) != size:
            raise ValueError("Unexpected file length")
        if dest.exists():
            raise FileExistsError(dest)
        digest, prefix = hashlib.sha256(), hashlib.sha256()
        n = 0
        with tmp.open("xb") as stream:
            while block := response.read(8*1024*1024):
                if n+len(block) > size:
                    raise ValueError("Recording exceeds expected size")
                if n < prefix_size:
                    prefix.update(block[:prefix_size-n])
                stream.write(block)
                digest.update(block)
                n += len(block)
        if n != size:
            raise ValueError("Incomplete download")
        if key == "full" and prefix.hexdigest() != spec["windows"]["first30s"]["sha256"]:
            raise ValueError("Full file prefix differs from the independently downloaded pilot")
        tmp.rename(dest)
        return digest.hexdigest()


if __name__ == "__main__":
    root = Path.cwd()
    manifest = root / "benchmarks/c46/dataset.json"
    spec = json.loads(manifest.read_text())
    for key in ("first30s", "full"):
        window = spec["windows"][key]
        if window.get("sha256") and (root / window["raw_file"]).stat().st_size == window["expected_bytes"]:
            continue
        window["sha256"] = fetch(spec, key, root)
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(spec, indent=2) + "\n")
        tmp.replace(manifest)
        print(key, window["sha256"], flush=True)
