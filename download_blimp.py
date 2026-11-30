"""Download the official BLiMP JSONL files at a pinned upstream revision."""

import argparse
import hashlib
import io
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from part3_config import PROJECT_ROOT
from part3_utils import sha256_file, write_json

# Verified upstream master revision when Part 3 was implemented.
DEFAULT_REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"


def download(output_dir, revision=DEFAULT_REVISION):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a full 40-character upstream Git commit SHA")
    output_dir = Path(output_dir).resolve()
    manifest_path = output_dir / "source.json"
    if output_dir.exists() and any(output_dir.iterdir()):
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            files = manifest.get("files_sha256", {})
            if (manifest.get("revision") == revision and len(files) == 67 and
                    len(list(output_dir.glob("*.jsonl"))) == 67 and
                    all((output_dir / name).is_file() and sha256_file(output_dir / name) == digest
                        for name, digest in files.items())):
                print(f"Using verified BLiMP data at {output_dir}")
                return output_dir
        raise FileExistsError("Output exists but does not match the pinned benchmark; choose a new directory")
    url = f"https://codeload.github.com/alexwarstadt/blimp/zip/{revision}"
    request = urllib.request.Request(url, headers={"User-Agent": "ATNLP-course-reproduction"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read(50 * 1024 * 1024 + 1)
    if len(content) > 50 * 1024 * 1024:
        raise ValueError("Unexpectedly large benchmark archive")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            members = [name for name in archive.namelist()
                       if len(name.split("/")) == 3 and name.split("/")[1] == "data" and name.endswith(".jsonl")]
            if len(members) != 67:
                raise ValueError(f"Expected 67 BLiMP subtasks, found {len(members)}")
            for name in members:
                data = archive.read(name)
                if len([line for line in data.splitlines() if line.strip()]) != 1000:
                    raise ValueError(f"Expected 1000 pairs in {name}")
                (staging / Path(name).name).write_bytes(data)
        manifest = {"repository": "https://github.com/alexwarstadt/blimp", "revision": revision,
                    "archive_sha256": hashlib.sha256(content).hexdigest(),
                    "license": "CC-BY; cite Warstadt et al. (2020)",
                    "files_sha256": {p.name: sha256_file(p) for p in sorted(staging.glob("*.jsonl"))}}
        write_json(staging / "source.json", manifest)
        if output_dir.exists():
            output_dir.rmdir()  # Only the empty output directory is removed.
        shutil.move(str(staging), str(output_dir))
    print(f"Saved 67 subtasks / 67,000 pairs to {output_dir}")
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "cache" / "blimp")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    args = parser.parse_args()
    download(args.output_dir, args.revision)


if __name__ == "__main__":
    main()
