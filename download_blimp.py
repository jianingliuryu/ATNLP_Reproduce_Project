"""Download the official BLiMP files once and reuse the saved benchmark."""

import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from part3_config import BLIMP_DIR
from part3_utils import write_json, check_arguments

# A fixed revision keeps the benchmark the same across experiments.
BLIMP_REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"


def download(output_dir=BLIMP_DIR):
    """Return a folder containing the 67 official JSONL subtasks.

    A finished download has source.json and all 67 files. New data is prepared
    in a temporary folder, so an interrupted download is not mistaken for a
    completed benchmark. Only the data files are extracted from the archive.
    """
    output_dir = Path(output_dir)
    manifest = output_dir / "source.json"
    if manifest.exists() and len(list(output_dir.glob("*.jsonl"))) == 67:
        saved = json.loads(manifest.read_text())
        if saved["revision"] != BLIMP_REVISION:
            raise ValueError("This benchmark folder uses a different revision.")
        print(f"Using saved BLiMP data: {output_dir}", flush=True)
        return output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("The benchmark folder is incomplete; move it aside and rerun.")

    url = f"https://codeload.github.com/alexwarstadt/blimp/zip/{BLIMP_REVISION}"
    request = urllib.request.Request(url, headers={"User-Agent": "ATNLP-course-project"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as folder:
        folder = Path(folder)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            files = [name for name in archive.namelist()
                     if len(name.split("/")) == 3
                     and name.split("/")[1] == "data"
                     and name.endswith(".jsonl")]
            assert len(files) == 67, "Expected 67 BLiMP subtasks."
            for name in files:
                data = archive.read(name)
                assert len(data.splitlines()) == 1000, "Expected 1000 pairs per subtask."
                (folder / Path(name).name).write_bytes(data)
        write_json(folder / "source.json", {
            "repository": "https://github.com/alexwarstadt/blimp",
            "revision": BLIMP_REVISION,
            "license": "CC-BY; cite Warstadt et al. (2020)",
        })
        if output_dir.exists():
            output_dir.rmdir()       # The earlier check ensures this folder is empty.
        shutil.move(str(folder), str(output_dir))
    print(f"Downloaded BLiMP to {output_dir}", flush=True)
    return output_dir


def main():
    """Download or reuse the benchmark at the path in part3_config.py."""
    check_arguments()
    download()


if __name__ == "__main__":
    main()
