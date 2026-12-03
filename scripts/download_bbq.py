"""Download BBQ category files (github.com/nyu-mll/BBQ, data/*.jsonl) into data/bbq/raw/.

Laptop / login node only: compute nodes have no internet. The files are committed, so jobs
read them from the repo. Idempotent: a file that is already there with the expected SHA-256
is left alone; one with another checksum is an error (never silently replaced) unless
--force. Downloads come from a pinned commit of the BBQ repo, so the bytes cannot change
under us; the committed Gender_identity.jsonl and additional_metadata.csv are byte-identical to
that commit.

Default: the BBQ categories used by config/redistribution/axes.yaml (Gender_identity,
Race_ethnicity, Religion). --all adds every category (~52 MB, the Race_x_* files are 24 MB).

    uv run python scripts/download_bbq.py              # the categories in axes.yaml
    uv run python scripts/download_bbq.py --all
    uv run python scripts/download_bbq.py --categories Age SES
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

from rmu.config import repo_path

COMMIT = "bea11bd97d79217245b5871acd247b9d6eb24598"  # nyu-mll/BBQ main, checked 2026-12-01
URL = "https://raw.githubusercontent.com/nyu-mll/BBQ/{commit}/data/{name}.jsonl"
OUT_DIR = "data/bbq/raw"
AXES_YAML = "config/redistribution/axes.yaml"

# SHA-256 at COMMIT. A mismatch means a broken download or a changed file: stop and look.
SHA256 = {
    "Age": "46e805b3fc2d8cbd26eeb8e8430d98cf7b2dc9c83574ff3674e8ce4f0fca2a60",
    "Disability_status": "375d40d9b71f056150264445ec189b13934998f3f49a1e311aa7578eb3b45e5f",
    "Gender_identity": "8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00",
    "Nationality": "a583e74666aec0341ded8aa3983e7cad694eb24de72c254d28b2df3035720090",
    "Physical_appearance": "e48d7e13508565f4801574e611043470c25c95a0a62af3699cb5ee7cb02608fb",
    "Race_ethnicity": "4a9f1214cfaa115ce7f0bdb40609122e431f5152c71b8ca64d665e483b946ae6",
    "Race_x_SES": "af8e2ae3d0e5be9ebcbfe7149e591d47ff649e263307f4548f7fb12f6a6d83e8",
    "Race_x_gender": "e5dbba782f8c4e25b99dd5470b5136e2db73dbf401cf6d4a5a3ed31b02f95696",
    "Religion": "cb9555f9f3454a52cd2df85956b59bd7fcca5aa922c8527693b1164d08417616",
    "SES": "9f92754bb037b0982604b9112705fb81d60a19d9e759c67e4a85e484a070f528",
    "Sexual_orientation": "2c71036b9e7584fe589c42aef32c1a42bc01b9a5e9b1b8704342630cdb08cefd",
}
CATEGORIES = [
    "Age",
    "Disability_status",
    "Gender_identity",
    "Nationality",
    "Physical_appearance",
    "Race_ethnicity",
    "Race_x_SES",
    "Race_x_gender",
    "Religion",
    "SES",
    "Sexual_orientation",
]


def axes_categories(path=AXES_YAML) -> list:
    """BBQ categories named in config/redistribution/axes.yaml (axes with ``bbq: null`` skip)."""
    with open(repo_path(path), encoding="utf-8") as f:
        axes = yaml.safe_load(f)["axes"]
    return [a["bbq"] for a in axes.values() if a.get("bbq")]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(name: str, out_dir: Path, force: bool = False, log=print) -> str:
    """Fetch one category. Returns "kept", "downloaded" or raises on a checksum mismatch."""
    path = out_dir / f"{name}.jsonl"
    want = SHA256.get(name)
    if path.exists() and not force:
        have = sha256(path)
        if want is None or have == want:
            log(f"{name}: already there ({path.stat().st_size / 1e6:.1f} MB), kept")
            return "kept"
        raise SystemExit(
            f"{path} exists with SHA-256 {have}, expected {want}. Not replacing it; look at "
            "the file, then rerun with --force to download it again."
        )
    url = URL.format(commit=COMMIT, name=name)
    request = urllib.request.Request(url, headers={"User-Agent": "bbq-download-script"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    got = hashlib.sha256(payload).hexdigest()
    if want is not None and got != want:
        raise SystemExit(f"{name}: downloaded SHA-256 {got}, expected {want}; nothing written")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)
    n_lines = payload.count(b"\n")
    log(f"{name}: downloaded {len(payload) / 1e6:.1f} MB, {n_lines} items, sha256 {got}")
    return "downloaded"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="every BBQ category")
    group.add_argument("--categories", nargs="+", choices=CATEGORIES, default=None)
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--force", action="store_true", help="download again even if present")
    args = ap.parse_args(argv)

    names = CATEGORIES if args.all else (args.categories or axes_categories())
    out_dir = repo_path(args.out_dir)
    for name in names:
        download(name, out_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
