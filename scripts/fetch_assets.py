"""Fetch WeightSpaceBench v0.2 checkpoints & datasets across the LM, Backdoor and Vision suites into ~/.cache/wspb.

    python scripts/fetch_assets.py                 # stage all suites
    python scripts/fetch_assets.py --suite vision  # stage one suite

Pulls large pretrained/trained checkpoints from the unified Hugging Face dataset
(`WeightLabs/WeightSpaceBench`, `assets/`), and downloads Fashion-MNIST and pure-NumPy
ViT-Tiny / ConvNeXt-Atto weights.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

from wspb import fmnist, vision_convnext, vision_vit

DEFAULT_REPO = os.environ.get("WSPB_HF_REPO", "WeightLabs/WeightSpaceBench")
CACHE = Path(os.environ.get("WSPB_CACHE", Path.home() / ".cache" / "wspb"))


def _get(url: str):
    req = urllib.request.Request(url)
    if os.environ.get("HF_TOKEN"):
        req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
    return urllib.request.urlopen(req, timeout=600)


def _tree(api_base: str, path: str) -> list[dict]:
    out, url = [], f"{api_base}/{path}?recursive=true&limit=1000"
    while url:
        with _get(url) as r:
            out += json.load(r)
            nxt = [p for p in (r.headers.get("Link") or "").split(",") if 'rel="next"' in p]
        url = nxt[0].split(";")[0].strip(" <>") if nxt else None
    return [f for f in out if f["type"] == "file"]


def _fetch_prefix(repo: str, kind: str, prefix: str, dest: Path) -> None:
    api_base = f"https://huggingface.co/api/{kind}/{repo}/tree/main"
    raw_base = f"https://huggingface.co/{kind}/{repo}/resolve/main/"
    for f in _tree(api_base, prefix):
        to = dest / f["path"][len(prefix) + 1:]
        size = (f.get("lfs") or {}).get("size", f["size"])
        if to.exists() and to.stat().st_size == size:
            continue
        to.parent.mkdir(parents=True, exist_ok=True)
        tmp = to.with_name(to.name + ".part")
        with _get(raw_base + f["path"]) as r, open(tmp, "wb") as w:
            while chunk := r.read(1 << 20):
                w.write(chunk)
        tmp.rename(to)
        print(f"{f['path']}  {size / 1e6:.1f} MB", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=("lm", "backdoor", "vision", "all"), default="all")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face dataset repo containing assets/<suite>")
    args = ap.parse_args(argv)

    if args.suite in ("lm", "backdoor", "all"):
        for sub in ("zoo-tfm", "zoo-tfm-ladder", "zoo-tfm-rules", "zoo-llm-trojan"):
            dest = CACHE / sub
            if not (dest.exists() and any(dest.iterdir())):
                _fetch_prefix(args.repo, "datasets", f"assets/{sub}", dest)
    if args.suite in ("vision", "all"):
        zoo = Path(os.environ.get("WSPB_ZOO_CNN", CACHE / "zoo-cnn"))
        if not (zoo.exists() and any(zoo.glob("*.safetensors"))):
            _fetch_prefix(args.repo, "datasets", "assets/zoo-cnn", zoo)
        fmnist.ensure()
        vision_vit.ensure()
        vision_convnext.ensure()
    print(f"WeightSpaceBench assets ready (suite={args.suite}, cache={CACHE}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
