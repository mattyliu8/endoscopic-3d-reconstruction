"""Shared command-line path settings for the reproduction scripts.

No absolute path is hard-coded in any script. Every script accepts the same
flags; run ``python run_real8.py --help`` to see them. Example:

    python run_real8.py --data-root /data/Depth-Anything-V2 \
                        --work-dir  /home/me/endoscope3d-project

A flag falls back to an environment variable of the same name
(ENDO_WORK_DIR, ENDO_DATA_ROOT, ENDO_PAPER_DIR, ENDO_IMAGE_DIR,
ENDO_DEPTH_DIR, ENDO_OUT_DIR) and finally to a path relative to this file,
so a checkout laid out as described in README.md also works with no flags.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parent


def _flag(ap, name, env, default, text):
    ap.add_argument(
        "--" + name.replace("_", "-"), dest=name,
        default=os.environ.get(env, default),
        help=f"{text} [env: {env}]",
    )


def parse_paths(description="Reproduce an experiment from the paper"):
    """Parse the common path flags and return a namespace of Path objects.

    Uses parse_known_args so individual scripts may add their own flags later.
    """
    ap = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _flag(ap, "work_dir", "ENDO_WORK_DIR", str(_REPO),
          "Repo root: endoscope3d/, oneslam_2out/, out_real*/, paper/")
    _flag(ap, "data_root", "ENDO_DATA_ROOT", str(_REPO),
          "DAv2 tree: data/3/image/, outputs/3_npy/, data/poses_*.txt")
    _flag(ap, "paper_dir", "ENDO_PAPER_DIR", str(_REPO / "paper"),
          "Paper tree: main.tex, figs/, references.bib")
    _flag(ap, "image_dir", "ENDO_IMAGE_DIR", None,
          "Frame folder (default <data_root>/data/3/image)")
    _flag(ap, "depth_dir", "ENDO_DEPTH_DIR", None,
          "Depth folder (default <data_root>/outputs/3_npy)")
    _flag(ap, "out_dir", "ENDO_OUT_DIR", None,
          "Override this script's output directory")
    ap.add_argument("--vis-dirs", nargs="*", default=None,
                    help="OneSLAM vis/ folders to inspect (inspect_oneslam_vis.py)")
    args, _unknown = ap.parse_known_args()

    P = SimpleNamespace()
    P.work_dir = Path(args.work_dir).expanduser().resolve()
    P.data_root = Path(args.data_root).expanduser().resolve()
    P.paper_dir = Path(args.paper_dir).expanduser().resolve()
    P.image_dir = (Path(args.image_dir).expanduser().resolve()
                   if args.image_dir else P.data_root / "data" / "3" / "image")
    P.depth_dir = (Path(args.depth_dir).expanduser().resolve()
                   if args.depth_dir else P.data_root / "outputs" / "3_npy")
    P.out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else None
    P.vis_dirs = [Path(x).expanduser() for x in (args.vis_dirs or [])]
    P.oneslam_dir = P.work_dir / "oneslam_2out"
    print(f"[paths] work={P.work_dir} data={P.data_root} paper={P.paper_dir}")
    return P


if __name__ == "__main__":
    P = parse_paths()
    for k, v in vars(P).items():
        print(f"  {k:12s} = {v}")
