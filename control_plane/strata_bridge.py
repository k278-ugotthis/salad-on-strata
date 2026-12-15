#!/usr/bin/env python3
"""Bridge script executed inside Strata's Python environment (/opt/strata/terminal/python).

Keeps Strata's hash-locked Python dependencies completely isolated from the web control
plane while providing clean JSON outputs for catalog fit queries, installed model inspection,
and catalog model downloads.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any


def _setup_sys_path(terminal_dir: Path) -> None:
    tdir = str(terminal_dir.resolve())
    if tdir not in sys.path:
        sys.path.insert(0, tdir)


def _row_to_dict(row: Any, contexts: list[int], description: str = "") -> dict[str, Any]:
    if dataclasses.is_dataclass(row):
        data = dataclasses.asdict(row)
    else:
        data = dict(row.__dict__)
    data["contexts"] = contexts
    if description and not data.get("about"):
        data["about"] = description
    return data


def cmd_catalog(args: argparse.Namespace) -> int:
    terminal_dir = Path(args.terminal_dir)
    _setup_sys_path(terminal_dir)

    from strata_cli.launch.catalog import Catalog  # type: ignore

    data_dir = Path(args.data_dir) if args.data_dir else None
    cat = Catalog(src=str(terminal_dir), root=data_dir)

    mock_hw: dict[str, Any] | None = None
    if args.mock_hw_json:
        mock_hw = json.loads(args.mock_hw_json)
    hw = mock_hw if mock_hw is not None else cat.hardware(fresh=True)

    # Also read detailed metadata from model_table
    table = cat.strata.model_table(hw)
    size_meta: dict[tuple[str, str], dict[str, Any]] = {}
    families_out: list[dict[str, Any]] = []
    for fam in table:
        fid = str(fam.get("family") or fam.get("id") or "")
        families_out.append(
            {
                "id": fid,
                "family": fid,
                "title": fam.get("title") or fid,
                "about": fam.get("about") or "",
                "images": bool(fam.get("images")),
                "experimental": bool(fam.get("experimental")),
            }
        )
        for s in fam.get("sizes") or []:
            sname = str(s.get("model") or s.get("name") or "")
            key = (fid, sname)
            size_meta[key] = {
                "memory_gb": s.get("memory_gb"),
                "fit_gb": s.get("fit_gb"),
                "ram_needed_gb": s.get("ram_needed_gb"),
                "experts_gb": s.get("experts_gb"),
                "disk_gb": s.get("disk_gb"),
                "on_this_pc": s.get("on_this_pc"),
                "experimental": bool(s.get("experimental")),
                "images": bool(s.get("images", fam.get("images"))),
                "images_reader": s.get("images_reader"),
                "multi_file": s.get("multi_file"),
                "engine_min": s.get("engine_min"),
                "gpu_options": s.get("gpu_options"),
                "about": s.get("about") or "",
                "source": s.get("source"),
            }

    rows = cat.rows(hw)
    models_out: list[dict[str, Any]] = []
    for r in rows:
        try:
            ctxs = list(cat.contexts_for(r.family, r.model))
        except Exception:
            ctxs = []
        meta = size_meta.get((str(r.family), str(r.model)), {})
        d = _row_to_dict(r, ctxs, meta.get("about", ""))
        d["meta"] = meta
        models_out.append(d)

    out = {
        "schema_version": 1,
        "ok": True,
        "hardware": hw,
        "families": families_out,
        "models": models_out,
        "installed_configs": cat.installed_configs(),
    }
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, default=str))
    return 0


def cmd_download_catalog(args: argparse.Namespace) -> int:
    """Invoke Strata setup.py in --no-start mode to download and prepare a catalog model."""
    terminal_dir = Path(args.terminal_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    _setup_sys_path(terminal_dir)

    # Setup.py must run in Strata Control mode (STRATA_CONTROL_INSTALL=1) so it uses the
    # bundled site-packages (/opt/strata/terminal/python intentionally omits pip), writes run
    # configs under STRATA_INSTALL_DIR, and resolves prebuilt engines from /opt/strata/components.
    if os.environ.get("STRATA_CONTROL_INSTALL") != "0":
        os.environ["STRATA_CONTROL_INSTALL"] = "1"
    if not os.environ.get("STRATA_INSTALL_DIR"):
        install_dir = data_dir.parent / "install"
        install_dir.mkdir(parents=True, exist_ok=True)
        os.environ["STRATA_INSTALL_DIR"] = str(install_dir)
    os.environ["PYTHONNOUSERSITE"] = "1"
    for env_key in ("PYTHONHOME", "VIRTUAL_ENV"):
        os.environ.pop(env_key, None)
    os.environ["PYTHONPATH"] = str(terminal_dir)

    if args.allow_no_engine:
        os.environ["STRATA_ALLOW_NO_ENGINE"] = "1"

    import setup  # type: ignore

    argv = [
        "--family",
        args.family,
        "--model",
        args.model,
        "--data-dir",
        str(data_dir),
        "--yes",
        "--no-start",
        "--no-browser",
        "--output",
        args.output,
    ]
    if args.context:
        argv.extend(["--context", str(args.context)])
    if args.kv:
        argv.extend(["--kv", str(args.kv)])
    if args.vision:
        # setup.py expects yes|no|none|gpu|cpu
        vis_map = {"on": "yes", "off": "no", "none": "no"}
        argv.extend(["--vision", vis_map.get(args.vision.lower(), args.vision)])
    if args.ple:
        argv.extend(["--ple", str(args.ple)])
    if args.source:
        argv.extend(["--source", str(args.source)])
    if args.draft_vocab:
        argv.extend(["--draft-vocab", str(args.draft_vocab)])
    if args.drafter and args.drafter.lower() != "auto":
        drafter_val = "dfly2" if args.drafter.lower() == "dfly" else args.drafter
        argv.extend(["--drafter", str(drafter_val)])
    if args.mtp and args.mtp.lower() != "auto":
        argv.extend(["--mtp", str(args.mtp)])
    if args.loop:
        argv.extend(["--loop", str(args.loop)])
    if args.effort:
        argv.extend(["--effort", str(args.effort)])

    prev_argv = sys.argv
    sys.argv = [str(terminal_dir / "setup.py"), *argv]
    try:
        rc = setup.main()
        return int(rc or 0)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else (0 if code is None else 1)
    finally:
        sys.argv = prev_argv


def main() -> int:
    parser = argparse.ArgumentParser(description="Strata Python bridge")
    parser.add_argument("--terminal-dir", default="/opt/strata/terminal")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cat = sub.add_parser("catalog")
    p_cat.add_argument("--data-dir", default="/data/Strata-data")
    p_cat.add_argument("--mock-hw-json", default="")

    p_dl = sub.add_parser("download-catalog")
    p_dl.add_argument("--family", required=True)
    p_dl.add_argument("--model", required=True)
    p_dl.add_argument("--data-dir", default="/data/Strata-data")
    p_dl.add_argument("--context", default="")
    p_dl.add_argument("--kv", default="")
    p_dl.add_argument("--vision", default="")
    p_dl.add_argument("--ple", default="")
    p_dl.add_argument("--source", default="")
    p_dl.add_argument("--draft-vocab", default="")
    p_dl.add_argument("--drafter", default="")
    p_dl.add_argument("--mtp", default="")
    p_dl.add_argument("--loop", default="")
    p_dl.add_argument("--effort", default="")
    p_dl.add_argument("--allow-no-engine", action="store_true")
    p_dl.add_argument("--output", choices=("human", "jsonl"), default="human")

    args = parser.parse_args()
    if args.cmd == "catalog":
        return cmd_catalog(args)
    if args.cmd == "download-catalog":
        return cmd_download_catalog(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
