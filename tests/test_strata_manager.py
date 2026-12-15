"""Tests for StrataManager lifecycle, cleanup, deletion safety, preloaded linking, API keys, and deploy payload builder."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from control_plane.config import ControlConfig
from control_plane.strata_manager import StrataManager

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import salad_deploy  # noqa: E402


def _make_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StrataManager:
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("STRATA_DATA_DIR", str(tmp_path / "data" / "Strata-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "data" / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "data" / "config"))
    monkeypatch.setenv("STRATA_INSTALL_DIR", str(tmp_path / "data" / "install"))
    monkeypatch.setenv("HOME", str(tmp_path / "data" / "home"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "data" / "cache" / "huggingface"))
    monkeypatch.setenv("PRELOADED_MODELS_DIR", str(tmp_path / "opt-strata-models"))
    monkeypatch.setenv("STRATA_BIN", str(tmp_path / "nonexistent-strata"))
    monkeypatch.setenv("SETUP_PASSWORD", "test-pass")
    cfg = ControlConfig.from_env()
    return StrataManager(cfg)


def test_api_key_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = _make_manager(tmp_path, monkeypatch)
    initial = mgr.get_api_key_state(reveal=True)
    assert initial["enabled"] is True
    assert initial["api_key"].startswith("sk-strata-")

    updated = mgr.update_api_key(action="set", api_key="custom-key-123")
    assert updated["api_key"] == "custom-key-123"

    disabled = mgr.update_api_key(action="disable")
    assert disabled["enabled"] is False
    assert disabled["api_key"] == ""

    regen = mgr.update_api_key(action="generate")
    assert regen["enabled"] is True
    assert regen["api_key"].startswith("sk-strata-")


def test_build_launch_args_catalog_and_custom_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = _make_manager(tmp_path, monkeypatch)
    mgr.update_api_key(action="set", api_key="k-123")

    args = mgr.build_launch_args(
        {
            "family": "qwen4-35b-a3b",
            "model": "Compact",
            "context": "128k",
            "kv": "q4_0",
            "parallel": 4,
            "vision": "cpu",
            "effort": "high",
            "loop": "on",
            "ple": "q4",
            "turbo": True,
            "extra_sets": ["prefill=65536"],
        },
        plan_only=False,
    )
    assert "--family" in args and "qwen4-35b-a3b" in args
    assert "--model" in args and "Compact" in args
    assert "--context" in args and "128k" in args
    assert "--kv" in args and "q4_0" in args
    assert "--vision" in args and "cpu" in args
    assert "--loop" in args and "on" in args
    assert "--ple" in args and "q4" in args
    assert "--turbo" in args
    assert "--access" in args and "local" in args
    assert "--port" in args and str(mgr.config.internal_port) in args
    assert "--api-key" in args and "k-123" in args


def test_preloaded_symlink_and_safe_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mgr = _make_manager(tmp_path, monkeypatch)
    preloaded_dir = mgr.config.preloaded_models_dir / "models" / "baked-model"
    preloaded_dir.mkdir(parents=True)
    baked_file = preloaded_dir / "weights.gguf"
    baked_file.write_bytes(b"weights")

    linked = mgr.link_preloaded_models()
    assert len(linked) == 1
    symlink_path = Path(linked[0])
    assert symlink_path.is_symlink()

    # Refuses deleting outside /data
    with pytest.raises(PermissionError):
        asyncio.run(mgr.delete_model(str(preloaded_dir)))

    # Deleting symlink removes link but preserves original file in /opt
    res = asyncio.run(mgr.delete_model(str(symlink_path)))
    assert res["ok"] is True
    assert not symlink_path.exists()
    assert baked_file.exists()


@pytest.mark.asyncio
async def test_cleanup_storage_reclaims_partials_logs_and_tuning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = _make_manager(tmp_path, monkeypatch)
    part = mgr.config.strata_data_dir / "models" / "custom" / "big.gguf.part"
    part.parent.mkdir(parents=True, exist_ok=True)
    part.write_bytes(b"x" * 2048)

    mgr.config.runtime_log_file.write_text("log line 1\n" * 50, encoding="utf-8")
    tuning_file = mgr.config.state_dir / "strata" / "tuning" / "run.json"
    tuning_file.parent.mkdir(parents=True, exist_ok=True)
    tuning_file.write_bytes(b"y" * 1024)

    res = await mgr.cleanup_storage(["partials", "logs", "tuning"])
    assert res["ok"] is True
    assert res["bytes_freed"] >= 3072
    assert not part.exists()
    assert not tuning_file.exists()
    assert mgr.config.runtime_log_file.read_text(encoding="utf-8") == ""


def test_salad_deploy_payload_builder() -> None:
    tpl_path = Path(__file__).resolve().parent.parent / "deploy" / "salad-container-group.template.json"
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    payload = salad_deploy.build_container_payload(
        tpl,
        name="my-strata",
        gpu_classes=["gpu-uuid-1"],
        memory_mb=16384,
        storage_gb=150,
        setup_password="pw",
        inference_api_key="sk-1",
    )
    assert payload["name"] == "my-strata"
    assert payload["container"]["resources"]["gpu_classes"] == ["gpu-uuid-1"]
    assert payload["container"]["resources"]["storage_amount"] == 150 * 1024 * 1024 * 1024
    assert payload["container"]["resources"]["shm_size"] <= 8192
    assert payload["startup_probe"]["http"]["headers"] == []
    assert payload["networking"]["port"] == 8080
    assert payload["networking"]["auth"] is False


def test_strata_bridge_download_catalog_uses_sys_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import os
    from control_plane import strata_bridge

    tdir = tmp_path / "terminal"
    tdir.mkdir(parents=True)
    captured: dict[str, object] = {}
    (tdir / "setup.py").write_text("# stub", encoding="utf-8")

    monkeypatch.delenv("STRATA_CONTROL_INSTALL", raising=False)
    monkeypatch.delenv("STRATA_INSTALL_DIR", raising=False)

    class FakeSetup:
        @staticmethod
        def main() -> int:  # strictly 0 positional args like Strata setup.py
            captured["argv"] = list(sys.argv)
            captured["control"] = os.environ.get("STRATA_CONTROL_INSTALL") or ""
            captured["install_dir"] = os.environ.get("STRATA_INSTALL_DIR") or ""
            captured["pythonpath"] = os.environ.get("PYTHONPATH") or ""
            captured["nousersite"] = os.environ.get("PYTHONNOUSERSITE") or ""
            return 0

    monkeypatch.setitem(sys.modules, "setup", FakeSetup)
    args = argparse.Namespace(
        terminal_dir=str(tdir),
        family="qwen4-35b-a3b",
        model="Balanced",
        data_dir=str(tmp_path / "data"),
        context="262144",
        kv="int8",
        vision="on",
        ple="q8",
        source="",
        draft_vocab="",
        drafter="auto",
        mtp="auto",
        loop="",
        effort="",
        allow_no_engine=True,
        output="jsonl",
    )
    rc = strata_bridge.cmd_download_catalog(args)
    assert rc == 0
    argv = captured["argv"]
    assert argv[0].endswith("setup.py")
    assert "--family" in argv and "qwen4-35b-a3b" in argv
    assert "--model" in argv and "Balanced" in argv
    assert "--kv" in argv and "int8" in argv
    assert "--ple" in argv and "q8" in argv
    assert "--vision" in argv and "yes" in argv
    assert "--drafter" not in argv
    assert "--mtp" not in argv
    assert captured["control"] == "1"
    assert captured["install_dir"] == str((tmp_path / "install").resolve())
    assert captured["pythonpath"] == str(tdir.resolve())
    assert captured["nousersite"] == "1"


