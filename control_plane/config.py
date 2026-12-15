"""Configuration helpers and path/environment management for salad-on-strata."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


@dataclass
class ControlConfig:
    """Runtime configuration resolved from environment variables."""

    bind_host: str
    port: int
    internal_host: str
    internal_port: int
    data_dir: Path
    strata_data_dir: Path
    custom_models_dir: Path
    state_dir: Path
    install_dir: Path
    config_dir: Path
    home_dir: Path
    hf_cache_dir: Path
    preloaded_models_dir: Path
    strata_root: Path
    strata_terminal_dir: Path
    strata_components_dir: Path
    strata_python: Path
    strata_bin: Path
    setup_auth_enabled: bool
    setup_password: str
    setup_password_file: Path
    root_mode: str  # "setup" | "chat"
    require_inference_for_ready: bool
    auto_start: bool
    auto_preset: bool
    preset_profile: str
    preset_name: str
    imds_base_url: str
    api_key_file: Path
    active_config_file: Path
    custom_presets_file: Path
    runtime_log_file: Path

    @classmethod
    def from_env(cls) -> "ControlConfig":
        raw_data_dir = os.environ.get("DATA_DIR", "").strip()
        if raw_data_dir:
            data_dir = Path(raw_data_dir)
        elif Path("/content").exists() or os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
            if _env_bool("COLAB_USE_DRIVE", False) and Path("/content/drive/MyDrive").exists():
                data_dir = Path("/content/drive/MyDrive/strata-data")
            elif not Path("/data").exists() or not os.access("/data", os.W_OK):
                data_dir = Path("/content/strata-data")
            else:
                data_dir = Path("/data")
        else:
            data_dir = Path("/data")
        strata_data_dir = Path(os.environ.get("STRATA_DATA_DIR", str(data_dir / "Strata-data")))
        state_dir = Path(os.environ.get("XDG_STATE_HOME", str(data_dir / "state")))
        config_dir = Path(os.environ.get("XDG_CONFIG_HOME", str(data_dir / "config")))
        install_dir = Path(os.environ.get("STRATA_INSTALL_DIR", str(data_dir / "install")))
        home_dir = Path(os.environ.get("HOME", str(data_dir / "home")))
        hf_cache_dir = Path(os.environ.get("HF_HOME", str(data_dir / "cache" / "huggingface")))
        preloaded_models_dir = Path(os.environ.get("PRELOADED_MODELS_DIR", "/opt/strata-models"))

        strata_root = Path(os.environ.get("STRATA_ROOT", "/opt/strata"))
        strata_terminal_dir = Path(os.environ.get("STRATA_TERMINAL_DIR", str(strata_root / "terminal")))
        strata_components_dir = Path(os.environ.get("STRATA_COMPONENTS_DIR", str(strata_root / "components")))
        strata_python = Path(os.environ.get("STRATA_PYTHON", str(strata_terminal_dir / "python" / "bin" / "python3")))
        strata_bin = Path(os.environ.get("STRATA_BIN", str(strata_terminal_dir / "bin" / "strata")))

        setup_password_file = Path(
            os.environ.get("SETUP_PASSWORD_FILE", str(state_dir / "setup-password"))
        )
        setup_auth_enabled = _env_bool("SETUP_AUTH", True)
        setup_password = os.environ.get("SETUP_PASSWORD", "").strip()

        if setup_auth_enabled and not setup_password:
            if setup_password_file.is_file():
                try:
                    setup_password = setup_password_file.read_text(encoding="utf-8").strip()
                except OSError:
                    setup_password = ""
            if not setup_password:
                setup_password = secrets.token_urlsafe(15)
                try:
                    setup_password_file.parent.mkdir(parents=True, exist_ok=True)
                    setup_password_file.write_text(setup_password + "\n", encoding="utf-8")
                    os.chmod(setup_password_file, 0o600)
                except OSError:
                    pass

        root_mode = os.environ.get("ROOT_MODE", "setup").strip().lower()
        if root_mode not in ("setup", "chat"):
            root_mode = "setup"

        return cls(
            bind_host=os.environ.get("SETUP_HOST", "::").strip() or "::",
            port=_env_int("PORT", 8080),
            internal_host="127.0.0.1",
            internal_port=_env_int("STRATA_INTERNAL_PORT", 18080),
            data_dir=data_dir,
            strata_data_dir=strata_data_dir,
            custom_models_dir=strata_data_dir / "models" / "custom",
            state_dir=state_dir,
            install_dir=install_dir,
            config_dir=config_dir,
            home_dir=home_dir,
            hf_cache_dir=hf_cache_dir,
            preloaded_models_dir=preloaded_models_dir,
            strata_root=strata_root,
            strata_terminal_dir=strata_terminal_dir,
            strata_components_dir=strata_components_dir,
            strata_python=strata_python,
            strata_bin=strata_bin,
            setup_auth_enabled=setup_auth_enabled,
            setup_password=setup_password,
            setup_password_file=setup_password_file,
            root_mode=root_mode,
            require_inference_for_ready=_env_bool("REQUIRE_INFERENCE_FOR_READY", False),
            auto_start=_env_bool("AUTO_START", False),
            auto_preset=_env_bool("AUTO_PRESET", False),
            preset_profile=os.environ.get("PRESET_PROFILE", "").strip(),
            preset_name=os.environ.get("STRATA_PRESET_NAME", "salad-web").strip() or "salad-web",
            imds_base_url=os.environ.get("SALAD_IMDS_URL", "http://169.254.169.254").rstrip("/"),
            api_key_file=state_dir / "inference-auth.json",
            active_config_file=state_dir / "active-launch.json",
            custom_presets_file=state_dir / "setup-presets.json",
            runtime_log_file=state_dir / "strata-runtime.log",
        )

    def ensure_directories(self) -> None:
        """Create required persistent /data directory tree if writable."""
        for p in (
            self.data_dir,
            self.strata_data_dir,
            self.custom_models_dir,
            self.state_dir,
            self.install_dir,
            self.config_dir,
            self.home_dir,
            self.hf_cache_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

    def strata_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        """Return environment dictionary configured for Strata CLI & engine subprocesses."""
        env = dict(os.environ)
        env.update(
            {
                "HOME": str(self.home_dir),
                "STRATA_INSTALL_DIR": str(self.install_dir),
                "XDG_STATE_HOME": str(self.state_dir),
                "XDG_CONFIG_HOME": str(self.config_dir),
                "STRATA_COMPONENTS_DIR": str(self.strata_components_dir),
                "STRATA_DATA_DIR": str(self.strata_data_dir),
                "STRATA_ALLOWED_HOSTS": env.get("STRATA_ALLOWED_HOSTS", "*"),
                "HF_HOME": str(self.hf_cache_dir),
                "HF_HUB_ENABLE_HF_TRANSFER": env.get("HF_HUB_ENABLE_HF_TRANSFER", "1"),
                "PYTHONUNBUFFERED": "1",
                "PYTHONNOUSERSITE": "1",
            }
        )
        if extra:
            env.update(extra)
        return env

    @property
    def internal_base_url(self) -> str:
        return f"http://{self.internal_host}:{self.internal_port}"
