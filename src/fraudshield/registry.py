"""Minimal file-based model registry: versioned joblib artefacts + metadata JSON + a LATEST pointer."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import joblib

from .model import FraudModel

_VERSION = re.compile(r"^v(\d{4})$")


class ModelIntegrityError(RuntimeError):
    """The model artefact does not match the checksum recorded when it was registered."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_version(version: str) -> str:
    if not _VERSION.match(version):
        raise ValueError(f"invalid model version {version!r} (expected vNNNN)")
    return version


class ModelRegistry:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    def versions(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and _VERSION.match(p.name))

    def latest_version(self) -> str | None:
        pointer = self.root / "LATEST"
        if pointer.exists():
            v = pointer.read_text().strip()
            if _VERSION.match(v) and (self.root / v).is_dir():  # a tampered pointer cannot leave the registry
                return v
        versions = self.versions()
        return versions[-1] if versions else None

    def _next_version(self) -> str:
        versions = self.versions()
        n = int(_VERSION.match(versions[-1]).group(1)) + 1 if versions else 1
        return f"v{n:04d}"

    def register(self, model: FraudModel, metadata: dict, reference_profile: dict | None = None) -> str:
        version = self._next_version()
        vdir = self.root / version
        vdir.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, vdir / "model.joblib", compress=3)
        meta = {
            "version": version,
            "registered_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "artifact_sha256": _sha256(vdir / "model.joblib"),
            **metadata,
        }
        (vdir / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))
        if reference_profile is not None:
            (vdir / "reference_profile.json").write_text(json.dumps(reference_profile, default=float))
        (self.root / "LATEST").write_text(version)
        return version

    def load(self, version: str | None = None) -> tuple[FraudModel, dict]:
        version = version or self.latest_version()
        if version is None:
            raise FileNotFoundError(f"no model registered under {self.root}")
        vdir = self.root / _check_version(version)
        model_path, meta_path = vdir / "model.joblib", vdir / "metadata.json"
        for path in (model_path, meta_path):
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing")
        meta = json.loads(meta_path.read_text())
        # joblib is pickle: verify the bytes before deserialising them (corruption, partial copies, tampering)
        expected = meta.get("artifact_sha256")
        if expected and _sha256(model_path) != expected:
            raise ModelIntegrityError(f"{model_path} does not match the checksum recorded at registration")
        model = joblib.load(model_path)
        return model, meta

    def load_reference_profile(self, version: str | None = None) -> dict | None:
        version = version or self.latest_version()
        if version is None:
            return None
        path = self.root / _check_version(version) / "reference_profile.json"
        return json.loads(path.read_text()) if path.exists() else None
