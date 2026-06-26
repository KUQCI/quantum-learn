import json
import math
import platform
import tempfile
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


CONFIG_NAME = "config.json"
WEIGHTS_NAME = "weights.npz"
METADATA_NAME = "metadata.json"
MODEL_CARD_NAME = "README.md"
SCHEMA_VERSION = 1
HF_INSTALL_ERROR = (
    "Hugging Face Hub support requires huggingface_hub. "
    "Install with: pip install quantum-learn[hf]"
)


def _require_huggingface_hub():
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise ImportError(HF_INSTALL_ERROR) from exc
    return HfApi, snapshot_download


def _package_version(package_name):
    try:
        return importlib_metadata.version(package_name)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


def _json_safe(value, field_name="value"):
    if isinstance(value, np.generic):
        return _json_safe(value.item(), field_name=field_name)

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), field_name=field_name)

    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"{field_name} contains a non-finite float: {value!r}.")
        return value

    if isinstance(value, (str, int, bool)) or value is None:
        return value

    if isinstance(value, (list, tuple)):
        return [_json_safe(item, field_name=field_name) for item in value]

    if isinstance(value, dict):
        safe_dict = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{field_name} contains a non-string dictionary key: {key!r}."
                )
            safe_dict[key] = _json_safe(item, field_name=f"{field_name}.{key}")
        return safe_dict

    raise TypeError(
        f"{field_name} contains a value of type {type(value).__name__}, "
        "which cannot be saved safely as JSON."
    )


def _write_json(path, payload):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")


def _read_json(path, file_label):
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {file_label} at '{path}'.") from exc


def _validate_required_files(model_dir):
    required = [CONFIG_NAME, WEIGHTS_NAME, METADATA_NAME]
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        formatted = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing required pretrained file(s) in '{model_dir}': {formatted}"
        )


def _load_weights(path):
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    except (BadZipFile, OSError, ValueError) as exc:
        raise ValueError(f"Invalid weights file at '{path}'.") from exc


class HuggingFaceHubMixin:
    """Mixin for Hugging Face-compatible local and Hub persistence."""

    def save_pretrained(self, save_directory, *, repo_id=None):
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)

        config = self._to_pretrained_config()
        weights = self._to_pretrained_weights()
        metadata = self._to_pretrained_metadata(config)

        safe_weights = {}
        for name, value in weights.items():
            array = np.asarray(value)
            if array.dtype == object:
                raise TypeError(
                    f"Weight '{name}' has object dtype and cannot be saved safely."
                )
            safe_weights[name] = array

        _write_json(save_path / CONFIG_NAME, _json_safe(config, field_name="config"))
        np.savez(save_path / WEIGHTS_NAME, **safe_weights)
        _write_json(
            save_path / METADATA_NAME,
            _json_safe(metadata, field_name="metadata"),
        )

        model_card_path = save_path / MODEL_CARD_NAME
        if not model_card_path.exists():
            model_card_path.write_text(
                self._model_card_content(repo_id=repo_id),
                encoding="utf-8",
            )

        return save_path

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo_id,
        *,
        revision=None,
        cache_dir=None,
        token=None,
        local_files_only=False,
        **hub_kwargs,
    ):
        candidate_path = Path(path_or_repo_id)
        if candidate_path.is_dir():
            model_dir = candidate_path
        elif candidate_path.exists():
            raise ValueError(
                f"Expected a pretrained model directory, got file '{candidate_path}'."
            )
        else:
            _, snapshot_download = _require_huggingface_hub()
            model_dir = Path(
                snapshot_download(
                    repo_id=path_or_repo_id,
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                    local_files_only=local_files_only,
                    **hub_kwargs,
                )
            )

        return cls._from_pretrained_directory(model_dir)

    def push_to_hub(
        self,
        repo_id,
        *,
        private=False,
        commit_message=None,
        token=None,
        **upload_kwargs,
    ):
        HfApi, _ = _require_huggingface_hub()
        api = HfApi()
        commit_message = commit_message or "Upload quantum-learn model"

        with tempfile.TemporaryDirectory() as tmp_dir:
            self.save_pretrained(tmp_dir, repo_id=repo_id)
            api.create_repo(
                repo_id=repo_id,
                private=private,
                token=token,
                exist_ok=True,
            )
            return api.upload_folder(
                repo_id=repo_id,
                folder_path=tmp_dir,
                commit_message=commit_message,
                token=token,
                **upload_kwargs,
            )

    @classmethod
    def _from_pretrained_directory(cls, model_dir):
        model_dir = Path(model_dir)
        _validate_required_files(model_dir)

        config = _read_json(model_dir / CONFIG_NAME, CONFIG_NAME)
        metadata = _read_json(model_dir / METADATA_NAME, METADATA_NAME)
        weights = _load_weights(model_dir / WEIGHTS_NAME)

        schema_version = config.get("schema_version")
        if schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported pretrained schema version {schema_version!r}; "
                f"expected {SCHEMA_VERSION}."
            )

        return cls._from_pretrained_state(
            model_dir=model_dir,
            config=config,
            weights=weights,
            metadata=metadata,
        )

    def _to_pretrained_metadata(self, config):
        package_versions = {
            "quantum-learn": _package_version("quantum-learn"),
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "scikit-learn": _package_version("scikit-learn"),
            "pennylane": _package_version("pennylane"),
            "qiskit": _package_version("qiskit"),
            "huggingface_hub": _package_version("huggingface_hub"),
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "model_class": config.get("model_class"),
            "backend": config.get("backend"),
            "package_versions": package_versions,
        }

    def _model_card_content(self, repo_id=None):
        repo_or_path = repo_id or "REPO_ID_OR_PATH"
        model_class = self.__class__.__name__
        backend = getattr(self, "backend", "unknown")
        return f"""---
library_name: quantum-learn
tags:
- quantum-machine-learning
- qml
- quantum-ai
- hybrid-quantum-classical
license: mit
---
# quantum-learn model

## Model description

This artifact contains a `{model_class}` saved with `quantum-learn`.

## Intended use

Use this model for inference with the same feature representation used during
training.

## How to load

```python
from qlearn import {model_class}

model = {model_class}.from_pretrained("{repo_or_path}")
```

## Training details

Training details are recorded in `config.json` when available.

## Quantum backend

Backend: `{backend}`

## Metrics

Metrics are not provided yet.

## Limitations

The model should be evaluated for the target dataset and quantum backend before
production use.
"""
