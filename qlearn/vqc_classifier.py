import math

import numpy as np

from ._backends import DEFAULT_BACKEND, _normalize_backend_name, load_backend_attr
from ._hf import HuggingFaceHubMixin, SCHEMA_VERSION
from ._utils import normalize_targets
from ._vqc_wrappers import BaseVariationalQuantumWrapper, _ClassMetadataMixin, _call_hook


class VariationalQuantumClassifier(
    HuggingFaceHubMixin,
    _ClassMetadataMixin,
    BaseVariationalQuantumWrapper,
):
    def __init__(
        self,
        *,
        backend=DEFAULT_BACKEND,
        vqc=None,
        target_encoder=None,
        prediction_decoder=None,
        probability_decoder=None,
        fit_kwargs=None,
    ):
        super().__init__(
            backend=backend,
            vqc=vqc,
            target_encoder=target_encoder,
            prediction_decoder=prediction_decoder,
            fit_kwargs=fit_kwargs,
        )
        self.classes_ = None
        self.class_to_index_ = None
        self.n_output_qubits_ = None
        self.output_dimension_ = None
        self.probability_decoder = probability_decoder

    def _resolve_output_layout(self, features, labels, kwargs=None):
        if self.classes_ is None:
            raise ValueError(
                "Default classification encoding requires one-dimensional labels."
            )

        requested_kwargs = dict(self.fit_kwargs)
        if kwargs:
            requested_kwargs.update(kwargs)

        requested_qubits = requested_kwargs.get("n_qubits")
        minimum_output_qubits = max(1, math.ceil(math.log2(len(self.classes_))))

        if requested_qubits is not None and requested_qubits < minimum_output_qubits:
            raise ValueError(
                "n_qubits is too small for the number of classes. "
                f"Need at least {minimum_output_qubits} qubits for {len(self.classes_)} classes."
            )

        total_qubits = max(
            len(features.columns),
            requested_qubits or 0,
            minimum_output_qubits,
        )
        self.n_output_qubits_ = minimum_output_qubits
        self.output_dimension_ = 2 ** self.n_output_qubits_
        self.class_to_index_ = {
            label: index for index, label in enumerate(self.classes_.tolist())
        }
        return total_qubits

    def default_fit_kwargs(self, features, labels):
        total_qubits = self._resolve_output_layout(features, labels)
        return {
            "n_qubits": total_qubits,
            "measurement": "probabilities",
            "measurement_wires": list(range(self.n_output_qubits_)),
            "loss": "cross_entropy",
        }

    def default_target_encoder(self, labels, features=None):
        normalized = normalize_targets(labels)
        values = np.asarray(normalized, dtype=object).tolist()
        encoded = []
        for value in values:
            if value not in self.class_to_index_:
                raise ValueError(f"Unknown class label '{value}' encountered.")
            vector = np.zeros(self.output_dimension_, dtype=float)
            vector[self.class_to_index_[value]] = 1.0
            encoded.append(vector)
        return encoded

    def _normalize_class_probabilities(self, outputs):
        raw_outputs = np.asarray(outputs, dtype=float)
        if raw_outputs.ndim == 1:
            raw_outputs = raw_outputs.reshape(1, -1)

        class_probabilities = raw_outputs[:, : len(self.classes_)]
        class_probabilities = np.clip(class_probabilities, 0.0, None)
        totals = class_probabilities.sum(axis=1, keepdims=True)
        zero_totals = totals.squeeze(axis=1) == 0
        if np.any(zero_totals):
            class_probabilities[zero_totals] = 1.0 / len(self.classes_)
            totals = class_probabilities.sum(axis=1, keepdims=True)
        return class_probabilities / totals

    def fit(self, features, labels, **kwargs):
        self._update_classes(labels)
        self._resolve_output_layout(features, labels, kwargs=kwargs)
        return super().fit(features, labels, **kwargs)

    def default_prediction_decoder(self, outputs, features=None):
        probabilities = self._normalize_class_probabilities(outputs)
        indices = probabilities.argmax(axis=1)
        return self.classes_[indices]

    def decode_predictions(self, outputs, features=None):
        if self.prediction_decoder is None:
            return self.default_prediction_decoder(outputs, features=features)
        return _call_hook(
            self.prediction_decoder,
            outputs,
            classes=self.classes_,
            features=features,
            wrapper=self,
        )

    def predict_proba(self, features, **kwargs):
        raw_outputs = self.predict_raw(features, **kwargs)
        if self.probability_decoder is None:
            return self._normalize_class_probabilities(raw_outputs)
        return _call_hook(
            self.probability_decoder,
            raw_outputs,
            classes=self.classes_,
            features=features,
            wrapper=self,
        )

    def _pretrained_fit_kwargs(self, fit_kwargs):
        if not fit_kwargs:
            return {}
        safe_kwargs = dict(fit_kwargs)
        safe_kwargs.pop("params", None)
        return safe_kwargs

    def _validate_pretrained_serializable(self):
        custom_hooks = {
            "target_encoder": self.target_encoder,
            "prediction_decoder": self.prediction_decoder,
            "probability_decoder": self.probability_decoder,
        }
        unsupported_hooks = [
            name for name, value in custom_hooks.items() if value is not None
        ]
        if unsupported_hooks:
            formatted = ", ".join(unsupported_hooks)
            raise ValueError(
                "save_pretrained currently supports the default classifier "
                "encoders and decoders only. Cannot safely save custom hooks: "
                f"{formatted}."
            )

        expected_vqc_class = load_backend_attr(
            self.backend,
            "VariationalQuantumCircuit",
        )
        if not isinstance(self.vqc_, expected_vqc_class):
            raise ValueError(
                "save_pretrained currently supports qlearn backend "
                "VariationalQuantumCircuit instances. Custom VQC objects cannot "
                "be safely reconstructed without arbitrary code execution."
            )

        if getattr(self.vqc_, "ansatz", None) is not None:
            raise ValueError(
                "save_pretrained cannot safely save custom ansatz callables yet."
            )

        callable_fields = [
            name
            for name in ("measurement", "loss")
            if callable(getattr(self.vqc_, name, None))
        ]
        if callable_fields:
            formatted = ", ".join(callable_fields)
            raise ValueError(
                "save_pretrained cannot safely save callable VQC settings: "
                f"{formatted}."
            )

    def _to_pretrained_config(self):
        self._ensure_is_fitted()
        self._validate_pretrained_serializable()

        backend = _normalize_backend_name(self.backend)
        classes = None if self.classes_ is None else self.classes_.tolist()
        return {
            "schema_version": SCHEMA_VERSION,
            "library_name": "quantum-learn",
            "model_class": self.__class__.__name__,
            "model_module": self.__class__.__module__,
            "backend": backend,
            "init_params": {
                "backend": backend,
                "fit_kwargs": self._pretrained_fit_kwargs(self.fit_kwargs),
            },
            "fit_state": {
                "resolved_fit_kwargs": self._pretrained_fit_kwargs(self.fit_kwargs_),
            },
            "classifier_state": {
                "classes": classes,
                "n_output_qubits": self.n_output_qubits_,
                "output_dimension": self.output_dimension_,
            },
            "vqc": {
                "class_name": self.vqc_.__class__.__name__,
                "module": self.vqc_.__class__.__module__,
                "params_key": "params",
                "ansatz": None,
                "measurement": getattr(self.vqc_, "measurement", None),
                "measurement_wires": getattr(self.vqc_, "measurement_wires", None),
                "loss": getattr(self.vqc_, "loss", None),
                "n_qubits": getattr(self.vqc_, "n_qubits", None),
            },
        }

    def _to_pretrained_weights(self):
        self._ensure_is_fitted()
        params = getattr(self.vqc_, "params", None)
        if params is None:
            raise ValueError("Cannot save a classifier without trained VQC params.")
        return {"params": np.asarray(params, dtype=float)}

    @classmethod
    def _from_pretrained_state(cls, model_dir, config, weights, metadata):
        if config.get("model_class") != cls.__name__:
            raise ValueError(
                f"Cannot load {config.get('model_class')!r} with {cls.__name__}."
            )

        if "params" not in weights:
            raise ValueError(f"Missing 'params' array in weights file for '{model_dir}'.")

        init_params = config.get("init_params") or {}
        backend = init_params.get("backend", config.get("backend", DEFAULT_BACKEND))
        fit_kwargs = init_params.get("fit_kwargs") or {}
        model = cls(backend=backend, fit_kwargs=fit_kwargs)

        classifier_state = config.get("classifier_state") or {}
        classes = classifier_state.get("classes")
        if classes is None:
            raise ValueError("config.json is missing classifier_state.classes.")

        model.classes_ = np.asarray(classes, dtype=object)
        model.class_to_index_ = {
            label: index for index, label in enumerate(model.classes_.tolist())
        }
        model.n_output_qubits_ = classifier_state.get("n_output_qubits")
        model.output_dimension_ = classifier_state.get("output_dimension")

        vqc_state = config.get("vqc") or {}
        vqc = model._create_vqc()
        vqc.params = np.asarray(weights["params"], dtype=float)
        vqc.ansatz = None
        vqc.measurement = vqc_state.get("measurement")
        vqc.measurement_wires = vqc_state.get("measurement_wires")
        vqc.loss = vqc_state.get("loss")
        vqc.n_qubits = vqc_state.get("n_qubits")

        model.vqc_ = vqc
        fit_state = config.get("fit_state") or {}
        model.fit_kwargs_ = fit_state.get("resolved_fit_kwargs")
        return model
