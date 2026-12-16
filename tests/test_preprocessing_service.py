import base64
import contextlib
import io
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if "torch" not in sys.modules:
    _torch_stub = types.ModuleType("torch")
    _torch_stub.no_grad = contextlib.nullcontext
    sys.modules["torch"] = _torch_stub

import preprocessing_service  # noqa: E402


class _FakeTensor:
    """Minimal tensor stand-in supporting .cpu().numpy() and 3D slicing."""

    def __init__(self, array: np.ndarray):
        self._array = np.asarray(array, dtype=np.float32)

    def __getitem__(self, item):
        return _FakeTensor(self._array[item])

    def unsqueeze(self, dim: int):
        return _FakeTensor(np.expand_dims(self._array, axis=dim))

    def to(self, _device):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class _FakeTokenBatch(dict):
    def to(self, _device):
        return self


def _make_fake_bert(embedding_dim: int = 768):
    tokenizer = MagicMock(
        side_effect=lambda texts, **kwargs: _FakeTokenBatch(
            {"input_ids": [[101, 2000, 102]] * len(texts)}
        )
    )
    hidden = np.arange(embedding_dim, dtype=np.float32).reshape(1, 1, embedding_dim)
    outputs = types.SimpleNamespace(last_hidden_state=_FakeTensor(hidden))
    model = MagicMock(return_value=outputs)
    return model, tokenizer


def _make_base64_png() -> str:
    img = Image.new("RGB", (16, 16), color=(200, 50, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture
def client():
    return TestClient(preprocessing_service.app)


@pytest.fixture
def valid_vitals():
    return {
        "age": 58.0,
        "heart_rate": 112.0,
        "resp_rate": 24.0,
        "spo2": 91.0,
        "temp_f": 99.4,
        "systolic_bp": 148.0,
        "pain_scale": 8.0,
    }


@pytest.fixture
def sample_vitals_stats():
    return {
        "heart_rate": {"mean": 85.0, "std": 18.0},
        "resp_rate": {"mean": 18.0, "std": 4.0},
        "spo2": {"mean": 96.0, "std": 3.0},
        "temp_f": {"mean": 98.6, "std": 1.2},
        "systolic_bp": {"mean": 125.0, "std": 20.0},
        "pain_scale": {"mean": 5.0, "std": 2.5},
    }


# ── /embed tests ─────────────────────────────────────────────


def test_embed_returns_pca_shapes_with_image(client, monkeypatch):
    bert_model, bert_tokenizer = _make_fake_bert()
    text_pca = MagicMock()
    text_pca.transform.return_value = np.array([[0.1 * i for i in range(10)]])

    resnet_model = MagicMock(return_value=_FakeTensor(np.ones((1, 2048))))
    image_preprocess = MagicMock(return_value=_FakeTensor(np.zeros((3, 224, 224))))
    image_pca = MagicMock()
    image_pca.transform.return_value = np.array([[0.5, 0.4, 0.3, 0.2, 0.1]])

    monkeypatch.setattr(preprocessing_service, "bert_model", bert_model)
    monkeypatch.setattr(preprocessing_service, "bert_tokenizer", bert_tokenizer)
    monkeypatch.setattr(preprocessing_service, "text_pca", text_pca)
    monkeypatch.setattr(preprocessing_service, "resnet_model", resnet_model)
    monkeypatch.setattr(preprocessing_service, "image_preprocess", image_preprocess)
    monkeypatch.setattr(preprocessing_service, "image_pca", image_pca)
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.post(
        "/embed",
        json={
            "complaint": "Severe crushing chest pain radiating to left arm",
            "image_base64": _make_base64_png(),
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["text_features"]) == 10
    assert len(body["image_features"]) == 5
    assert body["image_features"] == pytest.approx([0.5, 0.4, 0.3, 0.2, 0.1])
    text_pca.transform.assert_called_once()
    image_pca.transform.assert_called_once()


def test_embed_missing_image_returns_zero_padded_vector(client, monkeypatch):
    bert_model, bert_tokenizer = _make_fake_bert()
    text_pca = MagicMock()
    text_pca.transform.return_value = np.array([[float(i) for i in range(10)]])

    monkeypatch.setattr(preprocessing_service, "bert_model", bert_model)
    monkeypatch.setattr(preprocessing_service, "bert_tokenizer", bert_tokenizer)
    monkeypatch.setattr(preprocessing_service, "text_pca", text_pca)
    monkeypatch.setattr(preprocessing_service, "resnet_model", None)
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.post("/embed", json={"complaint": "Mild headache for 2 hours"})

    assert resp.status_code == 200
    body = resp.json()
    assert len(body["text_features"]) == 10
    assert body["image_features"] == [0.0] * 5


def test_embed_without_pca_falls_back_to_raw_slices(client, monkeypatch):
    bert_model, bert_tokenizer = _make_fake_bert()
    resnet_model = MagicMock(return_value=_FakeTensor(np.arange(2048).reshape(1, 2048)))
    image_preprocess = MagicMock(return_value=_FakeTensor(np.zeros((3, 224, 224))))

    monkeypatch.setattr(preprocessing_service, "bert_model", bert_model)
    monkeypatch.setattr(preprocessing_service, "bert_tokenizer", bert_tokenizer)
    monkeypatch.setattr(preprocessing_service, "text_pca", None)
    monkeypatch.setattr(preprocessing_service, "resnet_model", resnet_model)
    monkeypatch.setattr(preprocessing_service, "image_preprocess", image_preprocess)
    monkeypatch.setattr(preprocessing_service, "image_pca", None)
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.post(
        "/embed",
        json={"complaint": "Shortness of breath", "image_base64": _make_base64_png()},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["text_features"] == pytest.approx([float(i) for i in range(10)])
    assert body["image_features"] == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])


def test_embed_invalid_base64_image_falls_back_to_zeros(client, monkeypatch):
    bert_model, bert_tokenizer = _make_fake_bert()
    resnet_model = MagicMock()

    monkeypatch.setattr(preprocessing_service, "bert_model", bert_model)
    monkeypatch.setattr(preprocessing_service, "bert_tokenizer", bert_tokenizer)
    monkeypatch.setattr(preprocessing_service, "text_pca", None)
    monkeypatch.setattr(preprocessing_service, "resnet_model", resnet_model)
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.post(
        "/embed",
        json={
            "complaint": "Laceration on forearm",
            "image_base64": "not-valid-base64!!!",
        },
    )

    assert resp.status_code == 200
    assert resp.json()["image_features"] == [0.0] * 5


def test_embed_returns_503_when_bert_not_loaded(client, monkeypatch):
    monkeypatch.setattr(preprocessing_service, "bert_model", None)

    resp = client.post("/embed", json={"complaint": "Chest pain"})

    assert resp.status_code == 503
    assert "ClinicalBERT" in resp.json()["detail"]


# ── /shap tests ──────────────────────────────────────────────


def test_shap_returns_sorted_22_features_list_format(client, monkeypatch):
    shap_values_per_class = [np.zeros((1, 22)) for _ in range(5)]
    # Class 1 (ESI 2): make spo2 (idx 3) and heart_rate (idx 1) most impactful
    class_1_vals = np.linspace(-0.05, 0.05, 22)
    class_1_vals[3] = -0.85
    class_1_vals[1] = 0.62
    shap_values_per_class[1] = class_1_vals.reshape(1, 22)

    explainer = MagicMock()
    explainer.shap_values.return_value = shap_values_per_class
    explainer.expected_value = [0.1, 0.25, 0.3, 0.2, 0.15]
    monkeypatch.setattr(preprocessing_service, "shap_explainer", explainer)

    feature_vector = [
        58.0,
        112.0,
        24.0,
        91.0,
        99.4,
        148.0,
        8.0,
        *[0.1] * 10,
        *[0.0] * 5,
    ]
    resp = client.post(
        "/shap",
        json={"feature_vector": feature_vector, "predicted_class": 1},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_class"] == 1
    assert body["prediction_label"] == "ESI 2 (Emergent)"
    assert body["base_value"] == pytest.approx(0.25)
    assert len(body["features"]) == 22
    assert body["features"][0]["name"] == "spo2"
    assert body["features"][0]["shap_value"] == pytest.approx(-0.85)
    assert body["features"][1]["name"] == "heart_rate"
    assert body["features"][1]["shap_value"] == pytest.approx(0.62)
    abs_vals = [abs(f["shap_value"]) for f in body["features"]]
    assert abs_vals == sorted(abs_vals, reverse=True)


def test_shap_supports_3d_array_output(client, monkeypatch):
    shap_3d = np.zeros((1, 22, 5))
    shap_3d[0, 6, 0] = 0.91  # pain_scale for ESI 1 (class 0)

    explainer = MagicMock()
    explainer.shap_values.return_value = shap_3d
    explainer.expected_value = np.array([0.05, 0.15, 0.4, 0.25, 0.15])
    monkeypatch.setattr(preprocessing_service, "shap_explainer", explainer)

    resp = client.post(
        "/shap",
        json={"feature_vector": [1.0] * 22, "predicted_class": 0},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction_label"] == "ESI 1 (Resuscitation)"
    assert body["features"][0]["name"] == "pain_scale"
    assert body["features"][0]["shap_value"] == pytest.approx(0.91)


def test_shap_returns_503_when_explainer_not_loaded(client, monkeypatch):
    monkeypatch.setattr(preprocessing_service, "shap_explainer", None)

    resp = client.post(
        "/shap",
        json={"feature_vector": [0.0] * 22, "predicted_class": 2},
    )

    assert resp.status_code == 503
    assert "SHAP" in resp.json()["detail"]


# ── /rag tests ───────────────────────────────────────────────


def test_rag_returns_ranked_candidates_with_esi_metadata(
    client, monkeypatch, valid_vitals, sample_vitals_stats
):
    bert_model, bert_tokenizer = _make_fake_bert()

    chroma = MagicMock()
    chroma.query.return_value = {
        "ids": [["patient_1", "patient_2"]],
        "documents": [["Acute chest tightness", "Minor ankle sprain"]],
        "metadatas": [
            [
                {
                    "patient_id": "1",
                    "heart_rate": 115,
                    "resp_rate": 24,
                    "spo2": 92,
                    "temp_f": 99.1,
                    "systolic_bp": 145,
                    "pain_scale": 8,
                    "target_esi": 2,
                    "flag_high_risk": 1,
                },
                {
                    "patient_id": "2",
                    "heart_rate": 76,
                    "resp_rate": 16,
                    "spo2": 99,
                    "temp_f": 98.4,
                    "systolic_bp": 118,
                    "pain_scale": 3,
                    "target_esi": 4,
                    "flag_high_risk": 0,
                },
            ]
        ],
        "distances": [[0.10, 0.45]],
    }
    chroma.get.return_value = {
        "ids": ["patient_3"],
        "documents": ["Substernal pressure with diaphoresis"],
        "metadatas": [
            {
                "patient_id": "3",
                "heart_rate": 110,
                "resp_rate": 23,
                "spo2": 91,
                "temp_f": 99.0,
                "systolic_bp": 150,
                "pain_scale": 8,
                "target_esi": 1,
                "flag_high_risk": 1,
            }
        ],
    }

    gemini = MagicMock()
    gemini.generate_content.return_value = types.SimpleNamespace(
        text="1. IMMEDIATE TRIAGE ACTIONS: Obtain 12-lead ECG and physician evaluation."
    )

    monkeypatch.setattr(preprocessing_service, "bert_model", bert_model)
    monkeypatch.setattr(preprocessing_service, "bert_tokenizer", bert_tokenizer)
    monkeypatch.setattr(preprocessing_service, "chroma_collection", chroma)
    monkeypatch.setattr(preprocessing_service, "gemini_model", gemini)
    monkeypatch.setattr(preprocessing_service, "VITALS_STATS", sample_vitals_stats)
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.post(
        "/rag",
        json={
            "complaint": "Severe chest pain",
            "vitals": valid_vitals,
            "predicted_esi": 2,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert "IMMEDIATE TRIAGE ACTIONS" in body["recommendation"]
    cases = body["similar_cases"]
    assert len(cases) == 3

    # Verify descending similarity ranking and ESI metadata presence
    sims = [c["similarity"] for c in cases]
    assert sims == sorted(sims, reverse=True)
    for case in cases:
        assert 1 <= case["target_esi"] <= 5
        assert case["complaint"]
        assert case["source"] in {"text", "vitals", "both"}
        assert case["flag_high_risk"] in {0, 1}
        assert case["heart_rate"] is not None
        assert case["spo2"] is not None

    gemini.generate_content.assert_called_once()


def test_rag_without_gemini_returns_placeholder_with_cases(
    client, monkeypatch, valid_vitals, sample_vitals_stats
):
    bert_model, bert_tokenizer = _make_fake_bert()

    chroma = MagicMock()
    chroma.query.return_value = {
        "ids": [["patient_10"]],
        "documents": [["Chest pain on exertion"]],
        "metadatas": [
            [
                {
                    "patient_id": "10",
                    "heart_rate": 110,
                    "resp_rate": 22,
                    "spo2": 92,
                    "temp_f": 98.9,
                    "systolic_bp": 144,
                    "pain_scale": 7,
                    "target_esi": 2,
                    "flag_high_risk": 1,
                }
            ]
        ],
        "distances": [[0.15]],
    }
    chroma.get.return_value = {"ids": [], "documents": [], "metadatas": []}

    monkeypatch.setattr(preprocessing_service, "bert_model", bert_model)
    monkeypatch.setattr(preprocessing_service, "bert_tokenizer", bert_tokenizer)
    monkeypatch.setattr(preprocessing_service, "chroma_collection", chroma)
    monkeypatch.setattr(preprocessing_service, "gemini_model", None)
    monkeypatch.setattr(preprocessing_service, "VITALS_STATS", sample_vitals_stats)
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.post(
        "/rag",
        json={
            "complaint": "Chest pain",
            "vitals": valid_vitals,
            "predicted_esi": 2,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert "Gemini API key not configured" in body["recommendation"]
    assert len(body["similar_cases"]) == 1
    assert body["similar_cases"][0]["target_esi"] == 2


def test_rag_returns_503_when_chroma_not_initialized(client, monkeypatch, valid_vitals):
    monkeypatch.setattr(preprocessing_service, "chroma_collection", None)

    resp = client.post(
        "/rag",
        json={
            "complaint": "Chest pain",
            "vitals": valid_vitals,
            "predicted_esi": 2,
        },
    )

    assert resp.status_code == 503
    assert "ChromaDB" in resp.json()["detail"]


@pytest.mark.parametrize(
    "bad_vitals",
    [
        # Missing required fields (spo2, temp_f, etc.)
        {"age": 45.0, "heart_rate": 90.0},
        # Invalid non-numeric vital value
        {
            "age": "not-a-number",
            "heart_rate": 110.0,
            "resp_rate": 20.0,
            "spo2": 95.0,
            "temp_f": 98.6,
            "systolic_bp": 120.0,
            "pain_scale": 5.0,
        },
    ],
)
def test_rag_invalid_vitals_returns_422(client, bad_vitals):
    resp = client.post(
        "/rag",
        json={
            "complaint": "Chest pain",
            "vitals": bad_vitals,
            "predicted_esi": 2,
        },
    )

    assert resp.status_code == 422


# ── /health test ─────────────────────────────────────────────


def test_health_reports_component_status(client, monkeypatch):
    chroma = MagicMock()
    chroma.count.return_value = 42

    monkeypatch.setattr(preprocessing_service, "bert_model", object())
    monkeypatch.setattr(preprocessing_service, "resnet_model", None)
    monkeypatch.setattr(preprocessing_service, "shap_explainer", object())
    monkeypatch.setattr(preprocessing_service, "chroma_collection", chroma)
    monkeypatch.setattr(preprocessing_service, "gemini_model", object())
    monkeypatch.setattr(
        preprocessing_service, "VITALS_STATS", {"heart_rate": {"mean": 80, "std": 10}}
    )
    monkeypatch.setattr(preprocessing_service, "device", "cpu")

    resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["bert_loaded"] is True
    assert body["resnet_loaded"] is False
    assert body["shap_loaded"] is True
    assert body["rag_available"] is True
    assert body["hybrid_retrieval"] is True
    assert body["chroma_patients"] == 42
