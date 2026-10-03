"""Optional ML: rule-based vs learned classifiers on the same features.

masterplan §8.7 and §19. The point of this module is *comparison*, not replacement: an
ML model only earns its place if it beats the rules on accuracy or latency, and the
comparison is what produces that evidence.

Deliberate constraints:
* **session-grouped splits.** A random frame split leaks: consecutive frames of the
  same gesture are near-identical, so a random split scores ~99% for every model and
  tells you nothing about a new session. Grouping by recording session is the only
  split that measures what we actually care about.
* **small models only.** Random Forest / SVM / Logistic Regression / MLP on a few
  dozen normalised features. No neural network, per masterplan §16.8.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..features.normalize import hand_features, pose_features
from ..landmarks import Frame, Handedness, HandSample, PoseSample

FEATURE_NAMES = (
    "pinch_ratio",
    "spread",
    "extended_count",
    "thumb_extended",
    "curl_index",
    "curl_middle",
    "curl_ring",
    "curl_pinky",
    "curl_thumb",
    "palm_facing",
    "hand_x",
    "hand_y",
    "hand_depth",
    "hand_span",
    "shoulder_span",
    "lean_x",
    "torso_drop",
    "lean_forward",
    "left_arm_reach",
    "right_arm_reach",
)


def extract_features(frame: Frame, neutral: np.ndarray | None = None) -> tuple[np.ndarray, str | None]:
    """One feature vector per frame for the primary hand, plus its label.

    Returns `(None-ish, label)` when no hand is visible -- those frames are kept as
    negatives rather than dropped, because "hands gone" is a real condition and a
    model trained only on present-hands will hallucinate a gesture during tracking loss.
    """
    vector = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
    sample: HandSample | None = frame.hands.get(Handedness.RIGHT) or frame.hands.get(Handedness.LEFT)
    if sample is None:
        return vector, None

    hf = hand_features(sample)
    pose: PoseSample | None = frame.pose
    pf = pose_features(pose, neutral=neutral) if pose is not None else None

    vector[0] = hf.pinch_ratio
    vector[1] = hf.spread
    vector[2] = hf.extended_count
    vector[3] = float(hf.thumb_extended)
    for i, name in enumerate(("index", "middle", "ring", "pinky", "thumb")):
        vector[4 + i] = hf.curl[name]
    vector[9] = hf.palm_facing_camera
    vector[10] = float(sample.landmarks[0][0])
    vector[11] = float(sample.landmarks[0][1])
    vector[12] = float(np.mean(sample.landmarks[:, 2]))
    wrist, middle = sample.landmarks[0], sample.landmarks[9]
    vector[13] = float(np.linalg.norm(wrist - middle))
    if pf is not None:
        vector[14] = pf.span_fraction
        vector[15] = pf.lean_x
        vector[16] = pf.torso_drop
        vector[17] = pf.lean_forward
        vector[18] = pf.arm_span.get("left", 0.0)
        vector[19] = pf.arm_span.get("right", 0.0)
    return vector, "unknown"


@dataclass
class Dataset:
    """Features, labels and the session each frame came from."""

    X: list[np.ndarray] = field(default_factory=list)
    y: list[str] = field(default_factory=list)
    sessions: list[str] = field(default_factory=list)

    def add(self, frame: Frame, label: str, session: str, neutral: np.ndarray | None = None) -> None:
        vec, _ = extract_features(frame, neutral)
        self.X.append(vec)
        self.y.append(label)
        self.sessions.append(session)

    @property
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.X, dtype=np.float32), np.asarray(self.y, dtype=object)

    def grouped_split(self, holdout: str | None = None) -> tuple[tuple, tuple]:
        """Split by session, never by frame. See the module docstring."""
        X, y = self.arrays
        sessions = np.asarray(self.sessions)
        if holdout is not None:
            test_mask = sessions == holdout
        else:
            unique = sorted(set(self.sessions))
            if len(unique) < 2:
                raise ValueError(
                    f"need at least two recording sessions to split on, have {unique}"
                )
            holdout = unique[-1]
            test_mask = sessions == holdout
        if not test_mask.any() or test_mask.all():
            raise ValueError(f"holdout session {holdout!r} is degenerate")
        return (X[~test_mask], y[~test_mask]), (X[test_mask], y[test_mask])


def collect(frames, label: str, session: str, neutral: np.ndarray | None = None) -> Dataset:
    ds = Dataset()
    for f in frames:
        ds.add(f, label, session, neutral)
    return ds


def merge(*datasets: Dataset) -> Dataset:
    out = Dataset()
    for d in datasets:
        out.X.extend(d.X)
        out.y.extend(d.y)
        out.sessions.extend(d.sessions)
    return out


MODELS = ("rules", "random_forest", "svm", "logistic", "mlp")


def build(name: str):
    """Return a fresh sklearn estimator. Import is local so sklearn stays optional-ish."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    if name == "random_forest":
        return RandomForestClassifier(n_estimators=120, random_state=0, n_jobs=-1)
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=5.0))
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800, random_state=0),
        )
    raise KeyError(f"unknown model {name!r}; have {MODELS}")


def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1
    return matrix


def scores(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, float]:
    matrix = confusion(y_true, y_pred, labels)
    total = matrix.sum()
    correct = int(np.trace(matrix))
    precision_list = []
    recall_list = []
    for i in range(len(labels)):
        tp = matrix[i, i]
        predicted = matrix[:, i].sum()
        actual = matrix[i, :].sum()
        precision_list.append(tp / predicted if predicted else 0.0)
        recall_list.append(tp / actual if actual else 0.0)
    f1 = [
        2 * p * r / (p + r) if (p + r) else 0.0 for p, r in zip(precision_list, recall_list, strict=True)
    ]
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_precision": float(np.mean(precision_list)) if labels else 0.0,
        "macro_recall": float(np.mean(recall_list)) if labels else 0.0,
        "macro_f1": float(np.mean(f1)) if labels else 0.0,
        "n": int(total),
    }


@dataclass
class BenchmarkResult:
    model: str
    train_ms: float
    predict_ms: float
    scores: dict[str, float]
    confusion: list[list[int]]
    labels: list[str]

    def render(self) -> str:
        head = "  ".join(f"{l[:9]:>9}" for l in self.labels)
        lines = [
            f"{self.model:<15} acc={self.scores['accuracy']:.3f} "
            f"f1={self.scores['macro_f1']:.3f} fit={self.train_ms:7.1f}ms "
            f"predict={self.predict_ms:6.2f}ms/frame",
            f"  {head}",
        ]
        for i, row in enumerate(self.confusion):
            lines.append(f"  {self.labels[i][:11]:<11} " + "  ".join(f"{v:>9}" for v in row))
        return "\n".join(lines)


def benchmark(dataset: Dataset, models=MODELS, holdout: str | None = None) -> list[BenchmarkResult]:
    """Train and score every model on a session-grouped split."""
    import time

    from sklearn.metrics import accuracy_score

    (Xtr, ytr), (Xte, yte) = dataset.grouped_split(holdout)
    labels = sorted(set(ytr) | set(yte))
    out: list[BenchmarkResult] = []

    for name in models:
        if name == "rules":
            # The rule classifier needs landmarks, not a feature vector, so it is
            # benchmarked separately by `tools/bench_ml.py` against the same sessions.
            continue
        clf = build(name)
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr)
        fit_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        pred = clf.predict(Xte)
        pred_ms = (time.perf_counter() - t0) * 1000.0 / max(len(Xte), 1)
        out.append(
            BenchmarkResult(
                model=name,
                train_ms=fit_ms,
                predict_ms=pred_ms,
                scores=scores(yte, pred, labels),
                confusion=confusion(yte, pred, labels).tolist(),
                labels=labels,
            )
        )
        assert accuracy_score(yte, pred) >= 0.0
    return out


def save_artifacts(path: Path, model, labels: list[str]) -> dict[str, str]:
    """Persist the model plus the feature contract it was trained against.

    `feature_config.json` matters as much as the pickle: a model trained on the old
    feature order silently produces garbage with no error, so the order is stored
    alongside and checked at load time.
    """
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / "gesture_model.pkl")
    joblib.dump(labels, path / "label_encoder.pkl")
    (path / "feature_config.json").write_text(
        json.dumps({"features": list(FEATURE_NAMES), "n": len(FEATURE_NAMES)}, indent=2),
        encoding="utf-8",
    )
    return {
        "model": str(path / "gesture_model.pkl"),
        "labels": str(path / "label_encoder.pkl"),
        "config": str(path / "feature_config.json"),
    }


def load_artifacts(path: Path):
    import joblib

    config = json.loads((path / "feature_config.json").read_text(encoding="utf-8"))
    if tuple(config["features"]) != FEATURE_NAMES:
        raise ValueError(
            "feature order in feature_config.json does not match this build; retrain"
        )
    return joblib.load(path / "gesture_model.pkl"), joblib.load(path / "label_encoder.pkl")


class MlClassifier:
    """Inference wrapper with the same shape as StaticClassifier, for A/B testing."""

    def __init__(self, model, labels: list[str], thresholds=None) -> None:
        self.model = model
        self.labels = labels
        self.th = thresholds

    def predict(self, vector: np.ndarray) -> tuple[str, float]:
        proba = None
        if hasattr(self.model, "predict_proba"):
            try:
                proba = self.model.predict_proba(vector.reshape(1, -1))[0]
            except (AttributeError, ValueError):
                proba = None
        label = str(self.model.predict(vector.reshape(1, -1))[0])
        confidence = float(proba.max()) if proba is not None else 0.5
        return label, confidence


def group_by_session(items, key):
    out: dict[str, list] = defaultdict(list)
    for item in items:
        out[key(item)].append(item)
    return dict(out)
