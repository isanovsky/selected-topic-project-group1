"""Per-sample classifiers: a line-by-line KStar re-implementation and the paper's classifier panel.

KStar (Cleary & Trigg, 1995) is not in scikit-learn. ``KStar`` follows Weka 3.8's ``KStar`` and
``KStarNumericAttribute``:
- per attribute and per distinct test value, a Laplacian transformation probability P*(d) = s e^(-2sd);
- the scale s found by Weka's bisection, so that the effective number of training instances,
  (sum P*)^2 / sum P*^2, equals n0 + (N - n0) b / 100;
- n0 is the number of training instances at the smallest distance; constants as in Weka
  (tolerance 0.01, at most 40 iterations, bracket [0.005, 16 / (d2 - d1)]);
- the class score is the sum over training instances of the product of per-attribute probabilities.
"""
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def _kstar_scales(train_col, query_vals, blend, tol=0.01, max_iter=40):
    tv, tc = np.unique(train_col, return_counts=True)
    tc = tc.astype(float)
    D = np.abs(query_vals[:, None] - tv[None, :])
    lowest = D.min(1)
    lowcount = ((np.abs(D - lowest[:, None]) < 1e-5) * tc).sum(1)
    nextlowest = np.where(D > lowest[:, None] + 1e-5, D, np.inf).min(1)
    aim = (tc.sum() - lowcount) * blend / 100.0 + lowcount + (1.0 if blend == 0 else 0.0)

    def sphere(s):
        e1 = (np.exp(-2.0 * D * s[:, None]) * tc).sum(1)
        e2 = (np.exp(-4.0 * D * s[:, None]) * tc).sum(1)
        return np.where(e2 > 0, e1 * e1 / np.where(e2 > 0, e2, 1.0), 0.0)

    with np.errstate(divide="ignore", invalid="ignore"):
        root = 1.0 / (nextlowest - lowest)
    bot, up = np.full(len(query_vals), tol / 2.0), root * 16.0
    f_bot, f_up = sphere(bot) - aim, sphere(up) - aim
    scale = np.where(f_bot < 0, bot, np.where(f_up > 0, up, np.nan))
    active = np.isnan(scale)
    min_val, min_pos = np.full(len(query_vals), np.inf), root.copy()
    for _ in range(max_iter + 1):
        if not active.any():
            break
        f = sphere(root) - aim
        better = active & (np.abs(f) < min_val)
        min_val[better], min_pos[better] = np.abs(f[better]), root[better]
        done = active & (np.abs(f) <= tol)
        scale[done] = min_pos[done]
        active &= ~done
        pos, neg = active & (f > 0), active & ~(f > 0)
        new_root = np.where(pos, (root + up) / 2.0, (root + bot) / 2.0)
        bot, up = np.where(pos, root, bot), np.where(neg, root, up)
        root = np.where(active, new_root, root)
    scale[active] = min_pos[active]
    scale[~np.isfinite(nextlowest)] = 1.0
    return scale


class KStar:
    """Weka-compatible K* (entropic instance-based learner) for numeric attributes."""

    def __init__(self, blend=20, chunk=400):
        self.blend, self.chunk = blend, chunk

    def fit(self, Xtr, ytr):
        self.X_, self.y_ = np.asarray(Xtr, float), np.asarray(ytr)
        self.classes_ = np.unique(self.y_)
        return self

    def predict_proba(self, Xq):
        Xq = np.asarray(Xq, float)
        S = np.empty_like(Xq)
        for j in range(Xq.shape[1]):
            uq, inv = np.unique(Xq[:, j], return_inverse=True)
            S[:, j] = _kstar_scales(self.X_[:, j], uq, self.blend)[inv]
        masks = [self.y_ == c for c in self.classes_]
        out = np.empty((len(Xq), len(self.classes_)))
        for i0 in range(0, len(Xq), self.chunk):
            q, s = Xq[i0:i0 + self.chunk], S[i0:i0 + self.chunk]
            logk = np.zeros((len(q), len(self.X_)))
            for j in range(q.shape[1]):
                logk -= 2.0 * s[:, j:j + 1] * np.abs(q[:, j:j + 1] - self.X_[None, :, j])
            w = np.exp(logk - logk.max(1, keepdims=True))
            score = np.stack([w[:, m].sum(1) for m in masks], 1)
            out[i0:i0 + self.chunk] = score / score.sum(1, keepdims=True)
        return out

    def predict(self, Xq):
        return self.classes_[np.argmax(self.predict_proba(Xq), 1)]


# scikit-learn analogues of the Weka classifiers the paper names (JRip has no analogue and is omitted)
PANEL = {
    "ZeroR (majority)": lambda: DummyClassifier(strategy="most_frequent"),
    "Naive Bayes": lambda: GaussianNB(),
    "Logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "SMO (linear SVM)": lambda: make_pipeline(MinMaxScaler(), LinearSVC(C=1.0, max_iter=20000)),
    "ANN (MLP)": lambda: make_pipeline(MinMaxScaler((-1, 1)), MLPClassifier(
        (8,), solver="sgd", learning_rate_init=0.3, momentum=0.2, batch_size=64, max_iter=100, random_state=0)),
    "J48-like tree": lambda: DecisionTreeClassifier(min_samples_leaf=2, random_state=0),
    "Random forest": lambda: RandomForestClassifier(100, n_jobs=-1, random_state=0),
    "IB1 (1-NN)": lambda: make_pipeline(MinMaxScaler(), KNeighborsClassifier(1, algorithm="brute", n_jobs=-1)),
}

PAPER_REPORTED = {"ZeroR (majority)": "44.9%", "Naive Bayes": "> 30%", "Logistic": "> 30%",
                  "SMO (linear SVM)": "> 30%", "ANN (MLP)": "> 30%", "J48-like tree": "about 15%",
                  "Random forest": "not reported", "IB1 (1-NN)": "far below trees",
                  "KStar b=20 (default)": "3.2%", "KStar b=40 (tuned)": "2.7%"}


def knn1():
    """Standardised 1-nearest-neighbour classifier (used by the leakage diagnostics)."""
    return make_pipeline(StandardScaler(), KNeighborsClassifier(1, algorithm="brute", n_jobs=-1))
