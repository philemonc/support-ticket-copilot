"""TicketClassifier + a nearest-neighbour vote blended into the SVM scores.

One change versus the baseline SVM, targeting tickets where a close rewrite in the training set carries
the true label but the SVM overrides it. Cleaning, TF-IDF settings and LinearSVC settings are unchanged.

  score_c(x) = svm_c(x) + ALPHA * vote_c(x)
  vote_c(x)  = sum_{j in top-K training tickets} sim_j**POWER * [y_j == c] / sum_j sim_j**POWER

sim = cosine similarity in the same fitted TF-IDF space (rows are L2-normalised). Raising sim to
POWER makes near-paraphrases dominate the vote. K, POWER, ALPHA were chosen by 5-fold CV on the
training split only, before the validation set was scored.
"""
import joblib
import numpy as np
from classifier import TicketClassifier


class TicketClassifierKNN(TicketClassifier):
    K, POWER, ALPHA = 30, 4, 5.0

    def __init__(self, C=4.0, seed=42, k=K, power=POWER, alpha=ALPHA):
        super().__init__(C=C, seed=seed)
        self.k, self.power, self.alpha = k, power, alpha
        self.X_train = None
        self.y_train = None

    def fit(self, bodies, labels):
        X = self.vectorizer.fit_transform(self._clean_all(bodies))
        self.model.fit(X, list(labels))
        self.X_train = X.tocsr()                       # training memory for the neighbour vote
        self.y_train = np.asarray([str(l) for l in labels], dtype=object)
        return self

    def _vote(self, X):
        classes = [str(c) for c in self.model.classes_]
        votes = np.zeros((X.shape[0], len(classes)))
        cidx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([cidx[l] for l in self.y_train])
        for start in range(0, X.shape[0], 1000):       # batch to bound memory
            S = (X[start:start + 1000] @ self.X_train.T).toarray()
            top = np.argsort(-S, axis=1, kind="stable")[:, :self.k]
            w = np.clip(np.take_along_axis(S, top, 1), 0, None) ** self.power
            lab = y_idx[top]
            for i in range(len(classes)):
                votes[start:start + 1000, i] = (w * (lab == i)).sum(1)
            votes[start:start + 1000] /= w.sum(1, keepdims=True) + 1e-12
        return votes

    def predict(self, bodies):
        """One raw body -> {"label", "scores"}; a list of bodies -> list of those dicts."""
        single = isinstance(bodies, str)
        texts = [bodies] if single else list(bodies)
        X = self.vectorizer.transform(self._clean_all(texts))
        all_scores = self.model.decision_function(X) + self.alpha * self._vote(X)
        classes = [str(c) for c in self.model.classes_]
        results = []
        for row in all_scores:
            scores = {c: float(s) for c, s in zip(classes, row)}
            label = max(classes, key=scores.get)        # highest score; first class wins a tie
            results.append({"label": label, "scores": scores})
        return results[0] if single else results

    def save(self, path):
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model, "X_train": self.X_train,
                     "y_train": self.y_train, "k": self.k, "power": self.power, "alpha": self.alpha}, path)

    @classmethod
    def load(cls, path):
        s = joblib.load(path)
        clf = cls(k=s["k"], power=s["power"], alpha=s["alpha"])
        clf.vectorizer, clf.model = s["vectorizer"], s["model"]
        clf.X_train, clf.y_train = s["X_train"], s["y_train"]
        return clf
