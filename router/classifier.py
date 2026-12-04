"""TicketClassifier: text cleaning, TF-IDF features and a LinearSVC (shared classifier interface)."""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

class TicketClassifier:
    def __init__(self, C=4.0, seed=42):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.9,
            sublinear_tf=True,
        )
        self.model = LinearSVC(C=C, class_weight="balanced", random_state=seed)

    @staticmethod
    def clean_text(text):
        """Clean one raw ticket body: placeholders, JSON bodies, HTML tags, then spacing."""
        if not isinstance(text, str):  # missing body output empty text
            return ""
        text = TicketClassifier.replace_bracketed(text)
        text = TicketClassifier.remove_json(text)
        text = TicketClassifier.remove_html_tags(text)
        text = TicketClassifier.rectify_spacing(text)
        return text
    
    @staticmethod
    def replace_bracketed(text):
        BRACKETED = [
            ("<tel_num>", "PHONE"), ("[tel_num]", "PHONE"), ("[Phone Number]", "PHONE"), ("[Tel Number]", "PHONE"),
            ("<acc_num>", "ACCOUNT"), ("[acc_num]", "ACCOUNT"), ("[Account Number]", "ACCOUNT"),
            ("<ref_num>", "REF"), ("[Ref_Num]", "REF"), ("[Ref Number]", "REF"), ("[ref_num]", "REF"),
            ("<email>", "EMAIL"),
            ("<website_url>", "URL"),
            ("<name>", "NAME"), ("<user>", "NAME"), ("[Your Name]", "NAME"), ("[Name]", "NAME"),
            ("[name]", "NAME"), ("[Customer Name]", "NAME"),
        ]
        for literal, token in BRACKETED:
            text = text.replace(literal, f" [{token}] ").replace("[NAME]", "NAME")
        return text
    
    
    @staticmethod
    def remove_json(text):
        if text.startswith("{"):
            full_text = []
            for i in text.split(","):
                extract = i.split(":")[-1].replace("}", "").replace("{", "").replace("\"", "").replace(".", "").replace("]", "")
                if len(extract) > 1:
                    if (len(extract.split(" ")) <= 4) and (len(extract.split(" ")) > 2) and 'Defective' not in extract:
                        extract = extract + ","
                        full_text.append(extract)
                    else:
                        full_text.append(extract)
            s = ""
            for t in full_text:
                if "," in t:
                    s += t
                else:
                    s += t + "."
            text = s
            return text
        else:
            return text
    
    
    @staticmethod
    def remove_html_tags(text):
        if "<br" in text:
            text = text.replace("<br />", " ").replace("<br/>", " ").replace("<br>", " ").replace("<br", " ")
        return " ".join(" ".join(line.split()) for line in text.split(" ") if line.strip())
    
    
    @staticmethod
    def rectify_spacing(text):
        text = " ".join(text.split())
        for p in ".,;!?":
            text = text.replace(" " + p, p)  # remove spaces before punctuation
        out = ""
        for i, ch in enumerate(text):
            out += ch
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if (ch in ".!?" and nxt.isupper()) or (ch in ",;" and nxt.isalpha()):
                out += " "  # add a missing space after punctuation
        return out

    def _clean_all(self, bodies):
        return [self.clean_text(b) for b in bodies]

    def fit(self, bodies, labels):
        """Clean raw bodies, fit TF-IDF, fit LinearSVC."""
        X = self.vectorizer.fit_transform(self._clean_all(bodies))
        self.model.fit(X, list(labels))
        return self

    def predict(self, bodies):
        """One raw body -> {"label", "scores"}; a list of bodies -> list of those dicts."""
        single = isinstance(bodies, str)
        texts = [bodies] if single else list(bodies)
        X = self.vectorizer.transform(self._clean_all(texts))
        all_scores = self.model.decision_function(X)
        classes = [str(c) for c in self.model.classes_]
        results = []
        for row in all_scores:
            scores = {c: float(s) for c, s in zip(classes, row)}
            label = max(classes, key=scores.get)  # highest score; first class wins a tie
            results.append({"label": label, "scores": scores})
        return results[0] if single else results

    def save(self, path):
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model}, path)

    @classmethod
    def load(cls, path):
        saved = joblib.load(path)
        clf = cls()
        clf.vectorizer = saved["vectorizer"]
        clf.model = saved["model"]
        return clf
