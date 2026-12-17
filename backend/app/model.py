import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import VotingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from .analytics import review_features

SPEC = ["price","ram_gb","storage_gb","cpu_score","display_inches","battery_mah"]
FEATURES = SPEC + ["review_sentiment","positive_ratio","negative_ratio","review_volume"]
DEFAULTS = {"price":30000,"ram_gb":8,"storage_gb":256,"cpu_score":50,"display_inches":6.5,"battery_mah":4500}

class ProductModel:
    def __init__(self):
        self.model = None
        self.metrics = {}
        self.source = "Generated demonstration dataset"
        self.sample_count = 0
        self._importance_x = None
        self._importance_y = None
        self.model_path = Path(__file__).resolve().parent.parent / "product_model.joblib"
        if not self._load():
            self._demo()

    def _load(self):
        if not self.model_path.exists():
            return False
        try:
            payload = joblib.load(self.model_path)
            self.model = payload["model"]
            self.metrics = payload["metrics"]
            self.source = payload["source"]
            self.sample_count = payload["sample_count"]
            self._importance_x = payload["importance_x"]
            self._importance_y = payload["importance_y"]
            return True
        except Exception:
            return False

    def _save(self):
        joblib.dump({
            "model": self.model,
            "metrics": self.metrics,
            "source": self.source,
            "sample_count": self.sample_count,
            "importance_x": self._importance_x,
            "importance_y": self._importance_y,
        }, self.model_path)

    def _demo(self):
        rng = np.random.default_rng(23); n = 650
        x = pd.DataFrame({
            "price":rng.uniform(5000,150000,n), "ram_gb":rng.choice([2,4,6,8,12,16,32],n),
            "storage_gb":rng.choice([64,128,256,512,1024],n), "cpu_score":rng.uniform(10,100,n),
            "display_inches":rng.uniform(5.5,17.3,n), "battery_mah":rng.uniform(2500,7000,n),
            "review_sentiment":rng.uniform(-.5,.8,n), "positive_ratio":rng.uniform(.1,.95,n),
            "negative_ratio":rng.uniform(.02,.6,n), "review_volume":rng.uniform(0,1,n)})
        y = np.clip(1.8 + .55*(x.ram_gb/16).clip(0,1) + .35*(x.storage_gb/1024).clip(0,1)
            + .55*x.cpu_score/100 + .25*x.battery_mah/7000 + .25*x.display_inches/17.3
            + .7*x.review_sentiment + .35*x.positive_ratio - .35*x.negative_ratio
            + rng.normal(0,.28,n), 1, 5)
        self._fit(x, y, self.source)

    def _fit(self, x, y, source):
        x = x[FEATURES].astype(float)
        xt, xv, yt, yv = train_test_split(x, np.asarray(y,dtype=float), test_size=.2, random_state=42)
        # Deep feedforward neural network (DFFNN) ensemble with scaled inputs.
        self.model = VotingRegressor([
            ("dffnn_a", make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(128,64,32), activation="relu", solver="adam",
                alpha=0.001, learning_rate_init=0.001, max_iter=700,
                early_stopping=True, random_state=42))),
            ("dffnn_b", make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(128,64,32), activation="relu", solver="adam",
                alpha=0.001, learning_rate_init=0.0008, max_iter=700,
                early_stopping=True, random_state=17)))
        ])
        self.model.fit(xt,yt)
        self._importance_x, self._importance_y = xv.copy(), np.asarray(yv, dtype=float).copy()
        p = np.clip(self.model.predict(xv),1,5)
        self.metrics = {"accuracy":round(float(np.mean(np.abs(p-yv)<=.5)*100),2),
            "mae":round(float(mean_absolute_error(yv,p)),4),
            "rmse":round(float(np.sqrt(mean_squared_error(yv,p))),4),
            "r2":round(float(r2_score(yv,p)),4),"test_samples":len(yv)}
        self.source, self.sample_count = source, len(x)
        self._save()

    def train_csv(self, df):
        df = df.copy()
        aliases = {"ram":"ram_gb","storage":"storage_gb","cpu":"cpu_score","display":"display_inches","battery":"battery_mah"}
        df.rename(columns={k:v for k,v in aliases.items() if k in df and v not in df},inplace=True)
        if "rating" not in df: raise ValueError("CSV requires a rating column.")
        for c in SPEC:
            if c not in df: df[c] = DEFAULTS[c]
            df[c] = pd.to_numeric(df[c],errors="coerce")
        df["rating"] = pd.to_numeric(df["rating"],errors="coerce")
        df = df.dropna(subset=["rating"])
        df = df[df.rating.between(1,5)]
        if len(df)<20: raise ValueError("At least 20 valid rows with ratings from 1 to 5 are required.")
        if "reviews" in df or "review" in df:
            col = "reviews" if "reviews" in df else "review"
            feats = [review_features([v] if pd.notna(v) else []) for v in df[col]]
            extra = pd.DataFrame(feats,index=df.index,columns=FEATURES[6:])
        else: extra = pd.DataFrame(0.,index=df.index,columns=FEATURES[6:])
        x = pd.concat([df[SPEC],extra],axis=1).fillna(0)
        self._fit(x,df.rating,"User-uploaded CSV")
        return {"rows_used":len(df),"metrics":self.metrics,"model_source":self.source}

    def predict(self, specs, reviews=None):
        from .analytics import review_features
        row = {c:float(specs.get(c,DEFAULTS[c]) or 0) for c in SPEC}
        row.update(dict(zip(FEATURES[6:],review_features(reviews or []))))
        x = pd.DataFrame([row],columns=FEATURES)
        members = [float(np.clip(e.predict(x)[0],1,5)) for e in self.model.estimators_]
        rating = float(np.clip(self.model.predict(x)[0],1,5))
        confidence = float(np.clip(1-np.std(members)/2,.5,.99))
        return round(rating,2),round(confidence,3)

    def importance(self):
        # Evaluate permutation importance on held-out labelled data.
        if self._importance_x is None or self._importance_y is None:
            return []
        result = permutation_importance(
            self.model, self._importance_x, self._importance_y,
            n_repeats=5, random_state=7, scoring="neg_mean_absolute_error"
        )
        vals = np.maximum(result.importances_mean, 0)
        total = float(vals.sum())
        if total <= 0:
            vals = np.abs(result.importances_mean)
            total = float(vals.sum()) or 1.0
        return [
            {"feature": k.replace("_", " ").title(), "importance": round(float(v / total), 4)}
            for k, v in sorted(zip(FEATURES, vals), key=lambda z: z[1], reverse=True)
        ]
