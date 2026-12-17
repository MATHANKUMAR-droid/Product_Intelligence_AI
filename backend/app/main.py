from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from pathlib import Path
import pandas as pd, io, json
from .model import ProductModel
from .analytics import analyze_reviews

app = FastAPI(title="Product Intelligence AI",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5173"],
    allow_credentials=True,allow_methods=["*"],allow_headers=["*"])
db = Path(__file__).resolve().parent.parent/"product_intelligence.db"
engine = create_engine("sqlite:///"+str(db),connect_args={"check_same_thread":False})
model = ProductModel()

class Specs(BaseModel):
    name: str = "Unnamed product"
    price: float = Field(30000,ge=0)
    ram_gb: float = Field(8,ge=0)
    storage_gb: float = Field(256,ge=0)
    cpu_score: float = Field(50,ge=0)
    display_inches: float = Field(6.5,ge=0)
    battery_mah: float = Field(4500,ge=0)
class Reviews(BaseModel):
    name: str = "Unnamed product"
    reviews: list[str] = Field(min_length=1)
class Hybrid(Specs):
    reviews: list[str] = Field(default_factory=list)

with engine.begin() as c:
    c.execute(text("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, product_name TEXT, mode TEXT, predicted_rating REAL, confidence REAL, sentiment_score REAL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, details TEXT)"))

def save(name,mode,rating,conf,sentiment,details):
    with engine.begin() as c:
        c.execute(text("INSERT INTO predictions(product_name,mode,predicted_rating,confidence,sentiment_score,details) VALUES(:n,:m,:r,:c,:s,:d)"),
            {"n":name,"m":mode,"r":rating,"c":conf,"s":sentiment,"d":json.dumps(details)})

@app.get("/")
def root(): return {"message":"Product Intelligence AI","docs":"/docs"}
@app.get("/api/health")
def health(): return {"status":"ok","model_source":model.source}

@app.get("/api/dashboard")
def dashboard():
    with engine.connect() as c:
        rows = c.execute(text("SELECT product_name,mode,predicted_rating,confidence,sentiment_score,created_at FROM predictions ORDER BY id DESC LIMIT 100")).mappings().all()
    hist=[dict(x) for x in rows]
    return {"total_predictions":len(hist),"average_rating":round(sum(x["predicted_rating"] for x in hist)/len(hist),2) if hist else 0,
        "model_metrics":model.metrics,"model_source":model.source,"feature_importance":model.importance(),"history":hist}

@app.post("/api/predict/prelaunch")
def prelaunch(p:Specs):
    d=p.model_dump(); r,conf=model.predict(d)
    save(p.name,"Pre-launch",r,conf,0,d)
    return {"product_name":p.name,"predicted_rating":r,"confidence":conf,"sentiment_score":0,
        "model_type":"Specification-based","status":"Success","model_source":model.source}

@app.post("/api/analyze/postlaunch")
def postlaunch(p:Reviews):
    a=analyze_reviews(p.reviews); r,conf=model.predict({},p.reviews)
    save(p.name,"Post-launch analysis",r,conf,a["overall_sentiment"],a)
    return {**a,"product_name":p.name,"predicted_rating":r,"confidence":conf,"model_type":"Review analysis","status":"Success"}

@app.post("/api/predict/hybrid")
def hybrid(p:Hybrid):
    d=p.model_dump(); reviews=d.pop("reviews")
    a=analyze_reviews(reviews) if reviews else {"overall_sentiment":0,"sentiment_distribution":{"Positive":0,"Neutral":0,"Negative":0},"feature_sentiment":[],"review_count":0,"reviews":[]}
    r,conf=model.predict(d,reviews)
    save(p.name,"Hybrid",r,conf,a["overall_sentiment"],a)
    return {"product_name":p.name,"predicted_rating":r,"confidence":conf,"sentiment_score":a["overall_sentiment"],
        "model_type":"Hybrid","sentiment_analysis":a,"status":"Success","model_source":model.source}

@app.get("/api/history")
def history():
    with engine.connect() as c: return [dict(x) for x in c.execute(text("SELECT * FROM predictions ORDER BY id DESC LIMIT 100")).mappings().all()]

@app.get("/api/insights")
def insights():
    with engine.connect() as c:
        row = c.execute(text("SELECT product_name, mode, created_at, details FROM predictions WHERE mode IN ('Post-launch analysis','Hybrid') ORDER BY id DESC LIMIT 1")).mappings().first()
    if not row:
        return {"available": False, "message": "Run a post-launch or hybrid analysis to view feature insights."}
    try:
        details = json.loads(row["details"] or "{}")
    except (TypeError, json.JSONDecodeError):
        details = {}
    return {"available": True, "product_name": row["product_name"], "mode": row["mode"],
            "created_at": str(row["created_at"]), **details}

@app.post("/api/model/train")
async def train(file:UploadFile=File(...)):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Upload a CSV file.")
    try: return model.train_csv(pd.read_csv(io.BytesIO(await file.read())))
    except Exception as e: raise HTTPException(400,str(e))

@app.get("/api/model/metrics")
def metrics(): return {"metrics":model.metrics,"model_source":model.source,"training_samples":model.sample_count,"feature_importance":model.importance()}
