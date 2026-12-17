import re
import numpy as np

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    analyzer = SentimentIntensityAnalyzer()
except ImportError:
    # Offline fallback so the API remains runnable before optional dependencies install.
    class LocalSentimentAnalyzer:
        positive = {"excellent", "great", "good", "smooth", "fast", "amazing", "love", "perfect", "bright", "clear", "durable", "value", "best", "comfortable", "reliable"}
        negative = {"poor", "bad", "slow", "lag", "hot", "heating", "overheat", "drain", "issue", "problem", "worst", "broken", "weak", "disappointing"}
        negators = {"not", "never", "no", "isn't", "wasn't", "doesn't", "don't", "hardly"}
        boosters = {"very": 1.25, "really": 1.2, "extremely": 1.5, "slightly": .7}
        def polarity_scores(self, text):
            words = re.findall(r"[a-z']+", text.lower())
            score = 0.0
            for i, word in enumerate(words):
                value = 1.0 if word in self.positive else (-1.0 if word in self.negative else 0.0)
                if value:
                    if i and words[i-1] in self.negators:
                        value *= -1
                    elif i and words[i-1] in self.boosters:
                        value *= self.boosters[words[i-1]]
                    score += value
            compound = score / (abs(score) + 4.0) if score else 0.0
            return {"compound": compound}
    analyzer = LocalSentimentAnalyzer()

ASPECTS = {
    "Display": ["display", "screen", "resolution", "brightness", "amoled", "lcd"],
    "Performance": ["performance", "fast", "slow", "lag", "processor", "cpu", "speed"],
    "RAM": ["ram", "memory"],
    "Battery": ["battery", "backup", "charging", "drain", "charge"],
    "Heating": ["heat", "heating", "hot", "temperature", "overheat"],
    "Build quality": ["build", "quality", "design", "body", "durable"],
    "Storage": ["storage", "space", "ssd", "capacity"]
}

def analyze_reviews(reviews):
    rows, aspects = [], {k: [] for k in ASPECTS}
    for review in [str(x).strip() for x in reviews if str(x).strip()]:
        score = float(analyzer.polarity_scores(review)["compound"])
        label = "Positive" if score >= .05 else ("Negative" if score <= -.05 else "Neutral")
        rows.append({"review": review, "sentiment": label, "sentiment_score": round(score, 4)})
        low = review.lower()
        for aspect, terms in ASPECTS.items():
            if any(re.search(r"\b" + re.escape(t) + r"\b", low) for t in terms):
                aspects[aspect].append(score)
    counts = {k: sum(r["sentiment"] == k for r in rows) for k in ["Positive", "Neutral", "Negative"]}
    feature_rows = []
    for name, vals in aspects.items():
        if vals:
            avg = float(np.mean(vals))
            feature_rows.append({"feature": name, "mentions": len(vals), "sentiment_score": round(avg, 4),
                "sentiment": "Positive" if avg >= .05 else ("Negative" if avg <= -.05 else "Neutral")})
    overall = float(np.mean([r["sentiment_score"] for r in rows])) if rows else 0.0
    return {"review_count": len(rows), "overall_sentiment": round(overall, 4),
            "sentiment_distribution": counts, "reviews": rows, "feature_sentiment": feature_rows}

def review_features(reviews):
    a = analyze_reviews(reviews) if reviews else None
    if not a: return [0., 0., 0., 0.]
    n = max(a["review_count"], 1)
    d = a["sentiment_distribution"]
    return [a["overall_sentiment"], d["Positive"]/n, d["Negative"]/n, min(n,100)/100]
