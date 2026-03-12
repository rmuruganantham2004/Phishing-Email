from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
import re
from src.data_loader import clean_text
from src.feature_engineering import extract_url_features
import uvicorn
import os

app = FastAPI()

# Mount static and templates
os.makedirs('static', exist_ok=True)
os.makedirs('templates', exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load models and vectorizer
try:
    nb_model = joblib.load('models/nb_model.pkl')
    rf_model = joblib.load('models/rf_model.pkl')
    svm_model = joblib.load('models/svm_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
except Exception as e:
    print(f"Error loading models: {e}. Please run src/model.py first.")

@app.get("/", response_class=HTMLResponse)
async def read_item(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "result": None})

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, email_text: str = Form(...)):
    # 1. Preprocess
    clean_msg = clean_text(email_text)
    
    # 2. Extract features
    tfidf_vec = vectorizer.transform([clean_msg])
    tfidf_df = pd.DataFrame(tfidf_vec.toarray(), columns=vectorizer.get_feature_names_out())
    
    url_feats = extract_url_features(email_text)
    url_df = pd.DataFrame([url_feats], columns=['url_count', 'keyword_count', 'has_at_symbol'])
    
    final_features = pd.concat([tfidf_df, url_df], axis=1)
    
    # 3. Predict
    nb_prob = nb_model.predict_proba(final_features)[0][1]
    rf_prob = rf_model.predict_proba(final_features)[0][1]
    svm_prob = svm_model.predict_proba(final_features)[0][1]
    
    # Average probability
    avg_prob = (nb_prob + rf_prob + svm_prob) / 3
    is_phishing = avg_prob > 0.5
    
    result = {
        "text": email_text,
        "is_phishing": is_phishing,
        "probability": round(avg_prob * 100, 2),
        "nb_prob": round(nb_prob * 100, 2),
        "rf_prob": round(rf_prob * 100, 2),
        "svm_prob": round(svm_prob * 100, 2),
        "features": {
            "url_count": url_feats[0],
            "keyword_count": url_feats[1],
            "has_at_symbol": bool(url_feats[2])
        }
    }
    
    return templates.TemplateResponse("index.html", {"request": request, "result": result})

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
