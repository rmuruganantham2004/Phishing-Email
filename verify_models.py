import joblib
import pandas as pd
from src.data_loader import clean_text
from src.feature_engineering import extract_url_features
import os

def test_prediction(email_text):
    print(f"\nTesting Email: {email_text[:50]}...")
    
    # Load components
    nb_model = joblib.load('models/nb_model.pkl')
    rf_model = joblib.load('models/rf_model.pkl')
    svm_model = joblib.load('models/svm_model.pkl')
    vectorizer = joblib.load('models/tfidf_vectorizer.pkl')
    
    # Preprocess
    clean_msg = clean_text(email_text)
    tfidf_vec = vectorizer.transform([clean_msg])
    tfidf_df = pd.DataFrame(tfidf_vec.toarray(), columns=vectorizer.get_feature_names_out())
    
    url_feats = extract_url_features(email_text)
    url_df = pd.DataFrame([url_feats], columns=['url_count', 'keyword_count', 'has_at_symbol'])
    
    final_features = pd.concat([tfidf_df, url_df], axis=1)
    
    # Predict
    nb_prob = nb_model.predict_proba(final_features)[0][1]
    rf_prob = rf_model.predict_proba(final_features)[0][1]
    svm_prob = svm_model.predict_proba(final_features)[0][1]
    
    avg_prob = (nb_prob + rf_prob + svm_prob) / 3
    
    print(f"Naive Bayes Prob: {nb_prob:.2%}")
    print(f"Random Forest Prob: {rf_prob:.2%}")
    print(f"SVM Prob: {svm_prob:.2%}")
    print(f"Average Prob: {avg_prob:.2%}")
    print(f"Result: {'PHISHING' if avg_prob > 0.5 else 'SAFE'}")

if __name__ == "__main__":
    phishing_email = "URGENT: Your bank account is locked. Click here to verify: http://secure-bank-verify.com"
    safe_email = "Hey, are we still on for the meeting tomorrow? Let me know."
    professional_email = "Subject: Project Review for Marketing Campaign. Hi Team, please review the attached proposal for the upcoming marketing campaign and provide your feedback by end of day. Thanks!"
    
    test_prediction(phishing_email)
    test_prediction(safe_email)
    test_prediction(professional_email)
