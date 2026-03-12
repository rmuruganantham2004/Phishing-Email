import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def extract_url_features(text):
    # Count URLs
    urls = re.findall(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', text)
    url_count = len(urls)
    
    # Suspicious keywords in text (often associated with phishing)
    suspicious_keywords = ['urgent', 'verify', 'account', 'security', 'suspended', 'login', 'winning', 'prize', 'bank', 'password']
    keyword_count = sum(1 for word in suspicious_keywords if word in text.lower())
    
    # Presence of @ symbol (sometimes used in phishing URLs)
    has_at_symbol = 1 if '@' in text else 0
    
    return [url_count, keyword_count, has_at_symbol]

def vectorize_text(df, train=True, vectorizer_path='models/tfidf_vectorizer.pkl'):
    if train:
        vectorizer = TfidfVectorizer(max_features=1000)
        tfidf_matrix = vectorizer.fit_transform(df['clean_text'])
        os.makedirs('models', exist_ok=True)
        joblib.dump(vectorizer, vectorizer_path)
    else:
        vectorizer = joblib.load(vectorizer_path)
        tfidf_matrix = vectorizer.transform(df['clean_text'])
    
    return tfidf_matrix, vectorizer

def prepare_features(df, train=True):
    # NLP Features (TF-IDF)
    tfidf_matrix, vectorizer = vectorize_text(df, train=train)
    tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=vectorizer.get_feature_names_out())
    
    # URL/Keyword Features
    url_features = df['text'].apply(extract_url_features).tolist()
    url_df = pd.DataFrame(url_features, columns=['url_count', 'keyword_count', 'has_at_symbol'])
    
    # Combine all features
    final_features = pd.concat([tfidf_df, url_df], axis=1)
    
    return final_features

if __name__ == "__main__":
    from data_loader import load_and_preprocess
    df = load_and_preprocess()
    features = prepare_features(df)
    print("Features shape:", features.shape)
    print("First few features:")
    print(features.head())
