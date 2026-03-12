import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
import os
from data_loader import load_and_preprocess
from feature_engineering import prepare_features

def train_and_evaluate():
    # 1. Load data
    df = load_and_preprocess()
    
    # 2. Extract features
    X = prepare_features(df, train=True)
    y = df['label']
    
    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Train Naive Bayes
    print("\nTraining Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    y_pred_nb = nb_model.predict(X_test)
    
    # 5. Train Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    
    # 5.5 Train SVM
    print("Training SVM...")
    svm_model = SVC(probability=True, random_state=42)
    svm_model.fit(X_train, y_train)
    y_pred_svm = svm_model.predict(X_test)
    
    # 6. Evaluate
    models = {
        "Naive Bayes": (y_test, y_pred_nb),
        "Random Forest": (y_test, y_pred_rf),
        "SVM": (y_test, y_pred_svm)
    }
    
    results = {}
    for name, (y_true, y_pred) in models.items():
        results[name] = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1 Score": f1_score(y_true, y_pred)
        }
        print(f"\n{name} Results:")
        print(classification_report(y_true, y_pred))
    
    # 7. Save the models
    os.makedirs('models', exist_ok=True)
    joblib.dump(nb_model, 'models/nb_model.pkl')
    joblib.dump(rf_model, 'models/rf_model.pkl')
    joblib.dump(svm_model, 'models/svm_model.pkl')
    print("\nSaved models to models/ directory.")
    
    return results

if __name__ == "__main__":
    train_and_evaluate()
