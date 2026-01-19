"""
XGBoost Classifier (Gradient Boosting Ensemble)
Part of ML Classification Assignment
"""

import xgboost as xgb
import pickle

def train_xgboost(X_train, y_train, n_estimators=100, random_state=42):
    """
    Train XGBoost classifier
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    n_estimators : int
        Number of boosting rounds (default: 100)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    clf : XGBClassifier
        Trained classifier
    """
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        use_label_encoder=False,
        eval_metric='logloss',
        verbosity=0
    )
    clf.fit(X_train, y_train)
    return clf

def save_model(clf, filepath='xgboost_model.pkl'):
    """Save trained model to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='xgboost_model.pkl'):
    """Load trained model from file"""
    with open(filepath, 'rb') as f:
        clf = pickle.load(f)
    return clf

if __name__ == "__main__":
    print("XGBoost Classifier Module")
