"""
Random Forest Classifier (Ensemble)
Part of ML Classification Assignment
"""

from sklearn.ensemble import RandomForestClassifier
import pickle

def train_random_forest(X_train, y_train, n_estimators=100, random_state=42):
    """
    Train Random Forest classifier
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    n_estimators : int
        Number of trees (default: 100)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    clf : RandomForestClassifier
        Trained classifier
    """
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf

def save_model(clf, filepath='random_forest_model.pkl'):
    """Save trained model to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='random_forest_model.pkl'):
    """Load trained model from file"""
    with open(filepath, 'rb') as f:
        clf = pickle.load(f)
    return clf

if __name__ == "__main__":
    print("Random Forest Classifier Module")
