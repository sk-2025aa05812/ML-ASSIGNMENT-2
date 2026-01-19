"""
Logistic Regression Classifier
Part of ML Classification Assignment
"""

from sklearn.linear_model import LogisticRegression
import pickle

def train_logistic_regression(X_train, y_train, random_state=42):
    """
    Train Logistic Regression classifier
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    clf : LogisticRegression
        Trained classifier
    """
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train, y_train)
    return clf

def save_model(clf, filepath='logistic_regression_model.pkl'):
    """Save trained model to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='logistic_regression_model.pkl'):
    """Load trained model from file"""
    with open(filepath, 'rb') as f:
        clf = pickle.load(f)
    return clf

if __name__ == "__main__":
    print("Logistic Regression Classifier Module")
