"""
Naive Bayes Classifier (Gaussian)
Part of ML Classification Assignment
"""

from sklearn.naive_bayes import GaussianNB
import pickle

def train_naive_bayes(X_train, y_train):
    """
    Train Gaussian Naive Bayes classifier
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    
    Returns:
    --------
    clf : GaussianNB
        Trained classifier
    """
    clf = GaussianNB()
    clf.fit(X_train, y_train)
    return clf

def save_model(clf, filepath='naive_bayes_model.pkl'):
    """Save trained model to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='naive_bayes_model.pkl'):
    """Load trained model from file"""
    with open(filepath, 'rb') as f:
        clf = pickle.load(f)
    return clf

if __name__ == "__main__":
    print("Naive Bayes Classifier Module")
