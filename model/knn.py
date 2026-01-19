"""
K-Nearest Neighbors Classifier
Part of ML Classification Assignment
"""

from sklearn.neighbors import KNeighborsClassifier
import pickle

def train_knn(X_train, y_train, n_neighbors=5):
    """
    Train K-Nearest Neighbors classifier
    
    Parameters:
    -----------
    X_train : array-like
        Training features
    y_train : array-like
        Training target
    n_neighbors : int
        Number of neighbors to use (default: 5)
    
    Returns:
    --------
    clf : KNeighborsClassifier
        Trained classifier
    """
    clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    clf.fit(X_train, y_train)
    return clf

def save_model(clf, filepath='knn_model.pkl'):
    """Save trained model to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='knn_model.pkl'):
    """Load trained model from file"""
    with open(filepath, 'rb') as f:
        clf = pickle.load(f)
    return clf

if __name__ == "__main__":
    print("K-Nearest Neighbors Classifier Module")
