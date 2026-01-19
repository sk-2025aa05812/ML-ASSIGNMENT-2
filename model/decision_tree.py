"""
Decision Tree Classifier
Part of ML Classification Assignment
"""

from sklearn.tree import DecisionTreeClassifier
import pickle

def train_decision_tree(X_train, y_train, random_state=42):
    """
    Train Decision Tree classifier
    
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
    clf : DecisionTreeClassifier
        Trained classifier
    """
    clf = DecisionTreeClassifier(random_state=random_state)
    clf.fit(X_train, y_train)
    return clf

def save_model(clf, filepath='decision_tree_model.pkl'):
    """Save trained model to file"""
    with open(filepath, 'wb') as f:
        pickle.dump(clf, f)
    print(f"Model saved to {filepath}")

def load_model(filepath='decision_tree_model.pkl'):
    """Load trained model from file"""
    with open(filepath, 'rb') as f:
        clf = pickle.load(f)
    return clf

if __name__ == "__main__":
    print("Decision Tree Classifier Module")
