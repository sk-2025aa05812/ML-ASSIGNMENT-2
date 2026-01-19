# ML Classification Assignment

A comprehensive machine learning project implementing 6 classifiers on the Adult Income dataset from UCI.

## Project Overview

This project demonstrates the complete ML pipeline:
- **Dataset**: Adult Income Classification (32,561 instances, 14 features)
- **Task**: Binary classification (income ≤$50K or >$50K)
- **Models**: 6 classifiers with comparative analysis
- **Metrics**: Accuracy, AUC, Precision, Recall, F1 Score, MCC

## Project Structure

```
project-folder/
├── app.py                          # Streamlit interactive dashboard
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── dataset_setup.py                # Stage 1: Data loading & preprocessing
├── stage2_classifier_evaluation.py # Stage 2: Model training & evaluation
├── Model_Performance_Observations.txt # Analysis and observations
├── adult_dataset.csv               # Dataset file
├── classifier_results.csv          # Results comparison table
└── model/                          # Saved model files
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    ├── random_forest.pkl
    └── xgboost.pkl
```

## Features

### Stage 1: Data Preprocessing
- Load Adult Income dataset (UCI ML Repository)
- Handle missing values (mean for numeric, mode for categorical)
- Encode categorical variables using LabelEncoder
- Split into training (80%) and testing (20%) sets

### Stage 2: Model Implementation
Implements 6 classifiers with 6 evaluation metrics:

1. **Logistic Regression** - Linear baseline model
2. **Decision Tree** - Non-linear single model
3. K-Nearest Neighbor (KNN) - Instance-based learning
4. **Naive Bayes** - Probabilistic classifier
5. **Random Forest** - Ensemble method
6. **XGBoost** - Gradient boosting ensemble

Evaluation Metrics:
- Accuracy
- AUC Score
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

### Stage 3: Interactive Dashboard
Streamlit web app for:
- Model comparison visualization
- Performance metrics display
- Interactive predictions
- Feature importance analysis

## Results Summary

| Model | Accuracy | AUC | F1 Score | MCC |
|-------|----------|-----|----------|-----|
| XGBoost | **0.8762** | **0.9286** | **0.7266** | **0.6492** |
| Random Forest | 0.8594 | 0.9110 | 0.6859 | 0.5988 |
| Decision Tree | 0.8130 | 0.7542 | 0.6227 | 0.4989 |
| Naive Bayes | 0.7998 | 0.8401 | 0.4330 | 0.3659 |
| Logistic Regression | 0.7926 | 0.7473 | 0.4179 | 0.3411 |
| KNN | 0.7829 | 0.6780 | 0.4257 | 0.3222 |

**Best Model**: XGBoost with 87.62% accuracy and 0.9286 AUC score

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/ml-classification-assignment.git
cd ml-classification-assignment
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run data preprocessing:
```bash
python dataset_setup.py
```

4. Train models and evaluate:
```bash
python stage2_classifier_evaluation.py
```

5. Launch interactive dashboard:
```bash
streamlit run app.py
```

## Key Findings

- **Ensemble methods outperform single models** by 5-10% in accuracy
- **XGBoost is optimal** for this classification task
- **Class imbalance** (75-25 split) affects recall on minority class
- **KNN struggles** with high dimensionality (14 features)
- **Non-linear models** capture feature interactions better than linear models

## Performance Observations

See [Model_Performance_Observations.txt](Model_Performance_Observations.txt) for detailed analysis of each model.

## Author

Subha (GitHub ID: sk-2025aa05812)

## License

MIT License

## References

- Dataset: [UCI Machine Learning Repository - Adult Dataset](https://archive.ics.uci.edu/ml/datasets/adult)
- scikit-learn Documentation: https://scikit-learn.org/
- XGBoost Documentation: https://xgboost.readthedocs.io/
