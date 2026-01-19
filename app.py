"""
ML Assignment Stage 3: Interactive Streamlit Dashboard
Visualize and compare classifier performance
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import warnings
import os
warnings.filterwarnings('ignore')

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="ML Classifier Comparison",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# SIDEBAR NAVIGATION
# ==============================================================================
st.sidebar.title("🤖 ML Classifier Dashboard")
page = st.sidebar.radio("Navigation", ["📊 Overview", "📈 Results", "🔍 Model Comparison", "📝 Observations"])

# ==============================================================================
# LOAD DATA AND RESULTS
# ==============================================================================
@st.cache_data
def load_data():
    """Load preprocessed results"""
    # Get the directory of the current script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, 'classifier_results.csv')
    results = pd.read_csv(csv_path, index_col=0)
    return results

results_df = load_data()

# ==============================================================================
# PAGE 1: OVERVIEW
# ==============================================================================
if page == "📊 Overview":
    st.title("🤖 ML Classifier Comparison Dashboard")
    st.markdown("---")
    
    st.markdown("""
    ## Project Overview
    
    This dashboard presents a comprehensive comparison of 6 machine learning classifiers
    on the **Adult Income Classification** dataset from UCI.
    
    ### Dataset Information
    - **Source**: UCI Machine Learning Repository
    - **Task**: Binary Classification (income ≤$50K or >$50K)
    - **Instances**: 32,561
    - **Features**: 14
    - **Train/Test Split**: 80/20
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Instances", "32,561")
    with col2:
        st.metric("Total Features", "14")
    with col3:
        st.metric("Train Set", "26,048")
    with col4:
        st.metric("Test Set", "6,513")
    
    st.markdown("---")
    
    st.markdown("""
    ### Models Implemented
    1. **Logistic Regression** - Linear baseline
    2. **Decision Tree** - Single non-linear model
    3. **KNN** - Instance-based learning
    4. **Naive Bayes** - Probabilistic classifier
    5. **Random Forest** - Ensemble method
    6. **XGBoost** - Gradient boosting ensemble
    """)
    
    st.markdown("""
    ### Evaluation Metrics
    - **Accuracy**: Overall correctness of predictions
    - **AUC Score**: Area Under ROC Curve (class separation ability)
    - **Precision**: Accuracy of positive predictions
    - **Recall**: Coverage of actual positive cases
    - **F1 Score**: Harmonic mean of precision and recall
    - **MCC**: Matthews Correlation Coefficient (correlation measure)
    """)

# ==============================================================================
# PAGE 2: RESULTS
# ==============================================================================
elif page == "📈 Results":
    st.title("📈 Classifier Performance Results")
    st.markdown("---")
    
    # Display results table
    st.subheader("Performance Metrics Comparison")
    st.dataframe(results_df.style.highlight_max(axis=0, color='lightgreen'), use_container_width=True)
    
    # Summary statistics
    st.subheader("Summary Statistics")
    st.dataframe(results_df.describe().round(4).style.highlight_max(color='lightblue'), use_container_width=True)
    
    # Download results
    csv = results_df.to_csv()
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name="classifier_results.csv",
        mime="text/csv"
    )

# ==============================================================================
# PAGE 3: MODEL COMPARISON
# ==============================================================================
elif page == "🔍 Model Comparison":
    st.title("🔍 Detailed Model Comparison")
    st.markdown("---")
    
    # Select metric to compare
    metric = st.selectbox(
        "Select Metric to Visualize",
        ["Accuracy", "AUC Score", "Precision", "Recall", "F1 Score", "MCC Score"]
    )
    
    # Create comparison chart
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"{metric} by Model")
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#1f77b4' if x != results_df[metric].max() else '#2ca02c' for x in results_df[metric]]
        results_df[metric].sort_values().plot(kind='barh', ax=ax, color=colors)
        ax.set_xlabel(metric, fontsize=12)
        ax.set_ylabel("Model", fontsize=12)
        ax.set_title(f"{metric} Comparison", fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader(f"Top Models by {metric}")
        top_3 = results_df[metric].nlargest(3)
        for idx, (model, value) in enumerate(top_3.items(), 1):
            medal = "🥇" if idx == 1 else "🥈" if idx == 2 else "🥉"
            st.metric(f"{medal} {idx}. {model}", f"{value:.4f}")
    
    st.markdown("---")
    
    # Multi-metric radar chart
    st.subheader("Performance Profiles (All Metrics)")
    
    # Normalize data for radar chart
    normalized_df = (results_df - results_df.min()) / (results_df.max() - results_df.min())
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), subplot_kw=dict(projection='polar'))
    axes = axes.flatten()
    metrics = results_df.columns
    
    for idx, model in enumerate(results_df.index):
        ax = axes[idx]
        values = normalized_df.loc[model].values.tolist()
        values += values[:1]  # Close the circle
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model)
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, size=8)
        ax.set_ylim(0, 1)
        ax.set_title(model, fontsize=12, fontweight='bold', pad=20)
        ax.grid(True)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    st.markdown("---")
    
    # Heatmap of all metrics
    st.subheader("Performance Heatmap")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(results_df, annot=True, fmt='.4f', cmap='RdYlGn', cbar_kws={'label': 'Score'}, ax=ax)
    ax.set_title("Classifier Performance Heatmap", fontsize=14, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)

# ==============================================================================
# PAGE 4: OBSERVATIONS
# ==============================================================================
elif page == "📝 Observations":
    st.title("📝 Model Performance Observations")
    st.markdown("---")
    
    observations = {
        "Logistic Regression": """
        **Accuracy**: 0.7926 | **AUC**: 0.7473 | **F1**: 0.4179
        
        - Moderate accuracy (79.26%) as a linear baseline
        - **Poor recall** (30.93%) - misses many high earners
        - High precision (64.41%) but incomplete predictions
        - Linear assumptions too simplistic for complex patterns
        - Limited predictive power for non-linear relationships
        """,
        
        "Decision Tree": """
        **Accuracy**: 0.8130 | **AUC**: 0.7542 | **F1**: 0.6227
        
        - **Balanced performance** with good recall (64.09%)
        - Captures non-linear decision boundaries naturally
        - Risk of overfitting on training data (high variance)
        - Can capture feature interactions effectively
        - Significant improvement over Logistic Regression
        """,
        
        "KNN": """
        **Accuracy**: 0.7829 | **AUC**: 0.6780 | **F1**: 0.4257
        
        - **Worst performer** among all models (lowest AUC)
        - Extremely low recall (33.42%)
        - Struggles with **curse of dimensionality** (14 features)
        - Sensitive to feature scaling and k=5 selection
        - Not suitable for this high-dimensional dataset
        """,
        
        "Naive Bayes": """
        **Accuracy**: 0.7998 | **AUC**: 0.8401 | **F1**: 0.4330
        
        - **Excellent AUC** (0.8401) - best discrimination among weak performers
        - High precision (68.03%) but very low recall (31.76%)
        - Assumes feature independence (unrealistic for income data)
        - Very fast training with minimal memory requirements
        - Better for probability estimation than hard predictions
        """,
        
        "Random Forest": """
        **Accuracy**: 0.8594 | **AUC**: 0.9110 | **F1**: 0.6859
        
        - **Strong ensemble performance** across all metrics
        - Excellent AUC (0.9110) showing superior discrimination
        - Good balance: Precision (74.18%) and Recall (63.78%)
        - Reduces overfitting compared to single Decision Trees
        - Feature importance analysis reveals key predictors
        - ~86% accuracy with good generalization
        """,
        
        "XGBoost": """
        **Accuracy**: 0.8762 | **AUC**: 0.9286 | **F1**: 0.7266
        
        - 🏆 **BEST OVERALL PERFORMER** on all metrics
        - **Highest accuracy** (87.62%) and AUC (0.9286)
        - **Excellent balance**: Precision (77.61%) and Recall (68.30%)
        - Gradient boosting corrects mistakes incrementally
        - Handles feature interactions better than Random Forest
        - Most reliable for production deployment
        - 10.5% more accurate than Logistic Regression
        """
    }
    
    # Tabs for each model
    tabs = st.tabs(list(observations.keys()))
    for tab, (model, text) in zip(tabs, observations.items()):
        with tab:
            st.markdown(text)
    
    st.markdown("---")
    
    # Summary insights
    st.subheader("🎯 Key Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### What Works Well ✅
        - Ensemble methods beat individual models by 5-10%
        - Non-linear models outperform linear models
        - Gradient boosting (XGBoost) is superior
        - Feature interactions are important
        - High-capacity models needed for this dataset
        """)
    
    with col2:
        st.markdown("""
        ### What Doesn't Work ❌
        - KNN struggles with 14 dimensions
        - Linear models underfit the data
        - Naive Bayes independence assumption violated
        - Single trees prone to overfitting
        - Logistic Regression only ~80% accuracy
        """)
    
    st.markdown("---")
    
    st.subheader("💡 Recommendations")
    st.markdown("""
    1. **Deploy XGBoost** for production use (best performance)
    2. **Use Random Forest** as backup model (similar results, easier tuning)
    3. **Ensemble both models** for even better robustness
    4. **Hyperparameter tune XGBoost** for marginal improvements
    5. **Avoid KNN** for high-dimensional datasets
    6. **Apply class weights** if recall needs to be improved
    7. **Use SHAP values** for model interpretability
    8. **Consider feature selection** to reduce dimensionality
    """)

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray; padding: 20px;">
    <p>ML Classification Assignment | Adult Income Dataset | UCI Machine Learning Repository</p>
    <p>Dashboard created with Streamlit | Models trained with scikit-learn & XGBoost</p>
</div>
""", unsafe_allow_html=True)
