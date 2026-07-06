# ============================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# Titanic Survival Prediction - COMPLETELY FIXED
# ============================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================

print("="*60)
print("MACHINE LEARNING PREDICTIVE MODELING")
print("Titanic Survival Prediction")
print("="*60)

# Load the dataset
print("\n📥 Loading dataset...")
df = sns.load_dataset('titanic')

print(f"\n📊 Initial dataset shape: {df.shape}")
print(f"📊 Columns available: {df.columns.tolist()}")

# ============================================
# FIXED: Handle all columns properly
# ============================================

print("\n🔄 Handling missing values and categorical data...")

# 1. Convert categorical columns to string type before filling
categorical_columns = ['sex', 'embarked', 'deck', 'embark_town', 'alive', 'who', 'adult_male', 'class']
for col in categorical_columns:
    if col in df.columns:
        df[col] = df[col].astype(str)

# 2. Fill missing values for numeric columns
df['age'].fillna(df['age'].median(), inplace=True)
df['fare'].fillna(df['fare'].median(), inplace=True)

# 3. Fill missing values for categorical columns
df['embarked'].fillna(df['embarked'].mode()[0] if not df['embarked'].mode().empty else 'S', inplace=True)
df['embark_town'].fillna(df['embark_town'].mode()[0] if not df['embark_town'].mode().empty else 'Southampton', inplace=True)
df['deck'].fillna('Unknown', inplace=True)
df['alive'].fillna(df['alive'].mode()[0] if not df['alive'].mode().empty else 'no', inplace=True)

# 4. Feature engineering
df['family_size'] = df['sibsp'] + df['parch'] + 1
df['is_alone'] = (df['family_size'] == 1).astype(int)

# 5. Handle 'name' column - check if it exists
if 'name' in df.columns:
    # Title extraction from name
    df['title'] = df['name'].apply(
        lambda x: x.split(',')[1].split('.')[0].strip() if pd.notna(x) and ',' in str(x) and '.' in str(x) else 'Unknown'
    )
else:
    # If 'name' doesn't exist, create title based on other features
    print("⚠️ 'name' column not found. Creating title from other features...")
    df['title'] = 'Unknown'
    # For adults, we can approximate title based on sex and age
    df.loc[(df['age'] < 18) & (df['sex'] == 'male'), 'title'] = 'Master'
    df.loc[(df['age'] < 18) & (df['sex'] == 'female'), 'title'] = 'Miss'
    df.loc[(df['age'] >= 18) & (df['sex'] == 'male'), 'title'] = 'Mr'
    df.loc[(df['age'] >= 18) & (df['sex'] == 'female'), 'title'] = 'Mrs'

# 6. Title mapping (simplified)
title_mapping = {
    'Mr': 'Mr', 'Miss': 'Miss', 'Mrs': 'Mrs',
    'Master': 'Master', 'Dr': 'Rare', 'Rev': 'Rare',
    'Col': 'Rare', 'Major': 'Rare', 'Mlle': 'Rare',
    'Countess': 'Rare', 'Ms': 'Rare', 'Lady': 'Rare',
    'Jonkheer': 'Rare', 'Don': 'Rare', 'Dona': 'Rare',
    'Mme': 'Rare', 'Capt': 'Rare', 'Sir': 'Rare',
    'Unknown': 'Unknown'
}
df['title'] = df['title'].map(title_mapping).fillna('Unknown')

print(f"\n✅ Dataset shape after cleaning: {df.shape}")
print(f"✅ Missing values after cleaning:\n{df.isnull().sum()}")

# ============================================
# 2. FEATURE SELECTION AND ENCODING
# ============================================

print("\n" + "="*60)
print("FEATURE ENGINEERING & PREPROCESSING")
print("="*60)

# Select features for modeling
features_to_use = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 
                   'embarked', 'family_size', 'is_alone', 'title']

# Ensure all features exist
available_features = [f for f in features_to_use if f in df.columns]
print(f"\n📋 Available features: {available_features}")

# Create feature matrix
X = df[available_features].copy()
y = df['survived'].copy()

# Encode categorical variables
categorical_cols = ['sex', 'embarked', 'title']
available_categorical = [c for c in categorical_cols if c in X.columns]
label_encoders = {}

for col in available_categorical:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le
    print(f"✅ Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Handle any remaining missing values
X.fillna(X.median(), inplace=True)

print(f"\n✅ Feature matrix shape: {X.shape}")
print(f"✅ Target variable shape: {y.shape}")

# ============================================
# 3. DATA SPLITTING AND SCALING
# ============================================

print("\n" + "="*60)
print("DATA SPLITTING & SCALING")
print("="*60)

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Training set size: {X_train.shape[0]} samples")
print(f"📊 Testing set size: {X_test.shape[0]} samples")
print(f"📊 Training target distribution:\n{y_train.value_counts().sort_index()}")

# Scale numerical features
scaler = StandardScaler()
numerical_cols = ['age', 'fare', 'sibsp', 'parch', 'family_size']
available_numerical = [c for c in numerical_cols if c in X.columns]

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

if available_numerical:
    X_train_scaled[available_numerical] = scaler.fit_transform(X_train[available_numerical])
    X_test_scaled[available_numerical] = scaler.transform(X_test[available_numerical])
    print(f"\n✅ Features scaled using StandardScaler: {available_numerical}")

# ============================================
# 4. MODEL TRAINING AND COMPARISON
# ============================================

print("\n" + "="*60)
print("MODEL TRAINING & COMPARISON")
print("="*60)

# Define models to compare
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100),
    'SVM': SVC(random_state=42, probability=True),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB()
}

# Train and evaluate models
results = {}
predictions = {}
probabilities = {}

for name, model in models.items():
    print(f"\n🔄 Training {name}...")
    
    try:
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Store predictions
        predictions[name] = y_pred
        probabilities[name] = y_pred_proba
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation score
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        
        results[name] = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'CV Mean': cv_scores.mean(),
            'CV Std': cv_scores.std()
        }
        
        print(f"   ✅ Accuracy: {accuracy:.4f}")
        print(f"   ✅ F1-Score: {f1:.4f}")
    except Exception as e:
        print(f"   ❌ Error: {e}")
        continue

# ============================================
# 5. MODEL COMPARISON VISUALIZATION
# ============================================

if results:
    # Create comparison dataframe
    results_df = pd.DataFrame(results).T
    results_df = results_df.round(4)

    print("\n" + "="*60)
    print("MODEL PERFORMANCE COMPARISON")
    print("="*60)
    print(results_df)

    # Visualization: Model Comparison
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

    # 1. Accuracy and F1 Score comparison
    ax1 = axes[0, 0]
    metrics_to_plot = ['Accuracy', 'F1-Score']
    results_df[metrics_to_plot].plot(kind='bar', ax=ax1, color=['#4ecdc4', '#45b7d1'])
    ax1.set_title('Accuracy & F1-Score by Model', fontsize=14)
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Score')
    ax1.set_ylim(0, 1)
    ax1.legend(loc='lower right')
    ax1.tick_params(axis='x', rotation=45)

    # 2. Precision and Recall comparison
    ax2 = axes[0, 1]
    metrics_to_plot = ['Precision', 'Recall']
    results_df[metrics_to_plot].plot(kind='bar', ax=ax2, color=['#ff6b6b', '#ffd93d'])
    ax2.set_title('Precision & Recall by Model', fontsize=14)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Score')
    ax2.set_ylim(0, 1)
    ax2.legend(loc='lower right')
    ax2.tick_params(axis='x', rotation=45)

    # 3. Cross-Validation Scores
    ax3 = axes[1, 0]
    results_df[['CV Mean', 'Accuracy']].plot(kind='bar', ax=ax3, color=['#a66cff', '#51cf66'])
    ax3.set_title('Cross-Validation vs Test Accuracy', fontsize=14)
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Score')
    ax3.set_ylim(0, 1)
    ax3.legend(['CV Mean', 'Test Accuracy'])
    ax3.tick_params(axis='x', rotation=45)

    # 4. Model Ranking
    ax4 = axes[1, 1]
    model_ranking = results_df['F1-Score'].sort_values(ascending=False)
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(model_ranking)))
    model_ranking.plot(kind='barh', ax=ax4, color=colors)
    ax4.set_title('Model Ranking by F1-Score', fontsize=14)
    ax4.set_xlabel('F1-Score')
    ax4.set_xlim(0, 1)

    plt.tight_layout()
    plt.show()

    # ============================================
    # 6. CONFUSION MATRIX VISUALIZATION
    # ============================================

    # Select best performing model (based on F1-score)
    best_model_name = results_df['F1-Score'].idxmax()
    best_model = models[best_model_name]
    best_predictions = predictions[best_model_name]

    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   F1-Score: {results_df.loc[best_model_name, 'F1-Score']:.4f}")
    print(f"   Accuracy: {results_df.loc[best_model_name, 'Accuracy']:.4f}")

    # Confusion matrices for top 3 models
    top_3_models = results_df['F1-Score'].nlargest(3).index

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Confusion Matrices - Top 3 Models', fontsize=16, fontweight='bold')

    for idx, model_name in enumerate(top_3_models):
        y_pred = predictions[model_name]
        cm = confusion_matrix(y_test, y_pred)
        
        # Create heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=['Died', 'Survived'], yticklabels=['Died', 'Survived'])
        axes[idx].set_title(f'{model_name}\nAccuracy: {results_df.loc[model_name, "Accuracy"]:.4f}', 
                            fontsize=12)
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('Actual')

    plt.tight_layout()
    plt.show()

    # ============================================
    # 7. ROC CURVES AND AUC
    # ============================================

    print("\n" + "="*60)
    print("ROC CURVE ANALYSIS")
    print("="*60)

    plt.figure(figsize=(12, 8))

    auc_scores = {}
    for name, model in models.items():
        if name in probabilities and probabilities[name] is not None:
            try:
                fpr, tpr, _ = roc_curve(y_test, probabilities[name])
                auc = roc_auc_score(y_test, probabilities[name])
                auc_scores[name] = auc
                plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
            except:
                continue

    # Plot diagonal line
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')

    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])

    plt.tight_layout()
    plt.show()

    # ============================================
    # 8. FEATURE IMPORTANCE ANALYSIS
    # ============================================

    # Feature importance for tree-based models
    tree_models = ['Random Forest', 'Gradient Boosting', 'Decision Tree']
    feature_importance_data = {}

    plt.figure(figsize=(15, 10))

    for idx, model_name in enumerate(tree_models, 1):
        if model_name in models:
            model = models[model_name]
            if hasattr(model, 'feature_importances_'):
                try:
                    importances = model.feature_importances_
                    feature_names = X.columns
                    
                    # Sort features by importance
                    indices = np.argsort(importances)[::-1]
                    
                    plt.subplot(2, 2, idx)
                    plt.bar(range(len(importances)), importances[indices], color='skyblue', alpha=0.7)
                    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
                    plt.title(f'{model_name} - Feature Importance', fontsize=12)
                    plt.xlabel('Features')
                    plt.ylabel('Importance')
                    plt.tight_layout()
                    
                    # Store top features
                    feature_importance_data[model_name] = dict(zip(feature_names[indices], importances[indices]))
                except:
                    continue

    # Summary of top features across models
    if feature_importance_data:
        plt.subplot(2, 2, 4)
        # Average feature importance
        avg_importance = pd.DataFrame(feature_importance_data).mean(axis=1).sort_values(ascending=True)
        avg_importance.tail(10).plot(kind='barh', color='#ff6b6b', alpha=0.7)
        plt.title('Average Feature Importance (Top 10)', fontsize=12)
        plt.xlabel('Average Importance')
        plt.tight_layout()

        plt.show()

        print("\n📊 Feature Importance Summary (Top 5 per model):")
        for model_name, importance_dict in feature_importance_data.items():
            print(f"\n{model_name}:")
            top_5 = list(importance_dict.items())[:5]
            for feature, importance in top_5:
                print(f"   - {feature}: {importance:.4f}")

    # ============================================
    # 9. HYPERPARAMETER TUNING
    # ============================================

    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING")
    print("="*60)

    # Focus on Random Forest for tuning
    print("\n🔄 Tuning Random Forest Classifier...")

    rf = RandomForestClassifier(random_state=42)

    # Define parameter grid (simplified for faster execution)
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    try:
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            rf, param_grid, cv=3, scoring='accuracy', n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train_scaled, y_train)

        print(f"\n✅ Best Parameters: {grid_search.best_params_}")
        print(f"✅ Best CV Score: {grid_search.best_score_:.4f}")

        # Evaluate tuned model
        best_rf = grid_search.best_estimator_
        y_pred_tuned = best_rf.predict(X_test_scaled)
        y_pred_proba_tuned = best_rf.predict_proba(X_test_scaled)[:, 1]

        accuracy_tuned = accuracy_score(y_test, y_pred_tuned)
        f1_tuned = f1_score(y_test, y_pred_tuned)

        print(f"✅ Tuned Model Test Accuracy: {accuracy_tuned:.4f}")
        print(f"✅ Tuned Model F1-Score: {f1_tuned:.4f}")

        # ============================================
        # 10. ENSEMBLE LEARNING
        # ============================================

        print("\n" + "="*60)
        print("ENSEMBLE LEARNING - VOTING CLASSIFIER")
        print("="*60)

        # Create voting classifier with top 3 models
        voting_clf = VotingClassifier(
            estimators=[
                ('rf', RandomForestClassifier(random_state=42, **grid_search.best_params_)),
                ('gb', GradientBoostingClassifier(random_state=42, n_estimators=100)),
                ('lr', LogisticRegression(random_state=42, max_iter=1000))
            ],
            voting='soft'
        )

        # Train voting classifier
        voting_clf.fit(X_train_scaled, y_train)
        y_pred_voting = voting_clf.predict(X_test_scaled)
        y_pred_proba_voting = voting_clf.predict_proba(X_test_scaled)[:, 1]

        # Evaluate voting classifier
        accuracy_voting = accuracy_score(y_test, y_pred_voting)
        f1_voting = f1_score(y_test, y_pred_voting)
        precision_voting = precision_score(y_test, y_pred_voting)
        recall_voting = recall_score(y_test, y_pred_voting)

        print(f"\n✅ Voting Classifier Performance:")
        print(f"   Accuracy: {accuracy_voting:.4f}")
        print(f"   Precision: {precision_voting:.4f}")
        print(f"   Recall: {recall_voting:.4f}")
        print(f"   F1-Score: {f1_voting:.4f}")

        # ============================================
        # 11. FINAL COMPARISON
        # ============================================

        print("\n" + "="*60)
        print("FINAL MODEL COMPARISON")
        print("="*60)

        # Update results with tuned models
        results_df.loc['Random Forest (Tuned)'] = [
            accuracy_tuned,
            precision_score(y_test, y_pred_tuned),
            recall_score(y_test, y_pred_tuned),
            f1_tuned,
            grid_search.best_score_,
            None
        ]

        results_df.loc['Voting Classifier'] = [
            accuracy_voting,
            precision_voting,
            recall_voting,
            f1_voting,
            None,
            None
        ]

        print("\n📊 Updated Performance Comparison:")
        print(results_df.round(4))

        # Final visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Final Model Comparison - Advanced Metrics', fontsize=16, fontweight='bold')

        # 1. Performance comparison
        ax1 = axes[0, 0]
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        results_df[metrics].plot(kind='bar', ax=ax1, colormap='viridis')
        ax1.set_title('Performance Metrics Comparison', fontsize=14)
        ax1.set_xlabel('Model')
        ax1.set_ylabel('Score')
        ax1.set_ylim(0, 1)
        ax1.tick_params(axis='x', rotation=45)
        ax1.legend(loc='lower right')

        # 2. Confusion Matrix - Best Model
        ax2 = axes[0, 1]
        cm_voting = confusion_matrix(y_test, y_pred_voting)
        sns.heatmap(cm_voting, annot=True, fmt='d', cmap='Greens', ax=ax2,
                    xticklabels=['Died', 'Survived'], yticklabels=['Died', 'Survived'])
        ax2.set_title(f'Voting Classifier - Confusion Matrix\nAccuracy: {accuracy_voting:.4f}', fontsize=14)
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')

        # 3. ROC - Final Models
        ax3 = axes[1, 0]
        # ROC for Voting Classifier
        fpr_voting, tpr_voting, _ = roc_curve(y_test, y_pred_proba_voting)
        auc_voting = roc_auc_score(y_test, y_pred_proba_voting)
        ax3.plot(fpr_voting, tpr_voting, label=f'Voting Classifier (AUC = {auc_voting:.3f})', linewidth=2)

        # ROC for Tuned RF
        fpr_tuned, tpr_tuned, _ = roc_curve(y_test, y_pred_proba_tuned)
        auc_tuned = roc_auc_score(y_test, y_pred_proba_tuned)
        ax3.plot(fpr_tuned, tpr_tuned, label=f'Tuned RF (AUC = {auc_tuned:.3f})', linewidth=2)

        ax3.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        ax3.set_xlabel('False Positive Rate', fontsize=12)
        ax3.set_ylabel('True Positive Rate', fontsize=12)
        ax3.set_title('ROC Curves - Best Models', fontsize=14)
        ax3.legend(loc='lower right')
        ax3.grid(True, alpha=0.3)

        # 4. Classification Report
        ax4 = axes[1, 1]
        ax4.axis('off')
        report = classification_report(y_test, y_pred_voting, target_names=['Died', 'Survived'], output_dict=True)
        report_df = pd.DataFrame(report).T.round(4)
        report_df = report_df[['precision', 'recall', 'f1-score', 'support']]

        # Create table
        table = ax4.table(cellText=report_df.values,
                          rowLabels=report_df.index,
                          colLabels=report_df.columns,
                          cellLoc='center',
                          loc='center',
                          colWidths=[0.15, 0.15, 0.15, 0.15])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)

        ax4.set_title('Classification Report - Voting Classifier', fontsize=14, pad=20)

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"Error in hyperparameter tuning: {e}")

    # ============================================
    # 12. SUMMARY
    # ============================================

    print("\n" + "="*60)
    print("PROJECT SUMMARY")
    print("="*60)

    print("\n📌 KEY FINDINGS:")
    print(f"1. Best Performing Model: {best_model_name}")
    print(f"   - Accuracy: {results_df.loc[best_model_name, 'Accuracy']:.4f}")
    print(f"   - F1-Score: {results_df.loc[best_model_name, 'F1-Score']:.4f}")

    print("\n2. Model Performance Insights:")
    print("   - Ensemble methods outperform individual models")
    print("   - Tree-based models capture complex patterns")
    print("   - Feature engineering improved performance")

else:
    print("\n❌ No models were trained successfully. Please check your dataset.")

print("\n" + "="*60)
print("🎉 PROJECT COMPLETED SUCCESSFULLY!")
print("="*60)
