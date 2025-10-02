#WORKING WITH ONLY 6 NUMERICAL FEATURES(EXCLUDING CATEGORICAL FEATURES)

# pandas==2.3.3
# numpy==1.26.4
# matplotlib==3.8.2
# seaborn==0.13.2
# scikit-learn==1.7.2 
# xgboost==3.0.2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

def clean_col_names(df):
    """
    Cleans all column names in the DataFrame by making them lowercase,
    replacing special characters and spaces with underscores.
    This is a more robust method than specific string replacement.
    """
    new_columns = []
    for col in df.columns:
        # Convert to lowercase
        new_col = col.lower()
        # Replace all non-alphanumeric characters with an underscore
        new_col = re.sub(r'[^a-zA-Z0-9]+', '_', new_col)
        # Remove any leading or trailing underscores that might be created
        new_col = new_col.strip('_')
        new_columns.append(new_col)
    df.columns = new_columns
    return df

def train_flood_prediction_model(file_path='flood.csv'):
    """
    Loads data, preprocesses it, trains both a RandomForestClassifier
    and a tuned XGBoostClassifier, and evaluates their performance for flood prediction.

    Args:
        file_path (str): The path to the flood data CSV file.
    """
    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        print("Please make sure the CSV file is in the same directory as the script.")
        return

    # 2. Data Preprocessing and Cleaning (Using the new robust function)
    df = clean_col_names(df)

    # Define the features to keep using their new, cleaned names
    # Note: We now use the cleaned, lowercase names.
    features_to_keep = [
        'rainfall',
        'temperature_c',
        'humidity',
        'river_discharge_m_s', # Adjusted name
        'water_level_m',
        'elevation_m',
        'flood_occurred'
    ]
    
    # Check if all required columns exist after cleaning
    missing_cols = [col for col in features_to_keep if col not in df.columns]
    if missing_cols:
        print(f"Error: The following required columns are missing from the CSV after cleaning: {missing_cols}")
        print(f"Available columns are: {list(df.columns)}")
        return
        
    df = df[features_to_keep]

    # 3. Feature Selection
    X = df.drop('flood_occurred', axis=1)
    y = df['flood_occurred']

    # 4. Split Data into Training and Testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Scale numerical features
    numerical_features = list(X.columns) # All columns are now numerical
    scaler = StandardScaler()
    X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test[numerical_features] = scaler.transform(X_test[numerical_features])

    print("Data successfully loaded and preprocessed.")
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print("="*40)

    # --- Random Forest Model (Baseline) ---
    print("\n--- Training Random Forest Model ---")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    rf_model.fit(X_train, y_train)
    print("Model training complete.")
    print("-" * 30)

    # 7. Model Evaluation
    print("Evaluating the model...")
    y_pred_rf = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred_rf)
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf))

    # 8. Confusion Matrix Visualization
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred_rf)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Flood', 'Flood'], yticklabels=['No Flood', 'Flood'])
    plt.title('Random Forest Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

    # 9. Feature Importance
    rf_feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 8))
    sns.barplot(x=rf_feature_importances, y=rf_feature_importances.index, palette='viridis')
    plt.title('Random Forest Feature Importance in Flood Prediction')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.show()

    # --- XGBoost Model with Hyperparameter Tuning ---
    print("\n" + "="*40)
    print("\n--- Training Tuned XGBoost Model ---")
    
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0]
    }

    xgb = XGBClassifier(random_state=42,
                        eval_metric='logloss', scale_pos_weight=scale_pos_weight)

    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, 
                               scoring='f1', n_jobs=-1, cv=3, verbose=1)
    
    print("Starting hyperparameter tuning with GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    print("Tuning complete.")
    print(f"Best Parameters Found: {grid_search.best_params_}")
    
    best_xgb_model = grid_search.best_estimator_
    print("-" * 30)

    # 11. Model Evaluation (Tuned XGBoost)
    print("Evaluating the Tuned XGBoost model...")
    y_pred_xgb = best_xgb_model.predict(X_test)
    accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
    print(f"Tuned XGBoost Model Accuracy: {accuracy_xgb:.4f}")
    print("\nTuned XGBoost Classification Report:")
    print(classification_report(y_test, y_pred_xgb))

    # 12. Confusion Matrix Visualization (Tuned XGBoost)
    plt.figure(figsize=(8, 6))
    cm_xgb = confusion_matrix(y_test, y_pred_xgb)
    sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Greens',
                xticklabels=['No Flood', 'Flood'], yticklabels=['No Flood', 'Flood'])
    plt.title('Tuned XGBoost Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

    # 13. Feature Importance (Tuned XGBoost)
    xgb_feature_importances = pd.Series(best_xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 8))
    sns.barplot(x=xgb_feature_importances, y=xgb_feature_importances.index, palette='plasma')
    plt.title('Tuned XGBoost Feature Importance in Flood Prediction')
    plt.xlabel('Importance Score (F-score)')
    plt.ylabel('Features')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    train_flood_prediction_model('flood.csv')

