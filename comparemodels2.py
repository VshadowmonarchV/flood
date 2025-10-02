import pandas as pd
import numpy as np
import matplotlib
# Set a non-interactive backend before importing pyplot
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import re
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, QuantileTransformer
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

    # Define the features to keep
    features_to_keep = [
        'rainfall',
        'temperature_c',
        'humidity',
        'river_discharge_m_s',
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

    # 3. Advanced Feature Engineering
    print("Performing advanced feature engineering...")
    # Original engineered features
    df['interaction_rainfall_waterlevel'] = df['rainfall'] * df['water_level_m']
    df['interaction_humidity_rainfall'] = df['humidity'] * df['rainfall']
    df['poly_water_level_sq'] = df['water_level_m']**2
    df['poly_rainfall_sq'] = df['rainfall']**2
    df['poly_discharge_sq'] = df['river_discharge_m_s']**2
    
    # Add new, highly predictive features
    # Add a small constant (1e-6) to prevent division by zero errors
    df['ratio_waterlevel_elevation'] = df['water_level_m'] / (df['elevation_m'] + 1e-6)
    df['ratio_rainfall_discharge'] = df['rainfall'] / (df['river_discharge_m_s'] + 1e-6)
    df['interaction_waterlevel_discharge'] = df['water_level_m'] * df['river_discharge_m_s']
    df['interaction_temp_humidity'] = df['temperature_c'] * df['humidity']
    print("New advanced features created.")


    # 4. Feature Selection
    X = df.drop('flood_occurred', axis=1)
    y = df['flood_occurred']

    # 5. Split Data into Training and Testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 6. Scale numerical features using a more powerful transformer
    # Using QuantileTransformer as a more robust alternative to StandardScaler
    # It can help with non-linear relationships. n_quantiles is set to a high number
    # for a more granular mapping. output_distribution='normal' maps to a Gaussian distribution.
    print("Scaling features using QuantileTransformer...")
    numerical_features = list(X.columns)
    scaler = QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)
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

    # 8. Model Evaluation
    print("Evaluating the model...")
    y_pred_rf = rf_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred_rf)
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf))

    # 9. Confusion Matrix Visualization
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred_rf)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Flood', 'Flood'], yticklabels=['No Flood', 'Flood'])
    plt.title('Random Forest Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    # Save the plot to a file instead of showing it
    plt.savefig('random_forest_confusion_matrix.png')
    plt.close() # Close the figure to free up memory
    print("Saved Random Forest confusion matrix to 'random_forest_confusion_matrix.png'")

    # 10. Feature Importance
    rf_feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 8))
    # Fix for seaborn FutureWarning
    sns.barplot(x=rf_feature_importances, y=rf_feature_importances.index, hue=rf_feature_importances.index, palette='viridis', legend=False)
    plt.title('Random Forest Feature Importance in Flood Prediction')
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.tight_layout()
    # Save the plot to a file
    plt.savefig('random_forest_feature_importance.png')
    plt.close()
    print("Saved Random Forest feature importance to 'random_forest_feature_importance.png'")

    # --- XGBoost Model with Expanded Hyperparameter Tuning ---
    print("\n" + "="*40)
    print("\n--- Training Tuned XGBoost Model with Expanded Search ---")
    
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    
    # Expanded grid for a more thorough search
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 7, 9],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 0.9],
        'colsample_bytree': [0.8, 0.9]
    }

    # Removed use_label_encoder=False as it's deprecated and causes warnings
    xgb = XGBClassifier(random_state=42, eval_metric='logloss', scale_pos_weight=scale_pos_weight)

    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, 
                               scoring='f1', n_jobs=-1, cv=3, verbose=1)
    
    print("Starting hyperparameter tuning with GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    print("Tuning complete.")
    print(f"Best Parameters Found: {grid_search.best_params_}")
    
    best_xgb_model = grid_search.best_estimator_
    print("-" * 30)

    # 12. Model Evaluation (Tuned XGBoost)
    print("Evaluating the Tuned XGBoost model...")
    y_pred_xgb = best_xgb_model.predict(X_test)
    accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
    print(f"Tuned XGBoost Model Accuracy: {accuracy_xgb:.4f}")
    print("\nTuned XGBoost Classification Report:")
    print(classification_report(y_test, y_pred_xgb))

    # 13. Confusion Matrix Visualization (Tuned XGBoost)
    plt.figure(figsize=(8, 6))
    cm_xgb = confusion_matrix(y_test, y_pred_xgb)
    sns.heatmap(cm_xgb, annot=True, fmt='d', cmap='Greens',
                xticklabels=['No Flood', 'Flood'], yticklabels=['No Flood', 'Flood'])
    plt.title('Tuned XGBoost Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    # Save the plot to a file
    plt.savefig('xgboost_confusion_matrix.png')
    plt.close()
    print("Saved XGBoost confusion matrix to 'xgboost_confusion_matrix.png'")

    # 14. Feature Importance (Tuned XGBoost)
    xgb_feature_importances = pd.Series(best_xgb_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(12, 8))
    # Fix for seaborn FutureWarning
    sns.barplot(x=xgb_feature_importances, y=xgb_feature_importances.index, hue=xgb_feature_importances.index, palette='plasma', legend=False)
    plt.title('Tuned XGBoost Feature Importance in Flood Prediction')
    plt.xlabel('Importance Score (F-score)')
    plt.ylabel('Features')
    plt.tight_layout()
    # Save the plot to a file
    plt.savefig('xgboost_feature_importance.png')
    plt.close()
    print("Saved XGBoost feature importance to 'xgboost_feature_importance.png'")

if __name__ == '__main__':
    train_flood_prediction_model('flood.csv')

