
#HAS HIGHER ACCURACY
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

def clean_col_names(df):
    """
    Cleans column names by removing special characters and spaces.
    """
    cols = df.columns
    new_cols = []
    for col in cols:
        new_col = col.replace(' (属C)', '_C').replace(' (%)', '_Percent').replace(' (m続/s)', '_m_per_s').replace(' (m)', '_m')
        new_col = new_col.replace(' ', '_')
        new_cols.append(new_col)
    df.columns = new_cols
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
        print("You may also need to install xgboost: pip install xgboost")
        return

    # 2. Data Preprocessing and Cleaning
    df = clean_col_names(df)

    # For this model, we'll focus on the environmental features.
    # 'Floods' appears to be a duplicate or related column to 'Flood_Occurred'. We will drop it.
    # We will also drop Latitude and Longitude for this initial model.
    df = df.drop(columns=['Latitude', 'Longitude', 'Floods', 'Infrastructure', 'Population_Density'], errors='ignore')

    # Handle categorical variables using one-hot encoding
    df = pd.get_dummies(df, columns=['Land_Cover', 'Soil_Type'], drop_first=True)

    # 3. Feature Selection
    # The target variable is 'Flood_Occurred'
    X = df.drop('Flood_Occurred', axis=1)
    y = df['Flood_Occurred']

    # 4. Split Data into Training and Testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 5. Scale numerical features
    # Note: Soil moisture was not in the dataset, but Rainfall and Soil_Type are good proxies.
    numerical_features = ['Rainfall', 'Temperature_C', 'Humidity_Percent',
                          'River_Discharge_m_per_s', 'Water_Level_m', 'Elevation_m']
    scaler = StandardScaler()
    X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test[numerical_features] = scaler.transform(X_test[numerical_features])

    print("Data successfully loaded and preprocessed.")
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print("="*40)


    # --- Random Forest Model (Baseline) ---
    print("\n--- Training Random Forest Model ---")
    # 6. Model Training
    # Using class_weight='balanced' to handle any potential imbalance in the target variable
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
    
    # The `scale_pos_weight` parameter is used to handle class imbalance.
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    
    # Define the parameter grid to search
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0]
    }

    # Initialize the XGBoost classifier
    xgb = XGBClassifier(random_state=42, use_label_encoder=False,
                        eval_metric='logloss', scale_pos_weight=scale_pos_weight)

    # Initialize GridSearchCV
    # cv=3 means 3-fold cross-validation. n_jobs=-1 uses all available CPU cores.
    # scoring='f1' tells the grid search to find the parameters that maximize the F1-score.
    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, 
                               scoring='f1', n_jobs=-1, cv=3, verbose=1)
    
    print("Starting hyperparameter tuning with GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    print("Tuning complete.")
    print(f"Best Parameters Found: {grid_search.best_params_}")
    
    # Get the best model from the grid search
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

