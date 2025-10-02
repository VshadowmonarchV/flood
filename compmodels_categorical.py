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
from sklearn.preprocessing import StandardScaler, QuantileTransformer, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

def clean_col_names(df):
    """
    Cleans all column names in the DataFrame by making them lowercase,
    replacing special characters and spaces with underscores.
    """
    new_columns = []
    for col in df.columns:
        new_col = col.lower()
        new_col = re.sub(r'[^a-zA-Z0-9]+', '_', new_col)
        new_col = new_col.strip('_')
        new_columns.append(new_col)
    df.columns = new_columns
    return df

def train_flood_prediction_model(file_path='flood.csv'):
    """
    Loads data, preprocesses it (including categorical features), trains
    a RandomForestClassifier and a tuned XGBoostClassifier, and evaluates performance.
    """
    # 1. Load Data
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
        return

    # 2. Data Preprocessing and Cleaning
    df = clean_col_names(df)

    # For this model, we drop features that are either irrelevant, proxies, or the target itself
    df = df.drop(columns=['latitude', 'longitude', 'floods', 'infrastructure', 'population_density'], errors='ignore')

    # 3. Feature Selection: Separate features from the target variable
    X = df.drop('flood_occurred', axis=1)
    y = df['flood_occurred']
    
    # Identify categorical and numerical features
    categorical_features = ['land_cover', 'soil_type']
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()

    # 4. Create Preprocessing Pipelines for numerical and categorical data
    # This is the standard best-practice way to handle mixed data types.
    
    # Pipeline for numerical data: scale using QuantileTransformer
    numeric_transformer = Pipeline(steps=[
        ('scaler', QuantileTransformer(n_quantiles=100, output_distribution='normal', random_state=42))
    ])

    # Pipeline for categorical data: one-hot encode the features
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Create a preprocessor object using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # 5. Split Data into Training and Testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Data successfully loaded and preprocessed.")
    print(f"Training data shape: {X_train.shape}")
    print(f"Testing data shape: {X_test.shape}")
    print("="*40)

    # --- Random Forest Model ---
    print("\n--- Training Random Forest Model ---")
    
    # Create the full pipeline including preprocessing and the model
    rf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1))])
    
    rf_pipeline.fit(X_train, y_train)
    print("Model training complete.")
    print("-" * 30)

    # Evaluate the model
    y_pred_rf = rf_pipeline.predict(X_test)
    print("Evaluating Random Forest model...")
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_rf))

    # --- XGBoost Model with Hyperparameter Tuning ---
    print("\n" + "="*40)
    print("\n--- Training Tuned XGBoost Model ---")

    # Create the XGBoost pipeline
    xgb_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', XGBClassifier(random_state=42, eval_metric='logloss'))])

    # Define parameters for GridSearchCV
    # Note: we prefix parameters with 'classifier__' to specify they belong to the model step in the pipeline
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    param_grid = {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [5, 7],
        'classifier__learning_rate': [0.1],
        'classifier__subsample': [0.8],
        'classifier__scale_pos_weight': [scale_pos_weight]
    }

    grid_search = GridSearchCV(xgb_pipeline, param_grid, scoring='f1', n_jobs=-1, cv=3, verbose=1)
    
    print("Starting hyperparameter tuning with GridSearchCV...")
    grid_search.fit(X_train, y_train)
    
    print("Tuning complete.")
    print(f"Best Parameters Found: {grid_search.best_params_}")
    
    best_xgb_model = grid_search.best_estimator_
    print("-" * 30)

    # Evaluate the best tuned XGBoost model
    print("Evaluating the Tuned XGBoost model...")
    y_pred_xgb = best_xgb_model.predict(X_test)
    print(f"Tuned XGBoost Model Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")
    print("\nTuned XGBoost Classification Report:")
    print(classification_report(y_test, y_pred_xgb))


if __name__ == '__main__':
    train_flood_prediction_model('flood.csv')

