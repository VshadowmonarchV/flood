import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import warnings

# Suppress a specific warning about feature names from scikit-learn
warnings.filterwarnings("ignore", category=UserWarning, module='sklearn')

try:
    df = pd.read_csv('../data/flood.csv')
except FileNotFoundError:
    print("\nError: 'flood.csv' not found. Please ensure the file is in the same directory as the script.")
    exit()

# --- Automatic Column Name Cleaning ---
# This block sanitizes all column names to make them easy to work with.
new_columns = []
for col in df.columns:
    new_col = col.lower()  # Convert to lowercase
    new_col = re.sub(r'[^a-zA-Z0-9]+', '_', new_col)  # Replace non-alphanumeric chars with _
    new_col = new_col.strip('_')  # Remove leading/trailing underscores
    new_columns.append(new_col)
df.columns = new_columns

#print("--- Columns have been automatically cleaned ---")
#print(df.columns)
#print("---------------------------------------------\n")
# --- End of Cleaning ---


# --- Model Training ---
# Define the features we will use with their new, cleaned names
feature_names = ['rainfall', 'temperature_c', 'humidity', 'water_level_m', 'elevation_m']
target_name = 'floods'

# Check if all required columns exist after cleaning
missing_cols = [col for col in feature_names if col not in df.columns]
if missing_cols:
    print(f"Error: The following required columns are missing after cleaning: {missing_cols}")
    exit()
if target_name not in df.columns:
    print(f"Error: The target column '{target_name}' is missing after cleaning.")
    exit()

X = df[feature_names]
y = df[target_name]

# Split and scale the data
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler().fit(X_train)
X_train_scaled = scaler.transform(X_train)

# Train the SVM model
svm_model = SVC(kernel='linear', random_state=42, probability=True)
svm_model.fit(X_train_scaled, y_train)
# --- End of Model Training ---

def predict_flood_from_user_input():
    """Takes user input for the five features and predicts flood likelihood."""
    #print("\n--- New Flood Prediction ---")
    print("Please enter the following values:")
    try:
        # Get user input for each feature
        rainfall = float(input("Rainfall (mm):"))
        temperature = float(input("Temperature (C): "))
        humidity = float(input("Humidity (%): "))
        water_level = float(input("Water Level (m): "))
        elevation = float(input("Elevation(m)"))

        # Create a DataFrame from the new data with the clean column names
        new_data = pd.DataFrame(
            [[rainfall, temperature, humidity, water_level, elevation]],
            columns=feature_names
        )
        # Scale the new data and make a prediction
        new_data_scaled = scaler.transform(new_data)
        prediction = svm_model.predict(new_data_scaled)

        # Display the result
        result = "Flood is likely to occur." if prediction[0] == 1 else "Flood is not likely to occur."
        print("\n--- Prediction Result ---")
        print(f"Based on the data provided, the prediction is: {result}\n")
    except ValueError:
        print("\nError: Invalid input. Please enter numeric values only.")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

# Run the prediction function
if __name__ == "__main__":
    predict_flood_from_user_input()