import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib
try:
    df=pd.read_csv('flood.csv')
except FileNotFoundError:
    print("\nError: 'flood.csv' not found.")
    exit()

new_columns=[]
for col in df.columns:
    new_col=col.lower()
    new_col=re.sub(r'[^a-zA-Z0-9]+', '_', new_col)
    new_col=new_col.strip('_')
    new_columns.append(new_col)
df.columns=new_columns

#Training
feature_names=['rainfall','temperature_c','humidity','water_level_m','elevation_m']
target_name='floods'

X=df[feature_names]
y=df[target_name]

X_train, _, y_train, _=train_test_split(X, y,test_size=0.2,random_state=42)

#FIT
scaler=StandardScaler().fit(X_train)

#Train SVM Model
X_train_scaled=scaler.transform(X_train)
svm_model=SVC(kernel='linear',random_state=42)
svm_model.fit(X_train_scaled,y_train)

joblib.dump(svm_model, 'svm_model.joblib')
joblib.dump(scaler, 'scaler.joblib')

#print("Model and scaler have been trained and saved successfully!")
print("Files created: svm_model.joblib, scaler.joblib")