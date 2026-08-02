import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

print("="*70)
print("TRAINING SCIENTIFIC QUESTIONNAIRE ADDICTION MODEL")
print("="*70)

# Load dataset
df = pd.read_csv("questionnaire_dataset.csv")

# Ensure numeric
df['sleep_hours'] = pd.to_numeric(df['sleep_hours'], errors='coerce')
df['sleep_hours'].fillna(df['sleep_hours'].median(), inplace=True)

# Ordinal encodings
ordinal_mappings = {
    'eye_strain': {'Never':0,'Sometimes':1,'Frequently':2,'Always':3},
    'headaches': {'Never':0,'Sometimes':1,'Frequently':2,'Always':3},
    'neck_back_pain': {'Never':0,'Sometimes':1,'Frequently':2,'Always':3},
    'anxiety_without_phone': {'Never':0,'Sometimes':1,'Frequently':2,'Always':3},
    'avoid_activities': {'Never':0,'Sometimes':1,'Often':2,'Always':3},
    'academic_performance': {'Excellent':0,'Good':1,'Declining':2,'Poor':3},
    'check_frequency': {'Few times':0,'Hourly':1,'Every 30min':2,'Every 10min':3,'Constantly':4},
    'use_while_eating': {'Never':0,'Sometimes':1,'Often':2,'Always':3},
    'can_go_without_phone': {'Easily':0,'With difficulty':1,'Very difficult':2,'Impossible':3},
    'productivity_decreased': {'No':0,'Slightly':1,'Moderately':2,'Significantly':3,'Severely':4},
    'social_life': {'Very active':0,'Active':1,'Moderate':2,'Limited':3,'Isolated':4},
    'use_before_sleeping': {'Never':0,'Sometimes':1,'Usually':2,'Always':3}
}

for col, mapping in ordinal_mappings.items():
    df[col] = df[col].map(mapping)

# Target encoding
label_map = {'No Addiction':0,'Low':1,'Moderate':2,'High':3,'Severe':4}
df['target'] = df['addiction_level'].map(label_map)

# Features
X = df.drop(columns=['addiction_level','target'])
X['sleep_impact'] = (9 - X['sleep_hours']) * 3
y = df['target']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Train Random Forest
param_grid = {
    'n_estimators':[200,300],
    'max_depth':[20,25,30],
    'min_samples_split':[2,3],
    'min_samples_leaf':[1,2]
}

rf = RandomForestClassifier(random_state=42, n_jobs=-1)
grid = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)

model = grid.best_estimator_

# Evaluate
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)

print("\nFINAL TEST ACCURACY:", round(acc*100,2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, pred, target_names=list(label_map.keys())))

# Save model
with open("questionnaire_model.pkl","wb") as f:
    pickle.dump({
        'model':model,
        'feature_order':list(X.columns),
        'ordinal_mappings':ordinal_mappings,
        'reverse_map':{v:k for k,v in label_map.items()},
        'accuracy':acc
    }, f)

print("\n✓ Model saved as questionnaire_model.pkl")
print("="*70)
