import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# 1. Define Career Benchmarks (Required percentage per skill)
ROLE_BENCHMARKS = {
    "Full Stack Developer": {
        "Python": 75,
        "JavaScript": 70,
        "React": 65,
        "SQL": 60,
        "NodeJS": 60
    },
    "Data Scientist": {
        "Python": 85,
        "Machine Learning": 80,
        "SQL": 75,
        "Data Visualization": 70,
        "Statistics": 75
    },
    "DevOps / Cloud Engineer": {
        "Linux": 80,
        "Docker/K8s": 75,
        "AWS/Cloud": 75,
        "CI/CD": 70,
        "Python/Bash": 65
    },
    "AI / ML Engineer": {
        "Python": 90,
        "Deep Learning": 80,
        "Mathematics": 75,
        "Data Engineering": 70,
        "MLOps": 65
    }
}

# 2. Generate Synthetic Dataset
def generate_dataset(n_samples_per_role=500):
    records = []
    
    for role, skills in ROLE_BENCHMARKS.items():
        benchmarks = list(skills.values())
        for _ in range(n_samples_per_role):
            # Generate random student scores around realistic standard distributions
            student_scores = np.clip(np.random.normal(loc=55, scale=22, size=len(skills)), 0, 100).round()
            
            # Calculate gap against benchmark
            gaps = [max(0, b - s) for b, s in zip(benchmarks, student_scores)]
            avg_gap = np.mean(gaps)
            
            # Ground truth readiness label
            if avg_gap <= 10:
                readiness = "Ready"          # 🟢 Low gap
            elif avg_gap <= 25:
                readiness = "Moderate Gap"   # 🟡 Moderate gap
            else:
                readiness = "High Gap"       # 🔴 Significant gap
                
            row = {
                "Role": role,
                "Skill_1": student_scores[0],
                "Skill_2": student_scores[1],
                "Skill_3": student_scores[2],
                "Skill_4": student_scores[3],
                "Skill_5": student_scores[4],
                "Readiness": readiness
            }
            records.append(row)
            
    return pd.DataFrame(records)

# 3. Train and Save Model
def train():
    print("Generating synthetic data...")
    df = generate_dataset(n_samples_per_role=600)
    
    # One-hot encode the Role column
    df_encoded = pd.get_dummies(df, columns=["Role"], drop_first=False)
    
    X = df_encoded.drop(columns=["Readiness"])
    y = df_encoded["Readiness"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=120, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Print metrics
    y_pred = model.predict(X_test)
    print("\nModel Evaluation:\n", classification_report(y_test, y_pred))
    
    # Export artifacts
    joblib.dump(model, "model.joblib")
    joblib.dump(ROLE_BENCHMARKS, "benchmarks.joblib")
    joblib.dump(list(X.columns), "feature_columns.joblib")
    print("Artifacts successfully saved: model.joblib, benchmarks.joblib, feature_columns.joblib")

if __name__ == "__main__":
    train()