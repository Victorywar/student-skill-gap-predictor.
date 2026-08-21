import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(
    page_title="Skill-Gap Predictor & Recommendation Engine",
    page_icon="🎓",
    layout="wide"
)

# 1. Load Artifacts
@st.cache_resource
def load_artifacts():
    if not (os.path.exists("model.joblib") and os.path.exists("benchmarks.joblib")):
        return None, None, None
    model = joblib.load("model.joblib")
    benchmarks = joblib.load("benchmarks.joblib")
    feature_cols = joblib.load("feature_columns.joblib")
    return model, benchmarks, feature_cols

model, benchmarks, feature_cols = load_artifacts()

if model is None:
    st.error("Model artifacts not found! Please run `python train.py` in your terminal first.")
    st.stop()

# 2. Learning Resource Mappings
RESOURCE_MAP = {
    "Python": "Course: Complete Python Bootcamp | Project: Build a CLI Automation Tool",
    "JavaScript": "Course: Modern JS from the Beginning | Project: Interactive DOM App",
    "React": "Course: React Front-to-Back | Project: Build a Full-Featured Dashboard",
    "SQL": "Course: Complete SQL Mastery | Project: Design an E-Commerce Relational DB",
    "NodeJS": "Course: Node.js & Express Guide | Project: RESTful CRUD API with Auth",
    "Machine Learning": "Course: Scikit-learn Hands-On | Project: Customer Churn Predictor",
    "Data Visualization": "Course: Data Storytelling with Matplotlib/Seaborn | Project: Exploratory Analysis Report",
    "Statistics": "Course: Practical Statistics for Data Scientists | Project: A/B Testing Simulator",
    "Linux": "Course: Linux Command Line Mastery | Project: Shell Scripting for Server Health",
    "Docker/K8s": "Course: Docker & Kubernetes Bootcamp | Project: Containerize Microservices",
    "AWS/Cloud": "Course: AWS Cloud Practitioner to Solutions Architect | Project: Deploy Serverless App",
    "CI/CD": "Course: GitHub Actions & Jenkins CI/CD | Project: Automated Test & Deploy Pipeline",
    "Python/Bash": "Course: Automation with Bash & Python | Project: Server Log Parser",
    "Deep Learning": "Course: Deep Learning Specialization (PyTorch) | Project: Image Classifier",
    "Mathematics": "Course: Linear Algebra & Multivariate Calculus for ML | Practice: Matrix Operations",
    "Data Engineering": "Course: Modern Data Pipelines with Spark & Airflow | Project: ETL Batch Pipeline",
    "MLOps": "Course: End-to-End MLOps with MLflow & DVC | Project: Model Deployment & Monitoring"
}

# 3. Sidebar Input Form
st.sidebar.header("👤 Student Profile")
student_name = st.sidebar.text_input("Student Name", value="Alex Doe")
education = st.sidebar.selectbox("Education Level", ["Undergraduate", "Graduate", "Bootcamp / Self-Taught"])
selected_role = st.sidebar.selectbox("🎯 Target Career Role", list(benchmarks.keys()))

st.sidebar.markdown("---")
st.sidebar.subheader("Assess Your Skill Proficiencies (0 - 100%)")

role_skills = benchmarks[selected_role]
student_scores = {}

for skill, bench_val in role_skills.items():
    student_scores[skill] = st.sidebar.slider(
        f"{skill} (Target: {bench_val}%)",
        min_value=0,
        max_value=100,
        value=50,
        step=1
    )

# 4. Main Page Layout
st.title("🎓 Student Skill-Gap Prediction & Recommendation System")
st.caption(f"Analyzing readiness for **{student_name}** toward **{selected_role}**")

if st.sidebar.button("🚀 Analyze Skill Gap", type="primary"):
    # Prepare Feature Vector for Model Inference
    input_df = pd.DataFrame(columns=feature_cols)
    input_df.loc[0] = 0  # Initialize with 0s
    
    # Assign Skill values
    for i, skill in enumerate(role_skills.keys(), start=1):
        input_df.at[0, f"Skill_{i}"] = student_scores[skill]
        
    # Assign One-hot role column
    role_col = f"Role_{selected_role}"
    if role_col in input_df.columns:
        input_df.at[0, role_col] = 1

    # Inference
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    class_probs = dict(zip(model.classes_, probabilities))

    # Gap Computations
    gaps = {skill: max(0, benchmarks[selected_role][skill] - student_scores[skill]) for skill in role_skills}
    avg_gap = np.mean(list(gaps.values()))
    overall_readiness = max(0, 100 - avg_gap)

    # 5. KPI Cards
    col1, col2, col3 = st.columns(3)
    
    badge_colors = {"Ready": "🟢 Ready", "Moderate Gap": "🟡 Moderate Gap", "High Gap": "🔴 High Gap"}
    
    with col1:
        st.metric("Overall Readiness Score", f"{overall_readiness:.1f}%")
    with col2:
        st.metric("ML Predicted Status", badge_colors.get(prediction, prediction))
    with col3:
        st.metric("Average Skill Gap", f"{avg_gap:.1f}%")

    st.markdown("---")

    # 6. Charts & Categorization
    col_chart, col_details = st.columns([1.2, 1])

    with col_chart:
        st.subheader("📊 Skill Benchmark vs. Current Level")
        skills_list = list(role_skills.keys())
        user_vals = [student_scores[s] for s in skills_list]
        bench_vals = [benchmarks[selected_role][s] for s in skills_list]

        x = np.arange(len(skills_list))
        width = 0.35

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.bar(x - width/2, user_vals, width, label='Your Score', color='#3b82f6')
        ax.bar(x + width/2, bench_vals, width, label='Industry Benchmark', color='#cbd5e1')

        ax.set_ylabel('Proficiency (%)')
        ax.set_xticks(x)
        ax.set_xticklabels(skills_list, rotation=25, ha='right')
        ax.set_ylim(0, 100)
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        st.pyplot(fig)

    with col_details:
        st.subheader("🎯 Skill Categorization")
        
        strong_skills = [s for s in skills_list if student_scores[s] >= role_skills[s]]
        weak_skills = sorted([s for s in skills_list if student_scores[s] < role_skills[s]], 
                             key=lambda k: gaps[k], reverse=True)

        st.markdown("**✓ Strong Skills (At or above benchmark):**")
        if strong_skills:
            for s in strong_skills:
                st.success(f"**{s}**: {student_scores[s]}% (Benchmark: {role_skills[s]}%)")
        else:
            st.info("No skills currently meet the target benchmark.")

        st.markdown("**⚠ Priority Skills to Improve:**")
        if weak_skills:
            for s in weak_skills:
                st.warning(f"**{s}**: Gap of **{gaps[s]}%** (Current: {student_scores[s]}% | Target: {role_skills[s]}%)")
        else:
            st.balloons()
            st.success("All skills meet or exceed industry requirements!")

    # 7. Actionable Learning Path
    st.markdown("---")
    st.subheader("📚 Personalized Learning Pathway")
    if weak_skills:
        for idx, skill in enumerate(weak_skills, start=1):
            with st.expander(f"Step {idx}: Master {skill} (Gap: {gaps[skill]}%)", expanded=True):
                rec = RESOURCE_MAP.get(skill, "Recommended Project & Coursework")
                st.write(f"**Focus Area:** {rec}")
    else:
        st.info("You are ready for entry-level roles in this domain! Focus on interview prep and portfolio presentation.")
else:
    st.info("Adjust your skills in the left sidebar and click **'Analyze Skill Gap'** to run the prediction model.")