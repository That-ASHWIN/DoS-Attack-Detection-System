import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load model
model = joblib.load("model.pkl")
encoder = joblib.load("encoder.pkl")

st.set_page_config(
    page_title="AI-Powered DoS Attack Detection",
    page_icon="🛡️",
    layout="wide"
)

# Sidebar
st.sidebar.title("📋 Project Summary")
st.sidebar.info("""
Project: AI-Powered DoS Attack Detection

Dataset: CICIDS2017

Records: 2.5 Million+

Features: 53

Algorithm: Random Forest

Accuracy: 99.84%
""")

# Header
st.title("🛡️ AI-Powered DoS Attack Detection System")

st.success("Model Accuracy: 99.84%")

st.write("""
This system uses Machine Learning to analyze
network traffic and identify malicious attacks.
""")

uploaded_file = st.file_uploader(
    "📂 Upload Network Traffic CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Dataset Preview")
    st.dataframe(df.head())

    try:

        # Prediction
        predictions = model.predict(df)

        labels = encoder.inverse_transform(predictions)

        result_df = df.copy()
        result_df["Prediction"] = labels

        st.subheader("🔍 Prediction Results")
        st.dataframe(result_df.head(20))

        # Attack count
        attack_count = (result_df["Prediction"] != "BENIGN").sum()

        benign_count = (result_df["Prediction"] == "BENIGN").sum()

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "⚠️ Attacks Detected",
                attack_count
            )

        with col2:
            st.metric(
                "✅ Benign Traffic",
                benign_count
            )

        # Pie Chart
        st.subheader("📊 Attack Distribution")

        prediction_counts = (
            result_df["Prediction"]
            .value_counts()
        )

        fig, ax = plt.subplots()

        ax.pie(
            prediction_counts,
            labels=prediction_counts.index,
            autopct="%1.1f%%"
        )

        ax.axis("equal")

        st.pyplot(fig)

        # Bar Chart
        st.subheader("📈 Attack Count Graph")

        st.bar_chart(prediction_counts)

        # Download button
        csv = result_df.to_csv(index=False)

        st.download_button(
            label="📥 Download Results CSV",
            data=csv,
            file_name="dos_detection_results.csv",
            mime="text/csv"
        )

        st.success("✅ Analysis Completed Successfully!")

    except Exception as e:

        st.error(f"Error: {e}")