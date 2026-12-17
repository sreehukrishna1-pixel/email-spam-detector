
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
results = joblib.load("model_results.pkl")
cm = joblib.load("confusion_matrix.pkl")
# Load the trained model
model = joblib.load("spam_model.pkl")
# Store email analysis history
if "history" not in st.session_state:
    st.session_state.history = []

# Page configuration
st.set_page_config(
    page_title="Smart Spam Detector",
    page_icon="📧",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
h1 {
    color: #17365d;
    text-align: center;
}
.subtitle {
    text-align: center;
    color: #555;
}
</style>
""", unsafe_allow_html=True)

# Website heading
st.title("📧 Smart Email Spam Detector")
st.markdown(
    '<p class="subtitle">An intelligent email classification system powered by Machine Learning</p>',
    unsafe_allow_html=True
)

st.divider()

# Email input
email = st.text_area(
    "📩 Enter your email content",
    placeholder="Paste your email here...",
    height=200
)

# Buttons
col1, col2 = st.columns(2)

with col1:
    check = st.button("🔍 Analyse Email", use_container_width=True)

with col2:
    clear = st.button("🗑️ Clear", use_container_width=True)

if clear:
    st.rerun()

if check:
    if email.strip():

        # Prediction
        prediction = model.predict([email])[0]
        st.session_state.history.append({
    "Email": email,
    "Prediction": prediction.upper()
})

        # Probability calculation
        probabilities = model.predict_proba([email])[0]
        confidence = max(probabilities) * 100

        st.divider()
        st.subheader("Analysis Result")

        if prediction == "spam":
            st.error("🚨 SPAM EMAIL DETECTED!")
        else:
            st.success("✅ THIS EMAIL IS HAM!")

        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.progress(float(confidence / 100))

        st.info(
            "The system analysed the email using a "
            "Machine Learning model trained on labelled emails."
        )

    else:
        st.warning("Please enter an email first!")

st.divider()

st.caption(
    "Smart Email Spam Detector | "
    "Developed using Python, Scikit-learn and Streamlit"
)
st.divider()

st.header("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric("Accuracy", f"{results['Accuracy'] * 100:.2f}%")
col2.metric("Precision", f"{results['Precision'] * 100:.2f}%")

col3, col4 = st.columns(2)

col3.metric("Recall", f"{results['Recall'] * 100:.2f}%")
col4.metric("F1 Score", f"{results['F1 Score'] * 100:.2f}%")
st.divider()

st.header("📈 Confusion Matrix")

fig, ax = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Spam", "Ham"],
    yticklabels=["Spam", "Ham"],
    ax=ax
)

ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")
ax.set_title("Spam Detection Performance")

st.pyplot(fig)
plt.close(fig)
st.divider()

st.header("📜 Email Analysis History")

if st.session_state.history:
    st.dataframe(
        st.session_state.history,
        use_container_width=True
    )
else:
    st.info("No emails analysed yet.")
