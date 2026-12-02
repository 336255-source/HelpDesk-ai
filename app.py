
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #F3F6FC;
    color: #172554;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Headings */
h1, h2, h3 {
    color: #172554 !important;
    font-weight: 700 !important;
}

/* Paragraphs */
p {
    color: #475569;
    line-height: 1.7;
}

/* Header banner */
.hero {
    background: linear-gradient(120deg, #172554, #2563EB);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 8px 24px rgba(37, 99, 235, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #DBEAFE !important;
    font-size: 16px;
    margin-bottom: 0;
}

/* Section labels */
.section-label {
    color: #2563EB;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 6px;
}

/* Dashboard cards */
.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    min-height: 115px;
}

.metric-label {
    font-size: 13px;
    color: #64748B;
    font-weight: 600;
}

.metric-value {
    font-size: 29px;
    color: #172554;
    font-weight: 800;
    margin-top: 8px;
}

/* Classification panel */
.classify-panel {
    background: white;
    border: 1px solid #DBEAFE;
    border-radius: 18px;
    padding: 25px;
    box-shadow: 0 5px 20px rgba(15, 23, 42, 0.04);
}

/* Prediction result */
.result-box {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 22px;
    margin-top: 20px;
}

.result-title {
    color: #1D4ED8;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-category {
    color: #172554;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

/* Example cards */
.example-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 18px;
    min-height: 145px;
}

.example-category {
    color: #2563EB;
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
    margin-bottom: 9px;
}

.example-text {
    color: #334155;
    font-size: 14px;
    line-height: 1.6;
}

/* How it works cards */
.step-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 13px;
    padding: 18px;
    min-height: 145px;
}

.step-number {
    color: #2563EB;
    font-size: 22px;
    font-weight: 800;
    margin-bottom: 8px;
}

.step-title {
    color: #172554;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 7px;
}

.step-description {
    color: #64748B;
    font-size: 13px;
    line-height: 1.6;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(120deg, #2563EB, #1D4ED8);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px 20px;
    font-weight: 700;
    min-height: 48px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #1E40AF;
    border: none;
    color: white !important;
}

/* Text area */
.stTextArea textarea {
    background-color: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 11px;
    color: #172554;
    font-size: 15px;
}

.stTextArea textarea:focus {
    border: 1px solid #2563EB;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.1);
}

/* Dividers */
hr {
    border-color: #E2E8F0;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding: 20px 0;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class="hero">
    <h1>🎫 HelpDesk AI</h1>
    <p>
        Intelligent support ticket classification.
        Categorize customer requests using machine learning.
    </p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# LOAD DATASET
# ==================================================

DATA_PATH = Path(__file__).parent / "tickets.csv"


@st.cache_data
def load_dataset(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    return df


@st.cache_resource
def train_and_evaluate(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(random_state=42))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


# ==================================================
# DATA VALIDATION
# ==================================================

if not DATA_PATH.exists():

    st.error(
        "⚠️ tickets.csv was not found. "
        "Please place your existing dataset in the same folder as app.py."
    )

    st.stop()


try:

    csv_contents = DATA_PATH.read_text(encoding="utf-8")

    df = load_dataset(csv_contents)

except Exception:

    st.error(
        "Unable to read tickets.csv. "
        "Please check that the file is a valid CSV."
    )

    st.stop()


required_columns = ["request", "category"]

if not all(column in df.columns for column in required_columns):

    st.error(
        "Your CSV must contain the columns request and category."
    )

    st.stop()


if df[required_columns].isnull().any().any():

    st.error(
        "Some requests or categories are missing. "
        "Please correct the dataset."
    )

    st.stop()


if (
    df["request"].astype(str).str.strip().eq("").any()
    or df["category"].astype(str).str.strip().eq("").any()
):

    st.error(
        "Blank requests or categories were found. "
        "Please correct the dataset."
    )

    st.stop()


if len(df) != 90:

    st.error(
        f"Expected exactly 90 support requests, but found {len(df)}."
    )

    st.stop()


expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = df["category"].value_counts().to_dict()

if actual_counts != expected_counts:

    st.error("""
    Incorrect category distribution.

    Your dataset must contain:
    - 30 Technology requests
    - 30 Billing requests
    - 30 Account Access requests
    """)

    st.stop()


# ==================================================
# MODEL TRAINING
# ==================================================

try:

    model, accuracy, test_size = train_and_evaluate(
        csv_contents
    )

except Exception:

    st.error(
        "The AI model could not be trained. "
        "Please check the dataset and try again."
    )

    st.stop()


# ==================================================
# DASHBOARD METRICS
# ==================================================

st.markdown('<div class="section-label">OVERVIEW</div>',
            unsafe_allow_html=True)

st.header("Model Dashboard")

st.write(
    "A quick overview of the training dataset and model evaluation."
)

counts = df["category"].value_counts()

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Requests</div>
        <div class="metric-value">90</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Technology</div>
        <div class="metric-value">{counts["Technology"]}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Billing</div>
        <div class="metric-value">{counts["Billing"]}</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Account Access</div>
        <div class="metric-value">{counts["Account Access"]}</div>
    </div>
    """, unsafe_allow_html=True)


st.write("")
st.markdown('<div class="section-label">PERFORMANCE</div>',
            unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Test Accuracy",
        f"{accuracy * 100:.1f}%"
    )

with col2:
    st.metric(
        "Test Examples",
        test_size
    )

with col3:
    st.metric(
        "Training Examples",
        len(df) - test_size
    )

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)

st.divider()


# ==================================================
# CLASSIFICATION INTERFACE
# ==================================================

st.markdown(
    '<div class="section-label">AI CLASSIFICATION</div>',
    unsafe_allow_html=True
)

st.header("Classify a Support Request")

st.write(
    "Enter a support issue below. The AI will analyze the text "
    "and predict its most likely category."
)

st.markdown('<div class="classify-panel">', unsafe_allow_html=True)

user_request = st.text_area(
    "Support Request",
    height=160,
    placeholder=(
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications..."
    ),
    label_visibility="visible"
)

classify_button = st.button(
    "✨  Classify Request",
    use_container_width=True
)

st.markdown('</div>', unsafe_allow_html=True)


if classify_button:

    if not user_request.strip():

        st.warning(
            "Please enter a support request before classifying."
        )

    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]

        category_details = {
            "Technology": ("💻", "Technology"),
            "Billing": ("💳", "Billing"),
            "Account Access": ("🔐", "Account Access")
        }

        emoji, category_name = category_details[prediction]

        st.markdown(f"""
        <div class="result-box">
            <div class="result-title">
                AI PREDICTION RESULT
            </div>
            <div class="result-category">
                {emoji} {category_name}
            </div>
        </div>
        """, unsafe_allow_html=True)


st.divider()


# ==================================================
# EXAMPLE REQUESTS
# ==================================================

st.markdown(
    '<div class="section-label">TRY IT OUT</div>',
    unsafe_allow_html=True
)

st.header("Example Support Requests")

st.write(
    "Here are three examples representing the available categories."
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
    <div class="example-card">
        <div class="example-category">💻 TECHNOLOGY</div>
        <div class="example-text">
            My computer crashes whenever I open several applications.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    st.markdown("""
    <div class="example-card">
        <div class="example-category">💳 BILLING</div>
        <div class="example-text">
            I was charged twice for my monthly subscription.
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:

    st.markdown("""
    <div class="example-card">
        <div class="example-category">🔐 ACCOUNT ACCESS</div>
        <div class="example-text">
            I forgot my password and cannot sign in to my account.
        </div>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# ==================================================
# HOW IT WORKS
# ==================================================

st.markdown(
    '<div class="section-label">ABOUT THE MODEL</div>',
    unsafe_allow_html=True
)

st.header("How It Works")

st.write(
    "HelpDesk AI uses a simple machine learning pipeline "
    "to understand and categorize written support requests."
)

col1, col2, col3, col4 = st.columns(4)

steps = [
    (
        "01",
        "Training Data",
        "Loads 90 fictional requests from your CSV dataset."
    ),
    (
        "02",
        "TF-IDF",
        "Converts written text into numerical features."
    ),
    (
        "03",
        "Logistic Regression",
        "Learns patterns associated with each category."
    ),
    (
        "04",
        "Prediction",
        "Predicts Technology, Billing, or Account Access."
    )
]

for column, step in zip(
    [col1, col2, col3, col4],
    steps
):

    number, title, description = step

    with column:

        st.markdown(f"""
        <div class="step-card">
            <div class="step-number">{number}</div>
            <div class="step-title">{title}</div>
            <div class="step-description">{description}</div>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# DISCLAIMER AND FOOTER
# ==================================================

st.write("")

st.info(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. "
    "Unrelated requests may still receive a category."
)

st.markdown("""
<div class="footer">
    HelpDesk AI · Machine Learning Classroom Prototype
    <br>
    Built with Streamlit, Pandas and Scikit-learn
</div>
""", unsafe_allow_html=True)
