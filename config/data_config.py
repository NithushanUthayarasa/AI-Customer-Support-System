"""Central configuration for Task 1.1 Dataset Preparation & Data Quality."""

from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directories
RAW_DATA_DIR = PROJECT_ROOT / "raw"
DATA_DIR = PROJECT_ROOT / "data"
SAMPLED_DATA_DIR = DATA_DIR / "sampled"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SPLITS_DATA_DIR = DATA_DIR / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Output Files
SAMPLED_OUTPUT_PATH = SAMPLED_DATA_DIR / "customer_support_4000_raw.csv"
DATA_QUALITY_REPORT_PATH = REPORTS_DIR / "data_quality_report.md"
EDA_REPORT_PATH = REPORTS_DIR / "eda_ml_problem_definition.md"

# Task 2.1 — Intent Labeling Configuration
INTENT_INPUT_DATASET = SAMPLED_OUTPUT_PATH
INTENT_OUTPUT_DATASET = PROCESSED_DATA_DIR / "customer_support_intent_labeled.csv"
INTENT_MANUAL_REVIEW_DATASET = PROCESSED_DATA_DIR / "intent_manual_review_sample.csv"
INTENT_REPORT_PATH = REPORTS_DIR / "intent_labeling_report.md"
VALID_INTENTS = ["Billing", "Technical", "Account", "Service", "General"]

# Task 2.1.1 — Intent Label Audit & Correction Configuration
INTENT_AUDIT_INPUT_DATASET = INTENT_OUTPUT_DATASET
INTENT_AUDIT_OUTPUT_DATASET = PROCESSED_DATA_DIR / "customer_support_intent_labeled_v2.csv"
INTENT_AUDIT_REVIEW_DATASET = PROCESSED_DATA_DIR / "intent_label_audit_review.csv"
INTENT_AUDIT_REPORT_PATH = REPORTS_DIR / "intent_label_audit_report.md"

# Task 2.2 — Sentiment Label Engineering Configuration
SENTIMENT_INPUT_DATASET = INTENT_AUDIT_OUTPUT_DATASET
SENTIMENT_OUTPUT_DATASET = PROCESSED_DATA_DIR / "customer_support_sentiment_labeled.csv"
SENTIMENT_MANUAL_REVIEW_DATASET = PROCESSED_DATA_DIR / "sentiment_manual_review_sample.csv"
SENTIMENT_REPORT_PATH = REPORTS_DIR / "sentiment_labeling_report.md"
VALID_SENTIMENTS = ["Positive", "Neutral", "Negative"]
VALID_SENTIMENT_CONFIDENCES = ["High", "Medium", "Low"]
VALID_SENTIMENT_REASONS = [
    "strong_negative",
    "moderate_negative",
    "positive_feedback",
    "neutral_request",
    "mixed_negative_dominant",
    "mixed_positive_dominant",
    "no_strong_polarity",
    "conflicting_signals",
    "insufficient_evidence",
]

# Task 2.2.1 — Sentiment Label Audit & Correction Configuration
SENTIMENT_AUDIT_INPUT_DATASET = SENTIMENT_OUTPUT_DATASET
SENTIMENT_AUDIT_OUTPUT_DATASET = PROCESSED_DATA_DIR / "customer_support_sentiment_labeled_v2.csv"
SENTIMENT_AUDIT_REVIEW_DATASET = PROCESSED_DATA_DIR / "sentiment_label_audit_review.csv"
SENTIMENT_AUDIT_REPORT_PATH = REPORTS_DIR / "sentiment_label_audit_report.md"

# Task 2.3 — Final Label Validation & Quality Control
LABEL_VALIDATION_REPORT_PATH = REPORTS_DIR / "label_validation_report.md"

# Task 3.1 — Leakage-Safe Grouped ML Split Configuration
ML_DATA_DIR = DATA_DIR / "ml"
ML_TRAIN_PATH = ML_DATA_DIR / "train.csv"
ML_VAL_PATH = ML_DATA_DIR / "validation.csv"
ML_TEST_PATH = ML_DATA_DIR / "test.csv"
ML_SPLIT_METADATA_PATH = ML_DATA_DIR / "split_metadata.json"
ML_SPLIT_REPORT_PATH = REPORTS_DIR / "task_3_1_ml_split_report.md"
NEAR_DUP_THRESHOLD = 0.85
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}

# Task 3.2 — Intent Model Training & Evaluation
INTENT_MODEL_DIR = PROJECT_ROOT / "models" / "intent"
INTENT_MODEL_PATH = INTENT_MODEL_DIR / "intent_model.joblib"
INTENT_VECTORIZER_PATH = INTENT_MODEL_DIR / "intent_vectorizer.joblib"
INTENT_METADATA_PATH = INTENT_MODEL_DIR / "intent_model_metadata.json"
INTENT_REPORTS_DIR = REPORTS_DIR / "intent"
INTENT_MODEL_REPORT_PATH = REPORTS_DIR / "task_3_2_intent_model_report.md"

# Task 3.3 — Sentiment Model Training & Evaluation
SENTIMENT_MODEL_DIR = PROJECT_ROOT / "models" / "sentiment"
SENTIMENT_MODEL_PATH = SENTIMENT_MODEL_DIR / "sentiment_model.joblib"
SENTIMENT_VECTORIZER_PATH = SENTIMENT_MODEL_DIR / "sentiment_vectorizer.joblib"
SENTIMENT_METADATA_PATH = SENTIMENT_MODEL_DIR / "sentiment_model_metadata.json"
SENTIMENT_REPORTS_DIR = REPORTS_DIR / "sentiment"
SENTIMENT_MODEL_REPORT_PATH = REPORTS_DIR / "task_3_3_sentiment_model_report.md"

# Task 3.4 — Priority Model Training & Evaluation
VALID_PRIORITIES = ["Low", "Medium", "High", "Critical"]
PRIORITY_MODEL_DIR = PROJECT_ROOT / "models" / "priority"
PRIORITY_MODEL_PATH = PRIORITY_MODEL_DIR / "priority_model.joblib"
PRIORITY_VECTORIZER_PATH = PRIORITY_MODEL_DIR / "priority_vectorizer.joblib"
PRIORITY_METADATA_PATH = PRIORITY_MODEL_DIR / "priority_model_metadata.json"
PRIORITY_REPORTS_DIR = REPORTS_DIR / "priority"
PRIORITY_MODEL_REPORT_PATH = REPORTS_DIR / "task_3_4_priority_model_report.md"

# Sampling Parameters
RANDOM_STATE = 42
SAMPLE_SIZE = 4000
STRATIFY_COLUMN = "Ticket Type"
ID_COLUMN = "Ticket ID"

# Expected Schema & Semantic Types
EXPECTED_SEMANTIC_TYPES = {
    "Ticket ID": "identifier",
    "Customer Name": "text",
    "Customer Email": "identifier/PII",
    "Customer Age": "numerical",
    "Customer Gender": "categorical",
    "Product Purchased": "categorical/text",
    "Date of Purchase": "date",
    "Ticket Type": "categorical",
    "Ticket Subject": "text",
    "Ticket Description": "text",
    "Ticket Status": "categorical",
    "Resolution": "text",
    "Ticket Priority": "categorical",
    "Ticket Channel": "categorical",
    "First Response Time": "numerical/time",
    "Time to Resolution": "numerical/time",
    "Customer Satisfaction Rating": "numerical",
}

# Columns of Interest for Specific Checks
TEXT_COLUMNS = ["Ticket Subject", "Ticket Description"]
CATEGORICAL_COLUMNS = [
    "Ticket Type",
    "Ticket Priority",
    "Ticket Status",
    "Ticket Channel",
    "Customer Gender",
    "Product Purchased",
]
NUMERICAL_COLUMNS = [
    "Customer Age",
    "Customer Satisfaction Rating",
    "First Response Time",
    "Time to Resolution",
]

# Missing-value string representations to inspect
MISSING_STRING_REPRESENTATIONS = ["", " ", "N/A", "NA", "null", "None"]

# PII & Leakage Policy Definitions
PII_COLUMNS = ["Customer Name", "Customer Email", "Ticket ID"]
LEAKAGE_COLUMNS = [
    "Ticket Type",
    "Ticket Priority",
    "Resolution",
    "Ticket Status",
    "First Response Time",
    "Time to Resolution",
    "Customer Satisfaction Rating",
]
