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
