"""Executable entry point for Task 1.1: Dataset Preparation & Data Quality."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when executed as `python src/data/run_data_preparation.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.data_config import (
    DATA_QUALITY_REPORT_PATH,
    RANDOM_STATE,
    SAMPLE_SIZE,
    SAMPLED_OUTPUT_PATH,
    STRATIFY_COLUMN,
)
from src.data.data_quality import (
    analyze_categorical_values,
    analyze_duplicates,
    analyze_missing_values,
    analyze_numerical_values,
    analyze_text_quality,
    assess_pii_and_leakage,
)
from src.data.load_data import compute_file_sha256, inspect_schema, load_dataset
from src.data.sample_data import (
    calculate_proportional_allocation,
    check_reproducibility,
    sample_by_ticket_type,
    save_sampled_dataset,
    validate_sample,
)


def _format_markdown_report(results: dict[str, Any]) -> str:
    """Render the complete Task 1.1 data-quality and sampling report in Markdown."""
    meta = results["metadata"]
    schema = results["schema"]
    missing = results["missing"]
    dups = results["duplicates"]
    text = results["text_quality"]
    cats = results["categorical"]
    nums = results["numerical"]
    pii_leak = results["pii_leakage"]
    val = results["validation"]
    repro = results["reproducible"]
    raw_preserved = results["raw_preserved"]

    lines: list[str] = [
        "# Task 1.1 — Dataset Preparation & Data Quality Report",
        "",
        "## 1. Dataset Overview",
        "",
        f"- **Source Dataset:** `{meta['source_filename']}`",
        f"- **Source Path:** `{meta['source_path']}`",
        f"- **Original Row Count:** {meta['row_count']:,}",
        f"- **Original Column Count:** {meta['column_count']}",
        f"- **SHA-256 (Before):** `{meta['sha256_before']}`",
        f"- **SHA-256 (After):** `{results['sha256_after']}`",
        "",
        "### Schema & Data-Type Validation",
        "",
        "| Column | Found | Data Type | Expected Semantic Type | Assessment | Missing % |",
        "|---|---|---|---|---|---:|",
    ]
    for col_info in schema["columns"]:
        lines.append(
            f"| {col_info['column']} | {col_info['found']} | `{col_info['dtype']}` | "
            f"{col_info['expected_semantic_type']} | {col_info['type_assessment']} | {col_info['missing_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Missing-Value Analysis",
            "",
            f"- **Total Rows:** {missing['total_rows']:,}",
            f"- **Total Missing Cells:** {missing['total_missing_cells']:,}",
            f"- **Columns with Missing Values:** {missing['columns_with_missing']}",
            "",
            "| Column | Total Rows | Missing Count | Missing % |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in missing["per_column"]:
        lines.append(
            f"| {row['column']} | {row['total_rows']:,} | {row['missing_count']:,} | {row['missing_pct']:.2f}% |"
        )

    if missing["string_marker_hits"]:
        lines.extend(["", "### String-Encoded Missing Markers Detected", ""])
        for hit in missing["string_marker_hits"]:
            lines.append(f"- `{hit['column']}`: {hit['markers']}")
    else:
        lines.extend(
            [
                "",
                "- **String-Encoded Missing Markers (`\"\"`, `\" \"`, `\"N/A\"`, `\"NA\"`, `\"null\"`, `\"None\"`):** None detected in non-null text fields.",
            ]
        )

    tid_dup = dups["ticket_id_duplicates"]
    txt_dup = dups["subject_description_duplicates"]
    lines.extend(
        [
            "",
            "## 3. Duplicate Analysis",
            "",
            f"- **Exact Duplicate Rows:** {dups['exact_duplicate_rows']:,} ({dups['exact_duplicate_pct']:.2f}%)",
            f"- **Total Ticket IDs:** {tid_dup.get('total_ids', 0):,}",
            f"- **Unique Ticket IDs:** {tid_dup.get('unique_ids', 0):,}",
            f"- **Duplicate Ticket ID Values:** {tid_dup.get('duplicate_id_values', 0):,}",
            f"- **Records Affected by Duplicate Ticket IDs:** {tid_dup.get('affected_records', 0):,}",
            f"- **Duplicated `Ticket Subject` + `Ticket Description` Combinations:** {txt_dup.get('duplicated_combinations', 0):,}",
            f"- **Records Affected by Duplicate Text Combinations:** {txt_dup.get('affected_records', 0):,}",
        ]
    )

    if txt_dup.get("top_duplicate_groups"):
        lines.extend(
            [
                "",
                "### Top Repeated `Ticket Subject` + `Ticket Description` Groups",
                "",
                "| Subject | Description Preview | Count |",
                "|---|---|---:|",
            ]
        )
        for grp in txt_dup["top_duplicate_groups"]:
            subj = grp["subject"].replace("|", "\\|")
            desc = grp["description_preview"].replace("\n", " ").replace("|", "\\|")
            lines.append(f"| {subj} | {desc}... | {grp['count']} |")

    lines.extend(
        [
            "",
            "## 4. Text Quality",
            "",
            "| Field | Missing | Empty (`\"\"`) | Whitespace-Only | Char Min | Char Max | Char Mean | Char Median | Word Min | Word Max | Word Mean | Word Median | Extremely Short |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for col_name, stats in text.items():
        cl = stats["char_length"]
        wc = stats["word_count"]
        lines.append(
            f"| {col_name} | {stats['missing_count']} | {stats['empty_string_count']} | "
            f"{stats['whitespace_only_count']} | {cl['min']} | {cl['max']} | {cl['mean']:.2f} | "
            f"{cl['median']:.2f} | {wc['min']} | {wc['max']} | {wc['mean']:.2f} | "
            f"{wc['median']:.2f} | {stats['extremely_short_count']} (<{stats['short_threshold_chars']} chars) |"
        )

    lines.extend(["", "## 5. Categorical Analysis", ""])
    for col_name, cat_info in cats.items():
        lines.append(
            f"### {col_name} (Unique: {cat_info['unique_count']}, Missing: {cat_info['missing_count']})"
        )
        lines.append("")
        lines.append("| Value | Count | Percentage |")
        lines.append("|---|---:|---:|")
        dist = cat_info["distribution"]
        # Show full table for compact categoricals; top 15 for high-cardinality like Product Purchased
        display_rows = dist if len(dist) <= 15 else dist[:15]
        for item in display_rows:
            val_esc = item["value"].replace("|", "\\|")
            lines.append(f"| {val_esc} | {item['count']:,} | {item['percentage']:.2f}% |")
        if len(dist) > 15:
            lines.append(f"| *... ({len(dist) - 15} additional values)* | — | — |")
        lines.append("")

    lines.extend(["## 6. Numerical Validation", ""])
    if nums["numeric_fields"]:
        lines.extend(
            [
                "| Field | Count | Missing | Mean | Median | Std | Min | P25 | P75 | Max | Validation Notes |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for col_name, nstats in nums["numeric_fields"].items():
            notes = "; ".join(nstats["validation_notes"])
            lines.append(
                f"| {col_name} | {nstats['count']:,} | {nstats['missing_count']:,} | "
                f"{nstats['mean']} | {nstats['median']} | {nstats['std']} | {nstats['min']} | "
                f"{nstats['p25']} | {nstats['p75']} | {nstats['max']} | {notes} |"
            )
        lines.append("")

    if nums["time_fields"]:
        lines.extend(
            [
                "### Timestamp / Time Fields",
                "",
                "| Field | Raw Dtype | Non-Null | Missing | Parsed Valid | Unparseable | Min Timestamp | Max Timestamp |",
                "|---|---|---:|---:|---:|---:|---|---|",
            ]
        )
        for col_name, tstats in nums["time_fields"].items():
            lines.append(
                f"| {col_name} | `{tstats['raw_dtype']}` | {tstats['non_null_count']:,} | "
                f"{tstats['missing_count']:,} | {tstats['parsed_valid_timestamps']:,} | "
                f"{tstats['unparseable_count']} | {tstats['min_timestamp']} | {tstats['max_timestamp']} |"
            )
        lines.append("")

    if nums["cross_field_time_checks"]:
        cf = nums["cross_field_time_checks"]
        lines.extend(
            [
                "### Cross-Field Time Consistency Check",
                "",
                f"- **Rows with both `First Response Time` and `Time to Resolution`:** {cf['both_timestamps_present']:,}",
                f"- **Records where `Time to Resolution` < `First Response Time` (negative duration):** "
                f"{cf['negative_resolution_duration_count']:,} ({cf['negative_resolution_duration_pct']:.2f}%)",
                f"- **Observed Duration Range (hours):** {cf['min_duration_hours']} to {cf['max_duration_hours']}",
                "",
            ]
        )

    lines.extend(
        [
            "## 7. PII Review",
            "",
            "| Field | Present | Category | Feature Policy |",
            "|---|---|---|---|",
        ]
    )
    for item in pii_leak["pii_fields"]:
        lines.append(
            f"| {item['column']} | {item['present']} | {item['category']} | {item['policy']} |"
        )

    lines.extend(
        [
            "",
            "## 8. Leakage Review",
            "",
            f"- **Primary Future ML Input Features:** `{' + '.join(pii_leak['primary_ml_inputs'])}`",
            "",
            "| Field | Present | Leakage Risk & Policy |",
            "|---|---|---|",
        ]
    )
    for item in pii_leak["leakage_fields"]:
        lines.append(f"| {item['column']} | {item['present']} | {item['risk']} |")

    lines.extend(
        [
            "",
            "## 9. Sampling Method",
            "",
            "- **Method:** Proportional stratified random sampling without replacement by original `Ticket Type`.",
            "- **Proportional Formula:** `n_i = (N_i / N) * 4000`",
            "- **Integer Allocation:** Largest-remainder method (`floor(n_i)` + remaining slots assigned to largest decimal remainders).",
            f"- **Random Seed:** `random_state = {RANDOM_STATE}`",
            f"- **Target Sample Size:** {SAMPLE_SIZE:,}",
            f"- **Output Path:** `data/sampled/customer_support_4000_raw.csv`",
            "",
            "## 10. Sampling Allocation",
            "",
            "| Ticket Type | Original Count | Original % | Calculated Allocation | Final Sample | Sample % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in val["distribution"]:
        lines.append(
            f"| {row['ticket_type']} | {row['original_count']:,} | {row['original_pct']:.2f}% | "
            f"{row['calculated_allocation']:.4f} | {row['final_sample']:,} | {row['sample_pct']:.2f}% |"
        )

    sdups = val["sample_duplicates"]
    lines.extend(
        [
            "",
            "## 11. Final Validation",
            "",
            f"- Exactly 4,000 rows: {'PASS' if val['exactly_expected_size'] else 'FAIL'} ({val['selected_rows']:,})",
            f"- Unique selected rows: {'PASS' if val['all_selected_rows_unique'] else 'FAIL'} ({val['unique_selected_rows']:,})",
            f"- Sampled Ticket IDs unique: {'YES' if val['ticket_id_unique'] else 'NO'}",
            f"- Proportional sampling: {'PASS' if val['proportional_match'] else 'FAIL'}",
            f"- Reproducibility test: {'PASS' if repro else 'FAIL'}",
            f"- Original dataset preserved: {'PASS' if raw_preserved else 'FAIL'}",
            f"- Original raw dataset modified: {'NO' if raw_preserved else 'YES'}",
            "",
            "### Sampled Dataset Duplicate Recheck",
            "",
            f"- Exact duplicate rows in sample: {sdups['exact_duplicate_rows']}",
            f"- Duplicate Ticket IDs in sample: {sdups['duplicate_ticket_ids']}",
            f"- Duplicate `Ticket Subject` + `Ticket Description` in sample: {sdups['duplicate_subject_description']}",
            "",
            "## 12. Task 1.1 Conclusion",
            "",
            "The raw dataset (`customer_support_tickets.csv`, 8,469 rows, 17 columns) has been validated without modification, "
            "all data-quality, PII, and ML leakage findings are documented, and a reproducible, proportionally stratified "
            "4,000-ticket raw sample has been saved to `data/sampled/customer_support_4000_raw.csv`. "
            "The dataset foundation is **ready for Task 1.2**.",
            "",
        ]
    )
    return "\n".join(lines)


def run_task_1_1() -> dict[str, Any]:
    """Execute the end-to-end Task 1.1 data preparation and quality pipeline."""
    df, metadata = load_dataset()
    schema = inspect_schema(df)
    missing = analyze_missing_values(df)
    duplicates = analyze_duplicates(df)
    text_quality = analyze_text_quality(df)
    categorical = analyze_categorical_values(df)
    numerical = analyze_numerical_values(df)
    pii_leakage = assess_pii_and_leakage(df)

    exact_allocations, final_allocations = calculate_proportional_allocation(
        df, stratify_col=STRATIFY_COLUMN, sample_size=SAMPLE_SIZE
    )
    sampled_df = sample_by_ticket_type(
        df, final_allocations, stratify_col=STRATIFY_COLUMN, random_state=RANDOM_STATE
    )
    validation = validate_sample(
        df,
        sampled_df,
        exact_allocations,
        final_allocations,
        stratify_col=STRATIFY_COLUMN,
        expected_size=SAMPLE_SIZE,
    )
    reproducible = check_reproducibility(
        df, final_allocations, stratify_col=STRATIFY_COLUMN, random_state=RANDOM_STATE
    )
    output_path = save_sampled_dataset(sampled_df, SAMPLED_OUTPUT_PATH)

    sha256_after = compute_file_sha256(Path(metadata["source_path"]))
    raw_preserved = sha256_after == metadata["sha256_before"]

    results: dict[str, Any] = {
        "metadata": metadata,
        "schema": schema,
        "missing": missing,
        "duplicates": duplicates,
        "text_quality": text_quality,
        "categorical": categorical,
        "numerical": numerical,
        "pii_leakage": pii_leakage,
        "exact_allocations": exact_allocations,
        "final_allocations": final_allocations,
        "validation": validation,
        "reproducible": reproducible,
        "output_path": str(output_path),
        "sha256_after": sha256_after,
        "raw_preserved": raw_preserved,
    }

    DATA_QUALITY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_markdown = _format_markdown_report(results)
    DATA_QUALITY_REPORT_PATH.write_text(report_markdown, encoding="utf-8")

    return results


if __name__ == "__main__":
    summary = run_task_1_1()
    print(f"Loaded: {summary['metadata']['row_count']} rows, {summary['metadata']['column_count']} cols")
    print(f"Sampled: {summary['validation']['selected_rows']} rows -> {summary['output_path']}")
    print(f"Report: {DATA_QUALITY_REPORT_PATH}")
    print(f"Reproducible: {'PASS' if summary['reproducible'] else 'FAIL'}")
    print(f"Raw preserved: {'PASS' if summary['raw_preserved'] else 'FAIL'}")
