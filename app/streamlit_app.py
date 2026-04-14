import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
import altair as alt

st.set_page_config(page_title="SafeVision Dashboard", layout="wide")

SUMMARY_PATH = Path("outputs/summary/summary.csv")


@st.cache_data
def load_summary():
    if not SUMMARY_PATH.exists():
        return None
    return pd.read_csv(SUMMARY_PATH)


@st.cache_data
def load_csv_if_exists(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def metric_card(label, value, delta=None):
    st.metric(label=label, value=value, delta=delta)


def build_curve_chart(df, x_col, y_col, clean_value, title, y_title):
    curve_df = df[[x_col, y_col]].copy()
    curve_df["series"] = "selected corruption"

    baseline_df = pd.DataFrame({
        x_col: sorted(df[x_col].unique()),
        y_col: [clean_value] * len(df[x_col].unique()),
        "series": ["clean baseline"] * len(df[x_col].unique())
    })

    combined_df = pd.concat([curve_df, baseline_df], ignore_index=True)

    chart = alt.Chart(combined_df).mark_line(point=True).encode(
        x=alt.X(f"{x_col}:Q", title="Severity"),
        y=alt.Y(
            f"{y_col}:Q",
            title=y_title,
            scale=alt.Scale(
                domain=[
                    float(min(combined_df[y_col].min(), clean_value) * 0.95),
                    float(max(combined_df[y_col].max(), clean_value) * 1.03)
                ]
            )
        ),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(
                domain=["selected corruption", "clean baseline"],
                range=["#7ec8ff", "#ffcc66"]
            ),
            legend=alt.Legend(title=None, orient="top")
        ),
        strokeDash=alt.condition(
            alt.datum.series == "clean baseline",
            alt.value([6, 4]),
            alt.value([1, 0])
        ),
        tooltip=["series:N", x_col, y_col]
    ).properties(
        title=title,
        height=280
    )

    return chart


def main():
    st.title("SafeVision Dashboard")
    st.write("Robustness and calibration analysis for GTSRB under visual corruptions.")

    summary_df = load_summary()

    if summary_df is None:
        st.error("Summary file not found. Please run summarize_results.py first.")
        return

    clean_df = summary_df[summary_df["corruption"] == "none"]
    if clean_df.empty:
        st.error("Clean baseline not found in summary data.")
        return

    clean_row = clean_df.iloc[0]

    st.sidebar.header("Controls")

    corruption_options = sorted([c for c in summary_df["corruption"].unique() if c != "none"])
    selected_corruption = st.sidebar.selectbox("Select corruption", corruption_options)

    available_severities = sorted(
        summary_df[summary_df["corruption"] == selected_corruption]["severity"].dropna().unique().tolist()
    )
    selected_severity = st.sidebar.selectbox("Select severity", available_severities)

    selected_df = summary_df[
        (summary_df["corruption"] == selected_corruption) &
        (summary_df["severity"] == selected_severity)
    ]

    if selected_df.empty:
        st.warning("No data found for selected corruption and severity.")
        return

    selected_row = selected_df.iloc[0]

    # Top summary box
    st.subheader("Quick Interpretation")
    acc_drop = selected_row["accuracy_drop"]
    ece_inc = selected_row["ece_increase"] if pd.notna(selected_row["ece_increase"]) else None

    severity_comment = "low impact"
    if acc_drop > 0.30:
        severity_comment = "high impact"
    elif acc_drop > 0.10:
        severity_comment = "moderate impact"

    interpretation_text = (
        f"For **{selected_corruption}** at **severity {int(selected_severity)}**, "
        f"accuracy changes from **{clean_row['accuracy']:.4f}** to **{selected_row['accuracy']:.4f}** "
        f"(drop: **{acc_drop:.4f}**). "
    )

    if ece_inc is not None:
        interpretation_text += (
            f"ECE changes from **{clean_row['ece']:.4f}** to **{selected_row['ece']:.4f}** "
            f"(increase: **{ece_inc:+.4f}**). "
        )

    interpretation_text += f"Overall impact level: **{severity_comment}**."
    st.info(interpretation_text)

    # Section 1: Clean vs selected metrics
    st.subheader("Clean vs Selected Condition")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Clean Baseline")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Accuracy", f"{clean_row['accuracy']:.4f}")
        with c2:
            metric_card("Macro F1", f"{clean_row['macro_f1']:.4f}")
        with c3:
            metric_card("Avg Confidence", f"{clean_row['avg_confidence']:.4f}")
        with c4:
            metric_card("ECE", f"{clean_row['ece']:.4f}")

    with col2:
        st.markdown(f"### {selected_corruption} (severity {int(selected_severity)})")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Accuracy", f"{selected_row['accuracy']:.4f}", delta=f"-{selected_row['accuracy_drop']:.4f}")
        with c2:
            metric_card("Macro F1", f"{selected_row['macro_f1']:.4f}", delta=f"-{selected_row['macro_f1_drop']:.4f}")
        with c3:
            metric_card("Avg Confidence", f"{selected_row['avg_confidence']:.4f}", delta=f"-{selected_row['confidence_drop']:.4f}")
        with c4:
            if "ece_increase" in selected_row and pd.notna(selected_row["ece_increase"]):
                metric_card("ECE", f"{selected_row['ece']:.4f}", delta=f"{selected_row['ece_increase']:+.4f}")
            else:
                metric_card("ECE", f"{selected_row['ece']:.4f}")

    # Section 2: Severity curves
    st.subheader("Severity Curves")

    corruption_curve_df = summary_df[summary_df["corruption"] == selected_corruption].sort_values("severity")

    st.altair_chart(
        build_curve_chart(
            corruption_curve_df,
            "severity",
            "accuracy",
            clean_row["accuracy"],
            "Accuracy vs Severity",
            "Accuracy"
        ),
        use_container_width=True
    )

    st.altair_chart(
        build_curve_chart(
            corruption_curve_df,
            "severity",
            "macro_f1",
            clean_row["macro_f1"],
            "Macro F1 vs Severity",
            "Macro F1"
        ),
        use_container_width=True
    )

    st.altair_chart(
        build_curve_chart(
            corruption_curve_df,
            "severity",
            "avg_confidence",
            clean_row["avg_confidence"],
            "Average Confidence vs Severity",
            "Avg Confidence"
        ),
        use_container_width=True
    )

    st.altair_chart(
        build_curve_chart(
            corruption_curve_df,
            "severity",
            "ece",
            clean_row["ece"],
            "ECE vs Severity",
            "ECE"
        ),
        use_container_width=True
    )

    # Section 3: Severity 2 overview
    st.subheader("Severity 2 Overview")
    severity2_df = summary_df[(summary_df["severity"] == 2) | (summary_df["corruption"] == "none")].copy()
    severity2_df["display_name"] = severity2_df.apply(
        lambda row: "clean" if row["corruption"] == "none" else f"{row['corruption']}_s{int(row['severity'])}",
        axis=1
    )
    
    severity2_df["sort_order"] = severity2_df["display_name"].apply(lambda x: 0 if x == "clean" else 1)
    severity2_df = severity2_df.sort_values(by=["sort_order", "display_name"]).drop(columns=["sort_order"])

    overview_cols = [
        "display_name", "accuracy", "macro_f1", "avg_confidence", "ece"
    ]
    st.dataframe(
        severity2_df[overview_cols].rename(columns={
            "display_name": "Condition",
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
            "avg_confidence": "Avg Confidence",
            "ece": "ECE"
        }),
        use_container_width=True
    )

    # Section 4: Failure analysis
    st.subheader("Failure Analysis")

    folder = Path(f"outputs/{selected_corruption}_s{int(selected_severity)}")

    high_conf_wrong_path = folder / "high_confidence_wrong.csv"
    class_failure_path = folder / "class_failure_counts.csv"
    predicted_failure_path = folder / "predicted_failure_counts.csv"

    high_conf_wrong_df = load_csv_if_exists(high_conf_wrong_path)
    class_failure_df = load_csv_if_exists(class_failure_path)
    predicted_failure_df = load_csv_if_exists(predicted_failure_path)

    if high_conf_wrong_df is not None:
        st.markdown("#### High-Confidence Wrong Predictions")
        st.dataframe(high_conf_wrong_df, use_container_width=True)
    else:
        st.info(
            "Failure analysis artifacts are not available for this selected condition yet. "
            "They are currently most useful for selected runs such as noise_s2 and occlusion_s2."
        )

    col_a, col_b = st.columns(2)

    with col_a:
        if class_failure_df is not None:
            st.markdown("#### Class Failure Counts")
            st.dataframe(class_failure_df, use_container_width=True)
        else:
            st.info("No class failure count file available for this condition.")

    with col_b:
        if predicted_failure_df is not None:
            st.markdown("#### Predicted Failure Counts")
            st.dataframe(predicted_failure_df, use_container_width=True)
        else:
            st.info("No predicted failure count file available for this condition.")

    # Section 5: Selected row details
    st.subheader("Selected Row Details")

    display_row = selected_df.rename(columns={
        "condition": "Condition",
        "accuracy": "Accuracy",
        "macro_f1": "Macro F1",
        "avg_confidence": "Avg Confidence",
        "ece": "ECE",
        "corruption": "Corruption",
        "severity": "Severity",
        "accuracy_drop": "Accuracy Drop",
        "macro_f1_drop": "Macro F1 Drop",
        "confidence_drop": "Confidence Drop",
        "ece_increase": "ECE Increase"
    })
    st.dataframe(display_row, use_container_width=True)


if __name__ == "__main__":
    main()