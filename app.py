import os
import glob
import random

import streamlit as st
import cv2
import pandas as pd

import database
import analytics
import rag
import detector

# ── Page Setup (must be the first Streamlit call) ─────
st.set_page_config(
    page_title="Metal Nut QA Dashboard",
    page_icon="🔩",
    layout="wide"
)

# ── Initialize ────────────────────────────────────────
database.init()
rag.build_knowledge_base()

st.title("🔩 Metal Nut Manufacturing QA Dashboard")
st.caption(
    "Real-time defect detection · Automatic rejection logging · AI shift reporting"
)

# ── Load Images ───────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "metal_nut")


def images_in(*parts):
    return glob.glob(os.path.join(DATA_DIR, *parts, "*.png"))


good_images = images_in("train", "good") + images_in("test", "good")
defect_images = (
    images_in("test", "bent") +
    images_in("test", "color") +
    images_in("test", "flip") +
    images_in("test", "scratch")
)

# ── Sidebar ───────────────────────────────────────────
st.sidebar.header("Inspection Controls")

line_id = st.sidebar.selectbox(
    "Select Production Line",
    ["Line_1", "Line_2", "Line_3"]
)

st.sidebar.divider()

if st.sidebar.button(
    "🔍 Inspect Next Item",
    use_container_width=True
):
    if good_images and defect_images:
        # pick 3 defective + 2 good, then choose one (about 60% defective)
        pool = (
            random.sample(defect_images, min(3, len(defect_images))) +
            random.sample(good_images, min(2, len(good_images)))
        )
        img_path = random.choice(pool)

        result_img, defects, rejected = detector.detect_defects(
            img_path, line_id
        )

        st.session_state["result_img"] = result_img
        st.session_state["defects"] = defects
        st.session_state["rejected"] = rejected
        st.session_state["img_path"] = img_path
    else:
        st.sidebar.error(
            "No images found. Check data/metal_nut folder."
        )

st.sidebar.divider()

if st.sidebar.button(
    "🗑️ Clear All Data",
    use_container_width=True
):
    database.clear_today()
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.sidebar.success("Data cleared successfully")
    st.rerun()

st.sidebar.divider()
st.sidebar.info(
    "💡 Tip: Run 20–30 inspections across "
    "different lines before generating a report"
)

# ── Main Layout ───────────────────────────────────────
col_left, col_right = st.columns([1.3, 1])

# LEFT — Detection Result
with col_left:
    st.subheader("Inspection View")

    if "result_img" in st.session_state:
        img_rgb = cv2.cvtColor(
            st.session_state["result_img"],
            cv2.COLOR_BGR2RGB
        )
        st.image(img_rgb, use_container_width=True)

        if st.session_state["rejected"]:
            defects = st.session_state["defects"]
            st.error(
                f"**ITEM REJECTED** — "
                f"{len(defects)} defect(s) detected"
            )
            for d in defects:
                icon = (
                    "🔴" if d["severity"] == "high" else
                    "🟠" if d["severity"] == "medium" else
                    "🟡"
                )
                st.write(
                    f"{icon} **{d['defect_type'].upper()}** "
                    f"· severity: **{d['severity']}** "
                    f"· confidence: **{d['confidence']:.0%}**"
                )
        else:
            st.success(
                "**ITEM PASSED** — No defects detected"
            )
    else:
        st.info(
            "Click **Inspect Next Item** in the sidebar to begin."
        )

# RIGHT — Live Stats
with col_right:
    st.subheader("Today's Statistics")

    summary = analytics.get_today_summary()

    if summary:
        m1, m2, m3 = st.columns(3)
        m1.metric("Inspected", summary["total_inspected"])
        m2.metric("Rejected",  summary["total_rejected"])
        m3.metric(
            "Rejection Rate",
            f"{summary['overall_rejection_rate']}%"
        )

        st.divider()
        st.subheader("Line Status")

        for line in summary["by_line"]:
            status = line["status"]
            icon = (
                "🔴" if status == "CRITICAL" else
                "🟠" if status == "WARNING" else
                "🟢"
            )
            st.write(
                f"{icon} **{line['line_id']}** — "
                f"{line['inspected']} inspected, "
                f"{line['rejected']} rejected "
                f"({line['rejection_rate']}%) — **{status}**"
            )

        st.divider()

        if summary["by_type"]:
            st.subheader("Defects by Type")
            chart_df = pd.DataFrame(
                list(summary["by_type"].items()),
                columns=["Defect", "Count"]
            ).set_index("Defect")
            st.bar_chart(chart_df)

    else:
        st.info(
            "No inspections yet. "
            "Start inspecting to see live statistics."
        )

# ── Inspection Log ────────────────────────────────────
st.divider()
st.subheader("📋 Inspection Log")

rows = database.get_all()
if rows:
    log_df = pd.DataFrame(rows, columns=[
        "ID", "Timestamp", "Line",
        "Defect Type", "Severity",
        "Confidence", "Rejected"
    ])
    log_df["Result"] = log_df["Rejected"].apply(
        lambda x: "❌ REJECTED" if x else "✅ PASSED"
    )
    log_df["Timestamp"] = pd.to_datetime(
        log_df["Timestamp"]
    ).dt.strftime("%H:%M:%S")
    log_df["Confidence"] = log_df["Confidence"].apply(
        lambda x: f"{x:.0%}"
    )
    st.dataframe(
        log_df[[
            "Timestamp", "Line", "Defect Type",
            "Severity", "Confidence", "Result"
        ]],
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No events logged yet.")

# ── AI Report Section ─────────────────────────────────
st.divider()
st.subheader("🤖 AI Quality Assistant")
st.caption(
    "Type 'give me report of today' for a full shift report, "
    "or ask any specific question about production."
)

user_input = st.text_input(
    "Ask the AI assistant",
    placeholder="give me report of today",
    label_visibility="collapsed"
)

btn1, btn2, _ = st.columns([1.2, 1.2, 4])

with btn1:
    full_report_btn = st.button(
        "📋 Full Shift Report",
        use_container_width=True
    )
with btn2:
    question_btn = st.button(
        "💬 Ask Question",
        use_container_width=True
    )

# Generate full report
if full_report_btn or (
    user_input and
    any(w in user_input.lower() for w in
        ["report", "today", "summary", "status"])
):
    summary = analytics.get_today_summary()
    if not summary:
        st.warning(
            "No inspection data yet. "
            "Run some inspections first."
        )
    else:
        with st.spinner(
            "Analyzing data and generating report... "
            "takes 20–30 seconds"
        ):
            report = rag.generate_report(summary)

        st.markdown("---")
        st.markdown("### 📋 Shift Report")
        st.markdown(report)

# Answer specific question
elif question_btn and user_input:
    summary = analytics.get_today_summary()
    with st.spinner("Thinking..."):
        answer = rag.answer_question(user_input, summary)
    st.markdown("---")
    st.markdown("### 💬 Answer")
    st.markdown(answer)