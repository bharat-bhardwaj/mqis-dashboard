import pandas as pd
import database

def get_today_summary():
    rows = database.get_today()

    if not rows:
        return None

    df = pd.DataFrame(rows, columns=[
        "id", "timestamp", "line_id", "defect_type",
        "severity", "confidence", "rejected"
    ])

    total = len(df)
    total_rejected = int(df["rejected"].sum())
    total_passed = total - total_rejected
    overall_rate = round(total_rejected / total * 100, 1) if total > 0 else 0

    by_line = df.groupby("line_id").agg(
        inspected=("id", "count"),
        rejected=("rejected", "sum")
    ).reset_index()

    by_line["rejection_rate"] = (
        by_line["rejected"] / by_line["inspected"] * 100
    ).round(1)

    by_line["status"] = by_line["rejection_rate"].apply(
        lambda r: "CRITICAL" if r > 10 else
                  "WARNING" if r > 5 else "NORMAL"
    )

    defective_df = df[df["defect_type"] != "none"]
    by_type = defective_df["defect_type"].value_counts().to_dict()

    by_severity = defective_df["severity"].value_counts().to_dict()

    df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
    by_hour = df[df["rejected"] == 1].groupby(
        "hour"
    )["rejected"].sum().to_dict()

    peak_hour = (
        max(by_hour, key=by_hour.get)
        if by_hour else "N/A"
    )

    return {
        "total_inspected": total,
        "total_rejected": total_rejected,
        "total_passed": total_passed,
        "overall_rejection_rate": overall_rate,
        "by_line": by_line.to_dict("records"),
        "by_type": by_type,
        "by_severity": by_severity,
        "by_hour": by_hour,
        "peak_hour": peak_hour
    }