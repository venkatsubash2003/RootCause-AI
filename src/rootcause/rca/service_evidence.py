
import pandas as pd


REQUIRED_COLUMNS = {
    "service",
    "operation",
    "trace_id",
    "span_id",
    "started_at_utc",
    "duration_ms",
    "is_anomaly",
}


def summarize_service_evidence(predictions):
    """
    Aggregate span-level anomaly predictions
    into service-level evidence.

    Important:
    All predictions must come from detectors
    trained for the appropriate operation.
    """

    missing = REQUIRED_COLUMNS - set(
        predictions.columns
    )

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = predictions.copy()

    df["started_at_utc"] = pd.to_datetime(
        df["started_at_utc"],
        utc=True,
        errors="coerce"
    )

    df["duration_ms"] = pd.to_numeric(
        df["duration_ms"],
        errors="coerce"
    )

    # Require explicit boolean predictions.
    if not df["is_anomaly"].map(
        lambda value: isinstance(value, bool)
    ).all():
        raise ValueError(
            "is_anomaly must contain boolean values"
        )

    df = df.dropna(
        subset=[
            "service",
            "operation",
            "trace_id",
            "span_id",
            "started_at_utc",
            "duration_ms",
        ]
    )

    df = df[df["duration_ms"] >= 0]

    df = df.drop_duplicates(
        subset=["trace_id", "span_id"]
    )

    if df.empty:
        return pd.DataFrame(
            columns=[
                "service",
                "total_spans",
                "anomalous_spans",
                "anomaly_rate",
                "first_observation_utc",
                "first_anomaly_utc",
                "max_latency_ms",
            ]
        )

    summaries = []

    for service, group in df.groupby("service"):

        anomalous = group[
            group["is_anomaly"]
        ]

        summaries.append({
            "service": service,
            "total_spans": len(group),
            "anomalous_spans": len(anomalous),
            "anomaly_rate": (
                len(anomalous) / len(group)
            ),
            "first_observation_utc": (
                group["started_at_utc"].min()
            ),
            "first_anomaly_utc": (
                anomalous["started_at_utc"].min()
                if not anomalous.empty
                else pd.NaT
            ),
            "max_latency_ms": (
                group["duration_ms"].max()
            ),
        })

    return (
        pd.DataFrame(summaries)
        .sort_values(
            ["anomaly_rate", "anomalous_spans"],
            ascending=False
        )
        .reset_index(drop=True)
    )
