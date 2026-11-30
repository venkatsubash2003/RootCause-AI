
import argparse

import pandas as pd

from rootcause.detection.latency_detector import (
    LatencyAnomalyDetector
)


REQUIRED = {
    "service",
    "operation",
    "trace_id",
    "span_id",
    "started_at_utc",
    "duration_ms",
}


def load_spans(path):
    df = pd.read_csv(path)

    missing = REQUIRED - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df["started_at_utc"] = pd.to_datetime(
        df["started_at_utc"],
        utc=True,
        errors="coerce"
    )

    df["duration_ms"] = pd.to_numeric(
        df["duration_ms"],
        errors="coerce"
    )

    df = df.dropna(subset=list(REQUIRED))

    df = df[df["duration_ms"] >= 0]

    df = df.drop_duplicates(
        subset=["trace_id", "span_id"]
    )

    return df.sort_values("started_at_utc")


def evaluate_services(healthy, faulty):
    """
    Train one detector per service-operation pair.

    Use only healthy observations for training.
    Evaluate on the independent fault-period data.
    """

    # At least 20 training examples and 5 held-out
    # healthy examples after a chronological split.
    MIN_TRAIN = 20
    MIN_TEST = 5

    predictions = []
    summaries = []
    skipped = []

    for (service, operation), group in healthy.groupby(
        ["service", "operation"]
    ):
        group = group.sort_values("started_at_utc")

        split = int(len(group) * 0.7)

        train = group.iloc[:split]
        healthy_test = group.iloc[split:]

        if len(train) < MIN_TRAIN or len(healthy_test) < MIN_TEST:
            skipped.append(
                (service, operation, "insufficient healthy samples")
            )
            continue

        fault_group = faulty[
            (faulty["service"] == service)
            & (faulty["operation"] == operation)
        ]

        if fault_group.empty:
            skipped.append(
                (service, operation, "no fault observations")
            )
            continue

        model = LatencyAnomalyDetector(
            threshold=3.5,
            min_samples=MIN_TRAIN
        )

        model.fit(
            train["duration_ms"].to_numpy()
        )

        for stage, data in [
            ("healthy_test", healthy_test),
            ("faulty", fault_group),
        ]:
            results = data.copy()

            outputs = [
                model.predict(duration)
                for duration in results["duration_ms"]
            ]

            results["is_anomaly"] = [
                bool(p["is_anomaly"])
                for p in outputs
            ]

            results["anomaly_score"] = [
                p["anomaly_score"]
                for p in outputs
            ]

            results["stage"] = stage

            predictions.append(results)

            summaries.append({
                "service": service,
                "operation": operation,
                "stage": stage,
                "observations": len(results),
                "anomalies": int(
                    results["is_anomaly"].sum()
                ),
                "anomaly_rate": (
                    results["is_anomaly"].mean()
                ),
            })

    predictions_df = (
        pd.concat(predictions, ignore_index=True)
        if predictions
        else pd.DataFrame()
    )

    return predictions_df, pd.DataFrame(summaries), skipped


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--healthy", required=True)
    parser.add_argument("--fault", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    healthy = load_spans(args.healthy)
    faulty = load_spans(args.fault)

    # Prevent accidental train/evaluation reuse.
    healthy_ids = set(zip(
        healthy["trace_id"], healthy["span_id"]
    ))

    faulty_ids = set(zip(
        faulty["trace_id"], faulty["span_id"]
    ))

    if healthy_ids & faulty_ids:
        raise ValueError(
            "Healthy and fault datasets share spans"
        )

    if (
        not healthy.empty
        and not faulty.empty
        and healthy["started_at_utc"].max()
        >= faulty["started_at_utc"].min()
    ):
        raise ValueError(
            "Healthy and fault collection periods overlap"
        )

    predictions, summary, skipped = (
        evaluate_services(healthy, faulty)
    )

    print("\nMULTI-SERVICE ANOMALY SUMMARY")
    print("=" * 75)

    if summary.empty:
        print("No eligible service-operation pairs")
    else:
        print(summary.to_string(index=False))

    print("\nSKIPPED OPERATIONS")
    print("=" * 75)

    for service, operation, reason in skipped:
        print(f"{service} / {operation}: {reason}")

    if not predictions.empty:
        predictions.to_csv(args.output, index=False)

        print("\nSaved predictions:", args.output)
    else:
        print("\nNo prediction file generated.")


if __name__ == "__main__":
    main()
