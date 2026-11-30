
from pathlib import Path

import networkx as nx
import pandas as pd

from rootcause.rca.service_evidence import (
    summarize_service_evidence
)
from rootcause.rca.dependency_correlation import (
    correlate_dependencies
)
from rootcause.rca.root_cause_ranker import (
    rank_root_causes
)


INPUT_PATH = Path(
    "data/processed/model_comparison.csv"
)

OUTPUT_PATH = Path(
    "data/processed/incident_validation.csv"
)


def load_predictions(path):
    """
    Load existing detector predictions.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Missing comparison file: {path}"
        )

    df = pd.read_csv(path)

    required = {
        "stage",
        "service",
        "operation",
        "trace_id",
        "span_id",
        "started_at_utc",
        "duration_ms",
        "zscore_anomaly",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df["is_anomaly"] = (
        df["zscore_anomaly"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
        })
    )

    if df["is_anomaly"].isna().any():
        raise ValueError(
            "Invalid anomaly predictions"
        )

    return df


def evaluate_stage(df, stage):
    """
    Calculate service-level evidence for one stage.
    """

    subset = df[
        df["stage"] == stage
    ].copy()

    if subset.empty:
        raise ValueError(
            f"No observations for stage: {stage}"
        )

    return summarize_service_evidence(subset)


def validate_incident(df):
    """
    Run the RCA modules on actual detector output.

    A graph containing only observed services
    is a compatibility check, not dependency
    validation.
    """

    healthy = evaluate_stage(df, "healthy")
    faulty = evaluate_stage(df, "faulty")
    recovery = evaluate_stage(df, "recovery")

    print("\nHEALTHY EVIDENCE")
    print("=" * 60)
    print(healthy.to_string(index=False))

    print("\nFAULT EVIDENCE")
    print("=" * 60)
    print(faulty.to_string(index=False))

    print("\nRECOVERY EVIDENCE")
    print("=" * 60)
    print(recovery.to_string(index=False))

    # Temporary graph for integration testing.
    # It has nodes but NO dependency edges.
    graph = nx.DiGraph()

    graph.add_nodes_from(
        faulty["service"].tolist()
    )

    correlations = correlate_dependencies(
        graph,
        faulty
    )

    ranking = rank_root_causes(
        faulty,
        correlations
    )

    print("\nRCA INTEGRATION RESULTS")
    print("=" * 60)

    print(
        ranking[
            [
                "rank",
                "service",
                "root_cause_score",
                "anomaly_rate",
                "anomalous_spans",
                "total_spans",
            ]
        ].to_string(index=False)
    )

    ranking.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nOutput:", OUTPUT_PATH)

    service_count = faulty["service"].nunique()

    print("\nVALIDATION STATUS")
    print("=" * 60)

    print("Observed services:", service_count)
    print("Dependency edges:", graph.number_of_edges())

    print("RCA integration: executed")

    if service_count < 2:
        print(
            "Root cause discrimination: NOT TESTABLE"
        )
        print(
            "Reason: fewer than two services "
            "have evaluated predictions."
        )
    else:
        print(
            "Root cause discrimination: NOT VALIDATED"
        )
        print(
            "Reason: no real dependency edges "
            "were loaded."
        )


def main():
    predictions = load_predictions(INPUT_PATH)

    validate_incident(predictions)


if __name__ == "__main__":
    main()
