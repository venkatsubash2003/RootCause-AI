
import pandas as pd


REQUIRED_EVIDENCE = {
    "service",
    "total_spans",
    "anomalous_spans",
    "anomaly_rate",
    "first_anomaly_utc",
}

REQUIRED_CORRELATION = {
    "service",
    "upstream_callers",
    "anomalous_callers",
    "present_in_graph",
}


def rank_root_causes(evidence, correlations):
    """
    Rank candidate services using anomaly evidence,
    affected callers, timing, and sample coverage.

    Scores are heuristic, not probabilities.
    """

    if REQUIRED_EVIDENCE - set(evidence.columns):
        raise ValueError("Missing service evidence columns")

    if REQUIRED_CORRELATION - set(correlations.columns):
        raise ValueError("Missing dependency columns")

    if evidence["service"].duplicated().any():
        raise ValueError("Duplicate service evidence")

    if correlations["service"].duplicated().any():
        raise ValueError("Duplicate dependency evidence")

    df = evidence.copy()

    df["first_anomaly_utc"] = pd.to_datetime(
        df["first_anomaly_utc"],
        utc=True,
        errors="coerce"
    )

    if (
        df["anomaly_rate"].isna().any()
        or not df["anomaly_rate"].between(0, 1).all()
        or (df["total_spans"] <= 0).any()
        or (df["anomalous_spans"] < 0).any()
        or (
            df["anomalous_spans"]
            > df["total_spans"]
        ).any()
    ):
        raise ValueError("Invalid anomaly statistics")

    first_times = dict(
        zip(df["service"], df["first_anomaly_utc"])
    )

    correlation_lookup = correlations.set_index(
        "service"
    )

    results = []

    for _, row in df.iterrows():

        service = row["service"]

        if service not in correlation_lookup.index:
            raise ValueError(
                f"Missing graph evidence for {service}"
            )

        graph_row = correlation_lookup.loc[service]

        callers = graph_row["upstream_callers"]
        affected_callers = graph_row["anomalous_callers"]

        if not isinstance(callers, list):
            raise ValueError("Expected caller lists")

        if not isinstance(affected_callers, list):
            raise ValueError(
                "Expected anomalous caller lists"
            )

        if not set(affected_callers).issubset(set(callers)):
            raise ValueError(
                "Anomalous callers must be upstream"
            )

        anomaly_rate = float(row["anomaly_rate"])
        total_spans = int(row["total_spans"])
        anomaly_count = int(row["anomalous_spans"])
        first_anomaly = row["first_anomaly_utc"]

        if anomaly_count > 0 and pd.isna(first_anomaly):
            raise ValueError(
                f"Missing anomaly timestamp: {service}"
            )

        # 1. Anomaly evidence: maximum 45 points.
        anomaly_score = 45 * anomaly_rate

        # 2. Fraction of reachable callers affected.
        # No upstream callers means no propagation credit.
        caller_fraction = (
            len(affected_callers) / len(callers)
            if callers else 0.0
        )

        caller_score = 25 * caller_fraction

        # 3. Compare first observed anomaly times.
        # Only compare callers with known timestamps.
        comparable = [
            first_times[caller]
            for caller in affected_callers
            if caller in first_times
            and pd.notna(first_times[caller])
        ]

        earlier_count = sum(
            first_anomaly < caller_time
            for caller_time in comparable
        ) if pd.notna(first_anomaly) else 0

        timing_fraction = (
            earlier_count / len(comparable)
            if comparable else 0.0
        )

        timing_score = 20 * timing_fraction

        # 4. Limited observation coverage credit.
        coverage_score = (
            10 * min(total_spans / 20, 1.0)
        )

        # Services without detected anomalies
        # are not ranked as active candidates.
        if anomaly_count == 0:
            final_score = 0.0
        else:
            final_score = (
                anomaly_score
                + caller_score
                + timing_score
                + coverage_score
            )

        results.append({
            "service": service,
            "root_cause_score": round(
                final_score, 2
            ),
            "anomaly_rate": anomaly_rate,
            "anomalous_spans": anomaly_count,
            "total_spans": total_spans,
            "affected_callers": len(
                affected_callers
            ),
            "earlier_than_callers": earlier_count,
            "first_anomaly_utc": first_anomaly,
            "present_in_graph": bool(
                graph_row["present_in_graph"]
            ),
        })

    ranked = pd.DataFrame(results)

    if ranked.empty:
        return ranked

    ranked = ranked.sort_values(
        [
            "root_cause_score",
            "anomalous_spans",
            "service",
        ],
        ascending=[False, False, True]
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "rank",
        range(1, len(ranked) + 1)
    )

    return ranked
