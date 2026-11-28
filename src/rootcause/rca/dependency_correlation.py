
import networkx as nx
import pandas as pd


REQUIRED_EVIDENCE_COLUMNS = {
    "service",
    "total_spans",
    "anomalous_spans",
    "anomaly_rate",
    "first_anomaly_utc",
}


def correlate_dependencies(graph, service_evidence):
    """
    Combine service anomaly evidence with
    directed dependency relationships.

    Graph convention:
        caller -> callee
    """

    if not isinstance(graph, nx.DiGraph):
        raise TypeError(
            "Expected a directed NetworkX graph"
        )

    missing = (
        REQUIRED_EVIDENCE_COLUMNS
        - set(service_evidence.columns)
    )

    if missing:
        raise ValueError(
            f"Missing evidence columns: {sorted(missing)}"
        )

    if service_evidence["service"].duplicated().any():
        raise ValueError(
            "Expected one evidence row per service"
        )

    evidence = service_evidence.copy()

    evidence["first_anomaly_utc"] = pd.to_datetime(
        evidence["first_anomaly_utc"],
        utc=True,
        errors="coerce"
    )

    evidence["anomaly_rate"] = pd.to_numeric(
        evidence["anomaly_rate"],
        errors="raise"
    )

    if (
        evidence["anomaly_rate"].isna().any()
        or not evidence["anomaly_rate"].between(0, 1).all()
    ):
        raise ValueError("Invalid anomaly rate")

    # Lookup lets us check whether related services
    # have observed anomalies.
    anomalous_services = set(
        evidence.loc[
            evidence["anomalous_spans"] > 0,
            "service"
        ]
    )

    results = []

    for _, row in evidence.iterrows():

        service = row["service"]

        if service in graph:
            callers = nx.ancestors(graph, service)
            callees = nx.descendants(graph, service)
        else:
            callers = set()
            callees = set()

        anomalous_callers = (
            callers & anomalous_services
        )

        anomalous_callees = (
            callees & anomalous_services
        )

        results.append({
            "service": service,
            "anomaly_rate": row["anomaly_rate"],
            "anomalous_spans": row["anomalous_spans"],
            "first_anomaly_utc": row["first_anomaly_utc"],
            "upstream_callers": sorted(callers),
            "downstream_callees": sorted(callees),
            "anomalous_callers": sorted(
                anomalous_callers
            ),
            "anomalous_callees": sorted(
                anomalous_callees
            ),
            "anomalous_caller_count": len(
                anomalous_callers
            ),
            "anomalous_callee_count": len(
                anomalous_callees
            ),
            "present_in_graph": service in graph,
        })

    return pd.DataFrame(results)
