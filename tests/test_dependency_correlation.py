
import networkx as nx
import pandas as pd

from rootcause.rca.dependency_correlation import (
    correlate_dependencies
)


def make_graph():
    graph = nx.DiGraph()

    graph.add_edges_from([
        ("frontend", "checkout"),
        ("checkout", "payment"),
        ("frontend", "ad"),
    ])

    return graph


def make_evidence():
    return pd.DataFrame({
        "service": [
            "frontend", "checkout",
            "payment", "ad"
        ],
        "total_spans": [100, 60, 40, 50],
        "anomalous_spans": [10, 12, 20, 0],
        "anomaly_rate": [
            0.10, 0.20, 0.50, 0.0
        ],
        "first_anomaly_utc": [
            "2026-11-18T10:00:20Z",
            "2026-11-18T10:00:15Z",
            "2026-11-18T10:00:10Z",
            None
        ]
    })


def test_payment_callers():
    results = correlate_dependencies(
        make_graph(), make_evidence()
    )

    payment = results[
        results["service"] == "payment"
    ].iloc[0]

    assert payment["upstream_callers"] == [
        "checkout", "frontend"
    ]


def test_anomalous_callers():
    results = correlate_dependencies(
        make_graph(), make_evidence()
    )

    payment = results[
        results["service"] == "payment"
    ].iloc[0]

    assert payment["anomalous_callers"] == [
        "checkout", "frontend"
    ]

    assert payment["anomalous_caller_count"] == 2


def test_downstream_callees():
    results = correlate_dependencies(
        make_graph(), make_evidence()
    )

    frontend = results[
        results["service"] == "frontend"
    ].iloc[0]

    assert frontend["downstream_callees"] == [
        "ad", "checkout", "payment"
    ]


def test_missing_service_in_graph():
    graph = make_graph()
    evidence = make_evidence()

    evidence.loc[len(evidence)] = {
        "service": "unknown",
        "total_spans": 10,
        "anomalous_spans": 2,
        "anomaly_rate": 0.2,
        "first_anomaly_utc": (
            "2026-11-18T10:00:30Z"
        )
    }

    results = correlate_dependencies(
        graph, evidence
    )

    unknown = results[
        results["service"] == "unknown"
    ].iloc[0]

    assert not bool(unknown["present_in_graph"])
    assert unknown["upstream_callers"] == []
    assert unknown["downstream_callees"] == []
