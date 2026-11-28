
import networkx as nx
import pandas as pd
import pytest

from rootcause.rca.dependency_correlation import (
    correlate_dependencies
)

from rootcause.rca.root_cause_ranker import (
    rank_root_causes
)


@pytest.fixture
def example_data():

    graph = nx.DiGraph()

    graph.add_edges_from([
        ("frontend", "checkout"),
        ("checkout", "payment"),
        ("frontend", "ad"),
    ])

    evidence = pd.DataFrame({
        "service": [
            "frontend", "checkout",
            "payment", "ad"
        ],
        "total_spans": [100, 60, 40, 50],
        "anomalous_spans": [10, 12, 20, 0],
        "anomaly_rate": [0.1, 0.2, 0.5, 0.0],
        "first_anomaly_utc": [
            "2026-11-18T10:00:20Z",
            "2026-11-18T10:00:15Z",
            "2026-11-18T10:00:10Z",
            None,
        ]
    })

    correlations = correlate_dependencies(
        graph, evidence
    )

    return evidence, correlations


def test_payment_ranked_first(example_data):
    evidence, correlations = example_data

    ranked = rank_root_causes(
        evidence, correlations
    )

    assert ranked.iloc[0]["service"] == "payment"


def test_payment_score(example_data):
    evidence, correlations = example_data

    ranked = rank_root_causes(
        evidence, correlations
    )

    payment = ranked[
        ranked["service"] == "payment"
    ].iloc[0]

    assert payment["root_cause_score"] == pytest.approx(
        77.5
    )


def test_timing_evidence(example_data):
    evidence, correlations = example_data

    ranked = rank_root_causes(
        evidence, correlations
    )

    payment = ranked[
        ranked["service"] == "payment"
    ].iloc[0]

    assert payment["earlier_than_callers"] == 2


def test_no_anomaly_zero_score(example_data):
    evidence, correlations = example_data

    ranked = rank_root_causes(
        evidence, correlations
    )

    ad = ranked[
        ranked["service"] == "ad"
    ].iloc[0]

    assert ad["root_cause_score"] == 0.0


def test_missing_correlation(example_data):
    evidence, correlations = example_data

    correlations = correlations[
        correlations["service"] != "payment"
    ]

    with pytest.raises(ValueError):
        rank_root_causes(evidence, correlations)
