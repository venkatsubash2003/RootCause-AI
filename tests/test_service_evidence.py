
import pandas as pd
import pytest

from rootcause.rca.service_evidence import (
    summarize_service_evidence
)


@pytest.fixture
def sample_predictions():
    return pd.DataFrame({
        "service": [
            "ad", "ad", "ad",
            "frontend", "frontend"
        ],
        "operation": [
            "GetAds", "GetAds", "GetAds",
            "GET /", "GET /"
        ],
        "trace_id": [
            "t1", "t2", "t3", "t4", "t5"
        ],
        "span_id": [
            "s1", "s2", "s3", "s4", "s5"
        ],
        "started_at_utc": [
            "2026-11-18T10:00:01Z",
            "2026-11-18T10:00:02Z",
            "2026-11-18T10:00:03Z",
            "2026-11-18T10:00:04Z",
            "2026-11-18T10:00:05Z"
        ],
        "duration_ms": [
            1.0, 10.0, 8.0, 2.0, 12.0
        ],
        "is_anomaly": [
            False, True, True, False, True
        ]
    })


def test_service_aggregation(sample_predictions):
    result = summarize_service_evidence(
        sample_predictions
    )

    ad = result[result["service"] == "ad"].iloc[0]

    assert ad["total_spans"] == 3
    assert ad["anomalous_spans"] == 2
    assert ad["anomaly_rate"] == pytest.approx(2 / 3)


def test_first_anomaly_timestamp(sample_predictions):
    result = summarize_service_evidence(
        sample_predictions
    )

    ad = result[result["service"] == "ad"].iloc[0]

    assert ad["first_anomaly_utc"] == pd.Timestamp(
        "2026-11-18T10:00:02Z"
    )


def test_duplicate_removal(sample_predictions):
    duplicated = pd.concat(
        [sample_predictions, sample_predictions.iloc[[1]]],
        ignore_index=True
    )

    result = summarize_service_evidence(duplicated)

    assert result["total_spans"].sum() == 5


def test_missing_columns():
    with pytest.raises(ValueError):
        summarize_service_evidence(
            pd.DataFrame({"service": ["ad"]})
        )


def test_invalid_anomaly_values(sample_predictions):
    sample_predictions["is_anomaly"] = [
        "False", "True", "True", "False", "True"
    ]

    with pytest.raises(ValueError):
        summarize_service_evidence(sample_predictions)
