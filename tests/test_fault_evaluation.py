from src.evaluate_fault_conditions import format_metric


def test_format_metric_handles_empty_fault_subsets():
    assert format_metric(None) == "N/A"


def test_format_metric_formats_numeric_values():
    assert format_metric(0.12345678) == "0.123457"
