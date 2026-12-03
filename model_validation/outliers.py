"""Observation-level Tukey fences for validation metrics."""

import numpy as np


METHOD = "Tukey 1.5×IQR"
MIN_OBSERVATIONS = 5
OUTLIER_COLOR = "#F3A712"
OUTLIER_POINT = {
    "marker": "X", "color": OUTLIER_COLOR, "edgecolors": "#663D00",
    "linewidths": 0.65, "zorder": 6,
}
OUTLIER_LABEL = "Excluded observation"
RULE_DESCRIPTION = (
    f"{METHOD}, two-sided, computed separately for MITLS and HITLS per comparison "
    "metric using linearly interpolated quartiles. "
    f"Groups with fewer than {MIN_OBSERVATIONS} finite observations or zero IQR are retained."
)


def outlier_mask(values, enabled: bool) -> np.ndarray:
    """Flag finite values outside the original group's inner fences in one pass."""
    values = np.asarray(values, dtype=float)
    flagged = np.zeros(values.shape, dtype=bool)
    finite = np.isfinite(values)
    if not enabled or finite.sum() < MIN_OBSERVATIONS:
        return flagged
    q1, q3 = np.quantile(values[finite], [0.25, 0.75], method="linear")
    iqr = q3 - q1
    if iqr > 0:
        flagged = finite & ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr))
    return flagged


def exclusion_label(enabled: bool, model: int, hitls: int) -> str:
    if not enabled:
        return "Outlier filtering off"
    return f"{METHOD} filtering · {excluded_counts_label(model, hitls)}"


def excluded_counts_label(model: int, hitls: int) -> str:
    return f"Excluded: MITLS {model}, HITLS {hitls}"
