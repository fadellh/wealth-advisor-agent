"""Statistical anomaly detection tools."""
from __future__ import annotations

import numpy as np

from wealth_advisor.models import Transaction


class StatsTool:
    """Numerical outlier detection. Pure functions, no I/O."""

    name = "stats"

    def zscore_outliers(
        self,
        records: list[Transaction],
        field: str = "amount",
        threshold: float = 2.5,
    ) -> list[dict]:
        """Flag records whose |zscore| exceeds threshold."""
        if not records:
            return []
        values = np.array([float(getattr(r, field)) for r in records])
        std = values.std()
        if std == 0:
            return []
        mean = values.mean()
        zscores = (values - mean) / std

        outliers = []
        for record, z in zip(records, zscores):
            if abs(z) >= threshold:
                outliers.append({
                    "transaction_id": record.id,
                    "zscore": float(z),
                    "value": float(getattr(record, field)),
                    "mean": float(mean),
                    "std": float(std),
                })
        return outliers

    def iqr_outliers_per_category(
        self,
        records: list[Transaction],
        k: float = 1.5,
    ) -> list[dict]:
        """For each category, flag records outside [Q1 - k*IQR, Q3 + k*IQR]."""
        if not records:
            return []
        by_category: dict[str, list[Transaction]] = {}
        for r in records:
            by_category.setdefault(r.category, []).append(r)

        outliers = []
        for category, items in by_category.items():
            if len(items) < 4:
                continue
            amounts = np.array([r.amount for r in items])
            q1, q3 = np.percentile(amounts, [25, 75])
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - k * iqr
                upper = q3 + k * iqr
            else:
                # IQR collapses when most values are identical and a single
                # outlier exists. Fall back to median +/- 3*std.
                std = float(amounts.std())
                if std == 0:
                    continue
                median = float(np.median(amounts))
                lower = median - 3 * std
                upper = median + 3 * std
            for r in items:
                if r.amount < lower or r.amount > upper:
                    outliers.append({
                        "transaction_id": r.id,
                        "category": category,
                        "value": r.amount,
                        "lower": float(lower),
                        "upper": float(upper),
                    })
        return outliers
