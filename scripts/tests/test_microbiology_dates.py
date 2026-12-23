"""Tests that get_microbiology_results reports when every specimen was collected.

microbiologyevents.charttime is null when only the collection date was recorded; chartdate is always
populated. The tool keeps those rows, so it must also return their date and sort them by it. An
undated culture cannot be placed before or after an antibiotic dose.

Offline: writes a small synthetic Parquet table (placeholder ids), no MIMIC data, no credentials.

    python scripts/tests/test_microbiology_dates.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import duckdb

os.environ["MIMIC_BACKEND"] = "duckdb"  # read when mimic_tools.db is imported
from mimic_tools import tool_registry, tools

_fails: list[str] = []


def check(name: str, cond: bool, detail: object = "") -> None:
    print(f"  {'ok  ' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if not cond else ""))
    if not cond:
        _fails.append(name)


def _write_table(root: Path) -> None:
    """Three cultures on consecutive days; the middle one has a date but no time."""
    (root / "hosp").mkdir(parents=True)
    duckdb.sql(
        """
        SELECT 1 AS subject_id, CAST(charttime AS TIMESTAMP) AS charttime,
               CAST(chartdate AS TIMESTAMP) AS chartdate, spec_type_desc,
               'CULTURE' AS test_name, CAST(NULL AS VARCHAR) AS org_name,
               CAST(NULL AS VARCHAR) AS ab_name, CAST(NULL AS VARCHAR) AS interpretation,
               CAST(NULL AS DOUBLE) AS dilution_value, CAST(NULL AS VARCHAR) AS comments
        FROM (VALUES
            ('2150-01-03 09:30:00', '2150-01-03', 'SPUTUM'),
            (NULL,                  '2150-01-02', 'URINE'),
            ('2150-01-01 08:15:00', '2150-01-01', 'BLOOD CULTURE')
        ) t(charttime, chartdate, spec_type_desc)
        """
    ).write_parquet(str(root / "hosp" / "microbiologyevents.parquet"))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        _write_table(root)
        os.environ.update(MIMIC_DATA_ROOT=str(root), MIMIC_ALLOW_PARTIAL="1")
        os.environ.pop("MIMIC_DB_PATH", None)

        rows = tools.get_microbiology_results(1)
        dates = [str(r.get("chartdate"))[:10] for r in rows]
        check("every row carries its date", "None" not in dates and len(dates) == 3, dates)
        order = [r["spec_type_desc"] for r in rows]
        check("rows are chronological", order == ["BLOOD CULTURE", "URINE", "SPUTUM"], order)

        urine = [r for r in rows if r["spec_type_desc"] == "URINE"]
        check("a missing time stays null", [r["charttime"] for r in urine] == [None], urine)

        day = tools.get_microbiology_results(1, start_time="2150-01-02", end_time="2150-01-02")
        check(
            "a date-only row still matches its day", [r["spec_type_desc"] for r in day] == ["URINE"]
        )

        documented = {
            f["name"] for f in tool_registry.OUTPUT_SCHEMAS["get_microbiology_results"]["fields"]
        }
        check("documented fields match the output", documented == set(rows[0]), documented)

    print()
    if _fails:
        print(f"{len(_fails)} FAILURE(S): " + "; ".join(_fails))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
