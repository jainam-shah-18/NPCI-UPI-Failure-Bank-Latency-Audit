"""Write MANIFEST.json: SHA-256, size, sheet names, non-empty row counts. Exit 1 if a snapshot is missing."""
import hashlib
import json
import sys
from pathlib import Path
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qa_checks import FILES, run_audit  # noqa: E402


def describe(path):
    if not path.exists():
        return {"status": "MISSING_SNAPSHOT"}
    wb = load_workbook(path, read_only=True, data_only=True)
    sheets = {ws.title: sum(any(v not in (None, "") for v in r) for r in ws.iter_rows(values_only=True))
              for ws in wb.worksheets}
    wb.close()
    return {"status": "LOCKED", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size, "sheet_names": list(sheets), "non_empty_rows": sheets}


def main():
    files = {f"data/{f}": describe(ROOT / "data" / f) for f in FILES.values()}
    checks = run_audit(ROOT / "data")["checks"]
    (ROOT / "MANIFEST.json").write_text(json.dumps(
        {"version": "2.0.0", "files": files, "qa": checks.to_dict("records")}, indent=2, default=str) + "\n")
    missing = sum(v["status"] != "LOCKED" for v in files.values())
    print(f"MANIFEST.json written; {missing} missing; {int((checks.status == 'FAIL').sum())} FAIL check(s)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
