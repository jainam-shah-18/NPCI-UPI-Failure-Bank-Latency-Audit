# Changelog
## v2.1.0 (2026-12-21)
- Added the daily volume level shift. Readable p-values, chart intervals and bank names.

## v2.0.0 (2026-12-21)
- New five-page layout with charts. Added Wilson intervals, exact binomial tests with Holm correction, bootstrap and permutation procedures.

## v1.0.1 (2026-12-21)
- Memo and gated export always use the 1,000 mandate gate. Removed repeated banner text.

## v1.0.0 (2026-12-21)
- Initial release: QA reconciliation, downtime triage, gated IPO TD%, memo and exports.

## Post-deadline drift protocol
1. Never overwrite a locked snapshot; keep the old file and its MANIFEST.json in git history.
2. Regenerate the manifest and record the old and new SHA-256 here.
3. Re-run `pytest -q` and review every WARN/FAIL.
4. Change a baseline in `qa_checks.py` only with a cited source revision.
5. Release as v1.0.x (data correction) or v1.x.0 (rule change).
