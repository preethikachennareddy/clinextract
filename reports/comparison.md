# Pipeline comparison

| Metric | rules |
|---|---|
| notes | 12 |
| micro F1 (entities) | 0.996 |
| medication F1 | 1.0 |
| condition F1 | 0.9811 |
| allergy F1 | 1.0 |
| vital F1 | 1.0 |
| medication.dose F1 | 1.0 |
| medication.route F1 | 1.0 |
| medication.frequency F1 | 1.0 |
| medication.status F1 | 1.0 |
| condition.active_or_history F1 | 0.9434 |
| allergy.reaction F1 | 1.0 |
| vital.value F1 | 1.0 |
| vital.unit F1 | 1.0 |
| NKDA F1 | 1.0 |
| ungrounded items / note | 0.0 |
| extraction failures | 0 |
| JSON repaired | 0 |
| retried | 0 |
| invalid FHIR bundles | 0 |
| latency p50 (ms) | 1.14 |
| latency p95 (ms) | 1.35 |
| cost / 1k notes (USD) | 0.0 |

## Error categories

| Category | rules |
|---|---|
| field_mismatch | 1 |
| spurious | 1 |
