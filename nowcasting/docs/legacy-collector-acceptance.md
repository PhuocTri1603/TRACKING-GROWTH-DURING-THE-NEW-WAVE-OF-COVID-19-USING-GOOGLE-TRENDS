# Legacy collector — technical acceptance

Accepted by project owner on 2026-12-16, limited to technical stage 1. Evidence: runs 49765090079 and 49765776481. Weekly run: 227 attempted, 205 nonempty, 21 empty, one HTTP 429. ANN column order matches 161 features; 56 topic candidates agree with original order, 19 remain unresolved; 86 category IDs are candidates, not historically verified.

Production merge prohibited pending resolution of 19 topic mappings and durable rate-limit resume. Category provenance remains an explicit limitation. Preserve main, ANN, SHAP and historical data. Keep original singleton query method. Respect HTTP 429; resume in a later authorized run from checkpoint, not immediate repeated requests.
