# Fresh replay, 4 Dec 2026

Run from an untouched extraction of `certificate/`, with each source `_state.json`/`_log.jsonl`
copied to an `audit_*` prefix and **no replay cache copied** (Python 3.13.9, numpy 2.3.5, numba 0.62.1).

| Partition | Nodes | Numerical leaves | Recomputed fresh | Pending | Complete |
|---|---:|---:|---:|---:|---|
| Global weighted (2,1,1) | 13,678 | 5,562 | 5,562 | 0 | true |
| Weighted margin 1/10000 | 7,819 | 2,863 | 2,863 | 0 | true |
| Symmetric triple majorant | 5,076 | 2,456 | 2,456 | 0 | true |
| Separated middle region | 53,548 | 25,634 | 25,634 | 0 | true |

All 36,515 numerical leaves were recomputed from scratch (no cached enclosure).
The nine finite-constant certificates also re-ran with `all_assertions_passed=true`
(the symmetric degree-40 certificate verifies the radius 9/20 used in the paper; the unused
radii 19/40 and 12/25 fail, as documented in `certificate/READ_ME.txt`).
`audit_final_simes.py` passes on a fresh extraction.

This replay re-executes the original kernels; it does not independently re-implement them.
