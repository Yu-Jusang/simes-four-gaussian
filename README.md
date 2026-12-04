# Four two-sided Gaussian Simes tests at level 0.05

Computer-assisted proof that, for every 4×4 correlation matrix Σ (singular ones included),
Z ~ N₄(0, Σ) and two-sided p-values Pᵢ = 2Φ̄(|Zᵢ|),

  Pr{ P₍ₖ₎ ≤ k/80 for some k = 1,…,4 } ≤ 1/20.

The proof splits the correlation space by the largest absolute correlation r into
[0, 9/10], [9/10, R\*] and [R\*, 1] with R\* = 1 − 2(57/1000)², and reduces each region to
certified bounds on trivariate (or bivariate) Gaussian expectations.

> **Status.** The numerical part assumes IEEE754 round-to-nearest arithmetic, correctly
> rounded square roots and no unsafe reassociation. It is not a formal proof-assistant
> verification and has not been refereed by an external human specialist.
>
> **AI use and prior work.** The manuscript, proofs and verification code were produced with the
> AI system Codex, and a second AI system (Claude) independently re-checked the exact inequalities
> and constants and replayed every numerical certificate. The argument adapts the strategy of
> Zhang's three-test proof (arXiv:2611.02513) to four tests.

## Layout

| Folder | Contents |
|---|---|
| `paper/` | Manuscript (arXiv style): `simes_four_arxiv.tex`, `.pdf`, `arxiv.sty` |
| `certificate/` | Frozen proof archive: rational arrays, subdivision trees, replay records, kernels, verifiers. `proof_manifest.json` lists a SHA-256 for every file. **Do not edit** – replay identities depend on the exact bytes. One metadata field (`config_path` in `separated_middle_v3_state.json`, a local file path) was shortened to a relative path; the dependent digests in `separated_middle_v3_verification.json`, `final_simes_audit.json` and `proof_manifest.json` were updated, and `audit_final_simes.py` passes. |
| `review/` | AI-agent review of 2 Dec 2026 with its own coverage checker and probes |
| `independent_checks/` | Separate scripts re-deriving the exact rational inequalities, scalar constants and quadratic Hermite coefficients without importing any proof module |
| `replay_reports/` | Completion reports of a fresh, empty-cache numerical replay of all four partitions |

## Which file backs which statement

| Paper statement | Certificate |
|---|---|
| Lemma 3.1 (symmetric triple majorant, r ≤ 9/10) | `symmetric_triple_pilot_*`, `symmetric_triple_local_degree40_certificate.json` |
| Prop. 4.2 (middle region) | `separated_middle_v2_config.json` (arrays A, B), `separated_middle_v3_*`, `pair_marginal_cell_certificates.json` |
| Thm. 5.2 (full-copy bound) | `stronger_full_copy_certificate.json` |
| Lemma 5.3 (weighted near-pair profile) | `weighted_strong_margin_*.json`, `weighted_boundary_profile_certificate.json` |
| Thm. 5.4 (global weighted (2,1,1)) | `weighted_cover_pilot_*`, `weighted_three_certificate.json` |
| Thm. 5.5 (weighted margin 1/10000) | `weighted_margin_seeded_*` |
| Lemma 6.1 (strongest-pair contraction) | `stronger_pair_contraction_certificate.json` |
| Appendix A (Hermite certificates) | `local_certificate.json`, `neighborhood_certificate.json`, `weighted_three_certificate.json` |

## Reproducing

Environment used: Python 3.13.9, numpy 2.3.5, scipy 1.16.3, numba 0.62.1, mpmath 1.3.0
(`certificate/proof_environment.json`). Work in a **copy** of `certificate/`: the
`certify_*.py` scripts rewrite their JSON outputs, after which the hash audit no longer matches.

```bash
cd certificate
python audit_final_simes.py          # digests, domain joins, analytic dependencies
```

Fresh numerical replay (copy each source `_state.json`/`_log.jsonl` to the audit prefix first;
see `certificate/READ_ME.txt`):

```bash
python verify_weighted_cover.py --prefix audit_global --recheck-leaves --fresh --workers 8
python verify_weighted_margin_strong_pair.py --prefix audit_margin --seeded --workers 8 --seconds 1000000000
python verify_symmetric_triple_cover.py --prefix audit_symmetric --workers 8 --seconds 1000000000
python verify_pair_augmented_cover.py separated_middle_v2_config.json --prefix audit_middle --fresh --workers 8 --seconds 1000000000
```

Each final report must show `complete_certificate=true` (symmetric: `complete_trivariate_certificate=true`),
zero pending cells, and revalidated count = numerical-leaf count. `verify_weighted_cover.py` accepts at most 8 workers.

Independent checks:

```bash
python independent_checks/exact_and_constant_checks.py certificate
python independent_checks/hermite_quadratic_coefficients.py
```

## Certificate sizes

| Partition | Nodes | Numerical leaves | Pending |
|---|---:|---:|---:|
| Global weighted bound | 13,678 | 5,562 | 0 |
| Weighted margin | 7,819 | 2,863 | 0 |
| Symmetric triple bound | 5,076 | 2,456 | 0 |
| Separated middle region | 53,548 | 25,634 | 0 |

## Reference

X. Zhang (2026), *Exact Simes inequalities for two-sided Gaussian tests*, arXiv:2611.02513 — the three-test case.
