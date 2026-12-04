FOUR TWO-SIDED GAUSSIAN SIMES TESTS, LEVEL 0.05

Scope: four centered Gaussian variables, any positive semidefinite
correlation matrix, two-sided p-values, global null, alpha=1/20.
This is a computer-assisted proof under the arithmetic assumptions in
the paper. It is not formal proof-assistant verification or peer review.

Read simes_four_paper_en.tex (or the separately supplied PDF) first.
Its sections give the analytic reduction and the finite verification
obligations. Array coefficients and subdivision records belong here,
rather than in the paper body. Historical words such as "pilot" and
"diagnostics" in dependency filenames do not change their actual use:
the verification reports and paper specify the proved subdomains.

INTEGRITY
proof_manifest.json gives a SHA-256 digest for every accompanying file.
The environment versions used to assemble this archive are recorded in
proof_environment.json. Do not edit the frozen kernel or source records
when checking the stored replay identities.

The supplemental audit checks digests, exact domain joins, the displayed
majorant table, and recomputes the contraction/profile dependencies:
  python audit_final_simes.py
This is not a fresh replay of all numerical leaves.

FRESH NUMERICAL REPLAY WITHOUT OVERWRITING SOURCE RECORDS
The verifiers write completion reports and replay caches. Use distinct
prefixes for independent runs: copy each source _state.json and
_log.jsonl to the corresponding audit prefix below. Do not copy any
replay-cache file to those prefixes. The code and fixed dependency data
stay beside the verifier scripts.

Source prefix                 Fresh prefix
weighted_cover_pilot          audit_global
weighted_margin_seeded        audit_margin
symmetric_triple_pilot        audit_symmetric
separated_middle_v3           audit_middle

Then, from this directory, run in the indicated order:

python verify_weighted_cover.py --prefix audit_global --recheck-leaves --fresh --workers 4
python verify_weighted_margin_strong_pair.py --prefix audit_margin --seeded --workers 4 --seconds 1000000000
python verify_symmetric_triple_cover.py --prefix audit_symmetric --workers 4 --seconds 1000000000
python verify_pair_augmented_cover.py separated_middle_v2_config.json --prefix audit_middle --fresh --workers 4 --seconds 1000000000

Require complete_certificate=true in the corresponding final reports
(complete_trivariate_certificate=true for the symmetric calculation).
Every numerical-leaf count must equal its revalidated count and every
pending count must be zero. Any exception or unfinished frontier is a
failed or incomplete verification, not an acceptable proof result.

The margin forest inherits quantitative bounds from the frozen global
weighted replay. Its source hashes are intentionally fixed. The fresh
global run above independently rechecks that source partition; the
margin verifier reconstructs all inherited nodes and bounds exactly.
Do not overwrite weighted_cover_pilot_verification.json with the audit
report: timing/cache metadata would change its frozen identity.

RECOMPUTING FINITE CONSTANTS
In a separate copy of the archive, run:
  python certify_local.py
  python certify_neighborhood.py
  python certify_weighted_three.py
  python certify_symmetric_triple_local.py --degree 40 --legacy-rounding
  python certify_stronger_pair_contraction.py
  python certify_stronger_full_copy.py
  python certify_weighted_strong_margin.py --n 512
  python certify_weighted_strong_margin.py --n 1024 --replay
  python certify_weighted_boundary_profile.py

Some scalar certificates explore several radii. Only the radii in the
paper are asserted: 7/25 for four variables, 7/16 for weights211, and
9/20 for the symmetric triple majorant. Failure at a larger unused
radius is not part of the theorem. File metadata such as elapsed time
may change on recomputation, so this separate copy must not replace
the frozen inputs used to identify previously replayed kernels.

generate_interval_tables.py regenerates the fixed-point exp/Phi tables.
The archive's original table payload hashes are verified when loaded.
Numerical libraries are used under the explicit IEEE754 and outward
rounding assumptions stated in the paper. Floating proposal optimizers
are not accepted as probability bounds.
