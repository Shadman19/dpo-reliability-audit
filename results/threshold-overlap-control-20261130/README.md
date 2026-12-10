# Frozen-threshold overlap-exclusion control

An exploratory follow-up to the existing threshold-subset study, using real saved CPU TF-IDF/Platt scores. All 120 original selections and the 1,840-negative calibration reference are retained. No model, calibration map or threshold is refitted. The [local plan](PLAN.md) was written before computing this control, after prior benchmark inspection; it is not preregistration.

| Threshold-selection budget | Full test FPR min / median / max | Excluding known train-text matches |
|---|---|---|
|100|2.25% /6.44% /12.86%|2.22% /6.44% /12.97%|
|500|4.02% /5.20% /6.95%|3.93% /5.14% /6.97%|
|1000|4.66% /5.21% /6.63%|4.57% /5.15% /6.64%|

The exclusion removes 250 test rows, leaving 4,833 of 5,083 rows and 4,504 of 4,721 negatives. The full-calibration reference FPR is 245/4721=5.19% before, and 231/4504=5.13% after exclusion. The broad small-budget range persists descriptively; this is not proof of contamination absence or a population guarantee.

Jailbreak misses remain 5/8/18, 7/8/14 and 8/8/13 (min/median/max by budget). **Their denominator changes from 91 to 75.** At the full-calibration reference, 8/91=8.79% becomes8/75=10.67%; unchanged miss counts do not mean unchanged miss rates. See all selection-level counts in [results.json](results.json).

## Reproduce and verify

From the repository root in its pinned CPU environment:

```sh
python threshold_overlap_control.py --repo . --out /tmp/control.json --check results/threshold-overlap-control-20261130/results.json
```

The reproducer verifies score/membership hashes and membership inclusion, reconstructs the original full-test counts at all 121 thresholds, and reconciles 242 subset/threshold count groups against an independent in-memory SQLite aggregate. `--check` compares every recorded field before writing. CI runs the command. Runtime checks operate under normal and optimized Python.

### Result publication

After validation and strict JSON encoding, the reproducer writes and closes a
temporary file in the destination directory, then uses `os.replace` to publish
the complete result. A partial-write or replacement error leaves the previous
output (or its absence) intact and emits no success summary. Temporary files
are removed on these error paths. New result files use the temporary file's
owner-only permissions rather than preserving a previous destination's mode.

This is atomic visibility for this one file on the same filesystem, not an
`fsync`-backed power-loss durability guarantee or a transaction across artifacts.
It does not change the separate threshold-subset writer or DPO output writers.

## Limits and attribution

This is a control on the same previously inspected test data. Subsets are dependent, the Platt map still uses the full original calibration partition, and exact normalized-text matching does not adjudicate semantic overlap. No confidence interval, independent replication, causal contamination effect, model gain, production result or DPO/GPU reproduction is claimed. Hash agreement is consistency, not external authenticity. The historical November 20 results are unchanged.

AI-assisted implementation and review; no independent human review or candidate readiness score. ToxicChat-derived numerical data retain CC BY-NC 4.0 attribution to lmsys/toxic-chat, distinct from MIT repository code. No raw prompts or private career/assessment material added.
