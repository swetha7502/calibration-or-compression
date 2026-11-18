# Amendment 5: deviations log (docs/amendment5.md is not edited after hashing)

| Date | Deviation | Reason | Amendment 5 results seen before the change? |
|---|---|---|---|
| 2026-11-18 | Erratum, no design change: amendment5.md section 2 says "40 reused and 160 new"; the correct count is 20 reused (T0 = 1 draw × 4 variants × 5 tasks) and 180 new (9 draws × 20). The queue ran all 180 new cells as designed. The 25.7 GPU-h projection basis likewise covered 180 Qwen cells (Amendment 4's 120 + Amendment 3's 60), not 160. | Arithmetic error in the text | No: found from the queue's final count, before any analysis |
| 2026-11-18 | Verification note: `docs/amend5_checksums_before.txt` listed its own hash (the `docs/*.txt` glob hashed the file while it was being written), so the verifier reports it as changed. The other 95 files are byte-identical (re-checked with the self-entry excluded). | Self-reference in the checksum list | Not applicable |
