# Paper C. Addendum written after the lock (21 December 2026)

The locked method (version 5) is not changed. These notes record how scripts 7 and 8 carry out Sections 8 and 10, written **after** the main results were seen. Every result from scripts 7 and 8 is exploratory.

| Section | Locked text | How it is done | Reason |
|---|---|---|---|
| 10.2–10.4 | Effort, uneven effort, unknown limit, on 500 reports | Seed 1 of each fold, half of its forged reports (about 1,100) | Same reports as the main study, so results can be compared |
| 10.6 | Raw concentrations | Each value on its own log scale. Trees give the same splits for raw and log values | The log scale avoids numerical problems |
| 10.7 | Zeros and non-detects included | **Not run** | Script 2 removed these reports before blocks were made, so a new split would be needed |
| 10.8 | 1% and 5% of training data altered | The chemistry of that share is replaced by a report from another basin, and the label is kept | A change inside laboratory error would barely alter the classifier, so it would test nothing |
| 10.9 | Blocks of 1° | Accuracy only, main blocks, 5 folds, 200 trees | A full new split would change every result |
| 10.10–10.11 | Breit (2002), exactly balanced | Already in the main tables (script 6) | |
| 9 | Classifier comparison | Gradient boosting and a neural network (two layers of 64), on reports all three classifiers get right | As locked |
| 8.2 | Blind test | 50 genuine and 50 successful Guided reports from seed 1, spread over basins. Only the six ions and TDS are shown, with no basin. The original of a forged report is never shown | As locked |

**Main-study result to state:** balanced accuracy of the classifier on the main blocks is 37.9%, below the 38.4% the gate required on the pilot blocks. The gate was passed on the pilot blocks as the method required, so no rule was broken.
