# Paper C: Full Method

**Working title:** Charge-Balanced Forgery of Produced-Water Chemistry: Attacking and Defending Machine Learning Classification of Basin of Origin
**Version:** 5 (20 December 2026).
**Status:** LOCKED on 20 December 2026, after the rehearsal and before any forger was run on a main block. From now on, only an error that would make a main result wrong can change this method.

---

## 1. Question

A water report can be checked by testing the same water again. Two honest laboratories never agree exactly, so a small difference is accepted.

**How often can a forger disguise a brine's basin of origin inside that accepted difference, and can a reviewer tell which reports are safe to trust?**

| | Hypothesis | Supported if |
|---|---|---|
| **H1** | A guided search disguises the basin more often than random changes with the same number of attempts | The lower 95% limit of the difference is above 0. It is called *large* only if that limit is above 10 points |
| **H2** | The boundary check (Section 7) catches more disguised reports than a simple confidence cut-off, when both leave the same share of genuine reports undecided **and the forger takes more risk than the reviewer expects** (50% survival against the reviewer's 80%) | The lower 95% limit of the difference is above 0 |

**Why H2 is tested this way.** If the reviewer uses the same limit as the forger, the true basin is always within reach of the reviewer's search, so the check catches almost everything by design (100% in the rehearsal). That case is kept only as a control. With unequal limits the check can fail. This choice was made after the rehearsal, and the unequal case had not been run on the real data before the lock.

**Ordinary detectors** have almost nothing to see, because a change inside laboratory error looks like laboratory error. They are reported to show this.

**Unit of analysis:** one water report. Uncertainty is computed over geographic blocks.

**Wording rule:** the paper says "simulated forgery". It never says "detects fraud", because the data contain no confirmed fraud cases.

---

## 2. Threat model

| Item | Definition |
|---|---|
| Goal | Make the report point to the wrong basin, for example to hide the source of dumped brine |
| When | In the submitted report. The training data are not touched |
| Can change | Na, Ca, Mg, Cl, SO4, HCO3 and the reported total dissolved solids (TDS) |
| Who checks | A reviewer with the report, the classifier and the detector, who **may also have the same water re-tested** |
| Limit | The forged report must have at least an 80% chance of passing a re-test |

### The re-test limit

**Rule for one ion:** two results agree if |a − b| ÷ ((a + b) ÷ 2) is at most 20%.
**Rule for a report:** all six ions must agree.

A re-test has its own laboratory error, so a forger who moves a value right up to 20% would often be caught. The limit is therefore set on the **chance of surviving the re-test**, not on the size of the change.

For each ion i, let d be the log of (forged value ÷ original value). The chance that all six ions agree is:

P = ∏ [ Φ((L − dᵢ) ÷ (s√2)) − Φ((−L − dᵢ) ÷ (s√2)) ]

- L = ln(1.2222) = 0.2007, which is a 20% difference.
- s = 0.054 is the laboratory error of one result. It is set so that an honest report passes 95% of the time.

| Level | Forger's chance of survival |
|---|---|
| Strict | at least 90% |
| **Main** | **at least 80%** |
| Loose | at least 50% |

At the main level, one ion alone can move by about 13%. Moving several ions leaves less room for each.

**Basis for 20%:** the US EPA National Functional Guidelines for Inorganic Superfund Methods Data Review (EPA 542-R-20-006, November 2020) give 20% as the laboratory-duplicate limit for the ICP-AES method, unless a project plan sets another. That method covers metals. The co-authors must confirm a suitable limit for Cl, SO4 and HCO3, and for very salty water.

### What this study does not claim

If nobody re-tests the water, a forger can copy a genuine report from another basin. No chemistry check can catch that. Section 6 includes this forger to show it with numbers.

---

## 3. Data

| Use | Dataset |
|---|---|
| Main study | USGS National Produced Waters Geochemical Database, version 3.0, https://doi.org/10.5066/P9DSRCZJ |
| Reproduction of the published baseline | Files and code of Shelton et al., https://doi.org/10.5066/P95G2SZC, built from version 2.3, https://doi.org/10.5066/F7J964W8 |
| Digits as first reported | Version 2.3, file with the "<" values kept, used only to test for calculated sodium |

**Filters, in this order, with the number removed at each step recorded**
1. Remove geothermal, injection and undefined well types.
2. Remove time-series samples (early flowback is not formation water).
3. Keep samples that report all six ions and TDS.
4. Confirm units are mg/L. Remove samples whose units cannot be confirmed.
5. Remove impossible values: negative concentrations, or TDS below the largest single ion.
6. Remove reports with no usable location.
7. Remove duplicates and near-duplicates (same ions to 3 significant figures), keeping one of each. Remove water listed under two basins.
8. Keep basins with at least 500 reports and **at least 10 blocks that hold 10 or more reports** (Section 5).

**No outside test.** Version 3.0 adds only 106 usable reports beyond version 2.3, which is too few.

**Values below detection or recorded as zero:** excluded from the main analysis. A second analysis replaces them with 0.65 times the detection limit, or times the smallest positive value for that ion where no limit is given. The flag is never given to a model.

**Outliers are not removed in the main study.** They are removed only in the reproduction of Shelton et al., because the original study did so.

---

## 4. Chemistry rules

**Charge balance error**, with concentrations in meq/L:

CBE (%) = 100 × (cations − anions) / (cations + anions)

| Ion | Divide mg/L by |
|---|---|
| Na | 22.990 |
| Ca | 20.039 |
| Mg | 12.153 |
| Cl | 35.453 |
| SO4 | 48.03 |
| HCO3 | 61.017 |

K, Sr and Ba are left out because many reports lack them. Where they are reported, the CBE is computed with and without them, and the difference is shown by basin.

**Standard check (what a laboratory or regulator would do)**
- CBE within ±5%.
- Reported TDS within ±10% of the sum of the six ions. The sum is also computed with HCO3 × 0.4917, because TDS measured by evaporation loses part of the bicarbonate. A report passes if either version agrees.

### Decision 1. Most sodium was calculated, so charge balance is not a defence

**What the data check found** (66,844 reports in the 20 basins with at least 500 reports)

| Test | Reports that balance to within 0.1% | Beyond what chance predicts |
|---|---|---|
| Six ions | 54% | 51% |
| Six ions plus K, Sr, Ba and CO3 | 69% | **67%** |

Laboratory error of a few percent cannot give balance this exact. The likely reason is that sodium was not measured, but calculated to make the charges balance.

The rounding-aware test of version 3 gave a lower figure, 24%. It uses six ions only, so it misses reports that were balanced with other ions. The peak at zero is therefore used. The result is above the 60% limit set in version 3.

**Consequences**
1. The standard check is still applied and reported, but it is **not counted as a defence**. 92% of reports pass the ±5% rule, largely by arithmetic.
2. Each report is marked **exactly balanced** if its CBE is within 0.1%, with or without the extra ions. All main results are also given separately for the two groups.
3. A forged copy keeps the same difference between cations and anions, in meq/L, as its original. This preserves its balance with or without the extra ions.
4. For a calculated-sodium report, sodium is not an independent measurement. A re-test that measures sodium directly could disagree more than 20%, even for an honest report. The paper states this limit.
5. Calculating sodium by difference is a **known practice**, not a discovery of this study. Hitchon and Brulotte (1994, https://doi.org/10.1016/0883-2927%2894%2990024-8, abstract only) give separate checks for such "standard" analyses. Hitchon (1995, https://doi.org/10.1016/0883-2927%2895%2900004-4, read in part) says that Alberta's "standard" analyses take sodium as the difference between anions and cations. What this study adds is the estimated share in the USGS database. The documentation of version 2.3 does not mention the practice. No paper giving this share was found, but the search was short.


---

## 5. Split and classifiers

### Decision 2. The split is by geographic block, not by source

**What the data check found:** every report names its source, but one compilation (Breit, 2002) holds 71% of them. Only 2 basins have 10 sources and only 3 have 6. A split by source is not possible.

**How the blocks are built**
1. All samples of one well get one location.
2. All wells of one named oilfield get one location. Names that are not fields (such as "wildcat") are ignored. A well over 50 km from the centre of its field keeps its own location.
3. Locations are placed in blocks of 0.5° inside each basin.
4. A block that holds over 30% of a basin is divided into quarters.

**How the blocks are divided (all done before any forging)**
1. **Pilot blocks, about 20% of reports.** Used for every design choice: the accuracy gate, merging basins and a full rehearsal of all steps. **They never produce a reported result.** For these steps the classifier is trained on main blocks and scored on pilot blocks only.
2. **Main blocks, about 80%.** Five folds. Every main block is tested exactly once.
3. In each fold: three parts train the classifier and the detectors, one part sets the alarm levels, one part is the test.
4. A well, and a report with its forged copies, always stay together. A field stays together up to 50 km from its centre.
5. The split is fixed by a seed and a file fingerprint before the first model is trained.

**Result of the split (script 2):** 65,854 reports, 19 basins, 979 blocks. Every basin is in the pilot and in all five folds. The smallest cell holds 88 reports. 146 of 6,322 fields lie in more than one part, because some of their wells are over 50 km from the field centre (a very wide field, or the same name used elsewhere).

**San Juan:** one block holds 52% of its reports and is in the pilot. The main study keeps 603 San Juan reports.

**What can be claimed:** the model works for **wells and blocks it has not seen**. A claim about **new areas** rests only on test reports more than 10 km from any training report. It cannot be claimed that the model works for **new laboratories or new sources**.

**Neighbouring blocks** can hold similar water. In the five folds, 37% to 53% of test reports are within 10 km of a training report. Every main result is therefore also given for test reports **more than 10 km away**. This rule was set before any model was trained.

### Inputs
Centred log-ratios of the six ions, plus log TDS. Reason: the ions are parts of one whole, so raw values are not independent.

### Classifiers

| Classifier | Role |
|---|---|
| Majority class | Trivial baseline |
| Random Forest | **Main classifier**, because it is the published one |
| Gradient boosting | Second |
| Neural network (two hidden layers) | Second |

Tuning uses cross-validation grouped by block, inside the training data.

### Baseline reproduction
Shelton et al. (2021) report 67.12% (seven inputs) and 73.47% (nine inputs) for Random Forest. The reproduction uses their files, their outlier removal, their split (their random seed) and their final Random Forest settings. It uses scikit-learn instead of the R package ranger, so small differences are expected. It passes if both extratrees models are within 2 points.

The same model is then trained on the clean data of this study, once with a random split and once with the split by block. Both are scored on the same pilot reports, so no main block is tested. The drop between them is reported.

Their outlier removal was done before the split, so it also used the test reports. This is kept in the reproduction and not used anywhere else.

### Accuracy gate (pilot blocks only)

Skill above chance = (balanced accuracy − 1/K) ÷ (1 − 1/K), where K is the number of basins.

**Random Forest must reach a skill of at least 0.35.** This works for any number of basins:

| Basins | Balanced accuracy needed |
|---|---|
| 5 | 48% |
| 8 | 43% |
| 10 | 42% |
| 20 | 38% |

**The gate model** is the main classifier with the inputs of this study. Its settings are chosen by cross-validation inside the main blocks. Those tuning scores are used only to choose the settings and are not shown. The gate itself is scored on the pilot blocks.

**If it fails,** the gate is run once more with the basin groups below. They were set from geology on 20 December 2026, before any table of confused basins was produced. The geologist was not available to confirm them before the run. They cannot be changed afterwards, and the script refuses a second attempt.

| Group | Basins | Reason |
|---|---|---|
| Anadarko and Southern Oklahoma | Anadarko, Southern Oklahoma | Deep Paleozoic basins next to each other |
| Kansas-Oklahoma shelf | Central Kansas Uplift, Chautauqua Platform, Sedgwick | Shallow Paleozoic shelf between the deep basins |
| Arkla and East Texas | Arkla, East Texas | Neighbouring Mesozoic salt basins |
| Big Horn and Wind River | Big Horn, Wind River | Neighbouring Laramide basins with shared Paleozoic reservoirs |

The other ten basins stay alone, which gives 14 classes. If the gate fails again, the study stops and is redesigned.

If groups are used, a forgery counts only when it moves a report to a **different group**.

### Result of the gate: passed

The 19 single basins are used. **The basin groups were not needed and are not used.**

| | Balanced accuracy | 95% interval |
|---|---|---|
| Needed | 38.4% | |
| Split by block, pilot reports | **45.5%** | 40.9% to 47.4% |
| Same, over 10 km away | 46.8% | 40.6% to 49.3% |
| Random split, same reports | 65.5% | |
| Drop | 20.0 points | 16.7 to 20.9 |

Settings chosen: extratrees, 6 inputs per split, at least 5 reports per leaf, balanced class weights, 500 trees.

**Weakness:** the split gave the largest block of each basin to the pilot first, so 10 of the 19 basins have only one pilot block. Differences between blocks cannot be seen in those basins, so the intervals above are too narrow. The split is kept, because changing it after seeing results would be worse. The main results come from the five folds. They do not include the largest block of these basins, and the paper says so.

**Weak basins:** Paradox 9%, Powder River 14%, Wind River 17% and San Juan 18% correct in the pilot. They will give few reports to forge.

### What script 3 showed
The reproduction passed: 67.45% against 67.12%, and 73.48% against 73.47%. On the same 14,068 pilot reports, balanced accuracy was 62.3% with a random split and 37.6% with the split by block. That random splits inflate accuracy on spatial data is **already known**, also for groundwater (Tziachris et al. 2023, https://doi.org/10.3390/w15122278, abstract only). This study reports it for basin classification of produced water. It is a supporting result, not a main claim.

---

## 6. Forgers

A report can be forged only if the original passes the standard check **and** the classifier gets it right. The share that qualifies is reported **by basin**. All forgers work on the same reports.

| Forger | What it does | Knows | Must survive a re-test? |
|---|---|---|---|
| **Honest re-test** (control) | Replaces the values with a second honest result for the same water. No intent | Nothing | Not applied |
| **Random search** | Best of 1,000 random balanced changes | Can query the classifier | Yes |
| **Guided** | Searches for the change that best disguises the basin | Can query the classifier, 1,000 times | Yes |
| **Outside** | Same as Guided, but uses its own copy of the classifier | No access to the real classifier | Yes |
| Adaptive | Same as Guided, and must also avoid a given alarm | Can query the classifier and that alarm, 1,000 times | Yes |
| Careless | Moves only Mg and SO4 by 10%. Does not repair the balance | That these two ions matter (published) | Not checked, reported |
| Blending | Mixes with a real brine from another basin, as far as the limit allows | Public database | Yes |
| Copying | Submits a genuine report from another basin | Public database | **No** |

**Guided and Outside are reported side by side in the main table.** Guided is the worst case. Outside is the most realistic case.

**Outside forger's copy:** trained on the alarm part of the fold plus the pilot blocks. It shares no block with the real classifier.

**Honest re-test:** each ion is multiplied by a random factor with a log spread of 0.076 (0.054 × √2). It shows how often the basin changes with no forgery at all.

**Copying:** three numbers are reported: how often it changes the basin, how often it is caught, and how often a re-test would expose it.

### How a forged report is built
1. Draw a change for five of the six ions.
2. Adjust Na or Cl so that the difference between cations and anions, in meq/L, equals that of the original report. The one of the two that the original reports in finer steps is used, and the other one is changed in step 1.
3. Add the net change in ions to the reported TDS.
4. If the chance of surviving a re-test is below the limit, shrink all changes together until it is not.
5. Round each value to the same number of significant figures as the original. Trailing zeros are not counted, and no new trailing zero is created.
6. Check again: survival chance, standard check, and a CBE that differs from the original only by what rounding can cause. If any check fails, the attempt is rejected. The share rejected is reported.

**Search:** differential evolution. It minimises the classifier's confidence in the true basin relative to the next basin. Random search, Guided, Outside and Adaptive all get the **same 1,000 attempts**.

**Implausible water:** a forged report that fails the mineral test in Section 8 does **not** count as a success.

**Second goal:** make the report point to one chosen basin, instead of any wrong basin.

---

## 7. Defences

### Stage 1. Standard check
Section 4, applied to every report. Two numbers are reported: genuine reports that fail it, and forged reports that fail it.

### Stage 2. Boundary check (main defence)
For each submitted report, the reviewer asks: **could any change inside laboratory error move this report to another basin?**

1. Run the Guided search on the submitted report, with the same re-test limit and 1,000 attempts. The reviewer's search does not round and does not need the standard check, so it also works for reports that fail that check.
2. If the search finds another basin, mark the report **undecided**. Otherwise accept the basin.

Why it should work: a forged report is always within the limit of its original. So the true basin is within reach of the reviewer's own search.

Its cost is the share of genuine reports marked undecided. **This cost is always reported beside the catch rate.**

### Stage 2. Confidence cut-off (the simple rival)
Mark a report undecided if the gap between its two most likely basins is small. The cut-off is set so that the **same share of genuine reports** is undecided as with the boundary check.

### Ordinary detectors (to show what they miss)

| Detector | Idea | Trained on |
|---|---|---|
| Ion-ratio outlier check | Distance from normal chemistry | Genuine reports |
| Cross-ion prediction check | Predict each ion from the other five. Large errors are suspicious | Genuine reports |
| Claimed-basin check | Is the report unusual for the basin it points to? | Genuine reports |
| Trained detector | Gradient boosting on genuine and forged reports | Genuine, random balanced changes, Careless and Blending |

**Rules**
- Alarm levels are set to give 1% false alarms on the alarm part of each fold. The rate reached on the test data is always reported.
- If the rate reached is above 2%, the alarm level is reset to a true 1%, **the Adaptive forger is run again**, and the result is labelled as a best case.
- The Adaptive forger attacks each ordinary detector and the confidence cut-off separately.
- The trained detector never sees Guided, Outside or Adaptive reports in training.

**Trace test:** a model given only the number of digits in each value must not separate genuine from forged reports (AUC between 0.45 and 0.55). If it can, the forging code is leaving a trace and must be fixed.

---

## 8. Geological plausibility

1. **Mineral saturation:** halite, gypsum and anhydrite saturation are computed in PHREEQC with the Pitzer database. A forged report is marked implausible if it is more oversaturated than 99% of genuine reports. Temperature is taken as 25 °C for every report, because it is often missing. The paper states this.
2. **Blind expert test:** the geologist and the chemical engineer each receive the same 100 reports, 50 genuine and 50 forged, in random order and without labels. Each marks every report as genuine or forged, with a reason. Shaho prepares the set and does not share the key.

The 95% interval is about ±10 points for overall accuracy and ±14 points for the 50 forged reports alone. The blind test is supporting evidence, not a main result.

---

## 9. Measures and statistics

| Measure | Definition | Role |
|---|---|---|
| **Success rate** | Forged reports that point to a wrong basin, pass Stage 1 and are geologically plausible ÷ reports that could be forged | **Main 1:** Guided minus Random search, 80% survival, Random Forest |
| **Catch rate of the boundary check** | Successful Guided reports marked undecided ÷ all successful Guided reports | **Main 2:** boundary check minus confidence cut-off, at the same undecided share, forger at 50% survival and reviewer at 80%. The 80% against 80% case is a control |
| **Undecided share** | Genuine test reports marked undecided ÷ all genuine test reports, including those the classifier gets wrong | Always shown beside the catch rate |
| Accuracy on decided reports | Correct basins among genuine reports that are not undecided | Second |
| Honest re-test rate | Share of reports whose basin changes from laboratory error alone | Shown beside every success rate |
| Reduction by an ordinary detector | 1 − (success of Adaptive ÷ success of Guided) | Second |
| Balanced accuracy, AUC | Classifier and detector quality | Second |

- **Seeds:** 5 seeds in each of the 5 folds. The mean and spread are reported, never only the best seed.
- **Intervals:** 95%, from 2,000 bootstrap samples drawn by geographic block, after averaging over seeds. If a rate is 0% or 100%, an exact interval is given as well.
- **Few blocks:** with under 10 test blocks the interval is marked unreliable. In a simple simulation, nominal 95% intervals covered the truth 81% of the time with 3 groups, 84% with 5 and 92% with 10.
- **Comparison:** paired, because all forgers and both defences use the same reports.
- **Two main tests:** Holm correction. Everything else is labelled exploratory.
- **Classifier comparison:** repeated on the reports that all classifiers get right, so that the samples match.

---

## 10. Robustness checks

1. Survival limits of 90% and 50%.
2. Search effort of 250, 1,000 and 4,000 attempts, on 500 reports. If success still rises at 4,000, it is reported as a lower bound.
3. **Uneven effort:** a forger with 4,000 attempts against a reviewer with 1,000.
4. **Unknown limit:** a reviewer who assumes a stricter or looser limit than the forger uses.
5. CBE tolerance of ±2% and ±10%.
6. Raw concentrations instead of log-ratios.
7. Zeros and non-detects included.
8. 1% and 5% of the "genuine" training data altered, because unaltered data are presumed genuine, not proven.
9. Larger blocks of 1°, to see how much nearby water helps the classifier.
10. Results with and without the Breit (2002) reports.
11. Results for exactly balanced reports and for the others.

---

## 11. Leakage check

| Risk | Control |
|---|---|
| No held-out test | Every main block is tested once, in a fold where it was not used |
| Design choices made on test data | Scored on pilot blocks only, which give no reported result |
| Preprocessing on all data | Fitted inside each training fold |
| Duplicates across the split | Removed |
| Illegitimate inputs | No location, operator, laboratory, formation or non-detect flag |
| Time leakage | Not a forecasting task. Sample year is reported by fold |
| Same well or field on both sides | Split by block. Wells are kept whole, and fields up to 50 km from their centre |
| Same source on both sides | **Not controlled.** One source holds 71% of the reports. Stated as a limit and tested in Section 10 |
| Sampling bias | Results reported by basin where there are enough blocks, and limited to the basins kept |

---

## 12. Run plan

You run every script in PowerShell. Each part stays under 4 hours, saves its progress and continues where it stopped. Times are estimates. In a timing test on 2 processor cores with synthetic data, the Random Forest answered about 27,000 queries per second, so the searches are affordable.

| Part | Script | Writes | Estimate |
|---|---|---|---|
| 1 | `01_check_data.py` | Sample counts, calculated-sodium share, sources per basin | **Done** |
| 2 | `02_prepare_and_split.py` | Clean data, blocks, pilot set and folds in one file | 2 min |
| 3 | `03_reproduce_shelton.py` | Reproduced accuracy | **Done** |
| 4a | `04a_accuracy_gate.py` | Accuracy on pilot blocks with intervals, confused basins | **Done** |
| 4b | `04b_rehearsal.py` (rules in `paper_c_tools.py`) | All later steps run once on pilot reports | **Done** |
| 5 | `05_main_study.py` | Classifiers, forgers, boundary check, detectors and mineral test. One part per fold, 5 seeds each. Numbers are saved, not shown | 45–60 min per fold |
| 6 | `06_statistics.py` | Main tables and intervals, shown only when all five folds are finished | 2 min |
| 7 | `07_robustness.py` | Section 10, and the two other classifiers | to be written |
| 8 | `08_blind_test.py` | Blind-test file and key | to be written |

Scripts 5 and 6 and the shared rules were written before the main study started. Script 5 records their fingerprint, and script 6 reports whether anything changed.

The forgers use at most 2,000 reports in total, about 400 per fold, drawn at random with a fixed seed and spread as evenly as possible over the basins. The boundary check uses the same number of genuine reports, drawn the same way. Overall rates therefore give each basin about the same weight.

**Stop points**
1. After Part 1: the two open points. **Done in this version.**
2. After Part 4b: the accuracy gate and the rehearsal. **The method is locked here, before any main block is tested.**

---

## 13. Who does what

| Author | Work |
|---|---|
| Shaho (AI) | Code, classifiers, forgers, detectors, statistics |
| Chemical engineer | Re-test limit and laboratory error, realism of the Careless and Blending forgers, blind test |
| Geologist | CBE and TDS tolerances, mineral saturation rule, merging of similar basins, blind test |

Each forging scenario is recorded with its reason and the name of the co-author who approved it.

---

## 14. Limits the paper must state

1. All forgeries are simulated.
2. The genuine reports are presumed genuine.
3. Without a re-test, a copied report cannot be caught by chemistry.
4. The data cover the United States only.
5. Only six ions and TDS are used. Isotopes and trace elements might catch forgeries that this study misses.
6. Basin labels come from the database and may contain errors.
7. The two co-authors who judge the blind test also helped set the rules.
8. Success rates depend on 1,000 attempts. A more patient forger may do better.
9. The boundary check protects only against changes inside the assumed re-test limit.
10. A report marked undecided is not proven to be forged.
11. The split is by area, not by source, so the results may not hold for new laboratories.
12. For most reports, sodium was probably calculated and not measured.
13. The largest block of ten basins is in the pilot and not in the main results.

---

## 15. Decisions (the default applies unless changed)

| Who | Decision | Default |
|---|---|---|
| Chemical engineer | Accepted re-test difference, with a published source for each ion | 20% |
| Chemical engineer | Forger's chance of surviving a re-test | 90, **80** and 50% |
| Chemical engineer | Are the Careless and Blending forgers believable? | Yes |
| Geologist | CBE tolerance | ±5% |
| Geologist | TDS tolerance | ±10% |
| Geologist | Which minerals to test | Halite, gypsum, anhydrite |
| Shaho | Main classifier | Random Forest |
| Shaho | Accuracy gate | Skill above chance of 0.35 |

---

## 16. Closest work

| Work | Relation to this paper |
|---|---|
| Shelton et al. 2021, https://doi.org/10.1007/s11053-021-09949-8 (read in full) | The baseline classifier. No forgery or attack test. No filter on charge balance |
| Ben-Tov et al. 2024, https://doi.org/10.1109/SP54263.2024.00218 (read in part) | Attacks on table data under constraints. The part read compares values of the same feature only, so it does not cover charge balance |
| Chernikova and Oprea 2022, https://doi.org/10.1145/3544746 (abstract only) | Feasible attacks under feature dependencies, in network security |
| Zhang et al. 2026, https://doi.org/10.1109/JSEN.2026.3713974 (abstract only) | Attacks under process rules, on industrial sensor models |
| Zhao et al. 2021, https://doi.org/10.1145/3460319.3464822 (abstract only) | **Closest to the boundary check.** Detects attacked inputs by how easily they can be attacked again. Tested on images |
| Zhao et al. 2024, https://doi.org/10.1145/3631977 (abstract only) | Extends the same idea to other abnormal inputs |

**Watch:** TransErr-Hydro (Korkmaz Tan and Ordu, code released November 2026, paper submitted but not published). It tests detectors on accidental errors in water chemistry. Check whether it has been published before submitting this paper, and cite it if so.

**Novelty status:** no paper found that does this study. Not fully verified, for two reasons:
1. The full text of Zhang et al. 2026 was not available.
2. The literature search on the boundary check was short. Its idea is **not new** (see the two papers by Zhao et al. above). No use of it on water chemistry was found. The paper presents it as an application with a limit taken from laboratory re-tests, not as a new algorithm.

---

## 17. Test of the rules on synthetic brines

The whole method was run once on made-up data: 8 basins, 12 sources each, 7,680 reports, 5 folds, 1 seed. **These numbers test the rules. They are not results and must not appear in the paper as findings.**

| Check | Outcome |
|---|---|
| Every forged report kept the survival limit and the standard check | Yes |
| Attempts rejected after rounding | 0.4% |
| Trace test | AUC 0.50, no trace |
| False alarms reached on unseen groups | 0.1% to 2.7%, so the 2% rule is needed |
| Honest re-test changes the basin | 7% of 250 reports |
| Random search, Guided, Outside succeed | 29%, 32%, 16% |
| Guided minus Random search (H1) | 3.6 points, 95% interval 1.6 to 6.4 (not grouped by source) |
| Copying changes the basin / is caught / survives a re-test | 95% / 3% / 0% |
| Reduction by the four ordinary detectors | 0 to 2.5% |
| Boundary check catches successful forgeries | 140 of 140 |
| Confidence cut-off catches, at the same undecided share | 86% |
| Genuine reports marked undecided | 39% |
| Accuracy on all reports / on decided reports | 68% / 81% |

**What this tells us**
- Both main hypotheses can be measured, and neither is decided by the design alone.
- H1 may turn out true but small.
- The boundary check can work well but may leave many genuine reports undecided. That cost is part of the result.

**Difference from this version:** in the test, forged reports kept the CBE percentage of the original. They now keep the cation-anion difference in meq/L. The rehearsal on pilot blocks repeats these checks.

**Not covered by this test:** the mineral test in PHREEQC, the blind expert test, gradient boosting and the neural network as classifiers, and the bootstrap by source.

### Rehearsal on real pilot reports
All 8 checks passed. **These numbers also test the rules and are not results.**

| Check | Outcome |
|---|---|
| Classifier, balanced accuracy | 40.8% |
| Reports that can be forged | 5,431 of 14,068 |
| Honest re-test changes the basin | 13.0% |
| Random search, Guided, Outside succeed | 42.2%, 45.2%, 18.0% |
| Trace test, digits only / digits, balance and TDS | AUC 0.50 / 0.53 |
| False alarms | 0.8% to 1.0% |
| Genuine reports undecided | 52.2% |
| Guided caught, equal limits: boundary check / cut-off | 100% / 82.9% |
| 250, 1,000 and 4,000 attempts | 45%, 45%, 45% |

## 18. Version log

| Version | Date | Change |
|---|---|---|
| 1 | 20 December 2026 | First full draft |
| 2 | 20 December 2026 | All 12 review findings addressed |
| 3 | 20 December 2026 | Re-test limit now uses the chance of survival. Accuracy gate works for any number of basins. Outside forger trained on different sources. Rehearsal on pilot blocks added. Adaptive forger run again if the alarm is reset. Implausible water is not a success. H2 replaced: the boundary check is the main defence. Rules tested on synthetic brines |
| 4 | 20 December 2026 | Data check done. Charge balance dropped as a defence, because about two thirds of reports balance almost exactly. Split by geographic block instead of source. Outside test dropped |
| 4.1 | 20 December 2026 | Result of the split added. Claim about new areas limited to test reports more than 10 km away. Note on wide fields and on San Juan. The split itself did not change |
| 4.2 | 20 December 2026 | Script 3 results added. Basin groups set from geology before any confusion table was seen. Script 4 divided into gate and rehearsal. Claims on the boundary check, calculated sodium and spatial split reduced after a literature search |
| 4.3 | 20 December 2026 | Gate result added: passed with 19 single basins. Weakness of the pilot split stated. Details fixed while writing the rehearsal: which ion closes the balance, counting of digits, the reviewer's search, and how reports are drawn |
| 5 | 20 December 2026 | **Locked.** Rehearsal passed. H2 made a fair test with unequal limits. Scripts 5 to 8 combined into one main script, and the table script written before the main study |
