# Risk-Aware Localization Inflation and Deflation

The planned report covers the geometry, decision rules and evaluation of LI v1.5 and LD v1.2. Allow 30 pages for the main text and 32 for derivations, model details and secondary analyses, plus references.

## Main text

### 1. Introduction (2 pages)

Introduce a car whose highest-scoring box misses one edge. Lead with high-IoU transitions and the matched cohort. Introduce the four comparisons in Table 2.

- F1. One matched car, six panels. Original box, proposals, joint boundaries, LI limits, feasible decisions and final box. Use identical crop coordinates.

### 2. Related work (2 pages)

Compare proposal voting, search-region localization, learned uncertainty and detector refinement. Give each method credit for what it already does.

- T1. Published approaches and the specific question each method addresses. Cite the method in each row.

### 3. Problem formulation (2 pages)

Define the detector box, associated proposals, search limits, signed offsets and per-object overlap metrics.

- F2, F3 T3. Show a low-score proposal with one useful side, then the geometry of an inward error. Define signs, units, thresholds and denominators.

### 4. Localization errors (2 pages)

Derive sensitivity to object size. Trace gross recovery, discarded coverage and the cost of extra area.

- F4 T4. Compare identical marginal coverages with overlapping and disjoint misses. Report per-edge shifts before and after refinement.

### 5. Localization inflation (3 pages)

Derive the finite joint solver. Separate its exact minimum from L4 calibration. Contrast ranked, uniform and learned regions.

- F5, F6 T5, T6. Plot the finite feasible set and the full-capture versus area frontier. Show the four target pairs and compare search-limit families at a common level.

### 6. Localization deflation (4 pages)

Follow the input tensors, boundary network, bias estimate and joint samples through the three focal decision rules.

- F7, F8, F9 T7, T8. Draw the network, eight edge strips and a scored decision menu. Tabulate tensor definitions, the ten action rules and their matched controls.

### 7. Theoretical analysis (3 pages)

Give proofs of the coverage bound and error decomposition. Establish when the search limit can change the selected action.

- F10 T9. Show nested rectangles with the attainable intersection. Link the seven results to assumptions, equality cases and counterexamples.

### 8. Experimental design (3 pages)

Define matching, training routes, development splits, fixed comparisons, author clusters and multiplicity corrections.

- F11 T10, T11, T12. Trace the training, calibration and test partitions. List sample flow, development factors and registered hypotheses with clustering units.

### 9. Independent results (4 pages)

Show raw scores, per-baseline advantages and trade-offs. Follow the primary comparison with exploratory replication.

- T2A to T2D T13, T14. Show the named advantages and trade-offs, then report absolute means and adjusted component bounds. Link all 2,690 alternatives.
- F12, F13 T15, T16. Plot paired endpoint intervals with a zero line. Show both directions across IoU thresholds and both directions of large changes.

### 10. Component analysis (3 pages)

Vary one stage at a time. Examine candidate saturation, edge contributions, seed stability and the cost of a harmful move.

- F14, F15 T17, T18. Decompose IoU loss on a common scale. Display normalized size and four-edge contributions, with the bottom edge reported separately.
- F16, F17 T19, T20. Plot candidate saturation and utility under asymmetric loss. Tabulate all seeds and sensitivity to condition weighting and effect margins.

### 11. Use and limitations (1 page)

Specify required inputs, training records, coverage assumptions, failure modes and measurements needed for deployment.

- F18 T21, T22. Show gains and harms. Link each policy to its intended use and required inputs. Distinguish measured capabilities from pending system tests.

### 12. Conclusion (1 page)

State which gains persisted, which depend on the comparator and what remains unknown about full detection.


## Appendix

### A. Proofs and notation (4 pages)

Area algebra, union bounds, discrete reduction, signed-offset limits, equality cases, score ties and utility crossings.

### B. Search limits (5 pages)

List all 66 regions and their inputs. Separate earlier LI Raw from the ten v1.5 policies. Give all four calibration targets and the reference construction.

### C. Decision rules (4 pages)

Specify the ten LD actions, ten controls, action menus, movement weights, calibration features and handling of an unchanged detection.

### D. Features and learning (4 pages)

Dictionary of 84 input fields, tier-specific transforms, proposal masks, visual patches, bias and scale outputs, and association supervision.

### E. Training and calibration (3 pages)

Group splits, source and target supervision, out-of-fold residuals, model settings, seeds 1501 to 1505 and coordinate averaging.

### F. Development results (4 pages)

All 25 conditions, sample sizes, five single seeds, ensemble, feature tiers, image switch, coverage levels, route sensitivity and margins.

### G. Independent evidence (5 pages)

Separate sample tables, author clusters, all primary comparisons, 84 component estimates per sample, secondary screening and robustness diagnostics.

### H. Reproducibility (3 pages)

Versions, commands, input provenance, model files, archive digests, numerical parity checks and dependencies for a complete rerun.

## Related work

These studies inform the methodological comparison. The current experimental archive does not establish performance against their published implementations.

| Source | Published approach | Comparison with LI and LD |
| --- | --- | --- |
| [Soft-NMS](https://arxiv.org/abs/1704.04503), Bodla et al. | Reduces scores of overlapping detections. | LI keeps associated coordinates as boundary evidence. LD can move different edges in different directions. |
| [DIoU-NMS](https://arxiv.org/abs/1911.08287), Zheng et al. | Uses overlap and center distance in the suppression decision. | Evaluate search limits after association. An experiment on suppression would also need to track changed matches. |
| [Box voting](https://arxiv.org/abs/1505.01749), Gidaris and Komodakis | Nearby detections vote on coordinates after suppression. | A normalized vote with nonnegative weights stays within the observed range. LI can reach beyond the observed proposal envelope. |
| [Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302), Solovyev et al. | Combines predicted coordinates through confidence-weighted averaging. | A low-scoring proposal can inform one side of the final box. The final action depends on the predicted gains for the entire rectangle. |
| [LocNet](https://arxiv.org/abs/1511.07763), Gidaris and Komodakis | Infers row and column probabilities within a search region. | The search-region idea has precedent. LI explicitly optimizes the region against four-edge scenarios and evaluates its effect on LD. |
| [Faster R-CNN](https://arxiv.org/abs/1506.01497), Ren et al. | Shares feature computation across region proposal and detection. | The study keeps YOLOv5s fixed. Its separate decision stage can consume stored proposals and edge strips. |
| [Cascade R-CNN](https://arxiv.org/abs/1712.00726), Cai and Vasconcelos | Trains successive detectors at higher overlap thresholds. | The boundary prediction can be reused across alternative search limits and costs for the same detections. |
| [RefineBox](https://arxiv.org/abs/2307.11828), Chen et al. | Refines boxes from a frozen DETR model using its features. | Highlight the proposal and pixel interface, the search-area objective and the choice of decision rule. A frozen detector alone is established practice. |
| [KL loss and regression](https://arxiv.org/abs/1809.08545), He et al. | Estimates box transformations and localization variance jointly. | LD scores candidate actions using samples from a distribution over all four boundaries. |
| [Generalized Focal Loss](https://arxiv.org/abs/2006.04388), Li et al. | Learns localization distributions and quality-aware classification. | LD translates a joint distribution into changes in area recall, precision and IoU for an existing detection. |
| [Multivariate calibration](https://arxiv.org/abs/2207.01242), Küppers et al. | Models dependencies between spatial outputs during recalibration. | Distinguish calibrating a predictive distribution from correcting an estimated metric gain for a proposed move. |
| [Two-step conformal boxes](https://arxiv.org/abs/2403.07263), Timans et al. | Constructs bounding-box intervals with coverage guarantees under stated assumptions. | LI Raw solves a finite optimization exactly. The empirical coverage of the calibrated rectangle remains a measured quantity. |

## Study data

Use the [versioned release](https://github.com/ReviveCoding/localization-inflation-deflation/releases/tag/v0.2.1) and the [published aggregate archive](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-results-v0.2.1.zip). The study identifiers inside each data table are stable across validation and replication.
