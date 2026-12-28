# Joint coverage and boundary refinement

A proposal can place one edge correctly while missing the other three. Its confidence score applies to the entire box. LI and LD retain the four coordinates so that evidence for one edge can influence the final box independently of the others.

## Minimum-area search region

Write $a=(l,t,r,b)$ for nonnegative expansion in units of the anchor width and height. Let $L$ denote the distance to the frame on each side, and let $s_i$ be an in-frame joint expansion scenario. The LI Raw solver computes

$$
\min_{0\le a\le L} (1+l+r)(1+t+b)-1
\quad \text{subject to}\quad
\left|\bigcup_{j=1}^4 \{i:s_{ij}>a_j\}\right|\le 5.
$$

Each of the 100 scenarios specifies all four edges. Suppose the left and bottom limits each miss five scenarios and the other two limits cover all 100. If the same five scenarios fail on both edges, the rectangle covers 95. If the two sets of misses are disjoint, it covers 90. Both cases have identical marginal coverage. The union in the constraint distinguishes them.

For a feasible solution, every coordinate must reach at least the sixth-largest value on that side. Lower each coordinate to the largest observed value it already covers. This preserves coverage and can only reduce area. It therefore suffices to examine the six largest values per coordinate, at most $6^4=1{,}296$ rectangles. The union at the smallest thresholds contains at most 20 indices. The [solver](../lild/raw.py) encodes them in a single integer per trial and counts the set bits. Tied boundaries are covered.

The minimum is exact for these 100 scenarios. The experiment used a separate calibration step to obtain the L4 search limits. Covering 95 sampled scenarios does not guarantee 95% coverage on future images.

## Separating boundary estimates from search limits

The [boundary network](../lild/net12.py) predicts a joint distribution of signed offsets from the detector box. At tier 4, the visual model combines box geometry, candidate association scores and pixels sampled at two scales along each edge. It draws 128 possible boxes before applying the LI limits. The [solver](../lild/policy.cpp) then restricts each offset to $-0.49\le d_j\le a_j$. This allows the final box to shrink on one side and grow on another.

To measure how much the search limits matter, the study held the network, draws and robust decision rule fixed and replaced LI Raw with the tree-based ranking method TreeRank.

| Fixed robust LD | Mean LI Raw area / anchor | Mean TreeRank area / anchor | Smaller search area | Matching final boxes |
| --- | ---: | ---: | ---: | ---: |
| Validation | 2.632 | 3.491 | 24.61% | 1,190 / 1,196 |
| Exploratory replication | 2.366 | 3.396 | 30.35% | 318 / 319 |

Each area is divided by its own anchor area before averaging. The relative reduction is $1-\overline{A}_{\mathrm{Raw}}/\overline{A}_{\mathrm{TreeRank}}$. TreeRank contained more complete annotations at the inflation stage. Its additional area changed the final box for only six validation cars and one replication car. These measurements describe geometry. The study did not measure runtime savings.

## Decision rules

For a candidate move $d$ and sampled box $Y_i$, let $g_i(d)$ be its change from the original box in region recall, region precision and IoU. Write $s_i(d)$ for the mean of these three changes and $\bar s(d)$ for its average over the scenarios.

The robust rule assigns each candidate the score

$$
0.75\,\bar s(d) + 0.25\,\mathrm{LowerMean}_{0.05}(s_i(d))
-0.005\sum_j(q_j+v_j+u_j)|d_j|.
$$

The lower mean averages the worst 5% of sampled gains. With 128 scenarios, that includes the six smallest values and 40% of the seventh, divided by 6.4. An edge costs more to move if many samples place it close to the detector edge ($q$), the object is small ($v$) or the estimates disagree ($u$).

The calibrated gain rule estimates the error in each predicted metric change using out-of-fold observations. For metric $k$, a learned head supplies an adjustment $c_k(d)$ and an uncertainty estimate $\sigma_k(d)$. The rule scores a proposed move by its lowest adjusted gain across the three metrics.

$$
\min_k \{\bar g_k(d)+c_k(d)-0.1\max(0,\sigma_k(d))\}.
$$

The uncalibrated control sets $c_k=0$ and keeps the uncertainty penalty. Under the same Constrained Joint search limits, calibration reduced the number of IoU losses greater than two percentage points by 86.8% on validation and 90.0% on replication. Large positive changes also became less frequent. The [paired counts](evaluation.md#search-limits-and-calibration) show both effects.

## Related work

[Weighted Boxes Fusion](https://arxiv.org/abs/1910.13302) uses confidence scores to average proposal coordinates. Here the proposals inform a joint distribution, and the search region can extend beyond all of them. [Cascade R-CNN](https://arxiv.org/abs/1712.00726) trains successive detectors for increasingly precise localization. LD operates on saved detections, which allows the decision rule to change while the detector stays fixed.

[He et al.](https://arxiv.org/abs/1809.08545) learn localization variance together with box regression. LD uses joint boundary samples to estimate the gain from each proposed correction. [Timans et al.](https://arxiv.org/abs/2403.07263) construct conformal prediction intervals for bounding boxes. The LI Raw constraint applies to the supplied scenarios and makes no conformal coverage claim. These papers provide methodological context. The experiments did not evaluate their published implementations.

## Data sources

The [results archive](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.1/lild-results-v0.2.1.zip) contains `tables/independent_LI_to_LD.csv` for search area and final agreement, `diagnostics/01_candidate_envelopes.csv` for containment and `tables/all_5382_object_counts.csv` for large gains and losses. The [summary table](../results/summary.csv) includes both search rules.
