# Why separate the search region from the final box?

A detector can locate a car confidently while clipping its bumper. A nearby candidate might cover the bumper but also include much of the road. Giving that candidate one confidence weight for the whole rectangle couples a useful edge to three potentially poor ones. This project separates three questions. How far could the object extend? Where is each edge likely to be? Which proposed movement is worth the risk?

## 1. Spend the miss budget on whole objects

Write $a=(l,t,r,b)$ for nonnegative expansion in units of the anchor width and height. Let $L$ denote the distance to the frame on each side, and let $s_i$ be an in-frame joint expansion scenario. The LI Raw solver computes

$$
\min_{0\le a\le L} (1+l+r)(1+t+b)-1
\quad \text{subject to}\quad
\left|\bigcup_{j=1}^4 \{i:s_{ij}>a_j\}\right|\le 5.
$$

There are 100 scenarios. Suppose the left and bottom edges each miss five. When the misses refer to the same five scenarios and the other edges cover all 100, the box covers 95. When the two sets are disjoint, it covers at most 90. Four marginal thresholds cannot distinguish these outcomes. A union of bit masks can.

For a feasible solution, every coordinate must reach at least the sixth-largest value on that side. Lower each coordinate to the largest observed value it already covers. This preserves coverage and can only reduce area. It therefore suffices to examine the six largest values per coordinate, at most $6^4=1{,}296$ rectangles. The union at the smallest thresholds contains at most 20 indices. The [solver](../lild/raw.py) encodes them in a single integer per trial and counts the set bits. Tied boundaries are covered.

This is exact for the finite scenario objective. A separate calibration stage set the study's L4 search limits. Neither the finite optimization nor the target name alone guarantees coverage of future objects.

## 2. Predict the boundaries once, then vary the search limit

The [boundary network](../lild/net12.py) estimates a joint distribution of signed displacements from the original box. At the richest input tier it combines geometry, candidate association and image evidence sampled at two scales along each edge. The network receives no LI region. The [decision engine](../lild/policy.cpp) sees the outer bound only when evaluating possible refinements. Each candidate adjustment satisfies $-0.49\le d_j\le a_j$.

This design lets a proposed edge extend beyond every retained detection, or move inward when the anchor already contains background. It also makes a controlled comparison possible. Keep the network, 128 draws and decision policy fixed, then change only the permitted region.

| Fixed robust LD | Mean LI Raw area / anchor | Mean TreeRank area / anchor | Smaller search area | Matching final boxes |
| --- | ---: | ---: | ---: | ---: |
| Validation | 2.632 | 3.491 | 24.61% | 1,190 / 1,196 |
| Exploratory replication | 2.366 | 3.396 | 30.35% | 318 / 319 |

The area comparison uses the ratio of mean normalized areas. TreeRank, a tree-based ranking policy, reached higher complete containment in the inflation stage. The final robust decision rarely needed that extra space on these samples. The figures measure geometry. A speed or memory claim would require separate profiling.

## 3. Learn which changes help

For a candidate move $d$ and sampled box $Y_i$, let $g_i(d)$ be its change from the original box in region recall, region precision and IoU. Write $s_i(d)$ for the mean of these three changes and $\bar s(d)$ for its average over the scenarios.

The robust action scores a finite menu using

$$
0.75\,\bar s(d) + 0.25\,\mathrm{LowerMean}_{0.05}(s_i(d))
-0.005\sum_j(q_j+v_j+u_j)|d_j|.
$$

The lower mean averages the worst 5% of scenario gains, including a fractional observation at the boundary. The terms $q,v,u$ reflect near-zero displacement mass, small image extent and dispersion. This gives the decision a reason to preserve an edge that is already accurate or particularly sensitive to a small movement. The lower tail refers to sampled scenarios, so the score cannot guarantee worst-case performance on future images.

The calibrated action takes a different approach. It uses out-of-fold data to estimate errors in the predicted gains for the proposed move. For each metric $k$, the head supplies an adjustment $c_k(d)$ and an uncertainty term $\sigma_k(d)$. Its score is

$$
\min_k \{\bar g_k(d)+c_k(d)-0.1\max(0,\sigma_k(d))\}.
$$

The uncalibrated control omits $c_k$ while keeping the uncertainty penalty. With the same Constrained Joint search region, the calibrated policy reduced losses above two IoU points by 86.8% on validation and 90.0% on replication. It also made fewer large positive changes. This is the most direct evidence for learning the effect of a move separately from predicting the boundary itself.

## Where the design fits

| Prior approach | Shared question | Contribution explored here |
| --- | --- | --- |
| [Weighted Boxes Fusion, Solovyev et al.](https://arxiv.org/abs/1910.13302) | How can several boxes inform a location? | Nearby proposals inform a joint uncertainty model. A search region can extend beyond their envelope. |
| [Cascade R-CNN, Cai and Vasconcelos](https://arxiv.org/abs/1712.00726) | How can a box be refined to higher IoU? | The original detector stays fixed. A downstream policy can be changed without fitting another detector. |
| [Bounding Box Regression with Uncertainty, He et al.](https://arxiv.org/abs/1809.08545) | How should uncertainty influence localization? | Joint scenarios support competing decisions with explicit objectives for movement, lower-tail risk and gain calibration. |
| [Adaptive Bounding Box Uncertainties, Timans et al.](https://arxiv.org/abs/2403.07263) | How can uncertain object edges be represented? | The outer rectangle is used as a constraint for a second localization decision. Its finite-sample objective differs from a conformal coverage guarantee. |

These papers give methodological context. The study did not benchmark their published implementations. The contribution evaluated here is the combination of joint coverage, a region-independent boundary model and a separately calibrated decision. The [study results](evaluation.md) identify which parts the comparisons can support.

## Trace the numbers

The [results archive](https://github.com/ReviveCoding/localization-inflation-deflation/releases/download/v0.2.0/lild-results-v0.2.0.zip) contains `tables/independent_LI_to_LD.csv` for search area and final agreement, `diagnostics/01_candidate_envelopes.csv` for containment and `tables/all_5382_object_counts.csv` for large gains and losses. The [summary](../results/summary.csv) contains the two matched search policies and their exact counts.
