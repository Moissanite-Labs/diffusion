# Stage-2 surprise analysis: repair and turning

The two neural experiments expose different failures of the original predictions. Four tests examine the measurements, change the basis of comparison, invert the expected mechanism and establish the limits of the findings.

The original result remains 6 of 7 gates. N1-2 fails. N2-2 passes its endpoint branch and fails both smoothness comparisons. The replay distinguishes rejected private proposals, committed resets and subsequent refills. The unhysteretic controller often cancels its own proposals. Full sometimes undoes useful assignments while its latches remain stable.

In the continuous task, Full turns more even after resampling by distance, while the antisymmetric share of its learned Jacobian falls.

The [Stage-2 results](../cpp20/stage2_neural/RESULTS_STAGE2.md), [C++ source](../cpp20/stage2_neural/dssc_stage2_neural.cpp) and [neural verifier](../cpp20/stage2_neural/verify_stage2_neural.py) define the frozen screen. Line numbers refer to that C++ file. Training updates the smooth proposal. Hard scan decisions use frozen weights.

The exploratory native replays and ablations reuse the same five seeds. The original replay reproduced the science JSON and manifest byte for byte before exporting diagnostics. The observations come from instrumentation of candidates, commits and Jacobians. Five unanimous signs give two-sided sign probability 1/16 under the fair null.

Fresh confirmatory data and matched runtime comparisons remain open.

## A | Why did the controller with fewer violations change more labels?

### L0. Record the failed prediction

The prediction was fewer committed changes than unhysteretic remasking (U) **and** at least 20% fewer violations than the matched random reset. Full reduced violations by 4986/9626 versus naive (51.797216%), 8034/12674 versus random (63.389617%) and 4833/9473 versus U (51.018685%). It spent 3,155 flips per seed versus 601.8, worse on every seed. A two-clause gate needs both clauses.

|Stage-2 arm, totals over 2,560 cases|Failed rows / 20,480|Valid cases|Resets|Charged flips|
|---|---:|---:|---:|---:|
|Irreversible|9,626|10|0|0|
|U|9,473|20|56,109|3,009|
|Shared confidence|9,066|15|7,396|7,396|
|Full dense or valve|4,640|147|45,312|15,775|
|Random|12,674|8|45,312|36,989|

All original arms recovered zero hidden sequences. Full's editable error was 74.84%, U's 72.63%. Per seed U/Full flips were 658/3197, 709/3310, 561/3118, 569/3130, 512/3020. Dense/valve scan discrepancies and random budget mismatches were both zero.

### L1. Why can committed labels stay fixed while the checker keeps firing?

Lines 121–135 and 207–285 give the answer. Mask 8 fails every incident row when scoring V. Only **complete** false rows request resets. From an immutable old buffer the denoiser fills at most two masks into a private candidate, then serves up to two distinct reset requests. Scan 16 fills all remaining masks and forbids resets.

Old assigned values never get overwritten directly with different labels. The charged event is exactly old nonmask → committed mask. A later refill is free. So is a new proposal rejected before commit.

U starts from each row's owner, moves to an editable operand of strictly smaller selected proposal probability if available, and keeps row order. It appends old-site negative signed margins, with no bans, dwell or hold. Full takes the maximum numeric rank in each row, sorts these owners by increasing rank, then appends nonheld old sites with normalized margin strictly below −0.12.

The normalized signal uses the current probability minus the best other probability divided by √((16−k)/16). SET requires ≥0.12, two same-value hits and valid dependencies. The row requests precede soft requests and deduplicate. A served Full reset bans that symbol using the **old** parent signature. Changed signatures or exhausted choices clear bans.

Training at lines 159–178 supervises masked positions only. Confidence of an already visible token is therefore a separate calibration question.

|Replay ledger|U|Full|
|---|---:|---:|
|Row cancellation before first commit of that attempt|53,100|29,537|
|Row reset of old label|2,275|8,558|
|Soft reset of old label|734|7,217|
|Unchanged label buffer despite resets, scans|23,411|8,341|
|Such a stall on scan 15 and invalid at exit, cases|2,436|1,436|
|Zero flips and invalid at exit, cases|1,446|0|

There were 6,548 rows failed only by U, 1,715 only by Full and 2,925 by both. Of those 6,548, Full actually served the defining row's hard request on 5,326 at least once, including private cancellations. This is a paired row comparison. It cannot identify a single decisive reset. U can regenerate the same candidate from the same visible state, cancel it and spend its budget again.

Its fixed weights see no tick feature. The soft threshold is zero, so positive noise rescaling preserves its sign. An unchanged U label buffer in such a nonfinal scan repeats under the same rule until the forced final fill. This is a genuine stalled branch without any frozen U latch.

### L2. Why distinguish a reset, a repair and a return?

For a specified sequence of unit events with signed row change d, define

$$
 \Delta_{\rm total}=\sum_e 1
 =\underbrace{\sum_e[ d_e<0]}_{\Delta_{\rm repair}}
 +\underbrace{\sum_e[ d_e=0]}_{\Delta_{\rm neutral}}
 +\underbrace{\sum_e[ d_e>0]}_{\Delta_{\rm regress}} .
$$

Counts partition events. The weighted sum of changes telescopes on a complete path. A repair can remove two failures and a neutral change can exchange one bad row for another. The event convention is essential. The table gives exact replay counts in repair / neutral / regress order. Each cell sums to the same Stage-2 charge for that arm.

|Attribution of each charged change|U|Full|
|---|---:|---:|
|Mask old labels first, index order, before free writes|0 / 1,881 / 1,128|0 / 8,720 / 7,055|
|Sign of whole synchronous scan, assigned to each charged site|1,030 / 1,138 / 841|6,881 / 4,750 / 4,144|
|Pair reset to next committed refill, carry last known label through masks|300 / 2,442 / 267|5,755 / 4,320 / 5,700|
|Same pairs on a complete vector initialized by each site's first committed label|334 / 2,410 / 265|5,916 / 4,068 / 5,791|

The first line isolates literal mask writes. Deleting an operand cannot make a row true. The second shares credit with other simultaneous writes and can duplicate it. In the third, unvisited sites remain masks until first assignment. Update the carried vector at each committed fill in ascending index order, charging only revisits.

Net V drops from free first writes and paid revisits are 11,008 and −1 for U, 15,858 and −18 for Full. Thus 20,480−15,858+18=4,640. The fourth line uses future first labels only for offline analysis. Apply revisits in time then index order. This gives complete endpoints and no free writes in the intervening accounting path. The vector is used only offline.

These serializations do not change the synchronous controller. Joint row credit can move with order.

On that fourth basis Full's hard resets give **5,551 / 2,603 / 404** and soft resets **365 / 1,465 / 5,387**. U gives 261 / 1,978 / 36 and 73 / 432 / 229 respectively. These counts motivated the row-only intervention. Causal attribution would require an intervention because the refill can occur in a changed context.

### L3. Why does low churn need a progress condition?

**Lyapunov–Hamming bound.** Fix the same checklist, anchors and right sides throughout. Each binary violation indicator reads at most r sites. Let D be the maximum number of rows incident on any editable site. For D>0 and any two states x,y, only rows meeting the changed set S can change truth. Hence

$$
 |V(x)-V(y)|\le |\bigcup_{p\in S}I(p)|\le\sum_{p\in S}\deg p
 \le D\,d_H(x,y).
$$

For a path with C charged changes covering every endpoint-different site,

$$
 C\ge d_H(x,y)\ge\left\lceil (V_{\rm init}-V_{\rm final})_+/D\right\rceil .
$$

Here D=2, so the lower bound is ceil(positive V drop / 2). Zero degree permits no drop. This is sharp, with equality when changing a shared symbol repairs D otherwise disjoint rows. The stronger absolute-difference version also bounds regressions. Summing casewise ceilings preserves information lost by pooling. V is a candidate Lyapunov function. A monotone-descent guarantee remains open.

This applies to Hamming path length including masks and to Stage-2 charges **from a complete initial commitment**, since a changed initial site must first lose its old value. For an arbitrary partially masked start let F count initially masked sites whose endpoint differs. The charge bound weakens to max(0, ceiling−F). From all masks the universal Stage-2 lower bound is **zero**.

Naive already drops 10,854 failures for free. Subtracting U's final V from Full's or billing Full for naive's trajectory would compare different paths.

Write each group as anchor, A, B, C. Then C_g=A_g+B_next mod 8 and A_g+B_g+anchor_next equals the public bit mod 2. Here r=3 and D=2 (A,B have degree two, C one). With all public data zero, A₀=1 alone violates two rows. Doing nothing costs zero and leaves both. Changing to zero costs one and fixes both.

The sequence 1→3→1→0→1→0 costs five with two repairs, two neutral moves and one regression. A controller may need neutral work too. At all-zero labels with only bit 0 flipped, one parity fails. A single input change breaks a sum, so two edits are necessary and sufficient.

### L4. How far from feasibility, and how much return traffic?

For the public feasible set S define d*(x)=min over y in S of Hamming distance. For a feasible endpoint C≥d*(x)≥ceil(V(x)/2). For an arbitrary endpoint use C≥|d*(x)−d*(y)| by triangle inequality. The nearest feasible point need not be the hidden sample.

**Exact solver for the audit only.** Enumerate the 16 parity patterns of the B sites. Each fixes all A parities from the parity rows. The four triples (A_g,B_next,C_g) now separate. Pay one for each input whose parity must change. Pay one more if C has the wrong sum parity, or if both inputs already have the correct parities but their sum is wrong.

When a forced input is free to change and C has correct parity, choose that input to complete the sum after setting the other. When neither is forced and the sum fails, changing C suffices. This proves the local minimum. The verifier compares all 2,048 local cases against exhaustive values, then minimizes the four-cost sum over parity patterns.

|Sums of per-case distances and charges|U|Full|
|---|---:|---:|
|First committed vector V → final V|9,535 → 9,473|4,776 → 4,640|
|d* first → final|7,553 → 7,524|4,477 → 4,317|
|Sum of positive-drop ceilings from first vector|229|900|
|Hamming first to final|889|8,430|
|Changed-value revisits|924|14,493|
|All charges|3,009|15,775|
|Cases with charges below initial d*|2,090|0|

A common frozen proposal can instead mean the irreversible neural completion. Its d* sums to **7,692** and V to 9,626. From it to U and Full the endpoint Hamming sums are 5,222 and 12,330, with casewise drop floors 900 and 3,174. U's 3,009 charges are even below 5,222 because it never initialized from that proposal.

Most of Full's advantage already appears in the different first committed labels. The 4,759 first-vector gap grows to 4,833 at exit.

Full's excess above the casewise floor is 14,875. Only 7,345 charges exceed the actual endpoint Hamming distance. These split exactly into 1,282 same-label refills and 6,063 additional changed-value visits. U has 2,085 same-label refills and 35 additional changed-value visits. Immediate label→mask→same-label returns occur 188 times in Full and 1,197 in U.

Across successive assignments ignoring masks, A→B→A with A≠B occurs 851 versus 14 times. Entire label buffers return after two ticks with a distinct middle buffer 615 versus 773 times. Counts can overlap. Buffer returns have zero net V change over that window, though timers and bans can progress. Neither the entire lower-bound slack nor every neutral move is wasted work.

**Latch test.** All 21,223 Full latch transitions were SET, with zero committed revocations. Induct on rank. Held A has no defining row and receives no soft request. Held B or C has held stable parents and a satisfied defining row. No other row can choose that site as Full owner. Thus the defining row remains true and the certificate survives.

This reasoning excludes the random arm, which can revoke held sites. The repeated changes are at open sites. Finite-horizon returns do not prove infinite switching.

### L5. Invert the expectation into an operator

Keep rank, bans, relay, neural weights, top-two fill, checker and 16 scans. Remove **only** the appended soft requests in Full. The other interventions test whether retaining failed-symbol memory matters.

|Exploratory intervention|Failed rows|Flips|Resets|Valid / 2,560|Exact|
|---|---:|---:|---:|---:|---:|
|Full, row requests only|0|5,561|18,847|2,560|1|
|Its own per-tick random control|11,230|14,722|18,847|23|0|
|Full without adding bans|9,558|2,218|56,352|24|0|
|U with bans only|6,616|5,967|48,091|104|0|

The row-only flips by seed were 1,134, 1,118, 1,096, 1,129 and 1,084. Each still exceeds U. Public validity improved dramatically with 22,343 wrong editable labels among 30,720. This is evidence for withdrawing unsupported soft revocations on this fixture. Termination in 16 ticks and fidelity remain open. Even Full without bans, which beats U's churn, leaves almost half the rows false.

**Measurement fix.** Preserve N1-2 verbatim. Add a fresh paired screen with a common complete start, report V, release, fidelity, charged resets, private cancellations, same-label returns and two-cycles together. Report C/(V_start−V_end) only for positive drop with coverage and the nonpositive stratum. Never reward stalls with zero cost per repair.

On the retrospective pooled first-vector convention the ratios are 15,775/136 and 3,009/62, while online revisit drops are nonpositive. These are different estimands. A conditional lock must recheck all dependencies on parent change. A single passing incident row cannot safely freeze a shared input.

|Four-test sieve A|Verdict and decisive observation|
|---|---|
|T1 prototype / capacity / definition|The counter excludes private retries. U stalls frequently. Full's unsets are zero. Same weights, matched reset budgets and exact skip parity narrow the implementation question. Visible-token calibration remains open.|
|T2 basis swap|Literal removals have zero repairs. Paired and online bases retain both decreases and increases. Soft regressions dominate the retrospective ledger.|
|T3 quotient / inversion|The incidence bound is sharp for charged complete starts. Free fills defeat its unconditional use. Positive return traffic survives even the endpoint-distance comparison.|
|T4 boundary|Established for the bound, solver, partitions and finite counts. Open or unsupported: universal anti-chatter, attributing all excess to necessary repair, guaranteed row-only success or exact recovery. N1-2 remains failed.|

## B | Why did a better endpoint come with more turning and midpoint curl?

### L0. Record the failed prediction

Stage-2 means over five independently trained seeds, 1,024 test pairs per seed. Curvature below means the Stage-2 turn statistic. Curl means the Stage-2 midpoint probe RMS.

|Arm|NFE|Endpoint MSE|Sliced W2|Turn|Curl|Length excess|
|---|---:|---:|---:|---:|---:|---:|
|Linear vanilla|8|0.018082|0.095695|0.004385|0.559775|0.004376|
|Full|8|0.012686|0.080529|0.052864|0.879268|0.023083|
|Overdamped|8|0.162715|0.469443|0.014841|0.817617|0.003108|
|Linear vanilla|16|0.018399|0.093050|0.002019|0.563685|0.004921|
|Full|16|0.010493|0.066460|0.010776|0.844957|0.012609|
|Overdamped|16|0.147296|0.469577|0.002266|0.755942|0.001823|

At eight calls Full's MSE fell 29.840846% (5/5) and mean sliced W2 fell 15.848594% (2/5). Turn rose 1,105.460583% and curl rose 57.075233% (both 5/5). The β=0.99 negative control lowers both versus β=0.20 and multiplies MSE by 12.83. Endpoint displacement adds vectors. Turning scores consecutive directions. Endpoint error alone imposes no monotone ordering on turning or Jacobian skew.

### L1. Does the target force rotation or crossing?

Lines 323–342 use two orthonormal phase-aligned axes in 16 dimensions. In the ideal real map let P project onto their plane, ρ=‖Pz‖ and e=Pz/ρ. For ρ>0,

$$
 R(\rho)=\sqrt8[1+(7/25)\tanh(2(\rho-6/5))],\qquad T(z)=R(\rho)e.
$$

The Gaussian has ρ>0 almost surely. R is positive and strictly increasing, with derivative √8(14/25) sech²(2(ρ−6/5)). Thus Φ(z)=∫₀^ρ R(u)du is convex by convex nondecreasing composition with a seminorm. Its gradient equals T almost everywhere, with

$$
 A=DT=R'ee^\top+(R/\rho)(P-ee^\top)\succeq0.
$$

The radial, in-plane tangent and 14 normal eigenvalues are R′, R/ρ and zero. At ρ=0 the radial potential has a cusp. No smooth extension or uniform derivative bound there is assumed. Binary32 trigonometry implements an approximation.

For interpolation X_s=(1−s)z+sT(z), monotonicity gives

$$
 (X_s(z)-X_s(w))\cdot(z-w)\ge (1-s)\|z-w\|^2.
$$

Distinct sources cannot meet at the same progress before s=1. The final projection collapses normal fibers. Set B=A−I, M=I+sB. On regular rays for s<1 the Eulerian field satisfies v(X_s,t)=s′(T(z)−z) and

$$
 J=s'BM^{-1},\qquad M^\top(J-J^\top)M=s'(A-A^\top).
$$

Expand both products to cancel sBᵀB. This identity works even for nonsymmetric A wherever M is invertible. The ideal Stage-2 field has zero skew. Its normal derivative −s′/(1−s) can nevertheless be large near the terminal collapse. With M3 it behaves as −3/(1−t), versus −1/(1−t) for linear time. Small terminal speed on a ray does not imply a small spatial Jacobian.

**Obstruction.** For quadratic cost, finite second moments and an absolutely continuous source, the optimal map is almost everywhere a convex gradient. The target may be singular. See [Peyré, Optimal Transport for Machine Learners, Brenier's theorem](https://www.gpeyre.com/ot4ml/compact/CourseOT-compact.pdf#page=4).

The prescribed ideal Stage-2 map meets this condition for its own pushforward. A smooth map with nonzero skew on an open region of positive source density cannot be that convex gradient there. More directly, the congruence above forbids a curl-free regular straight interpolation of **that same pairing** at positive rate on such rays.

A quarter-turn T(x,y)=(−y,x) has circulation 2 around the oriented unit square, as does T−I. It still gives straight individual chords. A different pairing can transport the same marginals. Symmetry alone also misses convexity, as −I illustrates. Brenier does not rule out every time-dependent or differently coupled transport.

### L2. What does the clock change, and what did the code measure?

Lines 348–385 and 503–529 implement a 32-input padded MLP using x and (t,t²,sin πt,cos πt), a 224-wide SiLU hidden state h, residual h+SiLU(W₂h+b₂), and 16 linear outputs. Both use uniform sampled t, AdamW, 24 epochs, 3,072 updates and identical initialization, data, times and probe streams by seed. Vanilla learns T(z)−z at linear interpolation. Full learns s′(t)(T(z)−z) at X_s. The clock is

$$
 s=10t^3-15t^4+6t^5,\quad s'=30t^2(1-t)^2,\quad
 s''=60t(1-t)(1-2t).
$$

Put u=t(1−t)=1/4−(t−1/2)². Then max s′=15/8 at t=1/2 where s=1/2. This is a 15/8 midpoint speed amplification over linear time at matched progress. The rational certificate

$$
 100/3-(s'')^2=14400(u-1/6)^2(u+1/12)
$$

gives max |s″|=10/√3 at t=(1±1/√3)/2. Both derivatives vanish at the endpoints. Integrating s′² gives 10/7. That factor rescales ideal straight-ray action over the unit horizon. Empirical action and curvature still require measurement. Left Euler at N uniform times gives the constant-displacement factor Σ s′(k/N)/N=1−N⁻⁴ by summing powers, checked at 8 and 16.

Exact increments Δs sum to one. Stage-2 advances a velocity per t with dt=1/N, **once**. Multiplying by Δs again would double-count the clock.

For a regular curve with v=dx/dt and a=dv/dt, in any dimension

$$
 \kappa^2=\frac{\|v\|^2\|a\|^2-(v^\top a)^2}{\|v\|^6}
 =\frac{\|a_\perp\|^2}{\|v\|^4}.
$$

Under reparameterization v=s′x_s, a=s″x_s+s′²x_{ss}. The parallel term cancels and the squared numerator and denominator each acquire s′⁶. For x=z+s d, d≠0, velocity differences can be nonzero but κ=0 throughout the regular interior. At zero speed the formula is undefined, with zero limiting curvature for this line.

A transverse velocity fraction relative to a previous step measures |sin θ|. It is neither curvature per length nor a reversal detector.

**Actual statistic, lines 488–500.** With accepted steps d_k the code sums 1−clamp(cos θ,−1,1) between adjacent nonzero steps and divides by N−1 including skipped pairs. It checks length >10⁻¹⁰ and previous squared length >10⁻²⁰. It never differences velocities for curvature. Positive step rescaling on a fixed polygon preserves each angle.

A perfect straight M3 line contributes zero, including a skipped zero first Euler step. Pure tangential acceleration explains **zero** of its angular score. Uneven sampling of a bent path changes the angles. Small steps near low target speed can be directionally sensitive to smooth model errors and the projection. The contribution of model errors remains a hypothesis.

### L3. Which Jacobian, loss and inference operator?

Lines 390–429, 456–487 and 510–518 define a centered directional difference with ε=0.01 minus an exact reverse-mode VJP on the **raw network**. For Rademacher ζ, q≈(J−Jᵀ)ζ, Ω=(J−Jᵀ)/2. Unit covariance gives E‖(J−Jᵀ)ζ‖²=4‖Ω‖²_F. This is exact for analytic derivatives, with finite-difference error in q.

Stage-2 reports the square root of mean ‖q‖² per seed at k=N/2 before applying controls, one probe per trajectory. No division by dimension or two in that readout. Training uses MSE per coordinate plus 8λ‖q‖²/16 on every eighth shuffled example, λ=0.002 versus zero. The prefactor on q in the gradient is 2·8λ/16. The transposed term uses a mixed-derivative approximation.

The synthetic relative JVP and gradient errors were 9.72×10⁻⁶ and 0.001644. Mean held-out FD discrepancy stayed below 0.039%. These checks reduce concern over a sign or scaling bug but do not certify every gradient or single-probe variance.

Scaling a field by a positive time-only factor c at corresponding states scales J and Ω by c, leaves ‖Ω‖/‖J‖ invariant for J≠0 and scales the quadratic penalty by c². At the matched midpoint c²=225/64. At corresponding predictions the squared velocity error scales too. Uniform t also changes the sampled distribution over s.

The loss does not directly minimize the single midpoint diagnostic. Dividing by s′ near zero requires exclusion or a different parameterization. Scalar multiplication preserves the ratio at common progress.

**Inference.** Freeze the preceding accepted step as axis, split raw v=v_parallel+e with e transverse, and take g=eᵀJe/‖e‖²=eᵀSym(J)e/‖e‖². For active nondegenerate components the retained transverse coefficient is

$$
 (1-\beta)- (1-\beta)\left(1-\frac1{1+dt\,g_+}\right)
 =\frac{1-\beta}{1+dt\,g_+}.
$$

The axis filter is bypassed initially or for squared reference ≤10⁻¹⁰. Growth is tested only for squared e above 10⁻¹⁰. This directional Reynolds–Orr guard does not replace the whole generator by a shifted symmetric matrix. After Euler, Hone sends candidate b to Pb+(1−dt/4)(I−P)b, including at the first step.

Even with exact v(0)=0 this adds −dt(I−P)z/4, generally transverse to the desired chord. Thus a controlled ideal first step can differ from the M3 line. A frozen anisotropic left filter can even make a symmetric J nonsymmetric if the factors do not commute. Stage-2 never differentiates that composite stateful map.

Changes in the reported curl under fixed weights and different guards come **through the visited midpoint state**. At NFE 8 Full adds 7,168 guard JVPs per seed to 8,192 advance calls. Equal NFE leaves unequal work.

### L4. Invert by matching progress, changing training and removing controls

The replay trains the missing linear-with-penalty and M3-without-penalty cells with the Stage-2 training recipe. Each cell sees the same seed schedule. All numbers below are means of five seed summaries. Plain uses Euler only. H, R, P denote Honeycomb, directional guard and Hone. HRP uses β=0.20. The replay generates the per-seed panel with each pair of switches and both budgets.

|NFE 8 clock|λ|Inference|MSE|Turn|Probe curl|Equal-arc turn|‖Ω‖ / ‖J‖|
|---|---:|---|---:|---:|---:|---:|---:|
|Linear|0|Plain|0.0180824|0.0043854|0.559775|0.0031240|0.038047|
|Linear|0|HRP|0.0191043|0.0038379|0.520472|0.0022042|0.035613|
|Linear|0.002|Plain|0.0181126|0.0043781|0.553996|0.0031180|0.037655|
|Linear|0.002|HRP|0.0191409|0.0038320|0.515068|0.0022002|0.035244|
|M3|0|Plain|0.0108595|0.1151858|0.972055|0.0146288|0.032197|
|M3|0|HRP|0.0127217|0.0529761|0.891304|0.0122472|0.029248|
|M3|0.002|Plain|0.0108180|0.1150377|0.959238|0.0146106|0.031776|
|M3|0.002|H|0.0122537|0.1108649|0.966593|0.0125113|0.032035|
|M3|0.002|R|0.0108791|0.1152196|0.959277|0.0145834|0.031778|
|M3|0.002|P|0.0104586|0.0523140|0.886190|0.0143670|0.029136|
|M3|0.002|HRP|0.0126864|0.0528640|0.879268|0.0122421|0.028857|

**Ordered differences, in original units.** For this specified intervention order the differences telescope. Interactions preclude a unique order-independent causal allocation.

|Move at NFE 8|Δ MSE|Δ turn|Δ probe curl|
|---|---:|---:|---:|
|Change linear to M3 training at λ=0, plain|−0.00722289|+0.11080040|+0.41228035|
|Add 0.002 penalty on M3, plain|−0.00004148|−0.00014805|−0.01281755|
|Add HRP on those frozen weights|+0.00186844|−0.06217370|−0.07996990|
|Full minus vanilla|−0.00539593|+0.04847865|+0.31949290|

The clock **training intervention** includes regression targets, state density, fitted weights and their Euler errors. It accounts for the leading signed changes on this path. At fixed M3 with HRP, adding the penalty lowers probe curl by 0.01203644 in the mean, with five decreases. It has a modest measurable effect at the tested weight. No evidence requires a rotating target.

The optimal weight, capacity dependence and estimator variance remain open. Removing the guards together lowers MSE in all five seeds. P alone accounts for much of the turn decrease in the switch panel. H alone raises probe curl slightly. R alone changes little here. The full package improves on vanilla despite sacrificing part of the plain M3 endpoint gain.

**Arc-length check.** Reinterpolate each accepted polygon at N+1 equally spaced cumulative distances, then score angles of the N chords. There were no zero steps in this panel. At NFE 8 Full's first and last mean turn terms are 0.064254 and 0.231057 versus 0.004704 and 0.018817. They contribute 80.09% of the raw turn gap after division by seven.

Equal-arc resampling reduces the gap from 0.048479 to 0.009118 but leaves Full above vanilla in all seeds. Length excess also rises. At NFE 16 raw turn remains 0.010776 versus 0.002019 and equal-arc turn 0.003800 versus 0.001623. Resampling changes chords and can smooth corners. The gap difference measures sensitivity to the statistic.

It cannot isolate a percentage due solely to clock speed or continuous Frenet curvature.

**Jacobian check.** The replay forms all 16 columns via cached analytic JVPs. For each seed report RMS Frobenius norms over trajectories and the ratio of those RMS values, then average seeds. Teacher inputs are the identical (z+T(z))/2 at t=1/2, diagnostic only. No stochastic probe enters these norms.

|NFE 8 field and midpoint|RMS Ω|RMS J|Ratio|
|---|---:|---:|---:|
|Vanilla visited|0.279910|7.358523|0.038047|
|Full visited|0.440580|15.264951|0.028857|
|Vanilla teacher|0.281505|7.326644|0.038429|
|Full teacher|0.449820|15.105680|0.029777|

Raw antisymmetry really rises. The visited skew fraction falls about 24.15%, and the teacher ratio also falls in every seed. Dividing Full's midpoint probe by 15/8 gives 0.468943 versus 0.559775. Teacher Ω per unit progress gives 0.239904 versus 0.281505. These are units comparisons. The learned fields also differ in their fitted weights.

True target skew is zero, so multiplying the ideal field by 15/8 alone still produces zero.

### L5. What survives the quotient?

A simple next operator learns displacement per unit progress and integrates by exact Δs, with the same proposal sampled at matched progress. Compare it to velocity per t, separately control the training measure and compare at identical teacher states. Keep endpoint quality and equal-arc turns separate.

Penalize skew on the progress field or normalize by a declared scale, record tiny Jacobians separately and compare at matched work. Test the projection's first-step effect by suppressing it there only. The residual turning survives equal-distance resampling.

|Four-test sieve B|Verdict and decisive observation|
|---|---|
|T1 prototype / capacity / step|No second clock multiplier or acceleration metric. Probe checks and full JVPs agree on direction. Finer steps reduce the gap. Width, terminal conditioning and training error remain possible mechanisms.|
|T2 basis swap|Clock acceleration alone gives zero straight-line turn. Equal-distance chords still turn more. Raw skew rises while the normalized share falls.|
|T3 quotient / inversion|Convex radial target, no interior equal-time crossing, zero ideal curl. Nonzero target skew would obstruct this pairing by congruence. Removing controls improves the M3 endpoint while raising both raw diagnostics.|
|T4 boundary|Established for clock and congruence identities, the ideal map argument and finite replay comparisons. Open or unsupported: a pure speed explanation, a unique mechanism split, lower continuous geometric curvature, general laminarization, a best λ or equal-cost superiority.|

## Stage-2b rejection tests

These proposals require a new freeze and fresh data. Keep an original-protocol replication alongside the common-start or common-progress intervention. Pair seeds, use all cases including unresolved ones, disclose failed cells and log total work including row reads, retries, analytic derivatives and projections. Evaluate model selection on separate validation streams.

Test fidelity independently of constraints and endpoint quality independently of smoothness.

|Lens|N1 operator and diagnostic|N2 operator and diagnostic|Falsifier for Stage 2b|
|---|---|---|---|
|Component interactions|Cross row-only reset with bans on/off and certified hold on/off. Track owner progress and failed-symbol repeats at fixed parents.|Cross exact progress increments with H, R and P separately, including P disabled on the first step only.|Reject an added component if its removal weakly improves both error and return/turn counts at no greater cost with one strict gain. Reject any hold that hides a broken row.|
|Matched measurement|Compute the degree floor, d* and Hamming excess from a common complete start. Reverse within-tick diagnostic order to measure attribution sensitivity.|Compare velocity per t and displacement per s at matched s, on identical teacher points and rollouts. Record both Ω/J and arc-resampled turns.|A feasible endpoint below d* breaks accounting. A straight monotone oracle with nonzero exact turn or a changed ratio under positive scalar rescaling breaks the diagnostic. Drop any operator ranking that depends on arbitrary diagnostic order.|
|Budget sweep|Sweep 4, 8, 16, 32 scans. Find the first budget matching release and token error with fewer paid changes and lower total work than U.|Sweep 4, 8, 16, 32, 64 calls. Find the first budget beating vanilla on MSE and equal-arc turn at matched total MACs within 2%.|Report no observed crossover if none qualifies. Show a latency frontier separately. Keep the original 16-scan and NFE-8 gates fixed.|
|Independent witnesses|Pair each revocation with an independent incident-row witness. Corrupt a parent or checksum and force certificate revalidation. Use the distance solver only offline.|Pair a known radial potential with a quarter-turn coupling. Compare exact Jacobian columns, probes and the congruence residual at matched progress.|One corrupted accepted certificate rejects the checker. A method claiming curl removal while exactly reproducing the regular quarter-turn pairing must fail either the transport or derivative test.|
|Successive interventions|Follow visible-site miscalibration to leave-one-out rescoring, then allow soft revocation only with independent contradiction. Compare against row-only at the same charged work.|Follow low-speed direction error to an endpoint-zero output head, then to displacement per progress with Δs integration. Cross width and λ, retaining zero penalty.|Reject the second link if fresh paired results fail to lower the targeted return/turn statistic without worse token error or endpoint MSE. Reject a claimed cure for N1-2 unless both original clauses pass.|

### Predictions for fresh data

On a learned modular decoder, a quiet commit log concealed stalled retries, while removing soft resets restored public feasibility across the replay without recovering the hidden sequence reliably. On a learned radial transport, M3 training improved endpoint accuracy while increasing discrete turning and absolute midpoint skew, even as the skew fraction fell.

The claim is a measurement and intervention result on two synthetic tasks. The stronger prediction for fresh data is that witnessed repair reduces repeated returns at matched feasibility and that matched-progress training lowers equal-arc turning at matched endpoint quality. Either prediction can fail independently.

## Reproduction and certificate scope

The [standalone exact verifier](../verifiers/verify_stage2_surprise_peel.py) includes the instrumentation used to generate all three exploratory panels. It rebuilds the temporary C++ source, runs the native replay and checks SHA-256 seals against the original science output, scan ledger and both ablation panels.

The verifier carries only the original audit fields it needs for independent count comparisons. The source seal reflects removal of the internal label from its first comment.

Run from the repository root on the recorded AVX-512 and GCC environment. Each isolated mode regenerates the data in a temporary directory and removes it on exit.

```bash
python3 -I -B verifiers/verify_stage2_surprise_peel.py
python3 -I -O -B verifiers/verify_stage2_surprise_peel.py
python3 -I -B -W error verifiers/verify_stage2_surprise_peel.py
```

The scan ledger records four parity bits, the irreversible completion and 16 triples for each of U and Full. Each triple stores candidate and committed labels, latch bitset and served row-request bitset. The discrete intervention IDs 0–3 follow the table order. Flow IDs are twice the M3 indicator plus the penalty indicator. Bits 1, 2 and 4 enable H, R and P respectively.

All three isolated modes produced identical stdout with SHA-256 `cfa14003e4c27b521749af30faad04971fdac2e6fe5b9efcd5cc0cf416dca684`.

The 537,983 checks per run include repeated scan invariants, exact row arithmetic, distance bounds, cause partitions, per-seed totals, panel comparisons and polynomial identities. The finite witnesses cover the incidence bound, circulation obstruction, probe, damper and projection. Decimal observations are parsed as exact rationals.

Ratio consistency allows a tolerance of 10⁻¹⁵ for printed native norms.

The general mathematical arguments have the assumptions stated above. Neural training in real arithmetic, transcendental evaluation, Brenier's theorem and generalization beyond the tested data are outside the finite certificate. SHA-256 seals require the same numerical execution environment for byte-exact replay.
