# Stage-2 C++20 neural diffusion results

## Verdict

**Six of seven preregistered gates pass. The committed-token churn gate (N1-2) fails.** Across five independent training seeds, the trainable discrete denoiser with frozen weights and the full controller reduces held-out constraint-row violations by 51.7972% versus irreversible decoding and 63.3896% versus its exact-budget random-reset control.

It increases committed-token churn against unhysteretic remasking. Eligible token-head computation falls by 40.94% with identical scan states. The trained continuous architecture reduces paired endpoint mean squared error (MSE) by 29.8408% at eight neural function evaluations (NFE 8) while curvature and empirical state-Jacobian curl increase.

At NFE 8, mean sliced W2 falls from 0.0957 to 0.0805. The overdamped control raises it to 0.4694. General neural relaminarization and chatter-free convergence remain open. Both experiments use generated out-of-sample data and learned weights. Natural-language and physical-flow generalization remain open.

## 1. Protocol and implementation

Training updates the smooth neural proposals. Hard programmable logic controller (PLC) latches, hysteresis, contradiction-reset interlocks and exact projections run inside the synchronous inference scan cycle with frozen weights. The design, hyperparameters, data generator, gate thresholds, objective and inference controllers were fixed before held-out scoring.

After the initial two runs, the scan parity check was strengthened to compare every field of every scan literally, a synthetic curl gradient check was added, and the matched random control was corrected to explicitly share the Full relay hold and certificate invalidation logic. The training configuration and Full inference decisions stayed fixed.

All held-out metric counts and values reproduced the initial runs.

The measured CPU was an Intel Core i9-11900H (8 physical cores, 16 logical CPUs, 48 KiB L1d and 1.25 MiB L2 per core, 24 MiB shared L3). GCC 16.2.1 20260810 compiled with `-std=c++20 -O3 -march=native -fopenmp -ffp-contract=off -Wall -Wextra -Werror` with zero diagnostics.

The dense row dot products explicitly use `_mm512_loadu_ps`, `_mm512_mul_ps`, `_mm512_add_ps` and reduction. Disassembly confirms ZMM instructions. OpenMP dispatches independent seed jobs with fixed stochastic streams and accumulation order. The implementation uses no external ML or numerical libraries.

N1 uses 5 x 2,048 training and 5 x 512 test examples. N2 uses 5 x 4,096 training and 5 x 1,024 test examples. The complete training union is generated and deduplicated before test generation. Independently seeded test streams are deduplicated against the training union and each other.

The two native split manifests store exact target identities for N1 and binary32 source and target bit patterns for N2. Verification found zero overlap across every seed in N1 targets and N2 sources, targets or pairs. Training consumes training vectors only. All inference arms within each seed reuse frozen weights.

All standard deviations are sample SD across five seeds. Gate reductions compare the means at equal sample counts. Per-seed reductions, raw values, min/max and paired sign tests appear in the generated audit JSON. A two-sided sign test with five wins and zero losses gives p = 1/16 = 0.0625 (one-sided p = 1/32 = 0.03125).

## 2. N1: learned bidirectional modular denoiser

### 2.1 Data and training

Each length-16 sequence consists of four groups of four symbols in Z/8. For group g with base index i = 4g and next-group index n = 4((g+1) mod 4), the public anchor x[i] is uniform. The next two tokens are a modulo-8 random walk with independent increments in {-1,0,1}. The fourth token obeys x[i+3] = (x[i+1]+x[n+2]) mod 8.

A public parity bit b[g] = (x[i+1]+x[i+2]+x[n]) mod 2 adds a second coupled equation per group. The modular rows connect cyclically across groups. The public inputs are four anchors and four parity bits. Eight independent row checks score all final sequences. A missing row operand would count as a violation.

The target is underdetermined by the public inputs, so exact reconstruction is an additional fidelity measurement.

The learned proposal is a global bidirectional MLP mixer: 16 x 9 one-hot token/mask indicators and 8 one-hot parity features, padded to 160, SiLU trunk of width 128, then twelve distinct width-32 SiLU token heads and eight-way softmax outputs (four anchored sites need no heads). Parameter allocation is 73,312 binary32 weights/biases, of which 72,288 connect to potentially nonzero inputs.

The padding weights undergo weight decay. The trunk sees the whole old buffer at every step. Training uses masked-position cross entropy averaged per example, with mask fraction drawn uniformly from [0.15,1], at least one mask, batch 32, AdamW beta=(0.9,0.999), epsilon=1e-8, weight decay 0.01 and cosine LR from 0.002 toward 5% of peak.

Forty epochs, 81,920 examples processed and 2,560 optimizer steps per seed. The fixed schedule approaches a training plateau. Masked CE is still nonzero. There is no controller loss or hard-state backpropagation.

| Seed | First-epoch CE | Last-epoch CE | Last 5 epoch CE (training only) | Initial / final weight fingerprint |
|---:|---:|---:|---|---|
| 0 | 2.051735155 | 1.114818669 | 1.110257, 1.109913, 1.118352, 1.109797, 1.114819 | `837c2391dcb18009` / `9c4c9cd2a04b47dd` |
| 1 | 2.055010879 | 1.121976887 | 1.114152, 1.127487, 1.115936, 1.122855, 1.121977 | `c19c34377d9e8568` / `c921e9a932b19399` |
| 2 | 2.054022424 | 1.128755629 | 1.122055, 1.107488, 1.104446, 1.127904, 1.128756 | `1789e9fb0f9f1cc9` / `6e8174f6e3ec5547` |
| 3 | 2.060960603 | 1.116713872 | 1.128757, 1.142105, 1.113605, 1.119283, 1.116714 | `a65b137a1ea4a2bd` / `073a5a0489229394` |
| 4 | 2.053606936 | 1.123213453 | 1.124195, 1.114018, 1.130018, 1.119374, 1.123213 | `d6eaded0dd7023ef` / `9bb94e5d3f696e41` |

Training CE mean +/- SD: 2.055067 +/- 0.003502 to 1.121096 +/- 0.005535 nats per masked position (per-example averaging).

### 2.2 Inference and matched controls

All arms run K=16 full read/compute/commit scans, fill up to two highest-confidence masked positions per tick (all remaining masks in the final tick) and use the same logits at fixed weights, with deterministic index tie breaks. Dense runs evaluate 12 token heads and one trunk per tick. Controller decisions operate on immutable snapshots and a private next-state buffer.

The verifier directly evaluates the integer rows independently of logits. An invalid final candidate is recorded as unresolved and its violations remain in the denominator.

| Arm | Frozen-weight inference rule |
|---|---|
| Naive | Once a token is assigned it remains fixed. |
| Unhysteretic | Up to two resets per nonfinal scan from violated rows, selecting the lowest-confidence editable operand, followed by negative own-confidence margin requests. No dwell or protected rank. |
| Shared-head | Up to two resets from negative own-confidence margins alone. Row checker scores outcomes but supplies no reset requests. |
| Full dense | Signed margin (p(current)-max other p)/sqrt((16-k)/16). Hi=0.12, lo=-0.12, normalized design band delta=0.04, Delta=0.24 > 2 delta=0.08. Same-value high dwell >=2 and certified parents required to SET. Hold through deadband. Low-margin requests on open or invalidated latches. Complete violated rows override soft requests, choose the rank-lowest owner, and reset up to two positions with deterministic priority order. A reset excludes the failed symbol under the same higher-parent signature. All bans clear on changed parents or exhaustion. Parent revocation clears dependent certificates in rank order. Discrete argmax projects to a simplex vertex, and all row checks are exact integer arithmetic. |
| Random-reset null | Replay the exact per-instance, per-tick Full reset count, choose uniformly shuffled assigned editable positions and apply the same mask/exclusion mechanism. The Full relay, certificates and exclusion policy are shared. Only reset location selection changes. Zero budget mismatches in 2,560 cases. |
| Full valve | Literal same controller, with head computation suppressed only when the old latch and independent parent certificates are valid. All context tokens and the shared trunk remain live. Dense held-head logits are discarded under the same hold rule. |

The priority order protects anchors, then first, second and fourth group tokens (within each rank, increasing group index). A defining parity row has the second group token as owner. A defining modular row has the fourth token as owner. The verifier never solves for an unknown token or injects the true label.

New values come from neural logits, subject to the inference-only rejection memory. The SNR schedule is a fixed mask-time scale. The declared noise band demonstrates threshold geometry. There is no empirical proof that neural margin perturbations stay within that band. Soft score requests cannot be observed on skipped heads until certificates are invalidated.

This is the defined valve policy.

### 2.3 Held-out results

Each cell in the seed table is the exact number of failed rows out of 4,096, with 512 instances and 8 rows each.

| Seed | Naive | Unhysteretic | Shared-head | Full dense | Random reset | Full valve |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1908 | 1862 | 1780 | 939 | 2539 | 939 |
| 1 | 1930 | 1899 | 1829 | 983 | 2545 | 983 |
| 2 | 1924 | 1887 | 1854 | 873 | 2476 | 873 |
| 3 | 1967 | 1927 | 1830 | 913 | 2577 | 913 |
| 4 | 1897 | 1898 | 1773 | 932 | 2537 | 932 |

| Arm | Violation rate % (mean +/- SD) | Failed rows total / 20,480 | Valid instances % | Exact target % | Editable token error % |
|---|---:|---:|---:|---:|---:|
| Naive irreversible | 47.0020 +/- 0.6531 | 9626 | 0.3906 +/- 0.1953 | 0.0000 +/- 0.0000 | 72.5456 +/- 0.6857 |
| Unhysteretic remask | 46.2549 +/- 0.5727 | 9473 | 0.7812 +/- 0.2762 | 0.0000 +/- 0.0000 | 72.6270 +/- 0.5557 |
| Shared-head verifier | 44.2676 +/- 0.8558 | 9066 | 0.5859 +/- 0.3654 | 0.0000 +/- 0.0000 | 72.8027 +/- 0.7934 |
| Full DSSC dense | 22.6562 +/- 0.9775 | 4640 | 5.7422 +/- 0.9428 | 0.0000 +/- 0.0000 | 74.8405 +/- 0.7354 |
| Matched random reset | 61.8848 +/- 0.8941 | 12674 | 0.3125 +/- 0.2227 | 0.0000 +/- 0.0000 | 76.2305 +/- 0.8171 |
| Full DSSC valve | 22.6562 +/- 0.9775 | 4640 | 5.7422 +/- 0.9428 | 0.0000 +/- 0.0000 | 74.8405 +/- 0.7354 |

Chatter counts a committed nonmask label that changes to another label or a mask at commit, excluding first assignments. A reset request that assigns and cancels a newly proposed value within the same private scan counts in the reset ledger, but is absent from the committed-state flip ledger. Latch transitions are also logged separately.

This definition measures externally observable internal scan churn consistently for all arms.

| Arm | Committed flips / seed (mean +/- SD) | Reset requests executed / seed | Latch transitions / seed | Head evaluations / seed |
|---|---:|---:|---:|---:|
| Naive irreversible | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 0.00 +/- 0.00 | 98304.00 +/- 0.00 |
| Unhysteretic remask | 601.80 +/- 79.77 | 11221.80 +/- 88.18 | 0.00 +/- 0.00 | 98304.00 +/- 0.00 |
| Shared-head verifier | 1479.20 +/- 221.36 | 1479.20 +/- 221.36 | 0.00 +/- 0.00 | 98304.00 +/- 0.00 |
| Full DSSC dense | 3155.00 +/- 107.25 | 9062.40 +/- 180.50 | 4244.60 +/- 79.39 | 98304.00 +/- 0.00 |
| Matched random reset | 7397.80 +/- 137.95 | 9062.40 +/- 180.50 | 5333.40 +/- 114.10 | 98304.00 +/- 0.00 |
| Full DSSC valve | 3155.00 +/- 107.25 | 9062.40 +/- 180.50 | 4244.60 +/- 79.39 | 58060.20 +/- 738.97 |

| Seed | Unhysteretic flips | Full flips | Full / random reset budget (each) | Full valve head work / 98,304 |
|---:|---:|---:|---:|---:|
| 0 | 658 | 3197 | 9079 | 57947 |
| 1 | 709 | 3310 | 9337 | 59243 |
| 2 | 561 | 3118 | 8838 | 57902 |
| 3 | 569 | 3130 | 9061 | 58012 |
| 4 | 512 | 3020 | 8997 | 57197 |

| Full versus | Reduction of mean violations | Mean +/- SD of paired reductions | Wins/losses/ties | Exact two-sided p |
|---|---:|---:|---|---:|
| Naive irreversible | 51.797216% | 51.7866 +/- 2.2654% | 5/0/0 | 1/16 |
| Matched random reset | 63.389617% | 63.3937 +/- 1.3635% | 5/0/0 | 1/16 |
| Shared-head verifier | 48.819766% | 48.7915 +/- 2.7103% | 5/0/0 | 1/16 |
| Unhysteretic remask | 51.018685% | 51.0117 +/- 2.2253% | 5/0/0 | 1/16 |

Valve skip = 40.9381 +/- 0.7517% of eligible token-step head evaluations, total 201219 saved out of 491520. Literal exact parity for all 2,560 cases across 16 scans: zero mismatches comparing labels, latch states, dwell timers, prior proposals, exclusions and parent signatures. The dense neural quality budget is 595,591,168 MACs/seed in every arm.

Actual valve total dense-layer MAC saving (including the live global trunk) is 29.4062 +/- 0.5400%. Softmax, checker, copies, sorting and controller cost are excluded from MAC counts and included in wall time.

## 3. N2: learned flow field and relaminarization

### 3.1 Data, model and exact budget

The source z is isotropic N(0,I16), using independently generated Box-Muller variates. For eight 2D coordinate pairs, construct orthonormal phase-aligned ring-plane axes u, v with phases 2*pi*j/8 and scale 1/sqrt(8). Let a=z dot u, b=z dot v and theta=atan2(b,a). Target y=r(cos(theta)u+sin(theta)v), where r=sqrt(8)*(1+0.28*tanh(2*(hypot(a,b)-1.2))).

This defines a deterministic, nonlinear coupled annular manifold and a fixed source-target coupling. Both trained variants use exactly the same pairs. Paired endpoint MSE measures prediction of that coupling. Sliced W2 measures marginal distribution displacement on declared projections.

The residual SiLU MLP uses 16 state coordinates and 4 time features (t, t^2, sin(pi*t), cos(pi*t)) padded to 32, hidden width 224, residual h+SiLU(W2 h+b2), and 16 velocity outputs. Both variants allocate 61,392 binary32 parameters, 58,704 connected to potentially nonzero inputs.

Each performs 24 epochs, batch 32, 98,304 examples and 3,072 AdamW updates per seed with identical initial weights, data order, times, probes and cosine LR from 0.0015 toward 5%. The baseline regresses y-z from x=(1-t)z+t*y using MSE. Laminar regresses m'(t)(y-z) from x=(1-m(t))z+m(t)*y with m(t)=10t^3-15t^4+6t^5 and m'(t)=30t^2(1-t)^2.

Both predict velocity per unit t, so the inference clock uses dt=1/NFE with no second min-jerk factor.

### 3.2 Hutchinson curl penalty and derivative verification

One randomly shuffled training example in eight receives the stochastic curl calculation, 12,288 probes per seed per variant. Let zeta be an independent Rademacher vector (unit covariance). With epsilon=0.01, A=(f(x+epsilon*zeta)-f(x-epsilon*zeta))/(2epsilon) estimates J*zeta. B=J^T*zeta is the exact reverse-mode VJP through the smooth residual network. Let q=A-B.

The Laminar loss is MSE + lambda*||q||^2/16, lambda=0.002, with an 8x Monte Carlo weight on probed samples. The baseline executes the same curl diagnostic and parameter-gradient operations with lambda=0, resulting in identical counted dense MACs and training budget.

For the penalty gradient, the JVP part backpropagates +q and -q on the two displaced evaluations, with coefficient 2*8*lambda/(16*2epsilon). For the transposed term, hold q fixed during differentiation and exploit mixed-partial symmetry: approximate the directional derivative of the parameter gradient of zeta dot f using x+epsilon*q and x-epsilon*q, with opposite signs.

This is a central finite-difference VJP-gradient approximation. No surrogate hard relay gradients. The cost of the analytic JVP diagnostic, exact reverse VJP, additional four parameter-gradient evaluations and base training gradients appears in the work ledger.

A separate train-independent synthetic test compares the FD JVP to the exact tangent JVP and 16 largest-magnitude penalty-gradient coordinates to central differences in weights.

Synthetic relative JVP discrepancy = 9.7234241335e-06. Parameter-gradient relative discrepancy = 0.00164410882324. Held-out diagnostic FD relative discrepancy (RMS vector error divided by RMS exact curl) is below 0.039% for every aggregate arm/NFE mean. The synthetic checks and every seed-level diagnostic are within the audit's 5% estimator tolerance.

| Seed | Vanilla train MSE first / last | Laminar train MSE first / last | Vanilla mean curl penalty first / last | Laminar mean curl penalty first / last |
|---:|---:|---:|---:|---:|
| 0 | 0.33911216 / 0.05736295 | 0.86379116 / 0.03242997 | 0.04609624 / 0.02321916 | 0.05344813 / 0.04080255 |
| 1 | 0.34341254 / 0.06065121 | 0.85583416 / 0.03098129 | 0.04170064 / 0.02544693 | 0.04810852 / 0.03646973 |
| 2 | 0.34545524 / 0.05592205 | 0.86478907 / 0.03328563 | 0.04411372 / 0.02503437 | 0.04753377 / 0.03604378 |
| 3 | 0.34584882 / 0.06614350 | 0.84439301 / 0.03822367 | 0.04082095 / 0.02757201 | 0.04797548 / 0.04585558 |
| 4 | 0.33349583 / 0.06364825 | 0.83446328 / 0.03024569 | 0.04370814 / 0.02832587 | 0.04900022 / 0.03640922 |

Vanilla and Laminar train MSE refer to different velocity targets and are not directly comparable. The reported penalty is the unweighted probe mean squared discrepancy per dimension. The generated science JSON records per-seed epoch curves, weight fingerprints and exact work. Every model changed its weight fingerprint and reduced its own training objective.

### 3.3 Frozen-weight inference

Vanilla uses Euler at uniform left-endpoint t with dt=1/NFE, NFE=8 or 16. Laminar uses the same step count. Honeycomb damps each velocity component transverse to the preceding accepted displacement by 1-beta (beta=0.20). The reference is frozen per proposal and identity is used at the first or zero-reference tick.

Hone blends the trial point toward its orthogonal projection onto the public ring plane with weight 0.25*dt. The projection uses no sample target or target radius.

The Reynolds-Orr directional step guard computes e^T J e/||e||² = e^T S e/||e||² for transverse velocity e and S=(J+J^T)/2, using an exact cached-activation tangent JVP. When positive, it scales the retained transverse component by 1/(1+dt*e^T S e/||e||²). The control uses the identical Laminar weights, clock, projection and guard with beta=0.99.

At NFE 8 both variants use 8,192 advance calls per seed. At NFE 16 both use 16,384. The midpoint diagnostic uses two additional forward calls per trajectory, a reverse VJP and an analytic JVP. It measures the field without changing the integrator.

Laminar executes 7,168 and 15,360 extra tangent JVPs per seed at NFE 8 and 16 respectively. Each costs roughly the dense-layer MAC count of a forward call. Equal NFE fixes advance calls, while guard work increases the total cost.

### 3.4 Held-out metrics (1,024 paired samples per seed)

Endpoint MSE = mean over pairs and 16 coordinates of squared error. Sliced W2 = root mean squared empirical 1D Wasserstein-2 distance over 34 fixed unit projections (16 coordinate axes, two ring axes and 16 independently seeded normalized Gaussian directions). Curvature = mean of 1-cos(angle) between consecutive nonzero steps, with the NFE-1 denominator.

Straightness excess = path length / endpoint displacement minus 1. Curl RMS = sqrt(mean ||(J-J^T)zeta||^2) at each trajectory midpoint scan, with one probe per trajectory and identical probe streams per seed. Plane MSE is residual energy per coordinate orthogonal to the public ring plane. Action is sum ||delta x||^2/dt.

| Arm | NFE | Endpoint MSE | Sliced W2 | Curvature | Curl RMS | Straightness excess |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla FM | 8 | 0.018082 +/- 0.007560 | 0.095695 +/- 0.032102 | 0.004385 +/- 0.000382 | 0.559775 +/- 0.028245 | 0.004376 +/- 0.000359 |
| Vanilla FM | 16 | 0.018399 +/- 0.007476 | 0.093050 +/- 0.032245 | 0.002019 +/- 0.000140 | 0.563685 +/- 0.028627 | 0.004921 +/- 0.000478 |
| Laminar DSSC | 8 | 0.012686 +/- 0.002322 | 0.080529 +/- 0.010870 | 0.052864 +/- 0.003336 | 0.879268 +/- 0.060071 | 0.023083 +/- 0.000732 |
| Laminar DSSC | 16 | 0.010493 +/- 0.002196 | 0.066460 +/- 0.011659 | 0.010776 +/- 0.001324 | 0.844957 +/- 0.058176 | 0.012609 +/- 0.000684 |
| Overdamped null | 8 | 0.162715 +/- 0.014177 | 0.469443 +/- 0.026777 | 0.014841 +/- 0.000690 | 0.817617 +/- 0.050285 | 0.003108 +/- 0.000121 |
| Overdamped null | 16 | 0.147296 +/- 0.004215 | 0.469577 +/- 0.008095 | 0.002266 +/- 0.000117 | 0.755942 +/- 0.043546 | 0.001823 +/- 0.000095 |

| Seed | Arm | NFE | MSE | Sliced W2 | Curvature | Curl RMS |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Vanilla FM | 8 | 0.0149875893 | 0.0796239585 | 0.0047245645 | 0.5414358646 |
| 0 | Vanilla FM | 16 | 0.0152808073 | 0.0764078386 | 0.0021391616 | 0.5451548087 |
| 0 | Laminar DSSC | 8 | 0.0138035582 | 0.0856017050 | 0.0538791596 | 0.8932387164 |
| 0 | Laminar DSSC | 16 | 0.0113297225 | 0.0707144517 | 0.0103055583 | 0.8589211893 |
| 0 | Overdamped null | 8 | 0.1645132962 | 0.4685780232 | 0.0145170703 | 0.8287768394 |
| 0 | Overdamped null | 16 | 0.1482713778 | 0.4700803341 | 0.0023622650 | 0.7669631978 |
| 1 | Vanilla FM | 8 | 0.0133317908 | 0.0754965164 | 0.0044357084 | 0.5336171405 |
| 1 | Vanilla FM | 16 | 0.0137114505 | 0.0727953779 | 0.0020707886 | 0.5371566469 |
| 1 | Laminar DSSC | 8 | 0.0110650387 | 0.0758067520 | 0.0567753675 | 0.8734443000 |
| 1 | Laminar DSSC | 16 | 0.0089613929 | 0.0606995396 | 0.0107279135 | 0.8389441420 |
| 1 | Overdamped null | 8 | 0.1751185223 | 0.4937979256 | 0.0152818475 | 0.8119491388 |
| 1 | Overdamped null | 16 | 0.1510119230 | 0.4773679497 | 0.0023464324 | 0.7505321912 |
| 2 | Vanilla FM | 8 | 0.0124129970 | 0.0724988627 | 0.0045100490 | 0.5443628312 |
| 2 | Vanilla FM | 16 | 0.0128099246 | 0.0700624489 | 0.0020842107 | 0.5482122268 |
| 2 | Laminar DSSC | 8 | 0.0113244561 | 0.0757987560 | 0.0521341644 | 0.8132786882 |
| 2 | Laminar DSSC | 16 | 0.0092238457 | 0.0625600463 | 0.0120329827 | 0.7805110157 |
| 2 | Overdamped null | 8 | 0.1584617004 | 0.4640170664 | 0.0137781339 | 0.7758091416 |
| 2 | Overdamped null | 16 | 0.1456145267 | 0.4670298002 | 0.0021083463 | 0.7197083777 |
| 3 | Vanilla FM | 8 | 0.0308810845 | 0.1494036872 | 0.0037294767 | 0.5980480660 |
| 3 | Vanilla FM | 16 | 0.0310500376 | 0.1469739752 | 0.0017802149 | 0.6028802551 |
| 3 | Laminar DSSC | 8 | 0.0162740532 | 0.0967290880 | 0.0476955097 | 0.9721323668 |
| 3 | Laminar DSSC | 16 | 0.0139942481 | 0.0843713245 | 0.0119778590 | 0.9346757272 |
| 3 | Overdamped null | 8 | 0.1407221622 | 0.4281501281 | 0.0154299343 | 0.8972179733 |
| 3 | Overdamped null | 16 | 0.1408436511 | 0.4572649732 | 0.0021716161 | 0.8244148945 |
| 4 | Vanilla FM | 8 | 0.0187983797 | 0.1014520924 | 0.0045271024 | 0.5814111890 |
| 4 | Vanilla FM | 16 | 0.0191414869 | 0.0990087479 | 0.0020199256 | 0.5850216099 |
| 4 | Laminar DSSC | 8 | 0.0109650770 | 0.0687072393 | 0.0538359462 | 0.8442455035 |
| 4 | Laminar DSSC | 16 | 0.0089544691 | 0.0539528501 | 0.0088353573 | 0.8117350505 |
| 4 | Overdamped null | 8 | 0.1747587260 | 0.4926712476 | 0.0151987227 | 0.7743320502 |
| 4 | Overdamped null | 16 | 0.1507384879 | 0.4761411706 | 0.0023396929 | 0.7180893259 |

| Arm | NFE | Plane MSE | Action | Relative FD error | Guard positive / seed |
|---|---:|---:|---:|---:|---:|
| Vanilla FM | 8 | 0.00050563 +/- 0.00003617 | 15.936314 +/- 0.137130 | 0.00025003 +/- 0.00003364 | 0.00 +/- 0.00 |
| Vanilla FM | 16 | 0.00137062 +/- 0.00005214 | 15.553868 +/- 0.132613 | 0.00024757 +/- 0.00003291 | 0.00 +/- 0.00 |
| Laminar DSSC | 8 | 0.00002691 +/- 0.00000667 | 24.190836 +/- 0.198215 | 0.00029942 +/- 0.00002647 | 1386.80 +/- 33.98 |
| Laminar DSSC | 16 | 0.00004451 +/- 0.00001003 | 22.697118 +/- 0.182339 | 0.00031076 +/- 0.00002693 | 4009.40 +/- 263.89 |
| Overdamped null | 8 | 0.00765003 +/- 0.00038168 | 21.453430 +/- 0.293903 | 0.00035184 +/- 0.00003384 | 2020.40 +/- 138.45 |
| Overdamped null | 16 | 0.00045729 +/- 0.00003045 | 19.923953 +/- 0.237184 | 0.00038824 +/- 0.00003354 | 7943.40 +/- 160.30 |

Low-NFE degradation ratios are paired NFE 8 / NFE 16 per seed; >1 means the NFE 8 metric is larger. Curvature changes with the discretization, so both budgets are shown explicitly.

| Arm | MSE ratio | Sliced W2 ratio | Curvature ratio | Curl ratio |
|---|---:|---:|---:|---:|
| Vanilla FM | 0.979754 +/- 0.009955 | 1.031036 +/- 0.010294 | 2.170147 +/- 0.057037 | 0.993076 +/- 0.000687 |
| Laminar DSSC | 1.213656 +/- 0.028977 | 1.218193 +/- 0.048072 | 4.985657 +/- 0.838665 | 1.040637 +/- 0.000891 |
| Overdamped null | 1.103178 +/- 0.066013 | 0.999163 +/- 0.040287 | 6.558912 +/- 0.345020 | 1.081401 +/- 0.004182 |

| NFE 8 metric | Laminar reduction of mean vs vanilla | Paired reduction mean +/- SD | Wins/losses/ties | Exact two-sided p | Threshold result |
|---|---:|---:|---|---:|---|
| mse | 29.840846% | 24.5286 +/- 18.6676% | 5/0/0 | 1/16 | PASS |
| sliced_w2 | 15.848594% | 11.0125 +/- 20.9502% | 2/3/0 | 1 | PASS |
| curvature | -1105.460583% | -1108.8787 +/- 66.7645% | 0/5/0 | 1/16 | FAIL |
| curl_rms | -57.075233% | -57.1634 +/- 9.1626% | 0/5/0 | 1/16 | FAIL |

The relative MSE benefit holds in all five seeds. Sliced W2 wins only two of five, with the mean largely driven by the larger baseline errors in seeds 3 and 4. Relative to beta=0.20, beta=0.99 increases mean NFE-8 MSE from 0.012686436640060705 to 0.16271488141301232 (12.83x) and sliced W2 from 0.08052870806577962 to 0.46944287816746005 (5.83x).

The excessive damper has lower mean curvature (0.014841 vs 0.052864) yet damages transport in every seed. Curl is also lower in the overdamped trajectory diagnostic than in Laminar, illustrating why a smaller rotational metric alone cannot certify fidelity.

## 4. Native throughput and memory footprint

The fastest complete measured native run took 12.13 s.

A MAC is counted as two floating-point operations (multiply plus add). The dense-layer ledger includes weight/input derivatives, curl FD/VJP/JVP work, and masked head work as actually executed. It excludes scalar activation/softmax, elementwise optimizer operations, random sampling, sorting and controllers. Wall clocks include all of those.

Worker time is the sum of overlapping job durations. Aggregate phase throughput divides the training visits by elapsed phase time including evaluation. It is a conservative measured training-visit throughput for the complete phase. The dedicated training throughput uses summed worker training durations. No Python speedup or analog energy claim is made for Stage 2.

| Repeat | Split generation s | N1 train+eval phase s | N2 train+eval phase s | Total native wall s | N1 visits / wall s | N2 visits / wall s | N2 dense GFLOP/s over phase |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.101529843 | 2.643700832 | 9.385771744 | 12.131978477 | 154934.324 | 104737.258 | 60.623601 |
| 2 | 0.111060006 | 2.793871978 | 10.648282395 | 13.556334386 | 146606.574 | 92319.114 | 53.435780 |

| Repeat | Model | Training visits (5 seeds) | Counted MACs | Sum worker train s | Sum worker eval s | Visits / worker s | Dense GFLOP / worker s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | n1 | 409600 | 62113298688 | 10.375436744 | 2.430171621 | 39477.856220 | 11.973144 |
| 1 | vanilla | 491520 | 142249820160 | 23.212756100 | 1.450965010 | 21174.564446 | 12.256177 |
| 1 | laminar | 491520 | 142249820160 | 21.875354964 | 4.277556433 | 22469.121110 | 13.005487 |
| 2 | n1 | 409600 | 62113298688 | 11.165442140 | 2.540305729 | 36684.619817 | 11.125990 |
| 2 | vanilla | 491520 | 142249820160 | 21.773948216 | 1.638364991 | 22573.765452 | 13.066057 |
| 2 | laminar | 491520 | 142249820160 | 23.916335335 | 4.079225414 | 20551.643599 | 11.895620 |

N2 matched training MACs per seed = 28,449,964,032 for each variant, including 12,288 curl probes. The null uses the frozen Laminar model and requires zero additional optimization.

On the first final run, N1 five jobs run simultaneously and N2 ten jobs are scheduled on eight workers. N1 evaluation includes all six arms and exact scan-state parity. Laminar evaluation includes the beta=0.99 null. Raw per-seed times for both runs are in the audit.

| Model | Params | Inference weights (logical bytes) | Allocated training vectors + main forward caches (bytes) | Train split payload / seed | Test split payload / seed |
|---|---:|---:|---:|---:|---:|
| n1 | 73312 | 293248 | 1190912 | 163840 | 40960 |
| vanilla | 61392 | 245568 | 1213056 | 524288 | 131072 |
| laminar | 61392 | 245568 | 1213056 | 524288 | 131072 |

Capacity accounting. N1 weight payload 293,248 B plus 5,760 B forward cache = 299,008 B, N2 245,568 B plus 4,672 B forward cache = 250,240 B. Each is above 49,152 B L1d and below 1,310,720 B private L2 in isolation. Training figures include vector allocated capacities for weights, gradients, AdamW first/second moments and main caches (three continuous caches for FD probes).

Add 8,192 B / 16,384 B shuffled index storage and the train/test payload to get 1,403,904 B for N1 and 1,884,800 B for N2 before additional stack derivative scratch, controller state, RNG, allocators and container metadata. These inclusive lower estimates exceed private L2, while the isolated main arrays fit. There are 64 B cache lines.

The primary training payloads occupy the equivalent of 18,608 and 18,954 lines respectively. The isolated training arrays occupy 1.19 MB (1.136 MiB) for N1 and 1.21 MB (1.157 MiB) for N2. Both fit within the 1.25 MiB private L2 capacity. Actual cache residency and energy would require separate measurements. Dataset manifests and audit buffers are outside the neural step working set.

## 5. Preregistered gates

| Gate | Threshold / scope | Observed | Verdict |
|---|---|---|---|
| N1-1 | >=30% fewer constraint violations | 51.79721587367546% reduction; 5/5 wins, two-sided p=1/16 | PASS |
| N1-2 | strictly fewer flips than unhysteretic AND >=20% fewer violations than random reset | 63.38961653779391% lower violations vs random, but 3,155 vs 601.8 committed flips/seed (all 5 worse) | FAIL |
| N1-3 | >=25% token-step head skip AND exact dense/sparse parity | 40.938110351562496% token-head skip; 0 literal scan parity mismatches | PASS |
| N1-4 | <120 seconds N1 wall time, both runs | 2.745230675 s and 2.904931984 s including generation | PASS |
| N2-1 | all requested finite metrics across five seeds and two NFE budgets | All endpoints, curvature, curl, straightness and NFE ratios finite; 5 seeds x both NFEs | PASS |
| N2-2 | >=15% lower MSE or sliced W2 OR >=25% lower curvature or curl RMS at NFE 8 | MSE -29.840845725319265%, sliced W2 -15.84859358521078%. Curvature +1105.4605833634335%, curl +57.07523313780718% | PASS |
| N2-3 | training work, time, throughput and working-set bytes reported | Exact counted work, per-worker and phase throughput, footprint and both runs reported | PASS |

## 6. Surprise analysis

The controller spent fewer reset requests than unhysteretic remasking while changing more committed tokens. The flow model improved endpoint error while increasing turning and midpoint Jacobian skew. The [four-test surprise analysis](../../docs/STAGE2_SURPRISE_ANALYSIS.md) examines both outcomes using instrumented replays, controlled ablations and exact mathematical checks.

All original thresholds remain fixed.

## 7. Reproduction

On the measured Intel Core i9-11900H with GCC 16.2.1 and AVX-512, two independent native runs produced byte-identical scientific results and exact split manifests. Timings were stored separately.

From the repository root, the full Stage-2 audit and surprise analysis runs with the following command.

```bash
bash tests/run_stage2.sh
```

The neural experiments also run independently.

```bash
make -C cpp20/stage2_neural test
make -C cpp20/stage2_neural clean
```

The neural verifier checks both runs and repeats its audit in three isolated Python modes. It requires 6 PASS / 1 FAIL with the failed gate identified as N1-2, zero scan parity differences, zero reset budget differences and zero train/test overlap. Structural audit failures exit nonzero. The scientific gate thresholds remain unchanged.

The original scientific output SHA-256 is `bc13eb1c1d1c53a39f287db863d442d44cca78a1469541d0a9f6bd43eabea82f`. The split manifest SHA-256 is `5333b5e1c1c2ccf1daf37e0f04af24f197603a58ac53c479b7d347cb2fd133d9`. The timing and cache capacity figures above refer to the original runs.
