# Every Denoiser Is a Scan Cycle: Synchronous Control, Fluid Relaminarisation and Bare-Metal Diffusion

**Ahraz Arifuddin** · Moissanite Labs · December 2026

*Version 1.*

## Abstract

Diffusion language model and flow matching loops run without formal scan-cycle semantics. They use one of four relaminarisation operators and ignore hardware memory hierarchies. We import the scan cycle from programmable control: six synchronous stages (read all, compute, relaminarise, project, latch or reset, commit all) with exact deadband hysteresis bounds, cyclic interlock priority, simultaneous KKT projection and shared-map verifier blindness, and a 435-pair ordering audit (210 order-sensitive witnesses, 225 tested-input agreements) locking hard latches strictly to inference. The four relaminarisation operators are scale-selective hyperviscosity, Reynolds-Orr bypass damping, exact Helmholtz-Hodge curl removal and a honeycomb transverse damper dual to the finite-epsilon RMSNorm radial blind spot of our companion Transformer paper. A conditional cost model separates quadratic transport action from linear memory costs (128x L1-to-HBM spill penalty, K* = 3/2 external codec crossover under stated costs and codec floor) with a bare-metal C++20 Stage-1 engine (100/100 gates, 66/66 mutants, bit-exact Python parity, 447x to 780x parallel speedups). Five-seed Stage-2 neural tests trained from scratch in 12.13 seconds passed 6 of 7 preregistered gates: modular decoding cut violations 51.80% versus irreversible decoding (63.39% versus matched random reset) but failed committed-token churn (15,775 versus 3,009 flips); ring transport passed all three gates (29.84% lower 8-step MSE) while equal-arc turning (0.003124 to 0.012242) and raw midpoint skew rose as the normalised skew fraction fell (0.038047 to 0.028857). Backed by 420 exact-rational operator and 537,983 exact replay checks in public code, with synthetic-task scope and unmeasured real-model transfers stated explicitly.

## 1. Introduction

A masked language model proposes tokens, then decides which values to keep [nie2025llada, sahoo2024mdlm]. A flow model advances a state along a learned velocity field [lipman2023flow, liu2022flow]. As in diffusion and score-based sampling [ho2020ddpm, song2021score], each update depends on what the previous step left behind. Which parts of that state can the next step trust?

We borrow the scan cycle from programmable control [iec61131]. Every proposal sees the same old state. The controller verifies constraints independently of the proposal scores before releasing a result.

A latch records a decision to hold a value across scans. A value can be present in the committed buffer while its latch remains open. This distinction explains how the neural decoder could change thousands of tokens without revoking a single latch.

For continuous states we study four ways to suppress unwanted motion. We call this design goal relaminarisation. The experiment measures whether paths turn less and whether the learned velocity field has less local rotation. Improving the endpoint alone settles neither question.

The evidence comes from exact examples, matched C++20 and Python traces, and two neural experiments on generated data. Six suites run 420 exact-rational checks per interpreter mode. A separate replay runs 537,983 integer and rational checks per mode. These counts include repeated checks on individual scans. The networks themselves use floating point.

## 2. Diffusion as a Synchronous Scan Cycle

### 2.1 Snapshot and commit semantics

A scan reads the current values, masks, latches, dwell timers and priority ranks. It also reads the dependency certificates, buffer version, slot map, clock and noise counter. A certificate records which checks and prior values justify holding a decision. A mask differs from a valid zero. We use the following transaction as a design choice.

Read-All freezes one snapshot and rejects stale entries. Compute produces scores, a target or a velocity. For flow, Relaminarise applies a component valve, a mixing matrix across streams, transverse damping, a task-specific spatial projection and a modal gain, in that order. Disabled filters act as the identity. Discrete proposals bypass the spatial filters.

Project enforces joint constraints where required. Latch/Reset applies the discrete decision rules. Commit-All checks the candidate before swapping buffers. Pending violations can remain in private repair state. Only verified results may be released. A timeout returns an unresolved result.

![Figure 1: Six stages of the proposed scan. Swapping two operations changed the output for 210 pairs. Agreement for the other 225 pairs is limited to the tested records.](figures/fig_01_dssc_scan_cycle.svg)

Frozen reads and disjoint writes suffice for independent updates to commute. Reading an earlier write in the same tick can change the map. Section 4 tests specific swaps.

### 2.2 Anti-Zeno hysteresis and where it stops

**Theorem 1 (Local deadband).** Consider a binary latch with no overrides and inclusive set and reset thresholds $\theta+\Delta/2$ and $\theta-\Delta/2$. If $\lvert s_k-\theta\rvert\le\delta$ at every tick and $\Delta>2\delta$, it never switches. For $\delta>0$ and unit dwell, equality permits a switch at every tick.

*Proof.* The strict inequality places the entire signal band between the thresholds. At equality, alternate the endpoints, starting opposite the initial latch state. The verifier enumerates all $3^8$ traces over $\{-1/4,0,1/4\}$ at centre zero. Maximum switch counts are 8, 8 and 0 for gaps $0,1/2,3/4$. □

Starting open, the 41 samples repeating $0,1/8,0,-1/8$ give 21 switches at gap zero and none at gap $3/4$.

With positive gap and slew bound $J>0$ per tick, opposite hits need at least $\lceil\Delta/J\rceil$ intervals. Thus $K$ intervals allow at most $1+\lfloor KJ/\Delta\rfloor$ ordinary switches. Switched-system stability requires separate conditions [hespanha1999dwell].

**Theorem 2 (Three coupled latches).** Start open with zero timers. Use the ring $A\to B\to C\to A$. Each signal is $1-2L_{\rm pred}+u$, where $\lvert u\rvert\le1/4$. Set after two successive hits at or above $1/2$. Reset at or below $-1/2$, clearing the timer. In 12 and 24 ticks we get 24 and 48 switches. If only a higher-ranked predecessor can reset a latch ($A>B>C$), we get six.

*Proof.* The predecessor moves the signal band between centres $+1$ and $-1$. All three set at tick 2. Without priority all reset at tick 3 and the initial state recurs, giving a period-three livelock. With priority only B and C reset at tick 3. A stays set, B stays open and C sets at tick 5. The resulting state $(1,0,1)$ is fixed. □

The noise alone satisfies $\Delta>2\delta$. The coupled signal leaves the centred band of Theorem 1. Ranks exclude cycles of authorised resets, but a general termination proof must also control changing inputs and show that pending repairs make progress.

### 2.3 Simultaneous projection and infeasibility

Let $h(x)=a^\top x-b$ with $a\ne0$, $h(x)\ge0$ and $\alpha\ge0$. For an effective Euler step $\tau>0$ with $\tau\alpha\le1$, enforce the control barrier condition $a^\top w\ge-\alpha h(x)$ [ames2017cbf]. The nearest feasible velocity to $v$ in Euclidean norm is

$$w=v+\frac{\max(0,-a^\top v-\alpha h(x))}{\lVert a\rVert^2}a,\qquad h(x+\tau w)\ge(1-\tau\alpha)h(x)\ge0.$$

**Theorem 3 (One sequential sweep can fail).** For $C_1=\{x\ge0\}$ and $C_2=\{-x+y\ge1\}$, projecting $p=(1/2,0)$ onto $C_1$ then $C_2$ gives $(-1/4,3/4)$ with $h_1=-1/4$. The joint Euclidean projection is $(0,1)$.

*Proof.* The first projection leaves $p$ fixed. The second adds $(3/4)(-1,1)$. For the joint problem minimise half the squared distance. Both constraints bind at $(0,1)$ and the displacement $(-1/2,1)=(1/2)(1,0)+1(-1,1)$ gives nonnegative Karush-Kuhn-Tucker (KKT) multipliers $(1/2,1)$ [kuhn1951kkt]. Strict convexity gives uniqueness. The squared distance is $5/4$. □

For $x\ge0$ and $-x\ge1$, adding the rows gives $0\ge1$. This is a Farkas certificate of infeasibility with weights $(1,1)$ [farkas1902]. The controller withholds release.

### 2.4 Noise-normalised thresholds

For $s_k=\sigma e_k$ with $e_k\in\{-1,0,1\}$, enumerate six-tick traces with unit dwell. At thresholds $\pm1$, scales $1/4,1/2,1,2,4$ give maximum counts $0,0,6,6,6$. Dividing by positive $\sigma$ and using thresholds $\pm3/2$ gives zero switches throughout. The wider normalised gap matters. At zero noise we check constraints directly.

### 2.5 Independent verification

For two identical differentiable maps the discrepancy vanishes and $J_1-J_2=0$. Comparing them misses every common perturbation. For linear detection the difference must be injective on the claimed error space. Checking only diagonal entries also misses failures. The symmetric matrix with zero diagonal and both off-diagonal entries $1/2$ has quadratic value $-1$ on $(1,-1)$.

In Stage 1 the verifier reads public anchors and edge labels independently of proposal scores. A deliberately blind variant accepts wrong labels in every seed. A separate experiment in Section 7 tests how much information a confidence-based reset policy supplies.

## 3. Four Relaminarisation Operators

For a smooth incompressible perturbation $u'$ on a periodic domain, the Reynolds-Orr energy balance about an incompressible base flow has production $-\int u'^\top S u'$ and viscous loss $\nu\int\lVert\nabla u'\rVert^2$, with $S$ the symmetric base velocity gradient [orr1907stability]. Here energy is half the integrated squared speed and there is no perturbation forcing.

The finite-dimensional examples below use squared norm as energy. They separate amplification, spectral filtering, circulation and motion transverse to a reference axis. Their applicability depends on the task.

### 3.1 Scale-selective hyperviscosity

Let $x_0$ be centred Gaussian with covariance $\Sigma\succ0$ and let $\epsilon$ be independent standard Gaussian. For $x_t=\alpha_t x_0+\sigma_t\epsilon$ with positive coefficients, the conditional mean is $R_\lambda(x_t/\alpha_t)$, where $\lambda=\sigma_t^2/\alpha_t^2$ and $R_\lambda=(\Sigma+\lambda I)^{-1}\Sigma$. Completing the square gives posterior precision $\Sigma^{-1}+I/\lambda$.

This is the regularised linear filter used in our earlier consolidation study [tikhonov1963, paper1sleep]. Matrix inversion identities give the equivalent covariance $\Sigma-\Sigma(\Sigma+\lambda I)^{-1}\Sigma$ [sherman1950sm, woodbury1950]. The conditional mean alone does not sample the reverse distribution.

Assume mode variances $k^{-2p}$ for $k>0$ and write $\nu=\lambda$. The gain $g_p(k)=1/(1+\nu k^{2p})$ is an implicit diffusion step for $p=1$ and hyperviscosity for $p=2$. The example treats the constant mode separately.

At $\nu = 1/2$ on exact rational Hadamard modes, $p = 1$ gives gains $\{2/3, 1/3, 2/11, 1/9\}$ for $k = 1,2,3,4$ while $p = 2$ gives $\{2/3, 1/9, 2/83, 1/129\}$. Both preserve the $k = 1$ mode at $2/3$, yet $p = 2$ scales $k = 4$ by $1/129$ against $1/9$. Selectivity $g(1)/g(4)$ is $6$ for $p = 1$ and $86$ for $p = 2$.

The strict retention test $g_p(1)>1/2$ fails at $\nu=1$. This collapse threshold means half the amplitude remains, or $1/4$ of the energy. At $\nu=2$ the gain is $1/3$. The assumed spectrum limits this interpretation of denoising.

### 3.2 Reynolds-Orr bypass damping

For $\dot e=Je$, the rate of squared norm is $2e^\top S e$ with $S=(J+J^\top)/2$. Take $J=\begin{pmatrix}-1&5\\0&-1\end{pmatrix}$. Both eigenvalues are $-1$ but $\lambda_{\max}(S)=3/2$. Starting at $(0,1)$, a raw Euler half-step gives $(5/2,1/2)$ with energy $13/2$. Replacing $J$ by $S$ gives energy $29/16$ on that step, yet the step matrix has an expanding eigenvalue $7/4$.

Set $J_r=S-(\lambda_{\max}(S)+\gamma)I$ for $\gamma>0$. Symmetry makes strict Euler contraction equivalent to $0<h<2/(\lambda_{\max}(S)-\lambda_{\min}(S)+\gamma)$. For $\gamma=1/2$ the generator eigenvalues are $-1/2,-11/2$. At $h=1/4$ the step eigenvalues are $7/8,-3/8$. From $(0,1)$ the shifted step gives $(5/8,1/4)$ with energy $29/64$. At $h=1/2$ the fast mode instead has multiplier $-7/4$.

The shift changes the dynamics. For a differentiable field a symmetric Jacobian bound $S\preceq-\gamma I$ holds by construction for $v=-\nabla\Phi-\gamma x$ with twice differentiable convex $\Phi$. A training penalty alone gives no such guarantee.

### 3.3 Helmholtz-Hodge projection

Let $A$ map oriented edge fluxes to node divergence. In Euclidean coordinates $G=A^\top(AA^\top)^+A$ projects onto the gradient space, where the superscript $+$ denotes the pseudoinverse. For $g=Gv$ and $c=v-g$ we have $Ac=0$ and $g^\top c=0$. Hence $\lVert v\rVert^2=\lVert g\rVert^2+\lVert c\rVert^2$.

On the 3 by 3 grid with 12 oriented edges, removing the cycle preserves every node divergence and reduces action from 126 to 122, a drop of $\lVert c\rVert^2=4$. Removing the gradient leaves zero divergence. Vortical tasks may require the complementary projection. With varying density, impose conservation on flux. Spatial curl and skew of a neural state Jacobian are distinct quantities.

### 3.4 The honeycomb damper and RMSNorm

Freeze a nonzero reference velocity $v$ for one proposal. Write $\hat v=v/\lVert v\rVert$. The honeycomb damper $D=I-\beta(I-\hat v\hat v^\top)$ preserves the axial component and scales transverse amplitudes by $1-\beta$ for $0\le\beta\le1$. At $\beta=3/4$ transverse energy retains $1/16$ of its value. Isotropic damping by $1/4$ would also reduce axial energy to $1/16$. A zero reference gives identity.

**Theorem 4 (Projector duality).** For nonzero $x,v$ in the same dimension $d$, define $P_u=I-\hat u\hat u^\top$. Before learned gains and at zero regularisation, the scaled RMSNorm Jacobian is $P_x$ [zhang2019rmsnorm, paper2radial]. The transverse projector $P_v$ is orthogonally conjugate to $P_x$. At full damping $D=I-P_v$ retains the complementary subspace.

*Proof.* Each $P_u$ is symmetric and idempotent with kernel spanned by $u$ and rank $d-1$. An orthogonal $Q$ mapping $\hat x$ to $\hat v$ gives $P_v=QP_xQ^\top$. For $r^2=x^\top x/d+\epsilon$, differentiating $x/r$ gives $rJ=I-xx^\top/(x^\top x+d\epsilon)$, equal to $P_x$ at $\epsilon=0$. □

For $\epsilon>0$ the radial eigenvalue of $rJ$ is $d\epsilon/(d\epsilon+\lVert x\rVert^2)$ and its tangential eigenvalues are one. The damper itself has full rank for $\beta<1$. The duality concerns which direction each operator suppresses.

### 3.5 Summary

| Operator | Quantity controlled | Exact example |
|---|---|---|
| Hyperviscosity | Modal amplitude | 86x versus 6x selectivity at $\nu=1/2$ |
| Reynolds-Orr shift | Step spectral radius | $7/8$ at a quarter-step |
| Helmholtz-Hodge | Cycle action at fixed divergence | Reduction of 4 on the grid |
| Honeycomb | Transverse energy | Retained fraction $1/16$ at $\beta=3/4$ |

Table 1. Each operator acts on a different quantity.

![Figure 2: The raw half-step energy is 13/2. The symmetric half-step and shifted quarter-step have spectral radii 7/4 and 7/8. The other panels show modal gains, flux decomposition and the ideal RMSNorm comparison.](figures/fig_02_relaminarization_4ops.svg)

## 4. Operator Ordering, Loop Invariants, and the 435-Pair Audit

### 4.1 Loop-invariant obstructions

Iterated maps fail in ways that single steps hide. The examples use exact arithmetic.

| Obstruction | Exact witness | Disposition |
|---|---|---|
| Metric-dependent contraction | $B = [[3/4,1/8],[0,3/4]]$ has radius $3/4$. Euclidean $L = 4/5$ fails (determinant $-639/160000$), $L = 9/10$ certifies. The matrix $P$ below solves $B^\top P B = P - I$ | Certify in the metric actually used for projection and halting |
| Products of stable factors | $A = [[1/2,2],[0,1/2]]$, $B = A^\top$, each radius $1/2$, yet $AB(1,1) = (21/4, 5/4)$ so positivity gives $\rho(AB) > 1$ | Require a common metric or a certified product. Never approve factors independently |
| Cache slot aliasing | For the two-lane mixer with diagonal $3/4$ and off-diagonal $1/4$, a stale read adds $I$ to the mixing map, shifting an eigenvalue from $1/2$ to $3/2$ | Validate full slot tags before every read. Stale epochs abort the tick |
| Floor-rounding cycles | $\lfloor 1 - x/2 \rfloor$ has the exact 2-cycle $0 \leftrightarrow 1$ around fixed point $2/3$. $\lfloor 1 + x/2 \rfloor$ sticks at $1$ with true fixed point $2$ | Verify the unrounded residual, range, and cycle history |

Table 2. Loop-invariant obstructions with exact rational witnesses and the corresponding checks.

For $P=\begin{pmatrix}16/7&24/49\\24/49&884/343\end{pmatrix}$, the Lyapunov identity gives an energy bound of $4/5$ in $P$, hence a norm factor $\sqrt{4/5}$. The stronger norm test at $4/5$ fails in $P$ with determinant $-27467/1500625$.

For $M=\mathrm{diag}(1,4)$, the matrix $(16/25)M-B^\top M B$ has leading minor $31/400$ and determinant $561/40000$, certifying that stronger bound.

For a fixed contraction $F$ with factor $L<1$ on an invariant complete domain, the triangle inequality gives $\lVert y-x^\ast\rVert\le\lVert y-F(y)\rVert/(1-L)$ in the certified norm. Use the unrounded residual. A scheduled trajectory needs a separate bound before it can stop early.

### 4.2 The 435-pair non-commutativity audit

The audit represents 30 operations on a common record. For each unordered pair, it tries both orders on up to 96 rational records, stopping at the first difference. An unequal result disproves interchangeability on that domain. The test cannot identify a unique optimal order.

| Audit outcome | Count | Meaning |
|---|---:|---|
| Unequal witnesses | 210 | At least one output changed |
| Finite agreements | 225 | All tested outputs matched |
| Total pairs | 435 | All unordered pairs of 30 operations |

Table 3. Swaps tested on finite records. Fusion requires a separate argument.

For the generator in Section 3.2 and the component valve $D=\mathrm{diag}(1,1/2)$, the commutator $JD-DJ$ has entry $-5/2$ in row 1, column 2. If $G$ projects onto $(1,1)$, then $GD e_1=(1/2,1/2)$ but $DG e_1=(1/2,1/4)$. Applying the valve first keeps the output in the target subspace.

Honeycomb damping about $e_1$ at $\beta=3/4$ sends $(0,1)$ to $(0,1/4)$, violating $y\ge1$. We therefore project after damping, include any required subspace constraints in the joint solve and check the result.

### 4.3 Training the proposal

For $0\le t\le1$ let $s(t)=10t^3-15t^4+6t^5$. This clock minimises integrated squared jerk $\int_0^1(s^{(3)}(t))^2\,dt$ with positions 0 and 1 and zero velocity and acceleration at both endpoints. For any smooth variation preserving those data, integration by parts three times eliminates the cross term because the sixth derivative vanishes. Only the zero variation adds no squared jerk.

Regress $s'(t)(y-z)$ at $x=(1-s(t))z+s(t)y$ for velocity per unit time. Using progress increments instead requires velocity per unit progress. For masked symbols we minimise cross-entropy at masked sites. Hard latches, resets and verification run only during inference with frozen weights.

## 5. Transport, Circuits and Memory Costs

### 5.1 A shared quadratic problem

**Theorem 5 (Action at fixed divergence).** Let $W$ be symmetric positive definite and $Av=b$ feasible. For the minimiser $v^\ast$ of $E(v)=v^\top Wv$ under this constraint, every nonzero $c$ with $Ac=0$ satisfies $E(v^\ast+c)=E(v^\ast)+c^\top Wc>E(v^\ast)$.

*Proof.* Coercivity and strict convexity give a unique minimiser on the closed affine set. Stationarity along the kernel implies $Wv^\ast=A^\top\lambda$ for some $\lambda$. The cross term is $2(Ac)^\top\lambda=0$ and positive definiteness gives the strict inequality. □

Thomson's principle takes $v$ to be edge currents, $A$ the node incidence matrix and $W$ positive resistances. The corresponding transport problem uses flux $j=\rho v$ with $\partial_t\rho+\nabla\cdot j=0$. Fixing a positive density path and boundary flux gives the quadratic cost $\int\lVert j\rVert^2/\rho$ with inverse-density weights after discretisation.

The full Benamou-Brenier problem also optimises the density path between prescribed marginals [benamou2000bb, peyre2019ot]. A quadratic-cost optimal map from an absolutely continuous source with finite second moments on both sides is a convex gradient almost everywhere [brenier1991polar]. These results do not require arbitrary probability flows to be curl-free.

A CMOS switching model can use a weighted sum of squared voltage changes at fixed capacitances. Applying Theorem 5 would require a feasible linear constraint and an optimal reference. The memory model below charges a fixed cost per transfer [horowitz2014energy]. That cost is linear in traffic. Conservation of bytes alone gives no quadratic optimality theorem.

### 5.2 The modelled 128x memory cliff

Assign normalised weights 1, 5, 20 and 640 per equal-sized element to registers, L1, L2 and high-bandwidth memory (HBM). In a two-tier example, assume every overflow element goes directly from on-chip SRAM to HBM service. The marginal cost ratio is $640/5=128$. A real L1 miss can hit another cache. Total energy need not jump by this factor.

For $W$ elements and $K$ scans, loading once then reading L1 costs $640W+5KW$. Streaming from HBM costs $640KW$. The first cost divided by the second is $1/K+1/128$. This ignores write-back, conflicts and control overhead. Holding a bit fixed avoids its transitions while reads and verification may still consume energy.

### 5.3 The external codec crossover

An external codec encodes once, runs $K$ latent scans and decodes once. Assume an unchanged core cost per scan, a positive vocabulary cost removed on every scan and fixed codec costs in the same units. Then $K^\ast=(C_{\rm enc}+C_{\rm dec})/C_{\rm vocab}$ is the break-even count.

**Theorem 6 (Conditional codec crossover).** With $C_{\rm core}=100$, $C_{\rm vocab}=400$ and $C_{\rm enc}=C_{\rm dec}=300$, the crossover is $K^\ast=3/2$. For integer $K\ge2$ the external codec costs less in this model.

*Proof.* Internal cost minus external cost is $500K-(600+100K)=400K-600$. At $K=1$ the internal cost is 500 against 700. The difference changes sign at $3/2$. □

A separate example assumes nonnegative additive distortion $D(K)=\epsilon_{\rm codec}+K\epsilon_{\rm step}$ with $\epsilon_{\rm codec}=1/100$ and $\epsilon_{\rm step}=1/1000$. The codec term bounds distortion below. For positive integer $K$ the minimum is $11/1000$ at one scan.

A rate-distortion floor requires a fixed source, distortion measure and rate limit, with no extra information about the source. The best attainable expected distortion at that rate bounds recovery from the code alone. The example assumes its codec term. It establishes neither the optimal distortion at any rate nor inevitable linear drift in a learned model.

| Quantity | Value | Assumption |
|---|---:|---|
| Register / L1 / L2 / HBM | 1 / 5 / 20 / 640 | Normalised transfer costs |
| Marginal HBM to L1 cost | 128x | Direct spill |
| Codec crossover | $3/2$ | Same core, fixed codec |
| Codec error floor | $1/100$ | Additive distortion |

Table 4. Calculated costs and assumed distortion. No energy counters enter this table.

![Figure 3: The 128x marginal cost and crossover at K = 3/2 use assumed weights. CPU speedups compare the same workloads with scalar Python in the original Stage 1 run and a separate repository reproduction.](figures/fig_03_silicon_mirror_cliff.svg)

## 6. Stage 1 C++20 CPU Benchmarks

### 6.1 Build, host, and protocol

GCC 16.2.1 built the C++20 engine with `-O3 -march=native -fopenmp`. We disabled floating-point contraction with `-ffp-contract=off` and used `-Wall -Wextra -Werror`.

The host is an Intel Core i9-11900H (8 physical cores, 16 logical CPUs, AVX-512F, 48 KiB L1d and 1.25 MiB L2 per core, 64-byte cache lines). The reference is eager scalar CPython 3.14.8. Neither engine uses external numerical libraries.

We exclude setup, process start, formatting and disk access. Timings include reset, scans, runtime checks and in-memory trace writes. Timing uses a monotonic clock, three warmup batches, doubling repetitions to a 100 ms calibration, then 11 paired samples alternating language order, with one thread per physical core pinned via OpenMP places. We also time one thread. Timings include background load.

### 6.2 Gates, mutants, and parity

The screen passes 100/100 audited gate checks. All 33 distinct mutant detectors fire in both engines (66/66 engine-specific detections), covering livelock, blind verifiers, stale tags, infeasible inputs, sequential KKT, Farkas emptiness, symmetrisation divergence, stable-factor expansion, floor cycles, slot aliasing, shared-map blindness, and the specified Suite B2 faults.

Parity against the Python reference is bit-exact. We found zero discrete mismatches and maximum absolute continuous difference exactly $0$ across Suite A (26,592,224 scalars), Suite B1 (605), and Suite B2 (84,460,800), with byte-identical trace sidecars.

### 6.3 Suite results

Suite A uses blocks of eight binary sites with a public anchor, cyclic XOR edges and links between blocks. Two observations per block are wrong. An open site takes its anchor if present. Otherwise it infers a value from a latched predecessor and the edge or uses its observation. A missing operand fails its row. The violation count $V$ includes all failed anchor and edge checks.

We protect the longest latched prefix satisfying the anchor and internal edges. The controller resets the first wrong site and waits for two matching proposals. The prefix never shrinks. The next site has a fixed anchor or parent and needs at most one reset and two ticks. The repair margin is at least $3/4$ against a $1/2$ threshold. Eight sites need at most 24 ticks.

Suite A runs anchored eight-site cycles at $N \in \{64, 128, 256\}$ over 32 seeds and 24 scans. The full controller reaches final violation count $V = 0$ for every seed at every $N$, completes at tick 8, makes 12 transitions per eight-site block with at most 3 per site, and changes nothing in the last eight ticks.

Unhysteretic remasking makes $24N$ transitions and local hysteresis $16N$. Both end masked with best fully latched $V = N/2$, while naive irreversible commit ends at $V = N/2$ with wrong labels. Aggregate violation reduction versus naive is 100%.

| Arm (N = 256) | Final V | Transitions | Proposals | Outcome |
|---|---:|---:|---:|---|
| Naive irreversible | 128 | 256 | 6,144 | Wrong labels withheld |
| Unhysteretic remask | 320 | 6,144 | 6,144 | Livelock, ends masked |
| Local hysteresis | 320 | 4,096 | 6,144 | Livelock, ends masked |
| Full scan cycle | 0 | 384 | 640 | Complete at tick 8 |
| Full, dense counterfactual | 0 | 384 | 6,144 | Identical decisions |
| Rotated skip mask | 128 | 288 | 640 | Fails to complete |
| Blind verifier | 128 | 256 | 6,144 | Falsely releases |
| Stale tag injection | 128 | 256 | 512 | Publication withheld |
| Infeasible input | 1 | 384 | 2,048 | Publication withheld |

Table 5. At N = 256 (32 seeds per arm), both full variants complete with zero violations.

Suite B1 uses 16 steps with $h=2\Delta s$ for the shifted generator and $h=2/16$ for vanilla. It measures stabilisation after changing the generator. The full arm has zero positive energy increments, peak norm $1$ against vanilla $2.0024$ (a 50.06% reduction), and final energy $0.061520$ inside the required window $[0.060, 0.063]$.

Suite B2 transports manufactured 64x64 cosine fields on potential and vortical tasks. We keep the gradient component for potential fields and its complement for vortical fields. The gain uses $\nu=1/32$. Across 64 cases the maximum relative squared error is $0.002769$ against vanilla $3.2617$.

The high-band energy ratio is $9.45 \times 10^{-5}$ against the Laplacian-only arm. The largest forbidden-component fraction is $4.65 \times 10^{-38}$, and the constant mode (DC) is zero after every projection.

Removing stream mixing increases spread but still meets the principal error threshold. Removing the honeycomb, Hodge projection, modal gain, or DC interlock produces its corresponding measured guard failure.

### 6.4 Speedups, skip, and cache footprints

| Suite | Original, 8 threads | Original, 1 thread | Repository, 8 threads |
|---|---:|---:|---:|
| A (96 skip runs) | 676.12x | 180.77x | 709.35x |
| B1 (4,096 paths) | 757.31x | 118.64x | 779.61x |
| B2 (64 paths) | 447.45x | 94.22x | 481.24x |

Table 6. Median scalar Python time divided by median C++ time for equal work. The original benchmark uses 11 paired samples. The last column comes from a separate repository run.

Skipping held sites saves 89.58% of proposal calls (35,840 evaluated against 344,064 dense, saving 308,224) with literal decision parity between skip and dense runs. Hot per-case footprints are 13,960 bytes (Suite A), 32 bytes (B1), and 22,104 bytes (B2), all inside the 48 KiB L1d by capacity. With traces, A and B2 exceed L1 but fit L2. B1 still fits L1.

The aligned arena sizes give no evidence of actual residency. The speedups combine native arithmetic, fixed arrays, AVX-512 vectorisation, and core parallelism. The serial column isolates the single-thread comparison.

## 7. Stage 2 Neural Experiments

### 7.1 Protocol and preregistered gates

Five seeds per task use disjoint generated training and test sets. The C++20 implementation uses AVX-512 dense dot products and OpenMP across jobs. With split generation, training and evaluation included, the first native run took 12.13 s and the repeat 13.56 s. The scientific outputs and split manifests matched byte for byte.

N1 uses 10,240 training and 2,560 test sequences. N2 uses 20,480 training and 5,120 test pairs. N1 allocates 73,312 binary32 parameters and each N2 variant 61,392. Training vectors and main forward caches occupy 1,190,912 and 1,213,056 bytes respectively (1.19 and 1.21 MB, or 1.14 and 1.16 MiB).

These arrays alone fit the 1.25 MiB private L2 by capacity. With data and shuffled indices the lower estimates rise to 1,403,904 and 1,884,800 bytes, both above L2.

The thresholds stayed fixed. After initial runs we strengthened scan parity checks, added a gradient check and aligned the random control's relay and certificate logic with the full controller. The held-out results reproduced. Relative changes compare seed means. Standard deviations are sample deviations across seeds.

| Gate | Preregistered criterion | Observed | Verdict |
|---|---|---|---|
| N1-1 | At least 30% fewer failed rows than irreversible decoding | 51.80% fewer | PASS |
| N1-2 | Fewer flips than unhysteretic remasking and at least 20% fewer failed rows than random reset | 15,775 vs 3,009 flips despite 63.39% fewer failed rows | FAIL |
| N1-3 | Skip at least 25% of heads with exact scan parity | 40.94% skipped, zero differences | PASS |
| N1-4 | N1 under 120 s in both runs | 2.745 and 2.905 s including generation | PASS |
| N2-1 | Finite metrics at both budgets for all seeds | All finite | PASS |
| N2-2 | At eight evaluations, cut MSE or sliced W2 by at least 15%, or turn or probe RMS by at least 25% | MSE fell 29.84% and sliced W2 fell 15.85%. Both smoothness metrics worsened. | PASS |
| N2-3 | Report work, time, throughput and memory | Both runs recorded | PASS |

Table 7. Stage 2 passed 6/7 gates. N1 passed 3/4 and N2 passed 3/3.

Across seeds N1 training took 409,600 example visits and 62,113,298,688 counted dense multiply-accumulates (MACs). Each N2 variant took 491,520 visits and 142,249,820,160 MACs. Visits per second of phase time including evaluation were 154,934 and 146,607 for N1 and 104,737 and 92,319 for N2 across the two runs.

### 7.2 Experiment N1. Modular decoding

Each length-16 sequence contains four groups $(a_g,A_g,B_g,C_g)$ over integers modulo 8. The public data are anchors $a_g$ and parity bits $b_g$. The eight cyclic constraints require $C_g=A_g+B_{g+1}\pmod 8$ and $b_g=A_g+B_g+a_{g+1}\pmod 2$. These rows leave multiple possible completions.

A bidirectional multilayer perceptron with twelve editable token heads trains for 40 epochs per seed on 2,048 sequences and tests on 512. All arms share frozen weights within a seed. Each of 16 scans fills up to two masks by confidence, except the last, which fills every remaining mask and forbids resets. Invalid cases stay in the denominator.

Unhysteretic remasking targets low-confidence operands of failed rows and then negative margins. The shared-head control uses negative margins alone. Irreversible decoding never resets.

The full controller divides the current symbol's probability margin over the best alternative by $\sqrt{(16-k)/16}$ at zero-based tick $k$. Setting requires two matching hits at or above 0.12 and certified parents. The gap of 0.24 exceeds twice the design radius 0.04. The network margins need not stay in that band.

Complete false rows request resets of lower-priority sites before soft requests from margins below $-0.12$. Up to two sites reset per scan. A failed symbol is excluded until its parent signature changes or choices run out. The random control shuffles reset locations with the same relay and exclusions, matching every per-case, per-tick budget.

| Arm | Violation rate % (mean +/- SD) | Valid instances % | Committed flips / seed |
|---|---:|---:|---:|
| Naive irreversible | 47.00 +/- 0.65 | 0.39 | 0.00 |
| Unhysteretic remask | 46.25 +/- 0.57 | 0.78 | 601.80 |
| Shared-head verifier | 44.27 +/- 0.86 | 0.59 | 1,479.20 |
| Full (dense or skipped heads) | 22.66 +/- 0.98 | 5.74 | 3,155.00 |
| Matched random reset | 61.88 +/- 0.89 | 0.31 | 7,397.80 |

Table 8. N1 results over 2,560 test sequences (8 rows each, 20,480 rows total) across five seeds. Full and its dense counterpart agree exactly.

Full failed 4,640 rows, down 51.80% from 9,626 for irreversible decoding and 63.39% from 12,674 for matched random reset. Both comparisons favoured Full in all five seeds (two-sided sign test $p=1/16=0.0625$).

The reductions versus shared confidence and unhysteretic remasking were 48.82% and 51.02%. Skipping certified heads saved 201,219 of 491,520 evaluations (40.94%) with zero state differences from dense scans. The shared trunk remained active. The dense-layer MAC saving was 29.41%, excluding the checker and controller.

Valid sequences rose from 10 to 147 out of 2,560 versus irreversible decoding. All original arms recovered zero hidden targets. Editable token error rose from 72.55% to 74.84% in the same comparison.

### 7.3 Experiment N2. Annular transport

Each seed has 4,096 training pairs and 1,024 test pairs. For a standard Gaussian source $z$ in 16 dimensions, let $P$ project onto a known plane and $\rho=\lVert Pz\rVert$. The target is $y=\sqrt8(1+0.28\tanh(2(\rho-1.2)))Pz/\rho$ for $\rho>0$, which holds almost surely.

Both residual networks train for 24 epochs with identical initialisation, data order, times and probes. Vanilla flow matching learns $y-z$ along linear interpolation. The variant called Laminar learns the minimum-jerk target in Section 4.3. Both use uniform Euler steps $\Delta t=1/N$ at inference, where $N$ counts network function evaluations (NFE) advancing the path.

For a random sign vector $\zeta$ with unit covariance, the probe $q$ estimates $(J-J^\top)\zeta$ for the raw velocity network. It uses a central difference of radius 0.01 for the forward product and a reverse derivative for the transpose. Every eighth shuffled example adds $8\lambda\lVert q\rVert^2/16$ to the loss, with $\lambda=0.002$ for Laminar and zero for vanilla.

Laminar uses the previous accepted step as its axis. For transverse velocity $e$, it retains a fraction $(1-\beta)/(1+\Delta t\max(0,e^\top Je/\lVert e\rVert^2))$ with $\beta=0.20$. It bypasses damping for a missing axis and omits the growth test for negligible $e$. This guard checks one direction. It gives no spectral bound on the whole map.

The trial point moves a fraction $\Delta t/4$ towards its projection onto the public plane. The overdamped control reuses Laminar weights with $\beta=0.99$. At eight evaluations per path, each seed uses 8,192 advance calls. Laminar also uses 7,168 guard Jacobian-vector products with roughly a forward call's dense cost each.

| Arm | NFE | Endpoint MSE | Sliced W2 | Turn statistic | Probe RMS |
|---|---:|---:|---:|---:|---:|
| Vanilla flow matching | 8 | 0.018082 | 0.095695 | 0.004385 | 0.559775 |
| Laminar scan cycle | 8 | 0.012686 | 0.080529 | 0.052864 | 0.879268 |
| Overdamped null | 8 | 0.162715 | 0.469443 | 0.014841 | 0.817617 |
| Vanilla flow matching | 16 | 0.018399 | 0.093050 | 0.002019 | 0.563685 |
| Laminar scan cycle | 16 | 0.010493 | 0.066460 | 0.010776 | 0.844957 |
| Overdamped null | 16 | 0.147296 | 0.469577 | 0.002266 | 0.755942 |

Table 9. Five-seed means. Endpoint mean squared error (MSE) averages over pairs and coordinates. Sliced W2 is the root mean square of empirical one-dimensional Wasserstein distances along 34 fixed unit directions.

At NFE 8, mean MSE fell 29.84%, improving in all five seeds. Mean sliced W2 fell 15.85% from 0.0957 to 0.0805, with improvements in only two seeds. Overdamping gave 0.4694. Relative to Laminar it multiplied MSE by 12.83 and sliced W2 by 5.83 despite reducing both raw smoothness statistics.

### 7.4 Replay of committed changes

The post hoc analysis reuses the same five seeds. N1-2 required both fewer flips than unhysteretic remasking and at least 20% fewer violations than matched random reset. Only the second condition held. Full made 15,775 flips against 3,009, more in every seed, despite fewer executed resets per seed (9,062.4 against 11,221.8).

A charged flip takes a previously committed symbol to a mask. Rejecting a new proposal before commit costs no flip. Unhysteretic remasking cancelled 53,100 proposals this way, compared with 29,537 for Full. All 21,223 Full latch transitions were sets. Only open sites changed.

For retrospective attribution, construct a complete vector from each site's first committed label, then apply refills in time and index order. Pair each charged reset with its next committed refill and measure the change in failed rows. The controller never sees this vector. Changing the accounting order can change the attribution.

| Flip attribution (full controller) | Count | Share |
|---|---:|---:|
| Repair (row violations decreased) | 5,916 | 37.5% |
| Neutral (row count unchanged) | 4,068 | 25.8% |
| Regress (row violations increased) | 5,791 | 36.7% |
| Total charged flips | 15,775 | 100% |

Table 10. Hard row requests contributed 5,551 repairs, 2,603 neutral changes and 404 regressions. Soft margin requests contributed 365, 1,465 and 5,387 respectively.

For fixed rows and a complete start, each changed site affects at most $D=2$ rows. If every differing site incurs a charge, the count is at least the Hamming distance between endpoints, which is at least $\lceil\max(0,V_{\rm init}-V_{\rm final})/D\rceil$. Free first fills make the universal lower bound zero from an all-masked start.

Across cases the first-to-final Hamming distances sum to 8,430. The excess of 7,345 flips comprises 1,282 same-label refills and 6,063 extra visits that changed a value. The sum of casewise row-drop bounds is only 900.

In an exploratory replay, removing only soft requests yielded 2,560/2,560 valid sequences at 5,561 flips but recovered only 1 hidden target. Its own matched random control left 11,230 failed rows. The replay still exceeded 3,009 flips. N1-2 remains failed.

### 7.5 Replay of trajectory geometry

N2-2 passed on both endpoint criteria. The alternative smoothness criteria used the original turn statistic and midpoint probe, both of which rose. The replay adds equal-arc turning and the dimensionless skew fraction as diagnostics.

For consecutive nonzero steps the turn statistic sums $1-\cos\theta$ and divides by $N-1$, with skipped pairs contributing zero. Equal-arc resampling places $N+1$ points at equal cumulative distances along the accepted polygon before rescoring. It measures discrete turning. The result rose in every seed.

At the visited midpoint, the probe reports the root mean square (RMS) norm of $q$ before controls. Separately, the replay computes every column of $J$ and forms $\Omega=(J-J^\top)/2$. The fraction divides the RMS Frobenius norm of $\Omega$ by that of $J$ within each seed and then averages the five ratios.

| NFE 8 diagnostic | Vanilla | Laminar | Change |
|---|---:|---:|---|
| Raw midpoint probe RMS | 0.559775 | 0.879268 | Rose |
| RMS skew norm | 0.279909 | 0.440580 | Rose |
| RMS Jacobian norm | 7.358523 | 15.264951 | Rose |
| Normalised skew fraction | 0.038047 | 0.028857 | Fell 24.15% |
| Equal-arc discrete turn | 0.003124 | 0.012242 | Rose |
| Original turn | 0.004385 | 0.052864 | Rose |

Table 11. The raw midpoint probe rose from 0.5598 to 0.8793 while the fraction of the Jacobian in its skew part fell.

The clock derivative $s'(t)=30t^2(1-t)^2$ peaks at $s'(1/2)=15/8$. Positive time scaling of the same field at the same state multiplies both norms equally. The ratio for nonzero $J$ is unchanged and a straight line still has zero turn. Dividing 0.879268 by $15/8$ gives 0.468943. That units comparison cannot isolate a cause across different fitted fields and visited states.

In the exploratory NFE 8 replay, changing to minimum-jerk training without a penalty or inference controls took MSE from 0.0180824 to 0.0108595. Adding the penalty gave 0.0108180. Applying all inference controls raised it to 0.0126864. The endpoint benefit cannot be credited to the guards alone.

![Figure 4: Stage 2 passed 6/7 gates. Only N1-2 failed, on committed flips. N2-2 passed on endpoints. Raw midpoint skew and equal-arc turning rose while the normalised skew fraction fell.](figures/fig_04_stage2_neural_audit.svg)

## 8. Practical Utility, Concrete Unlocks, and Estimated Scenario Gains

Table 12 separates observations on generated data from unmeasured hypotheses. The named model families are proposed test settings. We did not benchmark them.

| Scenario | Evidence here | Unmeasured hypothesis or calculation | Test on fresh data |
|---|---|---|---|
| Structured text [ye2025dream, sahoo2024mdlm, arriola2025bd3lm] | N1 cut failed rows 51.80% versus irreversible decoding. Head skip was 40.94%. Churn rose. | If heads cost 30% of step operations and 41% can be skipped at zero overhead, gross saving is 12.3%. | Freeze a decoder. Compare dense and skipped heads on JSON. Reject if any scan differs or gross savings fall below 12.3%. Report validity, flips and latency separately. |
| Image transport [peebles2023dit, ma2024sit] | Ring MSE fell 29.84% at eight calls with extra guard work. | Minimum-jerk training may lower paired latent MSE at equal total MACs. | Fix image pairs and budget. Cross clock, penalty and guards. Reject if held-out MSE does not fall versus linear training. |
| Field prediction [poseidon2024] | B2 uses manufactured fields with a known subspace. | A known divergence constraint may reduce field error in a surrogate. | On unseen incompressible flows compare projected and raw outputs at equal cost. Reject if relative squared error fails to fall or divergence grows. |
| Persistent SRAM | Stage 1 hot arrays fit L1 by size. No residency data. | With one load, no eviction and the weights of Section 5, eight scans cost $17/128$ of streaming traffic energy. | Compare identical outputs with forced streaming and on-chip reuse. Measure transfers and memory energy. Reject the estimate if its ratio lies outside measurement uncertainty. |
| External codec | The assumed costs cross at $K^\ast=3/2$. | Lower latency at two scans requires enough avoided vocabulary work and comparable core cost. | At 1, 2, 4 and 8 scans measure latency and error on identical prompts. Reject the two-scan benefit if slower, tied or above a preset error limit. |
| Transformer quantisation [paper2radial] | The ideal projectors share an algebraic form. | Transverse weights may lower divergence after 2-bit clipping. | Fix calibration, layers and bit budget. Reject unless held-out Kullback-Leibler divergence falls against the prior clipping rule on both checkpoints. |

Table 12. Proposed tests of transfer. Head operations, wall time and energy have different denominators.

## 9. Scope and Limitations

The smallest two-sided sign probability for five independent non-tied seeds under a fair null is $1/16=0.0625$. The post hoc interventions reuse the original test data. No result establishes natural-language accuracy, physical turbulence prediction, GPU latency or production energy savings. CPU timings compare a native implementation with eager scalar Python on one shared host.

The exact checks cover finite witnesses and identities. The replay checks scan histories, counts and comparisons on recorded decimals. It cannot certify floating-point training as exact real arithmetic. Neither the ordering audit nor local contraction proves convergence of the full learned system.

## 10. Conclusion

The modular decoder satisfied more constraints while revisiting more committed labels. In the continuous task, the strongest endpoint improvement in the ordered replay appeared when the training clock changed. To test whether the controllers themselves help, compare repairs from a common complete assignment and compare trajectories at matched progress and total work.

## Data and Code Availability

Source and tests are available at https://github.com/Moissanite-Labs/diffusion. For the versions used here, run `tests/run_all.sh` at commit eb00706 for Stage 1 and `tests/run_stage2.sh` at commit 93f18b3 for Stage 2. The scripts generate local outputs. The first revision includes the ordering audit in the architecture document.

The six suites cover diffusion (159), scan control (31), coupled controls (32), loops (76), relaminarisation (73) and hardware models (49). The Stage 2 replay checks 537,983 integer and rational conditions. Both sets run in three isolated interpreter modes. We trained all networks from scratch on generated data.

## References

- [ho2020ddpm] Ho, J., Jain, A., Abbeel, P. Denoising Diffusion Probabilistic Models. NeurIPS 2020. https://arxiv.org/abs/2006.11239

- [song2021score] Song, Y., Sohl-Dickstein, J., Kingma, D., Kumar, A., Ermon, S., Poole, B. Score-Based Generative Modeling through Stochastic Differential Equations. ICLR 2021. https://arxiv.org/abs/2011.13456

- [lipman2023flow] Lipman, Y., et al. Flow Matching for Generative Modeling. ICLR 2023. https://arxiv.org/abs/2210.02747

- [liu2022flow] Liu, X., Gong, C., Liu, Q. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. ICLR 2023. https://arxiv.org/abs/2209.03003

- [sahoo2024mdlm] Sahoo, S. S., et al. Simple and Effective Masked Diffusion Language Models. NeurIPS 2024. https://arxiv.org/abs/2406.07524

- [nie2025llada] Nie, S., et al. Large Language Diffusion Models. 2025. https://arxiv.org/abs/2502.09992

- [arriola2025bd3lm] Arriola, M., et al. Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models. ICLR 2025. https://arxiv.org/abs/2503.09573

- [ye2025dream] Ye, J., et al. Dream 7B: Diffusion Large Language Models. 2025. https://arxiv.org/abs/2508.15487

- [peebles2023dit] Peebles, W., Xie, S. Scalable Diffusion Models with Transformers. ICCV 2023. https://arxiv.org/abs/2212.09748

- [ma2024sit] Ma, N., et al. SiT: Exploring Flow and Diffusion-based Generative Models with Scalable Interpolant Transformers. ECCV 2024. https://arxiv.org/abs/2401.08740

- [poseidon2024] Herde, M., et al. Poseidon: Efficient Foundation Models for PDEs. NeurIPS 2024. https://arxiv.org/abs/2405.19101

- [benamou2000bb] Benamou, J.-D., Brenier, Y. A computational fluid mechanics solution to the Monge-Kantorovich mass transfer problem. Numerische Mathematik 84(3):375-393, 2000.

- [brenier1991polar] Brenier, Y. Polar factorization and monotone rearrangement of vector-valued functions. Communications on Pure and Applied Mathematics 44(4):375-417, 1991.

- [peyre2019ot] Peyré, G., Cuturi, M. Computational Optimal Transport. Foundations and Trends in Machine Learning 11(5-6):355-607, 2019.

- [orr1907stability] Orr, W. McF. The stability or instability of the steady motions of a perfect liquid and of a viscous liquid. Part II: A viscous liquid. Proceedings of the Royal Irish Academy, Section A, 1907.

- [iec61131] IEC 61131-3: Programmable controllers, Part 3: Programming languages. International Standard, International Electrotechnical Commission, 2013.

- [hespanha1999dwell] Hespanha, J. P., Morse, A. S. Stability of switched systems with average dwell-time. Proceedings of the 38th IEEE Conference on Decision and Control, 1999.

- [ames2017cbf] Ames, A. D., Xu, X., Grizzle, J. W., Tabuada, P. Control barrier function based quadratic programs for safety critical systems. IEEE Transactions on Automatic Control 62(8):3861-3876, 2017.

- [kuhn1951kkt] Kuhn, H. W., Tucker, A. W. Nonlinear programming. In Proceedings of the Second Berkeley Symposium on Mathematical Statistics and Probability, pages 481-492. University of California Press, 1951.

- [farkas1902] Farkas, J. Theorie der einfachen Ungleichungen. Journal für die reine und angewandte Mathematik 124:1-27, 1902.

- [horowitz2014energy] Horowitz, M. Computing's energy problem (and what we can do about it). 2014 IEEE International Solid-State Circuits Conference Digest of Technical Papers, pages 10-14, 2014.

- [zhang2019rmsnorm] Zhang, B., Sennrich, R. Root Mean Square Layer Normalization. NeurIPS 2019. https://arxiv.org/abs/1910.07467

- [sherman1950sm] Sherman, J., Morrison, W. J. Adjustment of an inverse matrix corresponding to a change in one element of a given matrix. The Annals of Mathematical Statistics 21(1):124-127, 1950.

- [woodbury1950] Woodbury, M. A. Inverting modified matrices. Memorandum Report 42, Statistical Research Group, Princeton University, 1950.

- [tikhonov1963] Tikhonov, A. N. Solution of incorrectly formulated problems and the regularization method. Soviet Mathematics Doklady 4:1035-1038, 1963.

- [paper1sleep] Arifuddin, A. Sleep-Derived Consolidation Operators for Neural Networks: From Synaptic Homeostasis and REM Unlearning to Woodbury–Tikhonov Spectral Filtering. Moissanite Labs, 2026. https://www.alphaxiv.org/abs/2612.sleep-consolidation-woodbury-tikhonov-filtering

- [paper2radial] Arifuddin, A. The Radial Blind Spot in RMSNorm Transformers: From Value Brakes to Bit Allocation. Moissanite Labs, companion manuscript, version 3, 2026.
