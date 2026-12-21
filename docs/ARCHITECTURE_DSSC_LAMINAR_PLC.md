# Diffusion synchronous scan cycle

The diffusion synchronous scan cycle (DSSC) uses an immutable read buffer and a single commit of the next state. Its discrete controller protects a verified prefix of a priority order while permitting speculative assignments elsewhere. Its continuous controller separates useful transport from nuisance directions before testing contraction.

The scan borrows the read, compute, write cycle of a programmable logic controller (PLC). Safety, progress, solution quality and proposal savings each have their own tests. See [Operators and obstructions](OPERATORS_AND_OBSTRUCTIONS.md) for the exact identities and limitations.

## Training and state

Train a smooth proposal field. For continuous flow, use the minimum-jerk clock

```text
m(u) = 10u^3 - 15u^4 + 6u^5
x(u) = (1-m(u))z + m(u)y
m'(u) = 30u^2(1-u)^2
```

The first and second derivatives vanish at the endpoints. Regress either velocity per unit u, m'(u)(y-z), or velocity per unit m, y-z. For masked tokens, train cross-entropy on masked positions. Hard relays, halting and active-set switches operate outside backpropagation.

A scan carries the latent state, latch bits, labels, consecutive dwell counts, prefix ranks, certificates, buffer epoch, logical slot map, clock and random counter. Masked labels, open latches and a valid token of value zero are distinct states.

## Transaction order

1. **Read all.** Acquire one immutable snapshot, including noise and the verifier inputs. Validate producer tags against the full logical tuple (batch, position, epoch and slot). Abort on a stale tag and recover from the last trusted state.

2. **Compute.** All coordinates remain visible as context. Skip a proposal only when the frozen value and its dependencies are valid. Freeze reference axes, metric, schedule and gates for the step. Apply a Gaussian posterior gain once, or evaluate a flow velocity per unit warped time.

3. **Relaminarize.** In order, apply the component valve, certified stream mixer, Honeycomb, task-specific Hodge projector and modal gain. An inactive operation is the identity. Use the Reynolds-Orr guarded generator when needed. On a discrete proposal, bypass spatial filtering.

4. **Project.** Compute the damped target b=(1-a)x+aT, then solve one metric projection onto the intersection of all constraints. Check the actual decoded or rounded state whenever applicable.

5. **Latch and reset.** Normalise the score by the positive noise scale. SET after consecutive qualifying ticks with the same proposal. Hold through the deadband. A low threshold requests RESET, with ranked interlocks determining permission. An independently verified contradiction overrides dwell.

6. **Commit all.** Verify the candidate, complete writes and tags, then publish one epoch by a release/acquire buffer swap. A discrete violation may enter private repair state with a witness. Withhold invalid public output. A watchdog returns unresolved.

For a flow step, dt is the difference of successive m values times the horizon. The candidate target is T=x+dt f_clean. At zero noise, use a separately defined deterministic final constraint check.

### Projection and progress

For a fixed symmetric positive definite metric M and feasible closed convex set C={y: Ay>=d}, solve

```text
M(x'-b) = A^T mu
mu >= 0, Ax' >= d
mu_i (Ax'-d)_i = 0
```

Equality rows use free multipliers. An affine control barrier h_i(x)>=0 is invariant when the step enforces h_i(x') >= (1-h alpha_i)h_i(x), with 0 <= h alpha_i <= 1. Infeasible intersections require an explicit refutation and withheld output.

Let Delta=hi-lo. A centered noise band of radius delta wholly inside the gap causes zero flips when Delta>2delta. Each successive opposite threshold hit consumes Delta of total variation. For F ordinary flips on a fixed normalised trace, (F-1)Delta<=TV. Split the trace at forced resets and count them separately.

Coupling can drive repeated switches despite local hysteresis. A priority DAG supplies progress when the source stabilises, service is fair and the protected prefix grows monotonically. Only an authorised higher rank can invalidate a dependent assignment, which also clears its certificate and timer.

For a fixed contraction F with constant L<1 on an invariant complete domain, the remaining error in the M norm is bounded by L/(1-L) times the last increment norm. For a rounded iterate y, use the true residual ||y-F(y)||/(1-L). Clear history on any mode, metric, time or latch change.

A scheduled flow ends on its clock. An optional exit extrapolation may use a core increment ratio r satisfying r²+r<1, with RMS matching and independent reprojection. An observed ratio is a gate on the candidate. A separate uniform contraction proof would establish an error bound.

### Independent verification

Linear discrepancies detect every error in a declared subspace E when (J1-J2) restricted to E has full column rank. A direct complete constraint check is another way to verify the state. Identical heads miss common perturbations.

For an affine positive semidefinite pencil M(t)=tA+C, compute exact factorizations or recheck a witness w with w^T M(t)w<0. With A positive semidefinite and w^T Aw>0, the cut is t >= -w^T Cw/(w^T Aw). Inspect off-diagonals at zero pivots and retain independent witnesses. A repeated unproductive cut or exhausted bit budget gives an unresolved result.

## Stage-1 discrete fixture

Use N in {64,128,256}, seeds s=0..31, 24 ticks, and groups of eight sites. Each group is an anchored directed cycle with a closing edge and a link to the next group. Manufacture the binary labels with

```text
u_b = (73*s + 151*b + 19*s*b + 41) mod 256
truth[b,j] = (u_b >> j) & 1
edge[i,h] = truth[i] XOR truth[h]
anchor[b] = truth[b,0]
obs[b,j] = truth[b,j] XOR [j in {2,5}]
```

The proposal and verifier receive observations, anchors and edge labels. Generator truth is used only for scoring. All rows remain live, including redundant closing and inter-group edges.

The frozen proposal uses an anchor at j=0, a latched predecessor and its XOR edge when available, or the observation. At tick k use sigma=2^((k mod 5)-2) and noise=((s+3i+k) mod 3-1)/4. The initial raw margin is sigma times (1-2L[parent]+noise).

Full DSSC uses hi=1/2, lo=-1/2 and dwell two. Let r be the longest certified latched prefix from the anchor. Protect sites j<r. If the first pending site is latched with a false defining row, reset it. If open, grant margin 1+noise and ordinary dwell.

Allow speculative SET beyond r and veto low resets whose parent is uncertified. Recompute all witnesses after the parallel write. When every prefix spans eight sites and a row still fails, flag infeasibility. In valid cases the prefix grows by one within at most three ticks, giving a 24-tick bound.

The specified data complete on tick eight, with 12 transitions and 20 proposals per group compared with 192 dense proposals. Compare naive unmasking, unhysteretic remasking, local hysteresis and Full DSSC at matched proposal work. Then compare sparse and dense Full decisions and row reads.

Rotate the skip mask within each group as a same-count null. Inject a blind verifier, stale tag, and inconsistent closing edge. Full must pass every valid case, reduce final violations and proposal work, and detect each negative control.

## Stage-1 continuous fixture

Both continuous blocks use 16 ticks, a=1/2 and clock increments d_k=m((k+1)/16)-m(k/16). Linear-clock arms use 1/16. Set T=x+2d_k f and apply the common damped projection. The horizon and proposal count are fixed across arms.

### Non-normal generator

Start x=(0,1) with J=[[-1,5],[0,-1]]. Vanilla uses f=2Jx, the Laplacian arm uses 2g_1(1)Jx, and Full uses 2J_r x with the Reynolds-Orr guard defined in the operator reference. Set nu=1/32. The effective step 2d_k stays below 4/11.

Measure peak norm and final energy. Full must have zero energy increases, peak norm at most one within tolerance, at least 30% lower peak norm than vanilla, and final energy in [0.060,0.063]. Compare raw warped clock and shifted linear clock controls.

### Potential and vortical transport

Use real cosine coefficients on a 64 by 64 torus with three streams per mode. Include DC, (1,0), (0,1), and all (i,j) in [-16,16]² with i>0 or i=0,j>0 and 64<=q=i²+j²<=256. Non-DC energy has Parseval weight 1/2. Start the coefficients at zero.

For potential flow choose d=k, n=(-j,i). For vortical flow exchange d and n. The required projector is D_k=dd^T/q. The clean reference U has coefficient d in every stream at q=1, zero elsewhere. The kernel receives the raw forcing and task type.

```text
b_k = 1-2[((37(i+17)+67(j+17)+29s+11s(i+17)) mod 101)<50]
l = (1,0,-1)
mid = sum_{h<t} d_h + d_t/2
w = 1 + (mid-1/2)/2
raw[r,0] = (1/8,-1/8)
raw[r,k] = w*d + b_k*(l[r]*d/4+n/2)  (q=1)
raw[r,k] = b_k*(d+(1+l[r])*n)/q      (q>=64)
```

Here the d_h in mid denotes the clock increment. Midpoint integration gives the clean unit integral. High modes contain unwanted energy in both subspaces, so choosing the wrong projector deletes the wanted vortical signal.

Full applies a fixed doubly stochastic stream mixer C, then Honeycomb H=I-(3/4)(I-11^T/3), D_k and g_2=1/(1+nu q²). Use C=[[1/2,1/2,0],[0,0,1],[1/2,1/2,0]]. The Laplacian baseline uses g_1=1/(1+nu q) and vanilla uses raw. Every arm projects DC to zero.

Run both tasks at all 32 seeds. Remove the mixer, Honeycomb, Hodge, DC projection and gain individually. Compare p=1 and linear-clock controls and report each removal. A dense equal-work shadow evaluates all three primary arms and checks the selected trace.

Require relative error E(x-U)/E(U)<=0.01 and <=0.8 times the best baseline, low-band retention in [0.90,1.01], high-band energy <=0.01 times Laplacian, and forbidden fraction <=1e-12. Require zero DC and common-mode preservation.

## Native execution contract

Use C++20 fixed arenas, binary64, frozen buffers, fixed-order accumulation and static OpenMP parallelism across independent cases. Compile without floating-point contraction or fast math. Retain exact integer or rational witnesses outside the timed kernels.

The independent Python verifier checks complete manifests, trace lengths, actual decisions, finite scalars, parity, repeatability and negative controls. The absolute numerical tolerance is 1e-12, with exact discrete comparisons. Three runs of each implementation must reproduce the same scientific payloads and binary traces.

Measure three equal-work batches, using three warmups, calibrated repetitions and eleven paired samples. Time reset, scanning, safety checks and in-memory trace writes. Keep fixture construction, disk I/O and trace formatting outside both timed intervals.

The specified screen requires at least 20x native speedup in every suite on the benchmark host. Report both parallel and serial results, working-set capacity, logical byte counts and measured copy and arithmetic reference rates. Hardware capacity estimates and manufactured-field quality establish the scope of this screen.
