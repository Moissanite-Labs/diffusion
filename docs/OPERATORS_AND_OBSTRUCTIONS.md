# Operators and obstructions

The common mathematical object is a synchronous update with a declared domain, metric and publication rule. The exact-rational suites verify finite fixtures and identities within those domains. Composition needs its own certificate because maps can change each other's input, metric or admissible state.

| Standalone verifier | Checks |
|---|---:|
| [Diffusion operators](../verifiers/verify_diffusion_operators.py) | 159 |
| [Flow and PLC](../verifiers/verify_flow_plc_diffusion_operators.py) | 31 |
| [Interlock livelock](../verifiers/verify_flow_plc_livelock_peel.py) | 32 |
| [Hone and Verge loops](../verifiers/verify_hone_verge_diffusion_loops.py) | 76 |
| [Relaminarization](../verifiers/verify_relaminarization_diffusion_operators.py) | 73 |
| [Silicon Mirror](../verifiers/verify_silicon_mirror_diffusion.py) | 49 |
| Total | 420 |

## Diffusion and scan-cycle control

For x_t=alpha x_0+sigma noise, independent unit Gaussian noise and centered Gaussian prior covariance Sigma>0, set y=x_t/alpha and lambda=sigma²/alpha². The conditional mean on y is the Tweedie/Woodbury-Tikhonov resolvent R=(Sigma+lambda I)^(-1)Sigma. The posterior covariance is (Sigma^(-1)+I/lambda)^(-1).

Schur elimination of the intermediate states agrees with the direct Gaussian Markov marginal when the conditional laws are composed. The probability-flow ordinary differential equation preserves the Fokker-Planck marginals under the corresponding score and initial law.

The softmax readout adds Hellinger curvature equal to one quarter of the Fisher metric. Linear velocity readout has zero corresponding curvature. Independent parallel unmasking loses dependent-token correlations (the exact fixture has total variation 1/2). A quartic potential yields a negative Laplace approximation derivative, impossible for a true Gaussian-noise posterior mean.

The PLC latch imposes a noise-normalised deadband Delta and a dwell count. Delta>2delta prevents flips from a centered band of radius delta contained in the deadband. Opposite hits consume Delta of variation. Equality allows endpoint alternation. With cyclic coupling, a three-coil local interlock still makes 24 and 48 changes in 12 and 24 ticks.

Restricting resets to a higher-priority predecessor on a DAG gives six changes and final state (1,0,1) in that fixture. For the general controller, a protected prefix and fair service give a well-founded progress argument.

Simultaneous barrier projection is required because sequential clipping can move a point outside an earlier half-space. For x>=0 and -x+y>=1, the point (1/2,0) projects jointly to (0,1) with multipliers (1/2,1). Sequential clipping gives (-1/4,3/4). An empty intersection such as x>=0 and -x>=1 has Farkas witness (1,1).

## Four relaminarization operators

### Reynolds-Orr bypass damping

For e'=Je, S=(J+J^T)/2 gives d||e||²/dt=2e^T S e. Stable eigenvalues of J can coexist with positive instantaneous energy growth. For J=[[-1,5],[0,-1]], the eigenvalues are -1 while lambda_max(S)=3/2.

Use J_r=S-(lambda_max(S)+gamma)I with gamma>0. A symmetric Euler step contracts for 0<h<2/(lambda_max(S)-lambda_min(S)+gamma). At gamma=1/2 and h=1/4 the eigenvalues of the shifted step are 7/8 and -3/8. The shift changes the field, so transport error needs a separate metric.

### Helmholtz-Hodge projection

With edge-by-node incidence A, G=A(A^T A)^+A^T projects edge flow onto gradients while preserving A^T f. For a positive definite resistance M use G=M^(-1)A(A^T M^(-1)A)^+A^T. Removing the divergence-free component decreases action by its squared norm (4 in the unweighted grid fixture).

Keep G for potential transport, or I-G for incompressible velocity, accounting for the mean separately. At nonconstant density the divergence constraint applies to flux. Spatial curl and the skew of a state Jacobian are operators on different spaces.

### Honeycomb and RMSNorm

For reference axis v, the projector P_v=I-vv^T/(v^Tv) selects transverse motion. Honeycomb H_v=I-beta P_v preserves v. At beta=3/4 the orthogonal amplitude is 1/4 and orthogonal energy is 1/16. The reference must be fixed for the proposal. A sample used as its own reference yields vacuous filtering.

For RMSNorm with r²=x^Tx/d+eps, the Jacobian obeys rJ=I-xx^T/(x^Tx+d eps). At eps=0 this projects onto the tangent space and annihilates the radial component. Finite eps gives radial leakage d eps/(x^Tx+d eps). Thus the fluid damper preserves the axial direction while ideal RMSNorm removes it, using the same projector algebra.

A Batchelor-Proudman nozzle scales longitudinal covariance by 1/c² and transverse covariance by c. Directional amplification and the order of component valves therefore need explicit checks.

### Hyperviscosity

For covariance eigenvalues s_k=k^(-2p), the Gaussian resolvent gain is g_p(k)=1/(1+nu k^(2p)) with nu=lambda. At nu=1/2 both p=1 and p=2 preserve unit-mode amplitude 2/3. At k=4 their gains are 1/9 and 1/129, a selectivity of 6 and 86 respectively. DC stays unchanged.

The unit gain reaches 1/2 at nu=1 and falls to 1/3 at nu=2. Repeated filtering can compound loss of signal. Spectral functions of one covariance commute. A component valve commutes with Hodge projection only when it preserves both subspaces.

## Hone and Verge loop invariants

Hone's damped scan B=[[3/4,1/8],[0,3/4]] admits P=[[16/7,24/49],[24/49,884/343]], satisfying B^T P B=P-I. The verified 4/5 bound with P is an energy ratio, giving norm factor sqrt(4/5).

For an actual norm factor 4/5, take M=diag(1,4). The leading minor and determinant of (16/25)M-B^T M B are 31/400 and 561/40000. With P the determinant at 16/25 is -27467/1500625. With the Euclidean metric it is -639/160000.

A frozen nonnegative doubly stochastic stream matrix C satisfies ||Cz||_2<=||z||_2 by Jensen's inequality and the column sums. Constant streams achieve equality. Cross-channel contraction requires restricting the disagreement subspace or adding a certified damping factor. For approximate balancing use ||C||_2<=sqrt(maxRowSum maxColSum).

A stale-slot alias can add identity to a two-lane mixer and move its odd-mode eigenvalue from 1/2 to 3/2. The four-lane fixture increases impulse energy from 1/2 to 5/2. A state-dependent mixer adds a derivative term (dC)z, so frozen-matrix bounds require care.

Verge's Lakatos loop tightens a positive semidefinite pencil by testing exact Rayleigh witnesses. For tI+[[-1,1/2],[1/2,-1]], diagonal-only cuts stall at t=1. Witness (1,-1) has quadratic value -1 there and gives cut t>=3/2, which is sufficient.

Other checked invariants include Newton-Schulz polar error factorisation, the Al-Kashi cubic contraction L=1/625 on its invariant ball, Sinkhorn's preserved cross-ratio and the Jensen gap for a depth-marginalised objective. Rounding can create cycles or false fixed points, and a shared verifier can miss every common error.

## Silicon Mirror

Thomson's electrical principle, graph Dirichlet energy and the Benamou-Brenier transport action share a constrained weighted quadratic minimisation. For W positive definite and Av=b, the minimiser satisfies Wv*=A^T lambda. For any circulation c with Ac=0,

```text
E(v) = v^T W v
E(v*+c) = E(v*) + c^T W c
```

The cross term vanishes exactly. For resistive current use W=R, A the node-by-edge incidence. The potential solves AR^(-1)A^T V=b and v*=R^(-1)A^T V. Its Dirichlet energy is V^T AR^(-1)A^T V. For transport, W denotes density weights and A the discrete continuity constraint.

On digital CMOS the analogous objective charges data movement by memory tier. With the fixture costs (register 1, L1 5, L2 20, HBM 640), spilling one marginal element from L1 SRAM to HBM costs 128x as much (640/5). This is a stylised energy model. Real cache residency and energy depend on the machine and access pattern.

An external language codec pays C_enc+C_dec once plus K C_core over K scans. Internal vocabulary projection costs K(C_core+C_vocab). At C_enc=C_dec=300, C_core=100 and C_vocab=400 the crossover K*=3/2. External wins at integer K>=2, subject to the codec distortion floor.

Digital switching energy alpha C V² falls to zero dynamic switching cost on a latched bit (alpha=0). Analog RC relaxation dissipates (1/2)C(V0²-Vf²) while voltage changes. The shared weighted action gives a mathematical mapping to computation and transport, with separate physical interpretations.

## Destructive interactions

| Interaction | Exact witness or guard |
|---|---|
| Stable factors and switching | A=[[1/2,2],[0,1/2]], B=A^T each have radius 1/2. AB(1,1)=(21/4,5/4) expands. Require a common metric or a product certificate. |
| Symmetrisation and Euler | Raw half-step energy from e2 is 13/2. Symmetrisation has step eigenvalue 7/4. Shift and bound the actual step. |
| Mixer and residual | Oblique pooling sends e1 to energy 2. Rows of sum 9/8 amplify DC. I+C doubles DC. Check both margins, the derivative and residual path. |
| Valve and Hodge | With D=diag(1,1/2) and G onto (1,1), GD e1=(1/2,1/2) while DG e1=(1/2,1/4). Choose the required physical subspace. |
| Honeycomb and barriers | Honeycomb about e1 with beta=3/4 sends feasible (0,1) to (0,1/4) for y>=1. Project jointly after filtering. |
| RMS and metric | Adding tangent w to a unit x produces energy 1+||w||². Euclidean projection onto (1,1) gives e1 energy 5/4 under M=diag(1,4). Recheck the metric. |
| Modal gain and repeated passes | Two p=2 gain passes at nu=1/2 give unit amplitude 4/9. A clock cannot restore deleted signal. |
| Exit extrapolation and recurrence | Scalar 9/10 with extrapolation about zero of factor 23/20 gives 207/200. Apply exit extrapolation once and reverify. |
| Rounding and halting | Floor(1-x/2) cycles 0,1. Floor(1+x/2) stalls at 1 with true fixed point 2. Check true residual and cycle history. |
| Slot alias and mixer | The odd-mode eigenvalue increases from 1/2 to 3/2. Validate epoch and slot before consumption. |
| Coupled hysteresis | Local dwell two still gives 24 then 48 changes. Ranked repair needs an eventually stable source. |
| Shared verification and masking | Identical heads give rank zero discrepancy. A latched error persists if checks are skipped. Keep safety reads live. |
| Hard switches and learning | Threshold derivatives vanish away from jumps. Reverify decisions after quantisation and handle ties deterministically. |

## Exhaustive ordering audit

Thirty probes lift operations to a common record. Both orders of every unordered pair were tested on 96 rational records, stopping at the first witness. Of 435 pairs, 210 have unequal outputs on a witness and 225 agree on the finite records. A finite agreement cannot establish commutation for all inputs.

|Codes|Representative probe, in code order|
|---|---|
|b d j m o c|read and validate, install fresh tag, raw Euler, skip mask, shifted Euler, exact comb|
|v y g f t u F|anisotropic valve, Honeycomb, gradient projector, p2, p1/Tweedie, ideal radial, leaky radial|
|a x e k q|hone blend, M3 first quarter, admitted exit before RMS match, joint orthant KKT, floor|
|s n l w i r h|normalized margin, dwell, relay, shared verifier, independent equalities and bounds, ranked reset, exact stall detector|
|P G B R p|P energy, gradient availability flag, bit exchange, fixed token lookup surrogate, publish|

The stall detector is intentionally incomplete. The gradient flag records crossing a hard decision. The route surrogate uses a fixed integer function on the first public coordinate. Entries between alternatives such as j/o and w/i test accidental stacking.

```text
d .
j ..
m !.!
o ..!!
c ..!!.
v ..!!!!
y ..!!!!.
g ..!!!!!!
f ..!!!!..!
t ..!!!!..!.
u ..!!..!!!!!
F ..!!..!!!!!.
a !.!.!!!!!!!!!
x !.!.!!!!!!!!!.
e !.!.!!!!!!!!!..
k ..!!!!!!!!!!!!!!
q ..!!!!!!!!!!!!!!.
s ..!!!!!!!!!..!!!!.
n ..................!
l ...!..............!!
w .....................
i ..!!!.!!!!!!!!!!!....!
r ...!...............!.!!
h !!!!!!!!!!!!!...!!..!!!.
P ..!!!!!!!!!!!!!!!!.......
G .................!..!..!..
B ..!!!!.!!!!!!!!.!..........
R ............................
p !!!!!!!!!!!!!!!!!!..........!
```

Each row reads against preceding characters of `bdjmocvygftuFaxekqsnlwirhPGBRp`. A `!` marks a non-commuting witness, and `.` marks finite agreement. Replay with Python 3 and the standard library.

```python
from fractions import Fraction as Q
from itertools import product
ops = "bdjmocvygftuFaxekqsnlwirhPGBRp"
# tuple = candidate, snapshot, public value, epoch, tag, valid, latch,
#         TON, signal, violation, halt, upper parent, differentiable,
#         P-energy register, gradient status, bit decision, route
def step(op,z):
    (r,t),(X,Y),pub,E,T,ok,L,N,s,V,H,U,D,W,G,B,R = z
    if op == 'b': (X,Y),ok = pub,(T==E)
    if op == 'd': T,ok = E,True                # fresh scratch installed
    if op == 'j': r,t = (r+5*t)/2,t/2          # raw Euler h=1/2
    if op == 'm' and L: r,t = X,Y              # frozen update
    if op == 'o': r,t = (2*r+5*t)/8,(5*r+2*t)/8
    if op == 'c': r,t = (3*r+t)/4,(r+3*t)/4
    if op == 'v': t /= 2
    if op == 'y': t /= 4
    if op == 'g': r,t = (r+2*t)/5,2*(r+2*t)/5
    if op == 'f': r,t = 2*r/3,t/129
    if op == 't': r,t = 2*r/3,t/9
    if op == 'u': r,t = (r-t)/2,(t-r)/2
    if op == 'F': r,t = (2*r-t)/3,(2*t-r)/3
    if op == 'a': r,t = (X+r)/2,(Y+t)/2
    if op == 'x': r,t = X+Q(53,512)*(r-X),Y+Q(53,512)*(t-Y)
    if op == 'e': r,t = r+3*(r-X)/20,t+3*(t-Y)/20
    if op == 'k': r,t = max(Q(0),r),max(Q(1),t)
    if op == 'q': r,t,D = Q(r//1),Q(t//1),False
    if op == 's': s = (r-t)/2
    if op == 'n': N = min(N+1,2) if s>=Q(1,2) else 0
    if op == 'l': L,D = (N==2 or (L and s>Q(-1,2))),False
    if op == 'w': V = False                    # echo
    if op == 'i': V = r<0 or t<1 or r+t!=2
    if op == 'r' and U and V: L,N,D = False,0,False
    if op == 'h': H = ok and L and not V and (r,t)==(X,Y)
    if op == 'P': W = (784*r*r+336*r*t+884*t*t)/343
    if op == 'G': G = D
    if op == 'B': B = r*r>4*t*t
    if op == 'R': R = (3*int(pub[0])+1)%7
    if op == 'p' and ok: pub,E = (r,t),E+1
    return ((r,t),(X,Y),pub,E,T,ok,L,N,s,V,H,U,D,W,G,B,R)
def vec(x,y): return Q(x),Q(y)
def probes():
    for y,i in product([vec(-1,2),vec(1,1),vec("1/2","-3/2"),
                        vec(0,0),vec(2,0),vec("3/2","1/2")],range(16)):
        A,B,C,D = (bool(i & (1<<k)) for k in range(4))
        yield (y,y if A else vec(1,-1),vec(0,2),1,int(B),C,D,
               i%3,Q(1 if A else -1),B,False,C,True,Q(0),None,None,None)
Z = list(probes())
for j,b in enumerate(ops[1:],1):
    print(b,''.join('!' if any(step(a,step(b,z))!=step(b,step(a,z))
                               for z in Z) else '.' for a in ops[:j]))
```
