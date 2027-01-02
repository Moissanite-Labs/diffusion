# Bridge Study Report: Householder / p-adic Livelock / Thermal-Gauge / Tweedie / CAR16

- **Mode & Scope:** CPU-ONLY, ZERO GPU, `WEIGHTS=0`, zero network I/O, pure standard library.
  All witnesses are exact arithmetic over `Q` (`Fraction`), `Q[i]` (Gaussian rationals), and
  `Q(sqrt(2))` — zero floats anywhere in the verifier.
- **Verifier:** `verify_householder_padic_thermalgauge_tweedie.py` (3-mode byte-identical
  stdout SHA-256 `fd4ec3ab6978365566d2db29ec3d0ade88f747dca5932e43fefd4dc8f43c9dab`,
  `0` bare `assert`s, `0` floats, `0` leaks, `6/6 PASS`, `6/6 TRAPS`).
- **Cross-references:** sibling open studies `Moissanite-Labs/diffusion#15` and
  `Moissanite-Labs/diffusion#16`; diffusion operators `Honeycomb`, `RMSNorm`, the `S^3`
  displacement flow, and the Tweedie/Woodbury resolvent in `verifiers/diffusion_thermal_bridge`.

## Stage A -> Stage B Structural Convergences

| Bridge / Trap | Stage A (diffusion operator) | Bare Coordinate-Free Operator (Stage B) & Exact Witness |
|---|---|---|
| **B1 / T1** | `Honeycomb` $H_{\mathbf{1}}(\beta) = I - \beta P_{\mathbf{1}}$, `RMSNorm` $P_{\mathbf{1}} = I - \frac{1}{n}\mathbf{1}\mathbf{1}^T$, scan-cycle livelock audit. | **Exact Projector Duality & $p$-adic Livelock Law:** $R_n = -H_{\mathbf{1}}(2) = 2P_{\mathbf{1}}-I_n$; composing $U_{n,k}=R_n S_{n,k}$ gives a $2\times 2$ block $M_{n,k}\in SL_2(\mathbb{Q})$ with $\operatorname{tr}(M_{n,k})=4k/n-2$. For $k=2, n>4$, $4k/n\in\{1,2,3\}$ uniquely selects $n=8$ ($M_{8,2}^3=I_2$, $U_{8,2}^6=I_8$). **T1:** Whenever $4k/n\notin\mathbb{Z}$, the Chebyshev recurrence $c_{m+1}=t c_m-c_{m-1}$ forces $v_p(c_m)=-m$ ($m=1..12$ on $(5,2)$ $p=5$ and $(6,1)$ $p=3$), proving **infinite aperiodic scan-cycle livelock** in 5 lines without trigonometry; relaxing $k=2\to 3$ yields $U_{12,3}^6=I_{12}$ (general $n=4k$ family). |
| **B2 / T2** | `S^3` displacement flow (`unitPoint z` $\in S^3\subset\mathbb{C}^2$) + silent readout kernels. | **Exact $SU(2)$ Tight Frame & Quotient Splitting (`64 = 55 + 9`):** Over $\mathbb{Q}[i]$ on two Pythagorean $S^1\times S^3$ probes, $T(r,z)T(r,z)^\dagger = 4 I_2$ and $\mathcal{O}_{r,z}(K(D))=(1-|r|^2\|z\|^2)\operatorname{low}(D)=0$ ($\operatorname{tr} K(D)=0$). Thermal $C_8(u=2) = \frac{20}{99}\frac{I_8}{4} - \frac{2}{99}K(I_3)$ hides `shift=-2/99` from local $2\times 2$ observation. **T2:** Off-$S^3$ scaling $z\mapsto 2z$ leaks exact `-3 * low(D)`; dropping the 3 symplectic `mate(z)` columns (5-column gauge) destroys both the tight-frame Gram and invisibility. |
| **B3 / T3** | `RMSNorm` radial scale normalization ($1/\sqrt{x^Tx/d+\varepsilon}$). | **Sqrt-Free Full-Affine Equivariant Projector & Odd-Split Law:** $\operatorname{chargeMatrix}_N(aC+dI)=\operatorname{chargeMatrix}_N(C)$ for ALL $a\ne 0$ (even $a<0$!) plus Householder orthogonal equivariance. On any $(p,q)$ binary split ($N=p+q$), $\operatorname{tr}(A^2)=Npq$, $\operatorname{tr}(A^3)=Npq(q-p)$, so `tr(A^2)==tr(A^3)` holds iff $q-p=1$ (`(1,2),(2,3),(3,4),(4,5),(5,6)`, demystifying $N=5$'s `30==30` $\operatorname{diag}(-2,-2,-2,3,3)$ fixed point). **T3:** Every balanced split $(p,p)$ (`1:1,2:2,3:3`) hits exact skewness-zero division-by-zero (`tr(A^3)=0`); `(1,3)` rescales by `1/2`. |
| **B4 / T4** | `verifiers/diffusion_thermal_bridge` Tweedie/Woodbury resolvent $R=(\Sigma+\lambda I)^{-1}\Sigma$. | **Unified Determinant Odds & Scale-Inversion Law:** Over $\mathbb{Q}(u)$ ($u=e^{\beta/2}$), $\frac{\det(I-C_8)}{\det C_8}=u^{36}$ and $\frac{\det(I-C_5)}{\det C_5}=u^{21}$ satisfy $(\text{odds}_8)^7=(\text{odds}_5)^{12}$ (exact `12/7` Fermi-Dirac log-odds); on non-diagonal $3\times 3$ SPD $\Sigma$, the diffusion Tweedie resolvent satisfies the identical law $\frac{\det(I-R)}{\det R}=\frac{\lambda^3}{\det\Sigma}=\det(\lambda\Sigma^{-1})=8/1377$. Double-time ratio $r=(q+1)^2/q$ recovers $q=e^{Ht}$ rationally via the exact square $c^2-1=((q-q^{-1})/2)^2$. **T4:** Perturbing one spare mode `5/2->7/2` breaks `12/7->38/21`; `r=7/2 < 4` hits unphysical discriminant `-7/16 < 0`. |
| **B5 / T5** | Independent parallel unmasking and factorized local-response Bell polytope. | **Live $16\times 16$ Jordan–Wigner CAR over $\mathbb{Q}(\sqrt{2})$:** On the Dirac-sea vacuum $\lvert 0_{p_1}1_{m_1}0_{p_2}1_{m_2}\rangle$ (bitmask 10), active ($1/2$) + outside ($1/2$) sectors yield exact $\langle\mathcal{B}_{\mathrm{CHSH}}\rangle = 1+\sqrt{2} = \frac{2+2\sqrt{2}}{2}$ — the **exact arithmetic midpoint** between classical Bell `2` and Tsirelson $2\sqrt{2}$! **T5:** Exhaustive 16-vertex LHV cap is `2`; the empty Fock state $\lvert 0000\rangle$ collapses CHSH to $(2,0)$. |
| **B6 / T6** | Offline synthesis and scope audit. | **Finite Pattern-Universality Scope Audit:** Brute-force finite-domain evaluation of $\operatorname{patterns}(S, 5)$ proves the trivial 1-point system $S_{\text{triv}}$ (0 axioms) generates the exact same `32/32` patterns & score `2` as $S_{\text{rich}}$, whereas $S_{\text{empty}}$ ($\mathrm{MU}=\text{False}$) collapses to `1` pattern & score `0`. Verdict: the B1-B5 theorems above are genuine exact-algebra results, while any uniqueness claim for a hardcoded model set is gated by the 1-bit $\mathrm{MU}$ existence witness — an honest scope boundary, not a universality theorem. |

## Concrete Actionable Synthesis

1. **For `Moissanite-Labs/diffusion`:** (a) adopt the $p$-adic trace livelock criterion
   ($4k/n\notin\mathbb{Z} \implies v_p(c_m)=-m$) as an exact classifier for
   Honeycomb/RMSNorm + mask scan-cycle non-termination; (b) add the cubic-over-quadratic
   sqrt-free affine normalization $(\operatorname{tr}A^2/\operatorname{tr}A^3)A$ as an
   RMSNorm alternative (guarded by $|\operatorname{tr} A^3| > 0$); (c) unify the
   `diffusion_thermal_bridge` Tweedie resolvent odds
   $\det(I-R)/\det R = \det(\lambda\Sigma^{-1})$ with the $S^3$ tight-frame silent-kernel
   leakage $(1-|r|^2\|z\|^2)\operatorname{low}(D)$.
2. **Generalizations proved here:** the explicit $n=4k$ general-$k$ finite-order family;
   the universal $(p,q)$ binary-split theorem explaining the `30==30` fixed point via
   $q-p=1$ and flagging the $p=q$ zero-skewness singularity; and the explicit finite
   $16\times 16$ Jordan–Wigner $\mathbb{Q}(\sqrt{2})$ witness certifying the exact
   classical-Tsirelson midpoint $\frac{2+2\sqrt{2}}{2}$.
