# Exact Algebraic Bedrock Identities

Nine exact identities and tight inequalities that serve as the mathematical foundation for the masked-diffusion LLM quantization and sampling work. Each is stated precisely, with the conditions under which it holds. Open boundaries follow.

## 1. RMSNorm Jacobian Split

For RMSNorm with epsilon stabilizer, define rho^2 = epsilon + ||x||^2/d. The Jacobian at x is:

J_x = rho^(-1) * (I - x x^T / (d rho^2))

Eigenvalues: 1/rho with multiplicity d-1 (tangent directions v perpendicular to x), and epsilon/rho^3 with multiplicity 1 (radial direction x). The ratio epsilon/rho^2 = epsilon/(epsilon + ||x||^2/d) vanishes as ||x|| grows, so the radial component is divided out asymptotically. This is an exact eigenstructure, not an approximation.

## 2. Chord Shrinkage

For unit vectors u, v at angle theta:

||(u + v)/2||^2 = (1 + cos theta)/2 = cos^2(theta/2)

The Jensen gap from averaging in Euclidean coordinates is sin^2(theta/2), approximately theta^2/4 for small angles. This gap is observable whenever EMA or SWA averages parameters or activations in Euclidean coordinates. Under RMSNorm the radial component is divided out, so chord shrinkage becomes visible only through direction change of the mean, not magnitude.

## 3. KKT Cauchy-Schwarz Allocation

The optimization problem:

minimize sum_i a_i / x_i  subject to  sum_i c_i x_i <= K

has the exact solution x_i* proportional to sqrt(a_i / c_i), with minimum value (sum_i sqrt(a_i c_i))^2 / K. This is exact by Cauchy-Schwarz. It governs optimal budget allocation when cost is linear in allocation and benefit is inversely proportional.

## 4. Suffix Telescoping Bound

For a step-size sequence eta_t and suffix sums S_t = sum_{j=t}^{tau} eta_j:

E[L(w_tau)] <= L_* + D^2/(2 S_1) + G^2 * [sum_{t<tau} eta_t^2/S_{t+1} + eta_tau] / 2

The identity is exact via the telescoping relation eta_k/(S_k S_{k+1}) = 1/S_{k+1} - 1/S_k. This bounds the expected suboptimality after tau steps of stochastic optimization with decaying step sizes.

## 5. PC-WSC Spectral Shift

For a symmetric positive semidefinite matrix H and ridge parameter a > 0, the regularized inverse (H + aI)^(-1) shares eigenvectors with H, with eigenvalues shifted from h_i to (h_i + a)^(-1). This is an exact spectral shift. The inverse-Cholesky GPTQ variant uses the Cholesky factor of (H + aI)^(-1) to propagate quantization error through the Hessian-weighted metric.

## 6. Orthogonal Invariance

For any orthogonal matrix H: ||Hx|| = ||x|| exactly. The expected quantization error satisfies:

E||Q(Hx) - Hx||^2 = E||H^T Q(Hx) - x||^2

Orthogonal transforms redistribute quantization error at fixed total energy but do not change its magnitude in the full-precision domain. The error change comes entirely from how the quantizer Q interacts with the rotated basis, not from the rotation itself.

## 7. Homogeneous Gauge Transport

For a function f homogeneous of degree m in its input (f(cx) = c^m f(x)), the parameter transformation:

(a, b_in, b_out) -> (c*a, c*b_in, c^(-m)*b_out)

preserves the function exactly. This is a gauge symmetry: the function is invariant while the parameterization changes. It holds exactly for homogeneous activations (ReLU, leaky ReLU without bias) and breaks exactly for non-homogeneous ones (biased SwiGLU, GELU).

## 8. Absorbing Monotonicity

For a pure absorbing masked-diffusion sampler where the kernel q_t(a|x_i) = (1-t)*delta_{x_i}(a) + t*delta_M(a), once position i is unmasked it enters the conditioning set permanently. The probability of revocation at any step k is exactly zero. This is a kernel support property, not a tuning success.

Uniform-state models with kernel q_t(a|x_i) = (1-t)*delta_{x_i}(a) + t/V permit resampling to any token and do not have this constraint.

## 9. Factorized Entropy Total-Correlation Gap

For any joint distribution over variables X_{1:L}:

H(X_{1:L}) <= sum_i H(X_i)

with equality if and only if the variables are independent. The gap sum_i H(X_i) - H(X_{1:L}) is the total correlation (multi-information). For margin-latching samplers that commit argmax tokens, each conditional entropy H(X_i) is driven toward zero, so the joint entropy drops at least as fast. The per-site bound E[-log max pi] <= H(pi) is exact, since H(pi) >= -log max pi for any distribution pi.

## Open Boundaries

1. Tightness of the minimax spherical quantization bound for Hadamard-128. No theorem proves that Hadamard-128 rotation achieves strictly lower minimax spherical error than the identity basis for all weight distributions. The H128 reversal (see NEGATIVE_RESULTS.md) is empirical evidence against the universal claim.

2. Transfer of training-time readout gains to inference-time logit smoothing. Gains observed from Eigen-SWA during training do not establish inference-time gains, because the conditioning event changes at every decode step.

3. Exact imprint-vs-intrinsic boundary for projective finite-precision maps. The quotient S^(d-1) = (R^d \\ {0}) / R_{>0} is an exact symmetry when a normalization layer, constrained optimizer, or spherical codebook exists. Whether it is intrinsic to finite-precision projective maps (where error is relative: d_P(u,v) = min_{c>0} ||u - cv||/||u||) remains an open question.

4. Context-reset EMA. Whether resetting logit-EMA on context/time hash change eliminates the NLL regression while preserving flip reduction is a falsifiable prediction, not an established result.

5. Joint-commit diversity rescue. Whether adding a joint verifier (code parse, factual key, repetition penalty) to margin-latching recovers diversity at matched speed is untested at scale.
