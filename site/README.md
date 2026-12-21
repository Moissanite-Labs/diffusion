# Site

`index.html` is a single self-contained page for the repository. Each section's figure diffuses into being as the reader scrolls, computed in the browser from the equation it illustrates:

| Section | Process |
|---|---|
| Hero | Gaussian forward process run backwards, `x_t = α_t x_0 + σ_t ε` |
| Scan cycle | Masked decoding through deadband hysteresis latches (Theorems 1 and 2) |
| Hyperviscosity | Gaussian posterior mean with gain `1/(1 + ν k^{2p})`, p = 1 and 2 |
| Reynolds–Orr | Euler steps of the raw and shifted generators, h = 1/4 |
| Helmholtz–Hodge | FFT Leray projection of a particle flow |
| Honeycomb | `D = I − β(I − v̂v̂ᵀ)` applied to streaklines |
| Ordering | Sequential against joint KKT projection |
| Silicon Mirror | Damped Jacobi scans of `Δu = Δu*`, exact per Fourier mode |
| Stage 1 | Successive approximation, most significant bit first |
| Stage 2 | Flow-matching conditional paths, linear against minimum-jerk clocks |

Scroll progress passes through the paper's minimum-jerk clock `s(t) = 10t³ − 15t⁴ + 6t⁵`. With reduced motion every figure is drawn in its final state.

Open `index.html` directly, or serve the folder with any static host such as GitHub Pages. Fonts and KaTeX load from public CDNs.
