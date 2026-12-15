# Mathematical Formalization: SHRF & SHRF-Omega

This document specifies the exact mathematical formulation of both sequence-memory families in this repository:

- **Part I (Sections 1–6):** Classic **SHRF** (*Shrinkage Heap Regression Forest*, `SHRFLayer`) — causal online ridge-regression trees with random-feature residual sketches, hierarchical empirical-Bayes shrinkage, and SQLite cold-tape consolidation.
- **Part II (Sections 7–10):** **SHRF-Omega** (`SHRFDeltaLayer`, presets `omega`, `omega_v2`, `omega_v3`, and `hybrid_v3`) — dual-mode semantic and key-routed associative Householder Delta-Rule memory, exact zero-decay-safe chunkwise WY parallelization, per-stream salted randomized routing motivated by dynamic dictionary lower bounds (Yingchareonthawornchai & Zuzic, 2026), and end-to-end packed document isolation (`reset_mask`).

---

## Part I: Classic SHRF (`SHRFLayer`)

### 1. Decoder Interface and Causal Binding

For input hidden state $`\mathbf{x}_t \in \mathbb{R}^d`$, each tree $`e \in \{1, \dots, E\}`$ computes projected key $`\mathbf{z}_{t,e} = \tanh(W_e \mathbf{x}_t) \in \mathbb{R}^r`$. The read key is $`\mathbf{z}_{t,e}`$. With default successor binding (`write_lag = 1`), the write key is $`\mathbf{z}_{t-1,e}`$ and the write value is $`\mathbf{v}_t = W_v \mathbf{x}_t \in \mathbb{R}^q`$; at sequence start ($`t = 0`$), the first write has mass zero. With `write_lag = 0`, the write key is $`\mathbf{z}_{t,e}`$.

A learned write gate $`g_t = \sigma(\mathbf{w}_g^\top \mathbf{x}_t + b_g)^p`$ ($`p = \texttt{gate\_power} \in [1, 16]`$), optionally multiplied by a caller-provided weight in $`[0, 1]`$, controls write mass. Read $`t`$ uses strictly prior writes $`s < t`$, ensuring next-token language modeling cannot leak the current target into memory. The layer output is $`W_o`$ applied to the arithmetic mean of the $`E`$ tree predictions.

See [REVISION.md](REVISION.md) for the optional projected key history, local FIR value path, and memory output gate.

### 2. Heap Geometry and Beam Routing

Each tree is a fixed 1-indexed binary heap of depth $`D`$ with $`2^{D+1}`$ slots (including sentinel $`0`$). Internal split $`u`$ has unit-initialized direction $`\mathbf{a}_u \in \mathbb{R}^r`$ and threshold $`b_u \in \mathbb{R}`$ (both trainable). For input $`\mathbf{z}`$, the right-branch probability is:

```math
p_u(\mathbf{z}) = \sigma\!\left(\frac{\mathbf{a}_u^\top \mathbf{z} - b_u}{\tau}\right)
```

Starting from root mass $`1`$, each retained node spawns children with masses $`\pi_{\text{parent}}(1 - p_u)`$ and $`\pi_{\text{parent}} p_u`$. At each depth, the $`B`$ highest-mass nodes per tree are retained using a left-first stable tie-break. Original masses are preserved without renormalization, so pruned mass is absorbed at its deepest retained ancestor. The same traversal serves reads and writes; gradients flow through retained sigmoid probabilities.

The routing balance auxiliary loss averages branch probabilities per visited node before penalizing squared deviations from $`\tfrac{1}{2}`$, weighted by detached visit mass. Optional offline split calibration aligns $`\mathbf{a}_u`$ toward the leading residual-weighted key covariance eigenvector $`H_u = \sum_i w_i \|\mathbf{v}_i - f_u(\mathbf{z}_i)\|_2^2 (\mathbf{z}_i - \boldsymbol{\mu}_u)(\mathbf{z}_i - \boldsymbol{\mu}_u)^\top`$ and sets $`b_u`$ to the weighted median score level-by-level.

### 3. Additive Moment Updates and Affine Ridge Read

Each node stores scalar mass $`n`$, key sum $`A \in \mathbb{R}^r`$, value sum $`\mathbf{b} \in \mathbb{R}^q`$, uncentered Gram matrix $`G \in \mathbb{R}^{r \times r}`$, cross moment $`C \in \mathbb{R}^{r \times q}`$, and squared value norm sum $`F \in \mathbb{R}`$. In PyTorch, stored coordinates are shifted by first-token origins $`\mathbf{k} = \mathbf{z} - \mathbf{z}_0`$, $`\mathbf{y} = \mathbf{v} - \mathbf{v}_0`$ (Rust uses the value origin and FP64 accumulators). For retained write node $`u`$ with effective weight $`w = g_t \pi_u`$:

```math
(n, A, \mathbf{b}, G, C, F) \leftarrow (n, A, \mathbf{b}, G, C, F) + w\,(1, \mathbf{k}, \mathbf{y}, \mathbf{k}\mathbf{k}^\top, \mathbf{k}\mathbf{y}^\top, \mathbf{y}^\top \mathbf{y})
```

With means $`\boldsymbol{\mu} = A/n`$, $`\boldsymbol{\nu} = \mathbf{b}/n`$ and centered moments $`S = G - A A^\top / n`$, $`U = C - A\mathbf{b}^\top / n`$, $`V = F - \mathbf{b}^\top \mathbf{b}/n`$, the ridge regression fit (computed in FP64) is:

```math
M = (S + \rho I)^{-1} U, \qquad f_u(\mathbf{k}) = \mathbf{v}_0 + \boldsymbol{\nu} + (\mathbf{k} - \boldsymbol{\mu})^\top M
```

with residual variance estimate $`\hat{\sigma}_u^2 = \max(0, V - \mathrm{tr}(M^\top U) - \rho \|M\|_F^2) / (n q)`$. Empty nodes return zero. See [HARDENING.md](HARDENING.md) for numerical conditioning limits.

### 4. Nonlinear Residual Sketch and Empirical-Bayes Shrinkage

Retained leaves may maintain additive random Fourier feature moments for $`\phi_j(\mathbf{z}) = \sqrt{2/m}\cos(\boldsymbol{\omega}_j^\top \mathbf{z} + \beta_j)`$ ($`\boldsymbol{\omega}_j`$ Gaussian, $`\beta_j \sim \mathcal{U}[0, 2\pi)`$). Storing $`\sum w \boldsymbol{\phi}`$, $`\sum w \mathbf{z}\boldsymbol{\phi}^\top`$, $`\sum w \boldsymbol{\phi}\boldsymbol{\phi}^\top`$, and $`\sum w \boldsymbol{\phi}\mathbf{v}^\top`$ yields the Schur-complement nonlinear correction over $`A_0 = S + \rho I`$, $`J = \sum w(\mathbf{z}-\boldsymbol{\mu})(\boldsymbol{\phi}-\boldsymbol{\mu}_\phi)^\top`$, $`K = \sum w(\boldsymbol{\phi}-\boldsymbol{\mu}_\phi)(\boldsymbol{\phi}-\boldsymbol{\mu}_\phi)^\top`$, $`U_\phi = \sum w(\boldsymbol{\phi}-\boldsymbol{\mu}_\phi)(\mathbf{v}-\boldsymbol{\nu})^\top`$:

```math
H = (K + \rho_\phi I - J^\top A_0^{-1} J)^{-1}(U_\phi - J^\top M), \qquad c_u(\mathbf{z}) = \bigl[\boldsymbol{\phi}(\mathbf{z}) - \boldsymbol{\mu}_\phi - J^\top A_0^{-1}(\mathbf{z} - \boldsymbol{\mu})\bigr]^\top H
```

Hierarchical empirical-Bayes shrinkage combines parent prediction $`P_p`$ and child prediction $`f_u + c_u`$ ($`c_u = 0`$ at internal nodes) via:

```math
s^2 = \frac{\|\boldsymbol{\nu}_u - \boldsymbol{\nu}_p\|_2^2}{q} + 10^{-3} \hat{\sigma}_p^2 + 10^{-5}, \qquad \kappa = \mathrm{clip}\!\left(\frac{\hat{\sigma}_u^2}{s^2},\, \kappa_{\min},\, \kappa_{\max}\right), \qquad \lambda = \frac{n}{n + \kappa}
```

```math
P_u = P_p + \lambda (f_u + c_u - P_p), \qquad \hat{\mathbf{y}}_e = P_{\text{root}} + \sum_{\text{retained non-root } u} \pi_u \bigl(P_u - P_{\text{parent}(u)}\bigr)
```

The telescoping sum equals the expected prediction over retained prefixes, including mass pruned out of the beam. Note that $`\kappa`$ is a local empirical-Bayes heuristic over correlated nested samples rather than a calibrated Bayesian posterior.

### 5. Parallel Training, Decode, and Cold-Tape Consolidation

For parallel training, read and write events are sorted by `(batch, tree, node, time, kind)` with `READ` ordered before `WRITE` at equal time, and an exclusive segmented sum yields exact causal prefixes. Single-token decode bypasses sorting and directly gathers/scatters visited nodes. Optional consolidation ranks leaves by decayed affine residual sum of squares within a fixed sketch budget and replays newly admitted leaves from the indexed SQLite `IDTape` archive.

### 6. Classic SHRF Complexity and Capacity Limits

Per-token active nodes per tree are $`H = 1 + \sum_{j=1}^{D} \min(B, 2^j)`$. For a fixed allocated heap, recurrent per-token compute is $`O(1)`$ with respect to elapsed sequence length $`T`$; choosing $`D = \Theta(\log T_{\max})`$ visits $`O(\log T_{\max})`$ nodes per token while heap storage grows as $`\Theta(T_{\max})`$. Detailed FLOP and memory expressions are provided in [COMPLEXITY.md](COMPLEXITY.md). Fixed-capacity linear/RFF regression cannot store an unbounded number of arbitrary independent key-value bindings without interference.

---

## Part II: SHRF-Omega (`SHRFDeltaLayer`, Omega-v2 / Omega-v3)

To overcome the small-matrix FP64 Cholesky bottleneck and non-overwriting additive moment limitations of Classic SHRF, **SHRF-Omega** (`shrf/delta.py`, `shrf/_cuda_ops.py`) replaces per-node ridge regression with a dual-mode **Householder Delta-Rule** recurrent memory organized into:

1. **$`H_s`$ Semantic KDA Heads** (`sem_heads`): continuous multi-timescale channel-gated Delta-Rule memory for local/global language modeling, syntactic state tracking, and contextual compression.
2. **$`H_a`$ Routed Associative Head Groups $`\times J`$ Slots** (`assoc_heads * assoc_slots`): sparse top-$`k`$ key-routed persistent Delta-Rule memory banks specialized for long-range associative recall and exact key-value overwriting.

Each head/slot maintains a fixed-size matrix state $`S_t^{(h)} \in \mathbb{R}^{r \times q}`$ stored in FP32 (or FP64 when explicitly requested), giving exact $`O(1)`$ recurrent state per token:

```math
\text{State}_{\text{Omega}}(B) = B \Bigl[\bigl(H_s + H_a J\bigr) r q + H_a r\Bigr] \cdot b_{\text{acc}} + B \cdot 2 H_s r (k_{\text{conv}} - 1) \cdot b_{\text{wt}} + 8B \text{ bytes}
```

where $`b_{\text{acc}} \in \{4, 8\}`$ is accumulator byte width and $`k_{\text{conv}} = \texttt{short\_conv\_size}`$ (default $`4`$).

---

### 7. Householder Delta-Rule Recurrence (`Omega-v3`)

#### 7.1 Input Projections, Short Depthwise Conv, Normalization, and RoPE

Given hidden input $`\mathbf{x}_t \in \mathbb{R}^{d}`$, a single fused projection computes raw semantic and associative queries, keys, values, decays, write-gate logits, and optional output-gate logits. When `use_short_conv = True` (default in `omega_v2` and `omega_v3`), raw semantic queries and keys pass through a causal depthwise 1D convolution of kernel width $`k_{\text{conv}} = 4`$ followed by SiLU:

```math
[\tilde{\mathbf{q}}_t^{\text{sem}},\, \tilde{\mathbf{k}}_t^{\text{sem}}] = \mathrm{SiLU}\!\left(\mathrm{Conv1d}_{\text{dw}}\bigl([\mathbf{q}^{\text{sem}},\, \mathbf{k}^{\text{sem}}]_{t-k_{\text{conv}}+1:t}\bigr)\right)
```

All keys and queries are $`\ell_2`$-normalized per head ($`\varepsilon = 10^{-6}`$) to bound the spectral norm of rank-1 Delta updates:

```math
\mathbf{q}_t^{(h)} = \frac{\tilde{\mathbf{q}}_t^{(h)}}{\|\tilde{\mathbf{q}}_t^{(h)}\|_2 + \varepsilon}, \qquad \mathbf{k}_t^{(h)} = \frac{\tilde{\mathbf{k}}_t^{(h)}}{\|\tilde{\mathbf{k}}_t^{(h)}\|_2 + \varepsilon}
```

When `use_rope = True`, Rotary Position Embeddings (`layout = "half"`) are applied to semantic $`(\mathbf{q}_t^{\text{sem}}, \mathbf{k}_t^{\text{sem}})`$ at stream position $`p_t = \text{count}_t`$, preserving unit norm ($`\|R(p_t)\mathbf{k}\|_2 = \|\mathbf{k}\|_2 = 1`$). Associative keys and queries share a common projection manifold with a zero-initialized query offset:

```math
\mathbf{k}_t^{\text{assoc}} = \mathrm{norm}(W_{ak} \mathbf{x}_t), \qquad \mathbf{q}_t^{\text{assoc}} = \mathrm{norm}\bigl(W_{ak} \mathbf{x}_t + W_{aq,\Delta} \mathbf{x}_t\bigr)
```

Channel-wise multi-timescale forgetting gates are initialized across a linear log-odds span `decay_bias_range` (default `(-2.0, 5.5)` in `omega_v2`/`omega_v3`):

```math
\boldsymbol{\alpha}_t^{(h)} = \sigma\bigl(W_{\alpha}^{(h)} \mathbf{x}_t + \mathbf{b}_{\alpha}^{(h)}\bigr) \in (0, 1)^r
```

#### 7.2 Householder-Generalized Delta Update ($`\beta_t \in (0, 2]`$)

Let $`s_\beta = \texttt{beta\_scale} \in (0, 2]`$ (`1.0` in `omega_v2`, **`2.0` in `omega_v3`**). The step write rate is:

```math
\beta_t^{(h)} = s_\beta \cdot \sigma\bigl(\mathbf{w}_{\beta}^{(h)\top} \mathbf{x}_t + b_{\beta}^{(h)}\bigr) \in (0, s_\beta]
```

For each head $`h`$, the state $`S_t^{(h)} \in \mathbb{R}^{r \times q}`$ evolves by the exact channel-gated Householder Delta recurrence:

```math
D_t^{(h)} = \mathrm{diag}\!\bigl(\boldsymbol{\alpha}_t^{(h)}\bigr) S_{t-1}^{(h)}
```

```math
\hat{\mathbf{v}}_{t|t-1}^{(h)} = \bigl(D_t^{(h)}\bigr)^\top \mathbf{k}_t^{(h)}, \qquad \mathbf{w}_t^{(h)} = \beta_t^{(h)} \bigl(\mathbf{v}_t^{(h)} - \hat{\mathbf{v}}_{t|t-1}^{(h)}\bigr)
```

```math
S_t^{(h)} = D_t^{(h)} + \mathbf{k}_t^{(h)} \mathbf{w}_t^{(h)\top} = \bigl(I - \beta_t^{(h)} \mathbf{k}_t^{(h)} \mathbf{k}_t^{(h)\top}\bigr) \mathrm{diag}\!\bigl(\boldsymbol{\alpha}_t^{(h)}\bigr) S_{t-1}^{(h)} + \beta_t^{(h)} \mathbf{k}_t^{(h)} \mathbf{v}_t^{(h)\top}
```

```math
\mathbf{y}_t^{(h)} = \bigl(S_t^{(h)}\bigr)^\top \mathbf{q}_t^{(h)}
```

**Spectral Motivation for `beta_scale = 2.0` (State Tracking):**
Because $`\|\mathbf{k}_t\|_2 = 1`$, the rank-1 update operator $`H(\mathbf{k}_t, \beta_t) = I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top`$ has $`r - 1`$ eigenvalues equal to $`1`$ and one eigenvalue equal to $`1 - \beta_t`$ along $`\mathbf{k}_t`$:
- When $`s_\beta = 1.0`$ (`omega_v2`), $`1 - \beta_t \in [0, 1)`$, so every transition eigenvalue is strictly non-negative. Realizing sign flips or cyclic group actions (e.g., $`\mathbb{Z}_2`$ parity or $`\mathbb{Z}_4`$ modular counters) without external attention fails to extrapolate across length.
- When $`s_\beta = 2.0`$ (`omega_v3`), $`1 - \beta_t \in [-1, 1)`$, allowing negative eigenvalues and exact **Householder reflections** ($`\beta_t = 2 \implies H(\mathbf{k}_t, 2)^2 = I`$, orthogonal norm-preserving sign flip along $`\mathbf{k}_t`$) while maintaining spectral stability $`\|H(\mathbf{k}_t, \beta_t)\|_2 \le 1`$ for all $`\beta_t \in [0, 2]`$ (Grazzi et al., 2024; Yang et al., 2024).

#### 7.3 Prior-Surprise Gating (`prior_surprise = True`, `write_lag = 0`)

When `surprise_gate` or `prior_surprise` is enabled, the associative branch write-gate logit is modulated by a linear projection of the semantic prediction error:

- **Legacy post-update error (`prior_surprise = False`, `omega_v2`):** $`\mathbf{e}_t^{\text{post}} = \mathbf{v}_t^{\text{sem}} - \mathbf{y}_t^{\text{sem}}`$, which is attenuated by the token's own immediate write when $`\beta_t^{\text{sem}}`$ is large.
- **Causal pre-update surprise (`prior_surprise = True`, `omega_v3`):**

  ```math
  \mathbf{e}_t^{\text{prior}} = \mathbf{v}_t^{\text{sem}} - \hat{\mathbf{v}}_{t|t-1}^{\text{sem}}, \qquad \hat{\mathbf{v}}_{t|t-1}^{\text{sem},(h)} = \bigl(S_{t-1}^{(h)}\bigr)^\top \bigl(\boldsymbol{\alpha}_t^{(h)} \odot \mathbf{k}_t^{(h)}\bigr)
  ```

  ```math
  z_t^{\text{assoc}} = W_{\beta,\text{assoc}} \mathbf{x}_t + \mathbf{b}_{\beta,\text{assoc}} + W_{\text{surp}} \mathrm{vec}\!\bigl(\mathbf{e}_t^{\text{prior}}\bigr)
  ```

  ```math
  \beta_t^{\text{assoc}} = s_\beta \cdot \sigma\!\bigl(z_t^{\text{assoc}}\bigr)^{p}
  ```

Because $`\hat{\mathbf{v}}_{t|t-1}^{\text{sem}}`$ depends strictly on $`S_{t-1}`$ and current $`(\boldsymbol{\alpha}_t, \mathbf{k}_t)`$, it measures true pre-write prediction surprise. Furthermore, `omega_v3` sets `write_lag = 0` (associative write key $`\mathbf{k}_t^{\text{w}} = \mathbf{k}_t^{\text{assoc}}`$ rather than $`\mathbf{k}_{t-1}^{\text{assoc}}`$), eliminating the single-token `pos+1` inductive bias and allowing multi-token keys/values to be bound via causal `short_conv` and multi-layer induction.

#### 7.4 Output Normalization, Gating, and Projection

Concatenated semantic and associative outputs $`\mathbf{y}_t = [\mathbf{y}_t^{\text{sem}};\, \mathbf{y}_t^{\text{assoc}}] \in \mathbb{R}^{(H_s + H_a) q}`$ pass through per-head RMS normalization (`use_output_norm = True`), an optional per-channel sigmoid output gate (`use_output_gate = True` in `omega_v3`), and the output projection $`W_o`$:

```math
\bar{\mathbf{y}}_t^{(h)} = \frac{\mathbf{y}_t^{(h)}}{\sqrt{\frac{1}{q}\|\mathbf{y}_t^{(h)}\|_2^2 + \varepsilon}} \odot \boldsymbol{\gamma}_o^{(h)}, \qquad \mathbf{o}_t = W_o \Bigl(\bar{\mathbf{y}}_t \odot \sigma\bigl(W_{o,\text{gate}} \mathbf{x}_t + \mathbf{b}_{o,\text{gate}}\bigr)\Bigr)
```

---

### 8. Exact Zero-Decay-Safe Chunkwise WY Parallelization

Executing the recurrence token-by-token is sequential in $`T`$, while naive associative matrix-product scans require $`O(T r^2 \log T)`$ memory. SHRF-Omega implements an exact **Chunkwise WY representation** (`_wy_superchunk` in `shrf/delta.py`, and fused CUDA kernels `cuda_delta_scan_wy` and `cuda_delta_assoc_wy` in `shrf/_cuda_ops.py`) that matches the sequential step recurrence to floating-point precision (and remains exact even when $`\alpha_{t,c} = 0`$, avoiding $`\log / \exp`$ singularities).

For a chunk of $`C`$ consecutive timesteps $`i \in \{0, \dots, C-1\}`$ with starting state $`S_0 \in \mathbb{R}^{r \times q}`$, define the channel-wise cumulative decay products via explicit prefix/suffix products:

```math
D_{i,c} = \prod_{m=0}^{i} \alpha_{m,c}, \qquad E_{i,c} = \prod_{m=i+1}^{C-1} \alpha_{m,c}, \qquad P_c = D_{C-1,c}
```

Define the intra-chunk strictly lower-triangular key Gram matrix $`K \in \mathbb{R}^{C \times C}`$ and lower-triangular query-key Gram matrix $`Q \in \mathbb{R}^{C \times C}`$:

```math
K_{i,j} = \begin{cases} \left\langle \mathbf{k}_i,\; \mathbf{k}_j \odot \prod_{m=j+1}^{i} \boldsymbol{\alpha}_m \right\rangle & i > j \\ 0 & i \le j \end{cases}, \qquad Q_{i,j} = \begin{cases} \left\langle \mathbf{q}_i,\; \mathbf{k}_j \odot \prod_{m=j+1}^{i} \boldsymbol{\alpha}_m \right\rangle & i \ge j \\ 0 & i < j \end{cases}
```

Unrolling the Delta recurrence across $`i = 0, \dots, C-1`$ shows that the matrix of update vectors $`W = [\mathbf{w}_0, \dots, \mathbf{w}_{C-1}]^\top \in \mathbb{R}^{C \times q}`$ satisfies the unit lower-triangular linear system:

```math
\bigl(I_C + \mathrm{diag}(\boldsymbol{\beta}) K\bigr) W = \mathrm{diag}(\boldsymbol{\beta}) \Bigl(V - (K_{\text{raw}} \odot D) S_0\Bigr)
```

Factoring the right-hand side decouples the per-chunk triangular solve from the inter-chunk state carry $`S_0`$:

```math
\bigl(I_C + \mathrm{diag}(\boldsymbol{\beta}) K\bigr) \begin{bmatrix} \tilde{U} & \tilde{W} \end{bmatrix} = \begin{bmatrix} \mathrm{diag}(\boldsymbol{\beta}) V & \mathrm{diag}(\boldsymbol{\beta})(K_{\text{raw}} \odot D) \end{bmatrix}
```

```math
W = \tilde{U} - \tilde{W} S_0
```

Once $`W`$ is obtained, all $`C`$ outputs, all $`C`$ pre-update prior predictions (`return_pred = True`), and the chunk-end state $`S_C`$ are computed via matrix multiplications:

```math
Y = (Q_{\text{raw}} \odot D) S_0 + Q W, \qquad \hat{V}_{\text{prior}} = (K_{\text{raw}} \odot D) S_0 + K W
```

```math
S_C = \mathrm{diag}(P) S_0 + (K_{\text{raw}} \odot E)^\top W
```

**Key Properties:**
1. **Exactness at $`\alpha = 0`$:** Because $`D`$, $`E`$, $`K`$, and $`Q`$ are constructed hierarchically from direct multiplicative products (with sub-blocks of width $`4`$ or $`8`$) rather than $`\exp(\mathrm{cumsum}(\log \alpha))`$, zero decays (instant resets) produce exact values and finite gradients without clamping.
2. **Single-Pass Prior Surprise:** $`\hat{V}_{\text{prior}}`$ reuses the exact $`K`$, $`D`$, and $`W`$ tensors inside `cuda_delta_scan_wy(..., return_pred=True)`, eliminating the redundant second semantic scan.
3. **Complexity:** $`O(T C r + T r q)`$ FLOPs and $`O(T r + T q)`$ activation memory per head (with super-chunk checkpointing bounding temporary working sets).
4. **Broadcasted Associative WY (`cuda_delta_assoc_wy`):** For $`H_a`$ associative groups with $`J`$ slots, $`(K, V, Q, \alpha)`$ are shared across slots without $`J`$-fold tensor expansion, and chunks with zero routing weight in a slot are skipped via warp-level `__ballot_sync` masks.

---

### 9. Randomized Multi-Slot Associative Routing & Dynamic Dictionary Lower Bounds

#### 9.1 Sparse Top-$`k`$ Slot Routing and Load-Balance Regularization

Each associative head $`h \in \{1, \dots, H_a\}`$ routes queries $`\mathbf{q}_t^{(h)}`$ and write keys $`\mathbf{k}_t^{\text{w},(h)}`$ across $`J = \texttt{assoc\_slots}`$ memory slots using learned anchors $`A_{\text{route}}^{(h)} \in \mathbb{R}^{J \times r}`$ and biases $`\mathbf{b}_{\text{route}}^{(h)} \in \mathbb{R}^{J}`$. Anchors are unit-normalized on every forward pass ($`\hat{\mathbf{a}}_{h,j} = \mathbf{a}_{h,j} / (\|\mathbf{a}_{h,j}\|_2 + \varepsilon)`$) so weight decay or optimization drift cannot collapse anchor norms.

Routing logits and sparse top-$`k`$ probabilities ($`k = \texttt{assoc\_top\_k} \le J`$) are:

```math
\boldsymbol{\ell}_t^{\text{read},(h)} = \frac{\hat{A}_{\text{route}}^{(h)} \mathbf{q}_t^{(h)} + \mathbf{b}_{\text{route}}^{(h)}}{\tau}, \qquad \boldsymbol{\ell}_t^{\text{write},(h)} = \frac{\hat{A}_{\text{route}}^{(h)} \mathbf{k}_t^{\text{w},(h)} + \mathbf{b}_{\text{route}}^{(h)}}{\tau}
```

```math
\mathbf{r}_t^{\text{read},(h)} = \mathrm{TopKSoftmax}_k\!\bigl(\boldsymbol{\ell}_t^{\text{read},(h)}\bigr), \qquad \mathbf{r}_t^{\text{write},(h)} = \mathrm{TopKSoftmax}_k\!\bigl(\boldsymbol{\ell}_t^{\text{write},(h)}\bigr)
```

Slot $`(h, j)`$ receives effective write rate $`\beta_{t,h,j} = \beta_t^{\text{assoc},(h)} r_{t,h,j}^{\text{write}}`$, and the associative head output is the weighted read mixture $`\mathbf{y}_t^{\text{assoc},(h)} = \sum_{j=1}^{J} r_{t,h,j}^{\text{read}} (S_t^{(h,j)})^\top \mathbf{q}_t^{(h)}`$. During single-token decoding ($`T = 1, k < J`$), only the $`k`$ active slots are gathered and updated in $`O(k r q)`$ time (`cuda_delta_assoc_sparse_inplace`).

To prevent dead-slot collapse during training, the auxiliary loss combines Switch-style load balancing (evaluated at the true temperature $`\tau`$, mixed $`0.9 / 0.1`$ with a $`\tau=1`$ soft probe so gradients reach unused slots) with a router $`z`$-loss:

```math
\bar{f}_{h,j} = \frac{1}{N} \sum_{b,t} \frac{r_{b,t,h,j}^{\text{read}} + r_{b,t,h,j}^{\text{write}}}{2}, \qquad \bar{P}_{h,j} = \frac{1}{N} \sum_{b,t} P_{b,t,h,j}
```

```math
\mathcal{L}_{\text{aux}} = \lambda_{\text{bal}} \left(\frac{J}{H_a} \sum_{h=1}^{H_a} \sum_{j=1}^{J} \mathrm{sg}(\bar{f}_{h,j})\,\bar{P}_{h,j} \;+\; 10^{-3}\,\overline{\bigl(\mathrm{logsumexp}(\boldsymbol{\ell})\bigr)^2}\right)
```

#### 9.2 Theoretical Motivation: Dynamic Dictionary Lower Bounds (Yingchareonthawornchai & Zuzic, 2026)

In classical data-structure theory, Fredman, Komlós, and Szemerédi (FKS, 1984) proved that *static* dictionaries of $`N`$ keys admit deterministic $`O(N)`$-space structures with worst-case $`O(1)`$ lookups. In December 2026, **Yingchareonthawornchai and Zuzic** (*Constant-Time Dynamic Dictionaries Need Randomness*, `arXiv:2612.15100`, formally verified in Lean) resolved Sundar's 1991 open problem (Problem #1 on Thorup's list in memory of Pătraşcu), proving that **no deterministic $`O(N)`$-space dynamic dictionary** can support online insertions and lookups in $`O(1)`$ time—not even amortized: in the cell-probe model, there exists an adaptive sequence of $`O(N)`$ operations forcing $`\Omega(N \log \log \log N)`$ total time (and enforcing strictly $`O(1)`$ lookups forces polynomial insertion time).

**Scope and Non-Overclaiming Boundary:**
We explicitly distinguish two regimes:
- **Exact Discrete Dynamic Dictionary (`EpisodicStore` in `rust/shrf-core`):** Stores exact variable-key byte representations `(dtype_tag, shape, raw_bytes)` with online insert/revise/evict/lookup. Here the cell-probe lower bound applies directly: any fixed deterministic hash function admits an adversarial key sequence causing probe-chain collapse. SHRF operationalizes keyed randomness via a **per-instance OS-entropy-seeded SipHash-1-3** Robin-Hood open-addressing table, guaranteeing $`O(1)`$ expected insert and lookup against adaptive key streams.
- **Continuous Neural Associative Routing (`SHRFDeltaLayer`):** Operates on fixed-capacity continuous rank-1 matrix slots in $`\mathbb{R}^{r \times q}`$ rather than an asymptotically growing discrete dictionary. The lower bound does not literally prove a cell-probe theorem for continuous neural networks, but it identifies the exact same structural vulnerability: a **fixed, deterministic router** $`\hat{A}_{\text{route}}`$ partitions $`\mathbb{S}^{r-1}`$ into static Voronoi cells. An adaptive or naturally clustered stream of keys targeting one Voronoi cell concentrates all writes into 1–2 hot slots, saturating rank-$`r`$ capacity while leaving the remaining $`J - 2`$ slots idle.

#### 9.3 Per-Stream Salted Orthogonal Routing & 2-Table Power-of-Two-Choices Routing

To break deterministic worst-case Voronoi clustering without breaking query-key alignment or trainability, SHRF-Omega v3 supports two opt-in randomized routing modes controlled by `SHRFDeltaConfig`:

1. **Per-Stream Salted Orthogonal Routing (`randomized_routing = True`, 3-Round Overlapping-WHT SORF):**
   Each batch stream $`b`$ carries a 64-bit integer `route_salt` $`s_b \in \mathbb{Z}_{2^{64}}`$ (`torch.int64`, shape `[B]`) inside `SHRFDeltaState` (allocated in `init_state` when randomized or dual-hash routing is active, and persisted across `snapshot_stream` / `restore_stream`, `fork`, `cow_fork`, `reorder`, `rollback`, `reset_mask`, CUDA Graph, and Rust FFI).

   From `(lo, hi) = (s_b & 0xFFFFFFFF, (s_b >> 32) & 0xFFFFFFFF)`, a deterministic 32-bit avalanche mixer (`mix32`) generates independent Rademacher sign diagonals $`D_{a,t}^{(m)} = \mathrm{diag}(\pm 1) \in \{-1, +1\}^{r \times r}`$ for head $`a \in \{0, \dots, H_a - 1\}`$, table $`t \in \{0, 1\}`$, and round $`m \in \{0, 1, 2\}`$. Letting $`p = 2^{\lfloor \log_2 r \rfloor} \le r`$ and $`H_p \in O(p)`$ be the normalized Walsh-Hadamard transform ($`H_p^\top H_p = I_p`$), each round applies the orthogonal mixing operator:

   ```math
   W_r = \begin{cases} H_r & \text{if } p = r \text{ (power-of-two } r\text{)} \\ \bigl(I_{r-p} \oplus H_p\bigr)\bigl(H_p \oplus I_{r-p}\bigr) & \text{if } p < r \text{ (overlapping prefix/suffix blocks)} \end{cases}
   ```

   Composing three rounds yields the exact $`O(r \log r)`$ Structured Orthogonal Random Feature (SORF; Yu et al., 2016) orthogonal operator $`Q_{a,t}(s_b) \in O(r)`$, applied to normalized routing anchors (implemented identically in Python/CUDA and Rust `shrf-core` for bit-exact parity):

   ```math
   Q_{a,t}(s_b) = \prod_{m=0}^{2} \Bigl(D_{a,t}^{(m)} W_r\Bigr) \in O(r), \qquad \hat{A}_{\text{eff}}^{(b,a)} = \hat{A}_{\text{route}}^{(a)} \, Q_{a,0}(s_b)
   ```

   Because $`Q_{a,t}(s_b)`$ is strictly orthogonal ($`Q^\top Q = I_r`$):
   - **Exact Query-Key Consistency:** Whenever $`\mathbf{q}_t \approx \mathbf{k}_t`$, both evaluate against the *same* per-stream rotated anchors $`\hat{A}_{\text{eff}}^{(b,a)}`$, so $`\arg\max_j \langle \mathbf{q}_t, \hat{\mathbf{a}}_{b,a,j}^{\text{eff}} \rangle = \arg\max_j \langle \mathbf{k}_t, \hat{\mathbf{a}}_{b,a,j}^{\text{eff}} \rangle`$.
   - **Norm & Inner-Product Geometry Preservation:** $`\|\hat{\mathbf{a}}_{b,a,j}^{\text{eff}}\|_2 = \|\hat{\mathbf{a}}_{a,j}\|_2 = 1`$ and intra-stream pairwise angles between anchors are preserved while global Voronoi boundaries are randomized across streams.
   - **Full Differentiability:** Standard gradients propagate cleanly to $`\hat{A}_{\text{route}}`$ via $`\nabla_{\hat{A}} \mathcal{L} = (\nabla_{\hat{A}_{\text{eff}}} \mathcal{L})\, Q_{a,t}(s_b)^\top`$.

2. **2-Table Salted Routing (`dual_hash_routing = True`, requires $`J \ge 2`$ and $`k = \texttt{assoc\_top\_k} \in \{\text{None}\} \cup [2, J]`$):**
   Inspired by 2-choice / dual-table hashing, the $`J`$ associative slots are partitioned into two independent sub-tables: Table $`0`$ holds slots $`0 \dots J_0 - 1`$ ($`J_0 = \lfloor J / 2 \rfloor`$) transformed by $`Q_{a,0}(s_b)`$, and Table $`1`$ holds slots $`J_0 \dots J - 1`$ ($`J_1 = J - J_0`$) transformed by the independent operator $`Q_{a,1}(s_b)`$.
   - When $`k < J`$, the router selects top-$`k_0`$ slots ($`k_0 = \lfloor k / 2 \rfloor`$) from Table $`0`$ and top-$`k_1`$ slots ($`k_1 = k - k_0`$) from Table $`1`$, then computes a **joint softmax** over the $`k_0 + k_1`$ selected logits (when $`k`$ is `None` or $`k \ge J`$, standard softmax over all $`J`$ slots is used).
   - Even if two distinct clustered keys collide into the same primary slot in Table $`0`$, Table $`1`$'s independent orthogonal partition separates them with high probability, preserving exact associative recall.

---

### 10. Hybrid-v3 Composition and End-to-End Packed Document Isolation (`reset_mask`)

#### 10.1 Hybrid-v3 Layer Schedule

While pure `omega_v3` provides strictly $`O(1)`$ recurrent state per token, empirical ablations demonstrate complementary strengths between linear-state Delta-Rule memory (strong cyclic state tracking, long-context extrapolation, constant VRAM) and periodic exact attention (multi-token verbatim copy and fine-grained local retrieval). The canonical **`hybrid_v3`** preset arranges layers in a **3:1 ratio** per 4-layer period:

```math
\text{layer\_types}(\texttt{"hybrid\_v3"}, L) = \bigl(\underbrace{\texttt{omega\_v3},\; \texttt{omega\_v3},\; \texttt{omega\_v3},\; \texttt{gqa}}_{4\text{-layer block}},\; \dots\bigr)
```

reducing KV-cache memory by $`4\times`$ relative to pure GQA while preserving exact state tracking and improving code language modeling and exact copy accuracy.

#### 10.2 Packed Document Isolation (`reset_mask`) Causal Invariance

During packed pretraining, multiple unrelated documents $`D_1, D_2, \dots, D_m`$ are concatenated into a single fixed-length sequence $`X = [D_1 \Vert D_2 \Vert \dots \Vert D_m]`$ of shape $`[B, T]`$ (produced with zero-copy `BinaryMmapCorpus`). A boolean tensor `reset_mask` $`\in \{0, 1\}^{B \times T}`$ marks the first token of each new document (`True` at document starts).

Every layer in `SHRFDecoder` and `SHRFForCausalLM` enforces strict cross-document isolation:

1. **`SHRFDeltaLayer` (`omega`):** Splits spans at any timestep where `reset_mask.any(dim=0)` is `True` and zeros `(memory, previous_key, count, conv_state)` (and re-salts `route_salt` when randomized routing is active) exclusively for the reset batch rows.
2. **`AttentionLayer` (`gqa` / `swa`):** Assigns monotonically increasing document IDs $`d_{b,t} = \sum_{u \le t} \mathbf{1}[\text{reset\_mask}_{b,u}]`$ (carried across streaming chunks) and restricts attention strictly to pairs $`(t, s)`$ with $`s \le t`$ and $`d_{b,t} = d_{b,s}`$ (intersected with $`t - s < W`$ for SWA).
3. **`LocalLayer` and `CausalLocalMixer`:** Zeros FIR/convolution taps whose lag crosses a `reset_mask` boundary and resets recurrent lag history for reset rows.
4. **`EpisodicBridge` and Cross-Entropy Loss (`SHRFForCausalLM`):** Masks intra-chunk episodic attention across distinct `doc_id`s and masks shifted language-modeling targets at document boundaries to `ignore_index = -100` so the final token of $`D_k`$ never supervises predicting the first token of $`D_{k+1}`$.

**Exact Isolation Invariant:** For any packed batch $`X = [D_1 \Vert D_2]`$ with `reset_mask` marking the start of $`D_2`$, all supported block types (`omega`, `gqa`, `swa`, `local`, `gated_local`, `hybrid_v3`, `foundation`) satisfy:

```math
\mathrm{SHRFForCausalLM}(X, \texttt{reset\_mask})\big|_{D_2} \equiv \mathrm{SHRFForCausalLM}(D_2), \qquad \nabla_\theta \mathcal{L}(X, \texttt{reset\_mask})\big|_{D_2} \equiv \nabla_\theta \mathcal{L}(D_2)
```

verified empirically to $`\le 10^{-6}`$ max absolute logit and loss difference.

---

## References

- **Yingchareonthawornchai, S., & Zuzic, G. (2026).** *Constant-Time Dynamic Dictionaries Need Randomness.* arXiv:2612.15100.
- **Yu, F. X., Suresh, A. T., Choromanski, K., Holtmann-Rice, D., & Kumar, S. (2016).** *Orthogonal Random Features.* NeurIPS 2016.
- **Fredman, M. L., Komlós, J., & Szemerédi, E. (1984).** *Storing a Sparse Table with O(1) Worst Case Access Time.* JACM 31(3), 538–544.
- **Yang, S., Kautz, J., & Hatamizadeh, A. (2024).** *Gated Delta Networks: Improving Mamba2 with Delta Rule.* arXiv:2412.06464.
- **Grazzi, R., Siems, J., Zela, A., Franke, J. K. H., Hutter, F., & Pontil, M. (2024).** *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues.* arXiv:2411.12537.
- **Schlag, I., Irie, K., & Schmidhuber, J. (2021).** *Linear Transformers Are Secretly Fast Weight Programmers.* ICML 2021.
- **Ainslie, J., et al. (2023).** *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023.
- **Arora, S., et al. (2024).** *Zoology: Measuring and Improving Recall in Efficient Language Models.* ICLR 2024.
- **Rahimi, A., & Recht, B. (2007).** *Random Features for Large-Scale Kernel Machines.* NeurIPS 2007.
- **Ghashami, M., Liberty, E., Phillips, J. M., & Woodruff, D. P. (2016).** *Frequent Directions: Simple and Deterministic Matrix Sketching.* SIAM J. Comput. 45(5).
