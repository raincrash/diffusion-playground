# Plan

Same UNet (~9M params), same data (CelebA 64×64), one change at a time.

- [x] **0a. Data:** CelebA downloaded and preprocessed (`data/celeba64.npy`), 10k real faces + Inception features cached for FID.
- [x] **0b. Speed:** 1.44 it/s fp32, 1.94 it/s bf16 (M5 Pro, batch 64). Data loading is not the bottleneck. Budget: DDPM and flow 40k iters, progressive 4k per round, consistency 20k.
- [x] **0c. Before training:** `visualize.py schedule` and `forward`.
- [ ] **1. DDPM:** `train.py --method ddpm`. Evaluate at 1000 / 250 / 100 ancestral steps. This is the baseline.
- [ ] **2. DDIM:** no training. Same checkpoint at 100 / 50 / 20 / 10 / 5 steps. How far can a better sampler alone go?
- [ ] **3. Flow matching:** `train.py --method flow`, same budget as DDPM. 100 down to 1 Euler steps. Do straight paths help at low step counts?
- [ ] **4. Progressive distillation:** teacher = DDPM at 64 DDIM steps, then 32 → 16 → 8 → 4 → 2. Where does quality break?
- [ ] **5. Consistency distillation:** teacher = DDPM, N = 64 grid. 1 and 2 steps.
- [ ] **6. Compare:** `compare.py` → table + plots + sample grid into the README.

Things to look at along the way:
- DDIM's deterministic sampling: same noise gives the same face at 10 and 100 steps?
- Progressive keeps noise prediction; at 1–2 steps the paper switches to v-prediction. Try both.
- Consistency uses MSE; the paper uses LPIPS. Swap and compare.
- FID-10k against our own 10k real faces is only comparable inside this repo.
