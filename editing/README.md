# Editing

Three ways to use a trained diffusion model for more than random faces, **without training anything new**. All three run on the [DDPM](../ddpm/) network as it is, and borrow its sampler or [DDIM](../ddim/)'s.

- **DDIM inversion**: Song, Meng & Ermon, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2020 (Sections 4.3 and 5.4).
- **SDEdit**: Meng et al., [SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations](https://arxiv.org/abs/2108.01073), 2021.
- **RePaint**: Lugmayr et al., [RePaint: Inpainting using Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2201.09865), 2022.

## The idea

### 1. DDIM inversion: from a face back to its noise

DDIM with `eta = 0` is a fixed recipe: the same noise always gives the same face. It walks from noise to face in small steps. Each step can also be walked the other way, from face to noise. That gives you the noise for a *real* face, one the model never generated.

A DDIM step goes from step `s` down to the earlier step `s_prev`:

```
x_prev = sqrt(ab_prev) * guess_of_x0 + sqrt(1 - ab_prev) * eps(x_s, s)
```

Inversion goes from `s_prev` up to `s`, swapping the roles:

```
x_s    = sqrt(ab_s)    * guess_of_x0 + sqrt(1 - ab_s)    * eps(x_prev, s_prev)
```

- `ab` is `alpha_bar`, how much of the image is left at that step (DDPM's schedule)
- `eps(x, t)` is the noise the network predicts in `x` at step `t`
- `guess_of_x0 = (x - sqrt(1 - ab) * eps) / sqrt(ab)`, the same guess as in DDPM and DDIM

One catch: the exact step would need the noise predicted at `x_s`, which is the thing being computed. So inversion uses the prediction at the step it is at instead. Neighbouring steps predict nearly the same noise, so this works well with many small steps and gets worse with few big ones.

### 2. SDEdit: noise a rough picture, then denoise it

Take a crude painting of a face, a few blobs of flat colour. Add noise to it, part of the way:

```
x_t0 = sqrt(ab_t0) * painting + sqrt(1 - ab_t0) * noise
```

At a high enough step `t0`, the noisy painting looks the same to the network as a noisy real face: the fine detail that gives the painting away is drowned out, but the coarse colours and layout are not. Then denoise from `t0` down to 0 with the ordinary DDPM sampler. The model fills in a realistic face that keeps the painting's layout.

`t0` is the one knob. Small `t0`: little noise, the result stays close to the painting, but it also still looks painted. Large `t0`: realistic, but more of the painting is forgotten. At `t0 = 999` it is just a new random face.

### 3. RePaint: fill a hole

A mask `m` marks the pixels you have (`m = 1`) and the hole to fill (`m = 0`). Sample as usual, but at every step build two versions of the next image and glue them together:

```
known_prev   = sqrt(ab_prev) * x0 + sqrt(1 - ab_prev) * noise    # the real image, noised to that step
unknown_prev = one DDPM step of the model from x_t
x_prev       = m * known_prev + (1 - m) * unknown_prev
```

The known pixels are always correct for that step. The model only sees them after they were glued in, so it reacts one step late, and the fill can end up not matching the rest of the face. RePaint's fix is **resampling**: after going down `jump` steps, add noise to go back up those `jump` steps, and go down them again. Each round gives the model another chance to make the hole fit what is around it. Going back up is just the forward process:

```
x_high = sqrt(ab_high / ab_low) * x_low + sqrt(1 - ab_high / ab_low) * noise
```

## How it differs from the previous steps

Nothing is trained. These are new ways of *using* the network DDPM trained.

| | What it reuses | What is new |
|---|---|---|
| DDIM inversion | DDIM's deterministic step (`eta = 0`) | running it from face to noise |
| SDEdit | DDPM's forward process and sampler | starting the sampler at `t0` from a noised picture instead of at 999 from pure noise |
| RePaint | DDPM's forward process and a DDPM-style sampler | gluing in the known pixels at each step, and going back up to resample |

## The code

[`editing.py`](editing.py) has the three methods:

| Paper | Code | What it does |
|---|---|---|
| DDIM Eq. 12 with `eta = 1` | `denoise_step` | one random step from `s` to any earlier step: DDPM's step, also for jumps |
| DDIM Sections 4.3, 5.4 | `invert` | DDIM steps run backwards: face -> noise |
| SDEdit, Algorithm 1 | `sdedit` | noise to `t0`, then every DDPM step from `t0` to 0 |
| RePaint Eq. 8, Algorithm 1 | `inpaint` | glue known and generated pixels at every step |
| RePaint Eq. 9, Section 4.2 | the "go back up" lines in `inpaint` | resampling: `jump` steps up, then down again, `resample` times |

`denoise_step` is DDIM's step with `eta = 1`. Going one step at a time it is DDPM's Algorithm 2 (with the other variance choice the DDPM paper allows); it also handles bigger jumps, which RePaint's 250-step schedule needs.

There is no `train.py`. [`figures.py`](figures.py) loads the trained DDPM and draws the figures (about 5 minutes on an M5 Pro; RePaint takes most of it):

```bash
uv run python -m editing.figures    # needs runs/ddpm/model.pt from ddpm/
```

## What to look at

**The noise is a code for a real face.** Four real faces, the noise DDIM inversion finds for them (with 100 steps), and that noise sampled back with DDIM at 10 to 100 steps (each column inverts and samples back with the same number of steps). The error is the mean absolute pixel difference, on a scale from -1 to 1. The inverted noise mostly looks like ordinary noise. The exception is the last face: at its left and right edges, where the photo has flat dark hair, the noise has smooth, washed-out patches. Real random noise never looks like that; it is a sign that inversion is approximate and very flat regions are hard to encode. With 10 or 20 steps the round trip goes wrong: three of the four come back as a different, blonder woman, and the 10-step ones are speckled. With 50 steps the faces come back, glasses and background included, and 100 steps is closer still.

![inversion](figures/inversion.png)

For comparison, a random DDIM sample is about 0.60 away from these faces, so even the 10-step error (0.31) is far from random.

**SDEdit trades faithfulness for realism.** Each row: a real face, a crude "stroke painting" of it (the input), and SDEdit's output from that painting at five values of `t0`. At `t0 = 150` and `300` the outputs keep the painting's colours and pose but look smeared and odd. At `t0 = 500` they are clean faces with the same pose and lighting as the painting: the bottom one is still a bald man turned to the right. At `t0 = 700` and `900` they are realistic but have forgotten the input: all three turn into young women with long hair, mostly smiling, and the bald man is gone.

![sdedit](figures/sdedit.png)

The real face is only there for reference; SDEdit never sees it. It is not trying to recover that person, just to make *a* face that fits the painting. Note that the outputs at `t0 = 500` already have a different identity from the reference: the painting does not contain enough to tell who it was.

**Inpainting, without and with resampling.** Six real faces, each with a hole (centre box, lower half, or a band across the eyes), filled by RePaint with 250 steps. "Without resampling" glues in the known pixels at each step and nothing more; "with resampling" also goes back up 10 steps and down again, 10 times per stretch. Both use the same random seed.

![inpainting](figures/inpainting.png)

The effect is real but mixed at this size:

- Without resampling the fills are often vague or don't connect: the eye bands (rows 3 and 6) come back murky or with eyes that don't match the face, and the lower half of the man in the cowboy hat (row 5) is patchy, with a visible seam.
- With resampling the fills are more decided and hang together better: the eyes in rows 3 and 4 are clear and sit where the rest of the face expects them, and the lower half in row 5 is one smooth face that continues from the hat.
- But it is not always better. The jaw in row 5 is a woman's under a man's hat, row 1's eyes are odd, and row 2's lower half gets a dark shape that wasn't there.

None of the fills are the original person, and they don't have to be: the hole can be filled by any face that fits.

## Simplifications and limits

- **Strokes are fake.** SDEdit's paper uses hand-drawn strokes. Here the "paintings" are made from real faces: blurred, then each pixel repainted with the nearest of 6 flat colours (`strokes` in [`figures.py`](figures.py)). It is an approximation, with the right look (flat blobs of colour) but not the right source.
- **SDEdit's sampler.** SDEdit solves the reverse SDE; here that is the DDPM sampler, one step at a time from `t0`, with the same stochastic idea. One run per `t0`, no averaging over several runs.
- **RePaint's schedule is the paper's** (250 steps, jump 10, 10 resamplings), but the 250 steps here come from skipping steps in the 1000-step schedule with `denoise_step`, not from a model trained for 250 steps. Going back up is done in one jump instead of 10 single steps; that gives the same distribution. The figure takes about 3 minutes for 6 faces, most of `figures.py`'s run time. Lower `resample=` in `inpainting()` in `figures.py` to make it faster.
- **Inversion is approximate**, because of the noise prediction taken one step early (see above). With 100 steps the faces come back close but not pixel-exact (error 0.045); the [oracle check](#checks) shows the code itself is exact.
- **Faces from the training set.** The faces in the figures are the last ones in the CelebA array, picked by fixed index. The model was trained on all of CelebA, so it has seen them. On truly new faces inversion and inpainting would likely be a bit worse.
- **64x64 and a small model.** Fine detail (eyes, teeth, glasses) is a few pixels wide, so fills and edits there are rough. The model also tends toward young women with long hair, which shows in SDEdit at high `t0`.

### Checks

Before making the figures:

- **Inversion with an oracle model**, one that returns the exact noise for a known image (`eps = (x_t - sqrt(ab) * x0) / sqrt(1 - ab)`): inverting and sampling back gives the image to within 6e-8, at 10, 50 and 1000 steps. So any error with the real model comes from the network's predictions and the approximation, not the code.
- **Inversion with the real model**, 8 faces (a different set from the figure's 4), mean absolute error after the round trip: 0.30 (10 steps), 0.16 (20), 0.062 (50), 0.035 (100), 0.019 (200).
- **RePaint with nothing to fill** (mask all 1) returns the original exactly. **With everything to fill** (mask all 0) it gives ordinary random faces, unrelated to the input, like normal sampling.

**Next:** [classifier-free guidance](../guidance/) trains the DDPM again with CelebA's labels, so you can ask for a smiling face, glasses or a hat.
