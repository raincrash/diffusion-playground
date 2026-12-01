# Classifier-free guidance

Ho & Salimans, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598), 2022.

So far every model makes *a* face, and you can't say which. Guidance lets you ask: smiling, glasses, a man, blond. And it has a knob that makes the model follow the request more strongly than it saw in training. This is how text-to-image models follow a prompt; here the "prompt" is a handful of CelebA's yes/no labels instead of text.

## The idea

**Give the network the label.** CelebA comes with 40 yes/no labels per face, written by people. Six of them go into the network as a vector of 0s and 1s, next to the step `t`:

```
c = [Male, Smiling, Eyeglasses, Blond_Hair, Black_Hair, Wearing_Hat]
c = [0, 1, 1, 0, 0, 0]      a smiling woman with glasses, not blond, no black hair, no hat
```

The network still predicts the noise, exactly as in DDPM, but now it knows what the face is supposed to show:

```
loss = || eps - eps_theta(x_t, t, c) ||^2

  x_t    the noisy face at step t (DDPM's Eq. 4)
  eps    the noise that was added
  c      the face's label
```

That alone already works: sample with a label and you tend to get a face that fits it. But only as strongly as in the training data, where a "smiling" label covers everything from a grin to a faint smile.

**Hide the label sometimes.** During training, 10% of the time the label is replaced by a special "no label" input (the paper writes it `∅`). So one network learns two things: the noise given the label, `eps_theta(x_t, t, c)`, and the noise for any face at all, `eps_theta(x_t, t)`.

**Push away from "any face".** When sampling, ask the network both questions at every step and combine the answers (Eq. 6):

```
eps_guided = (1 + w) * eps_theta(x_t, t, c) - w * eps_theta(x_t, t)
           = eps_theta(x_t, t, c) + w * (eps_theta(x_t, t, c) - eps_theta(x_t, t))

  w      the guidance strength: 0 = just the conditional model, larger = follow the label harder
```

and use `eps_guided` wherever DDIM would use the predicted noise.

**Why that works.** The difference `eps_theta(x_t, t, c) - eps_theta(x_t, t)` is what knowing the label changes about the prediction. "Smiling" pulls the noise prediction one way, and that difference points from "any face" towards "a smiling face". Adding `w` more of it moves each step further towards smiling than the data alone would. The paper shows this difference is, up to sign and scale, the gradient of `log p(c | x_t)`: how much more likely the label becomes as `x_t` changes. Earlier work ("classifier guidance") trained a separate classifier on noisy images to get that gradient. Here it comes for free from the same network, hence *classifier-free*.

The price: the larger `w`, the less variety (faces asked for the same label look more alike), and at large `w` colours oversaturate because the push overshoots what real images look like.

You can see all of this on points in 2D. Three overlapping blobs of points, each with a class (colour). A tiny network learns them with this method's loss and is sampled from the same noise, asking for each colour in turn:

![toy](figures/toy.png)

Without a label (grey), samples cover all three blobs. With the label and `w = 0`, each colour mostly lands on its own blob, overlapping its neighbours as much as the data does (93% land nearest their own blob's centre, about as many as in the data). At `w = 1` the colours separate: 100% are nearest their own blob, pushed outwards, away from the other two. At `w = 3` they are pushed beyond their blobs and pile up against the edge of the [-1, 1] box the final samples are clamped to (the same clamp keeps pixels in range). That pile-up is what oversaturated colours are on faces.

Two conventions for the strength exist. The paper's `w` is used here: `w = 0` means no guidance. GLIDE, Stable Diffusion and most code use a "guidance scale" `s = 1 + w`, writing the same thing as `eps_theta(x_t, t) + s * (eps_theta(x_t, t, c) - eps_theta(x_t, t))`. Stable Diffusion's default `s = 7.5` is `w = 6.5`.

## How it differs from DDPM

| | DDPM | Classifier-free guidance |
|---|---|---|
| Network input | noisy face, step `t` | noisy face, step `t`, label `c` (or "no label") |
| Training | Algorithm 1 | the same, with the label hidden 10% of the time |
| Data | faces | faces and 6 of their CelebA labels |
| Network calls per sampling step | 1 | 2 (with and without the label) |
| Sampling | Algorithm 2 (or DDIM) | DDIM, with `eps_guided` in place of the predicted noise |
| Control | none | which attributes, and how strongly (`w`) |

The network is DDPM's UNet with one extra linear layer: the label vector becomes a vector the size of the time embedding and is added to it, so every block sees "how noisy" and "what to draw" together. "No label" is its own learned vector. Training is from scratch, with the same budget as DDPM, so the two can be compared.

## The code

[`guidance.py`](guidance.py) is the whole method:

| Paper | Code | What it does |
|---|---|---|
| Section 3.2, the conditional network `eps_theta(z, c)` | `GuidedUNet` | the shared UNet plus a label embedding, added to the time embedding; `null` is "no label" |
| Algorithm 1 | `loss` | DDPM's loss, with the label hidden with probability `p_uncond = 0.1` |
| Eq. 6, Algorithm 2 | `sample` | DDIM steps (as in [`ddim.py`](../ddim/ddim.py)) with `(1 + w) * eps(x, c) - w * eps(x)` |

[`data.py`](data.py) downloads CelebA with its labels and makes `data/celeba64_labelled.npy` and `data/celeba64_attrs.npy`, cropped exactly like [`shared/data.py`](../shared/data.py). [`train.py`](train.py) is DDPM's training loop with `guidance.loss`. [`figures.py`](figures.py) draws the figures on this page.

```bash
uv run python -m guidance.data       # once: CelebA with its 40 labels (1.4 GB download)
uv run python -m guidance.train      # 80k iterations, ~12 hours on an M5 Pro
uv run python -m guidance.figures
```

## What to look at

**Guidance on 2D points** (`toy.png`, above). Compare the `w = 0` panel with the data: the conditional model alone gives each class's blob, overlap included. Then watch the colours move apart as `w` grows, and pile up at the edge at `w = 3`.

**Same noise, different labels** (`attributes.png`). Each row starts from one noise; each column asks for a different label, at `w = 3`.

![attributes](figures/attributes.png)

- Within a row the face mostly stays the same person and only the asked-for part changes: the same woman gets sunglasses, blond hair, black hair or a hat. The noise picks the face, the label edits it.
- "No label" is not the same as "woman" (all zeros): all zeros is a real request (a woman without glasses, hat, ...), not "anything". In rows 3 and 4 "no label" gives a man.
- Asking for "man" on a face that is already a man (row 4) changes almost nothing; on a woman (row 1) it changes the person.
- Hats are the weakest: only about 5% of CelebA faces wear one, in many shapes, so the model draws odd ones.
- The second row's noise gives a broken face for most labels; a strong label (smiling, blond, or man + smiling + glasses) can still pull it into a face.
- Colours are stronger than in DDPM's samples: that is `w = 3`.

**Turning up `w`** (`strength.png`). The same noise and label, from `w = 0` (the conditional model alone) to `w = 8`.

![strength](figures/strength.png)

- At `w = 0` the label is already followed, but softly: in the "man, glasses" rows the second face is a woman with sunglasses; by `w = 4` it is clearly a man. In the first of those rows the thin glasses turn into sunglasses as `w` grows (in CelebA, sunglasses count as eyeglasses).
- Around `w = 1` to `4` the faces get sharper and the attribute clearer.
- By `w = 8` the colours oversaturate (the blond faces go yellow-white) and the faces get harsher (the second "man, glasses" face is half gone): the same overshoot as the pile-up at the edge in `toy.png`.

## Simplifications and limits

**Same as the paper.**

- One network for both the conditional and the unconditional model, trained by hiding the label with probability 0.1 (the paper tried 0.1, 0.2 and 0.5; 0.1 and 0.2 worked best).
- The guided noise prediction of Eq. 6, with the paper's `w`.
- DDPM's noise prediction, schedule and loss underneath.

**Different or scaled down.**

| | Paper | Here |
|---|---|---|
| Data | ImageNet 64x64 and 128x128, conditioned on the class (1 of 1000) | CelebA 64x64, conditioned on 6 yes/no attributes |
| Condition | one class label, embedded | a 0/1 vector, through one linear layer |
| Sampling | DDPM-style random steps (256 steps) | DDIM, 50 steps, `eta = 0` |
| Network, training | large ImageNet UNets, hundreds of thousands of iterations | the 9M UNet, 80k iterations at batch 64, as DDPM |
| Time input | continuous log-SNR `lambda` | DDPM's integer step `t` |

**Where it falls short.**

- Labels, not text. Six attributes, each yes or no. A 0 means "not", not "don't care": asking for `[0, 1, 0, 0, 0, 0]` asks for a smiling *woman without glasses, hat, blond or black hair*. There is no way to say "smiling, anything else".
- CelebA's labels are noisy: they were written by people, some are judgement calls (when is a smile a smile?), and some are simply wrong (a few women are labelled male; sunglasses count as eyeglasses). The model learns whatever the labels say.
- Attributes that rarely occur together in the data (a blond man in a hat) get few examples, so asking for them works less well.
- Two network calls per step: guided sampling takes twice as long as DDIM.
- Judged by eye; no FID or classifier scores.

**Next:** [latent diffusion](../latent_diffusion/) runs the same DDPM on a small autoencoder's latents instead of pixels.
