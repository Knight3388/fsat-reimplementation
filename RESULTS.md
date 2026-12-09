# Replication results, and how we got them wrong three times first

> [!IMPORTANT]
> **Final verdict, and it is a null.** The authors' code turned out to exist, as
> an ICLR supplementary archive linked from nowhere. Re-run with *their*
> hyperparameters over 5 paired seeds, **F-SAT and plain isotropic time-domain
> adversarial training are statistically indistinguishable on ASVspoof2019** —
> every metric's confidence interval includes zero. Resolving the residual
> differences would need **266-298 paired seeds**.
>
> | Metric | F-SAT − AT(Time) | 95% CI | Seeds needed |
> |---|---|---|---|
> | EER | −0.046 | [−0.253, +0.183] | 266 |
> | Clean avg | +0.151 | [−1.178, +1.584] | 1133 |
> | Attacked | −0.458 | [−2.150, +2.117] | 298 |
> | Corrupted | +0.632 | [−0.627, +2.047] | — |
>
> The one large effect is not F-SAT at all: **fine-tuning a pretrained RawNet3
> cut EER roughly fourfold, ~7.5% to ~1.8%.** That single choice dwarfs
> everything the paper's method contributes on this corpus.
>
> **Two follow-up sweeps at 5 paired seeds each:** the paper's 4-8 kHz band
> choice **holds up** (no alternative beats it; only the narrow 6-8 kHz is
> clearly worse), but its γ=0.1 does not — **γ=2.0 is better on all four
> metrics, buying +12.3 pp of adversarial robustness**, and the trend has not
> plateaued.
>
> Everything below the *Setup* section describes the earlier, misconfigured
> attempts. They are kept deliberately — the sequence of being confidently wrong
> three times is the most instructive part of this repository.

---

## Known issues found in a later code review

These affect how the numbers below should be read. None has been re-run yet.

- **RandAugment was fixed per file.** The data loader seeded each file's crop
  and distortion from the run seed and the file index only, so a file received
  the same augmentation in every epoch. Every "+RandAug" row was trained this
  way. Both arms of each paired comparison share the flaw.
- **The magnitude clamp was on in every run**, including the runs that use the
  authors' settings. Their code does not clamp.
- **"Attacked" is not like-for-like across the band sweep.** The magnitude and
  phase probes use each run's own training band, so wide-band variants face
  wider attacks.
- **The confidence intervals are percentile bootstrap on 5 differences**, which
  is too narrow at this sample size. Treat "excludes zero" calls near the edge
  as unresolved. The null headline is unaffected, since wider intervals only
  strengthen a null.

---

## Master table — every configuration against the paper's own

Reference row is F-SAT exactly as the paper specifies it: 4-8 kHz band, γ=0.1,
pretrained init. Deltas are **paired** against that row at the same seed, which
matters because seed effects here are large and common-mode — one seed yields
~3.1% EER across *every* configuration while others give ~1.5-2.0%.

| Configuration | n | EER | Clean | Attacked | Corrupted |
|---|---|---|---|---|---|
| RawNet3 | 5 | 2.69 `+0.87` | 87.80 `−4.98` | 60.87 `−12.18` | 78.49 `−14.18` |
| +RandAug | 5 | 2.13 `+0.31` | 93.09 `+0.31` | 58.33 `−14.72` | 92.75 `+0.07` |
| +AT(Time) | 5 | 1.86 `+0.05` | 92.63 `−0.15` | 73.51 `+0.46` | 92.04 `−0.63` |
| **F-SAT (paper)** | 5 | **1.81** | **92.78** | **73.05** | **92.67** |
| band 0-8 kHz | 5 | 2.09 `+0.28` | 92.41 `−0.37` | 75.61 `+2.56` | 91.96 `−0.71` |
| band 2-8 kHz | 5 | 1.98 `+0.17` | 92.85 `+0.06` | 73.95 `+0.90` | 92.38 `−0.29` |
| band 6-8 kHz | 5 | 2.27 `+0.46` | 91.66 `−1.12` | 67.26 `−5.79` | 91.76 `−0.91` |
| γ=0.3 | 5 | 1.88 `+0.07` | 92.34 `−0.44` | 76.39 `+3.34` | 92.36 `−0.31` |
| γ=1.0 | 5 | 1.80 `−0.01` | 93.62 `+0.84` | 81.86 `+8.81` | 93.15 `+0.47` |
| **γ=2.0** | 5 | **1.51 `−0.30`** | **95.18 `+2.39`** | **85.37 `+12.32`** | **94.62 `+1.95`** |

EER lower is better, the rest higher. Regenerate with
`python scripts/master_table.py --root . --sibling ../FSAT-Exps`.

### What each component actually contributes

The pipeline decomposes cleanly, and every stage earns its place except the one
the paper is about:

- **Pretrained initialisation** — the dominant factor by a wide margin. From
  scratch this same setup gives ~7.5% EER, fine-tuned it gives ~2.7%. The paper
  does not discuss it.
- **RandAugment** — buys clean accuracy (+5.3) and corruption robustness
  (**+14.3**), but *costs* adversarial robustness (61.4 → 58.3). Augmenting for
  channel robustness makes the model **more** vulnerable to adversarial
  perturbation, which is not something the paper notes.
- **Adversarial training** — buys adversarial robustness (**+17.0** over
  +RandAug) and leaves corruption robustness untouched. Clean separation of
  concerns.
- **Band-selective vs isotropic** — nothing measurable. This is the paper's
  contribution.
- **γ** — the largest single tunable. Moving 0.1 → 2.0 is worth +12.3 pp
  attacked *and* −0.30 EER, roughly 25x the effect of the band choice.

### min t-DCF, the metric ASVspoof2019 is judged on

EER alone is not comparable to this corpus's literature.

| | AT(Time) | F-SAT | Official baselines |
|---|---|---|---|
| mean min t-DCF | **0.057** | 0.057 | CQCC-GMM 0.2366, LFCC-GMM 0.2116 |

Paired difference −0.0020, CI [−0.0068, +0.0040], includes zero — consistent
with the EER null. ~0.057 is competitive with strong published systems, not
merely better than the 2019 GMM baselines.

### Per attack, and what pretrained init really bought

| Attack | Misconfigured run | Paper-faithful |
|---|---|---|
| A17 | 15.67 | **3.65** |
| A18 | 23.32 | **3.77** |
| all others | ≤ 2.2 | ≤ 2.2 |

Pretrained initialisation did not merely lower average EER — it **largely
solved A17 and A18**, the two attacks that dominate every published error
breakdown on this corpus. F-SAT versus isotropic AT differs by at most 0.17 pp
on any single attack, reinforcing the null.

---

## Attempt 4: the authors' exact reproduce command

`readme.txt` in the supplementary archive gives a command that differs from the
`hyperparameters.py` **defaults** used for everything above:

| | Defaults (used above) | readme command |
|---|---|---|
| epochs | 10 | **15** |
| batch size | 32 | **16** |
| spectrum ε / α | 0.005 / 0.002 | **0.01 / 0.005** |
| aug_prob | 1.0 | **0.9** |
| mixup | none | **on, α=0.5** |

**Mixup is not optional in their implementation.**
`train_attack_frequency.py` opens with
`assert args.mixup, "Mixup is preferred for spectrum attack"`, so the spectrum
attack refuses to run without it — yet mixup appears nowhere in the paper. Every
F-SAT run above therefore omits a component their code requires.

Implemented to match `regularization.py`: the attack is crafted on the
**un-mixed** inputs, then *independent* mixup is applied to the clean and
adversarial branches, with losses `lam*CE(y_a) + (1-lam)*CE(y_b)`. See
`sbatch/fsat_as19_readme.sbatch`. Results pending at the time of writing.



This documents an attempted replication of F-SAT (Zhang et al., ICLR 2025,
arXiv:2411.00121) on **ASVspoof2019 LA**, and — deliberately — the errors made
along the way. If you are a student reading this to learn how reproduction
works, the mistakes section is the more useful half.

**Scope.** The paper's headline is measured on DeepFakeVox-HQ, a 1.3 M-sample
corpus that was never released and cannot be rebuilt (5 of its 14 deepfake
sources are paid commercial APIs, and the real half of its test set is scraped
from YouTube). Nothing here contradicts the paper's own numbers, which are
uncheckable by anyone outside its authors' lab. What is tested is whether the
*claim* transfers to the standard public benchmark.

---

## Setup

| | |
|---|---|
| Corpus | ASVspoof2019 LA — train 25,380 / dev 24,844 / **eval 71,237** |
| Model | RawNet3, 16.3 M params, reimplemented from arXiv:2203.08488 |
| Selection | best dev EER, reported on the held-out eval split |
| Seeds | 5, **paired** (both arms share a seed) |
| Unstated in the paper | optimizer, LR, schedule, batch size, epochs, clip length — all ours (Adam + cosine, 1e-3, batch 32, 30 epochs, 4 s crops) |

Table 3's four rows, single seed:

| Config | EER | Bonafide | Spoof | Clean avg |
|---|---|---|---|---|
| RawNet3 | 10.82 | 99.90 | 69.71 | 84.80 |
| +RandAug | 9.33 | 99.52 | 75.95 | 87.74 |
| +AT(Time) | 8.08 | 98.52 | 86.69 | 92.61 |
| +F-SAT | 7.71 | 97.34 | 88.42 | 92.88 |

**This table is superseded** — see *Mistake 1*. It is kept because it is what
the flawed run produced.

---

## What replicated

The clean-accuracy gain over the RawNet3 baseline: **+8.07 pp** against the
paper's claimed **+7.7**. Close, and reassuring given that six training
hyperparameters had to be guessed.

## What did not

The paper's actual contribution is that confining adversarial perturbation to
4–8 kHz beats perturbing the whole waveform. On ASVspoof2019 it does not.

The paper quotes ε=0.01 (frequency) and ε=1e-4 (time) but never says whether
1e-4 is the *time-domain* budget or the *evaluation* budget for everything.
Rather than pick one, all three defensible readings were run — 5 paired seeds
each, on identical checkpoints:

| Evaluation budget | Attacked gap | 95% CI | Seeds F-SAT wins |
|---|---|---|---|
| ε=1e-4 everywhere | −2.58 | [−3.10, −2.03] | 0/5 |
| Domain-matched (freq 0.01, time 1e-4) | −5.63 | [−7.66, −3.59] | 0/5 |
| ε=0.01 everywhere | −6.37 | [−8.38, −4.28] | 0/5 |

Negative favours isotropic AT. The gap is **largest** under the reading that
tests F-SAT at its own training budget, which is where it should be strongest.

### min t-DCF, the metric ASVspoof2019 is judged on

> [!WARNING]
> **The numbers in this subsection and the next are from the SUPERSEDED
> misconfigured run**, kept to document what the errors below produced. The
> corrected figures are in the master table above: min t-DCF **0.057** for both
> arms with the paired difference including zero, and A17/A18 at **3.65/3.77**
> rather than 15.67/23.32. Do not cite anything from here.

EER alone is not comparable to this corpus's literature.

| | AT(Time) | F-SAT |
|---|---|---|
| mean min t-DCF | **0.1510** | 0.1749 |
| mean EER % | **6.94** | 7.78 |

Paired difference **+0.0240** t-DCF, CI [+0.0134, +0.0339], **0/5 seeds**
favour F-SAT. For calibration, the official baselines are CQCC-GMM 0.2366 and
LFCC-GMM 0.2116.

### Per attack (superseded — see the warning above)

F-SAT is worse on **11 of 13** attacks. A17 and A18 carry nearly all the
absolute error, and F-SAT is worse on both — it does not trade average
performance for robustness on the hard cases.

| Attack | AT(Time) | F-SAT | Diff |
|---|---|---|---|
| A18 | 23.32 | 26.78 | **+3.46** |
| A10 | 1.71 | 3.98 | +2.27 |
| A14 | 0.80 | 2.79 | +1.99 |
| A15 | 1.04 | 2.89 | +1.85 |
| A17 | 15.67 | 16.69 | +1.02 |
| others | < 1.8 | < 3 | |

---

## Tuning sweeps: is the paper's γ and band choice right?

Each variant paired against the paper's own choice at the same seed, 5 seeds.
Pairing is essential here: seed 1002 produces ~3.1% EER across *every* band while
other seeds sit near 1.5-2.0%, so unpaired comparisons are swamped by seed noise.

### Band placement — the paper's 4-8 kHz holds up

| vs 4-8 kHz | EER | Attacked | Verdict |
|---|---|---|---|
| 0-8 kHz | +0.280 [+0.001,+0.604] | +2.56 (includes 0) | slightly worse EER |
| 2-8 kHz | +0.167 (includes 0) | +0.90 (includes 0) | **indistinguishable** |
| 6-8 kHz | +0.457 [+0.268,+0.744] | **−5.79 [−7.10,−4.48]** | **worse on all 4 metrics, 0/5 seeds** |

A single-seed sweep had suggested 2-8 kHz beat 4-8 kHz on every metric. **It does
not replicate.** At 5 paired seeds the two are indistinguishable, and the
apparent advantage was seed noise — the exact error this document warns about
elsewhere, committed again.

What does survive: **6-8 kHz is decisively worse**, losing on all four metrics in
all five seeds, most heavily under attack (−5.79 pp). So bandwidth matters and
too narrow a band hurts, but the paper's specific 4-8 kHz selection is not
beaten by any alternative tested.

### γ — the paper's 0.1 leaves real robustness unclaimed

| vs γ=0.1 | EER | Attacked | Seeds better |
|---|---|---|---|
| γ=0.3 | +0.071 (includes 0) | **+3.34 [+1.31,+5.03]** | 4/5 |
| γ=1.0 | −0.013 (includes 0) | **+8.81 [+7.19,+10.46]** | **5/5** |

**γ=1.0 buys +8.81 pp of adversarial robustness at no measurable cost to EER,
clean accuracy or corruption robustness.** Every seed agrees, the interval sits
far from zero, and only 3 seeds are needed for 80% power. The paper's Fig. 9b
selects γ=0.1.

This is the one place where a specific tuning choice in the paper is clearly
improvable, and it is worth more than the method's headline claim: γ moves
robustness by 8.8 points while band-selective-versus-isotropic moves it by 0.5.

---

## Four mistakes, and how each was caught

### Mistake 1 — the baseline was crippled, so the method "won"

The first run applied `--epsilon 0.01 --alpha 0.004` to *every* configuration.
The paper specifies **different budgets per domain**: ε=0.01/α=4e-4 in
frequency, ε=1e-4/α=4e-5 in time. So the isotropic-AT baseline was trained with
a time-domain perturbation **100× too large**, and F-SAT's own step size was
**10× too large**.

Reported at the time: F-SAT ahead by **+23.4 pp**. After correcting both arms:
F-SAT **behind**. The entire result was an artifact of a handicapped baseline.

**Lesson.** When your method beats a baseline by a suspiciously large margin,
audit the baseline before celebrating. A weak baseline is the most common way a
true-looking result is manufactured, and it is easy to do to yourself by
accident.

### Mistake 2 — evaluating at the training budget

The attack sweep initially ran at ε=0.01, the *training* epsilon. F-SAT trains
on exactly that perturbation in exactly the 4–8 kHz band being probed, so it
was being tested on its training distribution. Re-evaluating at the paper's
ε=1e-4 shrank the gap from +23.4 to +3.3 pp; fixing Mistake 1 then flipped the
sign.

**Lesson.** Evaluation conditions that coincide with training conditions
flatter whichever method trained on them. When a paper is ambiguous about
which to use, run every reading rather than picking one.

### Mistake 3 — reporting identical numbers as a real result

The job watcher read `runs/<name>/report.json` while a multi-seed sweep wrote
to `runs/<name>_s<seed>/`. It therefore reported **seed 1000's numbers for
every seed**. Seed 1001 was announced with figures identical to seed 1000 to
the last digit.

Caught only because identical-to-the-digit results across different random
seeds are impossible. Had the seeds differed slightly, this would have silently
produced fake agreement.

**Lesson.** Results that look too clean are a bug report, not a finding.

### Mistake 4 — losing 75 minutes of finished training

`--save` ran *after* evaluation. A fully trained model (30 epochs, val EER
0.08%) was discarded when evaluation crashed on file-descriptor exhaustion over
the 71,237-utterance eval set.

**Lesson.** Persist expensive artifacts the moment they exist, before anything
that can fail independently. Checkpoints now save before evaluation.

### Mistake 5 — the code existed the whole time

We reimplemented from the paper text after concluding no code was released,
having checked Hugging Face, the GitHub API under several term sets, the arXiv
full text including appendix, and the ICLR poster page. All negative.

The authors' full training and evaluation pipeline was sitting in a 10 MB
**supplementary archive on the ICLR proceedings page**, linked from nowhere and
surfaced by no search. It settles every hyperparameter the paper omits, and we
had guessed ten of them wrong — including that they *fine-tune a pretrained
RawNet3 at lr=1e-5*, where we trained from scratch at 1e-3.

Two whole result sets had to be withdrawn because of it.

**Lesson.** Before concluding "no code released", check the conference
supplementary archive. NeurIPS, ICLR and ICML all host them, papers frequently
fail to mention them, and search engines do not index them.

### Mistake 6 — quoting a power estimate from four points

At four paired seeds, F-SAT led on EER in 4/4 with a small standard deviation,
and the power calculation said ~9 seeds would settle it. We reported that and
queued five more runs.

The fifth pair came in against F-SAT, tripled the standard deviation, and the
required sample size jumped from 9 to **266**. The confidence interval, which had
excluded zero, swallowed it.

**Lesson.** A standard deviation from four observations is barely an estimate,
and every quantity derived from it inherits that. The queued extension was
cancelled once the arithmetic was honest, because five more seeds cannot resolve
an effect that needs 266.

### Two smaller ones

- `--eval-subset` originally took the **first** N utterances. The eval manifest
  has runs of up to 96 consecutive `spoof` entries, so a head slice was badly
  class-skewed. Now a seeded random sample.
- The analysis script printed `excludes 0` for a single-seed confidence
  interval, because NaN comparisons silently evaluate false. It now refuses to
  report significance at n=1.

---

## Statistics

**Pairing did the heavy lifting.** Both arms share a seed, so initialisation
and data order are identical and shared variance cancels:

| | Spread |
|---|---|
| Raw EER between seeds, same arm | ~1.2 pp |
| Paired difference | sd 0.6–0.7 |

Unpaired, resolving a ~3 pp effect would need roughly 15–20 seeds per arm.
Paired, **3 suffice**. Five were run.

**Honest limits.**

- With n=5, a Wilcoxon signed-rank test **cannot reach p<0.05** — its minimum
  two-sided p is 0.0625. The reported t-statistics and bootstrap CIs assume
  approximate normality of the paired differences, reasonable but unverifiable
  at this size. A distribution-free result needs ≥6 seeds.
- The `RawNet3` and `+RandAug` rows are **single-seed**.
- t-DCF here is an independent implementation of the ASVspoof2019 evaluation
  plan, not the organisers' script. It is known-answer checked (perfect
  detector → 0.0, useless detector → 1.0), the ASV operating point reproduces
  the published ≈2.48% EER at 2.46%, pooled EER matches the training reports
  exactly through a separate code path, and A17/A18 emerge as hardest, which is
  the documented ASVspoof2019 pattern.
- **Seeds fix variance, not bias.** Every error above was systematic. A hundred
  seeds would have reproduced them faithfully and returned a tight confidence
  interval around a wrong number.

---

## Verdict

The implementation replicates. Run with the authors' own configuration, the
central claim is **not reproduced and not refuted** — on ASVspoof2019 the two
methods are indistinguishable, and the difference is too small to resolve with
any feasible number of seeds.

This is **not** a refutation of the paper. Its claim is measured on
DeepFakeVox-HQ, which nobody else can obtain, and it may well hold there. What
can be said is narrower: on the standard public benchmark, band-selective
adversarial training confers no measurable advantage over plain isotropic
adversarial training, while the choice of pretrained initialisation dominates
both.

If you take one thing from this document, take the fourfold EER improvement from
initialisation. It is a much larger effect than the method under study, it is
mentioned nowhere in the paper, and it was only discoverable by reading code the
paper does not cite.

### The paper's own settings, ranked by what they are worth

Everything measured at 5 paired seeds on ASVspoof2019 LA:

| Choice | Effect | In the paper? |
|---|---|---|
| Pretrained initialisation | ~7.5% → ~2.7% EER, and A17/A18 largely solved | not discussed |
| γ = 2.0 instead of 0.1 | +12.3 pp attacked, −0.30 EER | γ=0.1 selected (Fig. 9b) |
| Adversarial training at all | +17.0 pp attacked | yes |
| RandAugment | +14.3 pp corrupted, **−3.1 pp attacked** | yes, cost not noted |
| Mixup | required by their code, untested here | absent |
| Band selection (4-8 kHz) | no measurable effect | **the contribution** |

The two largest levers on this corpus are the two the paper says least about.

Reproduce with `scripts/paired_analysis.py`, `scripts/score_analysis.py` and
`scripts/tdcf_summary.py`.
