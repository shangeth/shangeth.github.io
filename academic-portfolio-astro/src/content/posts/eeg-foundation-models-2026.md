---
title: "Brain Foundation Models: Converged Architectures, Unsettled Benchmarks"
date: "2026-12-14"
description: "Architectures converged on masked reconstruction and RVQ tokenization this year. The benchmarks measuring whether any of it beats a simpler baseline still disagree with each other."
tags:
  - "EEG"
  - "Foundation Models"
  - "Neural Codecs"
  - "Self-Supervised Learning"
  - "BCI"
---

[![Cite this work](https://img.shields.io/badge/Cite-BibTeX-yellow.svg)](#citation)

## Meta's Universal Brain Model, and the question it should raise

Meta FAIR closed out 2026 with the one release in this field a general reader might actually have heard of. The [Universal Brain Model](https://aidemos.atmeta.com/universal-brain/blog/) (UBM) is a single transformer encoder jointly pretrained across five recording modalities: EEG, MEG, intracranial EEG (iEEG), fMRI, and fNIRS. The pretraining objective is stated precisely in the paper: 75% masking of the input combined with stimulus prediction, with four distinct adaptation strategies offered downstream, linear probing, attentive probing, LoRA, and full finetuning, rather than a single head bolted on afterward. The scale is real: 113,000 hours of recordings, 526 studies, more than 35,000 people.

On Meta's own [NeuralBench](https://facebookresearch.github.io/neuroai/stable/neuralbench), UBM ranks #1 of roughly 60 compared models on all five device types in aggregate. On the paper's clinical benchmarks specifically, it reports 75% sensitivity for seizure detection at one false alarm per hour against 60% for SeizureTransformer, a result the authors describe as statistically significant across the full 34-patient cohort (Wilcoxon p=0.03), plus 79% balanced accuracy on sleep staging.

That aggregate ranking hides something the paper's own numbers already admit, not a criticism invented here: broken out by device type within the Clinical task category, UBM is not first on EEG, MEG, or iEEG. [NeuroRVQ](https://arxiv.org/abs/2510.13068) beats it on EEG, handcrafted features beat it on MEG, and [BrainBERT](https://arxiv.org/abs/2302.14367) beats it on iEEG. UBM is first only on fNIRS clinical tasks. First in aggregate, third-to-ninth on individual device categories within Clinical tasks: that gap is the argument this whole post keeps running into, stated here before a single benchmark paper has even come up.

Two caveats belong here, before any conclusion. First, Meta's own ablation shows the gain from joint multimodal pretraining was small and non-significant on EEG specifically, roughly +0.5 points, well behind the significant +2.9 for MEG and +1.4 for iEEG; only fMRI did worse, losing ground at −0.3, the one device where joint pretraining actually cost performance. EEG's own contribution to the showcase is, by the paper's accounting, marginal. Second, and the sharpest version of this tension in the whole piece: Meta's own public blog foregrounds an 82% seizure-detection figure. That number is real, but it is the paper's weaker, non-significant result, drawn from a 9-patient subgroup absent from pretraining (p=0.27 and p=0.08, neither significant), not the paper's own stronger, significant, full-cohort 75% finding. The marketing layer and the evidence layer inside the same release disagree about which of the model's own numbers is the headline.

That is the test every other claim in this post gets held to: not whether a model works in some evaluation somewhere, but whether it beats a simpler baseline under the kind of scrutiny UBM's own clinical appendix applies to itself.

<!-- FIGURE PLACEHOLDER: A horizontal timeline from January to December 2026 plotting release dates for REVE, DeeperBrain, CodeBrain (ICLR 2026), MENDR (NeurIPS 2026), the four benchmarks (NeuroAtlas, NeuralBench-EEG, EEG-Arena, EEG-Bench), and UBM (December), visually establishing a crowded, fast-converging field before the prose argues the same point. -->

## One architecture, four benchmarks, no consensus

If UBM is the one result a casual reader has seen, the four benchmark papers below are what should actually settle whether any EEG foundation model is worth deploying over something simpler. They don't settle it. They disagree with each other precisely enough that the disagreement itself, not any single number, is the finding.

[NeuroAtlas](https://www.alphaxiv.org/abs/2605.14698.md) (Kontras et al., KU Leuven and MIT, NeurIPS 2026) is the largest of the four by raw scale: 42 datasets, roughly 260,000 hours, 20 models across 29 variants, evaluated under a unified, frozen-encoder linear-probe protocol with clinically grounded metrics. Its headline finding is specific: EEG-specific foundation models do not consistently outperform general-purpose time-series foundation models, and supervised sequence models still lead sleep staging. The paper's own language for why matters here: NeuroAtlas states that this advantage is largely attributable to the sequence models' architectures, which encode inter-epoch temporal context, or, in its own alternate phrasing, that EEG-specific pretraining is less decisive for sleep staging than architectural design factors. Either phrasing is the paper's claim about sleep staging specifically, not a general case against pretraining.

[NeuralBench-EEG](https://arxiv.org/abs/2605.08495) (Banville et al., Meta) — the paper behind the same NeuralBench project already cited in the opening section — is the benchmark infrastructure sitting behind Meta's own UBM claims: 36 tasks, 94 datasets, 9,478 subjects, more than 13,600 hours, evaluated against 8 task-specific baselines and 6 foundation-model architectures. Its own stated finding is more sober than UBM's public framing: current EEG foundation models "only marginally outperform task-specific baselines." That matters because it is a tension inside the same organization's own release story, not an external critique.

[EEG-Bench](https://arxiv.org/html/2512.08959v1) (ETH Zurich, Kastrati et al.) standardizes 14 clinical datasets into 11 tasks, and it is the source this post draws its most concrete, citable numbers from. LaBraM leads abnormal-EEG detection at 0.838 balanced accuracy but scores only 0.565 on epilepsy, worse than BENDR's 0.740 and Neuro-GPT's 0.734, and a near-chance 0.192 on sleep staging, against roughly 0.66 for simple baselines on that same task. Those four numbers, stated together, are what makes "no single model wins everywhere" a fact about this specific literature rather than a general hedge.

[EEG-Arena](https://arxiv.org/abs/2609.32743) (Chen, Peng, Qin, Liu, Yang, Tan, & Wu) is the outlier, and it should be named as one rather than averaged in with the rest: 30 EEG foundation models against 25 supervised baselines, 57 tasks across 23 datasets, more than 20,000 evaluations spanning five protocols. It reports the opposite conclusion from the three benchmarks above: foundation models outperform strong task-specific supervised baselines on most evaluated tasks, particularly under non-bipolar electrode settings. It adds two mechanistic claims on top of that headline: pretraining-data scale, not parameter count, is what correlates with the gains, and channel-flexible foundation models beat channel-constrained ones across most channel configurations.

The explanation is not evaluation protocol, at least not in the obvious way. NeuralBench-EEG and EEG-Bench both finetune their foundation models end to end, the regime that should favor pretrained models over a frozen probe, and both still land on the skeptical side; NeuroAtlas's frozen-probe protocol lands there too. Protocol doesn't explain that three-way agreement. But it can't be ruled out as EEG-Arena's own differentiator either: the one benchmark reporting the opposite never actually states which adaptation mode its headline comparison uses. What's left is a weaker claim than a clean explanation: the four benchmarks differ in models, datasets, and how transparently they report their own methods, and any of those could be driving the disagreement.

| Benchmark | Scale | Protocol | Headline finding |
|---|---|---|---|
| NeuroAtlas | 42 datasets, ~260,000 hours, 20 models / 29 variants | Frozen-encoder linear probe | EEG-specific FMs do not consistently beat general-purpose time-series FMs; supervised sequence models still lead sleep staging |
| NeuralBench-EEG | 36 tasks, 94 datasets, 9,478 subjects, 13.6k+ hours, 8 task-specific + 6 FM architectures | Comparative, task-specific vs. FM, full finetuning | FMs "only marginally outperform task-specific baselines" |
| EEG-Bench | 14 clinical datasets standardized into 11 tasks | Comparative, classical ML vs. FMs, full finetuning | No single FM wins everywhere |
| EEG-Arena | 57 tasks, 23 datasets, 30 FMs vs. 25 supervised baselines, 20,000+ evaluations, five protocols | Five protocols, frozen-probe and finetune mixed; headline protocol's own adaptation mode unspecified | FMs outperform supervised baselines on most tasks, particularly under non-bipolar settings |

The pattern across those four numbers is not that LaBraM is a bad model. It is that the same model's ranking swings from best-in-class to worse than two competitors to near-chance depending on the task, inside one benchmark's own protocol. That swing belongs to the whole literature, not to one architecture.

## What a 2026 EEG foundation model actually is, mechanically

Set the benchmark disagreement aside for a section and look at what these models actually are. Strip away the leaderboard framing, and nearly every serious 2026 entry is the same recipe: a transformer backbone pretrained with some version of masked reconstruction over patched or tokenized EEG. The one place that recipe has to do real engineering work, differently in every paper, is channel-agnosticism: handling the fact that EEG hardware varies in electrode count, montage, and sampling rate across every dataset a pretraining corpus might include.

### LaBraM: the common ancestor

[LaBraM](https://arxiv.org/html/2405.18765v1) (Jiang et al., 2024) is the reason the rest of this section can be short. Its architecture has three named components: channel-based patching of the raw signal, a neural-codebook tokenizer that vector-quantizes each patch, and a masked EEG modeling objective trained on more than 2,500 hours of recordings. Nearly every 2026 model discussed below shares this masked-reconstruction recipe at some level, even where the specific tokenizer mechanism differs, which is why it gets the fullest treatment here rather than a quick mention.

A common misstatement of this objective, mean-squared-error regression, actually belongs to an earlier stage of the pipeline. MSE applies when LaBraM first trains its own tokenizer, regressing Fourier amplitude and phase. The backbone's actual pretraining objective is cross-entropy classification of masked patches against the already-learned VQ-codebook indices: a softmax over codebook indices, via a linear classifier, at every masked position. Given input patches x, a masked subset M, and model f, the objective minimizes

$$L_{\text{MEM}} = \sum_{i \in M} \text{CE}\big(f(x_{\setminus M})_i,\; c_i\big)$$

where c_i is the ground-truth codebook index at position i. Every later reference to "the masked-reconstruction objective" below points back to this equation rather than restating it.

### Scaling the recipe: REVE and DeeperBrain

[REVE](https://arxiv.org/abs/2510.21585) (El Ouahidi, Lys, Thölke, Farrugia, Pasdeloup, Gripon, Jerbi, & Lioi) scales the LaBraM recipe up and generalizes the hard part. Its 4D positional encoding, three spatial coordinates per electrode plus time, lets a single encoder handle arbitrary channel counts, montages, and recording lengths without a separate architecture per hardware configuration. It is pretrained via masked autoencoding on more than 60,000 hours across 92 datasets and roughly 25,000 subjects, one of the largest EEG pretraining corpora reported to date, and the authors claim SOTA on 10 downstream tasks (motor imagery, seizure detection, sleep staging, cognitive load, emotion) with little or no finetuning. REVE's dataset list and 200 Hz preprocessing recipe were later reused wholesale by the EEGDash Corpus, discussed further below.

[DeeperBrain](https://arxiv.org/abs/2601.06134) (Wang, Zhao, Zhou, Kang, Li, & Pan) bakes two neurophysiological priors directly into the architecture rather than hoping the model learns them: a volume-conduction-aware 3D channel encoder, and a temporal encoder built from oscillatory and exponential bases meant to capture slow neural adaptation. Pretraining combines two named objectives. Masked EEG Reconstruction handles local signal fidelity; Neurodynamics Statistics Prediction forces the model to predict interpretable order parameters directly, spectral power, connectivity, cross-frequency coupling, and complexity. Both terms are Smooth L1 losses, combined as

$$L = \lambda_{\text{MER}} \, L_{\text{MER}} + \lambda_{\text{NSP}} \, L_{\text{NSP}}$$

with both weights set to 1.0 in the paper's configuration. DeeperBrain reports its clearest edge under frozen-probe evaluation, which the authors present as evidence of what they call "intrinsic universality." It also connects back to the previous section: frozen-probe superiority is the same evaluation regime NeuroAtlas uses to argue foundation models don't clearly win. Both of the paper's arXiv versions already report competitive, finetuned results alongside the frozen-probe ones, so DeeperBrain should not be read as frozen-probe-only at all.

### Channel-agnosticism, three different ways

REVE's positional-encoding approach, baking electrode layout into the input representation itself, is one answer to the channel-agnosticism problem. Two more 2026 entries answer it structurally differently, so this section compares the two directly rather than introducing them as two more models from scratch.

[MENDR](https://neurips.cc/virtual/2026/poster/149502) (Chen, Nnamdi, Marteau, Tan, Tamo, & Wang, NeurIPS 2026) represents each EEG window as an electrode covariance matrix, maps it into tangent space via a Log-Euclidean transform, and projects it through a Perceiver-style bottleneck, the paper's own term, down to 32 "virtual electrodes." Pretrained on TUH, it matches the best comparator on seizure and abnormality AUROC with a spatial encoder the authors report as 2.6 to 21 times smaller than the backbones of the models it's compared against. It trails the best comparator by 0.03 to 0.06 weighted F1 on four other tasks. That's an honest trade-off, not a clean win, and both numbers matter more than a single flattering ratio would.

[BrainOmni](https://arxiv.org/pdf/2505.18185) (Xiao, Cui, et al., NeurIPS 2025) answers the same problem with a sensor-layout-aware "BrainTokenizer" that explicitly models each recording device's layout, orientation, and sensor type, feeding masked token-prediction pretraining on long sequences totaling roughly 1,997 hours of EEG and 656 hours of MEG. It is the clearest non-Meta precedent for cross-device "brain," not just EEG, modeling, and its one genuinely multimodal result is distinct from simply having a larger combined dataset: the authors report gains from joint EEG+MEG training specifically over either modality trained alone, though the EEG-side gain specifically is small and sits within the paper's own reported standard deviation, so the result leans more on the MEG-side evidence than the EEG-side.

<!-- FIGURE PLACEHOLDER: A three-panel architecture diagram contrasting the three channel-agnosticism approaches: (a) REVE's 4D positional encoding baked into the input over an electrode grid, (b) MENDR's covariance-matrix-to-tangent-space-to-Perceiver-bottleneck pipeline collapsing to 32 virtual electrodes, (c) BrainOmni's sensor-aware BrainTokenizer handling two distinct device types, EEG and MEG. -->

### CodeBrain: decoupling the tokenizer from the backbone

[CodeBrain](https://arxiv.org/abs/2506.09110) (Ma, Wu, Lin, Xing, Liu, Jia, & Feng, ICLR 2026) splits tokenization into two named stages. A "TFDual-Tokenizer" splits EEG into separate discrete temporal and frequency token streams rather than one shared codebook, motivated explicitly by interpretability: individual tokens are meant to be linkable to candidate neural events or spectral rhythms. The second stage, a multi-scale "EEGSSM," combines structured global convolution with sliding-window attention, motivated by the brain's small-world topology. The paper reports a scaling-law analysis and an interpretability evaluation across 8 downstream tasks and 10 datasets, including under distribution shift.

CodeBrain already treats tokenization as something decoupled from the backbone, trainable and reasoned about on its own terms. The next section makes that modularity explicit and literal, borrowing it almost unchanged from speech codecs.

## EEG rediscovers the speech-codec playbook

The next five papers are where a speech-codec background does real interpretive work, because the move being made is not a vague analogy. It is residual vector quantization, the exact technique underlying EnCodec and SoundStream, applied directly to EEG.

### BioCodec: RVQ, straight from EnCodec and SoundStream

[BioCodec](https://arxiv.org/html/2510.09095v1) applies residual vector quantization to raw EEG the way [EnCodec](https://arxiv.org/abs/2210.13438) applies it to raw audio: an encoder first maps the waveform into latent embeddings, and RVQ discretizes those embeddings, not the raw samples themselves, turning the signal into discrete latent sequences. Pretraining scale is stated as "thousands of EEG hours." The authors report that the same method transfers to EMG.

The quantization structure is the standard residual form. Given a latent z, set r_0 = z, and at each stage i select the nearest codeword,

$$c_i = \arg\min_k \lVert r_{i-1} - e_k^{(i)} \rVert, \qquad r_i = r_{i-1} - e_{c_i}^{(i)}, \qquad \hat{z} = \sum_i e_{c_i}^{(i)}$$

What is genuinely interesting, and a sharper hook than the generic reconstruction-plus-commitment form a speech-codec reader might expect, is the loss BioCodec actually optimizes. It is a three-term weighted sum,

$$L = \lambda_t L_{\text{temporal}} + \lambda_f L_{\text{spectral}} + \lambda_w L_{\text{commitment}}$$

where L_temporal is a Huber loss (β=0.7) on the raw waveform, L_spectral is a multi-scale STFT loss (L1 and L2 over log-magnitude, plus cosine and sine terms), and L_commitment is the usual stop-gradient squared error between a residual and its assigned codeword, with the paper's own weights λ_t=0.2, λ_f=1.0, λ_w=0.25. BioCodec deliberately omits the adversarial, GAN-based loss that EnCodec and [SoundStream](https://arxiv.org/abs/2107.03312) both rely on. That is a specific, citable departure from the audio-codec lineage, not an oversight, and a better illustration of what a speech-codec background actually catches here than a generic equation would be.

BioCodec is subsequently reused as a frozen, shared tokenizer by BrainCodes, below. That reuse is the clearest evidence in this literature of codec-style modularity, train once, consume everywhere, the same property that made EnCodec and SoundStream infrastructure rather than one-off papers in speech.

### NeuroRVQ: fixing single-scale RVQ's blind spot

[NeuroRVQ](https://arxiv.org/abs/2510.13068) argues that single-scale RVQ tokenizers of the BioCodec kind lose high-frequency detail, and combines multi-scale feature extraction with hierarchical RVQ codebooks, the same residual-quantization structure above but hierarchical across scales, to recover it. Its decoder reconstructs the Fourier spectrum, specifically log-amplitude and sine/cosine phase, rather than the raw waveform, a design choice the paper attributes to the unstable training that comes from reconstructing raw EEG directly. The framing is the direct EEG analogue of codec-fidelity benchmarking in speech, offered as an analogy rather than a claim that NeuroRVQ uses PESQ- or STOI-style metrics specifically.

### BrainCodes: a frozen tokenizer and a 1.9M-parameter consumer

[BrainCodes](https://microsoft.github.io/BrainCodes/) (Avramidis, USC; Tashev & Emmanouilidou, Microsoft Research) consumes BioCodec's frozen, VQ-based tokenizer wholesale: 6 residual codes per channel collapsed into a 128-dimensional embedding. On top of that frozen input it trains a 3-layer factorized time-channel U-Net, using 3D rotary positional encodings of electrode location for montage-agnosticism. Its pretraining objective is cross-entropy prediction of masked code indices, plus an auxiliary task predicting injected synthetic oscillatory bursts.

That objective sounds, on first read, like a departure from LaBraM's. It isn't, once LaBraM's own objective is correctly stated as cross-entropy over its own VQ-codebook indices, exactly as written above. BrainCodes and LaBraM use the same loss type. The real, nameable distinction is provenance, not loss function: LaBraM trains and uses its own jointly associated VQ tokenizer end-to-end, while BrainCodes consumes a frozen, externally pretrained RVQ tokenizer built for a different purpose and reused wholesale. Same discrete cross-entropy objective, but consuming someone else's frozen codebook instead of training its own: that's "train once, consume everywhere" in one sentence.

BrainCodes is deliberately lightweight, smaller than the four models it benchmarks against (BIOT, LaBraM-Base, CBraMod, REVE-Base): roughly 1.9 million trainable parameters, pretrained on more than 800 hours from more than 1,000 participants. The authors scope it explicitly: it is released for neuroscientific research and "not intended to support clinical, diagnostic, or other high-impact decisions about individuals." That kind of explicit scoping sets a good example, in contrast with Muse's unscoped marketing claims discussed near the end.

<!-- FIGURE PLACEHOLDER: A pipeline diagram showing raw EEG flowing into BioCodec's frozen RVQ tokenizer, producing discrete code indices, which then feed BrainCodes' time-channel U-Net for masked-code-index prediction, visualizing the "train once, consume everywhere" modularity claim directly. -->

### DAC-MC and BrainCodec: adapting and compressing, not tokenizing

[DAC-MC](https://arxiv.org/pdf/2511.23142) (Kastrati et al.) is the most literal "borrow a speech codec for EEG" paper in the set: it finetunes a pretrained Descript Audio Codec on EEG directly and proposes a multi-channel variant with cross-channel attention. The authors report that the adapted codec retains clinically relevant information on TUH Abnormal and Epilepsy data, though the per-configuration numbers are mixed rather than uniformly positive: grouped DAC-MC matches or exceeds the uncompressed baseline on epilepsy detection but trails it on abnormal-EEG detection, so "compression doesn't destroy the diagnostic signal" is this post's gloss on a mixed result, not a clean sweep.

[BrainCodec](https://arxiv.org/html/2502.17462v1) (Carzaniga et al., ICLR 2025) shares a name with BrainCodes above but is a different kind of thing entirely, and the two shouldn't be conflated. It is a neural compressor, not a representation-learning tokenizer, and its up-to-64x compression figure applies to both EEG and iEEG, with iEEG results actually extending further still, to 128x and 256x in the paper's seizure-detection experiments. On the EEG side specifically, high fidelity holds only to roughly 4x, "useful" fidelity to roughly 16x (72% accuracy at that point), and accuracy drops further to 63% or 57% against a 77% uncompressed baseline at the actual 64x ratio. The genuinely counterintuitive finding, that training on iEEG and transferring to EEG beats training on EEG directly, is real but ratio-dependent: it holds at moderate-to-high compression ratios, while at low compression ratios the EEG-trained model actually wins.

| Method | Approach | Pretraining scale | Headline result |
|---|---|---|---|
| BioCodec | Single-scale RVQ | "Thousands of EEG hours" | Transfers to EMG; reused as a frozen tokenizer by BrainCodes |
| NeuroRVQ | Hierarchical, multi-scale RVQ | Not disclosed | Recovers high-frequency detail single-scale RVQ loses |
| BrainCodes | Frozen RVQ tokenizer + time-channel U-Net | >800 hours, >1,000 participants | 1.9M trainable parameters |
| DAC-MC | Adapted Descript Audio Codec | Not disclosed | Retains diagnostic signal on TUAB/TUEP after compression |
| BrainCodec (ICLR 2025) | Pure neural compressor | Not disclosed | Up to 64x compression on EEG and iEEG (iEEG extends further, to 128x/256x); iEEG-to-EEG transfer beats EEG-trained at moderate-to-high ratios |

None of these five papers reports against NeuroAtlas, NeuralBench-EEG, EEG-Bench, or EEG-Arena. The codec sub-trend has its own evidence, benchmarked against named models or narrower clinical tasks, but none of it has been run through the field's independent, skeptical benchmark suites. That's a real gap against the standard this post has been applying since the opening section, worth naming rather than leaving implicit.

## What comes after the encoder: language, speech, and one counterexample

E²-LLM and CELM, below, echo the encoder-to-LLM pattern already familiar from speech, with EEG tokens standing in for audio tokens. One asymmetry stands out immediately: both run EEG into language, never language into EEG. SENSE extends the same downstream ambition to speech generation rather than language. The fourth entry below isn't about language or LLMs at all; it's a direct, same-task counterexample to NeuroAtlas's sleep-staging skepticism from earlier, placed here because it belongs with the models being evaluated rather than as its own section.

### E²-LLM and CELM: encoder, projection, LLM, EEG-flavored

[E²-LLM](https://arxiv.org/html/2601.07877v1) feeds a pretrained EEG encoder into Qwen-family LLMs through learnable projection layers. That's architecturally identical to a speech-LLM encoder-projection-LLM stack, with EEG tokens standing in for audio tokens. Described by its authors as the first MLLM framework for interpretable EEG emotion analysis, it is evaluated on seven emotion categories, and the authors report that larger LLM backbones improve both classification accuracy and zero-shot reasoning and interpretability.

[CELM](https://arxiv.org/html/2601.22197v3) (Pradeepkumar, Chen, & Sun) is the first clinical EEG-to-language foundation model to summarize long, variable-length EEG, up to three hours per recording, directly into structured reports, skipping the intermediate phenotype-classification step earlier systems like EEGtoText relied on (EEGtoText appears in CELM's related work as a conceptual predecessor and critique target, not as a measured head-to-head baseline in its results table). CELM is trained on 9,922 reports paired with roughly 11,000 hours of EEG from 9,048 patients, and reports a +83% to +108% relative ROUGE-1 improvement and a +94% to +161% METEOR improvement over baselines across two sites, roughly two-fold at the high end, plus favorable human-expert ratings on clinical coherence and diagnostic reliability. The quantitative baselines include generic LLMs such as Qwen3-4B-instruct and Gemma-3-4B-it, among a larger roster spanning the Gemma-3 family, MedGemma-4B, and Llama-3.x, with and without EEG features.

### SENSE and the semantics-vs-acoustics critique

[SENSE](https://neurips.cc/media/neurips-2026/Slides/152876.pdf) (Chung-Ang University) generates speech waveforms from EEG recorded while a listener hears sentences, using a spatial graph encoder plus explicit semantic supervision. Its real contribution is methodological: the authors argue prior EEG-to-speech models over-optimize acoustic, rather than semantic, reconstruction, which is why those models sound plausible but decode poorly. That's a direct echo of a lesson speech synthesis already learned the hard way: intelligibility and acoustic fidelity aren't the same optimization target, and it's arriving independently here in a neural-signal decoding context.

### A counterexample worth keeping: sleep staging on MESA

Not every result in this literature points toward "foundation models don't help." A [channel-reduction sleep-staging comparison](https://arxiv.org/pdf/2609.22105) benchmarks six sleep-staging models on the MESA cohort and finds a concrete 0.097 macro-F1 gap favoring an EEG-pretrained model, BIOT at 0.724, over a from-scratch model, SensorLM at 0.626, on EEG-only inputs. That's one of the few places in this literature where EEG-specific pretraining demonstrably helps on a head-to-head, same-task comparison. It's cited here because it complicates NeuroAtlas's sleep-staging skepticism from earlier, not because it settles anything in either direction.

## Infrastructure over scale: datasets and the 2026 Foundation Challenge

The year's real data story was not raw scale. UBM's 113,000 hours is the largest number in this post, but the more consequential 2026 contribution solved a legal and coordination problem instead. It matters for the four-benchmark disagreement covered earlier: bigger, legally redistributable corpora are a necessary step toward eventually settling whether foundation models beat simpler baselines, though they wouldn't by themselves fix the model-roster or methodological-transparency gaps already named there — still more useful than just adding a fifth benchmark to a pile that already disagrees with itself.

### Solving a legal problem, not a scale problem

The [EEGDash Corpus](https://arxiv.org/abs/2611.06356) (Shahi, Aristimunha, & Delorme) is not a new recording effort. It aggregates 77 redistributable EEG datasets, rebuilt from REVE's own dataset list and resampled to REVE's 200 Hz recipe, into roughly 14,075 hours from 7,272 subjects, distributed as a checksummed Zarr store on Hugging Face, cataloguing source datasets from the NEMAR and OpenNeuro archives, built at UC San Diego's SCCN with compute from SDSC and funding from NSF's ACCESS program. The problem it mainly solves is redistribution rights: large EEG archives like TUH have long been hard to use for large-scale pretraining partly because much of that data isn't clearly redistributable at the scale a pretraining corpus needs. That's a more durable advantage than any scale figure here: raw scale is a number one well-funded team can beat next year, but solving redistribution rights is infrastructure the rest of the field can build on indefinitely.

### Purpose-built data, pretrained on a decade-old diet anyway

[Alljoined-1.6M](https://arxiv.org/abs/2508.18571) contributes 20 participants and roughly 130 hours (129.5 hours across 1,525 recordings at 256 Hz, per a secondary EEGDash/NEMAR catalog page) of 32-channel, consumer-grade Emotiv EEG-to-image data, explicitly designed to test whether affordable hardware can support deep-learning BCI and semantic-decoding research. It serves, per the Challenge's own materials, as the public Track 1 (EEG-to-Image) dataset.

[Muse Sleep-Onset EEG](https://nemar.org/dataset/nm000287) contributes 203 participants and 540 recordings of 4-channel wearable EEG (TP9, AF7, AF8, TP10), released under CC-BY-NC-SA-4.0. This is Muse actually publishing real, accession-numbered, specification-complete data for academic benchmarking, a notably different posture from the company's own Athena marketing, discussed below.

The [EEG/EMG Foundation Challenge 2026](https://neural-interfaces26.github.io) itself is organized by Yneuro, Inria, and UC San Diego's SCCN, sponsored by Meta FAIR, Meta Reality Labs, Yneuro, Muse, and Alljoined. Two of its four tracks, per the Challenge's own tracks documentation, pair their fresh dataset with much larger legacy data, labeled "alternative public data" or "legacy warm-up" on the tracks page. Even the field's most visible 2026 competition leans, in at least half its tracks, on decade-old corpora for a meaningful share of its actual pretraining diet.

## Real evidence standards, real marketing claims, and where the field actually stands

Return to Muse for the contrast this post has been building toward. Muse Sleep-Onset EEG, described above, is a real, accession-numbered, specification-complete academic release. Muse is separately marketing a "foundation brain model," a data-analysis tool the company announced for its headband lineup, including the Athena model, using explicit ChatGPT-style transformer framing, while the company's own press releases reportedly give incompatible training-data-scale numbers: 80,000 sessions in one release, more than a billion minutes from 16 million sessions in another. [Spectrum's](https://spectrum.ieee.org/muse-headband) own reporting independently echoes the billion-minutes figure, though not the 16-million-session count. That's the textbook hype/evidence gap this piece has been measuring every other claim against — an even less accountable version of it than UBM's own 82%-versus-75% seizure-detection discrepancy from the opening section, since UBM's issue was which of two real, paper-backed numbers to lead with, while Muse's numbers have no paper behind them at all.

The benchmark disagreement from earlier does not get resolved here, and it should not be smoothed over to make a cleaner ending. NeuroAtlas, NeuralBench-EEG, and EEG-Bench find that EEG foundation models frequently fail to clear simpler baselines; EEG-Arena finds the opposite; the likely explanation is some mix of differing model rosters, datasets, and methodological transparency rather than evaluation protocol alone, and that remains true regardless of how satisfying a single resolved verdict would be to write.

What is resolved: the architecture question converged this year, and that's a direct claim, not a hedge. Nearly every serious 2026 entry is a transformer pretrained on some version of masked reconstruction, with channel-agnosticism as the one hard problem every team solved differently. The codec sub-trend is real, not a stretch of an analogy: EEG tokenization is rediscovering residual vector quantization, frozen-tokenizer reuse, and even the specific choice to drop the adversarial loss, the same lessons speech codecs already learned. And the benchmarks measuring whether any of that convergence actually matters still disagree with each other, in public, a year into trying. UBM's marketing skipped past that question in December. The disagreement is the most honest acknowledgment anyone has given it since.

## Citation

If you reference this post, please cite:

```bibtex
@misc{rajaa2026eegfoundationmodels,
  author       = {Rajaa, Shangeth},
  title        = {{Brain Foundation Models: Converged Architectures, Unsettled Benchmarks}},
  year         = {2026},
  howpublished = {\url{https://shangeth.com/posts/eeg-foundation-models-2026}},
  note         = {Blog post}
}
```

## References

<ol class="references">
<li>Avramidis, K., Feng, T., Jeong, W., Lee, J., Cui, W., Leahy, R. M., &amp; Narayanan, S. (2025). <em>Neural Codecs as Biosignal Tokenizers (BioCodec).</em> <a href="https://arxiv.org/html/2510.09095v1" target="_blank" rel="noopener noreferrer">arXiv:2510.09095</a>.</li>
<li>Avramidis, K., Tashev, I., &amp; Emmanouilidou, D. (2026). <em>BrainCodes: A Lightweight EEG Foundation Model over Discrete Neural Codes.</em> <a href="https://microsoft.github.io/BrainCodes/" target="_blank" rel="noopener noreferrer">microsoft.github.io/BrainCodes</a>.</li>
<li>Banville, H., d'Ascoli, S., Dahan, S., Rapin, J., et al. (2026). <em>NeuralBench: A Unifying Framework to Benchmark NeuroAI Models (NeuralBench-EEG v1.0).</em> <a href="https://arxiv.org/abs/2605.08495" target="_blank" rel="noopener noreferrer">arXiv:2605.08495</a>.</li>
<li>Barmpas, K., Lee, N., Chalatsis, D., Raftery, W., Panagakis, Y., Adamos, D. A., Laskaris, N., Koliousis, A., Farina, D., &amp; Zafeiriou, S. (2026). <em>NeuroRVQ: Multi-Scale Biosignal Tokenization for Generative Foundation Models.</em> <a href="https://arxiv.org/abs/2510.13068" target="_blank" rel="noopener noreferrer">arXiv:2510.13068</a>.</li>
<li>Carzaniga, F. S., Hoppeler, G. T., Hersche, M., Schindler, K. A., &amp; Rahimi, A. (2025). <em>The Case for Cleaner Biosignals: High-Fidelity Neural Compressor Enables Transfer from Cleaner iEEG to Noisier EEG (BrainCodec).</em> ICLR 2025. <a href="https://arxiv.org/html/2502.17462v1" target="_blank" rel="noopener noreferrer">arXiv:2502.17462</a>.</li>
<li>Chen, M., Nnamdi, M. C., Marteau, B., Tan, S. Q. Y., Tamo, J. B., &amp; Wang, M. D. (2026). <em>MENDR: Manifold-Embedded Neural Data Representations for Channel-Agnostic EEG Foundation Modeling.</em> NeurIPS 2026. <a href="https://neurips.cc/virtual/2026/poster/149502" target="_blank" rel="noopener noreferrer">neurips.cc</a>.</li>
<li>Chen, Z., Peng, S., Qin, C., Liu, R., Yang, R., Tan, K. C., &amp; Wu, J. (2026). <em>Benchmarking EEG Foundation Models at Scale: Lessons from 20,000 Evaluations (EEG-Arena).</em> <a href="https://arxiv.org/abs/2609.32743" target="_blank" rel="noopener noreferrer">arXiv:2609.32743</a>.</li>
<li>Défossez, A., Copet, J., Synnaeve, G., &amp; Adi, Y. (2022). <em>High Fidelity Neural Audio Compression (EnCodec).</em> <a href="https://arxiv.org/abs/2210.13438" target="_blank" rel="noopener noreferrer">arXiv:2210.13438</a>.</li>
<li>EEG/EMG Foundation Challenge 2026 (2026). Yneuro, Inria, UC San Diego SCCN. <a href="https://neural-interfaces26.github.io" target="_blank" rel="noopener noreferrer">neural-interfaces26.github.io</a>.</li>
<li>El Ouahidi, Y., Lys, J., Thölke, P., Farrugia, N., Pasdeloup, B., Gripon, V., Jerbi, K., &amp; Lioi, G. (2025). <em>REVE: A Foundation Model for EEG — Adapting to Any Setup with Large-Scale Pretraining on 25,000 Subjects.</em> <a href="https://arxiv.org/abs/2510.21585" target="_blank" rel="noopener noreferrer">arXiv:2510.21585</a>.</li>
<li>IEEE Spectrum (2025). <em>Can a Brain-Sensing Headband for Consumers Be a Research Tool?</em> <a href="https://spectrum.ieee.org/muse-headband" target="_blank" rel="noopener noreferrer">spectrum.ieee.org</a>.</li>
<li>Jiang, W.-B., Zhao, L.-M., & Lu, B.-L. (2024). <em>Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI (LaBraM).</em> <a href="https://arxiv.org/html/2405.18765v1" target="_blank" rel="noopener noreferrer">arXiv:2405.18765</a>.</li>
<li>Kastrati, A., Lanzendörfer, L., Rigoni, R., Matilla, J. S., & Wattenhofer, R. (2025). <em>Adapting Neural Audio Codecs to EEG (DAC-MC).</em> <a href="https://arxiv.org/pdf/2511.23142" target="_blank" rel="noopener noreferrer">arXiv:2511.23142</a>.</li>
<li>Kastrati, A., Bürki, J., Lauer, J., Xuan, C., Iaquinto, R., &amp; Wattenhofer, R. (2025). <em>EEG-Bench: A Benchmark for EEG Foundation Models in Clinical Applications.</em> NeurIPS 2025 Workshop on Foundation Models for the Brain and Body. <a href="https://arxiv.org/html/2512.08959v1" target="_blank" rel="noopener noreferrer">arXiv:2512.08959</a>.</li>
<li>Kontras, K., Osselaer, T., Mouslech, S. G., et al. (2026). <em>NeuroAtlas: Benchmarking Foundation Models for Clinical EEG and Brain-Computer Interfaces.</em> KU Leuven / MIT. NeurIPS 2026. <a href="https://www.alphaxiv.org/abs/2605.14698.md" target="_blank" rel="noopener noreferrer">arXiv:2605.14698</a>.</li>
<li>Ma, F., Lin, H., Xie, Y., Ren, H., Shen, X., Ding, W., &amp; Tian, Q. (2026). <em>E²-LLM: Bridging Neural Signals and Interpretable Affective Analysis.</em> <a href="https://arxiv.org/html/2601.07877v1" target="_blank" rel="noopener noreferrer">arXiv:2601.07877</a>.</li>
<li>Ma, J., Wu, F., Lin, Q., Xing, Y., Liu, C., Jia, Z., &amp; Feng, M. (2026). <em>CodeBrain: Bridging Decoupled Tokenizer and Multi-Scale Architecture for EEG Foundation Model.</em> ICLR 2026. <a href="https://arxiv.org/abs/2506.09110" target="_blank" rel="noopener noreferrer">arXiv:2506.09110</a>.</li>
<li>Mehdi, H., Klén, R., Bulbul, A. K., Timmons, S., Subasi, A., Chen, W., Zhu, Z., &amp; Irfan, M. (2026). <em>Comparative Analysis of State-of-the-Art Foundation Models for Sleep Analysis Under Channel Reduction.</em> <a href="https://arxiv.org/pdf/2609.22105" target="_blank" rel="noopener noreferrer">arXiv:2609.22105</a>.</li>
<li>Meta FAIR (2026). <em>Universal Brain Model.</em> <a href="https://aidemos.atmeta.com/universal-brain/blog/" target="_blank" rel="noopener noreferrer">aidemos.atmeta.com</a>.</li>
<li>Muse Team (2026). <em>Muse Sleep-Onset EEG.</em> <a href="https://nemar.org/dataset/nm000287" target="_blank" rel="noopener noreferrer">nemar.org</a>.</li>
<li>Park, J., Lee, S., Park, H., &amp; Kwon, J. (2026). <em>SENSE: Semantic Neural Speech Synthesis from Brain Dynamics via Spatial Graph Encoding.</em> NeurIPS 2026. <a href="https://neurips.cc/media/neurips-2026/Slides/152876.pdf" target="_blank" rel="noopener noreferrer">NeurIPS 2026 slides</a>.</li>
<li>Pradeepkumar, J., Chen, Z., &amp; Sun, J. (2026). <em>Neural Signals Generate Clinical Notes in the Wild (CELM).</em> <a href="https://arxiv.org/html/2601.22197v3" target="_blank" rel="noopener noreferrer">arXiv:2601.22197</a>.</li>
<li>Shahi, K., Aristimunha, B., &amp; Delorme, A. (2026). <em>EEGDash Corpus: A Training-Ready Public Corpus for EEG Foundation Models (eegdash-corpus-v0).</em> MLESP 2026 @ IEEE BIBM. <a href="https://arxiv.org/abs/2611.06356" target="_blank" rel="noopener noreferrer">arXiv:2611.06356</a>.</li>
<li>Wang, C., Subramaniam, V., Yaari, A. U., Kreiman, G., Katz, B., Cases, I., &amp; Barbu, A. (2023). <em>BrainBERT: Self-Supervised Representation Learning for Intracranial Recordings.</em> ICLR 2023. <a href="https://arxiv.org/abs/2302.14367" target="_blank" rel="noopener noreferrer">arXiv:2302.14367</a>.</li>
<li>Wang, J., Zhao, S., Zhou, Y., Kang, Y., Li, S., &amp; Pan, G. (2026). <em>DeeperBrain: A Neuro-Grounded EEG Foundation Model Towards Universal BCI.</em> <a href="https://arxiv.org/abs/2601.06134" target="_blank" rel="noopener noreferrer">arXiv:2601.06134</a>.</li>
<li>Xiao, Q., Cui, Z., et al. (2025). <em>BrainOmni: A Brain Foundation Model for Unified EEG and MEG Signals.</em> NeurIPS 2025. <a href="https://arxiv.org/pdf/2505.18185" target="_blank" rel="noopener noreferrer">arXiv:2505.18185</a>.</li>
<li>Xu, J., Nunes, U. B., Jiang, W., Ryther, S., Pringle, J., Scotti, P. S., Delorme, A., &amp; Kneeland, R. (2025). <em>Alljoined-1.6M: A Million-Trial EEG-Image Dataset for Evaluating Affordable Brain-Computer Interfaces.</em> <a href="https://arxiv.org/abs/2508.18571" target="_blank" rel="noopener noreferrer">arXiv:2508.18571</a>.</li>
<li>Zeghidour, N., Luebs, A., Omran, A., Skoglund, J., &amp; Tagliasacchi, M. (2021). <em>SoundStream: An End-to-End Neural Audio Codec.</em> <a href="https://arxiv.org/abs/2107.03312" target="_blank" rel="noopener noreferrer">arXiv:2107.03312</a>.</li>
</ol>
