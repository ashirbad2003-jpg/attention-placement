# Where should the attention layer go?

> **Attention in AI got my attention.** It's what makes Transformers so good and what makes them expensive. Hybrid models keep only a few attention layers among state space (Mamba-2 / SSD) layers. This study asks: with a fixed budget, *where* should those attention layers sit?

**Status:** ongoing · last update 26 Nov 2026 · 157 runs so far
**Code:** private. This repo is a showcase. To talk about it, email **ashirbadsai39@gmail.com** · [portfolio](https://ashirbad2003-jpg.github.io)

**Setup:** 6-layer byte-level Mamba-2 (SSD) / attention hybrids · width 64 · about 0.2M parameters · CPU only · 3 seeds per setting

---

## How it started

Reading Dao and Gu's *Transformers are SSMs* against fifteen other papers on linear attention, state space models and hybrids, one gap stood out: hybrids decide **how many** attention layers to keep by perplexity, and perplexity can hide a loss of retrieval. A first pilot showed it. The perplexity rule chose **no attention** and left retrieval at **6%**; a retrieval probe chose **one layer in six** and got **99.95%**.

## Phase 0: fixing my own pilot (61 runs)

Two things in the pilot were unfair. The SSD layers had a short convolution and the attention layers didn't, and text was scored on 256-character windows while the models trained on 128. With both fixed, the pilot's "loss rises with attention" mostly goes away:

<p align="center"><img src="assets/conv_control.svg" width="680" alt="Text loss vs number of attention layers for three conv settings"></p>

With the conv matched, text loss is flat from one to six attention layers, and every model with at least one attention layer reaches recall ≈ 0.999.

## Phase 1: one attention layer, six depths (96 runs)

<p align="center"><img src="assets/placement.svg" alt="Recall and text loss for each position of the single attention layer"></p>

**Recall wants the attention layer first. Text loss wants it last.**

- **Placement moves recall far more than text loss:** best minus worst position is 0.979 ± 0.003 on recall (MQAR16), paired by seed. Layer 0 builds a clean retrieval head (top-1 on the right value 0.999); deeper layers build none within 4,000 steps.
- **Layer 0 needs its own conv.** With conv only in the SSD layers, layer-0 attention fails (0.067). Layer 1 then sometimes works, because the SSD layer in front of it supplies the previous-token signal, which fits the induction-head picture (Olsson et al., 2022).
- **Text loss falls steadily with depth.** Layers 3 to 5 beat no attention by 0.011 to 0.021 bits per character; layers 0 and 1 are worse than none.
- **Multi-hop recall isn't solved anywhere,** not even with all six layers as attention (about 0.10).

So picking the placement by perplexity would choose the opposite end of the network from the recall probe: the pilot's "perplexity hides retrieval" argument, now for *where* as well as *how many*.

## Bugs caught along the way

- The first multi-hop probe could be answered by elimination (about 0.5 with no retrieval). Fixed to one query per sequence.
- Text was scored at the wrong length. All text models were re-scored at 128 without retraining.
- With 16 pairs, guessing by elimination gives about 0.2 on recall, so 0.15 to 0.23 from no-conv models is chance, not partial learning.

## Next

1. **Slow or never?** Retrieval heads can form late, so layers 0 to 5 rerun for 12,000 steps.
2. **Best of both?** Two attention layers, first and last: `A S S S S A`.
3. **Scale.** 12 layers, then about 125M parameters on a GPU, to see if the trade-off survives.

**Caveats:** 3 seeds, one training length, tiny models, a character-level corpus. Recall at 4,000 steps measures what is learned in that budget, not final capacity.

Built with Python and PyTorch (CPU).
