# Mini GPT (from scratch)

A minimal decoder-only Transformer language model implemented in PyTorch:
- Character-level tokenizer
- GPT-style causal self-attention
- Training loop with AdamW + gradient clipping
- Simple evaluation via text generation

## Why character-level tokenization?
I chose a character tokenizer first to keep the pipeline simple and correct end-to-end:
- No external vocab files or merges
- Works on any text immediately
- Lets the model architecture + training loop be validated quickly

Trade-off: sequences are longer than subword tokenization, so training is less efficient. A natural extension is to implement BPE.

## Model design
Decoder-only Transformer:
- Token embedding + learned positional embedding
- Repeated blocks:
  - LayerNorm → causal multi-head self-attention → residual
  - LayerNorm → 2-layer MLP (4x expansion) with GELU → residual
- Final LayerNorm + linear LM head
- Causal mask ensures token `t` can attend only to `<= t`

## Training objective
Standard next-token prediction:
Given input tokens x[0..T-1], predict targets y[0..T-1] = x[1..T].
Loss: cross-entropy over vocabulary for all time steps.

## Training details
- Optimizer: AdamW (decoupled weight decay)
- Gradient clipping: 1.0 to stabilize training
- Periodic evaluation on a held-out validation split (90/10)

## How to run

1) Put text in `data/input.txt` (public domain or your own).

2) Install:
```bash
pip install -r requirements.txt
```

3. Train:

```bash
python src/train.py
```

4. Generate:

```bash
python src/eval.py
```

## Extensions (next steps)

* Implement BPE tokenizer + compare perplexity vs char-level
* Add KV-cache in generation for faster sampling
* Add learning rate schedule (warmup + cosine decay)
* Add checkpointing, resuming, and better logging
* Train on multiple corpora and evaluate perplexity formally
