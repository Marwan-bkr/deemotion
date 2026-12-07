---
type: report
project: TP UniMER sur MELD
goal: Structurer le notebook Colab en un dépôt Git propre et réutilisable
stats: false
---

# Report — Repository structure for "TP: Reproduire UniMER sur MELD"

## 1. Repo layout (no code, just the skeleton)

```

```

---

## 4. Technical aspects (what to document in the README)

### 4.1 Task: Emotion Recognition in Conversations (ERC)

- Predict an emotion among **7 classes** for each utterance: neutral, anger,
  disgust, fear, joy, sadness, surprise.
- Dataset **MELD**: TV-series (*Friends*) dialogues, ~9 989 / 1 109 / 2 610
  train / dev / test utterances.
- **Core challenge — class imbalance**: *neutral* dominates (4 710), while
  *fear* (268) and *disgust* (271) are extremely rare. A model always predicting
  *neutral* already scores ~48 % accuracy, which is why accuracy alone is
  misleading; weighted and macro F1 are reported too.

### 4.2 Context window `k`

- An emotion rarely stands alone. For each target utterance, the `k` **previous
  utterances** of the same dialogue are prepended as context
  (`Contexte: ... Énoncé: ...`), sorted by `Utterance_ID` for chronology.
- The paper uses `k = 40`; this project **sweeps k ∈ {0, 8, 20, 40}** as the
  central experiment.

### 4.3 QLoRA fine-tuning of Gemma-3-12B on 16 GB

- Base model **Gemma-3-12B** is frozen and **quantized to 4-bit NF4**; only
  small **LoRA adapters** are trained (rank `r = 64`, `alpha = 128`).
- Update form: `W = W0 + B·A` — only `A` and `B` are trainable, yielding
  **~2.1 % trainable parameters**, which is what fits a 12B model on a T4.
- Uses `AutoModel` (not `AutoModelForCausalLM`): no next-token prediction, so
  the 262k-token vocabulary logits are never computed. A regex `target_modules`
  restricts LoRA to the language stack, not the image encoder.
- **T4 specific**: compute dtype is **float16** because the T4 does not support
  bfloat16. `gradient_checkpointing` and `use_cache=False` trade speed for
  memory.

### 4.4 Classification head and weighted loss

- Representation: **mean pooling** of hidden states over non-padding tokens
  (one vector per utterance) feeding a linear layer with 7 outputs.
- **Effective-number class weighting** (Cui et al., 2019):
  `w_k = (1 − β) / (1 − β^n_k)` with `β = 0.9999`. Rare classes (fear, disgust)
  get larger weights so misclassifying them costs more. Observed weights:
  neutral 0.16, anger 0.57, disgust 2.23, fear 2.25, joy 0.37, sadness 0.90,
  surprise 0.52.
- **Label smoothing** (ε = 0.15) to reduce over-confidence.
- **Effective batch of 48** via gradient accumulation: micro-batch 4 × 12 steps
  — reproduces the paper's batch size within T4 memory.
- Optimizer: AdamW, lr 5e-5, weight decay 0.01, grad clipping 1.0.

### 4.5 The key results (report in README)

| k | Accuracy | Weighted F1 | Macro F1 |
|---|----------|-------------|----------|
| 0  | 0.637 | 0.642 | 0.480 |
| 8  | 0.530 | 0.576 | 0.461 |
| 20 | 0.628 | 0.613 | 0.434 |
| 40 | 0.491 | 0.525 | 0.411 |

**Finding**: more context degrades performance in the text-only setup — `k = 0`
is best on both accuracy and weighted F1. Larger `k` injects noise and biases
predictions toward the majority class, hurting the rare emotions (disgust,
fear), visible in the dropping macro F1. `k` behaves like a hyperparameter to
tune. At `k = 40`, the T4 also hits CUDA out-of-memory.

---

## 5. Azure compute instance (T4 GPU, driven from local VS Code)

This is the compute story to document in `azure/SETUP_AZURE.md`. The original
notebook ran on free Colab; the repo targets a **real Azure VM**.

### 5.1 Recommended VM

- **Family**: NCas T4 v3 (NVIDIA Tesla T4, 16 GB VRAM).
- Mandatory because the 12B Gemma model, even quantized to 4-bit, fits the
  16 GB frame but not a CPU-only or smaller-GPU instance.
- The model is **not bfloat16-capable** on T4, hence float16 compute.

### 5.2 Setup steps

1. **Create the VM** in Azure Portal / CLI with a Ubuntu 20.04+ image and a
   GPU-enabled size (NCas T4 v3).
2. **Install NVIDIA drivers + CUDA** so `nvidia-smi` and PyTorch's CUDA backend
   work (the `setup-vm.sh` script automates this).
3. **Install Python 3.11 + a package manager** (conda or venv).
4. **Expose SSH** and configure **VS Code Remote-SSH** (or Port Forwarding) so
   the VM feels local from the laptop.
5. **Set the HF cache directory** to a persistent disk (`HF_HOME`) — the VM's
   default temp space is ephemeral, and Gemma-3-12B download is several GB.
6. **Sync the notebook / repo** to the VM over SFTP or git, execute the
   `.ipynb` in VS Code, and store trained LoRA adapters + head on a persistent
   mount.

### 5.3 Why T4

- Balance of **cost vs. compute** for an experimental ERC task.
- Matches the paper's method (which used A100 80 GB) in a memory-constrained
  form via QLoRA quantization. The trade-offs are precisely the table in §4.3 /
  the README.

---

## 6. Every dependency and why

| Package | Version | Role |
|---|---|---|
| torch | 2.4.0 | GPU tensors, autograd, optimiser |
| transformers | 4.51.3 | Model/tokenizer loading, BitsAndBytes config |
| peft | 0.14.0 | LoRA adapter wiring (`get_peft_model`) |
| accelerate | 0.34.2 | Device placement / mixed setup |
| bitsandbytes | 0.44.1 | 4-bit NF4 quantization |
| datasets | 3.0.1 | (optional) dataset pipeline |
| scikit-learn | 1.5.2 | accuracy, F1, classification report |
| pandas | 2.2.3 | CSV handling for MELD |
| numpy | 1.26.4 | array math, class weights |
| sentencepiece | 0.2.0 | Gemma tokenizer backend |
| protobuf | 5.28.3 | model definition serialization |
| python-dotenv | 1.0.1 | loads secrets from `.env` |
| pyyaml | 6.0.2 | reads `train.yaml` |

**Version-pinning rationale**: `transformers` and `peft` evolve quickly and
frequently break each other's APIs; the notebook already pins `transformers
==4.51.3` and `peft ==0.14.0`. All others are pinned for byte-for-byte
reproducibility on the Azure VM.

---

## 7. Notes / corrections worth keeping

- Only **one seed** is used vs. the paper's five; results have run-to-run
  variance. A shared config field (`seed`) makes it easy to extend.
- The paper's reported figures (accuracy 71.1 %, wF1 70.7 %, mF1 58.7 %)
  include the **video modality**; the text-only gap is expected and should be
  framed that way in the report.
- Bonus (Part B, notebook §7): **class-prototype attention pooling** replaces
  mean pooling with `e_t^(k) = p_kᵀ tanh(W_h h_t + b_h)`, then a softmax over
  tokens, then a concatenation of class prototypes through an MLP. Documented as
  a roadmap item, not yet in v0.1.
