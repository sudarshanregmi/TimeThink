# TimeThink: Eliciting Compositional Reasoning in Timeseries Large Language Models

This codebase provides the official implementation of:

>**TimeThink: Eliciting Compositional Reasoning in Timeseries Large Language Models.**  
[![arXiv](https://img.shields.io/badge/arXiv-2609.13457-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2609.13457) [![Models](https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sudarshanregmi/timethink-rl) [![Dataset](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/sudarshanregmi/timethink)  
Sudarshan Regmi, Arvind Pillai, Yu Yvonne Wu, Yuliang Chen, Bibek Panthi, Tess Z. Griffin, Michael V. Heinz, Lisa Marsch, Nicholas C. Jacobson, Andrew Campbell

## Abstract

Timeseries multimodal large language models (TS-MLLMs) have recently begun leveraging the reasoning capabilities of large language models (LLMs) for question-answering tasks. However, these models often fail to capture dynamic temporal patterns, providing only implicit reasoning that lacks the underlying explanations critical for high-stakes applications like healthcare. While reinforcement learning (RL)-based timeseries language models aim to address this, they often fall short because they are trained on narrow, in-distribution data and struggle with out-of-distribution compositional questions. To address these challenges, we present TimeThink, a synthetic framework for eliciting compositional timeseries reasoning. Core timeseries primitives (e.g., trend, seasonality) are domain-independent and can be deterministically generated. Guided by this premise, TimeThink first designs a synthetic data generator that produces atomic and composite question-answer pairs, providing objective ground truth with reasoning traces. Building on this framework, TimeThink employs a reinforcement learning with verifiable rewards (RLVR) training strategy that encourages explicit reasoning. Unlike template-reliant methods, this approach enables the model to learn the underlying logic of composition rather than simply imitating traces. Extensive experiments show that TimeThink, trained only on synthetic data, significantly outperforms strong baselines on both synthetic and real-world benchmarks.

<p align="center">
  <img width="900" src="assets/timethink_overview.png">
</p>

**Figure 1. Overview of TimeThink.** **(A)** A programmatic generator composes domain-independent
timeseries *atoms* (mean, std, percentile, extrema, event/segment enumeration, period, trend) with
*sub-skills* (count, sum, filter, locate, compare, threshold, argmax, rank, arithmetic) into atomic and
composite QA pairs, each with objective ground truth and a reasoning trace. **(B)** QA families are split
by supervision regime: *Atomic* and CoT-demonstrated composites (*Comp-D*) get both an SFT trace and an
RLVR reward; reward-only composites (*Comp-R*) get the reward alone; *OOD* families are held out for
testing only. **(C)** Template questions and answers are optionally evolved by an LLM into more natural
phrasings, while the verifiable trace and answer are left unchanged. **(D)** Training is two-stage:
supervised fine-tuning on the programmatic traces (sequences $T\le256$), then RLVR with GRPO using an
outcome-only verifiable reward (format + a question-aware answer check) over 16 rollouts ($T\le768$).

## Released artifacts

Models and data are on the Hugging Face Hub:

| Artifact | Hub ID |
|---|---|
| Dataset (all splits) | [`sudarshanregmi/timethink`](https://huggingface.co/datasets/sudarshanregmi/timethink) |
| Base model (pre-SFT init) | [`sudarshanregmi/timethink-base`](https://huggingface.co/sudarshanregmi/timethink-base) |
| Non-thinking SFT model | [`sudarshanregmi/timethink-sft-nothink`](https://huggingface.co/sudarshanregmi/timethink-sft-nothink) |
| SFT model | [`sudarshanregmi/timethink-sft`](https://huggingface.co/sudarshanregmi/timethink-sft) |
| RL model | [`sudarshanregmi/timethink-rl`](https://huggingface.co/sudarshanregmi/timethink-rl) |

The base model is a fresh Qwen3-8B backbone with a timeseries encoder ported from [ChatTS-8B](https://huggingface.co/bytedance-research/ChatTS-8B); `scripts/sft.sh` trains from it, and `scripts/build_base_model.py` shows how it was built. The models use a custom `Qwen3TSForCausalLM` architecture, so load them with `trust_remote_code=True` on `transformers>=4.55,<5`:

```python
from transformers import AutoModelForCausalLM, AutoProcessor
from datasets import load_dataset

model = AutoModelForCausalLM.from_pretrained("sudarshanregmi/timethink-rl", trust_remote_code=True)
proc  = AutoProcessor.from_pretrained("sudarshanregmi/timethink-rl", trust_remote_code=True)
ds    = load_dataset("sudarshanregmi/timethink")["test"]
```

## Repository layout

```
synth/             Data-generation pipeline (align/), timeseries generators, inference utilities
reward/            Rule-based verifiable reward used by the RL stage
evaluation/        LLM-as-judge evaluation (eval/ + ragas/)
verl/              Vendored + customized RL training framework (GRPO)
scripts/           Training + evaluation runners and analysis utilities
config/            datagen_config.yaml + metric config
ickpt/             Tokenizer + model config/code (for training, populate with timethink-base weights)
preprocess.py      JSONL -> Parquet conversion for verl training
ts_vllm.py         Registers the custom Qwen3TS model with vLLM (imported at inference)
ts_data.py         verl custom dataset class
reward/__init__.py verl custom reward function
```

## Setup

Core dependencies (data generation, evaluation, inference) are pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

The RL **training** stack builds on vLLM + a customized [verl](https://github.com/volcengine/verl) (vendored under `verl/`), which additionally needs a Megatron-core / SGLang / flash-attn setup that is hardware-specific and not covered by `requirements.txt`. A convenience installer for the stack used in our runs is provided:

```bash
bash scripts/utils/install_vllm_sglang_mcore.sh
```

## Pipeline

**1. Generate the data.** The training/eval pipeline consumes locally-generated JSONL under `data/`. Producing it requires a local Qwen2.5-32B for QA authoring (set `local_llm_path` in `config/datagen_config.yaml`):

```bash
python -m synth.align      # -> data/*.jsonl (train / val / test splits)
python preprocess.py       # JSONL -> Parquet for verl training
```

The Hub dataset [`sudarshanregmi/timethink`](https://huggingface.co/datasets/sudarshanregmi/timethink) is this same corpus in Parquet for loading via `datasets`. The pipeline scripts read the local JSONL produced above.

**2. Get the base model** to train from. Download the released base into `ickpt/` (which already holds the tokenizer + config):

```bash
hf download sudarshanregmi/timethink-base --local-dir ickpt
```

(Or rebuild it from Qwen3-8B + ChatTS-8B via `python scripts/build_base_model.py` — see that script's header.)

**3. Supervised fine-tuning**, then **RL with verifiable rewards** (GRPO):

```bash
bash scripts/sft.sh    # trains from ickpt -> TimeThink-SFT
bash scripts/rl.sh     # initializes from SFT, -> TimeThink-RL
```

**4. Evaluation** (rule-based reward on the `<think>` block + LLM-judge on the response). Place the checkpoints to score in the repo root, then run — `run_eval.sh` auto-launches the LLM judge (a 72B served via vLLM; see the script header for options):

```bash
hf download sudarshanregmi/timethink-sft --local-dir sft_ckpt
hf download sudarshanregmi/timethink-rl  --local-dir rl_ckpt
bash scripts/run_eval.sh   # scores the models in $MODELS (default: "sft rl")
```

## Acknowledgements

Built on:

- **[ChatTS](https://github.com/NetManAIOps/ChatTS)** (Xie et al.)
- **[verl](https://github.com/volcengine/verl)** (Sheng et al.)

## License

Apache-2.0 (see [`LICENSE`](LICENSE)).

## Citation

```bibtex
@misc{regmi2026timethink,
      title={TimeThink: Eliciting Compositional Reasoning in Timeseries Large Language Models},
      author={Sudarshan Regmi and Arvind Pillai and Yu Yvonne Wu and Yuliang Chen and Bibek Panthi and Tess Z. Griffin and Michael V. Heinz and Lisa Marsch and Nicholas C. Jacobson and Andrew Campbell},
      year={2026},
      eprint={2609.13457},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2609.13457},
}
```
