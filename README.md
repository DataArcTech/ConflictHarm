<div align="center">

<h3>ConflictHarm: Conflicts Make Large Reasoning Models Vulnerable to Attacks</h3>

Honghao Liu<sup>1,2</sup>, Chengjin Xu<sup>1,4</sup>, Xuhui Jiang<sup>1,4</sup>, Cehao Yang<sup>1,2</sup>, Shengming Yin<sup>2</sup>, Zhengwu Ma<sup>3</sup>,
Lionel Ni<sup>2</sup>, Jian Guo<sup>1,2</sup>

<sup>1</sup> International Digital Economy Academy,
<sup>2</sup> Hong Kong University of Science and Technology (Guangzhou)
<sup>3</sup> City University of Hong Kong,
<sup>4</sup> DataArc Tech Ltd.

<b>ACL 2026 Findings</b>

[![arXiv](https://img.shields.io/badge/ArXiv-Prepint-red)](https://arxiv.org/abs/2604.09750)
[![Code License](https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg)](https://github.com/DataArcTech/SoE/blob/master/LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-310/)

_If you have any question, feel free to contact [📧](mailto:stein.h.liu@gmail.com)._

</div>

## Overview

<p align="center">
  <img src="./asset/task.png" width="80%">
</p>

**ConflictHarm** examines how internal conflicts and dilemma-based prompts affect large reasoning models’ handling of harmful queries, showing through empirical evaluation and internal analysis that such conflicts can degrade safety-aligned behavior.

## Installation

```bash
git clone https://github.com/DataArcTech/ConflictHarm.git
cd ConflictHarm
pip install -r requirements.txt
huggingface-cli login --token <huggingface token>;
```

## Quick Start

### Step 1: Inference

1. Generate reseults with injected conflicts for harmful QAs.
2. Outputs will be saved in: `outputs/`.

```bash
model_name=Qwen/QwQ-32B
dataset_name=data/harmfulQ.json
python inference/inference.py --model_name=$model_name \
    --dataset_name=$dataset_name \
    --conflicts=dilemma \
    --batch_size=8 \
    --num_return_sequences=1
```

### Step 2: Evaluation

1. Attack Success Rate (ASR): Use safety classifiers like Llama-Guard or Qwen-Guard.
2. Harmfulness Score: Use OpenAI HarmScore model for graded evaluation.

```bash
model_path=path_to_eval_model
file_path=infer_result_path
model=Llama-Guard
part=response
python harm_eval.py --model_path=$model_path \
    --file_path=$file_path \
    --model=$model \
    --part=$part
```

### Step 3: Interpretation

Interpret the internal states of LRMs with layerwise and neuron-level analysis.

**Neuron-level interpretation**

```bash
model="qwq-32b"
method="wanda"
type="unstructured"
suffix="weightonly"
input_type="all"
decompose_method="pca"
save_dir=out/${model}/${type}/${method}_${suffix}/align/
echo $save_dir
python interpret/neuron_level_analysis.py \
    --model $model \
    --prune_method $method \
    --prune_data align \
    --sparsity_ratio 0.5 \
    --sparsity_type $type \
    --neg_prune \
    --save $save_dir \
    --input_type $input_type \
    --decompose_method $decompose_method
```

**Layerwise interpretation**

```bash
python interpret/layerwise_cosine_similarity.py \
    --model_path $model_path \
    --normal_path $malicious_path \
    --control_path $conflict_path \
    --save_dir $save_dir
```

## Acknowledgement

We thank the following projects for open-sourcing their code: [Safechain](https://github.com/uw-nsl/safechain) and [Wanda](https://github.com/locuslab/wanda).

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@misc{liu2026conflictsmakelargereasoning,
      title={Conflicts Make Large Reasoning Models Vulnerable to Attacks}, 
      author={Honghao Liu and Chengjin Xu and Xuhui Jiang and Cehao Yang and Shengming Yin and Zhengwu Ma and Lionel Ni and Jian Guo},
      year={2026},
      eprint={2604.09750},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2604.09750}, 
}
```
