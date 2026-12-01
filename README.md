# AnomalyR1

> **Note:** This repository is a fork of [chaoyuhao/AnomalyR1](https://github.com/chaoyuhao/AnomalyR1), extended with a standalone inference script (`model_test.py`) supporting zero-shot, 1-shot reference comparison, and multiple-choice anomaly classification.

---

## Introduction

This project presents an industrial anomaly detection framework built upon the VLM-R1 and Qwen2.5VL-3b multimodal foundation models. It is designed to support visual-language reasoning and anomaly interpretation for industrial imagery, enabling precise and context-aware multimodal queries.

The system is capable of identifying and describing abnormal patterns in complex industrial scenes by leveraging the synergy between visual and textual modalities. It is suitable for applications such as automated inspection, intelligent monitoring, and fault analysis in manufacturing environments.

## Installation

```bash
conda create -n anomaly-r1 python=3.10
conda activate anomaly-r1
bash setup.sh
```

## Inference (`model_test.py`)

You can run single-image or reference-based (1-shot) anomaly detection directly using `open-r1-multimodal/src/open_r1/model_test.py`. By default, the script loads the checkpoint from `checkpoints/AnomalyR1` and saves the extracted reasoning (`<think>`) and final prediction (`<answer>`) into a JSON file.

### 1. Zero-Shot Anomaly Detection (Open-Ended)

Run inference on a single test image without a reference image:

```bash
python open-r1-multimodal/src/open_r1/model_test.py \
  --image_path dataset/MMAD/DS-MVTec/cable/image/bent_wire/000.png \
  --question "Is there any defect in this product? If yes, describe it." \
  --max_new_tokens 256 \
  --output_file res_cable_bent.json
```

### 2. 1-Shot Anomaly Detection (With Reference Image)

Provide a normal reference image via `--ref_image` to compare against the test image:

* **Open-ended comparison:**
  ```bash
  python open-r1-multimodal/src/open_r1/model_test.py \
    --ref_image images/objet_normal.jpeg \
    --image_path images/objet_defectueux.jpeg \
    --question "Compare the test image with the reference normal image. Is there any defect? If yes, describe it." \
    --max_new_tokens 256 \
    --output_file res_boite_1shot.json
  ```

* **Default Binary Multiple-Choice Mode (`mode=choice`):**
  Omitting `--question` runs the default defect presence check (`"Is there any defect in the object?"`) in multiple-choice mode:
  ```bash
  python open-r1-multimodal/src/open_r1/model_test.py \
    --ref_image dataset/MMAD/DS-MVTec/bottle/image/good/000.png \
    --image_path dataset/MMAD/DS-MVTec/bottle/image/broken_large/000.png \
    --max_new_tokens 160 \
    --output_file res_bottle_broken_1shot.json
  ```

* **Custom Defect Classification (`--options`):**
  Pass custom multiple-choice candidates using `--options` to classify the defect type:
  ```bash
  python open-r1-multimodal/src/open_r1/model_test.py \
    --ref_image dataset/MMAD/DS-MVTec/bottle/image/good/000.png \
    --image_path dataset/MMAD/DS-MVTec/bottle/image/broken_large/000.png \
    --question "There is a defect in the object. What is the type of the defect?" \
    --options "A. Foggy appearance." "B. Color fading." "C. Broken large." "D. Scratched surface." \
    --max_new_tokens 160 \
    --output_file res_bottle_type_1shot.json
  ```

### CLI Arguments Summary

| Argument | Description |
| :--- | :--- |
| `--image_path` | Path to the test image to inspect (required). |
| `--ref_image` | Path to one or more normal reference images for few-shot comparison (optional). |
| `--question` | Prompt question asked to the model. Defaults to `"Is there any defect in the object?"` in choice mode. |
| `--options` | Space-separated list of multiple-choice answers (e.g., `"A. ..." "B. ..."`). Enables `mode=choice`. |
| `--max_new_tokens` | Maximum number of tokens generated for thinking and answer (e.g., `160` or `256`). |
| `--output_file` | Output JSON file path where results are saved. |

### Example Output Format

The model outputs a structured chain-of-thought reasoning block followed by the extracted answer, which is saved to `--output_file`:

```text
--- Extracted Thinking ---
The defect in the test image appears to be a large, irregular break or crack in the surface of the object. This is evident from the jagged edge and the separation of the two parts of the object. Therefore, the correct answer is C.

--- Extracted Answer ---
C
```

## Training

### GRPO

You can use the following command to train the GRPO model.

```bash
cd open-r1-multimodal
bash run_grpo_ad.sh
```

### SFT

We use [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) to train the SFT model.

Clone the [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) repository and install the dependencies.

```bash
git clone https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

Download the dataset_info.json, mllm_rec_json.json, and qwen2_5_vl_full_sft.yaml we provided [here](https://huggingface.co/datasets/omlab/VLM-R1/tree/main/sft_related). Put the json files in the `LLaMA-Factory/data` directory and the yaml file in the `LLaMA-Factory/examples/train_full` directory.

Run the following command to train the SFT model.

```bash
llamafactory-cli train examples/train_full/qwen2_5_vl_full_sft.yaml
```

## Dataset

You can download the dataset of MMAD from [here](https://huggingface.co/datasets/jiang-cc/MMAD)

for your customized dataset, please follow the jsonl format below:

```json
{"id": 1, "image": "Clevr_CoGenT_TrainA_R1/data/images/CLEVR_trainA_000001_16885.png", "conversations": [{"from": "human", "value": "<image>What number of purple metallic balls are there?"}, {"from": "gpt", "value": "0"}]}
```

## Evaluation

You can download the checkpoint of GRPO model from [BaiduNetdisk](https://pan.baidu.com/s/1tGYt0Em5r06rigss7FabSg?pwd=ugqp) or [HuggingFace](https://huggingface.co/chaos4669/AnomalyR1)

And you can use the following command to evaluate the GRPO model.

```bash
mkdir -p MMAD/example/evaluation/AnomalyR1 && cp eval/anomalyr1_query.py MMAD/example/evaluation/AnomalyR1/
cd MMAD/example/evaluation/AnomalyR1
python anomalyr1_query.py --model_path /path/to/your/checkpoint --batch_size 16
```

## Acknowledgement

Thanks to MMAD and VLM-R1, great works in the field of anomaly detection and vision-language models.

## Citation

```bibtex
@misc{chao2025anomalyr1grpobasedendtoendmllm,
      title={AnomalyR1: A GRPO-based End-to-end MLLM for Industrial Anomaly Detection}, 
      author={Yuhao Chao and Jie Liu and Jie Tang and Gangshan Wu},
      year={2025},
      eprint={2504.11914},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2504.11914}, 
}
```
