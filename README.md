<p align="center">
  <img src="assets/mentx_logo.png" alt="MentX" width="120" />
</p>

<h1 align="center">MentX-MedGround-9B</h1>

<p align="center">
  <b>A 9B Medical Vision-Language Model for Multi-Modality Lesion Grounding & Longitudinal Follow-Up</b><br>
  MentX Team
</p>

<p align="center">
  🌐 <a href="https://mentx.com/">Website</a> &nbsp;|&nbsp;
  📝 <a href="https://mentx-medai.github.io/blog/mentx-medground-9b/">Tech Blog</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/MentX-MedAI/MentX-MedGround-9B">Model (HF)</a> &nbsp;|&nbsp;
  🤖 <a href="https://modelscope.cn/models/MentX-MedAI/MentX-MedGround-9B">ModelScope</a> &nbsp;|&nbsp;
  📊 <a href="https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench">Benchmark (HF)</a> &nbsp;|&nbsp;
  🧪 <a href="https://github.com/MentX-MedAI/MentX-MedEval">Eval Toolkit</a> &nbsp;|&nbsp;
  🚀 <a href="https://huggingface.co/spaces/hugging-apps/mentx-medground-9b">Online Demo</a> &nbsp;|&nbsp;
  ⚖️ <a href="LICENSE">Apache-2.0</a> &nbsp;|&nbsp;
  🌍 <b>English</b> / <a href="README_CN.md">简体中文</a>
</p>

> **Important.** **MentX-MedGround-9B** is a research model and is **not a medical device**. Its outputs may be incomplete or inaccurate and must not substitute for professional medical advice, diagnosis, or treatment. High-risk, clinical, or commercial use requires review by qualified personnel, independent validation, and compliance with applicable privacy, safety, and healthcare regulations.

---

## 1. Model: `MentX-MedGround-9B`

Real-world clinical practice is too diverse and safety-critical to be solved by a single monolithic generalist model. We view clinical AI as a **modular system engineering effort** built on multimodal fusion, specialized model division of labor, and multi-agent collaboration—where dedicated perception models provide verifiable visual evidence for higher-level clinical reasoning.

Today, even frontier generalist and large medical VLMs that generate fluent text reports still struggle with precise spatial grounding: they frequently miss subtle lesions, hallucinate findings on normal scans, and fail to reliably track the same target lesion across longitudinal follow-up visits. **MentX-MedGround-9B** is built to close this perception gap as a dedicated visual grounding specialist.

**[`MentX-MedGround-9B`](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B)** is a 9B dense medical vision-language model post-trained from [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) by the [MentX](https://mentx.com/) team:

- **Multi-Modality Lesion Localization & Negative Retention**: Accurately localizes lesions across CT, MRI, X-ray, Ultrasound, and GI Endoscopy while suppressing false positives on normal scans.
- **Longitudinal Dual-Frame Follow-Up**: Tracks the same target lesion across prior and current CT scans and determines physical size progression.
- **Concise Visual Reasoning**: Produces brief, clinically grounded visual observations before structured JSON coordinates, keeping inference fast and reliable.
- **General Medical Capability Retention**: Suppresses catastrophic forgetting while specializing in visual grounding—on the same 441-question MedBench 5.0 VLM Self-Test split, `MedDetect` rises `4.8×` (`8.1 → 38.9`) while 12-task `Overall` increases `+5.0` (`48.3 → 53.3`) over base `Qwen3.5-9B`.

<div align="center">

![](assets/qualitative_showcase.png)

*Figure 1: Real predictions on `MentX-Grounding-Bench` (dashed green: ground truth; solid cyan: model prediction).*

</div>

### Evaluation Summary

<div align="center">

![](assets/eval_overview.png)

*Figure 2: Evaluation summary. Panels A–B compare against external models; panels C–D compare against the same-size base `Qwen3.5-9B`. Detailed numbers are in the tables below.*

</div>

<details>
<summary><b>View detailed numerical tables (Tables 1–4)</b></summary>

#### Table 1: `MentX-Grounding-Bench` (Greedy `temp=0.0`, 3-Run Mean)

> All models are evaluated under uniform deterministic greedy decoding (`temperature=0.0`, 3-run mean) to avoid coordinate jitter and ensure reproducibility. For each model, all four metrics use the mode (Thinking vs. Non-Thinking) with the higher three-run mean `T1 Overall F1@0.50`; see [Evaluation Setup & Reproducibility](#serving-engines--decoding-configurations) for full serving engine versions and decoding configs.

| Model | Size | T1 OvF1@0.5 ↑ | T1 Spec ↑ | T2 Joint@0.5 ↑ | T2 Dir Acc ↑ |
|---|---|---:|---:|---:|---:|
| **`MentX-MedGround-9B` (Ours)** | **9B Dense** | **44.76** | **84.81** | **38.89** | **53.57** |
| `Kimi-K3.1-Pro` | 2.8T-A104B | 35.26 | 75.11 | 12.70 | 38.49 |
| `LingSante-3.1-air-VL` | 124B-A5.5B | 23.92 | 67.09 | 3.57 | 39.69 |
| `Sage-Med-Preview` | 35B-A3B | 22.66 | 61.18 | 11.51 | 37.30 |
| `Qwen3.5-397B-A17B` | 397B-A17B | 19.75 | 69.20 | 1.59 | 26.59 |
| `Qwen3.5-35B-A3B` | 35B-A3B | 17.53 | 68.78 | 0.40 | 31.74 |
| `Qwen3.5-9B` (Base) | 9B Dense | 16.49 | 64.56 | 0.00 | 2.38 |

*Note: On T1, `MentX-MedGround-9B` lifts positive lesion `Recall@0.50` from `15.96%` (base) to `40.61%` (Thinking); in Non-Thinking mode (`enable_thinking=False`), it achieves `T1 OvF1@0.5 = 38.37`, `T1 Spec = 93.67`, and `T2 Joint@0.5 = 33.73`.*

#### Table 2: `MedSG-Bench`

> Benchmark introduced in *MedSG-Bench*; external baseline scores are cited directly from *Sage-Med* ([arXiv:2611.34575](https://arxiv.org/abs/2611.34575), Table 1). `MentX-MedGround-9B` (Thinking, `temp=0.0, max_tokens=16384`) was evaluated locally on all 9,630 questions via `MentX-MedEval`.

| Category | Model | Size | ACC@0.3 ↑ | ACC@0.5 ↑ | ACC@0.7 ↑ | mIoU ↑ |
|---|---|---|---:|---:|---:|---:|
| Proprietary | `GPT-6.2-Sol` | Proprietary | 72.81 | 64.25 | 52.95 | 58.83 |
| **Ours** | **`MentX-MedGround-9B`** | **9B Dense** | **68.77** | **56.45** | **41.11** | **51.40** |
| Open Medical MLLM | `Sage-Med-Preview` | 35B-A3B | 44.43 | 30.74 | 16.93 | 31.73 |
| Open Unified MLLM | `SenseNova-U1-MoT` | 8B | 44.34 | 27.81 | 14.39 | 30.89 |
| Open General MLLM | `Intern-S2-Preview` | 35B-A3B | 46.99 | 28.22 | 11.55 | 30.73 |
| Open General MLLM | `Qwen3.8` | 27B | 42.12 | 24.15 | 10.47 | 28.89 |
| Open General MLLM | `Gemma-4-IT` | 31B | 38.63 | 23.03 | 12.04 | 26.87 |
| Open Medical MLLM | `LingSante-3.1-air-VL` | 124B-A5.5B | 30.46 | 15.03 | 4.74 | 20.08 |
| Open General MLLM | `Qwen3.5` | 35B-A3B | 26.65 | 10.08 | 2.94 | 18.47 |
| Base Model | `Qwen3.5` | 9B | 10.38 | 4.29 | 1.24 | 8.05 |
| Open Medical MLLM | `MedGemma-1.5-IT` | 4B | 10.00 | 2.92 | 0.70 | 7.53 |

#### Table 3: Out-of-Domain & Cross-Dataset Generalization

> Evaluated under a unified structured bounding-box evaluation protocol on 6 completely held-out external clinical segmentation datasets—none of which appear in our training corpus—spanning unseen imaging modalities (coronary DSA), unseen anatomical domains (gynecologic and ovarian ultrasound), and independent cross-dataset cohorts. Pixel-level segmentation masks are converted into normalized `[0, 1000]` bounding boxes and scored via Hungarian 1-to-1 matched `mIoU` (base `Qwen3.5-9B` in Non-Thinking mode; `MentX-MedGround-9B` in Thinking mode).

| External Dataset | Generalization Tier | `Qwen3.5-9B` (Base) | `MentX-MedGround-9B` | Gain |
|---|---|---:|---:|---:|
| `Coronary_Angiography_ISR` | Unseen Modality & Organ | 10.07 | **13.54** | +3.47 |
| `Cesarean_Scar_Defect` | Cross-Organ Ultrasound | 10.79 | **22.53** | +11.74 |
| `MMOTU` | Cross-Organ Ultrasound | 46.42 | **49.10** | +2.68 |
| `RCC-AID` | Cross-Dataset (same organ) | 22.43 | **57.03** | +34.60 |
| `FAR-POLYP-SEG` | Cross-Dataset (same organ) | 42.83 | **61.83** | +19.00 |
| `MR-US_Prostate_Holdout` | Cross-Dataset | **23.29** | 18.92 | -4.37 |
| **6-Dataset Clinical Mean** | **6 Held-Out External Datasets** | **25.97** | **37.16** | **+11.19 (1.43×)** |

#### Table 4: General Medical Capability Retention ([MedBench 5.0](https://medbench.opencompass.org.cn/oldList) VLM Self-Test)

Both models used greedy decoding on the same 441 questions across 12 tasks.

| Dimension / Sub-Task | `Qwen3.5-9B` (Base, Self-Test) | `MentX-MedGround-9B` (Ours, Self-Test) | Delta |
|---|---:|---:|---:|
| `MedDetect` (Lesion Grounding) | 8.1 | **38.9** | **+30.8 (4.80×)** |
| `MedOCR` (Medical Document OCR) | 61.2 | **91.6** | **+30.4** |
| `MedClass` (Disease Classification) | 75.9 | 72.4 | -3.5 |
| Visual Perception Category (Mean) | 48.4 | **67.6** | **+19.2** |
| Cross-Modal Reasoning (5 Tasks) | 29.8 | **30.8** | **+1.0** |
| Clinical Decision Support (4 Tasks) | 66.6 | 61.4 | -5.2 |
| **Overall (12 Tasks / 441q)** | **48.3** | **53.3** | **+5.0** |

</details>

---

## 2. Benchmark Dataset: `MentX-Grounding-Bench`

### Why We Built `MentX-Grounding-Bench`

Existing public medical grounding benchmarks remain insufficient for clinical lesion localization evaluation:

- **`MedDetect` (MedBench)** uses online black-box scoring without publicly released ground-truth annotations, preventing offline local scoring and reproducible open-source evaluation.
- **`MedSG-Bench`** focuses primarily on multi-image visual matching and anatomical referring, with limited coverage of standalone clinical lesion localization, negative-scan retention, and longitudinal follow-up.

**[`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench)** (CC BY-NC-SA 4.0) is curated from **11 publicly available medical imaging datasets** with **298 questions** and **382 standardized 8-bit RGB PNG images** across 5 imaging modalities and 8 anatomical regions:

- **T1 (`t1_localization`, 214q)**: Single-image clinical lesion localization & negative retention (135 positive / 79 negative across Abdominal CT, Body CT, Wrist X-ray, Brain MRI, Breast US, Chest CT, Chest X-ray, and GI Endoscopy), scored by global `Overall F1@0.50` (penalizing false-positive boxes on negative images) and explicit-negative `Specificity`.
- **T2 (`t2_followup`, 84q)**: Dual-frame longitudinal CT follow-up across 84 independent patients (balanced 28 enlarge / 28 shrink / 28 stable) with per-frame physical pixel spacings (`mm/px`), scored by `Joint Acc@0.50` (correct direction **and** both frames `IoU ≥ 0.50`) and `Direction Acc`.

<div align="center">

![](assets/benchmark_composition.png)

*Figure 3: Composition of `MentX-Grounding-Bench`.*

</div>

---

## 3. MentX-RSI and Model Training

MentX-MedGround-9B uses three stages of post-training to separate visual perception from reasoning and improve lesion localization through verifiable spatial rewards. MentX-RSI uses evaluation feedback to refine the training data while tracking general medical capabilities.

Our [technical blog](https://mentx-medai.github.io/blog/mentx-medground-9b/) describes the training architecture and how each round informs the next.

---

## 4. Quick Start: Deployment & Inference

### Option A: Serve with vLLM (Recommended)

```bash
bash examples/serve_vllm.sh MentX-MedAI/MentX-MedGround-9B 8000
```

This is equivalent to:

```bash
vllm serve MentX-MedAI/MentX-MedGround-9B \
  --host 127.0.0.1 --port 8000 \
  --served-model-name MentX-MedGround-9B \
  --max-model-len 40960 \
  --dtype bfloat16 \
  --generation-config vllm
```

Then call the OpenAI-compatible API (set `enable_thinking` to `False` for Non-Thinking mode):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="MentX-MedGround-9B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_IMAGE>"}},
            {"type": "text", "text": "请查看这张胸部 CT 图像，判断图中是否存在可见的肺部结节或肿瘤病灶；若存在，请定位其位置。\n请只输出一个标准 JSON 对象，唯一字段为 \"lesions\"（数组）。"},
        ],
    }],
    temperature=0.0,
    max_tokens=4096,
    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
)
print(resp.choices[0].message.content)
```

### Option B: Local Inference with Transformers

```bash
# Single-image lesion localization (uses a built-in generic localization prompt)
python examples/infer_transformers.py --image path/to/ct_slice.png

# Dual-frame follow-up: prior scan first, then current scan; fill in both scans’ pixel spacings in the example file first
python examples/infer_transformers.py --image prior.png current.png --prompt-file examples/followup_prompt.txt
```

Add `--no-thinking` for Non-Thinking mode (higher negative specificity). Prompt formats used in our evaluation can be found in the `question` field of [`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench).

---

### Community Demo & Quantizations

Thanks to the Hugging Face open-source team and community contributors for building an online interactive demo and providing GGUF quantizations for local inference:

- **Online Demo (Hugging Face Spaces / ZeroGPU)**: [hugging-apps/mentx-medground-9b](https://huggingface.co/spaces/hugging-apps/mentx-medground-9b)
- **GGUF Quantizations** (for local inference via `llama.cpp` / LM Studio):
  - **bartowski** (imatrix-calibrated): [Hugging Face](https://huggingface.co/bartowski/MentX-MedAI_MentX-MedGround-9B-GGUF) | [ModelScope](https://modelscope.cn/models/bartowski/MentX-MedAI_MentX-MedGround-9B-GGUF)
  - **mradermacher** (static quants): [Hugging Face](https://huggingface.co/mradermacher/MentX-MedGround-9B-GGUF)

> **Note:** The Spaces demo and GGUF quantizations are community-contributed and have not been officially benchmarked by MentX. All reported scores are evaluated on the official BF16 weights. For fine-grained lesion localization, higher-precision quantizations (e.g., `Q8_0` or `Q6_K` paired with `mmproj-bf16` / `mmproj-f16`) are generally preferable over aggressive low-bit quantizations.

## 5. Evaluation & Reproducibility

Use `MentX-MedEval` to reproduce the three medical visual grounding benchmarks.

| Resource | Platform | Repository | License |
|---|---|---|---|
| Model repository | GitHub | [MentX-MedGround-9B](https://github.com/MentX-MedAI/MentX-MedGround-9B) | Apache-2.0 |
| Model weights | Hugging Face / ModelScope | [HF](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B) / [ModelScope](https://modelscope.cn/models/MentX-MedAI/MentX-MedGround-9B) | Apache-2.0 |
| Benchmark dataset | Hugging Face / ModelScope | [HF](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench) / [ModelScope](https://modelscope.cn/datasets/MentX-MedAI/MentX-Grounding-Bench) | CC BY-NC-SA 4.0 |
| Evaluation toolkit | GitHub | [MentX-MedEval](https://github.com/MentX-MedAI/MentX-MedEval) | Apache-2.0 |

```bash
pip install "mentx-medeval[hf] @ git+https://github.com/MentX-MedAI/MentX-MedEval.git"

# One-command evaluation on MentX-Grounding-Bench (auto-downloads dataset from HuggingFace)
mentx-grounding-eval run \
  --benchmark mentx_grounding \
  --hf-repo MentX-MedAI/MentX-Grounding-Bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/my_run
```

For `MedSG-Bench` and the 6 External OOD clinical cohorts, see the one-stop evaluation guide in **[`MentX-MedEval/grounding/README.md`](https://github.com/MentX-MedAI/MentX-MedEval/blob/main/grounding/README.md)**.

### Serving Engines & Decoding Configurations

All Table 1 results were collected on `MentX-MedEval` under uniform deterministic greedy decoding (`temperature=0.0`, 3 independent runs averaged).

<details>
<summary><b>View serving engines & decoding configurations</b></summary>

| Model | Reported Mode | Serving Engine & Version | Decoding Config |
|---|---|---|---|
| `MentX-MedGround-9B` | Thinking | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Kimi-K3.1-Pro` | Thinking | `SGLang (dev, 41208373c)` | `temp=0.0, max_tokens=16384, thinking=True` |
| `LingSante-3.1-air-VL` | Thinking | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Sage-Med-Preview` | Thinking | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Qwen3.5-397B-A17B` | Thinking | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Qwen3.5-35B-A3B` | Non-Thinking | `vLLM 0.30.0` | `temp=0.0, max_tokens=2048/4096, enable_thinking=False` |
| `Qwen3.5-9B` | Thinking | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |

</details>

## Limitations & Responsible Use

- **Macroscopic vs. Microscopic Scope**: Training focuses on macroscopic clinical imaging (radiology, ultrasound, endoscopy) and does not transfer automatically to microscopic dense pathology nuclei detection.
- **Concise Visual Reasoning Scope**: Thinking mode emits brief visual observations rather than long-horizon differential diagnosis or treatment planning.
- **2D Slice Input**: Operates on 2D slices and does not natively ingest full 3D DICOM/NIfTI volumes without slice selection.
- **Clinical Safety & Privacy**: Benchmark accuracy does not establish clinical efficacy. Do not deploy for autonomous diagnosis, triage, or clinical decision-making. Ensure compliance with HIPAA/GDPR/local healthcare privacy regulations.

## License

- **Model & Repo (`MentX-MedGround-9B`)**: [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE))
- **Evaluation Toolkit (`MentX-MedEval`)**: [Apache License 2.0](https://github.com/MentX-MedAI/MentX-MedEval/blob/main/LICENSE)
- **Benchmark Dataset (`MentX-Grounding-Bench`)**: [CC BY-NC-SA 4.0](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench/blob/main/LICENSE) (Non-Commercial Research Only)

## Citation

```bibtex
@misc{mentx_medground_9b_2026,
  title  = {MentX-MedGround-9B: Medical Lesion Grounding and Longitudinal Follow-Up Vision-Language Model},
  author = {MentX Team},
  year   = {2026},
  url    = {https://huggingface.co/MentX-MedAI/MentX-MedGround-9B}
}
```

<sub>Endoscopy image in Figure 1 from Jha et al., Kvasir-SEG: A Segmented Polyp Dataset (2020).</sub>
