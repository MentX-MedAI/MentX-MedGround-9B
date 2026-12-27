<p align="center">
  <img src="assets/mentx_logo.png" alt="MentX" width="120" />
</p>

<h1 align="center">MentX-MedGround-9B</h1>

<p align="center">
  <b>面向多模态医学影像定位与纵向随访的开源 9B 视觉定位专家模型</b><br>
  缘启智慧（MentX）团队
</p>

<p align="center">
  🌐 <a href="https://mentx.com/">官网</a> &nbsp;|&nbsp;
  📝 <a href="https://mentx-medai.github.io/blog/mentx-medground-9b/">技术博客</a> &nbsp;|&nbsp;
  🤗 <a href="https://huggingface.co/MentX-MedAI/MentX-MedGround-9B">模型权重 (HF)</a> &nbsp;|&nbsp;
  🤖 <a href="https://modelscope.cn/models/MentX-MedAI/MentX-MedGround-9B">魔搭 ModelScope</a> &nbsp;|&nbsp;
  📊 <a href="https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench">评测数据集</a> &nbsp;|&nbsp;
  🧪 <a href="https://github.com/MentX-MedAI/MentX-MedEval">评测框架</a> &nbsp;|&nbsp;
  🚀 <a href="https://huggingface.co/spaces/hugging-apps/mentx-medground-9b">在线体验 Demo</a> &nbsp;|&nbsp;
  ⚖️ <a href="LICENSE">Apache-2.0</a> &nbsp;|&nbsp;
  🌍 <a href="README.md">English</a> / <b>简体中文</b>
</p>

> **重要声明**：`MentX-MedGround-9B` 是一款科研模型，**并非医疗器械**。其输出可能不完整或不准确，不能替代专业医疗建议、诊断或治疗。任何高风险、临床或商业场景使用均须由具备资质的专业人员复核，完成独立验证，并遵守适用的隐私、安全与医疗合规法规。

---

## 一、开源模型：`MentX-MedGround-9B`

真实临床诊疗场景高度复杂且对安全性要求极高，难以依靠单一通用大模型包打天下。我们认为，临床 AI 本质上是一项**多模态融合、多模型专业分工、多智能体协同的系统工程**——由专精感知模型提供准确、可验证的视觉空间证据，再与上层临床推理及多智能体编排协同工作。

然而，即便是当前主流的通用旗舰与大规模医学多模态模型，在能写出流畅文本报告的同时，面对精准空间定位时依然存在明显短板：容易漏检细微病灶、在正常阴性影像上产生幻觉误报，且难以在跨期随访中稳定追踪同一病灶。**`MentX-MedGround-9B`** 正是为补齐这一关键感知底座而打造的医学视觉定位专精模型。

**[`MentX-MedGround-9B`](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B)** 是 [缘启智慧（MentX）](https://mentx.com/) 团队基于 [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) 后训练并开源的 9B 医学视觉定位专精模型：

- **多模态病灶定位与阴性防幻觉**：覆盖 CT、MRI、X 光、超声与消化道内镜的病灶精准定位，同时在正常阴性影像上有效抑制误报。
- **双帧纵向 CT 随访分析**：跨前次与本次 CT 追踪同一靶病灶，并结合物理尺度判断病灶变化趋势。
- **精炼视觉推理输出**：在输出结构化定位结果前生成简明临床影像所见，兼顾可解释性与低延迟推理。
- **有效抑制灾难性遗忘、兼顾通用医学能力**：在同一 441 题 `MedBench 5.0` VLM 自测集上，`MedDetect` 较原始底座 `Qwen3.5-9B` 提升至 **4.8 倍**（`8.1 → 38.9`），同时 12 项综合得分不降反升 **`+5.0`**（`48.3 → 53.3`）。

<div align="center">

![](assets/qualitative_showcase.png)

*图 1：`MentX-Grounding-Bench` 上的真实预测（绿色虚线为标注框，青色实线为模型预测框）。*

</div>

### 评测表现

<div align="center">

![](assets/eval_overview.png)

*图 2：评测结果汇总。A、B 为多模型横向对比，C、D 为与同尺寸底座 `Qwen3.5-9B` 的前后对比，详细数据见下表。*

</div>

<details>
<summary><b>展开查看完整评测数值表（表 1–4）</b></summary>

#### 表 1：`MentX-Grounding-Bench`（统一 Greedy `temp=0.0`，3 遍均值）

> 所有模型均统一使用确定性 Greedy 解码（`temperature=0.0`，3 次运行取均值），以减少坐标随机抖动并保证结果可复现；每个模型均按 `T1 Overall F1@0.50` 三轮均值较高的模式取整行四项指标。完整推理引擎版本与解码参数见文末[评测环境与可复现配置](#推理引擎与解码配置)。

| 模型 | 参数规模 | T1 OvF1@0.5 ↑ | T1 Spec ↑ | T2 Joint@0.5 ↑ | T2 Dir Acc ↑ |
|---|---|---:|---:|---:|---:|
| **`MentX-MedGround-9B`（Ours）** | **9B Dense** | **44.76** | **84.81** | **38.89** | **53.57** |
| `Kimi-K3.1-Pro` | 2.8T-A104B | 35.26 | 75.11 | 12.70 | 38.49 |
| `LingSante-3.1-air-VL` | 124B-A5.5B | 23.92 | 67.09 | 3.57 | 39.69 |
| `Sage-Med-Preview` | 35B-A3B | 22.66 | 61.18 | 11.51 | 37.30 |
| `Qwen3.5-397B-A17B` | 397B-A17B | 19.75 | 69.20 | 1.59 | 26.59 |
| `Qwen3.5-35B-A3B` | 35B-A3B | 17.53 | 68.78 | 0.40 | 31.74 |
| `Qwen3.5-9B`（原始底座） | 9B Dense | 16.49 | 64.56 | 0.00 | 2.38 |

*注：T1 阳性病灶 `Recall@0.50` 从底座 `15.96%` 提升至本模型思考模式 `40.61%`；非思考模式（`enable_thinking=False`）下 `MentX-MedGround-9B` 的成绩为 `T1 OvF1@0.5 = 38.37`、`T1 Spec = 93.67`、`T2 Joint@0.5 = 33.73`。*

#### 表 2：`MedSG-Bench`

> 原基准出自 *MedSG-Bench*；外部基线成绩直接引自 *Sage-Med* 论文（[arXiv:2611.34575](https://arxiv.org/abs/2611.34575), Table 1）。`MentX-MedGround-9B`（思考模式，`temp=0.0, max_tokens=16384`）由 `MentX-MedEval` 在全部 9,630 题上本地实测。

| 类别 | 模型 | 参数规模 | ACC@0.3 ↑ | ACC@0.5 ↑ | ACC@0.7 ↑ | mIoU ↑ |
|---|---|---|---:|---:|---:|---:|
| 闭源商业旗舰 | `GPT-6.2-Sol` | Proprietary | 72.81 | 64.25 | 52.95 | 58.83 |
| **自研开源（Ours）** | **`MentX-MedGround-9B`** | **9B Dense** | **68.77** | **56.45** | **41.11** | **51.40** |
| 开源医学 MLLM | `Sage-Med-Preview` | 35B-A3B | 44.43 | 30.74 | 16.93 | 31.73 |
| 开源统一模型 | `SenseNova-U1-MoT` | 8B | 44.34 | 27.81 | 14.39 | 30.89 |
| 开源通用 MLLM | `Intern-S2-Preview` | 35B-A3B | 46.99 | 28.22 | 11.55 | 30.73 |
| 开源通用 MLLM | `Qwen3.8` | 27B | 42.12 | 24.15 | 10.47 | 28.89 |
| 开源通用 MLLM | `Gemma-4-IT` | 31B | 38.63 | 23.03 | 12.04 | 26.87 |
| 开源医学 MLLM | `LingSante-3.1-air-VL` | 124B-A5.5B | 30.46 | 15.03 | 4.74 | 20.08 |
| 开源通用 MLLM | `Qwen3.5` | 35B-A3B | 26.65 | 10.08 | 2.94 | 18.47 |
| 同尺寸底座 | `Qwen3.5` | 9B | 10.38 | 4.29 | 1.24 | 8.05 |
| 开源医学 MLLM | `MedGemma-1.5-IT` | 4B | 10.00 | 2.92 | 0.70 | 7.53 |

#### 表 3：域外与跨数据集泛化性对比

> 在统一结构化边界框评测协议下，于 6 个**完全未纳入训练**的外部独立临床分割数据集上评测，覆盖未见影像模态（冠脉 DSA 造影）、未见解剖部位（妇科/卵巢超声）以及独立跨数据集队列。评测时将**像素级分割掩码（mask）转换为归一化 `[0, 1000]` 边界框（bbox）**，按匈牙利 1-to-1 匹配计算 `mIoU`（底座 `Qwen3.5-9B` 使用非思考模式，`MentX-MedGround-9B` 使用思考模式）。

| 外部数据集 | 泛化层级 | `Qwen3.5-9B`（底座） | `MentX-MedGround-9B` | 净增益 |
|---|---|---:|---:|---:|
| `Coronary_Angiography_ISR` | 未见模态 + 未见器官 | 10.07 | **13.54** | +3.47 |
| `Cesarean_Scar_Defect` | 跨器官超声 | 10.79 | **22.53** | +11.74 |
| `MMOTU` | 跨器官超声 | 46.42 | **49.10** | +2.68 |
| `RCC-AID` | 同器官跨数据集 | 22.43 | **57.03** | +34.60 |
| `FAR-POLYP-SEG` | 同器官跨数据集 | 42.83 | **61.83** | +19.00 |
| `MR-US_Prostate_Holdout` | 跨数据集 | **23.29** | 18.92 | -4.37 |
| **6 临床域外集均值** | **6 个完全外部独立数据集** | **25.97** | **37.16** | **+11.19 (1.43×)** |

#### 表 4：通用医学能力保持（[MedBench 5.0](https://medbench.opencompass.org.cn/oldList) VLM 自测）

两款模型均在同一套 441 题（12 项任务）上采用贪心解码。

| 能力维度 / 子任务 | `Qwen3.5-9B`（底座，自测） | `MentX-MedGround-9B`（本模型，自测） | 变化 |
|---|---:|---:|---:|
| `MedDetect`（病灶定位） | 8.1 | **38.9** | **+30.8 (4.80×)** |
| `MedOCR`（医学单据识别） | 61.2 | **91.6** | **+30.4** |
| `MedClass`（疾病分类） | 75.9 | 72.4 | -3.5 |
| 医疗视觉感知与文本提取（大类） | 48.4 | **67.6** | **+19.2** |
| 跨模态语义理解与推理（5 项） | 29.8 | **30.8** | **+1.0** |
| 临床决策支持与推理（4 项） | 66.6 | 61.4 | -5.2 |
| **综合得分（12 项 / 441 题）** | **48.3** | **53.3** | **+5.0** |

</details>

---

## 二、评测基准：`MentX-Grounding-Bench`

### 为什么需要构建 `MentX-Grounding-Bench`？

现有公开医学视觉定位基准在临床病灶评估上仍不充分：

- **`MedDetect`（MedBench）**：采用线上黑盒计分、未公开真值标注，难以支持本地离线自动评测与开源复现；
- **`MedSG-Bench`**：侧重多图序列视觉匹配与解剖结构指代，在独立临床病灶定位、阴性拒检与纵向随访评估方面覆盖不足。

因此，我们从 **11 个公开医学影像数据集**中精选构建并开源了 **[`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench)**（CC BY-NC-SA 4.0，298 题 / 382 张 8-bit RGB PNG，覆盖 5 大影像模态与 8 个解剖部位）：

- **T1（`t1_localization`，214 题）**：单图临床病灶定位与阴性保持（135 阳 / 79 阴，覆盖腹部 CT、全身 CT、腕骨 X 光、脑 MRI、乳腺超声、胸部 CT、胸片、消化道内镜），主指标为纳入阴性误报框的全集 `Overall F1@0.50` 与显式阴性 `Specificity`。
- **T2（`t2_followup`，84 题）**：双帧纵向 CT 随访（84 位独立患者，增大 / 缩小 / 稳定严格 28/28/28 均衡），附带每帧物理像素间距（`mm/px`），主指标为双帧 IoU ≥ 0.50 且方向同时正确的 `Joint Acc@0.50` 与 `Direction Acc`。

<div align="center">

![](assets/benchmark_composition.png)

*图 3：`MentX-Grounding-Bench` 的数据构成。*

</div>

---

## 三、技术解读：MentX-RSI 与模型训练

MentX-MedGround-9B 采用三阶段后训练，将视觉感知与推理解耦，并通过可验证的空间奖励提升病灶定位能力。MentX-RSI 利用评测反馈迭代训练数据，同时跟踪模型的通用医学能力。

训练架构与迭代过程详见[技术博客](https://mentx-medai.github.io/blog/mentx-medground-9b/)。

---

## 四、快速部署与推理

### 方式 A：使用 vLLM 启动 OpenAI 兼容服务（推荐）

```bash
bash examples/serve_vllm.sh MentX-MedAI/MentX-MedGround-9B 8000
```

等价于：

```bash
vllm serve MentX-MedAI/MentX-MedGround-9B \
  --host 127.0.0.1 --port 8000 \
  --served-model-name MentX-MedGround-9B \
  --max-model-len 40960 \
  --dtype bfloat16 \
  --generation-config vllm
```

启动后通过 OpenAI 兼容接口调用（`enable_thinking` 设为 `False` 即为非思考模式）：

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

### 方式 B：使用 Transformers 本地推理

```bash
# 单图病灶定位（使用脚本内置的通用定位提示词）
python examples/infer_transformers.py --image path/to/ct_slice.png

# 双帧随访：先传前次影像、再传本次影像，请按实际影像填写示例文件中的像素间距
python examples/infer_transformers.py --image prior.png current.png --prompt-file examples/followup_prompt.txt
```

加 `--no-thinking` 即为非思考模式（阴性特异度更高）。评测所用的提示词格式可参考 [`MentX-Grounding-Bench`](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench) 中各题的 `question` 字段。

---

### 社区在线体验与量化版本

感谢 Hugging Face 开源团队与开源社区贡献者为本模型搭建在线交互体验 Demo，并提供适用于本地轻量化推理的 GGUF 量化版本：

- **在线体验 Demo（Hugging Face Spaces / ZeroGPU）**：[hugging-apps/mentx-medground-9b](https://huggingface.co/spaces/hugging-apps/mentx-medground-9b)
- **GGUF 量化版本**（适用于 `llama.cpp` / LM Studio 本地推理）：
  - **bartowski**（imatrix 校准量化）：[Hugging Face](https://huggingface.co/bartowski/MentX-MedAI_MentX-MedGround-9B-GGUF) | [ModelScope](https://modelscope.cn/models/bartowski/MentX-MedAI_MentX-MedGround-9B-GGUF)
  - **mradermacher**（静态量化）：[Hugging Face](https://huggingface.co/mradermacher/MentX-MedGround-9B-GGUF)

> **说明：** 在线 Demo 与 GGUF 量化版本均由社区贡献，MentX 未对量化版进行官方基准评测；文档中所有评测指标均基于官方 BF16 原版权重测得。对于细粒度病灶定位任务，通常建议优先选用较高精度档位（如 `Q8_0` 或 `Q6_K` 搭配 `mmproj-bf16` / `mmproj-f16`），以减少低比特量化带来的坐标精度损失。

## 五、评测复现（`MentX-MedEval`）

使用 `MentX-MedEval` 可复现三套医学影像定位评测。

| 内容 | 平台 | 仓库 | 许可协议 |
|---|---|---|---|
| 模型主仓 | GitHub | [MentX-MedGround-9B](https://github.com/MentX-MedAI/MentX-MedGround-9B) | Apache-2.0 |
| 模型权重 | Hugging Face / ModelScope | [HF](https://huggingface.co/MentX-MedAI/MentX-MedGround-9B) / [魔搭](https://modelscope.cn/models/MentX-MedAI/MentX-MedGround-9B) | Apache-2.0 |
| 评测数据集 | Hugging Face / ModelScope | [HF](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench) / [魔搭](https://modelscope.cn/datasets/MentX-MedAI/MentX-Grounding-Bench) | CC BY-NC-SA 4.0 |
| 评测框架 | GitHub | [MentX-MedEval](https://github.com/MentX-MedAI/MentX-MedEval) | Apache-2.0 |

```bash
pip install "mentx-medeval[hf] @ git+https://github.com/MentX-MedAI/MentX-MedEval.git"

# 一键评测 MentX-Grounding-Bench（自动从 HuggingFace 拉取数据集）
mentx-grounding-eval run \
  --benchmark mentx_grounding \
  --hf-repo MentX-MedAI/MentX-Grounding-Bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model MentX-MedGround-9B \
  --enable-thinking --max-tokens 16384 \
  --out outputs/my_run
```

如需复现 `MedSG-Bench` 与 6 个外部 OOD 临床队列，请查阅 **[`MentX-MedEval/grounding/README.md`](https://github.com/MentX-MedAI/MentX-MedEval/blob/main/grounding/README.md)**。

### 推理引擎与解码配置

表 1 所有结果均在 `MentX-MedEval` 上统一采用确定性 Greedy 解码（`temperature=0.0`，3 遍独立运行取均值）采集。

<details>
<summary><b>展开查看各模型推理引擎与解码配置</b></summary>

| 模型 | 上榜模式 | 推理引擎与版本 | 解码配置 |
|---|---|---|---|
| `MentX-MedGround-9B` | 思考模式 | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Kimi-K3.1-Pro` | 思考模式 | `SGLang (dev, 41208373c)` | `temp=0.0, max_tokens=16384, thinking=True` |
| `LingSante-3.1-air-VL` | 思考模式 | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Sage-Med-Preview` | 思考模式 | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Qwen3.5-397B-A17B` | 思考模式 | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |
| `Qwen3.5-35B-A3B` | 非思考模式 | `vLLM 0.30.0` | `temp=0.0, max_tokens=2048/4096, enable_thinking=False` |
| `Qwen3.5-9B` | 思考模式 | `vLLM 0.30.0` | `temp=0.0, max_tokens=16384, enable_thinking=True` |

</details>

## 局限性与使用须知

- **宏观影像范围**：训练聚焦宏观临床影像（放射、超声、内镜），不能直接迁移到病理切片等显微图像的密集细胞核检测。
- **精简视觉推理**：思考模式输出的是简短的影像观察，不提供长链条鉴别诊断或治疗方案。
- **2D 切片输入**：模型以 2D 切片为输入，不能直接读取完整的 3D DICOM / NIfTI 体数据，需先选取切片。
- **临床安全与隐私**：基准分数不代表临床有效性，请勿用于自主诊断、分诊或临床决策；使用时须遵守当地医疗数据隐私法规。

## 许可协议

- **模型与主仓（`MentX-MedGround-9B`）**：[Apache License 2.0](LICENSE)（详见 [NOTICE](NOTICE)）
- **评测框架（`MentX-MedEval`）**：[Apache License 2.0](https://github.com/MentX-MedAI/MentX-MedEval/blob/main/LICENSE)
- **评测数据集（`MentX-Grounding-Bench`）**：[CC BY-NC-SA 4.0](https://huggingface.co/datasets/MentX-MedAI/MentX-Grounding-Bench/blob/main/LICENSE)（仅限非商业研究）

## 引用

```bibtex
@misc{mentx_medground_9b_2026,
  title  = {MentX-MedGround-9B: Medical Lesion Grounding and Longitudinal Follow-Up Vision-Language Model},
  author = {MentX Team},
  year   = {2026},
  url    = {https://huggingface.co/MentX-MedAI/MentX-MedGround-9B}
}
```

<sub>图 1 内镜图像来源：Jha 等，Kvasir-SEG: A Segmented Polyp Dataset，2020。</sub>
