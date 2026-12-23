# Awesome-Pathology-Agents

Awesome papers and datasets specifically focused on computational pathology. <img src="CPath_Agents.png" width="500px" align="right" />

- [Awesome-Pathology-Agents](#awesome-pathology-agents)
  - [Survey](#survey)
  - [Papers](#papers)
    - [Perception](#perception)
    - [Reasoning](#reasoning)
    - [Planning](#planning)
    - [Tool Use](#tool-use)
    - [Memory](#memory)
    - [Self-improvement](#self-improvement)
    - [Discovery](#discovery)
    - [Benchmarking](#benchmarking)
  - [Datasets](#datasets)
    - [Patch Level Datasets](#patch-level-datasets)
    - [Slide Level Datasets](#slide-level-datasets)
    - [Datasets](#datasets)
  - [Contact](#contact)
  - [Star History](#star-history)
  - [Citation](#citation)

⭐: means papers that help you get started quickly.

## Survey
* [Agentic systems in computational pathology: architectures, evidence, and translational challenges](https://link.springer.com/article/10.1186/s12967-026-08829-0), Journal of Translational Medicine 2026.
* [Computational Pathology in the Era of Emerging Foundation and Agentic AI -- International Expert Perspectives on Clinical Integration and Translational Readiness](https://arxiv.org/abs/2603.05884), arXiv 2026.
* [The Landscape of Computational Pathology Agents From Static Analysis to Autonomous Diagnostic Workflows](https://www.techrxiv.org/users/1013270/articles/1373368-the-landscape-of-computational-pathology-agents-from-static-analysis-to-autonomous-diagnostic-workflows), TechRxiv 2026, [![Star](https://img.shields.io/github/stars/G14nTDo4/Awesome-Pathology-Agents.svg?style=social&label=Star)](https://github.com/G14nTDo4/Awesome-Pathology-Agents)
* ⭐ [SWAN: Standardized WSI Agent Nexus](https://github.com/G14nTDo4/SWAN), 2026, [![Star](https://img.shields.io/github/stars/G14nTDo4/SWAN.svg?style=social&label=Star)](https://github.com/G14nTDo4/SWAN)

## Papers

### Perception

* [PathAlign: A vision–language model for whole slide images in histopathology](https://arxiv.org/abs/2406.19578), MICCAI COMPAYL Workshop 2024.
* [WsiCaption: Multiple Instance Generation of Pathology Reports for Gigapixel Whole-Slide Images](https://link.springer.com/chapter/10.1007/978-3-031-72083-3_51), MICCAI 2024 oral, [![Star](https://img.shields.io/github/stars/cpystan/Wsi-Caption.svg?style=social&label=Star)](https://github.com/cpystan/Wsi-Caption).
* [HistGen: Histopathology Report Generation via Local-Global Feature Encoding and Cross-Modal Context Interaction](https://link.springer.com/chapter/10.1007/978-3-031-72083-3_18), MICCAI 2024, [![Star](https://img.shields.io/github/stars/dddavid4real/HistGen.svg?style=social&label=Star)](https://github.com/dddavid4real/HistGen).
* [PathChat: A multimodal generative AI copilot for human pathology](https://www.nature.com/articles/s41586-024-07618-3), Nature 2024.
* [A Knowledge-enhanced Pathology Vision-language Foundation Model for Cancer Diagnosis](https://arxiv.org/abs/2412.13126), arXiv 2024, [![Star](https://img.shields.io/github/stars/MAGIC-AI4Med/KEEP.svg?style=social&label=Star)](https://github.com/MAGIC-AI4Med/KEEP).
* [Virchow: A Million-Slide Digital Pathology Foundation Model](https://arxiv.org/abs/2309.07778), arxiv 2023.
* [Virchow2: Scaling Self-Supervised Mixed Magnification Models in Pathology](https://arxiv.org/abs/2408.00738), arXiv 2025.
* [VISTA-PATH: An interactive foundation model for pathology image segmentation and quantitative analysis in computational pathology](https://arxiv.org/abs/2601.16451), arXiv 2026, [![Star](https://img.shields.io/github/stars/zhihuanglab/VISTA-PATH.svg?style=social&label=Star)](https://github.com/zhihuanglab/VISTA-PATH).
* [ALPaCA: Adapting Llama for Pathology Context Analysis to enable slide-level question answering](https://www.medrxiv.org/content/10.1101/2025.04.22.25326190v1), medrxiv 2025.
* [MUSK: A vision–language foundation model for precision oncology](https://www.nature.com/articles/s41586-024-08378-w), Nature 2025, [![Star](https://img.shields.io/github/stars/lilab-stanford/MUSK.svg?style=social&label=Star)](https://github.com/lilab-stanford/MUSK).
* [TITAN: A multimodal whole-slide foundation model for pathology](https://www.nature.com/articles/s41591-025-03982-3), Nature Medicine 2025, [![Star](https://img.shields.io/github/stars/mahmoodlab/TITAN.svg?style=social&label=Star)](https://github.com/mahmoodlab/TITAN).
* [UNI: Towards a general-purpose foundation model for computational pathology](https://www.nature.com/articles/s41591-024-02857-3), Nature Medicine 2024, [![Star](https://img.shields.io/github/stars/mahmoodlab/UNI.svg?style=social&label=Star)](https://github.com/mahmoodlab/UNI).
* ⭐ [CONCH: A visual-language foundation model for computational pathology](https://www.nature.com/articles/s41591-024-02856-4), Nature Medicine 2024, [![Star](https://img.shields.io/github/stars/mahmoodlab/CONCH.svg?style=social&label=Star)](https://github.com/mahmoodlab/CONCH).
* [PLIP: A visual–language foundation model for pathology image analysis using medical Twitter](https://www.nature.com/articles/s41591-023-02504-3), Nature Medicine 2023, [![Star](https://img.shields.io/github/stars/pharmai/plip.svg?style=social&label=Star)](https://github.com/pharmai/plip).
* [Multi-Resolution Pathology-Language Pre-training Model with Text-Guided Visual Representation](https://openaccess.thecvf.com/content/CVPR2025/html/Albastaki_Multi-Resolution_Pathology-Language_Pre-training_Model_with_Text-Guided_Visual_Representation_CVPR_2025_paper.html), CVPR 2025, [![Star](https://img.shields.io/github/stars/BasitAlawode/MR-PLIP.svg?style=social&label=Star)](https://github.com/BasitAlawode/MR-PLIP).
* [PathFLIP: Fine-grained Language-Image Pretraining for Versatile Computational Pathology](https://arxiv.org/pdf/2512.17621), AAAI 2026, [![Star](https://img.shields.io/github/stars/cyclexfy/PathFLIP.svg?style=social&label=Star)](https://github.com/cyclexfy/PathFLIP).
* [PathOrchestra: a comprehensive foundation model for computational pathology with over 100 diverse clinical-grade tasks](https://www.nature.com/articles/s41746-025-02027-w), npj digital medicine 2025, [![Star](https://img.shields.io/github/stars/yanfang-research/PathOrchestra.svg?style=social&label=Star)](https://github.com/yanfang-research/PathOrchestra).
* [PathoDuet: Foundation models for pathological slide analysis of H&E and IHC stains](https://www.sciencedirect.com/science/article/abs/pii/S1361841524002147), MedIA 2024, [![Star](https://img.shields.io/github/stars/openmedlab/PathoDuet.svg?style=social&label=Star)](https://github.com/openmedlab/PathoDuet).
* [Prov-GigaPath: A whole-slide foundation model for digital pathology from real-world data](https://www.nature.com/articles/s41586-024-07441-w), Nature 2024, [![Star](https://img.shields.io/github/stars/prov-gigapath/prov-gigapath.svg?style=social&label=Star)](https://github.com/prov-gigapath/prov-gigapath).
* [Beyond Relevance: Bayesian Evidence Acquisition for Agentic Whole-Slide Image Reasoning](https://arxiv.org/pdf/2608.05757), arxiv 2026, [![Star](https://img.shields.io/github/stars/bryanwong17/BEACON.svg?style=social&label=Star)](https://github.com/bryanwong17/BEACON).
* ⭐ [PRISM2: End-to-end multimodal pathology foundation model with clinical dialogue](https://www.nature.com/articles/s41591-026-04521-4), Nature Medicine 2026, [Huggingface](https://huggingface.co/paige-ai/Prism2).

* [DeepSpot: Leveraging Spatial Context for Enhanced Spatial Transcriptomics Prediction from H&E Images](https://www.medrxiv.org/content/10.1101/2025.02.09.25321567v3), medRxiv 2025, [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpot.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpot).
* [DeepSpot2Cell: Predicting Virtual Single-Cell Spatial Transcriptomics from H&E images using Spot-Level Supervision](https://openreview.net/forum?id=ofCkwXQKaz), NeurIPS 2025 Imageomics, [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpot2Cell.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpot2Cell).
* [DeepSpot-M: a multimodal foundation model for transcriptome-wide virtual spatial transcriptomics from histology](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1), medRxiv 2026, [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpotM.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpotM).
* [Virtual spatial transcriptomics links kidney histopathology to disease-associated molecular programs](https://www.medrxiv.org/content/10.64898/2026.11.17.26368273v1), medRxiv 2026, [![Star](https://img.shields.io/github/stars/ratschlab/projects2026-kidney-kpmp-analysis.svg?style=social&label=Star)](https://github.com/ratschlab/projects2026-kidney-kpmp-analysis).
* [AESTETIK: AutoEncoder for Spatial Transcriptomics Expression with Topology and Image Knowledge](https://doi.org/10.1093/bioinformatics/btag316), Bioinformatics 2026, [![Star](https://img.shields.io/github/stars/ratschlab/aestetik.svg?style=social&label=Star)](https://github.com/ratschlab/aestetik).

### Reasoning
* [BEACON: Beyond Relevance: Bayesian Evidence Acquisition for Agentic Whole-Slide Image Reasoning](https://arxiv.org/abs/2608.05757), arXiv 2026, [![Star](https://img.shields.io/github/stars/bryanwong17/BEACON.svg?style=social&label=Star)](https://github.com/bryanwong17/BEACON).
* ⭐ [PathAgent: Toward Interpretable Analysis of Whole-slide Pathology Images via Large Language Model-based Agentic Reasoning](https://arxiv.org/abs/2511.17052), ECCV 2026, [![Star](https://img.shields.io/github/stars/G14nTDo4/PathAgent.svg?style=social&label=Star)](https://github.com/G14nTDo4/PathAgent).
* [PathPocket: A Multi-modal Agentic Co-pilot for Evidence Grounded Computational Pathology](https://arxiv.org/abs/2606.08093), arXiv 2026.
* [PathReasoner-R1: Instilling Structured Reasoning into Pathology Vision-Language Model via Knowledge-Guided Policy Optimization](https://arxiv.org/abs/2601.21617), arXiv 2026, [![Star](https://img.shields.io/github/stars/cyclexfy/PathReasoner-R1.svg?style=social&label=Star)](https://github.com/cyclexfy/PathReasoner-R1)
* [PathNavigate: A Training-Free Pathology Agent with Surprise-Guided Scan and Shared Slide Memory for Whole-Slide Image VQA](https://arxiv.org/abs/2605.23559), arxiv 2026, [![Star](https://img.shields.io/github/stars/cs-w0r1d/qcagent.svg?style=social&label=Star)](https://github.com/cs-w0r1d/qcagent)
* [QCAgent: An agentic framework for quality-controllable pathology report generation from whole slide image](https://arxiv.org/abs/2603.01647), arXiv 2026, [![Star](https://img.shields.io/github/stars/Pureeeee/PathNavigate_.svg?style=social&label=Star)](https://github.com/Pureeeee/PathNavigate_)
* [Discovering Pathology Rationale and Token Allocation for Efficient Multimodal Pathology Reasoning](https://arxiv.org/abs/2505.15687), arXiv 2025.
* ⭐ [SlideSeek: Evidence-based diagnostic reasoning with multi-agent copilot for human pathology](https://arxiv.org/abs/2506.20964), arXiv 2025.
* [SmartPath-R1: A Versatile Pathology Co-pilot via Reasoning Enhanced Multimodal Large Language Model](https://arxiv.org/abs/2507.17303), arXiv 2025.
* ⭐ [Pathology-CoT: Learning Visual Chain-of-Thought Agent from Expert Whole Slide Image Diagnosis Behavior](https://arxiv.org/abs/2510.04587), Nature Biomedical Engineering 2026, [![Star](https://img.shields.io/github/stars/zhihuanglab/Pathology-CoT.svg?style=social&label=Star)](https://github.com/zhihuanglab/Pathology-CoT).
* [TeamPath: Building MultiModal Pathology Experts with Reasoning AI Copilots](https://www.researchsquare.com/article/rs-8098264/v1), arXiv 2025.
* [Patho-R1: A Multimodal Reinforcement Learning-Based Pathology Expert Reasoner](https://arxiv.org/abs/2505.11404), AAAI 2026, [![Star](https://img.shields.io/github/stars/Wenchuan-Zhang/Patho-R1.svg?style=social&label=Star)](https://github.com/Wenchuan-Zhang/Patho-R1).
* [CPath-Omni: A Unified Multimodal Foundation Model for Patch and Whole Slide Image Analysis in Computational Pathology](https://openaccess.thecvf.com/content/CVPR2025/html/Sun_CPath-Omni_A_Unified_Multimodal_Foundation_Model_for_Patch_and_Whole_CVPR_2025_paper.html), CVPR 2025, [![Star](https://img.shields.io/github/stars/PathFoundation/CPath-Omni.svg?style=social&label=Star)](https://github.com/PathFoundation/CPath-Omni).
* ⭐ [SlideChat: A Large Vision-Language Assistant for Whole-Slide Pathology Image Understanding](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_SlideChat_A_Large_Vision-Language_Assistant_for_Whole-Slide_Pathology_Image_Understanding_CVPR_2025_paper.html), CVPR 2025, [![Star](https://img.shields.io/github/stars/uni-medical/SlideChat.svg?style=social&label=Star)](https://github.com/uni-medical/SlideChat).
* [PolyPath: Adapting a Large Multimodal Model for Multislide Pathology Report Generation](https://arxiv.org/abs/2502.10536), arxiv 2025.
* [PathAsst: A Generative Foundation AI Assistant towards Artificial General Intelligence of Pathology](https://ojs.aaai.org/index.php/AAAI/article/view/28308), AAAI 2024, [![Star](https://img.shields.io/github/stars/superjamessyx/Generative-Foundation-AI-Assistant-for-Pathology.svg?style=social&label=Star)](https://github.com/superjamessyx/Generative-Foundation-AI-Assistant-for-Pathology).
* ⭐ [WSI-LLaVA: A Multimodal Large Language Model for Whole Slide Image](https://openaccess.thecvf.com/content/ICCV2025/html/Liang_WSI-LLaVA_A_Multimodal_Large_Language_Model_for_Whole_Slide_Image_ICCV_2025_paper.html), ICCV 2025, [![Star](https://img.shields.io/github/stars/XinhengLyu/WSI-LLaVA.svg?style=social&label=Star)](https://github.com/XinhengLyu/WSI-LLaVA).
* [HistoGPT: Generating dermatopathology reports from gigapixel whole slide images with HistoGPT](https://www.nature.com/articles/s41467-025-60014-x), Narture Communications 2025, [![Star](https://img.shields.io/github/stars/marrlab/HistoGPT.svg?style=social&label=Star)](https://github.com/marrlab/HistoGPT).
* ⭐ [Quilt-LLaVA: Visual Instruction Tuning by Extracting Localized Narratives from Open-Source Histopathology Videos](https://www.nature.com/articles/s41586-024-07618-3), CVPR 2024, [![Star](https://img.shields.io/github/stars/aldraus/quilt-llava.svg?style=social&label=Star)](https://github.com/aldraus/quilt-llava).
* [ALPaCA: Adapting Llama for Pathology Context Analysis to enable slide-level question answering](https://www.medrxiv.org/content/10.1101/2025.04.22.25326190v1), medrix 2025, [Huggingface](https://huggingface.co/CNX-PathLLM/Llama-slideQA).
* [Hulu-Med: A Transparent Generalist Model towards Holistic Medical Vision-Language Understanding](https://arxiv.org/pdf/2510.08668), arxiv 2025.
* [PathFound: An Agentic Multimodal Model Activating Evidence-seeking Pathological Diagnosis](https://arxiv.org/abs/2512.23545), MedIA 2026.
* [Adaptive Diagnostic Reasoning Framework for Pathology with Multimodal Large Language Models](https://www.nature.com/articles/s43856-026-01491-z), Communications Medicine 2026.

### Planning

* [PathFinder: A Multi-Modal Multi-Agent System for Medical Diagnostic Decision-Making Applied to Histopathology](https://arxiv.org/abs/2502.08916), ICCV 2025.
* ⭐ [CPathAgent: An Agent-based Foundation Model for Interpretable High-Resolution Pathology Image Analysis Mimicking Pathologists’ Diagnostic Logic](https://arxiv.org/pdf/2505.20510), NeurIPS 2025.
* [SurvAgent: Hierarchical CoT-Enhanced Case Banking and Dichotomy-Based Multi-Agent System for Multimodal Survival Prediction](https://arxiv.org/abs/2511.16635), arXiv 2025.
* ⭐ [GIANT: Navigating Gigapixel Pathology Images with Large Multimodal Models](https://arxiv.org/pdf/2511.19652), arxiv 2025, [![Star](https://img.shields.io/github/stars/The-Obstacle-Is-The-Way/gigapixel-goblin.svg?style=social&label=Star)](https://github.com/The-Obstacle-Is-The-Way/gigapixel-goblin).

### Tool Use

* [WSI-Agents: A Collaborative Multi-agent System for Multi-modal Whole Slide Image Analysis](https://arxiv.org/abs/2507.14680), MICCAI 2025, [![Star](https://img.shields.io/github/stars/XinhengLyu/WSI-Agents.svg?style=social&label=Star)](https://github.com/XinhengLyu/WSI-Agents).
* [UnPuzzle: A Unified Framework for Pathology Image Analysis](https://arxiv.org/abs/2503.03152), arXiv 2025, [![Star](https://img.shields.io/github/stars/Puzzle-Logic/UnPuzzle.svg?style=social&label=Star)](https://github.com/Puzzle-Logic/UnPuzzle).
* [Patho-AgenticRAG: Towards Multimodal Agentic Retrieval-Augmented Generation for Pathology VLMs via Reinforcement Learning](https://arxiv.org/abs/2508.02258), AAAI 2026, [![Star](https://img.shields.io/github/stars/Wenchuan-Zhang/Patho-AgenticRAG.svg?style=social&label=Star)](https://github.com/Wenchuan-Zhang/Patho-AgenticRAG).
* [Development and validation of an autonomous artificial intelligence agent for clinical decision-making in oncology](https://www.nature.com/articles/s43018-025-00991-6?fromPaywallRec=false), Nature Cancer 2025, [![Star](https://img.shields.io/github/stars/Dyke-F/LLM_RAG_Agent.svg?style=social&label=Star)](https://github.com/Dyke-F/LLM_RAG_Agent).

### Memory

* [Patho-AgenticRAG: Towards Multimodal Agentic Retrieval-Augmented Generation for Pathology VLMs via Reinforcement Learning](https://arxiv.org/abs/2508.02258), AAAI 2026, [![Star](https://img.shields.io/github/stars/Wenchuan-Zhang/Patho-AgenticRAG.svg?style=social&label=Star)](https://github.com/Wenchuan-Zhang/Patho-AgenticRAG).
* [TissueLab: A co-evolving agentic AI system for medical imaging analysis](https://arxiv.org/abs/2509.20279), arXiv 2025, [![Star](https://img.shields.io/github/stars/zhihuanglab/TissueLab.svg?style=social&label=Star)](https://github.com/zhihuanglab/TissueLab).

### Self-improvement

* [TissueLab: A co-evolving agentic AI system for medical imaging analysis](https://arxiv.org/abs/2509.20279), arXiv 2025, [![Star](https://img.shields.io/github/stars/zhihuanglab/TissueLab.svg?style=social&label=Star)](https://github.com/zhihuanglab/TissueLab).

### Discovery

* [An agentic framework for autonomous scientific discovery in cancer pathology](https://www.nature.com/articles/s41591-026-04357-y)，Nature Medicine 2026.
* [SAGE: Agentic Framework for Interpretable and Clinically Translatable Computational Pathology Biomarker Discovery](https://arxiv.org/abs/2602.00953), arXiv 2026.

### Benchmarking

* ⭐ [A benchmark study of vision and pathology foundation models for computational pathology](https://www.nature.com/articles/s41467-026-76004-6), Nature Communications 2026.
* [OmniPathoVQA: Benchmarking pathology vision–language models with Encyclopedia-scale knowledge](https://www.sciencedirect.com/science/article/abs/pii/S1361841526002653), Medical Image Analysis 2026.
* [PathAgentBench: Benchmarking Evidence-Seeking Vision-Language Models on Whole-Slide Pathology Image](https://arxiv.org/abs/2607.19261), arxiv 2026, [![Star](https://img.shields.io/github/stars/dankail/EviPathBench.svg?style=social&label=Star)](https://github.com/dankail/EviPathBench).
* [Do Pathology Vision-Language Models Truly See Pathology?](https://arxiv.org/abs/2607.21065), arxiv 2026.
* [PathView-Bench: Can Multimodal Large Language Models Achieve Fine-grained Multiscale Understanding of Pathology Images?](https://arxiv.org/abs/2607.28318), arxiv 2026.

## Datasets

### Patch Level Datasets

| Dataset              | Open-ended or Close-ended                       | Number of Questions  | Number of Images   | Link     | Task |
| -------------------- | ----------------------------------------------- | -------------------- | ------------------ | -------- | ---- |
| PathMMU              | Close-ended                                     | 33,428               | 24,067             | [Data](https://huggingface.co/datasets/jamessyx/PathMMU) | Visual Question Answering |
| PathVQA              | Open-ended                                      | 32,632               | 4,289              | [Data](https://huggingface.co/datasets/flaviagiammarino/path-vqa) | Visual Question Answering |
| MicroVQA             | Close-ended                                     | 1,042(Test)          | -                  | [Data](https://huggingface.co/datasets/jmhb/microvqa) | Visual Question Answering |
| Quilt_VQA            | Open-ended                                      | 1,283                | 985                | [Data](https://huggingface.co/datasets/wisdomik/Quilt_VQA) | Visual Question Answering |

### Slide Level Datasets

| Dataset              | Open-ended or Close-ended                       | Number of Questions  | Number of Images   | Link     | Task |
| -------------------- | ----------------------------------------------- | -------------------- | ------------------ | -------- | ---- |
| WSI-VQA              | Open-ended and Close-ended                      | 977                  | 8,671              | [Data](https://github.com/cpystan/WSI-VQA) | Visual Question Answering |
| WSI-Bench            | Open-ended and Close-ended                      | 175,450(Train) + 4,119(Test) | 9,642(Train) + 208(Test) | [Data](https://huggingface.co/datasets/LyuLucas/WSI-Bench) | Visual Question Answering |
| SlideBench-VQA       | Close-ended                                     | 7,827(TCGA) + 7,247(BCNB) | 734(TCGA) + 1,058(BCNB)     | [Data](https://huggingface.co/datasets/General-Medical-AI/SlideChat) | Visual Question Answering |
| PathCap              | Open-ended                                      | 9,727(GTEx) captions | 7795(Train) + 948(Val) + 984(Test)| [Data](http://gtexportal.org/home/histologyPage) | Caption Generation |
| HEST-1k              | Histology-spatial transcriptomics               | 1,229 slide-st pairs | 1,229 slide-st pairs | [Data](https://huggingface.co/datasets/MahmoodLab/hest) | Gene Expression Prediction |
| STimage-1K4M         | Histology-spatial transcriptomics               | 1,149 slide-st pairs | 1,149 slide-st pairs | [Data](https://huggingface.co/datasets/jiawennnn/STimage-1K4M) | Gene Expression Prediction |


### Datasets

* ⭐ [PathMMU: A Massive Multimodal Expert-Level Benchmark for Understanding and Reasoning in Pathology](https://link.springer.com/chapter/10.1007/978-3-031-73033-7_4), ECCV 2024, [![Star](https://img.shields.io/github/stars/PathMMU-Benchmark/PathMMU.svg?style=social&label=Star)](https://github.com/PathMMU-Benchmark/PathMMU).
* ⭐ [WSI-VQA: Interpreting Whole Slide Images by Generative Visual Question Answering](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05355.pdf), ECCV 2024, [![Star](https://img.shields.io/github/stars/cpystan/WSI-VQA.svg?style=social&label=Star)](https://github.com/cpystan/WSI-VQA).
* [PathBench: Advancing the Benchmark of Large Multimodal Models for Pathology Image Understanding at Patch and Whole Slide Level](https://ieeexplore.ieee.org/abstract/document/11062674/), TMI 2025.
* [PathoGaze1.0: Eye-Tracking, Mouse Tracking, Stimulus Tracking, and Decision-Making Datasets in Digital Pathology](https://arxiv.org/abs/2510.24653), arXiv 2025.
* [PathGen-1.6M: 1.6 Million Pathology Image-text Pairs Generation through Multi-agent Collaboration](https://openreview.net/forum?id=rFpZnn11gj), ICLR 2025 oral, [![Star](https://img.shields.io/github/stars/PathFoundation/PathGen-1.6M.svg?style=social&label=Star)](https://github.com/PathFoundation/PathGen-1.6M).
* [Quilt-1M: One Million Image-Text Pairs for Histopathology](https://proceedings.neurips.cc/paper_files/paper/2023/file/775ec578876fa6812c062644964b9870-Paper-Datasets_and_Benchmarks.pdf), NeurIPS 2023, [![Star](https://img.shields.io/github/stars/wisdomikezogwo/quilt1m.svg?style=social&label=Star)](https://github.com/wisdomikezogwo/quilt1m).
* [Hest-1k: A dataset for spatial transcriptomics and histology image analysis](https://proceedings.neurips.cc/paper_files/paper/2024/file/60a899cc31f763be0bde781a75e04458-Paper-Datasets_and_Benchmarks_Track.pdf), NeurIPS 2024, [![Star](https://img.shields.io/github/stars/mahmoodlab/hest.svg?style=social&label=Star)](https://github.com/mahmoodlab/hest).
* [TCGA virtual spatial transcriptomics atlas](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1), medRxiv 2026, [Data](https://huggingface.co/datasets/ratschlab/TCGA_virtual_spatial_transcriptomics_atlas), [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpotM.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpotM).
* [HEST Xenium virtual spatial transcriptomics](https://www.medrxiv.org/content/10.64898/2026.06.19.26356060v1), medRxiv 2026, [Data](https://huggingface.co/datasets/ratschlab/HEST_Xenium_virtual_spatial_transcriptomics), [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpotM.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpotM).
* [KPMP virtual spatial transcriptomics atlas](https://www.medrxiv.org/content/10.64898/2026.11.17.26368273v1), medRxiv 2026, [Data](https://huggingface.co/datasets/ratschlab/KPMP_virtual_spatial_transcriptomics_atlas), [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpotM.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpotM).
* [KPMP Xenium virtual spatial transcriptomics](https://www.medrxiv.org/content/10.64898/2026.11.17.26368273v1), medRxiv 2026, [Data](https://huggingface.co/datasets/ratschlab/KPMP_Xenium_virtual_spatial_transcriptomics), [![Star](https://img.shields.io/github/stars/ratschlab/DeepSpotM.svg?style=social&label=Star)](https://github.com/ratschlab/DeepSpotM).
* [STimage-1K4M: A histopathology image-gene expression dataset for spatial transcriptomics](https://proceedings.neurips.cc/paper_files/paper/2024/file/3ef2b740cb22dcce67c20989cb3d3fce-Paper-Datasets_and_Benchmarks_Track.pdf), NeurIPS 2024, Benchmark, [![Star](https://img.shields.io/github/stars/JiawenChenn/STimage-1K4M.svg?style=social&label=Star)](https://github.com/JiawenChenn/STimage-1K4M).
* ⭐ [SlideChat: A Large Vision-Language Assistant for Whole-Slide Pathology Image Understanding](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_SlideChat_A_Large_Vision-Language_Assistant_for_Whole-Slide_Pathology_Image_Understanding_CVPR_2025_paper.html), CVPR 2025, [![Star](https://img.shields.io/github/stars/uni-medical/SlideChat.svg?style=social&label=Star)](https://github.com/uni-medical/SlideChat).
* ⭐ [WSI-LLaVA: A Multimodal Large Language Model for Whole Slide Image](https://openaccess.thecvf.com/content/ICCV2025/html/Liang_WSI-LLaVA_A_Multimodal_Large_Language_Model_for_Whole_Slide_Image_ICCV_2025_paper.html), ICCV 2025, [![Star](https://img.shields.io/github/stars/XinhengLyu/WSI-LLaVA.svg?style=social&label=Star)](https://github.com/XinhengLyu/WSI-LLaVA).
* [PLIP: A visual–language foundation model for pathology image analysis using medical Twitter](https://www.nature.com/articles/s41591-023-02504-3), Nature Medicine 2023, [![Star](https://img.shields.io/github/stars/pharmai/plip.svg?style=social&label=Star)](https://github.com/pharmai/plip).
* [PathCap: Evaluating and interpreting caption prediction for histopathology images](https://proceedings.mlr.press/v126/zhang20b.html), Proceedings of the 5th Machine Learning for Healthcare Conference 2020, [![Star](https://img.shields.io/github/stars/zhangrenyuuchicago/PathCap.svg?style=social&label=Star)](https://github.com/zhangrenyuuchicago/PathCap).
* [HistGen: Histopathology Report Generation via Local-Global Feature Encoding and Cross-modal Context Interaction](https://arxiv.org/abs/2403.05396), MICCAI 2024, [![Star](https://img.shields.io/github/stars/dddavid4real/HistGen.svg?style=social&label=Star)](https://github.com/dddavid4real/HistGen).
* ⭐ [MultiPathQA: Navigating Gigapixel Pathology Images with Large Multimodal Models](https://arxiv.org/pdf/2511.19652), arxiv 2025, [![Star](https://img.shields.io/github/stars/The-Obstacle-Is-The-Way/gigapixel-goblin.svg?style=social&label=Star)](https://github.com/The-Obstacle-Is-The-Way/gigapixel-goblin).
* [PathVG: A New Benchmark and Dataset for Pathology Visual Grounding](https://link.springer.com/chapter/10.1007/978-3-032-05169-1_44), MICCAI 2025, [![Star](https://img.shields.io/github/stars/ssecv/PathVG.svg?style=social&label=Star)](https://github.com/ssecv/PathVG).
* [PathText: Multiple Instance Generation of Pathology Reports for Gigapixel Whole-Slide Images](https://link.springer.com/chapter/10.1007/978-3-031-72083-3_51), MICCAI 2024, [![Star](https://img.shields.io/github/stars/cpystan/Wsi-Caption.svg?style=social&label=Star)](https://github.com/cpystan/Wsi-Caption).
* [HISTAI: An Open-Source, Large-Scale Whole Slide Image Dataset for Computational Pathology](https://huggingface.co/papers/2505.12120), [Huggingface](https://huggingface.co/papers/2505.12120)

![architecture](Evolution.png)
<p align="center"><i>The evolution of computational pathology methods</i></p>

## Contact 

If you have relevant works regarding pathology agents or agentic computational pathology, we welcome you to contact us (Linghan Cai: cailh@stu.hit.edu.cn; Jingyun Chen: jychen@stu.hit.edu.cn) to include them in our repository.

## Citation
```bibtex
@article{Chen_2026,
      title={The Landscape of Computational Pathology Agents From Static Analysis to Autonomous Diagnostic Workflows},
      url={http://dx.doi.org/10.36227/techrxiv.176773877.76155111/v1},
      DOI={10.36227/techrxiv.176773877.76155111/v1},
      publisher={Institute of Electrical and Electronics Engineers (IEEE)},
      author={Chen, Jingyun and Liu, Fengchun and Jiang, Songhan and Cai, Linghan},
      year={2026}
}
```
