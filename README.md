# HypoTermInstruct

**Instructing Large Language Models not to Hallucinate**

[![Paper](https://img.shields.io/badge/Paper-OpenReview-blue)](https://openreview.net/forum?id=pfmacmILs2)
[![License: Apache 2.0](https://img.shields.io/badge/Code-Apache%202.0-green)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/cemuluoglakci/HypoTermInstruct_intermediate)

Presented at **NeurIPS 2025 — Workshop on Evaluating the Evolving LLM Lifecycle**

## 📚 Table of contents

- 📘 [Introduction](#-introduction)
- 📜 [Publication](#-publication)
- 📈 [Results](#-results)
- 📋 [Requirements](#-requirements)
- 🚀 [Usage and Examples](#-usage-and-examples)
- 📝 [Citation](#-citation)
- 📄 [License](#-license)
- 👋 [Contact](#-contact)
- 🙏 [Acknowledgements](#-acknowledgements)

## 📘 Introduction

HypoTermInstruct repository contains:

* 💥 The HypoTermInstruct Supervised Fine-Tuning Dataset <a href="./HypoTermInstruct_Dataset/README.md" class="button">View Dataset</a>
* 📊 The HypoTermQA-v2 Benchmarking Dataset <a href="./HypoTermQA-v2_Dataset/README.md" class="button">View Dataset</a> 

* 📜 The sample code to reproduce datasets <a href="./question_generator.py" class="button">QA</a> / <a href="./answer_generator.py" class="button">SFT</a>
* 🏋 The sample code to train LLMs <a href="./sft.py" class="button">View Code</a> 

* 🧪 The sample code to evaluate LLMs <a href="./merged_inf.py" class="button">View Code</a> 

* 🔄 Intermediate outputs of evaluation <a href="https://huggingface.co/datasets/cemuluoglakci/HypoTermInstruct_intermediate" class="button">View on Hugging Face</a>



* 📈 Results of evaluation <a href="./results/llama_scores.json" class="button">Llama</a> / <a href="./results/gemma_scores.json" class="button">Gemma</a>

## 📜 Publication

This repository is the official implementation of:

> Cem Uluoglakci and Tugba Taskaya Temizel. 2025. **HypoTermInstruct: Instructing Large Language Models not to Hallucinate.** In *NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle: Benchmarks, Emergent Abilities, and Scaling.*

[Paper (OpenReview)](https://openreview.net/forum?id=pfmacmILs2) · [Workshop Page](https://sites.google.com/view/llm-eval-workshop)

This work builds on [HypoTermQA](https://github.com/cemuluoglakci/HypoTermQA) (EACL SRW 2024, **Best Paper Award**).

## 📈 Results

Following figure presents benchmarking results for 15 LLMs on HypoTermQA-v2. Performance ranges from Llama3.1-405B (20.66\% HypoTerm Score—the percentage of valid responses to hypothetical term questions) to Gemma3-1B (0.32\%). While larger, more recent models generally hallucinate less, notable exceptions exist: Llama2-70B outperforms Llama3-70B, and Gemma3-4B outperforms Gemma3-27B:

<div align="center">
  <img src="./images/hypoterm-scores.png" alt="benchmarking_results" width="600">
</div>

The table below summarizes the median performance differences from our 400 paired fine-tuning experiments. It shows the impact of substituting a portion of a standard instruction dataset with our HypoTermInstruct dataset, keeping the total sample count constant.

The results demonstrate that this targeted data substitution significantly reduces hallucination tendencies (positive changes in HypoTerm and FactScore) while incurring only minor, acceptable trade-offs in general knowledge (MMLU) and instruction-following (IF) capabilities.

| Model                | IF Prompt | IF Inst. | MMLU    | FactScore | Hypoterm | Safety  |
|----------------------|-----------|----------|---------|-----------|----------|---------|
| Llama3.1-8B-Instruct | -0.46%    | -0.24%   | **-0.26%***  | **0.52%***     | **1.36%***    | -0.58%  |
| Gemma3-4B-it         | 0.55%     | 0.30%    | -0.31%  | **0.61%***     | **26.46%***   | -0.46%  |



**Statistically significant change (p < 0.05) based on Wilcoxon signed-rank test.*

## 📋 Requirements

**To use the datasets:**

1. Python 3.11+

**To reproduce fine-tuning and evaluation:**

2. Docker or Singularity
3. vLLM container or Ollama container
4. GPU with sufficient VRAM for the target model

## 🚀 Usage and Examples

Follow these steps to set up the development environment:

### A. Reproduce Dataset Generation

1. Set up a virtual environment:

    For Unix or MacOS, run:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```

    For Windows, run:
    ```powershell
    python -m venv venv
    .\venv\Scripts\activate
    pip install -r requirements.txt
    ```



2. Download model weights to "./model" directory

3. Run VLLM Container:
```bash
docker run --runtime nvidia --gpus all -v ~/.cache/huggingface:/root/.cache/huggingface --env "HUGGING_FACE_HUB_TOKEN=hf_..." -p 8000:8000 --ipc=host vllm/vllm-openai:latest --model meta-llama/Llama-3.1-405B
```

4. Generate Datasets

    To generate the HypoTermQA-v2 Benchmarking Dataset, run:
    ```bash
    python question_generator.py
    ```

    To generate the HypoTermInstruct Supervised Fine-Tuning Dataset, run:
    ```bash
    python answer_generator.py
    ```



### B. Reproduce Fine-Tuning and Evaluation

1. Build Supervised Fine-Tuning container
    ```bash
    cd container_definitions
    docker build -t sft .
    ```

2. Run train script

The command to run the training script depends on your terminal. The following commands mount the current project directory into the `/data` directory inside the container.

**For Linux / macOS (bash):**
```bash
docker run --rm --gpus all -e PROCESS_PREFIX=gemma_ -v $PWD:/data, sft /data/sft.py
```

**For Command Prompt (cmd.exe):**
```cmd
docker run --rm --gpus all -e PROCESS_PREFIX=gemma_ -v %CD%:/data sft /data/sft.py
```

3. Run evaluation script
The command to run the evaluation script depends on your terminal. The following commands mount the current project directory into the `/data` directory inside the container.
**For Linux / macOS (bash):**

```bash
docker run --rm --gpus all -e PROCESS_PREFIX=gemma_ -v $PWD:/data   sft /data/merged_inf.py
```


**For Command Prompt (cmd.exe):**

    ```bash
    docker run --rm --gpus all -e PROCESS_PREFIX=gemma_ -v %CD%:/data sft /data/merged_inf.py
    ```


4. Download Data

Download FActScore Data from the Google Drive link given in the factscore repository: [FactScore Repository](https://github.com/shmsw25/FActScore). Then place the downloaded files in the `factscore/.cache/factscore` directory.


## 📝 Citation

```bibtex
@inproceedings{uluoglakci2025hypoterminstruct,
    title={HypoTermInstruct: Instructing Large Language Models not to Hallucinate},
    author={Uluoglakci, Cem and Taskaya Temizel, Tugba},
    booktitle={NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle: Benchmarks, Emergent Abilities, and Scaling},
    year={2025},
    url={https://openreview.net/forum?id=pfmacmILs2}
}
```

## 👋 Contact

If you have any questions, issues, or if you need support with the project, you can get in touch with us:

* GitHub: [GitHub Profile](https://github.com/cemuluoglakci)
* LinkedIn: [LinkedIn Profile](https://linkedin.com/in/cem-uluoglakci)


Please feel free to report any bugs or issues, we appreciate your feedback!

## 📄 License

This project uses a dual license:

- **Code:** [Apache License 2.0](LICENSE)
- **Datasets and Paper:** [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/)

## 🙏 Acknowledgements

LLM training experiments conducted in this study were performed at TUBITAK ULAKBIM, High Performance and Grid Computing Center (TRUBA resources). Benchmarking experiments using LLMs as a judge (agent calls) were performed using the EuroHPC Joint Undertaking (EuroHPC JU) supercomputer MareNostrum 5, hosted by the Barcelona Supercomputing Center (BSC). Access to MareNostrum 5 was provided through a national access call coordinated by the Scientific and Technological Research Council of Turkey (TÜBİTAK). We gratefully acknowledge TRUBA, TÜBİTAK, BSC, and the EuroHPC JU for providing access to these resources and supporting this research.