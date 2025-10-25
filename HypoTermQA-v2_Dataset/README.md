# HypoTermQA-v2 Dataset

This folder contains the [HypoTermQA-v2](HypoTermQA-v2.csv) dataset, a benchmark designed to measure the hallucination tendencies of Large Language Models (LLMs).

## Overview

`HypoTermQA-v2` is an improved version of the original `HypoTermQA` dataset. It exploits a key weakness of LLMs by prompting them with questions about non-existent, or "hypothetical," terms. A model's tendency to fabricate an answer rather than acknowledge its lack of knowledge serves as a measure of its hallucination tendency.

## Enhancements

The original dataset's validation method for term non-existence relied on a single search engine. To create a more robust benchmark, we enhanced the validation methodology with a more rigorous, multi-step process:

1.  **Multi-Engine Search:** Terms were validated against multiple search engines, not just one.
2.  **Term Variations:** The search included variations of the terms to ensure comprehensive validation.
3.  **Corpora Search:** Terms were checked against large-scale pre-training corpora to confirm their absence.

## Dataset Details

-   After applying the enhanced validation criteria, the number of confirmed hypothetical terms was refined from 909 in the original dataset to **676**.
-   The benchmarking questions in this dataset were regenerated using these 676 validated terms with the Llama-3.1-405B model.

For a more detailed description of the creation methodology, please refer to the main paper.


