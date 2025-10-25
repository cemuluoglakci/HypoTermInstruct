# This container provides an environment for instruction finetuning of LLMs using PyTorch on a high-performance computation cluster.

FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

# Add labels from the Singularity definition file
LABEL Author="..."
LABEL Version="v1.0"
LABEL Description="Docker container for LLM finetuning on HPC"

# Set environment variables
ENV LC_ALL=C
# The base image already sets these, but we are explicit for clarity
ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# Run the installation commands from the %post section
# Combine steps to reduce image layers
RUN apt-get update && apt-get install -y \
        git \
        wget \
        curl \
        vim \
        build-essential \
        software-properties-common \
    # Clean up apt cache
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install python packages
RUN pip install --no-cache-dir \
        unsloth \
        transformers \
        evaluate \
        tqdm \
        absl-py \
        langdetect \
        nltk \
        immutabledict \
        sacrebleu \
        evaluate \
        sqlitedict \
        more-itertools \
    # packages for factscore paper
        spacy \
        rank_bm25 \
        groq \
        sentence-transformers \
    # packages for HypotermQA paper
        timeout_function_decorator \
        matplotlib \
        SciencePlots \
        openai \
    && python -m spacy download en_core_web_sm

# Set the entrypoint to mirror the %runscript section
ENTRYPOINT ["python"]

# Default command if no arguments are provided to `docker run`
CMD ["--version"]


# Usage:
# docker run --gpus all -v /path/to/model/folder:/model <image_name> /path/to/finetuning_script.py