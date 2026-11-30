# Use Unsloth's complete training environment, pinned by manifest digest.
# Installing Unsloth with --no-deps over the serving image left incompatible
# Transformers/TRL/datasets versions and broke Gemma 4's per-layer head_dim probe.
# This core image includes the per-layer fix and its matching dependencies.
# Published as unsloth/unsloth:core-nightly-2026.11.29 (amd64 and arm64).
ARG BASE_IMAGE=unsloth/unsloth@sha256:ddf4635e94365a80c97165d712273ebbe7a0a20515a2e3c4a797a11df4019387
FROM ${BASE_IMAGE}

# Keep the curated dependency set intact. Change the pinned image deliberately
# and validate a model load + training step before promoting another build.
ENV HF_HOME=/hf \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false

# Freeze the curated training dependencies while adding the export-only runtime.
# ModelOpt 0.48 supports this image's Transformers 5.18 and Torch 2.11.
RUN python -m pip freeze > /tmp/training-constraints.txt \
    && python -m pip install --no-cache-dir -c /tmp/training-constraints.txt nvidia-modelopt==0.48.0 \
    && python -c "import modelopt.torch.quantization; from modelopt.torch.export import export_hf_checkpoint" \
    && rm /tmp/training-constraints.txt

WORKDIR /work
ENTRYPOINT []
CMD ["python", "-c", "import unsloth; print(unsloth.__version__)"]
