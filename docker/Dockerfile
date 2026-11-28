# Dependencies only: code, HF cache and outputs live on /workspace, and secrets come in as
# Runpod env vars, so this image is safe to publish.
# The base image's /start.sh handles sshd (PUBLIC_KEY), Jupyter and env export, then runs /post_start.sh.
FROM runpod/pytorch:2.1.0-cu1320-torch280-ubuntu2404

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# vllm 0.7.2 pins torch 2.5.1, so the project gets its own venv rather than using the base image's torch.
# flash-attn needs torch present to build; its setup.py then downloads the matching prebuilt wheel.
WORKDIR /opt/deps
COPY pyproject.toml uv.lock .python-version ./
RUN export UV_CACHE_DIR=/tmp/uv-cache \
    && uv sync --frozen --no-install-project --no-install-package flash-attn \
    && uv sync --frozen --no-install-project \
    && rm -rf /tmp/uv-cache

COPY --chmod=755 docker/post_start.sh /post_start.sh

WORKDIR /workspace
