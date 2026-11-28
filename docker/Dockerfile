# Dependencies only: code, HF cache and outputs live on /workspace, and secrets come in as
# Runpod env vars, so this image is safe to publish.
# The base image's /start.sh handles sshd (PUBLIC_KEY), Jupyter and env export, then runs /post_start.sh.
# No CUDA in the base: the torch/vllm wheels bundle their CUDA runtime, and the host provides the driver.
FROM runpod/base:2.1.1-ubuntu2404

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# The base image enables hf_transfer, which isn't installed; with it on, every Hub download fails.
ENV HF_HUB_ENABLE_HF_TRANSFER=0

# flash-attn needs torch present to build; its setup.py then downloads the matching prebuilt wheel.
# SKIP_CUDA_BUILD stops it from declaring a CUDA extension, which fails without a CUDA toolkit;
# the wheel download still happens.
WORKDIR /opt/deps
COPY pyproject.toml uv.lock .python-version ./
RUN export UV_CACHE_DIR=/tmp/uv-cache \
    && uv sync --frozen --no-install-project --no-install-package flash-attn \
    && FLASH_ATTENTION_SKIP_CUDA_BUILD=TRUE uv sync --frozen --no-install-project \
    && rm -rf /tmp/uv-cache

# Equivalent of an editable install of the repo cloned at boot, without needing a build env at runtime.
RUN echo /workspace/assignment5-alignment \
    > "$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/alignment.pth"

COPY --chmod=755 docker/post_start.sh /post_start.sh

WORKDIR /workspace
