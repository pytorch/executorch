ARG OS_VERSION

FROM ubuntu:${OS_VERSION}

ARG OS_VERSION

ENV DEBIAN_FRONTEND noninteractive

# Install common dependencies
COPY ./common/install_base.sh install_base.sh
RUN bash ./install_base.sh && rm install_base.sh

COPY ./common/install_openssl.sh install_openssl.sh
RUN bash ./install_openssl.sh && rm install_openssl.sh
ENV OPENSSL_ROOT_DIR /opt/openssl
ENV OPENSSL_DIR /opt/openssl

# Install clang
ARG CLANG_VERSION
COPY ./common/install_clang.sh install_clang.sh
RUN bash ./install_clang.sh && rm install_clang.sh

# Install gcc
ARG GCC_VERSION
COPY ./common/install_gcc.sh install_gcc.sh
RUN bash ./install_gcc.sh && rm install_gcc.sh

# Setup buck
ARG BUCK2_VERSION
COPY ./common/install_buck.sh install_buck.sh
RUN bash ./install_buck.sh && rm install_buck.sh

# Install java
COPY ./common/install_java.sh install_java.sh
RUN bash ./install_java.sh && rm install_java.sh

# Setup user
COPY ./common/install_user.sh install_user.sh
RUN bash ./install_user.sh && rm install_user.sh

# Install docs
ARG BUILD_DOCS
COPY ./common/install_docs_reqs.sh install_docs_reqs.sh
RUN bash ./install_docs_reqs.sh && rm install_docs_reqs.sh

# Install conda and other dependencies
ARG MINICONDA_VERSION
ARG PYTHON_VERSION
ENV PYTHON_VERSION=$PYTHON_VERSION
ENV PATH /opt/conda/envs/py_$PYTHON_VERSION/bin:/opt/conda/bin:$PATH
COPY requirements-ci.txt /opt/conda/
COPY conda-env-ci.txt /opt/conda/
COPY ./common/install_conda.sh install_conda.sh
COPY ./common/utils.sh utils.sh
RUN bash ./install_conda.sh && rm install_conda.sh utils.sh /opt/conda/requirements-ci.txt /opt/conda/conda-env-ci.txt

# Install sccache before building torch
COPY ./common/install_cache.sh install_cache.sh
ENV PATH /opt/cache/bin:$PATH
COPY ./common/utils.sh utils.sh
RUN bash ./install_cache.sh && rm install_cache.sh utils.sh
ENV SCCACHE_BUCKET ossci-compiler-cache-circleci-v2
ENV SCCACHE_S3_KEY_PREFIX executorch
ENV SCCACHE_REGION us-east-1
ENV AWS_REGION us-east-1
ENV AWS_DEFAULT_REGION us-east-1

ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCHAUDIO_VERSION
ARG TORCHCI_REPORTS
ARG SKIP_PYTORCH
ARG PYTORCH_BUILD_MAX_JOBS
COPY ./common/install_pytorch.sh install_pytorch.sh
COPY ./common/install_pinned_pytorch.sh install_pinned_pytorch.sh
COPY ./common/utils.sh utils.sh
# A host docker build let sccache reach its S3 bucket with the EC2 instance
# role; a BuildKit pod has no instance metadata, so docker-builds passes the
# credentials in as this secret. World-readable because the sccache server runs
# as ci-user; a secret mount never lands in a layer.
RUN --mount=type=secret,id=aws-credentials,mode=0444 \
    if [ -z "${SKIP_PYTORCH}" ]; then bash ./install_pytorch.sh; fi && rm install_pytorch.sh install_pinned_pytorch.sh utils.sh

ARG LINTRUNNER
# Install lintrunner if needed
COPY ./common/install_linter.sh install_linter.sh
COPY ./common/utils.sh utils.sh
COPY ./requirements-lintrunner.txt requirements-lintrunner.txt
RUN if [ -n "${LINTRUNNER}" ]; then bash ./install_linter.sh; fi
RUN rm install_linter.sh utils.sh requirements-lintrunner.txt

ARG ANDROID_NDK_VERSION
# Install lintrunner if needed
COPY ./common/install_android.sh install_android.sh
RUN if [ -n "${ANDROID_NDK_VERSION}" ]; then bash ./install_android.sh; fi
RUN rm install_android.sh

ARG ARM_SDK
ARG ZEPHYR_SDK
COPY ./common/install_arm.sh install_arm.sh
COPY ./common/arm_fvp_cache.sh /opt/executorch/common/arm_fvp_cache.sh
COPY ./ci_commit_pins/arm-fvp.sh /opt/executorch/ci_commit_pins/arm-fvp.sh
RUN if [ -n "${ARM_SDK}${ZEPHYR_SDK}" ]; then bash ./install_arm.sh; fi
RUN rm install_arm.sh

COPY ./common/install_zephyr.sh install_zephyr.sh
COPY ./common/zephyr_sdk_release_proxy.py zephyr_sdk_release_proxy.py
COPY ./common/utils.sh utils.sh
RUN if [ -n "${ZEPHYR_SDK}" ]; then bash ./install_zephyr.sh; fi
RUN rm install_zephyr.sh zephyr_sdk_release_proxy.py utils.sh

# Cache the developer.arm.com downloads of examples/arm/setup.sh, which the
# Arm and Zephyr jobs run.
ENV ARM_SETUP_DOWNLOAD_CACHE=/opt/arm-download-cache
COPY ./common/install_arm_downloads.sh install_arm_downloads.sh
COPY ./arm-setup arm-setup
RUN if [ -n "${ARM_SDK}${ZEPHYR_SDK}" ]; then \
    bash ./install_arm_downloads.sh || echo "Arm download cache not populated"; \
    fi
RUN rm -r install_arm_downloads.sh arm-setup

ARG QNN_SDK

ARG MEDIATEK_SDK

# Cache the CIFAR-10 dataset the NXP jobs load through torchvision.
ARG NXP_SDK
ENV NXP_DATASET_CACHE=/opt/nxp-dataset-cache
COPY ./common/install_nxp_datasets.sh install_nxp_datasets.sh
RUN if [ -n "${NXP_SDK}" ]; then \
    bash ./install_nxp_datasets.sh || echo "NXP dataset cache not populated"; \
    fi
RUN rm install_nxp_datasets.sh

ARG CUDA_WINDOWS_CROSS_COMPILE
ARG CUDA_VERSION
COPY ./common/install_cuda.sh install_cuda.sh
COPY ./common/install_cuda_windows_cross_compile.sh install_cuda_windows_cross_compile.sh
COPY ./common/utils.sh utils.sh
RUN if [ -n "${CUDA_WINDOWS_CROSS_COMPILE}" ]; then \
    CUDA_VERSION=${CUDA_VERSION} bash ./install_cuda.sh && \
    CUDA_VERSION=${CUDA_VERSION} bash ./install_cuda_windows_cross_compile.sh; \
    fi
RUN rm -f install_cuda.sh install_cuda_windows_cross_compile.sh utils.sh
# Set up CUDA environment for Linux compilation (nvcc, etc.)
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
# Ensure system libstdc++ is found before conda's (GLIBCXX_3.4.30 compatibility)
ENV LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
# Windows CUDA for cross-compilation
ENV WINDOWS_CUDA_HOME=/opt/cuda-windows/extracted/cuda_cudart/cudart

USER ci-user
CMD ["bash"]
