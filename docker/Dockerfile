FROM nvidia/cuda:12.6.3-base-ubuntu24.04 AS pycuda
ARG PYTHONVERSION=3.10.16
ARG yq_url=https://github.com/mikefarah/yq/releases/latest/download/yq_linux_amd64.tar.gz

ENV PYENV_ROOT=/opt/pyenv
ENV DEBIAN_FRONTEND=noninteractive
RUN apt -y update && apt -y install \
        git \
        make \
        build-essential \
        libssl-dev \
        zlib1g-dev \
        libbz2-dev \
        libreadline-dev \
        libsqlite3-dev \
        wget \
        curl \
        ffmpeg \
        libsm6 \
        libxext6 \
        llvm \
        libncurses5-dev \
        xz-utils \
        tk-dev \
        libxml2-dev \
        libxmlsec1-dev \
        libffi-dev \
        liblzma-dev && \
    git clone https://github.com/pyenv/pyenv.git $PYENV_ROOT && \
    apt -y remove --purge git && apt -y autoremove --purge && \
    rm -rf /var/lib/apt/lists/*

ENV PATH=$PYENV_ROOT/bin/:$PYENV_ROOT/shims/:$PATH
ENV PYENV_VERSION=$PYTHONVERSION
RUN pyenv install $PYENV_VERSION

ENV VIRTUAL_ENV=/opt/venv

RUN python -m venv $VIRTUAL_ENV && \
    . /opt/venv/bin/activate && \
    pip install minio && \
	pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu126

FROM pycuda AS builder

COPY src/ /tmp/seabee/src/
COPY config/ /tmp/seabee/config
COPY setup* /tmp/seabee/

RUN /opt/venv/bin/pip install /tmp/seabee

RUN curl https://dl.min.io/client/mc/release/linux-amd64/mc \
        --create-dirs \
        -o /opt/minio/bin/mc && \
    chmod +x /opt/minio/bin/mc && \
    chmod -R 755 /opt/minio

RUN wget $yq_url -O - | tar xz && \
    mkdir -p /opt/yq/bin && mv yq_linux_amd64 /opt/yq/bin/yq

FROM pycuda AS seabee-detection

COPY --from=builder $VIRTUAL_ENV $VIRTUAL_ENV
COPY --from=builder /opt/minio /opt/minio
COPY --from=builder /opt/yq /opt/yq

########## NOTE: set uid, gid here ##########

ARG uid=1001
ARG gid=219879

RUN groupadd -r -g ${gid} seabee && useradd -m --no-log-init -r -u ${uid} -g seabee seabee

RUN mkdir -p /data && \
    chown seabee:seabee /data

USER seabee:seabee
WORKDIR /home/seabee

COPY config /home/seabee/config/
COPY docker/docker_entrypoint.sh /home/seabee/bin/

ENV PATH=${VIRTUAL_ENV}/bin:/opt/yq/bin:/opt/minio/bin:${PATH}
ENV MINIO_URL=https://storage.seabee.sigma2.no
ENV MINIO_BUCKET_MODELS=models
ENV MINIO_BUCKET_PRETRAINED=pretrained

ENTRYPOINT ["/home/seabee/bin/docker_entrypoint.sh"]
