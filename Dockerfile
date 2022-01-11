ARG CUDAVERSION=11.1
FROM nvidia/cuda:$CUDAVERSION-base AS builder
ARG PYTHONVERSION=3.8.6
ARG uid=1018
ARG gid=202030

RUN groupadd -r -g ${gid} seabee && useradd -m --no-log-init -r -u ${uid} -g seabee seabee

ENV PYENV_ROOT /opt/pyenv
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

ENV PATH $PYENV_ROOT/bin/:$PYENV_ROOT/shims/:$PATH
ENV PYENV_VERSION $PYTHONVERSION
RUN pyenv install $PYENV_VERSION

ENV VIRTUAL_ENV /opt/venv


COPY requirements.txt /tmp/requirements.txt
RUN python -m venv $VIRTUAL_ENV && \
    . /opt/venv/bin/activate && \
    pip install --upgrade pip && \
	pip install torch==1.10.0+cu111 torchvision==0.11.1+cu111 torchaudio==0.10.0+cu111 -f https://download.pytorch.org/whl/cu111/torch_stable.html && \
	pip install -r /tmp/requirements.txt

FROM builder AS seabee-detection

USER seabee:seabee
WORKDIR /home/seabee

COPY *py /home/seabee/
COPY *.yaml /home/seabee/
COPY dataset/ /home/seabee/dataset/
COPY loss/ /home/seabee/loss/
COPY model/ /home/seabee/model/
COPY utils/ /home/seabee/utils/

ENV PATH ${VIRTUAL_ENV}/bin:${PATH}
