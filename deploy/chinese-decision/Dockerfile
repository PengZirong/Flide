# Supply the matching upstream Flide image (CUDA or ROCm).
ARG BASE_IMAGE
FROM $BASE_IMAGE
USER root
WORKDIR /src
COPY . .
RUN pip install --no-deps . \
 && pip install "chinese-decision @ https://github.com/yanqiangmiffy/chinese-decision/archive/4708ede2c40e31fb8a851d58413c0e24e75f6326.tar.gz"
USER flide
WORKDIR /data
EXPOSE 8000
ENTRYPOINT ["flide-unified"]
CMD ["--help"]
