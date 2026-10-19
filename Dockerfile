# ds4-dfm-rs at a pinned commit, built with `make cuda-spark` (sm_121a) for the GB10. The engine's own
# docker/Dockerfile installs no Rust, but `ds4-server` is a cargo build, so this adds rustup; the toolchain itself
# (1.98.0) comes from the repo's rust-toolchain.toml. curl is there for tools/download.sh.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d

ARG DS4_REPO=https://github.com/Baekpica/ds4-dfm-rs.git
ARG DS4_COMMIT=f6404ddbdbe917d9f1c0ceb65fc5e69380183a10

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl git pkg-config \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none --no-modify-path

WORKDIR /opt/ds4
RUN git init -q . \
    && git remote add origin "$DS4_REPO" \
    && git fetch -q --depth 1 origin "$DS4_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && rustup toolchain install
# No libcuda at build time, so the binary cannot run here; check that it exists.
RUN make -j"$(nproc)" cuda-spark && test -x ./ds4-server
