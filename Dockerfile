FROM ubuntu:24.04

ARG VERSION=0.3.7
# Folder with picgrep-x86_64-unknown-linux-gnu.tar.gz and SHA256SUMS.txt. CI points it at a local build.
ARG RELEASE_URL=https://github.com/sunmodza/picgrep/releases/download/v${VERSION}

LABEL org.opencontainers.image.title="picgrep" \
      org.opencontainers.image.description="Local, offline, read-only Vision Grep CLI & MCP Server" \
      org.opencontainers.image.url="https://sunmodza.github.io/picgrep/" \
      org.opencontainers.image.source="https://github.com/sunmodza/picgrep" \
      org.opencontainers.image.licenses="MIT" \
      io.modelcontextprotocol.server.name="io.github.sunmodza/picgrep"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/picgrep-dist /var/cache/picgrep \
    && cd /tmp \
    && curl -fsSL --retry 5 -O "${RELEASE_URL}/picgrep-x86_64-unknown-linux-gnu.tar.gz" -O "${RELEASE_URL}/SHA256SUMS.txt" \
    && grep " picgrep-x86_64-unknown-linux-gnu.tar.gz$" SHA256SUMS.txt > picgrep.sha256 \
    && sha256sum -c picgrep.sha256 \
    && tar -xzf picgrep-x86_64-unknown-linux-gnu.tar.gz -C /tmp/picgrep-dist \
    && install -m 0755 /tmp/picgrep-dist/picgrep /usr/local/bin/picgrep \
    && install -m 0644 /tmp/picgrep-dist/libonnxruntime.so /usr/local/lib/libonnxruntime.so \
    && ldconfig \
    && rm -rf /tmp/picgrep-dist picgrep-x86_64-unknown-linux-gnu.tar.gz SHA256SUMS.txt picgrep.sha256 \
    && chmod 0777 /var/cache/picgrep

ENV ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    PICGREP_HOME=/var/cache/picgrep

# Mount your images at /data and a volume at /var/cache/picgrep (see runtimeArguments in server.json).
WORKDIR /data

ENTRYPOINT ["/usr/local/bin/picgrep"]
CMD ["mcp"]
