FROM ubuntu:24.04

ARG VERSION=0.2.3
ARG REPO=sunmodza/picgrep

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
    && curl -fsSL "https://github.com/${REPO}/releases/download/v${VERSION}/picgrep-x86_64-unknown-linux-gnu.tar.gz" -o /tmp/picgrep.tar.gz \
    && tar -xzf /tmp/picgrep.tar.gz -C /tmp/picgrep-dist \
    && install -m 0755 /tmp/picgrep-dist/picgrep /usr/local/bin/picgrep \
    && install -m 0644 /tmp/picgrep-dist/libonnxruntime.so /usr/local/lib/libonnxruntime.so \
    && ldconfig \
    && rm -rf /tmp/picgrep.tar.gz /tmp/picgrep-dist \
    && chmod 0777 /var/cache/picgrep

ENV ORT_DYLIB_PATH=/usr/local/lib/libonnxruntime.so \
    PICGREP_HOME=/var/cache/picgrep

ENTRYPOINT ["/usr/local/bin/picgrep"]
CMD ["mcp"]
