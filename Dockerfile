ARG PYTORCH_IMAGE=runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404
FROM ${PYTORCH_IMAGE}
WORKDIR /opt/actview
ENV PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# Use the Ubuntu package repositories for the Freebase client.
RUN set -eu; \
    if ! dpkg-query -W git unixodbc odbcinst libvirtodbc0 >/dev/null 2>&1; then \
        apt-get -o Dir::Etc::sourcelist=sources.list.d/ubuntu.sources -o Dir::Etc::sourceparts=- update; \
        apt-get install -y --no-install-recommends git unixodbc odbcinst libvirtodbc0; \
    fi; \
    driver="$(dpkg -L libvirtodbc0 | grep '/virtodbc\.so$')"; \
    printf '[Virtuoso]\nDriver=%s\n' "$driver" > /etc/odbcinst.ini; \
    rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN UV_HTTP_TIMEOUT=180 uv pip install --python /usr/local/bin/python --system --break-system-packages --no-cache -r requirements.txt pyodbc && \
    python -c "import pyodbc; assert 'Virtuoso' in pyodbc.drivers()"
COPY . .
ENTRYPOINT ["./actview"]
CMD ["demo"]
