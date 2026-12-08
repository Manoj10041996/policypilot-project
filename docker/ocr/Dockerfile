# PolicyPilot OCR runtime (Task 09B): image preprocessing and Tesseract in one pinned container.
#
# Pins: the uv base image by digest (Debian 13 trixie, Python 3.13.12, uv 0.11.4); Debian packages
# from a fixed snapshot.debian.org timestamp, with Tesseract at an exact version; the tessdata_best
# English model at a fixed commit, checked against its SHA-256; Python packages from uv.lock.
# The installed package list is written to /opt/runtime-packages.txt and hashed into every OCR
# transcript fingerprint. Application code is not copied in: the project is installed editable at
# /opt/project from a placeholder package (for its metadata), and compose mounts the real app/ and
# scripts/ there read-only; the fingerprint includes a hash of the recognition code.
FROM ghcr.io/astral-sh/uv@sha256:5f31c076a66ff696a4336684e4d6c5dedaa27e533bd9888c040d5809a2aad8f9

ARG DEBIAN_SNAPSHOT=20261207T000000Z
ARG TESSERACT_VERSION=5.5.0-1+b1
ARG MODEL_COMMIT=e12c65a915945e4c28e237a9b52bc4a8f39a0cec
ARG MODEL_SHA256=8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba

RUN rm -f /etc/apt/sources.list /etc/apt/sources.list.d/* \
 && printf '%s\n' \
    'Types: deb' \
    "URIs: http://snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}" \
    'Suites: trixie trixie-updates' \
    'Components: main' \
    'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
    'Check-Valid-Until: no' \
    '' \
    'Types: deb' \
    "URIs: http://snapshot.debian.org/archive/debian-security/${DEBIAN_SNAPSHOT}" \
    'Suites: trixie-security' \
    'Components: main' \
    'Signed-By: /usr/share/keyrings/debian-archive-keyring.gpg' \
    'Check-Valid-Until: no' \
    > /etc/apt/sources.list.d/snapshot.sources \
 && apt-get -o Acquire::Retries=5 update \
 && apt-get install -y --no-install-recommends \
    "tesseract-ocr=${TESSERACT_VERSION}" "libtesseract5=${TESSERACT_VERSION}" \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/tessdata \
 && python -c "import hashlib, sys, urllib.request; \
url = 'https://github.com/tesseract-ocr/tessdata_best/raw/${MODEL_COMMIT}/eng.traineddata'; \
data = urllib.request.urlopen(url, timeout=120).read(); \
digest = hashlib.sha256(data).hexdigest(); \
sys.exit(f'model hash mismatch: {digest}') if digest != '${MODEL_SHA256}' else None; \
open('/opt/tessdata/eng.traineddata', 'wb').write(data)"

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    OMP_THREAD_LIMIT=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/project
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project --no-dev
RUN mkdir app && touch app/__init__.py \
 && uv sync --locked --no-dev \
 && rm -rf app
RUN dpkg-query -W -f '${Package}=${Version}\n' | sort > /opt/runtime-packages.txt

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin ocr
USER 10001
ENTRYPOINT ["/opt/venv/bin/python", "-m", "scripts.ocr_scans"]
