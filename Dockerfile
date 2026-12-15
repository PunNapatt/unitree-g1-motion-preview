ARG BASE_IMAGE=ubuntu:22.04
FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM ${BASE_IMAGE}
ARG APP_UID=1000
ARG APP_GID=1000
ARG PYTHON_VERSION=3.11.18
RUN apt-get update && apt-get install -y --no-install-recommends       ca-certificates libegl1 libegl-mesa0 libgl1 libopengl0 libgl1-mesa-dri libosmesa6 libglfw3       && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python VIRTUAL_ENV=/opt/preview PYTHONUNBUFFERED=1     PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 PREVIEW_DATA=/data
WORKDIR /app/web
COPY web/requirements.txt .
RUN uv python install "${PYTHON_VERSION}"     && uv venv --managed-python --python "${PYTHON_VERSION}" /opt/preview     && uv pip install --python /opt/preview/bin/python --no-cache -r requirements.txt     && uv pip check --python /opt/preview/bin/python
COPY web/app.py web/preview.py web/index.html ./
COPY assets /app/assets
RUN groupadd -o -g "${APP_GID}" preview && useradd -o -m -u "${APP_UID}" -g preview preview     && mkdir /data && chown preview:preview /data
USER preview
EXPOSE 8000
CMD ["/opt/preview/bin/python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
