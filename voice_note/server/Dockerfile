FROM python:3.12.11-bookworm AS base

WORKDIR /usr/src/app

COPY shared/requirements.txt server/shared/requirements.txt
RUN pip install --no-cache-dir -r server/shared/requirements.txt

COPY utils server/utils
COPY base_server.py server/base_server.py
COPY __init__.py server/__init__.py


FROM base AS stt

COPY stt/requirements.txt server/stt/requirements.txt
RUN pip install --no-cache-dir -r server/stt/requirements.txt

COPY stt/stt.py server/stt/stt.py

CMD ["python", "-m", "server.stt.stt"]


FROM base AS tts

COPY tts/requirements.txt server/tts/requirements.txt
RUN pip install --no-cache-dir -r server/tts/requirements.txt

COPY tts/tts.py server/tts/tts.py

CMD ["python", "-m", "server.tts.tts"]
