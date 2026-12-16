# BigCodeBench evaluation sandbox for e2json bcb_score.py.
# Mirrors bigcode-project/bigcodebench Docker/Evaluate.Dockerfile (python:3.10-slim + Requirements/requirements-eval.txt)
# minus the bigcodebench package itself, r-base, LLM SDKs and the dataset; adds NLTK data so tests run with --network none.
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ gcc gfortran python3-tk zip unzip procps \
    libgdal-dev libfreetype6-dev libpng-dev pkg-config libsndfile1 libgl1 libglib2.0-0 tesseract-ocr wget \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --upgrade pip && pip install --no-cache-dir numpy==1.24.3 pyarrow==14.0.1
COPY requirements-eval.txt /tmp/requirements-eval.txt
RUN pip install --no-cache-dir -I --timeout 2000 -r /tmp/requirements-eval.txt
RUN python -m nltk.downloader -d /usr/share/nltk_data punkt stopwords wordnet averaged_perceptron_tagger vader_lexicon omw-1.4 punkt_tab
RUN adduser --disabled-password --gecos "" bcb
