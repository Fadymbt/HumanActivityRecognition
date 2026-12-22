FROM python:3.13-slim AS base
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY *.py ./
# Save plots to files instead of opening windows, and give matplotlib a writable cache folder
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib
CMD ["python", "main.py"]

# Dev image: adds pytest and ruff. Build with --target dev
FROM base AS dev
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt

# Default image (what `docker build -t har .` produces)
FROM base AS runtime