FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY *.py ./
# Save plots to files instead of opening windows, and give matplotlib a writable cache folder
ENV MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib
CMD ["python", "main.py"]
