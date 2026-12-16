FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY gateway ./gateway
COPY gateway.toml .
RUN useradd --create-home app && chown app /app
USER app
EXPOSE 8505
CMD ["uvicorn", "gateway.app:app", "--host", "0.0.0.0", "--port", "8505"]
