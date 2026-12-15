FROM python:3.11-slim
WORKDIR /app
# CPU-only torch keeps the image small (no GPU needed for MiniLM)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
RUN python -m src.download_model
COPY data/index/c800/ data/index/c800/
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]