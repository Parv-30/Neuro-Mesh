FROM python:3.11-slim

WORKDIR /app

# CPU-only torch first, so sentence-transformers doesn't pull the CUDA build
RUN pip install --no-cache-dir --default-timeout=180 --retries 8 torch --index-url https://download.pytorch.org/whl/cpu

COPY libs/neurotrust_common /libs/neurotrust_common
COPY services/incident_detective/requirements.txt .
RUN pip install --no-cache-dir --default-timeout=180 --retries 8 -r requirements.txt

# bake the embedding model into the image: no download at runtime
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# the model is baked in above: never reach out to the Hugging Face hub at runtime
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY services/incident_detective/ .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
