# Liver MRI segmentation API: onnxruntime only, no PyTorch in the final image.
#   docker build -f docker/api.Dockerfile -t liverseg-api .
#   docker run -p 8000:8000 liverseg-api            # http://localhost:8000/docs

# ---- stage 1: export the fp32 ONNX models from the .pt weights (needs torch, discarded afterwards)
FROM python:3.11-slim AS export
WORKDIR /src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir onnx onnxscript onnxruntime numpy opencv-python-headless pillow
COPY liverseg/ liverseg/
COPY scripts/export_onnx.py scripts/
COPY weights/ weights/
RUN python scripts/export_onnx.py --out /onnx

# ---- stage 2: runtime
FROM python:3.11-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt \
 && useradd --create-home --uid 10001 liverseg
COPY liverseg/ liverseg/
COPY docs/benchmark.json docs/
COPY weights/LICENSE.md weights/
COPY weights/onnx/*.int8.onnx weights/onnx/
COPY --from=export /onnx/ours.onnx /onnx/baseline.onnx weights/onnx/
ENV LIVERSEG_BACKEND=onnx LIVERSEG_PRECISION=fp32 PYTHONUNBUFFERED=1
USER liverseg
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://localhost:8000/health').status != 200)"
# no access log: request lines are not needed and nothing about uploads should end up in logs
CMD ["uvicorn", "liverseg.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
