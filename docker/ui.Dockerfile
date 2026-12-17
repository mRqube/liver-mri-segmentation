# Gradio UI that calls the API service (set LIVERSEG_API_URL). No model runs in this container.
FROM python:3.11-slim
WORKDIR /app
COPY requirements-ui.txt .
RUN pip install --no-cache-dir -r requirements-ui.txt && useradd --create-home --uid 10001 liverseg
COPY app.py .
COPY liverseg/ liverseg/
COPY examples/ examples/
ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860 GRADIO_ANALYTICS_ENABLED=False PYTHONUNBUFFERED=1
USER liverseg
EXPOSE 7860
CMD ["python", "app.py"]
