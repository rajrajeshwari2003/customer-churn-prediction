FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: Streamlit demo on 8501. For the REST API instead:
#   docker run -p 8000:8000 churn uvicorn api.main:app --host 0.0.0.0 --port 8000
EXPOSE 8501 8000
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
