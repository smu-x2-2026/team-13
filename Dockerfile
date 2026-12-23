FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_URL=sqlite:////app/data/fabcheck_backend.db \
    CORS_ORIGINS=http://localhost:5173,http://localhost:3000 \
    ALLOW_TEST_EVAL=false

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY scripts/ /app/scripts/
COPY backend/ /app/backend/

# 컨테이너 이미지 빌드 시 v2 합성 데이터 및 공식 9-시나리오 모델 재현 생성
RUN python /app/scripts/generate_fabcheck_data_v2.py && \
    python /app/scripts/train_cause_model_v2.py && \
    python /app/scripts/train_nine_scenario_model_v2.py && \
    python /app/scripts/multilabel_to_nine_converter.py

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
