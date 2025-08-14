# Gunakan base image Python yang sama
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install MLflow sekali saja saat build
# Ini akan disimpan di dalam image, tidak diulang-ulang
RUN pip install mlflow

# Expose port internal MLflow
EXPOSE 5000

# Perintah default untuk menjalankan server saat kontainer dimulai
# Ini akan berjalan instan karena mlflow sudah ter-install
CMD ["mlflow", "server", "--backend-store-uri", "sqlite:///mlflow.db", "--default-artifact-root", "./mlruns", "--host", "0.0.0.0", "--port", "5000"]