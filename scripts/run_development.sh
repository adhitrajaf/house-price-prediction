echo "🚀 Starting Development Environment"
echo "=================================="

# Function to check if port is in use
check_port() {
    if lsof -Pi :$1 -sTCP:LISTEN -t >/dev/null ; then
        echo "Port $1 is already in use"
        return 1
    else
        return 0
    fi
}

# Check required ports
echo "Checking ports..."
check_port 8000 || exit 1
check_port 5000 || exit 1

# Start MLflow server in background
echo "Starting MLflow tracking server..."
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000 &
MLFLOW_PID=$!

# Wait for MLflow to start
sleep 5

# Start FastAPI development server
echo "Starting FastAPI development server..."
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000 &
API_PID=$!

echo ""
echo "🎉 Development environment started!"
echo "=================================="
echo "📊 MLflow UI: http://localhost:5000"
echo "🚀 API Server: http://localhost:8000"
echo "📖 API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services"

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "Stopping services..."
    kill $MLFLOW_PID 2>/dev/null
    kill $API_PID 2>/dev/null
    echo "Services stopped."
    exit 0
}

# Set trap to cleanup on script exit
trap cleanup SIGINT SIGTERM

# Wait for services to run
wait

# Makefile
.PHONY: install train api test clean docker help

# Default target
help:
	@echo "🏠 House Price Prediction MLOps Pipeline"
	@echo "======================================="
	@echo ""
	@echo "Available commands:"
	@echo "  install     Install dependencies and setup environment"
	@echo "  train       Run the training pipeline"
	@echo "  api         Start the FastAPI server"
	@echo "  mlflow      Start MLflow tracking server"
	@echo "  dev         Start development environment (API + MLflow)"
	@echo "  test        Run tests"
	@echo "  lint        Run code linting"
	@echo "  format      Format code with black and isort"
	@echo "  docker      Build and run with Docker"
	@echo "  docker-compose  Run with docker-compose"
	@echo "  clean       Clean generated files"
	@echo "  help        Show this help message"

install:
	@echo "Installing dependencies..."
	python -m venv venv
	. venv/bin/activate && pip install --upgrade pip
	. venv/bin/activate && pip install -r requirements.txt
	mkdir -p artifacts logs models/trained models/preprocessing
	@echo "✅ Installation complete!"

train:
	@echo "Starting training pipeline..."
	python src/run_pipeline.py

api:
	@echo "Starting FastAPI server..."
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

mlflow:
	@echo "Starting MLflow tracking server..."
	mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000

dev:
	@echo "Starting development environment..."
	chmod +x scripts/run_development.sh
	./scripts/run_development.sh

test:
	@echo "Running tests..."
	pytest tests/ -v --cov=src --cov-report=html

lint:
	@echo "Running linting..."
	flake8 src/
	mypy src/

format:
	@echo "Formatting code..."
	black src/
	isort src/

docker:
	@echo "Building and running with Docker..."
	docker build -t house-price-api .
	docker run -p 8000:8000 -v $(PWD)/models:/app/models house-price-api

docker-compose:
	@echo "Starting services with docker-compose..."
	docker-compose up -d
	@echo "Services started! Check docker-compose logs for status."

clean:
	@echo "Cleaning generated files..."
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf .mypy_cache/
	@echo "✅ Cleanup complete!"

# Development dependencies check
check-deps:
	@echo "Checking development dependencies..."
	@command -v docker >/dev/null 2>&1 || { echo "❌ Docker not installed"; }
	@command -v docker-compose >/dev/null 2>&1 || { echo "❌ Docker Compose not installed"; }
	@python --version | grep -q "3\.[9-9]" || python --version | grep -q "3\.[1-9][0-9]" || { echo "❌ Python 3.9+ required"; }
	@echo "✅ Dependencies check complete!"