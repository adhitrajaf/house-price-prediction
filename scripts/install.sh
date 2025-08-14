echo "🏠 House Price Prediction MLOps Setup"
echo "======================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check Python version
print_status "Checking Python version..."
python_version=$(python3 --version 2>&1 | grep -oE "[0-9]+\.[0-9]+")
required_version="3.9"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then
    print_status "Python $python_version is compatible"
else
    print_error "Python $required_version or higher is required. Found $python_version"
    exit 1
fi

# Create virtual environment
print_status "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
print_status "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
print_status "Upgrading pip..."
pip install --upgrade pip

# Install requirements
print_status "Installing Python dependencies..."
pip install -r requirements.txt

# Create necessary directories
print_status "Creating project directories..."
mkdir -p artifacts
mkdir -p logs
mkdir -p models/trained
mkdir -p models/preprocessing
mkdir -p tests

# Create .gitkeep files
touch artifacts/.gitkeep
touch logs/.gitkeep
touch models/.gitkeep

# Check if dataset exists
if [ ! -f "artifacts/train.csv" ]; then
    print_warning "Dataset not found!"
    echo "Please download the Kaggle House Prices dataset:"
    echo "1. Go to: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data"
    echo "2. Download train.csv and test.csv"
    echo "3. Place them in the artifacts/ directory"
    echo ""
fi

# Check Docker installation
if command -v docker &> /dev/null; then
    print_status "Docker is installed"
    if command -v docker-compose &> /dev/null; then
        print_status "Docker Compose is installed"
    else
        print_warning "Docker Compose not found. Install it for containerized deployment."
    fi
else
    print_warning "Docker not found. Install it for containerized deployment."
fi

print_status "Setup completed successfully! 🎉"
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Download dataset to artifacts/ directory"
echo "3. Run training pipeline: python src/run_pipeline.py"
echo "4. Start API server: uvicorn src.api.main:app --reload"
echo "5. View MLflow UI: mlflow ui"