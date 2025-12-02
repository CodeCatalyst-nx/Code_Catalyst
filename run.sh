#!/bin/bash

# ============================================
# Smart Route Optimizer - Startup Script
# ============================================

set -e

echo "========================================"
echo "   Smart Route Optimizer"
echo "   Startup Script"
echo "========================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check Python version
echo -e "${YELLOW}Checking Python version...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo -e "${RED}Error: Python is not installed.${NC}"
    echo "Please install Python 3.9 or higher."
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | cut -d' ' -f2)
echo -e "${GREEN}Found Python $PYTHON_VERSION${NC}"

# Check for virtual environment
VENV_DIR="venv"

if [ ! -d "$VENV_DIR" ]; then
    echo ""
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    $PYTHON_CMD -m venv $VENV_DIR
    echo -e "${GREEN}Virtual environment created.${NC}"
fi

# Activate virtual environment
echo ""
echo -e "${YELLOW}Activating virtual environment...${NC}"
source "$VENV_DIR/bin/activate"
echo -e "${GREEN}Virtual environment activated.${NC}"

# Upgrade pip
echo ""
echo -e "${YELLOW}Upgrading pip...${NC}"
pip install --upgrade pip --quiet

# Install dependencies
echo ""
echo -e "${YELLOW}Installing dependencies...${NC}"
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt --quiet
    echo -e "${GREEN}Dependencies installed successfully.${NC}"
else
    echo -e "${RED}Error: requirements.txt not found.${NC}"
    exit 1
fi

# Check for .env file
echo ""
if [ ! -f ".env" ]; then
    echo -e "${YELLOW}Warning: .env file not found.${NC}"
    echo "AI insights will use fallback templates."
    echo "Copy .env.example to .env and add your API keys for full functionality."
else
    echo -e "${GREEN}.env file found.${NC}"
fi

# Run Streamlit app
echo ""
echo "========================================"
echo -e "${GREEN}Starting Smart Route Optimizer...${NC}"
echo "========================================"
echo ""
echo "The application will open in your browser."
echo "Press Ctrl+C to stop the server."
echo ""

streamlit run app.py --server.headless=true

# Deactivate virtual environment on exit
deactivate
