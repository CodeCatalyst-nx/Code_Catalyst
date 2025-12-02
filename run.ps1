# ============================================
# Smart Route Optimizer - PowerShell Startup Script
# ============================================

Write-Host "========================================"
Write-Host "   Smart Route Optimizer"
Write-Host "   Startup Script"
Write-Host "========================================"
Write-Host ""

# Get script directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

# Check Python version
Write-Host "Checking Python version..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Found $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "Error: Python is not installed." -ForegroundColor Red
    Write-Host "Please install Python 3.9 or higher."
    exit 1
}

# Check for virtual environment
$VenvDir = "venv"

if (-not (Test-Path $VenvDir)) {
    Write-Host ""
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv $VenvDir
    Write-Host "Virtual environment created." -ForegroundColor Green
}

# Activate virtual environment
Write-Host ""
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& "$VenvDir\Scripts\Activate.ps1"
Write-Host "Virtual environment activated." -ForegroundColor Green

# Upgrade pip
Write-Host ""
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip --quiet

# Install dependencies
Write-Host ""
Write-Host "Installing dependencies..." -ForegroundColor Yellow
if (Test-Path "requirements.txt") {
    pip install -r requirements.txt --quiet
    Write-Host "Dependencies installed successfully." -ForegroundColor Green
} else {
    Write-Host "Error: requirements.txt not found." -ForegroundColor Red
    exit 1
}

# Check for .env file
Write-Host ""
if (-not (Test-Path ".env")) {
    Write-Host "Warning: .env file not found." -ForegroundColor Yellow
    Write-Host "AI insights will use fallback templates."
    Write-Host "Copy .env.example to .env and add your API keys for full functionality."
} else {
    Write-Host ".env file found." -ForegroundColor Green
}

# Run Streamlit app
Write-Host ""
Write-Host "========================================"
Write-Host "Starting Smart Route Optimizer..." -ForegroundColor Green
Write-Host "========================================"
Write-Host ""
Write-Host "The application will open in your browser."
Write-Host "Press Ctrl+C to stop the server."
Write-Host ""

streamlit run app.py
