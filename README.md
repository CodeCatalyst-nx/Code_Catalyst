# 🚚 Smart Delivery Route Optimizer

An AI-powered logistics optimization dashboard that integrates data generation, route optimization, visualization, and analytics for efficient delivery operations.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Table of Contents

- [Features](#-features)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Screenshots](#-screenshots)
- [Tech Stack](#-tech-stack)
- [Configuration](#-configuration)
- [Usage Guide](#-usage-guide)
- [API Keys Setup](#-api-keys-setup)
- [Future Improvements](#-future-improvements)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

### 🗺️ Route Optimization
- **Capacitated Vehicle Routing Problem (CVRP)** solver using Google OR-Tools
- **Baseline comparison** with nearest neighbor heuristic
- **Time window constraints** support
- **Real-time optimization** with configurable time limits

### 📊 Interactive Dashboard
- **Data generation** with customizable parameters
- **Interactive maps** powered by Folium
- **Comprehensive analytics** with Plotly charts
- **KPI tracking** for distance, cost, and emissions

### 🤖 AI-Powered Insights
- **Natural language summaries** of optimization results
- **Savings explanations** with business context
- **Actionable recommendations** for further improvements
- **Interactive Q&A** about routes

### 📈 Analytics & Reporting
- **Side-by-side comparison** of baseline vs optimized routes
- **Vehicle utilization** analysis
- **Environmental impact** (CO2 emissions) tracking
- **Downloadable reports** (CSV, JSON)

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/smart-route-optimizer.git
   cd smart-route-optimizer
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env and add your API keys
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open in browser**
   
   Navigate to `http://localhost:8501`

### Quick Start (Windows PowerShell)
```powershell
# Run the startup script
.\run.ps1
```

### Quick Start (Linux/macOS)
```bash
# Make the script executable and run
chmod +x run.sh
./run.sh
```

---

## 📁 Project Structure

```
smart-route-optimizer/
│
├── app.py                 # Main Streamlit dashboard application
├── data_generator.py      # Synthetic logistics data generation
├── route_optimizer.py     # VRP solver using Google OR-Tools
├── visualizer.py          # Folium map visualizations
├── metrics.py             # KPI calculations and Plotly charts
├── ai_insights.py         # LLM-powered insights using LiteLLM
│
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variables template
├── README.md              # Project documentation
├── run.sh                 # Linux/macOS startup script
├── run.ps1                # Windows PowerShell startup script
│
└── data/                  # Generated data output (auto-created)
    ├── delivery_points.csv
    ├── vehicles.csv
    ├── items.csv
    ├── traffic.csv
    └── distance_matrix.npy
```

---

## 📸 Screenshots

### Dashboard Overview
<!-- Add screenshot: dashboard_overview.png -->
*Main dashboard with data generation controls and optimization results*

### Route Map Visualization
<!-- Add screenshot: route_map.png -->
*Interactive Folium map showing optimized delivery routes*

### Analytics Dashboard
<!-- Add screenshot: analytics.png -->
*Plotly charts comparing baseline vs optimized performance*

### AI Insights
<!-- Add screenshot: ai_insights.png -->
*Natural language insights and recommendations*

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| **Frontend** | Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Optimization** | Google OR-Tools |
| **Visualization** | Folium, Plotly |
| **AI/LLM** | LiteLLM (OpenAI, Anthropic, etc.) |
| **Data Generation** | Faker |

---

## ⚙️ Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key for AI insights | Required |
| `LITELLM_MODEL` | LLM model to use | `gpt-3.5-turbo` |
| `ANTHROPIC_API_KEY` | Anthropic API key (optional) | - |
| `GOOGLE_API_KEY` | Google API key (optional) | - |

### Dashboard Settings

- **Delivery Points**: 50-500 (default: 200)
- **Vehicles**: 5-50 (default: 20)
- **Optimization Time Limit**: 5-60 seconds (default: 30)

---

## 📖 Usage Guide

### 1. Generate Data
- Use the sidebar to configure the number of delivery points and vehicles
- Set a random seed for reproducible results
- Click **"Generate Data"** to create synthetic logistics data

### 2. Run Optimization
- Configure the optimization time limit
- Click **"Run Optimization"** to solve the VRP
- View baseline vs optimized comparison

### 3. Explore Results
- **Data Overview**: View generated delivery points and vehicles
- **Optimization**: Compare baseline and optimized routes
- **Route Map**: Interactive map visualization
- **Analytics**: Charts and KPIs
- **AI Insights**: Natural language explanations

### 4. Download Reports
- Export delivery points as CSV
- Export route details as CSV
- Export optimization results as JSON

---

## 🔑 API Keys Setup

### OpenAI API Key

1. Go to [OpenAI Platform](https://platform.openai.com/)
2. Create an account or sign in
3. Navigate to API Keys section
4. Create a new API key
5. Add to your `.env` file:
   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

### Alternative LLM Providers

The application supports multiple LLM providers through LiteLLM:

- **Anthropic**: Set `ANTHROPIC_API_KEY`
- **Google**: Set `GOOGLE_API_KEY`
- **Mistral**: Set `MISTRAL_API_KEY`

---

## 🔮 Future Improvements

- [ ] **Real-time tracking** integration
- [ ] **Dynamic re-optimization** based on traffic
- [ ] **Multi-depot** support
- [ ] **Electric vehicle** routing with charging constraints
- [ ] **Driver mobile app** integration
- [ ] **Historical data** analysis and predictions
- [ ] **API endpoint** for external integrations
- [ ] **Kubernetes** deployment configuration
- [ ] **A/B testing** for optimization strategies
- [ ] **Cost modeling** with detailed breakdown

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👏 Acknowledgments

- [Google OR-Tools](https://developers.google.com/optimization) for optimization algorithms
- [Streamlit](https://streamlit.io/) for the amazing dashboard framework
- [Folium](https://python-visualization.github.io/folium/) for interactive maps
- [LiteLLM](https://github.com/BerriAI/litellm) for unified LLM interface

---

<p align="center">
  Made with ❤️ for efficient logistics
</p>
