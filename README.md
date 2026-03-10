# Contropia — Brand Recommendation Platform

A product recommendation engine for e-commerce. Uses collaborative filtering (SVD) and content-based similarity (TF-IDF) to suggest products tailored to each customer.

![contropia-ui](img/ui.png)

## Requirements

- **Python 3.10** (3.11 also supported; 3.12+ may have compatibility issues)
- **Conda** (required for installing `scikit-surprise`; pip cannot build it on Windows)
- Other dependencies via pip

## Setup

### 1. Create a Conda environment with Python 3.10

```bash
conda create -n contropia python=3.10 -y
conda activate contropia
```

### 2. Install scikit-surprise with Conda

```bash
conda install -c conda-forge scikit-surprise -y
```

### 3. Install remaining dependencies with pip

```bash
pip install -r requirements.txt
```

Or install individually:

```bash
pip install Flask pandas scikit-learn numpy
```

(Exclude `scikit-surprise` from pip; it was already installed via conda.)

### 4. Run the application

```bash
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Project Structure

- `app.py` — Flask API and web interface
- `recommender.py` — Data preparation, SVD and TF-IDF training
- `utilities.py` — Recommendation logic
- `index.html` — Web UI

## API

- `GET /` — Serves the web interface; use `?user_id=<id>` for JSON recommendations
- `GET /api/customers` — List available customers
- `GET /api/recommendations?user_id=<id>` — Get recommended and similar products for a customer
