# Markov Chain-Based Recommendation System

A lightweight, interpretable recommendation system that models sequential user behavior using **First-Order Markov Chains**. Predicts the next most likely user action by analyzing transition patterns from historical session data — no deep learning required.

## Features

- **Markov Chain Engine** — Builds an N x N transition probability matrix from user session sequences
- **Prediction API** — `predict_next()`, `simulate_path()`, `recommend()` for any state
- **Interactive Dashboard** — Streamlit app with 6 tabs (Overview, EDA, Transition Matrix, Prediction Engine, Simulator, Raw Data)
- **CLI Pipeline** — Run end-to-end from data generation to visualization
- **5 Visualization Types** — State distribution, transition heatmap, top recommendations, session length distribution, transition diagram
- **Synthetic Data Generator** — Realistic e-commerce session data with controlled random walks (11 states: Home, Search, ProductView, AddToCart, CartView, Checkout, Payment, PurchaseComplete, Support, Account, Logout)

## Project Structure

```
Markov Analysis/
├── main.py                 # CLI entry point — runs end-to-end pipeline
├── app.py                  # Streamlit dashboard — 6 interactive tabs
├── requirements.txt        # Python dependencies
├── data/
│   ├── generate_data.py    # Synthetic session generator
│   └── user_sessions.csv   # Generated output data
├── src/
│   ├── preprocessing.py    # State distribution, transition matrix builder
│   ├── markov_chain.py     # MarkovChain class (fit, predict, simulate)
│   └── visualization.py    # 5 plot types exported as PNG
└── output/                 # Generated charts (PNG)
```

## Quick Start

```bash
pip install -r requirements.txt

# CLI pipeline
python main.py

# Interactive dashboard
streamlit run app.py
```

## How It Works

For N states, the system builds an N x N transition matrix where each entry `T[i][j]` is the probability of moving from state `i` to state `j`, computed as:

```
T[i][j] = count(state_i → state_j) / count(state_i → any)
```

Each row sums to 1.0. Predictions are made by looking up the current state's row and sorting by probability.

## Example

```python
from data.generate_data import generate_sessions, get_sequences
from src.markov_chain import MarkovChain

df = generate_sessions(n_sessions=500)
sequences = get_sequences(df)

mc = MarkovChain()
mc.fit(sequences)

mc.predict_next('CartView', top_n=3)
# Returns: Checkout (0.35), ProductView (0.28), Home (0.20)

mc.simulate_path('Home', steps=6)
# Returns: ['Home', 'Search', 'ProductView', 'AddToCart', 'CartView', 'Checkout', 'Payment']
```

## Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn, streamlit
