import numpy as np
import pandas as pd
from pathlib import Path

STATES = [
    'Home', 'Search', 'ProductView', 'AddToCart', 'CartView',
    'Checkout', 'Payment', 'PurchaseComplete', 'Support',
    'Account', 'Logout'
]

TRANSITION_LOGICS = {
    'Home': ['Search', 'ProductView', 'Account', 'Support', 'Logout'],
    'Search': ['ProductView', 'Home', 'Search'],
    'ProductView': ['AddToCart', 'Search', 'Home', 'Support', 'ProductView'],
    'AddToCart': ['CartView', 'ProductView', 'Home'],
    'CartView': ['Checkout', 'ProductView', 'Home', 'CartView'],
    'Checkout': ['Payment', 'CartView', 'Home'],
    'Payment': ['PurchaseComplete', 'Checkout', 'Home'],
    'PurchaseComplete': ['Home', 'ProductView', 'Logout'],
    'Support': ['Home', 'ProductView', 'Account', 'Logout'],
    'Account': ['Home', 'ProductView', 'Logout'],
    'Logout': ['Home'],
}


def generate_sessions(n_sessions=500, min_steps=3, max_steps=15, seed=42):
    rng = np.random.default_rng(seed)
    sessions = []
    for _ in range(n_sessions):
        steps = rng.integers(min_steps, max_steps + 1)
        sequence = ['Home']
        for _ in range(steps - 1):
            current = sequence[-1]
            candidates = TRANSITION_LOGICS.get(current, ['Home'])
            weights = rng.random(len(candidates))
            weights = weights / weights.sum()
            next_state = rng.choice(candidates, p=weights)
            sequence.append(next_state)
        sessions.append({
            'session_id': f'SESS_{_:05d}',
            'user_id': f'USER_{rng.integers(0, 100):03d}',
            'sequence': ' -> '.join(sequence),
            'states': sequence,
            'length': len(sequence)
        })

    rng.shuffle(sessions)
    df = pd.DataFrame(sessions)
    return df


def save_data(df, path='data/user_sessions.csv'):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = df.drop(columns='states')
    out.to_csv(path, index=False)
    return path


def load_data(path='data/user_sessions.csv'):
    df = pd.read_csv(path)
    df['states'] = df['sequence'].apply(lambda s: s.split(' -> '))
    return df


def get_sequences(df):
    return df['states'].tolist()
