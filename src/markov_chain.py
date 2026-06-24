import numpy as np
import pandas as pd
from . import preprocessing as pp


class MarkovChain:
    def __init__(self):
        self.transition_matrix = None
        self.states = None
        self.state_index = None

    def fit(self, sequences):
        self.states = pp.get_all_states(sequences)
        self.state_index = {s: i for i, s in enumerate(self.states)}
        self.transition_matrix = pp.build_transition_matrix(sequences, self.states)
        return self

    def predict_next(self, current_state, top_n=3):
        if current_state not in self.state_index:
            raise ValueError(f"Unknown state: '{current_state}'. Known states: {self.states}")

        probs = self.transition_matrix.loc[current_state].copy()
        probs = probs[probs > 0].sort_values(ascending=False)

        if len(probs) == 0:
            return pd.DataFrame({'state': [self.states[0]], 'probability': [1.0]})

        result = probs.head(top_n).reset_index()
        result.columns = ['state', 'probability']
        return result

    def recommend(self, current_state, top_n=3):
        return self.predict_next(current_state, top_n)

    def get_all_recommendations(self, top_n=3):
        recs = {}
        for state in self.states:
            try:
                pred = self.predict_next(state, top_n)
                recs[state] = pred['state'].tolist()
            except (ValueError, KeyError):
                recs[state] = []
        return recs

    def simulate_path(self, start_state, steps=5):
        if start_state not in self.state_index:
            raise ValueError(f"Unknown state: '{start_state}'")

        path = [start_state]
        current = start_state
        for _ in range(steps):
            probs = self.transition_matrix.loc[current].values
            if probs.sum() == 0:
                break
            next_s = np.random.choice(self.states, p=probs)
            path.append(next_s)
            current = next_s
        return path

    def transition_probability(self, from_state, to_state):
        return self.transition_matrix.loc[from_state, to_state]
