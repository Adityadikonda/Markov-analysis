import pandas as pd
import numpy as np
from collections import Counter


def analyze_state_distribution(sequences):
    all_states = [s for seq in sequences for s in seq]
    counts = Counter(all_states)
    total = len(all_states)
    dist = pd.DataFrame({
        'state': list(counts.keys()),
        'count': list(counts.values()),
        'probability': [c / total for c in counts.values()]
    }).sort_values('count', ascending=False).reset_index(drop=True)
    return dist


def analyze_sequence_lengths(sequences):
    lengths = [len(s) for s in sequences]
    return pd.Series(lengths).describe()


def get_transition_counts(sequences):
    pairs = []
    for seq in sequences:
        for i in range(len(seq) - 1):
            pairs.append((seq[i], seq[i + 1]))
    return Counter(pairs)


def build_transition_matrix(sequences, states):
    n = len(states)
    idx = {s: i for i, s in enumerate(states)}
    mat = np.zeros((n, n), dtype=np.float64)

    for seq in sequences:
        for i in range(len(seq) - 1):
            r, c = idx[seq[i]], idx[seq[i + 1]]
            mat[r, c] += 1.0

    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    mat = mat / row_sums

    return pd.DataFrame(mat, index=states, columns=states)


def get_all_states(sequences):
    all_s = set()
    for seq in sequences:
        all_s.update(seq)
    return sorted(all_s)
