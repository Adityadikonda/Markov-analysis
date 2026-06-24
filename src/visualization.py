import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path

sns.set_theme(style='whitegrid', font_scale=0.9)
COLORS = sns.color_palette('viridis', 11)

OUTPUT_DIR = Path('output')


def _save(fig, name):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    return str(path)


def plot_state_distribution(dist_df, title='State Frequency Distribution'):
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette('viridis', len(dist_df))
    bars = ax.bar(dist_df['state'], dist_df['count'], color=colors, edgecolor='white')
    ax.set_xlabel('State')
    ax.set_ylabel('Frequency')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, dist_df['count']):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(dist_df['count']) * 0.01,
                str(val), ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    return _save(fig, 'state_distribution.png')


def plot_transition_heatmap(transition_matrix, title='State Transition Probability Matrix'):
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = transition_matrix.values == 0
    sns.heatmap(transition_matrix, annot=True, fmt='.2f', cmap='YlOrRd',
                mask=mask, linewidths=0.5, linecolor='gray',
                cbar_kws={'label': 'Transition Probability'},
                ax=ax)
    ax.set_xlabel('To State')
    ax.set_ylabel('From State')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)
    fig.tight_layout()
    return _save(fig, 'transition_heatmap.png')


def plot_top_recommendations(mc, top_n=5, title='Top Recommendations by State'):
    states = mc.states
    n = len(states)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n))
    if n == 1:
        axes = [axes]

    for ax, state in zip(axes, states):
        preds = mc.predict_next(state, top_n)
        colors = sns.color_palette('Blues_d', len(preds))[::-1]
        bars = ax.barh(preds['state'], preds['probability'], color=colors, edgecolor='white')
        ax.set_xlim(0, 1.05)
        ax.set_title(f"Current: '{state}'", fontsize=11, fontweight='bold')
        ax.set_xlabel('Probability')
        for bar, val in zip(bars, preds['probability']):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.3f}', va='center', fontsize=8)
        ax.invert_yaxis()

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.01)
    fig.tight_layout()
    return _save(fig, 'top_recommendations.png')


def plot_sequence_length_distribution(lengths, title='Session Length Distribution'):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lengths, bins=range(min(lengths), max(lengths) + 2),
            color='cornflowerblue', edgecolor='white', alpha=0.8)
    ax.set_xlabel('Sequence Length (steps)')
    ax.set_ylabel('Number of Sessions')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axvline(np.mean(lengths), color='red', linestyle='--',
               label=f'Mean: {np.mean(lengths):.1f}')
    ax.legend()
    fig.tight_layout()
    return _save(fig, 'sequence_length_distribution.png')


def plot_transition_sankey(mc, title='Top Transitions Between States'):
    trans = []
    for s in mc.states:
        probs = mc.transition_matrix.loc[s]
        for t in mc.states:
            p = probs[t]
            if p > 0.01:
                trans.append({'from': s, 'to': t, 'probability': p})
    trans_df = pd.DataFrame(trans).sort_values('probability', ascending=False).head(30)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    y_base = 0
    y_step = 1.0 / len(trans_df)
    colors = sns.color_palette('viridis', len(trans_df))

    for i, (_, row) in enumerate(trans_df.iterrows()):
        y = y_base + i * y_step
        ax.barh(y, row['probability'], height=y_step * 0.8,
                color=colors[i], edgecolor='white', alpha=0.85)
        ax.text(0.005, y, f"{row['from']} → {row['to']}",
                va='center', fontsize=8, fontweight='bold')
        ax.text(row['probability'] - 0.015, y, f"{row['probability']:.2f}",
                va='center', ha='right', fontsize=8, color='white', fontweight='bold')

    ax.set_xlim(0, 1)
    ax.set_ylim(-y_step, 1 + y_step)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Transition Probability')
    return _save(fig, 'transition_sankey.png')
