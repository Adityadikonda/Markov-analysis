import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data.generate_data import generate_sessions, get_sequences
from src.preprocessing import analyze_state_distribution, analyze_sequence_lengths
from src.markov_chain import MarkovChain

sns.set_theme(style='whitegrid')

st.set_page_config(
    page_title='Markov Chain Recommender',
    page_icon='',
    layout='wide',
    initial_sidebar_state='expanded',
)


@st.cache_data
def load_data(n_sessions=500, seed=42):
    df = generate_sessions(n_sessions=n_sessions, min_steps=3, max_steps=15, seed=seed)
    return df


@st.cache_resource
def build_model(sequences):
    mc = MarkovChain()
    mc.fit(sequences)
    return mc


# ---- sidebar ----
st.sidebar.title('Markov Chain')
st.sidebar.caption('Recommendation System')

n_sessions = st.sidebar.slider('Number of sessions', 100, 2000, 500, step=100)
seed = st.sidebar.number_input('Random seed', value=42, step=1)

with st.sidebar:
    st.divider()
    st.markdown('**How it works**')
    st.caption(
        'A First-Order Markov Chain models the probability of the next state '
        'based only on the current state. Transition probabilities are '
        'computed from historical user session data.'
    )
    st.divider()
    st.markdown('**States**')
    for s in ['Home', 'Search', 'ProductView', 'AddToCart', 'CartView',
              'Checkout', 'Payment', 'PurchaseComplete', 'Support',
              'Account', 'Logout']:
        st.caption(f'- {s}')

df = load_data(n_sessions=n_sessions, seed=int(seed))
sequences = get_sequences(df)
mc = build_model(sequences)

dist = analyze_state_distribution(sequences)
len_stats = analyze_sequence_lengths(sequences)

tab_overview, tab_eda, tab_matrix, tab_predict, tab_simulate, tab_data = \
    st.tabs(['Overview', 'EDA', 'Transition Matrix', 'Prediction Engine', 'Simulator', 'Raw Data'])

# ============================================================
# TAB 1: OVERVIEW
# ============================================================
with tab_overview:
    st.subheader('Project Overview')
    st.markdown(
        'The **Markov Chain-Based Recommendation System** analyzes sequential user behavior '
        'to predict the next most likely action using a First-Order Markov Chain model.'
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Total Sessions', len(df))
    col2.metric('Unique States', len(mc.states))
    col3.metric('Avg Session Length', f"{len_stats['mean']:.1f}")
    col4.metric('Total Transitions', len(dist))

    st.divider()
    cola, colb = st.columns(2)
    with cola:
        st.subheader('State Distribution')
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = sns.color_palette('viridis', len(dist))
        ax.bar(dist['state'], dist['count'], color=colors, edgecolor='white')
        ax.set_xlabel('State')
        ax.set_ylabel('Frequency')
        ax.tick_params(axis='x', rotation=45)
        for bar, val in zip(ax.containers[0], dist['count']):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    str(val), ha='center', va='bottom', fontsize=7)
        st.pyplot(fig)

    with colb:
        st.subheader('Session Length Distribution')
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(df['length'], bins=range(df['length'].min(), df['length'].max() + 2),
                color='cornflowerblue', edgecolor='white', alpha=0.8)
        ax.set_xlabel('Steps')
        ax.set_ylabel('Sessions')
        ax.axvline(df['length'].mean(), color='red', linestyle='--',
                   label=f"Mean: {df['length'].mean():.1f}")
        ax.legend()
        st.pyplot(fig)

# ============================================================
# TAB 2: EDA
# ============================================================
with tab_eda:
    st.subheader('Exploratory Data Analysis')

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('**State Frequency Table**')
        styled = dist.copy()
        styled['probability'] = styled['probability'].apply(lambda x: f'{x:.3f}')
        styled.columns = ['State', 'Count', 'Probability']
        st.dataframe(styled, use_container_width=True, hide_index=True)

    with col2:
        st.markdown('**Sequence Length Stats**')
        stats_df = pd.DataFrame({
            'Metric': ['Count', 'Mean', 'Std', 'Min', '25%', '50%', '75%', 'Max'],
            'Value': [
                int(len_stats['count']),
                f"{len_stats['mean']:.2f}",
                f"{len_stats['std']:.2f}",
                int(len_stats['min']),
                f"{len_stats['25%']:.1f}",
                f"{len_stats['50%']:.1f}",
                f"{len_stats['75%']:.1f}",
                int(len_stats['max']),
            ]
        })
        st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.divider()

    cols = st.columns(2)
    with cols[0]:
        def fmt_pred(preds, i):
            if i < len(preds):
                r = preds.iloc[i]
                return f"{r['state']} ({r['probability']:.2f})"
            return '-'

        st.markdown('**Top-3 Next States for Each Current State**')
        recs_data = []
        for s in mc.states:
            preds = mc.predict_next(s, top_n=3)
            recs_data.append({
                'Current State': s,
                'Top 1': fmt_pred(preds, 0),
                'Top 2': fmt_pred(preds, 1),
                'Top 3': fmt_pred(preds, 2),
            })
        st.dataframe(pd.DataFrame(recs_data), use_container_width=True, hide_index=True)

    with cols[1]:
        st.markdown('**Transition Probability Details**')
        from_state = st.selectbox('From state', mc.states, key='eda_from')
        row = mc.transition_matrix.loc[from_state]
        row = row[row > 0].sort_values(ascending=False).reset_index()
        row.columns = ['To State', 'Probability']
        row['Probability'] = row['Probability'].apply(lambda x: f'{x:.3f}')
        st.dataframe(row, use_container_width=True, hide_index=True)

# ============================================================
# TAB 3: TRANSITION MATRIX
# ============================================================
with tab_matrix:
    st.subheader('State Transition Probability Matrix')
    st.markdown('Rows = **current state**, Columns = **next state**. '
                'Values represent P(next | current).')

    col1, col2 = st.columns([3, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(10, 8))
        mask = mc.transition_matrix.values == 0
        sns.heatmap(mc.transition_matrix, annot=True, fmt='.2f', cmap='YlOrRd',
                    mask=mask, linewidths=0.5, linecolor='gray',
                    cbar_kws={'label': 'Probability'}, ax=ax)
        ax.set_xlabel('To State')
        ax.set_ylabel('From State')
        ax.tick_params(axis='x', rotation=45)
        ax.tick_params(axis='y', rotation=0)
        st.pyplot(fig)

    with col2:
        st.markdown('**Legend**')
        st.caption('Blank cells = zero probability (no observed transition)')
        st.caption('Darker cells = higher probability')
        st.caption('Each row sums to 1.0')
        st.divider()
        st.markdown('**Quick Lookup**')
        f = st.selectbox('From', mc.states, key='m_from')
        t = st.selectbox('To', mc.states, key='m_to')
        val = mc.transition_probability(f, t)
        st.metric(f"P({t} | {f})", f'{val:.3f}')

# ============================================================
# TAB 4: PREDICTION ENGINE
# ============================================================
with tab_predict:
    st.subheader('Prediction Engine')
    st.markdown(
        'Select a **current state** below to see the top recommended next actions '
        'ranked by transition probability.'
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        current_state = st.selectbox('Current State', mc.states,
                                     index=mc.states.index('Home') if 'Home' in mc.states else 0)
        top_n = st.slider('Number of recommendations', 1, len(mc.states), 5)

    with col2:
        preds = mc.predict_next(current_state, top_n=top_n)
        fig, ax = plt.subplots(figsize=(8, 4))
        colors = sns.color_palette('Blues_d', len(preds))[::-1]
        bars = ax.barh(preds['state'], preds['probability'], color=colors, edgecolor='white')
        ax.set_xlim(0, 1.05)
        ax.set_xlabel('Probability')
        ax.set_title(f"Current: '{current_state}'", fontsize=12, fontweight='bold')
        for bar, val in zip(bars, preds['probability']):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{val:.3f}', va='center', fontsize=9)
        ax.invert_yaxis()
        st.pyplot(fig)

    def _fmt(preds, i):
        if i < len(preds):
            r = preds.iloc[i]
            return f"{r['state']} ({r['probability']:.2f})"
        return '-'

    st.divider()
    st.markdown('**All States — Top Recommendations**')
    all_recs = []
    for s in mc.states:
        preds = mc.predict_next(s, top_n=3)
        all_recs.append({
            'Current': s,
            '1st': _fmt(preds, 0),
            '2nd': _fmt(preds, 1),
            '3rd': _fmt(preds, 2),
        })
    st.dataframe(pd.DataFrame(all_recs), use_container_width=True, hide_index=True)

# ============================================================
# TAB 5: SIMULATOR
# ============================================================
with tab_simulate:
    st.subheader('Path Simulator')
    st.markdown(
        'Simulate a random user journey through the state space. '
        'At each step, the next state is sampled according to the learned transition probabilities.'
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        start_state = st.selectbox('Start State', mc.states,
                                    index=mc.states.index('Home') if 'Home' in mc.states else 0)
        steps = st.slider('Steps to simulate', 1, 20, 8)
        num_paths = st.slider('Number of paths', 1, 10, 3)

    with col2:
        st.markdown('**Simulated Paths**')
        all_paths = []
        for i in range(num_paths):
            path = mc.simulate_path(start_state, steps=steps)
            all_paths.append(path)
            arrows = ' → '.join(path)
            st.markdown(f'**Path {i + 1}:** {arrows}')

        st.divider()
        st.markdown('**Step-by-Step Probabilities**')
        probs_data = []
        path = mc.simulate_path(start_state, steps=steps)
        for i in range(len(path) - 1):
            f, t = path[i], path[i + 1]
            p = mc.transition_probability(f, t)
            probs_data.append({'Step': i + 1, 'From': f, 'To': t, 'Probability': f'{p:.3f}'})
        st.dataframe(pd.DataFrame(probs_data), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown('**State Transition Diagram (Top Transitions)**')
    trans_entries = []
    for s in mc.states:
        row = mc.transition_matrix.loc[s]
        for t in mc.states:
            p = row[t]
            if p > 0.01:
                trans_entries.append({'From': s, 'To': t, 'Probability': p})
    trans_df = pd.DataFrame(trans_entries).sort_values('Probability', ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis('off')
    y_step = 1.0 / max(len(trans_df), 1)
    for i, (_, row) in enumerate(trans_df.iterrows()):
        y = i * y_step
        ax.barh(y, row['Probability'], height=y_step * 0.8,
                color=sns.color_palette('viridis', len(trans_df))[i],
                edgecolor='white', alpha=0.85)
        ax.text(0.005, y, f"{row['From']} \u2192 {row['To']}",
                va='center', fontsize=8, fontweight='bold')
        ax.text(row['Probability'] - 0.01, y, f"{row['Probability']:.2f}",
                va='center', ha='right', fontsize=8, color='white', fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(-y_step, 1 + y_step)
    ax.set_title('Top 20 Most Probable State Transitions')
    st.pyplot(fig)

# ============================================================
# TAB 6: RAW DATA
# ============================================================
with tab_data:
    st.subheader('Raw Session Data')
    st.markdown(f'Showing {len(df)} generated user sessions.')

    cols = st.multiselect(
        'Columns to display',
        ['session_id', 'user_id', 'sequence', 'length'],
        default=['session_id', 'user_id', 'sequence', 'length'],
    )
    st.dataframe(df[cols], use_container_width=True, hide_index=True)

    st.divider()
    st.download_button(
        'Download CSV',
        data=df.drop(columns='states').to_csv(index=False),
        file_name='user_sessions.csv',
        mime='text/csv',
    )
