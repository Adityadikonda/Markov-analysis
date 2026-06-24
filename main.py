import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.generate_data import generate_sessions, save_data, load_data, get_sequences
from src.preprocessing import analyze_state_distribution, analyze_sequence_lengths
from src.markov_chain import MarkovChain
from src.visualization import (
    plot_state_distribution,
    plot_transition_heatmap,
    plot_top_recommendations,
    plot_sequence_length_distribution,
    plot_transition_sankey,
)


def main():
    print("=" * 60)
    print("  Markov Chain-Based Recommendation System")
    print("=" * 60)

    # Step 1: Data Generation
    print("\n[1/5] Generating synthetic user session data...")
    df = generate_sessions(n_sessions=500, min_steps=3, max_steps=15, seed=42)
    save_data(df)
    print(f"  Generated {len(df)} user sessions (3-15 steps each).")
    print(f"  Sample session: {df['sequence'].iloc[0][:80]}...")

    # Step 2: Preprocessing & EDA
    print("\n[2/5] Exploratory Data Analysis...")
    sequences = get_sequences(df)
    dist = analyze_state_distribution(sequences)
    print("  State frequency distribution:")
    for _, row in dist.iterrows():
        print(f"    {row['state']:20s}  {row['count']:4d}  ({row['probability']:.3f})")

    len_stats = analyze_sequence_lengths(sequences)
    print(f"\n  Sequence length stats:")
    print(f"    Mean: {len_stats['mean']:.1f}, Min: {int(len_stats['min'])}, "
          f"Max: {int(len_stats['max'])}")

    plot_state_distribution(dist)
    plot_sequence_length_distribution(df['length'])
    print("  EDA plots saved to output/")

    # Step 3: Build Markov Chain Model
    print("\n[3/5] Building Markov Chain transition model...")
    mc = MarkovChain()
    mc.fit(sequences)
    print(f"  States: {len(mc.states)}")
    print(f"  Transition matrix shape: {mc.transition_matrix.shape}")

    # Step 4: Prediction Engine
    print("\n[4/5] Prediction Engine - Sample Recommendations:")
    test_states = ['Home', 'ProductView', 'CartView', 'Search', 'PurchaseComplete']
    for state in test_states:
        preds = mc.predict_next(state, top_n=3)
        recs = [f"'{r['state']}' ({r['probability']:.3f})" for _, r in preds.iterrows()]
        print(f"  Current '{state:20s}' -> {', '.join(recs)}")

    plot_top_recommendations(mc, top_n=5)
    print("  Recommendation plots saved to output/")

    # Step 5: Visualization & Analysis
    print("\n[5/5] Visualization & Analysis...")
    plot_transition_heatmap(mc.transition_matrix)
    plot_transition_sankey(mc)
    print("  Heatmap and sankey plots saved to output/")

    # Summary
    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    print(f"  Total sessions analyzed: {len(df)}")
    print(f"  Total state transitions: {len(dist)}")
    print(f"  Model type: First-Order Markov Chain")
    print(f"  Output files:")
    for f in sorted(Path('output').glob('*.png')):
        print(f"    {f.name}")
    print("=" * 60)

    # Example: Simulate a user path
    print("\n  Example: Simulate a user path starting from 'Home':")
    path = mc.simulate_path('Home', steps=6)
    print(f"    {' -> '.join(path)}")

    print("\n*** Markov Chain Recommendation System ready. ***\n")


if __name__ == '__main__':
    main()
