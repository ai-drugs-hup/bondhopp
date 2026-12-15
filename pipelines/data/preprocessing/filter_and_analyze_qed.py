import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import QED
import matplotlib.pyplot as plt
import seaborn as sns

DATA_ROOT = os.environ.get("BONDHOPP_EGFR_DATA", "data/egfr_data")
INPUT_CSV = os.path.join(DATA_ROOT, "docked_scores_with_pic50.csv")
OUTPUT_CSV = os.path.join(DATA_ROOT, "qed_filtered_dataset.csv")
PLOT_OUT = os.path.join(DATA_ROOT, "dataset_distributions.png")

def main():
    print(f"[INFO] Loading {INPUT_CSV}...")
    df = pd.read_csv(INPUT_CSV, skipinitialspace=True)
    # Strip whitespace from column names just to be safe
    df.columns = df.columns.str.strip()
    
    # The input CSV already contains 'smiles' and 'pIC50'
    qeds = []
    for smiles in df['smiles']:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            qeds.append(QED.qed(mol))
        else:
            qeds.append(0.0)
            
    df['QED'] = qeds
    
    # Filter dataset
    filtered_df = df[df['QED'] >= 0.3].copy()
    
    # Save CSV
    filtered_df.to_csv(OUTPUT_CSV, index=False)
    print(f"[INFO] Saved filtered dataset ({len(filtered_df)} ligands) to {OUTPUT_CSV}")
    
    # Print Distribution Stats
    print("\n--- DISTRIBUTIONS (QED >= 0.3) ---")
    print(filtered_df[['pIC50', 'vina_affinity', 'QED']].describe())
    
    # Plotting
    os.makedirs(os.path.dirname(PLOT_OUT), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    sns.histplot(filtered_df['pIC50'], bins=30, kde=True, ax=axes[0], color='blue')
    axes[0].set_title('pIC50 Distribution')
    axes[0].set_xlabel('pIC50')
    
    sns.histplot(filtered_df['vina_affinity'].dropna(), bins=30, kde=True, ax=axes[1], color='red')
    axes[1].set_title('Vina Affinity Distribution')
    axes[1].set_xlabel('Vina Affinity (kcal/mol)')
    
    sns.histplot(filtered_df['QED'], bins=30, kde=True, ax=axes[2], color='green')
    axes[2].set_title('QED Drug-likeness Distribution')
    axes[2].set_xlabel('QED Score')
    
    plt.tight_layout()
    plt.savefig(PLOT_OUT)
    print(f"[INFO] Distribution plot saved to {PLOT_OUT}")

if __name__ == "__main__":
    main()
