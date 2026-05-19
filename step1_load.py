# step1_load.py
# Step 1 of the pipeline — Loading and inspecting the EPIC dataset
# Etapa 1 do pipeline — Carregamento e inspeção do dataset EPIC
#
# Responsibility / Responsabilidade:
#   - Download the EPIC dataset from HuggingFace
#     Baixar o dataset EPIC do HuggingFace
#   - Convert to a pandas DataFrame
#     Converter para DataFrame pandas
#   - Inspect columns, types, unique values and distributions
#     Inspecionar colunas, tipos, valores únicos e distribuições
#   - Save the raw DataFrame to CSV for the next steps
#     Salvar o DataFrame bruto em CSV para as próximas etapas

import os
import pandas as pd
from datasets import load_dataset


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

def load_epic_dataset():
    """
    Downloads the EPIC dataset from HuggingFace and returns a pandas DataFrame
    with all splits concatenated.
    Baixa o dataset EPIC do HuggingFace e retorna um DataFrame pandas
    com todas as splits concatenadas.
    """
    print("[Step 1] Loading EPIC dataset from HuggingFace...")
    dataset = load_dataset("Multilingual-Perspectivist-NLU/EPIC")
    print(f"  Available splits: {list(dataset.keys())}")

    # Concatenates all splits into a single DataFrame
    # Concatena todas as splits em um único DataFrame
    frames = []
    for split_name, split_data in dataset.items():
        df_split = split_data.to_pandas()
        df_split["original_split"] = split_name
        frames.append(df_split)

    df = pd.concat(frames, ignore_index=True)
    print(f"  Total rows loaded: {len(df)}")
    return df


def inspect_columns(df):
    """
    Displays information about the DataFrame columns:
    names, types, null counts and sample values.
    """
    print("\n[Step 1] Inspecting dataset columns...")
    print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"\n  Available columns:\n  {list(df.columns)}")
    print("\n  Data types:")
    print(df.dtypes.to_string(header=False))
    print("\n  Null values per column:")
    nulls = df.isnull().sum()
    print(nulls[nulls > 0].to_string() if nulls.sum() > 0 else "  No null values found.")
    print("\n  First 3 rows:")
    print(df.head(3).to_string())


def inspect_distributions(df):
    """
    Displays distributions of the most relevant columns for the project:
    irony labels, platform and annotator metadata.
    """
    print("\n[Step 1] Analyzing distributions...")

    # Tries to automatically identify the irony label column
    label_cols = [c for c in df.columns if "iron" in c.lower() or "label" in c.lower()]
    platform_cols = [c for c in df.columns if "platform" in c.lower() or "source" in c.lower()]
    annotator_cols = [c for c in df.columns if "annot" in c.lower() or "worker" in c.lower() or "user" in c.lower()]

    print(f"\n  Detected label columns:      {label_cols}")
    print(f"  Detected platform columns:   {platform_cols}")
    print(f"  Detected annotator columns:  {annotator_cols}")

    for col in label_cols:
        print(f"\n  Distribution of '{col}':")
        print(df[col].value_counts(dropna=False).to_string())

    for col in platform_cols:
        print(f"\n  Distribution of '{col}':")
        print(df[col].value_counts(dropna=False).to_string())

    # Counts unique texts and annotators
    text_id_cols = [c for c in df.columns if "id" in c.lower() and "ann" not in c.lower()]
    for col in text_id_cols[:2]:
        n_unique = df[col].nunique()
        print(f"\n  Unique values in '{col}': {n_unique}")

    for col in annotator_cols[:2]:
        n_unique = df[col].nunique()
        print(f"  Unique values in '{col}': {n_unique}")


def save_raw_data(df, output_dir):
    """
    Saves the raw DataFrame to CSV for use in the next steps.
    Salva o DataFrame bruto em CSV para uso nas próximas etapas.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "epic_raw.csv")
    df.to_csv(path, index=False)
    print(f"\n[Step 1] Raw dataset saved to: {path}")
    return path


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def run(output_dir="outputs"):
    """
    Runs all steps of Step 1.
    Returns the loaded raw DataFrame.
    Executa todos os passos da Etapa 1.
    Retorna o DataFrame bruto carregado.
    """
    df = load_epic_dataset()
    inspect_columns(df)
    inspect_distributions(df)
    save_raw_data(df, output_dir)
    print("\n[Step 1] Completed successfully.")
    return df
