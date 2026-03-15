import pandas as pd
import numpy as np
import os

def get_class_names():
    return {
        0: 'Healthy / No Target Disease',
        1: 'Psoriasis',
        2: 'Seboreic Dermatitis',
        3: 'Lichen Planus',
        4: 'Pityriasis Rosea',
        5: 'Cronic Dermatitis',
        6: 'Pityriasis Rubra Pilaris'
    }

def load_and_preprocess_data(filepath='dermatology_database_1.csv'):
    # Load the dataset
    df = pd.read_csv(filepath)
    
    # Handle missing values in 'age' which are represented as '?'
    df['age'] = df['age'].replace('?', np.nan)
    df['age'] = pd.to_numeric(df['age'])
    
    # Fill missing ages with median
    df['age'] = df['age'].fillna(df['age'].median())
    
    # Generate synthetic "Healthy" data (Class 0)
    # Healthy means 0 for all clinical/histopathological features
    healthy_samples = 50
    healthy_data = []
    
    feature_cols = df.columns.drop('class')
    for _ in range(healthy_samples):
        row = {col: 0 for col in feature_cols}
        row['age'] = np.random.randint(18, 80) # Random realistic age
        row['class'] = 0
        healthy_data.append(row)
        
    healthy_df = pd.DataFrame(healthy_data)
    df = pd.concat([df, healthy_df], ignore_index=True)
    
    # We can separate features and target here if needed
    X = df.drop('class', axis=1)
    y = df['class']
    
    return df, X, y
