import logging
from typing import Any, Dict

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def create_churn_pipeline(hyperparameters: Dict[str, Any]) -> Pipeline:
    """
    Creates a Scikit-learn pipeline with preprocessing and classifier.
    
    Args:
        hyperparameters: Dictionary containing 'n_estimators', 'max_depth', etc.
    """
    
    # Define features based on standard Churn datasets (e.g., Bank Customer Churn)
    numeric_features = [
        "CreditScore", "Age", "Tenure", "Balance", 
        "NumOfProducts", "EstimatedSalary"
    ]
    categorical_features = ["Geography", "Gender"]
    
    # Numeric Transformer: Impute missing -> Scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical Transformer: Impute missing -> OneHot
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Combine
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    
    # Full Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(
            n_estimators=hyperparameters.get('n_estimators', 100),
            max_depth=hyperparameters.get('max_depth', 10),
            min_samples_split=hyperparameters.get('min_samples_split', 2),
            random_state=42
        ))
    ])
    
    return pipeline