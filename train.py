
from pathlib import Path

import pandas as pd

from src.churn_model import make_demo_data, train


if __name__ == "__main__":

    # Check whether a real customer dataset exists.
    data_path = Path("data/customers.csv")

    is_demo = not data_path.exists()

    # Use real data if available; otherwise generate demo data.
    if is_demo:
        print("Dataset not found. Generating synthetic demo data...")
        data = make_demo_data()
    else:
        print("Loading customer dataset...")
        data = pd.read_csv(data_path)

    # Train and evaluate the machine-learning models.
    metrics = train(
        data,
        data_note=(
            "Synthetic demonstration data"
            if is_demo
            else str(data_path)
        ),
    )

    # Display evaluation metrics.
    print("\n===================================")
    print("CUSTOMER CHURN PREDICTION RESULTS")
    print("===================================")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nTraining completed successfully!")
