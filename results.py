"""Shared CSV output for training and evaluation."""


def save_csv(table, path):
    table.to_csv(path, index=False)
    print(f"Saved to {path.name}", flush=True)
