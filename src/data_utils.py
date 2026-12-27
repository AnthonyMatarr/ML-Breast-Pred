import pandas as pd
from src.config import BASE_PATH
import joblib
from datetime import datetime


def export_data(data_to_export, export_path, **kwargs):
    if export_path.exists():
        export_path.unlink()
    export_path.parent.mkdir(exist_ok=True, parents=True)

    file_type = export_path.suffix
    if file_type == ".parquet":
        data_to_export.to_parquet(export_path)
    elif file_type == ".tsv":
        data_to_export.to_csv(export_path, sep="\t")
    elif file_type == ".csv":
        data_to_export.to_csv(export_path)
    elif file_type == ".xlsx":
        data_to_export.to_excel(export_path)
    elif file_type == ".pdf":
        data_to_export.savefig(export_path, bbox_inches="tight")
    elif file_type == ".npz":
        import numpy as np

        np.savez(export_path, **kwargs)
    else:
        raise ValueError(f"Unrecognized file type: {file_type}")
    assert export_path.exists()


def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


def import_raw_data_dict(import_dir, years, verbose=False):
    """
    Imports raw dfs as a dict

    Params
    ------
    years: tuple
        First element-- min year (inclusive)
        Second element-- max year (inclusive)
    """
    data_dict = {}
    for file in import_dir.iterdir():
        file_name = file.stem
        file_ext = file.suffix
        if file.is_dir():
            print(f"Got directory: {file_name}, skipping...")
            continue
        if file_ext == ".parquet":
            year = int(file_name.split("_")[-1])
            if year < years[0] or year > years[1]:
                print(f"Year: {year} not in range {years}, skipping...")
                continue
            if verbose:
                print(f"Working on file: {file_name}...")
            file_import = pd.read_parquet(file)
        else:
            print(
                f"\t File extension must be parquet got {file_ext} instead. Skipping..."
            )
            continue
        data_dict[file_name] = file_import
    expected_size = years[1] - years[0] + 1
    assert (
        len(data_dict) == expected_size
    ), f"""Expected size: {len(data_dict)}; Got: {expected_size}"""
    return data_dict


def get_feature_lists(df):
    """
    Classify all features/columns in a dataframe as one of:
        binary, nominal, ordinal, categorical using the number of unique values
        in that column
    """
    ## Initialize feature lists w/ exceptions to rules
    binary_cols = []
    nominal_cols = []
    ordinal_cols = ["ASACLAS"]
    numerical_cols = []
    for col in df.columns:
        ## If column already classified, skip
        if col in (binary_cols + nominal_cols + numerical_cols + ordinal_cols):
            continue
        unique_vals = df[col].unique()
        n_unique = len(unique_vals)
        if n_unique == 2:
            binary_cols.append(col)
        elif n_unique == 3:
            if "1" in [str(val) for val in unique_vals]:
                ordinal_cols.append(col)
            else:
                nominal_cols.append(col)
        elif n_unique <= 10:
            nominal_cols.append(col)
        else:
            numerical_cols.append(col)
        ## Ensure all columns classified
    return {
        "binary_cols": list(binary_cols),
        "numerical_cols": list(numerical_cols),
        "nominal_cols": list(nominal_cols),
        "ordinal_cols": list(ordinal_cols),
    }


def get_data(outcome_folder, file_dir=BASE_PATH / "data" / "processed/"):
    """
    For a given outcome, get X/y train, validation, and testing data
    """
    file_path = file_dir / outcome_folder
    return {
        "X_train": pd.read_parquet(file_path / "X_train.parquet"),
        "y_train": pd.read_excel(file_path / "y_train.xlsx", index_col=0),
        "X_val": pd.read_parquet(file_path / "X_val.parquet"),
        "y_val": pd.read_excel(file_path / "y_val.xlsx", index_col=0),
        "X_test": pd.read_parquet(file_path / "X_test.parquet"),
        "y_test": pd.read_excel(file_path / "y_test.xlsx", index_col=0),
    }


def get_models(model_prefix_list, outcome, file_dir=BASE_PATH / "models"):
    """
    For a given outcome, get all models that predict that outcome
    """
    # Needed for joblib to deserialize calibrated sklearn wrappers around TorchNNClassifier
    from src.nn_model import load_nn_clf

    model_dict = {}
    for model_name in model_prefix_list:
        model = joblib.load(file_dir / outcome / f"{model_name}.joblib")
        model_dict[model_name] = model
    return model_dict
