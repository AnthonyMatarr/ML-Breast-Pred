# clean_filter.py
from shutil import rmtree
from src.data_utils import export_data


##############################################################################
################################## FILTER ####################################
##############################################################################
def normalize_codes(s, cpt_flag):
    """
    Written by Claude Opus 5.5
    Codes as clean upper-case strings, with NaN -> ''.
    CPT: also strip a float artifact (12345.0 -> '12345').
    ICD: decimals are meaningful (233.0, V51.0), so they are kept as-is.
    """
    s = s.astype("string").str.strip().str.upper()
    if cpt_flag:
        s = s.str.replace(r"\.0+$", "", regex=True)
    return s.fillna("")


def extract_cols(df, new_cols_dict, code_cols, cpt_flag, binary_cols):
    """
    Written by claude Opus 5.5
    Add one column per key of `new_cols_dict`.

    A cell matches if it equals an "exact" code or starts with a "prefix" code.
    - ICD, or CPT columns listed in `binary_cols`: 1 if any code column matches, else 0.
    - Other CPT columns: number of matching code columns, as "0", "1" or "2+".
    """
    df = df.copy()
    df[code_cols] = df[code_cols].apply(normalize_codes, cpt_flag=cpt_flag)
    codes = df[code_cols]
    binary_cols = {c.upper() for c in binary_cols}

    for new_col, target_codes in new_cols_dict.items():
        new_col_upper = new_col.upper()
        exact = [str(c).upper() for c, kind in target_codes if kind == "exact"]
        prefixes = tuple(str(c).upper() for c, kind in target_codes if kind == "prefix")

        # rows x code_cols boolean frame; .sum(axis=1) = matching columns per row
        n_hits = codes.apply(lambda s: s.isin(exact) | s.str.startswith(prefixes)).sum(
            axis=1
        )

        if cpt_flag and new_col_upper not in binary_cols:
            df[new_col_upper] = n_hits.clip(upper=2).astype(str).replace("2", "2+")
        else:
            df[new_col_upper] = (n_hits > 0).astype(int)
    return df


def create_and_filter_new_cols(
    *,
    new_col_dict,
    old_df_dict,
    export_dir,
    target_cols,
    target_code_cols,
    indicator_dict,
    filter_cols,
    extra_filtered,
    cpt_flag,
    binary_cols,
):
    """
    For each year's dataframe: create code-indicator columns, keep rows where
    at least one of `filter_cols` is nonzero, and export to parquet.

    Parameters
    ----------
    new_col_dict : dict[str, list[tuple[str, str]]]
        Maps new column name -> list of (code, match_type), match_type in {"exact", "prefix"}.
    old_df_dict : dict[str, pd.DataFrame]
        Maps each year/file name to its original dataframe (not modified).
    export_dir : pathlib.Path
        Output directory. It is deleted and recreated on every call.
    target_cols : list[str]
        Columns to keep (features + code columns). May be a superset of a df's columns.
    target_code_cols : list[str]
        Columns containing CPT/ICD codes to search.
    indicator_dict: dict[str, list[str]]
        Maps new indicator cols to basis cols to search
        If any of basis cols are neq 0, make new indicator col 1
    filter_cols : list[str]
        Subset of new_col_dict keys; a row is kept if any of these is nonzero.
    extra_filtered : bool
        If True, export to `export_dir / "extra_filtered"`.
    cpt_flag : bool
        True for CPT codes (counts, capped at "2+"), False for ICD codes (0/1 flags).
    binary_cols : iterable[str]
        CPT columns that should be 0/1 flags instead of counts.
    """
    filter_type = "cpt" if cpt_flag else "icd"

    if extra_filtered:
        export_dir = export_dir / "extra_filtered"
    if export_dir.exists():
        rmtree(export_dir)
    export_dir.mkdir(parents=True)

    new_df_dict = {}
    for name, df in old_df_dict.items():
        print(f"Working on {name}...\n\t Initial number of patients: {len(df)}")

        # Upper-case column names without mutating the caller's dataframe
        df = df.rename(columns=str.upper)
        # Columns differ from year to year in NSQIP, so intersect first
        df = df[df.columns.intersection(target_cols)]
        code_cols = df.columns.intersection(target_code_cols)

        df = extract_cols(df, new_col_dict, code_cols, cpt_flag, binary_cols)
        # Create indicators
        for new_indicator, basis_cols in indicator_dict.items():
            basis_cols_upper = [col.upper() for col in basis_cols]
            df[new_indicator] = (
                df[basis_cols_upper].astype(str).ne("0").any(axis=1).astype(int)
            )

        # filter cols
        if len(filter_cols) > 0:
            df = df[df[filter_cols].astype(str).ne("0").any(axis=1)]

            print(f"\t Remaining: {len(df)}")
            export_data(data_to_export=df, export_path=export_dir / f"{name}.parquet")
        new_df_dict[name] = df

    total = sum(len(df) for df in new_df_dict.values())
    print("\n".join(["*" * 30] * 3))
    print(f"TOTAL remaining patients post-{filter_type} filtering: {total}")
    return new_df_dict


def exclude_patients(df_dict, criteria, filter_type, export_dir=None):
    """Drop rows where criteria(df) is True from each DataFrame in df_dict."""
    if export_dir is not None and export_dir.exists():
        rmtree(export_dir)
    filtered = {}
    for name, df in df_dict.items():
        df_sub = df[~criteria(df)].copy()
        filtered[name] = df_sub
        print(f"Working on {name}...")
        print(
            f"\t Initial: {len(df)} | Removed: {len(df) - len(df_sub)} | Remaining: {len(df_sub)}"
        )

        if export_dir is not None:
            export_data(
                data_to_export=df_sub,
                export_path=export_dir / f"{name}.parquet",
            )
    total = sum(len(df) for df in filtered.values())
    print("\n".join(["*" * 30] * 3))
    print(f"TOTAL remaining patients post-{filter_type} filtering: {total}")
    return filtered
