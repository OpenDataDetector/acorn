import polars as pl


def load_explode_parquet(parquet_path, event_id):
    """
    Load and explode parquet data for a specific event.

    Uses lazy evaluation with predicate pushdown for efficiency.
    Auto-detects list columns and explodes them.

    Args:
        parquet_path: Path to Parquet file
        event_id: Event ID to load (required, never None)

    Returns:
        pandas DataFrame with flat format (one row per hit/particle)
    """
    df = pl.scan_parquet(parquet_path).filter(pl.col("event_id") == event_id).collect()

    # Auto-detect list columns and explode
    list_cols = [c for c in df.columns if c != "event_id" and df[c].dtype == pl.List]
    if list_cols:
        df = df.explode(list_cols)

    return df.to_pandas()
