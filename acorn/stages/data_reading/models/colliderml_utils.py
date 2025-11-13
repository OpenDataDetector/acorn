import pandas as pd
import pyarrow.parquet as pq
import numpy as np
import polars as pl

def load_all_particles_parquet(parquet_path, event_id=None):
    """
    Load particles data from Parquet file using Polars for fast exploding.
    
    Args:
        parquet_path: Path to Parquet file
        event_id: Optional specific event ID to load. If None, loads all events.
    
    Returns:
        DataFrame with particles data (flat format with one row per particle)
    """
    # Read parquet file with Polars
    df = pl.read_parquet(parquet_path)
    
    if df.is_empty():
        return pd.DataFrame()
    
    if event_id is not None:
        # Filter to specific event
        df = df.filter(pl.col('event_id') == event_id)
        if df.is_empty():
            return pd.DataFrame()
    
    # Check if data needs exploding by examining first non-event_id column
    non_event_cols = [c for c in df.columns if c != 'event_id']
    if not non_event_cols:
        return df.to_pandas()
    
    # Check if the column dtype is a List type
    if df[non_event_cols[0]].dtype == pl.List:
        # Use Polars explode for fast unnesting
        df_exploded = df.explode(non_event_cols)
        return df_exploded.to_pandas()
    else:
        # Data is already flat
        return df.to_pandas()


def load_all_digihits_parquet(parquet_path, event_id=None):
    """
    Load digihits data from Parquet file using Polars.
    
    Args:
        parquet_path: Path to Parquet file
        event_id: Optional specific event ID to load. If None, loads all events.
    
    Returns:
        DataFrame with digihits data (flat format with one row per hit)
    """
    # Read parquet file with Polars
    df = pl.read_parquet(parquet_path)
    
    if df.is_empty():
        return pd.DataFrame()
    
    if event_id is not None:
        df = df.filter(pl.col('event_id') == event_id)
        if df.is_empty():
            return pd.DataFrame()
    
    # Check if data needs exploding
    non_event_cols = [c for c in df.columns if c != 'event_id']
    if not non_event_cols:
        return df.to_pandas()
    
    # Check if the column dtype is a List type
    if df[non_event_cols[0]].dtype == pl.List:
        # Use Polars explode for fast unnesting
        df_exploded = df.explode(non_event_cols)
        return df_exploded.to_pandas()
    else:
        # Data is already flat
        return df.to_pandas()


def load_all_tracks_parquet(parquet_path, event_id=None):
    """
    Load tracks data from Parquet file using Polars.
    
    Args:
        parquet_path: Path to Parquet file
        event_id: Optional specific event ID to load. If None, loads all events.
    
    Returns:
        Tuple of (tracks_df, hits_df) where hits_df contains track hit associations
    """
    # Read parquet file with Polars
    df = pl.read_parquet(parquet_path)
    
    if df.is_empty():
        return pd.DataFrame(), None
    
    if event_id is not None:
        df = df.filter(pl.col('event_id') == event_id)
        if df.is_empty():
            return pd.DataFrame(), None
    
    # Check if data needs exploding
    non_event_cols = [c for c in df.columns if c != 'event_id']
    if not non_event_cols:
        df_pandas = df.to_pandas()
        if 'hit_ids' in df_pandas.columns:
            hits_df = df_pandas[['event_id', 'track_id', 'hit_ids']].copy()
            tracks_df = df_pandas.drop(columns=['hit_ids'])
            return tracks_df, hits_df
        return df_pandas, None
    
    # Check if the column dtype is a List type
    if df[non_event_cols[0]].dtype != pl.List:
        # Data is already flat
        df_pandas = df.to_pandas()
        if 'hit_ids' in df_pandas.columns:
            hits_df = df_pandas[['event_id', 'track_id', 'hit_ids']].copy()
            tracks_df = df_pandas.drop(columns=['hit_ids'])
            return tracks_df, hits_df
        return df_pandas, None
    
    # Handle hit_ids separately (nested lists that should be preserved)
    has_hit_ids = 'hit_ids' in df.columns
    
    # Separate hit_ids from other columns
    track_cols = [c for c in non_event_cols if c != 'hit_ids']
    
    if track_cols:
        # Explode track data
        df_tracks = df.select(['event_id'] + track_cols).explode(track_cols)
        tracks_df = df_tracks.to_pandas()
    else:
        tracks_df = pd.DataFrame()
    
    # Handle hit_ids separately if present
    hits_df = None
    if has_hit_ids and 'track_id' in tracks_df.columns:
        # Explode hit_ids but keep inner lists
        df_hits = df.select(['event_id', 'hit_ids']).explode('hit_ids')
        hits_df = df_hits.to_pandas()
        # Add track_id from tracks_df
        hits_df['track_id'] = tracks_df['track_id'].values
    
    return tracks_df, hits_df


def load_all_calohits_parquet(parquet_path, event_id=None):
    """
    Load calorimeter hits data from Parquet file using Polars.
    
    Calorimeter data has nested contribution lists (particle IDs, energies, times)
    that are kept as lists in the output, representing multiple particle contributions
    to each cell.
    
    Args:
        parquet_path: Path to Parquet file
        event_id: Optional specific event ID to load. If None, loads all events.
    
    Returns:
        DataFrame with calorimeter hits (flat format with one row per cell, 
        with nested contribution lists preserved)
    """
    # Read parquet file with Polars
    df = pl.read_parquet(parquet_path)
    
    if df.is_empty():
        return pd.DataFrame()
    
    if event_id is not None:
        df = df.filter(pl.col('event_id') == event_id)
        if df.is_empty():
            return pd.DataFrame()
    
    # Check if data needs exploding
    non_event_cols = [c for c in df.columns if c != 'event_id']
    if not non_event_cols:
        return df.to_pandas()
    
    # Identify contribution columns (nested lists that should be preserved)
    contrib_cols = [c for c in df.columns if c.startswith('contrib_')]
    
    # Get first non-contribution column to check if data needs exploding
    non_contrib_cols = [c for c in non_event_cols if c not in contrib_cols]
    if not non_contrib_cols:
        return df.to_pandas()
    
    # Check if the column dtype is a List type
    if df[non_contrib_cols[0]].dtype != pl.List:
        # Data is already flat
        return df.to_pandas()
    
    # Explode scalar columns but keep contribution columns as nested lists
    df_exploded = df.explode(non_contrib_cols)
    
    # Convert to pandas
    return df_exploded.to_pandas()