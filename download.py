from pybaseball import statcast
if __name__ == "__main__":
    df = statcast(start_dt = "2026-06-01", end_dt = "2026-06-30")
    df.to_parquet("pitches.parquet")
    print(df.shape)