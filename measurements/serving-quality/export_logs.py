"""Pair native service telemetry with CSV and Parquet after the services exit."""
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent

def run():
    for file in HERE.glob("part*/**/jit.jsonl"):
        events=[json.loads(line) for line in file.open() if line.strip()]
        schema=pa.schema([("start_ns",pa.int64()),("end_ns",pa.int64()),("main",pa.bool_()),("kernel",pa.string())])
        table=pa.Table.from_pylist(events,schema=schema)
        pq.write_table(table,file.with_suffix(".parquet"),compression="zstd")
        pc.write_csv(table,file.with_suffix(".csv"))
    for file in HERE.glob("part*/**/*.csv"):
        if file.stat().st_size>=50_000_000:
            raise ValueError(f"Raw file needs splitting: {file}")
        peer=file.with_suffix(".parquet")
        if not peer.exists():
            if file.name not in ("device-during-repeat.csv","pool-events.csv","steps.csv") and not file.name.startswith("device-r"):
                raise ValueError(f"Missing output pair: {file}")
            pq.write_table(pc.read_csv(file),peer,compression="zstd")
    for file in HERE.glob("part*/**/*.parquet"):
        if not file.with_suffix(".csv").exists():
            raise ValueError(f"Missing CSV: {file}")

if __name__=="__main__":run()
