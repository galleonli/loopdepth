"""Read the numeric records with the CSV field conventions used by the clients."""
import csv
import json

import pyarrow.parquet as pq


def read(path):
    if path.suffix == ".csv" and path.exists():
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))
    rows = pq.ParquetFile(path.with_suffix(".parquet")).read().to_pylist()

    def field(value):
        if value is None:
            return ""
        if isinstance(value, (list, dict)):
            return json.dumps(value)
        return str(value)

    return [{key: field(value) for key, value in row.items()} for row in rows]
