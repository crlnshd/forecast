from typing import Optional
import sqlite3
import pandas as pd
from .config import DB_PATH

def get_connection():
    return sqlite3.connect(str(DB_PATH))


def ensure_example_db():
    from .init_db import create_example_db

    needs_create = False

    if not DB_PATH.exists():
        needs_create = True
    else:
        try:
            with get_connection() as conn:
                conn.execute("SELECT 1 FROM historical_data LIMIT 1")
        except Exception:
            needs_create = True

    if needs_create:
        create_example_db()


def load_historical_data() -> Optional[pd.DataFrame]:
    if not DB_PATH.exists():
        return None

    with get_connection() as conn:
        try:
            df = pd.read_sql(
                "SELECT * FROM historical_data",
                conn,
                parse_dates=["Date"],
            )
        except Exception:
            return None

    return df


def load_results() -> Optional[pd.DataFrame]:
    if not DB_PATH.exists():
        return None


    with get_connection() as conn:
        try:
            df = pd.read_sql(
                "SELECT Date, actual, forecast, lower_ci, upper_ci FROM results ORDER BY Date",
                conn,
                parse_dates=["Date"],
            )
        except Exception:
            return None

    return df


def save_results(forecast_df: pd.DataFrame, model_id: int = 1, reset: bool = True):
    if not DB_PATH.exists():
        from .init_db import create_example_db
        create_example_db()

    with get_connection() as conn:
        cur = conn.cursor()

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER,
                Date TEXT,
                actual REAL,
                forecast REAL,
                lower_ci REAL,
                upper_ci REAL
            )
            """
        )

        if reset:
            cur.execute("DELETE FROM results")

        for idx, row in forecast_df.iterrows():
            cur.execute(
                """
                INSERT INTO results (model_id, Date, actual, forecast, lower_ci, upper_ci)
                VALUES (?,?,?,?,?,?)
                """,
                (
                    model_id,
                    idx.strftime("%Y-%m-%d"),
                    float(row.get("actual", float("nan"))),
                    float(row["forecast"]),
                    float(row.get("lower_ci", float("nan"))),
                    float(row.get("upper_ci", float("nan"))),
                ),
            )

        conn.commit()
