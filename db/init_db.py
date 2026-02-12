import sqlite3

from .config import DB_PATH
from .sample_data import build_example_dataframe
from .models import init_db as init_orm_db


def create_example_db():
    init_orm_db()

    df_processed = build_example_dataframe()

    conn = sqlite3.connect(str(DB_PATH))

    df_processed.reset_index().to_sql("historical_data", conn, if_exists="replace", index=False)

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_name TEXT,
            config_json TEXT,
            created_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id INTEGER,
            aic REAL, bic REAL,
            metrics_json TEXT,
            created_at TEXT
        )
        """
    )
    conn.execute(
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

    conn.commit()
    conn.close()
    print("DB created/updated:", DB_PATH.absolute())
