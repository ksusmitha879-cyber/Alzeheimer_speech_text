
import sqlite3
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database storage location
DATABASE_DIR = BASE_DIR / "database"
DATABASE_DIR.mkdir(exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "voexplain.db"


def get_connection():
    """Create and return a database connection."""

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database():
    """Create all required database tables."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # Participant table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS Participant (
                participant_id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_code TEXT UNIQUE,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Speech transcript table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS SpeechTranscript (
                transcript_id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id INTEGER NOT NULL,
                transcript TEXT NOT NULL,
                transcript_source TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (participant_id)
                    REFERENCES Participant(participant_id)
            )
        """)

        # Model prediction table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ModelPrediction (
                prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                participant_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                prediction_score REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (participant_id)
                    REFERENCES Participant(participant_id)
            )
        """)

        # Explainability table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS EvaluationExplanation (
                explanation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER NOT NULL,
                explanation_type TEXT NOT NULL,
                explanation_data TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (prediction_id)
                    REFERENCES ModelPrediction(prediction_id)
            )
        """)

        connection.commit()

        print("VoxExplain database initialized successfully.")

    except sqlite3.Error as error:
        connection.rollback()
        raise RuntimeError(
            f"Database initialization failed: {error}"
        ) from error

    finally:
        connection.close()


if __name__ == "__main__":
    initialize_database()
