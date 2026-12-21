
import sqlite3

DATABASE_PATH = "database/voexplain.db"
PARTICIPANT_CODE = "VOX_END_TO_END_001"

connection = sqlite3.connect(DATABASE_PATH)
connection.row_factory = sqlite3.Row
cursor = connection.cursor()

print("\nVOXEXPLAIN DATABASE VERIFICATION")
print("--------------------------------")

# 1. Find participant
cursor.execute(
    """
    SELECT *
    FROM Participant
    WHERE participant_code = ?
    """,
    (PARTICIPANT_CODE,)
)

participant = cursor.fetchone()

if participant is None:
    print("Participant not found.")
    connection.close()
    raise SystemExit

participant_id = participant["participant_id"]

print("\n1. PARTICIPANT")
print(dict(participant))

# 2. Find transcripts
print("\n2. SPEECH TRANSCRIPTS")

cursor.execute(
    """
    SELECT *
    FROM SpeechTranscript
    WHERE participant_id = ?
    """,
    (participant_id,)
)

transcripts = cursor.fetchall()

for row in transcripts:
    print(dict(row))

if not transcripts:
    print("No transcript records found.")

# 3. Find predictions
print("\n3. MODEL PREDICTIONS")

cursor.execute(
    """
    SELECT *
    FROM ModelPrediction
    WHERE participant_id = ?
    """,
    (participant_id,)
)

predictions = cursor.fetchall()

for row in predictions:
    print(dict(row))

if not predictions:
    print("No prediction records found.")

# 4. Find explanations linked to predictions
print("\n4. EVALUATION EXPLANATIONS")

cursor.execute(
    """
    SELECT e.*
    FROM EvaluationExplanation e
    INNER JOIN ModelPrediction p
        ON e.prediction_id = p.prediction_id
    WHERE p.participant_id = ?
    """,
    (participant_id,)
)

explanations = cursor.fetchall()

for row in explanations:
    print(dict(row))

if not explanations:
    print("No explanation records found.")

connection.close()

print("\nVerification completed.")
