

from database.database import get_connection


class DatabaseRepository:

    def add_participant(self, participant_code):

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT OR IGNORE INTO Participant (participant_code)
                VALUES (?)
                """,
                (participant_code,)
            )

            connection.commit()

            cursor.execute(
                """
                SELECT participant_id
                FROM Participant
                WHERE participant_code = ?
                """,
                (participant_code,)
            )

            result = cursor.fetchone()

            return result["participant_id"]

        finally:
            connection.close()

    def get_participant_id(self, participant_code):
        """
        Find an existing participant without creating a new record.
        Returns participant_id or None.
        """

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute(
                """
                SELECT participant_id
                FROM Participant
                WHERE participant_code = ?
                """,
                (participant_code,)
            )

            result = cursor.fetchone()

            if result is None:
                return None

            return result["participant_id"]

        finally:
            connection.close()

    def add_transcript(
        self,
        participant_id,
        transcript,
        transcript_source
    ):

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT INTO SpeechTranscript
                (participant_id, transcript, transcript_source)
                VALUES (?, ?, ?)
                """,
                (
                    participant_id,
                    transcript,
                    transcript_source
                )
            )

            connection.commit()

            return cursor.lastrowid

        finally:
            connection.close()

    def add_prediction(
        self,
        participant_id,
        model_name,
        predicted_class,
        prediction_score
    ):

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT INTO ModelPrediction
                (
                    participant_id,
                    model_name,
                    predicted_class,
                    prediction_score
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    participant_id,
                    model_name,
                    predicted_class,
                    prediction_score
                )
            )

            connection.commit()

            return cursor.lastrowid

        finally:
            connection.close()

    def add_explanation(
        self,
        prediction_id,
        explanation_type,
        explanation_data
    ):

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT INTO EvaluationExplanation
                (
                    prediction_id,
                    explanation_type,
                    explanation_data
                )
                VALUES (?, ?, ?)
                """,
                (
                    prediction_id,
                    explanation_type,
                    explanation_data
                )
            )

            connection.commit()

            return cursor.lastrowid

        finally:
            connection.close()

    def get_prediction_history(self, participant_id):

        connection = get_connection()

        try:
            cursor = connection.cursor()

            cursor.execute(
                """
                SELECT
                    prediction_id,
                    model_name,
                    predicted_class,
                    prediction_score,
                    created_at
                FROM ModelPrediction
                WHERE participant_id = ?
                ORDER BY created_at DESC
                """,
                (participant_id,)
            )

            return [
                dict(row)
                for row in cursor.fetchall()
            ]

        finally:
            connection.close()
