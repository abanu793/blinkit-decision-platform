from .connection import get_connection


def log_prediction(model_version, probability, risk_label):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO ml_delay_predictions
            (model_version, prediction_probability, risk_label)
            VALUES (%s, %s, %s)
            """,
            (model_version, float(probability), risk_label),
        )
        conn.commit()
    except Exception as e:
        print(f"Prediction logging failed: {e}")
    finally:
        cursor.close()
        conn.close()
