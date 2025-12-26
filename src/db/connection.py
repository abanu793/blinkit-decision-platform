import mysql.connector


def get_connection():
    """Return a MySQL database connection"""
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="aira",
        database="blinkit_db",
    )
