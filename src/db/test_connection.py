from connection import get_connection

try:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT NOW()")
    print("Connection successful, server time:", cursor.fetchone()[0])
except Exception as e:
    print("Connection failed:", e)
finally:
    cursor.close()
    conn.close()
