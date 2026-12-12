"""Historique des interventions et tickets (PostgreSQL, même base que les vecteurs)."""
from contextlib import contextmanager

import psycopg2
import psycopg2.extras

DB = dict(host="localhost", port=5432, user="postgres", password="postgres", dbname="maintidoc")
PRIORITIES = {"basse", "normale", "haute", "critique"}


@contextmanager
def _cursor(dict_rows: bool = False):
    """Ouvre une connexion, valide la transaction à la sortie, puis ferme tout."""
    conn = psycopg2.connect(**DB)
    try:
        with conn, conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor if dict_rows else None) as cur:
            yield cur
    finally:
        conn.close()


def _rows(sql: str, params=()) -> list[dict]:
    with _cursor(dict_rows=True) as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


def init() -> None:
    """Crée les tables et un jeu d'interventions de démonstration (une seule fois)."""
    with _cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS interventions (
                id SERIAL PRIMARY KEY, equipment TEXT, date DATE, technician TEXT, summary TEXT);
            CREATE TABLE IF NOT EXISTS tickets (
                id SERIAL PRIMARY KEY, equipment TEXT, title TEXT, description TEXT,
                priority TEXT, status TEXT DEFAULT 'brouillon', created_at TIMESTAMP DEFAULT now());""")
        cur.execute("SELECT count(*) FROM interventions")
        if cur.fetchone()[0] == 0:
            cur.executemany(
                "INSERT INTO interventions (equipment, date, technician, summary) VALUES (%s, %s, %s, %s)", [
                    ("Compresseur K-01", "2026-09-14", "M. Benali", "Remplacement du filtre à air, pression stable après intervention."),
                    ("Compresseur K-01", "2026-11-02", "S. Idrissi", "Voyant orange intermittent : température d'huile en limite haute, niveau d'huile complété."),
                    ("Convoyeur C-03", "2026-10-21", "M. Benali", "Courroie retendue, bruit anormal disparu."),
                    ("Presse hydraulique P-12", "2026-08-30", "A. Tazi", "Fuite au raccord du vérin, joint remplacé."),
                ])


def history(equipment: str, limit: int = 5) -> list[dict]:
    return _rows("SELECT date, technician, summary, equipment FROM interventions "
                 "WHERE equipment ILIKE %s ORDER BY date DESC LIMIT %s", (f"%{equipment}%", limit))


def create_draft(equipment: str, title: str, description: str, priority: str = "normale") -> int:
    priority = priority.lower() if priority.lower() in PRIORITIES else "normale"
    with _cursor() as cur:
        cur.execute("INSERT INTO tickets (equipment, title, description, priority) VALUES (%s, %s, %s, %s) RETURNING id",
                    (equipment, title, description, priority))
        return cur.fetchone()[0]


def list_tickets(status: str) -> list[dict]:
    return _rows("SELECT * FROM tickets WHERE status = %s ORDER BY id", (status,))


def set_status(ticket_id: int, status: str) -> None:
    """Appelé uniquement par l'interface, après le clic d'un humain."""
    with _cursor() as cur:
        cur.execute("UPDATE tickets SET status = %s WHERE id = %s AND status = 'brouillon'", (status, ticket_id))