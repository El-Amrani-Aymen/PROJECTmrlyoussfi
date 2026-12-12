"""Serveur MCP de maintenance : consulter l'historique et préparer un brouillon de ticket.
Aucun outil ne permet de créer un ticket : la validation est réservée à l'humain."""
import json

from mcp.server.fastmcp import FastMCP

import maintenance_db as db

mcp = FastMCP("maintenance")
db.init()  # pas de print : le transport stdio utilise stdout pour le protocole


@mcp.tool()
def get_intervention_history(equipment: str, limit: int = 5) -> str:
    """Retourne les dernières interventions d'un équipement (nom complet ou partiel, ex: 'Compresseur K-01')."""
    return json.dumps(db.history(equipment, limit), ensure_ascii=False, default=str)


@mcp.tool()
def prepare_ticket(equipment: str, title: str, description: str, priority: str = "normale") -> str:
    """Prépare un BROUILLON de ticket de maintenance (priorité : basse, normale, haute, critique).
    Le ticket n'est pas créé : un humain doit le valider dans l'interface."""
    ticket_id = db.create_draft(equipment, title, description, priority)
    return f"Brouillon #{ticket_id} enregistré, en attente de validation humaine."


if __name__ == "__main__":
    mcp.run()