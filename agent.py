"""Point 4 : pipeline RAG simple.  Point 6 : agent LangChain (recherche, photo, MCP historique/ticket)."""
import asyncio
import sys
from pathlib import Path

import ollama
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import VectorStoreQuery
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from ingestion import MEDIA_DIR, VISION_MODEL, clip_image_embedding, clip_text_embedding, store

# LLM local servi par Ollama. Version "instruct" de Qwen3 : répond directement, sans phase de réflexion.
llm = ChatOllama(model="qwen3:4b-instruct", temperature=0)

text_retriever = VectorStoreIndex.from_vector_store(store("text_chunks", 1024)).as_retriever(similarity_top_k=5)
image_store = store("image_clip", 512)

SYSTEM = """Tu es un assistant qui répond à des questions sur des documents techniques.
Réponds uniquement à partir du contexte fourni et cite les pages sous la forme (p. N).
Si la question contient « Photo jointe », sa description est aussi une source valide : cite-la comme (photo).
Si la réponse n'est pas dans le contexte, réponds : "Je ne sais pas, l'information n'est pas dans le document."
Réponds en français."""


def _format(nodes) -> tuple[str, list[dict]]:
    """Transforme les nœuds retrouvés en (contexte texte pour le LLM, sources pour l'interface)."""
    context = "\n\n".join(f"[page {n.metadata['page']} | {n.metadata['type']}]\n{n.get_content()}" for n in nodes)
    sources = [{"page": n.metadata["page"], "type": n.metadata["type"],
                "image_path": n.metadata.get("image_path"), "text": n.get_content()} for n in nodes]
    return context, sources


# ---------- Photos envoyées par l'utilisateur ----------
PHOTO_DIR = MEDIA_DIR / "uploads"
SIMILARITY_MIN = 0.80  # similarité cosinus minimale CLIP pour afficher une figure "proche"
PHOTO_PROMPT = ("Décris cette image en détail. Recopie fidèlement tous les textes, formules, codes et valeurs lisibles. "
                "Si c'est un équipement ou un panneau : voyants (couleur, allumé ou éteint), écrans, défauts visibles. "
                "N'invente rien : ne décris que ce qui est visible. Réponds en français.")


def with_photo(question: str, photo_path: str) -> tuple[str, list[dict]]:
    """Décrit la photo (modèle de vision) et cherche les figures du document les plus proches (CLIP)."""
    reply = ollama.chat(model=VISION_MODEL, options={"num_predict": 800},
                        messages=[{"role": "user", "content": PHOTO_PROMPT, "images": [photo_path]}])
    description = reply["message"]["content"]
    result = image_store.query(VectorStoreQuery(query_embedding=clip_image_embedding(photo_path), similarity_top_k=2))
    close = [n for n, s in zip(result.nodes, result.similarities or []) if s >= SIMILARITY_MIN]
    figures = _format(close)[1]
    for f in figures:
        f["type"] = "image proche de ta photo"
    figures.insert(0, {"page": "-", "type": "description de la photo", "image_path": None, "text": description})
    enriched = f"[Photo jointe par l'utilisateur, description automatique : {description}]\n\n{question}"
    return enriched, figures


# ---------- Point 4 : RAG simple (recherche -> prompt -> LLM) ----------
def rag(question: str) -> tuple[str, list[dict]]:
    context, sources = _format(text_retriever.retrieve(question))
    prompt = f"{SYSTEM}\n\n<context>\n{context}\n</context>\n\n<question>\n{question}\n</question>"
    return llm.invoke(prompt).content, sources


# ---------- Point 6 : outils de recherche ----------
@tool(response_format="content_and_artifact")
def search_text(query: str):
    """Recherche dans le document les passages de texte, les tableaux et les descriptions de figures
    pertinents pour la requête. À utiliser pour toute question sur le contenu du document."""
    return _format(text_retriever.retrieve(query))


@tool(response_format="content_and_artifact")
def search_images(query: str):
    """Recherche les figures du document qui correspondent visuellement à la requête (CLIP).
    À utiliser quand on demande une figure, un schéma, une image ou une illustration.
    La requête doit être rédigée en anglais (CLIP ne comprend que l'anglais)."""
    result = image_store.query(VectorStoreQuery(query_embedding=clip_text_embedding(query), similarity_top_k=2))
    return _format(result.nodes)


# ---------- Outils MCP (historique + brouillon de ticket) ----------
SERVER = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).with_name("mcp_server.py"))])


def _mcp(tool_name: str, args: dict) -> str:
    """Appelle un outil du serveur MCP (démarré en sous-processus, protocole stdio)."""
    async def run():
        async with stdio_client(SERVER) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, args)
                return "\n".join(c.text for c in result.content if hasattr(c, "text"))
    return asyncio.run(run())


@tool
def get_intervention_history(equipment: str, limit: int = 5) -> str:
    """Historique des dernières interventions d'un équipement (nom complet ou partiel).
    À utiliser pour savoir si un problème est déjà survenu ou a déjà été traité."""
    return _mcp("get_intervention_history", {"equipment": equipment, "limit": limit})


@tool
def prepare_ticket(equipment: str, title: str, description: str, priority: str = "normale") -> str:
    """Prépare un brouillon de ticket de maintenance (priorité : basse, normale, haute, critique).
    Le ticket n'est PAS créé : il attend la validation d'un humain."""
    return _mcp("prepare_ticket", {"equipment": equipment, "title": title,
                                    "description": description, "priority": priority})


AGENT_PROMPT = """Tu es MaintiDoc, assistant pour techniciens de maintenance. Tu ne pilotes aucun équipement.
Tu ne connais pas les documents : pour chaque nouvelle question, appelle d'abord un outil de recherche,
même si la conversation contient déjà des résultats (ils concernaient d'autres questions).
- search_text : contenu des documents (texte, chiffres, tableaux, descriptions de figures).
- search_images : quand on demande une figure, un schéma ou une image (requête en anglais).
- get_intervention_history : interventions passées d'un équipement, si un équipement est mentionné.
- prepare_ticket : seulement si l'utilisateur le demande ou si un problème à traiter est confirmé.
  Tu ne peux pas créer de ticket : dis toujours que le brouillon attend la validation d'un humain.
Si le message contient « Photo jointe », sa description est une source valide : réponds à partir d'elle (cite-la comme (photo)),
et complète avec les outils de recherche si la question concerne aussi les documents.
Réponds uniquement à partir de la photo jointe et des résultats des outils, en citant les pages sous la forme (p. N).
Si ni la photo ni les résultats ne contiennent la réponse, réponds : "Je ne sais pas, l'information n'est pas dans le document."
Réponds en français."""


@wrap_model_call
def search_first(request, handler):
    """Garde-fou (middleware) : au début de chaque tour, le modèle doit appeler un outil avant de répondre."""
    response = handler(request)
    turn_start = isinstance(request.messages[-1], HumanMessage)
    if turn_start and not response.result[-1].tool_calls:
        reminder = HumanMessage("Appelle d'abord un outil de recherche avant de répondre.")
        response = handler(request.override(messages=[*request.messages, reminder]))
    return response


agent = create_agent(model=llm, tools=[search_text, search_images, get_intervention_history, prepare_ticket],
                     system_prompt=AGENT_PROMPT, middleware=[search_first], checkpointer=InMemorySaver())


def ask(question: str, thread_id: str = "default") -> tuple[str, list[dict]]:
    result = agent.invoke({"messages": [HumanMessage(question)]}, config={"configurable": {"thread_id": thread_id}})
    messages = result["messages"]
    last_question = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    sources = [s for m in messages[last_question:] if isinstance(m, ToolMessage) for s in (m.artifact or [])]
    return messages[-1].content, sources


if __name__ == "__main__":
    while (q := input("Question (vide pour quitter) : ")):
        answer, sources = ask(q)
        print(answer, "\nSources :", sorted({(s["page"], s["type"]) for s in sources}), "\n")