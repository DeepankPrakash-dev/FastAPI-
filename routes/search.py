from fastapi import APIRouter
from models import embedder, docs_collection

router = APIRouter()


@router.post("/search")
async def search_documents(query: str):
    """Search all stored documents by meaning."""
    query_embedding = embedder.encode(query)

    results = docs_collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    if not results["documents"] or not results["documents"][0]:
        return {"results": [], "message": "No documents found"}

    found = []
    for doc, distance in zip(results["documents"][0], results["distances"][0]):
        similarity = round(1 - distance / 2, 2)
        found.append({"text": doc[:200] + "...", "match_score": similarity})

    return {"query": query, "results": found}
