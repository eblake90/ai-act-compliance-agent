"""Find the chunks of the Act closest in meaning to a question, through the vector index."""

from functools import cache

from chromadb.api.models.Collection import Collection
from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import BaseNode, QueryBundle
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters
from llama_index.vector_stores.chroma import ChromaVectorStore

from ai_act_copilot.ingestion.index import embedding_model, open_collection

# bge models are trained to match a short question, written with this instruction in front,
# to the longer passage that answers it; the chunks themselves are embedded without it.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def vector_index(collection: Collection, embed_model: BaseEmbedding) -> VectorStoreIndex:
    """Wrap a ChromaDB collection as a LlamaIndex index, ready to search.

    Input: the collection that holds the chunks and the model that embedded them.
    Output: an index over the stored vectors; nothing is embedded again.
    Why: LlamaIndex then handles the question's embedding and the metadata filters.
    """
    return VectorStoreIndex.from_vector_store(
        ChromaVectorStore(chroma_collection=collection), embed_model=embed_model
    )


@cache
def default_index() -> VectorStoreIndex:
    """Open the index on disk once per process.

    Input: none.
    Output: the index over data/index with the configured embedding model.
    Why: loading the model takes about a second, too slow to repeat for every question.
    """
    return vector_index(open_collection(), embedding_model())


def meaning_search(
    question: str, index: VectorStoreIndex, wanted: dict[str, str], k: int
) -> list[BaseNode]:
    """Find the chunks whose embeddings lie closest to the question's, within the filters.

    Input: the question, the index to search, the filters as {metadata key: exact value} and
    how many chunks to return.
    Output: up to k nodes, closest first.
    Why: it compares meaning, not words, so it finds a provision asked about in other words;
    LlamaIndex embeds the question and applies the filters inside ChromaDB.
    """
    filters = [MetadataFilter(key=key, value=value) for key, value in wanted.items()]
    retriever = index.as_retriever(
        similarity_top_k=k, filters=MetadataFilters(filters=filters) if filters else None
    )
    query = QueryBundle(question, custom_embedding_strs=[QUERY_INSTRUCTION + question])
    return [found.node for found in retriever.retrieve(query)]
