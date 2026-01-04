import os

import pymupdf

from pinecone import Pinecone, ServerlessSpec

from google import genai
from google.genai import types

from dotenv import load_dotenv

load_dotenv()

gemini_key = os.getenv("GEMINI_KEY")
pinecone_key = os.getenv("PINECONE_KEY")

pinecone_index_name = os.getenv("PINECONE_INDEX_NAME")  # storage name
pinecone_index_namespace = os.getenv("PINECONE_INDEX_NAMESPACE")

pc = Pinecone(api_key=pinecone_key)


def try_create_vector_index():
    # ref: https://docs.pinecone.io/guides/index-data/create-an-index
    if not pc.has_index(pinecone_index_name):
        pc.create_index(
            name=pinecone_index_name,
            vector_type="dense",
            dimension=3072,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )


def get_document_paths(directory: str) -> list[str]:
    return [
        f"{directory}/{doc}" for doc in os.listdir(directory) if doc.endswith(".pdf")
    ]


def process_documents(doc_paths: list[str]) -> dict:
    for path in doc_paths:
        process_document(path)


def process_document(doc_path: str):
    # ref: https://pymupdf.readthedocs.io/en/latest/the-basics.html
    doc_name = os.path.basename(doc_path).split(".")[0]
    document = pymupdf.open(doc_path)  # open a document

    for page_number, page in enumerate(document, start=1):
        # ref: https://pymupdf.readthedocs.io/en/latest/app1.html

        ## 1. extract text from pdf
        # pdf's block model: (x0, y0, x1, y1, "lines in block", block_no, block_type)
        # block_type: 0 (text) / 1 (image)
        page_width = page.rect.width
        page_height = page.rect.height
        blocks = page.get_text("blocks")

        page_chunks = []

        for block in blocks:
            if (
                len(block[4]) > 10
            ):  # skip page number or a word (focus on phrase & paragraph)
                page_chunks.append(
                    {
                        "text": block[4],
                        "file": os.path.basename(doc_path),
                        "page": page_number,
                        "chunk_id": block[5],
                        "x1": block[0] / page_width,  # use relative position (0..1)
                        "y1": block[1] / page_height,  # use relative position (0..1)
                        "x2": block[2] / page_width,  # use relative position (0..1)
                        "y2": block[3] / page_height,  # use relative position (0..1)
                    }
                )

        ## 2. Embedding page chunks
        # note: due to embedding model limitation (100 items per batch)
        if page_chunks:
            # Embbeding process use only chunk's text
            page_vectors = embedding_chunks_text(
                [chunk["text"] for chunk in page_chunks]
            )

        ## 3. Store page vector
        upsert_chunks_n_vectors(
            doc_name=doc_name,
            chunks=page_chunks,
            vectors=page_vectors,
        )

        print(f"Page {page_number}: Done")


def embedding_chunks_text(chunks_text: list) -> list[float]:
    # ref: https://ai.google.dev/gemini-api/docs/embeddings
    client = genai.Client(api_key=gemini_key)

    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunks_text,
        config=types.EmbedContentConfig(output_dimensionality=3072),
    )

    # Return embedding vectors
    vectors = [embeddings.values for embeddings in result.embeddings]
    return vectors


def upsert_chunks_n_vectors(doc_name: str, chunks: list, vectors: list):
    # ref: https://docs.pinecone.io/guides/index-data/upsert-data#upsert-vectors
    index = pc.Index(pinecone_index_name)

    for i in range(len(chunks)):
        chunk = chunks[i]
        vector = vectors[i]

        index.upsert(
            namespace=pinecone_index_namespace,
            vectors=[
                {
                    "id": f"{doc_name}#{chunk['page']}#{chunk['chunk_id']}",
                    "values": vector,
                    "metadata": chunk,
                }
            ],
        )


def query_pdf(document_name, query_text, top_k=3):
    # ref: https://docs.pinecone.io/guides/search/semantic-search#search-with-a-dense-vector
    vectors = embedding_chunks_text([query_text])[0]  # use first and only result

    index = pc.Index(pinecone_index_name)

    results = index.query(
        namespace=pinecone_index_namespace,
        vector=[vectors],
        top_k=top_k,
        filter={"file": {"$eq": document_name}},
        include_metadata=True,
        include_values=False,
    )

    return results["matches"]


if __name__ == "__main__":
    ## Create vector storage
    try_create_vector_index()

    ## Process documents (extract, embedding, upsert)
    doc_paths = get_document_paths("documents")
    process_documents(doc_paths)

    ## Test query
    # results = query_pdf("sample.pdf", "how many page does sample.pdf has")
    # print(results)
