"""Graph_RAG — document ingestion pipeline.

Upload a document -> detect its format -> parse it with Docling -> chunk it with
LangChain -> embed the chunks -> store the vectors in Postgres/pgvector.

Package layout, and why it is split this way:

    config/     settings + logging. Imported by everything, imports nothing of ours.
    storage/    content-addressed artifact storage on local disk.
    db/         SQLAlchemy models, migrations, and the pgvector seam.
    parsing/    format detection + Docling. Owns the docling/torch dependency.
    indexing/   chunking + embeddings. Owns the langchain/sentence-transformers
                dependency. Talks to parsing/ only through ParsedDocument.
    worker/     the in-process job queue and its runner.
    api/        FastAPI surface. Reaches the worker only via worker.jobqueue.enqueue_job.

parsing/ and indexing/ are separate packages rather than one `pipeline/` because
they have disjoint dependency sets and disjoint test tiers; the only type crossing
between them is parsing.models.ParsedDocument.
"""

__version__ = "0.1.0"
