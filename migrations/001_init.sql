-- 001_init: documents and their chunks, with vector + access-control indexes.
-- Applied by `askfauxdesk migrate`, which runs this whole file in one transaction.

CREATE EXTENSION IF NOT EXISTS vector;

-- One row per corpus file. content_hash lets indexing skip unchanged documents.
CREATE TABLE documents (
    doc_id       text PRIMARY KEY,                    -- D01..D17, from metadata.json
    title        text NOT NULL,
    path         text NOT NULL UNIQUE,                -- source path of the file
    content_hash text NOT NULL,
    metadata     jsonb NOT NULL DEFAULT '{}'::jsonb   -- department, version, supersedes, ...
);

-- One row per chunk. Deleting a document deletes its chunks (ON DELETE CASCADE).
CREATE TABLE chunks (
    chunk_id       text PRIMARY KEY,
    doc_id         text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    text           text NOT NULL,
    embedding      vector(384) NOT NULL,              -- 384 = BAAI/bge-small-en-v1.5
    allowed_roles  text[] NOT NULL DEFAULT '{}',      -- empty = visible to nobody (fail closed)
    status         text,                              -- current / superseded / ...
    effective_date date
);

-- Approximate nearest-neighbour search on cosine distance (the <=> operator).
CREATE INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);

-- Fast "does this chunk allow any of my roles?" checks (allowed_roles && ARRAY[...]).
CREATE INDEX chunks_allowed_roles_gin ON chunks USING gin (allowed_roles);

-- Fast "all chunks of document X" lookups, used when re-indexing or deleting a document.
CREATE INDEX chunks_doc_id_idx ON chunks (doc_id);
