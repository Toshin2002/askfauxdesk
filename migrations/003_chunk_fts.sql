-- 003_chunk_fts: full-text (keyword) search over chunk text, for hybrid retrieval.
-- `tsv` is a generated column: Postgres computes it from `text` (English stemming, stop
-- words removed) on every insert/update and fills it for existing rows right here, so no
-- re-index is needed. The GIN index makes `tsv @@ query` fast.

ALTER TABLE chunks
    ADD COLUMN tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv);
