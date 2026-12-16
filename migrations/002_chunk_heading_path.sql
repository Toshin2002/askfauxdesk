-- 002_chunk_heading_path: store each chunk's heading path (e.g. {Refunds, Eligibility}),
-- so search results can show where in the document a chunk came from.
-- Rows indexed before this migration get an empty array until the next `make ingest`
-- (store.INDEX_FORMAT_VERSION was bumped, so every document is re-written then).

ALTER TABLE chunks ADD COLUMN heading_path text[] NOT NULL DEFAULT '{}';
