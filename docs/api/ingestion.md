# Document ingestion API

Documents, chunks and collections. Code: `app/routers/documents.py`, `app/routers/chunks.py`,
`app/routers/collections.py`; business logic in `app/ingest/`. There is no authentication. Error responses have the
form `{"detail": "..."}` (for validation errors, FastAPI's 422 body: `{"detail": [{loc, msg, type}]}`). The `detail`, `error` and `stage_detail` texts are in English.

Contents: [Document object](#document-object) · [Listing](#listing-and-filtering) · [Upload](#upload) ·
[URL](#importing-from-a-url) · [Text](#pasted-text) · [Duplicate detection](#duplicate-detection) ·
[Chunking settings](#chunking-settings) · [Re-indexing](#re-indexing) ·
[Progress](#progress-and-retry) · [Single document](#single-document) · [Chunks](#chunks) ·
[Collections](#collections) · [Python helpers](#python-helpers-for-other-modules)

## Document object

Every endpoint that returns a document gives the same object. The first nine fields have been the same since wave 0; the rest were added with wave 1.

```json
{
  "id": "cdfacf15-5b3e-4146-8d60-56a485456f2c",
  "filename": "izin-politikasi.md",
  "size_bytes": 1935,
  "status": "ready",
  "error": null,
  "page_count": 1,
  "chunk_count": 6,
  "used_ocr": false,
  "created_at": "2026-12-26T08:41:40.139630+00:00",

  "stage": "done",
  "progress": 100,
  "stage_detail": null,
  "file_type": "md",
  "source_type": "file",
  "source_url": null,
  "content_hash": "e3ce95e3258a97f37f671f33929bfbc1b54af4303946a5be7a7524a5f78d545b",
  "collection_id": "00000000-0000-0000-0000-000000000001",
  "collection_name": "Default",
  "tags": ["İK", "politika"],
  "metadata": {"yazar": "Ayşe Kara", "yıl": 2026},
  "chunking": {"strategy": "markdown", "size": 1200, "overlap": 200, "contextual": false, "semantic_threshold": null},
  "char_count": 1727,
  "token_estimate": 432,
  "reindex_error": null,
  "processed_at": "2026-12-26T08:42:00.104247+00:00",
  "updated_at": "2026-12-26T08:42:00.104247+00:00"
}
```

| Field | Meaning |
|---|---|
| `status` | `processing`, `ready`, `failed` (the same three values as in wave 0) |
| `error` | the error text in the `failed` status |
| `page_count` | number of pages / slides / worksheets / EPUB chapters; 1 for types that have no notion of a page |
| `stage` | `queued`, `extracting`, `ocr`, `chunking`, `embedding`, `writing`, `done`, `failed` |
| `progress` | 0–100; does not go backwards during one processing pass |
| `stage_detail` | detail of the stage, text ready to be displayed: `OCR: page 2/3`, `Page 14/120`, `32/87 chunks`, `48/210 sentences`; otherwise `null` |
| `file_type` | the extension of the stored file, without the dot: `pdf`, `docx`, `html`, `pptx`, `xlsx`, `csv`, `epub`, `eml`, `md`, `txt`, `png`... |
| `source_type` | `file` (upload), `url` (from a URL), `text` (pasted text) |
| `source_url` | for the `url` source, the final address after redirects |
| `content_hash` | SHA-256 hash of the file content (duplicate detection) |
| `chunking` | the settings the document's current chunks were produced with; `null` for documents processed in wave 0 (the `.env` values of that time: recursive, 1200/200) |
| `char_count`, `token_estimate` | the character count and approximate token count of the extracted text (characters / 4, rounded up). `null` for wave 0 documents until the text is requested for the first time |
| `reindex_error` | the reason if the last re-index failed. In that case the document **stays `ready` and remains searchable with its old chunks** |
| `processed_at` | the time of the last successful processing |

The object in the response of the upload endpoints (`POST /api/documents`, `/url`, `/text`) has two more fields:
`duplicate` (if `true`, no new document was created and the existing one was returned) and `duplicate_of` (the ID of that document, or `null`).

## Listing and filtering

### `GET /api/documents`

A call without parameters is the same as in wave 0: a **flat list** of all documents, newest first.

| Query parameter | Meaning |
|---|---|
| `tag` | tag; repeatable (`?tag=a&tag=b`: those carrying both). Case-insensitive |
| `collection_id` | collection |
| `type` | file type (`pdf`, `html`...); repeatable (any of them) |
| `status` | `processing`, `ready`, `failed` |
| `source_type` | `file`, `url`, `text` |
| `q` | text contained in the document name (case-insensitive) |
| `sort` | `created_at` (default), `updated_at`, `filename`, `size_bytes`, `chunk_count`, `page_count`, `status` |
| `order` | `desc` (default), `asc` |
| `limit`, `offset` | pagination; `limit` 1–500 |

The shape of the response depends on the `limit` parameter:

- **Without** `limit`: `[document, document, ...]` (a list of document objects; the filters and sorting are still applied).
- **With** `limit`: `{"items": [document, ...], "total": 37, "limit": 20, "offset": 0}`; `total` is the total number matching the filters.

```powershell
Invoke-RestMethod "http://localhost:8000/api/documents?tag=politika&type=md&status=ready&sort=filename&order=asc&limit=20"
```

Errors: invalid `sort`, `order`, `status`, `limit` → 422.

### `GET /api/documents/tags`

The tags in use, most used first: `[{"tag": "politika", "count": 4}, {"tag": "İK", "count": 2}]`.

### `GET /api/documents/options`

What is needed to build the upload form:

```json
{
  "extensions": [".bmp", ".csv", ".docx", ".eml", ".epub", ".htm", ".html", ".jpeg", ".jpg", ".markdown", ".md",
                 ".pdf", ".png", ".pptx", ".tif", ".tiff", ".tsv", ".txt", ".webp", ".xhtml", ".xlsx"],
  "strategies": ["recursive", "markdown", "sentence", "semantic"],
  "defaults": {"strategy": "recursive", "size": 1200, "overlap": 200, "contextual": false, "semantic_threshold": null},
  "limits": {"chunk_size_min": 100, "chunk_size_max": 8000, "max_upload_mb": 50, "url_max_mb": 10,
             "url_timeout_seconds": 20.0, "max_text_chars": 5000000, "ingest_concurrency": 2},
  "stages": ["queued", "extracting", "ocr", "chunking", "embedding", "writing", "done", "failed"],
  "default_collection_id": "00000000-0000-0000-0000-000000000001"
}
```

## Upload

### `POST /api/documents` (multipart/form-data)

| Form field | Required | Meaning |
|---|---|---|
| `files` | yes | one or more files |
| `on_duplicate` | | `return` (default) or `allow`; see [Duplicate detection](#duplicate-detection) |
| `collection_id` | | the default collection if not given |
| `tags` | | repeatable field; can also be comma-separated in a single field (`İK, politika`) |
| `metadata` | | JSON object text: `{"yazar": "Ayşe"}` |
| `strategy`, `chunk_size`, `chunk_overlap`, `contextual`, `semantic_threshold` | | see [Chunking settings](#chunking-settings) |

The form fields are applied to all files in the request. The response is **202** and a list of documents in file
order; processing runs in the background, and the `status` field is followed with `GET /api/documents/{id}`.

```powershell
curl.exe -s -F "files=@rapor.pdf" -F "files=@stok.xlsx" -F "tags=envanter" -F "strategy=markdown" http://localhost:8000/api/documents
```

```json
[{"id": "…", "filename": "rapor.pdf", "status": "processing", "stage": "queued", "progress": 0, "duplicate": false, "duplicate_of": null, "…": "…"}]
```

Supported types and how they are converted to text:

| Type | Page (`page`) | Text |
|---|---|---|
| PDF | page | text layer; OCR (`tur+eng`) for a page with fewer than 50 characters of text |
| DOCX | none | paragraphs and table rows (with ` \| `); heading styles are converted to `#` headings |
| PPTX | slide | `# <slide title>`, text boxes, tables, `Konuşmacı notu: …` (the speaker notes) |
| XLSX | worksheet | `# <sheet name>`, then each row as `Header: value; Header: value` (the first non-empty row is the header; a column without a header is named `Sütun N`, boolean cells are written as `Evet` / `Hayır`) |
| CSV, TSV | 1 | the same as XLSX; the delimiter (`,` `;` tab `\|`) and the encoding (UTF-8, Windows-1254) are detected automatically |
| HTML | none | main content (`<main>`, `<article>`…); navigation, footer, sidebar, cookie banner, scripts and styles are dropped; headings `#`, lists `-`, table rows ` \| ` |
| EPUB | chapter order | each chapter is a page; the table of contents (nav) document is skipped |
| EML | none | `# <subject>`, `Kimden:` / `Kime:` / `Bilgi:` / `Tarih:` lines (From / To / Cc / Date), body (plain text is preferred, otherwise the HTML body), `Ekler: name1, name2` (attachment names; attachment contents are not processed) |
| MD, TXT | none | as is |
| Images | none | OCR |

The markers the parsers write into the extracted text (`Konuşmacı notu:`, `Sütun N`, `Evet` / `Hayır`, `Kimden:` / `Kime:` / `Bilgi:` / `Tarih:`, `Ekler:`) are Turkish and are part of the stored text; they were not translated with the interface.

Errors:

| Code | Condition |
|---|---|
| 400 | unsupported extension; invalid `metadata` JSON; invalid tag/metadata; overlap exceeding half of the size |
| 404 | `collection_id` does not exist |
| 413 | the file exceeds the `MAX_UPLOAD_MB` (50) limit |
| 422 | wrong field type or range (e.g. `chunk_size=50`, `strategy=unknown`) |

If a file is rejected in a multi-file request, the files before it remain created (wave 0 behaviour).
A file whose content cannot be read is accepted with 202, then becomes `status: "failed"` and the reason is written to the `error` field.

### Tag and metadata rules

- Tag: at most 64 characters, at most 50 per document. Leading/trailing whitespace is trimmed; of tags that repeat
  with only a difference in case, the first one is kept (`["İK", "ik"]` → `["İK"]`).
- Metadata: a flat key-value object, at most 50 keys. A key is 1–64 characters; a value is a string (at most 2000
  characters), number, boolean or `null`. Nested objects and arrays are rejected (400).

## Importing from a URL

### `POST /api/documents/url` (JSON)

```json
{"url": "https://example.com/kilavuz", "filename": null, "tags": ["web"], "collection_id": null,
 "metadata": {}, "on_duplicate": "return", "strategy": "markdown"}
```

Only `url` is required; if `filename` is not given it is derived from the page title (`<title>`). The page is
downloaded during the request (an error is returned immediately), the main text is extracted, the downloaded file is stored and processing starts in the background.
The response is **202** and the document object (`source_type: "url"`, `source_url`: the final address).

Accepted content types: `text/html`, `application/xhtml+xml`, `text/plain`, `text/markdown`, `application/pdf`.
Limits: total time `URL_FETCH_TIMEOUT` (20 s), decompressed body `URL_MAX_MB` (10 MB), at most 5 redirects.

Internal network protection (SSRF): only `http`/`https`; a user name/password in the address is not accepted; the domain name is resolved and
if any of the resolved addresses is not public (`localhost`, `127.0.0.0/8`, `10/8`, `172.16/12`, `192.168/16`,
`169.254/16` including `169.254.169.254`, CGNAT, IPv6 local addresses, IPv4 embedded in IPv6) the request is rejected. The connection
is made to the checked IP, and every step of the redirects goes through the same check.

| Code | Condition | Example `detail` |
|---|---|---|
| 400 | blocked or invalid address (in the first address or in a redirect target) | `Requests to internal network addresses are not allowed.` · `Only http and https addresses are accepted.` |
| 404 | `collection_id` does not exist | |
| 413 | the page exceeds the size limit | `The page exceeds the 10 MB limit.` |
| 415 | content type not supported | `Unsupported content type: application/json (must be HTML, plain text, Markdown or PDF).` |
| 422 | no text on the page | `No text was found on the page (the content may be loaded with JavaScript).` |
| 502 | could not be downloaded (DNS, connection, 4xx/5xx, too many redirects) | `The page could not be downloaded: HTTP 404` |
| 504 | time limit exceeded | `The page could not be downloaded within the time limit.` |

JavaScript is not executed: no text comes out of pages that build their content in the browser.

## Pasted text

### `POST /api/documents/text` (JSON)

```json
{"text": "# Not\n\nToplantı perşembe günü.", "title": "Toplantı notu", "format": "markdown", "tags": ["not"]}
```

`text` is required (at most 5,000,000 characters). `format`: `text` (default, `.txt`) or `markdown` (`.md`).
If `title` is not given it is derived from the first line of the text. The other fields are the same as in the URL body. The response is **202** and the document
object (`source_type: "text"`). The text is stored as a file; it can be downloaded and re-indexed.
Errors: empty text 400/422, non-existent collection 404.

## Duplicate detection

On every upload (file, URL, text) the SHA-256 hash of the content is computed. If a document with the same hash exists in the `processing` or `ready`
status (regardless of its name and collection):

- `on_duplicate=return` (default): a new document is **not created**; the response returns the existing document with `duplicate: true`,
  `duplicate_of: <id>`. The code is still 202. The tags, collection and chunking settings in the request are **not applied** to the
  existing document.
- `on_duplicate=allow`: a new document is created (`duplicate: false`).

`failed` documents do not count as duplicates (the same file can be uploaded again). The hash of documents uploaded in wave 0 is filled in
at startup, so they are caught too.

## Chunking settings

The same fields are used on upload (form field or JSON) and on re-indexing:

| Field | Default | Meaning |
|---|---|---|
| `strategy` | `recursive` | see below |
| `chunk_size` | `CHUNK_SIZE` (1200) | maximum characters per chunk; 100–8000 |
| `chunk_overlap` | `CHUNK_OVERLAP` (200) | characters shared by neighbouring chunks; between 0 and `chunk_size / 2`. If only `chunk_size` is given, `min(default overlap, chunk_size / 4)` |
| `contextual` | `false` | contextual chunk: it is sent to the embedding with the lines `Belge: <document name>` and `Başlık: A > B` (the heading path) prepended to the chunk text; these two markers are Turkish. **The stored text (`content`) and keyword search do not change** |
| `semantic_threshold` | `null` | `semantic` only: a cosine similarity threshold between 0 and 1; if `null`, the bottom 30% of the document's own distribution |

| Strategy | How it splits | Overlap |
|---|---|---|
| `recursive` | fixed size; first at a paragraph boundary, then line, sentence, word | the last `overlap` characters, from a word boundary |
| `markdown` | every heading (`#`…`######`) starts a new chunk; a heading without a body is attached to the next section; a section that exceeds the size is split within itself with `recursive`. In text without headings it is the same as `recursive` | only inside the section being split |
| `sentence` | joins whole sentences until `chunk_size` is full. Turkish abbreviations (`Dr.`, `Prof.`, `bkz.`, `örn.`, `A.Ş.`, `T.C.`…), name initials and ordinal numbers (`3. madde`) are not counted as a sentence end | the last sentences whose total does not exceed `overlap` characters |
| `semantic` | converts the sentences to embeddings; splits where the similarity of the two sentences to the left and the two to the right of each boundary falls below the threshold, or at a heading; `chunk_size` is still the upper limit | none (`overlap` is ignored) |

In all strategies: chunks do not cross a page (slide, worksheet) boundary; every chunk is a contiguous
range of the extracted text and carries `heading_path`, `char_start`, `char_end`, `page`. Because in HTML, DOCX, PPTX, XLSX, EPUB and e-mail
the headings are written into the text with `#`, the `markdown` strategy and the heading path work for these types too.

`semantic` makes one embedding call per sentence: on long documents the processing time is several times that of
the other strategies (`stage_detail` in the `chunking` stage: `48/210 sentences`).

## Re-indexing

The document is processed again from its stored original file. The old chunks stay in place until the new ones are ready and are replaced in a single
database transaction: retrieval never sees empty or mixed chunks at any moment. The `id`
values of the new chunks are new (the old chunk IDs become invalid).

### `POST /api/documents/{id}/reindex` (JSON, body optional)

```json
{"strategy": "markdown", "chunk_size": 800, "chunk_overlap": 100, "contextual": true}
```

Fields not given come **from the document's current setting** (e.g. sending only `{"contextual": true}` keeps the strategy and
size). The response is **202** and the document object (`status: "processing"`, `stage: "queued"`).

If it fails, the document returns to the `ready` status, its old chunks and `chunking` record stay exactly as they were, and the reason
is written to the `reindex_error` field.

| Code | Condition |
|---|---|
| 400 | overlap exceeding half of the size |
| 404 | the document does not exist |
| 409 | the document is being processed right now; or the stored file is not on disk |
| 422 | wrong field type or range |

### `POST /api/documents/reindex` (JSON, bulk)

```json
{"document_ids": ["…", "…"], "strategy": "sentence", "chunk_size": 500, "chunk_overlap": 0}
```

`document_ids` is required (1–200 IDs). The operation is applied **only to the documents in this list**; selection by "all" or
by collection/tag is deliberately absent (so that evaluation documents are not re-chunked by accident). Response **202**:

```json
{"results": [{"document_id": "…", "result": "queued"}, {"document_id": "…", "result": "not_found"}], "queued": 1}
```

`result`: `queued`, `not_found`, `busy` (being processed right now), `missing_file` (the stored file does not exist).
422 if the list is empty or missing.

## Progress and retry

Processing order and percentages: `queued` (0) → `extracting` / `ocr` (1–30) → `chunking` (30–40) → `embedding` (40–95)
→ `writing` (95) → `done` (100). On an error, `stage: "failed"`.

- At most `INGEST_CONCURRENCY` (2) documents are processed at the same time; the rest wait with `stage: "queued"`.
- For a scanned PDF, OCR advances page by page: `stage: "ocr"`, `stage_detail: "OCR: page 7/40"`.
- The UI polls the `GET /api/documents/{id}` (or list) endpoint as long as `status` is `processing`; once a
  second is enough (the record is updated at most once every 0.3 seconds).
- If the server shuts down during processing the document becomes `failed` (`error`: `Processing was interrupted because the server restarted. Start it again with "Retry".`); for a crashed process this is done once the heartbeat is 90 seconds old.

### `POST /api/documents/{id}/retry`

Processes a failed document again from the stored file, with the settings it was uploaded with. No body. The response is **202** and the document object
(`status: "processing"`).

| Code | Condition |
|---|---|
| 404 | the document does not exist |
| 409 | the document is not `failed` (use `reindex` to try a new setting); or the stored file does not exist |

## Single document

### `GET /api/documents/{id}`

The document object. 404: the document does not exist.

### `PATCH /api/documents/{id}` (JSON)

```json
{"filename": "Yeni ad.pdf", "tags": ["İK"], "metadata": {"yıl": 2026}, "collection_id": "…"}
```

Only the fields sent are changed. `tags` and `metadata` are replaced **entirely** by the new value (not merged;
`[]` to delete the tags). Renaming does not affect the stored file or the chunks; the new name appears in the search
results. Response: the updated document object.
Errors: 400 (empty name, invalid tag/metadata), 404 (the document or collection does not exist), 422.

### `DELETE /api/documents/{id}`

Deletes the document, its chunks, its extracted text and its stored file; if it is being processed, processing is cancelled. **204**. 404: the document does not exist.

### `GET /api/documents/{id}/text`

The full extracted text of the document. The `char_start` / `char_end` values of the chunks are relative to this text:
`content == text[char_start:char_end]`.

```json
{
  "document_id": "…", "filename": "server-maintenance.pdf", "char_count": 1204, "token_estimate": 301,
  "text": "Server Maintenance Handbook\n…",
  "pages": [{"page": 1, "char_start": 0, "char_end": 612}, {"page": 2, "char_start": 614, "char_end": 1204}]
}
```

The pages are joined in the text with `\n\n`; `pages` gives the range of each page (`page` is `null` for types without pages).
For documents processed in wave 0 the text is extracted from the file and stored on the first request (for a scanned PDF this request can take as long as
the OCR time); in the chunks of those documents `char_start` / `char_end` are `null`, and the chunk text can be found by searching for it
in the full text. Errors: 404 (the document does not exist or there is no text), 409 (the document is still being processed).

### `GET /api/documents/{id}/file`

The stored original file (`Content-Disposition: attachment; filename="<document name>"`). For the URL source, the downloaded page
(HTML, UTF-8); for the text source, the pasted text. 404: the document or the file does not exist.

### `GET /api/documents/{id}/stats`

```json
{
  "document_id": "…", "filename": "xr-3100-datasheet.md", "status": "ready", "chunking": null,
  "page_count": 1, "chunk_count": 3,
  "char_count": 2379, "token_estimate": 595,
  "chunk_char_count": 2766, "chunk_token_estimate": 692, "overlap_ratio": 0.163,
  "chunk_length": {"min": 601, "max": 1193, "mean": 922.0, "median": 972, "p90": 1193},
  "histogram": [{"from": 0, "to": 149, "count": 0}, {"from": 600, "to": 749, "count": 1}]
}
```

- `chunk_length`: the distribution of chunk lengths (characters); `null` if there are no chunks.
- `histogram`: equal-width buckets (a multiple of 50), contiguous from 0 to the longest chunk; empty buckets are returned too.
- `chunk_char_count`: the total length of the chunks; because of overlap it can be larger than the `char_count` value.
  `overlap_ratio = chunk_char_count / char_count - 1` (`null` if `char_count` is unknown).
- Token counts are approximate (characters / 4); a real tokenizer is not run.

## Chunks

The chunk object (the embedding is not returned):

```json
{
  "id": 412, "document_id": "…", "idx": 1, "page": null,
  "content": "## İzin Süreleri\n\nŞirkette bir yılını dolduran…",
  "heading_path": ["Yıllık İzin Politikası", "İzin Süreleri"],
  "char_start": 244, "char_end": 614, "char_count": 370, "token_estimate": 93,
  "metadata": {}
}
```

`idx` is the position within the document (from 0). `heading_path` is the headings in effect where the chunk starts, from outermost to innermost; `[]` if there is
no heading. `char_start` / `char_end` are the range in the `GET /api/documents/{id}/text` text (`null` for wave 0 chunks).

### `GET /api/documents/{id}/chunks`

| Query parameter | Default | Meaning |
|---|---|---|
| `limit` | 20 | 1–200 |
| `offset` | 0 | |
| `page` | | only the chunks of this page (slide, worksheet) |
| `q` | | a phrase contained in the chunk text (case-insensitive) |

```json
{"items": [chunk, …], "total": 6, "limit": 20, "offset": 0,
 "document": {"id": "…", "filename": "izin-politikasi.md", "status": "ready"}}
```

While the document is being re-indexed the old chunks continue to be returned. 404: the document does not exist.

### `GET /api/chunks/{chunk_id}?neighbors=1`

For the source viewer: the chunk and the previous/next `neighbors` (0–10, default 1) chunks in the same document.
`chunk_id` is the `id` / `chunk_id` value in search results and chat sources.

```json
{"chunk": chunk, "previous": [chunk], "next": [chunk],
 "document": {"id": "…", "filename": "…", "status": "ready", "chunk_count": 6}}
```

`previous` and `next` are in document order; `previous` is an empty list for the first chunk, `next` for the last chunk.
404: the chunk does not exist (if the document has been re-indexed, the old IDs also return 404).

## Collections

A document is in exactly one collection. The default collection (named `Default`, `is_default: true`, fixed ID
`00000000-0000-0000-0000-000000000001`) contains the documents uploaded without choosing a collection and those left over from wave 0;
it can be renamed but cannot be deleted.

The collection object:

```json
{"id": "…", "name": "Sözleşmeler", "description": "", "is_default": false,
 "created_at": "2026-12-26T09:10:00+00:00", "document_count": 4, "chunk_count": 57}
```

| Endpoint | Body / parameter | Response |
|---|---|---|
| `GET /api/collections` | | list of collections; the default first, then by name |
| `POST /api/collections` | `{"name": "…", "description": "…"}` (`name` 1–100 characters) | **201**, the collection |
| `GET /api/collections/{id}` | | the collection |
| `PATCH /api/collections/{id}` | `{"name": "…", "description": "…"}` (both optional) | the collection |
| `POST /api/collections/{id}/documents` | `{"document_ids": ["…"]}` (1–1000) | `{"moved": 2, "missing": ["…"]}` |
| `DELETE /api/collections/{id}` | `?documents=move\|delete`, `&target_collection_id=…` | see below |

- The name is unique, case-insensitively: creating or renaming with an existing name gives **409**.
- Moving documents: the documents are put into this collection (and leave their old one). IDs that are not found are returned in `missing`,
  the others are still moved. To move documents back to the default, use the ID of the default collection. For a single document,
  sending `collection_id` with `PATCH /api/documents/{id}` does the same.
- Listing the documents in a collection: `GET /api/documents?collection_id=…`.

### Deleting

`DELETE /api/collections/{id}?documents=move&target_collection_id=…`

If the collection contains documents, what happens to them must be chosen **explicitly**:

| `documents` | Result |
|---|---|
| not given | the collection is deleted if it is empty; if it is not empty, **409** (`The collection has 4 documents. Choose what happens to them: documents=move (move to another collection) or documents=delete (delete the documents too).`) |
| `move` | the documents are moved to the `target_collection_id` collection, or to the default if it is not given |
| `delete` | the documents are deleted **permanently**, together with their chunks and files |

Response 200: `{"deleted_collection": "…", "documents_moved": 4, "documents_deleted": 0}`.
Errors: 404 (the collection or the target does not exist), 409 (the default collection cannot be deleted; no choice made for a non-empty collection),
400 (the target is the collection being deleted), 422 (invalid `documents` value).

### Searching by collection

Search and chat filter by document IDs (`document_ids`). To search in a collection, the UI either
fetches the IDs with `GET /api/documents?collection_id=…` and sends them, or uses the collection option
offered by the chat side (see the chat API document).

## Python helpers for other modules

```python
from app.ingest.collections import DEFAULT_COLLECTION_ID, document_ids_for_collection

ids = await document_ids_for_collection(collection_id)                    # list[UUID], newest first
ids = await document_ids_for_collection(collection_id, ready_only=True)   # only documents that have finished processing
options = RagOptions(document_ids=ids)
```

`collection_id` can be a `UUID` or a string (an invalid string raises `ValueError`). If the collection is empty **or does not exist**, an empty list
is returned; `RagOptions.document_ids=[]` means "no results" (`None` means "all documents"), so a non-existent collection
does not accidentally turn into a search over all documents. To tell whether it exists, use
`await app.ingest.collections.get_collection(collection_id)` (`None` means it does not exist).

## Database (migrations `0020_ingestion.sql`, `0043_default_collection_english.sql`)

- `collections (id, name, description, is_default, created_at)`. `0020` creates the default collection as "Varsayılan"; `0043` renames it to "Default" and translates its description, unless the name or description was edited or a collection called "Default" already exists.
- `documents`: `collection_id`, `content_hash`, `source_type`, `source_url`, `file_type`, `tags text[]`,
  `metadata jsonb`, `chunking jsonb`, `stage`, `progress`, `stage_detail`, `heartbeat_at`, `char_count`,
  `reindex_error`, `processed_at`, `updated_at` were added.
- `chunks`: `heading_path text[]`, `char_start`, `char_end`, `metadata jsonb` were added. The existing columns
  (`id, document_id, idx, page, content, embedding, tsv`) are unchanged; `chunks` remains the source of truth.
- `document_pages (document_id, idx, page, char_start, content)`: the extracted page texts.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 1200, 200 | chunk size and overlap for uploads where no setting is given |
| `MAX_UPLOAD_MB` | 50 | upload limit per file |
| `INGEST_CONCURRENCY` | 2 | number of documents processed at the same time (per process) |
| `URL_FETCH_TIMEOUT` | 20 | total time for a URL download (seconds) |
| `URL_MAX_MB` | 10 | size limit of the (decompressed) page downloaded from a URL |
| `OCR_LANGUAGES` | `tur+eng` | Tesseract languages |

Apart from `CHUNK_SIZE` and `CHUNK_OVERLAP`, these are not passed to the `backend` service in `docker-compose.yml`;
to change them they must be added to the service's `environment` section.
