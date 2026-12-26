-- Her sohbet isteği için bir izleme (trace) kaydı. Yazan: app/rag/tracing.py
CREATE TABLE IF NOT EXISTS traces (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    created_at      timestamptz NOT NULL DEFAULT now(),
    -- Sohbet silinince izleri de silinir (soru metni izde de durduğu için).
    conversation_id uuid REFERENCES conversations(id) ON DELETE CASCADE,
    -- Üretilen cevabın mesajı; cevap üretilemediyse NULL.
    message_id      bigint REFERENCES messages(id) ON DELETE SET NULL,
    question        text NOT NULL,
    rewritten_query text,
    model           text,
    -- RagOptions'ın o istekteki çözülmüş hali.
    options         jsonb NOT NULL DEFAULT '{}',
    -- Aşama süreleri (ms): rewrite_ms, embed_ms, search_ms, first_token_ms, llm_ms, total_ms.
    -- Yeni aşama eklemek için migration gerekmez; yeni anahtar yazılır.
    timings         jsonb NOT NULL DEFAULT '{}',
    -- Bulunan parçalar, modele verildiği sırayla:
    -- [{n, chunk_id, document_id, filename, page, vector_rank, keyword_rank, vector_score, keyword_score, score}]
    hits            jsonb NOT NULL DEFAULT '[]',
    -- Aşamaların serbest biçimli ek verisi (ör. reranker puanları, genişletilmiş sorgular).
    extra           jsonb NOT NULL DEFAULT '{}',
    error           text
);

CREATE INDEX IF NOT EXISTS traces_created_idx ON traces (created_at DESC, id);
CREATE INDEX IF NOT EXISTS traces_conversation_idx ON traces (conversation_id);
