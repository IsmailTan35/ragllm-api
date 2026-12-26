-- Asistan mesajına geri bildirim (mesaj başına tek kayıt). Yazan: app/routers/feedback.py
CREATE TABLE IF NOT EXISTS feedback (
    id         bigserial PRIMARY KEY,
    message_id bigint NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    -- Cevabı üreten istek; iz silinirse geri bildirim kalır.
    trace_id   uuid REFERENCES traces(id) ON DELETE SET NULL,
    rating     smallint NOT NULL CHECK (rating IN (-1, 1)),  -- 1: beğeni, -1: beğenmeme
    reason     text,  -- wrong_info | incomplete | wrong_source | irrelevant | other
    comment    text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS feedback_rating_idx ON feedback (rating, created_at DESC);
CREATE INDEX IF NOT EXISTS feedback_trace_idx ON feedback (trace_id);
