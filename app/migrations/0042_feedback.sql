-- Feedback on an assistant message (one record per message). Written by: app/routers/feedback.py
CREATE TABLE IF NOT EXISTS feedback (
    id         bigserial PRIMARY KEY,
    message_id bigint NOT NULL UNIQUE REFERENCES messages(id) ON DELETE CASCADE,
    -- The request that produced the answer; if the trace is deleted the feedback stays.
    trace_id   uuid REFERENCES traces(id) ON DELETE SET NULL,
    rating     smallint NOT NULL CHECK (rating IN (-1, 1)),  -- 1: like, -1: dislike
    reason     text,  -- wrong_info | incomplete | wrong_source | irrelevant | other
    comment    text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS feedback_rating_idx ON feedback (rating, created_at DESC);
CREATE INDEX IF NOT EXISTS feedback_trace_idx ON feedback (trace_id);
