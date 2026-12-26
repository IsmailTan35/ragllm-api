"""Prompt and message list builders."""

from app.rag import prompts

HITS = [
    {"filename": "iade.md", "page": None, "content": "İade süresi 14 gündür."},
    {"filename": "kılavuz.pdf", "page": 3, "content": "ERR-7Q42 görülürse betiği çalıştırın."},
]


def test_context_numbers_sources_and_shows_page_when_present():
    context = prompts.build_context(HITS)
    assert context == (
        "[1] (iade.md)\nİade süresi 14 gündür.\n\n[2] (kılavuz.pdf, sayfa 3)\nERR-7Q42 görülürse betiği çalıştırın."
    )


def test_context_without_hits_says_so():
    assert prompts.build_context([]) == prompts.NO_CONTEXT


def test_messages_order_system_history_then_question_with_context():
    history = [
        {"role": "user", "content": "ilk soru", "id": 1},
        {"role": "assistant", "content": "ilk cevap", "sources": []},
    ]
    messages = prompts.build_messages(history, "İade kaç gün?", HITS)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[0]["content"] == prompts.SYSTEM_PROMPT
    # Only role and content are carried over from the history.
    assert messages[1] == {"role": "user", "content": "ilk soru"}
    last = messages[-1]["content"]
    assert last.startswith("Bağlam:\n[1] (iade.md)")
    assert "Soru: İade kaç gün?" in last
    assert "Answer in the same language as the question." in last


def test_rewrite_messages_label_roles_and_truncate_long_messages():
    history = [{"role": "user", "content": "a" * 900}, {"role": "assistant", "content": "kısa cevap"}]
    system, user = prompts.build_rewrite_messages(history, "peki ya o?")
    assert system == {"role": "system", "content": prompts.REWRITE_PROMPT}
    assert f"Kullanıcı: {'a' * 500}\nAsistan: kısa cevap" in user["content"]
    assert "a" * 501 not in user["content"]
    assert user["content"].endswith("Son soru: peki ya o?")


def test_clean_rewritten():
    assert prompts.clean_rewritten('  "iade süresi kaç gün"\n', "o?") == "iade süresi kaç gün"
    # Empty or overly long output: the original question is used.
    assert prompts.clean_rewritten('  ""  ', "o?") == "o?"
    assert prompts.clean_rewritten("x" * 501, "o?") == "o?"
    assert prompts.clean_rewritten("x" * 500, "o?") == "x" * 500
