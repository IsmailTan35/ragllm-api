"""LLM prompts and the pure functions that build the message list (no database or network access)."""

SYSTEM_PROMPT = """Sen, kullanıcının yüklediği belgelere dayanarak soruları yanıtlayan bir asistansın.

Kurallar:
- Yalnızca "Bağlam" bölümündeki bilgileri kullan; kendi genel bilgini ekleme.
- Cevap bağlamda yoksa bunu açıkça söyle (örneğin "Bu bilgi yüklenen belgelerde bulunmuyor."); tahmin yürütme.
- Kullandığın her bilginin ardından kaynağın numarasını köşeli parantezle yaz: [1], [2].
- Kullanıcı hangi dilde sorduysa o dilde cevap ver.
- Kısa ve net ol."""

# Rules shared by the templates; the last line (the format rule) differs per template.
_BASE_RULES = SYSTEM_PROMPT.rsplit("\n", 1)[0]

# System prompt templates. `default` is the current prompt; the others change only the last rule.
# `reminder` (if present) is repeated right next to the question: a small model can forget the format
# rule in the system prompt once it has read the context.
TEMPLATES: dict[str, dict[str, str]] = {
    "default": {
        "title": "Default",
        "description": "Short, clear answer with a source number after each fact.",
        "prompt": SYSTEM_PROMPT,
    },
    "concise": {
        "title": "Short answer",
        "description": "At most two sentences; only the information asked for.",
        "prompt": _BASE_RULES
        + "\n- En fazla iki cümleyle cevap ver. Yalnızca sorulan bilgiyi yaz; giriş cümlesi ve ek açıklama ekleme.",
        "reminder": "(En fazla iki cümleyle cevap ver.)",
    },
    "detailed": {
        "title": "Detailed explanation",
        "description": "Explains with the conditions, exceptions and relevant numbers.",
        "prompt": _BASE_RULES
        + "\n- Ayrıntılı açıkla: önce sorunun doğrudan cevabını ver, sonra bağlamdaki ilgili koşulları, "
        "istisnaları ve sayıları paragraflar halinde anlat. Bağlamda olmayan ayrıntı ekleme.",
    },
    "bullets": {
        "title": "Bullet points",
        "description": "Gives the answer as short bullet points.",
        "prompt": _BASE_RULES
        + '\n- Cevabı madde madde yaz: her satır "- " ile başlasın, tek bir bilgi içersin ve kaynak '
        "numarasıyla bitsin. Giriş ya da kapanış cümlesi yazma.",
        "reminder": '(Cevabı madde madde yaz; her satır "- " ile başlasın.)',
    },
    "quotes": {
        "title": "Quotes only",
        "description": "Answers with sentences copied verbatim from the context, without commentary (quote lines).",
        # A separate prompt instead of the shared rules: the "answer briefly and clearly" rule pushes a small
        # model to rephrase; the "quote extractor" role makes it copy verbatim.
        "prompt": """Sen bir alıntı çıkarıcısın. Kullanıcının sorusunu cevaplayan cümleleri "Bağlam" bölümünden \
bul ve hiçbir kelimesini değiştirmeden kopyala.

Çıktı biçimi (her alıntı ayrı satırda):
> kopyalanan tam cümle [kaynak numarası]

Kurallar:
- Yalnızca alıntı satırları yaz; kendi cümleni, yorumunu, özetini ya da giriş cümlesi ekleme.
- Her alıntı bağlamdaki tam bir cümle olsun ve sonunda kaynağın numarası köşeli parantezle dursun: [1], [2].
- Bağlamda ilgili cümle yoksa yalnızca şunu yaz: Bu bilgi yüklenen belgelerde bulunmuyor.""",
        "reminder": '(Yalnızca bağlamdan kopyalanmış tam cümleleri yaz; her biri "> " ile başlayan ayrı satırda '
        "ve sonunda kaynak numarasıyla.)",
    },
}
CUSTOM_TEMPLATE = "custom"

REWRITE_PROMPT = """Aşağıda bir konuşma ve kullanıcının son sorusu var. Son soruyu, önceki mesajlar \
okunmadan da anlaşılacak tek bir arama sorgusu olarak yeniden yaz. Sorunun dilini koru. \
Yalnızca sorguyu yaz; açıklama ekleme."""

SUMMARY_PROMPT = """Aşağıda bir kullanıcı ile belge asistanı arasındaki konuşmanın eski bölümü var. \
Konuşmanın sonraki kısmını anlamak için gereken bilgileri en fazla 6 kısa cümleyle özetle: sorulan \
konular, verilen cevaplardaki sayılar, kodlar ve adlar. Yorum ekleme; yalnızca özeti yaz."""

TITLE_PROMPT = """Aşağıdaki soru için en fazla 6 kelimelik kısa bir sohbet başlığı yaz. Sorunun dilini \
koru. Yalnızca başlığı yaz; tırnak, nokta ya da açıklama ekleme."""

FOLLOWUP_PROMPT = """Aşağıda bir soru, verilen cevap ve cevabın dayandığı belge parçaları var. Kullanıcının \
bundan sonra sorabileceği, cevabı bu parçalarda bulunan {count} kısa takip sorusu yaz. Sorunun dilini \
koru. Her satıra yalnızca bir soru yaz; numara, madde işareti ya da açıklama ekleme."""

NO_CONTEXT = "(Belgelerde bu soruyla ilgili hiçbir parça bulunamadı.)"

# The "not found" answer given without calling the LLM (see generation.GenerationOptions.no_answer_mode).
NO_ANSWER_TR = "Bu bilgi yüklenen belgelerde bulunmuyor."
NO_ANSWER_EN = "This information is not available in the uploaded documents."

LANGUAGE_REMINDER = "(Cevabı sorunun yazıldığı dilde ver. Answer in the same language as the question.)"
# A small model can misreport numbers even when it found the right chunk; the reminder sits next to the question.
FIDELITY_REMINDER = "(Sayıları, birimleri ve kodları bağlamda yazdığı gibi aynen aktar.)"
# If the question looks English, the reminders are written in English only: Turkish text next to the
# question made the small model answer an English question in Turkish.
FIDELITY_REMINDER_EN = "(Copy numbers, units and codes exactly as written in the context.)"
LANGUAGE_REMINDER_EN = "(Answer in English.)"

# Maximum characters taken from each history message in the rewrite prompt.
TRANSCRIPT_CHARS = 500
# If the rewritten query is longer than this, the model is assumed to have rambled and the original is used.
MAX_REWRITTEN_CHARS = 500
MAX_TITLE_CHARS = 60

_ENGLISH_HINTS = frozenset(
    "the is are what how when where which who why does do can could should would many much "
    "of for with from this that have has was were will".split()
)
_TURKISH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")


def looks_english(text: str) -> bool:
    """Rough language guess: treat as English if there are no Turkish letters and common English words occur."""
    if any(ch in _TURKISH_CHARS for ch in text):
        return False
    words = [w.strip(".,;:!?\"'()").lower() for w in text.split()]
    return sum(1 for w in words if w in _ENGLISH_HINTS) >= 2


def no_answer_text(question: str) -> str:
    return NO_ANSWER_EN if looks_english(question) else NO_ANSWER_TR


def system_prompt(template: str = "default", custom: str | None = None) -> str:
    """System prompt of the selected template. For the `custom` template the user's text; the default if empty."""
    if template == CUSTOM_TEMPLATE:
        return custom.strip() if custom and custom.strip() else SYSTEM_PROMPT
    return TEMPLATES.get(template, TEMPLATES["default"])["prompt"]


def style_reminder(template: str = "default") -> str | None:
    """The template's format reminder repeated next to the question (None if it has none)."""
    return TEMPLATES.get(template, {}).get("reminder")


def _transcript(history: list[dict], chars: int = TRANSCRIPT_CHARS) -> str:
    return "\n".join(
        f"{'Kullanıcı' if m['role'] == 'user' else 'Asistan'}: {m['content'][:chars]}" for m in history
    )


def build_rewrite_messages(history: list[dict], question: str) -> list[dict]:
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Konuşma:\n{_transcript(history)}\n\nSon soru: {question}"},
    ]


def clean_rewritten(rewritten: str, question: str) -> str:
    """Cleans the model output; falls back to the original question if it is empty or too long."""
    rewritten = rewritten.strip().strip('"').strip()
    return rewritten if 0 < len(rewritten) <= MAX_REWRITTEN_CHARS else question


def build_summary_messages(previous_summary: str | None, messages: list[dict]) -> list[dict]:
    """Prompt that reduces the old messages (and the previous summary, if any) to a single summary."""
    parts = []
    if previous_summary:
        parts.append(f"Önceki özet:\n{previous_summary}")
    parts.append(f"Konuşma:\n{_transcript(messages, 800)}")
    return [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def build_title_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": TITLE_PROMPT},
        {"role": "user", "content": question[:1000]},
    ]


def clean_title(raw: str, fallback: str) -> str:
    """Reduces the model's title output to one line; returns `fallback` if it is empty or too long."""
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    title = lines[0] if lines else ""
    title = title.strip("\"'“”«»*#` ").rstrip(".").strip()
    for prefix in ("Başlık:", "Title:"):
        if title.lower().startswith(prefix.lower()):
            title = title[len(prefix) :].strip()
    return title if 0 < len(title) <= MAX_TITLE_CHARS else fallback


def build_followup_messages(question: str, answer: str, hits: list[dict], count: int) -> list[dict]:
    context = "\n\n".join(f"[{n}] {hit['content'][:600]}" for n, hit in enumerate(hits[:4], start=1))
    return [
        {"role": "system", "content": FOLLOWUP_PROMPT.format(count=count)},
        {"role": "user", "content": f"Soru: {question}\n\nCevap: {answer[:1500]}\n\nParçalar:\n{context}"},
    ]


def parse_followups(raw: str, count: int) -> list[str]:
    """Extracts the questions line by line: drops numbers and bullets, removes duplicates and empty lines."""
    out: list[str] = []
    for line in raw.splitlines():
        text = line.strip().lstrip("-*•0123456789.) ").strip().strip('"').strip()
        if len(text) < 5 or len(text) > 200 or text in out:
            continue
        out.append(text)
        if len(out) == count:
            break
    return out


def build_context(hits: list[dict]) -> str:
    """Numbers the chunks with `[n] (file, sayfa X)` headers; n is the number in the source list."""
    if not hits:
        return NO_CONTEXT
    blocks = []
    for n, hit in enumerate(hits, start=1):
        where = hit["filename"] + (f", sayfa {hit['page']}" if hit["page"] else "")
        blocks.append(f"[{n}] ({where})\n{hit['content']}")
    return "\n\n".join(blocks)


def build_messages(
    history: list[dict],
    question: str,
    hits: list[dict],
    *,
    system: str | None = None,
    summary: str | None = None,
    language_reminder: bool = True,
    fidelity_reminder: bool = False,
    style_reminder: str | None = None,
) -> list[dict]:
    """Message list sent to the model: system prompt, summary of old messages (if any), history, question + context."""
    content = system or SYSTEM_PROMPT
    if summary:
        content += f"\n\nKonuşmanın önceki bölümünün özeti (kaynak değildir, yalnızca bağlam içindir):\n{summary}"
    messages = [{"role": "system", "content": content}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history]
    # The language reminder sits next to the question: with a Turkish system prompt and context, the small
    # model answered English questions in Turkish too.
    user = f"Bağlam:\n{build_context(hits)}\n\nSoru: {question}"
    # The language reminder comes last, so the other reminders written in Turkish do not affect the answer language.
    english = looks_english(question)
    reminders = [FIDELITY_REMINDER_EN if english else FIDELITY_REMINDER] if fidelity_reminder else []
    if style_reminder:
        reminders.append(style_reminder)
    if language_reminder:
        reminders.append(LANGUAGE_REMINDER_EN if english else LANGUAGE_REMINDER)
    if reminders:
        user += "\n\n" + "\n".join(reminders)
    messages.append({"role": "user", "content": user})
    return messages
