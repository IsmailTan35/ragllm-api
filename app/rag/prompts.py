"""LLM istemleri ve mesaj listesini kuran saf fonksiyonlar (veritabanı ve ağ erişimi yok)."""

SYSTEM_PROMPT = """Sen, kullanıcının yüklediği belgelere dayanarak soruları yanıtlayan bir asistansın.

Kurallar:
- Yalnızca "Bağlam" bölümündeki bilgileri kullan; kendi genel bilgini ekleme.
- Cevap bağlamda yoksa bunu açıkça söyle (örneğin "Bu bilgi yüklenen belgelerde bulunmuyor."); tahmin yürütme.
- Kullandığın her bilginin ardından kaynağın numarasını köşeli parantezle yaz: [1], [2].
- Kullanıcı hangi dilde sorduysa o dilde cevap ver.
- Kısa ve net ol."""

# Şablonların ortak kuralları; son satır (biçim kuralı) şablona göre değişir.
_BASE_RULES = SYSTEM_PROMPT.rsplit("\n", 1)[0]

# Sistem istemi şablonları. `default` bugünkü istemdir; diğerleri yalnızca son kuralı değiştirir.
# `reminder` (varsa) soruya bitişik yinelenir: küçük model, sistem istemindeki biçim kuralını
# bağlamdan sonra unutabiliyor.
TEMPLATES: dict[str, dict[str, str]] = {
    "default": {
        "title": "Varsayılan",
        "description": "Kısa ve net cevap, her bilgiden sonra kaynak numarası.",
        "prompt": SYSTEM_PROMPT,
    },
    "concise": {
        "title": "Kısa cevap",
        "description": "En fazla iki cümle; yalnızca sorulan bilgi.",
        "prompt": _BASE_RULES
        + "\n- En fazla iki cümleyle cevap ver. Yalnızca sorulan bilgiyi yaz; giriş cümlesi ve ek açıklama ekleme.",
        "reminder": "(En fazla iki cümleyle cevap ver.)",
    },
    "detailed": {
        "title": "Ayrıntılı açıklama",
        "description": "Koşullar, istisnalar ve ilgili sayılarla birlikte açıklar.",
        "prompt": _BASE_RULES
        + "\n- Ayrıntılı açıkla: önce sorunun doğrudan cevabını ver, sonra bağlamdaki ilgili koşulları, "
        "istisnaları ve sayıları paragraflar halinde anlat. Bağlamda olmayan ayrıntı ekleme.",
    },
    "bullets": {
        "title": "Madde madde",
        "description": "Cevabı kısa maddeler halinde verir.",
        "prompt": _BASE_RULES
        + '\n- Cevabı madde madde yaz: her satır "- " ile başlasın, tek bir bilgi içersin ve kaynak '
        "numarasıyla bitsin. Giriş ya da kapanış cümlesi yazma.",
        "reminder": '(Cevabı madde madde yaz; her satır "- " ile başlasın.)',
    },
    "quotes": {
        "title": "Yalnızca alıntı",
        "description": "Yorum katmadan, bağlamdan birebir kopyalanmış cümlelerle cevaplar (alıntı satırları).",
        # Ortak kurallar yerine ayrı bir istem: "kısa ve net cevapla" kuralı küçük modeli yeniden
        # yazmaya itiyor; "alıntı çıkarıcı" rolü birebir kopyalamayı sağlıyor.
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

# LLM çağrılmadan verilen "bulunamadı" cevabı (bkz. generation.GenerationOptions.no_answer_mode).
NO_ANSWER_TR = "Bu bilgi yüklenen belgelerde bulunmuyor."
NO_ANSWER_EN = "This information is not available in the uploaded documents."

LANGUAGE_REMINDER = "(Cevabı sorunun yazıldığı dilde ver. Answer in the same language as the question.)"
# Küçük model doğru parçayı bulduğu halde sayıları yanlış aktarabiliyor; hatırlatma soruya bitişik durur.
FIDELITY_REMINDER = "(Sayıları, birimleri ve kodları bağlamda yazdığı gibi aynen aktar.)"
# Soru İngilizce görünüyorsa hatırlatmalar yalnızca İngilizce yazılır: soruya bitişik Türkçe metin,
# küçük modelin İngilizce soruya Türkçe cevap vermesine yol açıyordu.
FIDELITY_REMINDER_EN = "(Copy numbers, units and codes exactly as written in the context.)"
LANGUAGE_REMINDER_EN = "(Answer in English.)"

# Yeniden yazma isteminde her geçmiş mesajdan alınan en fazla karakter.
TRANSCRIPT_CHARS = 500
# Yeniden yazılmış sorgu bundan uzunsa model saçmalamış sayılır ve özgün soru kullanılır.
MAX_REWRITTEN_CHARS = 500
MAX_TITLE_CHARS = 60

_ENGLISH_HINTS = frozenset(
    "the is are what how when where which who why does do can could should would many much "
    "of for with from this that have has was were will".split()
)
_TURKISH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")


def looks_english(text: str) -> bool:
    """Kaba dil tahmini: Türkçe harf yoksa ve yaygın İngilizce kelimeler geçiyorsa İngilizce say."""
    if any(ch in _TURKISH_CHARS for ch in text):
        return False
    words = [w.strip(".,;:!?\"'()").lower() for w in text.split()]
    return sum(1 for w in words if w in _ENGLISH_HINTS) >= 2


def no_answer_text(question: str) -> str:
    return NO_ANSWER_EN if looks_english(question) else NO_ANSWER_TR


def system_prompt(template: str = "default", custom: str | None = None) -> str:
    """Seçilen şablonun sistem istemi. `custom` şablonunda kullanıcının metni; boşsa varsayılan."""
    if template == CUSTOM_TEMPLATE:
        return custom.strip() if custom and custom.strip() else SYSTEM_PROMPT
    return TEMPLATES.get(template, TEMPLATES["default"])["prompt"]


def style_reminder(template: str = "default") -> str | None:
    """Şablonun soruya bitişik yinelenen biçim hatırlatması (yoksa None)."""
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
    """Modelin çıktısını temizler; boş ya da aşırı uzunsa özgün soruya döner."""
    rewritten = rewritten.strip().strip('"').strip()
    return rewritten if 0 < len(rewritten) <= MAX_REWRITTEN_CHARS else question


def build_summary_messages(previous_summary: str | None, messages: list[dict]) -> list[dict]:
    """Eski mesajları (ve varsa önceki özeti) tek bir özete indirme istemi."""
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
    """Modelin başlık çıktısını tek satıra indirir; boş ya da aşırı uzunsa `fallback` döner."""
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
    """Satır satır soruları ayıklar: numara ve madde işaretleri atılır, kopyalar ve boşlar elenir."""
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
    """Parçaları `[n] (dosya, sayfa X)` başlıklarıyla numaralandırır; n, kaynak listesindeki numaradır."""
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
    """Modele giden mesaj listesi: sistem istemi, (varsa) eski mesajların özeti, geçmiş, bağlamlı soru."""
    content = system or SYSTEM_PROMPT
    if summary:
        content += f"\n\nKonuşmanın önceki bölümünün özeti (kaynak değildir, yalnızca bağlam içindir):\n{summary}"
    messages = [{"role": "system", "content": content}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history]
    # Dil hatırlatması soruya bitişik durur: sistem istemi ve bağlam Türkçe olunca küçük model
    # İngilizce soruya da Türkçe cevap veriyordu.
    user = f"Bağlam:\n{build_context(hits)}\n\nSoru: {question}"
    # Dil hatırlatması en sonda durur: Türkçe yazılmış diğer hatırlatmalar cevabın dilini etkilemesin.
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
