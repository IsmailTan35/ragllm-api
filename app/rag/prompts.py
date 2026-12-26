"""LLM istemleri ve mesaj listesini kuran saf fonksiyonlar (veritabanı ve ağ erişimi yok)."""

SYSTEM_PROMPT = """Sen, kullanıcının yüklediği belgelere dayanarak soruları yanıtlayan bir asistansın.

Kurallar:
- Yalnızca "Bağlam" bölümündeki bilgileri kullan; kendi genel bilgini ekleme.
- Cevap bağlamda yoksa bunu açıkça söyle (örneğin "Bu bilgi yüklenen belgelerde bulunmuyor."); tahmin yürütme.
- Kullandığın her bilginin ardından kaynağın numarasını köşeli parantezle yaz: [1], [2].
- Kullanıcı hangi dilde sorduysa o dilde cevap ver.
- Kısa ve net ol."""

REWRITE_PROMPT = """Aşağıda bir konuşma ve kullanıcının son sorusu var. Son soruyu, önceki mesajlar \
okunmadan da anlaşılacak tek bir arama sorgusu olarak yeniden yaz. Sorunun dilini koru. \
Yalnızca sorguyu yaz; açıklama ekleme."""

NO_CONTEXT = "(Belgelerde bu soruyla ilgili hiçbir parça bulunamadı.)"

# Yeniden yazma isteminde her geçmiş mesajdan alınan en fazla karakter.
TRANSCRIPT_CHARS = 500
# Yeniden yazılmış sorgu bundan uzunsa model saçmalamış sayılır ve özgün soru kullanılır.
MAX_REWRITTEN_CHARS = 500


def build_rewrite_messages(history: list[dict], question: str) -> list[dict]:
    transcript = "\n".join(
        f"{'Kullanıcı' if m['role'] == 'user' else 'Asistan'}: {m['content'][:TRANSCRIPT_CHARS]}"
        for m in history
    )
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Konuşma:\n{transcript}\n\nSon soru: {question}"},
    ]


def clean_rewritten(rewritten: str, question: str) -> str:
    """Modelin çıktısını temizler; boş ya da aşırı uzunsa özgün soruya döner."""
    rewritten = rewritten.strip().strip('"').strip()
    return rewritten if 0 < len(rewritten) <= MAX_REWRITTEN_CHARS else question


def build_context(hits: list[dict]) -> str:
    """Parçaları `[n] (dosya, sayfa X)` başlıklarıyla numaralandırır; n, kaynak listesindeki numaradır."""
    if not hits:
        return NO_CONTEXT
    blocks = []
    for n, hit in enumerate(hits, start=1):
        where = hit["filename"] + (f", sayfa {hit['page']}" if hit["page"] else "")
        blocks.append(f"[{n}] ({where})\n{hit['content']}")
    return "\n\n".join(blocks)


def build_messages(history: list[dict], question: str, hits: list[dict]) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history]
    # Dil hatırlatması soruya bitişik durur: sistem istemi ve bağlam Türkçe olunca küçük model
    # İngilizce soruya da Türkçe cevap veriyordu.
    messages.append(
        {
            "role": "user",
            "content": f"Bağlam:\n{build_context(hits)}\n\nSoru: {question}\n\n"
            "(Cevabı sorunun yazıldığı dilde ver. Answer in the same language as the question.)",
        }
    )
    return messages
