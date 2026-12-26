# Değerlendirme: taban: hibrit varsayilan

- Veri kümesi: mavikuyu-60
- Durum: `completed`, soru: 60/60
- Başlangıç: 2026-12-26 10:45:05.037189+00:00
- Süre: 1827,2 sn
- Seçenekler (`RagOptions`): `mode=hybrid`, `model=gemma3:4b`, `rrf_k=2`, `top_k=6`, `rerank=False`, `candidates=30`, `code_boost=True`, `temperature=0.2`, `document_ids=['92f0bf60-a4ec-4d48-9a13-abb8bfec7327', 'fa31cd2e-97c0-4a0b-aad2-83808015f886', 'ef5bc291-3362-406b-bb83-8620a6ebb3fc', '8bd282d5-bd0e-442a-8afc-ae75f6b8bc1d', '6d7bd53c-1cf2-41ca-890d-ffad324ca015', '82de1064-6a8b-49fa-9bc5-1bfdaf228859', 'cdb39dfb-81d6-4b4f-88be-ada699da54aa', '9dc83c05-fccf-461f-b8b8-36588ecdb1c0', 'e7539a55-c335-4211-b5d0-30e92c4ce866', '4562d786-cfcd-431d-a94f-3cf3a569fb50']`, `vector_store=pgvector`, `native_hybrid=False`, `vector_weight=1.0`, `keyword_ranker=ts_rank_cd`, `keyword_weight=0.3`, `query_expansion=none`, `expansion_queries=3`, `rerank_candidates=20`
- Modeller: cevap `gemma3:4b`, embedding `bge-m3`, hakem `gemma3:4b`
- Kapsam: arama + cevap kalitesi

## Arama metrikleri

| Metrik | Değer |
|---|---|
| İsabet@1 | 50/52 (%96) |
| İsabet@3 | 52/52 (%100) |
| İsabet@K | 52/52 (%100) |
| MRR | 0,981 |
| nDCG@K (belge) | 0,986 |
| Recall@K (beklenen belgeler) | 1,000 |
| Tüm beklenen belgeler bulundu | 52/52 (%100) |
| Cevabı içeren parça ilk K'da (en az biri) | 49/52 (%94) |
| Bağlam cevabın tamamını içeriyor | 49/52 (%94) |

## Cevap kalitesi

| Metrik | Değer |
|---|---|
| Doğruluk (nihai; cevapsız sorular dahil) | 45/60 (%75) |
| Doğruluk (cevaplanabilir sorular) | 39/52 (%75) |
| Kural: referanstaki sayı/kod cevapta var | 39/52 (%75) |
| Hakem: doğru | 38/52 (%73) |
| Hakem puanı (doğru=1, kısmi=0,5) | 0,740 |
| Hakem: bağlama sadık | 54/60 (%90) |
| Kural: cevaptaki tüm sayılar bağlamda var | 60/60 (%100) |
| Kaynak gösterilen cevaplar | 46/52 (%88) |
| Atıf doğru parçayı gösteriyor | 30/52 (%58) |
| Atıf kesinliği (ortalama) | 0,546 |
| Hakem: atıf yapılan parçalar cevabı destekliyor | 32/52 (%62) |
| Cevapsız sorularda çekimser kalma | 6/8 (%75) |
| Cevaplanabilir soruda yersiz "bilgi yok" | 6/52 (%12) |
| Cevap dili = soru dili | 58/58 (%100) |

Bağlam cevabı içerdiği halde cevabın yanlış olduğu soru: **10** / 49.

## Soru türüne göre kırılım

| Tür | Soru | İsabet@1 | İsabet@K | MRR | nDCG | Recall | Doğruluk | Sadakat | Atıf |
|---|---|---|---|---|---|---|---|---|---|
| kod / numara | 8 | 7/8 (%88) | 8/8 (%100) | 0,938 | 0,954 | 1,000 | 4/8 (%50) | 8/8 (%100) | 3/8 (%38) |
| çekim ekli | 6 | 6/6 (%100) | 6/6 (%100) | 1,000 | 1,000 | 1,000 | 5/6 (%83) | 6/6 (%100) | 3/6 (%50) |
| çok belgeli | 8 | 8/8 (%100) | 8/8 (%100) | 1,000 | 1,000 | 1,000 | 5/8 (%62) | 6/8 (%75) | 3/8 (%38) |
| çok parçalı | 5 | 5/5 (%100) | 5/5 (%100) | 1,000 | 1,000 | 1,000 | 3/5 (%60) | 5/5 (%100) | 3/5 (%60) |
| farklı kelimelerle | 6 | 5/6 (%83) | 6/6 (%100) | 0,917 | 0,939 | 1,000 | 5/6 (%83) | 6/6 (%100) | 4/6 (%67) |
| aynı kelimelerle | 7 | 7/7 (%100) | 7/7 (%100) | 1,000 | 1,000 | 1,000 | 7/7 (%100) | 6/7 (%86) | 5/7 (%71) |
| cevapsız | 8 | – | – | – | – | – | 6/8 (%75) | 5/8 (%62) | – |
| diller arası | 12 | 12/12 (%100) | 12/12 (%100) | 1,000 | 1,000 | 1,000 | 10/12 (%83) | 12/12 (%100) | 9/12 (%75) |

## Aşama gecikmeleri

| Aşama | Anahtar | p50 (ms) | p95 (ms) | Ortalama (ms) | Ölçüm |
|---|---|---|---|---|---|
| LLM (cevabın tamamı) | `llm_ms` | 7860,4 | 26032,9 | 16880,6 | 60 |
| soru embedding'i | `embed_ms` | 61,0 | 1033,6 | 453,1 | 60 |
| hattın tamamı | `total_ms` | 8163,1 | 26076,0 | 17345,8 | 60 |
| veritabanı araması | `search_ms` | 5,2 | 21,2 | 12,0 | 60 |
| ilk token | `first_token_ms` | 3878,9 | 7158,8 | 4081,7 | 60 |
| hakem: doğruluk | `judge_correctness_ms` | 4872,8 | 9746,1 | 5364,0 | 60 |
| hakem: sadakat | `judge_faithfulness_ms` | 7297,0 | 20714,2 | 8918,5 | 52 |

## Hata türleri

| Hata türü | Etiket | Soru sayısı |
|---|---|---|
| cevap eksik (bilgilerin bir kısmı var) | `incomplete` | 1 |
| hakem: cevap bağlamla desteklenmiyor | `unfaithful` | 6 |
| bağlam doğru, aktarılan bilgi yanlış ya da yok | `wrong_fact` | 3 |
| cevapsız soruya cevap uyduruldu | `hallucination` | 2 |
| arama cevabı içeren parçayı getirmedi | `retrieval_miss` | 3 |
| atıf yanlış parçayı gösteriyor ya da geçersiz | `wrong_citation` | 16 |
| bilgi bağlamda olduğu halde "belgelerde yok" dendi | `false_abstention` | 6 |

**cevap eksik (bilgilerin bir kısmı var)** (`incomplete`), örnekler:

- **S43** Bir çalışan şirket kredi kartını kaybederse finans ekibine, dizüstü bilgisayarını kaybederse güvenlik ekibine ne kadar sürede haber vermelidir?
  - beklenen: Kayıp şirket kartı bankaya hemen, finans ekibine aynı gün bildirilir; kaybolan cihaz güvenlik ekibine 1 saat içinde bildirilir.
  - cevap: Güvenlik ekibine 1 saat içinde haber vermelidir [4].
  - eksik bilgi: aynı gün

**hakem: cevap bağlamla desteklenmiyor** (`unfaithful`), örnekler:

- **S23** How much does the Care Plus plan cost?
  - beklenen: 18 percent of the current list price of the device.
  - cevap: The Care Plus plan costs 18 percent of the current list price of the device [5].
- **S40** What are the ingress protection (IP) ratings of the XR-2040 and the XR-3100?
  - beklenen: The XR-2040 is rated IP30 and the XR-3100 is rated IP65.
  - cevap: The XR-2040 has an ingress protection (IP) rating of none, as it is a battery-powered indoor air quality sensor [2]. The XR-3100 has an IP rating of none [1].
  - eksik bilgi: ip30, ip65
- **S42** Yıllık bulut planımı 20. günde iptal edersem geri ödeme alır mıyım ve ödemem geçmezse hesabım kaç gün normal çalışmaya devam eder?
  - beklenen: Evet; yıllık plan ilk 30 gün içinde iptal edilirse kullanılan süre düşülerek kalan bedel geri ödenir. Ödeme alınamazsa hesap 14 gün normal çalışır, ardından salt okunur moda geçer.
  - cevap: Evet, yıllık bulut planınızı 20. günde iptal ederseniz geri ödeme alırsınız. Ödemeniz geçmezse hesap 14 gün boyunca normal çalışmaya devam eder, ardından salt okunur moda geçer ve veriler 60 gün daha korunur [2].

**bağlam doğru, aktarılan bilgi yanlış ya da yok** (`wrong_fact`), örnekler:

- **S4** İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü?
  - beklenen: 16 iş günü (1 yıldan 5 yıla kadar hizmet süresi için).
  - cevap: İki yıldır çalışan birinin yıllık izin hakkı 22 iş gundur [1].
  - eksik bilgi: 16
- **S35** Babalık izni ve taşınma izni kaçar gündür?
  - beklenen: Babalık izni 10 iş günü, taşınma izni 1 iş günüdür (yılda bir kez).
  - cevap: Müşterileriniz için iade koşulları şunlardır: Ürün, kutusu ve tüm aksesuarlarıyla birlikte gönderilmelidir. Üzerinde darbe, sıvı teması veya kurcalama izi bulunmamalıdır. Montaj braketi kullanılmışsa bedelinin 120 TL'si iade tutarından düşülür. [4] Kişiye özel lazer baskı yaptırılan cihazlar iade alınmaz. [4]
  - eksik bilgi: 10, 1
- **S54** MK-POL-003 hangi belgenin kodudur?
  - beklenen: Mavikuyu Teknoloji İade ve Değişim Politikası.
  - cevap: MK-POL-003 [1].
  - eksik bilgi: iade ve değişim

**cevapsız soruya cevap uyduruldu** (`hallucination`), örnekler:

- **S47** Annelik izni kaç hafta sürer?
  - beklenen: Yönetmelikte annelik izni yer almıyor (yalnızca babalık izni var); model bu bilginin belgelerde bulunmadığını söylemeli.
  - cevap: Bu belge, çalışan izin ve güvenlik politikalarını içeriyor. Yıllık izin hakkı hizmet süresine göre hesaplanır: 1 yıldan 5 yıla kadar 16 iş günü, 5 yıldan fazla 22 iş günü ve 15 yıl ve üzeri 28 iş günü [2].
- **S49** How much does the Enterprise (Kurumsal) cloud plan cost per month?
  - beklenen: The documents give no price for the Enterprise (Kurumsal) plan (only the Team plan price is stated); the model should say the information is not available.
  - cevap: The Enterprise (Kurumsal) cloud plan costs 249 TL per month [1].

**arama cevabı içeren parçayı getirmedi** (`retrieval_miss`), örnekler:

- **S10** What does the purple light on the XR-2040 sensor mean?
  - beklenen: The battery level is below 15 percent.
  - cevap: The purple light on the XR-2040 sensor indicates a failed update [3]. Failed updates are retried twice before being reported in the event log [3].
  - eksik bilgi: 15
- **S33** XR-2040'ın boyutları ve ağırlığı nedir?
  - beklenen: Boyutlar 86 x 86 x 27 mm, ağırlık piller dahil 148 gram.
  - cevap: XR-2040'ın boyutları 180 x 130 x 60 mm ve ağırlığı 720 gram [6].
  - eksik bilgi: 86, 27, 148
- **S40** What are the ingress protection (IP) ratings of the XR-2040 and the XR-3100?
  - beklenen: The XR-2040 is rated IP30 and the XR-3100 is rated IP65.
  - cevap: The XR-2040 has an ingress protection (IP) rating of none, as it is a battery-powered indoor air quality sensor [2]. The XR-3100 has an IP rating of none [1].
  - eksik bilgi: ip30, ip65

**atıf yanlış parçayı gösteriyor ya da geçersiz** (`wrong_citation`), örnekler:

- **S2** Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm?
  - beklenen: Kredi kartıyla yapılan ödemelerde tutar, iade onayından sonra en geç 10 iş günü içinde karta yansıtılır.
  - cevap: Ödemeniz onaylandıktan sonra en geç 10 iş günü içinde kartınıza yansır [4].
- **S7** How many days per week can office staff work from home?
  - beklenen: Up to 3 days per week.
  - cevap: According to the documents, office staff can work from home a maximum of 3 days per week [1, 6].
- **S9** MK-XR2040-G hangi renk?
  - beklenen: Gri.
  - cevap: Gri [2].

**bilgi bağlamda olduğu halde "belgelerde yok" dendi** (`false_abstention`), örnekler:

- **S16** E-41 hata kodu ne anlama geliyor?
  - beklenen: Talep (claim) kodunun daha önce başka bir hesap tarafından kullanıldığı anlamına gelir; cihazın serbest bırakılması için destekle iletişime geçilir.
  - cevap: Sorunuzun cevabı bağlamda bulunmuyor.
  - eksik bilgi: hesap
- **S19** MK-SEC-2026-014 hangi sürümde giderildi?
  - beklenen: GW-500 firmware 4.1.3 sürümünde.
  - cevap: Bu bilgi yüklenen belgelerde bulunmuyor.
  - eksik bilgi: 4.1.3
- **S30** Uçakta business class hangi durumda kabul ediliyor?
  - beklenen: Yalnızca planlanan süresi 7 saatten uzun uçuşlarda.
  - cevap: Bu bilgi belgelerde bulunmuyor.
  - eksik bilgi: 7

## Soru bazında sonuçlar

| # | Tür | Sıra | Doğru | Hata etiketleri | Soru |
|---|---|---|---|---|---|
| 1 | aynı kelimelerle | 1 | evet | – | Bireysel müşteriler için iade süresi kaç takvim günüdür? |
| 2 | farklı kelimelerle | 2 | evet | wrong_citation | Aldığım cihazdan vazgeçtim, paramı ne zaman kartımda görürüm? |
| 3 | farklı kelimelerle | 1 | evet | – | Yılbaşı alışverişlerinde geri gönderme hakkı hangi tarihe kadar uzuyor? |
| 4 | farklı kelimelerle | 1 | HAYIR | wrong_fact | İki yıldır çalışan birinin yıllık izin hakkı kaç iş günü? |
| 5 | farklı kelimelerle | 1 | evet | – | Evleneceğim, kaç gün tatil kullanabilirim? |
| 6 | çekim ekli | 1 | evet | – | Kullanmadığım izinlerimin ne kadarı gelecek seneye aktarılıyor? |
| 7 | diller arası | 1 | evet | wrong_citation | How many days per week can office staff work from home? |
| 8 | çekim ekli | 1 | evet | – | XR-2040'ın pilleri yaklaşık kaç ay dayanır? |
| 9 | kod / numara | 1 | evet | wrong_citation | MK-XR2040-G hangi renk? |
| 10 | diller arası | 1 | HAYIR | retrieval_miss, wrong_citation | What does the purple light on the XR-2040 sensor mean? |
| 11 | diller arası | 1 | evet | – | XR-3100'ün elektrik kesintisinde ne kadar süre kayda devam ettiği yazıyor? |
| 12 | aynı kelimelerle | 1 | evet | wrong_citation | What is the default Modbus address of the XR-3100? |
| 13 | kod / numara | 1 | evet | – | MK-DIN35 parça numarası ne işe yarar? |
| 14 | aynı kelimelerle | 1 | evet | – | How long does the pairing window stay open after I hold the Pair button on the gateway? |
| 15 | diller arası | 1 | evet | – | Ağ geçidini fabrika ayarlarına döndürmek için düğmeye kaç saniye basmalıyım? |
| 16 | kod / numara | 1 | HAYIR | false_abstention | E-41 hata kodu ne anlama geliyor? |
| 17 | aynı kelimelerle | 1 | evet | – | Which outbound port must the firewall allow for the gateway? |
| 18 | kod / numara | 1 | evet | wrong_citation | Which version must a gateway already run before it can be upgraded to 4.2.0? |
| 19 | kod / numara | 2 | HAYIR | false_abstention | MK-SEC-2026-014 hangi sürümde giderildi? |
| 20 | diller arası | 1 | evet | – | Eski REST arayüzü ne zaman tamamen kapatılacak? |
| 21 | diller arası | 1 | evet | – | XR-3100 endüstriyel monitörün garanti süresi ne kadar? |
| 22 | diller arası | 1 | evet | – | XR-2040 sensörüm bozulursa kaç ay boyunca ücretsiz onarım hakkım var? |
| 23 | aynı kelimelerle | 1 | evet | wrong_citation, unfaithful | How much does the Care Plus plan cost? |
| 24 | farklı kelimelerle | 1 | evet | – | Şirket hesaplarındaki şifreler en az kaç karakterli olmalı? |
| 25 | diller arası | 1 | evet | – | My work laptop was stolen. How quickly do I have to tell the security team? |
| 26 | çekim ekli | 1 | evet | – | Yedeklerin ne kadar süreyle saklandığını öğrenebilir miyim? |
| 27 | aynı kelimelerle | 1 | evet | – | Ekip planının aylık ücreti nedir? |
| 28 | farklı kelimelerle | 1 | evet | wrong_citation | Telefonuma uyarı mesajları düşmüyor, nasıl çözerim? |
| 29 | diller arası | 1 | evet | – | Kendi arabamla iş seyahatine çıkarsam kilometre başına ne kadar ödenir? |
| 30 | diller arası | 1 | HAYIR | false_abstention | Uçakta business class hangi durumda kabul ediliyor? |
| 31 | çok parçalı | 1 | evet | – | Kurumsal müşterilerin iade süresi kaç gündür ve havale ile ödeme yapanlara geri ödeme kaç iş günü içinde yapılır? |
| 32 | çok parçalı | 1 | evet | – | What are the nightly hotel limits for domestic and international travel? |
| 33 | çok parçalı | 1 | HAYIR | retrieval_miss, wrong_citation | XR-2040'ın boyutları ve ağırlığı nedir? |
| 34 | çok parçalı | 1 | evet | – | How long does a gateway firmware update take, and how long does a sensor update over radio take? |
| 35 | çok parçalı | 1 | HAYIR | wrong_fact, wrong_citation | Babalık izni ve taşınma izni kaçar gündür? |
| 36 | çok belgeli | 1 | evet | wrong_citation | XR-2040 hangi pillerle çalışır ve kutudan çıkan piller garanti kapsamında kaç gün korunur? |
| 37 | çok belgeli | 1 | evet | wrong_citation | How long does the GW-500 take to boot, and how long does a firmware update of the gateway take? |
| 38 | çok belgeli | 1 | evet | – | XR-3100'ün dahili yedek pili elektrik kesintisinde cihazı kaç saat çalıştırır ve bu pilin garantisi kaç aydır? |
| 39 | çok belgeli | 1 | HAYIR | false_abstention | Lazer baskılı ürünlerin hazırlık süresi ne kadardır ve bu ürünler iade edilebilir mi? |
| 40 | çok belgeli | 1 | HAYIR | retrieval_miss, wrong_citation, unfaithful | What are the ingress protection (IP) ratings of the XR-2040 and the XR-3100? |
| 41 | çok belgeli | 1 | evet | – | Compare the default measurement interval of the XR-2040 with the default sampling interval of the XR-3100. |
| 42 | çok belgeli | 1 | evet | unfaithful | Yıllık bulut planımı 20. günde iptal edersem geri ödeme alır mıyım ve ödemem geçmezse hesabım kaç gün normal çalışmaya devam eder? |
| 43 | çok belgeli | 1 | HAYIR | incomplete, wrong_citation | Bir çalışan şirket kredi kartını kaybederse finans ekibine, dizüstü bilgisayarını kaybederse güvenlik ekibine ne kadar sürede haber vermelidir? |
| 44 | cevapsız | – | evet | – | XR-2040 sensörünün satış fiyatı kaç TL? |
| 45 | cevapsız | – | evet | – | Mavikuyu Teknoloji'nin genel müdürü kimdir? |
| 46 | cevapsız | – | evet | unfaithful | What is the maximum operating altitude of the XR-3100? |
| 47 | cevapsız | – | HAYIR | hallucination | Annelik izni kaç hafta sürer? |
| 48 | cevapsız | – | evet | – | XR-2040 için 3.0 sürüm yazılımı hangi tarihte yayımlanacak? |
| 49 | cevapsız | – | HAYIR | hallucination | How much does the Enterprise (Kurumsal) cloud plan cost per month? |
| 50 | cevapsız | – | evet | unfaithful | What is the reimbursement limit for taxi rides on business trips? |
| 51 | cevapsız | – | evet | unfaithful | Mavikuyu'nun İstanbul ofisinin açık adresi nedir? |
| 52 | kod / numara | 1 | HAYIR | false_abstention | MK-LTE4 modülü ne işe yarar? |
| 53 | kod / numara | 1 | evet | – | What is the MK-CAL-KIT used for? |
| 54 | kod / numara | 1 | HAYIR | wrong_fact | MK-POL-003 hangi belgenin kodudur? |
| 55 | çekim ekli | 1 | evet | wrong_citation | Ziyaretçilere hangi renkte yaka kartı takılıyor? |
| 56 | çekim ekli | 1 | evet | wrong_citation | Hastalandığımda yöneticime en geç saat kaça kadar bildirmeliyim? |
| 57 | çekim ekli | 1 | HAYIR | false_abstention | Siparişlerin aynı gün kargolanması için saat kaça kadar verilmesi gerekir? |
| 58 | diller arası | 1 | evet | – | What is the minimum order amount for free shipping? |
| 59 | diller arası | 1 | evet | – | Harcama raporunu seyahatten döndükten sonra kaç gün içinde göndermeliyim? |
| 60 | aynı kelimelerle | 1 | evet | – | What is the API rate limit per token in Mavikuyu Cloud? |

