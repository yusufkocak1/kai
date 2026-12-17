# kai

Sıfırdan yazılmış, küçük ama **gerçek** bir GPT. Kendi verinle eğitirsin, konuşursun, yanlış cevabı düzeltirsin; bu sırada sinir ağının içinde hangi nöronların yandığını canlı izlersin.

![mimari](https://img.shields.io/badge/mimari-GPT%20(Transformer)-7c3aed) ![framework](https://img.shields.io/badge/PyTorch-CPU-0891b2)

## Kurulum

### Tıkla çalıştır (Windows ve Mac)

1. Repoyu indir: *Code → Download ZIP*, sonra ZIP'i bir klasöre çıkar (ya da `git clone`).
2. Çift tıkla:
   - Windows: **`Baslat-Windows.bat`**
   - Mac: **`Baslat-Mac.command`** (ilk açılışta macOS "geliştiricisi doğrulanamadı" derse: sağ tık → *Aç*)

Uygun Python (3.10–3.13) yoksa başlatıcı Python 3.12'yi kendisi kurar; yönetici izni gerekmez. İlk çalıştırmada paketler (PyTorch, Flask…) kurulur, birkaç dakika sürebilir. Sonraki açılışlar hızlıdır. Tarayıcı kendiliğinden açılır. Kapatmak için siyah pencereyi kapat.

Bundan sonrası arayüzde: Türkçe model eğitmek de dahil hiçbir şey için komut yazman gerekmez.

### Elle (Linux ya da komut satırı)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

Tarayıcıda aç: http://127.0.0.1:5000

## Uygulamanın düzeni

Bütün sayfalar soldaki menüden açılır. Menünün altındaki düğmeyle menü simgelere daralır (seçim hatırlanır). Laboratuvar'daki **Nereden başlamalı?** kartı üç adımı özetler; ✕ ile kapatılır.

| Menü | Sayfa | Ne için |
|---|---|---|
| Laboratuvar | `/` | Küçük kai modelini veriden başlayıp eğit, sinir ağının içini canlı izle, konuşarak öğret |
| Türkçe model | `/turkce.html` | `pretrain/` ile sıfırdan eğittiğin Türkçe modelin eğitimini izle ve dene |
| İnce ayar | `/lora.html` | Hazır ya da kendi modeline LoRA yaması eğit, önce/sonra karşılaştır, yamayı göm |
| Öğretmen | `/ogretmen.html` | Büyük bir modelle (EVREN vb.) soru-cevap üret, modelini sına, toplu SFT verisi hazırla |
| Sohbet | `/terminal.html` | Herhangi bir modeli bağlayıp konuş, iki modeli yan yana karşılaştır |
| ▶ Sunum | | Laboratuvarda adım adım anlatım turu |

## Sunum modu

Soldaki menüdeki **▶ Sunum** butonu, ekrandaki her bölümü sırayla vurgulayıp hiç bilmeyen birine anlatır gibi açıklayan 37 adımlık bir tur başlatır: LLM nedir, tokenizer, parametre, loss, embedding, attention, sıcaklık, RLHF, RMSNorm/SwiGLU/RoPE, GQA, MoE, ön eğitim/ince ayar, LoRA ve gerçek Türkçe modelimiz.

Her adımın altında konuyu hiç bilmeyenler için **🏠 gündelik hayattan bir örnek** (MoE için hastane, öğrenme hızı için duş musluğu, embedding için harita koordinatları…), varsa **🔢 somut sayılar** ve açılır **🎤 soru gelirse** notları var.

- **→ / ←** (ya da sunum kumandası: PageDown/PageUp) ile ilerle, **Esc** ile çık.
- Bazı adımlarda canlı gösterim düğmeleri var: *Eğitimi başlat*, *"selam" yaz*, *3 cevap üret*, *MoE ile eğit*.
- **A− / A+** yazıyı projeksiyon için büyütür; alttaki menüden istediğin bölüme atlayabilirsin.

## Sohbet terminali

Soldaki menüdeki **Sohbet** sayfası (`/terminal.html`) istediğin modeli bağlayıp konuşabildiğin terminal görünümlü bir ekran:

- `runs/` altındaki kendi Türkçe modellerin (25M, 50M, SFT sürümleri…)
- LoRA stüdyosunda yüklü model (yamasıyla birlikte)
- Hugging Face'ten herhangi bir sohbet modeli (`Qwen/Qwen2.5-0.5B-Instruct` gibi; bu bilgisayarda çalışır)
- OpenAI uyumlu her API: EVREN, Ollama (`localhost:11434`), LM Studio (`localhost:1234`), OpenAI ya da kendi adresin

Komutlar: `/model` model seç · `/vs <model>` iki modeli yan yana yarıştır · `/connect` yeni bağlantı · `/system <metin>` rol ver · `/temp 0.7` · `/max 512` · `/think on|off` · `/clear` · `/export` · `/help`. Enter gönderir, Shift+Enter yeni satır, ↑ eski mesajlar, Tab tamamlar, Esc durdurur.

API anahtarları sadece kai çalışırken bellekte tutulur; diske ve tarayıcıya yazılmaz. EVREN için öğretmen panelinde girdiğin anahtar ya da `EVREN_LLM_KEY` ortam değişkeni otomatik kullanılır.

## Nasıl kullanılır

1. **Veri**: *Soru → Cevap* çiftleri gir ya da *Metin / Kitap* modunda bir `.txt` yükle.
2. **Tokenizer**: *Karakter* ya da *BPE*. Metnin nasıl token'lara bölündüğünü ve modelin tam olarak neyi tahmin etmeyi öğrendiğini (girdi → hedef) gör.
3. **Model**: bağlam uzunluğu, katman, head ve embedding boyutunu seç.
4. **Eğit**: loss eğrisi düşerken ağ canlı güncellenir.
5. **Konuş ve öğret**: bir şey yaz, model 3 cevap üretsin. Doğru olanı seç ya da doğrusunu yaz: model o örnekle gerçekten fine-tune edilir ve cevabın olasılığının nasıl değiştiğini görürsün.
   - **Korunan sorular**: sorduğun her soru (son 30) listeye girer. Yeni bir şey öğretirken model bu soruların eski cevap dağılımından uzaklaşırsa ceza alır (KL bağı). Böylece "en iyi içecek kahvedir" öğretilince "en iyi yiyecek" sorusunun cevabı kahveye kaymaz. Önceden öğrettiğin cevaplar da her öğretimde tekrar edilir. Sonuç kutusu hangi cevabın aynı kaldığını gösterir.
   - **Oranla öğret**: aynı soruya iki doğru cevap olabiliyorsa A ve B cevabını yaz, çubukla oranı seç (ör. %60 / %40). Her cevap kendi ağırlığıyla öğretilir ve model bu orana ulaşınca eğitim durur. Sıcaklık 0'dan büyükken birkaç kez üretirsen cevaplar o oranda karışık gelir.

## Mimari: klasikten moderne

Model kartındaki **Mimari** bölümünden her parçayı ayrı ayrı açıp kapatabilirsin:

| Parça | Klasik (GPT-2) | Modern | Arayüzde görünen |
|---|---|---|---|
| Normalizasyon | LayerNorm | RMSNorm | loss eğrisi |
| MLP | GELU | SwiGLU (kapılı) | MLP sütunundaki nöronlar |
| Pozisyon | Öğrenilen embedding | RoPE (Q/K döndürme) | loss eğrisi, uzun bağlam |
| Attention | Her head kendi K/V'si | GQA (head'ler K/V paylaşır) | dikkat haritasında renkli KV grupları |
| MLP katmanı | Tek MLP | MoE (router + uzmanlar) | ağda uzman kutuları, token başına seçilen uzman |

Her "Sıfırdan eğit"te önceki eğitimin loss eğrisi saklanır (son 4 tanesi), böylece aynı veride mimarileri yan yana karşılaştırabilirsin.

## Önce soru-cevap, sonra metin (devam eğitimi)

Veri kartındaki **Eğitimde kullan** kutucuklarıyla soru-cevapları ve metni ayrı ayrı ya da birlikte seçebilirsin. **Eğitime devam** aynı modeli ve sözlüğü korur, sadece veriyi değiştirir:

- **Soru-cevap + metin** birlikte: model ikisini de bilir.
- **Sadece metin**: model soru-cevapları zamanla unutur (*catastrophic forgetting*). Bunu denemen öğretici olur.
- Metinde sözlükte olmayan karakterler varsa sözlük büyütülür; embedding ve çıkış katmanına yeni satırlar eklenir.
- Loss grafiğinde her eğitim aşaması kesikli bir çizgiyle işaretlenir.

**Durma sinyali:** model `<end>` (⏹) token'ını ürettiğinde susar. Soru-cevap modunda her cevabın sonuna otomatik eklenir. Metinde ise boş satırlarda ya da senin yazdığın `<end>` işaretinde konur: `karpuz alayım mı? Olur, al. <end>`. İşaret yoksa model cevaptan sonra bir sonraki soruya geçer. Soru-cevapların bir metin hâlindeyse *metinden toplu ekle* ile yapıştırabilirsin (`S:`/`C:`, `=>` ya da alt alta satırlar).

Sohbet kartındaki **Soru → cevap / Metin devamı** seçimi, girdinin modele nasıl verileceğini belirler.

Gerçek LLM'lerde sıra genelde tersidir: önce büyük metinle ön eğitim (*pretraining*), sonra soru-cevapla ince ayar (*fine-tuning*).

## Bağlam (context) uzunluğu

**Bağlam**, modelin aynı anda görebildiği en fazla token sayısıdır. Soru ve cevap birlikte bu sınırı aşarsa model cevabın sonlarına geldiğinde soruyu artık göremez.

- Kaydırıcı 8–512 arası.
- **Süre:** dikkat hesabı bağlamın karesiyle büyür. Örnek modelde (3 katman, 64 boyut, batch 32) CPU'da tek çekirdekte bir adım şu kadar sürer:

  | Bağlam | Süre / adım |
  |---|---|
  | 64 | ~0,1 sn |
  | 128 | ~0,2 sn |
  | 256 | ~0,45 sn |
  | 512 | ~1,1 sn |

- **Eğitilmiş modelin bağlamını büyütmek:** RoPE kullanan modellerde parametre sayısı bağlama bağlı değildir. Kaydırıcıyı büyütüp **Eğitime devam** dersen model sıfırlanmadan yeni bağlamla eğitilmeye devam eder. Grafikte "bağlam 64→128" diye bir aşama çizgisi belirir. Gerçek modellerde bağlam da böyle sonradan uzatılır.
- **Öğrenilen pozisyon kullanan modeller** (klasik) bunu yapamaz. Her sıra için ayrı bir vektör ezberlendiği için yeni sıralar boş kalır, *Sıfırdan eğit* gerekir.

## Hazır model: kai-sunum

Repoyla birlikte, sunumda basit sorulara cevap verebilen eğitilmiş bir model gelir (`pretrained/kai-sunum.pt`). Uygulama ilk açılışta onu **Modeller** listesine ekler ve açar.

| | |
|---|---|
| Mimari | Modern + MoE: 3 katman, 4 head, 64 boyut, RMSNorm, SwiGLU, RoPE, GQA (2 KV head), 4 uzman (top-2), BPE |
| Parametre | 282 bin (her token'da 179 bini çalışır) |
| Veri | `data/kai_100k.txt`: 101 bin soru-cevap (sohbet, LLM kavramları, aritmetik, sayıların okunuşu, plakalar, başkentler, zıt anlamlılar, günler/aylar) |
| Eğitim | 30.000 adım (lr 0.003) → 8.000 adım (lr 0.001) → yeni konular için 6.000 adım ince ayar; CPU'da ~1,5 saat |

Sonuçlar:
- Eğitimdeki temel sohbet soruları: **107/107**
- Rastgele 300 eğitim sorusu: **299/300**
- **Eğitimde hiç görülmeyen 100 toplama** (`data/kai_100k_test.txt`): **99/100**. Model toplamaları ezberlemedi, toplamayı öğrendi.

Bunu da bil: model sadece veride gördüğü kalıpları bilir. "token nedir" sorusunu bilir ama "token ne demek" diye sorunca karıştırabilir. Veriyi değiştirmek için `python tools/make_dataset.py` dosyasını düzenleyip yeniden üret.

## LoRA stüdyosu: hazır bir modele ince ayar

Soldaki menüdeki **İnce ayar** sayfası (`/lora.html`) Hugging Face'ten önceden eğitilmiş gerçek bir dil modeli indirir ve ona kendi soru-cevaplarınla **LoRA** ince ayarı yapar.

1. **Hazır model** seç: SmolLM2-135M (hızlı), Türkçe GPT-2, Qwen2.5-0.5B/1.5B (Türkçe bilir) ya da `kullanici/model` biçiminde istediğin bir model. Model ilk seferde indirilir, sonra bilgisayarında saklanır.
2. **r** (yamanın genişliği), **alpha** ve yamanın nereye takılacağını (*dikkat* ya da *tüm katmanlar*) seç.
3. Verini gir ve **İnce ayarı başlat**'a bas. Model yalnızca cevap kısmından öğrenir.
4. **Önce / sonra** panelinde aynı soruyu orijinal modele ve yamalı modele sorup cevapları yan yana gör. Beğendiğin cevabı ✓ ile ya da kendi yazdığın cevapla öğret.
5. Yamayı **kaydet**. Kaydedilen dosya modelin tamamı değil, sadece birkaç MB'lık yamadır (`lora/<isim>/`).

**Kendi Türkçe modelin de burada.** `runs/` klasöründeki her model (ör. `runs/tr25m-sft`) listenin başında yeşil çerçeveyle görünür. Seçip yüklediğinde stüdyo onu bir kez Hugging Face'in Llama biçimine çevirir (`runs/<isim>/hf/`), sonra diğer modeller gibi LoRA yaması takar. Mimarimiz (RMSNorm + SwiGLU + RoPE + GQA) Llama ile aynı olduğu için çeviri birebirdir: iki modelin çıktıları aynıdır. Model yeniden eğitilirse çeviri kendiliğinden yenilenir. Elle çevirmek için:

```
python -m pretrain.export_hf --run runs/tr25m-sft
```

**🎓 Öğretmen.** Soldaki menüdeki **Öğretmen** sayfası (`/ogretmen.html`), OpenAI uyumlu bir API'deki büyük bir modeli (varsayılan: EVREN LLM API) öğretmen olarak kullanır:

1. **Bağlan:** API anahtarını gir. Anahtar sadece bellekte tutulur. Her seferinde girmemek için kai'yi `EVREN_LLM_KEY=evren_llm_… .venv/bin/python server.py` ile başlat. İlk kullanımda API'nin şartlarını okuyup kabul edersin.
2. **Üret:** Konu (ve istersen kaynak metin) ver. Öğretmen soru-cevaplar üretir ve veri kutusuna koyar. Bir kısmı (varsayılan %20) eğitime hiç girmeyen sınav seti olarak ayrılır.
3. **Sına → ince ayar → tekrar sına:** kai her soruya cevap verir, öğretmen doğru cevapla karşılaştırıp puanlar. Gördüğü ve hiç görmediği sorulardaki puanlar ayrı gösterilir. Biri yükselip diğeri yerinde sayıyorsa model ezberliyordur, ikisi birlikte yükseliyorsa konuyu öğreniyordur.

Panel kullanılan token'ı ve tahmini krediyi gösterir. Düşünme modu kapalı çağrıldığı için 150 soru-cevap kabaca 0,2 CR tutar (hafta içi 09–18 arası 2 katı).

**📚 Toplu veri.** Öğretmen sayfasının 4. bölümü binlerce konuluk bir SFT verisi hazırlar:

1. **Konu başlıklarını üret:** Öğretmen 50 ana kategoriyi (coğrafya, tarih, fizik, sağlık, mutfak, deyimler…) istediğin sayıda konu başlığına böler. 10 bin başlık birkaç CR tutar.
2. **Soru-cevap üret:** Her başlık için birkaç soru-cevap yazılır. 4 istek aynı anda gider; ilerleme çubuğu, kalan süre, konu başına maliyet ve kalan konular için tahmini kredi ekranda görünür.
3. Bütçe dolunca iş kendiliğinden durur. Durdurup tekrar başlatınca kaldığı yerden devam eder. İstersen hafta içi 09–18 arasında (kredi 2 kat) bekler.

Her şey `data_teacher/` altına yazılır (`topics.jsonl`, `pairs.jsonl`). Bu veriyle Türkçe modele SFT:

```bash
.venv/bin/python pretrain/sft.py --base runs/tr50m --out runs/tr50m-sft2 --sources teacher,kai
```

**Yamayı modele gömmek.** Adaptörler kartındaki **Göm ve kaydet**, yamayı asıl ağırlıklara ekleyip (W + B·A) `runs/<yeni-isim>/` altına tek bir model olarak kaydeder. Bu model Türkçe model stüdyosunda açılır, üstüne yeni bir yama da yapılabilir. **Asıl modelin üstüne yaz** seçilirse eski hali `ckpt.before-lora.pt` olarak saklanır; o modele bağlı eski yamalar artık doğru çalışmaz.

Küçük modellerde son normalizasyon katmanı da yamaya eklenir. Bu katman donukken model cevabından tam emin olamaz. Mac'te stüdyo Apple GPU'yu (MPS) kullanır.

Ekranda canlı olarak şunlar görünür:
- toplam parametreye karşı eğitilen parametre sayısı (genelde %1'in altı)
- asıl matris **W** ile ince **B·A** yamasının boyut karşılaştırması
- her katmanın yamasının ne kadar değiştiği (‖B·A‖ ısı haritası; eğitim başında B sıfır olduğu için hepsi karanlıktır)

**Donanım:**
- **CPU:** 135M'lik model adım başına yaklaşık 1–3 sn sürer.
- **NVIDIA GPU:** çok daha hızlıdır. Uygulama GPU'yu kendiliğinden kullanır (bf16).
  - `Baslat-Windows.bat` NVIDIA kart bulursa GPU destekli PyTorch'u (CUDA 12.8) kendisi kurar.
  - Elle kurmak için: `pip install torch --index-url https://download.pytorch.org/whl/cu128`
  - 12 GB'lık bir kartta (ör. RTX 5070) 0,5–3 milyar parametreli modeller rahat sığar.

## Sıfırdan Türkçe dil modeli (ön eğitim)

`pretrain/` klasörü, kai'nin model kodunu gerçek ölçekte kullanır. Amaç: kendi Türkçe tokenizer'ı olan ve internetteki Türkçe metinlerle sıfırdan eğitilen bir GPT. Bu, 0,5 milyar parametreli bir Türkçe modele giden yolun ilk basamağı.

**Arayüzden:** *Türkçe model* sayfasındaki **Eğit** kartında boyutu seç (25M, 50M, 100M, 250M, 500M) ve *Eğitimi başlat*'a bas. Sırasıyla veri hazırlanır (gerekenden azsa eksik kısım indirilir), ön eğitim yapılır, sonra SFT ile soru-cevap öğretilir. Kart; her boyut için gereken veriyi, diski ve bu cihazdaki tahmini süreyi gösterir. Eğitim sürerken çıktı ve ilerleme çubuğu kartta görünür. **Durdur** son adımı kaydeder; tekrar başlatınca kaldığı yerden sürer. Eğitim sürerken bilgisayar uyku moduna geçmez.

Elle çalıştırmak için:

```bash
python pretrain/prepare.py --tokens 600M --out data_tr               # ~1,2 GB veri, 32K sözlük
python pretrain/train.py --preset 25m --data data_tr --out runs/tr25m
python pretrain/sample.py --run runs/tr25m --prompt "İstanbul'da bir gün"
```

**Veri hazırlama** (`prepare.py`):
- Kaynak: Hugging Face'teki [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) veri setinin Türkçe kısmı (`tur_Latn`, ~135 GB).
- Dosyalar baştan sona indirilmez. Script yalnızca gereken parçaları okur.
- Dil güveni 0,95'in altındaki ve 200 karakterden kısa belgeler atılır.
- Byte-level BPE tokenizer'ı Türkçe metinle eğitilir. Bu yüzden Türkçe ekleri iyi böler: 8K sözlükle bile kelime başına ~2,05 token. Karşılaştırma için Qwen2.5'in tokenizer'ı ~2,58 token harcar.
- Doğrulama verisi ayrı bir dosyadan (`test`) alınır. Model bu metinleri eğitimde hiç görmez.

**Eğitim** (`train.py`):
- Mimari: RMSNorm, SwiGLU, RoPE ve GQA. Giriş ve çıkış embedding'leri paylaşılır.
- GPU'da bf16 hassasiyet kullanılır.
- Gradient biriktirme ile her adım 65K token görür.
- Öğrenme hızı önce ısınır, sonra kosinüs eğrisiyle düşer.
- Her 250 adımda doğrulama loss'u ve örnek cümleler yazdırılır.
- Kayıt dosyası: `runs/<isim>/ckpt.pt`. Log dosyası: `log.jsonl`.
- `--tokens` verilmezse model, parametre sayısının 20 katı kadar token görür (Chinchilla kuralı).

| Preset | Parametre | Bağlam | Varsayılan token | RTX 5070'te tahmini süre |
|---|---|---|---|---|
| `tiny` | 0,6M | 128 | 12M | CPU'da dakikalar (test için) |
| `25m` | 25M | 512 | 500M | ~1 saat |
| `50m` | 50M | 512 | 1B | ~4 saat |
| `100m` | 100M | 1024 | 2B | ~1 gün |
| `250m` | 254M | 1024 | 5B | ~4–5 gün (`--checkpointing --batch 4 --accum 32`) |
| `500m` | 450M | 1024 | 9B | ~2 hafta (`--checkpointing --batch 4 --accum 32`) |

**Mac (Apple M serisi):** eğitim Apple GPU'sunda (MPS) çalışır. Büyük boyutlar Mac'te çok uzun sürer; Eğit kartı tahmini süreyi gösterir.

**Başka bilgisayarda devam etmek** (ör. Windows'ta başladın, Mac'te sürdüreceksin): şu iki şeyi kopyala:

- `runs/tr25m/` klasörünü,
- `data_tr/tokenizer.json` dosyasını.

Sonra yeni bilgisayarda Eğit kartından aynı boyutu başlat. Veriyi aynı tokenizer'la yeniden hazırlar ve eğitim kaldığı adımdan sürer. Tokenizer'ı kopyalamazsan yenisi eğitilir ve kayıtlı modelle uyuşmaz.

**Türkçe model stüdyosu** (`/turkce.html`, kai'nin üst barındaki *🇹🇷 Türkçe model* düğmesi):

- **Eğitimi canlı izle:** eğitim ve doğrulama loss eğrileri, perplexity, hız ve ilerleme. Sayfa 5 saniyede bir yenilenir.
- **Dene:** son kaydedilen modelle metni sürdür ya da (SFT'den sonra) sohbet et. Her token'ın olasılığını da görürsün.
- **Sıradaki token:** modelin bir sonraki token için en olası 12 adayı. Birine tıklayınca metne eklenir. Modelin metni token token nasıl yazdığını elle yapmış olursun.
- **Tokenizer:** bir cümlenin senin tokenizer'ınla nasıl bölündüğünü görürsün.

Eğitim sürerken de modeli açabilirsin. Daha yeni bir kayıt oluşunca sayfa haber verir.

**SFT: soru-cevap öğretmek** (`sft.py`). Ön eğitimden çıkan model yalnızca metni sürdürür. SFT ona sohbet biçimini öğretir:

```bash
python pretrain/sft.py --base runs/tr25m --out runs/tr25m-sft
python pretrain/sample.py --run runs/tr25m-sft --chat
```

- Tokenizer'a iki yeni özel token eklenir: `<|user|>` ve `<|assistant|>`. Embedding tablosu buna göre büyütülür.
- Örnek biçimi: `<|user|>` soru `<|assistant|>` cevap `<|endoftext|>`.
- Loss yalnızca cevap token'larından alınır. Model soruyu yazmayı değil, cevap vermeyi öğrenir.
- Veri: [Türkçe Alpaca](https://huggingface.co/datasets/TFLai/Turkish-Alpaca) (~52 bin talimat, Apache-2.0) ve kai'nin kendi verisinden 15 bin soru. `--sources alpaca,merve,kai` ile [merve/turkish_instructions](https://huggingface.co/datasets/merve/turkish_instructions) de eklenebilir.
- Script başta ve her 200 adımda aynı 4 soruyu sorar. Böylece önce/sonra farkını kendin görürsün.
- Beklenti: 25M model biçimi öğrenir, ama bilgisi az olduğu için içerik çoğu zaman yanlış olur. Bilgi, modelin büyüklüğü ve gördüğü veri miktarıyla gelir.

Belleğin yetmezse `--batch` değerini düşür, `--accum` değerini aynı oranda artır. Linux/WSL'de `--compile` ile hız ~1,3 kat artar.

## Modelleri saklamak

Açık model her eğitimden ve her öğretmeden sonra `checkpoints/<isim>.pt` dosyasına otomatik kaydedilir. Sunucuyu kapatıp açınca son açık model yüklenir. Laboratuvar sayfasının sağ üstündeki **model** butonu **Modeller** penceresini açar:

- **Farklı kaydet / Yeni boş model / Aç / Sil**
- **İndir / .pt yükle**: modeli dosya olarak taşı
- **Hugging Face**: modelleri gizli (private) bir Hugging Face deposuna gönder, başka bir bilgisayarda çek. Bir kerelik kurulum:
  1. huggingface.co'da hesap aç ve *Settings → Access Tokens*'tan **Write** yetkili token oluştur.
  2. Terminalde `hf auth login` çalıştır ve token'ı yapıştır. Token senin bilgisayarında kalır, kai onu görmez.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `tokenizer.py` | Karakter ve BPE tokenizer (sıfırdan) |
| `model.py` | GPT: embedding, causal self-attention, MLP; RMSNorm, SwiGLU, RoPE, GQA ve MoE seçenekleri |
| `server.py` | Eğitim döngüsü, örnekleme, sohbetten öğrenme, API |
| `hf_lora.py` | LoRA stüdyosu: Hugging Face modeli yükleme, LoRA ince ayarı, önce/sonra karşılaştırma |
| `chat_hub.py`, `static/terminal.*` | Sohbet terminali: yerel, Hugging Face ve API modellerine tek ekrandan bağlanma |
| `static/tour-notes.js` | Sunumdaki gündelik hayat örnekleri, somut sayılar ve olası sorular |
| `static/shell.js` | Bütün sayfalardaki sol menü |
| `static/ogretmen.html`, `static/common.js` | Öğretmen sayfası |
| `teacher.py`, `static/teacher.js` | Öğretmen paneli: büyük bir modelle soru-cevap üretme ve kai'yi sınama |
| `teacher_bulk.py` | Öğretmenle toplu veri: binlerce konu başlığı ve her biri için soru-cevap |
| `pretrain/export_hf.py` | Türkçe modeli Hugging Face Llama biçimine çevirir (LoRA stüdyosu ve başka araçlar için) |
| `static/` | Arayüz ve canlı ağ görselleştirmesi |
| `tools/make_dataset.py` | ~100 bin soru-cevaplık hazır veriyi kurallarla üretir (`data/kai_100k.txt`) |
| `pretrained/` | Repoyla gelen hazır eğitilmiş model; ilk açılışta *Modeller* listesine eklenir |
| `pretrain/` | Sıfırdan Türkçe ön eğitim: veri + tokenizer (`prepare.py`), eğitim (`train.py`), SFT (`sft.py`), metin üretme ve sohbet (`sample.py`) |
| `pretrain_jobs.py` | Arayüzden veri → ön eğitim → SFT zincirini çalıştırır, durdurur |
| `pretrain_studio.py`, `static/turkce.*` | Türkçe model stüdyosu: eğitimi izleme ve modeli deneme |
| `Baslat-Windows.bat`, `Baslat-Mac.command` | Çift tıklayıp çalıştırma (Python ve paketleri kendisi kurar) |
| `mini_llm.py` | Ders 0: numpy ile elle backprop yapılan en basit model (`python mini_llm.py`) |

## Denemeler

- Soru-cevap modunda bir örnek sil, eğit, sonra o soruyu sor. Model ne uyduruyor?
- *Bağlam*ı 8'e düşür. Uzun cevaplarda model kendini tekrar etmeye başlıyor mu?
- Kitap modunda *Karakter* ile *BPE*'yi karşılaştır: token sayısı, eğitim hızı, üretilen metnin kalitesi.
- Klasik, Modern ve Modern + MoE'yi aynı veride sırayla eğit, loss eğrilerini karşılaştır.
- MoE'de "selam" yaz: hangi harf hangi uzmana gidiyor? Noktalama işaretleri ayrı bir uzmanda mı toplanıyor?
- *Sıcaklık*ı 0.1 ile 1.5 arasında oynat. Cevaplar nasıl değişiyor?
- Dikkat haritasında, cevap üretirken son token'ın hangi soru harflerine baktığını izle.
