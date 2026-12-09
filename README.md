# kai

Sıfırdan yazılmış, küçük ama **gerçek** bir GPT. Kendi verinle eğitirsin, konuşursun, yanlış cevabı düzeltirsin; bu sırada sinir ağının içinde hangi nöronların yandığını canlı izlersin.

![mimari](https://img.shields.io/badge/mimari-GPT%20(Transformer)-7c3aed) ![framework](https://img.shields.io/badge/PyTorch-CPU-0891b2)

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

Tarayıcıda aç: http://127.0.0.1:5000

## Nasıl kullanılır

1. **Veri**: *Soru → Cevap* çiftleri gir ya da *Metin / Kitap* modunda bir `.txt` yükle.
2. **Tokenizer**: *Karakter* ya da *BPE*. Metnin nasıl token'lara bölündüğünü ve modelin tam olarak neyi tahmin etmeyi öğrendiğini (girdi → hedef) gör.
3. **Model**: bağlam uzunluğu, katman, head ve embedding boyutunu seç.
4. **Eğit**: loss eğrisi düşerken ağ canlı güncellenir.
5. **Konuş ve öğret**: bir şey yaz, model 3 cevap üretsin. Doğru olanı seç ya da doğrusunu yaz: model o örnekle gerçekten fine-tune edilir ve cevabın olasılığının nasıl değiştiğini görürsün.

Model her eğitimden sonra `checkpoints/kai.pt` dosyasına kaydedilir. Sunucu yeniden başlatılınca kaldığı yerden devam eder.

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `tokenizer.py` | Karakter ve BPE tokenizer (sıfırdan) |
| `model.py` | GPT: embedding, causal self-attention, MLP, LayerNorm |
| `server.py` | Eğitim döngüsü, örnekleme, sohbetten öğrenme, API |
| `static/` | Arayüz ve canlı ağ görselleştirmesi |
| `mini_llm.py` | Ders 0: numpy ile elle backprop yapılan en basit model (`python mini_llm.py`) |

## Denemeler

- Soru-cevap modunda bir örnek sil, eğit, sonra o soruyu sor. Model ne uyduruyor?
- *Bağlam*ı 8'e düşür. Uzun cevaplarda model kendini tekrar etmeye başlıyor mu?
- Kitap modunda *Karakter* ile *BPE*'yi karşılaştır: token sayısı, eğitim hızı, üretilen metnin kalitesi.
- *Sıcaklık*ı 0.1 ile 1.5 arasında oynat. Cevaplar nasıl değişiyor?
- Dikkat haritasında, cevap üretirken son token'ın hangi soru harflerine baktığını izle.
