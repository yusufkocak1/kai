const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function netRegion(id) {
  const canvas = $("netCanvas").getBoundingClientRect();
  if (id === "tokens") return new DOMRect(canvas.left + 8, canvas.top + 4, 100, canvas.height - 8);
  const col = net.columns.find((c) => c.id === id || (id === "mlp" && c.id.startsWith("mlp")));
  if (!col) return canvas;
  const xs = col.nodes.map((n) => n.x);
  const extra = col.out ? 130 : 0;
  const left = Math.min(...xs) - 22, right = Math.max(...xs) + 22 + extra;
  return new DOMRect(canvas.left + left, canvas.top + 4, right - left, canvas.height - 8);
}

function unionRect(...els) {
  const rects = els.filter(Boolean).map((e) => e.getBoundingClientRect()).filter((r) => r.width && r.height);
  if (!rects.length) return null;
  const l = Math.min(...rects.map((r) => r.left)), t = Math.min(...rects.map((r) => r.top));
  const r = Math.max(...rects.map((r) => r.right)), b = Math.max(...rects.map((r) => r.bottom));
  return new DOMRect(l, t, r - l, b - t);
}

async function typePrompt(text) {
  const input = $("promptInput");
  input.value = "";
  input.focus();
  for (const ch of text) {
    input.value += ch;
    input.dispatchEvent(new Event("input"));
    await sleep(260);
  }
  input.blur();
}

function needsModel() {
  return S.trained ? "" : `<div class="tour-warn">Bu adımı canlı görmek için önce bir model eğitilmiş olmalı. "Eğitim" bölümüne dönüp eğitimi başlatabilirsin.</div>`;
}

const TOUR = [
  {
    chapter: "Giriş",
    title: "Dil modeli nedir?",
    body: () => `<p>ChatGPT gibi bir <b>büyük dil modeli (LLM)</b> aslında tek bir şey yapar: <b>bir metnin devamında sıradaki parçanın ne olacağını tahmin eder.</b></p>
      <p>"Bugün hava çok…" dediğinde aklına "güzel" gelir, değil mi? Model de aynısını yapar; sadece bunu milyarlarca örnekten öğrenmiştir.</p>
      <p>Bu ekrandaki <b>kai</b>, ChatGPT ile aynı mimariye sahip ama çok küçük bir model. Onu birlikte sıfırdan eğiteceğiz.</p>`,
  },
  {
    chapter: "Giriş",
    title: "Yol haritası",
    body: () => `<div class="tour-flow">
        <span>1. Veri</span><i>→</i><span>2. Tokenizer</span><i>→</i><span>3. Model</span><i>→</i><span>4. Eğitim</span><i>→</i><span>5. Kullanım</span>
      </div>
      <p>Bir çocuğa konuşmayı öğretmeye benzer: önce ona örnekler gösterirsin (<b>veri</b>), kelimeleri tanımayı öğretirsin (<b>tokenizer</b>), bir beyni vardır (<b>model</b>), tekrar tekrar deneyip hatalarından öğrenir (<b>eğitim</b>) ve sonunda konuşur (<b>kullanım</b>).</p>`,
  },
  {
    chapter: "Veri",
    target: () => $("modeSeg").closest(".card"),
    title: "Veri: modelin tek öğretmeni",
    body: () => `<p>Model sadece gösterdiğimiz şeyi öğrenir. Ona bilgi "yüklenmez"; örneklere bakıp <b>kalıpları</b> kendisi çıkarır.</p>
      <p>İki tür veri verebiliriz:</p>
      <ul><li><b>Soru → Cevap:</b> "selam → aleykümselam" gibi çiftler. Sohbet etmeyi öğretir.</li>
      <li><b>Metin / Kitap:</b> düz yazı. Model yazının nasıl devam ettiğini öğrenir.</li></ul>
      <p>Gerçek LLM'ler önce internetteki trilyonlarca kelimelik metinle, sonra soru-cevap örnekleriyle eğitilir.</p>`,
    action: { label: "Soru → Cevap'ı göster", run: () => setMode("pairs", false) },
  },
  {
    chapter: "Veri",
    target: () => $("pairList"),
    title: "Örnekler ve durma işareti",
    body: () => `<p>Her satır bir örnek. Model bunları aslında tek bir uzun yazı olarak görür:</p>
      <p class="tour-code">selam<b>→</b>aleykümselam<b>⏹</b></p>
      <p><b>→</b> "soru bitti, cevap başlıyor" demek. <b>⏹</b> ise <b>"burada sus"</b> işareti. Model bunu da öğrenir; cevabı bitirince ⏹ üretir ve durur. Bu işaret olmasaydı konuşmaya sonsuza kadar devam ederdi.</p>`,
  },
  {
    chapter: "Tokenizer",
    target: () => $("tokSeg").closest(".card"),
    title: "Tokenizer: metni sayıya çevirmek",
    body: () => `<p>Bilgisayar harf ya da kelime bilmez, sadece <b>sayı</b> bilir. Tokenizer metni küçük parçalara (<b>token</b>) böler ve her parçaya bir numara verir.</p>
      <p class="tour-code">s → 47 &nbsp; e → 31 &nbsp; l → 40 &nbsp; a → 26 &nbsp; m → 41</p>
      <p>Modelin gördüğü tek şey bu numaralardır. "Sözlük" kutusundaki sayı, modelin tanıdığı farklı parça sayısıdır.</p>`,
    action: { label: "Harf harf böl", run: () => setTokenizer("char") },
  },
  {
    chapter: "Tokenizer",
    target: () => $("tokPreview"),
    title: "Token'lar",
    body: () => `<p>Her renkli kutu bir token. <b>Aynı renk = aynı numara.</b> Fareyle üzerine gelince numarasını görebilirsin.</p>
      <p>· işareti boşluk, ⏹ ise durma token'ı.</p>`,
  },
  {
    chapter: "Tokenizer",
    target: () => $("tokSeg"),
    title: "BPE: akıllı parçalama",
    body: () => `<p>Harf harf bölmek çok uzun diziler üretir. <b>BPE</b> metinde sık yan yana gelen harfleri birleştirip tek parça yapar: "m" + "ış" → "mış", " " + "kedi" → "·kedi".</p>
      <p>GPT, Llama gibi bütün büyük modeller bu yöntemi kullanır. Böylece aynı yazı daha az token'la ifade edilir ve model daha uzun metni bir anda görebilir.</p>`,
    action: { label: "BPE'yi dene", run: () => setTokenizer("bpe"), undo: { label: "Harfe geri dön", run: () => setTokenizer("char") } },
  },
  {
    chapter: "Tokenizer",
    target: () => $("windowView"),
    title: "Modelin tek görevi",
    body: () => `<p>İşte eğitimin kalbi. Üst satır modele verilen girdi, alt satır beklenen cevap. Alt satır, üst satırın <b>bir adım kaymış</b> hâli.</p>
      <p>Yani her konumda soru hep aynı: <b>"Buraya kadar bunları gördün, sırada ne var?"</b></p>
      <p>ChatGPT de tam olarak bunu öğrenerek eğitildi; sadece milyarlarca kez.</p>`,
  },
  {
    chapter: "Model",
    target: () => $("block").closest(".card"),
    title: "Modelin beyni: Transformer",
    body: () => `<ul>
      <li><b>Bağlam:</b> modelin aynı anda görebildiği token sayısı; kısa süreli hafızası. ChatGPT'de yüz binlerce.</li>
      <li><b>Katman:</b> bilginin üst üste kaç kez işlendiği. Her katman biraz daha soyut bir şey anlar.</li>
      <li><b>Embedding:</b> her token'ı temsil eden sayı listesinin uzunluğu. "kedi" ile "köpek" bu listelerde birbirine yakın durmayı öğrenir.</li>
      <li><b>Head:</b> dikkat "gözleri". Her biri metnin farklı bir yerine bakabilir.</li></ul>`,
  },
  {
    chapter: "Model",
    target: () => $("paramHint"),
    title: "Parametre nedir?",
    body: () => `<p>Model aslında <b>milyonlarca küçük ayar düğmesinden</b> oluşur. Her düğme bir sayıdır ve bunlara <b>parametre</b> denir.</p>
      <p>Bizim modelde yaklaşık 30 bin düğme var. GPT-2'de 124 milyon, bugünün büyük modellerinde yüz milyarlarca.</p>
      <p><b>Eğitim = bu düğmeleri, tahminler doğru çıkacak şekilde azar azar çevirmek.</b></p>`,
  },
  {
    chapter: "Eğitim",
    target: () => $("trainReset").closest(".card"),
    title: "Eğitim nasıl çalışır?",
    body: () => `<p>Model bir tahmin yapar, doğru cevapla karşılaştırır, ne kadar yanıldığını ölçer ve düğmeleri <b>hatayı azaltacak yöne</b> biraz çevirir. Bu binlerce kez tekrarlanır.</p>
      <ul><li><b>Adım:</b> bu döngünün kaç kez tekrarlanacağı.</li>
      <li><b>Öğrenme hızı:</b> her seferinde düğmelerin ne kadar çevrileceği. Çok büyükse savrulur, çok küçükse öğrenmesi çok uzun sürer.</li>
      <li><b>Batch:</b> bir adımda aynı anda bakılan örnek sayısı.</li></ul>`,
    action: {
      label: () => (S.trained ? "Sıfırdan yeniden eğit" : "Eğitimi başlat"),
      run: () => train(true),
    },
  },
  {
    chapter: "Eğitim",
    target: () => $("lossChart"),
    title: "Loss: hata puanı",
    body: () => `<p><b>Loss</b>, modelin ne kadar yanıldığını gösteren tek bir sayı. Başta model hiçbir şey bilmez ve rastgele tahmin eder; loss yüksektir (yaklaşık 4–5).</p>
      <p>Eğri aşağı indikçe model öğreniyor demektir. Eğri düzleştiğinde öğrenebileceğinin çoğunu öğrenmiştir.</p>`,
  },
  {
    chapter: "Eğitim",
    target: () => document.querySelector(".probe"),
    title: "Öğrenmeyi canlı izle",
    body: () => `<p>Eğitim sırasında modele düzenli olarak aynı soru soruluyor. İlk adımlarda anlamsız harfler çıkar, sonra kelimeler belirir, en sonunda doğru cevap gelir.</p>
      <p>Hiç kimse modele "aleykümselam" demesini söylemedi; bunu örneklerden kendisi çıkardı.</p>`,
  },
  {
    chapter: "Sinir ağı",
    target: () => $("netCanvas"),
    title: "Modelin içine bakalım",
    body: () => `<p>Bu, modelin içinin canlı görüntüsü. Sinyal <b>soldan sağa</b> akar: yazdığın metin → sayılar → katmanlar → sıradaki token.</p>
      <ul><li><b>Noktalar</b> nöron: <span class="tour-pos">mavi</span> pozitif, <span class="tour-neg">pembe</span> negatif. Parlak olanlar o an aktif.</li>
      <li><b>Çizgiler</b>, sinyalin en güçlü aktığı bağlantılar.</li></ul>
      ${needsModel()}`,
    action: { label: "\"selam\" yaz", run: () => typePrompt("selam") },
  },
  {
    chapter: "Sinir ağı",
    target: () => netRegion("tokens"),
    title: "Bağlam",
    body: () => `<p>Modelin şu an "gördüğü" token'lar. En alttaki parlak olan son token; model onun <b>arkasından</b> ne geleceğini tahmin ediyor.</p>
      <p>Mor eğriler <b>dikkat (attention)</b>: model tahmin yaparken önceki token'lardan hangilerine baktığını gösteriyor.</p>`,
  },
  {
    chapter: "Sinir ağı",
    target: () => netRegion("emb"),
    title: "Embedding",
    body: () => `<p>Token numarası burada bir <b>sayı listesine</b> dönüşür. Bu liste token'ın "anlamını" temsil eder.</p>
      <p>Eğitim sırasında benzer işlevli token'ların listeleri birbirine benzemeye başlar. Model anlamı bu şekilde kodlar.</p>`,
  },
  {
    chapter: "Sinir ağı",
    target: () => netRegion("mlp"),
    title: "Katmanlar ve MLP",
    body: () => `<p>Her katmanda iki iş yapılır:</p>
      <ol><li><b>Dikkat:</b> token'lar birbirine bakıp bilgi alışverişi yapar ("selam" kelimesinin başında mıyız, sonunda mı?).</li>
      <li><b>MLP:</b> her token kendi başına "düşünür"; bu sütundaki nöronlar desenleri yakalar. Bazı nöronlar belirli harflerde ya da durumlarda yanar.</li></ol>
      <p>"selam" yazarken her harfte farklı nöronların yandığını izleyebilirsin.</p>`,
    action: { label: "Tekrar yaz", run: () => typePrompt("selam") },
  },
  {
    chapter: "Sinir ağı",
    target: () => $("attnView"),
    title: "Dikkat haritası",
    body: () => `<p>Satırlar dikkat "gözleri" (head), sütunlar bağlamdaki token'lar. Renk ne kadar parlaksa, son token o token'a o kadar çok bakıyor.</p>
      <p>Örneğin model cevabın ortasındayken genelde sorunun ilgili harflerine bakar; cevabı oradan "kopyalamayı" öğrenmiştir.</p>`,
  },
  {
    chapter: "Sinir ağı",
    target: () => $("nextBars"),
    title: "Çıktı: bir olasılık dağılımı",
    body: () => `<p>Model tek bir cevap vermez; sözlüğündeki <b>her token için bir olasılık</b> verir. "a %98, e %1, …" gibi.</p>
      <p>Biz bunlardan birini seçeriz, metne ekleriz ve aynı işlemi tekrarlarız. Uzun cevaplar bu şekilde <b>token token</b> üretilir; ChatGPT'nin yazarken kelimelerin tek tek gelmesinin sebebi bu.</p>`,
  },
  {
    chapter: "Sohbet",
    target: () => document.querySelector(".prompt-row"),
    title: "Cevap üretmek",
    body: () => `<p>Modelden 3 farklı cevap isteyelim. Her cevap, az önceki "tahmin et, seç, ekle" döngüsüyle harf harf yazılır.</p>${needsModel()}`,
    action: {
      label: "\"selam\" için 3 cevap üret",
      run: async () => { await typePrompt("selam"); await sleep(300); generate(); },
    },
  },
  {
    chapter: "Sohbet",
    target: () => $("candidates"),
    title: "Sıcaklık: yaratıcılık ayarı",
    body: () => `<p><b>Cevap 1</b> her adımda en olası token'ı seçer; en "güvenli" cevaptır.</p>
      <p>Diğerleri <b>zar atarak</b> seçilir. <b>Sıcaklık</b> bu zarın ne kadar serbest olduğunu belirler: düşükse hep aynı cevap gelir, yüksekse daha yaratıcı ama daha saçma cevaplar.</p>
      <p>"▶ ağda izle" cevabın her harfinde ağın nasıl yandığını tekrar oynatır.</p>`,
  },
  {
    chapter: "Sohbet",
    target: () => $("teachBox"),
    title: "Konuşarak öğretmek",
    body: () => `<p>Cevap yanlışsa doğrusunu yazıp <b>"Bunu öğret"</b>e basarsın ya da doğru olanın altında "✓ doğru bu"ya tıklarsın. Model o örnekle <b>gerçekten yeniden eğitilir</b> (fine-tuning) ve doğru cevabın olasılığının nasıl arttığını görürsün.</p>
      <p>ChatGPT gibi modeller de insanların "bu cevap daha iyi" dediği örneklerle ayrıca eğitilir; buna <b>RLHF</b> denir.</p>`,
  },
  {
    chapter: "Modern mimari",
    target: () => unionRect($("archPreset"), document.querySelector(".arch")),
    scrollTo: () => $("archPreset"),
    title: "Klasik model nedir?",
    body: () => `<p><b>Klasik model</b>, 2017'de çıkan Transformer'ın ve 2019'daki GPT-2'nin tarifidir. Her katmanda üç parça var:</p>
      <ul><li><b>LayerNorm:</b> her adımda sayıları ortalayıp ölçekler, böylece sayılar ne patlar ne de söner.</li>
      <li><b>GELU'lu MLP:</b> her nöron bir sayı hesaplar; GELU negatifleri yumuşakça kısan bir "eşik"tir.</li>
      <li><b>Öğrenilen pozisyon:</b> 1., 2., 3. sıra için ayrı birer vektör ezberlenir. Model eğitimde görmediği kadar uzun metni bu yüzden zor anlar.</li></ul>
      <p>Bu tarif hâlâ çalışıyor. "Modern" modeller iskeleti değiştirmeden bu üç parçayı daha iyileriyle değiştirdi.</p>`,
    action: { label: "Klasik'i seç", run: () => applyArchPreset("classic") },
  },
  {
    chapter: "Modern mimari",
    target: () => unionRect($("archPreset"), document.querySelector(".arch"), $("archHint")),
    scrollTo: () => $("archPreset"),
    title: "Klasik ve modern",
    body: () => `<p><b>Modern model</b>, Llama, Qwen, DeepSeek gibi bugünkü modellerin tarifidir. İskelet aynı, üç parça değişti:</p>
      <ul><li><b>RMSNorm:</b> sayıları dengede tutan daha basit ve hızlı bir yöntem.</li>
      <li><b>SwiGLU:</b> nöronların önüne bir "kapı" koyar; kapı, sinyalin ne kadarının geçeceğine karar verir.</li>
      <li><b>RoPE:</b> kelimelerin sırasını, onları farklı açılarla "döndürerek" kodlar. Model böylece iki kelime arasındaki uzaklığı daha kolay anlar.</li></ul>`,
    action: { label: "Modern'i seç", run: () => applyArchPreset("modern") },
  },
  {
    chapter: "Modern mimari",
    target: () => $("kv").closest(".slider-row"),
    title: "GQA: ortak not defteri",
    body: () => `<p>Her dikkat "gözü" normalde kendi not defterini (K/V) tutar. Uzun metinlerde bu defterler çok yer kaplar.</p>
      <p><b>GQA</b>'da birkaç göz aynı defteri paylaşır. Hafıza ihtiyacı yarıya, dörtte bire iner ve kalite neredeyse aynı kalır. Dikkat haritasında aynı renk şeritli head'ler aynı defteri kullanıyor.</p>`,
  },
  {
    chapter: "Modern mimari",
    target: () => $("experts").closest(".slider-row"),
    title: "MoE: uzmanlar komitesi",
    body: () => `<p>Bir hastaneyi düşün: her hasta bütün doktorları dolaşmaz. Danışma (<b>router</b>) hastaya bakar ve onu ilgili 1–2 uzmana yönlendirir.</p>
      <p><b>MoE (Mixture of Experts)</b> de böyle çalışır: MLP katmanı birkaç "uzmana" bölünür ve her token sadece seçilen uzmanlardan geçer.</p>
      <p>Sonuç: model çok büyük olabilir ama her kelimede sadece küçük bir kısmı çalışır. DeepSeek ve Qwen gibi büyük açık modellerin çoğu bu yöntemi kullanıyor.</p>`,
    action: { label: "MoE'yi seç", run: () => applyArchPreset("moe") },
  },
  {
    chapter: "Modern mimari",
    target: () => (document.querySelector("#moeBox:not([hidden])") || $("netCanvas")),
    title: "Uzmanları görmek",
    body: () => `<p>MoE ayarıyla eğitilmiş bir modelde ağdaki MLP sütunu <b>U1, U2, U3…</b> diye kutulara bölünür. Seçilen uzmanların kutusu renkli çerçeveyle yanar.</p>
      <p>Aşağıdaki "Uzman yönlendirmesi" panelinde de her harfin hangi uzmana gittiği renkle gösterilir. Uzmanlar zamanla farklı türdeki token'larda uzmanlaşır.</p>
      ${S.trained && !document.querySelector("#moeBox:not([hidden])") ? `<div class="tour-warn">Şu anki model MoE değil. "MoE'yi seç" deyip sıfırdan eğitirsen kutular görünür.</div>` : ""}`,
    action: { label: "MoE ile eğit", run: () => { applyArchPreset("moe"); setTimeout(() => train(true), 600); } },
  },
  {
    chapter: "Saklama",
    target: () => $("modelBtn"),
    title: "Modeli saklamak",
    body: () => `<p>Eğitilen model, yani o 30 bin düğmenin son hâli, bir dosyaya kaydedilir. Yarın açtığında kaldığın yerden devam edersin.</p>
      <p>Modeller menüsünden modeli isimle saklayabilir, dosya olarak indirebilir ya da <b>Hugging Face</b>'e gönderebilirsin. Hugging Face, yapay zekâ modelleri için GitHub gibi bir şey.</p>`,
  },
  {
    chapter: "Fine-tuning",
    target: () => unionRect($("trainReset"), $("trainMore")),
    scrollTo: () => $("trainMore"),
    title: "Ön eğitim ve ince ayar",
    body: () => `<p>Büyük modeller iki aşamada eğitilir:</p>
      <ul><li><b>Ön eğitim (pre-training):</b> internetin büyük kısmını okuyup sıradaki kelimeyi tahmin etmeyi öğrenir. Okulda genel kültür almak gibi. Aylar sürer, milyonlarca dolar tutar.</li>
      <li><b>İnce ayar (fine-tuning):</b> hazır modeli alıp küçük ve özel bir veriyle biraz daha eğitmek. İşe girince şirketin işini öğrenmek gibi. Birkaç dakika ya da saat sürer.</li></ul>
      <p>Önemli nokta: ince ayarda model <b>sıfırdan başlamaz</b>, bildiklerinin üstüne ekler. Burada <b>"Sıfırdan eğit"</b> ön eğitimdir, <b>"Eğitime devam"</b> ise ince ayardır.</p>`,
  },
  {
    chapter: "Fine-tuning",
    target: () => $("trainMore"),
    title: "kai'de fine-tuning nasıl yapılır?",
    body: () => `<p>Üç yolu var:</p>
      <ul><li><b>Yeni veriyle devam:</b> veriye yeni soru-cevaplar ekle, öğrenme hızını düşür (0.001 gibi), <b>"Eğitime devam"</b>a bas. Grafikte yeni bir aşama çizgisi belirir.</li>
      <li><b>Konuşarak öğretme:</b> tek bir yanlış cevabı düzeltirsin, model o örnekle birkaç adım eğitilir. Buna <b>SFT</b> (gözetimli ince ayar) denir.</li>
      <li><b>3 cevaptan seçme:</b> "bu daha iyi" demek, ChatGPT'yi eğiten <b>RLHF / DPO</b> fikrinin minik bir hâlidir.</li></ul>
      <div class="tour-warn">Tuzak: sadece yeni veriyle eğitirsen model eskiyi unutur (<b>catastrophic forgetting</b>). Eski veriyi de karışımda tut ve öğrenme hızını küçük seç.</div>`,
  },
  {
    chapter: "Fine-tuning",
    title: "LoRA: modelin üstüne yama",
    body: () => `<p>kai küçük olduğu için ince ayarda <b>bütün</b> parametrelerini güncelliyoruz. 70 milyarlık bir modelde bu çok pahalı.</p>
      <p><b>LoRA</b> asıl ağırlıkları dondurur ve her katmanın yanına çok küçük iki matris ekler. Sadece onlar eğitilir. Parametrelerin %1'inden azı değişir, sonuç neredeyse aynı olur. Eğitilen "yama" birkaç MB tutar ve takılıp çıkarılabilir.</p>
      <p>Evdeki bir ekran kartıyla Llama veya Qwen'e ince ayar yapanlar çoğunlukla LoRA (ya da hafızayı daha da azaltan <b>QLoRA</b>) kullanır.</p>`,
  },
  {
    chapter: "Fine-tuning",
    target: () => ($("modelsModal").hidden ? $("modelBtn") : document.querySelector("#modelsModal .modal-card")),
    title: "Model içe aktarmak",
    body: () => `<p>Modeller menüsünden başkasının eğittiği bir kai modelini <b>.pt dosyası</b> olarak yükleyebilir ya da <b>Hugging Face</b>'ten çekebilirsin. Repoyla gelen <b>kai-sunum</b> modeli de böyle eklendi: 100 bin soru-cevapla eğitildi, sen onun üstüne ince ayar yapabilirsin.</p>
      <p>Llama veya GPT-2 gibi yabancı bir modeli doğrudan buraya alamayız. Bir model iki parçadır: <b>mimari</b> (tarif) ve <b>ağırlıklar</b> (sayılar). Sayılar ancak aynı tarife ve aynı tokenizer'a uyar.</p>
      <p>Gerçek dünyada akış şöyle: Hugging Face'ten hazır modeli indir → kendi verinle LoRA ince ayarı yap → Ollama gibi bir araçla bilgisayarında çalıştır.</p>`,
    action: { label: "Modeller menüsünü aç", run: () => { openModels(); setTimeout(() => Tour.render(), 400); } },
  },
  {
    chapter: "Gerçek dünya",
    title: "Gerçek bir Türkçe model",
    body: () => `<p>Buraya kadar gördüğün küçük kai'nin aynısını, gerçek Türkçe metinle ve çok daha büyük olarak eğittik:</p>
      <ul><li><b>Veri:</b> FineWeb-2'nin Türkçe kısmı; web'den toplanmış, temizlenmiş metin. 1 milyar token kullandık.</li>
      <li><b>Tokenizer:</b> Türkçe'ye özel, 32 bin parçalık BPE.</li>
      <li><b>Model:</b> modern tarif (RMSNorm, SwiGLU, RoPE, GQA). 25 milyon ve 50 milyon parametrelik iki sürüm.</li>
      <li><b>Donanım:</b> tek bir Mac. 25M model ~17 saatte, 50M model ~3 günde eğitiliyor.</li>
      <li><b>Sonra:</b> soru-cevap ince ayarı (SFT) ve LoRA ile konu öğretme.</li></ul>
      <p>Sonuç ChatGPT değil ama akıcı Türkçe cümleler kuruyor, basit soruları cevaplayabiliyor ve <b>her adımı bizim kontrolümüzde</b>.</p>`,
  },
  {
    chapter: "Gerçek dünya",
    title: "Ölçek: ne kadar büyütmeli?",
    body: () => `<p>Aynı tarifle model büyüdükçe hata düşüyor. Bizim Türkçe modeller için tahmini tablo:</p>
      <table class="tour-table"><tr><th>Model</th><th>Gereken veri</th><th>Loss</th><th>Kararsız kaldığı seçenek</th></tr>
      <tr><td>25M</td><td>0,5 milyar token</td><td>3,94 (ölçüldü)</td><td>~51</td></tr>
      <tr><td>50M</td><td>1 milyar token</td><td>~3,5</td><td>~32</td></tr>
      <tr><td>100M</td><td>2 milyar token</td><td>~3,1</td><td>~22</td></tr>
      <tr><td>250M</td><td>5 milyar token</td><td>~2,75</td><td>~16</td></tr></table>
      <p>Her ikiye katlamada kazanç biraz azalıyor ama sürüyor. Asıl sınır <b>hesaplama gücü</b>: Mac'te 50M üç gün sürerken, 8 adet H200 ekran kartıyla ~300M'lik bir model yaklaşık bir saatte eğitilebilir.</p>`,
  },
  {
    chapter: "Gerçek dünya",
    title: "Öğretmen model: usta-çırak",
    body: () => `<p>Küçük modelimize bir konuyu öğretmek için büyük bir modeli <b>öğretmen</b> olarak kullanabiliriz:</p>
      <ol><li>Öğretmen konu hakkında yüzlerce soru-cevap üretir.</li>
      <li>Bir kısmı sınav için ayrılır, kalanıyla küçük model LoRA ile eğitilir.</li>
      <li>Öğretmen, küçük modelin sınav cevaplarını "doğru / yanlış" diye notlar.</li></ol>
      <p>Sınavı eğitimden önce ve sonra yaparak modelin gerçekten öğrenip öğrenmediğini ölçüyoruz. Sınav soruları eğitimde hiç gösterilmediği için, bu sorularda gelişme varsa model sadece ezberlememiş, konuyu genellemiş demektir.</p>
      <div class="tour-warn">Dikkat: öğretmen dış bir hizmetse, gönderilen her şey o hizmete gider. Şirket verisini izinsiz göndermiyoruz.</div>`,
  },
  {
    chapter: "Gerçek dünya",
    title: "Sohbet terminali",
    body: () => `<p>Soldaki menüdeki <b>Sohbet</b> sayfası, istediğin modeli bağlayıp konuşabildiğin bir ekran:</p>
      <ul><li>Kendi eğittiğimiz modeller (runs/ klasörü)</li>
      <li>Hugging Face'ten indirilen hazır modeller</li>
      <li>EVREN, Ollama, LM Studio, OpenAI gibi OpenAI uyumlu API'ler</li></ul>
      <p><b>/vs</b> komutuyla aynı soruyu iki modele birden sorup cevapları yan yana görebilirsin: bizim 25M'lik model ile milyarlık bir model arasındaki farkı anlatmanın en hızlı yolu.</p>`,
    action: { label: "Terminali yeni sekmede aç", run: () => window.open("/terminal.html", "_blank") },
  },
  {
    chapter: "Özet",
    title: "Özetle bir LLM",
    body: () => `<div class="tour-flow">
        <span>metin</span><i>→</i><span>token'lar</span><i>→</i><span>Transformer</span><i>→</i><span>olasılıklar</span><i>→</i><span>sıradaki token</span>
      </div>
      <p>Hepsi bu. ChatGPT ile kai arasındaki fark yöntemde değil, <b>ölçekte</b>:</p>
      <ul><li>Veri: bizde en fazla 100 bin kısa soru-cevap; onlarda trilyonlarca kelime.</li>
      <li>Parametre: bizde birkaç yüz bin; onlarda yüz milyarlarca.</li>
      <li>Eğitim: bizde dakikalar; onlarda binlerce GPU'da aylar.</li>
      <li>Sonrası: insan geri bildirimiyle ince ayar (RLHF) ve güvenlik eğitimi.</li></ul>
      <p>Şimdi sıra sende: bir şey yaz ve modelin içinde ne olduğunu izle. 🎉</p>`,
  },
];

const Tour = {
  index: 0,

  notes(title) {
    const n = (typeof TOUR_NOTES !== "undefined" && TOUR_NOTES[title]) || {};
    let html = "";
    if (n.life) html += `<div class="tour-note life"><div class="tour-note-h">🏠 Gündelik hayattan</div>${n.life}</div>`;
    if (n.numbers) html += `<div class="tour-note figures"><div class="tour-note-h">🔢 Somut sayılar</div>${n.numbers}</div>`;
    if (n.qa && n.qa.length) html += `<details class="tour-note qa"><summary>🎤 Soru gelirse (${n.qa.length})</summary>${n.qa.map(([q, a]) => `<p><b>${q}</b><br>${a}</p>`).join("")}</details>`;
    return html;
  },
  active: false,
  scale: Number(localStorage.getItem("kai.tourScale") || 1),

  start(at = 0) {
    this.active = true;
    $("tourLayer").hidden = false;
    document.body.classList.add("touring");
    this.go(at);
    this.loop();
  },

  stop() {
    this.active = false;
    $("tourLayer").hidden = true;
    document.body.classList.remove("touring");
  },

  go(i) {
    this.index = Math.max(0, Math.min(TOUR.length - 1, i));
    const step = TOUR[this.index];
    const el = step.scrollTo ? step.scrollTo() : this.targetOf(step);
    if (el instanceof Element) el.scrollIntoView({ block: "center", behavior: "smooth" });
    this.render();
  },

  targetOf(step) {
    if (!step.target) return null;
    try {
      return step.target();
    } catch {
      return null;
    }
  },

  render() {
    const step = TOUR[this.index];
    const card = $("tourCard");
    card.style.setProperty("--tour-scale", this.scale);
    const chapters = [...new Set(TOUR.map((s) => s.chapter))];
    const actionBtn = (a, cls) => a ? `<button class="${cls}" data-act="${cls.includes("undo") ? "undo" : "do"}">${typeof a.label === "function" ? a.label() : a.label}</button>` : "";
    card.innerHTML = `
      <div class="tour-top">
        <span class="tour-chapter">${step.chapter}</span>
        <span class="tour-count">${this.index + 1} / ${TOUR.length}</span>
        <span class="tour-zoom"><button data-z="-1" title="küçült">A−</button><button data-z="1" title="büyüt">A+</button></span>
        <button class="tour-x" title="kapat (Esc)">✕</button>
      </div>
      <h3>${step.title}</h3>
      <div class="tour-body">${step.body()}${Tour.notes(step.title)}</div>
      ${step.action ? `<div class="tour-actions">${actionBtn(step.action, "primary small")}${actionBtn(step.action.undo, "ghost small undo")}</div>` : ""}
      <div class="tour-nav">
        <select class="tour-jump">${chapters.map((c) => `<option ${c === step.chapter ? "selected" : ""}>${c}</option>`).join("")}</select>
        <span class="tour-dots">${TOUR.map((_, i) => `<i class="${i === this.index ? "on" : ""}"></i>`).join("")}</span>
        <button class="ghost small" data-nav="-1" ${this.index === 0 ? "disabled" : ""}>← Geri</button>
        <button class="primary small" data-nav="1">${this.index === TOUR.length - 1 ? "Bitir" : "İleri →"}</button>
      </div>`;
    card.querySelectorAll("[data-nav]").forEach((b) => (b.onclick = () => {
      const d = Number(b.dataset.nav);
      if (d > 0 && this.index === TOUR.length - 1) this.stop();
      else this.go(this.index + d);
    }));
    card.querySelectorAll("[data-z]").forEach((b) => (b.onclick = () => {
      this.scale = Math.max(0.8, Math.min(1.8, this.scale + Number(b.dataset.z) * 0.15));
      localStorage.setItem("kai.tourScale", this.scale);
      this.render();
    }));
    card.querySelector(".tour-x").onclick = () => this.stop();
    card.querySelector(".tour-jump").onchange = (e) => this.go(TOUR.findIndex((s) => s.chapter === e.target.value));
    card.querySelectorAll("[data-act]").forEach((b) => (b.onclick = async () => {
      const a = b.dataset.act === "undo" ? step.action.undo : step.action;
      b.disabled = true;
      await a.run();
      await sleep(400);
      if (this.active && TOUR[this.index] === step) this.render();
    }));
  },

  loop() {
    if (!this.active) return;
    const step = TOUR[this.index];
    const target = this.targetOf(step);
    const spot = $("tourSpot");
    const card = $("tourCard");
    const vw = window.innerWidth, vh = window.innerHeight;
    let rect = target instanceof Element ? target.getBoundingClientRect() : target;
    if (rect && (rect.width === 0 || rect.height === 0)) rect = null;
    if (rect) {
      const pad = 8;
      Object.assign(spot.style, {
        left: `${rect.left - pad}px`, top: `${rect.top - pad}px`,
        width: `${rect.width + pad * 2}px`, height: `${rect.height + pad * 2}px`, opacity: 1,
      });
      spot.classList.remove("full");
    } else {
      Object.assign(spot.style, { left: `${vw / 2}px`, top: `${vh / 2}px`, width: "0px", height: "0px" });
      spot.classList.add("full");
    }

    const cw = card.offsetWidth, ch = card.offsetHeight, gap = 18;
    let x, y;
    if (!rect) {
      x = (vw - cw) / 2;
      y = (vh - ch) / 2;
    } else if (rect.right + gap + cw < vw) {
      x = rect.right + gap;
      y = rect.top;
    } else if (rect.left - gap - cw > 0) {
      x = rect.left - gap - cw;
      y = rect.top;
    } else if (rect.bottom + gap + ch < vh) {
      x = rect.left;
      y = rect.bottom + gap;
    } else {
      x = rect.left;
      y = rect.top - gap - ch;
    }
    card.style.left = `${Math.max(12, Math.min(vw - cw - 12, x))}px`;
    card.style.top = `${Math.max(12, Math.min(vh - ch - 12, y))}px`;
    requestAnimationFrame(() => this.loop());
  },
};

$("tourBtn").onclick = () => Tour.start(0);
document.addEventListener("keydown", (e) => {
  if (!Tour.active) return;
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
  if (e.key === "Escape") Tour.stop();
  if (e.key === "ArrowRight" || e.key === "PageDown") Tour.go(Tour.index + 1);
  if (e.key === "ArrowLeft" || e.key === "PageUp") Tour.go(Tour.index - 1);
});
if (new URLSearchParams(location.search).has("sunum")) {
  history.replaceState(null, "", "/");
  setTimeout(() => Tour.start(0), 800);
}
